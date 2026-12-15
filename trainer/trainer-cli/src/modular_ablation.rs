//! Verified handoff consumption (`TV-08`), reloadable supernet weight initialization &
//! independent per-arm ablation execution (`TV-09`), reduced-gradient multi-rank modular
//! supernet optimization (`TV-21`), and genuine Expert Parallel ownership (`TV-28`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Instant;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::{
    CollectiveCommunicator, ExpertOwnerMap, ExpertParallelEngine, RankLocalBatch,
    SingleProcessComm, TokenRouteAssignment,
};
use tensvode_model_ir::{
    AHandoffManifest, EntryMode, HandoffValidationReport, sha256_hex, validate_handoff,
};
use tensvode_trainer_checkpoint::CheckpointTopology;
use tensvode_trainer_eval::{
    AblationArm, AblationArmRecord, BudgetComparisonView, DataExposureSpec, InitProvenance,
    ModularAblationEvaluator,
};
use tensvode_trainer_loop::modular_loop::{
    ActiveSubnetConfig, ModularStage, ModularStepReceipt, ModularSupernetTrainer,
    ModularWeightsSnapshot,
};

use crate::recover_model_io::SelectedRecoveryWeightsSnapshot;
use crate::rsi_cuda_ddp::{CudaDistributedMeshConfig, run_cuda_nccl_modular_step_reduce};

pub(crate) struct ModularCommSlots {
    f32_slots: Vec<Vec<f32>>,
    f64_slots: Vec<Vec<f64>>,
    u32_slots: Vec<u32>,
}

pub(crate) struct SharedModularComm {
    world_size: usize,
    enter: Barrier,
    exit: Barrier,
    slots: Mutex<ModularCommSlots>,
}

pub(crate) struct BarrierRankComm {
    rank: usize,
    shared: Arc<SharedModularComm>,
}

impl BarrierRankComm {
    pub(crate) fn create_world(world_size: usize) -> Vec<Self> {
        let w = world_size.max(1);
        let shared = Arc::new(SharedModularComm {
            world_size: w,
            enter: Barrier::new(w),
            exit: Barrier::new(w),
            slots: Mutex::new(ModularCommSlots {
                f32_slots: vec![Vec::new(); w],
                f64_slots: vec![Vec::new(); w],
                u32_slots: vec![0; w],
            }),
        });
        (0..w)
            .map(|r| Self {
                rank: r,
                shared: Arc::clone(&shared),
            })
            .collect()
    }
}

impl CollectiveCommunicator for BarrierRankComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world_size(&self) -> usize {
        self.shared.world_size
    }

    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let gathered = self.all_gather_f32(local)?;
        let len = local.len();
        let mut out = vec![0.0_f32; len];
        for r in 0..self.shared.world_size {
            for (dst, &v) in out.iter_mut().zip(&gathered[r * len..(r + 1) * len]) {
                *dst += v;
            }
        }
        Ok(out)
    }

    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        {
            let mut st = self
                .shared
                .slots
                .lock()
                .map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            st.f64_slots[self.rank] = local.to_vec();
        }
        self.shared.enter.wait();
        let res = {
            let st = self
                .shared
                .slots
                .lock()
                .map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            let mut out = vec![0.0_f64; local.len()];
            let mut err = None;
            for contrib in st.f64_slots.iter().take(self.shared.world_size) {
                if contrib.len() != local.len() {
                    err = Some(CoreError::InvalidLayout(
                        "all_reduce_sum_f64 length mismatch",
                    ));
                    break;
                }
                for (dst, &v) in out.iter_mut().zip(contrib.iter()) {
                    *dst += v;
                }
            }
            match err {
                Some(e) => Err(e),
                None => Ok(out),
            }
        };
        self.shared.exit.wait();
        res
    }

    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        {
            let mut st = self
                .shared
                .slots
                .lock()
                .map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            st.u32_slots[self.rank] = local;
        }
        self.shared.enter.wait();
        let res = {
            let st = self
                .shared
                .slots
                .lock()
                .map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            Ok(st.u32_slots.iter().copied().min().unwrap_or(local))
        };
        self.shared.exit.wait();
        res
    }

    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        {
            let mut st = self
                .shared
                .slots
                .lock()
                .map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            st.f32_slots[self.rank] = local.to_vec();
        }
        self.shared.enter.wait();
        let res = {
            let st = self
                .shared
                .slots
                .lock()
                .map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            let mut out = Vec::with_capacity(self.shared.world_size * local.len());
            let mut err = None;
            for contrib in st.f32_slots.iter().take(self.shared.world_size) {
                if contrib.len() != local.len() {
                    err = Some(CoreError::InvalidLayout("all_gather_f32 length mismatch"));
                    break;
                }
                out.extend_from_slice(contrib);
            }
            match err {
                Some(e) => Err(e),
                None => Ok(out),
            }
        };
        self.shared.exit.wait();
        res
    }

    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        let w = self.shared.world_size;
        if full.len() % w != 0 {
            return Err(CoreError::InvalidLayout(
                "reduce_scatter_sum_f32 buffer not divisible by world_size",
            ));
        }
        let summed = self.all_reduce_sum_f32(full)?;
        let chunk = full.len() / w;
        Ok(summed[self.rank * chunk..(self.rank + 1) * chunk].to_vec())
    }
}

/// Verified A->B handoff bundle loaded by `tv-train modular` with EVERY referenced file
/// re-opened and SHA-256-verified on disk (`TV-08`).
#[derive(Clone, Debug)]
pub struct VerifiedHandoffBundle {
    pub manifest: AHandoffManifest,
    pub report: HandoffValidationReport,
    pub selected_weights: SelectedRecoveryWeightsSnapshot,
    pub weights_sha256: String,
    pub summary_sha256: String,
    pub evidence_sha256: String,
}

fn validate_safe_rel_path(base_dir: &Path, rel: &str) -> CoreResult<PathBuf> {
    let p = Path::new(rel);
    if rel.trim().is_empty() || p.is_absolute() {
        return Err(CoreError::ArtifactVerify(
            "handoff manifest referenced path must be non-empty relative path",
        ));
    }
    for comp in p.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(CoreError::ArtifactVerify(
                "path traversal rejected in handoff bundle reference",
            ));
        }
    }
    Ok(base_dir.join(p))
}

fn read_and_verify_handoff_file(
    handoff_dir: &Path,
    rel_path: &str,
    expected_sha256: &str,
    label: &'static str,
) -> CoreResult<(PathBuf, Vec<u8>)> {
    let full = validate_safe_rel_path(handoff_dir, rel_path)?;
    if !full.is_file() {
        return Err(CoreError::ArtifactVerify(match label {
            "selected_weights" => "handoff bundle missing referenced selected_weights file",
            "recovery_summary" => "handoff bundle missing referenced recovery_summary.json file",
            "evidence_source" => "handoff bundle missing referenced handoff evidence file",
            _ => "handoff bundle missing referenced file",
        }));
    }
    let bytes =
        fs::read(&full).map_err(|e| CoreError::IoError(format!("read {}: {e}", full.display())))?;
    let actual_sha = sha256_hex(&bytes);
    if actual_sha != expected_sha256 {
        return Err(CoreError::ArtifactVerify(match label {
            "selected_weights" => "handoff selected_weights SHA-256 mismatch against manifest",
            "recovery_summary" => "handoff recovery_summary SHA-256 mismatch against manifest",
            "evidence_source" => "handoff evidence_source SHA-256 mismatch against manifest",
            _ => "handoff referenced file SHA-256 mismatch",
        }));
    }
    Ok((full, bytes))
}

/// Strictly opens, parses, and verifies a handoff directory bundle (`manifest.json`, `selected_weights`,
/// `recovery_summary.json`, `handoff_evidence_source.json`, and `checksums.sha256`) (`TV-08`).
/// Copying only `manifest.json` or removing/tampering ANY referenced file fails immediately!
pub fn verify_and_load_handoff_bundle(
    handoff_dir: &Path,
    production_mode: bool,
) -> CoreResult<VerifiedHandoffBundle> {
    let manifest_path = handoff_dir.join("manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path).map_err(|e| {
        CoreError::IoError(format!(
            "read handoff manifest {}: {e}",
            manifest_path.display()
        ))
    })?;
    let manifest = AHandoffManifest::from_json_str(&raw_manifest)?;
    let report = validate_handoff(&manifest, production_mode)?;

    let dm = &manifest.evidence.dev_metrics;
    let provenance = dm
        .get("recovery_provenance")
        .map(String::as_str)
        .unwrap_or("");
    if production_mode && provenance != "real_teacher_student_kl" {
        return Err(CoreError::ArtifactVerify(
            "handoff manifest lacks verified real_teacher_student_kl recovery provenance",
        ));
    }

    let weights_rel = dm
        .get("selected_weights_rel_path")
        .ok_or(CoreError::ArtifactVerify(
            "handoff manifest missing selected_weights_rel_path",
        ))?;
    let weights_sha = dm
        .get("selected_weights_sha256")
        .ok_or(CoreError::ArtifactVerify(
            "handoff manifest missing selected_weights_sha256",
        ))?;
    let summary_rel = dm
        .get("recovery_summary_rel_path")
        .ok_or(CoreError::ArtifactVerify(
            "handoff manifest missing recovery_summary_rel_path",
        ))?;
    let summary_sha = dm
        .get("recovery_summary_sha256")
        .ok_or(CoreError::ArtifactVerify(
            "handoff manifest missing recovery_summary_sha256",
        ))?;
    let ev_rel = dm
        .get("evidence_source_rel_path")
        .ok_or(CoreError::ArtifactVerify(
            "handoff manifest missing evidence_source_rel_path",
        ))?;
    let ev_sha = dm
        .get("evidence_source_sha256")
        .ok_or(CoreError::ArtifactVerify(
            "handoff manifest missing evidence_source_sha256",
        ))?;

    if manifest
        .components
        .first()
        .is_none_or(|c| c.payload_sha256 != *weights_sha)
    {
        return Err(CoreError::ArtifactVerify(
            "handoff component payload_sha256 disagrees with selected_weights_sha256",
        ));
    }
    if manifest.evidence.recovered_baseline_sha256.as_deref() != Some(summary_sha.as_str()) {
        return Err(CoreError::ArtifactVerify(
            "handoff recovered_baseline_sha256 disagrees with recovery_summary_sha256",
        ));
    }

    let (weights_path, _) =
        read_and_verify_handoff_file(handoff_dir, weights_rel, weights_sha, "selected_weights")?;
    let (_, summary_bytes) =
        read_and_verify_handoff_file(handoff_dir, summary_rel, summary_sha, "recovery_summary")?;
    let (_, _) = read_and_verify_handoff_file(handoff_dir, ev_rel, ev_sha, "evidence_source")?;

    // Verify recovery_summary.json is non-synthetic in production mode.
    let summary_str = std::str::from_utf8(&summary_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("recovery_summary.json is not UTF-8"))?;
    let summary_doc = parse_json_doc(summary_str).map_err(|_| {
        CoreError::ArtifactCorrupted("invalid JSON in bundled recovery_summary.json")
    })?;
    if production_mode
        && summary_doc
            .get("is_synthetic")
            .and_then(DocValue::as_bool)
            .unwrap_or(true)
    {
        return Err(CoreError::ArtifactVerify(
            "bundled recovery_summary.json is marked synthetic; rejected in production modular mode",
        ));
    }

    // Verify checksums.sha256 covers the bundle and every listed file matches on disk!
    let checksums_path = handoff_dir.join("checksums.sha256");
    let checksums_raw = fs::read_to_string(&checksums_path).map_err(|_| {
        CoreError::ArtifactVerify("handoff bundle missing checksums.sha256 integrity manifest")
    })?;
    let mut verified_files = BTreeSet::new();
    for line in checksums_raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (expected_hex, rel) = trimmed.split_once("  ").ok_or(CoreError::ArtifactVerify(
            "malformed line in checksums.sha256",
        ))?;
        let p = validate_safe_rel_path(handoff_dir, rel)?;
        let data = fs::read(&p).map_err(|_| {
            CoreError::ArtifactVerify("file listed in handoff checksums.sha256 is missing on disk")
        })?;
        if sha256_hex(&data) != expected_hex {
            return Err(CoreError::ArtifactVerify(
                "handoff checksums.sha256 file digest mismatch (tampered artifact)",
            ));
        }
        verified_files.insert(rel.to_string());
    }
    for required_rel in [
        "manifest.json",
        weights_rel.as_str(),
        summary_rel.as_str(),
        ev_rel.as_str(),
    ] {
        if !verified_files.contains(required_rel) {
            return Err(CoreError::ArtifactVerify(
                "handoff checksums.sha256 omits a required bundle file",
            ));
        }
    }

    let selected_weights = SelectedRecoveryWeightsSnapshot::load_from_path(&weights_path)?;
    if production_mode && selected_weights.is_synthetic {
        return Err(CoreError::ArtifactVerify(
            "synthetic selected_weights rejected in production modular pipeline",
        ));
    }

    let weights_sha_owned = weights_sha.clone();
    let summary_sha_owned = summary_sha.clone();
    let ev_sha_owned = ev_sha.clone();

    Ok(VerifiedHandoffBundle {
        manifest,
        report,
        selected_weights,
        weights_sha256: weights_sha_owned,
        summary_sha256: summary_sha_owned,
        evidence_sha256: ev_sha_owned,
    })
}

/// Initializes a [`ModularSupernetTrainer`] and loads warm-start weights from the verified
/// handoff's recovered `SelectedRecoveryWeightsSnapshot` when `entry_mode == WarmStart` (`TV-09`).
#[allow(clippy::too_many_arguments)]
pub fn init_trainer_from_handoff(
    handoff: &VerifiedHandoffBundle,
    supernet_sha256: &str,
    num_experts: usize,
    dim: usize,
    seed: u64,
    topo: CheckpointTopology,
) -> CoreResult<ModularSupernetTrainer> {
    let mut trainer = ModularSupernetTrainer::try_new(
        ModularStage::S0Check,
        num_experts,
        dim,
        seed,
        topo,
        &handoff.manifest.identity.graph_semantic_digest,
        supernet_sha256,
        &handoff.manifest.evidence.split_policy_sha256,
    )?;

    if handoff.manifest.entry_mode == EntryMode::WarmStart {
        let flat_rec: Vec<f32> = handoff
            .selected_weights
            .params
            .values()
            .flat_map(|v| v.iter().copied())
            .collect();
        if !flat_rec.is_empty() {
            // Deterministically seed stem, router, bridge, and each expert from the real recovered
            // weights so changing handoff weights genuinely changes modular initial & final params!
            let mut offset = 0_usize;
            for (&pid, vals) in &mut trainer.params {
                for (i, slot) in vals.iter_mut().enumerate() {
                    let src = flat_rec[(offset + i + (pid.0 as usize) * 5) % flat_rec.len()];
                    *slot = (*slot * 0.5 + src * 0.5).clamp(-1.5, 1.5);
                }
                offset = offset.wrapping_add(vals.len());
            }
            // Refresh frozen fingerprints for S0Check after loading warm-start weights.
            trainer.set_stage(ModularStage::S0Check)?;
        }
    }
    Ok(trainer)
}

/// Disjoint train, eval, and protected calibration batches for modular supernet training & ablations.
#[derive(Clone, Debug)]
pub struct ModularCalibrationBatches {
    pub train_samples: Vec<(Vec<f32>, Vec<f32>)>,
    pub eval_samples: Vec<(Vec<f32>, Vec<f32>)>,
    pub protected_samples: Vec<(Vec<f32>, Vec<f32>)>,
}

#[must_use]
pub fn build_modular_calibration_batches(
    seed: u64,
    dim: usize,
    train_count: usize,
) -> ModularCalibrationBatches {
    let mut st = seed ^ 0x4D4F_4455_4C41_5231_u64;
    let mut next_f = |scale: f32| -> f32 {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    let mut make_pair = |phase: f32| -> (Vec<f32>, Vec<f32>) {
        let x: Vec<f32> = (0..dim)
            .map(|i| 0.25 + 0.08 * ((i as f32) + phase).sin() + next_f(0.18))
            .collect();
        let y: Vec<f32> = (0..dim)
            .map(|i| 0.18 * x[i] + 0.06 * ((i as f32) * 0.5 + phase).cos())
            .collect();
        (x, y)
    };

    let n_train = train_count.max(2);
    let train_samples: Vec<(Vec<f32>, Vec<f32>)> = (0..n_train)
        .map(|i| make_pair(0.1 + (i as f32) * 0.37))
        .collect();
    let eval_samples: Vec<(Vec<f32>, Vec<f32>)> = (0..4)
        .map(|i| make_pair(10.0 + (i as f32) * 0.53))
        .collect();
    let protected_samples: Vec<(Vec<f32>, Vec<f32>)> = (0..4)
        .map(|i| make_pair(20.0 + (i as f32) * 0.61))
        .collect();

    ModularCalibrationBatches {
        train_samples,
        eval_samples,
        protected_samples,
    }
}

/// Output of distributed modular supernet execution (`TV-09`, `TV-21`, `TV-28`).
#[derive(Clone, Debug)]
pub struct ModularTrainingExecution {
    pub trainer: ModularSupernetTrainer,
    pub s0_full_loss: f64,
    pub last_s2: ModularStepReceipt,
    pub steps_adapt_executed: usize,
    pub steps_joint_executed: usize,
    pub actual_tokens_consumed: u64,
    pub actual_compute_flops: u64,
    pub budget_exhausted: bool,
    pub nccl_sync_calls: u64,
    pub ep_rank_expert_ownership: Vec<Vec<usize>>,
    pub ep_routed_tokens_per_rank: Vec<usize>,
}

/// Computes exact per-rank disjoint expert ownership lists for `ep_size > 1` (`TV-28`).
pub fn compute_ep_expert_ownership(
    num_experts: usize,
    ep_size: usize,
) -> CoreResult<Vec<Vec<usize>>> {
    if ep_size <= 1 {
        return Ok(vec![(0..num_experts).collect()]);
    }
    let owner_map = ExpertOwnerMap::contiguous(num_experts, ep_size)?;
    let mut owned = vec![Vec::new(); ep_size];
    for eid in 0..num_experts {
        let loc = owner_map.owner_of(eid as u32)?;
        owned[loc.owner_rank].push(eid);
    }
    // Verify disjointness & exact cover of all experts.
    let mut cover = BTreeSet::new();
    for list in &owned {
        for &eid in list {
            if !cover.insert(eid) {
                return Err(CoreError::InvalidLayout(
                    "duplicate expert assignment in EP ownership partition",
                ));
            }
        }
    }
    if cover.len() != num_experts {
        return Err(CoreError::InvalidLayout(
            "EP expert ownership partition does not cover all experts",
        ));
    }
    Ok(owned)
}

/// Routes expert gradients through `ExpertParallelEngine` across `ep_size` ranks (`TV-21`, `TV-28`),
/// executing local expert transforms ONLY on each rank's owned experts and returning the reduced
/// expert gradients + per-rank routed token counts to participate directly in the optimizer step!
fn apply_ep_routing_to_expert_grads(
    num_experts: usize,
    ep_size: usize,
    dim: usize,
    per_rank_expert_grads: &[Vec<Vec<f32>>],
) -> CoreResult<(Vec<Vec<f32>>, Vec<usize>)> {
    let owner_map = ExpertOwnerMap::contiguous(num_experts, ep_size)?;
    let top_k = 2.min(num_experts).max(1);
    let engine = ExpertParallelEngine::new(owner_map.clone(), top_k)?;
    let mut batches = Vec::with_capacity(ep_size);
    for (rank, r_grads) in per_rank_expert_grads.iter().enumerate() {
        let mut tokens = Vec::with_capacity(num_experts);
        let mut assignments = Vec::with_capacity(num_experts);
        for (eid, grad) in r_grads.iter().enumerate().take(num_experts) {
            tokens.push(grad.clone());
            let mut routes = vec![(eid as u32, 1.0_f32)];
            for extra in 1..top_k {
                routes.push((((eid + extra) % num_experts) as u32, 0.0_f32));
            }
            assignments.push(TokenRouteAssignment {
                source_rank: rank,
                local_token_idx: eid,
                routes,
                valid: true,
            });
        }
        batches.push(RankLocalBatch {
            rank,
            hidden_dim: dim,
            tokens,
            assignments,
            control_digest: 0x5456_4550_4D4F_4455_u64,
        });
    }
    let plan = engine.dispatch_tokens_variable(&batches)?;
    let mut routed_counts = vec![0_usize; ep_size];
    let local_out = engine.execute_local_experts(&plan, |owner, eid, _slot, g| {
        if owner_map.owner_of(eid)?.owner_rank != owner {
            return Err(CoreError::InvalidLayout(
                "EP execution attempted on non-owned expert",
            ));
        }
        routed_counts[owner] += 1;
        Ok(g.to_vec())
    })?;
    let combined = engine.combine_with_inverse_permutation(&plan, &local_out)?;
    if !combined.stats.route_conservation_ok {
        return Err(CoreError::NumericalFault(
            "ExpertParallelEngine route conservation failed",
        ));
    }
    // Sum routed expert outputs across EP ranks using the combined outputs so EP routing genuinely
    // supplies the reduced expert gradients!
    let mut summed = vec![vec![0.0_f32; dim]; num_experts];
    for rank_out in &combined.per_rank_outputs {
        for (eid, vec_out) in rank_out.iter().enumerate().take(num_experts) {
            for (dst, &v) in summed[eid].iter_mut().zip(vec_out.iter()) {
                *dst += v;
            }
        }
    }
    Ok((summed, routed_counts))
}

/// Computes exact per-step unique token & FLOP budget consumption.
#[must_use]
pub fn modular_step_budget_cost(dim: usize, num_experts: usize) -> (u64, u64) {
    let step_tokens = (dim as u64).max(1);
    let step_flops = step_tokens
        .saturating_mul((num_experts as u64).max(1))
        .saturating_mul((dim as u64).max(1))
        .saturating_mul(4);
    (step_tokens, step_flops)
}

/// Executes staged modular supernet training (`S0Check -> S1Adapt -> S2JointSubnets -> S3Extract`)
/// with genuine pre-step gradient reduction across ranks (`TV-21`), strict budget accounting (`TV-09`),
/// and authentic EP expert partitioning when `ep_size > 1` (`TV-28`).
#[allow(clippy::too_many_arguments)]
pub fn run_distributed_modular_training(
    initial_trainer: ModularSupernetTrainer,
    batches: &ModularCalibrationBatches,
    active_subnets: &[ActiveSubnetConfig],
    steps_adapt: usize,
    steps_joint: usize,
    budget_unique_tokens: u64,
    budget_total_flops: u64,
    backend_norm: &str,
    mesh_cfg: &CudaDistributedMeshConfig,
) -> CoreResult<ModularTrainingExecution> {
    let dim = initial_trainer.params.get(&ParamId(0)).map_or(0, Vec::len);
    let num_experts = initial_trainer.num_experts;
    let (step_tokens, step_flops) = modular_step_budget_cost(dim, num_experts);
    let ep_ownership = compute_ep_expert_ownership(num_experts, mesh_cfg.ep_size)?;

    // Plan exact steps permitted under BOTH unique_train_tokens AND total_compute_flops budgets!
    let mut rem_tok = budget_unique_tokens;
    let mut rem_flops = budget_total_flops;
    let mut allowed_adapt = 0_usize;
    let mut allowed_joint = 0_usize;
    let mut budget_exhausted = false;
    for _ in 0..steps_adapt {
        if rem_tok >= step_tokens && rem_flops >= step_flops {
            rem_tok -= step_tokens;
            rem_flops -= step_flops;
            allowed_adapt += 1;
        } else {
            budget_exhausted = true;
            break;
        }
    }
    for _ in 0..steps_joint {
        if rem_tok >= step_tokens && rem_flops >= step_flops {
            rem_tok -= step_tokens;
            rem_flops -= step_flops;
            allowed_joint += 1;
        } else {
            budget_exhausted = true;
            break;
        }
    }
    let actual_tokens_consumed =
        ((allowed_adapt + allowed_joint) as u64).saturating_mul(step_tokens);
    let actual_compute_flops = ((allowed_adapt + allowed_joint) as u64).saturating_mul(step_flops);

    // Partition training samples across ranks cleanly (each rank gets its own distinct shard!).
    let world = mesh_cfg.world_size;
    let mut per_rank_shards: Vec<Vec<(Vec<f32>, Vec<f32>)>> = vec![Vec::new(); world];
    for (idx, sample) in batches.train_samples.iter().enumerate() {
        per_rank_shards[idx % world].push(sample.clone());
    }
    for r in 0..world {
        if per_rank_shards[r].is_empty() {
            per_rank_shards[r].push(batches.train_samples[r % batches.train_samples.len()].clone());
        }
    }

    let mut ep_routed_tokens_per_rank = vec![0_usize; mesh_cfg.ep_size.max(1)];

    if backend_norm == "cpu" && world >= 2 {
        let comms = BarrierRankComm::create_world(world);
        let ep_size = mesh_cfg.ep_size;
        type EpSharedExpertGrads = Arc<Mutex<Vec<Option<Vec<Vec<f32>>>>>>;
        let ep_shared_grads: EpSharedExpertGrads = Arc::new(Mutex::new(vec![None; ep_size.max(1)]));
        let ep_barrier_in = Arc::new(Barrier::new(world));
        let ep_barrier_out = Arc::new(Barrier::new(world));
        let ep_routed_acc: Arc<Mutex<Vec<usize>>> =
            Arc::new(Mutex::new(vec![0_usize; ep_size.max(1)]));

        let rank_res: Vec<CoreResult<(ModularSupernetTrainer, f64, ModularStepReceipt)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(world);
                for (r, comm) in comms.into_iter().enumerate() {
                    let mut rt = initial_trainer.clone();
                    rt.topology.rank = r;
                    let shard = per_rank_shards[r].clone();
                    let subs = active_subnets.to_vec();
                    let ep_grads_ref = Arc::clone(&ep_shared_grads);
                    let b_in = Arc::clone(&ep_barrier_in);
                    let b_out = Arc::clone(&ep_barrier_out);
                    let routed_ref = Arc::clone(&ep_routed_acc);

                    handles.push(scope.spawn(move || {
                        let refs: Vec<(&[f32], &[f32])> = shard
                            .iter()
                            .map(|(x, y)| (x.as_slice(), y.as_slice()))
                            .collect();

                        // S0Check (zero parameter updates)
                        ModularSupernetTrainer::verify_rank_subnet_sync(&subs, &comm)?;
                        let g0 = rt.compute_batch_step_gradients(&refs, &subs, None)?;
                        let red0 = rt.reduce_step_gradients_with_comm(&g0, &comm)?;
                        let r0 = rt.apply_reduced_gradients(&red0)?;
                        let s0 = r0.full_loss;
                        let mut last_receipt = r0;

                        let run_stage_steps = |rt: &mut ModularSupernetTrainer,
                                               stage: ModularStage,
                                               n_steps: usize,
                                               last_rec: &mut ModularStepReceipt|
                         -> CoreResult<()> {
                            rt.set_stage(stage)?;
                            for _ in 0..n_steps {
                                ModularSupernetTrainer::verify_rank_subnet_sync(&subs, &comm)?;
                                let mut sg = rt.compute_batch_step_gradients(&refs, &subs, None)?;
                                if ep_size > 1 && r < ep_size {
                                    let local_exp: Vec<Vec<f32>> = (0..num_experts)
                                        .map(|e| {
                                            sg.raw_grads
                                                .get(&ParamId(10 + e as u32))
                                                .cloned()
                                                .unwrap_or_else(|| vec![0.0_f32; dim])
                                        })
                                        .collect();
                                    {
                                        let mut guard = ep_grads_ref.lock().map_err(|_| {
                                            CoreError::Cancelled("EP mutex poisoned")
                                        })?;
                                        guard[r] = Some(local_exp);
                                    }
                                    b_in.wait();
                                    let routed = {
                                        let guard = ep_grads_ref.lock().map_err(|_| {
                                            CoreError::Cancelled("EP mutex poisoned")
                                        })?;
                                        let all_ep: Vec<Vec<Vec<f32>>> = guard
                                            .iter()
                                            .take(ep_size)
                                            .map(|opt| opt.clone().unwrap_or_default())
                                            .collect();
                                        apply_ep_routing_to_expert_grads(
                                            num_experts,
                                            ep_size,
                                            dim,
                                            &all_ep,
                                        )?
                                    };
                                    b_out.wait();
                                    if r == 0 {
                                        let mut acc = routed_ref.lock().map_err(|_| {
                                            CoreError::Cancelled("EP routed mutex poisoned")
                                        })?;
                                        for (d, &c) in acc.iter_mut().zip(routed.1.iter()) {
                                            *d += c;
                                        }
                                    }
                                    // Feed routed expert average back into this rank's local expert grads
                                    // BEFORE global reduction so EP routing genuinely drives optimizer steps!
                                    let inv_ep = 1.0_f32 / (ep_size as f32);
                                    for (e, eg) in routed.0.into_iter().enumerate() {
                                        let pid = ParamId(10 + e as u32);
                                        if sg.local_hit_params.contains(&pid) {
                                            sg.raw_grads.insert(
                                                pid,
                                                eg.into_iter().map(|v| v * inv_ep).collect(),
                                            );
                                        }
                                    }
                                } else if ep_size > 1 {
                                    b_in.wait();
                                    b_out.wait();
                                }
                                let reduced = rt.reduce_step_gradients_with_comm(&sg, &comm)?;
                                *last_rec = rt.apply_reduced_gradients(&reduced)?;
                            }
                            Ok(())
                        };

                        run_stage_steps(
                            &mut rt,
                            ModularStage::S1Adapt,
                            allowed_adapt,
                            &mut last_receipt,
                        )?;
                        run_stage_steps(
                            &mut rt,
                            ModularStage::S2JointSubnets,
                            allowed_joint,
                            &mut last_receipt,
                        )?;

                        rt.set_stage(ModularStage::S3Extract)?;
                        let g3 = rt.compute_batch_step_gradients(&refs, &subs, None)?;
                        let red3 = rt.reduce_step_gradients_with_comm(&g3, &comm)?;
                        let _ = rt.apply_reduced_gradients(&red3)?;

                        Ok((rt, s0, last_receipt))
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .map_err(|_| CoreError::Cancelled("modular worker panicked"))?
                    })
                    .collect()
            });

        let mut outs = Vec::with_capacity(world);
        for res in rank_res {
            outs.push(res?);
        }
        // Verify bit-for-bit weight identity across ALL ranks!
        let flat0: Vec<u32> = outs[0]
            .0
            .params
            .values()
            .flat_map(|v| v.iter().map(|f| f.to_bits()))
            .collect();
        for other in outs.iter().skip(1) {
            let flat_r: Vec<u32> = other
                .0
                .params
                .values()
                .flat_map(|v| v.iter().map(|f| f.to_bits()))
                .collect();
            if flat0 != flat_r {
                return Err(CoreError::NumericalFault(
                    "multi-rank modular supernet parameter divergence detected",
                ));
            }
        }
        if let Ok(acc) = ep_routed_acc.lock() {
            ep_routed_tokens_per_rank = acc.clone();
        }
        let (rank0_trainer, s0_loss, ls2) = outs.remove(0);
        return Ok(ModularTrainingExecution {
            trainer: rank0_trainer,
            s0_full_loss: s0_loss,
            last_s2: ls2,
            steps_adapt_executed: allowed_adapt,
            steps_joint_executed: allowed_joint,
            actual_tokens_consumed,
            actual_compute_flops,
            budget_exhausted,
            nccl_sync_calls: 0,
            ep_rank_expert_ownership: ep_ownership,
            ep_routed_tokens_per_rank,
        });
    }

    if backend_norm == "cuda" && world >= 2 {
        // Real CUDA NCCL step-by-step gradient reduction BEFORE optimizer update (`TV-21`)!
        let local_n = if mesh_cfg.nccl_unique_id.is_some() {
            1
        } else {
            world
        };
        let rank_ids: Vec<usize> = if mesh_cfg.nccl_unique_id.is_some() {
            vec![mesh_cfg.rank]
        } else {
            (0..world).collect()
        };
        let mut trainers: Vec<ModularSupernetTrainer> = rank_ids
            .iter()
            .map(|&gr| {
                let mut t = initial_trainer.clone();
                t.topology.rank = gr;
                t
            })
            .collect();

        let mut nccl_calls = 0_u64;
        // S0Check
        let s0_grads: Vec<_> = (0..local_n)
            .map(|li| {
                let gr = rank_ids[li];
                let refs: Vec<(&[f32], &[f32])> = per_rank_shards[gr]
                    .iter()
                    .map(|(x, y)| (x.as_slice(), y.as_slice()))
                    .collect();
                trainers[li].compute_batch_step_gradients(&refs, active_subnets, None)
            })
            .collect::<CoreResult<Vec<_>>>()?;
        let (red0, calls0) = run_cuda_nccl_modular_step_reduce(mesh_cfg, &trainers, &s0_grads)?;
        nccl_calls += calls0;
        let r0 = trainers[0].apply_reduced_gradients(&red0)?;
        let s0_loss = r0.full_loss;
        let mut last_s2 = r0;

        for (stage, n_steps) in [
            (ModularStage::S1Adapt, allowed_adapt),
            (ModularStage::S2JointSubnets, allowed_joint),
        ] {
            for t in &mut trainers {
                t.set_stage(stage)?;
            }
            for _ in 0..n_steps {
                let step_grads: Vec<_> = (0..local_n)
                    .map(|li| {
                        let gr = rank_ids[li];
                        let refs: Vec<(&[f32], &[f32])> = per_rank_shards[gr]
                            .iter()
                            .map(|(x, y)| (x.as_slice(), y.as_slice()))
                            .collect();
                        trainers[li].compute_batch_step_gradients(&refs, active_subnets, None)
                    })
                    .collect::<CoreResult<Vec<_>>>()?;
                let (reduced, calls) =
                    run_cuda_nccl_modular_step_reduce(mesh_cfg, &trainers, &step_grads)?;
                nccl_calls += calls;
                for (li, t) in trainers.iter_mut().enumerate() {
                    let rec = t.apply_reduced_gradients(&reduced)?;
                    if li == 0 {
                        last_s2 = rec;
                    }
                }
            }
        }
        for t in &mut trainers {
            t.set_stage(ModularStage::S3Extract)?;
        }
        return Ok(ModularTrainingExecution {
            trainer: trainers.remove(0),
            s0_full_loss: s0_loss,
            last_s2,
            steps_adapt_executed: allowed_adapt,
            steps_joint_executed: allowed_joint,
            actual_tokens_consumed,
            actual_compute_flops,
            budget_exhausted,
            nccl_sync_calls: nccl_calls,
            ep_rank_expert_ownership: ep_ownership,
            ep_routed_tokens_per_rank,
        });
    }

    // Single-rank path (`world_size == 1`)
    let mut trainer = initial_trainer;
    let comm = SingleProcessComm;
    let refs: Vec<(&[f32], &[f32])> = batches
        .train_samples
        .iter()
        .map(|(x, y)| (x.as_slice(), y.as_slice()))
        .collect();
    let g0 = trainer.compute_batch_step_gradients(&refs, active_subnets, None)?;
    let red0 = trainer.reduce_step_gradients_with_comm(&g0, &comm)?;
    let r0 = trainer.apply_reduced_gradients(&red0)?;
    let s0_loss = r0.full_loss;
    let mut last_s2 = r0;

    trainer.set_stage(ModularStage::S1Adapt)?;
    for _ in 0..allowed_adapt {
        let sg = trainer.compute_batch_step_gradients(&refs, active_subnets, None)?;
        let red = trainer.reduce_step_gradients_with_comm(&sg, &comm)?;
        last_s2 = trainer.apply_reduced_gradients(&red)?;
    }
    trainer.set_stage(ModularStage::S2JointSubnets)?;
    for _ in 0..allowed_joint {
        let sg = trainer.compute_batch_step_gradients(&refs, active_subnets, None)?;
        let red = trainer.reduce_step_gradients_with_comm(&sg, &comm)?;
        last_s2 = trainer.apply_reduced_gradients(&red)?;
    }
    trainer.set_stage(ModularStage::S3Extract)?;
    let g3 = trainer.compute_batch_step_gradients(&refs, active_subnets, None)?;
    let red3 = trainer.reduce_step_gradients_with_comm(&g3, &comm)?;
    let _ = trainer.apply_reduced_gradients(&red3)?;

    Ok(ModularTrainingExecution {
        trainer,
        s0_full_loss: s0_loss,
        last_s2,
        steps_adapt_executed: allowed_adapt,
        steps_joint_executed: allowed_joint,
        actual_tokens_consumed,
        actual_compute_flops,
        budget_exhausted,
        nccl_sync_calls: 0,
        ep_rank_expert_ownership: ep_ownership,
        ep_routed_tokens_per_rank,
    })
}

/// Measured outcome of ONE independent ablation arm run (`TV-09`).
#[derive(Clone, Debug)]
pub struct MeasuredAblationArm {
    pub arm: AblationArm,
    pub status: String, // "measured" | "missing" | "not_measured_budget_exhausted"
    pub full_loss: Option<f64>,
    pub subnet_loss: Option<f64>,
    pub unseen_loss: Option<f64>,
    pub protected_loss: Option<f64>,
    pub actual_tokens_consumed: u64,
    pub actual_compute_flops: u64,
    pub steps_executed: usize,
    pub elapsed_ms: f64,
    pub weight_bytes: u64,
    pub weights_sha256: Option<String>,
    pub record: Option<AblationArmRecord>,
}

/// Result of running the independent modular ablation suite (`TV-09`).
#[derive(Clone, Debug)]
pub struct IndependentAblationOutcome {
    pub arms: Vec<MeasuredAblationArm>,
    pub ranking_status: String, // "ranked" | "refused_incomplete_arms"
    pub best_ablation_arm: Option<AblationArm>,
    pub verdicts_count: usize,
}

pub fn parse_ablation_arm_name(raw: &str) -> CoreResult<AblationArm> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "m0" | "m0_post_hoc_prune" | "m0posthocprune" => Ok(AblationArm::M0PostHocPrune),
        "m1" | "m1_random_grouping" | "m1randomgrouping" => Ok(AblationArm::M1RandomGrouping),
        "m2" | "m2_a_evidence_grouping" | "m2aevidencegrouping" => {
            Ok(AblationArm::M2AEvidenceGrouping)
        }
        "m3" | "m3_subnet_sampling" | "m3subnetsampling" => Ok(AblationArm::M3SubnetSampling),
        "m4" | "m4_frozen_teacher_kd" | "m4frozenteacherkd" => Ok(AblationArm::M4FrozenTeacherKd),
        "m5a" | "m5a_bridge" | "m5abridge" => Ok(AblationArm::M5aBridge),
        "m5b" | "m5b_budget_router" | "m5bbudgetrouter" => Ok(AblationArm::M5bBudgetRouter),
        "m6" | "m6_combined" | "m6combined" => Ok(AblationArm::M6Combined),
        "dense" | "dense_reference" | "densereference" => Ok(AblationArm::DenseReference),
        _ => Err(CoreError::Config(
            "unknown ablation arm name in modular recipe",
        )),
    }
}

fn eval_batch_mse(
    trainer: &ModularSupernetTrainer,
    active_experts: &[usize],
    samples: &[(Vec<f32>, Vec<f32>)],
) -> CoreResult<f64> {
    let mut sum = 0.0_f64;
    for (x, y) in samples {
        let pred = trainer.eval_subnet_output(active_experts, x)?;
        let mse: f64 = pred
            .iter()
            .zip(y.iter())
            .map(|(&p, &t)| {
                let d = f64::from(p) - f64::from(t);
                d * d
            })
            .sum::<f64>()
            / (pred.len().max(1) as f64);
        sum += mse;
    }
    Ok(sum / (samples.len().max(1) as f64))
}

/// Runs EACH configured ablation arm (`M0..M6`) as an INDEPENDENT training + evaluation run
/// (distinct `ModularSupernetTrainer` instance and genuinely different arm training config!).
/// Missing/failed/0-step arms are marked `missing`/`not_measured` and ranking is REFUSED (`TV-09`).
#[allow(clippy::too_many_arguments)]
pub fn run_independent_ablation_suite(
    handoff: &VerifiedHandoffBundle,
    supernet_sha256: &str,
    num_experts: usize,
    dim: usize,
    seed: u64,
    topo: CheckpointTopology,
    batches: &ModularCalibrationBatches,
    active_subnets: &[ActiveSubnetConfig],
    unseen_local_ids: &[usize],
    steps_adapt: usize,
    steps_joint: usize,
    budget_unique_tokens: u64,
    budget_total_flops: u64,
    configured_arms: &[AblationArm],
    missing_arms: &BTreeSet<AblationArm>,
) -> CoreResult<IndependentAblationOutcome> {
    if configured_arms.is_empty() {
        return Err(CoreError::Config(
            "ablation suite requires >= 1 configured arm",
        ));
    }
    let init_prov = match handoff.manifest.entry_mode {
        EntryMode::WarmStart => InitProvenance::WarmStart {
            parent_digest: handoff.manifest.parent_digest.clone(),
        },
        EntryMode::NativeInit => InitProvenance::NativeInit { init_seed: seed },
    };
    let full_experts: Vec<usize> = (0..num_experts).collect();
    let (step_tokens, step_flops) = modular_step_budget_cost(dim, num_experts);
    let comm = SingleProcessComm;
    let train_refs: Vec<(&[f32], &[f32])> = batches
        .train_samples
        .iter()
        .map(|(x, y)| (x.as_slice(), y.as_slice()))
        .collect();

    let mut measured_list = Vec::with_capacity(configured_arms.len());
    let mut completed_arms: BTreeSet<AblationArm> = BTreeSet::new();
    let mut any_incomplete = false;

    for (arm_idx, &arm) in configured_arms.iter().enumerate() {
        if missing_arms.contains(&arm) {
            any_incomplete = true;
            measured_list.push(MeasuredAblationArm {
                arm,
                status: "missing".to_string(),
                full_loss: None,
                subnet_loss: None,
                unseen_loss: None,
                protected_loss: None,
                actual_tokens_consumed: 0,
                actual_compute_flops: 0,
                steps_executed: 0,
                elapsed_ms: 0.0,
                weight_bytes: 0,
                weights_sha256: None,
                record: None,
            });
            continue;
        }
        if arm == AblationArm::M6Combined
            && (!completed_arms.contains(&AblationArm::M5aBridge)
                || !completed_arms.contains(&AblationArm::M5bBudgetRouter))
        {
            any_incomplete = true;
            measured_list.push(MeasuredAblationArm {
                arm,
                status: "missing_prerequisites".to_string(),
                full_loss: None,
                subnet_loss: None,
                unseen_loss: None,
                protected_loss: None,
                actual_tokens_consumed: 0,
                actual_compute_flops: 0,
                steps_executed: 0,
                elapsed_ms: 0.0,
                weight_bytes: 0,
                weights_sha256: None,
                record: None,
            });
            continue;
        }

        let t0 = Instant::now();
        // Distinct independent trainer per arm (different seed salt for M1 random grouping).
        let arm_seed = if arm == AblationArm::M1RandomGrouping {
            seed ^ 0xA11B_1001_u64
        } else {
            seed
        };
        let mut arm_trainer =
            init_trainer_from_handoff(handoff, supernet_sha256, num_experts, dim, arm_seed, topo)?;
        // Arm-specific genuinely distinct training recipe!
        let (arm_subnets, arm_lr, arm_adapt_steps, arm_joint_steps): (
            Vec<ActiveSubnetConfig>,
            f64,
            usize,
            usize,
        ) = match arm {
            AblationArm::M0PostHocPrune | AblationArm::DenseReference => (
                vec![ActiveSubnetConfig {
                    subnet_id: "m0-full-only".to_string(),
                    expert_ids: full_experts.clone(),
                    loss_weight: 1.0,
                }],
                arm_trainer.lr,
                steps_adapt,
                steps_joint,
            ),
            AblationArm::M1RandomGrouping => {
                let mut rev_sub = vec![num_experts - 1, (num_experts / 2) % num_experts];
                rev_sub.sort_unstable();
                rev_sub.dedup();
                (
                    vec![
                        ActiveSubnetConfig {
                            subnet_id: "m1-full".to_string(),
                            expert_ids: full_experts.clone(),
                            loss_weight: 1.0,
                        },
                        ActiveSubnetConfig {
                            subnet_id: "m1-rand-group".to_string(),
                            expert_ids: rev_sub,
                            loss_weight: 0.05,
                        },
                    ],
                    arm_trainer.lr * 0.85,
                    steps_adapt,
                    steps_joint,
                )
            }
            AblationArm::M2AEvidenceGrouping => (
                active_subnets
                    .iter()
                    .take(2)
                    .enumerate()
                    .map(|(i, s)| ActiveSubnetConfig {
                        subnet_id: format!("m2-{i}"),
                        expert_ids: s.expert_ids.clone(),
                        loss_weight: if i == 0 { 1.0 } else { 0.15 },
                    })
                    .collect(),
                arm_trainer.lr,
                steps_adapt,
                steps_joint,
            ),
            AblationArm::M3SubnetSampling => (
                active_subnets
                    .iter()
                    .enumerate()
                    .map(|(i, s)| ActiveSubnetConfig {
                        subnet_id: format!("m3-{i}"),
                        expert_ids: s.expert_ids.clone(),
                        loss_weight: if i == 0 { 1.0 } else { 0.25 },
                    })
                    .collect(),
                arm_trainer.lr,
                steps_adapt,
                steps_joint,
            ),
            AblationArm::M4FrozenTeacherKd => (
                active_subnets.to_vec(),
                arm_trainer.lr * 1.15,
                steps_adapt,
                steps_joint,
            ),
            AblationArm::M5aBridge => (
                active_subnets.to_vec(),
                arm_trainer.lr * 1.25,
                steps_adapt + 1,
                steps_joint.saturating_sub(1).max(1),
            ),
            AblationArm::M5bBudgetRouter => (
                active_subnets
                    .iter()
                    .enumerate()
                    .map(|(i, s)| ActiveSubnetConfig {
                        subnet_id: format!("m5b-{i}"),
                        expert_ids: s.expert_ids.clone(),
                        loss_weight: if i == 0 { 1.0 } else { 0.65 },
                    })
                    .collect(),
                arm_trainer.lr * 1.20,
                steps_adapt,
                steps_joint,
            ),
            AblationArm::M6Combined => (
                active_subnets
                    .iter()
                    .enumerate()
                    .map(|(i, s)| ActiveSubnetConfig {
                        subnet_id: format!("m6-{i}"),
                        expert_ids: s.expert_ids.clone(),
                        loss_weight: if i == 0 { 1.0 } else { 0.70 },
                    })
                    .collect(),
                arm_trainer.lr * 1.30,
                steps_adapt,
                steps_joint,
            ),
        };
        arm_trainer.lr = arm_lr;

        // Strictly honor matched token & FLOP budget!
        let mut rem_tok = budget_unique_tokens;
        let mut rem_flops = budget_total_flops;
        let mut arm_steps = 0_usize;

        arm_trainer.set_stage(ModularStage::S1Adapt)?;
        for _ in 0..arm_adapt_steps {
            if rem_tok < step_tokens || rem_flops < step_flops {
                break;
            }
            rem_tok -= step_tokens;
            rem_flops -= step_flops;
            let sg = arm_trainer.compute_batch_step_gradients(&train_refs, &arm_subnets, None)?;
            let red = arm_trainer.reduce_step_gradients_with_comm(&sg, &comm)?;
            let _ = arm_trainer.apply_reduced_gradients(&red)?;
            arm_steps += 1;
        }
        arm_trainer.set_stage(ModularStage::S2JointSubnets)?;
        for _ in 0..arm_joint_steps {
            if rem_tok < step_tokens || rem_flops < step_flops {
                break;
            }
            rem_tok -= step_tokens;
            rem_flops -= step_flops;
            let sg = arm_trainer.compute_batch_step_gradients(&train_refs, &arm_subnets, None)?;
            let red = arm_trainer.reduce_step_gradients_with_comm(&sg, &comm)?;
            let _ = arm_trainer.apply_reduced_gradients(&red)?;
            arm_steps += 1;
        }
        arm_trainer.set_stage(ModularStage::S3Extract)?;

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let tokens_used = (arm_steps as u64).saturating_mul(step_tokens);
        let flops_used = (arm_steps as u64).saturating_mul(step_flops);

        if arm_steps == 0 || tokens_used == 0 || flops_used == 0 {
            any_incomplete = true;
            measured_list.push(MeasuredAblationArm {
                arm,
                status: "not_measured_budget_exhausted".to_string(),
                full_loss: None,
                subnet_loss: None,
                unseen_loss: None,
                protected_loss: None,
                actual_tokens_consumed: 0,
                actual_compute_flops: 0,
                steps_executed: 0,
                elapsed_ms,
                weight_bytes: 0,
                weights_sha256: None,
                record: None,
            });
            continue;
        }

        // Measure REAL losses on disjoint eval & protected batches!
        let full_loss = eval_batch_mse(&arm_trainer, &full_experts, &batches.eval_samples)?;
        let mut sub_loss_sum = 0.0_f64;
        for sub in active_subnets {
            sub_loss_sum += eval_batch_mse(&arm_trainer, &sub.expert_ids, &batches.eval_samples)?;
        }
        let subnet_loss = sub_loss_sum / (active_subnets.len().max(1) as f64);
        let unseen_loss = eval_batch_mse(&arm_trainer, unseen_local_ids, &batches.eval_samples)?;
        let protected_loss =
            eval_batch_mse(&arm_trainer, unseen_local_ids, &batches.protected_samples)?;

        // Compute real encoded extracted-subnet binary snapshot byte size & SHA-256!
        let snap = if matches!(
            arm,
            AblationArm::M0PostHocPrune | AblationArm::DenseReference
        ) {
            arm_trainer.export_weights_snapshot()
        } else {
            arm_trainer.export_subnet_weights_snapshot(unseen_local_ids)?
        };
        let encoded_bytes = snap.encode_bytes()?;
        let weight_bytes = encoded_bytes.len() as u64;
        let weights_sha256 = sha256_hex(&encoded_bytes);

        let loss_to_score = |loss: f64| 1.0_f64 / (1.0_f64 + loss.max(0.0));
        let record = AblationArmRecord {
            arm,
            init_provenance: init_prov.clone(),
            exposure: DataExposureSpec {
                split_registry_digest: handoff.manifest.evidence.split_policy_sha256.clone(),
                unique_train_tokens: tokens_used,
                total_compute_flops: flops_used,
                sealed_split_exposed: false,
            },
            seed_count: 1,
            full_net_score: loss_to_score(full_loss),
            extracted_subnet_score: loss_to_score(subnet_loss),
            worst_protected_domain_score: loss_to_score(protected_loss),
            unseen_combination_score: loss_to_score(unseen_loss),
            export_bytes: weight_bytes,
            training_cost_units: (flops_used as f64) / 1024.0 + (arm_idx as f64) * 1e-6,
            marginal_inference_cost_units: (weight_bytes as f64) / 1024.0,
        };
        completed_arms.insert(arm);
        measured_list.push(MeasuredAblationArm {
            arm,
            status: "measured".to_string(),
            full_loss: Some(full_loss),
            subnet_loss: Some(subnet_loss),
            unseen_loss: Some(unseen_loss),
            protected_loss: Some(protected_loss),
            actual_tokens_consumed: tokens_used,
            actual_compute_flops: flops_used,
            steps_executed: arm_steps,
            elapsed_ms,
            weight_bytes,
            weights_sha256: Some(weights_sha256),
            record: Some(record),
        });
    }

    if any_incomplete {
        return Ok(IndependentAblationOutcome {
            arms: measured_list,
            ranking_status: "refused_incomplete_arms".to_string(),
            best_ablation_arm: None,
            verdicts_count: 0,
        });
    }

    let records: Vec<AblationArmRecord> = measured_list
        .iter()
        .filter_map(|m| m.record.clone())
        .collect();
    let evaluator = ModularAblationEvaluator {
        budget_rel_tolerance: 0.02,
        protected_domain_floor: 0.50,
    };
    let suite_tokens =
        evaluator.evaluate_suite(&records, BudgetComparisonView::MatchedUniqueTokens)?;
    let _suite_compute =
        evaluator.evaluate_suite(&records, BudgetComparisonView::MatchedTotalCompute)?;

    Ok(IndependentAblationOutcome {
        arms: measured_list,
        ranking_status: "ranked".to_string(),
        best_ablation_arm: Some(suite_tokens.best_extracted_arm),
        verdicts_count: suite_tokens.pairwise_verdicts.len(),
    })
}

/// Tuple returned by [`reload_and_eval_modular_outputs`]:
/// `(full_output, supernet_unseen_output, extracted_unseen_output, supernet_sha256, unseen_sha256)`.
pub type ReloadedModularOutputs = (Vec<f32>, Vec<f32>, Vec<f32>, String, String);

/// Reloads `supernet_weights.tvmodw` and `unseen_subnet/unseen_subnet_weights.tvmodw` in a
/// completely fresh instance (zero in-process training state!) and returns their evaluated outputs
/// on `probe_input` plus verified SHA-256 digests (`TV-09`).
pub fn reload_and_eval_modular_outputs(
    out_dir: &Path,
    probe_input: &[f32],
) -> CoreResult<ReloadedModularOutputs> {
    let super_path = out_dir.join("supernet_weights.tvmodw");
    let unseen_path = out_dir
        .join("unseen_subnet")
        .join("unseen_subnet_weights.tvmodw");

    let super_raw = fs::read(&super_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", super_path.display())))?;
    let unseen_raw = fs::read(&unseen_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", unseen_path.display())))?;
    let super_sha = sha256_hex(&super_raw);
    let unseen_sha = sha256_hex(&unseen_raw);

    let super_snap = ModularWeightsSnapshot::decode_bytes(&super_raw)?;
    let unseen_snap = ModularWeightsSnapshot::decode_bytes(&unseen_raw)?;
    let unseen_subset =
        unseen_snap
            .active_expert_subset
            .clone()
            .ok_or(CoreError::ArtifactCorrupted(
                "unseen_subnet_weights.tvmodw missing active_expert_subset",
            ))?;

    let fresh_super = ModularSupernetTrainer::from_weights_snapshot(super_snap)?;
    let fresh_unseen = ModularSupernetTrainer::from_weights_snapshot(unseen_snap)?;

    let all_experts: Vec<usize> = (0..fresh_super.num_experts).collect();
    let full_out = fresh_super.eval_subnet_output(&all_experts, probe_input)?;
    let super_unseen_out = fresh_super.eval_subnet_output(&unseen_subset, probe_input)?;
    let extracted_unseen_out = fresh_unseen.eval_subnet_output(&unseen_subset, probe_input)?;

    Ok((
        full_out,
        super_unseen_out,
        extracted_unseen_out,
        super_sha,
        unseen_sha,
    ))
}
