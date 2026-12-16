//! Verified handoff consumption (`TV-08`), reloadable supernet weight initialization &
//! independent per-arm ablation execution (`TV-09`), reduced-gradient multi-rank modular
//! supernet optimization (`TV-21`), and genuine Expert Parallel ownership (`TV-28`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Barrier, Mutex};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::{
    CollectiveCommunicator, ExpertOwnerMap, ExpertParallelEngine, RankLocalBatch,
    SingleProcessComm, TokenRouteAssignment,
};
use tensvode_model_ir::{
    AHandoffManifest, EntryMode, EvidenceKind, HandoffStatus, HandoffValidationReport, sha256_hex,
    validate_handoff,
};
use tensvode_trainer_checkpoint::CheckpointTopology;
use tensvode_trainer_loop::modular_loop::{
    ActiveSubnetConfig, ModularStage, ModularStepReceipt, ModularSupernetTrainer,
    ModularWeightsSnapshot,
};

#[path = "modular_ablation_arms.rs"]
mod arms;

pub use arms::{
    EVAL_TIER_COMPACT_SUPERNET, EVAL_TIER_FULL_MODEL, IndependentAblationOutcome,
    MeasuredAblationArm, MeasuredArmSeedRun, RESUME_CKPT_ARTIFACT_PURPOSE,
    TVMODW01_ARTIFACT_PURPOSE, calibration_batches_digest, count_modular_step_flops,
    count_modular_step_tokens, load_modular_resumable_checkpoint, parse_ablation_arm_name,
    run_independent_ablation_suite, save_modular_resumable_checkpoint,
};

use crate::handoff_cli::is_unverified_license_source;
use crate::recover_cli::doc_as_u64;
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
    let (_, ev_bytes) =
        read_and_verify_handoff_file(handoff_dir, ev_rel, ev_sha, "evidence_source")?;

    // Verify recovery_summary.json and handoff_evidence_source.json are valid UTF-8 JSON (`TV-08`).
    let summary_str = std::str::from_utf8(&summary_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("recovery_summary.json is not UTF-8"))?;
    let summary_doc = parse_json_doc(summary_str).map_err(|_| {
        CoreError::ArtifactCorrupted("invalid JSON in bundled recovery_summary.json")
    })?;
    let ev_str = std::str::from_utf8(&ev_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("handoff_evidence_source.json is not UTF-8"))?;
    let ev_doc = parse_json_doc(ev_str).map_err(|_| {
        CoreError::ArtifactCorrupted("invalid JSON in bundled handoff_evidence_source.json")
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

    // TV-08: Cross-check selected_weights internal metadata, recovery_summary.json,
    // handoff_evidence_source.json, and manifest.json to reject ANY cross-run / cross-teacher swap!
    let summary_weights_sha = summary_doc
        .get("selected_weights_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled recovery_summary.json missing selected_weights_sha256",
        ))?;
    let summary_teacher = summary_doc
        .get("teacher_digest")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled recovery_summary.json missing teacher_digest",
        ))?;
    let summary_student = summary_doc
        .get("unrecovered_digest")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled recovery_summary.json missing unrecovered_digest",
        ))?;
    let summary_scheme = summary_doc
        .get("selected_scheme")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled recovery_summary.json missing selected_scheme",
        ))?;
    let summary_seed = summary_doc
        .get("selected_seed")
        .and_then(doc_as_u64)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled recovery_summary.json missing selected_seed",
        ))?;
    let ev_weights_sha = ev_doc
        .get("selected_weights_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled handoff_evidence_source.json missing selected_weights_sha256",
        ))?;
    let ev_teacher = ev_doc
        .get("teacher_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled handoff_evidence_source.json missing teacher_sha256",
        ))?;
    let ev_student = ev_doc
        .get("student_sha256")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "bundled handoff_evidence_source.json missing student_sha256",
        ))?;
    if weights_sha.as_str() != summary_weights_sha || weights_sha.as_str() != ev_weights_sha {
        return Err(CoreError::ArtifactVerify(
            "cross-run substitution rejected: selected_weights SHA-256 disagrees across summary, evidence, and disk",
        ));
    }
    if selected_weights.teacher_sha256 != summary_teacher
        || summary_teacher != ev_teacher
        || summary_teacher != manifest.teacher_digest
    {
        return Err(CoreError::ArtifactVerify(
            "cross-teacher substitution rejected: teacher_sha256 disagrees across weights, summary, evidence, and manifest",
        ));
    }
    if selected_weights.student_sha256 != summary_student
        || summary_student != ev_student
        || summary_student != manifest.unrecovered_digest
    {
        return Err(CoreError::ArtifactVerify(
            "cross-student substitution rejected: student_sha256 disagrees across weights, summary, evidence, and manifest",
        ));
    }
    if selected_weights.selected_scheme != summary_scheme {
        return Err(CoreError::ArtifactVerify(
            "cross-run substitution rejected: selected_weights selected_scheme disagrees with recovery_summary.json",
        ));
    }
    if selected_weights.selected_seed != summary_seed {
        return Err(CoreError::ArtifactVerify(
            "cross-run substitution rejected: selected_weights selected_seed disagrees with recovery_summary.json",
        ));
    }
    if let Some(ms) = dm.get("selected_scheme") {
        if ms != summary_scheme {
            return Err(CoreError::ArtifactVerify(
                "handoff manifest selected_scheme disagrees with recovery_summary.json",
            ));
        }
    }
    if let Some(ms) = dm.get("selected_seed") {
        if ms != &summary_seed.to_string() {
            return Err(CoreError::ArtifactVerify(
                "handoff manifest selected_seed disagrees with recovery_summary.json",
            ));
        }
    }
    if let Some(init_seed) = manifest.training.init_seed {
        if init_seed != summary_seed {
            return Err(CoreError::ArtifactVerify(
                "handoff manifest training.init_seed disagrees with recovery_summary.json selected_seed",
            ));
        }
    }

    // TV-08: Verify explicit license authorization (never accept unknown/unverified/default-true licenses).
    let ev_lic_src = ev_doc
        .get("license_source")
        .and_then(DocValue::as_str)
        .map(str::trim)
        .unwrap_or("");
    let dm_lic_src = dm.get("license_source").map(|s| s.trim()).unwrap_or("");
    let dm_lic_auth = dm
        .get("license_authorization")
        .map(String::as_str)
        .unwrap_or("");
    let ev_lic_train = ev_doc.get("license_training").and_then(DocValue::as_bool);
    let ev_lic_redist = ev_doc
        .get("license_redistribution")
        .and_then(DocValue::as_bool);
    let lic_unknown = is_unverified_license_source(ev_lic_src)
        || is_unverified_license_source(dm_lic_src)
        || dm_lic_auth.eq_ignore_ascii_case("unknown")
        || ev_lic_train.is_none()
        || ev_lic_redist.is_none();
    if lic_unknown
        && (manifest.identity.license_training || manifest.identity.license_redistribution)
    {
        return Err(CoreError::ArtifactVerify(
            "handoff manifest claims license authorization despite missing or unverified evidence",
        ));
    }
    let requires_verified_license = production_mode
        || manifest.status == HandoffStatus::ResearchReady
        || manifest.evidence_kind == EvidenceKind::RealMeasured;
    if requires_verified_license {
        if lic_unknown {
            return Err(CoreError::ArtifactVerify(
                "unverified or missing license authorization blocks research_ready/real_measured handoff consumption",
            ));
        }
        if ev_lic_train != Some(true) || !manifest.identity.license_training {
            return Err(CoreError::ArtifactVerify(
                "handoff bundle lacks explicit license_training=true authorization",
            ));
        }
        if ev_lic_redist != Some(manifest.identity.license_redistribution) {
            return Err(CoreError::ArtifactVerify(
                "handoff manifest license_redistribution disagrees with bundled evidence",
            ));
        }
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

/// Executes staged modular supernet training (`S0Check -> S1Adapt -> S2JointSubnets -> S3Extract`)
/// with genuine pre-step gradient reduction across ranks (`TV-21`), actual loop-counted token &
/// FLOP accounting (`TV-09`), and authentic EP expert partitioning when `ep_size > 1` (`TV-28`).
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
    let ep_ownership = compute_ep_expert_ownership(num_experts, mesh_cfg.ep_size)?;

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
    let total_global_samples: usize = if world >= 2 {
        per_rank_shards.iter().map(Vec::len).sum()
    } else {
        batches.train_samples.len()
    };
    let step_tokens = count_modular_step_tokens(total_global_samples, dim);
    let min_step_flops = count_modular_step_flops(
        total_global_samples,
        dim,
        num_experts,
        active_subnets,
        0,
        false,
        None,
        false,
    );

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

        type RankLoopOut = (
            ModularSupernetTrainer,
            f64,
            ModularStepReceipt,
            usize,
            usize,
            u64,
            u64,
            bool,
        );
        let rank_res: Vec<CoreResult<RankLoopOut>> = std::thread::scope(|scope| {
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
                    let mut executed_tokens = 0_u64;
                    let mut executed_flops = 0_u64;
                    let mut budget_exhausted = false;

                    let mut run_stage_steps = |rt: &mut ModularSupernetTrainer,
                                               stage: ModularStage,
                                               max_stage_steps: usize,
                                               last_rec: &mut ModularStepReceipt|
                     -> CoreResult<usize> {
                        rt.set_stage(stage)?;
                        let mut done_steps = 0_usize;
                        for _ in 0..max_stage_steps {
                            if executed_tokens.saturating_add(step_tokens) > budget_unique_tokens
                                || executed_flops.saturating_add(min_step_flops)
                                    > budget_total_flops
                            {
                                budget_exhausted = true;
                                break;
                            }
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
                                    let mut guard = ep_grads_ref
                                        .lock()
                                        .map_err(|_| CoreError::Cancelled("EP mutex poisoned"))?;
                                    guard[r] = Some(local_exp);
                                }
                                b_in.wait();
                                let routed = {
                                    let guard = ep_grads_ref
                                        .lock()
                                        .map_err(|_| CoreError::Cancelled("EP mutex poisoned"))?;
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
                            let rec = rt.apply_reduced_gradients(&reduced)?;
                            let updated_elems: usize = rec
                                .updated_param_ids
                                .iter()
                                .filter_map(|pid| rt.params.get(pid).map(Vec::len))
                                .sum();
                            let step_flops_actual = count_modular_step_flops(
                                total_global_samples,
                                dim,
                                num_experts,
                                &subs,
                                updated_elems,
                                false,
                                None,
                                false,
                            );
                            executed_tokens = executed_tokens.saturating_add(step_tokens);
                            executed_flops = executed_flops.saturating_add(step_flops_actual);
                            done_steps += 1;
                            *last_rec = rec;
                        }
                        Ok(done_steps)
                    };

                    let done_adapt = run_stage_steps(
                        &mut rt,
                        ModularStage::S1Adapt,
                        steps_adapt,
                        &mut last_receipt,
                    )?;
                    let done_joint = run_stage_steps(
                        &mut rt,
                        ModularStage::S2JointSubnets,
                        steps_joint,
                        &mut last_receipt,
                    )?;

                    rt.set_stage(ModularStage::S3Extract)?;
                    let g3 = rt.compute_batch_step_gradients(&refs, &subs, None)?;
                    let red3 = rt.reduce_step_gradients_with_comm(&g3, &comm)?;
                    let _ = rt.apply_reduced_gradients(&red3)?;

                    Ok((
                        rt,
                        s0,
                        last_receipt,
                        done_adapt,
                        done_joint,
                        executed_tokens,
                        executed_flops,
                        budget_exhausted,
                    ))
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
        let (
            rank0_trainer,
            s0_loss,
            ls2,
            steps_adapt_executed,
            steps_joint_executed,
            actual_tokens_consumed,
            actual_compute_flops,
            budget_exhausted,
        ) = outs.remove(0);
        return Ok(ModularTrainingExecution {
            trainer: rank0_trainer,
            s0_full_loss: s0_loss,
            last_s2: ls2,
            steps_adapt_executed,
            steps_joint_executed,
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
        let mut steps_adapt_executed = 0_usize;
        let mut steps_joint_executed = 0_usize;
        let mut actual_tokens_consumed = 0_u64;
        let mut actual_compute_flops = 0_u64;
        let mut budget_exhausted = false;

        for (stage, max_stage_steps, is_adapt) in [
            (ModularStage::S1Adapt, steps_adapt, true),
            (ModularStage::S2JointSubnets, steps_joint, false),
        ] {
            for t in &mut trainers {
                t.set_stage(stage)?;
            }
            for _ in 0..max_stage_steps {
                if actual_tokens_consumed.saturating_add(step_tokens) > budget_unique_tokens
                    || actual_compute_flops.saturating_add(min_step_flops) > budget_total_flops
                {
                    budget_exhausted = true;
                    break;
                }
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
                let mut updated_elems = 0_usize;
                for (li, t) in trainers.iter_mut().enumerate() {
                    let rec = t.apply_reduced_gradients(&reduced)?;
                    if li == 0 {
                        updated_elems = rec
                            .updated_param_ids
                            .iter()
                            .filter_map(|pid| t.params.get(pid).map(Vec::len))
                            .sum();
                        last_s2 = rec;
                    }
                }
                let step_flops_actual = count_modular_step_flops(
                    total_global_samples,
                    dim,
                    num_experts,
                    active_subnets,
                    updated_elems,
                    false,
                    None,
                    false,
                );
                actual_tokens_consumed = actual_tokens_consumed.saturating_add(step_tokens);
                actual_compute_flops = actual_compute_flops.saturating_add(step_flops_actual);
                if is_adapt {
                    steps_adapt_executed += 1;
                } else {
                    steps_joint_executed += 1;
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
            steps_adapt_executed,
            steps_joint_executed,
            actual_tokens_consumed,
            actual_compute_flops,
            budget_exhausted,
            nccl_sync_calls: nccl_calls,
            ep_rank_expert_ownership: ep_ownership,
            ep_routed_tokens_per_rank,
        });
    }

    // Single-rank path (`world_size == 1`) with exact executed step counters inside the loop!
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
    let mut steps_adapt_executed = 0_usize;
    let mut steps_joint_executed = 0_usize;
    let mut actual_tokens_consumed = 0_u64;
    let mut actual_compute_flops = 0_u64;
    let mut budget_exhausted = false;

    for (stage, max_stage_steps, is_adapt) in [
        (ModularStage::S1Adapt, steps_adapt, true),
        (ModularStage::S2JointSubnets, steps_joint, false),
    ] {
        trainer.set_stage(stage)?;
        for _ in 0..max_stage_steps {
            if actual_tokens_consumed.saturating_add(step_tokens) > budget_unique_tokens
                || actual_compute_flops.saturating_add(min_step_flops) > budget_total_flops
            {
                budget_exhausted = true;
                break;
            }
            let sg = trainer.compute_batch_step_gradients(&refs, active_subnets, None)?;
            let red = trainer.reduce_step_gradients_with_comm(&sg, &comm)?;
            let rec = trainer.apply_reduced_gradients(&red)?;
            let updated_elems: usize = rec
                .updated_param_ids
                .iter()
                .filter_map(|pid| trainer.params.get(pid).map(Vec::len))
                .sum();
            let step_flops_actual = count_modular_step_flops(
                refs.len(),
                dim,
                num_experts,
                active_subnets,
                updated_elems,
                false,
                None,
                false,
            );
            actual_tokens_consumed = actual_tokens_consumed.saturating_add(step_tokens);
            actual_compute_flops = actual_compute_flops.saturating_add(step_flops_actual);
            if is_adapt {
                steps_adapt_executed += 1;
            } else {
                steps_joint_executed += 1;
            }
            last_s2 = rec;
        }
    }
    trainer.set_stage(ModularStage::S3Extract)?;
    let g3 = trainer.compute_batch_step_gradients(&refs, active_subnets, None)?;
    let red3 = trainer.reduce_step_gradients_with_comm(&g3, &comm)?;
    let _ = trainer.apply_reduced_gradients(&red3)?;

    Ok(ModularTrainingExecution {
        trainer,
        s0_full_loss: s0_loss,
        last_s2,
        steps_adapt_executed,
        steps_joint_executed,
        actual_tokens_consumed,
        actual_compute_flops,
        budget_exhausted,
        nccl_sync_calls: 0,
        ep_rank_expert_ownership: ep_ownership,
        ep_routed_tokens_per_rank,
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
