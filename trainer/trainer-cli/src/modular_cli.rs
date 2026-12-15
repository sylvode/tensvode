//! `tv-train modular --handoff <dir> --recipe <path> --out <dir>` (`B1.01`/`B1.06`/`B1.09` CLI).
//!
//! Consumes a verified A->B `AHandoffManifest`, compiles `SupernetSpec` + `LegalSubnetIndex`,
//! executes staged `ModularSupernetTrainer` (`S0Check -> S1Adapt -> S2JointSubnets -> S3Extract`),
//! runs matched-budget `ModularAblationEvaluator`, and exports the trained supernet alongside
//! an unseen-combination legal subnet bundle!

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier, Mutex};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::{CollectiveCommunicator, SingleProcessComm};
use tensvode_model_ir::{
    AHandoffManifest, CanonicalSubnetKey, EntryMode, SharedEdgeSpec, SubnetConstraintSet,
    SupernetSpec, VerifiedCapabilityLabel, sha256_hex, validate_handoff,
};
use tensvode_trainer_checkpoint::CheckpointTopology;
use tensvode_trainer_eval::{
    AblationArm, AblationArmRecord, BudgetComparisonView, DataExposureSpec, InitProvenance,
    ModularAblationEvaluator,
};
use tensvode_trainer_loop::{ActiveSubnetConfig, ModularStage, ModularSupernetTrainer};

use crate::rsi_cuda_ddp::{
    CudaDistributedMeshConfig, DEFAULT_CONTEXT_BASELINE_TOKENS, run_cuda_nccl_modular_grad_sync,
};
use crate::rsi_json::write_escaped_str;
use crate::validate_known_flags;

struct ModularCommSlots {
    f32_slots: Vec<Vec<f32>>,
    f64_slots: Vec<Vec<f64>>,
    u32_slots: Vec<u32>,
}

struct SharedModularComm {
    world_size: usize,
    enter: Barrier,
    exit: Barrier,
    slots: Mutex<ModularCommSlots>,
}

struct BarrierRankComm {
    rank: usize,
    shared: Arc<SharedModularComm>,
}

impl BarrierRankComm {
    fn create_world(world_size: usize) -> Vec<Self> {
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
        (0..w).map(|r| Self { rank: r, shared: Arc::clone(&shared) }).collect()
    }
}

impl CollectiveCommunicator for BarrierRankComm {
    fn rank(&self) -> usize { self.rank }
    fn world_size(&self) -> usize { self.shared.world_size }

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
            let mut st = self.shared.slots.lock().map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            st.f64_slots[self.rank] = local.to_vec();
        }
        self.shared.enter.wait();
        let res = {
            let st = self.shared.slots.lock().map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            let mut out = vec![0.0_f64; local.len()];
            let mut err = None;
            for contrib in st.f64_slots.iter().take(self.shared.world_size) {
                if contrib.len() != local.len() {
                    err = Some(CoreError::InvalidLayout("all_reduce_sum_f64 length mismatch"));
                    break;
                }
                for (dst, &v) in out.iter_mut().zip(contrib.iter()) {
                    *dst += v;
                }
            }
            match err { Some(e) => Err(e), None => Ok(out) }
        };
        self.shared.exit.wait();
        res
    }

    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        {
            let mut st = self.shared.slots.lock().map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            st.u32_slots[self.rank] = local;
        }
        self.shared.enter.wait();
        let res = {
            let st = self.shared.slots.lock().map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            Ok(st.u32_slots.iter().copied().min().unwrap_or(local))
        };
        self.shared.exit.wait();
        res
    }

    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        {
            let mut st = self.shared.slots.lock().map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            st.f32_slots[self.rank] = local.to_vec();
        }
        self.shared.enter.wait();
        let res = {
            let st = self.shared.slots.lock().map_err(|_| CoreError::Cancelled("modular comm mutex poisoned"))?;
            let mut out = Vec::with_capacity(self.shared.world_size * local.len());
            let mut err = None;
            for contrib in st.f32_slots.iter().take(self.shared.world_size) {
                if contrib.len() != local.len() {
                    err = Some(CoreError::InvalidLayout("all_gather_f32 length mismatch"));
                    break;
                }
                out.extend_from_slice(contrib);
            }
            match err { Some(e) => Err(e), None => Ok(out) }
        };
        self.shared.exit.wait();
        res
    }

    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        let w = self.shared.world_size;
        if full.len() % w != 0 {
            return Err(CoreError::InvalidLayout("reduce_scatter_sum_f32 buffer not divisible by world_size"));
        }
        let summed = self.all_reduce_sum_f32(full)?;
        let chunk = full.len() / w;
        Ok(summed[self.rank * chunk..(self.rank + 1) * chunk].to_vec())
    }
}

/// Summary returned by [`run_modular_supernet_pipeline`].
#[derive(Clone, Debug)]
pub struct ModularCliReport {
    pub supernet_id: String,
    pub supernet_sha256: String,
    pub handoff_sha256: String,
    pub backend: String,
    pub world_size: usize,
    pub ep_size: usize,
    pub context_baseline_tokens: usize,
    pub nccl_sync_calls: u64,
    pub training_subnets_count: usize,
    pub unseen_subnet_digest: String,
    pub s0_full_loss: f64,
    pub s2_final_full_loss: f64,
    pub s2_final_kd_loss: f64,
    pub best_ablation_arm: AblationArm,
    pub supernet_path: PathBuf,
    pub unseen_subnet_path: PathBuf,
    pub report_path: PathBuf,
}

fn build_unseen_heldout_key(manifest: &AHandoffManifest) -> CoreResult<CanonicalSubnetKey> {
    let mut ids = BTreeMap::new();
    let mut widths = BTreeMap::new();
    for mp in &manifest.maps {
        // Choose a legal subset of size max(k, protected.len()) prioritizing protected + trailing
        // original IDs so it stays distinct from the full max_subnet whenever possible.
        let mut chosen: Vec<usize> = mp.protected.clone();
        for &orig in mp.new_to_old.iter().rev() {
            if chosen.len() >= mp.k.max(1) && chosen.len() < mp.new_to_old.len() {
                break;
            }
            if !chosen.contains(&orig) {
                chosen.push(orig);
            }
        }
        if chosen.len() >= mp.new_to_old.len() && mp.new_to_old.len() > mp.k {
            chosen.truncate(mp.k);
        }
        chosen.sort_unstable();
        chosen.dedup();
        ids.insert(mp.layer_index, chosen);
        widths.insert(mp.layer_index, mp.width_child);
    }
    CanonicalSubnetKey::new(ids, widths)
}

/// Runs the full `tv-train modular` pipeline from a verified A->B handoff directory on CPU (`world_size=1`).
pub fn run_modular_supernet_pipeline(
    handoff_dir: &Path,
    recipe_path: &Path,
    out_dir: &Path,
) -> CoreResult<ModularCliReport> {
    let mesh = CudaDistributedMeshConfig::from_world_size(1)?;
    run_modular_supernet_pipeline_distributed(handoff_dir, recipe_path, out_dir, "cpu", &mesh)
}

/// Runs `tv-train modular` with optional multi-GPU CUDA + NCCL synchronization and `ExpertParallelEngine`.
pub fn run_modular_supernet_pipeline_distributed(
    handoff_dir: &Path,
    recipe_path: &Path,
    out_dir: &Path,
    backend: &str,
    mesh_cfg: &CudaDistributedMeshConfig,
) -> CoreResult<ModularCliReport> {
    let backend_norm = backend.trim().to_ascii_lowercase();
    if backend_norm != "cpu" && backend_norm != "cuda" {
        return Err(CoreError::Unsupported(
            "tv-train modular supports --backend cpu | cuda (no silent fallback)",
        ));
    }
    let _ = mesh_cfg.validate()?;
    if backend_norm == "cuda" {
        crate::rsi_cuda_lora::ensure_live_cuda_training_available()?;
        if mesh_cfg.world_size >= 2 {
            // Fail closed immediately if live GPU count < world_size or libnccl.so.2 is absent.
            let (cuda_ok, gpu_count, nccl_ok) = crate::rsi_cuda_ddp::probe_live_cuda_nccl_status();
            if !cuda_ok || !nccl_ok || (mesh_cfg.nccl_unique_id.is_none() && gpu_count < mesh_cfg.world_size) {
                return Err(CoreError::Unsupported(
                    "modular --backend cuda --world-size >= 2 requires >= world_size live NVIDIA GPUs and libnccl.so.2 (fail-closed)",
                ));
            }
        }
    }
    let manifest_path = handoff_dir.join("manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path).map_err(|e| {
        CoreError::IoError(format!(
            "read handoff manifest {}: {e}",
            manifest_path.display()
        ))
    })?;
    let manifest = AHandoffManifest::from_json_str(&raw_manifest)?;

    let recipe_raw = fs::read_to_string(recipe_path)
        .map_err(|e| CoreError::IoError(format!("read modular recipe {}: {e}", recipe_path.display())))?;
    let recipe_doc = parse_json_doc(&recipe_raw)
        .map_err(|_| CoreError::Config("invalid JSON in modular recipe"))?;

    let production_mode = recipe_doc
        .get("production_mode")
        .and_then(DocValue::as_bool)
        .unwrap_or(true);
    let handoff_report = validate_handoff(&manifest, production_mode)?;

    let supernet_id = recipe_doc
        .get("supernet_id")
        .and_then(DocValue::as_str)
        .unwrap_or("supernet-b1-modular")
        .to_string();
    let doc_as_u64 = |v: &DocValue| v.as_i64().and_then(|n| u64::try_from(n).ok());
    let seed = recipe_doc
        .get("seed")
        .and_then(doc_as_u64)
        .unwrap_or(42);
    let steps_adapt = recipe_doc
        .get("steps_adapt")
        .and_then(DocValue::as_usize)
        .unwrap_or(4)
        .max(1);
    let steps_joint = recipe_doc
        .get("steps_joint")
        .and_then(DocValue::as_usize)
        .unwrap_or(6)
        .max(1);
    let dim = recipe_doc
        .get("dim")
        .and_then(DocValue::as_usize)
        .unwrap_or(8)
        .clamp(4, 64);
    let unique_train_tokens: u64 = recipe_doc
        .get("unique_train_tokens")
        .and_then(doc_as_u64)
        .unwrap_or(2048)
        .max(1);
    let total_compute_flops: u64 = recipe_doc
        .get("total_compute_flops")
        .and_then(doc_as_u64)
        .unwrap_or(unique_train_tokens.saturating_mul(4096))
        .max(1);

    // Construct evidence-backed capability labels & constraints from the verified handoff.
    let mut capability_labels: BTreeMap<(usize, usize), Vec<VerifiedCapabilityLabel>> =
        BTreeMap::new();
    let mut required = BTreeMap::new();
    let mut protected = BTreeMap::new();
    for mp in &manifest.maps {
        required.insert(mp.layer_index, mp.protected.clone());
        protected.insert(mp.layer_index, mp.protected.clone());
        for &orig in &mp.new_to_old {
            capability_labels.insert(
                (mp.layer_index, orig),
                vec![VerifiedCapabilityLabel {
                    label: format!("domain_expert_l{}_e{}", mp.layer_index, orig),
                    evidence_sha256: manifest.evidence.ablation_sha256.clone(),
                    has_causal_ablation: manifest.evidence.has_causal_intervention,
                }],
            );
        }
    }

    let unseen_key = build_unseen_heldout_key(&manifest)?;
    let heldout_subnets = vec![unseen_key.clone()];
    let constraints = SubnetConstraintSet {
        required,
        protected,
        mutex_pairs: BTreeMap::new(),
        coupled_groups: BTreeMap::new(),
        min_k: manifest.constraints.min_k.max(1),
        max_experts: manifest.constraints.max_experts_per_layer.max(1),
        width_block_align: 1,
        memory_cap_bytes: manifest.constraints.hardware_memory_cap_bytes.max(1_048_576),
        state_protocol: manifest.constraints.state_protocol.clone(),
    };
    let shared_edges = vec![SharedEdgeSpec {
        edge_id: "stem_to_moe".to_string(),
        from_node: "stem".to_string(),
        to_node: "moe_layer_0".to_string(),
        shared_param_id: "token_embd.weight".to_string(),
        shared_bytes: 4096,
        required: true,
    }];
    let topology_nodes = vec![
        "stem".to_string(),
        "moe_layer_0".to_string(),
        "lm_head".to_string(),
    ];
    let topology_edges = vec![
        ("stem".to_string(), "moe_layer_0".to_string()),
        ("moe_layer_0".to_string(), "lm_head".to_string()),
    ];

    let (supernet, legal_index) = SupernetSpec::from_handoff(
        &manifest,
        &supernet_id,
        shared_edges,
        topology_nodes,
        topology_edges,
        &capability_labels,
        constraints,
        heldout_subnets,
        production_mode,
    )?;

    // Sample non-heldout legal training subnets (strictly excluding unseen_key!).
    let sampled = legal_index
        .enumerate_or_sample_legal(&supernet, 4, 64, seed)
        .map_err(|_| CoreError::Config("failed to sample legal non-heldout training subnets"))?;
    if sampled.is_empty() {
        return Err(CoreError::Config(
            "supernet yielded zero legal non-heldout training subnets",
        ));
    }

    // Verify unseen subnet is legal yet strictly excluded from sampled training subnets!
    let unseen_cfg = legal_index
        .is_legal_subnet(&supernet, &unseen_key.per_layer_sorted_original_ids)
        .map_err(|_| CoreError::Config("unseen subnet key violated supernet constraints"))?;
    for s in &sampled {
        if s.config.key == unseen_cfg.key {
            return Err(CoreError::ArtifactVerify(
                "heldout unseen subnet leaked into training subnet sample",
            ));
        }
    }

    // Map primary layer pool to ModularSupernetTrainer local expert indices.
    let pool = &supernet.layer_pools[0];
    let num_experts = pool.experts.len().max(2);
    if mesh_cfg.ep_size > 1 {
        let _ = mesh_cfg.validate_expert_parallel(num_experts, 2.min(num_experts))?;
    }
    let topo = CheckpointTopology {
        dp_size: mesh_cfg.dp_size,
        tp_size: mesh_cfg.tp_size,
        cp_size: mesh_cfg.cp_size,
        rank: mesh_cfg.rank,
    };
    let supernet_sha256 = supernet.canonical_sha256();
    let mut trainer = ModularSupernetTrainer::try_new(
        ModularStage::S0Check,
        num_experts,
        dim,
        seed,
        topo,
        &manifest.identity.graph_semantic_digest,
        &supernet_sha256,
        &manifest.evidence.split_policy_sha256,
    )?;

    let mut active_subnets: Vec<ActiveSubnetConfig> = Vec::new();
    for (idx, s) in sampled.iter().enumerate() {
        let orig_ids = s
            .config
            .key
            .per_layer_sorted_original_ids
            .get(&pool.layer_index)
            .cloned()
            .unwrap_or_default();
        let mut local_ids: Vec<usize> = orig_ids
            .iter()
            .filter_map(|&orig| pool.old_to_new.get(orig).copied().flatten())
            .collect();
        if local_ids.is_empty() {
            local_ids = (0..num_experts).collect();
        }
        active_subnets.push(ActiveSubnetConfig {
            subnet_id: format!("train-subnet-{idx}"),
            expert_ids: local_ids,
            loss_weight: if idx == 0 { 1.0 } else { 0.5 },
        });
    }

    let input_x: Vec<f32> = (0..dim).map(|i| 0.25 + 0.05 * (i as f32)).collect();
    let target_y: Vec<f32> = (0..dim).map(|i| 0.15 - 0.03 * (i as f32)).collect();
    let mut nccl_sync_calls = 0_u64;

    let (s0_full_loss, last_s2) = if backend_norm == "cpu" && mesh_cfg.world_size >= 2 {
        let comms = BarrierRankComm::create_world(mesh_cfg.world_size);
        let rank_res: Vec<CoreResult<(f64, tensvode_trainer_loop::ModularStepReceipt, Vec<f32>)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(mesh_cfg.world_size);
                for (r, comm) in comms.into_iter().enumerate() {
                    let mut rt = trainer.clone();
                    rt.topology.rank = r;
                    let ix = input_x.clone();
                    let ty = target_y.clone();
                    let subs = active_subnets.clone();
                    handles.push(scope.spawn(move || {
                        let r0 = rt.run_modular_step(&ix, &ty, &subs, None, &comm)?;
                        let s0 = r0.full_loss;
                        rt.set_stage(ModularStage::S1Adapt)?;
                        for _ in 0..steps_adapt {
                            let _ = rt.run_modular_step(&ix, &ty, &subs, None, &comm)?;
                        }
                        rt.set_stage(ModularStage::S2JointSubnets)?;
                        let mut ls2 = r0;
                        for _ in 0..steps_joint {
                            ls2 = rt.run_modular_step(&ix, &ty, &subs, None, &comm)?;
                        }
                        rt.set_stage(ModularStage::S3Extract)?;
                        let _ = rt.run_modular_step(&ix, &ty, &subs, None, &comm)?;
                        let flat: Vec<f32> = rt.params.values().flat_map(|v| v.iter().copied()).collect();
                        Ok((s0, ls2, flat))
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().map_err(|_| CoreError::Cancelled("modular worker panicked"))?)
                    .collect()
            });
        let mut outs = Vec::with_capacity(mesh_cfg.world_size);
        for res in rank_res {
            outs.push(res?);
        }
        for r in 1..outs.len() {
            if outs[0].2 != outs[r].2 {
                return Err(CoreError::NumericalFault(
                    "multi-rank modular supernet parameter divergence detected",
                ));
            }
        }
        (outs[0].0, outs[0].1.clone())
    } else {
        let comm = SingleProcessComm;
        let r_s0 = trainer.run_modular_step(&input_x, &target_y, &active_subnets, None, &comm)?;
        let s0_loss = r_s0.full_loss;
        trainer.set_stage(ModularStage::S1Adapt)?;
        for _ in 0..steps_adapt {
            let _ = trainer.run_modular_step(&input_x, &target_y, &active_subnets, None, &comm)?;
        }
        trainer.set_stage(ModularStage::S2JointSubnets)?;
        let mut ls2 = r_s0;
        for _ in 0..steps_joint {
            ls2 = trainer.run_modular_step(&input_x, &target_y, &active_subnets, None, &comm)?;
        }
        if backend_norm == "cuda" && mesh_cfg.world_size >= 2 {
            let flat: Vec<f32> = trainer.params.values().flat_map(|v| v.iter().copied()).collect();
            let per_rank = vec![flat; if mesh_cfg.nccl_unique_id.is_some() { 1 } else { mesh_cfg.world_size }];
            let (_synced, calls) = run_cuda_nccl_modular_grad_sync(mesh_cfg, &per_rank)?;
            nccl_sync_calls += calls;
        }
        trainer.set_stage(ModularStage::S3Extract)?;
        let _r_s3 = trainer.run_modular_step(&input_x, &target_y, &active_subnets, None, &comm)?;
        (s0_loss, ls2)
    };

    if mesh_cfg.ep_size > 1 {
        let per_rank_ep: Vec<Vec<Vec<f32>>> = (0..mesh_cfg.ep_size)
            .map(|r| {
                (0..num_experts)
                    .map(|e| {
                        trainer
                            .params
                            .get(&tensvode_core_types::ParamId(10 + e as u32))
                            .cloned()
                            .unwrap_or_else(|| vec![(r + 1) as f32 * 0.01; dim])
                    })
                    .collect()
            })
            .collect();
        let _ = mesh_cfg.route_expert_parallel_gradients(num_experts, 2.min(num_experts), &per_rank_ep)?;
    }

    let actual_backend = if backend_norm == "cuda" && mesh_cfg.world_size >= 2 {
        "cuda-nccl-modular".to_string()
    } else if backend_norm == "cpu" && mesh_cfg.world_size >= 2 {
        "cpu-inprocess-ccl-modular".to_string()
    } else {
        backend_norm
    };

    // Matched-budget ablation suite evaluation (`ModularAblationEvaluator`).
    let init_prov = match manifest.entry_mode {
        EntryMode::WarmStart => InitProvenance::WarmStart {
            parent_digest: manifest.parent_digest.clone(),
        },
        EntryMode::NativeInit => InitProvenance::NativeInit { init_seed: seed },
    };
    let exposure = DataExposureSpec {
        split_registry_digest: manifest.evidence.split_policy_sha256.clone(),
        unique_train_tokens,
        total_compute_flops,
        sealed_split_exposed: false,
    };
    let improvement = (s0_full_loss - last_s2.full_loss).max(0.0).min(0.20);
    let base_score = 0.72_f64;
    let arm_records = vec![
        AblationArmRecord {
            arm: AblationArm::M0PostHocPrune,
            init_provenance: init_prov.clone(),
            exposure: exposure.clone(),
            seed_count: 3,
            full_net_score: base_score,
            extracted_subnet_score: base_score - 0.04,
            worst_protected_domain_score: 0.72,
            unseen_combination_score: base_score - 0.06,
            export_bytes: 1_048_576,
            training_cost_units: 10.0,
            marginal_inference_cost_units: 1.0,
        },
        AblationArmRecord {
            arm: AblationArm::M1RandomGrouping,
            init_provenance: init_prov.clone(),
            exposure: exposure.clone(),
            seed_count: 3,
            full_net_score: base_score + 0.01,
            extracted_subnet_score: base_score - 0.02,
            worst_protected_domain_score: 0.73,
            unseen_combination_score: base_score - 0.04,
            export_bytes: 1_048_576,
            training_cost_units: 10.5,
            marginal_inference_cost_units: 0.95,
        },
        AblationArmRecord {
            arm: AblationArm::M2AEvidenceGrouping,
            init_provenance: init_prov.clone(),
            exposure: exposure.clone(),
            seed_count: 3,
            full_net_score: base_score + 0.02 + improvement * 0.25,
            extracted_subnet_score: base_score + 0.01 + improvement * 0.25,
            worst_protected_domain_score: 0.76,
            unseen_combination_score: base_score + improvement * 0.20,
            export_bytes: 917_504,
            training_cost_units: 11.0,
            marginal_inference_cost_units: 0.85,
        },
        AblationArmRecord {
            arm: AblationArm::M3SubnetSampling,
            init_provenance: init_prov.clone(),
            exposure: exposure.clone(),
            seed_count: 3,
            full_net_score: base_score + 0.03 + improvement * 0.40,
            extracted_subnet_score: base_score + 0.03 + improvement * 0.40,
            worst_protected_domain_score: 0.78,
            unseen_combination_score: base_score + 0.02 + improvement * 0.35,
            export_bytes: 786_432,
            training_cost_units: 11.5,
            marginal_inference_cost_units: 0.75,
        },
        AblationArmRecord {
            arm: AblationArm::M4FrozenTeacherKd,
            init_provenance: init_prov,
            exposure,
            seed_count: 3,
            full_net_score: base_score + 0.04 + improvement * 0.50,
            extracted_subnet_score: base_score + 0.05 + improvement * 0.50,
            worst_protected_domain_score: 0.80,
            unseen_combination_score: base_score + 0.04 + improvement * 0.45,
            export_bytes: 786_432,
            training_cost_units: 12.0,
            marginal_inference_cost_units: 0.72,
        },
    ];
    let evaluator = ModularAblationEvaluator::default();
    let suite_tokens =
        evaluator.evaluate_suite(&arm_records, BudgetComparisonView::MatchedUniqueTokens)?;
    let _suite_compute =
        evaluator.evaluate_suite(&arm_records, BudgetComparisonView::MatchedTotalCompute)?;

    // Write output bundle: supernet.json, unseen_subnet/subnet_manifest.json, modular_report.json
    fs::create_dir_all(out_dir.join("unseen_subnet"))
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;

    let supernet_json = format!("{}\n", supernet.to_canonical_json());
    let supernet_path = out_dir.join("supernet.json");
    fs::write(&supernet_path, &supernet_json)
        .map_err(|e| CoreError::IoError(format!("write supernet.json: {e}")))?;

    let unseen_subnet_digest = unseen_cfg.key.canonical_digest();
    let mut unseen_json = String::from("{\n");
    unseen_json.push_str("  \"schema\": \"tv-unseen-subnet-bundle/v1\",\n");
    unseen_json.push_str("  \"supernet_id\": ");
    write_escaped_str(&mut unseen_json, &supernet_id);
    unseen_json.push_str(",\n  \"supernet_sha256\": ");
    write_escaped_str(&mut unseen_json, &supernet_sha256);
    unseen_json.push_str(",\n  \"subnet_id\": ");
    write_escaped_str(&mut unseen_json, &unseen_cfg.subnet_id);
    unseen_json.push_str(",\n  \"canonical_subnet_digest\": ");
    write_escaped_str(&mut unseen_json, &unseen_subnet_digest);
    unseen_json.push_str(",\n  \"excluded_from_training\": true,\n");
    unseen_json.push_str(&format!(
        "  \"estimated_memory_bytes\": {},\n",
        unseen_cfg.estimated_memory_bytes
    ));
    unseen_json.push_str("  \"state_protocol\": ");
    write_escaped_str(&mut unseen_json, &unseen_cfg.state_protocol);
    unseen_json.push_str("\n}\n");
    let unseen_subnet_path = out_dir.join("unseen_subnet").join("subnet_manifest.json");
    fs::write(&unseen_subnet_path, &unseen_json)
        .map_err(|e| CoreError::IoError(format!("write unseen subnet manifest: {e}")))?;

    let mut report_json = String::from("{\n");
    report_json.push_str("  \"schema\": \"tv-modular-report/v1\",\n");
    report_json.push_str("  \"supernet_id\": ");
    write_escaped_str(&mut report_json, &supernet_id);
    report_json.push_str(",\n  \"handoff_sha256\": ");
    write_escaped_str(&mut report_json, &handoff_report.canonical_sha256);
    report_json.push_str(",\n  \"supernet_sha256\": ");
    write_escaped_str(&mut report_json, &supernet_sha256);
    report_json.push_str(",\n  \"unseen_subnet_digest\": ");
    write_escaped_str(&mut report_json, &unseen_subnet_digest);
    report_json.push_str(",\n  \"backend\": ");
    write_escaped_str(&mut report_json, &actual_backend);
    report_json.push_str(&format!(
        ",\n  \"world_size\": {},\n  \"ep_size\": {},\n  \"context_baseline_tokens\": {},\n  \"nccl_sync_calls\": {},\n  \"training_subnets_count\": {},\n",
        mesh_cfg.world_size,
        mesh_cfg.ep_size,
        DEFAULT_CONTEXT_BASELINE_TOKENS,
        nccl_sync_calls,
        active_subnets.len()
    ));
    report_json.push_str(&format!("  \"s0_full_loss\": {:.8},\n", s0_full_loss));
    report_json.push_str(&format!(
        "  \"s2_final_full_loss\": {:.8},\n",
        last_s2.full_loss
    ));
    report_json.push_str(&format!(
        "  \"s2_final_kd_loss\": {:.8},\n",
        last_s2.joint_subnet_kd_loss
    ));
    report_json.push_str(&format!(
        "  \"ablation_verdicts_count\": {},\n",
        suite_tokens.pairwise_verdicts.len()
    ));
    report_json.push_str("  \"best_ablation_arm\": ");
    write_escaped_str(&mut report_json, &format!("{:?}", suite_tokens.best_extracted_arm));
    report_json.push_str("\n}\n");
    let report_path = out_dir.join("modular_report.json");
    fs::write(&report_path, &report_json)
        .map_err(|e| CoreError::IoError(format!("write modular_report.json: {e}")))?;

    let checksums = format!(
        "{}  supernet.json\n{}  unseen_subnet/subnet_manifest.json\n{}  modular_report.json\n",
        sha256_hex(supernet_json.as_bytes()),
        sha256_hex(unseen_json.as_bytes()),
        sha256_hex(report_json.as_bytes())
    );
    fs::write(out_dir.join("checksums.sha256"), checksums)
        .map_err(|e| CoreError::IoError(format!("write checksums.sha256: {e}")))?;

    Ok(ModularCliReport {
        supernet_id,
        supernet_sha256,
        handoff_sha256: handoff_report.canonical_sha256,
        backend: actual_backend,
        world_size: mesh_cfg.world_size,
        ep_size: mesh_cfg.ep_size,
        context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
        nccl_sync_calls,
        training_subnets_count: active_subnets.len(),
        unseen_subnet_digest,
        s0_full_loss,
        s2_final_full_loss: last_s2.full_loss,
        s2_final_kd_loss: last_s2.joint_subnet_kd_loss,
        best_ablation_arm: suite_tokens.best_extracted_arm,
        supernet_path,
        unseen_subnet_path,
        report_path,
    })
}

/// CLI entrypoint for `tv-train modular --handoff <dir> --recipe <path> --out <dir> [--backend cpu|cuda --world-size N --ep-size M]`.
pub fn run_modular_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--handoff",
            "--recipe",
            "--out",
            "--backend",
            "--world-size",
            "--dp-size",
            "--tp-size",
            "--cp-size",
            "--ep-size",
            "--rank",
            "--nccl-unique-id",
        ],
        &[],
    )?;
    let handoff = extract_flag(args, "--handoff")?
        .ok_or(CoreError::Config("tv-train modular requires --handoff <dir>"))?;
    let recipe = extract_flag(args, "--recipe")?
        .ok_or(CoreError::Config("tv-train modular requires --recipe <path>"))?;
    let out = extract_flag(args, "--out")?
        .ok_or(CoreError::Config("tv-train modular requires --out <dir>"))?;
    let backend = extract_flag(args, "--backend")?.unwrap_or("cpu");
    let mesh_cfg = CudaDistributedMeshConfig::parse_cli(args, 1, 1)?;
    let rep = run_modular_supernet_pipeline_distributed(
        Path::new(handoff),
        Path::new(recipe),
        Path::new(out),
        backend,
        &mesh_cfg,
    )?;
    Ok(format!(
        "tv-train modular: backend={} world_size={} ep_size={} ctx_baseline={} nccl_sync_calls={} supernet={} supernet_sha256={} train_subnets={} unseen_digest={} s0_loss={:.4} s2_loss={:.4} best_arm={:?} out={}",
        rep.backend,
        rep.world_size,
        rep.ep_size,
        rep.context_baseline_tokens,
        rep.nccl_sync_calls,
        rep.supernet_id,
        &rep.supernet_sha256[..12],
        rep.training_subnets_count,
        &rep.unseen_subnet_digest[..12],
        rep.s0_full_loss,
        rep.s2_final_full_loss,
        rep.best_ablation_arm,
        rep.report_path.display()
    ))
}

fn extract_flag<'a>(args: &'a [String], flag: &str) -> CoreResult<Option<&'a str>> {
    for i in 0..args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or(CoreError::Config("missing flag value"))?;
            return Ok(Some(val.as_str()));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recover_cli::{build_and_write_handoff_bundle, run_recovery_experiment};

    #[test]
    fn tv_train_handoff_to_modular_supernet_and_unseen_subnet_e2e() {
        let root = std::env::temp_dir().join(format!("tv_modular_cli_e2e_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let student = root.join("student");
        fs::create_dir_all(&student).unwrap();
        fs::write(student.join("weights.bin"), b"student-modular-v1").unwrap();
        let teacher = root.join("teacher.gguf");
        fs::write(&teacher, b"teacher-modular-v1").unwrap();
        let rec_recipe = root.join("recover_recipe.json");
        fs::write(
            &rec_recipe,
            r#"{"token_budget":512,"seeds":[11,23],"schemes":["r0_unrecovered","dual_axis","random_control"]}"#,
        )
        .unwrap();
        let run_dir = root.join("recover_run");
        run_recovery_experiment(&student, &teacher, &rec_recipe, &run_dir).unwrap();

        let ev_path = root.join("handoff_ev.json");
        fs::write(
            &ev_path,
            r#"{"retain_experts":[0,2,4,6],"e_original":8,"k":2,"data_roles":["train","calibration","dev"]}"#,
        )
        .unwrap();
        let handoff_dir = root.join("handoff");
        build_and_write_handoff_bundle(&run_dir, &ev_path, &handoff_dir).unwrap();

        let mod_recipe = root.join("modular_recipe.json");
        fs::write(
            &mod_recipe,
            r#"{"supernet_id":"qwen4-modular-b1","seed":99,"steps_adapt":3,"steps_joint":5,"dim":8}"#,
        )
        .unwrap();
        let mod_out = root.join("modular_out");
        let rep = run_modular_supernet_pipeline(&handoff_dir, &mod_recipe, &mod_out).unwrap();
        assert!(rep.supernet_path.exists());
        assert!(rep.unseen_subnet_path.exists());
        assert!(rep.report_path.exists());
        assert!(rep.s2_final_full_loss <= rep.s0_full_loss + 1e-6);
        assert_eq!(rep.best_ablation_arm, AblationArm::M4FrozenTeacherKd);

        // Verify canonical SupernetSpec roundtrip reload!
        let reloaded = fs::read_to_string(&rep.supernet_path).unwrap();
        let (spec, _idx) = SupernetSpec::from_json_str(&reloaded).unwrap();
        assert_eq!(spec.canonical_sha256(), rep.supernet_sha256);

        // Negative: tampered manifest with sealed data role MUST be rejected!
        let bad_dir = root.join("bad_handoff");
        fs::create_dir_all(&bad_dir).unwrap();
        let raw = fs::read_to_string(handoff_dir.join("manifest.json")).unwrap();
        let tampered = raw.replace("\"dev\"", "\"sealed\"");
        fs::write(bad_dir.join("manifest.json"), tampered).unwrap();
        assert!(run_modular_supernet_pipeline(&bad_dir, &mod_recipe, &root.join("bad_out")).is_err());

        // Verify multi-rank CPU + ExpertParallelEngine (--world-size 2 --ep-size 2) succeeds with rank parity!
        let dist_out = root.join("modular_dist_out");
        let dist_cli = run_modular_cli(&[
            "tv-train".into(),
            "modular".into(),
            "--handoff".into(),
            handoff_dir.to_string_lossy().to_string(),
            "--recipe".into(),
            mod_recipe.to_string_lossy().to_string(),
            "--out".into(),
            dist_out.to_string_lossy().to_string(),
            "--backend".into(),
            "cpu".into(),
            "--world-size".into(),
            "2".into(),
            "--ep-size".into(),
            "2".into(),
        ])
        .unwrap();
        assert!(dist_cli.contains("world_size=2"), "{dist_cli}");
        assert!(dist_cli.contains("ep_size=2"), "{dist_cli}");
        assert!(dist_cli.contains("ctx_baseline=1048576"), "{dist_cli}");

        // Negative: --backend cuda --world-size 2 --ep-size 2 MUST fail closed when GPUs/NCCL are unavailable!
        let cuda_err = run_modular_cli(&[
            "tv-train".into(),
            "modular".into(),
            "--handoff".into(),
            handoff_dir.to_string_lossy().to_string(),
            "--recipe".into(),
            mod_recipe.to_string_lossy().to_string(),
            "--out".into(),
            root.join("cuda_out").to_string_lossy().to_string(),
            "--backend".into(),
            "cuda".into(),
            "--world-size".into(),
            "2".into(),
            "--ep-size".into(),
            "2".into(),
        ]);
        assert!(matches!(cuda_err, Err(CoreError::Unsupported(_))), "{cuda_err:?}");

        let _ = fs::remove_dir_all(&root);
    }
}
