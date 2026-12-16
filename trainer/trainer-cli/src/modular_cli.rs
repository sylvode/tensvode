//! `tv-train modular --handoff <dir> --recipe <path> --out <dir>` (`B1.01`/`B1.06`/`B1.09`,
//! `TV-08`, `TV-09`, `TV-21`, `TV-28`).
//!
//! Strictly verifies the A->B handoff bundle (re-opening and SHA-256-verifying every referenced
//! weight, summary, and evidence file), initializes `ModularSupernetTrainer` from real handoff
//! weights, executes budget-bounded reduced-gradient distributed training (`S0..S3`) with authentic
//! `ExpertOwnerMap` EP partitioning, runs genuinely independent per-arm ablations (`M0..M6`),
//! persists reloadable `TVMODW01` weight snapshots (`supernet_weights.tvmodw` &
//! `unseen_subnet/unseen_subnet_weights.tvmodw`), and verifies bit-exact fresh-reload outputs!

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{
    AHandoffManifest, CanonicalSubnetKey, SharedEdgeSpec, SubnetConstraintSet, SupernetSpec,
    VerifiedCapabilityLabel, sha256_hex,
};
use tensvode_trainer_checkpoint::CheckpointTopology;
use tensvode_trainer_eval::AblationArm;
use tensvode_trainer_loop::modular_loop::ActiveSubnetConfig;

use crate::modular_ablation::{
    EVAL_TIER_COMPACT_SUPERNET, EVAL_TIER_FULL_MODEL, MeasuredAblationArm,
    RESUME_CKPT_ARTIFACT_PURPOSE, TVMODW01_ARTIFACT_PURPOSE, build_modular_calibration_batches,
    init_trainer_from_handoff, parse_ablation_arm_name, reload_and_eval_modular_outputs,
    run_distributed_modular_training, run_independent_ablation_suite,
    save_modular_resumable_checkpoint, verify_and_load_handoff_bundle,
};
use crate::rsi_cuda_ddp::{CudaDistributedMeshConfig, DEFAULT_CONTEXT_BASELINE_TOKENS};
use crate::rsi_json::write_escaped_str;
use crate::shard_schedule::DistributedTopologySpec;
use crate::validate_known_flags;

/// Summary returned by [`run_modular_supernet_pipeline`] and [`run_modular_supernet_pipeline_distributed`].
#[derive(Clone, Debug)]
pub struct ModularCliReport {
    pub supernet_id: String,
    pub eval_tier: String,
    pub eval_split_digest: String,
    pub ablation_seeds: Vec<u64>,
    pub matched_compute_view_status: String,
    pub supernet_sha256: String,
    pub supernet_weights_sha256: String,
    pub supernet_resume_ckpt_sha256: String,
    pub unseen_subnet_weights_sha256: String,
    pub handoff_sha256: String,
    pub backend: String,
    pub world_size: usize,
    pub ep_size: usize,
    pub requested_topology: DistributedTopologySpec,
    pub actual_topology: DistributedTopologySpec,
    pub ep_rank_expert_ownership: Vec<Vec<usize>>,
    pub ep_routed_tokens_per_rank: Vec<usize>,
    pub context_baseline_tokens: usize,
    pub nccl_sync_calls: u64,
    pub training_subnets_count: usize,
    pub unseen_subnet_digest: String,
    pub steps_adapt_executed: usize,
    pub steps_joint_executed: usize,
    pub actual_tokens_consumed: u64,
    pub actual_compute_flops: u64,
    pub budget_exhausted: bool,
    pub s0_full_loss: f64,
    pub s2_final_full_loss: f64,
    pub s2_final_kd_loss: f64,
    pub ablation_ranking_status: String,
    pub best_ablation_arm: Option<AblationArm>,
    pub measured_arms: Vec<MeasuredAblationArm>,
    pub supernet_path: PathBuf,
    pub supernet_manifest_path: PathBuf,
    pub supernet_weights_path: PathBuf,
    pub supernet_resume_ckpt_path: PathBuf,
    pub unseen_subnet_path: PathBuf,
    pub unseen_subnet_weights_path: PathBuf,
    pub report_path: PathBuf,
}

fn build_unseen_heldout_key(manifest: &AHandoffManifest) -> CoreResult<CanonicalSubnetKey> {
    let mut ids = BTreeMap::new();
    let mut widths = BTreeMap::new();
    for mp in &manifest.maps {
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

/// Runs `tv-train modular` with optional multi-rank CPU/CUDA gradient reduction and `ExpertParallelEngine`.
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
    // TV-28: Fail closed on unsupported `--tp-size > 1` or `--cp-size > 1`!
    let requested_topology = mesh_cfg.requested_topology_spec();
    let actual_topology = mesh_cfg.require_modular_dp_ep_only()?;

    if backend_norm == "cuda" {
        crate::rsi_cuda_lora::ensure_live_cuda_training_available()?;
        if mesh_cfg.world_size >= 2 {
            let (cuda_ok, gpu_count, nccl_ok) = crate::rsi_cuda_ddp::probe_live_cuda_nccl_status();
            if !cuda_ok
                || !nccl_ok
                || (mesh_cfg.nccl_unique_id.is_none() && gpu_count < mesh_cfg.world_size)
            {
                return Err(CoreError::Unsupported(
                    "modular --backend cuda --world-size >= 2 requires >= world_size live NVIDIA GPUs and libnccl.so.2 (fail-closed)",
                ));
            }
        }
    }

    let recipe_raw = fs::read_to_string(recipe_path).map_err(|e| {
        CoreError::IoError(format!(
            "read modular recipe {}: {e}",
            recipe_path.display()
        ))
    })?;
    let recipe_doc = parse_json_doc(&recipe_raw)
        .map_err(|_| CoreError::Config("invalid JSON in modular recipe"))?;

    let production_mode = recipe_doc
        .get("production_mode")
        .and_then(DocValue::as_bool)
        .unwrap_or(true);

    // TV-08: Strictly verify handoff manifest AND re-open + SHA-256-verify EVERY referenced file!
    let verified_handoff = verify_and_load_handoff_bundle(handoff_dir, production_mode)?;
    let manifest = &verified_handoff.manifest;

    let supernet_id = recipe_doc
        .get("supernet_id")
        .and_then(DocValue::as_str)
        .unwrap_or("supernet-b1-modular")
        .to_string();
    let eval_tier_raw = recipe_doc
        .get("eval_tier")
        .and_then(DocValue::as_str)
        .unwrap_or(EVAL_TIER_COMPACT_SUPERNET)
        .trim();
    let eval_tier = match eval_tier_raw {
        EVAL_TIER_COMPACT_SUPERNET => EVAL_TIER_COMPACT_SUPERNET.to_string(),
        EVAL_TIER_FULL_MODEL => {
            return Err(CoreError::Unsupported(
                "full_model_eval requires full-model evaluation harness; compact supernet pipeline certifies compact_supernet_validation only",
            ));
        }
        _ => {
            return Err(CoreError::Config(
                "unknown eval_tier in modular recipe (expected compact_supernet_validation or full_model_eval)",
            ));
        }
    };
    let doc_as_u64 = |v: &DocValue| v.as_i64().and_then(|n| u64::try_from(n).ok());
    let seed = recipe_doc.get("seed").and_then(doc_as_u64).unwrap_or(42);
    let ablation_seeds: Vec<u64> = if let Some(arr) = recipe_doc
        .get("ablation_seeds")
        .and_then(DocValue::as_array)
    {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let s = doc_as_u64(item).ok_or(CoreError::Config(
                "ablation_seeds entries must be non-negative integers",
            ))?;
            out.push(s);
        }
        out
    } else {
        vec![seed, seed.wrapping_add(1009)]
    };
    if ablation_seeds.len() < 2 {
        return Err(CoreError::Config(
            "modular recipe requires >= 2 distinct ablation_seeds per arm (TV-09)",
        ));
    }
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

    let configured_arms: Vec<AblationArm> =
        if let Some(arr) = recipe_doc.get("ablation_arms").and_then(DocValue::as_array) {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or(CoreError::Config("ablation_arms must contain strings"))?;
                out.push(parse_ablation_arm_name(s)?);
            }
            out
        } else {
            vec![
                AblationArm::M0PostHocPrune,
                AblationArm::M1RandomGrouping,
                AblationArm::M2AEvidenceGrouping,
                AblationArm::M3SubnetSampling,
                AblationArm::M4FrozenTeacherKd,
            ]
        };
    let mut missing_arms: BTreeSet<AblationArm> = BTreeSet::new();
    if let Some(arr) = recipe_doc.get("missing_arms").and_then(DocValue::as_array) {
        for item in arr {
            let s = item
                .as_str()
                .ok_or(CoreError::Config("missing_arms must contain strings"))?;
            missing_arms.insert(parse_ablation_arm_name(s)?);
        }
    }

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

    let unseen_key = build_unseen_heldout_key(manifest)?;
    let heldout_subnets = vec![unseen_key.clone()];
    let constraints = SubnetConstraintSet {
        required,
        protected,
        mutex_pairs: BTreeMap::new(),
        coupled_groups: BTreeMap::new(),
        min_k: manifest.constraints.min_k.max(1),
        max_experts: manifest.constraints.max_experts_per_layer.max(1),
        width_block_align: 1,
        memory_cap_bytes: manifest
            .constraints
            .hardware_memory_cap_bytes
            .max(1_048_576),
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
        manifest,
        &supernet_id,
        shared_edges,
        topology_nodes,
        topology_edges,
        &capability_labels,
        constraints,
        heldout_subnets,
        production_mode,
    )?;

    let sampled = legal_index
        .enumerate_or_sample_legal(&supernet, 4, 64, seed)
        .map_err(|_| CoreError::Config("failed to sample legal non-heldout training subnets"))?;
    if sampled.is_empty() {
        return Err(CoreError::Config(
            "supernet yielded zero legal non-heldout training subnets",
        ));
    }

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

    let pool = &supernet.layer_pools[0];
    let num_experts = pool.experts.len().max(2);
    if mesh_cfg.ep_size > 1 {
        let _ = mesh_cfg.validate_expert_parallel(num_experts, 2.min(num_experts))?;
    }
    let topo = CheckpointTopology {
        dp_size: actual_topology.dp_size,
        tp_size: actual_topology.tp_size,
        cp_size: actual_topology.cp_size,
        rank: mesh_cfg.rank,
    };
    let supernet_sha256 = supernet.canonical_sha256();

    // Map legal training subnets and heldout unseen subnet to local expert IDs.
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
    let unseen_orig = unseen_cfg
        .key
        .per_layer_sorted_original_ids
        .get(&pool.layer_index)
        .cloned()
        .unwrap_or_default();
    let mut unseen_local_ids: Vec<usize> = unseen_orig
        .iter()
        .filter_map(|&orig| pool.old_to_new.get(orig).copied().flatten())
        .collect();
    if unseen_local_ids.is_empty() {
        unseen_local_ids = vec![0, num_experts - 1];
        unseen_local_ids.sort_unstable();
        unseen_local_ids.dedup();
    }

    // TV-09: Load real handoff initial weights into ModularSupernetTrainer!
    let initial_trainer = init_trainer_from_handoff(
        &verified_handoff,
        &supernet_sha256,
        num_experts,
        dim,
        seed,
        topo,
    )?;
    let batches = build_modular_calibration_batches(seed, dim, mesh_cfg.world_size.max(4));

    // TV-09 + TV-21 + TV-28: Run budget-honoring, reduced-gradient distributed training!
    let exec = run_distributed_modular_training(
        initial_trainer,
        &batches,
        &active_subnets,
        steps_adapt,
        steps_joint,
        unique_train_tokens,
        total_compute_flops,
        &backend_norm,
        mesh_cfg,
    )?;

    // TV-09: Run EACH configured ablation arm independently across >= 2 seeds on the same frozen split!
    let ablation = run_independent_ablation_suite(
        &verified_handoff,
        &supernet_sha256,
        num_experts,
        dim,
        &ablation_seeds,
        topo,
        &batches,
        &active_subnets,
        &unseen_local_ids,
        steps_adapt,
        steps_joint,
        unique_train_tokens,
        total_compute_flops,
        &configured_arms,
        &missing_arms,
    )?;

    let actual_backend = if backend_norm == "cuda" && mesh_cfg.world_size >= 2 {
        "cuda-nccl-modular".to_string()
    } else if backend_norm == "cpu" && mesh_cfg.world_size >= 2 {
        "cpu-inprocess-ccl-modular".to_string()
    } else {
        backend_norm
    };

    // Persist BOTH:
    // 1. `TVMODW01` inference/warm-start-only snapshots (`supernet_weights.tvmodw` and
    //    `unseen_subnet/unseen_subnet_weights.tvmodw`) -- NO optimizer moments!
    // 2. Full resumable training checkpoint (`supernet_resume_ckpt/`) storing AdamW moments +
    //    active step counters + AMP scaler + RNG streams + sampler cursor + seed (`TV-21`)!
    fs::create_dir_all(out_dir.join("unseen_subnet"))
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;

    let supernet_weights_path = out_dir.join("supernet_weights.tvmodw");
    let supernet_weights_sha256 = exec
        .trainer
        .export_weights_snapshot()
        .save_to_path(&supernet_weights_path)?;

    let supernet_resume_ckpt_path = out_dir.join("supernet_resume_ckpt");
    let supernet_resume_ckpt_sha256 =
        save_modular_resumable_checkpoint(&exec.trainer, seed, &supernet_resume_ckpt_path)?;

    let unseen_subnet_weights_path = out_dir
        .join("unseen_subnet")
        .join("unseen_subnet_weights.tvmodw");
    let unseen_subnet_weights_sha256 = exec
        .trainer
        .export_subnet_weights_snapshot(&unseen_local_ids)?
        .save_to_path(&unseen_subnet_weights_path)?;

    // Verify in a completely fresh instance that disk reload reproduces BIT-EXACT forward outputs!
    let probe_in = &batches.eval_samples[0].0;
    let full_experts: Vec<usize> = (0..num_experts).collect();
    let expected_full_out = exec.trainer.eval_subnet_output(&full_experts, probe_in)?;
    let expected_unseen_out = exec
        .trainer
        .eval_subnet_output(&unseen_local_ids, probe_in)?;
    let (
        reloaded_full,
        reloaded_super_unseen,
        reloaded_extracted_unseen,
        reload_s_sha,
        reload_u_sha,
    ) = reload_and_eval_modular_outputs(out_dir, probe_in)?;
    if reload_s_sha != supernet_weights_sha256 || reload_u_sha != unseen_subnet_weights_sha256 {
        return Err(CoreError::ArtifactVerify(
            "reloaded modular weights SHA-256 mismatch",
        ));
    }
    let to_bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    if to_bits(&reloaded_full) != to_bits(&expected_full_out)
        || to_bits(&reloaded_super_unseen) != to_bits(&expected_unseen_out)
        || to_bits(&reloaded_extracted_unseen) != to_bits(&expected_unseen_out)
    {
        return Err(CoreError::ArtifactVerify(
            "fresh reload of supernet/unseen weights failed bit-exact output parity",
        ));
    }
    let mut unseen_out_bytes = Vec::with_capacity(reloaded_extracted_unseen.len() * 4);
    for &v in &reloaded_extracted_unseen {
        unseen_out_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    let unseen_reloaded_output_sha256 = sha256_hex(&unseen_out_bytes);

    let supernet_json = format!("{}\n", supernet.to_canonical_json());
    let supernet_path = out_dir.join("supernet.json");
    fs::write(&supernet_path, &supernet_json)
        .map_err(|e| CoreError::IoError(format!("write supernet.json: {e}")))?;

    let supernet_manifest_json = format!(
        "{{\n  \"schema\": \"tv-supernet-trained-manifest/v1\",\n  \"supernet_id\": \"{}\",\n  \"eval_tier\": \"{}\",\n  \"supernet_spec_sha256\": \"{}\",\n  \"weights_file\": \"supernet_weights.tvmodw\",\n  \"weights_format\": \"TVMODW01\",\n  \"artifact_purpose\": \"{}\",\n  \"includes_optimizer_state\": false,\n  \"weights_sha256\": \"{}\",\n  \"resume_checkpoint_dir\": \"supernet_resume_ckpt\",\n  \"resume_checkpoint_purpose\": \"{}\",\n  \"resume_checkpoint_meta_sha256\": \"{}\",\n  \"global_step\": {},\n  \"steps_adapt_executed\": {},\n  \"steps_joint_executed\": {},\n  \"actual_tokens_consumed\": {},\n  \"actual_compute_flops\": {},\n  \"budget_exhausted\": {},\n  \"requested_topology\": \"{}\",\n  \"actual_topology\": \"{}\"\n}}\n",
        supernet_id,
        eval_tier,
        supernet_sha256,
        TVMODW01_ARTIFACT_PURPOSE,
        supernet_weights_sha256,
        RESUME_CKPT_ARTIFACT_PURPOSE,
        supernet_resume_ckpt_sha256,
        exec.trainer.global_step,
        exec.steps_adapt_executed,
        exec.steps_joint_executed,
        exec.actual_tokens_consumed,
        exec.actual_compute_flops,
        exec.budget_exhausted,
        requested_topology.format_compact(),
        actual_topology.format_compact(),
    );
    let supernet_manifest_path = out_dir.join("supernet_manifest.json");
    fs::write(&supernet_manifest_path, &supernet_manifest_json)
        .map_err(|e| CoreError::IoError(format!("write supernet_manifest.json: {e}")))?;

    let unseen_subnet_digest = unseen_cfg.key.canonical_digest();
    let mut unseen_json = String::from("{\n");
    unseen_json.push_str("  \"schema\": \"tv-unseen-subnet-bundle/v1\",\n");
    unseen_json.push_str("  \"supernet_id\": ");
    write_escaped_str(&mut unseen_json, &supernet_id);
    unseen_json.push_str(",\n  \"supernet_sha256\": ");
    write_escaped_str(&mut unseen_json, &supernet_sha256);
    unseen_json.push_str(",\n  \"supernet_weights_sha256\": ");
    write_escaped_str(&mut unseen_json, &supernet_weights_sha256);
    unseen_json.push_str(",\n  \"subnet_id\": ");
    write_escaped_str(&mut unseen_json, &unseen_cfg.subnet_id);
    unseen_json.push_str(",\n  \"canonical_subnet_digest\": ");
    write_escaped_str(&mut unseen_json, &unseen_subnet_digest);
    unseen_json.push_str(",\n  \"weights_file\": \"unseen_subnet_weights.tvmodw\",\n");
    unseen_json.push_str("  \"weights_format\": \"TVMODW01\",\n");
    unseen_json.push_str("  \"artifact_purpose\": ");
    write_escaped_str(&mut unseen_json, TVMODW01_ARTIFACT_PURPOSE);
    unseen_json.push_str(",\n  \"includes_optimizer_state\": false,\n");
    unseen_json.push_str("  \"weights_sha256\": ");
    write_escaped_str(&mut unseen_json, &unseen_subnet_weights_sha256);
    unseen_json.push_str(",\n  \"reloaded_output_sha256\": ");
    write_escaped_str(&mut unseen_json, &unseen_reloaded_output_sha256);
    unseen_json.push_str(&format!(
        ",\n  \"global_step\": {},\n  \"excluded_from_training\": true,\n  \"estimated_memory_bytes\": {},\n",
        exec.trainer.global_step, unseen_cfg.estimated_memory_bytes
    ));
    unseen_json.push_str("  \"state_protocol\": ");
    write_escaped_str(&mut unseen_json, &unseen_cfg.state_protocol);
    unseen_json.push_str("\n}\n");
    let unseen_subnet_path = out_dir.join("unseen_subnet").join("subnet_manifest.json");
    fs::write(&unseen_subnet_path, &unseen_json)
        .map_err(|e| CoreError::IoError(format!("write unseen subnet manifest: {e}")))?;

    let report_json = render_modular_report_json(&ModularReportRenderArgs {
        supernet_id: &supernet_id,
        eval_tier: &eval_tier,
        eval_split_digest: &ablation.eval_split_digest,
        ablation_seeds: &ablation.ablation_seeds,
        matched_compute_view_status: &ablation.matched_compute_view_status,
        handoff_sha256: &verified_handoff.report.canonical_sha256,
        supernet_sha256: &supernet_sha256,
        supernet_weights_sha256: &supernet_weights_sha256,
        supernet_resume_ckpt_sha256: &supernet_resume_ckpt_sha256,
        unseen_subnet_digest: &unseen_subnet_digest,
        unseen_subnet_weights_sha256: &unseen_subnet_weights_sha256,
        actual_backend: &actual_backend,
        requested_topology,
        actual_topology,
        exec: &exec,
        training_subnets_count: active_subnets.len(),
        ranking_status: &ablation.ranking_status,
        best_arm: ablation.best_ablation_arm,
        verdicts_count: ablation.verdicts_count,
        arms: &ablation.arms,
    });
    let report_path = out_dir.join("modular_report.json");
    fs::write(&report_path, &report_json)
        .map_err(|e| CoreError::IoError(format!("write modular_report.json: {e}")))?;

    let checksums = format!(
        "{}  supernet.json\n{}  supernet_manifest.json\n{}  supernet_weights.tvmodw\n{}  supernet_resume_ckpt/resume_meta.json\n{}  unseen_subnet/subnet_manifest.json\n{}  unseen_subnet/unseen_subnet_weights.tvmodw\n{}  modular_report.json\n",
        sha256_hex(supernet_json.as_bytes()),
        sha256_hex(supernet_manifest_json.as_bytes()),
        supernet_weights_sha256,
        supernet_resume_ckpt_sha256,
        sha256_hex(unseen_json.as_bytes()),
        unseen_subnet_weights_sha256,
        sha256_hex(report_json.as_bytes())
    );
    fs::write(out_dir.join("checksums.sha256"), checksums)
        .map_err(|e| CoreError::IoError(format!("write checksums.sha256: {e}")))?;

    Ok(ModularCliReport {
        supernet_id,
        eval_tier,
        eval_split_digest: ablation.eval_split_digest,
        ablation_seeds: ablation.ablation_seeds,
        matched_compute_view_status: ablation.matched_compute_view_status,
        supernet_sha256,
        supernet_weights_sha256,
        supernet_resume_ckpt_sha256,
        unseen_subnet_weights_sha256,
        handoff_sha256: verified_handoff.report.canonical_sha256,
        backend: actual_backend,
        world_size: actual_topology.world_size,
        ep_size: actual_topology.ep_size,
        requested_topology,
        actual_topology,
        ep_rank_expert_ownership: exec.ep_rank_expert_ownership,
        ep_routed_tokens_per_rank: exec.ep_routed_tokens_per_rank,
        context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
        nccl_sync_calls: exec.nccl_sync_calls,
        training_subnets_count: active_subnets.len(),
        unseen_subnet_digest,
        steps_adapt_executed: exec.steps_adapt_executed,
        steps_joint_executed: exec.steps_joint_executed,
        actual_tokens_consumed: exec.actual_tokens_consumed,
        actual_compute_flops: exec.actual_compute_flops,
        budget_exhausted: exec.budget_exhausted,
        s0_full_loss: exec.s0_full_loss,
        s2_final_full_loss: exec.last_s2.full_loss,
        s2_final_kd_loss: exec.last_s2.joint_subnet_kd_loss,
        ablation_ranking_status: ablation.ranking_status,
        best_ablation_arm: ablation.best_ablation_arm,
        measured_arms: ablation.arms,
        supernet_path,
        supernet_manifest_path,
        supernet_weights_path,
        supernet_resume_ckpt_path,
        unseen_subnet_path,
        unseen_subnet_weights_path,
        report_path,
    })
}

struct ModularReportRenderArgs<'a> {
    supernet_id: &'a str,
    eval_tier: &'a str,
    eval_split_digest: &'a str,
    ablation_seeds: &'a [u64],
    matched_compute_view_status: &'a str,
    handoff_sha256: &'a str,
    supernet_sha256: &'a str,
    supernet_weights_sha256: &'a str,
    supernet_resume_ckpt_sha256: &'a str,
    unseen_subnet_digest: &'a str,
    unseen_subnet_weights_sha256: &'a str,
    actual_backend: &'a str,
    requested_topology: DistributedTopologySpec,
    actual_topology: DistributedTopologySpec,
    exec: &'a crate::modular_ablation::ModularTrainingExecution,
    training_subnets_count: usize,
    ranking_status: &'a str,
    best_arm: Option<AblationArm>,
    verdicts_count: usize,
    arms: &'a [MeasuredAblationArm],
}

fn render_modular_report_json(a: &ModularReportRenderArgs<'_>) -> String {
    let mut s = String::from("{\n");
    s.push_str("  \"schema\": \"tv-modular-report/v1\",\n");
    s.push_str("  \"supernet_id\": ");
    write_escaped_str(&mut s, a.supernet_id);
    s.push_str(",\n  \"eval_tier\": ");
    write_escaped_str(&mut s, a.eval_tier);
    s.push_str(&format!(
        ",\n  \"is_full_model_eval\": {},\n",
        a.eval_tier == EVAL_TIER_FULL_MODEL
    ));
    s.push_str("  \"eval_split_digest\": ");
    write_escaped_str(&mut s, a.eval_split_digest);
    s.push_str(",\n  \"weights_artifact_purpose\": ");
    write_escaped_str(&mut s, TVMODW01_ARTIFACT_PURPOSE);
    s.push_str(",\n  \"supernet_resume_ckpt_dir\": \"supernet_resume_ckpt\",\n");
    s.push_str("  \"supernet_resume_ckpt_purpose\": ");
    write_escaped_str(&mut s, RESUME_CKPT_ARTIFACT_PURPOSE);
    s.push_str(",\n  \"supernet_resume_ckpt_sha256\": ");
    write_escaped_str(&mut s, a.supernet_resume_ckpt_sha256);
    s.push_str(",\n  \"handoff_sha256\": ");
    write_escaped_str(&mut s, a.handoff_sha256);
    s.push_str(",\n  \"supernet_sha256\": ");
    write_escaped_str(&mut s, a.supernet_sha256);
    s.push_str(",\n  \"supernet_weights_sha256\": ");
    write_escaped_str(&mut s, a.supernet_weights_sha256);
    s.push_str(",\n  \"unseen_subnet_digest\": ");
    write_escaped_str(&mut s, a.unseen_subnet_digest);
    s.push_str(",\n  \"unseen_subnet_weights_sha256\": ");
    write_escaped_str(&mut s, a.unseen_subnet_weights_sha256);
    s.push_str(",\n  \"backend\": ");
    write_escaped_str(&mut s, a.actual_backend);
    s.push_str(",\n  \"requested_topology\": ");
    write_escaped_str(&mut s, &a.requested_topology.format_compact());
    s.push_str(",\n  \"actual_topology\": ");
    write_escaped_str(&mut s, &a.actual_topology.format_compact());
    s.push_str(&format!(
        ",\n  \"world_size\": {},\n  \"ep_size\": {},\n  \"context_baseline_tokens\": {},\n  \"nccl_sync_calls\": {},\n  \"training_subnets_count\": {},\n",
        a.actual_topology.world_size,
        a.actual_topology.ep_size,
        DEFAULT_CONTEXT_BASELINE_TOKENS,
        a.exec.nccl_sync_calls,
        a.training_subnets_count
    ));
    s.push_str(&format!(
        "  \"steps_adapt_executed\": {},\n  \"steps_joint_executed\": {},\n  \"actual_tokens_consumed\": {},\n  \"actual_compute_flops\": {},\n  \"budget_exhausted\": {},\n",
        a.exec.steps_adapt_executed,
        a.exec.steps_joint_executed,
        a.exec.actual_tokens_consumed,
        a.exec.actual_compute_flops,
        a.exec.budget_exhausted
    ));
    s.push_str(&format!(
        "  \"s0_full_loss\": {:.8},\n",
        a.exec.s0_full_loss
    ));
    s.push_str(&format!(
        "  \"s2_final_full_loss\": {:.8},\n",
        a.exec.last_s2.full_loss
    ));
    s.push_str(&format!(
        "  \"s2_final_kd_loss\": {:.8},\n",
        a.exec.last_s2.joint_subnet_kd_loss
    ));
    s.push_str("  \"ep_rank_expert_ownership\": [");
    for (i, owned) in a.exec.ep_rank_expert_ownership.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push('[');
        for (j, eid) in owned.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            s.push_str(&eid.to_string());
        }
        s.push(']');
    }
    s.push_str("],\n  \"ep_routed_tokens_per_rank\": [");
    for (i, cnt) in a.exec.ep_routed_tokens_per_rank.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&cnt.to_string());
    }
    s.push_str("],\n  \"ablation_seeds\": [");
    for (i, sd) in a.ablation_seeds.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&sd.to_string());
    }
    s.push_str("],\n  \"matched_compute_view_status\": ");
    write_escaped_str(&mut s, a.matched_compute_view_status);
    s.push_str(",\n  \"ablation_ranking_status\": ");
    write_escaped_str(&mut s, a.ranking_status);
    s.push_str(&format!(
        ",\n  \"ablation_verdicts_count\": {},\n",
        a.verdicts_count
    ));
    s.push_str("  \"best_ablation_arm\": ");
    match a.best_arm {
        Some(arm) => write_escaped_str(&mut s, &format!("{arm:?}")),
        None => s.push_str("null"),
    }
    s.push_str(",\n  \"ablation_arms\": [\n");
    let fmt_opt = |v: Option<f64>| v.map_or_else(|| "null".to_string(), |x| format!("{x:.8}"));
    for (i, m) in a.arms.iter().enumerate() {
        if i > 0 {
            s.push_str(",\n");
        }
        let sha_field = m
            .weights_sha256
            .as_deref()
            .map_or_else(|| "null".to_string(), |h| format!("\"{h}\""));
        let rank_field = m
            .structural_bridge_rank
            .map_or_else(|| "null".to_string(), |r| r.to_string());
        let mut seed_runs_str = String::from("[");
        for (si, sr) in m.seed_runs.iter().enumerate() {
            if si > 0 {
                seed_runs_str.push_str(", ");
            }
            seed_runs_str.push_str(&format!(
                "{{\"seed\": {}, \"steps\": {}, \"tokens\": {}, \"flops\": {}, \"full_loss\": {:.8}, \"subnet_loss\": {:.8}, \"unseen_loss\": {:.8}, \"protected_loss\": {:.8}, \"kd_kl_loss\": {}, \"weights_sha256\": \"{}\"}}",
                sr.seed,
                sr.steps_executed,
                sr.actual_tokens_consumed,
                sr.actual_compute_flops,
                sr.full_loss,
                sr.subnet_loss,
                sr.unseen_loss,
                sr.protected_loss,
                fmt_opt(sr.kd_kl_loss),
                sr.weights_sha256
            ));
        }
        seed_runs_str.push(']');
        s.push_str(&format!(
            "    {{\"arm\": \"{:?}\", \"status\": \"{}\", \"seed_count\": {}, \"uses_frozen_teacher_kd\": {}, \"structural_bridge_rank\": {}, \"budget_router_enabled\": {}, \"steps_executed\": {}, \"tokens_consumed\": {}, \"compute_flops\": {}, \"elapsed_ms\": {:.4}, \"weight_bytes\": {}, \"full_loss\": {}, \"subnet_loss\": {}, \"unseen_loss\": {}, \"protected_loss\": {}, \"kd_kl_loss\": {}, \"weights_sha256\": {}, \"seed_runs\": {}}}",
            m.arm,
            m.status,
            m.seed_count,
            m.uses_frozen_teacher_kd,
            rank_field,
            m.budget_router_enabled,
            m.steps_executed,
            m.actual_tokens_consumed,
            m.actual_compute_flops,
            m.elapsed_ms,
            m.weight_bytes,
            fmt_opt(m.full_loss),
            fmt_opt(m.subnet_loss),
            fmt_opt(m.unseen_loss),
            fmt_opt(m.protected_loss),
            fmt_opt(m.kd_kl_loss),
            sha_field,
            seed_runs_str
        ));
    }
    s.push_str("\n  ]\n}\n");
    s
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
    let handoff = extract_flag(args, "--handoff")?.ok_or(CoreError::Config(
        "tv-train modular requires --handoff <dir>",
    ))?;
    let recipe = extract_flag(args, "--recipe")?.ok_or(CoreError::Config(
        "tv-train modular requires --recipe <path>",
    ))?;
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
    let best_str = rep
        .best_ablation_arm
        .map_or_else(|| "none_refused".to_string(), |a| format!("{a:?}"));
    Ok(format!(
        "tv-train modular: backend={} requested_topology={} actual_topology={} world_size={} ep_size={} ctx_baseline={} nccl_sync_calls={} supernet={} supernet_sha256={} weights_sha256={} unseen_weights_sha256={} train_subnets={} unseen_digest={} tokens_consumed={} s0_loss={:.4} s2_loss={:.4} ranking={} best_arm={} out={}",
        rep.backend,
        rep.requested_topology.format_compact(),
        rep.actual_topology.format_compact(),
        rep.world_size,
        rep.ep_size,
        rep.context_baseline_tokens,
        rep.nccl_sync_calls,
        rep.supernet_id,
        &rep.supernet_sha256[..12],
        &rep.supernet_weights_sha256[..12],
        &rep.unseen_subnet_weights_sha256[..12],
        rep.training_subnets_count,
        &rep.unseen_subnet_digest[..12],
        rep.actual_tokens_consumed,
        rep.s0_full_loss,
        rep.s2_final_full_loss,
        rep.ablation_ranking_status,
        best_str,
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
#[allow(clippy::unwrap_used)]
#[path = "modular_cli_tests.rs"]
mod tests;
