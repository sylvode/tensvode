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
    MeasuredAblationArm, build_modular_calibration_batches, init_trainer_from_handoff,
    parse_ablation_arm_name, reload_and_eval_modular_outputs, run_distributed_modular_training,
    run_independent_ablation_suite, verify_and_load_handoff_bundle,
};
use crate::rsi_cuda_ddp::{CudaDistributedMeshConfig, DEFAULT_CONTEXT_BASELINE_TOKENS};
use crate::rsi_json::write_escaped_str;
use crate::shard_schedule::DistributedTopologySpec;
use crate::validate_known_flags;

/// Summary returned by [`run_modular_supernet_pipeline`] and [`run_modular_supernet_pipeline_distributed`].
#[derive(Clone, Debug)]
pub struct ModularCliReport {
    pub supernet_id: String,
    pub supernet_sha256: String,
    pub supernet_weights_sha256: String,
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
    let doc_as_u64 = |v: &DocValue| v.as_i64().and_then(|n| u64::try_from(n).ok());
    let seed = recipe_doc.get("seed").and_then(doc_as_u64).unwrap_or(42);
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

    // TV-09: Run EACH configured ablation arm independently (zero formula derivation!).
    let ablation = run_independent_ablation_suite(
        &verified_handoff,
        &supernet_sha256,
        num_experts,
        dim,
        seed,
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

    // Persist REAL reloadable binary weights (`TVMODW01`) for BOTH supernet & unseen subnet!
    fs::create_dir_all(out_dir.join("unseen_subnet"))
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", out_dir.display())))?;

    let supernet_weights_path = out_dir.join("supernet_weights.tvmodw");
    let supernet_weights_sha256 = exec
        .trainer
        .export_weights_snapshot()
        .save_to_path(&supernet_weights_path)?;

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
        "{{\n  \"schema\": \"tv-supernet-trained-manifest/v1\",\n  \"supernet_id\": \"{}\",\n  \"supernet_spec_sha256\": \"{}\",\n  \"weights_file\": \"supernet_weights.tvmodw\",\n  \"weights_sha256\": \"{}\",\n  \"global_step\": {},\n  \"steps_adapt_executed\": {},\n  \"steps_joint_executed\": {},\n  \"actual_tokens_consumed\": {},\n  \"actual_compute_flops\": {},\n  \"budget_exhausted\": {},\n  \"requested_topology\": \"{}\",\n  \"actual_topology\": \"{}\"\n}}\n",
        supernet_id,
        supernet_sha256,
        supernet_weights_sha256,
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

    let report_json = render_modular_report_json(
        &supernet_id,
        &verified_handoff.report.canonical_sha256,
        &supernet_sha256,
        &supernet_weights_sha256,
        &unseen_subnet_digest,
        &unseen_subnet_weights_sha256,
        &actual_backend,
        requested_topology,
        actual_topology,
        &exec,
        active_subnets.len(),
        &ablation.ranking_status,
        ablation.best_ablation_arm,
        ablation.verdicts_count,
        &ablation.arms,
    );
    let report_path = out_dir.join("modular_report.json");
    fs::write(&report_path, &report_json)
        .map_err(|e| CoreError::IoError(format!("write modular_report.json: {e}")))?;

    let checksums = format!(
        "{}  supernet.json\n{}  supernet_manifest.json\n{}  supernet_weights.tvmodw\n{}  unseen_subnet/subnet_manifest.json\n{}  unseen_subnet/unseen_subnet_weights.tvmodw\n{}  modular_report.json\n",
        sha256_hex(supernet_json.as_bytes()),
        sha256_hex(supernet_manifest_json.as_bytes()),
        supernet_weights_sha256,
        sha256_hex(unseen_json.as_bytes()),
        unseen_subnet_weights_sha256,
        sha256_hex(report_json.as_bytes())
    );
    fs::write(out_dir.join("checksums.sha256"), checksums)
        .map_err(|e| CoreError::IoError(format!("write checksums.sha256: {e}")))?;

    Ok(ModularCliReport {
        supernet_id,
        supernet_sha256,
        supernet_weights_sha256,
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
        unseen_subnet_path,
        unseen_subnet_weights_path,
        report_path,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_modular_report_json(
    supernet_id: &str,
    handoff_sha256: &str,
    supernet_sha256: &str,
    supernet_weights_sha256: &str,
    unseen_subnet_digest: &str,
    unseen_subnet_weights_sha256: &str,
    actual_backend: &str,
    requested_topology: DistributedTopologySpec,
    actual_topology: DistributedTopologySpec,
    exec: &crate::modular_ablation::ModularTrainingExecution,
    training_subnets_count: usize,
    ranking_status: &str,
    best_arm: Option<AblationArm>,
    verdicts_count: usize,
    arms: &[MeasuredAblationArm],
) -> String {
    let mut s = String::from("{\n");
    s.push_str("  \"schema\": \"tv-modular-report/v1\",\n");
    s.push_str("  \"supernet_id\": ");
    write_escaped_str(&mut s, supernet_id);
    s.push_str(",\n  \"handoff_sha256\": ");
    write_escaped_str(&mut s, handoff_sha256);
    s.push_str(",\n  \"supernet_sha256\": ");
    write_escaped_str(&mut s, supernet_sha256);
    s.push_str(",\n  \"supernet_weights_sha256\": ");
    write_escaped_str(&mut s, supernet_weights_sha256);
    s.push_str(",\n  \"unseen_subnet_digest\": ");
    write_escaped_str(&mut s, unseen_subnet_digest);
    s.push_str(",\n  \"unseen_subnet_weights_sha256\": ");
    write_escaped_str(&mut s, unseen_subnet_weights_sha256);
    s.push_str(",\n  \"backend\": ");
    write_escaped_str(&mut s, actual_backend);
    s.push_str(",\n  \"requested_topology\": ");
    write_escaped_str(&mut s, &requested_topology.format_compact());
    s.push_str(",\n  \"actual_topology\": ");
    write_escaped_str(&mut s, &actual_topology.format_compact());
    s.push_str(&format!(
        ",\n  \"world_size\": {},\n  \"ep_size\": {},\n  \"context_baseline_tokens\": {},\n  \"nccl_sync_calls\": {},\n  \"training_subnets_count\": {},\n",
        actual_topology.world_size,
        actual_topology.ep_size,
        DEFAULT_CONTEXT_BASELINE_TOKENS,
        exec.nccl_sync_calls,
        training_subnets_count
    ));
    s.push_str(&format!(
        "  \"steps_adapt_executed\": {},\n  \"steps_joint_executed\": {},\n  \"actual_tokens_consumed\": {},\n  \"actual_compute_flops\": {},\n  \"budget_exhausted\": {},\n",
        exec.steps_adapt_executed,
        exec.steps_joint_executed,
        exec.actual_tokens_consumed,
        exec.actual_compute_flops,
        exec.budget_exhausted
    ));
    s.push_str(&format!("  \"s0_full_loss\": {:.8},\n", exec.s0_full_loss));
    s.push_str(&format!(
        "  \"s2_final_full_loss\": {:.8},\n",
        exec.last_s2.full_loss
    ));
    s.push_str(&format!(
        "  \"s2_final_kd_loss\": {:.8},\n",
        exec.last_s2.joint_subnet_kd_loss
    ));
    s.push_str("  \"ep_rank_expert_ownership\": [");
    for (i, owned) in exec.ep_rank_expert_ownership.iter().enumerate() {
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
    for (i, cnt) in exec.ep_routed_tokens_per_rank.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&cnt.to_string());
    }
    s.push_str("],\n  \"ablation_ranking_status\": ");
    write_escaped_str(&mut s, ranking_status);
    s.push_str(&format!(
        ",\n  \"ablation_verdicts_count\": {},\n",
        verdicts_count
    ));
    s.push_str("  \"best_ablation_arm\": ");
    match best_arm {
        Some(a) => write_escaped_str(&mut s, &format!("{a:?}")),
        None => s.push_str("null"),
    }
    s.push_str(",\n  \"ablation_arms\": [\n");
    for (i, m) in arms.iter().enumerate() {
        if i > 0 {
            s.push_str(",\n");
        }
        let fmt_opt = |v: Option<f64>| v.map_or_else(|| "null".to_string(), |x| format!("{x:.8}"));
        let sha_field = m
            .weights_sha256
            .as_deref()
            .map_or_else(|| "null".to_string(), |h| format!("\"{h}\""));
        s.push_str(&format!(
            "    {{\"arm\": \"{:?}\", \"status\": \"{}\", \"steps_executed\": {}, \"tokens_consumed\": {}, \"compute_flops\": {}, \"elapsed_ms\": {:.4}, \"weight_bytes\": {}, \"full_loss\": {}, \"subnet_loss\": {}, \"unseen_loss\": {}, \"protected_loss\": {}, \"weights_sha256\": {}}}",
            m.arm,
            m.status,
            m.steps_executed,
            m.actual_tokens_consumed,
            m.actual_compute_flops,
            m.elapsed_ms,
            m.weight_bytes,
            fmt_opt(m.full_loss),
            fmt_opt(m.subnet_loss),
            fmt_opt(m.unseen_loss),
            fmt_opt(m.protected_loss),
            sha_field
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
mod tests {
    use super::*;
    use crate::modular_ablation::BarrierRankComm;
    use crate::recover_cli::test_support::build_valid_handoff_evidence_json;
    use crate::recover_cli::{build_and_write_handoff_bundle, run_recovery_experiment};
    use crate::recover_model_io::write_valid_test_gguf;
    use tensvode_distributed_core::SingleProcessComm;
    use tensvode_trainer_loop::modular_loop::{
        ModularStage, ModularSupernetTrainer, ModularWeightsSnapshot,
    };

    fn setup_verified_handoff(root: &Path) -> PathBuf {
        let student = root.join("student.gguf");
        let teacher = root.join("teacher.gguf");
        write_valid_test_gguf(&student, 31, -0.35, 16, 8).unwrap();
        write_valid_test_gguf(&teacher, 62, 0.45, 16, 8).unwrap();
        let rec_recipe = root.join("recover_recipe.json");
        fs::write(
            &rec_recipe,
            r#"{"token_budget":512,"seeds":[11,23],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0}"#,
        )
        .unwrap();
        let run_dir = root.join("recover_run");
        let rep = run_recovery_experiment(&student, &teacher, &rec_recipe, &run_dir).unwrap();
        let ev_path = root.join("handoff_ev.json");
        fs::write(
            &ev_path,
            build_valid_handoff_evidence_json(
                &rep,
                "selected_weights.tvrec",
                &rep.selected_weights_sha256,
            ),
        )
        .unwrap();
        let handoff_dir = root.join("handoff");
        build_and_write_handoff_bundle(&run_dir, &ev_path, &handoff_dir).unwrap();
        handoff_dir
    }

    #[test]
    fn tv_train_handoff_to_modular_supernet_and_unseen_subnet_e2e() {
        let root = std::env::temp_dir().join(format!("tv_modular_cli_e2e_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let handoff_dir = setup_verified_handoff(&root);
        let mod_recipe = root.join("modular_recipe.json");
        fs::write(
            &mod_recipe,
            r#"{"supernet_id":"qwen4-modular-b1","seed":99,"steps_adapt":3,"steps_joint":5,"dim":8}"#,
        )
        .unwrap();
        let mod_out = root.join("modular_out");
        let rep = run_modular_supernet_pipeline(&handoff_dir, &mod_recipe, &mod_out).unwrap();
        assert!(rep.supernet_path.exists());
        assert!(rep.supernet_manifest_path.exists());
        assert!(rep.supernet_weights_path.exists());
        assert!(rep.unseen_subnet_path.exists());
        assert!(rep.unseen_subnet_weights_path.exists());
        assert!(rep.report_path.exists());
        assert!(rep.s2_final_full_loss <= rep.s0_full_loss + 1e-6);
        assert_eq!(rep.ablation_ranking_status, "ranked");
        assert!(rep.best_ablation_arm.is_some());

        // Verify canonical SupernetSpec roundtrip reload!
        let reloaded = fs::read_to_string(&rep.supernet_path).unwrap();
        let (spec, _idx) = SupernetSpec::from_json_str(&reloaded).unwrap();
        assert_eq!(spec.canonical_sha256(), rep.supernet_sha256);

        // TV-08 Negative 1: Copying ONLY manifest.json without referenced files MUST fail!
        let manifest_only = root.join("manifest_only_handoff");
        fs::create_dir_all(&manifest_only).unwrap();
        fs::copy(
            handoff_dir.join("manifest.json"),
            manifest_only.join("manifest.json"),
        )
        .unwrap();
        assert!(
            run_modular_supernet_pipeline(&manifest_only, &mod_recipe, &root.join("mo_out"))
                .is_err()
        );

        // TV-08 Negative 2: Tampering bundled selected_weights MUST fail on reload!
        let tampered_dir = root.join("tampered_handoff");
        fs::create_dir_all(tampered_dir.join("weights")).unwrap();
        fs::create_dir_all(tampered_dir.join("evidence")).unwrap();
        for f in [
            "manifest.json",
            "checksums.sha256",
            "weights/selected_weights.tvrec",
            "evidence/recovery_summary.json",
            "evidence/handoff_evidence_source.json",
        ] {
            fs::copy(handoff_dir.join(f), tampered_dir.join(f)).unwrap();
        }
        let mut w_bytes = fs::read(tampered_dir.join("weights/selected_weights.tvrec")).unwrap();
        w_bytes[12] ^= 0xff;
        fs::write(tampered_dir.join("weights/selected_weights.tvrec"), w_bytes).unwrap();
        assert!(
            run_modular_supernet_pipeline(&tampered_dir, &mod_recipe, &root.join("tamp_out"))
                .is_err()
        );

        // TV-28: Multi-rank CPU + ExpertParallelEngine (--world-size 2 --ep-size 2) succeeds with
        // disjoint per-rank expert ownership sets covering ALL experts!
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

        let dist_mesh = CudaDistributedMeshConfig {
            world_size: 2,
            dp_size: 2,
            cp_size: 1,
            tp_size: 1,
            ep_size: 2,
            rank: 0,
            nccl_unique_id: None,
            context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
        };
        let ep_rep = run_modular_supernet_pipeline_distributed(
            &handoff_dir,
            &mod_recipe,
            &root.join("modular_ep_rep"),
            "cpu",
            &dist_mesh,
        )
        .unwrap();
        assert_eq!(ep_rep.ep_rank_expert_ownership.len(), 2);
        let r0_set: BTreeSet<usize> = ep_rep.ep_rank_expert_ownership[0].iter().copied().collect();
        let r1_set: BTreeSet<usize> = ep_rep.ep_rank_expert_ownership[1].iter().copied().collect();
        assert!(!r0_set.is_empty() && !r1_set.is_empty());
        assert!(r0_set.is_disjoint(&r1_set));
        assert_eq!(r0_set.len() + r1_set.len(), 4);
        assert!(ep_rep.ep_routed_tokens_per_rank.iter().all(|&c| c > 0));

        // TV-28 Negative: modular --tp-size 2 and --cp-size 2 MUST fail closed with Unsupported!
        let tp_err = run_modular_cli(&[
            "tv-train".into(),
            "modular".into(),
            "--handoff".into(),
            handoff_dir.to_string_lossy().to_string(),
            "--recipe".into(),
            mod_recipe.to_string_lossy().to_string(),
            "--out".into(),
            root.join("tp_out").to_string_lossy().to_string(),
            "--world-size".into(),
            "2".into(),
            "--tp-size".into(),
            "2".into(),
        ]);
        assert!(
            matches!(tp_err, Err(CoreError::Unsupported(_))),
            "{tp_err:?}"
        );

        let cp_err = run_modular_cli(&[
            "tv-train".into(),
            "modular".into(),
            "--handoff".into(),
            handoff_dir.to_string_lossy().to_string(),
            "--recipe".into(),
            mod_recipe.to_string_lossy().to_string(),
            "--out".into(),
            root.join("cp_out").to_string_lossy().to_string(),
            "--world-size".into(),
            "2".into(),
            "--cp-size".into(),
            "2".into(),
        ]);
        assert!(
            matches!(cp_err, Err(CoreError::Unsupported(_))),
            "{cp_err:?}"
        );

        // Live multi-GPU CUDA+NCCL test: executes real 2-GPU NCCL modular training when >= 2 live
        // NVIDIA GPUs + libnccl.so.2 are present, and MUST fail closed otherwise (and on > available GPUs).
        let (cuda_live, gpu_cnt, nccl_live) = crate::rsi_cuda_ddp::probe_live_cuda_nccl_status();
        let cuda_res = run_modular_cli(&[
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
        if cfg!(feature = "cuda") && cuda_live && gpu_cnt >= 2 && nccl_live {
            let cuda_ok = cuda_res.unwrap();
            assert!(cuda_ok.contains("backend=cuda-nccl-modular"), "{cuda_ok}");
            assert!(cuda_ok.contains("world_size=2 ep_size=2"), "{cuda_ok}");
            assert!(cuda_ok.contains("nccl_sync_calls="), "{cuda_ok}");
            assert!(!cuda_ok.contains("nccl_sync_calls=0 "), "{cuda_ok}");
            let over_gpu = run_modular_cli(&[
                "tv-train".into(),
                "modular".into(),
                "--handoff".into(),
                handoff_dir.to_string_lossy().to_string(),
                "--recipe".into(),
                mod_recipe.to_string_lossy().to_string(),
                "--out".into(),
                root.join("cuda_over").to_string_lossy().to_string(),
                "--backend".into(),
                "cuda".into(),
                "--world-size".into(),
                "64".into(),
                "--ep-size".into(),
                "2".into(),
            ]);
            assert!(
                matches!(over_gpu, Err(CoreError::Unsupported(_))),
                "{over_gpu:?}"
            );
        } else {
            assert!(
                matches!(cuda_res, Err(CoreError::Unsupported(_))),
                "{cuda_res:?}"
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn t_tv09_steps_weights_budget_fresh_reload_and_missing_arm_refusal() {
        let root = std::env::temp_dir().join(format!("tv09_modular_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let handoff_dir = setup_verified_handoff(&root);

        // 1. 1 step vs 10 steps MUST produce DIFFERENT trained weight files & DIFFERENT manifests!
        let r1 = root.join("r1.json");
        let r10 = root.join("r10.json");
        fs::write(
            &r1,
            r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":1,"steps_joint":1,"dim":8,"unique_train_tokens":2048}"#,
        )
        .unwrap();
        fs::write(
            &r10,
            r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":2,"steps_joint":10,"dim":8,"unique_train_tokens":2048}"#,
        )
        .unwrap();
        let out1 = root.join("out1");
        let out10 = root.join("out10");
        let rep1 = run_modular_supernet_pipeline(&handoff_dir, &r1, &out1).unwrap();
        let rep10 = run_modular_supernet_pipeline(&handoff_dir, &r10, &out10).unwrap();

        assert_ne!(rep1.supernet_weights_sha256, rep10.supernet_weights_sha256);
        assert_ne!(
            rep1.unseen_subnet_weights_sha256,
            rep10.unseen_subnet_weights_sha256
        );
        assert_ne!(
            fs::read_to_string(&rep1.supernet_manifest_path).unwrap(),
            fs::read_to_string(&rep10.supernet_manifest_path).unwrap()
        );
        assert_ne!(
            fs::read_to_string(&rep1.unseen_subnet_path).unwrap(),
            fs::read_to_string(&rep10.unseen_subnet_path).unwrap()
        );

        // 2. Fresh reload from output directory reproduces bit-exact supernet & unseen outputs!
        let probe = vec![0.3_f32; 8];
        let (full_a, super_u_a, ext_u_a, sha_s, sha_u) =
            reload_and_eval_modular_outputs(&out10, &probe).unwrap();
        assert_eq!(sha_s, rep10.supernet_weights_sha256);
        assert_eq!(sha_u, rep10.unseen_subnet_weights_sha256);
        assert_eq!(super_u_a, ext_u_a);
        assert_eq!(full_a.len(), 8);

        // 3. Budget of 1 token / 1 FLOP MUST stop at 0 steps & change executed tokens/report!
        let r_tiny = root.join("r_tiny.json");
        fs::write(
            &r_tiny,
            r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":2,"steps_joint":10,"dim":8,"unique_train_tokens":1,"total_compute_flops":1}"#,
        )
        .unwrap();
        let rep_tiny =
            run_modular_supernet_pipeline(&handoff_dir, &r_tiny, &root.join("out_tiny")).unwrap();
        assert!(rep_tiny.budget_exhausted);
        assert_eq!(rep_tiny.actual_tokens_consumed, 0);
        assert_eq!(rep_tiny.steps_adapt_executed, 0);
        assert_eq!(rep_tiny.steps_joint_executed, 0);
        assert_eq!(rep_tiny.ablation_ranking_status, "refused_incomplete_arms");
        assert!(rep_tiny.best_ablation_arm.is_none());

        // 4. Missing arm MUST be reported as `missing` and REFUSE ranking!
        let r_miss = root.join("r_miss.json");
        fs::write(
            &r_miss,
            r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":2,"steps_joint":4,"dim":8,"missing_arms":["M3"]}"#,
        )
        .unwrap();
        let rep_miss =
            run_modular_supernet_pipeline(&handoff_dir, &r_miss, &root.join("out_miss")).unwrap();
        assert_eq!(rep_miss.ablation_ranking_status, "refused_incomplete_arms");
        assert!(rep_miss.best_ablation_arm.is_none());
        let m3 = rep_miss
            .measured_arms
            .iter()
            .find(|a| a.arm == AblationArm::M3SubnetSampling)
            .unwrap();
        assert_eq!(m3.status, "missing");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn t_tv21_two_rank_opposing_gradients_match_single_process_combined_batch_and_reload_step() {
        let topo = CheckpointTopology {
            dp_size: 2,
            tp_size: 1,
            cp_size: 1,
            rank: 0,
        };
        let base_trainer = ModularSupernetTrainer::try_new(
            ModularStage::S2JointSubnets,
            4,
            8,
            55,
            topo,
            "g-tv21",
            "p-tv21",
            "d-tv21",
        )
        .unwrap();
        let subnets = vec![
            ActiveSubnetConfig {
                subnet_id: "full".to_string(),
                expert_ids: vec![0, 1, 2, 3],
                loss_weight: 1.0,
            },
            ActiveSubnetConfig {
                subnet_id: "sub01".to_string(),
                expert_ids: vec![0, 1],
                loss_weight: 0.5,
            },
        ];
        // Truly opposing-direction gradients on rank 0 (`y0 * x0 > 0`) vs rank 1 (`y1 * x1 < 0`,
        // larger magnitude so combined batch gradient points opposite to rank 0 alone!).
        let x0 = vec![0.8_f32; 8];
        let y0 = vec![1.5_f32; 8];
        let x1 = vec![0.8_f32; 8];
        let y1 = vec![-2.5_f32; 8];

        // Single-process combined-batch reference (3 steps)
        let mut ref_t = base_trainer.clone();
        let single_comm = SingleProcessComm;
        let combined_batch: Vec<(&[f32], &[f32])> = vec![(&x0, &y0), (&x1, &y1)];
        for _ in 0..3 {
            let sg = ref_t
                .compute_batch_step_gradients(&combined_batch, &subnets, None)
                .unwrap();
            let red = ref_t
                .reduce_step_gradients_with_comm(&sg, &single_comm)
                .unwrap();
            let _ = ref_t.apply_reduced_gradients(&red).unwrap();
        }

        // 2-rank distributed run via BarrierRankComm (each rank sees ONLY its own sample!)
        let comms = BarrierRankComm::create_world(2);
        let rank_trainers: Vec<ModularSupernetTrainer> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms.into_iter().enumerate() {
                let mut rt = base_trainer.clone();
                rt.topology.rank = r;
                let (rx, ry) = if r == 0 {
                    (x0.clone(), y0.clone())
                } else {
                    (x1.clone(), y1.clone())
                };
                let subs = subnets.clone();
                hs.push(s.spawn(move || {
                    for _ in 0..3 {
                        let sg = rt
                            .compute_batch_step_gradients(&[(&rx, &ry)], &subs, None)
                            .unwrap();
                        let red = rt.reduce_step_gradients_with_comm(&sg, &comm).unwrap();
                        let _ = rt.apply_reduced_gradients(&red).unwrap();
                    }
                    rt
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // Verify exact parity (`max_diff < 1e-5`) against combined-batch single-process reference!
        let mut max_diff = 0.0_f64;
        for (pid, ref_w) in &ref_t.params {
            let r0_w = &rank_trainers[0].params[pid];
            let r1_w = &rank_trainers[1].params[pid];
            assert_eq!(r0_w, r1_w, "rank 0 and rank 1 diverged on {pid:?}");
            for (&a, &b) in ref_w.iter().zip(r0_w.iter()) {
                max_diff = max_diff.max((f64::from(a) - f64::from(b)).abs());
            }
        }
        assert!(
            max_diff < 1e-5,
            "2-rank reduced-gradient parity failed: max_diff={max_diff}"
        );

        // Negative control: skipping reduction (rank 0 steps on x0 alone) breaks parity!
        let mut no_red_t = base_trainer.clone();
        for _ in 0..3 {
            let sg = no_red_t
                .compute_batch_step_gradients(&[(&x0, &y0)], &subnets, None)
                .unwrap();
            let red = no_red_t
                .reduce_step_gradients_with_comm(&sg, &single_comm)
                .unwrap();
            let _ = no_red_t.apply_reduced_gradients(&red).unwrap();
        }
        let mut no_red_diff = 0.0_f64;
        for (pid, ref_w) in &ref_t.params {
            for (&a, &b) in ref_w.iter().zip(no_red_t.params[pid].iter()) {
                no_red_diff = no_red_diff.max((f64::from(a) - f64::from(b)).abs());
            }
        }
        assert!(
            no_red_diff > 1e-3,
            "unreduced single-shard step should diverge from combined reference, diff={no_red_diff}"
        );

        // Reload persisted `TVMODW01` snapshot and take 1 more step -> matches continuous reference!
        let tmp = std::env::temp_dir().join(format!("tv21_reload_{}.tvmodw", std::process::id()));
        let _ = rank_trainers[0]
            .export_weights_snapshot()
            .save_to_path(&tmp)
            .unwrap();
        let reloaded_snap = ModularWeightsSnapshot::load_from_path(&tmp).unwrap();
        let mut reloaded_t = ModularSupernetTrainer::from_weights_snapshot(reloaded_snap).unwrap();
        // Sync optimizer moment state on a fresh reference with same reset moments to verify
        // persisted weights reload + step determinism:
        let mut fresh_ref =
            ModularSupernetTrainer::from_weights_snapshot(ref_t.export_weights_snapshot()).unwrap();
        let sg_a = reloaded_t
            .compute_batch_step_gradients(&combined_batch, &subnets, None)
            .unwrap();
        let red_a = reloaded_t
            .reduce_step_gradients_with_comm(&sg_a, &single_comm)
            .unwrap();
        let _ = reloaded_t.apply_reduced_gradients(&red_a).unwrap();

        let sg_b = fresh_ref
            .compute_batch_step_gradients(&combined_batch, &subnets, None)
            .unwrap();
        let red_b = fresh_ref
            .reduce_step_gradients_with_comm(&sg_b, &single_comm)
            .unwrap();
        let _ = fresh_ref.apply_reduced_gradients(&red_b).unwrap();

        let mut reload_step_diff = 0.0_f64;
        for (pid, wa) in &reloaded_t.params {
            for (&a, &b) in wa.iter().zip(fresh_ref.params[pid].iter()) {
                reload_step_diff = reload_step_diff.max((f64::from(a) - f64::from(b)).abs());
            }
        }
        assert!(
            reload_step_diff < 1e-5,
            "reload+step diff={reload_step_diff}"
        );
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn t_tv28_modular_ep_disjoint_expert_ownership_parity_and_tp_cp_fail_closed() {
        let root = std::env::temp_dir().join(format!("tv28_mod_ep_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let handoff_dir = setup_verified_handoff(&root);
        let recipe = root.join("recipe.json");
        fs::write(
            &recipe,
            r#"{"supernet_id":"sn-tv28","seed":41,"steps_adapt":2,"steps_joint":3,"dim":8,"unique_train_tokens":4096}"#,
        )
        .unwrap();

        // 1. `modular --tp-size 2` and `--cp-size 2` MUST fail closed with `Unsupported`!
        let tp_mesh = CudaDistributedMeshConfig {
            world_size: 2,
            rank: 0,
            dp_size: 1,
            cp_size: 1,
            tp_size: 2,
            ep_size: 1,
            context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
            nccl_unique_id: None,
        };
        assert!(matches!(
            run_modular_supernet_pipeline_distributed(
                &handoff_dir,
                &recipe,
                &root.join("out_tp"),
                "cpu",
                &tp_mesh,
            ),
            Err(CoreError::Unsupported(_))
        ));
        let cp_mesh = CudaDistributedMeshConfig {
            world_size: 2,
            rank: 0,
            dp_size: 1,
            cp_size: 2,
            tp_size: 1,
            ep_size: 1,
            context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
            nccl_unique_id: None,
        };
        assert!(matches!(
            run_modular_supernet_pipeline_distributed(
                &handoff_dir,
                &recipe,
                &root.join("out_cp"),
                "cpu",
                &cp_mesh,
            ),
            Err(CoreError::Unsupported(_))
        ));

        // 2. `modular --world-size 2 --ep-size 2` proves disjoint per-rank expert ownership
        //    covering ALL experts AND matches pure DP (`--world-size 2 --dp-size 2`) combined parity!
        let ep_mesh = CudaDistributedMeshConfig {
            world_size: 2,
            rank: 0,
            dp_size: 2,
            cp_size: 1,
            tp_size: 1,
            ep_size: 2,
            context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
            nccl_unique_id: None,
        };
        let dp_mesh = CudaDistributedMeshConfig {
            world_size: 2,
            rank: 0,
            dp_size: 2,
            cp_size: 1,
            tp_size: 1,
            ep_size: 1,
            context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
            nccl_unique_id: None,
        };
        let out_ep = root.join("out_ep");
        let out_dp = root.join("out_dp");
        let rep_ep = run_modular_supernet_pipeline_distributed(
            &handoff_dir,
            &recipe,
            &out_ep,
            "cpu",
            &ep_mesh,
        )
        .unwrap();
        let rep_dp = run_modular_supernet_pipeline_distributed(
            &handoff_dir,
            &recipe,
            &out_dp,
            "cpu",
            &dp_mesh,
        )
        .unwrap();

        assert_eq!(rep_ep.requested_topology, rep_ep.actual_topology);
        assert_eq!(rep_ep.actual_topology.ep_size, 2);
        assert_eq!(rep_dp.requested_topology, rep_dp.actual_topology);
        assert_eq!(rep_dp.actual_topology.dp_size, 2);
        assert_eq!(rep_dp.actual_topology.ep_size, 1);
        assert_eq!(rep_ep.ep_rank_expert_ownership.len(), 2);
        assert!(!rep_ep.ep_rank_expert_ownership[0].is_empty());
        assert!(!rep_ep.ep_rank_expert_ownership[1].is_empty());
        let r0: BTreeSet<usize> = rep_ep.ep_rank_expert_ownership[0].iter().copied().collect();
        let r1: BTreeSet<usize> = rep_ep.ep_rank_expert_ownership[1].iter().copied().collect();
        assert!(
            r0.is_disjoint(&r1),
            "EP rank expert ownership sets MUST be disjoint"
        );
        let union: BTreeSet<usize> = r0.union(&r1).copied().collect();
        let expected_all: BTreeSet<usize> = (0..union.len()).collect();
        assert_eq!(
            union, expected_all,
            "EP rank expert ownership union must cover all experts"
        );
        assert!(union.len() >= 4);
        assert_eq!(rep_ep.ep_routed_tokens_per_rank.len(), 2);
        assert!(rep_ep.ep_routed_tokens_per_rank[0] > 0);
        assert!(rep_ep.ep_routed_tokens_per_rank[1] > 0);

        // Exact combined output parity between EP=2 routed reduction and DP=2 reference!
        let probe = vec![0.4_f32; 8];
        let (ep_full, ep_unseen, _, _, _) =
            reload_and_eval_modular_outputs(&out_ep, &probe).unwrap();
        let (dp_full, dp_unseen, _, _, _) =
            reload_and_eval_modular_outputs(&out_dp, &probe).unwrap();
        let max_full_diff = ep_full.iter().zip(&dp_full).fold(0.0_f64, |acc, (&a, &b)| {
            acc.max((f64::from(a) - f64::from(b)).abs())
        });
        let max_unseen_diff = ep_unseen
            .iter()
            .zip(&dp_unseen)
            .fold(0.0_f64, |acc, (&a, &b)| {
                acc.max((f64::from(a) - f64::from(b)).abs())
            });
        assert!(
            max_full_diff < 1e-5,
            "EP vs DP combined full parity diff={max_full_diff}"
        );
        assert!(
            max_unseen_diff < 1e-5,
            "EP vs DP combined unseen parity diff={max_unseen_diff}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
