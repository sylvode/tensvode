//! CLI subcommand handlers for Post-Training v2.1 (`score | rft | grpo | rm | prm | ppo | bootstrap`).
//!
//! Directly consumes PRX `tv-evidence-v1` JSONL artifacts (Spec §3.3 / §10.3 / `PRX-135`),
//! enforces strict fail-closed schema validation, and exposes every v2.1 post-training algorithm.

use std::fmt::Write as _;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};

use crate::rsi_advanced_pt::{
    PairedTaskOutcome, PpoKlPlacement, ThreeWayReleaseDecision, evaluate_paired_cluster_bootstrap,
    outcome_rm_pairwise_loss_and_grad, prm_locate_first_error, prm_prefix_causal_scores,
    run_ppo_actor_critic_step, write_immutable_evidence_bundle,
};
use crate::rsi_contracts::{
    CanonicalSplit, EvidenceRecord, ExecutionOutcome, SCHEMA_EVIDENCE_V1, SCHEMA_REWARD_V1,
    SCHEMA_SPLIT_REGISTRY_V1, SplitIsolationRegistry, SplitRegistryEntry, normalized_task_digest,
};
use crate::rsi_json::{RsiJson, parse_json, write_escaped_str};
use crate::rsi_rollout_grpo::{
    evaluate_evidence_batch_for_rft_and_grpo, run_synchronous_grpo_group_step,
};
use crate::rsi_templates_scorer::{DistributionSpec, score_frozen_sequence};
use crate::{
    extract_opt_str, has_flag, parse_opt_f64_strict, parse_opt_u64_strict, parse_opt_usize_strict,
    resolve_training_backend, validate_known_flags,
};

fn parse_execution_outcome(raw: &str) -> ExecutionOutcome {
    match raw.trim() {
        "AllRequiredPassed" | "all_required_passed" => ExecutionOutcome::AllRequiredPassed,
        "AssertionFailed" | "assertion_failed" => ExecutionOutcome::AssertionFailed,
        "CredibleCompileFailed" | "credible_compile_failed" => {
            ExecutionOutcome::CredibleCompileFailed
        }
        "TestSuiteTampered" | "SuiteTampered" | "suite_tampered" => {
            ExecutionOutcome::TestSuiteTampered
        }
        "EmptySuiteClaimedPass" | "ZeroTestsExecuted" | "zero_tests_executed" => {
            ExecutionOutcome::EmptySuiteClaimedPass
        }
        "AttributedModelTimeout" | "Timeout" | "timeout" => {
            ExecutionOutcome::AttributedModelTimeout
        }
        "UnattributedExit137" | "unattributed_exit_137" => ExecutionOutcome::UnattributedExit137,
        _ => ExecutionOutcome::InfraOrRunnerFailure,
    }
}

fn json_bool(val: Option<&RsiJson>, default: bool) -> bool {
    match val {
        Some(RsiJson::Bool(b)) => *b,
        _ => default,
    }
}

fn json_i32(val: Option<&RsiJson>, default: i32) -> i32 {
    val.and_then(RsiJson::as_f64)
        .map(|n| n as i32)
        .unwrap_or(default)
}

fn required_str<'a>(obj: &'a RsiJson, key: &str) -> CoreResult<&'a str> {
    obj.get(key)
        .and_then(RsiJson::as_str)
        .filter(|s| !s.is_empty())
        .ok_or(CoreError::ArtifactVerify(
            "missing required string field in tv-evidence-v1 JSONL record",
        ))
}

/// Parses a PRX `tv-evidence-v1` JSONL file fail-closed (`PT-08`, `R12`, `PRX-135`).
pub fn load_evidence_jsonl(path: &Path) -> CoreResult<Vec<EvidenceRecord>> {
    let raw = std::fs::read_to_string(path).map_err(|_| {
        CoreError::Config("failed to read --evidence JSONL file (ensure path exists)")
    })?;
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj = parse_json(trimmed)?;
        let schema = required_str(&obj, "schema_version")?;
        if schema != SCHEMA_EVIDENCE_V1 {
            return Err(CoreError::ArtifactVerify(
                "tv-evidence-v1 schema_version mismatch (fail-closed)",
            ));
        }
        let expected_tests = obj
            .get("expected_tests")
            .and_then(RsiJson::as_usize)
            .ok_or(CoreError::ArtifactVerify(
                "missing expected_tests in tv-evidence-v1",
            ))?;
        let tests_ran =
            obj.get("tests_ran")
                .and_then(RsiJson::as_usize)
                .ok_or(CoreError::ArtifactVerify(
                    "missing tests_ran in tv-evidence-v1",
                ))?;
        let exit_code = obj
            .get("exit")
            .and_then(|e| e.get("code"))
            .map(|v| json_i32(Some(v), -1))
            .unwrap_or_else(|| json_i32(obj.get("exit_code"), -1));
        let timed_out = obj
            .get("exit")
            .and_then(|e| e.get("timed_out"))
            .map(|v| json_bool(Some(v), false))
            .unwrap_or_else(|| json_bool(obj.get("timed_out"), false));
        let outcome_raw = obj
            .get("attestation")
            .and_then(|a| a.get("outcome"))
            .and_then(RsiJson::as_str)
            .or_else(|| obj.get("outcome").and_then(RsiJson::as_str))
            .ok_or(CoreError::ArtifactVerify(
                "missing attestation.outcome in tv-evidence-v1",
            ))?;
        // P0-1: fail-closed when `suite_intact` is absent or false (NEVER default missing to true!).
        let suite_intact_val = obj
            .get("attestation")
            .and_then(|a| a.get("suite_intact"))
            .or_else(|| obj.get("suite_intact"));
        let suite_intact = matches!(suite_intact_val, Some(RsiJson::Bool(true)));
        let parsed_outcome = parse_execution_outcome(outcome_raw);
        let outcome = if !suite_intact {
            ExecutionOutcome::TestSuiteTampered
        } else if timed_out
            && (parsed_outcome == ExecutionOutcome::AllRequiredPassed || exit_code == 0)
        {
            // P0-1: contradictory timed_out=true paired with pass/exit_code=0 -> quarantine!
            ExecutionOutcome::InfraOrRunnerFailure
        } else {
            parsed_outcome
        };
        let allow_attributed_timeout_zero =
            json_bool(obj.get("allow_attributed_timeout_zero"), false);
        out.push(EvidenceRecord {
            evidence_id: required_str(&obj, "evidence_id")?.to_string(),
            rollout_id: required_str(&obj, "rollout_id")?.to_string(),
            root_task: required_str(&obj, "root_task")?.to_string(),
            rollout_group_id: required_str(&obj, "rollout_group_id")?.to_string(),
            snapshot_id: required_str(&obj, "snapshot_id")?.to_string(),
            patch_digest: required_str(&obj, "patch_digest")?.to_string(),
            repo_commit: required_str(&obj, "repo_commit")?.to_string(),
            runner_id: required_str(&obj, "runner_id")?.to_string(),
            image_digest: required_str(&obj, "image_digest")?.to_string(),
            suite_digest: required_str(&obj, "suite_digest")?.to_string(),
            expected_tests,
            tests_ran,
            exit_code,
            outcome,
            allow_attributed_timeout_zero,
        });
    }
    if out.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "tv-evidence-v1 JSONL file contained zero records",
        ));
    }
    Ok(out)
}

/// Dispatches Post-Training v2.1 subcommands (`score | rft | grpo | rm | prm | ppo | bootstrap`).
/// Returns `Ok(None)` if `subcmd` is not one of the v2.1 extension commands.
pub fn try_execute_v21_subcommand(subcmd: &str, args: &[String]) -> CoreResult<Option<String>> {
    match subcmd {
        "rft" => Ok(Some(run_rft_cli(args)?)),
        "grpo" => Ok(Some(run_grpo_cli(args)?)),
        "score" => Ok(Some(run_score_cli(args)?)),
        "rm" => Ok(Some(run_rm_cli(args)?)),
        "prm" => Ok(Some(run_prm_cli(args)?)),
        "ppo" => Ok(Some(run_ppo_cli(args)?)),
        "ddp" => Ok(Some(run_ddp_cli(args)?)),
        "inkling" => Ok(Some(run_inkling_cli(args)?)),
        "moe" => Ok(Some(run_moe_cli(args)?)),
        "bootstrap" => Ok(Some(run_bootstrap_cli(args)?)),
        _ => Ok(None),
    }
}

fn run_rft_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--evidence",
            "--dataset",
            "--out",
            "--rft-train-out",
            "--rft-manifest-out",
            "--max-positives-per-task",
            "--backend",
        ],
        &["--demo"],
    )?;
    let _ = resolve_training_backend(args)?;
    let max_pos = parse_opt_usize_strict(args, "--max-positives-per-task", 2, 1)?;
    if let Some(ev_path) = extract_opt_str(args, "--evidence")? {
        let evidences = load_evidence_jsonl(Path::new(ev_path))?;
        let (rewards, kept, summary) =
            evaluate_evidence_batch_for_rft_and_grpo(&evidences, max_pos);
        if let Some(out_path) = extract_opt_str(args, "--out")? {
            if let Some(parent) = Path::new(out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|_| {
                        CoreError::ArtifactVerify("failed to create parent directory for --out")
                    })?;
                }
            }
            let mut jsonl = String::new();
            for r in &rewards {
                jsonl.push_str("{\"schema_version\":\"");
                jsonl.push_str(SCHEMA_REWARD_V1);
                jsonl.push_str("\",\"evidence_id\":");
                write_escaped_str(&mut jsonl, &r.evidence_id);
                jsonl.push_str(",\"root_task\":");
                write_escaped_str(&mut jsonl, &r.root_task);
                jsonl.push_str(",\"rollout_group_id\":");
                write_escaped_str(&mut jsonl, &r.rollout_group_id);
                let _ = write!(
                    jsonl,
                    ",\"evidence_valid\":{},\"eligible_rft\":{},\"eligible_rl\":{},\"total\":",
                    r.evidence_valid, r.eligible_rft, r.eligible_rl
                );
                match r.total {
                    Some(v) => {
                        let _ = write!(jsonl, "{v:.6}");
                    }
                    None => jsonl.push_str("null"),
                }
                jsonl.push_str(",\"reason\":");
                write_escaped_str(&mut jsonl, &r.reason);
                jsonl.push_str("}\n");
            }
            std::fs::write(out_path, jsonl).map_err(|_| {
                CoreError::ArtifactVerify("failed to write tv-reward-v1 JSONL to --out")
            })?;
        }

        // PT-08: Optional RFT filtered re-training dataset + manifest handoff directly consumable
        // by `tv-train lora` / `tv-train sft`. Zero positives -> 0 lines written, never bogus candidate!
        let mut rft_train_written = 0_usize;
        if let Some(rft_train_out) = extract_opt_str(args, "--rft-train-out")? {
            let ds_path = extract_opt_str(args, "--dataset")?.ok_or(CoreError::Config(
                "rft --rft-train-out requires --dataset <prx-trajectory-v1.jsonl>",
            ))?;
            let kept_ids: std::collections::BTreeSet<&str> =
                kept.iter().map(|r| r.evidence_id.as_str()).collect();
            let kept_rollouts: std::collections::BTreeSet<&str> = evidences
                .iter()
                .filter(|e| kept_ids.contains(e.evidence_id.as_str()))
                .map(|e| e.rollout_id.as_str())
                .collect();
            let kept_tasks: std::collections::BTreeSet<&str> =
                kept.iter().map(|r| r.root_task.as_str()).collect();

            let raw_ds = std::fs::read_to_string(ds_path).map_err(|e| {
                CoreError::IoError(format!("failed to read RFT --dataset `{ds_path}`: {e}"))
            })?;
            let mut filtered_lines = String::new();
            for line in raw_ds.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let obj = parse_json(trimmed)?;
                let sid = obj.get("sample_id").and_then(RsiJson::as_str).unwrap_or("");
                let rid = obj
                    .get("rollout_id")
                    .and_then(RsiJson::as_str)
                    .unwrap_or("");
                let gid = obj.get("group_id").and_then(RsiJson::as_str).unwrap_or("");
                let rt = obj.get("root_task").and_then(RsiJson::as_str).unwrap_or("");
                let matched = (!rid.is_empty() && kept_rollouts.contains(rid))
                    || (!sid.is_empty() && (kept_rollouts.contains(sid) || kept_ids.contains(sid)))
                    || (!rt.is_empty() && kept_tasks.contains(rt))
                    || (!gid.is_empty() && kept_tasks.contains(gid));
                if matched && !kept.is_empty() {
                    filtered_lines.push_str(trimmed);
                    filtered_lines.push('\n');
                    rft_train_written += 1;
                }
            }
            if rft_train_written > 0 {
                let out_p = Path::new(rft_train_out);
                if let Some(parent) = out_p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            CoreError::IoError(format!("failed to create dir: {e}"))
                        })?;
                    }
                }
                std::fs::write(out_p, filtered_lines.as_bytes()).map_err(|e| {
                    CoreError::IoError(format!("failed to write --rft-train-out: {e}"))
                })?;
                if let Some(man_path) = extract_opt_str(args, "--rft-manifest-out")? {
                    let sha = tensvode_loader_manifest::sha2::hex_lower(
                        &tensvode_loader_manifest::sha2::sha256(filtered_lines.as_bytes()),
                    );
                    let man_json = format!(
                        "{{\"schema_version\":\"prx-trajectory-v1\",\"split\":\"train\",\"sample_count\":{rft_train_written},\"dataset_sha256\":\"{sha}\",\"sanitized\":true}}\n"
                    );
                    std::fs::write(man_path, man_json.as_bytes()).map_err(|e| {
                        CoreError::IoError(format!("failed to write --rft-manifest-out: {e}"))
                    })?;
                }
            }
        }

        let eligible_cnt = rewards.iter().filter(|r| r.evidence_valid).count();
        return Ok(format!(
            "tv-train rft: mode=real-rft schema={} total={} eligible={} invalid={} kept_rft={} rft_train_written={} group_eligible_grpo={} max_pos_per_task={}",
            SCHEMA_REWARD_V1,
            rewards.len(),
            eligible_cnt,
            summary.quarantined_invalid,
            kept.len(),
            rft_train_written,
            summary.group_eligible_for_full_grpo,
            max_pos
        ));
    }
    if has_flag(args, "--demo") {
        return Ok(
            "tv-train rft: mode=demo_unverified schema=tv-reward-v1 pass --evidence <tv-evidence-v1.jsonl> for real RFT filtering"
                .to_string(),
        );
    }
    Err(CoreError::Config(
        "rft requires --evidence <tv-evidence-v1.jsonl> (or explicit --demo)",
    ))
}

fn run_grpo_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--evidence",
            "--model",
            "--dataset",
            "--resume-ckpt",
            "--save-ckpt",
            "--steps",
            "--max-seq-len",
            "--seed",
            "--run-id",
            "--clip-delta",
            "--beta-kl",
            "--lr",
            "--backend",
        ],
        &["--demo"],
    )?;
    let (_req_be, act_be) = resolve_training_backend(args)?;
    let clip_delta = parse_opt_f64_strict(args, "--clip-delta", 0.2, Some(0.0))?;
    let beta_kl = parse_opt_f64_strict(args, "--beta-kl", 0.01, None)?;
    if beta_kl < 0.0 {
        return Err(CoreError::Config("--beta-kl must be >= 0"));
    }
    let lr = parse_opt_f64_strict(args, "--lr", 0.2, Some(0.0))?;
    if let Some(ev_path) = extract_opt_str(args, "--evidence")? {
        let evidences = load_evidence_jsonl(Path::new(ev_path))?;
        let (rewards, _, summary) =
            evaluate_evidence_batch_for_rft_and_grpo(&evidences, evidences.len().max(1));

        // PT-11 model-backed synchronous GRPO when `--model` + `--dataset` are supplied.
        if let Some(model_dir) = extract_opt_str(args, "--model")? {
            let ds_path = extract_opt_str(args, "--dataset")?.ok_or(CoreError::Config(
                "model-backed GRPO with --model requires --dataset <prx-trajectory-v1.jsonl>",
            ))?;
            let max_seq_len = parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?;
            let steps = parse_opt_usize_strict(args, "--steps", 2, 1)?;
            let seed = parse_opt_u64_strict(args, "--seed", 42)?;
            let run_id = extract_opt_str(args, "--run-id")?.unwrap_or("grpo-run");
            let resume_ckpt = extract_opt_str(args, "--resume-ckpt")?.map(Path::new);
            let save_ckpt = extract_opt_str(args, "--save-ckpt")?.map(Path::new);
            if act_be == "cuda" {
                return crate::rsi_cuda_grpo::run_cuda_model_backed_grpo(
                    Path::new(model_dir),
                    Path::new(ds_path),
                    &evidences,
                    &rewards,
                    summary.quarantined_invalid,
                    clip_delta,
                    beta_kl,
                    lr,
                    steps,
                    max_seq_len,
                    seed,
                    run_id,
                    resume_ckpt,
                    save_ckpt,
                );
            }
            return run_model_backed_grpo(
                Path::new(model_dir),
                Path::new(ds_path),
                &evidences,
                &rewards,
                summary.quarantined_invalid,
                clip_delta,
                beta_kl,
                lr,
                steps,
                max_seq_len,
                seed,
                run_id,
                resume_ckpt,
                save_ckpt,
            );
        }

        let mut actor_logits = vec![0.0_f64, 0.0_f64];
        let mut version = 1_u64;
        let actions: Vec<usize> = rewards
            .iter()
            .map(|r| usize::from(r.total.unwrap_or(0.0) > 0.5))
            .collect();
        let old_logps = vec![-(2.0_f64.ln()); rewards.len()];
        let ref_probs = [0.5_f64, 0.5_f64];
        let rep = run_synchronous_grpo_group_step(
            &mut actor_logits,
            &mut version,
            &actions,
            &old_logps,
            &ref_probs,
            &rewards,
            clip_delta,
            beta_kl,
            lr,
        )?;
        let eligible_cnt = rewards.iter().filter(|r| r.evidence_valid).count();
        return Ok(format!(
            "tv-train grpo: mode=real-grpo updated={} skipped_reason={} policy_version={} eligible={} invalid={} zero_var_rate={:.4} clip_frac={:.4} mean_kl={:.6} loss={:.6}",
            rep.updated,
            rep.skipped_reason.unwrap_or("none"),
            rep.policy_version,
            eligible_cnt,
            summary.quarantined_invalid,
            rep.zero_variance_rate,
            rep.clip_fraction,
            rep.mean_kl,
            rep.objective_loss,
        ));
    }
    if has_flag(args, "--demo") {
        return Ok(
            "tv-train grpo: mode=demo_unverified pass --evidence <tv-evidence-v1.jsonl> for real synchronous GRPO"
                .to_string(),
        );
    }
    Err(CoreError::Config(
        "grpo requires --evidence <tv-evidence-v1.jsonl> (or explicit --demo)",
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_model_backed_grpo(
    model_dir: &Path,
    dataset_path: &Path,
    evidences: &[EvidenceRecord],
    rewards: &[crate::rsi_contracts::RewardRecord],
    quarantined_invalid: usize,
    clip_delta: f64,
    beta_kl: f64,
    lr: f64,
    steps: usize,
    max_seq_len: usize,
    seed: u64,
    run_id: &str,
    resume_ckpt: Option<&Path>,
    save_ckpt: Option<&Path>,
) -> CoreResult<String> {
    use std::collections::{BTreeMap, BTreeSet};

    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::ParamId;
    use tensvode_engine_sdk::{compute_model_identity_receipt, load_local_model_engine};
    use tensvode_loader_tokenizer::HfJsonTokenizer;
    use tensvode_optimizer_adamw::{AdamWConfig, AdamWOptimizer};
    use tensvode_optimizer_core::ShardedParamGrad;

    use crate::rsi_data::ingest_prx_trajectory_jsonl;
    use crate::rsi_post_train::{clipped_surrogate_and_grad, exact_kl_and_policy_logit_grad};
    use crate::rsi_rollout_grpo::build_verified_grpo_batch;
    use crate::rsi_sft::{
        CheckpointSemanticBinding, TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint,
        build_prx_assistant_sft_mask, compute_backbone_hiddens, l2_diff,
    };

    let raw_ds = std::fs::read_to_string(dataset_path)
        .map_err(|e| CoreError::IoError(format!("failed to read GRPO dataset: {e}")))?;
    let ingest = ingest_prx_trajectory_jsonl(&raw_ds, None, true)?;
    ingest.require_trainable()?;

    let model_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hf-model")
        .to_string();
    let receipt = compute_model_identity_receipt(
        Some(model_dir),
        &model_id,
        "hf-grpo-train",
        None,
        Some(run_id),
    )?;
    let engine = load_local_model_engine(model_dir)?;
    let model = engine.model();
    let hidden_dim = model.config.hidden_dim;
    let vocab_size = model.config.vocab_size;

    let tok_bytes = std::fs::read(model_dir.join("tokenizer.json"))
        .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
    let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
    let encode_fn = |text: &str| -> CoreResult<Vec<u32>> {
        let enc = tokenizer.encode_bytes(text.as_bytes(), None)?;
        Ok(enc.tokens.into_iter().map(|t| t.0).collect())
    };

    let mut masked = Vec::new();
    let mut masked_by_key: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_traj_keys: BTreeSet<String> = BTreeSet::new();
    let mut dup_traj_keys: BTreeSet<String> = BTreeSet::new();
    for s in &ingest.accepted {
        let jkey = s.rollout_join_key().to_string();
        if !seen_traj_keys.insert(jkey.clone()) {
            dup_traj_keys.insert(jkey);
            continue;
        }
        let m = build_prx_assistant_sft_mask(s, &encode_fn, max_seq_len)?;
        if m.supervised_tokens > 0 {
            let idx = masked.len();
            masked.push(m);
            masked_by_key.insert(jkey, idx);
        }
    }

    let verified = build_verified_grpo_batch(
        evidences,
        rewards,
        &ingest.accepted,
        &masked_by_key,
        &dup_traj_keys,
    )?;
    if verified.pairs.is_empty() {
        return Ok(format!(
            "tv-train grpo: mode=real-grpo-model requested_backend=cpu actual_backend=cpu model={model_id} base_sha256={} updated=false skipped_reason={} policy_version=1 valid_groups={} quarantined_groups={} eligible={} invalid={} start_step=0 steps_executed=0 end_step=0 param_l2_delta=0.000000",
            &receipt.base_sha256[..12],
            verified
                .skip_reason
                .unwrap_or("invalid_or_incomplete_group"),
            verified.valid_groups,
            verified.quarantined_groups,
            rewards.iter().filter(|r| r.evidence_valid).count(),
            verified.invalid_records.max(quarantined_invalid),
        ));
    }

    let cached_hiddens = compute_backbone_hiddens(model, &masked)?;
    let ref_w = model.heads.lm_head.weight.clone();
    let mut policy_w = ref_w.clone();

    let binding = CheckpointSemanticBinding {
        algorithm: "grpo-lm-head".to_string(),
        rank: None,
        alpha_bits: None,
        registry_digest: tensvode_loader_manifest::sha2::hex_lower(
            &tensvode_loader_manifest::sha2::sha256(b"lm_head.weight"),
        ),
        params: vec![(ParamId(300), "lm_head.weight".to_string(), policy_w.len())],
    };

    let mut opt = AdamWOptimizer::new(AdamWConfig {
        weight_decay: 0.0,
        ..AdamWConfig::default()
    });
    let mut global_step = 0_u64;
    if let Some(rp) = resume_ckpt {
        let loaded = VersionedResumeCheckpoint::load_verified_with_binding(
            rp,
            Some(&receipt.base_sha256),
            Some(&ingest.dataset_sha256),
            &binding,
        )?;
        let Some(rw) = loaded.inner.master_weights.get(&ParamId(300)) else {
            return Err(CoreError::ArtifactCorrupted(
                "GRPO resume checkpoint missing ParamId(300) policy_w",
            ));
        };
        policy_w.clone_from(rw);
        global_step = loaded.inner.global_step;
        opt.step_t = loaded.inner.optimizer.step_count;
        if let Some(mom) = loaded.inner.optimizer.moments.get(&ParamId(300)) {
            opt.states.insert(
                ParamId(300),
                tensvode_optimizer_adamw::AdamWMoments {
                    m: mom.exp_avg.clone(),
                    v: mom.exp_avg_sq.clone(),
                },
            );
        }
    }
    let start_step = global_step;
    let mut policy_version = 1_u64 + global_step;

    // Precompute frozen reference distribution (ref_w) & old-policy logp (loaded policy_w) on
    // verified, canonically rollout_id-ordered member pairs.
    struct GrpoMember {
        h_rows: Vec<f32>,
        tgts: Vec<usize>,
        old_logps: Vec<f64>,
        ref_probs: Vec<Vec<f64>>,
        advantage: f64,
    }
    let mut members = Vec::with_capacity(verified.pairs.len());
    for pair in &verified.pairs {
        let sample = &masked[pair.masked_idx];
        let hidden = &cached_hiddens[pair.masked_idx];
        let mut h_rows = Vec::new();
        let mut tgts = Vec::new();
        let mut old_logps = Vec::new();
        let mut ref_probs = Vec::new();
        let mut logits = vec![0.0_f64; vocab_size];
        for (t, opt_t) in sample.target_ids.iter().enumerate() {
            let Some(tgt) = *opt_t else {
                continue;
            };
            let h = &hidden[t * hidden_dim..(t + 1) * hidden_dim];
            h_rows.extend_from_slice(h);
            tgts.push(tgt);
            // Frozen reference probabilities
            logits.fill(0.0);
            for (i, &hi) in h.iter().enumerate() {
                let hf = f64::from(hi);
                let w_row = &ref_w[i * vocab_size..(i + 1) * vocab_size];
                for (l, &wv) in logits.iter_mut().zip(w_row.iter()) {
                    *l += hf * f64::from(wv);
                }
            }
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_e = 0.0_f64;
            let mut probs = vec![0.0_f64; vocab_size];
            for (p, &l) in probs.iter_mut().zip(logits.iter()) {
                let e = (l - max_l).exp();
                *p = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e;
            for p in &mut probs {
                *p *= inv_s;
            }
            ref_probs.push(probs);

            // Old-policy log-prob evaluated on the starting policy_w for this step
            logits.fill(0.0);
            for (i, &hi) in h.iter().enumerate() {
                let hf = f64::from(hi);
                let w_row = &policy_w[i * vocab_size..(i + 1) * vocab_size];
                for (l, &wv) in logits.iter_mut().zip(w_row.iter()) {
                    *l += hf * f64::from(wv);
                }
            }
            let max_p = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum_ep: f64 = logits.iter().map(|&l| (l - max_p).exp()).sum();
            old_logps.push(logits[tgt] - (max_p + sum_ep.ln()));
        }
        if !tgts.is_empty() {
            members.push(GrpoMember {
                h_rows,
                tgts,
                old_logps,
                ref_probs,
                advantage: pair.advantage,
            });
        }
    }
    let total_valid_tokens: usize = members.iter().map(|m| m.tgts.len()).sum();
    if total_valid_tokens == 0 {
        return Err(CoreError::Config(
            "GRPO members had zero valid action tokens",
        ));
    }
    let mut last_kl = 0.0_f64;
    let mut last_loss = 0.0_f64;
    let mut last_clip_frac = 0.0_f64;
    let inv_tok = 1.0_f64 / (total_valid_tokens as f64);

    for _ in 0..steps {
        let mut grad_w = vec![0.0_f32; hidden_dim * vocab_size];
        let mut kl_sum = 0.0_f64;
        let mut obj_sum = 0.0_f64;
        let mut clipped_cnt = 0_usize;
        let mut logits = vec![0.0_f64; vocab_size];
        let mut probs = vec![0.0_f64; vocab_size];

        for m in &members {
            for (p_idx, &tgt) in m.tgts.iter().enumerate() {
                let h = &m.h_rows[p_idx * hidden_dim..(p_idx + 1) * hidden_dim];
                logits.fill(0.0);
                for (i, &hi) in h.iter().enumerate() {
                    let hf = f64::from(hi);
                    let w_row = &policy_w[i * vocab_size..(i + 1) * vocab_size];
                    for (l, &wv) in logits.iter_mut().zip(w_row.iter()) {
                        *l += hf * f64::from(wv);
                    }
                }
                let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum_e = 0.0_f64;
                for (p, &l) in probs.iter_mut().zip(logits.iter()) {
                    let e = (l - max_l).exp();
                    *p = e;
                    sum_e += e;
                }
                let log_z = max_l + sum_e.ln();
                let new_logp = logits[tgt] - log_z;
                let inv_s = 1.0 / sum_e;
                for p in &mut probs {
                    *p *= inv_s;
                }

                let rho = (new_logp - m.old_logps[p_idx]).exp();
                let (surr, d_surr_d_rho) = clipped_surrogate_and_grad(rho, m.advantage, clip_delta);
                if d_surr_d_rho == 0.0 {
                    clipped_cnt += 1;
                }
                let (kl_val, kl_grad) = if beta_kl > 0.0 {
                    exact_kl_and_policy_logit_grad(&probs, &m.ref_probs[p_idx])?
                } else {
                    (0.0, vec![0.0_f64; vocab_size])
                };
                kl_sum += kl_val;
                obj_sum += -surr + beta_kl * kl_val;

                // dL/dz_v = (-d_surr_d_rho * rho * (one_hot(tgt) - p_v) + beta_kl * kl_grad[v]) / total_valid_tokens
                let coeff = -d_surr_d_rho * rho;
                for (v, l) in logits.iter_mut().enumerate() {
                    let dlp = if v == tgt { 1.0 - probs[v] } else { -probs[v] };
                    *l = (coeff * dlp + beta_kl * kl_grad[v]) * inv_tok;
                }
                for (i, &hi) in h.iter().enumerate() {
                    let hf = f64::from(hi);
                    let g_row = &mut grad_w[i * vocab_size..(i + 1) * vocab_size];
                    for (g, &dl) in g_row.iter_mut().zip(logits.iter()) {
                        *g += (hf * dl) as f32;
                    }
                }
            }
        }
        if grad_w.iter().any(|g| !g.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite gradient in model-backed GRPO step (N09)",
            ));
        }
        let mut pg = [ShardedParamGrad {
            param_id: ParamId(300),
            shard_groups: 0,
            weight_decay: false,
            master_weights: std::mem::take(&mut policy_w),
            grads: grad_w,
        }];
        opt.step(&mut pg, lr)?;
        policy_w = std::mem::take(&mut pg[0].master_weights);
        policy_version += 1;
        global_step += 1;
        last_kl = kl_sum * inv_tok;
        last_loss = obj_sum * inv_tok;
        last_clip_frac = (clipped_cnt as f64) * inv_tok;
    }

    let delta = l2_diff(&ref_w, &policy_w);
    if let Some(sp) = save_ckpt {
        let mut weights_map = BTreeMap::new();
        weights_map.insert(ParamId(300), policy_w);
        let mut moments = BTreeMap::new();
        if let Some(m) = opt.states.get(&ParamId(300)) {
            moments.insert(
                ParamId(300),
                tensvode_optimizer_state::ParamMomentState {
                    exp_avg: m.m.clone(),
                    exp_avg_sq: m.v.clone(),
                },
            );
        }
        let rng = tensvode_trainer_rng::TrainerRngSuite::new(seed, global_step as usize);
        let ckpt = VersionedResumeCheckpoint {
            schema_version: 2,
            artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
            model_sha256: receipt.base_sha256.clone(),
            dataset_sha256: ingest.dataset_sha256,
            seed,
            run_id: run_id.to_string(),
            inner: tensvode_trainer_checkpoint::TrainingCheckpoint {
                global_step,
                epoch: 0,
                sampler_cursor: 0,
                loss_scaler_scale: 1.0,
                loss_scaler_consecutive_finite: global_step,
                rng_states: tensvode_trainer_checkpoint::TrainingCheckpoint::capture_rng(&rng),
                master_weights: weights_map,
                optimizer: tensvode_optimizer_state::OptimizerStateSnapshot {
                    step_count: opt.step_t,
                    moments,
                },
            },
        };
        ckpt.save_atomic_with_binding(sp, &binding)?;
    }

    Ok(format!(
        "tv-train grpo: mode=real-grpo-model requested_backend=cpu actual_backend=cpu model={} base_sha256={} updated=true skipped_reason=none policy_version={policy_version} valid_groups={} quarantined_groups={} eligible={} invalid={} tokens={total_valid_tokens} start_step={start_step} steps_executed={steps} end_step={global_step} trainable_scope=lm_head_only trainable_params={} forward_dev=cpu bwd_dev=cpu opt_dev=cpu clip_frac={last_clip_frac:.4} mean_kl={last_kl:.6} loss={last_loss:.6} param_l2_delta={delta:.6}",
        model_id,
        &receipt.base_sha256[..12],
        verified.valid_groups,
        verified.quarantined_groups,
        rewards.iter().filter(|r| r.evidence_valid).count(),
        verified.invalid_records.max(quarantined_invalid),
        hidden_dim * vocab_size,
    ))
}

fn run_score_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--model",
            "--adapter",
            "--dataset",
            "--max-seq-len",
            "--out",
            "--backend",
        ],
        &["--demo"],
    )?;
    let _ = resolve_training_backend(args)?;
    let max_seq_len = parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?;
    if let Some(model_dir) = extract_opt_str(args, "--model")? {
        let model_path = Path::new(model_dir);
        let adapter_path = extract_opt_str(args, "--adapter")?.map(Path::new);
        let (engine, snap_id) = match adapter_path {
            Some(adp) => {
                let (eng, loaded) =
                    tensvode_engine_sdk::load_hf_engine_with_any_lora(model_path, adp)?;
                (eng, format!("hf-score-{}", loaded.artifact_id()))
            }
            None => (
                tensvode_engine_sdk::load_local_model_engine(model_path)?,
                "hf-model-score".to_string(),
            ),
        };
        let dist = DistributionSpec::default();
        if let Some(ds_path) = extract_opt_str(args, "--dataset")? {
            use tensvode_core_traits::Tokenizer;
            use tensvode_loader_tokenizer::HfJsonTokenizer;

            let tok_bytes = std::fs::read(model_path.join("tokenizer.json"))
                .map_err(|e| CoreError::IoError(format!("failed to read tokenizer.json: {e}")))?;
            let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;
            let raw = std::fs::read_to_string(ds_path).map_err(|e| {
                CoreError::IoError(format!("failed to read score --dataset `{ds_path}`: {e}"))
            })?;
            let mut total_logp = 0.0_f64;
            let mut total_nll = 0.0_f64;
            let mut max_err = 0.0_f64;
            let mut count = 0_usize;
            let mut out_jsonl = String::new();
            let mut last_key = String::new();
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let obj = parse_json(trimmed)?;
                let sid = obj
                    .get("sample_id")
                    .or_else(|| obj.get("root_task"))
                    .and_then(RsiJson::as_str)
                    .map_or_else(|| format!("seq-{count}"), ToString::to_string);
                let (inp, tgts) = if let (Some(p), Some(e)) = (
                    obj.get("prompt").and_then(RsiJson::as_str),
                    obj.get("expected")
                        .or_else(|| obj.get("chosen"))
                        .and_then(RsiJson::as_str),
                ) {
                    let pt: Vec<u32> = tokenizer
                        .encode_bytes(p.as_bytes(), None)?
                        .tokens
                        .into_iter()
                        .map(|t| t.0)
                        .collect();
                    let et: Vec<u32> = tokenizer
                        .encode_bytes(e.as_bytes(), None)?
                        .tokens
                        .into_iter()
                        .map(|t| t.0)
                        .collect();
                    let mut full = Vec::with_capacity(pt.len() + et.len());
                    full.extend_from_slice(&pt);
                    full.extend_from_slice(&et);
                    full.truncate(max_seq_len);
                    if full.len() < 2 {
                        continue;
                    }
                    let inp = full[..full.len() - 1].to_vec();
                    let mut tgts = vec![None; inp.len()];
                    for pos in pt.len().saturating_sub(1)..inp.len() {
                        tgts[pos] = Some(full[pos + 1] as usize);
                    }
                    (inp, tgts)
                } else {
                    let text = obj
                        .get("text")
                        .or_else(|| obj.get("payload"))
                        .and_then(RsiJson::as_str)
                        .ok_or(CoreError::Config(
                            "score --dataset record requires (`prompt`+`expected`) or `text`/`payload`",
                        ))?;
                    let mut full: Vec<u32> = tokenizer
                        .encode_bytes(text.as_bytes(), None)?
                        .tokens
                        .into_iter()
                        .map(|t| t.0)
                        .collect();
                    full.truncate(max_seq_len);
                    if full.len() < 2 {
                        continue;
                    }
                    let inp = full[..full.len() - 1].to_vec();
                    let tgts = full[1..].iter().map(|&t| Some(t as usize)).collect();
                    (inp, tgts)
                };
                if tgts.iter().all(Option::is_none) {
                    continue;
                }
                let rep = score_frozen_sequence(engine.model(), &snap_id, &inp, &tgts, &dist)?;
                total_logp += rep.sum_logp_f64;
                total_nll += rep.mean_nll_f64;
                if rep.max_fp32_vs_fp64_abs_err > max_err {
                    max_err = rep.max_fp32_vs_fp64_abs_err;
                }
                last_key = rep.cache_key.digest.clone();
                out_jsonl.push_str("{\"schema_version\":\"tv-score-v1\",\"sample_id\":");
                write_escaped_str(&mut out_jsonl, &sid);
                let _ = writeln!(
                    out_jsonl,
                    ",\"sum_logp\":{:.6},\"mean_nll\":{:.6},\"max_fp32_fp64_err\":{:.6e},\"cache_key\":\"{}\"}}",
                    rep.sum_logp_f64,
                    rep.mean_nll_f64,
                    rep.max_fp32_vs_fp64_abs_err,
                    &rep.cache_key.digest[..16],
                );
                count += 1;
            }
            if count == 0 {
                return Err(CoreError::Config(
                    "score --dataset produced zero scorable sequences",
                ));
            }
            if let Some(out_path) = extract_opt_str(args, "--out")? {
                if let Some(parent) = Path::new(out_path).parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            CoreError::IoError(format!("failed to create score out dir: {e}"))
                        })?;
                    }
                }
                std::fs::write(out_path, out_jsonl.as_bytes())
                    .map_err(|e| CoreError::IoError(format!("failed to write score --out: {e}")))?;
            }
            return Ok(format!(
                "tv-train score: mode=real-score-dataset samples={count} sum_logp={total_logp:.6} mean_nll={:.6} max_fp32_fp64_err={max_err:.3e} cache_key={}",
                total_nll / (count as f64),
                &last_key[..last_key.len().min(16)],
            ));
        }

        let rep = score_frozen_sequence(
            engine.model(),
            &snap_id,
            &[1, 2, 3],
            &[None, Some(2), Some(3)],
            &dist,
        )?;
        return Ok(format!(
            "tv-train score: mode=real-score sum_logp={:.6} mean_nll={:.6} max_fp32_fp64_err={:.3e} cache_key={}",
            rep.sum_logp_f64,
            rep.mean_nll_f64,
            rep.max_fp32_vs_fp64_abs_err,
            &rep.cache_key.digest[..16],
        ));
    }
    if has_flag(args, "--demo") {
        let eng = tensvode_engine_sdk::create_tier0_engine();
        let dist = DistributionSpec::default();
        let rep = score_frozen_sequence(
            eng.model(),
            "demo-ref-v1",
            &[1, 2, 3],
            &[None, Some(2), Some(3)],
            &dist,
        )?;
        return Ok(format!(
            "tv-train score: mode=demo_unverified sum_logp={:.6} mean_nll={:.6} max_fp32_fp64_err={:.3e} cache_key={}",
            rep.sum_logp_f64,
            rep.mean_nll_f64,
            rep.max_fp32_vs_fp64_abs_err,
            &rep.cache_key.digest[..16],
        ));
    }
    Err(CoreError::Config(
        "score requires --model <hf_dir> (or explicit --demo)",
    ))
}

/// Validates a PRX `tv-split-registry-v1` JSONL file for strict zero-overlap `R01` isolation
/// across `train | validation | sealed_test` and ensures none of the ingested training `group_id`s
/// collide with `validation` or `sealed_test` splits.
pub fn verify_split_registry_jsonl(
    registry_path: &Path,
    ingested_train_groups: &[&str],
) -> CoreResult<usize> {
    let raw = std::fs::read_to_string(registry_path).map_err(|_| {
        CoreError::Config("failed to read --split-registry JSONL file (ensure path exists)")
    })?;
    let mut reg = SplitIsolationRegistry::default();
    let mut non_train_groups = std::collections::BTreeSet::new();
    let mut count = 0_usize;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj = parse_json(trimmed)?;
        let schema = required_str(&obj, "schema_version")?;
        if schema != SCHEMA_SPLIT_REGISTRY_V1 {
            return Err(CoreError::ArtifactVerify(
                "split registry schema_version must be tv-split-registry-v1",
            ));
        }
        let split_str = required_str(&obj, "split")?;
        let split = CanonicalSplit::parse_strict(split_str)?;
        let root_task = required_str(&obj, "root_task")?.to_string();
        let split_group_id = required_str(&obj, "split_group_id")?.to_string();
        let normalized_digest = obj
            .get("normalized_digest")
            .or_else(|| obj.get("normalized_task_digest"))
            .and_then(RsiJson::as_str)
            .map(ToString::to_string)
            .or_else(|| {
                obj.get("task_text")
                    .and_then(RsiJson::as_str)
                    .map(normalized_task_digest)
            })
            .ok_or(CoreError::ArtifactVerify(
                "split registry entry requires normalized_digest or task_text",
            ))?;
        let source_id = obj
            .get("source_id")
            .and_then(RsiJson::as_str)
            .unwrap_or("prx")
            .to_string();
        let repo_commit = obj
            .get("repo_commit")
            .and_then(RsiJson::as_str)
            .unwrap_or("unknown")
            .to_string();
        let derived_from_patch = obj
            .get("derived_from_patch")
            .and_then(RsiJson::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if split != CanonicalSplit::Train {
            non_train_groups.insert(split_group_id.clone());
        }
        reg.register(&SplitRegistryEntry {
            split_group_id,
            source_id,
            repo_commit,
            root_task,
            normalized_digest,
            split,
            derived_from_patch,
        })?;
        count += 1;
    }
    if count == 0 {
        return Err(CoreError::ArtifactVerify(
            "split registry JSONL contained zero entries",
        ));
    }
    for &gid in ingested_train_groups {
        if non_train_groups.contains(gid) {
            return Err(CoreError::ArtifactVerify(
                "R01 cross-split leakage: ingested training group_id appears in validation/sealed_test registry",
            ));
        }
    }
    Ok(count)
}

fn run_rm_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--model",
            "--pairs",
            "--steps",
            "--lr",
            "--max-seq-len",
            "--seed",
            "--run-id",
            "--resume-ckpt",
            "--save-ckpt",
            "--backend",
        ],
        &["--demo"],
    )?;
    let (req_be, act_be) = resolve_training_backend(args)?;
    if let Some(model_dir) = extract_opt_str(args, "--model")? {
        let pairs_path = extract_opt_str(args, "--pairs")?.ok_or(CoreError::Config(
            "model-backed rm with --model requires --pairs <pairs.jsonl>",
        ))?;
        let cfg = crate::rsi_m5_trainers::RealRmConfig {
            steps: parse_opt_usize_strict(args, "--steps", 4, 1)?,
            lr: parse_opt_f64_strict(args, "--lr", 5e-3, Some(0.0))?,
            max_seq_len: parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?,
            seed: parse_opt_u64_strict(args, "--seed", 42)?,
            run_id: extract_opt_str(args, "--run-id")?
                .unwrap_or("rm-run")
                .to_string(),
            use_cuda: act_be == "cuda",
        };
        let rep = crate::rsi_m5_trainers::run_real_rm_training(
            Path::new(model_dir),
            Path::new(pairs_path),
            &cfg,
            extract_opt_str(args, "--resume-ckpt")?.map(Path::new),
            extract_opt_str(args, "--save-ckpt")?.map(Path::new),
        )?;
        return Ok(format!(
            "tv-train rm: mode=real-rm-model requested_backend={req_be} actual_backend={} model={} base_sha256={} pairs={} start_step={} steps_executed={} end_step={} steps={} trainable_scope=rm_scalar_head trainable_params={} forward_dev={} bwd_dev={} opt_dev={} loss_init={:.6} loss_final={:.6} margin_before={:.6} margin_after={:.6} accuracy={:.4} param_l2_delta={:.6}",
            rep.backend,
            rep.model_id,
            &rep.base_sha256[..12],
            rep.pairs_used,
            rep.start_step,
            rep.steps_executed,
            rep.end_step,
            rep.steps_executed,
            rep.trainable_params,
            rep.forward_dev,
            rep.bwd_dev,
            rep.opt_dev,
            rep.loss_init,
            rep.loss_final,
            rep.margin_before,
            rep.margin_after,
            rep.accuracy_after,
            rep.param_l2_delta,
        ));
    }
    if let Some(path) = extract_opt_str(args, "--pairs")? {
        let raw = std::fs::read_to_string(path)
            .map_err(|_| CoreError::Config("failed to read --pairs JSONL file"))?;
        let mut total = 0_usize;
        let mut correct = 0_usize;
        let mut loss_sum = 0.0_f64;
        let mut margin_sum = 0.0_f64;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = parse_json(trimmed)?;
            let s_pos = obj
                .get("s_pos")
                .and_then(RsiJson::as_f64)
                .ok_or(CoreError::ArtifactVerify("RM pair missing finite `s_pos`"))?;
            let s_neg = obj
                .get("s_neg")
                .and_then(RsiJson::as_f64)
                .ok_or(CoreError::ArtifactVerify("RM pair missing finite `s_neg`"))?;
            let (loss, margin, _, _) = outcome_rm_pairwise_loss_and_grad(s_pos, s_neg);
            total += 1;
            if margin > 0.0 {
                correct += 1;
            }
            loss_sum += loss;
            margin_sum += margin;
        }
        if total == 0 {
            return Err(CoreError::ArtifactVerify("RM --pairs JSONL is empty"));
        }
        let inv = 1.0 / (total as f64);
        return Ok(format!(
            "tv-train rm: mode=real-rm pairs={total} mean_loss={:.6} mean_margin={:.6} accuracy={:.4}",
            loss_sum * inv,
            margin_sum * inv,
            (correct as f64) * inv,
        ));
    }
    if !has_flag(args, "--demo") {
        return Err(CoreError::Config(
            "rm requires --pairs <pairs.jsonl> (or explicit --demo)",
        ));
    }
    let (loss, margin, d_pos, d_neg) = outcome_rm_pairwise_loss_and_grad(0.8, -0.2);
    Ok(format!(
        "tv-train rm: mode=demo_unverified pairwise_loss={loss:.6} margin={margin:.6} d_pos={d_pos:.6} d_neg={d_neg:.6}"
    ))
}

fn run_prm_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--model",
            "--steps",
            "--train-steps",
            "--lr",
            "--threshold",
            "--max-seq-len",
            "--seed",
            "--run-id",
            "--resume-ckpt",
            "--save-ckpt",
            "--backend",
        ],
        &["--demo"],
    )?;
    let (req_be, act_be) = resolve_training_backend(args)?;
    let threshold = parse_opt_f64_strict(args, "--threshold", 0.5, Some(0.0))?;
    if let Some(model_dir) = extract_opt_str(args, "--model")? {
        let steps_path = extract_opt_str(args, "--steps")?.ok_or(CoreError::Config(
            "model-backed prm with --model requires --steps <prm_steps.jsonl>",
        ))?;
        let cfg = crate::rsi_m5_trainers::RealPrmConfig {
            steps: parse_opt_usize_strict(args, "--train-steps", 4, 1)?,
            lr: parse_opt_f64_strict(args, "--lr", 5e-3, Some(0.0))?,
            threshold,
            max_seq_len: parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?,
            seed: parse_opt_u64_strict(args, "--seed", 42)?,
            run_id: extract_opt_str(args, "--run-id")?
                .unwrap_or("prm-run")
                .to_string(),
            use_cuda: act_be == "cuda",
        };
        let rep = crate::rsi_m5_trainers::run_real_prm_training(
            Path::new(model_dir),
            Path::new(steps_path),
            &cfg,
            extract_opt_str(args, "--resume-ckpt")?.map(Path::new),
            extract_opt_str(args, "--save-ckpt")?.map(Path::new),
        )?;
        return Ok(format!(
            "tv-train prm: mode=real-prm-model requested_backend={req_be} actual_backend={} model={} base_sha256={} trajectories={} step_samples={} start_step={} steps_executed={} end_step={} train_steps={} trainable_scope=prm_scalar_head trainable_params={} forward_dev={} bwd_dev={} opt_dev={} loss_init={:.6} loss_final={:.6} accuracy={:.4} first_error_step={:?} causal_prefix_exact={} param_l2_delta={:.6}",
            rep.backend,
            rep.model_id,
            &rep.base_sha256[..12],
            rep.trajectories_used,
            rep.total_step_samples,
            rep.start_step,
            rep.steps_executed,
            rep.end_step,
            rep.steps_executed,
            rep.trainable_params,
            rep.forward_dev,
            rep.bwd_dev,
            rep.opt_dev,
            rep.loss_init,
            rep.loss_final,
            rep.accuracy_after,
            rep.first_error_step,
            rep.causal_prefix_exact,
            rep.param_l2_delta,
        ));
    }
    if let Some(path) = extract_opt_str(args, "--steps")? {
        let raw = std::fs::read_to_string(path)
            .map_err(|_| CoreError::Config("failed to read --steps JSONL file"))?;
        let mut feats = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = parse_json(trimmed)?;
            let f =
                obj.get("feature")
                    .and_then(RsiJson::as_f64)
                    .ok_or(CoreError::ArtifactVerify(
                        "PRM step record missing finite `feature`",
                    ))?;
            feats.push(f);
        }
        if feats.is_empty() {
            return Err(CoreError::ArtifactVerify("PRM --steps JSONL is empty"));
        }
        let scores = prm_prefix_causal_scores(&feats, 1.0, 0.25);
        let first_err = prm_locate_first_error(&scores, threshold);
        return Ok(format!(
            "tv-train prm: mode=real-prm steps={} threshold={threshold:.4} first_error_step={first_err:?} last_score={:.6}",
            scores.len(),
            scores[scores.len() - 1],
        ));
    }
    if !has_flag(args, "--demo") {
        return Err(CoreError::Config(
            "prm requires --steps <steps.jsonl> (or explicit --demo)",
        ));
    }
    let scores = prm_prefix_causal_scores(&[1.5, 1.0, -1.8, -0.5], 1.0, 0.25);
    let first_err = prm_locate_first_error(&scores, threshold);
    Ok(format!(
        "tv-train prm: mode=demo_unverified steps={} first_error_step={first_err:?}",
        scores.len()
    ))
}

fn run_ppo_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--model",
            "--dataset",
            "--evidence",
            "--rewards",
            "--trajectory",
            "--steps",
            "--clip-delta",
            "--beta-kl",
            "--gamma",
            "--gae-lambda",
            "--lr",
            "--max-seq-len",
            "--seed",
            "--run-id",
            "--resume-ckpt",
            "--save-ckpt",
            "--backend",
        ],
        &["--demo", "--strict", "--freeze-actor", "--freeze-critic"],
    )?;
    let (req_be, act_be) = resolve_training_backend(args)?;
    let clip_delta = parse_opt_f64_strict(args, "--clip-delta", 0.2, Some(0.0))?;
    let beta_kl = parse_opt_f64_strict(args, "--beta-kl", 0.05, None)?;
    let lr = parse_opt_f64_strict(args, "--lr", 1e-3, Some(0.0))?;
    let is_demo = has_flag(args, "--demo");
    let is_strict = has_flag(args, "--strict");
    if is_strict && is_demo {
        return Err(CoreError::Config("strict PPO refuses --demo fixed rewards"));
    }
    if let Some(model_dir) = extract_opt_str(args, "--model")? {
        if extract_opt_str(args, "--trajectory")?.is_some() {
            return Err(CoreError::Config(
                "conflicting flags: model-backed PPO uses --evidence <tv-evidence-v1.jsonl> or --rewards <rewards.jsonl>, not offline --trajectory",
            ));
        }
        let ds_path = extract_opt_str(args, "--dataset")?.ok_or(CoreError::Config(
            "model-backed ppo with --model requires --dataset <prx-trajectory-v1.jsonl>",
        ))?;
        let ev_opt = extract_opt_str(args, "--evidence")?;
        let rew_opt = extract_opt_str(args, "--rewards")?;
        let reward_source = match (ev_opt, rew_opt, is_demo) {
            (Some(_), Some(_), _) => {
                return Err(CoreError::Config(
                    "conflicting PPO reward sources: pass either --evidence or --rewards, not both",
                ));
            }
            (Some(ev_p), None, _) => {
                let raw_ev = std::fs::read_to_string(ev_p).map_err(|e| {
                    CoreError::IoError(format!("failed to read PPO --evidence `{ev_p}`: {e}"))
                })?;
                let digest_sha256 = tensvode_loader_manifest::sha2::hex_lower(
                    &tensvode_loader_manifest::sha2::sha256(raw_ev.as_bytes()),
                );
                let evidences = load_evidence_jsonl(Path::new(ev_p))?;
                let (rewards, _, _) =
                    evaluate_evidence_batch_for_rft_and_grpo(&evidences, evidences.len().max(1));
                let mut by_rollout_id = std::collections::BTreeMap::new();
                for (ev, rw) in evidences.iter().zip(rewards.iter()) {
                    if !rw.evidence_valid || !rw.eligible_rl {
                        return Err(CoreError::ArtifactVerify(
                            "PPO --evidence contains invalid or RL-ineligible record (refusing update)",
                        ));
                    }
                    let Some(tot) = rw.total else {
                        return Err(CoreError::ArtifactVerify(
                            "PPO --evidence record missing numeric total reward",
                        ));
                    };
                    if by_rollout_id.insert(ev.rollout_id.clone(), tot).is_some() {
                        return Err(CoreError::ArtifactVerify(
                            "duplicate rollout_id in PPO --evidence file",
                        ));
                    }
                }
                crate::rsi_m5_trainers::PpoRewardSource::Evidence {
                    digest_sha256,
                    by_rollout_id,
                }
            }
            (None, Some(rew_p), _) => {
                crate::rsi_m5_trainers::load_ppo_rewards_jsonl(Path::new(rew_p))?
            }
            (None, None, true) => crate::rsi_m5_trainers::PpoRewardSource::DemoFixedUnverified,
            (None, None, false) => {
                return Err(CoreError::Config(
                    "model-backed PPO requires explicit reward source: --evidence <tv-evidence-v1.jsonl> or --rewards <rewards.jsonl> (or explicit --demo without --strict)",
                ));
            }
        };
        let cfg = crate::rsi_m5_trainers::RealPpoConfig {
            steps: parse_opt_usize_strict(args, "--steps", 3, 1)?,
            lr,
            clip_delta,
            beta_kl,
            gamma: parse_opt_f64_strict(args, "--gamma", 0.99, Some(0.0))?,
            gae_lambda: parse_opt_f64_strict(args, "--gae-lambda", 0.95, Some(0.0))?,
            freeze_actor: has_flag(args, "--freeze-actor"),
            freeze_critic: has_flag(args, "--freeze-critic"),
            max_seq_len: parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?,
            seed: parse_opt_u64_strict(args, "--seed", 42)?,
            run_id: extract_opt_str(args, "--run-id")?
                .unwrap_or("ppo-run")
                .to_string(),
            use_cuda: act_be == "cuda",
            reward_source,
        };
        let rep = crate::rsi_m5_trainers::run_real_ppo_training(
            Path::new(model_dir),
            Path::new(ds_path),
            &cfg,
            extract_opt_str(args, "--resume-ckpt")?.map(Path::new),
            extract_opt_str(args, "--save-ckpt")?.map(Path::new),
        )?;
        let rew_summary: Vec<String> = rep
            .per_traj_rewards
            .iter()
            .map(|r| format!("{r:.3}"))
            .collect();
        return Ok(format!(
            "tv-train ppo: mode=real-ppo-model requested_backend={req_be} actual_backend={} model={} base_sha256={} reward_source={} reward_digest={} trajectories={} per_traj_rewards=[{}] tokens={} start_step={} steps_executed={} end_step={} steps={} trainable_scope=ppo_actor_critic_heads trainable_params={} forward_dev={} bwd_dev={} opt_dev={} actor_loss_init={:.6} actor_loss_final={:.6} critic_loss_init={:.6} critic_loss_final={:.6} mean_kl={:.6} kl_applied_count={} actor_l2_delta={:.6} critic_l2_delta={:.6}",
            rep.backend,
            rep.model_id,
            &rep.base_sha256[..12],
            rep.reward_source_label,
            &rep.reward_digest_sha256[..12],
            rep.trajectories_used,
            rew_summary.join(","),
            rep.tokens,
            rep.start_step,
            rep.steps_executed,
            rep.end_step,
            rep.steps_executed,
            rep.trainable_params,
            rep.forward_dev,
            rep.bwd_dev,
            rep.opt_dev,
            rep.actor_loss_init,
            rep.actor_loss_final,
            rep.critic_loss_init,
            rep.critic_loss_final,
            rep.mean_kl,
            rep.kl_applied_count,
            rep.actor_l2_delta,
            rep.critic_l2_delta,
        ));
    }
    if let Some(path) = extract_opt_str(args, "--trajectory")? {
        let raw = std::fs::read_to_string(path)
            .map_err(|_| CoreError::Config("failed to read --trajectory JSONL file"))?;
        let mut rewards = Vec::new();
        let mut values = Vec::new();
        let mut ratios = Vec::new();
        let mut kls = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = parse_json(trimmed)?;
            rewards.push(
                obj.get("reward")
                    .and_then(RsiJson::as_f64)
                    .ok_or(CoreError::ArtifactVerify("PPO row missing finite `reward`"))?,
            );
            values.push(
                obj.get("value")
                    .and_then(RsiJson::as_f64)
                    .ok_or(CoreError::ArtifactVerify("PPO row missing finite `value`"))?,
            );
            ratios.push(
                obj.get("ratio")
                    .and_then(RsiJson::as_f64)
                    .ok_or(CoreError::ArtifactVerify("PPO row missing finite `ratio`"))?,
            );
            kls.push(
                obj.get("kl")
                    .and_then(RsiJson::as_f64)
                    .ok_or(CoreError::ArtifactVerify("PPO row missing finite `kl`"))?,
            );
        }
        let rep = run_ppo_actor_critic_step(
            &rewards,
            &mut values,
            0.0,
            &ratios,
            &kls,
            beta_kl,
            PpoKlPlacement::InLossOnly,
            clip_delta,
            0.99,
            0.95,
            0.0,
            1.0,
            false,
            false,
            lr,
        )?;
        return Ok(format!(
            "tv-train ppo: mode=real-ppo steps={} actor_loss={:.6} critic_loss={:.6} kl_applied_count={}",
            rewards.len(),
            rep.actor_loss,
            rep.critic_loss,
            rep.kl_applied_count,
        ));
    }
    if !has_flag(args, "--demo") {
        return Err(CoreError::Config(
            "ppo requires --trajectory <traj.jsonl> (or explicit --demo)",
        ));
    }
    let mut vals = vec![0.4_f64, 0.5_f64];
    let rep = run_ppo_actor_critic_step(
        &[1.0, 0.0],
        &mut vals,
        0.0,
        &[1.05, 0.98],
        &[0.02, 0.01],
        beta_kl,
        PpoKlPlacement::InLossOnly,
        clip_delta,
        0.99,
        0.95,
        0.0,
        1.0,
        false,
        false,
        lr,
    )?;
    Ok(format!(
        "tv-train ppo: mode=demo_unverified actor_loss={:.6} critic_loss={:.6} kl_applied_count={}",
        rep.actor_loss, rep.critic_loss, rep.kl_applied_count
    ))
}

fn run_bootstrap_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--outcomes",
            "--out",
            "--run-id",
            "--commit",
            "--scope",
            "--iterations",
            "--seed",
            "--min-delta-pp",
            "--backend",
        ],
        &["--demo"],
    )?;
    let _ = resolve_training_backend(args)?;
    let iterations = parse_opt_usize_strict(args, "--iterations", 10_000, 100)?;
    let seed = parse_opt_u64_strict(args, "--seed", 42)?;
    let min_delta_pp = parse_opt_f64_strict(args, "--min-delta-pp", 5.0, None)?;
    if let Some(outcomes_path) = extract_opt_str(args, "--outcomes")? {
        let raw = std::fs::read_to_string(outcomes_path)
            .map_err(|_| CoreError::Config("failed to read --outcomes JSONL file"))?;
        let mut outcomes = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = parse_json(trimmed)?;
            let root_task = required_str(&obj, "root_task")?.to_string();
            let base_passed = match obj.get("base_passed") {
                Some(RsiJson::Bool(b)) => *b,
                _ => {
                    return Err(CoreError::ArtifactVerify(
                        "bootstrap outcome missing boolean `base_passed`",
                    ));
                }
            };
            let cand_passed = match obj.get("cand_passed") {
                Some(RsiJson::Bool(b)) => *b,
                _ => {
                    return Err(CoreError::ArtifactVerify(
                        "bootstrap outcome missing boolean `cand_passed`",
                    ));
                }
            };
            outcomes.push(PairedTaskOutcome {
                root_task,
                base_passed,
                cand_passed,
            });
        }
        let rep = evaluate_paired_cluster_bootstrap(&outcomes, iterations, seed, min_delta_pp)?;
        let mut bundle_info = String::from("none");
        if let Some(out_root) = extract_opt_str(args, "--out")? {
            let run_id = extract_opt_str(args, "--run-id")?
                .ok_or(CoreError::Config(
                    "bootstrap --out <evidence_dir> requires explicit --run-id <id>",
                ))?
                .to_string();
            let commit_sha = extract_opt_str(args, "--commit")?
                .unwrap_or("unknown")
                .to_string();
            let scope = extract_opt_str(args, "--scope")?
                .unwrap_or("blind_eval")
                .to_string();
            let decision = ThreeWayReleaseDecision {
                run_id: run_id.clone(),
                commit_sha,
                scope,
                highest_verified_level: if rep.meets_gain_threshold && rep.total_tasks >= 20 {
                    "BLIND_GAIN_PROVEN".to_string()
                } else {
                    "IMPLEMENTATION_VERIFIED_ONLY".to_string()
                },
                implementation_ready: true,
                model_net_gain_proven: rep.meets_gain_threshold && rep.total_tasks >= 20,
                deploy_ready: false,
            };
            let bundle_sha = write_immutable_evidence_bundle(Path::new(out_root), &decision)?;
            let ev_dir = Path::new(out_root).join(&run_id);
            let boot_json = format!(
                "{{\"run_id\":\"{}\",\"decision_sha256\":\"{}\",\"total_tasks\":{},\"clusters\":{},\"both_pass\":{},\"cand_only\":{},\"base_only\":{},\"both_fail\":{},\"base_rate\":{:.6},\"cand_rate\":{:.6},\"delta_pp\":{:.4},\"ci95_low_pp\":{:.4},\"ci95_high_pp\":{:.4},\"bootstrap_iters\":{},\"seed\":{},\"meets_gain_threshold\":{}}}\n",
                run_id,
                bundle_sha,
                rep.total_tasks,
                rep.clusters,
                rep.both_pass,
                rep.cand_only,
                rep.base_only,
                rep.both_fail,
                rep.base_rate,
                rep.cand_rate,
                rep.delta_pp,
                rep.ci95_low_pp,
                rep.ci95_high_pp,
                rep.bootstrap_iters,
                rep.seed,
                rep.meets_gain_threshold,
            );
            std::fs::write(ev_dir.join("bootstrap.json"), boot_json.as_bytes()).map_err(|_| {
                CoreError::ArtifactVerify("failed to write bootstrap.json into evidence bundle")
            })?;
            bundle_info = ev_dir.display().to_string();
        }
        return Ok(format!(
            "tv-train bootstrap: mode=real-bootstrap tasks={} clusters={} both_pass={} cand_only={} base_only={} both_fail={} delta_pp={:.2} ci95=[{:.2},{:.2}] meets_gain={} iters={} evidence={}",
            rep.total_tasks,
            rep.clusters,
            rep.both_pass,
            rep.cand_only,
            rep.base_only,
            rep.both_fail,
            rep.delta_pp,
            rep.ci95_low_pp,
            rep.ci95_high_pp,
            rep.meets_gain_threshold,
            rep.bootstrap_iters,
            bundle_info,
        ));
    }
    if !has_flag(args, "--demo") {
        return Err(CoreError::Config(
            "bootstrap requires --outcomes <paired.jsonl> (or explicit --demo)",
        ));
    }
    let outcomes: Vec<PairedTaskOutcome> = (0..20_u32)
        .map(|i| PairedTaskOutcome {
            root_task: format!("task-{}", i / 2),
            base_passed: i < 8,
            cand_passed: i < 16,
        })
        .collect();
    let rep = evaluate_paired_cluster_bootstrap(&outcomes, iterations, seed, min_delta_pp)?;
    Ok(format!(
        "tv-train bootstrap: mode=demo_unverified tasks={} clusters={} delta_pp={:.2} ci95=[{:.2},{:.2}] meets_gain={} iters={}",
        rep.total_tasks,
        rep.clusters,
        rep.delta_pp,
        rep.ci95_low_pp,
        rep.ci95_high_pp,
        rep.meets_gain_threshold,
        rep.bootstrap_iters,
    ))
}

fn run_ddp_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--model",
            "--dataset",
            "--world-size",
            "--steps",
            "--lr",
            "--max-seq-len",
            "--seed",
            "--run-id",
            "--inject-fault",
            "--resume-ckpt",
            "--save-ckpt",
            "--backend",
        ],
        &["--verify-parity", "--demo", "--strict"],
    )?;
    let (req_be, act_be) = resolve_training_backend(args)?;
    let model_opt = extract_opt_str(args, "--model")?;
    let ds_opt = extract_opt_str(args, "--dataset")?;
    let is_demo = has_flag(args, "--demo");
    let is_strict = has_flag(args, "--strict");
    if is_strict && is_demo {
        return Err(CoreError::Config(
            "strict DDP refuses --demo synthetic mode",
        ));
    }
    // P0-3: `--model` and `--dataset` must be provided as a pair; synthetic micro mode requires explicit `--demo`.
    match (model_opt, ds_opt) {
        (Some(_), None) => {
            return Err(CoreError::Config(
                "tv-train ddp with --model requires paired --dataset <prx.jsonl>",
            ));
        }
        (None, Some(_)) => {
            return Err(CoreError::Config(
                "tv-train ddp with --dataset requires paired --model <hf-dir>",
            ));
        }
        (None, None) if !is_demo => {
            return Err(CoreError::Config(
                "tv-train ddp requires paired --model <hf-dir> --dataset <prx.jsonl> (or explicit --demo)",
            ));
        }
        _ => {}
    }
    let cfg = crate::rsi_m4_trainers::DdpTrainConfig {
        world_size: parse_opt_usize_strict(args, "--world-size", 2, 2)?,
        steps: parse_opt_usize_strict(args, "--steps", 3, 1)?,
        lr: parse_opt_f64_strict(args, "--lr", 5e-3, Some(0.0))?,
        max_seq_len: parse_opt_usize_strict(args, "--max-seq-len", 128, 2)?,
        seed: parse_opt_u64_strict(args, "--seed", 42)?,
        run_id: extract_opt_str(args, "--run-id")?
            .unwrap_or("ddp-run")
            .to_string(),
        use_cuda: act_be == "cuda",
        verify_parity: has_flag(args, "--verify-parity"),
        inject_fault: crate::rsi_m4_trainers::DdpFaultInjection::parse(extract_opt_str(
            args,
            "--inject-fault",
        )?)?,
    };
    let rep = crate::rsi_m4_trainers::run_ddp_training(
        model_opt.map(Path::new),
        ds_opt.map(Path::new),
        &cfg,
        extract_opt_str(args, "--resume-ckpt")?.map(Path::new),
        extract_opt_str(args, "--save-ckpt")?.map(Path::new),
    )?;
    let mode_tag = if model_opt.is_some() {
        "real-ddp-cpu-ccl"
    } else {
        "demo_unverified"
    };
    let parity_str = rep
        .parity_vs_single_rank_diff
        .map_or_else(|| "none".to_string(), |v| format!("{v:.3e}"));
    Ok(format!(
        "tv-train ddp: mode={mode_tag} requested_backend={req_be} actual_backend={} model={} base_sha256={} world_size={} start_step={} steps_applied={} end_step={} steps_skipped_nonfinite={} global_tokens={} loss_start={:.6} loss_end={:.6} max_rank_diff={:.3e} single_rank_parity={parity_str} param_l2_delta={:.6}",
        rep.backend,
        rep.model_id,
        &rep.base_sha256[..12],
        rep.world_size,
        rep.start_step,
        rep.steps_applied,
        rep.end_step,
        rep.steps_skipped_nonfinite,
        rep.global_tokens_per_step,
        rep.loss_start,
        rep.loss_end,
        rep.max_rank_weight_diff,
        rep.param_l2_delta,
    ))
}

fn run_inkling_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--loops",
            "--hidden-dim",
            "--seq-len",
            "--rank",
            "--alpha",
            "--steps",
            "--lr",
            "--seed",
            "--run-id",
            "--resume-ckpt",
            "--save-ckpt",
            "--backend",
        ],
        &["--strict"],
    )?;
    let (req_be, _) = resolve_training_backend(args)?;
    // P0-3: Inkling loop trainer executes on host CPU arrays — NEVER claim CUDA when probed!
    if req_be == "cuda" {
        return Err(CoreError::Unsupported(
            "inkling loop trainer runs on CPU synthetic arrays only (CUDA backward not wired; pass --backend cpu)",
        ));
    }
    let cfg = crate::rsi_m4_trainers::InklingTrainConfig {
        num_loops: parse_opt_usize_strict(args, "--loops", 3, 1)?,
        hidden_dim: parse_opt_usize_strict(args, "--hidden-dim", 16, 4)?,
        seq_len: parse_opt_usize_strict(args, "--seq-len", 8, 4)?,
        rank: parse_opt_usize_strict(args, "--rank", 4, 1)?,
        alpha: parse_opt_f64_strict(args, "--alpha", 8.0, Some(0.0))? as f32,
        steps: parse_opt_usize_strict(args, "--steps", 6, 1)?,
        lr: parse_opt_f64_strict(args, "--lr", 1e-2, Some(0.0))?,
        seed: parse_opt_u64_strict(args, "--seed", 42)?,
        run_id: extract_opt_str(args, "--run-id")?
            .unwrap_or("inkling-run")
            .to_string(),
    };
    let rep = crate::rsi_m4_trainers::run_inkling_loop_training(
        &cfg,
        extract_opt_str(args, "--resume-ckpt")?.map(Path::new),
        extract_opt_str(args, "--save-ckpt")?.map(Path::new),
    )?;
    Ok(format!(
        "tv-train inkling: mode=synthetic-cpu-inkling requested_backend={req_be} actual_backend=cpu loops={} hidden_dim={} seq_len={} rank={} start_step={} steps_executed={} end_step={} steps={} lora_targets={} loss_start={:.6} loss_end={:.6} param_l2_delta={:.6} detach_exact_diff={:.3e}",
        rep.num_loops,
        rep.hidden_dim,
        rep.seq_len,
        rep.rank,
        rep.start_step,
        rep.steps_executed,
        rep.end_step,
        rep.steps_executed,
        rep.lora_targets_updated,
        rep.loss_start,
        rep.loss_end,
        rep.param_l2_delta,
        rep.detach_exact_diff,
    ))
}

fn run_moe_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--experts",
            "--top-k",
            "--hidden-dim",
            "--tokens",
            "--rank",
            "--alpha",
            "--route-scale",
            "--steps",
            "--lr",
            "--seed",
            "--run-id",
            "--resume-ckpt",
            "--save-ckpt",
            "--backend",
        ],
        &["--strict"],
    )?;
    let (req_be, _) = resolve_training_backend(args)?;
    // P0-3: MoE trainer executes on host CPU arrays — NEVER claim CUDA when probed!
    if req_be == "cuda" {
        return Err(CoreError::Unsupported(
            "moe trainer runs on CPU synthetic arrays only (CUDA backward not wired; pass --backend cpu)",
        ));
    }
    let cfg = crate::rsi_m4_trainers::MoeTrainConfig {
        num_experts: parse_opt_usize_strict(args, "--experts", 4, 2)?,
        top_k: parse_opt_usize_strict(args, "--top-k", 2, 1)?,
        hidden_dim: parse_opt_usize_strict(args, "--hidden-dim", 16, 4)?,
        num_tokens: parse_opt_usize_strict(args, "--tokens", 8, 1)?,
        rank: parse_opt_usize_strict(args, "--rank", 4, 1)?,
        alpha: parse_opt_f64_strict(args, "--alpha", 8.0, Some(0.0))? as f32,
        route_scale: parse_opt_f64_strict(args, "--route-scale", 2.5, Some(0.0))?,
        steps: parse_opt_usize_strict(args, "--steps", 6, 1)?,
        lr: parse_opt_f64_strict(args, "--lr", 1e-2, Some(0.0))?,
        seed: parse_opt_u64_strict(args, "--seed", 42)?,
        run_id: extract_opt_str(args, "--run-id")?
            .unwrap_or("moe-run")
            .to_string(),
    };
    let rep = crate::rsi_m4_trainers::run_moe_training(
        &cfg,
        extract_opt_str(args, "--resume-ckpt")?.map(Path::new),
        extract_opt_str(args, "--save-ckpt")?.map(Path::new),
    )?;
    Ok(format!(
        "tv-train moe: mode=synthetic-cpu-moe requested_backend={req_be} actual_backend=cpu experts={} top_k={} hidden_dim={} tokens={} dropped_tokens={} active_experts={} empty_experts={} start_step={} steps_executed={} end_step={} steps={} loss_start={:.6} loss_end={:.6} param_l2_delta={:.6} detach_exact_diff={:.3e}",
        rep.num_experts,
        rep.top_k,
        rep.hidden_dim,
        rep.num_tokens,
        rep.dropped_tokens,
        rep.active_experts_seen,
        rep.empty_experts_seen,
        rep.start_step,
        rep.steps_executed,
        rep.end_step,
        rep.steps_executed,
        rep.loss_start,
        rep.loss_end,
        rep.param_l2_delta,
        rep.detach_exact_diff,
    ))
}
