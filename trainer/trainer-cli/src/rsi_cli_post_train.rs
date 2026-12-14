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
        let outcome_raw = obj
            .get("attestation")
            .and_then(|a| a.get("outcome"))
            .and_then(RsiJson::as_str)
            .or_else(|| obj.get("outcome").and_then(RsiJson::as_str))
            .ok_or(CoreError::ArtifactVerify(
                "missing attestation.outcome in tv-evidence-v1",
            ))?;
        let suite_intact = obj
            .get("attestation")
            .map(|a| json_bool(a.get("suite_intact"), true))
            .unwrap_or(true);
        let outcome = if !suite_intact {
            ExecutionOutcome::TestSuiteTampered
        } else {
            parse_execution_outcome(outcome_raw)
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
        "bootstrap" => Ok(Some(run_bootstrap_cli(args)?)),
        _ => Ok(None),
    }
}

fn run_rft_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--evidence",
            "--out",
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
        let eligible_cnt = rewards.iter().filter(|r| r.evidence_valid).count();
        return Ok(format!(
            "tv-train rft: mode=real-rft schema={} total={} eligible={} invalid={} kept_rft={} group_eligible_grpo={} max_pos_per_task={}",
            SCHEMA_REWARD_V1,
            rewards.len(),
            eligible_cnt,
            summary.quarantined_invalid,
            kept.len(),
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
            "--clip-delta",
            "--beta-kl",
            "--lr",
            "--backend",
        ],
        &["--demo"],
    )?;
    let _ = resolve_training_backend(args)?;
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

fn run_score_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(args, &["--model", "--backend"], &["--demo"])?;
    let _ = resolve_training_backend(args)?;
    if let Some(model_dir) = extract_opt_str(args, "--model")? {
        let engine = tensvode_engine_sdk::load_local_model_engine(Path::new(model_dir))?;
        let dist = DistributionSpec::default();
        let rep = score_frozen_sequence(
            engine.model(),
            "hf-model-score",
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
    validate_known_flags(args, &["--pairs", "--backend"], &["--demo"])?;
    let _ = resolve_training_backend(args)?;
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
    validate_known_flags(args, &["--steps", "--threshold", "--backend"], &["--demo"])?;
    let _ = resolve_training_backend(args)?;
    let threshold = parse_opt_f64_strict(args, "--threshold", 0.5, Some(0.0))?;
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
            "--trajectory",
            "--clip-delta",
            "--beta-kl",
            "--lr",
            "--backend",
        ],
        &["--demo"],
    )?;
    let _ = resolve_training_backend(args)?;
    let clip_delta = parse_opt_f64_strict(args, "--clip-delta", 0.2, Some(0.0))?;
    let beta_kl = parse_opt_f64_strict(args, "--beta-kl", 0.05, None)?;
    let lr = parse_opt_f64_strict(args, "--lr", 0.1, Some(0.0))?;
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
