//! TV-01, TV-02, TV-08 CLI handlers:
//! - `tv-train pair`: strict 1-to-1 pairing of base and candidate single-side eval outputs.
//! - `tv-train bootstrap`: independent-cluster paired bootstrap with duplicate & origin-cluster gates.
//! - `tv-train release-approve`: signed `tv-release-approval-v1` manifest generator binding eval,
//!   bootstrap, candidate, base model, deploy domain, expiry, and expected generation.

use std::collections::BTreeMap;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    LoadedLoraAdapter, ReleaseApprovalManifest, TV_RELEASE_APPROVAL_SCHEMA_V1,
    compute_model_identity_receipt,
};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};

use crate::rsi_advanced_pt::{
    StrictBootstrapPolicy, ThreeWayReleaseDecision, VerifiedPairedOutcome,
    evaluate_paired_cluster_bootstrap_strict, write_immutable_evidence_bundle,
};
use crate::rsi_eval::pair_eval_outcomes_strict;
use crate::rsi_json::{RsiJson, parse_json};
use crate::{
    extract_opt_str, has_flag, parse_opt_f64_strict, parse_opt_u64_strict, parse_opt_usize_strict,
    resolve_training_backend, validate_known_flags,
};

fn req_str<'a>(obj: &'a RsiJson, key: &str) -> CoreResult<&'a str> {
    obj.get(key)
        .and_then(RsiJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or(CoreError::ArtifactVerify("missing required string field"))
}

fn load_trusted_task_manifest(path: &Path) -> CoreResult<(String, BTreeMap<String, String>)> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        CoreError::IoError(format!(
            "failed to read --task-manifest {}: {e}",
            path.display()
        ))
    })?;
    let digest = hex_lower(&sha256(raw.as_bytes()));
    let mut map = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj = parse_json(trimmed)?;
        let task_id = req_str(&obj, "root_task")
            .or_else(|_| req_str(&obj, "task_id"))?
            .to_string();
        let origin = req_str(&obj, "origin_cluster")
            .or_else(|_| req_str(&obj, "origin_task"))?
            .to_string();
        if map.insert(task_id, origin).is_some() {
            return Err(CoreError::ArtifactVerify(
                "duplicate task_id in --task-manifest",
            ));
        }
    }
    if map.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "--task-manifest contained zero task entries",
        ));
    }
    Ok((digest, map))
}

/// TV-02: `tv-train pair --base-eval <a.jsonl> --cand-eval <b.jsonl> --out <paired.jsonl>`
pub fn run_pair_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &["--base-eval", "--cand-eval", "--out", "--train-dataset"],
        &["--allow-same-model"],
    )?;
    let base_eval = extract_opt_str(args, "--base-eval")?.ok_or(CoreError::Config(
        "tv-train pair requires --base-eval <base-outcomes.jsonl>",
    ))?;
    let cand_eval = extract_opt_str(args, "--cand-eval")?.ok_or(CoreError::Config(
        "tv-train pair requires --cand-eval <cand-outcomes.jsonl>",
    ))?;
    let out_path = extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
        "tv-train pair requires --out <paired-outcomes.jsonl>",
    ))?;
    let train_ds = extract_opt_str(args, "--train-dataset")?.map(Path::new);
    let allow_same = has_flag(args, "--allow-same-model");
    let rep = pair_eval_outcomes_strict(
        Path::new(base_eval),
        Path::new(cand_eval),
        Path::new(out_path),
        train_ds,
        allow_same,
    )?;
    Ok(format!(
        "tv-train pair: paired={} clusters={} dataset_sha256={} base_sha256={} base_adapter={} cand_adapter={} eval_budget={} paired_sha256={}",
        rep.paired_count,
        rep.unique_clusters,
        &rep.dataset_sha256[..rep.dataset_sha256.len().min(12)],
        &rep.base_model_sha256[..rep.base_model_sha256.len().min(12)],
        &rep.base_adapter_sha256[..rep.base_adapter_sha256.len().min(12)],
        &rep.cand_adapter_sha256[..rep.cand_adapter_sha256.len().min(12)],
        rep.eval_budget,
        &rep.paired_sha256[..12],
    ))
}

/// TV-01: Strict independent-cluster `tv-train bootstrap` rejecting duplicate `(root_task, trial_id)`
/// rows and gating `BLIND_GAIN_PROVEN` strictly on `independent_clusters >= min_clusters`.
pub fn run_bootstrap_strict_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--outcomes",
            "--task-manifest",
            "--out",
            "--run-id",
            "--commit",
            "--scope",
            "--iterations",
            "--seed",
            "--min-delta-pp",
            "--min-clusters",
            "--backend",
        ],
        &["--demo", "--dedupe-duplicates"],
    )?;
    let _ = resolve_training_backend(args)?;
    let iterations = parse_opt_usize_strict(args, "--iterations", 10_000, 100)?;
    let seed = parse_opt_u64_strict(args, "--seed", 42)?;
    let min_delta_pp = parse_opt_f64_strict(args, "--min-delta-pp", 5.0, None)?;
    let min_clusters = parse_opt_usize_strict(args, "--min-clusters", 20, 1)?;
    let reject_dups = !has_flag(args, "--dedupe-duplicates");

    if let Some(outcomes_path) = extract_opt_str(args, "--outcomes")? {
        let raw = std::fs::read_to_string(outcomes_path)
            .map_err(|_| CoreError::Config("failed to read --outcomes JSONL file"))?;
        let outcomes_sha256 = hex_lower(&sha256(raw.as_bytes()));
        let (manifest_sha256, trusted_map) = match extract_opt_str(args, "--task-manifest")? {
            Some(mp) => {
                let (d, m) = load_trusted_task_manifest(Path::new(mp))?;
                (d, Some(m))
            }
            None => ("none".to_string(), None),
        };
        let mut outcomes = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = parse_json(trimmed)?;
            let root_task = req_str(&obj, "root_task")?.to_string();
            let trial_id = obj
                .get("trial_id")
                .and_then(RsiJson::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("trial-0")
                .to_string();
            let origin_cluster = obj
                .get("origin_cluster")
                .or_else(|| obj.get("origin_task"))
                .and_then(RsiJson::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&root_task)
                .to_string();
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
            outcomes.push(VerifiedPairedOutcome {
                root_task,
                trial_id,
                origin_cluster,
                base_passed,
                cand_passed,
            });
        }
        let policy = StrictBootstrapPolicy {
            bootstrap_iters: iterations,
            seed,
            min_delta_pp,
            min_independent_clusters: min_clusters,
            reject_duplicate_task_trials: reject_dups,
        };
        let rep =
            evaluate_paired_cluster_bootstrap_strict(&outcomes, trusted_map.as_ref(), &policy)?;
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
                highest_verified_level: if rep.blind_gain_proven {
                    "BLIND_GAIN_PROVEN".to_string()
                } else {
                    "IMPLEMENTATION_VERIFIED_ONLY".to_string()
                },
                implementation_ready: true,
                model_net_gain_proven: rep.blind_gain_proven,
                deploy_ready: false,
            };
            let bundle_sha = write_immutable_evidence_bundle(Path::new(out_root), &decision)?;
            let ev_dir = Path::new(out_root).join(&run_id);
            let ci_lo_json = if rep.ci95_low_pp.is_finite() {
                format!("{:.4}", rep.ci95_low_pp)
            } else {
                "null".to_string()
            };
            let boot_json = format!(
                "{{\"schema_version\":\"tv-bootstrap-v2\",\"run_id\":\"{}\",\"decision_sha256\":\"{}\",\"outcomes_sha256\":\"{}\",\"manifest_sha256\":\"{}\",\"raw_records\":{},\"duplicate_rows_rejected\":{},\"unique_task_trials\":{},\"unique_tasks\":{},\"independent_clusters\":{},\"min_independent_clusters\":{},\"both_pass\":{},\"cand_only\":{},\"base_only\":{},\"both_fail\":{},\"base_rate\":{:.6},\"cand_rate\":{:.6},\"row_weighted_delta_pp\":{:.4},\"project_equal_weight_delta_pp\":{:.4},\"delta_pp\":{:.4},\"ci95_low_pp\":{},\"ci95_high_pp\":{:.4},\"bootstrap_iters\":{},\"seed\":{},\"min_delta_pp\":{:.4},\"meets_cluster_floor\":{},\"meets_gain_threshold\":{},\"blind_gain_proven\":{}}}\n",
                run_id,
                bundle_sha,
                outcomes_sha256,
                manifest_sha256,
                rep.raw_records,
                rep.duplicate_rows_rejected,
                rep.unique_task_trials,
                rep.unique_tasks,
                rep.independent_clusters,
                rep.min_independent_clusters,
                rep.both_pass,
                rep.cand_only,
                rep.base_only,
                rep.both_fail,
                rep.base_rate,
                rep.cand_rate,
                rep.row_weighted_delta_pp,
                rep.project_equal_weight_delta_pp,
                rep.delta_pp,
                ci_lo_json,
                rep.ci95_high_pp,
                rep.bootstrap_iters,
                rep.seed,
                min_delta_pp,
                rep.meets_cluster_floor,
                rep.meets_gain_threshold,
                rep.blind_gain_proven,
            );
            std::fs::write(ev_dir.join("bootstrap.json"), boot_json.as_bytes()).map_err(|_| {
                CoreError::ArtifactVerify("failed to write bootstrap.json into evidence bundle")
            })?;
            bundle_info = ev_dir.display().to_string();
        }
        return Ok(format!(
            "tv-train bootstrap: mode=real-bootstrap tasks={} unique_tasks={} clusters={} min_clusters={} both_pass={} cand_only={} base_only={} both_fail={} delta_pp={:.2} ci95=[{:.2},{:.2}] meets_gain={} blind_gain_proven={} iters={} evidence={}",
            rep.unique_task_trials,
            rep.unique_tasks,
            rep.independent_clusters,
            rep.min_independent_clusters,
            rep.both_pass,
            rep.cand_only,
            rep.base_only,
            rep.both_fail,
            rep.delta_pp,
            rep.ci95_low_pp,
            rep.ci95_high_pp,
            rep.meets_gain_threshold,
            rep.blind_gain_proven,
            rep.bootstrap_iters,
            bundle_info,
        ));
    }
    if !has_flag(args, "--demo") {
        return Err(CoreError::Config(
            "bootstrap requires --outcomes <paired.jsonl> (or explicit --demo)",
        ));
    }
    let outcomes: Vec<VerifiedPairedOutcome> = (0..20_u32)
        .map(|i| VerifiedPairedOutcome {
            root_task: format!("task-{i}"),
            trial_id: "trial-0".to_string(),
            origin_cluster: format!("cluster-{i}"),
            base_passed: i < 8,
            cand_passed: i < 16,
        })
        .collect();
    let policy = StrictBootstrapPolicy {
        bootstrap_iters: iterations,
        seed,
        min_delta_pp,
        min_independent_clusters: min_clusters,
        reject_duplicate_task_trials: true,
    };
    let rep = evaluate_paired_cluster_bootstrap_strict(&outcomes, None, &policy)?;
    Ok(format!(
        "tv-train bootstrap: mode=demo_unverified tasks={} clusters={} delta_pp={:.2} ci95=[{:.2},{:.2}] meets_gain={} blind_gain_proven={} iters={}",
        rep.unique_task_trials,
        rep.independent_clusters,
        rep.delta_pp,
        rep.ci95_low_pp,
        rep.ci95_high_pp,
        rep.meets_gain_threshold,
        rep.blind_gain_proven,
        rep.bootstrap_iters,
    ))
}

/// TV-08: Issues a signed `tv-release-approval-v1` manifest binding evidence dir, candidate,
/// base model, deploy domain, expiry, and expected generation for production hot-swap activation.
pub fn run_release_approve_cli(args: &[String]) -> CoreResult<String> {
    validate_known_flags(
        args,
        &[
            "--evidence-dir",
            "--candidate",
            "--base-model",
            "--out",
            "--secret",
            "--issuer",
            "--domain",
            "--expected-generation",
            "--ttl-secs",
        ],
        &[],
    )?;
    let ev_dir = Path::new(
        extract_opt_str(args, "--evidence-dir")?.ok_or(CoreError::Config(
            "release-approve requires --evidence-dir <evidence/run_id>",
        ))?,
    );
    let cand_dir = Path::new(
        extract_opt_str(args, "--candidate")?.ok_or(CoreError::Config(
            "release-approve requires --candidate <adapter-dir>",
        ))?,
    );
    let base_dir = Path::new(
        extract_opt_str(args, "--base-model")?.ok_or(CoreError::Config(
            "release-approve requires --base-model <hf-dir>",
        ))?,
    );
    let out_path = Path::new(extract_opt_str(args, "--out")?.ok_or(CoreError::Config(
        "release-approve requires --out <approval.json>",
    ))?);
    let secret = extract_opt_str(args, "--secret")?.ok_or(CoreError::Config(
        "release-approve requires --secret <mac-secret>",
    ))?;
    let issuer = extract_opt_str(args, "--issuer")?
        .unwrap_or("sylvode-release-authority")
        .to_string();
    let deploy_domain = extract_opt_str(args, "--domain")?
        .unwrap_or("prod-default")
        .to_string();
    let expected_generation = parse_opt_u64_strict(args, "--expected-generation", 1)?;
    let ttl_secs = parse_opt_u64_strict(args, "--ttl-secs", 3600)?;

    let boot_bytes = std::fs::read(ev_dir.join("bootstrap.json"))
        .map_err(|e| CoreError::IoError(format!("missing bootstrap.json in evidence dir: {e}")))?;
    let boot_str = std::str::from_utf8(&boot_bytes)
        .map_err(|_| CoreError::ArtifactVerify("bootstrap.json is not UTF-8"))?;
    let boot_obj = parse_json(boot_str)?;
    let run_id = req_str(&boot_obj, "run_id")?.to_string();
    let eval_digest = boot_obj
        .get("outcomes_sha256")
        .and_then(RsiJson::as_str)
        .unwrap_or("unknown")
        .to_string();
    let gain_proven = matches!(boot_obj.get("blind_gain_proven"), Some(RsiJson::Bool(true)));
    if !gain_proven {
        return Err(CoreError::ArtifactVerify(
            "release-approve refused: bootstrap.json has blind_gain_proven != true",
        ));
    }

    let base_rec = compute_model_identity_receipt(Some(base_dir), "base", "cpu", None, None)?;
    let loaded = LoadedLoraAdapter::load_from_dir(cand_dir)?;
    if loaded.base_sha256() != base_rec.base_sha256 {
        return Err(CoreError::ArtifactVerify(
            "release-approve refused: candidate base_sha256 does not match --base-model",
        ));
    }
    let now_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut manifest = ReleaseApprovalManifest {
        schema_version: TV_RELEASE_APPROVAL_SCHEMA_V1.to_string(),
        issuer,
        run_id,
        deploy_domain,
        base_sha256: base_rec.base_sha256,
        candidate_sha256: loaded.adapter_sha256().to_string(),
        eval_digest_sha256: eval_digest,
        bootstrap_digest_sha256: hex_lower(&sha256(&boot_bytes)),
        expected_generation,
        issued_at_unix: now_unix,
        expires_at_unix: now_unix.saturating_add(ttl_secs),
        model_net_gain_proven: true,
        signature_sha256: String::new(),
    };
    manifest.sign(secret);
    manifest.save_to_path(out_path)?;
    Ok(format!(
        "tv-train release-approve: schema={} run_id={} domain={} base_sha256={} candidate_sha256={} expected_generation={} signature={} out={}",
        manifest.schema_version,
        manifest.run_id,
        manifest.deploy_domain,
        &manifest.base_sha256[..12],
        &manifest.candidate_sha256[..12],
        manifest.expected_generation,
        &manifest.signature_sha256[..12],
        out_path.display(),
    ))
}
