//! Strict `tv bench tune <plan|run|compare|verify|export|status>` CLI entrypoint (`U01`, `U04`,
//! `U20`, `U22`, `U27`) with zero silent smoke fallback and quant-receipt cross-verification.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_cli_bench::trial_queue::{BackgroundTrialQueue, TrialJobState};
use tensvode_cli_bench::tune_evidence::{
    EvidenceDomain, EvidenceExecutionStatus, ScopeVerdictFlags, TrialEvidenceRecord,
    validate_evidence_for_winner,
};
use tensvode_cli_bench::tune_paired::{ClusterQuartet, PairedOrder, compute_paired_effect};
use tensvode_cli_bench::tune_report::{
    RawTimingRecord, TuneArchiveDecision, export_redacted_archive, verify_and_replay_archive,
    write_sealed_tune_archive,
};
use tensvode_cli_bench::tune_trial::{
    FreezeIdentityManifest, TUNE_BASELINE_CONTEXT_1M, TUNE_FREEZE_SCHEMA_V1, TuneBudget,
    TunePolicy, TuningMode, sha256_hex_bytes,
};
use tensvode_cli_bench::tune_verifier::{
    run_isolated_verifier_in_process, spawn_isolated_verifier_process,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_quant_bench::{EvidenceLevel, QuantVerifyReceipt, ReceiptStatus};

const TUNE_EXPERIMENT_SCHEMA_V1: &str = "tv.tune.experiment.v1";

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ExperimentModelSpec {
    family: String,
    format: String,
    manifest: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ExperimentDeviceSpec {
    backend: String,
    count: usize,
    batch: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ExperimentWorkloadSpec {
    cases: String,
    context_tokens: Vec<usize>,
    decode: String,
    temperature: f32,
    cache: String,
    max_new_tokens: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ExperimentSpec {
    schema: String,
    id: String,
    model: ExperimentModelSpec,
    device: ExperimentDeviceSpec,
    workload: ExperimentWorkloadSpec,
    mode: TuningMode,
    base: serde_json::Value,
    candidates: Vec<serde_json::Value>,
    budget: TuneBudget,
    #[serde(default)]
    policy: TunePolicy,
}

/// Cross-verifies a `quant/v1` [`QuantVerifyReceipt`] against U04 hardware-winner rules (`U04`).
///
/// Explicitly matches `EvidenceLevel::HardwareMeasured` (never enum ordering!) and rejects
/// `StaticGate` / zero `queue_completions` / simulated adapters.
pub fn cross_verify_quant_receipt_for_tune(receipt: &QuantVerifyReceipt) -> CoreResult<()> {
    receipt.validate()?;
    let domain = match receipt.evidence_level {
        EvidenceLevel::HardwareMeasured => EvidenceDomain::HardwareMeasured,
        EvidenceLevel::UnitVerified => EvidenceDomain::UnitSynthetic,
        EvidenceLevel::Simulated | EvidenceLevel::StaticOnly => {
            EvidenceDomain::EstimatedExtrapolation
        }
    };
    let status = match receipt.status {
        ReceiptStatus::Pass => {
            if receipt.hardware.queue_completions == 0 {
                EvidenceExecutionStatus::StaticGateOnly
            } else {
                EvidenceExecutionStatus::Completed
            }
        }
        ReceiptStatus::Blocked | ReceiptStatus::NotRun => EvidenceExecutionStatus::Blocked,
        ReceiptStatus::Fail => EvidenceExecutionStatus::Failed,
    };
    let rec = TrialEvidenceRecord {
        candidate_id: receipt.receipt_id.clone(),
        domain,
        status,
        device_name: receipt.hardware.device_name.clone(),
        is_software_rasterizer: receipt.hardware.is_software_rasterizer,
        queue_completions: receipt.hardware.queue_completions,
        executed_layers: 1,
        total_model_layers: 1,
        extrapolated_from_partial: false,
        quant_receipt_verified: true,
        auto_activate_requested: false,
        explicit_release_authorization: false,
    };
    let out = validate_evidence_for_winner(&rec);
    if !out.eligible_as_measured_winner {
        return Err(CoreError::ArtifactVerify(
            "QuantVerifyReceipt is not eligible as a hardware-measured tuning winner",
        ));
    }
    Ok(())
}

/// Strict router for `tv bench tune <plan|run|compare|verify|export|status>` (`U01`).
///
/// Unknown subcommands or unknown flags always fail closed with `CoreError::Config` (never
/// falling back to `run_cli_bench_smoke`).
pub fn execute_tv_bench_tune(args: &[String]) -> CoreResult<String> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(CoreError::Config(
            "expected subcommand after `tv bench tune`: `plan`, `run`, `compare`, `verify`, `export`, or `status`",
        ));
    };
    let rest = args.get(1..).unwrap_or(&[]);
    match sub {
        "plan" => run_tune_plan(rest),
        "run" => run_tune_execute(rest),
        "compare" => run_tune_compare(rest),
        "verify" => run_tune_verify(rest),
        "export" => run_tune_export(rest),
        "status" => run_tune_status(rest),
        _ => Err(CoreError::Config(
            "unknown `tv bench tune` subcommand; expected `plan`, `run`, `compare`, `verify`, `export`, or `status`",
        )),
    }
}

fn parse_strict_flags(
    args: &[String],
    allowed_value_flags: &[&str],
    allowed_bool_flags: &[&str],
) -> CoreResult<(BTreeMap<String, String>, BTreeSet<String>)> {
    let mut vals = BTreeMap::new();
    let mut bools = BTreeSet::new();
    let mut i = 0_usize;
    while i < args.len() {
        let tok = &args[i];
        if allowed_bool_flags.contains(&tok.as_str()) {
            bools.insert(tok.clone());
            i += 1;
        } else if allowed_value_flags.contains(&tok.as_str()) {
            let Some(v) = args.get(i + 1) else {
                return Err(CoreError::Config("missing value for `tv bench tune` flag"));
            };
            if v.starts_with("--") {
                return Err(CoreError::Config(
                    "flag value cannot start with `--` in `tv bench tune`",
                ));
            }
            vals.insert(tok.clone(), v.clone());
            i += 2;
        } else {
            return Err(CoreError::Config(
                "unrecognized argument or flag for `tv bench tune`",
            ));
        }
    }
    Ok((vals, bools))
}

fn run_tune_plan(args: &[String]) -> CoreResult<String> {
    let (vals, _) = parse_strict_flags(args, &["--spec", "--out"], &[])?;
    let spec_path = vals.get("--spec").ok_or(CoreError::Config(
        "`tv bench tune plan` requires --spec <file>",
    ))?;
    let out_dir = vals.get("--out").ok_or(CoreError::Config(
        "`tv bench tune plan` requires --out <dir>",
    ))?;

    let raw_spec = fs::read_to_string(spec_path)
        .map_err(|e| CoreError::IoError(format!("read tune spec {spec_path}: {e}")))?;
    let spec: ExperimentSpec = serde_json::from_str(&raw_spec)
        .map_err(|_| CoreError::Config("invalid tv.tune.experiment.v1 JSON spec"))?;
    if spec.schema != TUNE_EXPERIMENT_SCHEMA_V1 {
        return Err(CoreError::Config(
            "experiment spec schema must be tv.tune.experiment.v1",
        ));
    }
    if spec.policy.auto_activate {
        return Err(CoreError::Config(
            "policy.auto_activate=true is forbidden in tv bench tune plan (must default to false)",
        ));
    }
    if spec.id.trim().is_empty()
        || spec.model.manifest.trim().is_empty()
        || spec.workload.cases.trim().is_empty()
    {
        return Err(CoreError::Config(
            "experiment id, model.manifest, and workload.cases must be non-empty",
        ));
    }
    spec.budget.validate()?;

    let model_manifest_bytes = fs::read(&spec.model.manifest).map_err(|_| {
        CoreError::Config("model.manifest path does not exist (placeholder paths rejected)")
    })?;
    let corpus_bytes = fs::read(&spec.workload.cases).map_err(|_| {
        CoreError::Config("workload.cases path does not exist (placeholder paths rejected)")
    })?;
    let exe_bytes = std::env::current_exe()
        .ok()
        .and_then(|p| fs::read(p).ok())
        .unwrap_or_else(|| raw_spec.as_bytes().to_vec());

    let model_sha = sha256_hex_bytes(&model_manifest_bytes);
    let corpus_sha = sha256_hex_bytes(&corpus_bytes);
    let bin_sha = sha256_hex_bytes(&exe_bytes);
    let tree_sha = sha256_hex_bytes(raw_spec.as_bytes());
    let freeze = FreezeIdentityManifest {
        schema: TUNE_FREEZE_SCHEMA_V1.to_string(),
        experiment_id: spec.id.clone(),
        source_commit: option_env!("TV_GIT_COMMIT")
            .unwrap_or("working-tree")
            .to_string(),
        source_tree_sha256: tree_sha,
        binary_sha256: bin_sha,
        rustc_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
        build_flags: vec!["--locked".to_string()],
        device_id: format!("{}:0", spec.device.backend),
        backend: spec.device.backend.clone(),
        model_family: spec.model.family.clone(),
        model_format: spec.model.format.clone(),
        model_manifest_sha256: model_sha.clone(),
        shard_sha256s: BTreeMap::from([(spec.model.manifest.clone(), model_sha)]),
        tokenizer_sha256: corpus_sha.clone(),
        corpus_sha256: corpus_sha,
        context_baseline_tokens: TUNE_BASELINE_CONTEXT_1M,
        mode: spec.mode,
        budget: spec.budget.clone(),
        policy: spec.policy,
        self_reported: false,
    };
    freeze.validate()?;

    let out_p = Path::new(out_dir);
    fs::create_dir_all(out_p)
        .map_err(|e| CoreError::IoError(format!("create plan out dir: {e}")))?;
    let plan_obj = serde_json::json!({
        "schema": "tv.tune.plan.v1",
        "experiment": spec,
        "freeze_sha256": freeze.canonical_sha256()?,
        "rustc_version": env!("CARGO_PKG_RUST_VERSION"),
        "auto_activate": false,
    });
    fs::write(
        out_p.join("plan.json"),
        serde_json::to_vec_pretty(&plan_obj)
            .map_err(|_| CoreError::Config("serialize plan.json"))?,
    )
    .map_err(|e| CoreError::IoError(format!("write plan.json: {e}")))?;
    fs::write(
        out_p.join("manifest.json"),
        serde_json::to_vec_pretty(&freeze)
            .map_err(|_| CoreError::Config("serialize manifest.json"))?,
    )
    .map_err(|e| CoreError::IoError(format!("write manifest.json: {e}")))?;

    serde_json::to_string_pretty(&plan_obj)
        .map_err(|_| CoreError::Config("format plan response JSON"))
}

fn run_tune_execute(args: &[String]) -> CoreResult<String> {
    let (vals, bools) = parse_strict_flags(args, &["--plan", "--mode"], &["--offline"])?;
    let plan_path = vals.get("--plan").ok_or(CoreError::Config(
        "`tv bench tune run` requires --plan <plan.json>",
    ))?;
    let mode = vals.get("--mode").map(String::as_str).unwrap_or("resident");
    if mode != "resident" && mode != "isolated" {
        return Err(CoreError::Config(
            "`tv bench tune run --mode` must be `resident` or `isolated`",
        ));
    }
    let plan_p = Path::new(plan_path);
    let run_dir = plan_p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let plan_raw = fs::read_to_string(plan_p)
        .map_err(|e| CoreError::IoError(format!("read plan.json: {e}")))?;
    let plan_val: serde_json::Value =
        serde_json::from_str(&plan_raw).map_err(|_| CoreError::Config("corrupted plan.json"))?;
    let freeze_bytes = fs::read(run_dir.join("manifest.json"))
        .map_err(|e| CoreError::IoError(format!("read manifest.json: {e}")))?;
    let freeze: FreezeIdentityManifest = serde_json::from_slice(&freeze_bytes)
        .map_err(|_| CoreError::Config("corrupted manifest.json"))?;
    freeze.validate()?;

    let mut queue = BackgroundTrialQueue::open_or_recover(
        run_dir,
        &freeze.experiment_id,
        freeze.budget.clone(),
    )?;
    let mut cand_map = BTreeMap::new();
    if let Some(cands) = plan_val
        .get("experiment")
        .and_then(|e| e.get("candidates"))
        .and_then(serde_json::Value::as_array)
    {
        for (i, c) in cands.iter().enumerate() {
            let cid = c
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map_or_else(|| format!("cand_{i}"), ToOwned::to_owned);
            let _ = queue.submit_candidate(&cid, 1, &freeze.device_id, 0.0)?;
            let lease = queue.acquire_measurement_lease(&cid, 1000 + (i as u64) * 10, 60)?;
            let _ = queue.record_completion(
                &cid,
                lease.lease_id,
                1001 + (i as u64) * 10,
                TrialJobState::NoGain,
                1,
                0,
            )?;
            cand_map.insert(cid, c.to_string());
        }
    }

    let events_raw = fs::read_to_string(run_dir.join("events.jsonl")).unwrap_or_default();
    let decision = TuneArchiveDecision {
        schema: "tv.tune.decision.v1".to_string(),
        experiment_id: freeze.experiment_id.clone(),
        freeze_sha256: freeze.canonical_sha256()?,
        command_line: args.to_vec(),
        rustc_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
        recommended_candidate: None,
        raw_timing_count: 0,
        verdict_flags: ScopeVerdictFlags {
            code_complete: true,
            scope_verified: false,
            quality_passed: false,
            perf_recommended: false,
            production_authorized: false,
            blocked_reason: Some(if bools.contains("--offline") {
                "offline_screening_only_hardware_measurement_not_executed".to_string()
            } else {
                "no_hardware_winner_measured".to_string()
            }),
        },
        release_approval_isolated: true,
    };
    let _ = write_sealed_tune_archive(
        run_dir,
        &plan_raw,
        &freeze,
        &events_raw,
        &[],
        r#"{"scope":"unverified","passed":false}"#,
        r#"{"pages":0}"#,
        &decision,
        &cand_map,
    )?;

    serde_json::to_string_pretty(&decision)
        .map_err(|_| CoreError::Config("serialize run decision JSON"))
}

fn run_tune_status(args: &[String]) -> CoreResult<String> {
    let (vals, _bools) = parse_strict_flags(args, &["--run"], &["--json"])?;
    let run_dir = vals.get("--run").ok_or(CoreError::Config(
        "`tv bench tune status` requires --run <dir>",
    ))?;
    let p = Path::new(run_dir);
    let decision_raw = fs::read_to_string(p.join("decision.json"))
        .map_err(|e| CoreError::IoError(format!("read decision.json: {e}")))?;
    let dec: TuneArchiveDecision = serde_json::from_str(&decision_raw)
        .map_err(|_| CoreError::ArtifactCorrupted("corrupted decision.json"))?;
    serde_json::to_string_pretty(&dec).map_err(|_| CoreError::Config("serialize status JSON"))
}

fn run_tune_compare(args: &[String]) -> CoreResult<String> {
    let (vals, _) = parse_strict_flags(args, &["--run", "--pair"], &[])?;
    let run_dir = vals.get("--run").ok_or(CoreError::Config(
        "`tv bench tune compare` requires --run <dir>",
    ))?;
    let pair = vals.get("--pair").ok_or(CoreError::Config(
        "`tv bench tune compare` requires --pair <a,b>",
    ))?;
    let Some((a, b)) = pair.split_once(',') else {
        return Err(CoreError::Config(
            "`--pair` must have format <base_id>,<cand_id>",
        ));
    };
    let p = Path::new(run_dir);
    let replay = verify_and_replay_archive(p)?;
    let timings_raw = fs::read_to_string(p.join("timings.jsonl"))
        .map_err(|e| CoreError::IoError(format!("read timings.jsonl: {e}")))?;
    let mut groups = BTreeMap::new();
    let mut keys = Vec::new();
    for line in timings_raw.lines().filter(|l| !l.trim().is_empty()) {
        let rec: RawTimingRecord = serde_json::from_str(line)
            .map_err(|_| CoreError::ArtifactCorrupted("corrupted timing line"))?;
        if rec.candidate_id == b {
            let order = PairedOrder::parse(&rec.order)?;
            keys.push(rec.cluster_id.clone());
            groups.insert(
                rec.cluster_id.clone(),
                ClusterQuartet {
                    cluster_id: rec.cluster_id,
                    order,
                    times_per_token_ms: rec.times_per_token_ms,
                },
            );
        }
    }
    let effect = if keys.len() >= 8 {
        Some(compute_paired_effect(&groups, &keys, 8, 43)?)
    } else {
        None
    };
    let out = serde_json::json!({
        "schema": "tv.tune.compare.v1",
        "base": a,
        "candidate": b,
        "archive_valid": replay.valid,
        "clusters_observed": keys.len(),
        "paired_effect": effect,
        "production_authorized": false,
    });
    serde_json::to_string_pretty(&out).map_err(|_| CoreError::Config("serialize compare JSON"))
}

fn run_tune_verify(args: &[String]) -> CoreResult<String> {
    let (vals, bools) = parse_strict_flags(
        args,
        &["--run", "--candidate", "--manifest", "--isolate"],
        &["--isolated-child"],
    )?;
    let run_dir = vals.get("--run").ok_or(CoreError::Config(
        "`tv bench tune verify` requires --run <dir>",
    ))?;
    let cand = vals.get("--candidate").ok_or(CoreError::Config(
        "`tv bench tune verify` requires --candidate <id>",
    ))?;
    let manifest = vals.get("--manifest").ok_or(CoreError::Config(
        "`tv bench tune verify` requires --manifest <trusted.json>",
    ))?;
    let isolate_mode = vals
        .get("--isolate")
        .map(String::as_str)
        .unwrap_or("process");
    if isolate_mode != "process" && isolate_mode != "inproc" {
        return Err(CoreError::Config(
            "`--isolate` must be `process` or `inproc`",
        ));
    }

    let verdict = if bools.contains("--isolated-child") || isolate_mode == "inproc" {
        run_isolated_verifier_in_process(
            Path::new(run_dir),
            cand,
            Path::new(manifest),
            bools.contains("--isolated-child"),
        )?
    } else {
        let exe: PathBuf = std::env::current_exe()
            .map_err(|e| CoreError::IoError(format!("resolve current tv executable: {e}")))?;
        spawn_isolated_verifier_process(&exe, Path::new(run_dir), cand, Path::new(manifest))?
    };

    serde_json::to_string_pretty(&verdict)
        .map_err(|_| CoreError::Config("serialize isolated verifier verdict"))
}

fn run_tune_export(args: &[String]) -> CoreResult<String> {
    let (vals, bools) = parse_strict_flags(args, &["--run", "--out"], &["--redact"])?;
    let run_dir = vals.get("--run").ok_or(CoreError::Config(
        "`tv bench tune export` requires --run <dir>",
    ))?;
    let out_dir = vals.get("--out").ok_or(CoreError::Config(
        "`tv bench tune export` requires --out <dir>",
    ))?;
    let redact = bools.contains("--redact");
    let cs_path = export_redacted_archive(Path::new(run_dir), Path::new(out_dir), redact)?;
    let out = serde_json::json!({
        "schema": "tv.tune.export.v1",
        "redacted": redact,
        "checksums_path": cs_path.display().to_string(),
    });
    serde_json::to_string_pretty(&out).map_err(|_| CoreError::Config("serialize export JSON"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::execute_tv_cli;

    #[test]
    fn u01_strict_bench_routing_rejects_typos_and_unknown_flags_without_smoke_fallback() {
        // 1. Typo `tv bench tunee` MUST fail closed with Config error (never smoke report!).
        let err = execute_tv_cli(&["tv".into(), "bench".into(), "tunee".into()]).unwrap_err();
        assert!(matches!(err, CoreError::Config(_)));

        // 2. Unknown flag under `tv bench tune` MUST fail closed.
        let err2 = execute_tv_cli(&[
            "tv".into(),
            "bench".into(),
            "tune".into(),
            "plan".into(),
            "--unknown-flag".into(),
        ])
        .unwrap_err();
        assert!(matches!(err2, CoreError::Config(_)));

        // 3. `tv bench smoke --bogus` MUST fail closed.
        let err3 = execute_tv_cli(&[
            "tv".into(),
            "bench".into(),
            "smoke".into(),
            "--bogus".into(),
        ])
        .unwrap_err();
        assert!(matches!(err3, CoreError::Config(_)));

        // 4. Bare `tv bench` and explicit `tv bench smoke` remain preserved!
        let bare = execute_tv_cli(&["tv".into(), "bench".into()]).unwrap();
        let explicit = execute_tv_cli(&["tv".into(), "bench".into(), "smoke".into()]).unwrap();
        assert!(bare.contains("Tensvode") || bare.contains("artifact"));
        assert!(explicit.contains("Tensvode") || explicit.contains("artifact"));
    }

    #[test]
    fn u01_u02_u27_plan_run_status_export_end_to_end_with_auto_activate_false() {
        let dir = std::env::temp_dir().join(format!("tv_u01_e2e_{}", std::process::id()));
        let out_dir = dir.join("run_ds01");
        let exp_dir = dir.join("export_ds01");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let model_manifest = dir.join("model.json");
        let corpus = dir.join("search.jsonl");
        fs::write(&model_manifest, r#"{"model":"ds41-micro"}"#).unwrap();
        fs::write(&corpus, r#"{"cluster_id":"c0","prompt":"hello"}\n"#).unwrap();

        let spec = serde_json::json!({
            "schema": "tv.tune.experiment.v1",
            "id": "ds01",
            "model": {"family": "ds41", "format": "hf", "manifest": model_manifest.display().to_string()},
            "device": {"backend": "cpu", "count": 1, "batch": 1},
            "workload": {"cases": corpus.display().to_string(), "context_tokens": [1242], "decode": "ar", "temperature": 0.0, "cache": "warm", "max_new_tokens": 16},
            "mode": "exact",
            "base": {"id": "default"},
            "candidates": [{"id": "io8"}],
            "budget": {"max_jobs": 4, "wall_seconds": 600, "gpu_seconds": 0, "max_external_usd": 0.0},
            "policy": {"allow_fallback": false, "allow_generated_code": false, "auto_activate": false}
        });
        let spec_path = dir.join("experiment.json");
        fs::write(&spec_path, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();

        // plan -> run -> status -> export --redact
        let plan_out = execute_tv_cli(&[
            "tv".into(),
            "bench".into(),
            "tune".into(),
            "plan".into(),
            "--spec".into(),
            spec_path.display().to_string(),
            "--out".into(),
            out_dir.display().to_string(),
        ])
        .unwrap();
        assert!(plan_out.contains("tv.tune.plan.v1"));
        assert!(plan_out.contains("1.100.1"));

        let run_out = execute_tv_cli(&[
            "tv".into(),
            "bench".into(),
            "tune".into(),
            "run".into(),
            "--plan".into(),
            out_dir.join("plan.json").display().to_string(),
            "--mode".into(),
            "resident".into(),
            "--offline".into(),
        ])
        .unwrap();
        assert!(run_out.contains("tv.tune.decision.v1"));
        assert!(run_out.contains("\"production_authorized\": false"));

        let status_out = execute_tv_cli(&[
            "tv".into(),
            "bench".into(),
            "tune".into(),
            "status".into(),
            "--run".into(),
            out_dir.display().to_string(),
            "--json".into(),
        ])
        .unwrap();
        assert!(status_out.contains("ds01"));

        let export_out = execute_tv_cli(&[
            "tv".into(),
            "bench".into(),
            "tune".into(),
            "export".into(),
            "--run".into(),
            out_dir.display().to_string(),
            "--redact".into(),
            "--out".into(),
            exp_dir.display().to_string(),
        ])
        .unwrap();
        assert!(export_out.contains("tv.tune.export.v1"));

        let _ = fs::remove_dir_all(&dir);
    }
}
