//! Reproducible tuning archive, redaction export, and tamper-evident replay verifier (`U27`, §10).
//!
//! Writes and verifies `runs/<experiment_id>/`:
//! `plan.json`, `manifest.json`, `candidates/<id>/`, `events.jsonl`, `timings.jsonl`,
//! `quality.json`, `io.json`, `verifier/`, `decision.json`, and `checksums.txt`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_bench_core::evidence::ScopeVerdictFlags;
use tensvode_bench_core::trial::{FreezeIdentityManifest, sha256_hex_bytes};
use tensvode_core_error::{CoreError, CoreResult};

pub use crate::math_archive::{
    ArchivedVerdictState, LegacyReceiptView, MathArchiveWriteOutcome, MathEvidenceReceipt,
    MathRunIdentity, TV_MATH_RECEIPT_SCHEMA_V1, inspect_legacy_receipt_readonly,
    verify_math_receipt_archive, write_sealed_math_receipt,
};

/// One raw paired timing sample persisted inside `timings.jsonl` (`U27`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawTimingRecord {
    pub experiment_id: String,
    pub candidate_id: String,
    pub stratum_id: String,
    pub cluster_id: String,
    pub order: String,
    pub times_per_token_ms: [f64; 4],
    pub restore_ms: f64,
    pub weight_load_count: u64,
    pub seed: u64,
    /// Optional raw prompt snippet (stripped by `--redact` export).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_prompt_text: Option<String>,
}

/// Complete archive summary written to `decision.json` (`U27`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TuneArchiveDecision {
    pub schema: String,
    pub experiment_id: String,
    pub freeze_sha256: String,
    pub command_line: Vec<String>,
    pub rustc_version: String,
    pub recommended_candidate: Option<String>,
    pub raw_timing_count: usize,
    pub verdict_flags: ScopeVerdictFlags,
    pub release_approval_isolated: bool,
}

/// Result of re-hashing every tracked file and replaying raw measurements (`U27`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArchiveReplayReport {
    pub files_verified: usize,
    pub raw_timings_replayed: usize,
    pub recomputed_freeze_sha256: String,
    pub valid: bool,
}

const REQUIRED_ARCHIVE_FILES: &[&str] = &[
    "plan.json",
    "manifest.json",
    "events.jsonl",
    "timings.jsonl",
    "quality.json",
    "io.json",
    "decision.json",
];

/// Writes a complete deterministic `runs/<experiment_id>/` archive and seals `checksums.txt` (`U27`).
#[allow(clippy::too_many_arguments)]
pub fn write_sealed_tune_archive(
    run_dir: &Path,
    plan_json: &str,
    freeze: &FreezeIdentityManifest,
    events_jsonl: &str,
    timings: &[RawTimingRecord],
    quality_json: &str,
    io_json: &str,
    decision: &TuneArchiveDecision,
    candidate_artifacts: &BTreeMap<String, String>,
) -> CoreResult<PathBuf> {
    freeze.validate()?;
    fs::create_dir_all(run_dir.join("candidates"))
        .map_err(|e| CoreError::IoError(format!("create candidates dir: {e}")))?;
    fs::create_dir_all(run_dir.join("verifier"))
        .map_err(|e| CoreError::IoError(format!("create verifier dir: {e}")))?;

    let manifest_bytes = serde_json::to_vec_pretty(freeze)
        .map_err(|_| CoreError::Config("serialize freeze manifest"))?;
    let decision_bytes = serde_json::to_vec_pretty(decision)
        .map_err(|_| CoreError::Config("serialize archive decision"))?;
    let mut timings_buf = String::new();
    for rec in timings {
        let line = serde_json::to_string(rec)
            .map_err(|_| CoreError::Config("serialize RawTimingRecord"))?;
        timings_buf.push_str(&line);
        timings_buf.push('\n');
    }

    let mut tracked: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    tracked.insert("plan.json".to_string(), plan_json.as_bytes().to_vec());
    tracked.insert("manifest.json".to_string(), manifest_bytes);
    tracked.insert("events.jsonl".to_string(), events_jsonl.as_bytes().to_vec());
    tracked.insert("timings.jsonl".to_string(), timings_buf.into_bytes());
    tracked.insert("quality.json".to_string(), quality_json.as_bytes().to_vec());
    tracked.insert("io.json".to_string(), io_json.as_bytes().to_vec());
    tracked.insert("decision.json".to_string(), decision_bytes);

    for (cand_id, body) in candidate_artifacts {
        let rel = format!("candidates/{cand_id}/candidate.json");
        let p = run_dir.join(&rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("create candidate dir: {e}")))?;
        }
        tracked.insert(rel, body.as_bytes().to_vec());
    }

    let mut checksums = String::new();
    for (rel, bytes) in &tracked {
        let path = run_dir.join(rel);
        fs::write(&path, bytes)
            .map_err(|e| CoreError::IoError(format!("write archive file {rel}: {e}")))?;
        let digest = sha256_hex_bytes(bytes);
        checksums.push_str(&format!("{digest}  {rel}\n"));
    }
    let checksums_path = run_dir.join("checksums.txt");
    fs::write(&checksums_path, checksums.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write checksums.txt: {e}")))?;
    Ok(checksums_path)
}

/// Verifies every file listed in `checksums.txt`, checks required source files exist, and replays
/// raw timing records from scratch (`U27`). Deleting any file or tampering with a single raw timing
/// immediately fails closed with `CoreError::ArtifactVerify`.
pub fn verify_and_replay_archive(run_dir: &Path) -> CoreResult<ArchiveReplayReport> {
    let checksums_raw = fs::read_to_string(run_dir.join("checksums.txt"))
        .map_err(|_| CoreError::ArtifactVerify("missing checksums.txt in tune archive"))?;
    let mut expected: BTreeMap<String, String> = BTreeMap::new();
    for line in checksums_raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((digest, rel)) = trimmed.split_once("  ") else {
            return Err(CoreError::ArtifactVerify("malformed checksums.txt line"));
        };
        expected.insert(rel.to_string(), digest.to_string());
    }
    for &req in REQUIRED_ARCHIVE_FILES {
        if !expected.contains_key(req) {
            return Err(CoreError::ArtifactVerify(
                "required archive file missing from checksums.txt",
            ));
        }
    }

    for (rel, exp_sha) in &expected {
        let p = run_dir.join(rel);
        let bytes = fs::read(&p).map_err(|_| {
            CoreError::ArtifactVerify("tracked archive source file missing or unreadable")
        })?;
        let got_sha = sha256_hex_bytes(&bytes);
        if got_sha != *exp_sha {
            return Err(CoreError::ArtifactVerify(
                "archive file SHA-256 mismatch (tampered measurement or artifact)",
            ));
        }
    }

    let freeze_bytes = fs::read(run_dir.join("manifest.json"))
        .map_err(|_| CoreError::ArtifactVerify("missing manifest.json"))?;
    let freeze: FreezeIdentityManifest = serde_json::from_slice(&freeze_bytes)
        .map_err(|_| CoreError::ArtifactVerify("corrupted manifest.json"))?;
    freeze.validate()?;
    let freeze_sha = freeze.canonical_sha256()?;

    let decision_bytes = fs::read(run_dir.join("decision.json"))
        .map_err(|_| CoreError::ArtifactVerify("missing decision.json"))?;
    let decision: TuneArchiveDecision = serde_json::from_slice(&decision_bytes)
        .map_err(|_| CoreError::ArtifactVerify("corrupted decision.json"))?;
    if decision.freeze_sha256 != freeze_sha {
        return Err(CoreError::ArtifactVerify(
            "decision.json freeze_sha256 does not match manifest.json",
        ));
    }

    let timings_raw = fs::read_to_string(run_dir.join("timings.jsonl"))
        .map_err(|_| CoreError::ArtifactVerify("missing timings.jsonl"))?;
    let mut replayed = 0_usize;
    for line in timings_raw.lines().filter(|l| !l.trim().is_empty()) {
        let rec: RawTimingRecord = serde_json::from_str(line)
            .map_err(|_| CoreError::ArtifactVerify("corrupted RawTimingRecord in timings.jsonl"))?;
        if rec.experiment_id != freeze.experiment_id {
            return Err(CoreError::ArtifactVerify(
                "RawTimingRecord experiment_id mismatch with manifest.json",
            ));
        }
        replayed += 1;
    }
    if replayed != decision.raw_timing_count {
        return Err(CoreError::ArtifactVerify(
            "replayed raw timing count does not match decision.json",
        ));
    }

    Ok(ArchiveReplayReport {
        files_verified: expected.len(),
        raw_timings_replayed: replayed,
        recomputed_freeze_sha256: freeze_sha,
        valid: true,
    })
}

/// Exports a redacted shareable bundle from a verified archive, stripping `raw_prompt_text`
/// and sealing fresh checksums (`tv bench tune export --redact`, `U27`).
pub fn export_redacted_archive(
    run_dir: &Path,
    out_dir: &Path,
    redact: bool,
) -> CoreResult<PathBuf> {
    let _ = verify_and_replay_archive(run_dir)?;
    fs::create_dir_all(out_dir)
        .map_err(|e| CoreError::IoError(format!("create export dir: {e}")))?;

    let mut out_checksums = String::new();
    for &rel in REQUIRED_ARCHIVE_FILES {
        let raw = fs::read(run_dir.join(rel))
            .map_err(|e| CoreError::IoError(format!("read {rel} for export: {e}")))?;
        let final_bytes = if redact && rel == "timings.jsonl" {
            let text = String::from_utf8(raw)
                .map_err(|_| CoreError::ArtifactVerify("non-UTF8 timings.jsonl"))?;
            let mut stripped = String::new();
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let mut rec: RawTimingRecord = serde_json::from_str(line)
                    .map_err(|_| CoreError::ArtifactVerify("corrupt timing record"))?;
                rec.raw_prompt_text = None;
                stripped.push_str(
                    &serde_json::to_string(&rec)
                        .map_err(|_| CoreError::Config("serialize redacted timing"))?,
                );
                stripped.push('\n');
            }
            stripped.into_bytes()
        } else {
            raw
        };
        fs::write(out_dir.join(rel), &final_bytes)
            .map_err(|e| CoreError::IoError(format!("write exported {rel}: {e}")))?;
        let sha = sha256_hex_bytes(&final_bytes);
        out_checksums.push_str(&format!("{sha}  {rel}\n"));
    }
    let cs_path = out_dir.join("checksums.txt");
    fs::write(&cs_path, out_checksums.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write exported checksums.txt: {e}")))?;
    Ok(cs_path)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_bench_core::trial::{
        TUNE_BASELINE_CONTEXT_1M, TUNE_FREEZE_SCHEMA_V1, TuneBudget, TunePolicy, TuningMode,
    };

    #[test]
    fn u27_archive_replay_redaction_and_tamper_detection() {
        let hex64 = "b".repeat(64);
        let freeze = FreezeIdentityManifest {
            schema: TUNE_FREEZE_SCHEMA_V1.to_string(),
            experiment_id: "exp_u27".to_string(),
            source_commit: "bfb2b27".to_string(),
            source_tree_sha256: hex64.clone(),
            binary_sha256: hex64.clone(),
            rustc_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
            build_flags: vec!["--no-default-features".to_string()],
            device_id: "cpu:0".to_string(),
            backend: "cpu".to_string(),
            model_family: "ds41".to_string(),
            model_format: "hf".to_string(),
            model_manifest_sha256: hex64.clone(),
            shard_sha256s: BTreeMap::from([("s0.safetensors".to_string(), hex64.clone())]),
            tokenizer_sha256: hex64.clone(),
            corpus_sha256: hex64,
            context_baseline_tokens: TUNE_BASELINE_CONTEXT_1M,
            mode: TuningMode::Exact,
            budget: TuneBudget {
                max_jobs: 4,
                wall_seconds: 600,
                gpu_seconds: 0,
                max_external_usd: 0.0,
            },
            policy: TunePolicy::default(),
            self_reported: false,
        };
        let timings = vec![RawTimingRecord {
            experiment_id: "exp_u27".to_string(),
            candidate_id: "io8".to_string(),
            stratum_id: "ctx_1242".to_string(),
            cluster_id: "c00".to_string(),
            order: "ABBA".to_string(),
            times_per_token_ms: [10.0, 8.0, 8.0, 10.0],
            restore_ms: 0.5,
            weight_load_count: 1,
            seed: 43,
            raw_prompt_text: Some("PRIVATE_CUSTOMER_SECRET_TEXT".to_string()),
        }];
        let decision = TuneArchiveDecision {
            schema: "tv.tune.decision.v1".to_string(),
            experiment_id: "exp_u27".to_string(),
            freeze_sha256: freeze.canonical_sha256().unwrap(),
            command_line: vec!["tv".to_string(), "bench".to_string(), "tune".to_string()],
            rustc_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
            recommended_candidate: None,
            raw_timing_count: timings.len(),
            verdict_flags: ScopeVerdictFlags {
                code_complete: true,
                scope_verified: true,
                quality_passed: true,
                perf_recommended: false,
                production_authorized: false,
                blocked_reason: None,
            },
            release_approval_isolated: true,
        };

        let dir = std::env::temp_dir().join(format!("tv_u27_arch_{}", std::process::id()));
        let exp_dir = std::env::temp_dir().join(format!("tv_u27_red_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&exp_dir);
        write_sealed_tune_archive(
            &dir,
            r#"{"plan":"v1"}"#,
            &freeze,
            "",
            &timings,
            r#"{"passed":true}"#,
            r#"{"pages":4}"#,
            &decision,
            &BTreeMap::from([("io8".to_string(), r#"{"engram_workers":8}"#.to_string())]),
        )
        .unwrap();

        let rep = verify_and_replay_archive(&dir).unwrap();
        assert!(rep.valid);
        assert_eq!(rep.raw_timings_replayed, 1);

        // Redacted export strips raw prompt text and remains self-consistent.
        export_redacted_archive(&dir, &exp_dir, true).unwrap();
        let red_timings = fs::read_to_string(exp_dir.join("timings.jsonl")).unwrap();
        assert!(!red_timings.contains("PRIVATE_CUSTOMER_SECRET_TEXT"));
        assert!(verify_and_replay_archive(&exp_dir).unwrap().valid);

        // Negative control 1: tampering with a single raw timing invalidates the archive!
        fs::write(dir.join("timings.jsonl"), red_timings.replace("8.0", "7.9")).unwrap();
        assert!(verify_and_replay_archive(&dir).is_err());

        // Negative control 2: deleting a tracked source file invalidates the archive!
        fs::remove_file(exp_dir.join("quality.json")).unwrap();
        assert!(verify_and_replay_archive(&exp_dir).is_err());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&exp_dir);
    }
}
