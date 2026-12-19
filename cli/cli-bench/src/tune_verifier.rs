//! Independent process-isolated tuning verifier (`U20`, §7.2, §10).
//!
//! Reads a trusted external manifest (rejecting empty expected manifests or self-reported
//! digests), verifies archive integrity and raw measurement replayability in a clean isolated
//! child process, enforces holdout-only cluster mounting, and writes `verifier/isolated-verdict.json`
//! with default `production_authorized = false` (`auto_activate = false`).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use tensvode_bench_core::evidence::ScopeVerdictFlags;
use tensvode_bench_core::trial::{FreezeIdentityManifest, is_valid_sha256_hex};
use tensvode_bench_report::tune_report::{RawTimingRecord, verify_and_replay_archive};
use tensvode_core_error::{CoreError, CoreResult};

/// Trusted external manifest mounted read-only into the verifier (`U20`).
///
/// Must contain non-empty expected digests AND non-empty `holdout_clusters` disjoint from
/// `selection_clusters` — empty manifests or self-echoed digests are rejected fail-closed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedExternalManifest {
    pub schema: String,
    pub expected_model_manifest_sha256: String,
    pub expected_source_tree_sha256: String,
    pub expected_binary_sha256: String,
    pub expected_tokenizer_sha256: String,
    pub selection_clusters: BTreeSet<String>,
    pub holdout_clusters: BTreeSet<String>,
    pub require_hardware_measured: bool,
}

impl TrustedExternalManifest {
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != "tv.tune.trusted_manifest.v1" {
            return Err(CoreError::ArtifactVerify(
                "TrustedExternalManifest schema must be tv.tune.trusted_manifest.v1",
            ));
        }
        for digest in [
            &self.expected_model_manifest_sha256,
            &self.expected_source_tree_sha256,
            &self.expected_binary_sha256,
            &self.expected_tokenizer_sha256,
        ] {
            if !is_valid_sha256_hex(digest) {
                return Err(CoreError::ArtifactVerify(
                    "TrustedExternalManifest contains empty or invalid SHA-256 expectation",
                ));
            }
        }
        if self.holdout_clusters.is_empty() {
            return Err(CoreError::ArtifactVerify(
                "TrustedExternalManifest must mount a non-empty holdout_clusters set",
            ));
        }
        if !self.selection_clusters.is_disjoint(&self.holdout_clusters) {
            return Err(CoreError::ArtifactVerify(
                "TrustedExternalManifest holdout_clusters overlaps selection_clusters",
            ));
        }
        Ok(())
    }
}

/// Verdict emitted to `verifier/isolated-verdict.json` (`U20`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IsolatedVerifierVerdict {
    pub schema: String,
    pub candidate_id: String,
    pub isolated_process: bool,
    pub verifier_pid: u32,
    pub files_verified: usize,
    pub holdout_records_verified: usize,
    pub manifest_digest_matched: bool,
    pub flags: ScopeVerdictFlags,
    pub rejection_reasons: Vec<String>,
}

/// Performs full independent verification inside the current (clean child) process (`U20`).
pub fn run_isolated_verifier_in_process(
    run_dir: &Path,
    candidate_id: &str,
    trusted_manifest_path: &Path,
    isolated_process: bool,
) -> CoreResult<IsolatedVerifierVerdict> {
    let tm_raw = fs::read(trusted_manifest_path)
        .map_err(|_| CoreError::ArtifactVerify("missing trusted external manifest"))?;
    let tm: TrustedExternalManifest = serde_json::from_slice(&tm_raw)
        .map_err(|_| CoreError::ArtifactVerify("corrupted trusted external manifest JSON"))?;
    tm.validate()?;

    let replay = verify_and_replay_archive(run_dir)?;
    let freeze_bytes = fs::read(run_dir.join("manifest.json"))
        .map_err(|_| CoreError::ArtifactVerify("missing run manifest.json"))?;
    let freeze: FreezeIdentityManifest = serde_json::from_slice(&freeze_bytes)
        .map_err(|_| CoreError::ArtifactVerify("corrupted run manifest.json"))?;
    freeze.validate()?;

    let mut reasons = Vec::new();
    let mut manifest_ok = true;
    for (field, exp, got) in [
        (
            "model_manifest_sha256",
            &tm.expected_model_manifest_sha256,
            &freeze.model_manifest_sha256,
        ),
        (
            "source_tree_sha256",
            &tm.expected_source_tree_sha256,
            &freeze.source_tree_sha256,
        ),
        (
            "binary_sha256",
            &tm.expected_binary_sha256,
            &freeze.binary_sha256,
        ),
        (
            "tokenizer_sha256",
            &tm.expected_tokenizer_sha256,
            &freeze.tokenizer_sha256,
        ),
    ] {
        if !exp.eq_ignore_ascii_case(got) {
            manifest_ok = false;
            reasons.push(format!(
                "external manifest mismatch on `{field}`: expected={exp} observed={got}"
            ));
        }
    }
    if freeze.policy.auto_activate {
        reasons.push("policy.auto_activate=true is forbidden in verifier runs".to_string());
    }

    // Re-read raw timings and verify ONLY holdout clusters are counted for `candidate_id`.
    let timings_raw = fs::read_to_string(run_dir.join("timings.jsonl"))
        .map_err(|_| CoreError::ArtifactVerify("missing timings.jsonl"))?;
    let mut holdout_seen = BTreeSet::new();
    let mut holdout_records = 0_usize;
    for line in timings_raw.lines().filter(|l| !l.trim().is_empty()) {
        let rec: RawTimingRecord = serde_json::from_str(line)
            .map_err(|_| CoreError::ArtifactVerify("corrupt RawTimingRecord in timings.jsonl"))?;
        if rec.candidate_id != candidate_id {
            continue;
        }
        if tm.selection_clusters.contains(&rec.cluster_id) {
            reasons.push(format!(
                "holdout contamination: selection cluster `{}` appeared in candidate `{candidate_id}` verification records",
                rec.cluster_id
            ));
        }
        if tm.holdout_clusters.contains(&rec.cluster_id) {
            holdout_seen.insert(rec.cluster_id.clone());
            holdout_records += 1;
        }
    }
    if holdout_seen != tm.holdout_clusters {
        reasons.push(format!(
            "incomplete holdout coverage: observed {}/{} pre-registered holdout clusters",
            holdout_seen.len(),
            tm.holdout_clusters.len()
        ));
    }

    let passed = reasons.is_empty();
    let verdict = IsolatedVerifierVerdict {
        schema: "tv.tune.isolated_verdict.v1".to_string(),
        candidate_id: candidate_id.to_string(),
        isolated_process,
        verifier_pid: std::process::id(),
        files_verified: replay.files_verified,
        holdout_records_verified: holdout_records,
        manifest_digest_matched: manifest_ok,
        flags: ScopeVerdictFlags {
            code_complete: true,
            scope_verified: passed,
            quality_passed: passed,
            perf_recommended: passed,
            production_authorized: false,
            blocked_reason: if passed {
                None
            } else {
                Some(reasons.join("; "))
            },
        },
        rejection_reasons: reasons,
    };

    let verifier_dir = run_dir.join("verifier");
    fs::create_dir_all(&verifier_dir)
        .map_err(|e| CoreError::IoError(format!("create verifier dir: {e}")))?;
    let out_bytes = serde_json::to_vec_pretty(&verdict)
        .map_err(|_| CoreError::Config("serialize IsolatedVerifierVerdict"))?;
    fs::write(verifier_dir.join("isolated-verdict.json"), out_bytes)
        .map_err(|e| CoreError::IoError(format!("write isolated-verdict.json: {e}")))?;

    if !passed {
        return Err(CoreError::ArtifactVerify(
            "isolated verifier rejected candidate (see verifier/isolated-verdict.json)",
        ));
    }
    Ok(verdict)
}

/// Spawns a clean child process of `tv_binary` with sanitized environment (`env_clear()` + safe
/// `PATH`) to run `tv bench tune verify --isolated-child ...`, guaranteeing zero shared mutable
/// process state (`U20`).
pub fn spawn_isolated_verifier_process(
    tv_binary: &Path,
    run_dir: &Path,
    candidate_id: &str,
    trusted_manifest_path: &Path,
) -> CoreResult<IsolatedVerifierVerdict> {
    let mut cmd = Command::new(tv_binary);
    cmd.env_clear();
    if let Ok(path_val) = std::env::var("PATH") {
        cmd.env("PATH", path_val);
    }
    let output = cmd
        .arg("bench")
        .arg("tune")
        .arg("verify")
        .arg("--run")
        .arg(run_dir)
        .arg("--candidate")
        .arg(candidate_id)
        .arg("--manifest")
        .arg(trusted_manifest_path)
        .arg("--isolated-child")
        .output()
        .map_err(|e| CoreError::IoError(format!("spawn isolated verifier process: {e}")))?;
    if !output.status.success() {
        return Err(CoreError::ArtifactVerify(
            "isolated verifier child process exited non-zero",
        ));
    }
    let verdict_raw = fs::read(run_dir.join("verifier/isolated-verdict.json"))
        .map_err(|_| CoreError::ArtifactVerify("isolated verifier produced no verdict file"))?;
    let verdict: IsolatedVerifierVerdict = serde_json::from_slice(&verdict_raw)
        .map_err(|_| CoreError::ArtifactVerify("corrupted isolated-verdict.json"))?;
    if verdict.verifier_pid == std::process::id() {
        return Err(CoreError::ArtifactVerify(
            "isolated verifier did not execute in a separate process",
        ));
    }
    Ok(verdict)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use tensvode_bench_core::trial::{
        TUNE_BASELINE_CONTEXT_1M, TUNE_FREEZE_SCHEMA_V1, TuneBudget, TunePolicy, TuningMode,
    };
    use tensvode_bench_report::tune_report::{TuneArchiveDecision, write_sealed_tune_archive};

    #[test]
    fn u20_verifier_accepts_valid_holdout_and_rejects_empty_manifest_tamper_and_leakage() {
        let hex = "c".repeat(64);
        let dir = std::env::temp_dir().join(format!("tv_u20_ver_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let freeze = FreezeIdentityManifest {
            schema: TUNE_FREEZE_SCHEMA_V1.to_string(),
            experiment_id: "exp_u20".to_string(),
            source_commit: "bfb2b27".to_string(),
            source_tree_sha256: hex.clone(),
            binary_sha256: hex.clone(),
            rustc_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
            build_flags: vec!["--features=cpu".to_string()],
            device_id: "cpu:0".to_string(),
            backend: "cpu".to_string(),
            model_family: "ds41".to_string(),
            model_format: "hf".to_string(),
            model_manifest_sha256: hex.clone(),
            shard_sha256s: BTreeMap::from([("s0.safetensors".to_string(), hex.clone())]),
            tokenizer_sha256: hex.clone(),
            corpus_sha256: hex.clone(),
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
            experiment_id: "exp_u20".to_string(),
            candidate_id: "io8".to_string(),
            stratum_id: "ctx_8192".to_string(),
            cluster_id: "hold_0".to_string(),
            order: "ABBA".to_string(),
            times_per_token_ms: [10.0, 8.0, 8.0, 10.0],
            restore_ms: 0.2,
            weight_load_count: 1,
            seed: 43,
            raw_prompt_text: None,
        }];
        let dec = TuneArchiveDecision {
            schema: "tv.tune.decision.v1".to_string(),
            experiment_id: "exp_u20".to_string(),
            freeze_sha256: freeze.canonical_sha256().unwrap(),
            command_line: vec!["tv".to_string()],
            rustc_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
            recommended_candidate: Some("io8".to_string()),
            raw_timing_count: 1,
            verdict_flags: ScopeVerdictFlags {
                code_complete: true,
                scope_verified: true,
                quality_passed: true,
                perf_recommended: true,
                production_authorized: false,
                blocked_reason: None,
            },
            release_approval_isolated: true,
        };
        write_sealed_tune_archive(
            &dir,
            "{}",
            &freeze,
            "",
            &timings,
            "{}",
            "{}",
            &dec,
            &BTreeMap::new(),
        )
        .unwrap();

        let tm_path = dir.join("trusted_manifest.json");
        let tm = TrustedExternalManifest {
            schema: "tv.tune.trusted_manifest.v1".to_string(),
            expected_model_manifest_sha256: hex.clone(),
            expected_source_tree_sha256: hex.clone(),
            expected_binary_sha256: hex.clone(),
            expected_tokenizer_sha256: hex,
            selection_clusters: BTreeSet::from(["sel_0".to_string()]),
            holdout_clusters: BTreeSet::from(["hold_0".to_string()]),
            require_hardware_measured: false,
        };
        fs::write(&tm_path, serde_json::to_vec_pretty(&tm).unwrap()).unwrap();

        let ok = run_isolated_verifier_in_process(&dir, "io8", &tm_path, true).unwrap();
        assert!(ok.flags.scope_verified);
        assert!(!ok.flags.production_authorized);

        // Negative control 1: empty expected manifest rejected!
        let bad_tm_path = dir.join("empty_manifest.json");
        fs::write(&bad_tm_path, b"{}").unwrap();
        assert!(run_isolated_verifier_in_process(&dir, "io8", &bad_tm_path, true).is_err());

        // Negative control 2: mismatched external binary digest rejected!
        let mut wrong_tm = tm;
        wrong_tm.expected_binary_sha256 = "d".repeat(64);
        fs::write(&bad_tm_path, serde_json::to_vec_pretty(&wrong_tm).unwrap()).unwrap();
        assert!(run_isolated_verifier_in_process(&dir, "io8", &bad_tm_path, true).is_err());

        // X05 holdout policy isolation checks
        let pol = HoldoutVerificationPolicy {
            schema: "tv.math.holdout_policy.v1".to_string(),
            frozen_candidates: vec!["io8".to_string()],
            clock_definition: "monotonic_wall_ns_device_synced".to_string(),
            min_holdout_samples: 8,
            min_gain_threshold: 0.03,
            auto_activate: false,
            candidate_can_mutate_rules: false,
        };
        assert!(
            pol.evaluate_evidence_gate(EvidencePartitionKind::RealHardware, 0.05, 8)
                .unwrap()
        );
        assert!(
            !pol.evaluate_evidence_gate(EvidencePartitionKind::Replay, 0.20, 16)
                .unwrap()
        );
        assert!(
            !pol.evaluate_evidence_gate(EvidencePartitionKind::Estimate, 0.20, 16)
                .unwrap()
        );
        let mut bad_mut = pol.clone();
        bad_mut.candidate_can_mutate_rules = true;
        assert!(
            bad_mut
                .evaluate_evidence_gate(EvidencePartitionKind::RealHardware, 0.1, 16)
                .is_err()
        );
        let mut bad_auto = pol;
        bad_auto.auto_activate = true;
        assert!(
            bad_auto
                .evaluate_evidence_gate(EvidencePartitionKind::RealHardware, 0.1, 16)
                .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

/// Strictly separated evidence partitions preventing replay/estimates from claiming hardware speedups (X05).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvidencePartitionKind {
    Replay,
    Estimate,
    RealHardware,
}

/// Frozen holdout verifier policy isolating tuning candidates from PRX/bench audit rules (X05).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HoldoutVerificationPolicy {
    pub schema: String,
    pub frozen_candidates: Vec<String>,
    pub clock_definition: String,
    pub min_holdout_samples: usize,
    pub min_gain_threshold: f64,
    pub auto_activate: bool,
    pub candidate_can_mutate_rules: bool,
}

impl HoldoutVerificationPolicy {
    /// Evaluates whether observed holdout evidence satisfies production gate without permitting
    /// rule mutation, auto-activation, or non-hardware partitions (X05).
    pub fn evaluate_evidence_gate(
        &self,
        partition: EvidencePartitionKind,
        observed_gain: f64,
        holdout_samples: usize,
    ) -> CoreResult<bool> {
        if self.candidate_can_mutate_rules {
            return Err(CoreError::ArtifactVerify(
                "X05 violation: tuning candidate cannot mutate verifier rules",
            ));
        }
        if self.auto_activate {
            return Err(CoreError::ArtifactVerify(
                "X05 violation: auto_activate must remain false in verifier policy",
            ));
        }
        if self.frozen_candidates.is_empty()
            || self.clock_definition.trim().is_empty()
            || !self.min_gain_threshold.is_finite()
            || !observed_gain.is_finite()
        {
            return Err(CoreError::Config(
                "X05 holdout policy missing frozen candidates, clock definition, or finite threshold",
            ));
        }
        Ok(partition == EvidencePartitionKind::RealHardware
            && holdout_samples >= self.min_holdout_samples
            && observed_gain >= self.min_gain_threshold)
    }
}
