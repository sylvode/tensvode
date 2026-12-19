//! Math-infrastructure evidence archive interface hooked into `tune_report` (`B07`).
//!
//! Records full run identity (model, dataset, device, step, policy, RNG stream digest,
//! actual kernel, raw observations, environment, and reference identity), guarantees
//! idempotent repeat writes, isolates legacy receipts as read-only, and fails closed on
//! missing fields or tampering without ever upgrading verdict status.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tensvode_bench_core::trial::sha256_hex_bytes;
use tensvode_core_error::{CoreError, CoreResult};

/// Canonical schema identifier for v1 mathematical evidence receipts (`B07`).
pub const TV_MATH_RECEIPT_SCHEMA_V1: &str = "tv.math.receipt.v1";

/// Allowed verdict labels inside sealed math evidence receipts (mirrors `B04`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ArchivedVerdictState {
    Pass,
    Fail,
    InvalidReference,
    Inconclusive,
    Blocked,
    NotRun,
    NotApplicable,
}

impl ArchivedVerdictState {
    #[must_use]
    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }
}

/// Complete run identity required on every v1 math evidence receipt (`B07`, §3.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MathRunIdentity {
    pub freeze_id: String,
    pub source_commit: String,
    pub binary_sha256: String,
    pub model_id: String,
    pub model_digest: String,
    pub dataset_split_id: String,
    pub dataset_digest: String,
    pub backend: String,
    pub device_id: String,
    pub actual_kernel: String,
    pub step_or_node: String,
    pub policy_id: String,
    pub rng_stream_digest: String,
    pub reference_id: String,
    pub reference_digest: String,
    pub environment_fingerprint: String,
}

impl MathRunIdentity {
    /// Fails closed if any required identity field is blank.
    pub fn validate(&self) -> CoreResult<()> {
        let fields = [
            ("freeze_id", &self.freeze_id),
            ("source_commit", &self.source_commit),
            ("binary_sha256", &self.binary_sha256),
            ("model_id", &self.model_id),
            ("model_digest", &self.model_digest),
            ("dataset_split_id", &self.dataset_split_id),
            ("dataset_digest", &self.dataset_digest),
            ("backend", &self.backend),
            ("device_id", &self.device_id),
            ("actual_kernel", &self.actual_kernel),
            ("step_or_node", &self.step_or_node),
            ("policy_id", &self.policy_id),
            ("rng_stream_digest", &self.rng_stream_digest),
            ("reference_id", &self.reference_id),
            ("reference_digest", &self.reference_digest),
            ("environment_fingerprint", &self.environment_fingerprint),
        ];
        for (name, value) in fields {
            if value.trim().is_empty() {
                return Err(CoreError::ArtifactVerify(match name {
                    "freeze_id" => "missing required identity field: freeze_id",
                    "source_commit" => "missing required identity field: source_commit",
                    "binary_sha256" => "missing required identity field: binary_sha256",
                    "model_id" => "missing required identity field: model_id",
                    "model_digest" => "missing required identity field: model_digest",
                    "dataset_split_id" => "missing required identity field: dataset_split_id",
                    "dataset_digest" => "missing required identity field: dataset_digest",
                    "backend" => "missing required identity field: backend",
                    "device_id" => "missing required identity field: device_id",
                    "actual_kernel" => "missing required identity field: actual_kernel",
                    "step_or_node" => "missing required identity field: step_or_node",
                    "policy_id" => "missing required identity field: policy_id",
                    "rng_stream_digest" => "missing required identity field: rng_stream_digest",
                    "reference_id" => "missing required identity field: reference_id",
                    "reference_digest" => "missing required identity field: reference_digest",
                    _ => "missing required identity field: environment_fingerprint",
                }));
            }
        }
        Ok(())
    }
}

/// Authoritative sealed receipt written to `runs/<freeze>/<node>/.../verdict.json` (`B07`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MathEvidenceReceipt {
    pub schema: String,
    pub spec_id: String,
    pub identity: MathRunIdentity,
    pub verdict: ArchivedVerdictState,
    /// Strictly derived from `verdict == Pass`; tampering with mismatching `passed` fails verification.
    pub passed: bool,
    pub raw_observations_file: String,
    pub raw_observations_sha256: String,
    pub command_line: Vec<String>,
    pub exit_code: i32,
    #[serde(default)]
    pub reasons: Vec<String>,
}

impl MathEvidenceReceipt {
    /// Validates schema major version, required identity fields, and `passed == verdict.is_pass()`.
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != TV_MATH_RECEIPT_SCHEMA_V1 {
            return Err(CoreError::ArtifactVerify(
                "incompatible math receipt schema version",
            ));
        }
        if self.spec_id.trim().is_empty() {
            return Err(CoreError::ArtifactVerify("math receipt missing spec_id"));
        }
        if self.raw_observations_file.trim().is_empty() || self.raw_observations_sha256.len() != 64
        {
            return Err(CoreError::ArtifactVerify(
                "math receipt missing raw_observations_file or valid 64-hex sha256",
            ));
        }
        if self.passed != self.verdict.is_pass() {
            return Err(CoreError::ArtifactVerify(
                "math receipt tampered: passed flag disagrees with verdict state",
            ));
        }
        self.identity.validate()
    }
}

/// Outcome of writing a sealed math receipt directory (`B07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MathArchiveWriteOutcome {
    Written {
        checksums_path: PathBuf,
        receipt_sha256: String,
    },
    IdempotentMatch {
        checksums_path: PathBuf,
        receipt_sha256: String,
    },
}

/// Read-only view for legacy receipts lacking `tv.math.receipt.v1` identity metadata (`B07`).
/// Legacy receipts can be inspected for historical display ONLY and NEVER upgrade to v1 `PASS`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyReceiptView {
    pub read_only: bool,
    pub eligible_for_v1_verdict: bool,
    pub detected_schema: Option<String>,
    pub raw_sha256: String,
    pub reason: String,
}

/// Writes `identity.json`, `command.txt`, `observations.jsonl`, `verdict.json`, and
/// `math_checksums.txt` idempotently. Repeat identical writes return [`MathArchiveWriteOutcome::IdempotentMatch`];
/// conflicting overwrites fail closed.
pub fn write_sealed_math_receipt(
    archive_dir: &Path,
    receipt: &MathEvidenceReceipt,
    raw_observations_jsonl: &str,
) -> CoreResult<MathArchiveWriteOutcome> {
    receipt.validate()?;
    let obs_sha = sha256_hex_bytes(raw_observations_jsonl.as_bytes());
    if obs_sha != receipt.raw_observations_sha256 {
        return Err(CoreError::ArtifactVerify(
            "raw_observations_sha256 does not match raw_observations_jsonl payload",
        ));
    }

    let identity_bytes = serde_json::to_vec_pretty(&receipt.identity)
        .map_err(|_| CoreError::Config("serialize MathRunIdentity"))?;
    let verdict_bytes = serde_json::to_vec_pretty(receipt)
        .map_err(|_| CoreError::Config("serialize MathEvidenceReceipt"))?;
    let command_bytes = format!("{}\n", receipt.command_line.join(" ")).into_bytes();

    let mut tracked: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    tracked.insert("identity.json".to_string(), identity_bytes);
    tracked.insert("command.txt".to_string(), command_bytes);
    tracked.insert(
        receipt.raw_observations_file.clone(),
        raw_observations_jsonl.as_bytes().to_vec(),
    );
    tracked.insert("verdict.json".to_string(), verdict_bytes.clone());

    let mut checksums = String::new();
    for (rel, bytes) in &tracked {
        let digest = sha256_hex_bytes(bytes);
        checksums.push_str(&format!("{digest}  {rel}\n"));
    }
    let checksums_path = archive_dir.join("math_checksums.txt");
    let receipt_sha = sha256_hex_bytes(&verdict_bytes);

    if checksums_path.is_file() {
        let existing = fs::read_to_string(&checksums_path)
            .map_err(|e| CoreError::IoError(format!("read existing math_checksums.txt: {e}")))?;
        if existing == checksums {
            // Confirm on-disk files also still verify cleanly.
            let _ = verify_math_receipt_archive(archive_dir)?;
            return Ok(MathArchiveWriteOutcome::IdempotentMatch {
                checksums_path,
                receipt_sha256: receipt_sha,
            });
        }
        return Err(CoreError::ArtifactVerify(
            "conflicting math receipt write attempted on an already-sealed archive directory",
        ));
    }

    fs::create_dir_all(archive_dir)
        .map_err(|e| CoreError::IoError(format!("create math archive dir: {e}")))?;
    for (rel, bytes) in &tracked {
        fs::write(archive_dir.join(rel), bytes)
            .map_err(|e| CoreError::IoError(format!("write {rel}: {e}")))?;
    }
    fs::write(&checksums_path, checksums.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write math_checksums.txt: {e}")))?;

    Ok(MathArchiveWriteOutcome::Written {
        checksums_path,
        receipt_sha256: receipt_sha,
    })
}

/// Verifies every tracked file in `math_checksums.txt` and validates the sealed [`MathEvidenceReceipt`].
/// Any missing file, tampered byte, or verdict/passed inconsistency fails closed.
pub fn verify_math_receipt_archive(archive_dir: &Path) -> CoreResult<MathEvidenceReceipt> {
    let cs_raw = fs::read_to_string(archive_dir.join("math_checksums.txt"))
        .map_err(|_| CoreError::ArtifactVerify("missing math_checksums.txt"))?;
    let mut expected = BTreeMap::new();
    for line in cs_raw.lines().filter(|l| !l.trim().is_empty()) {
        let Some((digest, rel)) = line.split_once("  ") else {
            return Err(CoreError::ArtifactVerify("malformed math_checksums.txt"));
        };
        expected.insert(rel.to_string(), digest.to_string());
    }
    for req in ["identity.json", "command.txt", "verdict.json"] {
        if !expected.contains_key(req) {
            return Err(CoreError::ArtifactVerify(
                "required math archive file missing from math_checksums.txt",
            ));
        }
    }
    for (rel, exp_sha) in &expected {
        let bytes = fs::read(archive_dir.join(rel))
            .map_err(|_| CoreError::ArtifactVerify("tracked math archive file missing"))?;
        if sha256_hex_bytes(&bytes) != *exp_sha {
            return Err(CoreError::ArtifactVerify(
                "math archive SHA-256 mismatch (tampered receipt or observation)",
            ));
        }
    }
    let verdict_bytes = fs::read(archive_dir.join("verdict.json"))
        .map_err(|_| CoreError::ArtifactVerify("missing verdict.json"))?;
    let receipt: MathEvidenceReceipt = serde_json::from_slice(&verdict_bytes)
        .map_err(|_| CoreError::ArtifactVerify("corrupted verdict.json"))?;
    receipt.validate()?;
    let obs_bytes = fs::read(archive_dir.join(&receipt.raw_observations_file))
        .map_err(|_| CoreError::ArtifactVerify("missing raw_observations_file"))?;
    if sha256_hex_bytes(&obs_bytes) != receipt.raw_observations_sha256 {
        return Err(CoreError::ArtifactVerify(
            "raw observations digest mismatch against verdict.json",
        ));
    }
    Ok(receipt)
}

/// Inspects a legacy JSON receipt strictly in read-only isolated mode (`eligible_for_v1_verdict = false`).
pub fn inspect_legacy_receipt_readonly(raw_json: &str) -> CoreResult<LegacyReceiptView> {
    let val: serde_json::Value = serde_json::from_str(raw_json)
        .map_err(|_| CoreError::ArtifactVerify("invalid JSON in legacy receipt"))?;
    let schema = val
        .get("schema")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);
    if schema.as_deref() == Some(TV_MATH_RECEIPT_SCHEMA_V1) {
        return Err(CoreError::Config(
            "v1 math receipt should be verified via verify_math_receipt_archive, not legacy viewer",
        ));
    }
    Ok(LegacyReceiptView {
        read_only: true,
        eligible_for_v1_verdict: false,
        detected_schema: schema,
        raw_sha256: sha256_hex_bytes(raw_json.as_bytes()),
        reason: "legacy receipt lacks tv.math.receipt.v1 identity; display read-only only"
            .to_string(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_receipt(obs_jsonl: &str) -> MathEvidenceReceipt {
        MathEvidenceReceipt {
            schema: TV_MATH_RECEIPT_SCHEMA_V1.to_string(),
            spec_id: "D23.decode_round_probe_gate.v1".to_string(),
            identity: MathRunIdentity {
                freeze_id: "F01-dev-test".to_string(),
                source_commit: "f76148b".to_string(),
                binary_sha256: "a".repeat(64),
                model_id: "Inkling-2-Mini".to_string(),
                model_digest: "b".repeat(64),
                dataset_split_id: "holdout-v1".to_string(),
                dataset_digest: "c".repeat(64),
                backend: "cpu".to_string(),
                device_id: "cpu:0".to_string(),
                actual_kernel: "cpu_scalar_f64".to_string(),
                step_or_node: "V03".to_string(),
                policy_id: "exact_v1".to_string(),
                rng_stream_digest: "d".repeat(64),
                reference_id: "oracle.D23.exact_verdict_matrix".to_string(),
                reference_digest: "e".repeat(64),
                environment_fingerprint: "macos-aarch64-rustc-1.100.1".to_string(),
            },
            verdict: ArchivedVerdictState::NotRun,
            passed: false,
            raw_observations_file: "observations.jsonl".to_string(),
            raw_observations_sha256: sha256_hex_bytes(obs_jsonl.as_bytes()),
            command_line: vec![
                "tv".to_string(),
                "bench".to_string(),
                "math".to_string(),
                "verify".to_string(),
            ],
            exit_code: 3,
            reasons: vec!["pre-F01 development scaffolding".to_string()],
        }
    }

    #[test]
    fn b07_idempotent_write_legacy_isolation_and_tamper_rejection() {
        let obs = "{\"case\":\"VC01\"}\n";
        let rec = sample_receipt(obs);
        let dir = std::env::temp_dir().join(format!("tv_b07_arch_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // 1. Initial write succeeds; identical repeat write is idempotent.
        let w1 = write_sealed_math_receipt(&dir, &rec, obs).unwrap();
        assert!(matches!(w1, MathArchiveWriteOutcome::Written { .. }));
        let w2 = write_sealed_math_receipt(&dir, &rec, obs).unwrap();
        assert!(matches!(
            w2,
            MathArchiveWriteOutcome::IdempotentMatch { .. }
        ));

        // 2. Conflicting write attempting to upgrade verdict to PASS fails closed.
        let mut upgraded = rec.clone();
        upgraded.verdict = ArchivedVerdictState::Pass;
        upgraded.passed = true;
        assert!(write_sealed_math_receipt(&dir, &upgraded, obs).is_err());

        // 3. Missing required identity field fails closed.
        let mut missing_id = rec.clone();
        missing_id.identity.actual_kernel.clear();
        assert!(missing_id.validate().is_err());

        // 4. Tampering verdict.json directly fails verification.
        let tampered_dir = std::env::temp_dir().join(format!("tv_b07_tamp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tampered_dir);
        write_sealed_math_receipt(&tampered_dir, &rec, obs).unwrap();
        let v_raw = fs::read_to_string(tampered_dir.join("verdict.json")).unwrap();
        fs::write(
            tampered_dir.join("verdict.json"),
            v_raw.replace("\"NOT_RUN\"", "\"PASS\""),
        )
        .unwrap();
        assert!(verify_math_receipt_archive(&tampered_dir).is_err());

        // 5. Legacy receipt displays strictly read-only and never eligible for v1 PASS.
        let legacy =
            inspect_legacy_receipt_readonly(r#"{"schema":"tv.tune.decision.v1","passed":true}"#)
                .unwrap();
        assert!(legacy.read_only && !legacy.eligible_for_v1_verdict);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&tampered_dir);
    }
}
