//! Cross-repo Evidence Contracts (`B01`–`B07`, `B2.01-TV`), Exact Decision Data Join (`A4.01`),
//! and Independent Paired Cluster Statistical Review (`B08`–`B10`, `B2.06`, `tv-train review-stats`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};
use tensvode_model_ir::{hmac_sha256_hex, reject_duplicate_json_keys, sha256_hex};

use crate::extract_opt_str;
use crate::rsi_contracts::{
    CanonicalSplit, EvidenceRecord, ExecutionOutcome, RewardRecord, SCHEMA_EVIDENCE_V1,
    SplitIsolationRegistry, SplitRegistryEntry, evaluate_reward_eligibility,
};

/// Strict 8-tuple 1-to-1 join identity key (`B04`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JoinIdentityKey {
    pub tenant: String,
    pub run_id: String,
    pub root_task: String,
    pub rollout_id: String,
    pub attempt: u32,
    pub sample_id: String,
    pub snapshot_id: String,
    pub split: String,
}

impl JoinIdentityKey {
    pub fn validate(&self) -> CoreResult<()> {
        if self.tenant.trim().is_empty()
            || self.run_id.trim().is_empty()
            || self.root_task.trim().is_empty()
            || self.rollout_id.trim().is_empty()
            || self.sample_id.trim().is_empty()
            || self.snapshot_id.trim().is_empty()
            || self.split.trim().is_empty()
        {
            return Err(CoreError::ArtifactVerify(
                "B03/B04: JoinIdentityKey requires non-empty tenant, run_id, root_task, rollout_id, sample_id, snapshot_id, and split",
            ));
        }
        Ok(())
    }
}

/// Bidirectional PRX <-> TV evidence contract row (`B01`–`B03`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrxTvEvidenceRow {
    pub schema_version: String,
    pub evidence_id: String,
    pub tenant: String,
    pub run_id: String,
    pub root_task: String,
    pub split_group_id: String,
    pub rollout_id: String,
    pub rollout_group_id: String,
    pub attempt: u32,
    pub sample_id: String,
    pub snapshot_id: String,
    pub split: String,
    pub patch_digest: String,
    pub repo_commit: String,
    pub runner_id: String,
    pub image_digest: String,
    pub suite_digest: String,
    pub repo_clean: bool,
    pub suite_intact: bool,
    pub exit_code: i32,
    pub signal: Option<i32>,
    pub oom_attributed: bool,
    pub expected_tests: usize,
    pub tests_ran: usize,
    pub outcome: String,
}

impl PrxTvEvidenceRow {
    #[must_use]
    pub fn join_key(&self) -> JoinIdentityKey {
        JoinIdentityKey {
            tenant: self.tenant.clone(),
            run_id: self.run_id.clone(),
            root_task: self.root_task.clone(),
            rollout_id: self.rollout_id.clone(),
            attempt: self.attempt,
            sample_id: self.sample_id.clone(),
            snapshot_id: self.snapshot_id.clone(),
            split: self.split.clone(),
        }
    }

    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert("attempt".to_string(), DocValue::Int(i64::from(self.attempt)));
        m.insert(
            "evidence_id".to_string(),
            DocValue::Str(self.evidence_id.clone()),
        );
        m.insert("exit_code".to_string(), DocValue::Int(i64::from(self.exit_code)));
        m.insert(
            "expected_tests".to_string(),
            DocValue::Int(self.expected_tests as i64),
        );
        m.insert(
            "image_digest".to_string(),
            DocValue::Str(self.image_digest.clone()),
        );
        m.insert(
            "oom_attributed".to_string(),
            DocValue::Bool(self.oom_attributed),
        );
        m.insert("outcome".to_string(), DocValue::Str(self.outcome.clone()));
        m.insert(
            "patch_digest".to_string(),
            DocValue::Str(self.patch_digest.clone()),
        );
        m.insert("repo_clean".to_string(), DocValue::Bool(self.repo_clean));
        m.insert(
            "repo_commit".to_string(),
            DocValue::Str(self.repo_commit.clone()),
        );
        m.insert(
            "rollout_group_id".to_string(),
            DocValue::Str(self.rollout_group_id.clone()),
        );
        m.insert(
            "rollout_id".to_string(),
            DocValue::Str(self.rollout_id.clone()),
        );
        m.insert(
            "root_task".to_string(),
            DocValue::Str(self.root_task.clone()),
        );
        m.insert("run_id".to_string(), DocValue::Str(self.run_id.clone()));
        m.insert(
            "runner_id".to_string(),
            DocValue::Str(self.runner_id.clone()),
        );
        m.insert(
            "sample_id".to_string(),
            DocValue::Str(self.sample_id.clone()),
        );
        m.insert(
            "schema_version".to_string(),
            DocValue::Str(self.schema_version.clone()),
        );
        m.insert(
            "signal".to_string(),
            self.signal.map_or(DocValue::Null, |s| DocValue::Int(i64::from(s))),
        );
        m.insert(
            "snapshot_id".to_string(),
            DocValue::Str(self.snapshot_id.clone()),
        );
        m.insert("split".to_string(), DocValue::Str(self.split.clone()));
        m.insert(
            "split_group_id".to_string(),
            DocValue::Str(self.split_group_id.clone()),
        );
        m.insert(
            "suite_digest".to_string(),
            DocValue::Str(self.suite_digest.clone()),
        );
        m.insert("suite_intact".to_string(), DocValue::Bool(self.suite_intact));
        m.insert("tenant".to_string(), DocValue::Str(self.tenant.clone()));
        m.insert("tests_ran".to_string(), DocValue::Int(self.tests_ran as i64));
        DocValue::Table(m).to_canonical_json()
    }
}

const KNOWN_EVIDENCE_FIELDS: &[&str] = &[
    "attempt",
    "evidence_id",
    "exit_code",
    "expected_tests",
    "image_digest",
    "oom_attributed",
    "outcome",
    "patch_digest",
    "repo_clean",
    "repo_commit",
    "rollout_group_id",
    "rollout_id",
    "root_task",
    "run_id",
    "runner_id",
    "sample_id",
    "schema_version",
    "signal",
    "snapshot_id",
    "split",
    "split_group_id",
    "suite_digest",
    "suite_intact",
    "tenant",
    "tests_ran",
];

/// Strict B03 bidirectional JSON parser rejecting duplicate keys, unknown fields, and missing
/// required identity fields (`snapshot_id`, `tenant`, `run_id`, `rollout_id`, `sample_id`, etc.).
pub fn parse_prx_tv_evidence_json_strict(raw: &str) -> CoreResult<PrxTvEvidenceRow> {
    reject_duplicate_json_keys(raw)?;
    let doc = parse_json_doc(raw)?;
    let map = doc
        .as_table()
        .ok_or(CoreError::ArtifactVerify("B03: evidence row must be JSON object"))?;
    let known: BTreeSet<&str> = KNOWN_EVIDENCE_FIELDS.iter().copied().collect();
    for k in map.keys() {
        if !known.contains(k.as_str()) {
            return Err(CoreError::ArtifactVerify(
                "B03: unknown field rejected in PRX<->TV evidence schema",
            ));
        }
    }
    let req_str = |key: &str| -> CoreResult<String> {
        map.get(key)
            .and_then(DocValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .ok_or(CoreError::ArtifactVerify(
                "B03: missing required non-empty string field in evidence row",
            ))
    };
    let req_bool = |key: &str| -> CoreResult<bool> {
        map.get(key)
            .and_then(DocValue::as_bool)
            .ok_or(CoreError::ArtifactVerify(
                "B03: missing required boolean field in evidence row",
            ))
    };
    let req_i64 = |key: &str| -> CoreResult<i64> {
        match map.get(key) {
            Some(DocValue::Int(i)) => Ok(*i),
            _ => Err(CoreError::ArtifactVerify(
                "B03: missing required integer field in evidence row",
            )),
        }
    };

    let schema_version = req_str("schema_version")?;
    if schema_version != SCHEMA_EVIDENCE_V1 {
        return Err(CoreError::ArtifactVerify(
            "B03: schema_version must equal tv-evidence-v1",
        ));
    }
    let signal = match map.get("signal") {
        None | Some(DocValue::Null) => None,
        Some(DocValue::Int(i)) => Some(*i as i32),
        _ => {
            return Err(CoreError::ArtifactVerify(
                "B03: signal must be integer or null",
            ));
        }
    };
    let attempt_i = req_i64("attempt")?;
    if attempt_i < 0 {
        return Err(CoreError::ArtifactVerify("B03: attempt must be >= 0"));
    }
    let expected_tests = usize::try_from(req_i64("expected_tests")?)
        .map_err(|_| CoreError::ArtifactVerify("B03: expected_tests must be >= 0"))?;
    let tests_ran = usize::try_from(req_i64("tests_ran")?)
        .map_err(|_| CoreError::ArtifactVerify("B03: tests_ran must be >= 0"))?;

    let row = PrxTvEvidenceRow {
        schema_version,
        evidence_id: req_str("evidence_id")?,
        tenant: req_str("tenant")?,
        run_id: req_str("run_id")?,
        root_task: req_str("root_task")?,
        split_group_id: req_str("split_group_id")?,
        rollout_id: req_str("rollout_id")?,
        rollout_group_id: req_str("rollout_group_id")?,
        attempt: attempt_i as u32,
        sample_id: req_str("sample_id")?,
        snapshot_id: req_str("snapshot_id")?,
        split: req_str("split")?,
        patch_digest: req_str("patch_digest")?,
        repo_commit: req_str("repo_commit")?,
        runner_id: req_str("runner_id")?,
        image_digest: req_str("image_digest")?,
        suite_digest: req_str("suite_digest")?,
        repo_clean: req_bool("repo_clean")?,
        suite_intact: req_bool("suite_intact")?,
        exit_code: req_i64("exit_code")? as i32,
        signal,
        oom_attributed: req_bool("oom_attributed")?,
        expected_tests,
        tests_ran,
        outcome: req_str("outcome")?,
    };
    row.join_key().validate()?;
    Ok(row)
}

/// Evaluates `B01` (`repo_clean=false` -> quarantine!) and `B02` (exit 137 / signal 9 without
/// attributed OOM -> `UnattributedExit137` quarantine, `reward=None`!) on a parsed evidence row.
#[must_use]
pub fn evaluate_prx_tv_evidence(row: &PrxTvEvidenceRow) -> RewardRecord {
    // B01: dirty repo MUST be quarantined (NEVER reward=1 or 0!).
    if !row.repo_clean {
        return RewardRecord {
            evidence_id: row.evidence_id.clone(),
            root_task: row.root_task.clone(),
            rollout_group_id: row.rollout_group_id.clone(),
            snapshot_id: row.snapshot_id.clone(),
            patch_digest: row.patch_digest.clone(),
            rule_version: "tv-reward-truth-v2.1".to_string(),
            evidence_valid: false,
            total: None,
            eligible_rft: false,
            eligible_rl: false,
            reason: "quarantined_dirty_repo_b01".to_string(),
        };
    }

    // B02: exit 137 or signal 9 without attributed cgroup/kernel OOM -> UnattributedExit137 quarantine!
    let is_sigkill = row.exit_code == 137 || row.signal == Some(9);
    let mapped_outcome = if !row.suite_intact {
        ExecutionOutcome::TestSuiteTampered
    } else if is_sigkill && !row.oom_attributed {
        ExecutionOutcome::UnattributedExit137
    } else {
        match row.outcome.trim().to_ascii_lowercase().as_str() {
            "all_required_passed" | "pass" | "passed" => ExecutionOutcome::AllRequiredPassed,
            "assertion_failed" | "fail" | "failed" => ExecutionOutcome::AssertionFailed,
            "credible_compile_failed" | "compile_failed" => ExecutionOutcome::CredibleCompileFailed,
            "test_suite_tampered" | "tampered" => ExecutionOutcome::TestSuiteTampered,
            "empty_suite_claimed_pass" => ExecutionOutcome::EmptySuiteClaimedPass,
            "attributed_model_timeout" | "timeout" => ExecutionOutcome::AttributedModelTimeout,
            "unattributed_exit_137" | "exit_137" => ExecutionOutcome::UnattributedExit137,
            _ => ExecutionOutcome::InfraOrRunnerFailure,
        }
    };

    let ev = EvidenceRecord {
        evidence_id: row.evidence_id.clone(),
        rollout_id: row.rollout_id.clone(),
        root_task: row.root_task.clone(),
        rollout_group_id: row.rollout_group_id.clone(),
        snapshot_id: row.snapshot_id.clone(),
        patch_digest: row.patch_digest.clone(),
        repo_commit: row.repo_commit.clone(),
        runner_id: row.runner_id.clone(),
        image_digest: row.image_digest.clone(),
        suite_digest: row.suite_digest.clone(),
        expected_tests: row.expected_tests,
        tests_ran: row.tests_ran,
        exit_code: row.exit_code,
        outcome: mapped_outcome,
        allow_attributed_timeout_zero: false,
    };
    evaluate_reward_eligibility(&ev)
}

/// Applies B01 (`repo_clean=false`) and B02 (`exit_code==137 || signal==9` without `oom_attributed`)
/// overrides for legacy `load_evidence_jsonl` in `rsi_cli_post_train.rs`.
#[must_use]
pub fn apply_b01_b02_outcome_guard(
    repo_clean_opt: Option<bool>,
    exit_code: i32,
    signal_opt: Option<i32>,
    oom_attributed: bool,
    base_outcome: ExecutionOutcome,
) -> ExecutionOutcome {
    if repo_clean_opt == Some(false) {
        return ExecutionOutcome::InfraOrRunnerFailure;
    }
    if (exit_code == 137 || signal_opt == Some(9)) && !oom_attributed {
        return ExecutionOutcome::UnattributedExit137;
    }
    base_outcome
}

/// Combined P0-1 + B01 + B02 outcome guard for `tv-evidence-v1` JSONL ingestion.
#[must_use]
pub fn guard_evidence_jsonl_outcome(
    obj: &crate::rsi_json::RsiJson,
    suite_intact: bool,
    timed_out: bool,
    exit_code: i32,
    parsed_outcome: ExecutionOutcome,
) -> ExecutionOutcome {
    if !suite_intact {
        return ExecutionOutcome::TestSuiteTampered;
    }
    if timed_out && (parsed_outcome == ExecutionOutcome::AllRequiredPassed || exit_code == 0) {
        return ExecutionOutcome::InfraOrRunnerFailure;
    }
    let as_bool = |v: &crate::rsi_json::RsiJson| match v {
        crate::rsi_json::RsiJson::Bool(b) => Some(*b),
        _ => None,
    };
    let repo_clean = obj
        .get("attestation")
        .and_then(|a| a.get("repo_clean"))
        .or_else(|| obj.get("repo_clean"))
        .and_then(as_bool);
    let signal = obj
        .get("exit")
        .and_then(|e| e.get("signal"))
        .or_else(|| obj.get("signal"))
        .and_then(crate::rsi_json::RsiJson::as_f64)
        .map(|v| v as i32);
    let oom_attributed = obj
        .get("exit")
        .and_then(|e| e.get("oom_attributed"))
        .or_else(|| obj.get("oom_attributed"))
        .and_then(as_bool)
        .unwrap_or(false);
    apply_b01_b02_outcome_guard(repo_clean, exit_code, signal, oom_attributed, parsed_outcome)
}

/// Signed full-coverage split registry enforcing `B07` & `R01` (rejects ANY unregistered
/// `root_task` or `split_group_id` as well as cross-split overlap!).
#[derive(Clone, Debug)]
pub struct SignedSplitRegistry {
    isolation: SplitIsolationRegistry,
    by_root: BTreeMap<String, CanonicalSplit>,
    by_group: BTreeMap<String, CanonicalSplit>,
    entries_digest: String,
    hmac_signature_hex: String,
}

impl SignedSplitRegistry {
    pub fn build_signed(entries: &[SplitRegistryEntry], secret: &[u8]) -> CoreResult<Self> {
        if entries.is_empty() || secret.is_empty() {
            return Err(CoreError::Config(
                "B07: SignedSplitRegistry requires non-empty entries and signing secret",
            ));
        }
        let mut isolation = SplitIsolationRegistry::default();
        let mut by_root = BTreeMap::new();
        let mut by_group = BTreeMap::new();
        let mut canonical_lines = Vec::with_capacity(entries.len());
        for e in entries {
            isolation.register(e)?;
            by_root.insert(e.root_task.clone(), e.split);
            by_group.insert(e.split_group_id.clone(), e.split);
            canonical_lines.push(format!(
                "{}|{}|{}|{:?}",
                e.root_task, e.split_group_id, e.normalized_digest, e.split
            ));
        }
        canonical_lines.sort();
        let entries_digest = sha256_hex(canonical_lines.join("\n").as_bytes());
        let hmac_signature_hex = hmac_sha256_hex(secret, entries_digest.as_bytes());
        Ok(Self {
            isolation,
            by_root,
            by_group,
            entries_digest,
            hmac_signature_hex,
        })
    }

    pub fn verify_signature(&self, secret: &[u8]) -> CoreResult<()> {
        let expected = hmac_sha256_hex(secret, self.entries_digest.as_bytes());
        if expected != self.hmac_signature_hex {
            return Err(CoreError::ArtifactVerify(
                "B07: split registry signature mismatch",
            ));
        }
        let _ = &self.isolation;
        Ok(())
    }

    /// Strict full-coverage lookup: REJECTS any unregistered `root_task` or `split_group_id`
    /// and rejects mismatched declared split!
    pub fn lookup_verified(
        &self,
        root_task: &str,
        split_group_id: &str,
        declared_split: &str,
    ) -> CoreResult<CanonicalSplit> {
        let parsed = CanonicalSplit::parse_strict(declared_split)?;
        let Some(&reg_root) = self.by_root.get(root_task) else {
            return Err(CoreError::ArtifactVerify(
                "B07: unregistered root_task rejected by full-coverage split registry",
            ));
        };
        let Some(&reg_group) = self.by_group.get(split_group_id) else {
            return Err(CoreError::ArtifactVerify(
                "B07: unregistered split_group_id rejected by full-coverage split registry",
            ));
        };
        if reg_root != reg_group || reg_root != parsed {
            return Err(CoreError::ArtifactVerify(
                "B07/R01: declared split disagrees with signed split registry",
            ));
        }
        Ok(reg_root)
    }

    #[must_use]
    pub fn entries_digest(&self) -> &str {
        &self.entries_digest
    }
}

/// Rollout training sample joined 1-to-1 against `PrxTvEvidenceRow` (`B04`–`B06`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutExportCandidate {
    pub key: JoinIdentityKey,
    pub split_group_id: String,
    pub prompt: String,
    pub completion: String,
}

/// Receipt emitted by `export_run_isolated_rft_positives` (`B04`–`B07`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunIsolatedExportReceipt {
    pub run_id: String,
    pub run_dir: String,
    pub exported_rows: usize,
    pub quarantined_sealed: usize,
    pub quarantined_invalid: usize,
    pub negatives_excluded: usize,
    pub positives_jsonl_sha256: String,
    pub manifest_sha256: String,
}

/// Exports verified RFT positive trajectories with strict `B04` 1-to-1 join, `B05` pre-write
/// `sealed_test` quarantine, `B06` run-isolated non-overwriting directory with fresh `rows=0`
/// manifest on all-negative reruns, and `B07` full-coverage split registry enforcement!
pub fn export_run_isolated_rft_positives(
    out_root: &Path,
    run_id: &str,
    rollouts: &[RolloutExportCandidate],
    evidences: &[PrxTvEvidenceRow],
    registry: &SignedSplitRegistry,
    registry_secret: &[u8],
) -> CoreResult<RunIsolatedExportReceipt> {
    if run_id.trim().is_empty() {
        return Err(CoreError::Config("B06: run_id must be non-empty"));
    }
    registry.verify_signature(registry_secret)?;

    let run_dir = out_root.join(run_id);
    if run_dir.exists() {
        return Err(CoreError::ArtifactVerify(
            "B06: run-isolated export directory already exists; refusing overwrite or stale reuse",
        ));
    }

    // Index evidences strictly by full 8-tuple JoinIdentityKey (B04: no duplicate keys!).
    let mut ev_by_key: BTreeMap<JoinIdentityKey, &PrxTvEvidenceRow> = BTreeMap::new();
    for ev in evidences {
        let k = ev.join_key();
        k.validate()?;
        if ev_by_key.insert(k, ev).is_some() {
            return Err(CoreError::ArtifactVerify(
                "B04: duplicate JoinIdentityKey in evidence rows",
            ));
        }
    }

    let mut seen_rollout_keys = BTreeSet::new();
    let mut exported_lines = Vec::new();
    let mut quarantined_sealed = 0_usize;
    let mut quarantined_invalid = 0_usize;
    let mut negatives_excluded = 0_usize;

    for cand in rollouts {
        cand.key.validate()?;
        if !seen_rollout_keys.insert(cand.key.clone()) {
            return Err(CoreError::ArtifactVerify(
                "B04: duplicate JoinIdentityKey in rollout rows",
            ));
        }
        // B07: Full-coverage split registry check on EVERY rollout.
        let verified_split =
            registry.lookup_verified(&cand.key.root_task, &cand.split_group_id, &cand.key.split)?;

        // B05: Quarantine sealed_test BEFORE writing ANY JSONL output!
        if verified_split == CanonicalSplit::SealedTest {
            quarantined_sealed += 1;
            continue;
        }
        if verified_split != CanonicalSplit::Train {
            continue;
        }

        // B04: Exact 1-to-1 join with evidence row on full 8-tuple key.
        let Some(ev) = ev_by_key.get(&cand.key) else {
            return Err(CoreError::ArtifactVerify(
                "B04: rollout missing exact 1-to-1 matching evidence row",
            ));
        };
        let reward = evaluate_prx_tv_evidence(ev);
        if !reward.evidence_valid || reward.total.is_none() {
            quarantined_invalid += 1;
            continue;
        }
        if !reward.eligible_rft {
            negatives_excluded += 1;
            continue;
        }

        let mut row_doc = BTreeMap::new();
        row_doc.insert("attempt".to_string(), DocValue::Int(i64::from(cand.key.attempt)));
        row_doc.insert("completion".to_string(), DocValue::Str(cand.completion.clone()));
        row_doc.insert("prompt".to_string(), DocValue::Str(cand.prompt.clone()));
        row_doc.insert("reward".to_string(), DocValue::Float(1.0));
        row_doc.insert(
            "rollout_id".to_string(),
            DocValue::Str(cand.key.rollout_id.clone()),
        );
        row_doc.insert(
            "root_task".to_string(),
            DocValue::Str(cand.key.root_task.clone()),
        );
        row_doc.insert("run_id".to_string(), DocValue::Str(cand.key.run_id.clone()));
        row_doc.insert(
            "sample_id".to_string(),
            DocValue::Str(cand.key.sample_id.clone()),
        );
        row_doc.insert(
            "snapshot_id".to_string(),
            DocValue::Str(cand.key.snapshot_id.clone()),
        );
        row_doc.insert("split".to_string(), DocValue::Str("train".to_string()));
        row_doc.insert("tenant".to_string(), DocValue::Str(cand.key.tenant.clone()));
        exported_lines.push(DocValue::Table(row_doc).to_canonical_json());
    }

    // B06: Write fresh run-isolated directory even when exported_rows == 0!
    fs::create_dir_all(&run_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", run_dir.display())))?;
    let jsonl_body = if exported_lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", exported_lines.join("\n"))
    };
    let positives_sha = sha256_hex(jsonl_body.as_bytes());
    fs::write(run_dir.join("positives.jsonl"), jsonl_body.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write positives.jsonl: {e}")))?;

    let mut manifest = BTreeMap::new();
    manifest.insert(
        "negatives_excluded".to_string(),
        DocValue::Int(negatives_excluded as i64),
    );
    manifest.insert(
        "positives_jsonl_sha256".to_string(),
        DocValue::Str(positives_sha.clone()),
    );
    manifest.insert(
        "quarantined_invalid".to_string(),
        DocValue::Int(quarantined_invalid as i64),
    );
    manifest.insert(
        "quarantined_sealed".to_string(),
        DocValue::Int(quarantined_sealed as i64),
    );
    manifest.insert("rows".to_string(), DocValue::Int(exported_lines.len() as i64));
    manifest.insert("run_id".to_string(), DocValue::Str(run_id.to_string()));
    manifest.insert(
        "schema_version".to_string(),
        DocValue::Str("tv-rft-export-manifest/v1".to_string()),
    );
    manifest.insert(
        "split_registry_digest".to_string(),
        DocValue::Str(registry.entries_digest().to_string()),
    );
    let man_json = DocValue::Table(manifest).to_canonical_json();
    let manifest_sha256 = sha256_hex(man_json.as_bytes());
    fs::write(run_dir.join("export_manifest.json"), man_json.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write export_manifest.json: {e}")))?;

    Ok(RunIsolatedExportReceipt {
        run_id: run_id.to_string(),
        run_dir: run_dir.to_string_lossy().into_owned(),
        exported_rows: exported_lines.len(),
        quarantined_sealed,
        quarantined_invalid,
        negatives_excluded,
        positives_jsonl_sha256: positives_sha,
        manifest_sha256,
    })
}

// =========================================================================
// A4.01: Exact Decision Data Join + Permutation-Equivariant Action Encoding
// =========================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct A4DecisionStep {
    pub step_id: String,
    pub episode_id: String,
    pub root_task: String,
    pub split_group_id: String,
    pub split: String,
    pub prompt_text: String,
    pub candidate_actions: Vec<String>,
    pub chosen_index: usize,
    pub outcome_reward: f32,
    pub next_step_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JoinedDecisionRow {
    pub step_id: String,
    pub episode_id: String,
    pub root_task: String,
    pub split: CanonicalSplit,
    pub chosen_action_content: String,
    pub action_embeddings: Vec<Vec<f32>>,
    pub chosen_embedding: Vec<f32>,
    pub next_step_id: Option<String>,
    pub next_prompt_digest: Option<String>,
    pub outcome_reward: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalDecisionDataset {
    pub rows: Vec<JoinedDecisionRow>,
    pub dataset_digest: String,
}

/// Content-based permutation-equivariant action encoder (`A4.01`):
/// encodes an action solely from its canonical content string so permuting the order of
/// `candidate_actions` produces the exact same embedding for each action!
#[must_use]
pub fn encode_action_content(action_text: &str, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(dim);
    let mut block_idx = 0_u32;
    while out.len() < dim {
        let mut msg = Vec::with_capacity(action_text.len() + 24);
        msg.extend_from_slice(b"tv-action-enc/v1|");
        msg.extend_from_slice(&block_idx.to_le_bytes());
        msg.push(b'|');
        msg.extend_from_slice(action_text.trim().as_bytes());
        let h = sha256(&msg);
        for chunk in h.chunks_exact(4) {
            if out.len() >= dim {
                break;
            }
            let u = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let v = (f64::from(u) / f64::from(u32::MAX)) * 2.0 - 1.0;
            out.push(v as f32);
        }
        block_idx += 1;
    }
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for v in &mut out {
            *v /= norm;
        }
    }
    out
}

/// Joins decision steps strictly via explicit `next_step_id` (NEVER adjacent row!), verifies
/// full-coverage split registry mappings, rejects sealed leakage & cross-split/cross-episode edges,
/// and canonicalizes into an order-invariant dataset (`A4.01`).
pub fn join_and_canonicalize_decision_dataset(
    steps: &[A4DecisionStep],
    registry: &SignedSplitRegistry,
    registry_secret: &[u8],
    action_dim: usize,
) -> CoreResult<CanonicalDecisionDataset> {
    if steps.is_empty() || action_dim == 0 {
        return Err(CoreError::Config(
            "A4.01: non-empty steps and action_dim >= 1 required",
        ));
    }
    registry.verify_signature(registry_secret)?;

    let mut by_step_id: BTreeMap<&str, (&A4DecisionStep, CanonicalSplit)> = BTreeMap::new();
    let mut episode_split: BTreeMap<&str, CanonicalSplit> = BTreeMap::new();

    for s in steps {
        if s.step_id.trim().is_empty()
            || s.episode_id.trim().is_empty()
            || s.candidate_actions.is_empty()
            || s.chosen_index >= s.candidate_actions.len()
            || !s.outcome_reward.is_finite()
        {
            return Err(CoreError::ArtifactVerify(
                "A4.01: malformed decision step identity, actions, or reward",
            ));
        }
        let split = registry.lookup_verified(&s.root_task, &s.split_group_id, &s.split)?;
        if split == CanonicalSplit::SealedTest {
            return Err(CoreError::ArtifactVerify(
                "A4.01/B05: sealed_test step rejected from training decision dataset",
            ));
        }
        if let Some(prev) = episode_split.insert(s.episode_id.as_str(), split) {
            if prev != split {
                return Err(CoreError::ArtifactVerify(
                    "A4.01: episode crosses dataset splits",
                ));
            }
        }
        if by_step_id.insert(s.step_id.as_str(), (s, split)).is_some() {
            return Err(CoreError::ArtifactVerify("A4.01: duplicate step_id"));
        }
    }

    let mut ordered_steps: Vec<(&A4DecisionStep, CanonicalSplit)> =
        by_step_id.values().copied().collect();
    ordered_steps.sort_by(|a, b| {
        a.0.episode_id
            .cmp(&b.0.episode_id)
            .then_with(|| a.0.step_id.cmp(&b.0.step_id))
    });

    let mut rows = Vec::with_capacity(ordered_steps.len());
    let mut digest_buf = Vec::new();
    for (s, split) in ordered_steps {
        let next_prompt_digest = if let Some(ref next_id) = s.next_step_id {
            let Some(&(target, target_split)) = by_step_id.get(next_id.as_str()) else {
                return Err(CoreError::ArtifactVerify(
                    "A4.01: next_step_id references unknown step",
                ));
            };
            if target.step_id == s.step_id
                || target.episode_id != s.episode_id
                || target_split != split
            {
                return Err(CoreError::ArtifactVerify(
                    "A4.01: next_step_id edge crosses episode/split or forms self-loop",
                ));
            }
            Some(sha256_hex(target.prompt_text.as_bytes()))
        } else {
            None
        };

        let action_embeddings: Vec<Vec<f32>> = s
            .candidate_actions
            .iter()
            .map(|a| encode_action_content(a, action_dim))
            .collect();
        let chosen_action_content = s.candidate_actions[s.chosen_index].clone();
        let chosen_embedding = action_embeddings[s.chosen_index].clone();

        // Order-invariant canonical digest over step identity, explicit edge, and chosen content.
        digest_buf.extend_from_slice(s.episode_id.as_bytes());
        digest_buf.push(b'|');
        digest_buf.extend_from_slice(s.step_id.as_bytes());
        digest_buf.push(b'|');
        digest_buf.extend_from_slice(chosen_action_content.as_bytes());
        digest_buf.push(b'|');
        if let Some(ref nid) = s.next_step_id {
            digest_buf.extend_from_slice(nid.as_bytes());
        }
        digest_buf.push(b'\n');

        rows.push(JoinedDecisionRow {
            step_id: s.step_id.clone(),
            episode_id: s.episode_id.clone(),
            root_task: s.root_task.clone(),
            split,
            chosen_action_content,
            action_embeddings,
            chosen_embedding,
            next_step_id: s.next_step_id.clone(),
            next_prompt_digest,
            outcome_reward: s.outcome_reward,
        });
    }

    Ok(CanonicalDecisionDataset {
        rows,
        dataset_digest: hex_lower(&sha256(&digest_buf)),
    })
}

// =========================================================================
// B2.06 / B08–B10: Independent Statistical Review & Reconciliation
// =========================================================================

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpectedTrialKey {
    pub project: String,
    pub root_task: String,
    pub seed: u64,
    pub arm: String, // "control" | "candidate"
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedTrialRow {
    pub project: String,
    pub root_task: String,
    pub seed: u64,
    pub arm: String,
    pub success: Option<bool>,
    pub status: String,
    pub evidence_ref: String,
    pub runner: String,
    pub proposer: String,
    pub sealed_leak_marker: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IndependentStatsReviewReport {
    pub reviewer: String,
    pub total_paired_rows: usize,
    pub project_clusters: usize,
    pub row_weighted_delta_pp: f64,
    pub row_weighted_ci95_low_pp: f64,
    pub row_weighted_ci95_high_pp: f64,
    pub project_equal_weight_delta_pp: f64,
    pub project_equal_weight_ci95_low_pp: f64,
    pub project_equal_weight_ci95_high_pp: f64,
    pub bootstrap_iters: usize,
    pub seed: u64,
    pub min_delta_pp: f64,
    pub min_clusters: usize,
    pub meets_gain_threshold: bool,
    pub verdict: String,
}

impl IndependentStatsReviewReport {
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert(
            "bootstrap_iters".to_string(),
            DocValue::Int(self.bootstrap_iters as i64),
        );
        m.insert(
            "meets_gain_threshold".to_string(),
            DocValue::Bool(self.meets_gain_threshold),
        );
        m.insert(
            "min_clusters".to_string(),
            DocValue::Int(self.min_clusters as i64),
        );
        m.insert("min_delta_pp".to_string(), DocValue::Float(self.min_delta_pp));
        m.insert(
            "project_clusters".to_string(),
            DocValue::Int(self.project_clusters as i64),
        );
        m.insert(
            "project_equal_weight_ci95_high_pp".to_string(),
            DocValue::Float(self.project_equal_weight_ci95_high_pp),
        );
        m.insert(
            "project_equal_weight_ci95_low_pp".to_string(),
            DocValue::Float(self.project_equal_weight_ci95_low_pp),
        );
        m.insert(
            "project_equal_weight_delta_pp".to_string(),
            DocValue::Float(self.project_equal_weight_delta_pp),
        );
        m.insert("reviewer".to_string(), DocValue::Str(self.reviewer.clone()));
        m.insert(
            "row_weighted_ci95_high_pp".to_string(),
            DocValue::Float(self.row_weighted_ci95_high_pp),
        );
        m.insert(
            "row_weighted_ci95_low_pp".to_string(),
            DocValue::Float(self.row_weighted_ci95_low_pp),
        );
        m.insert(
            "row_weighted_delta_pp".to_string(),
            DocValue::Float(self.row_weighted_delta_pp),
        );
        m.insert(
            "schema_version".to_string(),
            DocValue::Str("tv-independent-review-stats/v1".to_string()),
        );
        m.insert("seed".to_string(), DocValue::Int(self.seed as i64));
        m.insert(
            "total_paired_rows".to_string(),
            DocValue::Int(self.total_paired_rows as i64),
        );
        m.insert("verdict".to_string(), DocValue::Str(self.verdict.clone()));
        DocValue::Table(m).to_canonical_json()
    }
}

/// Executes `B2.06` full bidirectional trial reconciliation and paired cluster bootstrap (`B08`–`B10`).
///
/// Strictly rejects:
/// - Self-review (`reviewer == runner` or `reviewer == proposer`).
/// - Sealed leakage markers (`B10`).
/// - `skipped` status or missing boolean success (`B10`).
/// - Missing raw evidence reference (`evidence_ref`).
/// - Missing expected trial (B09), duplicate row, or extra unexpected row (`expected != actual`).
///
/// Computes BOTH explicitly named `row_weighted_delta_pp` AND `project_equal_weight_delta_pp`
/// with matched 10,000-resample fixed-seed paired cluster bootstrap 95% CIs (`B08`).
pub fn evaluate_independent_review(
    expected_trials: &[ExpectedTrialKey],
    observed_rows: &[ObservedTrialRow],
    reviewer: &str,
    bootstrap_iters: usize,
    seed: u64,
    min_delta_pp: f64,
    min_clusters: usize,
) -> CoreResult<IndependentStatsReviewReport> {
    let rev = reviewer.trim();
    if rev.is_empty() || expected_trials.is_empty() || bootstrap_iters == 0 || min_clusters == 0 {
        return Err(CoreError::Config(
            "B2.06: requires non-empty reviewer, expected_trials, bootstrap_iters >= 1, min_clusters >= 1",
        ));
    }

    let mut expected_set: BTreeSet<ExpectedTrialKey> = BTreeSet::new();
    for e in expected_trials {
        if e.project.trim().is_empty()
            || e.root_task.trim().is_empty()
            || !matches!(e.arm.as_str(), "control" | "candidate")
        {
            return Err(CoreError::ArtifactVerify(
                "B2.06: invalid expected trial key (arm must be control or candidate)",
            ));
        }
        if !expected_set.insert(e.clone()) {
            return Err(CoreError::ArtifactVerify(
                "B2.06: duplicate entry in expected_trials",
            ));
        }
    }

    let mut observed_map: BTreeMap<ExpectedTrialKey, bool> = BTreeMap::new();
    for r in observed_rows {
        // B10: sealed leakage marker rejection!
        if r.sealed_leak_marker {
            return Err(CoreError::ArtifactVerify(
                "HOLDOUT_EXPOSED (B10): sealed leakage marker detected in review rows",
            ));
        }
        // B10: skipped status or missing success rejection!
        if r.status.trim().eq_ignore_ascii_case("skipped") || r.success.is_none() {
            return Err(CoreError::ArtifactVerify(
                "RECEIPT_INCOMPLETE (B10): skipped or missing-outcome trial row rejected",
            ));
        }
        if r.evidence_ref.trim().is_empty() {
            return Err(CoreError::ArtifactVerify(
                "RECEIPT_INCOMPLETE: missing raw evidence_ref on trial row",
            ));
        }
        // Self-review prohibition!
        if rev == r.runner.trim() || rev == r.proposer.trim() {
            return Err(CoreError::ArtifactVerify(
                "SELF_REVIEW: reviewer cannot equal runner or proposer",
            ));
        }
        let key = ExpectedTrialKey {
            project: r.project.clone(),
            root_task: r.root_task.clone(),
            seed: r.seed,
            arm: r.arm.clone(),
        };
        if observed_map
            .insert(key, r.success.unwrap_or(false))
            .is_some()
        {
            return Err(CoreError::ArtifactVerify(
                "PAIR_SET: duplicate observed trial row rejected",
            ));
        }
    }

    // Bidirectional exact set reconciliation (B09: missing root or extra row rejected!).
    for ek in &expected_set {
        if !observed_map.contains_key(ek) {
            return Err(CoreError::ArtifactVerify(
                "PAIR_SET (B09): missing expected trial row in observed outcomes",
            ));
        }
    }
    for ok in observed_map.keys() {
        if !expected_set.contains(ok) {
            return Err(CoreError::ArtifactVerify(
                "PAIR_SET: unexpected extra trial row absent from frozen expected_trials",
            ));
        }
    }

    // Group into paired (project, root_task, seed) -> (control, candidate).
    let mut pair_keys: BTreeSet<(String, String, u64)> = BTreeSet::new();
    for ek in &expected_set {
        pair_keys.insert((ek.project.clone(), ek.root_task.clone(), ek.seed));
    }

    let mut by_project: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut total_diff = 0.0_f64;
    let mut total_pairs = 0_usize;

    for (project, root_task, trial_seed) in pair_keys {
        let ctrl_k = ExpectedTrialKey {
            project: project.clone(),
            root_task: root_task.clone(),
            seed: trial_seed,
            arm: "control".to_string(),
        };
        let cand_k = ExpectedTrialKey {
            project: project.clone(),
            root_task,
            seed: trial_seed,
            arm: "candidate".to_string(),
        };
        let Some(&ctrl_ok) = observed_map.get(&ctrl_k) else {
            return Err(CoreError::ArtifactVerify(
                "PAIR_SET: unpaired candidate missing control arm",
            ));
        };
        let Some(&cand_ok) = observed_map.get(&cand_k) else {
            return Err(CoreError::ArtifactVerify(
                "PAIR_SET: unpaired control missing candidate arm",
            ));
        };
        let d = (if cand_ok { 1.0 } else { 0.0 }) - (if ctrl_ok { 1.0 } else { 0.0 });
        total_diff += d;
        total_pairs += 1;
        by_project.entry(project).or_default().push(d);
    }

    if total_pairs == 0 || by_project.is_empty() {
        return Err(CoreError::ArtifactVerify("B2.06: zero paired rows"));
    }

    // Estimand 1: Row-weighted delta (pp).
    let row_weighted_delta_pp = (total_diff / (total_pairs as f64)) * 100.0;

    // Estimand 2: Project-equal-weight delta (pp) — Spec §10.5 primary estimand!
    let cluster_stats: Vec<(f64, usize, f64)> = by_project
        .values()
        .map(|ds| {
            let s: f64 = ds.iter().sum();
            let n = ds.len();
            (s, n, s / (n as f64))
        })
        .collect();
    let k = cluster_stats.len();
    let project_equal_weight_delta_pp =
        (cluster_stats.iter().map(|c| c.2).sum::<f64>() / (k as f64)) * 100.0;

    // Fixed-seed 10,000-resample paired cluster bootstrap computing EACH estimand's CI under
    // its EXACT SAME weighting (zero mixing of row-weighted point estimate with equal-cluster CI!).
    let mut eq_samples = Vec::with_capacity(bootstrap_iters);
    let mut rw_samples = Vec::with_capacity(bootstrap_iters);
    let mut st = seed ^ 0x5456_4232_3036_5256_u64;
    for _ in 0..bootstrap_iters {
        let mut sum_mean = 0.0_f64;
        let mut sum_diff = 0.0_f64;
        let mut sum_cnt = 0_usize;
        for _ in 0..k {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let idx = ((z ^ (z >> 31)) as usize) % k;
            let (csum, ccnt, cmean) = cluster_stats[idx];
            sum_mean += cmean;
            sum_diff += csum;
            sum_cnt += ccnt;
        }
        eq_samples.push((sum_mean / (k as f64)) * 100.0);
        rw_samples.push((sum_diff / (sum_cnt.max(1) as f64)) * 100.0);
    }
    eq_samples.sort_by(f64::total_cmp);
    rw_samples.sort_by(f64::total_cmp);
    let lo_idx = ((bootstrap_iters as f64) * 0.025).floor() as usize;
    let hi_idx = (((bootstrap_iters as f64) * 0.975).floor() as usize).min(bootstrap_iters - 1);

    let eq_lo = eq_samples[lo_idx];
    let eq_hi = eq_samples[hi_idx];
    let rw_lo = rw_samples[lo_idx];
    let rw_hi = rw_samples[hi_idx];

    let meets_gain_threshold = k >= min_clusters
        && project_equal_weight_delta_pp >= min_delta_pp
        && eq_lo > 0.0;
    let verdict = if meets_gain_threshold {
        "CONFIRMED_GAIN".to_string()
    } else {
        "NO_CONFIRMED_GAIN".to_string()
    };

    Ok(IndependentStatsReviewReport {
        reviewer: rev.to_string(),
        total_paired_rows: total_pairs,
        project_clusters: k,
        row_weighted_delta_pp,
        row_weighted_ci95_low_pp: rw_lo,
        row_weighted_ci95_high_pp: rw_hi,
        project_equal_weight_delta_pp,
        project_equal_weight_ci95_low_pp: eq_lo,
        project_equal_weight_ci95_high_pp: eq_hi,
        bootstrap_iters,
        seed,
        min_delta_pp,
        min_clusters,
        meets_gain_threshold,
        verdict,
    })
}

/// CLI entrypoint for `tv-train review-stats --expected <path> --rows <path> --reviewer <id> --out <path>`.
pub fn run_review_stats_cli(args: &[String]) -> CoreResult<String> {
    let expected_path = extract_opt_str(args, "--expected")?.ok_or(CoreError::Config(
        "tv-train review-stats requires --expected <jsonl|json>",
    ))?;
    let rows_path = extract_opt_str(args, "--rows")?.ok_or(CoreError::Config(
        "tv-train review-stats requires --rows <jsonl|json>",
    ))?;
    let reviewer = extract_opt_str(args, "--reviewer")?.ok_or(CoreError::Config(
        "tv-train review-stats requires --reviewer <id>",
    ))?;
    let out_path = extract_opt_str(args, "--out")?;
    let iters = extract_opt_str(args, "--iterations")?
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(10_000);
    let seed = extract_opt_str(args, "--seed")?
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(42);
    let min_delta_pp = extract_opt_str(args, "--min-delta-pp")?
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let min_clusters = extract_opt_str(args, "--min-clusters")?
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);

    let expected = load_expected_trials(Path::new(expected_path))?;
    let rows = load_observed_trial_rows(Path::new(rows_path))?;
    let report = evaluate_independent_review(
        &expected,
        &rows,
        reviewer,
        iters,
        seed,
        min_delta_pp,
        min_clusters,
    )?;
    let json = report.to_canonical_json();
    if let Some(op) = out_path {
        let p = Path::new(op);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", parent.display())))?;
            }
        }
        fs::write(p, &json).map_err(|e| CoreError::IoError(format!("write {op}: {e}")))?;
    }
    Ok(json)
}

fn load_json_or_jsonl_objects(path: &Path) -> CoreResult<Vec<DocValue>> {
    let raw = fs::read_to_string(path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        reject_duplicate_json_keys(trimmed)?;
        let doc = parse_json_doc(trimmed)?;
        return doc
            .as_array()
            .map(|s| s.to_vec())
            .ok_or(CoreError::Config("expected JSON array"));
    }
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        reject_duplicate_json_keys(l)?;
        out.push(parse_json_doc(l)?);
    }
    Ok(out)
}

fn load_expected_trials(path: &Path) -> CoreResult<Vec<ExpectedTrialKey>> {
    let objs = load_json_or_jsonl_objects(path)?;
    let mut out = Vec::with_capacity(objs.len());
    for o in objs {
        let project = o
            .get("project")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactVerify("expected trial missing project"))?
            .to_string();
        let root_task = o
            .get("root_task")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactVerify("expected trial missing root_task"))?
            .to_string();
        let seed = o
            .get("seed")
            .and_then(DocValue::as_usize)
            .ok_or(CoreError::ArtifactVerify("expected trial missing seed"))? as u64;
        let arm = o
            .get("arm")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactVerify("expected trial missing arm"))?
            .to_string();
        out.push(ExpectedTrialKey {
            project,
            root_task,
            seed,
            arm,
        });
    }
    Ok(out)
}

fn load_observed_trial_rows(path: &Path) -> CoreResult<Vec<ObservedTrialRow>> {
    let objs = load_json_or_jsonl_objects(path)?;
    let mut out = Vec::with_capacity(objs.len());
    for o in objs {
        let project = o
            .get("project")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactVerify("observed row missing project"))?
            .to_string();
        let root_task = o
            .get("root_task")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactVerify("observed row missing root_task"))?
            .to_string();
        let seed = o
            .get("seed")
            .and_then(DocValue::as_usize)
            .ok_or(CoreError::ArtifactVerify("observed row missing seed"))? as u64;
        let arm = o
            .get("arm")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactVerify("observed row missing arm"))?
            .to_string();
        let success = o.get("success").and_then(DocValue::as_bool);
        let status = o
            .get("status")
            .and_then(DocValue::as_str)
            .unwrap_or("completed")
            .to_string();
        let evidence_ref = o
            .get("evidence_ref")
            .and_then(DocValue::as_str)
            .unwrap_or("")
            .to_string();
        let runner = o
            .get("runner")
            .and_then(DocValue::as_str)
            .unwrap_or("")
            .to_string();
        let proposer = o
            .get("proposer")
            .and_then(DocValue::as_str)
            .unwrap_or("")
            .to_string();
        let sealed_leak_marker = o
            .get("sealed_leak_marker")
            .and_then(DocValue::as_bool)
            .unwrap_or(false);
        out.push(ObservedTrialRow {
            project,
            root_task,
            seed,
            arm,
            success,
            status,
            evidence_ref,
            runner,
            proposer,
            sealed_leak_marker,
        });
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::rsi_contracts::normalized_task_digest;

    fn mk_registry(secret: &[u8]) -> SignedSplitRegistry {
        let entries = vec![
            SplitRegistryEntry {
                split_group_id: "grp-tr-1".to_string(),
                source_id: "repo-a".to_string(),
                repo_commit: "abc123".to_string(),
                root_task: "task-1".to_string(),
                normalized_digest: normalized_task_digest("fix rust parser"),
                split: CanonicalSplit::Train,
                derived_from_patch: None,
            },
            SplitRegistryEntry {
                split_group_id: "grp-val-1".to_string(),
                source_id: "repo-b".to_string(),
                repo_commit: "def456".to_string(),
                root_task: "task-val".to_string(),
                normalized_digest: normalized_task_digest("validate json"),
                split: CanonicalSplit::Validation,
                derived_from_patch: None,
            },
            SplitRegistryEntry {
                split_group_id: "grp-sealed-1".to_string(),
                source_id: "repo-c".to_string(),
                repo_commit: "789abc".to_string(),
                root_task: "task-sealed".to_string(),
                normalized_digest: normalized_task_digest("blind holdout task"),
                split: CanonicalSplit::SealedTest,
                derived_from_patch: None,
            },
        ];
        SignedSplitRegistry::build_signed(&entries, secret).unwrap()
    }

    fn mk_evidence(
        rollout_id: &str,
        root_task: &str,
        group: &str,
        split: &str,
        outcome: &str,
        exit_code: i32,
        repo_clean: bool,
    ) -> PrxTvEvidenceRow {
        PrxTvEvidenceRow {
            schema_version: SCHEMA_EVIDENCE_V1.to_string(),
            evidence_id: format!("ev-{rollout_id}"),
            tenant: "t1".to_string(),
            run_id: "run-1".to_string(),
            root_task: root_task.to_string(),
            split_group_id: group.to_string(),
            rollout_id: rollout_id.to_string(),
            rollout_group_id: group.to_string(),
            attempt: 0,
            sample_id: format!("samp-{rollout_id}"),
            snapshot_id: "snap-001".to_string(),
            split: split.to_string(),
            patch_digest: sha256_hex(rollout_id.as_bytes()),
            repo_commit: "70ab8dc".to_string(),
            runner_id: "runner-1".to_string(),
            image_digest: "img-sha".to_string(),
            suite_digest: "suite-sha".to_string(),
            repo_clean,
            suite_intact: true,
            exit_code,
            signal: None,
            oom_attributed: false,
            expected_tests: 4,
            tests_ran: if exit_code == 0 { 4 } else { 4 },
            outcome: outcome.to_string(),
        }
    }

    #[test]
    fn t_b2_01_pos() {
        let secret = b"prx-tv-split-secret";
        let reg = mk_registry(secret);
        let base = std::env::temp_dir().join(format!("tv_b201_pos_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        // B03: Bidirectional JSON roundtrip byte-exact.
        let ev_pos = mk_evidence("r-pos", "task-1", "grp-tr-1", "train", "all_required_passed", 0, true);
        let ev_neg = mk_evidence("r-neg", "task-1", "grp-tr-1", "train", "assertion_failed", 1, true);
        let ev_sealed = mk_evidence(
            "r-seal",
            "task-sealed",
            "grp-sealed-1",
            "sealed_test",
            "all_required_passed",
            0,
            true,
        );
        let json_pos = ev_pos.to_canonical_json();
        let reparsed = parse_prx_tv_evidence_json_strict(&json_pos).unwrap();
        assert_eq!(reparsed, ev_pos);
        assert_eq!(reparsed.to_canonical_json(), json_pos);

        // B04 + B05 + B07: same root with 1 positive + 1 negative + 1 sealed -> exports exact 1 positive!
        let rollouts = vec![
            RolloutExportCandidate {
                key: ev_pos.join_key(),
                split_group_id: "grp-tr-1".to_string(),
                prompt: "fix parser".to_string(),
                completion: "patch ok".to_string(),
            },
            RolloutExportCandidate {
                key: ev_neg.join_key(),
                split_group_id: "grp-tr-1".to_string(),
                prompt: "fix parser".to_string(),
                completion: "patch fail".to_string(),
            },
            RolloutExportCandidate {
                key: ev_sealed.join_key(),
                split_group_id: "grp-sealed-1".to_string(),
                prompt: "secret blind".to_string(),
                completion: "secret answer".to_string(),
            },
        ];
        let rcpt = export_run_isolated_rft_positives(
            &base,
            "run-1",
            &rollouts,
            &[ev_pos, ev_neg.clone(), ev_sealed],
            &reg,
            secret,
        )
        .unwrap();
        assert_eq!(rcpt.exported_rows, 1);
        assert_eq!(rcpt.negatives_excluded, 1);
        assert_eq!(rcpt.quarantined_sealed, 1);
        let written = fs::read_to_string(base.join("run-1/positives.jsonl")).unwrap();
        assert!(!written.contains("secret blind"));
        assert_eq!(written.lines().count(), 1);

        // B06: All-negative rerun in fresh run-isolated dir publishes fresh empty manifest (rows=0)!
        let mut ev_neg_r2 = ev_neg;
        ev_neg_r2.run_id = "run-2".to_string();
        let roll_r2 = vec![RolloutExportCandidate {
            key: ev_neg_r2.join_key(),
            split_group_id: "grp-tr-1".to_string(),
            prompt: "fix parser".to_string(),
            completion: "patch fail".to_string(),
        }];
        let rcpt2 = export_run_isolated_rft_positives(
            &base,
            "run-2",
            &roll_r2,
            &[ev_neg_r2],
            &reg,
            secret,
        )
        .unwrap();
        assert_eq!(rcpt2.exported_rows, 0);
        let man2 = fs::read_to_string(base.join("run-2/export_manifest.json")).unwrap();
        assert!(man2.contains("\"rows\":0"));
        assert!(fs::read_to_string(base.join("run-2/positives.jsonl")).unwrap().is_empty());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn t_b2_01_neg() {
        let secret = b"prx-tv-split-secret";
        let reg = mk_registry(secret);

        // B01: repo_clean=false MUST quarantine (never reward=1!).
        let dirty = mk_evidence("r-dirty", "task-1", "grp-tr-1", "train", "all_required_passed", 0, false);
        let rew_dirty = evaluate_prx_tv_evidence(&dirty);
        assert!(!rew_dirty.evidence_valid);
        assert_eq!(rew_dirty.total, None);
        assert!(!rew_dirty.eligible_rft);

        // B02: exit 137 or signal 9 without attributed OOM -> quarantine (reward=None, NEVER 0 or 1!).
        let mut sig9 = mk_evidence("r-137", "task-1", "grp-tr-1", "train", "assertion_failed", 137, true);
        sig9.signal = Some(9);
        sig9.oom_attributed = false;
        let rew_137 = evaluate_prx_tv_evidence(&sig9);
        assert!(!rew_137.evidence_valid);
        assert_eq!(rew_137.total, None);

        // B03: unknown field, duplicate key, or missing snapshot_id rejected!
        let valid_json = dirty.to_canonical_json();
        let unknown_field = valid_json.replacen('{', r#"{"sneaky_extra":1,"#, 1);
        assert!(parse_prx_tv_evidence_json_strict(&unknown_field).is_err());
        let dup_key = valid_json.replacen('{', r#"{"tenant":"t1","#, 1);
        assert!(parse_prx_tv_evidence_json_strict(&dup_key).is_err());
        let missing_snap = valid_json.replace("\"snapshot_id\":\"snap-001\",", "");
        assert!(parse_prx_tv_evidence_json_strict(&missing_snap).is_err());

        // B07: unregistered root_task rejected!
        assert!(reg.lookup_verified("unregistered-root", "grp-tr-1", "train").is_err());
        // B06: refusing overwrite of existing run_id directory!
        let base = std::env::temp_dir().join(format!("tv_b201_neg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("run-dup")).unwrap();
        assert!(export_run_isolated_rft_positives(&base, "run-dup", &[], &[], &reg, secret).is_err());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn t_a4_01_pos() {
        let secret = b"a401-secret";
        let reg = mk_registry(secret);
        let s1 = A4DecisionStep {
            step_id: "s1".to_string(),
            episode_id: "ep1".to_string(),
            root_task: "task-1".to_string(),
            split_group_id: "grp-tr-1".to_string(),
            split: "train".to_string(),
            prompt_text: "state 1".to_string(),
            candidate_actions: vec!["edit_fn_a".to_string(), "run_cargo_test".to_string()],
            chosen_index: 1,
            outcome_reward: 1.0,
            next_step_id: Some("s2".to_string()),
        };
        let s2 = A4DecisionStep {
            step_id: "s2".to_string(),
            episode_id: "ep1".to_string(),
            root_task: "task-1".to_string(),
            split_group_id: "grp-tr-1".to_string(),
            split: "train".to_string(),
            prompt_text: "state 2".to_string(),
            candidate_actions: vec!["finish".to_string(), "retry".to_string()],
            chosen_index: 0,
            outcome_reward: 1.0,
            next_step_id: None,
        };
        let ds_fwd = join_and_canonicalize_decision_dataset(&[s1.clone(), s2.clone()], &reg, secret, 16).unwrap();
        // Order-invariant: reversed input rows yield identical canonical dataset & digest!
        let ds_rev = join_and_canonicalize_decision_dataset(&[s2, s1.clone()], &reg, secret, 16).unwrap();
        assert_eq!(ds_fwd.dataset_digest, ds_rev.dataset_digest);
        assert_eq!(ds_fwd.rows[0].next_step_id.as_deref(), Some("s2"));
        assert!(ds_fwd.rows[0].next_prompt_digest.is_some());

        // Permutation-equivariant action encoding: swapping candidate_actions keeps same embedding for same action!
        let mut s1_perm = s1;
        s1_perm.candidate_actions.swap(0, 1);
        s1_perm.chosen_index = 0; // Still "run_cargo_test"!
        s1_perm.next_step_id = None;
        let ds_p = join_and_canonicalize_decision_dataset(&[s1_perm], &reg, secret, 16).unwrap();
        assert_eq!(ds_p.rows[0].chosen_embedding, ds_fwd.rows[0].chosen_embedding);
    }

    #[test]
    fn t_a4_01_neg() {
        let secret = b"a401-secret";
        let reg = mk_registry(secret);
        // 1. Cross-split edge rejected!
        let s_tr = A4DecisionStep {
            step_id: "s1".to_string(),
            episode_id: "ep1".to_string(),
            root_task: "task-1".to_string(),
            split_group_id: "grp-tr-1".to_string(),
            split: "train".to_string(),
            prompt_text: "state 1".to_string(),
            candidate_actions: vec!["a".to_string()],
            chosen_index: 0,
            outcome_reward: 1.0,
            next_step_id: Some("s_val".to_string()),
        };
        let s_val = A4DecisionStep {
            step_id: "s_val".to_string(),
            episode_id: "ep1".to_string(),
            root_task: "task-val".to_string(),
            split_group_id: "grp-val-1".to_string(),
            split: "validation".to_string(),
            prompt_text: "state val".to_string(),
            candidate_actions: vec!["b".to_string()],
            chosen_index: 0,
            outcome_reward: 1.0,
            next_step_id: None,
        };
        assert!(join_and_canonicalize_decision_dataset(&[s_tr.clone(), s_val], &reg, secret, 8).is_err());

        // 2. Missing next_step_id target rejected!
        assert!(join_and_canonicalize_decision_dataset(&[s_tr], &reg, secret, 8).is_err());

        // 3. Sealed split rejected!
        let s_sealed = A4DecisionStep {
            step_id: "s_seal".to_string(),
            episode_id: "ep_s".to_string(),
            root_task: "task-sealed".to_string(),
            split_group_id: "grp-sealed-1".to_string(),
            split: "sealed_test".to_string(),
            prompt_text: "blind".to_string(),
            candidate_actions: vec!["a".to_string()],
            chosen_index: 0,
            outcome_reward: 1.0,
            next_step_id: None,
        };
        assert!(join_and_canonicalize_decision_dataset(&[s_sealed], &reg, secret, 8).is_err());
    }

    fn build_20_cluster_195_row_b08_counterexample() -> (Vec<ExpectedTrialKey>, Vec<ObservedTrialRow>) {
        // Exact 20-cluster 195-row counterexample (Spec §10.5):
        // - Cluster p00: 100 rows, +50 net gains -> mean = 0.50
        // - Cluster p01: 20 rows, +4 net gains -> mean = 0.20
        // - Clusters p02..p16 (15 clusters): 4 rows each = 60 rows, 0 net gains -> mean = 0.00
        // - Clusters p17..p19 (3 clusters): 5 rows each = 15 rows, 0 net gains -> mean = 0.00
        // Totals: 20 clusters, 195 paired rows, 54/195 = 27.6923 pp row-weighted vs 0.70/20 = 3.5000 pp project-equal!
        let mut expected = Vec::new();
        let mut observed = Vec::new();
        let mut add_cluster = |proj: &str, rows: usize, pos_gains: usize| {
            for i in 0..rows {
                let root = format!("{proj}-task-{i}");
                let cand_ok = i < pos_gains;
                for (arm, ok) in [("control", false), ("candidate", cand_ok)] {
                    expected.push(ExpectedTrialKey {
                        project: proj.to_string(),
                        root_task: root.clone(),
                        seed: 42,
                        arm: arm.to_string(),
                    });
                    observed.push(ObservedTrialRow {
                        project: proj.to_string(),
                        root_task: root.clone(),
                        seed: 42,
                        arm: arm.to_string(),
                        success: Some(ok),
                        status: "completed".to_string(),
                        evidence_ref: format!("ev://{proj}/{i}/{arm}"),
                        runner: "runner-bot".to_string(),
                        proposer: "autopilot-bot".to_string(),
                        sealed_leak_marker: false,
                    });
                }
            }
        };
        add_cluster("p00", 100, 50);
        add_cluster("p01", 20, 4);
        for c in 2..17 {
            add_cluster(&format!("p{c:02}"), 4, 0);
        }
        for c in 17..20 {
            add_cluster(&format!("p{c:02}"), 5, 0);
        }
        (expected, observed)
    }

    #[test]
    fn t_b2_06_pos() {
        let (expected, observed) = build_20_cluster_195_row_b08_counterexample();
        let rep = evaluate_independent_review(&expected, &observed, "independent-verifier", 10_000, 42, 5.0, 20).unwrap();
        assert_eq!(rep.project_clusters, 20);
        assert_eq!(rep.total_paired_rows, 195);
        // Reproduces exact 27.69 pp row-weighted vs 3.50 pp project-equal-weight!
        assert!(
            (rep.row_weighted_delta_pp - 27.69230769).abs() < 0.01,
            "row_weighted_delta_pp={}",
            rep.row_weighted_delta_pp
        );
        assert!(
            (rep.project_equal_weight_delta_pp - 3.50).abs() < 1e-6,
            "project_equal_weight_delta_pp={}",
            rep.project_equal_weight_delta_pp
        );
        // Project-equal CI brackets 3.50 pp (NOT 27.69 pp!), and fails 5.0 pp threshold!
        assert!(rep.project_equal_weight_ci95_low_pp <= rep.project_equal_weight_delta_pp);
        assert!(rep.project_equal_weight_delta_pp <= rep.project_equal_weight_ci95_high_pp);
        assert!(!rep.meets_gain_threshold);
    }

    #[test]
    fn t_b2_06_neg() {
        let (expected, observed) = build_20_cluster_195_row_b08_counterexample();

        // 1. B09: Missing expected trial row rejected!
        assert!(
            evaluate_independent_review(&expected, &observed[1..], "independent-verifier", 1000, 42, 0.0, 1)
                .is_err()
        );

        // 2. Duplicate row rejected!
        let mut dup = observed.clone();
        dup.push(observed[0].clone());
        assert!(
            evaluate_independent_review(&expected, &dup, "independent-verifier", 1000, 42, 0.0, 1)
                .is_err()
        );

        // 3. Self-review (reviewer == runner OR proposer) rejected!
        assert!(
            evaluate_independent_review(&expected, &observed, "runner-bot", 1000, 42, 0.0, 1).is_err()
        );
        assert!(
            evaluate_independent_review(&expected, &observed, "autopilot-bot", 1000, 42, 0.0, 1)
                .is_err()
        );

        // 4. B10: Sealed leakage marker rejected!
        let mut leak = observed.clone();
        leak[0].sealed_leak_marker = true;
        assert!(
            evaluate_independent_review(&expected, &leak, "independent-verifier", 1000, 42, 0.0, 1)
                .is_err()
        );

        // 5. B10: `skipped` status rejected!
        let mut skipped = observed.clone();
        skipped[0].status = "skipped".to_string();
        assert!(
            evaluate_independent_review(&expected, &skipped, "independent-verifier", 1000, 42, 0.0, 1)
                .is_err()
        );

        // 6. Missing raw evidence_ref rejected!
        let mut no_ev = observed;
        no_ev[0].evidence_ref.clear();
        assert!(
            evaluate_independent_review(&expected, &no_ev, "independent-verifier", 1000, 42, 0.0, 1)
                .is_err()
        );
    }
}
