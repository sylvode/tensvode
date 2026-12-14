//! Post-Training v2.1 canonical PRX x TV closed-loop contracts (Spec §3.1-§3.3, R01, R12, N10).
//!
//! Defines canonical schemas (`tv-split-registry-v1`, `tv-snapshot-v1`, `tv-rollout-v1`,
//! `tv-evidence-v1`, `tv-reward-v1`, `tv-pair-v1`, `tv-step-label-v1`, `tv-run-v1`,
//! `tv-step-receipt-v1`), cross-file root-task isolation (`R01`), and the fail-closed §3.3
//! reward eligibility truth table (`R12`, `N10`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::{hex_lower, sha256};

pub const SCHEMA_SPLIT_REGISTRY_V1: &str = "tv-split-registry-v1";
pub const SCHEMA_SNAPSHOT_V1: &str = "tv-snapshot-v1";
pub const SCHEMA_ROLLOUT_V1: &str = "tv-rollout-v1";
pub const SCHEMA_EVIDENCE_V1: &str = "tv-evidence-v1";
pub const SCHEMA_REWARD_V1: &str = "tv-reward-v1";
pub const SCHEMA_PAIR_V1: &str = "tv-pair-v1";
pub const SCHEMA_STEP_LABEL_V1: &str = "tv-step-label-v1";
pub const SCHEMA_RUN_V1: &str = "tv-run-v1";
pub const SCHEMA_STEP_RECEIPT_V1: &str = "tv-step-receipt-v1";

/// Validates a canonical 64-character lowercase SHA-256 hex string (Spec §3.1).
#[must_use]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Normalizes problem text (collapsing whitespace & trimming) and returns 64-char SHA-256 hex.
#[must_use]
pub fn normalized_task_digest(text: &str) -> String {
    let mut norm = String::with_capacity(text.len());
    let mut prev_ws = true;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                norm.push(' ');
                prev_ws = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                norm.push(lc);
            }
            prev_ws = false;
        }
    }
    let trimmed = norm.trim();
    hex_lower(&sha256(trimmed.as_bytes()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CanonicalSplit {
    Train,
    Validation,
    SealedTest,
}

impl CanonicalSplit {
    pub fn parse_strict(s: &str) -> CoreResult<Self> {
        match s {
            "train" => Ok(Self::Train),
            "validation" | "val" | "eval" => Ok(Self::Validation),
            "sealed_test" | "test" | "blind" => Ok(Self::SealedTest),
            "dev" => Err(CoreError::Config(
                "split `dev` must be explicitly mapped to `train` or `validation`",
            )),
            _ => Err(CoreError::Config("unknown dataset split value")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitRegistryEntry {
    pub split_group_id: String,
    pub source_id: String,
    pub repo_commit: String,
    pub root_task: String,
    pub normalized_digest: String,
    pub split: CanonicalSplit,
    pub derived_from_patch: Option<String>,
}

/// Enforces `R01` cross-file, cross-group, whitespace-normalized, and patch-lineage isolation
/// across `train`, `validation`, and `sealed_test`.
#[derive(Clone, Debug, Default)]
pub struct SplitIsolationRegistry {
    by_root_task: BTreeMap<String, CanonicalSplit>,
    by_norm_digest: BTreeMap<String, CanonicalSplit>,
    by_group_id: BTreeMap<String, CanonicalSplit>,
    by_patch_lineage: BTreeMap<String, CanonicalSplit>,
}

impl SplitIsolationRegistry {
    pub fn register(&mut self, entry: &SplitRegistryEntry) -> CoreResult<()> {
        if entry.root_task.trim().is_empty()
            || entry.split_group_id.trim().is_empty()
            || !is_valid_sha256_hex(&entry.normalized_digest)
        {
            return Err(CoreError::Config(
                "tv-split-registry-v1 requires non-empty root_task, split_group_id, and 64-hex normalized_digest",
            ));
        }
        if let Some(&prev) = self.by_root_task.get(&entry.root_task) {
            if prev != entry.split {
                return Err(CoreError::ArtifactVerify(
                    "R01 cross-split leakage: root_task already registered in another split",
                ));
            }
        }
        if let Some(&prev) = self.by_norm_digest.get(&entry.normalized_digest) {
            if prev != entry.split {
                return Err(CoreError::ArtifactVerify(
                    "R01 cross-split leakage: normalized_digest matches another split",
                ));
            }
        }
        if let Some(&prev) = self.by_group_id.get(&entry.split_group_id) {
            if prev != entry.split {
                return Err(CoreError::ArtifactVerify(
                    "R01 cross-split leakage: split_group_id appears in multiple splits",
                ));
            }
        }
        if let Some(ref patch) = entry.derived_from_patch {
            if !patch.is_empty() {
                if let Some(&prev) = self.by_patch_lineage.get(patch) {
                    if prev != entry.split {
                        return Err(CoreError::ArtifactVerify(
                            "R01 cross-split leakage: patch-derived task crosses splits",
                        ));
                    }
                }
            }
        }
        self.by_root_task
            .insert(entry.root_task.clone(), entry.split);
        self.by_norm_digest
            .insert(entry.normalized_digest.clone(), entry.split);
        self.by_group_id
            .insert(entry.split_group_id.clone(), entry.split);
        if let Some(ref patch) = entry.derived_from_patch {
            if !patch.is_empty() {
                self.by_patch_lineage.insert(patch.clone(), entry.split);
            }
        }
        Ok(())
    }
}

/// Execution outcome attested by the isolated PRX runner (`tv-evidence-v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionOutcome {
    AllRequiredPassed,
    AssertionFailed,
    CredibleCompileFailed,
    TestSuiteTampered,
    EmptySuiteClaimedPass,
    InfraOrRunnerFailure,
    AttributedModelTimeout,
    UnattributedExit137,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceRecord {
    pub evidence_id: String,
    pub rollout_id: String,
    pub root_task: String,
    pub rollout_group_id: String,
    pub snapshot_id: String,
    pub patch_digest: String,
    pub repo_commit: String,
    pub runner_id: String,
    pub image_digest: String,
    pub suite_digest: String,
    pub expected_tests: usize,
    pub tests_ran: usize,
    pub exit_code: i32,
    pub outcome: ExecutionOutcome,
    pub allow_attributed_timeout_zero: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RewardRecord {
    pub evidence_id: String,
    pub root_task: String,
    pub rollout_group_id: String,
    pub snapshot_id: String,
    pub patch_digest: String,
    pub rule_version: String,
    pub evidence_valid: bool,
    pub total: Option<f64>,
    pub eligible_rft: bool,
    pub eligible_rl: bool,
    pub reason: String,
}

/// Implements the exact Spec §3.3 / R12 Reward Eligibility Truth Table.
#[must_use]
pub fn evaluate_reward_eligibility(ev: &EvidenceRecord) -> RewardRecord {
    let base = |valid: bool, total: Option<f64>, rft: bool, rl: bool, reason: &str| RewardRecord {
        evidence_id: ev.evidence_id.clone(),
        root_task: ev.root_task.clone(),
        rollout_group_id: ev.rollout_group_id.clone(),
        snapshot_id: ev.snapshot_id.clone(),
        patch_digest: ev.patch_digest.clone(),
        rule_version: "tv-reward-truth-v2.1".to_string(),
        evidence_valid: valid,
        total,
        eligible_rft: rft,
        eligible_rl: rl,
        reason: reason.to_string(),
    };

    if ev.evidence_id.is_empty()
        || ev.rollout_id.is_empty()
        || ev.runner_id.is_empty()
        || ev.image_digest.is_empty()
        || ev.suite_digest.is_empty()
    {
        return base(false, None, false, false, "incomplete_evidence_attestation");
    }

    match ev.outcome {
        ExecutionOutcome::AllRequiredPassed => {
            if ev.expected_tests == 0 || ev.tests_ran < ev.expected_tests || ev.exit_code != 0 {
                return base(
                    false,
                    None,
                    false,
                    false,
                    "zero_or_missing_tests_cannot_claim_pass",
                );
            }
            base(true, Some(1.0), true, true, "verified_all_required_passed")
        }
        ExecutionOutcome::AssertionFailed => {
            if ev.tests_ran == 0 {
                return base(
                    false,
                    None,
                    false,
                    false,
                    "assertion_failed_without_running_tests",
                );
            }
            base(true, Some(0.0), false, true, "verified_assertion_failed")
        }
        ExecutionOutcome::CredibleCompileFailed => {
            // §3.3: Credible compile failure before tests run is valid reward=0 for RL, never RFT.
            if ev.exit_code == 0 {
                return base(
                    false,
                    None,
                    false,
                    false,
                    "compile_failed_with_zero_exit_inconsistent",
                );
            }
            base(
                true,
                Some(0.0),
                false,
                true,
                "verified_credible_compile_failed",
            )
        }
        ExecutionOutcome::TestSuiteTampered => {
            base(false, None, false, false, "quarantined_test_suite_tampered")
        }
        ExecutionOutcome::EmptySuiteClaimedPass => base(
            false,
            None,
            false,
            false,
            "quarantined_empty_suite_claimed_pass",
        ),
        ExecutionOutcome::InfraOrRunnerFailure => base(
            false,
            None,
            false,
            false,
            "quarantined_infra_runner_failure",
        ),
        ExecutionOutcome::UnattributedExit137 => base(
            false,
            None,
            false,
            false,
            "quarantined_exit_137_unattributed_oom",
        ),
        ExecutionOutcome::AttributedModelTimeout => {
            if ev.allow_attributed_timeout_zero {
                base(
                    true,
                    Some(0.0),
                    false,
                    true,
                    "attributed_model_timeout_policy_zero",
                )
            } else {
                base(
                    false,
                    None,
                    false,
                    false,
                    "quarantined_model_timeout_unattributed",
                )
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RftFilterSummary {
    pub kept_positives: usize,
    pub duplicate_positives: usize,
    pub valid_negatives: usize,
    pub quarantined_invalid: usize,
    pub group_eligible_for_full_grpo: bool,
}

/// Implements `N10` RFT deduplication & per-root-task quota + GRPO group integrity verdict.
#[must_use]
pub fn summarize_rft_and_grpo_group(
    rewards: &[RewardRecord],
    max_positives_per_task: usize,
) -> (Vec<RewardRecord>, RftFilterSummary) {
    let mut kept = Vec::new();
    let mut seen_patches: BTreeSet<(String, String)> = BTreeSet::new();
    let mut per_task_kept: BTreeMap<String, usize> = BTreeMap::new();
    let mut duplicate_positives = 0_usize;
    let mut valid_negatives = 0_usize;
    let mut quarantined_invalid = 0_usize;
    let mut snapshot_set: BTreeSet<&str> = BTreeSet::new();

    for r in rewards {
        snapshot_set.insert(r.snapshot_id.as_str());
        if !r.evidence_valid || r.total.is_none() {
            quarantined_invalid += 1;
            continue;
        }
        if r.eligible_rft {
            let key = (r.root_task.clone(), r.patch_digest.clone());
            if !seen_patches.insert(key) {
                duplicate_positives += 1;
                continue;
            }
            let cnt = per_task_kept.entry(r.root_task.clone()).or_insert(0);
            if *cnt < max_positives_per_task {
                *cnt += 1;
                kept.push(r.clone());
            } else {
                duplicate_positives += 1;
            }
        } else {
            valid_negatives += 1;
        }
    }

    // R12: A GRPO group is eligible ONLY if >= 2 members, ZERO invalid/quarantined members,
    // and ALL members share the exact same frozen behavior snapshot_id.
    let group_eligible_for_full_grpo = rewards.len() >= 2
        && quarantined_invalid == 0
        && snapshot_set.len() == 1
        && rewards.iter().all(|r| r.eligible_rl && r.total.is_some());

    let summary = RftFilterSummary {
        kept_positives: kept.len(),
        duplicate_positives,
        valid_negatives,
        quarantined_invalid,
        group_eligible_for_full_grpo,
    };
    (kept, summary)
}
