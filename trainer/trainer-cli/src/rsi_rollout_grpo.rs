//! Post-Training v2.1 PT-07 (grouped rollout with leases, deterministic seeds & idempotent commit),
//! PT-08 (verifiable rewards & RFT pipeline), and PT-11 (synchronous GRPO trainer with frozen Old,
//! zero-variance skip, double-sided clipping, and exact Reverse KL).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_manifest::sha2::sha256;

use crate::rsi_contracts::{
    EvidenceRecord, RewardRecord, RftFilterSummary, evaluate_reward_eligibility,
    summarize_rft_and_grpo_group,
};
use crate::rsi_post_train::{
    clipped_surrogate_and_grad, compute_grpo_group_advantages, exact_kl_and_policy_logit_grad,
};
use crate::rsi_templates_scorer::DistributionSpec;

/// Spec §3.2 #6 deterministic per-sample seed derivation: `SHA-256(task|snapshot|group|sample_idx)`.
#[must_use]
pub fn derive_rollout_seed(
    task_id: &str,
    snapshot_id: &str,
    rollout_group_id: &str,
    sample_idx: u32,
) -> u64 {
    let key = format!("{task_id}|{snapshot_id}|{rollout_group_id}|{sample_idx}");
    let digest = sha256(key.as_bytes());
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Canonical `tv-rollout-v1` record (`Spec §3.1`, `PT-07`).
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutRecord {
    pub task_id: String,
    pub split_group_id: String,
    pub rollout_group_id: String,
    pub sample_idx: u32,
    pub snapshot_id: String,
    pub prompt_ids: Vec<u32>,
    pub continuation_ids: Vec<u32>,
    pub action_mask: Vec<bool>,
    pub behavior_logps: Vec<f64>,
    pub dist_spec: DistributionSpec,
    pub seed: u64,
    pub stop_reason: String,
}

impl RolloutRecord {
    /// Validates `tv-rollout-v1` invariants (`PT-07`):
    /// - `continuation_ids.len() == action_mask.len()`
    /// - `behavior_logps.len() == action_mask.count(true)` (tool observations masked `false`!)
    /// - All behavior log-probs are finite and `<= 0.0`
    /// - Matches expected `snapshot_id` and deterministic `seed`.
    pub fn validate(&self, expected_snapshot_id: &str) -> CoreResult<()> {
        if self.task_id.is_empty()
            || self.rollout_group_id.is_empty()
            || self.snapshot_id.is_empty()
            || self.prompt_ids.is_empty()
        {
            return Err(CoreError::Config(
                "tv-rollout-v1 missing required task/group/snapshot/prompt fields",
            ));
        }
        if self.snapshot_id != expected_snapshot_id {
            return Err(CoreError::ArtifactVerify(
                "stale rollout snapshot_id rejected",
            ));
        }
        if self.continuation_ids.len() != self.action_mask.len() {
            return Err(CoreError::InvalidLayout(
                "tv-rollout-v1 continuation_ids and action_mask length mismatch",
            ));
        }
        let action_count = self.action_mask.iter().filter(|&&m| m).count();
        if self.behavior_logps.len() != action_count {
            return Err(CoreError::InvalidLayout(
                "tv-rollout-v1 behavior_logps count must equal action_mask true count",
            ));
        }
        if self
            .behavior_logps
            .iter()
            .any(|&lp| !lp.is_finite() || lp > 1e-9)
        {
            return Err(CoreError::NumericalFault(
                "tv-rollout-v1 contains non-finite or positive behavior log-prob",
            ));
        }
        let expected_seed = derive_rollout_seed(
            &self.task_id,
            &self.snapshot_id,
            &self.rollout_group_id,
            self.sample_idx,
        );
        if self.seed != expected_seed {
            return Err(CoreError::ArtifactVerify(
                "tv-rollout-v1 seed does not match deterministic derivation",
            ));
        }
        Ok(())
    }
}

/// Idempotent rollout lease manager (`PT-07`): guarantees retries of the exact same
/// `(rollout_group_id, sample_idx)` never double-count and rejects conflicting payloads.
#[derive(Clone, Debug, Default)]
pub struct RolloutLeaseRegistry {
    committed: BTreeMap<(String, u32), RolloutRecord>,
}

impl RolloutLeaseRegistry {
    pub fn submit_idempotent(
        &mut self,
        record: RolloutRecord,
        expected_snapshot_id: &str,
    ) -> CoreResult<bool> {
        record.validate(expected_snapshot_id)?;
        let key = (record.rollout_group_id.clone(), record.sample_idx);
        if let Some(prev) = self.committed.get(&key) {
            if prev.continuation_ids == record.continuation_ids
                && prev.snapshot_id == record.snapshot_id
            {
                return Ok(false); // Idempotent retry — not double counted!
            }
            return Err(CoreError::ArtifactVerify(
                "conflicting duplicate submission for rollout_group_id/sample_idx",
            ));
        }
        self.committed.insert(key, record);
        Ok(true)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.committed.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.committed.is_empty()
    }

    /// Extracts a validated complete group of size `expected_group_size` (rejects partial/mixed groups).
    pub fn extract_complete_group(
        &self,
        rollout_group_id: &str,
        expected_group_size: usize,
    ) -> CoreResult<Vec<RolloutRecord>> {
        let mut members: Vec<RolloutRecord> = self
            .committed
            .iter()
            .filter(|((gid, _), _)| gid == rollout_group_id)
            .map(|(_, r)| r.clone())
            .collect();
        if members.len() != expected_group_size {
            return Err(CoreError::Config(
                "incomplete rollout group rejected (missing members)",
            ));
        }
        members.sort_by_key(|r| r.sample_idx);
        let first_task = &members[0].task_id;
        let first_prompt = &members[0].prompt_ids;
        let first_snap = &members[0].snapshot_id;
        let mut seen_idx = BTreeSet::new();
        for m in &members {
            if &m.task_id != first_task
                || &m.prompt_ids != first_prompt
                || &m.snapshot_id != first_snap
                || !seen_idx.insert(m.sample_idx)
            {
                return Err(CoreError::ArtifactVerify(
                    "cross-group contamination or snapshot mismatch inside rollout group",
                ));
            }
        }
        Ok(members)
    }
}

/// PT-08 RFT pipeline: evaluates PRX `tv-evidence-v1` records via the §3.3 truth table,
/// deduplicates positives per root task up to `max_positives_per_task`, and reports exact eligibility.
#[must_use]
pub fn evaluate_evidence_batch_for_rft_and_grpo(
    evidences: &[EvidenceRecord],
    max_positives_per_task: usize,
) -> (Vec<RewardRecord>, Vec<RewardRecord>, RftFilterSummary) {
    let rewards: Vec<RewardRecord> = evidences.iter().map(evaluate_reward_eligibility).collect();
    let (kept_rft, summary) = summarize_rft_and_grpo_group(&rewards, max_positives_per_task);
    (rewards, kept_rft, summary)
}

#[derive(Clone, Debug)]
pub struct SynchronousGrpoStepReport {
    pub updated: bool,
    pub skipped_reason: Option<&'static str>,
    pub policy_version: u64,
    pub zero_variance_rate: f64,
    pub clip_fraction: f64,
    pub mean_kl: f64,
    pub objective_loss: f64,
}

/// Synchronous GRPO policy update (`PT-11`, `N03`, `N04`, `N05`, `N06`, `R12`):
/// - Operates on a frozen `Old` distribution (`old_action_logps`), a frozen `Reference` distribution
///   (`ref_probs`), and the trainable `Actor` logits (`actor_logits` over `V` actions).
/// - Validates the entire group via `R12` (any invalid reward -> entire group rejected, 0 updates).
/// - Computes population advantages (`N04`); if `std <= 1e-8`, skips update (`N05`, 0 version advance).
/// - Applies double-sided PPO/GRPO clipping (`N06`) + exact full-vocab Reverse KL (`N03`) and
///   updates `actor_logits` by gradient descent on the negated surrogate + `beta_kl * KL(P || Q)`.
#[allow(clippy::too_many_arguments)]
pub fn run_synchronous_grpo_group_step(
    actor_logits: &mut [f64],
    policy_version: &mut u64,
    sampled_actions: &[usize],
    old_action_logps: &[f64],
    ref_probs: &[f64],
    rewards: &[RewardRecord],
    clip_delta: f64,
    beta_kl: f64,
    lr: f64,
) -> CoreResult<SynchronousGrpoStepReport> {
    let g_size = rewards.len();
    let v_dim = actor_logits.len();
    if g_size < 2 || sampled_actions.len() != g_size || old_action_logps.len() != g_size {
        return Err(CoreError::InvalidLayout(
            "GRPO group requires G >= 2 with matching actions, old_logps, and rewards",
        ));
    }
    if ref_probs.len() != v_dim || v_dim < 2 {
        return Err(CoreError::InvalidLayout(
            "actor_logits and ref_probs must match vocab size >= 2",
        ));
    }

    let (_, summary) = summarize_rft_and_grpo_group(rewards, g_size);
    if !summary.group_eligible_for_full_grpo {
        return Ok(SynchronousGrpoStepReport {
            updated: false,
            skipped_reason: Some("group_contains_invalid_or_mismatched_member"),
            policy_version: *policy_version,
            zero_variance_rate: 0.0,
            clip_fraction: 0.0,
            mean_kl: 0.0,
            objective_loss: 0.0,
        });
    }

    let raw_rewards: Vec<f64> = rewards.iter().filter_map(|r| r.total).collect();
    let Some(advantages) = compute_grpo_group_advantages(&raw_rewards, 1e-8)? else {
        // N05: Zero-variance group skips update without advancing policy_version or weights!
        return Ok(SynchronousGrpoStepReport {
            updated: false,
            skipped_reason: Some("zero_variance_group_skipped"),
            policy_version: *policy_version,
            zero_variance_rate: 1.0,
            clip_fraction: 0.0,
            mean_kl: 0.0,
            objective_loss: 0.0,
        });
    };

    // Compute current actor softmax P and log P.
    let max_l = actor_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut probs = vec![0.0_f64; v_dim];
    let mut sum_exp = 0.0_f64;
    for (dst, &z) in probs.iter_mut().zip(actor_logits.iter()) {
        let e = (z - max_l).exp();
        *dst = e;
        sum_exp += e;
    }
    let log_z = max_l + sum_exp.ln();
    for p in &mut probs {
        *p /= sum_exp;
    }

    let (kl_val, kl_grad) = if beta_kl > 0.0 {
        exact_kl_and_policy_logit_grad(&probs, ref_probs)?
    } else {
        (0.0, vec![0.0_f64; v_dim])
    };

    let mut grad_logits = vec![0.0_f64; v_dim];
    let mut sum_obj = 0.0_f64;
    let mut clipped_cnt = 0_usize;
    let inv_g = 1.0_f64 / (g_size as f64);

    for i in 0..g_size {
        let act = sampled_actions[i];
        if act >= v_dim {
            return Err(CoreError::InvalidLayout("sampled action >= vocab_size"));
        }
        let logp_cur = actor_logits[act] - log_z;
        let log_ratio = logp_cur - old_action_logps[i];
        if !log_ratio.is_finite() || log_ratio.abs() > 20.0 {
            return Ok(SynchronousGrpoStepReport {
                updated: false,
                skipped_reason: Some("log_ratio_out_of_safe_range"),
                policy_version: *policy_version,
                zero_variance_rate: 0.0,
                clip_fraction: 0.0,
                mean_kl: kl_val,
                objective_loss: f64::NAN,
            });
        }
        let rho = log_ratio.exp();
        let adv = advantages[i];
        let (u_val, du_drho) = clipped_surrogate_and_grad(rho, adv, clip_delta);
        if du_drho == 0.0 {
            clipped_cnt += 1;
        }
        sum_obj += u_val - beta_kl * kl_val;

        // Minimizing L = -(U - beta*KL) => dL/d(logp_cur) = -du_drho * rho.
        let d_loss_d_logp = -(du_drho * rho) * inv_g;
        for v in 0..v_dim {
            let d_logp_dz = if v == act { 1.0 - probs[v] } else { -probs[v] };
            grad_logits[v] += d_loss_d_logp * d_logp_dz;
        }
    }

    if beta_kl > 0.0 {
        for v in 0..v_dim {
            grad_logits[v] += beta_kl * kl_grad[v];
        }
    }
    if grad_logits.iter().any(|g| !g.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite GRPO gradient detected",
        ));
    }
    for (z, &g) in actor_logits.iter_mut().zip(grad_logits.iter()) {
        *z -= lr * g;
    }
    *policy_version += 1;

    Ok(SynchronousGrpoStepReport {
        updated: true,
        skipped_reason: None,
        policy_version: *policy_version,
        zero_variance_rate: 0.0,
        clip_fraction: (clipped_cnt as f64) * inv_g,
        mean_kl: kl_val,
        objective_loss: -(sum_obj * inv_g),
    })
}

#[derive(Clone, Debug)]
pub struct VerifiedGrpoPair {
    pub group_key: String,
    pub rollout_id: String,
    pub masked_idx: usize,
    pub advantage: f64,
    pub content_sha256: String,
}

#[derive(Clone, Debug)]
pub struct VerifiedGrpoBatch {
    pub pairs: Vec<VerifiedGrpoPair>,
    pub valid_groups: usize,
    pub quarantined_groups: usize,
    pub zero_variance_groups: usize,
    pub invalid_records: usize,
    pub skip_reason: Option<&'static str>,
}

/// P0-1 airtight GRPO reward-to-trajectory matcher shared by CPU and CUDA GRPO trainers:
/// - Explicitly joins `tv-evidence-v1.rollout_id` against trajectory `rollout_join_key()` (NEVER
///   circular `idx % masked.len()`!).
/// - Groups strictly by `(root_task, rollout_group_id, snapshot_id, repo_commit, image_digest,
///   suite_digest)` so mixed tasks/groups/snapshots/envs can NEVER contaminate one advantage group.
/// - Quarantines any group with duplicates, invalid/contradictory evidence, missing trajectory,
///   optional `patch_digest` mismatch, `< 2` members, or zero-supervised-token filtering.
/// - Sorts groups and members deterministically by `(group_key, rollout_id)` so shuffling either
///   the evidence file or dataset file produces bit-identical gradients and parameter updates.
pub fn build_verified_grpo_batch(
    evidences: &[EvidenceRecord],
    rewards: &[RewardRecord],
    trajectories: &[crate::rsi_data::PrxTrajectorySample],
    masked_by_join_key: &BTreeMap<String, usize>,
    duplicate_traj_keys: &BTreeSet<String>,
) -> CoreResult<VerifiedGrpoBatch> {
    if evidences.len() != rewards.len() {
        return Err(CoreError::InvalidLayout(
            "evidences and rewards length mismatch in GRPO batch builder",
        ));
    }
    let mut traj_by_key: BTreeMap<&str, &crate::rsi_data::PrxTrajectorySample> = BTreeMap::new();
    for tr in trajectories {
        traj_by_key.insert(tr.rollout_join_key(), tr);
    }

    type GroupTuple = (String, String, String, String, String, String);
    let mut grouped: BTreeMap<GroupTuple, Vec<usize>> = BTreeMap::new();
    for (idx, ev) in evidences.iter().enumerate() {
        let key = (
            ev.root_task.clone(),
            ev.rollout_group_id.clone(),
            ev.snapshot_id.clone(),
            ev.repo_commit.clone(),
            ev.image_digest.clone(),
            ev.suite_digest.clone(),
        );
        grouped.entry(key).or_default().push(idx);
    }

    let mut pairs = Vec::new();
    let mut valid_groups = 0_usize;
    let mut quarantined_groups = 0_usize;
    let mut zero_variance_groups = 0_usize;
    let mut invalid_records = rewards.iter().filter(|r| !r.evidence_valid).count();
    let mut last_quarantine_reason: Option<&'static str> = None;

    for (gkey, member_indices) in grouped {
        if member_indices.len() < 2 {
            quarantined_groups += 1;
            invalid_records += member_indices
                .iter()
                .filter(|&&i| rewards[i].evidence_valid)
                .count();
            last_quarantine_reason = Some("incomplete_or_mixed_group_lt2");
            continue;
        }
        let mut seen_rollouts = BTreeSet::new();
        let mut seen_ev_ids = BTreeSet::new();
        let mut group_bad_reason: Option<&'static str> = None;

        // Pass 1: validate evidence integrity & uniqueness across the entire group first.
        for &idx in &member_indices {
            let ev = &evidences[idx];
            let rw = &rewards[idx];
            if !seen_ev_ids.insert(ev.evidence_id.as_str()) {
                group_bad_reason = Some("duplicate_evidence_id_in_group");
                break;
            }
            if !seen_rollouts.insert(ev.rollout_id.as_str()) {
                group_bad_reason = Some("duplicate_rollout_id_in_group");
                break;
            }
            if !rw.evidence_valid || !rw.eligible_rl || rw.total.is_none() {
                group_bad_reason = Some("invalid_or_ineligible_evidence_in_group");
                break;
            }
        }

        // Pass 2: join every validated rollout_id 1-to-1 against supervised trajectories.
        let mut matched_members: Vec<(String, usize, f64, String)> =
            Vec::with_capacity(member_indices.len());
        if group_bad_reason.is_none() {
            for &idx in &member_indices {
                let ev = &evidences[idx];
                let rw = &rewards[idx];
                if duplicate_traj_keys.contains(&ev.rollout_id) {
                    group_bad_reason = Some("duplicate_trajectory_rollout_id");
                    break;
                }
                let Some(&masked_idx) = masked_by_join_key.get(&ev.rollout_id) else {
                    group_bad_reason = Some("missing_or_zero_supervised_trajectory_for_rollout_id");
                    break;
                };
                let Some(tr) = traj_by_key.get(ev.rollout_id.as_str()) else {
                    group_bad_reason = Some("missing_trajectory_metadata_for_rollout_id");
                    break;
                };
                if let Some(t_patch) = tr.patch_digest.as_deref() {
                    if t_patch != ev.patch_digest {
                        group_bad_reason =
                            Some("patch_digest_mismatch_between_evidence_and_trajectory");
                        break;
                    }
                }
                if let Some(t_root) = tr.root_task.as_deref() {
                    if t_root != ev.root_task {
                        group_bad_reason =
                            Some("root_task_mismatch_between_evidence_and_trajectory");
                        break;
                    }
                }
                if let Some(t_snap) = tr.snapshot_id.as_deref() {
                    if t_snap != ev.snapshot_id {
                        group_bad_reason =
                            Some("snapshot_id_mismatch_between_evidence_and_trajectory");
                        break;
                    }
                }
                matched_members.push((
                    ev.rollout_id.clone(),
                    masked_idx,
                    rw.total.unwrap_or(0.0),
                    tr.content_sha256.clone(),
                ));
            }
        }

        if let Some(reason) = group_bad_reason {
            quarantined_groups += 1;
            last_quarantine_reason = Some(reason);
            continue;
        }

        // Canonical deterministic ordering by rollout_id -> 100% immune to JSONL shuffling!
        matched_members.sort_by(|a, b| a.0.cmp(&b.0));
        let group_rewards: Vec<f64> = matched_members.iter().map(|m| m.2).collect();
        let Some(advs) = compute_grpo_group_advantages(&group_rewards, 1e-8)? else {
            zero_variance_groups += 1;
            continue;
        };
        let gkey_str = format!("{}:{}", gkey.0, gkey.1);
        for ((rollout_id, masked_idx, _, content_sha256), adv) in
            matched_members.into_iter().zip(advs)
        {
            pairs.push(VerifiedGrpoPair {
                group_key: gkey_str.clone(),
                rollout_id,
                masked_idx,
                advantage: adv,
                content_sha256,
            });
        }
        valid_groups += 1;
    }

    let skip_reason = if !pairs.is_empty() {
        None
    } else if quarantined_groups > 0 {
        last_quarantine_reason.or(Some("all_groups_quarantined"))
    } else if zero_variance_groups > 0 {
        Some("zero_variance_group")
    } else {
        Some("no_eligible_grpo_groups")
    };

    Ok(VerifiedGrpoBatch {
        pairs,
        valid_groups,
        quarantined_groups,
        zero_variance_groups,
        invalid_records,
        skip_reason,
    })
}

/// TV-03: Shared trajectory + evidence validator for model-backed PPO, enforcing the exact same
/// R12 validity rules, 1-to-1 `rollout_id` uniqueness, and `patch_digest`/`root_task`/`snapshot_id`
/// /`repo_commit` cross-checks as [`build_verified_grpo_batch`]. Any violation fails closed before
/// touching weights, optimizer moments, or step counters.
pub fn validate_ppo_evidence_records(
    evidences: &[EvidenceRecord],
    trajectories: &[crate::rsi_data::PrxTrajectorySample],
) -> CoreResult<BTreeMap<String, f64>> {
    if evidences.is_empty() {
        return Err(CoreError::ArtifactVerify(
            "PPO --evidence contains zero records",
        ));
    }
    let (rewards, _, _) =
        evaluate_evidence_batch_for_rft_and_grpo(evidences, evidences.len().max(1));
    let mut traj_by_key: BTreeMap<&str, &crate::rsi_data::PrxTrajectorySample> = BTreeMap::new();
    for tr in trajectories {
        let key = tr.rollout_join_key();
        if traj_by_key.insert(key, tr).is_some() {
            return Err(CoreError::ArtifactVerify(
                "duplicate rollout_id/sample_id in PPO trajectories",
            ));
        }
    }

    let mut seen_ev_ids = BTreeSet::new();
    let mut by_rollout_id = BTreeMap::new();
    for (ev, rw) in evidences.iter().zip(rewards.iter()) {
        if !seen_ev_ids.insert(ev.evidence_id.as_str()) {
            return Err(CoreError::ArtifactVerify(
                "duplicate evidence_id in PPO --evidence file",
            ));
        }
        if !rw.evidence_valid || !rw.eligible_rl {
            return Err(CoreError::ArtifactVerify(
                "PPO --evidence contains invalid, timed-out, tampered, or RL-ineligible record (R12 rejected)",
            ));
        }
        let Some(tot) = rw.total else {
            return Err(CoreError::ArtifactVerify(
                "PPO --evidence record missing numeric total reward",
            ));
        };
        if !tot.is_finite() {
            return Err(CoreError::ArtifactVerify(
                "non-finite PPO evidence reward rejected",
            ));
        }
        if by_rollout_id.insert(ev.rollout_id.clone(), tot).is_some() {
            return Err(CoreError::ArtifactVerify(
                "duplicate rollout_id in PPO --evidence file",
            ));
        }
        if let Some(tr) = traj_by_key.get(ev.rollout_id.as_str()) {
            if let Some(t_patch) = tr.patch_digest.as_deref() {
                if t_patch != ev.patch_digest {
                    return Err(CoreError::ArtifactVerify(
                        "patch_digest mismatch between PPO trajectory and tv-evidence-v1 (R12 rejected)",
                    ));
                }
            }
            if let Some(t_root) = tr.root_task.as_deref() {
                if t_root != ev.root_task {
                    return Err(CoreError::ArtifactVerify(
                        "root_task mismatch between PPO trajectory and tv-evidence-v1",
                    ));
                }
            }
            if let Some(t_snap) = tr.snapshot_id.as_deref() {
                if t_snap != ev.snapshot_id {
                    return Err(CoreError::ArtifactVerify(
                        "snapshot_id mismatch between PPO trajectory and tv-evidence-v1",
                    ));
                }
            }
            if let Some(t_commit) = tr.repo_commit.as_deref() {
                if t_commit != ev.repo_commit {
                    return Err(CoreError::ArtifactVerify(
                        "repo_commit mismatch between PPO trajectory and tv-evidence-v1",
                    ));
                }
            }
        }
    }
    for key in traj_by_key.keys() {
        if !by_rollout_id.contains_key(*key) {
            return Err(CoreError::ArtifactVerify(
                "PPO trajectory rollout_id missing from verified --evidence records",
            ));
        }
    }
    Ok(by_rollout_id)
}
