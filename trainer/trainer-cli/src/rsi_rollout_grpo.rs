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
