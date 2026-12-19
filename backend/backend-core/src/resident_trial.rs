//! Instance-scoped pure-GQA Split-KV plan search & preallocated workspace planning (`U14`).
//!
//! Deduplicates `{1, 8, 16, 32, current_default}`, preallocates the checked workspace upper bound
//! `4 * n_q_heads * max_splits * (head_dim + 2)` once per instance, and enforces per-output-mode
//! and sequence-growth (`4095 / 4096 / 4097`) graph recapture without mutating global env state.

use tensvode_core_error::{CoreError, CoreResult};

/// Default candidate Split-KV grid evaluated alongside the active instance default (`U14`).
pub const STANDARD_SPLIT_KV_CANDIDATES: [usize; 4] = [1, 8, 16, 32];

/// Returns deduplicated candidate Split-KV factors `{1, 8, 16, 32, current_default}` (`U14`).
#[must_use]
pub fn dedup_split_kv_candidates(current_default: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(STANDARD_SPLIT_KV_CANDIDATES.len() + 1);
    for &c in &STANDARD_SPLIT_KV_CANDIDATES {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    if current_default > 0 && !out.contains(&current_default) {
        out.push(current_default);
    }
    out
}

/// Computes the exact overflow-checked FP32 Split-KV workspace byte size (`U14`):
/// `4 * n_q_heads * max_splits * (head_dim + 2)`.
pub fn checked_split_kv_workspace_bytes(
    n_q_heads: usize,
    max_splits: usize,
    head_dim: usize,
) -> CoreResult<usize> {
    if n_q_heads == 0 || max_splits == 0 || head_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "Split-KV workspace dimensions must be > 0",
        ));
    }
    let per_head_split = head_dim
        .checked_add(2)
        .ok_or(CoreError::InvalidLayout("head_dim + 2 overflow"))?;
    4_usize
        .checked_mul(n_q_heads)
        .and_then(|v| v.checked_mul(max_splits))
        .and_then(|v| v.checked_mul(per_head_split))
        .ok_or(CoreError::InvalidLayout(
            "Split-KV workspace byte calculation overflow",
        ))
}

/// Active instance-scoped pure-GQA Split-KV execution plan (`U14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GqaSplitKvInstancePlan {
    pub splits: usize,
    pub max_preallocated_splits: usize,
    pub preallocated_workspace_bytes: usize,
    pub output_mode: String,
    pub captured_seq_capacity: usize,
    pub graph_capture_generation: u64,
}

/// Manages instance-scoped Split-KV switching, workspace bounds, and graph recapture (`U14`).
#[derive(Clone, Debug)]
pub struct GqaSplitKvInstancePlanner {
    n_q_heads: usize,
    head_dim: usize,
    candidates: Vec<usize>,
    plan: GqaSplitKvInstancePlan,
    capture_failures: u64,
}

impl GqaSplitKvInstancePlanner {
    pub fn try_new(
        n_q_heads: usize,
        head_dim: usize,
        default_splits: usize,
        initial_output_mode: impl Into<String>,
        initial_seq_capacity: usize,
    ) -> CoreResult<Self> {
        if default_splits == 0 || initial_seq_capacity == 0 {
            return Err(CoreError::Config(
                "default_splits and initial_seq_capacity must be > 0",
            ));
        }
        let candidates = dedup_split_kv_candidates(default_splits);
        let max_preallocated_splits = candidates.iter().copied().max().unwrap_or(default_splits);
        let preallocated_workspace_bytes =
            checked_split_kv_workspace_bytes(n_q_heads, max_preallocated_splits, head_dim)?;
        Ok(Self {
            n_q_heads,
            head_dim,
            candidates,
            plan: GqaSplitKvInstancePlan {
                splits: default_splits,
                max_preallocated_splits,
                preallocated_workspace_bytes,
                output_mode: initial_output_mode.into(),
                captured_seq_capacity: initial_seq_capacity,
                graph_capture_generation: 1,
            },
            capture_failures: 0,
        })
    }

    #[must_use]
    pub fn candidates(&self) -> &[usize] {
        &self.candidates
    }

    #[must_use]
    pub fn active_plan(&self) -> &GqaSplitKvInstancePlan {
        &self.plan
    }

    #[must_use]
    pub fn capture_failures(&self) -> u64 {
        self.capture_failures
    }

    /// Switches `splits` within the preallocated workspace bound (zero reallocation).
    pub fn select_splits(&mut self, splits: usize) -> CoreResult<bool> {
        if splits == 0 || splits > self.plan.max_preallocated_splits {
            return Err(CoreError::Config(
                "requested splits exceeds preallocated Split-KV workspace bound",
            ));
        }
        let changed = self.plan.splits != splits;
        self.plan.splits = splits;
        if changed {
            self.plan.graph_capture_generation =
                self.plan.graph_capture_generation.saturating_add(1);
        }
        Ok(changed)
    }

    /// Evaluates whether a step at `seq_len` and `output_mode` requires graph recapture (`U14`),
    /// explicitly covering `4095 / 4096 / 4097` sequence boundaries and output-mode switches.
    pub fn prepare_step(
        &mut self,
        seq_len: usize,
        output_mode: &str,
        simulate_capture_failure: bool,
    ) -> CoreResult<bool> {
        let mode_changed = self.plan.output_mode != output_mode;
        let capacity_exceeded = seq_len > self.plan.captured_seq_capacity;
        if !mode_changed && !capacity_exceeded {
            return Ok(false);
        }
        if simulate_capture_failure {
            self.capture_failures = self.capture_failures.saturating_add(1);
            return Err(CoreError::ResourceExhausted(
                "CUDA graph recapture failed; preserving previous generation fail-closed",
            ));
        }
        let _ = checked_split_kv_workspace_bytes(
            self.n_q_heads,
            self.plan.max_preallocated_splits,
            self.head_dim,
        )?;
        if capacity_exceeded {
            self.plan.captured_seq_capacity = seq_len.next_power_of_two().max(seq_len);
        }
        self.plan.output_mode = output_mode.to_string();
        self.plan.graph_capture_generation = self.plan.graph_capture_generation.saturating_add(1);
        Ok(true)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u14_dedups_candidates_checks_workspace_handles_4095_4096_4097_and_capture_failure() {
        assert_eq!(dedup_split_kv_candidates(16), vec![1, 8, 16, 32]);
        assert_eq!(dedup_split_kv_candidates(12), vec![1, 8, 16, 32, 12]);
        assert_eq!(
            checked_split_kv_workspace_bytes(32, 32, 128).unwrap(),
            4 * 32 * 32 * 130
        );
        assert!(checked_split_kv_workspace_bytes(usize::MAX, 32, 128).is_err());

        let mut planner =
            GqaSplitKvInstancePlanner::try_new(32, 128, 16, "logits_f16", 4096).unwrap();
        let ws = planner.active_plan().preallocated_workspace_bytes;
        assert_eq!(ws, 4 * 32 * 32 * 130);

        // 4095 and 4096 stay inside existing captured capacity (zero recapture).
        assert!(!planner.prepare_step(4095, "logits_f16", false).unwrap());
        assert!(!planner.prepare_step(4096, "logits_f16", false).unwrap());
        let gen_before = planner.active_plan().graph_capture_generation;

        // 4097 with capture failure preserves old generation fail-closed.
        assert!(planner.prepare_step(4097, "logits_f16", true).is_err());
        assert_eq!(planner.active_plan().graph_capture_generation, gen_before);
        assert_eq!(planner.active_plan().captured_seq_capacity, 4096);
        assert_eq!(planner.capture_failures(), 1);

        // 4097 succeeds -> grows capacity to 8192 and bumps capture generation.
        assert!(planner.prepare_step(4097, "logits_f16", false).unwrap());
        assert_eq!(planner.active_plan().captured_seq_capacity, 8192);
        assert_eq!(
            planner.active_plan().graph_capture_generation,
            gen_before + 1
        );

        // Output-mode switch triggers recapture.
        assert!(planner.prepare_step(4097, "hidden_f32", false).unwrap());
        assert_eq!(planner.active_plan().output_mode, "hidden_f32");
        assert_eq!(
            planner.active_plan().graph_capture_generation,
            gen_before + 2
        );

        // Switching splits within preallocated max_splits keeps workspace constant.
        assert!(planner.select_splits(8).unwrap());
        assert_eq!(planner.active_plan().preallocated_workspace_bytes, ws);
        assert!(planner.select_splits(64).is_err());
    }
}
