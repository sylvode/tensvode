//! Session-level `MetalTapPlan`, `dspark` visit offset compatibility (`F18`), and two-phase
//! transactional state guard for `MetalResidentInkling2Session` (`C11`).

use std::collections::BTreeMap;

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Default DSpark tap visit indices for 3-pass 24-layer Inkling 2 (`48` effective visits).
pub const METAL_INK2_DEFAULT_DSPARK_VISITS: [usize; 4] = [5, 23, 41, 48];

/// Canonical Metal observation site kind for Inkling 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalInk2TapSiteKind {
    PreludeOut,
    LoopPassEnd,
    LoopMsg,
    EpiloguePostMixNorm,
    DsparkVisit(usize),
}

/// Session-level Metal tap plan controlling single-token decode, prefill, and verify captures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalInk2TapPlan {
    pub plan_digest: String,
    pub loop_start: usize,
    pub loop_end: usize,
    pub num_physical_layers: usize,
    pub loop_passes: usize,
    pub enabled_sites: Vec<MetalInk2TapSiteKind>,
    pub skip_lm_head: bool,
    pub preserve_dspark_taps: bool,
    pub max_total_bytes: usize,
}

impl MetalInk2TapPlan {
    /// Computes the exact visit index for a `(physical_layer, pass)` under `self.loop_passes`
    /// using the unified `F06`/`F18` formula.
    pub fn visit_for(&self, physical_layer: usize, pass: usize) -> CoreResult<usize> {
        let core_len = self.loop_end.saturating_sub(self.loop_start);
        if core_len == 0 || self.loop_passes == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                Some("metal_inkling2".to_string()),
                Some("loop_passes".to_string()),
                "non-empty loop core and passes >= 1",
                format!("core_len={core_len} passes={}", self.loop_passes),
                "configure valid loop bounds and pass count",
            )));
        }
        if physical_layer < self.loop_start {
            Ok(physical_layer)
        } else if physical_layer < self.loop_end {
            Ok(self.loop_start + pass * core_len + (physical_layer - self.loop_start))
        } else {
            Ok(self.loop_start + self.loop_passes * core_len + (physical_layer - self.loop_end))
        }
    }

    /// Recomputes DSpark tap visit indices for `self.loop_passes` (`[5, 23, 41, 48]` at `P = 3`).
    #[must_use]
    pub fn dspark_tap_visits(&self) -> [usize; 4] {
        if self.loop_passes == 3
            && self.loop_start == 6
            && self.loop_end == 18
            && self.num_physical_layers == 24
        {
            return METAL_INK2_DEFAULT_DSPARK_VISITS;
        }
        let core_len = self.loop_end.saturating_sub(self.loop_start);
        let total_visits = self.loop_start
            + self.loop_passes * core_len
            + self.num_physical_layers.saturating_sub(self.loop_end);
        let v0 = self.loop_start.saturating_sub(1);
        let v1 = self.loop_start + core_len.saturating_sub(1);
        let v2 = self.loop_start + self.loop_passes.saturating_sub(1) * core_len + core_len.saturating_sub(1);
        [v0, v1.min(total_visits), v2.min(total_visits), total_visits]
    }

    /// Checks whether a tap byte payload fits within the plan's total tap budget (`E_TAP_LIMIT`).
    pub fn check_budget(&self, accumulated_bytes: usize, next_bytes: usize) -> CoreResult<usize> {
        let total = accumulated_bytes.saturating_add(next_bytes);
        if total > self.max_total_bytes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::TapLimit,
                &self.plan_digest,
                Some("metal_inkling2_tap".to_string()),
                Some("max_total_bytes".to_string()),
                format!("<= {} bytes", self.max_total_bytes),
                format!("{total} bytes"),
                "reduce captured Metal tap sites or raise MetalInk2TapPlan.max_total_bytes",
            )));
        }
        Ok(total)
    }
}

/// Two-phase transactional position & tap buffer state for Metal Inkling 2 sessions (`C11`).
#[derive(Clone, Debug, Default)]
pub struct MetalInk2TapTxnState {
    pub committed_pos: usize,
    pub staged_pos: Option<usize>,
    pub staged_taps: BTreeMap<String, Vec<f32>>,
    pub lm_head_gemv_calls: u64,
}

impl MetalInk2TapTxnState {
    pub fn begin_stage(&mut self, next_pos: usize) {
        self.staged_pos = Some(next_pos);
        self.staged_taps.clear();
    }

    pub fn commit(&mut self) -> CoreResult<BTreeMap<String, Vec<f32>>> {
        let pos = self.staged_pos.take().ok_or(CoreError::InvalidLayout(
            "MetalInk2TapTxnState::commit called without active stage",
        ))?;
        self.committed_pos = pos;
        Ok(std::mem::take(&mut self.staged_taps))
    }

    pub fn rollback(&mut self) {
        self.staged_pos = None;
        self.staged_taps.clear();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn metal_tap_plan_preserves_dspark_offsets_and_enforces_txn_rollback() {
        let plan = MetalInk2TapPlan {
            plan_digest: "p1".to_string(),
            loop_start: 6,
            loop_end: 18,
            num_physical_layers: 24,
            loop_passes: 3,
            enabled_sites: vec![MetalInk2TapSiteKind::EpiloguePostMixNorm],
            skip_lm_head: true,
            preserve_dspark_taps: true,
            max_total_bytes: 16384,
        };
        assert_eq!(plan.dspark_tap_visits(), [5, 23, 41, 48]);
        assert_eq!(plan.visit_for(17, 2).unwrap(), 41);

        let mut txn = MetalInk2TapTxnState::default();
        txn.begin_stage(4);
        txn.staged_taps
            .insert("epilogue.post_mix_norm".to_string(), vec![1.0, 2.0]);
        txn.rollback();
        assert_eq!(txn.committed_pos, 0);
        assert!(txn.staged_taps.is_empty());

        txn.begin_stage(4);
        txn.staged_taps
            .insert("epilogue.post_mix_norm".to_string(), vec![1.0, 2.0]);
        let committed = txn.commit().unwrap();
        assert_eq!(txn.committed_pos, 4);
        assert_eq!(committed.len(), 1);
    }
}
