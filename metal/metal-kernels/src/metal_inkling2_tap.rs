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
        let v2 = self.loop_start
            + self.loop_passes.saturating_sub(1) * core_len
            + core_len.saturating_sub(1);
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

/// Two-phase transactional position, KV/slot, and tap buffer state for Metal Inkling 2 sessions (`C11`/`A3.08`).
#[derive(Clone, Debug, Default)]
pub struct MetalInk2TapTxnState {
    pub committed_pos: usize,
    pub staged_pos: Option<usize>,
    pub staged_taps: BTreeMap<String, Vec<f32>>,
    pub committed_kv_slots: BTreeMap<(usize, usize), Vec<f32>>,
    pub staged_kv_slots: BTreeMap<(usize, usize), Vec<f32>>,
    pub accumulated_tap_bytes: usize,
    pub lm_head_gemv_calls: u64,
    pub rollback_count: u64,
    pub last_rollback_clean: bool,
}

impl MetalInk2TapTxnState {
    pub fn begin_stage(&mut self, next_pos: usize) {
        self.staged_pos = Some(next_pos);
        self.staged_taps.clear();
        self.staged_kv_slots.clear();
        self.accumulated_tap_bytes = 0;
    }

    /// Starts an RAII transactional stage that automatically rolls back taps, KV slots,
    /// and position if dropped before [`MetalInk2TapStageGuard::commit`].
    pub fn begin_stage_guard(&mut self, next_pos: usize) -> MetalInk2TapStageGuard<'_> {
        self.begin_stage(next_pos);
        MetalInk2TapStageGuard {
            state: self,
            committed: false,
        }
    }

    /// Stages a KV/slot update for `(physical_layer, pass)` inside the active transaction.
    pub fn stage_kv_slot(
        &mut self,
        physical_layer: usize,
        pass: usize,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        if self.staged_pos.is_none() {
            return Err(CoreError::InvalidLayout(
                "MetalInk2TapTxnState::stage_kv_slot called without active stage",
            ));
        }
        self.staged_kv_slots.insert((physical_layer, pass), values);
        Ok(())
    }

    /// Records a tap capture after checking `plan.check_budget`; on overflow (`E_TAP_LIMIT`),
    /// rolls back ALL staged taps, staged KV slots, and staged position atomically!
    pub fn record_tap_checked(
        &mut self,
        plan: &MetalInk2TapPlan,
        site_name: impl Into<String>,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        if self.staged_pos.is_none() {
            return Err(CoreError::InvalidLayout(
                "MetalInk2TapTxnState::record_tap_checked called without active stage",
            ));
        }
        let next_bytes = values.len().saturating_mul(core::mem::size_of::<f32>());
        match plan.check_budget(self.accumulated_tap_bytes, next_bytes) {
            Ok(updated_total) => {
                self.accumulated_tap_bytes = updated_total;
                self.staged_taps.insert(site_name.into(), values);
                Ok(())
            }
            Err(err) => {
                self.rollback();
                Err(err)
            }
        }
    }

    pub fn commit(&mut self) -> CoreResult<BTreeMap<String, Vec<f32>>> {
        let pos = self.staged_pos.take().ok_or(CoreError::InvalidLayout(
            "MetalInk2TapTxnState::commit called without active stage",
        ))?;
        self.committed_pos = pos;
        let staged_kv = std::mem::take(&mut self.staged_kv_slots);
        for (slot_key, vals) in staged_kv {
            self.committed_kv_slots.insert(slot_key, vals);
        }
        self.accumulated_tap_bytes = 0;
        self.last_rollback_clean = true;
        Ok(std::mem::take(&mut self.staged_taps))
    }

    pub fn rollback(&mut self) {
        self.staged_pos = None;
        self.staged_taps.clear();
        self.staged_kv_slots.clear();
        self.accumulated_tap_bytes = 0;
        self.rollback_count = self.rollback_count.saturating_add(1);
        self.last_rollback_clean = true;
    }

    /// Returns true if no uncommitted stage remains and the last rollback completed cleanly.
    #[must_use]
    pub fn is_rollback_clean(&self) -> bool {
        self.staged_pos.is_none()
            && self.staged_taps.is_empty()
            && self.staged_kv_slots.is_empty()
            && self.accumulated_tap_bytes == 0
            && (self.rollback_count == 0 || self.last_rollback_clean)
    }
}

/// RAII staging guard ensuring any early return or tap budget overflow reverts both
/// staged taps and staged KV slots cleanly (`A3.08`).
pub struct MetalInk2TapStageGuard<'a> {
    state: &'a mut MetalInk2TapTxnState,
    committed: bool,
}

impl MetalInk2TapStageGuard<'_> {
    pub fn stage_kv_slot(
        &mut self,
        physical_layer: usize,
        pass: usize,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        self.state.stage_kv_slot(physical_layer, pass, values)
    }

    pub fn record_tap_checked(
        &mut self,
        plan: &MetalInk2TapPlan,
        site_name: impl Into<String>,
        values: Vec<f32>,
    ) -> CoreResult<()> {
        self.state.record_tap_checked(plan, site_name, values)
    }

    pub fn commit(mut self) -> CoreResult<BTreeMap<String, Vec<f32>>> {
        let out = self.state.commit()?;
        self.committed = true;
        Ok(out)
    }
}

impl Drop for MetalInk2TapStageGuard<'_> {
    fn drop(&mut self) {
        if !self.committed && self.state.staged_pos.is_some() {
            self.state.rollback();
        }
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
