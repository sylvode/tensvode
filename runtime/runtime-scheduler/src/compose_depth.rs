//! Session-locked variable depth scheduling, `(plan_digest, loop_passes)` batch bucketing,
//! cold-replay depth transitions, and `ControlVector` / `LegalActionLattice` enforcement (`C13`).

use std::collections::BTreeMap;

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::SeqId;
use tensvode_model_ir::{ControlVector, LegalActionLattice};

/// Batch bucketing key ensuring sequences with different compiled plans or loop depths are
/// NEVER co-scheduled inside the same GPU decode/prefill batch (`C13`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlanDepthBucketKey {
    pub plan_digest: String,
    pub loop_passes: usize,
}

/// Per-session immutable depth lock; changing depth requires explicit `cold_replay_to_depth`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionDepthLock {
    pub seq_id: SeqId,
    pub plan_digest: String,
    pub locked_passes: usize,
    pub allowed_passes: Vec<usize>,
    pub is_varying: bool,
    pub kv_cleared_epoch: u64,
}

impl SessionDepthLock {
    /// Creates a depth-locked session after validating `initial_passes` against `allowed_passes`.
    pub fn lock(
        seq_id: SeqId,
        plan_digest: impl Into<String>,
        initial_passes: usize,
        allowed_passes: Vec<usize>,
        is_varying: bool,
    ) -> CoreResult<Self> {
        let digest = plan_digest.into();
        if initial_passes == 0
            || (!allowed_passes.is_empty() && !allowed_passes.contains(&initial_passes))
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &digest,
                Some(format!("session.{seq_id:?}")),
                Some("locked_passes".to_string()),
                format!("one of {allowed_passes:?}"),
                initial_passes.to_string(),
                "select an initial depth within the model's permitted depth set",
            )));
        }
        Ok(Self {
            seq_id,
            plan_digest: digest,
            locked_passes: initial_passes,
            allowed_passes,
            is_varying,
            kv_cleared_epoch: 0,
        })
    }

    /// Rejects mid-session depth mutation without explicit cold replay.
    pub fn assert_step_depth(&self, requested_passes: usize) -> CoreResult<()> {
        if requested_passes != self.locked_passes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                Some(format!("session.{:?}", self.seq_id)),
                Some("step_passes".to_string()),
                format!("session-locked depth {}", self.locked_passes),
                requested_passes.to_string(),
                "call cold_replay_to_depth() to clear KV/conv state before switching loop depth",
            )));
        }
        Ok(())
    }

    /// Switches a varying-depth session to `new_passes` via mandatory cold replay (increments
    /// `kv_cleared_epoch` so caller resets KV & short-conv state before re-prefilling).
    pub fn cold_replay_to_depth(&mut self, new_passes: usize) -> CoreResult<u64> {
        if !self.is_varying && new_passes != self.locked_passes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                Some(format!("session.{:?}", self.seq_id)),
                Some("cold_replay_depth".to_string()),
                format!("fixed depth {}", self.locked_passes),
                new_passes.to_string(),
                "fixed-depth models reject changing depth even under cold replay",
            )));
        }
        if new_passes == 0
            || (!self.allowed_passes.is_empty() && !self.allowed_passes.contains(&new_passes))
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                Some(format!("session.{:?}", self.seq_id)),
                Some("cold_replay_depth".to_string()),
                format!("one of {:?}", self.allowed_passes),
                new_passes.to_string(),
                "select a legal target depth for cold replay",
            )));
        }
        self.locked_passes = new_passes;
        self.kv_cleared_epoch = self.kv_cleared_epoch.saturating_add(1);
        Ok(self.kv_cleared_epoch)
    }

    #[must_use]
    pub fn bucket_key(&self) -> PlanDepthBucketKey {
        PlanDepthBucketKey {
            plan_digest: self.plan_digest.clone(),
            loop_passes: self.locked_passes,
        }
    }
}

/// Buckets active sessions strictly by `(plan_digest, loop_passes)` and validates every
/// `ControlVector` against the session's `LegalActionLattice` (`C13`).
#[derive(Clone, Debug, Default)]
pub struct ComposeDepthBucketScheduler {
    sessions: BTreeMap<u64, SessionDepthLock>,
}

impl ComposeDepthBucketScheduler {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_session(&mut self, lock: SessionDepthLock) {
        self.sessions.insert(lock.seq_id.0, lock);
    }

    pub fn remove_session(&mut self, seq_id: SeqId) -> Option<SessionDepthLock> {
        self.sessions.remove(&seq_id.0)
    }

    pub fn session_mut(&mut self, seq_id: SeqId) -> Option<&mut SessionDepthLock> {
        self.sessions.get_mut(&seq_id.0)
    }

    /// Partitions all active sessions into homogeneous `(plan_digest, loop_passes)` batches.
    #[must_use]
    pub fn form_plan_depth_buckets(&self) -> BTreeMap<PlanDepthBucketKey, Vec<SeqId>> {
        let mut buckets: BTreeMap<PlanDepthBucketKey, Vec<SeqId>> = BTreeMap::new();
        for lock in self.sessions.values() {
            buckets
                .entry(lock.bucket_key())
                .or_default()
                .push(lock.seq_id);
        }
        buckets
    }

    /// Validates a per-step [`ControlVector`] against both `lattice` and the session's depth lock.
    pub fn validate_step_control(
        &self,
        seq_id: SeqId,
        control: &ControlVector,
        lattice: &LegalActionLattice,
    ) -> CoreResult<()> {
        let lock = self.sessions.get(&seq_id.0).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                Some(format!("session.{seq_id:?}")),
                None,
                "registered session",
                "unknown seq_id",
                "register session via SessionDepthLock before issuing ControlVector",
            ))
        })?;
        lattice.validate(control, &lock.plan_digest)?;
        if let Some(p) = control.target_loop_passes {
            lock.assert_step_depth(p)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_model_ir::ActionKind;

    #[test]
    fn session_depth_lock_enforces_cold_replay_and_buckets_by_plan_and_depth() {
        let mut sched = ComposeDepthBucketScheduler::new();
        let s1 = SessionDepthLock::lock(SeqId(1), "planA", 2, vec![1, 2, 3, 4, 5], true).unwrap();
        let s2 = SessionDepthLock::lock(SeqId(2), "planA", 4, vec![1, 2, 3, 4, 5], true).unwrap();
        let s3 = SessionDepthLock::lock(SeqId(3), "planA", 2, vec![1, 2, 3, 4, 5], true).unwrap();
        sched.register_session(s1);
        sched.register_session(s2);
        sched.register_session(s3);

        let buckets = sched.form_plan_depth_buckets();
        assert_eq!(buckets.len(), 2);
        assert_eq!(
            buckets[&PlanDepthBucketKey {
                plan_digest: "planA".to_string(),
                loop_passes: 2
            }]
            .len(),
            2
        );

        let lattice = LegalActionLattice {
            allowed_actions: vec![ActionKind::EmitToken, ActionKind::HaltLoop],
            allowed_depths: vec![1, 2, 3, 4, 5],
        };
        let bad_ctrl = ControlVector {
            step_index: 1,
            action: ActionKind::EmitToken,
            target_loop_passes: Some(5),
            writeback_gate_scale: 0.0,
            confidence: 0.9,
        };
        assert_eq!(
            sched
                .validate_step_control(SeqId(1), &bad_ctrl, &lattice)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        let epoch = sched
            .session_mut(SeqId(1))
            .unwrap()
            .cold_replay_to_depth(5)
            .unwrap();
        assert_eq!(epoch, 1);
        assert!(sched
            .validate_step_control(SeqId(1), &bad_ctrl, &lattice)
            .is_ok());
    }
}
