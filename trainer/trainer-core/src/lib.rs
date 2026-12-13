//! `tensvode-trainer-core` — Stateful trainer context, `attempt_step` vs `update_step` gradient
//! accumulation state machine, and bounded checkpoint retention ring.

use std::collections::VecDeque;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_trainer_config::TrainerConfig;
use tensvode_trainer_metrics::{TrainerStepRecord, TrainingTelemetryTracker};
use tensvode_trainer_rng::TrainerRngSuite;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainerRunPhase {
    Warmup,
    ActiveTraining,
    ValidationEval,
    Checkpointing,
    Completed,
}

/// Strictly separates micro-batch `attempt_step` from committed optimizer `update_step`
/// across gradient accumulation windows (`grad_accum_steps >= 1`)!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GradAccumStateMachine {
    pub grad_accum_steps: usize,
    pub micro_in_window: usize,
    pub attempt_step: u64,
    pub update_step: u64,
}

impl GradAccumStateMachine {
    pub fn new(grad_accum_steps: usize) -> CoreResult<Self> {
        if grad_accum_steps == 0 {
            return Err(CoreError::Config("grad_accum_steps must be >= 1"));
        }
        Ok(Self {
            grad_accum_steps,
            micro_in_window: 0,
            attempt_step: 0,
            update_step: 0,
        })
    }

    /// Advances one forward+backward micro-step; returns `true` iff the accumulation window is full
    /// and ready for `AllReduce` + gradient clipping + optimizer commit!
    pub fn on_micro_backward(&mut self) -> bool {
        self.attempt_step += 1;
        self.micro_in_window += 1;
        self.micro_in_window >= self.grad_accum_steps
    }

    /// Completes the accumulation window: increments `update_step` ONLY when `committed == true`!
    pub fn finish_accum_window(&mut self, committed: bool) -> u64 {
        self.micro_in_window = 0;
        if committed {
            self.update_step += 1;
        }
        self.update_step
    }
}

#[derive(Clone, Debug)]
pub struct TrainerContext {
    pub config: TrainerConfig,
    pub global_step: u64,
    pub rng: TrainerRngSuite,
    pub history: Vec<TrainerStepRecord>,
    pub telemetry: TrainingTelemetryTracker,
    retained_checkpoints: VecDeque<u64>,
    max_retained_checkpoints: usize,
}

impl TrainerContext {
    #[must_use]
    pub fn new(config: TrainerConfig, rank: usize) -> Self {
        let seed = config.master_seed;
        Self {
            config,
            global_step: 0,
            rng: TrainerRngSuite::new(seed, rank),
            history: Vec::new(),
            telemetry: TrainingTelemetryTracker::default(),
            retained_checkpoints: VecDeque::new(),
            max_retained_checkpoints: 3,
        }
    }

    pub fn push_step_record(&mut self, rec: TrainerStepRecord) {
        self.global_step = rec.step;
        self.telemetry.record(&rec);
        self.history.push(rec);
    }

    /// Registers a saved checkpoint step and returns an evicted older step if `max_retained_checkpoints` is exceeded.
    pub fn register_saved_checkpoint(&mut self, step: u64) -> Option<u64> {
        self.retained_checkpoints.push_back(step);
        if self.retained_checkpoints.len() > self.max_retained_checkpoints.max(1) {
            self.retained_checkpoints.pop_front()
        } else {
            None
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn grad_accum_separates_attempt_from_update_step_and_rotates_checkpoint_ring() {
        let mut accum = GradAccumStateMachine::new(4).unwrap();
        assert!(!accum.on_micro_backward());
        assert!(!accum.on_micro_backward());
        assert!(!accum.on_micro_backward());
        assert!(accum.on_micro_backward());
        assert_eq!(accum.attempt_step, 4);
        // Overflow skip resets window without incrementing update_step!
        assert_eq!(accum.finish_accum_window(false), 0);

        for _ in 0..4 {
            let _ = accum.on_micro_backward();
        }
        assert_eq!(accum.finish_accum_window(true), 1);

        let mut ctx = TrainerContext::new(TrainerConfig::default(), 0);
        assert_eq!(ctx.register_saved_checkpoint(10), None);
        assert_eq!(ctx.register_saved_checkpoint(20), None);
        assert_eq!(ctx.register_saved_checkpoint(30), None);
        assert_eq!(ctx.register_saved_checkpoint(40), Some(10));
    }
}
