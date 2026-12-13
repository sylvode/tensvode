//! `tensvode-optimizer-schedule` — Warmup, Cosine, WSD (Warmup-Stable-Decay), and Linear learning
//! rate schedules advancing strictly on committed `update_step` (never on skipped/accum micro-steps).

use std::f64::consts::PI;
use tensvode_core_error::{CoreError, CoreResult};

/// Preserved Cosine + Linear-Warmup schedule struct used by `trainer-loop`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CosineWarmupSchedule {
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: u64,
    pub total_steps: u64,
}

impl CosineWarmupSchedule {
    #[must_use]
    pub fn lr_at_step(&self, step: u64) -> f64 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.peak_lr * ((step + 1) as f64) / (self.warmup_steps as f64);
        }
        if step >= self.total_steps || self.total_steps <= self.warmup_steps {
            return self.min_lr;
        }
        let progress =
            ((step - self.warmup_steps) as f64) / ((self.total_steps - self.warmup_steps) as f64);
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        self.min_lr + (self.peak_lr - self.min_lr) * cosine
    }
}

/// Full multi-regime LR policy supporting Cosine, Linear, and WSD (Warmup-Stable-Decay).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LrSchedulePolicy {
    CosineWarmup(CosineWarmupSchedule),
    LinearWarmupDecay {
        peak_lr: f64,
        min_lr: f64,
        warmup_steps: u64,
        total_steps: u64,
    },
    /// Warmup-Stable-Decay (WSD) schedule widely used in modern small-model continual pretraining & finetuning:
    /// `[0..warmup_steps)` linear warmup -> `[warmup_steps..stable_end_step)` constant `peak_lr` ->
    /// `[stable_end_step..total_steps)` linear/sqrt cooldown to `min_lr`.
    WarmupStableDecay {
        peak_lr: f64,
        min_lr: f64,
        warmup_steps: u64,
        stable_end_step: u64,
        total_steps: u64,
    },
}

impl LrSchedulePolicy {
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::CosineWarmup(c) => {
                if c.peak_lr < c.min_lr || c.min_lr < 0.0 || c.total_steps == 0 {
                    return Err(CoreError::Config("invalid CosineWarmup bounds"));
                }
            }
            Self::LinearWarmupDecay {
                peak_lr,
                min_lr,
                total_steps,
                ..
            } => {
                if peak_lr < min_lr || min_lr < 0.0 || total_steps == 0 {
                    return Err(CoreError::Config("invalid LinearWarmupDecay bounds"));
                }
            }
            Self::WarmupStableDecay {
                peak_lr,
                min_lr,
                warmup_steps,
                stable_end_step,
                total_steps,
            } => {
                if peak_lr < min_lr
                    || min_lr < 0.0
                    || warmup_steps > stable_end_step
                    || stable_end_step > total_steps
                    || total_steps == 0
                {
                    return Err(CoreError::Config("invalid WarmupStableDecay step ordering"));
                }
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn lr_at_update_step(&self, update_step: u64) -> f64 {
        match *self {
            Self::CosineWarmup(c) => c.lr_at_step(update_step),
            Self::LinearWarmupDecay {
                peak_lr,
                min_lr,
                warmup_steps,
                total_steps,
            } => {
                if warmup_steps > 0 && update_step < warmup_steps {
                    return peak_lr * ((update_step + 1) as f64) / (warmup_steps as f64);
                }
                if update_step >= total_steps || total_steps <= warmup_steps {
                    return min_lr;
                }
                let progress =
                    ((update_step - warmup_steps) as f64) / ((total_steps - warmup_steps) as f64);
                peak_lr - (peak_lr - min_lr) * progress
            }
            Self::WarmupStableDecay {
                peak_lr,
                min_lr,
                warmup_steps,
                stable_end_step,
                total_steps,
            } => {
                if warmup_steps > 0 && update_step < warmup_steps {
                    return peak_lr * ((update_step + 1) as f64) / (warmup_steps as f64);
                }
                if update_step < stable_end_step {
                    return peak_lr;
                }
                if update_step >= total_steps || total_steps <= stable_end_step {
                    return min_lr;
                }
                let decay_span = (total_steps - stable_end_step) as f64;
                let progress = ((update_step - stable_end_step) as f64) / decay_span;
                peak_lr - (peak_lr - min_lr) * progress
            }
        }
    }
}

/// Stateful scheduler wrapper: LR advances ONLY when `optimizer_committed == true`
/// (never advancing during gradient accumulation sub-steps or AMP overflow / zero-denominator skips).
#[derive(Clone, Debug)]
pub struct UpdateStepScheduler {
    policy: LrSchedulePolicy,
    update_step: u64,
    attempt_step: u64,
}

impl UpdateStepScheduler {
    pub fn new(policy: LrSchedulePolicy) -> CoreResult<Self> {
        policy.validate()?;
        Ok(Self {
            policy,
            update_step: 0,
            attempt_step: 0,
        })
    }

    #[must_use]
    pub fn current_lr(&self) -> f64 {
        self.policy.lr_at_update_step(self.update_step)
    }

    pub fn record_step_outcome(&mut self, optimizer_committed: bool) -> f64 {
        self.attempt_step += 1;
        if optimizer_committed {
            self.update_step += 1;
        }
        self.current_lr()
    }

    #[must_use]
    pub const fn update_step(&self) -> u64 {
        self.update_step
    }

    #[must_use]
    pub const fn attempt_step(&self) -> u64 {
        self.attempt_step
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn wsd_schedule_holds_plateau_and_update_scheduler_ignores_uncommitted_amp_overflow_steps() {
        let pol = LrSchedulePolicy::WarmupStableDecay {
            peak_lr: 1.0e-3,
            min_lr: 1.0e-4,
            warmup_steps: 2,
            stable_end_step: 5,
            total_steps: 10,
        };
        let mut sched = UpdateStepScheduler::new(pol).unwrap();
        let lr0 = sched.current_lr();
        assert!((lr0 - 5.0e-4).abs() < 1e-12);

        // Uncommitted AMP overflow attempt MUST NOT advance LR!
        let lr_after_skip = sched.record_step_outcome(false);
        assert_eq!(sched.attempt_step(), 1);
        assert_eq!(sched.update_step(), 0);
        assert!((lr_after_skip - lr0).abs() < 1e-12);

        // Two committed steps enter WSD plateau (`peak_lr = 1e-3`)
        let _ = sched.record_step_outcome(true);
        let lr_plateau = sched.record_step_outcome(true);
        assert_eq!(sched.update_step(), 2);
        assert!((lr_plateau - 1.0e-3).abs() < 1e-12);
    }
}
