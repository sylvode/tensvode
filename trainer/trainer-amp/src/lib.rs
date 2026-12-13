//! `tensvode-trainer-amp` — Dynamic FP16/BF16 `LossScaler` implementing **Post-Reduction
//! Finiteness Voting** backoff AND **Zero-Denominator Bypass** (`D_global == 0` preserves
//! `scale` and `growth_tracker` completely untouched).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmpStepAction {
    /// Normal finite step with `D_global > 0`: unscale grads and run optimizer step.
    CommitOptimizerStep,
    /// `D_global == 0`: skip optimizer step WITHOUT decaying `loss_scaler`!
    ZeroDenominatorBypass,
    /// Post-reduction `Inf/NaN` detected on >= 1 rank: skip optimizer step and halve `loss_scaler`!
    SkipDueToOverflow,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DynamicLossScaler {
    pub scale: f64,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: u64,
    pub consecutive_finite_steps: u64,
}

impl Default for DynamicLossScaler {
    fn default() -> Self {
        Self {
            scale: 65_536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            consecutive_finite_steps: 0,
        }
    }
}

impl DynamicLossScaler {
    /// Updates scaler state according to `(global_valid_denominator, post_reduction_all_finite)`.
    pub fn observe_step(
        &mut self,
        global_valid_denominator: usize,
        post_reduction_all_finite: bool,
    ) -> AmpStepAction {
        if global_valid_denominator == 0 {
            // Invariant: Zero-Denominator Bypass MUST NOT decay `self.scale` or mutate tracker!
            return AmpStepAction::ZeroDenominatorBypass;
        }
        if !post_reduction_all_finite {
            self.scale = (self.scale * self.backoff_factor).max(1.0);
            self.consecutive_finite_steps = 0;
            return AmpStepAction::SkipDueToOverflow;
        }
        self.consecutive_finite_steps += 1;
        if self.consecutive_finite_steps >= self.growth_interval {
            self.scale *= self.growth_factor;
            self.consecutive_finite_steps = 0;
        }
        AmpStepAction::CommitOptimizerStep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_denominator_bypass_preserves_loss_scaler_while_overflow_halves_it() {
        let mut scaler = DynamicLossScaler {
            consecutive_finite_steps: 17,
            ..DynamicLossScaler::default()
        };
        let orig_scale = scaler.scale;

        assert_eq!(
            scaler.observe_step(0, true),
            AmpStepAction::ZeroDenominatorBypass
        );
        assert_eq!(scaler.scale, orig_scale);
        assert_eq!(scaler.consecutive_finite_steps, 17);

        assert_eq!(
            scaler.observe_step(32, false),
            AmpStepAction::SkipDueToOverflow
        );
        assert_eq!(scaler.scale, orig_scale * 0.5);
        assert_eq!(scaler.consecutive_finite_steps, 0);
    }
}
