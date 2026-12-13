//! `tensvode-trainer-earlystop` — Patience-based validation loss & security False-Positive-Rate (`FPR`)
//! constrained best-checkpoint selector.

#[derive(Clone, Debug)]
pub struct EarlyStopMonitor {
    pub patience: usize,
    pub min_delta: f64,
    best_metric: f64,
    stale_epochs: usize,
}

impl EarlyStopMonitor {
    #[must_use]
    pub const fn new(patience: usize, min_delta: f64) -> Self {
        Self {
            patience,
            min_delta,
            best_metric: f64::INFINITY,
            stale_epochs: 0,
        }
    }

    pub fn observe_val_loss(&mut self, val_loss: f64) -> bool {
        if val_loss + self.min_delta < self.best_metric {
            self.best_metric = val_loss;
            self.stale_epochs = 0;
            false
        } else {
            self.stale_epochs += 1;
            self.stale_epochs >= self.patience
        }
    }

    #[must_use]
    pub const fn best_metric(&self) -> f64 {
        self.best_metric
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityCheckpointVerdict {
    /// New best checkpoint satisfying `val_fpr <= max_allowed_fpr` AND improved `recall_at_fpr_cap`.
    PromoteNewBest { step: u64 },
    /// Candidate rejected because `val_fpr > max_allowed_fpr` (prevents SOC false-alarm storms!).
    RejectedFprCeilingExceeded,
    /// Valid FPR, no improvement; training continues.
    ContinueStale { stale_evals: usize },
    /// Patience exhausted; stop training and roll back to `best_step`.
    StopTraining { best_step: Option<u64> },
}

/// Security-domain constrained early stopper: a validation checkpoint is eligible for promotion
/// ONLY when its empirical benign False-Positive Rate satisfies `val_fpr <= max_allowed_fpr`!
#[derive(Clone, Debug)]
pub struct SecurityFprConstrainedStopper {
    pub max_allowed_fpr: f64,
    pub min_recall_gain: f64,
    pub patience: usize,
    best_recall: f64,
    best_step: Option<u64>,
    stale_evals: usize,
}

impl SecurityFprConstrainedStopper {
    #[must_use]
    pub const fn new(max_allowed_fpr: f64, min_recall_gain: f64, patience: usize) -> Self {
        Self {
            max_allowed_fpr,
            min_recall_gain,
            patience,
            best_recall: -1.0,
            best_step: None,
            stale_evals: 0,
        }
    }

    pub fn observe_security_eval(
        &mut self,
        step: u64,
        val_fpr: f64,
        val_recall: f64,
    ) -> SecurityCheckpointVerdict {
        if !val_fpr.is_finite() || !val_recall.is_finite() || val_fpr > self.max_allowed_fpr {
            self.stale_evals += 1;
            if self.stale_evals >= self.patience {
                return SecurityCheckpointVerdict::StopTraining {
                    best_step: self.best_step,
                };
            }
            return SecurityCheckpointVerdict::RejectedFprCeilingExceeded;
        }

        if val_recall > self.best_recall + self.min_recall_gain {
            self.best_recall = val_recall;
            self.best_step = Some(step);
            self.stale_evals = 0;
            SecurityCheckpointVerdict::PromoteNewBest { step }
        } else {
            self.stale_evals += 1;
            if self.stale_evals >= self.patience {
                SecurityCheckpointVerdict::StopTraining {
                    best_step: self.best_step,
                }
            } else {
                SecurityCheckpointVerdict::ContinueStale {
                    stale_evals: self.stale_evals,
                }
            }
        }
    }

    #[must_use]
    pub const fn best_step(&self) -> Option<u64> {
        self.best_step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn security_early_stopper_blocks_high_recall_candidates_violating_fpr_budget() {
        let mut stopper = SecurityFprConstrainedStopper::new(0.01, 0.005, 3);
        assert_eq!(
            stopper.observe_security_eval(100, 0.008, 0.91),
            SecurityCheckpointVerdict::PromoteNewBest { step: 100 }
        );
        // Step 200 has 99% recall BUT 4.5% FPR (> 1% cap) -> MUST reject!
        assert_eq!(
            stopper.observe_security_eval(200, 0.045, 0.99),
            SecurityCheckpointVerdict::RejectedFprCeilingExceeded
        );
        assert_eq!(stopper.best_step(), Some(100));

        assert_eq!(
            stopper.observe_security_eval(300, 0.009, 0.911),
            SecurityCheckpointVerdict::ContinueStale { stale_evals: 2 }
        );
        assert_eq!(
            stopper.observe_security_eval(400, 0.009, 0.910),
            SecurityCheckpointVerdict::StopTraining {
                best_step: Some(100)
            }
        );
    }
}
