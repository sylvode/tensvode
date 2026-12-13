//! `tensvode-trainer-metrics` — Step loss EMA, grad L2 norm, learning rate, AMP overflow /
//! zero-denominator skip counters, loss-spike detector, and JSONL telemetry emitter.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainerStepRecord {
    pub step: u64,
    pub loss: f64,
    pub grad_norm: f64,
    pub lr: f64,
    pub skipped_overflow: bool,
    pub zero_denom_bypassed: bool,
}

impl TrainerStepRecord {
    #[must_use]
    pub fn to_jsonl_line(&self) -> String {
        format!(
            r#"{{"step":{},"loss":{:.6},"grad_norm":{:.6},"lr":{:.8},"skipped_overflow":{},"zero_denom_bypassed":{}}}"#,
            self.step,
            self.loss,
            self.grad_norm,
            self.lr,
            self.skipped_overflow,
            self.zero_denom_bypassed
        )
    }
}

#[derive(Clone, Debug)]
pub struct TrainingTelemetryTracker {
    pub ema_decay: f64,
    ema_loss: Option<f64>,
    pub committed_steps: u64,
    pub overflow_skips: u64,
    pub zero_denom_skips: u64,
    pub loss_spike_count: u64,
    pub spike_ratio_threshold: f64,
}

impl Default for TrainingTelemetryTracker {
    fn default() -> Self {
        Self {
            ema_decay: 0.95,
            ema_loss: None,
            committed_steps: 0,
            overflow_skips: 0,
            zero_denom_skips: 0,
            loss_spike_count: 0,
            spike_ratio_threshold: 2.5,
        }
    }
}

impl TrainingTelemetryTracker {
    pub fn record(&mut self, rec: &TrainerStepRecord) {
        if rec.skipped_overflow {
            self.overflow_skips += 1;
            return;
        }
        if rec.zero_denom_bypassed {
            self.zero_denom_skips += 1;
            return;
        }
        self.committed_steps += 1;
        match self.ema_loss {
            None => self.ema_loss = Some(rec.loss),
            Some(prev) => {
                if prev > 1e-9 && rec.loss > prev * self.spike_ratio_threshold {
                    self.loss_spike_count += 1;
                }
                self.ema_loss = Some(self.ema_decay * prev + (1.0 - self.ema_decay) * rec.loss);
            }
        }
    }

    #[must_use]
    pub const fn ema_loss(&self) -> Option<f64> {
        self.ema_loss
    }

    #[must_use]
    pub fn perplexity_ema(&self) -> Option<f64> {
        self.ema_loss.map(|l| l.min(40.0).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_tracks_ema_loss_perplexity_and_flags_overflow_and_loss_spikes() {
        let mut tracker = TrainingTelemetryTracker::default();
        let s1 = TrainerStepRecord {
            step: 1,
            loss: 2.0,
            grad_norm: 0.9,
            lr: 1e-3,
            skipped_overflow: false,
            zero_denom_bypassed: false,
        };
        assert!(s1.to_jsonl_line().contains("\"step\":1"));
        tracker.record(&s1);

        // Overflow step increments overflow_skips without polluting EMA loss!
        tracker.record(&TrainerStepRecord {
            step: 2,
            loss: f64::NAN,
            skipped_overflow: true,
            ..TrainerStepRecord::default()
        });
        assert_eq!(tracker.overflow_skips, 1);
        assert_eq!(tracker.ema_loss(), Some(2.0));

        // 6.0 > 2.5 * 2.0 -> flags loss spike!
        tracker.record(&TrainerStepRecord {
            step: 3,
            loss: 6.0,
            grad_norm: 3.1,
            lr: 1e-3,
            skipped_overflow: false,
            zero_denom_bypassed: false,
        });
        assert_eq!(tracker.loss_spike_count, 1);
        assert!(tracker.perplexity_ema().is_some());
    }
}
