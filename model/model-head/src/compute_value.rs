//! Separated task-value, completion, successor-residual, and compute-gain supervision heads
//! plus compute-budget planning for open next-step forecasting.

use tensvode_core_error::{CoreError, CoreResult};

/// Execution mode for open next-step forecast and adaptive reasoning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForecastMode {
    /// Return full open candidate forecasts without altering backbone execution.
    PredictOnly,
    /// Record forecast and recommended depth in telemetry while keeping fixed baseline depth.
    Shadow,
    /// Select request-locked depth using calibrated compute-gain predictions.
    Adaptive,
    /// Select request-locked depth and apply versioned forecast writeback at the target pass site.
    AdaptiveWriteback,
}

impl ForecastMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PredictOnly => "predict_only",
            Self::Shadow => "shadow",
            Self::Adaptive => "adaptive",
            Self::AdaptiveWriteback => "adaptive_writeback",
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim() {
            "predict_only" => Ok(Self::PredictOnly),
            "shadow" => Ok(Self::Shadow),
            "adaptive" => Ok(Self::Adaptive),
            "adaptive_writeback" => Ok(Self::AdaptiveWriteback),
            _ => Err(CoreError::Config(
                "invalid forecast mode: expected predict_only, shadow, adaptive, or adaptive_writeback",
            )),
        }
    }
}

/// Caller compute budget controlling depth selection and cost trade-offs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComputeBudget {
    pub min_passes: usize,
    pub max_passes: usize,
    pub baseline_passes: usize,
    pub cost_lambda: f32,
    pub min_gain_to_deepen: f32,
    pub min_confidence: f32,
}

impl Default for ComputeBudget {
    fn default() -> Self {
        Self {
            min_passes: 2,
            max_passes: 3,
            baseline_passes: 3,
            cost_lambda: 0.01,
            min_gain_to_deepen: 0.0,
            min_confidence: 0.55,
        }
    }
}

impl ComputeBudget {
    pub fn validate(&self) -> CoreResult<()> {
        if self.min_passes == 0
            || self.max_passes == 0
            || self.min_passes > self.max_passes
            || self.baseline_passes < self.min_passes
            || self.baseline_passes > self.max_passes
        {
            return Err(CoreError::Config(
                "invalid ComputeBudget pass bounds (require 1 <= min <= baseline <= max)",
            ));
        }
        if !self.cost_lambda.is_finite()
            || self.cost_lambda < 0.0
            || !self.min_gain_to_deepen.is_finite()
            || !self.min_confidence.is_finite()
            || !(0.0..=1.0).contains(&self.min_confidence)
        {
            return Err(CoreError::NumericalFault(
                "invalid non-finite or out-of-range ComputeBudget scalar",
            ));
        }
        Ok(())
    }
}

/// Planned execution depth and writeback enablement produced from a forecast set.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputePlan {
    pub mode: ForecastMode,
    pub recommended_passes: usize,
    pub executed_passes: usize,
    pub apply_writeback: bool,
    pub predicted_gain: f32,
    pub uncertainty: f32,
    pub reason: String,
}

/// Strictly separated supervision targets for training task value, completion, successor residual,
/// compute gain `Q_{d+1} - Q_d - lambda * (C_{d+1} - C_d)`, and write-site residual target.
///
/// Missing (`None`) fields contribute exact zero loss and zero gradient — never synthesized from
/// unrelated rewards or cluster centroids.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForecastSupervisionTargets {
    pub task_value: Option<f32>,
    pub completion: Option<f32>,
    pub successor_latent: Option<Vec<f32>>,
    pub compute_gain: Option<f32>,
    pub write_site_target_h2: Option<Vec<f32>>,
}

impl ForecastSupervisionTargets {
    pub fn validate(&self) -> CoreResult<()> {
        if let Some(v) = self.task_value {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault("non-finite task_value target"));
            }
        }
        if let Some(c) = self.completion {
            if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                return Err(CoreError::NumericalFault(
                    "completion target must be finite in [0, 1]",
                ));
            }
        }
        if let Some(g) = self.compute_gain {
            if !g.is_finite() {
                return Err(CoreError::NumericalFault("non-finite compute_gain target"));
            }
        }
        if let Some(ref s) = self.successor_latent {
            if s.is_empty() || s.iter().any(|x| !x.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "empty or non-finite successor_latent target",
                ));
            }
        }
        if let Some(ref h2) = self.write_site_target_h2 {
            if h2.is_empty() || h2.iter().any(|x| !x.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "empty or non-finite write_site_target_h2",
                ));
            }
        }
        Ok(())
    }

    /// Computes canonical net compute gain `Q_{d+1} - Q_d - lambda * (C_{d+1} - C_d)`.
    pub fn net_compute_gain(
        q_shallow: f32,
        q_deep: f32,
        c_shallow: f32,
        c_deep: f32,
        lambda: f32,
    ) -> CoreResult<f32> {
        if ![q_shallow, q_deep, c_shallow, c_deep, lambda]
            .iter()
            .all(|v| v.is_finite())
            || lambda < 0.0
        {
            return Err(CoreError::NumericalFault(
                "non-finite quality/cost/lambda in net_compute_gain",
            ));
        }
        Ok((q_deep - q_shallow) - lambda * (c_deep - c_shallow))
    }
}

/// Per-objective loss breakdown proving missing targets contribute exact 0.0 loss.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeparatedLossBreakdown {
    pub task_value_loss: f32,
    pub completion_loss: f32,
    pub successor_loss: f32,
    pub compute_gain_loss: f32,
    pub uncertainty_loss: f32,
    pub total_loss: f32,
    pub active_terms: usize,
}

/// Output of [`ComputeValueHead::predict`] at time `t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComputeValuePrediction {
    pub task_value: f32,
    pub completion_prob: f32,
    pub compute_gain: f32,
    pub uncertainty: f32,
}

/// Independent linear heads mapping latent state `z_t` into task value, completion probability,
/// net compute gain `gain(d -> d+1)`, and epistemic uncertainty.
///
/// Each objective owns disjoint parameters so updating one objective never leaks into another.
#[derive(Clone, Debug, PartialEq)]
pub struct ComputeValueHead {
    pub latent_dim: usize,
    pub w_value: Vec<f32>,
    pub b_value: f32,
    pub w_completion: Vec<f32>,
    pub b_completion: f32,
    pub w_gain: Vec<f32>,
    pub b_gain: f32,
    pub w_uncertainty: Vec<f32>,
    pub b_uncertainty: f32,
}

impl ComputeValueHead {
    pub fn try_new(latent_dim: usize, seed: u64) -> CoreResult<Self> {
        if latent_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "ComputeValueHead requires latent_dim > 0",
            ));
        }
        let scale = (0.05_f32 / (latent_dim as f32).sqrt()).min(0.05);
        let init_vec = |salt: u64| -> Vec<f32> {
            (0..latent_dim)
                .map(|i| {
                    let k = (i as u64)
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(seed ^ salt);
                    (((k >> 40) as f32) / 16_777_216.0 - 0.5) * 2.0 * scale
                })
                .collect()
        };
        Ok(Self {
            latent_dim,
            w_value: init_vec(0x1111_0001),
            b_value: 0.0,
            w_completion: init_vec(0x2222_0002),
            b_completion: 0.0,
            w_gain: init_vec(0x3333_0003),
            b_gain: 0.0,
            w_uncertainty: init_vec(0x4444_0004),
            b_uncertainty: 0.0,
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        let d = self.latent_dim;
        if d == 0
            || self.w_value.len() != d
            || self.w_completion.len() != d
            || self.w_gain.len() != d
            || self.w_uncertainty.len() != d
        {
            return Err(CoreError::InvalidLayout(
                "ComputeValueHead parameter length mismatch",
            ));
        }
        if ![
            self.b_value,
            self.b_completion,
            self.b_gain,
            self.b_uncertainty,
        ]
        .iter()
        .all(|v| v.is_finite())
            || self
                .w_value
                .iter()
                .chain(&self.w_completion)
                .chain(&self.w_gain)
                .chain(&self.w_uncertainty)
                .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "non-finite ComputeValueHead weights",
            ));
        }
        Ok(())
    }

    pub fn predict(&self, z_t: &[f32]) -> CoreResult<ComputeValuePrediction> {
        self.validate()?;
        if z_t.len() != self.latent_dim {
            return Err(CoreError::InvalidLayout(
                "ComputeValueHead input latent dimension mismatch",
            ));
        }
        if z_t.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite latent input to ComputeValueHead",
            ));
        }
        let dot = |w: &[f32], b: f32| -> f32 {
            let acc: f64 = w
                .iter()
                .zip(z_t.iter())
                .map(|(&wi, &zi)| f64::from(wi) * f64::from(zi))
                .sum();
            (acc + f64::from(b)) as f32
        };
        let task_value = dot(&self.w_value, self.b_value);
        let completion_prob = sigmoid(dot(&self.w_completion, self.b_completion));
        let compute_gain = dot(&self.w_gain, self.b_gain);
        let uncertainty = softplus(dot(&self.w_uncertainty, self.b_uncertainty));
        Ok(ComputeValuePrediction {
            task_value,
            completion_prob,
            compute_gain,
            uncertainty,
        })
    }

    /// Runs one strictly separated SGD step over the present targets in `targets`.
    /// Any `None` target contributes exact `0.0` loss and leaves its weight slice untouched.
    pub fn train_step_separated(
        &mut self,
        z_t: &[f32],
        targets: &ForecastSupervisionTargets,
        predicted_successor: Option<&[f32]>,
        lr: f32,
    ) -> CoreResult<SeparatedLossBreakdown> {
        self.validate()?;
        targets.validate()?;
        if !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config("learning rate must be finite and > 0"));
        }
        let pred = self.predict(z_t)?;
        let mut br = SeparatedLossBreakdown::default();

        if let Some(y_val) = targets.task_value {
            let diff = pred.task_value - y_val;
            br.task_value_loss = diff * diff;
            br.active_terms += 1;
            let g = 2.0 * diff;
            self.b_value -= lr * g;
            for (w, &z) in self.w_value.iter_mut().zip(z_t.iter()) {
                *w -= lr * g * z;
            }
        }

        if let Some(y_comp) = targets.completion {
            let p = pred.completion_prob.clamp(1e-6, 1.0 - 1e-6);
            br.completion_loss = -(y_comp * p.ln() + (1.0 - y_comp) * (1.0 - p).ln());
            br.active_terms += 1;
            let g = pred.completion_prob - y_comp;
            self.b_completion -= lr * g;
            for (w, &z) in self.w_completion.iter_mut().zip(z_t.iter()) {
                *w -= lr * g * z;
            }
        }

        if let Some(y_gain) = targets.compute_gain {
            let diff = pred.compute_gain - y_gain;
            br.compute_gain_loss = diff * diff;
            br.active_terms += 1;
            let g = 2.0 * diff;
            self.b_gain -= lr * g;
            for (w, &z) in self.w_gain.iter_mut().zip(z_t.iter()) {
                *w -= lr * g * z;
            }
        }

        if let (Some(pred_succ), Some(tgt_succ)) =
            (predicted_successor, targets.successor_latent.as_deref())
        {
            if pred_succ.len() != tgt_succ.len() || pred_succ.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "predicted_successor and target successor_latent dimension mismatch",
                ));
            }
            let mse = pred_succ
                .iter()
                .zip(tgt_succ.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / (pred_succ.len() as f64);
            br.successor_loss = mse as f32;
            br.active_terms += 1;

            // Train uncertainty head to predict successor residual magnitude (stop-grad residual target).
            let raw_u_logit: f32 = self
                .w_uncertainty
                .iter()
                .zip(z_t.iter())
                .map(|(&w, &z)| w * z)
                .sum::<f32>()
                + self.b_uncertainty;
            let dsoftplus = sigmoid(raw_u_logit);
            let resid = (mse.sqrt()) as f32;
            let u_diff = pred.uncertainty - resid;
            br.uncertainty_loss = u_diff * u_diff;
            let g_u = 2.0 * u_diff * dsoftplus;
            self.b_uncertainty -= lr * g_u;
            for (w, &z) in self.w_uncertainty.iter_mut().zip(z_t.iter()) {
                *w -= lr * g_u * z;
            }
        }

        br.total_loss = br.task_value_loss
            + br.completion_loss
            + br.successor_loss
            + br.compute_gain_loss
            + br.uncertainty_loss;
        Ok(br)
    }

    /// Produces a deterministic compute plan from time-`t` value/gain predictions and caller budget.
    pub fn plan_compute(
        &self,
        pred: &ComputeValuePrediction,
        top_confidence: Option<f32>,
        budget: &ComputeBudget,
        mode: ForecastMode,
        backend_supports_variable_depth: bool,
    ) -> CoreResult<ComputePlan> {
        budget.validate()?;
        if !pred.compute_gain.is_finite() || !pred.uncertainty.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite ComputeValuePrediction in plan_compute",
            ));
        }
        let low_conf = top_confidence.is_some_and(|c| c < budget.min_confidence);
        let recommended_passes = if pred.compute_gain > budget.min_gain_to_deepen || low_conf {
            budget.max_passes
        } else {
            budget.min_passes
        };
        let (executed_passes, apply_writeback, reason) = match mode {
            ForecastMode::PredictOnly => (1, false, "predict_only_loop1_readout".to_string()),
            ForecastMode::Shadow => (
                budget.baseline_passes,
                false,
                "shadow_baseline_depth_preserved".to_string(),
            ),
            ForecastMode::Adaptive => {
                if backend_supports_variable_depth {
                    (
                        recommended_passes,
                        false,
                        if recommended_passes > budget.min_passes {
                            "adaptive_deepen_positive_gain".to_string()
                        } else {
                            "adaptive_shallow_sufficient".to_string()
                        },
                    )
                } else {
                    (
                        budget.baseline_passes,
                        false,
                        "adaptive_fallback_fixed_baseline_depth".to_string(),
                    )
                }
            }
            ForecastMode::AdaptiveWriteback => {
                let exec = if backend_supports_variable_depth {
                    recommended_passes
                } else {
                    budget.baseline_passes
                };
                // Per spec §3.2: writeback targets pass=2 -> pass=3 boundary; disable on 2-pass early exit.
                let wb_ok = exec >= 3;
                (
                    exec,
                    wb_ok,
                    if wb_ok {
                        "adaptive_writeback_pass2_to_pass3".to_string()
                    } else {
                        "adaptive_shallow_exit_writeback_disabled".to_string()
                    },
                )
            }
        };
        Ok(ComputePlan {
            mode,
            recommended_passes,
            executed_passes,
            apply_writeback,
            predicted_gain: pred.compute_gain,
            uncertainty: pred.uncertainty,
            reason,
        })
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let xf = f64::from(x);
    if xf >= 0.0 {
        (1.0 / (1.0 + (-xf).exp())) as f32
    } else {
        let e = xf.exp();
        (e / (1.0 + e)) as f32
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    let xf = f64::from(x);
    if xf > 20.0 {
        x
    } else if xf < -20.0 {
        xf.exp() as f32
    } else {
        (1.0 + xf.exp()).ln() as f32
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn missing_targets_contribute_exact_zero_loss_and_zero_weight_delta() {
        let mut head = ComputeValueHead::try_new(4, 7).unwrap();
        let before = head.clone();
        let z = [0.2_f32, -0.4, 0.7, 0.1];
        let empty = ForecastSupervisionTargets::default();
        let br = head.train_step_separated(&z, &empty, None, 0.1).unwrap();
        assert_eq!(br.active_terms, 0);
        assert_eq!(br.total_loss, 0.0);
        assert_eq!(br.successor_loss, 0.0);
        assert_eq!(head, before);
    }

    #[test]
    fn swapping_task_value_vs_compute_gain_only_changes_matching_supervision() {
        let base = ComputeValueHead::try_new(4, 19).unwrap();
        let z = [0.5_f32, -0.25, 0.3, 0.8];

        let mut h_val_a = base.clone();
        let mut h_val_b = base.clone();
        let t_val_a = ForecastSupervisionTargets {
            task_value: Some(1.0),
            compute_gain: Some(0.2),
            ..Default::default()
        };
        let t_val_b = ForecastSupervisionTargets {
            task_value: Some(-1.0),
            compute_gain: Some(0.2),
            ..Default::default()
        };
        let br_a = h_val_a
            .train_step_separated(&z, &t_val_a, None, 0.1)
            .unwrap();
        let br_b = h_val_b
            .train_step_separated(&z, &t_val_b, None, 0.1)
            .unwrap();
        assert_ne!(br_a.task_value_loss, br_b.task_value_loss);
        assert_eq!(br_a.compute_gain_loss, br_b.compute_gain_loss);
        assert_ne!(h_val_a.w_value, h_val_b.w_value);
        assert_eq!(h_val_a.w_gain, h_val_b.w_gain);
        assert_eq!(h_val_a.w_completion, base.w_completion);
        assert_eq!(h_val_a.w_uncertainty, base.w_uncertainty);

        let mut h_gain_a = base.clone();
        let mut h_gain_b = base.clone();
        let t_gain_a = ForecastSupervisionTargets {
            task_value: Some(0.5),
            compute_gain: Some(0.8),
            ..Default::default()
        };
        let t_gain_b = ForecastSupervisionTargets {
            task_value: Some(0.5),
            compute_gain: Some(-0.4),
            ..Default::default()
        };
        let bg_a = h_gain_a
            .train_step_separated(&z, &t_gain_a, None, 0.1)
            .unwrap();
        let bg_b = h_gain_b
            .train_step_separated(&z, &t_gain_b, None, 0.1)
            .unwrap();
        assert_eq!(bg_a.task_value_loss, bg_b.task_value_loss);
        assert_ne!(bg_a.compute_gain_loss, bg_b.compute_gain_loss);
        assert_eq!(h_gain_a.w_value, h_gain_b.w_value);
        assert_ne!(h_gain_a.w_gain, h_gain_b.w_gain);
    }

    #[test]
    fn adaptive_writeback_disables_writeback_on_two_pass_exit() {
        let head = ComputeValueHead::try_new(4, 3).unwrap();
        let budget = ComputeBudget::default();
        let pred = ComputeValuePrediction {
            task_value: 0.7,
            completion_prob: 0.8,
            compute_gain: -0.2,
            uncertainty: 0.1,
        };
        let plan = head
            .plan_compute(
                &pred,
                Some(0.9),
                &budget,
                ForecastMode::AdaptiveWriteback,
                true,
            )
            .unwrap();
        assert_eq!(plan.executed_passes, 2);
        assert!(!plan.apply_writeback);

        let pred_deep = ComputeValuePrediction {
            compute_gain: 0.4,
            ..pred
        };
        let plan_deep = head
            .plan_compute(
                &pred_deep,
                Some(0.9),
                &budget,
                ForecastMode::AdaptiveWriteback,
                true,
            )
            .unwrap();
        assert_eq!(plan_deep.executed_passes, 3);
        assert!(plan_deep.apply_writeback);
    }
}
