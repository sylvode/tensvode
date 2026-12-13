//! `tensvode-distillation-core` — Teacher-Student knowledge distillation weighting contract
//! and narrow `TeacherPredictor` trait isolating `distillation-*` from `engine-*`.

use tensvode_core_error::{CoreError, CoreResult};
pub use tensvode_model_core::{HiddenTapBuffer, LayerTapSpec};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistillationConfig {
    pub temperature: f64,
    pub alpha_kl: f64,
    pub alpha_hard_ce: f64,
    pub alpha_feature: f64,
}

impl Default for DistillationConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            alpha_kl: 0.7,
            alpha_hard_ce: 0.3,
            alpha_feature: 0.0,
        }
    }
}

impl DistillationConfig {
    pub fn validate(&self) -> CoreResult<()> {
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(CoreError::Config("distillation temperature must be > 0"));
        }
        if self.alpha_kl < 0.0
            || self.alpha_hard_ce < 0.0
            || self.alpha_feature < 0.0
            || (self.alpha_kl + self.alpha_hard_ce + self.alpha_feature) <= 0.0
        {
            return Err(CoreError::Config(
                "distillation loss weights must be non-negative with positive sum",
            ));
        }
        Ok(())
    }
}

/// Read-only teacher inference snapshot returned across the narrow `TeacherPredictor` boundary.
#[derive(Clone, Debug)]
pub struct TeacherPrediction {
    pub step_len: usize,
    pub vocab_size: usize,
    /// Flattened `[step_len, vocab_size]` FP32 teacher logits (always detached / `no_grad`).
    pub logits: Vec<f32>,
    pub taps: HiddenTapBuffer,
}

/// Narrow read-only trait decoupling `distillation-*` from `engine-core` / `engine-sdk`:
/// `trainer-cli` (or unit-test fixtures) adapts `EvalInspectionApi` to `TeacherPredictor`.
pub trait TeacherPredictor: Send + Sync {
    fn teacher_arch_id(&self) -> &str;
    fn predict_no_grad(
        &self,
        payload_or_tokens: &[u8],
        tap_spec: &LayerTapSpec,
    ) -> CoreResult<TeacherPrediction>;
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn validates_distillation_hyperparameters() {
        let cfg = DistillationConfig::default();
        cfg.validate().unwrap();
        let bad = DistillationConfig {
            temperature: 0.0,
            ..cfg
        };
        assert!(bad.validate().is_err());
    }
}
