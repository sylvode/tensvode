//! `tensvode-optimizer-lion` — Single-momentum sign-update Lion optimizer (`beta1`, `beta2`,
//! decoupled weight decay) for low-VRAM full-parameter security model finetuning.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_optimizer_core::{
    OptimizerStepReport, ShardedParamGrad, StatefulOptimizer, all_grads_finite,
    validate_param_grad_shapes,
};

/// Stateless sign-step helper preserved for single-step micro updates.
pub fn lion_sign_step(params: &mut [ShardedParamGrad], lr: f32, weight_decay: f32) {
    if !all_grads_finite(params) {
        return;
    }
    for p in params {
        let wd = if p.weight_decay { weight_decay } else { 0.0 };
        for (w, &g) in p.master_weights.iter_mut().zip(p.grads.iter()) {
            let s = if g > 0.0 {
                1.0
            } else if g < 0.0 {
                -1.0
            } else {
                0.0
            };
            *w = *w * (1.0 - lr * wd) - lr * s;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LionConfig {
    /// Interpolation factor for update sign $c_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$ (default `0.9`).
    pub beta1: f64,
    /// EMA factor for stored momentum $m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t$ (default `0.99`).
    pub beta2: f64,
    pub weight_decay: f64,
}

impl Default for LionConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.99,
            weight_decay: 0.01,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LionOptimizer {
    pub config: LionConfig,
    exp_avg: BTreeMap<ParamId, Vec<f32>>,
    step_count: u64,
}

impl LionOptimizer {
    #[must_use]
    pub const fn new(config: LionConfig) -> Self {
        Self {
            config,
            exp_avg: BTreeMap::new(),
            step_count: 0,
        }
    }

    #[must_use]
    pub fn moment_for(&self, id: ParamId) -> Option<&[f32]> {
        self.exp_avg.get(&id).map(Vec::as_slice)
    }
}

impl StatefulOptimizer for LionOptimizer {
    fn update_step(&self) -> u64 {
        self.step_count
    }

    fn step_guarded(
        &mut self,
        params: &mut [ShardedParamGrad],
        lr: f64,
        global_vote_finite: bool,
    ) -> CoreResult<OptimizerStepReport> {
        validate_param_grad_shapes(params)?;
        if !lr.is_finite() || lr < 0.0 {
            return Err(CoreError::Config("Lion learning rate must be finite >= 0"));
        }
        if !global_vote_finite || !all_grads_finite(params) {
            return Ok(OptimizerStepReport {
                committed: false,
                update_step: self.step_count,
                skipped_non_finite: true,
            });
        }

        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let wd = self.config.weight_decay;

        for p in params {
            let m_buf = self
                .exp_avg
                .entry(p.param_id)
                .or_insert_with(|| vec![0.0_f32; p.master_weights.len()]);
            for ((w_ref, &g_val), m_ref) in p
                .master_weights
                .iter_mut()
                .zip(p.grads.iter())
                .zip(m_buf.iter_mut())
            {
                let w = f64::from(*w_ref);
                let g = f64::from(g_val);
                let m_prev = f64::from(*m_ref);

                let c_t = b1 * m_prev + (1.0 - b1) * g;
                let sign_c = if c_t > 0.0 {
                    1.0
                } else if c_t < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let decayed_w = if p.weight_decay && wd > 0.0 {
                    w * (1.0 - lr * wd)
                } else {
                    w
                };
                *w_ref = (decayed_w - lr * sign_c) as f32;
                *m_ref = (b2 * m_prev + (1.0 - b2) * g) as f32;
            }
        }
        self.step_count += 1;
        Ok(OptimizerStepReport {
            committed: true,
            update_step: self.step_count,
            skipped_non_finite: false,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_optimizer_core::SHARD_AXIS_REPLICATED;

    #[test]
    fn lion_updates_single_momentum_with_uniform_magnitude_steps_and_respects_no_decay_group() {
        let mut lion = LionOptimizer::new(LionConfig {
            beta1: 0.9,
            beta2: 0.99,
            weight_decay: 0.1,
        });
        let mut params = vec![
            ShardedParamGrad {
                param_id: ParamId(0),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: true,
                master_weights: vec![2.0],
                grads: vec![5.0],
            },
            ShardedParamGrad {
                param_id: ParamId(1),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: false,
                master_weights: vec![2.0],
                grads: vec![5.0],
            },
        ];
        let rep = lion.step_guarded(&mut params, 0.05, true).unwrap();
        assert!(rep.committed);
        assert!((params[0].master_weights[0] - 1.94).abs() < 1e-6);
        assert!((params[1].master_weights[0] - 1.95).abs() < 1e-6);
        assert!((lion.moment_for(ParamId(0)).unwrap()[0] - 0.05).abs() < 1e-6);
    }
}
