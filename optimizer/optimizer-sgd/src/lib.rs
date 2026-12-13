//! `tensvode-optimizer-sgd` — Heavy-ball momentum, Nesterov lookahead, and decoupled weight-decay
//! SGD optimizer over FP32 master weights with finiteness commit guard.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_optimizer_core::{
    OptimizerStepReport, ShardedParamGrad, StatefulOptimizer, all_grads_finite,
    validate_param_grad_shapes,
};

/// Stateless plain SGD helper preserved for lightweight probing heads.
pub fn sgd_step_in_place(params: &mut [ShardedParamGrad], lr: f32) {
    if !all_grads_finite(params) {
        return;
    }
    for p in params {
        for (w, &g) in p.master_weights.iter_mut().zip(p.grads.iter()) {
            *w -= lr * g;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentumSgdConfig {
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
}

impl Default for MomentumSgdConfig {
    fn default() -> Self {
        Self {
            momentum: 0.8,
            dampening: 0.0,
            weight_decay: 0.01,
            nesterov: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MomentumSgdOptimizer {
    pub config: MomentumSgdConfig,
    velocities: BTreeMap<ParamId, Vec<f32>>,
    step_count: u64,
}

impl MomentumSgdOptimizer {
    #[must_use]
    pub const fn new(config: MomentumSgdConfig) -> Self {
        Self {
            config,
            velocities: BTreeMap::new(),
            step_count: 0,
        }
    }
}

impl StatefulOptimizer for MomentumSgdOptimizer {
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
            return Err(CoreError::Config("SGD learning rate must be finite >= 0"));
        }
        if !global_vote_finite || !all_grads_finite(params) {
            return Ok(OptimizerStepReport {
                committed: false,
                update_step: self.step_count,
                skipped_non_finite: true,
            });
        }

        let mu = self.config.momentum;
        let damp = self.config.dampening;
        let wd = self.config.weight_decay;

        for p in params {
            let is_first = !self.velocities.contains_key(&p.param_id);
            let vel = self
                .velocities
                .entry(p.param_id)
                .or_insert_with(|| vec![0.0_f32; p.master_weights.len()]);
            for ((w_ref, &g_val), v_ref) in p
                .master_weights
                .iter_mut()
                .zip(p.grads.iter())
                .zip(vel.iter_mut())
            {
                let w = f64::from(*w_ref);
                let g = f64::from(g_val);
                let v_new = if mu > 0.0 {
                    if is_first {
                        g
                    } else {
                        mu * f64::from(*v_ref) + (1.0 - damp) * g
                    }
                } else {
                    g
                };
                *v_ref = v_new as f32;
                let update_dir = if self.config.nesterov && mu > 0.0 {
                    g + mu * v_new
                } else {
                    v_new
                };
                let decayed_w = if p.weight_decay && wd > 0.0 {
                    w * (1.0 - lr * wd)
                } else {
                    w
                };
                *w_ref = (decayed_w - lr * update_dir) as f32;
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
    fn nesterov_sgd_converges_quadratic_and_aborts_cleanly_on_non_finite_grad() {
        let mut opt = MomentumSgdOptimizer::new(MomentumSgdConfig::default());
        let mut p = vec![ShardedParamGrad {
            param_id: ParamId(0),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: false,
            master_weights: vec![4.0, -2.0],
            grads: vec![8.0, -4.0],
        }];

        for _ in 0..40 {
            p[0].grads[0] = 2.0 * p[0].master_weights[0];
            p[0].grads[1] = 2.0 * p[0].master_weights[1];
            let rep = opt.step_guarded(&mut p, 0.08, true).unwrap();
            assert!(rep.committed);
        }
        assert!(p[0].master_weights[0].abs() < 0.02);
        assert!(p[0].master_weights[1].abs() < 0.02);

        let snap = p[0].master_weights.clone();
        let prev_step = opt.update_step();
        p[0].grads[0] = f32::INFINITY;
        let skipped = opt.step_guarded(&mut p, 0.08, true).unwrap();
        assert!(!skipped.committed);
        assert!(skipped.skipped_non_finite);
        assert_eq!(opt.update_step(), prev_step);
        assert_eq!(p[0].master_weights, snap);
    }
}
