//! `tensvode-optimizer-adamw` — Decoupled weight-decay AdamW over FP32 master weights.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_optimizer_core::ShardedParamGrad;

#[derive(Clone, Debug)]
pub struct AdamWConfig {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdamWMoments {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct AdamWOptimizer {
    pub config: AdamWConfig,
    pub step_t: u64,
    pub states: BTreeMap<ParamId, AdamWMoments>,
}

impl AdamWOptimizer {
    #[must_use]
    pub fn new(config: AdamWConfig) -> Self {
        Self {
            config,
            step_t: 0,
            states: BTreeMap::new(),
        }
    }

    /// Applies one decoupled AdamW update. Refuses and mutates NOTHING if any gradient is non-finite!
    pub fn step(&mut self, params: &mut [ShardedParamGrad], lr: f64) -> CoreResult<()> {
        for p in params.iter() {
            if p.master_weights.len() != p.grads.len() {
                return Err(CoreError::InvalidLayout(
                    "AdamW weight/grad length mismatch",
                ));
            }
            if p.grads.iter().any(|g| !g.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "AdamW refused step due to non-finite gradient",
                ));
            }
        }

        self.step_t += 1;
        let t = self.step_t as i32;
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let bias_corr1 = 1.0 - b1.powi(t);
        let bias_corr2 = 1.0 - b2.powi(t);

        for p in params.iter_mut() {
            let st = self
                .states
                .entry(p.param_id)
                .or_insert_with(|| AdamWMoments {
                    m: vec![0.0_f32; p.master_weights.len()],
                    v: vec![0.0_f32; p.master_weights.len()],
                });
            for i in 0..p.master_weights.len() {
                let g = f64::from(p.grads[i]);
                let w = f64::from(p.master_weights[i]);
                let m_new = b1 * f64::from(st.m[i]) + (1.0 - b1) * g;
                let v_new = b2 * f64::from(st.v[i]) + (1.0 - b2) * g * g;
                st.m[i] = m_new as f32;
                st.v[i] = v_new as f32;

                let m_hat = m_new / bias_corr1;
                let v_hat = v_new / bias_corr2;
                let decayed_w = if p.weight_decay {
                    w * (1.0 - lr * self.config.weight_decay)
                } else {
                    w
                };
                p.master_weights[i] =
                    (decayed_w - lr * m_hat / (v_hat.sqrt() + self.config.eps)) as f32;
            }
        }
        Ok(())
    }
}
