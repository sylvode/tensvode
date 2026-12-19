//! `tensvode-optimizer-adamw` — Decoupled weight-decay AdamW over FP32 master weights.

use std::collections::{BTreeMap, BTreeSet};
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

impl AdamWConfig {
    /// Validates optimizer hyperparameters fail-closed before any step computation (D15A).
    pub fn validate(&self) -> CoreResult<()> {
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(CoreError::Config("AdamW beta1 must be finite in [0, 1)"));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(CoreError::Config("AdamW beta2 must be finite in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(CoreError::Config("AdamW eps must be finite > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(CoreError::Config("AdamW weight_decay must be finite >= 0"));
        }
        Ok(())
    }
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

/// Staged FP32 candidate update for a single parameter, verified finite & non-negative `v`
/// BEFORE committing to live optimizer state (D15A).
#[derive(Clone, Debug, PartialEq)]
pub struct StagedParamUpdate {
    pub param_id: ParamId,
    pub next_weights: Vec<f32>,
    pub next_moments: AdamWMoments,
}

/// Structured commit receipt for single-rank or collective multi-rank AdamW steps (D15B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdamWStepCommitReceipt {
    pub committed: bool,
    pub step_t: u64,
    pub checkpoint_generation: u64,
    pub updated_param_count: usize,
    pub rejection_reason: Option<String>,
}

/// Shared pure candidate computation used by both [`AdamWOptimizer::step`] and
/// `ActiveStepAdamW::commit_active_step` (D15A/D15B).
///
/// Validates hyperparameters, input finiteness, moment vector lengths and non-negativity,
/// avoids `i32` narrowing wraparound on `step_t`, and verifies all cast FP32 outputs (`w`, `m`, `v`)
/// are finite with `v >= 0.0` before returning.
#[allow(clippy::too_many_arguments)]
pub fn compute_adamw_param_candidate(
    config: &AdamWConfig,
    param_id: ParamId,
    weights: &[f32],
    grads: &[f32],
    prev_moments: Option<&AdamWMoments>,
    step_t: u64,
    lr: f64,
    apply_weight_decay: bool,
) -> CoreResult<StagedParamUpdate> {
    config.validate()?;
    if step_t == 0 {
        return Err(CoreError::Config("AdamW candidate step_t must be >= 1"));
    }
    if !lr.is_finite() || lr < 0.0 {
        return Err(CoreError::Config("AdamW lr must be finite >= 0"));
    }
    if weights.len() != grads.len() {
        return Err(CoreError::InvalidLayout(
            "AdamW weight/grad length mismatch",
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) || grads.iter().any(|g| !g.is_finite()) {
        return Err(CoreError::NumericalFault(
            "AdamW refused candidate due to non-finite weight or gradient",
        ));
    }
    if let Some(st) = prev_moments {
        if st.m.len() != weights.len() || st.v.len() != weights.len() {
            return Err(CoreError::InvalidLayout(
                "AdamW historical moment length mismatch",
            ));
        }
        if st.m.iter().any(|x| !x.is_finite()) || st.v.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(CoreError::NumericalFault(
                "AdamW refused candidate due to non-finite or negative historical moment",
            ));
        }
    }

    let b1 = config.beta1;
    let b2 = config.beta2;
    let step_f64 = step_t as f64;
    let bias_corr1 = 1.0 - b1.powf(step_f64);
    let bias_corr2 = 1.0 - b2.powf(step_f64);
    if !bias_corr1.is_finite() || bias_corr1 <= 0.0 || !bias_corr2.is_finite() || bias_corr2 <= 0.0
    {
        return Err(CoreError::NumericalFault(
            "AdamW bias correction denominator is non-positive or non-finite",
        ));
    }

    let len = weights.len();
    let mut next_weights = Vec::with_capacity(len);
    let mut next_m = Vec::with_capacity(len);
    let mut next_v = Vec::with_capacity(len);

    for i in 0..len {
        let g = f64::from(grads[i]);
        let w = f64::from(weights[i]);
        let m_prev = prev_moments.map_or(0.0_f64, |st| f64::from(st.m[i]));
        let v_prev = prev_moments.map_or(0.0_f64, |st| f64::from(st.v[i]));

        let m_new = b1 * m_prev + (1.0 - b1) * g;
        let v_new = b2 * v_prev + (1.0 - b2) * g * g;

        let m_f32 = m_new as f32;
        let v_f32 = v_new as f32;
        if !m_f32.is_finite() || !v_f32.is_finite() || v_f32 < 0.0 {
            return Err(CoreError::NumericalFault(
                "AdamW candidate moment overflowed FP32 storage or became negative",
            ));
        }

        let m_hat = m_new / bias_corr1;
        let v_hat = v_new / bias_corr2;
        let decayed_w = if apply_weight_decay {
            w * (1.0 - lr * config.weight_decay)
        } else {
            w
        };
        let w_f32 = (decayed_w - lr * m_hat / (v_hat.sqrt() + config.eps)) as f32;
        if !w_f32.is_finite() {
            return Err(CoreError::NumericalFault(
                "AdamW candidate master weight overflowed FP32 storage",
            ));
        }
        next_m.push(m_f32);
        next_v.push(v_f32);
        next_weights.push(w_f32);
    }

    Ok(StagedParamUpdate {
        param_id,
        next_weights,
        next_moments: AdamWMoments {
            m: next_m,
            v: next_v,
        },
    })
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

    /// Applies one atomic decoupled AdamW update. Stages ALL candidate FP32 master weights and
    /// moments first, verifying finiteness & non-negative `v` across every parameter; if ANY
    /// parameter overflows (including a `1e20` gradient on the last parameter), NOTHING is
    /// mutated and `step_t` does NOT advance (D15A).
    pub fn step(&mut self, params: &mut [ShardedParamGrad], lr: f64) -> CoreResult<()> {
        let receipt = self.step_with_collective_gate(params, lr, true, 0)?;
        if !receipt.committed {
            return Err(CoreError::NumericalFault(
                "AdamW step rejected before commit",
            ));
        }
        Ok(())
    }

    /// Collective-aware atomic AdamW step (D15B): stages all local candidates, checks
    /// `all_ranks_valid`, and publishes weights, moments, and `step_t` only if local staging AND
    /// all remote peers succeeded.
    pub fn step_with_collective_gate(
        &mut self,
        params: &mut [ShardedParamGrad],
        lr: f64,
        all_ranks_valid: bool,
        checkpoint_generation: u64,
    ) -> CoreResult<AdamWStepCommitReceipt> {
        self.config.validate()?;
        let next_step = self
            .step_t
            .checked_add(1)
            .ok_or(CoreError::NumericalFault("AdamW step_t u64 overflow"))?;

        let mut seen_ids = BTreeSet::new();
        let mut staged = Vec::with_capacity(params.len());
        for p in params.iter() {
            if !seen_ids.insert(p.param_id) {
                return Err(CoreError::InvalidLayout(
                    "AdamW duplicate ParamId in step input",
                ));
            }
            let prev = self.states.get(&p.param_id);
            let cand = compute_adamw_param_candidate(
                &self.config,
                p.param_id,
                &p.master_weights,
                &p.grads,
                prev,
                next_step,
                lr,
                p.weight_decay,
            )?;
            staged.push(cand);
        }

        if !all_ranks_valid {
            return Ok(AdamWStepCommitReceipt {
                committed: false,
                step_t: self.step_t,
                checkpoint_generation,
                updated_param_count: 0,
                rejection_reason: Some("collective_rank_invalid_abort".to_string()),
            });
        }

        // All local & collective gates passed: atomically publish weights, moments, and step_t.
        self.step_t = next_step;
        for (p, upd) in params.iter_mut().zip(staged) {
            p.master_weights = upd.next_weights;
            self.states.insert(upd.param_id, upd.next_moments);
        }

        Ok(AdamWStepCommitReceipt {
            committed: true,
            step_t: self.step_t,
            checkpoint_generation,
            updated_param_count: params.len(),
            rejection_reason: None,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod d15_tests {
    use super::*;
    use tensvode_optimizer_core::SHARD_AXIS_REPLICATED;

    fn mk_param(id: u32, w: Vec<f32>, g: Vec<f32>, wd: bool) -> ShardedParamGrad {
        ShardedParamGrad {
            param_id: ParamId(id),
            master_weights: w,
            grads: g,
            weight_decay: wd,
            shard_groups: SHARD_AXIS_REPLICATED,
        }
    }

    #[test]
    fn d15_step1_closed_form_last_param_1e20_atomic_rollback_and_collective_abort() {
        // 1. Closed-form step 1 with zero moments, weight_decay=0, eps=0-limit:
        //    w1 = w0 - lr * g / (|g| + eps)
        let cfg = AdamWConfig {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.0,
        };
        let mut opt = AdamWOptimizer::new(cfg.clone());
        let mut p_ok = vec![mk_param(1, vec![1.0, -2.0], vec![0.5, -0.25], false)];
        opt.step(&mut p_ok, 0.1).unwrap();
        assert_eq!(opt.step_t, 1);
        assert!((p_ok[0].master_weights[0] - 0.9).abs() < 1e-6);
        assert!((p_ok[0].master_weights[1] - (-1.9)).abs() < 1e-6);

        // 2. Last parameter has finite gradient 1e20 -> v = (1-b2)*1e40 overflows f32::MAX!
        //    MUST abort atomically: param 1 weights/moments AND step_t remain bit-for-bit untouched!
        let snap_opt = opt.clone();
        let mut two_params = vec![
            mk_param(1, p_ok[0].master_weights.clone(), vec![0.25, 0.25], false),
            mk_param(2, vec![3.0], vec![1e20_f32], false),
        ];
        let snap_w0 = two_params[0].master_weights.clone();
        let snap_w1 = two_params[1].master_weights.clone();
        assert!(opt.step(&mut two_params, 0.1).is_err());
        assert_eq!(opt.step_t, snap_opt.step_t);
        assert_eq!(opt.states, snap_opt.states);
        assert_eq!(two_params[0].master_weights, snap_w0);
        assert_eq!(two_params[1].master_weights, snap_w1);

        // 3. Historical moment length mismatch rejected before any mutation
        opt.states.insert(
            ParamId(99),
            AdamWMoments {
                m: vec![0.0; 3],
                v: vec![0.0; 3],
            },
        );
        let mut bad_len = vec![mk_param(99, vec![1.0, 2.0], vec![0.1, 0.1], false)];
        assert!(opt.step(&mut bad_len, 0.1).is_err());
        assert_eq!(opt.step_t, 1);

        // 4. Multi-rank single-node overflow (`all_ranks_valid == false`) commits NOTHING
        let mut clean_p = vec![mk_param(1, snap_w0.clone(), vec![0.1, 0.1], false)];
        let rec = opt
            .step_with_collective_gate(&mut clean_p, 0.1, false, 7)
            .unwrap();
        assert!(!rec.committed);
        assert_eq!(opt.step_t, 1);
        assert_eq!(clean_p[0].master_weights, snap_w0);

        // 5. Step overflow u64::MAX rejected cleanly (no wraparound)
        let mut ovf_opt = AdamWOptimizer::new(cfg);
        ovf_opt.step_t = u64::MAX;
        assert!(ovf_opt.step(&mut clean_p, 0.1).is_err());
    }
}
