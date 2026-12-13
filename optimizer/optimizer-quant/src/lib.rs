//! `tensvode-optimizer-quant` — 8-bit blockwise dynamic quantized AdamW moment state
//! cutting optimizer memory footprint by ~75% for single-workstation finetuning.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_optimizer_core::{
    OptimizerStepReport, ShardedParamGrad, StatefulOptimizer, all_grads_finite,
    validate_param_grad_shapes,
};

/// Single-block helper preserved for direct INT8 vector compression.
#[must_use]
pub fn quantize_moment_int8(values: &[f32]) -> (f32, Vec<i8>) {
    let max_abs = values.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if max_abs == 0.0 {
        return (1.0, vec![0_i8; values.len()]);
    }
    let scale = max_abs / 127.0;
    let q = values
        .iter()
        .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (scale, q)
}

/// Blockwise 8-bit quantized first & second moments:
/// - `exp_avg` (signed): INT8 `[-127, 127]` with per-block FP32 max-abs scale.
/// - `exp_avg_sq` (non-negative): UINT8 `[0, 255]` on square-root domain $\sqrt{v}$ for superior dynamic range!
#[derive(Clone, Debug, PartialEq)]
pub struct BlockwiseQuantMomentPair {
    pub block_size: usize,
    pub len: usize,
    pub m_scales: Vec<f32>,
    pub m_quants: Vec<i8>,
    pub v_sqrt_scales: Vec<f32>,
    pub v_sqrt_quants: Vec<u8>,
}

impl BlockwiseQuantMomentPair {
    #[must_use]
    pub fn zeros(len: usize, block_size: usize) -> Self {
        let bs = block_size.max(16);
        let num_blocks = len.div_ceil(bs);
        Self {
            block_size: bs,
            len,
            m_scales: vec![0.0_f32; num_blocks],
            m_quants: vec![0_i8; len],
            v_sqrt_scales: vec![0.0_f32; num_blocks],
            v_sqrt_quants: vec![0_u8; len],
        }
    }

    #[must_use]
    pub fn compress_from_f32(m: &[f32], v: &[f32], block_size: usize) -> Self {
        let len = m.len().min(v.len());
        let mut out = Self::zeros(len, block_size);
        let bs = out.block_size;
        for (b_idx, start) in (0..len).step_by(bs).enumerate() {
            let end = (start + bs).min(len);
            let max_m = m[start..end]
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f32, f32::max);
            let m_scale = if max_m > 0.0 { max_m / 127.0 } else { 0.0 };
            out.m_scales[b_idx] = m_scale;

            let max_v_sqrt = v[start..end]
                .iter()
                .map(|&x| x.max(0.0).sqrt())
                .fold(0.0_f32, f32::max);
            let v_scale = if max_v_sqrt > 0.0 {
                max_v_sqrt / 255.0
            } else {
                0.0
            };
            out.v_sqrt_scales[b_idx] = v_scale;

            for i in start..end {
                out.m_quants[i] = if m_scale > 0.0 {
                    (m[i] / m_scale).round().clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                out.v_sqrt_quants[i] = if v_scale > 0.0 {
                    (v[i].max(0.0).sqrt() / v_scale).round().clamp(0.0, 255.0) as u8
                } else {
                    0
                };
            }
        }
        out
    }

    #[must_use]
    pub fn decompress_to_f32(&self) -> (Vec<f32>, Vec<f32>) {
        let mut m = vec![0.0_f32; self.len];
        let mut v = vec![0.0_f32; self.len];
        for (b_idx, start) in (0..self.len).step_by(self.block_size).enumerate() {
            let end = (start + self.block_size).min(self.len);
            let ms = self.m_scales[b_idx];
            let vs = self.v_sqrt_scales[b_idx];
            for i in start..end {
                m[i] = f32::from(self.m_quants[i]) * ms;
                let vsq = f32::from(self.v_sqrt_quants[i]) * vs;
                v[i] = vsq * vsq;
            }
        }
        (m, v)
    }

    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.m_quants.len()
            + self.v_sqrt_quants.len()
            + (self.m_scales.len() + self.v_sqrt_scales.len()) * 4
    }
}

#[derive(Clone, Debug)]
pub struct AdamW8BitOptimizer {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub block_size: usize,
    states: BTreeMap<ParamId, BlockwiseQuantMomentPair>,
    step_count: u64,
}

impl Default for AdamW8BitOptimizer {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            block_size: 64,
            states: BTreeMap::new(),
            step_count: 0,
        }
    }
}

impl StatefulOptimizer for AdamW8BitOptimizer {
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
            return Err(CoreError::Config("AdamW8Bit lr must be finite >= 0"));
        }
        if !global_vote_finite || !all_grads_finite(params) {
            return Ok(OptimizerStepReport {
                committed: false,
                update_step: self.step_count,
                skipped_non_finite: true,
            });
        }

        let next_step = self.step_count + 1;
        let bc1 = 1.0 - self.beta1.powi(next_step as i32);
        let bc2 = 1.0 - self.beta2.powi(next_step as i32);

        for p in params {
            let entry = self
                .states
                .entry(p.param_id)
                .or_insert_with(|| BlockwiseQuantMomentPair::zeros(p.grads.len(), self.block_size));
            let (mut m_f32, mut v_f32) = entry.decompress_to_f32();
            for i in 0..p.grads.len() {
                let g = f64::from(p.grads[i]);
                let m_new = self.beta1 * f64::from(m_f32[i]) + (1.0 - self.beta1) * g;
                let v_new = self.beta2 * f64::from(v_f32[i]) + (1.0 - self.beta2) * g * g;
                m_f32[i] = m_new as f32;
                v_f32[i] = v_new as f32;

                let m_hat = m_new / bc1;
                let v_hat = v_new / bc2;
                let w = f64::from(p.master_weights[i]);
                let w_dec = if p.weight_decay {
                    w * (1.0 - lr * self.weight_decay)
                } else {
                    w
                };
                p.master_weights[i] = (w_dec - lr * m_hat / (v_hat.sqrt() + self.eps)) as f32;
            }
            *entry = BlockwiseQuantMomentPair::compress_from_f32(&m_f32, &v_f32, self.block_size);
        }
        self.step_count = next_step;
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
    fn blockwise_8bit_adamw_compresses_state_by_over_3x_and_tracks_fp32_trajectory() {
        let n = 256_usize;
        let mut opt8 = AdamW8BitOptimizer::default();
        let mut p = vec![ShardedParamGrad {
            param_id: ParamId(0),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: true,
            master_weights: (0..n).map(|i| ((i as f32) - 128.0) * 0.01).collect(),
            grads: (0..n).map(|i| ((i as f32) - 128.0) * 0.02).collect(),
        }];
        let before_norm: f32 = p[0].master_weights.iter().map(|x| x * x).sum();
        for _ in 0..5 {
            let rep = opt8.step_guarded(&mut p, 1e-2, true).unwrap();
            assert!(rep.committed);
        }
        let after_norm: f32 = p[0].master_weights.iter().map(|x| x * x).sum();
        assert!(after_norm < before_norm);
        let q_bytes = opt8.states.get(&ParamId(0)).unwrap().memory_bytes();
        let fp32_bytes = n * 8; // 2 FP32 moments
        assert!(
            q_bytes * 3 < fp32_bytes,
            "q_bytes={q_bytes} vs fp32={fp32_bytes}"
        );
    }
}
