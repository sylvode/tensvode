//! `tensvode-optimizer-quant` — 8-bit blockwise dynamic quantized AdamW moment state
//! cutting optimizer memory footprint by ~75% for single-workstation finetuning (`Q38`).
//!
//! Enforces strict fail-closed invariants:
//! - Equal moment/parameter/gradient lengths (`QuantErrorCode::BlockGeometry`, exit 52; zero silent truncation).
//! - Strictly finite inputs/scales and non-negative variance `v[i] >= 0.0`
//!   (`QuantErrorCode::ScaleUnderflowOrNan`, exit 53).
//! - Explicit [`OptimizerStateDomainGuard`] rejecting weight/activation/KV domains
//!   (`QuantErrorCode::DomainMismatch`, exit 54).

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::ParamId;
use tensvode_optimizer_core::{
    OptimizerStepReport, ShardedParamGrad, StatefulOptimizer, all_grads_finite,
};

/// Quantization storage domain tag enforced by [`OptimizerStateDomainGuard`] (`Q38`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OptimizerQuantDomain {
    /// Model weight tensor domain (forbidden for optimizer moments).
    Weight,
    /// Dynamic activation tensor domain (forbidden for optimizer moments).
    Activation,
    /// KV-cache storage domain (forbidden for optimizer moments).
    KvCache,
    /// Optimizer first/second moment state domain — the ONLY domain accepted by `optimizer-quant`.
    OptimizerState,
}

impl OptimizerQuantDomain {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Activation => "activation",
            Self::KvCache => "kv_cache",
            Self::OptimizerState => "optimizer_state",
        }
    }

    /// Parses a domain label, rejecting unknown labels with [`QuantErrorCode::DomainMismatch`] (exit 54).
    pub fn parse(label: &str) -> CoreResult<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "weight" | "weights" => Ok(Self::Weight),
            "activation" | "activations" => Ok(Self::Activation),
            "kv" | "kv_cache" | "kvcache" => Ok(Self::KvCache),
            "optimizer" | "optimizer_state" | "optimizerstate" => Ok(Self::OptimizerState),
            other => Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "OptimizerQuantDomain::parse",
                format!("unknown quantization domain `{other}` for optimizer state"),
            )),
        }
    }
}

/// Explicit domain guard ensuring 8-bit moment quantizers operate strictly on
/// [`OptimizerQuantDomain::OptimizerState`] and fail closed with
/// [`QuantErrorCode::DomainMismatch`] (exit 54) for any non-optimizer domain (`Q38`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OptimizerStateDomainGuard {
    domain: OptimizerQuantDomain,
}

impl Default for OptimizerStateDomainGuard {
    fn default() -> Self {
        Self {
            domain: OptimizerQuantDomain::OptimizerState,
        }
    }
}

impl OptimizerStateDomainGuard {
    /// Constructs a validated domain guard, rejecting any non-optimizer domain (exit 54).
    pub fn new(domain: OptimizerQuantDomain) -> CoreResult<Self> {
        let guard = Self { domain };
        guard.verify()?;
        Ok(guard)
    }

    /// Parses and validates a domain label, rejecting any non-optimizer domain (exit 54).
    pub fn from_label(label: &str) -> CoreResult<Self> {
        let domain = OptimizerQuantDomain::parse(label)?;
        Self::new(domain)
    }

    /// Returns the verified domain bound to this guard.
    #[must_use]
    pub const fn domain(self) -> OptimizerQuantDomain {
        self.domain
    }

    /// Verifies this guard targets [`OptimizerQuantDomain::OptimizerState`].
    pub fn verify(self) -> CoreResult<()> {
        if self.domain != OptimizerQuantDomain::OptimizerState {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "OptimizerStateDomainGuard::verify",
                format!(
                    "optimizer moment quantizer requires domain `optimizer_state`, got `{}`",
                    self.domain.as_str()
                ),
            ));
        }
        Ok(())
    }

    /// Validates an arbitrary domain tag against the optimizer-state contract.
    pub fn check_domain(domain: OptimizerQuantDomain) -> CoreResult<()> {
        Self::new(domain).map(|_| ())
    }
}

/// Single-block fail-closed INT8 vector quantizer (`[-127, 127]`, no reserved `-128`).
pub fn quantize_moment_int8(values: &[f32]) -> CoreResult<(f32, Vec<i8>)> {
    let mut max_abs = 0.0_f32;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "quantize_moment_int8",
                format!("non-finite moment value at index {idx}: {v}"),
            ));
        }
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 {
        return Ok((1.0, vec![0_i8; values.len()]));
    }
    let scale = max_abs / 127.0;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "quantize_moment_int8",
            format!("non-zero moment block max_abs={max_abs} underflowed INT8 scale to {scale}"),
        ));
    }
    let q = values
        .iter()
        .map(|&v| (v / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    Ok((scale, q))
}

/// Blockwise 8-bit quantized first & second moments:
/// - `exp_avg` (signed): symmetric INT8 `[-127, 127]` with per-block FP32 max-abs scale.
/// - `exp_avg_sq` (strictly non-negative `v >= 0`): UINT8 `[0, 255]` on square-root domain `sqrt(v)`.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockwiseQuantMomentPair {
    pub block_size: usize,
    pub len: usize,
    pub m_scales: Vec<f32>,
    pub m_quants: Vec<i8>,
    pub v_sqrt_scales: Vec<f32>,
    pub v_sqrt_quants: Vec<u8>,
    domain_guard: OptimizerStateDomainGuard,
}

impl BlockwiseQuantMomentPair {
    /// Allocates a zero-initialized quantized moment pair for `len` elements and positive `block_size`.
    pub fn zeros(len: usize, block_size: usize) -> CoreResult<Self> {
        if block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BlockwiseQuantMomentPair::zeros",
                "block_size must be >= 1",
            ));
        }
        let num_blocks = len.div_ceil(block_size);
        Ok(Self {
            block_size,
            len,
            m_scales: vec![0.0_f32; num_blocks],
            m_quants: vec![0_i8; len],
            v_sqrt_scales: vec![0.0_f32; num_blocks],
            v_sqrt_quants: vec![0_u8; len],
            domain_guard: OptimizerStateDomainGuard::default(),
        })
    }

    /// Returns the verified [`OptimizerStateDomainGuard`] bound to this moment pair.
    #[must_use]
    pub const fn domain_guard(&self) -> OptimizerStateDomainGuard {
        self.domain_guard
    }

    /// Compresses FP32 `(m, v)` moments in [`OptimizerQuantDomain::OptimizerState`].
    ///
    /// Strictly enforces `m.len() == v.len()`, `block_size >= 1`, finiteness of all values/scales,
    /// and non-negative second-moment variance `v[i] >= 0.0`.
    pub fn compress_from_f32(m: &[f32], v: &[f32], block_size: usize) -> CoreResult<Self> {
        Self::compress_from_f32_with_domain(m, v, block_size, OptimizerQuantDomain::OptimizerState)
    }

    /// Compresses FP32 `(m, v)` moments after verifying `domain` via [`OptimizerStateDomainGuard`].
    pub fn compress_from_f32_with_domain(
        m: &[f32],
        v: &[f32],
        block_size: usize,
        domain: OptimizerQuantDomain,
    ) -> CoreResult<Self> {
        let domain_guard = OptimizerStateDomainGuard::new(domain)?;
        if block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BlockwiseQuantMomentPair::compress_from_f32",
                "block_size must be >= 1",
            ));
        }
        if m.len() != v.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BlockwiseQuantMomentPair::compress_from_f32",
                format!(
                    "moment length mismatch: m.len()={} != v.len()={}",
                    m.len(),
                    v.len()
                ),
            ));
        }
        let len = m.len();
        for i in 0..len {
            if !m[i].is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "BlockwiseQuantMomentPair::compress_from_f32",
                    format!("non-finite first moment m[{i}]={}", m[i]),
                ));
            }
            if !v[i].is_finite() || v[i] < 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "BlockwiseQuantMomentPair::compress_from_f32",
                    format!(
                        "invalid second moment variance v[{i}]={} (must be finite and >= 0.0)",
                        v[i]
                    ),
                ));
            }
        }

        let mut out = Self::zeros(len, block_size)?;
        out.domain_guard = domain_guard;

        for (b_idx, start) in (0..len).step_by(block_size).enumerate() {
            let end = (start + block_size).min(len);
            let mut max_m = 0.0_f32;
            let mut max_v_sqrt = 0.0_f32;
            for i in start..end {
                max_m = max_m.max(m[i].abs());
                let vs = v[i].sqrt();
                if !vs.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "BlockwiseQuantMomentPair::compress_from_f32",
                        format!("non-finite sqrt(v[{i}])"),
                    ));
                }
                max_v_sqrt = max_v_sqrt.max(vs);
            }

            let m_scale = if max_m > 0.0 {
                let s = max_m / 127.0;
                if !s.is_finite() || s <= 0.0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "BlockwiseQuantMomentPair::compress_from_f32",
                        format!("block {b_idx} m_scale underflow/non-finite for max_m={max_m}"),
                    ));
                }
                s
            } else {
                0.0
            };
            out.m_scales[b_idx] = m_scale;

            let v_scale = if max_v_sqrt > 0.0 {
                let s = max_v_sqrt / 255.0;
                if !s.is_finite() || s <= 0.0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "BlockwiseQuantMomentPair::compress_from_f32",
                        format!(
                            "block {b_idx} v_sqrt_scale underflow/non-finite for max_v_sqrt={max_v_sqrt}"
                        ),
                    ));
                }
                s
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
                    (v[i].sqrt() / v_scale).round().clamp(0.0, 255.0) as u8
                } else {
                    0
                };
            }
        }
        Ok(out)
    }

    /// Validates internal block geometry, symmetric INT8 bounds, scale finiteness, and domain guard.
    pub fn validate(&self) -> CoreResult<()> {
        self.domain_guard.verify()?;
        if self.block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BlockwiseQuantMomentPair::validate",
                "block_size must be >= 1",
            ));
        }
        let expected_blocks = self.len.div_ceil(self.block_size);
        if self.m_quants.len() != self.len
            || self.v_sqrt_quants.len() != self.len
            || self.m_scales.len() != expected_blocks
            || self.v_sqrt_scales.len() != expected_blocks
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BlockwiseQuantMomentPair::validate",
                format!(
                    "moment geometry mismatch: len={} m_quants={} v_quants={} m_scales={} v_scales={} expected_blocks={expected_blocks}",
                    self.len,
                    self.m_quants.len(),
                    self.v_sqrt_quants.len(),
                    self.m_scales.len(),
                    self.v_sqrt_scales.len()
                ),
            ));
        }
        for (idx, &q) in self.m_quants.iter().enumerate() {
            if q == i8::MIN {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "BlockwiseQuantMomentPair::validate",
                    format!("reserved symmetric INT8 code -128 at m_quants[{idx}]"),
                ));
            }
        }
        for (b_idx, &ms) in self.m_scales.iter().enumerate() {
            if !ms.is_finite() || ms < 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "BlockwiseQuantMomentPair::validate",
                    format!("invalid m_scales[{b_idx}]={ms}"),
                ));
            }
        }
        for (b_idx, &vs) in self.v_sqrt_scales.iter().enumerate() {
            if !vs.is_finite() || vs < 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "BlockwiseQuantMomentPair::validate",
                    format!("invalid v_sqrt_scales[{b_idx}]={vs}"),
                ));
            }
        }
        Ok(())
    }

    /// Enforces `m.len() == v.len() == param_len == grad_len` (`QuantErrorCode::BlockGeometry`, exit 52).
    pub fn validate_against_param(&self, param_len: usize, grad_len: usize) -> CoreResult<()> {
        self.validate()?;
        if self.len != param_len || self.len != grad_len {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "BlockwiseQuantMomentPair::validate_against_param",
                format!(
                    "length mismatch: moment len={} vs param_len={param_len}, grad_len={grad_len}",
                    self.len
                ),
            ));
        }
        Ok(())
    }

    /// Decompresses this validated moment pair back to FP32 `(m, v)` with `v[i] >= 0.0`.
    pub fn decompress_to_f32(&self) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        self.validate()?;
        let mut m = vec![0.0_f32; self.len];
        let mut v = vec![0.0_f32; self.len];
        for (b_idx, start) in (0..self.len).step_by(self.block_size).enumerate() {
            let end = (start + self.block_size).min(self.len);
            let ms = self.m_scales[b_idx];
            let vs = self.v_sqrt_scales[b_idx];
            for i in start..end {
                let mi = f32::from(self.m_quants[i]) * ms;
                let vsq = f32::from(self.v_sqrt_quants[i]) * vs;
                let vi = vsq * vsq;
                if !mi.is_finite() || !vi.is_finite() || vi < 0.0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "BlockwiseQuantMomentPair::decompress_to_f32",
                        format!("non-finite or negative decompressed moment at index {i}"),
                    ));
                }
                m[i] = mi;
                v[i] = vi;
            }
        }
        Ok((m, v))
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
    domain_guard: OptimizerStateDomainGuard,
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
            domain_guard: OptimizerStateDomainGuard::default(),
            states: BTreeMap::new(),
            step_count: 0,
        }
    }
}

impl AdamW8BitOptimizer {
    /// Constructs a new `AdamW8BitOptimizer` after validating `domain` via [`OptimizerStateDomainGuard`].
    pub fn with_domain(domain: OptimizerQuantDomain) -> CoreResult<Self> {
        let domain_guard = OptimizerStateDomainGuard::new(domain)?;
        Ok(Self {
            domain_guard,
            ..Self::default()
        })
    }

    /// Returns the verified [`OptimizerStateDomainGuard`] bound to this optimizer.
    #[must_use]
    pub const fn domain_guard(&self) -> OptimizerStateDomainGuard {
        self.domain_guard
    }

    /// Returns the quantized moment pair stored for `param_id`, if initialized.
    #[must_use]
    pub fn state(&self, param_id: ParamId) -> Option<&BlockwiseQuantMomentPair> {
        self.states.get(&param_id)
    }

    /// Validates and installs a pre-existing quantized moment pair for `param_id`.
    pub fn insert_state(
        &mut self,
        param_id: ParamId,
        pair: BlockwiseQuantMomentPair,
    ) -> CoreResult<()> {
        self.domain_guard.verify()?;
        pair.validate()?;
        self.states.insert(param_id, pair);
        Ok(())
    }

    /// Executes an atomic guarded 8-bit AdamW step after explicitly checking `domain`, strict
    /// equal lengths (`m.len() == v.len() == params.len() == grads.len()`), and non-negative variance.
    pub fn step_guarded_with_domain(
        &mut self,
        params: &mut [ShardedParamGrad],
        lr: f64,
        global_vote_finite: bool,
        domain: OptimizerQuantDomain,
    ) -> CoreResult<OptimizerStepReport> {
        OptimizerStateDomainGuard::check_domain(domain)?;
        self.domain_guard.verify()?;
        if self.block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "AdamW8BitOptimizer::step_guarded",
                "optimizer block_size must be >= 1",
            ));
        }
        if !lr.is_finite() || lr < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "AdamW8BitOptimizer::step_guarded",
                format!("AdamW8Bit lr must be finite >= 0, got {lr}"),
            ));
        }
        if !self.beta1.is_finite()
            || !(0.0..1.0).contains(&self.beta1)
            || !self.beta2.is_finite()
            || !(0.0..1.0).contains(&self.beta2)
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "AdamW8BitOptimizer::step_guarded",
                "AdamW8Bit hyperparameters (beta1, beta2, eps, weight_decay) are out of valid finite range",
            ));
        }

        // Strict geometry check across ALL parameters and existing moment states BEFORE any mutation.
        for p in params.iter() {
            if p.master_weights.len() != p.grads.len() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "AdamW8BitOptimizer::step_guarded",
                    format!(
                        "param {:?} length mismatch: master_weights.len()={} != grads.len()={}",
                        p.param_id,
                        p.master_weights.len(),
                        p.grads.len()
                    ),
                ));
            }
            if let Some(existing) = self.states.get(&p.param_id) {
                existing.validate_against_param(p.master_weights.len(), p.grads.len())?;
            }
        }

        if !global_vote_finite || !all_grads_finite(params) {
            return Ok(OptimizerStepReport {
                committed: false,
                update_step: self.step_count,
                skipped_non_finite: true,
            });
        }

        let next_step = self.step_count.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "AdamW8BitOptimizer::step_guarded",
                "step_count u64 overflow",
            )
        })?;
        let step_exp = i32::try_from(next_step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.beta1.powi(step_exp);
        let bc2 = 1.0 - self.beta2.powi(step_exp);
        if !bc1.is_finite() || bc1 <= 0.0 || !bc2.is_finite() || bc2 <= 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "AdamW8BitOptimizer::step_guarded",
                "invalid bias-correction factor",
            ));
        }

        // Stage all updates before committing so any fault leaves params and states untouched.
        let mut staged: Vec<(Vec<f32>, BlockwiseQuantMomentPair)> =
            Vec::with_capacity(params.len());
        for p in params.iter() {
            let n = p.grads.len();
            let (mut m_f32, mut v_f32) = match self.states.get(&p.param_id) {
                Some(existing) => existing.decompress_to_f32()?,
                None => (vec![0.0_f32; n], vec![0.0_f32; n]),
            };
            if m_f32.len() != n || v_f32.len() != n {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "AdamW8BitOptimizer::step_guarded",
                    format!(
                        "decompressed moment length mismatch: m={} v={} expected={n}",
                        m_f32.len(),
                        v_f32.len()
                    ),
                ));
            }
            let mut next_weights = Vec::with_capacity(n);
            for i in 0..n {
                let g = f64::from(p.grads[i]);
                let m_new = self.beta1 * f64::from(m_f32[i]) + (1.0 - self.beta1) * g;
                let v_new = self.beta2 * f64::from(v_f32[i]) + (1.0 - self.beta2) * g * g;
                let m_next = m_new as f32;
                let v_next = v_new as f32;
                if !m_next.is_finite() || !v_next.is_finite() || v_next < 0.0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "AdamW8BitOptimizer::step_guarded",
                        format!(
                            "non-finite or negative updated moment at param {:?}[{i}]",
                            p.param_id
                        ),
                    ));
                }
                m_f32[i] = m_next;
                v_f32[i] = v_next;

                let m_hat = m_new / bc1;
                let v_hat = v_new / bc2;
                let w = f64::from(p.master_weights[i]);
                let w_dec = if p.weight_decay {
                    w * (1.0 - lr * self.weight_decay)
                } else {
                    w
                };
                let w_new = (w_dec - lr * m_hat / (v_hat.sqrt() + self.eps)) as f32;
                if !w_new.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "AdamW8BitOptimizer::step_guarded",
                        format!("non-finite weight update at param {:?}[{i}]", p.param_id),
                    ));
                }
                next_weights.push(w_new);
            }
            let next_pair = BlockwiseQuantMomentPair::compress_from_f32_with_domain(
                &m_f32,
                &v_f32,
                self.block_size,
                domain,
            )?;
            staged.push((next_weights, next_pair));
        }

        // Atomic commit after all checks and compressions succeed.
        for (p, (next_weights, next_pair)) in params.iter_mut().zip(staged) {
            p.master_weights = next_weights;
            self.states.insert(p.param_id, next_pair);
        }
        self.step_count = next_step;
        Ok(OptimizerStepReport {
            committed: true,
            update_step: self.step_count,
            skipped_non_finite: false,
        })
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
        self.step_guarded_with_domain(params, lr, global_vote_finite, self.domain_guard.domain())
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
        let q_bytes = opt8.state(ParamId(0)).unwrap().memory_bytes();
        let fp32_bytes = n * 8;
        assert!(
            q_bytes * 3 < fp32_bytes,
            "q_bytes={q_bytes} vs fp32={fp32_bytes}"
        );
    }

    #[test]
    fn t_q38_opt_pos() {
        // 1. Deterministic 8-bit moment roundtrip with OptimizerStateDomainGuard.
        let guard = OptimizerStateDomainGuard::from_label("optimizer_state").unwrap();
        assert_eq!(guard.domain(), OptimizerQuantDomain::OptimizerState);
        guard.verify().unwrap();

        let n = 192_usize;
        let m: Vec<f32> = (0..n).map(|i| ((i as f32) - 96.0) * 0.005).collect();
        let v: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as f32) - 96.0) * 0.005;
                x * x
            })
            .collect();

        let pair_a = BlockwiseQuantMomentPair::compress_from_f32(&m, &v, 64).unwrap();
        let pair_b = BlockwiseQuantMomentPair::compress_from_f32_with_domain(
            &m,
            &v,
            64,
            OptimizerQuantDomain::OptimizerState,
        )
        .unwrap();
        assert_eq!(pair_a, pair_b);
        assert_eq!(pair_a.domain_guard(), guard);
        pair_a.validate_against_param(n, n).unwrap();

        let (m_dec, v_dec) = pair_a.decompress_to_f32().unwrap();
        assert_eq!(m_dec.len(), n);
        assert_eq!(v_dec.len(), n);
        for i in 0..n {
            assert!(m_dec[i].is_finite());
            assert!(v_dec[i].is_finite() && v_dec[i] >= 0.0);
            assert!(
                (m_dec[i] - m[i]).abs() < 5e-3,
                "m roundtrip error too large at {i}: {} vs {}",
                m_dec[i],
                m[i]
            );
            assert!(
                (v_dec[i] - v[i]).abs() < 5e-3,
                "v roundtrip error too large at {i}: {} vs {}",
                v_dec[i],
                v[i]
            );
        }

        // 2. Step parity against exact FP32 AdamW reference trajectory + unanimous non-finite skip.
        let init_w: Vec<f32> = (0..n).map(|i| ((i as f32) - 96.0) * 0.01).collect();
        let grads: Vec<f32> = (0..n).map(|i| ((i as f32) - 48.0) * 0.015).collect();
        let mut p_q8 = vec![ShardedParamGrad {
            param_id: ParamId(7),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: true,
            master_weights: init_w.clone(),
            grads: grads.clone(),
        }];

        let mut opt8 =
            AdamW8BitOptimizer::with_domain(OptimizerQuantDomain::OptimizerState).unwrap();
        let mut opt8_repeat =
            AdamW8BitOptimizer::with_domain(OptimizerQuantDomain::OptimizerState).unwrap();
        let mut p_q8_repeat = p_q8.clone();
        let mut w_ref = init_w;
        let mut m_ref = vec![0.0_f64; n];
        let mut v_ref = vec![0.0_f64; n];
        let lr = 1e-2_f64;

        for step in 1_u64..=6 {
            let rep = opt8.step_guarded(&mut p_q8, lr, true).unwrap();
            let rep_r = opt8_repeat
                .step_guarded(&mut p_q8_repeat, lr, true)
                .unwrap();
            assert!(rep.committed);
            assert!(!rep.skipped_non_finite);
            assert_eq!(rep.update_step, step);
            assert_eq!(rep, rep_r);
            assert_eq!(p_q8[0].master_weights, p_q8_repeat[0].master_weights);
            assert_eq!(opt8.state(ParamId(7)), opt8_repeat.state(ParamId(7)));

            let bc1 = 1.0 - opt8.beta1.powi(step as i32);
            let bc2 = 1.0 - opt8.beta2.powi(step as i32);
            for i in 0..n {
                let g = f64::from(grads[i]);
                m_ref[i] = opt8.beta1 * m_ref[i] + (1.0 - opt8.beta1) * g;
                v_ref[i] = opt8.beta2 * v_ref[i] + (1.0 - opt8.beta2) * g * g;
                let w = f64::from(w_ref[i]) * (1.0 - lr * opt8.weight_decay);
                w_ref[i] =
                    (w - lr * (m_ref[i] / bc1) / ((v_ref[i] / bc2).sqrt() + opt8.eps)) as f32;
            }
            if step == 1 {
                let step1_max_diff = p_q8[0]
                    .master_weights
                    .iter()
                    .zip(w_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    step1_max_diff < 1e-6,
                    "step-1 AdamW8Bit must match FP32 reference exactly: max_diff={step1_max_diff}"
                );
            }
        }
        let max_diff = p_q8[0]
            .master_weights
            .iter()
            .zip(w_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let mean_diff = p_q8[0]
            .master_weights
            .iter()
            .zip(w_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (n as f32);
        assert!(
            max_diff < 1e-2 && mean_diff < 1e-3,
            "8-bit AdamW trajectory drifted from FP32 reference: max_diff={max_diff} mean_diff={mean_diff}"
        );

        // Non-finite vote skips step atomically without mutating weights or step counter.
        let snapshot_w = p_q8[0].master_weights.clone();
        let skip_rep = opt8.step_guarded(&mut p_q8, lr, false).unwrap();
        assert!(!skip_rep.committed);
        assert!(skip_rep.skipped_non_finite);
        assert_eq!(skip_rep.update_step, 6);
        assert_eq!(p_q8[0].master_weights, snapshot_w);
    }

    #[test]
    fn t_q38_opt_neg() {
        // 1. Unequal m/v lengths rejected with BlockGeometry (exit 52) — NO silent .min() truncation!
        let err_len = BlockwiseQuantMomentPair::compress_from_f32(
            &[0.1_f32, 0.2, 0.3],
            &[0.01_f32, 0.04],
            64,
        )
        .unwrap_err();
        assert_eq!(err_len.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(err_len.cli_exit_code(), 52);

        // Zero block_size rejected with BlockGeometry (exit 52).
        let err_bs = BlockwiseQuantMomentPair::compress_from_f32(&[0.1], &[0.01], 0).unwrap_err();
        assert_eq!(err_bs.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(err_bs.cli_exit_code(), 52);

        // 2. Negative variance v[i] < 0.0 rejected with ScaleUnderflowOrNan (exit 53).
        let err_neg_v =
            BlockwiseQuantMomentPair::compress_from_f32(&[0.1_f32, 0.2], &[0.01_f32, -1e-6], 64)
                .unwrap_err();
        assert_eq!(
            err_neg_v.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(err_neg_v.cli_exit_code(), 53);

        // 3. NaN / Inf in m or v rejected with ScaleUnderflowOrNan (exit 53).
        let err_nan_m =
            BlockwiseQuantMomentPair::compress_from_f32(&[f32::NAN, 0.2], &[0.01_f32, 0.04], 64)
                .unwrap_err();
        assert_eq!(
            err_nan_m.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(err_nan_m.cli_exit_code(), 53);

        let err_nan_v =
            BlockwiseQuantMomentPair::compress_from_f32(&[0.1_f32, 0.2], &[0.01_f32, f32::NAN], 64)
                .unwrap_err();
        assert_eq!(
            err_nan_v.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(err_nan_v.cli_exit_code(), 53);

        let err_inf_v = BlockwiseQuantMomentPair::compress_from_f32(
            &[0.1_f32, 0.2],
            &[f32::INFINITY, 0.04],
            64,
        )
        .unwrap_err();
        assert_eq!(
            err_inf_v.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(err_inf_v.cli_exit_code(), 53);

        // Subnormal non-zero m whose scale underflows to 0.0 rejected with ScaleUnderflowOrNan (exit 53).
        let err_underflow =
            BlockwiseQuantMomentPair::compress_from_f32(&[f32::from_bits(1)], &[0.0_f32], 64)
                .unwrap_err();
        assert_eq!(
            err_underflow.quant_code(),
            Some(QuantErrorCode::ScaleUnderflowOrNan)
        );
        assert_eq!(err_underflow.cli_exit_code(), 53);

        // 4. Wrong domains rejected by OptimizerStateDomainGuard and optimizer APIs with DomainMismatch (exit 54).
        for bad_dom in [
            OptimizerQuantDomain::Weight,
            OptimizerQuantDomain::Activation,
            OptimizerQuantDomain::KvCache,
        ] {
            let g_err = OptimizerStateDomainGuard::new(bad_dom).unwrap_err();
            assert_eq!(g_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
            assert_eq!(g_err.cli_exit_code(), 54);

            let c_err = BlockwiseQuantMomentPair::compress_from_f32_with_domain(
                &[0.1_f32],
                &[0.01_f32],
                64,
                bad_dom,
            )
            .unwrap_err();
            assert_eq!(c_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
            assert_eq!(c_err.cli_exit_code(), 54);

            let o_err = AdamW8BitOptimizer::with_domain(bad_dom).unwrap_err();
            assert_eq!(o_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
            assert_eq!(o_err.cli_exit_code(), 54);
        }
        assert_eq!(
            OptimizerStateDomainGuard::from_label("weight")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        assert_eq!(
            OptimizerStateDomainGuard::from_label("unknown_domain")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // 5. Equal-length enforcement inside step_guarded (params != grads AND existing moment != params).
        let mut opt = AdamW8BitOptimizer::default();
        let mut mismatch_pg = vec![ShardedParamGrad {
            param_id: ParamId(1),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: true,
            master_weights: vec![1.0, 2.0, 3.0],
            grads: vec![0.1, 0.2],
        }];
        let err_pg = opt.step_guarded(&mut mismatch_pg, 1e-2, true).unwrap_err();
        assert_eq!(err_pg.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(err_pg.cli_exit_code(), 52);

        // Existing state has len=4 while incoming param/grad has len=3 -> BlockGeometry (exit 52).
        let state4 = BlockwiseQuantMomentPair::zeros(4, 64).unwrap();
        opt.insert_state(ParamId(2), state4).unwrap();
        let mut mismatch_state = vec![ShardedParamGrad {
            param_id: ParamId(2),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: false,
            master_weights: vec![1.0, 2.0, 3.0],
            grads: vec![0.1, 0.2, 0.3],
        }];
        let err_st = opt
            .step_guarded(&mut mismatch_state, 1e-2, true)
            .unwrap_err();
        assert_eq!(err_st.quant_code(), Some(QuantErrorCode::BlockGeometry));
        assert_eq!(err_st.cli_exit_code(), 52);

        // step_guarded_with_domain rejects wrong domain with DomainMismatch (exit 54).
        let mut ok_param = vec![ShardedParamGrad {
            param_id: ParamId(3),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: false,
            master_weights: vec![1.0, 2.0],
            grads: vec![0.1, 0.2],
        }];
        let err_step_dom = opt
            .step_guarded_with_domain(&mut ok_param, 1e-2, true, OptimizerQuantDomain::KvCache)
            .unwrap_err();
        assert_eq!(
            err_step_dom.quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        assert_eq!(err_step_dom.cli_exit_code(), 54);
    }
}
