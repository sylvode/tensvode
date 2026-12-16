// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! `tensvode-model-moe` — Sparse Top-K Mixture-of-Experts router, always-active shared expert,
//! grouped expert token dispatch, and Switch load-balancing auxiliary loss.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ffn::SwiGluFfn;
use tensvode_model_linear::LinearLayer;

mod q4_subset;
pub mod quant_layout;
pub mod selector;
pub mod supernet_init;
pub mod supernet_moe;
pub mod surgery_map;
pub use q4_subset::Q4Subset;
pub use quant_layout::{
    ChannelNarrowMode, ExpertActivationKind, NarrowedExpertPayload, QuantLayoutId,
    decode_gguf_q4_0_split, deserialize_tv_q4_0_blocks, encode_gguf_q4_0_split,
    narrow_expert_channels, serialize_tv_q4_0_blocks, transcode_q4_0_gguf_to_tv,
    transcode_q4_0_tv_to_gguf, transfer_quant_payload,
};
pub use selector::{
    ExpertSelectionInputs, SelectionConstraints, SelectionResult, SelectionStrategy,
    select_retain_set,
};
pub use supernet_init::{
    DomainEvidenceCell, ExpertGroupPrior, ExpertInteractionEdge, InheritedSlotWeight, InitMode,
    InitializedExpertSlot, SlotProvenance, SupernetInitConstraints, SupernetInitResult,
    SupernetInitializer,
};
pub use supernet_moe::{
    ExpertRouteTraceEntry, SupernetActivation, SupernetExpert, SupernetForwardOutput,
    SupernetMoeLayer, SupernetRouteTrace, SupernetStateRole, SupernetStateScope,
};
pub use surgery_map::{
    DS41_SQRT_SOFTPLUS_DEFAULT_SCALE, DS41_SQRT_SOFTPLUS_EPS, SurgeryMap, TieBreakPolicy,
    route_masked_sigmoid_bias, route_masked_softmax_first, route_masked_sqrtsoftplus_bias,
    route_physical_sigmoid_bias, route_physical_softmax_first, route_physical_sqrtsoftplus_bias,
    simulate_illegal_post_topk_pruning, verify_pre_selection_route_contract,
};

pub type TokenExpertRoutes = Vec<Vec<(usize, f32)>>;

#[derive(Clone, Debug)]
pub struct TopKMoeRouter {
    pub gate: LinearLayer,
    pub top_k: usize,
}

impl TopKMoeRouter {
    pub fn route(
        &self,
        x: &[f32],
        rows: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<TokenExpertRoutes> {
        let (routes, _) = self.route_with_aux_loss(x, rows, backend, ctx)?;
        Ok(routes)
    }

    /// Computes normalized Top-K expert assignments per token AND the Switch Transformer load-balancing
    /// auxiliary loss `L_aux = E * sum_{e=0..E-1} f_e * P_e` (`== 1.0` under uniform balanced routing).
    pub fn route_with_aux_loss(
        &self,
        x: &[f32],
        rows: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<(TokenExpertRoutes, f32)> {
        if rows == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let logits = self.gate.forward(x, rows, None, backend, ctx)?;
        let n_exp = self.gate.out_features;
        if n_exp == 0 {
            return Err(CoreError::Config("TopKMoeRouter requires >= 1 expert"));
        }
        let k = self.top_k.min(n_exp).max(1);
        let mut routes = Vec::with_capacity(rows);
        let mut assign_counts = vec![0_usize; n_exp];
        let mut prob_mass = vec![0.0_f64; n_exp];

        for r in 0..rows {
            let row = &logits[r * n_exp..(r + 1) * n_exp];
            let row_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let full_exps: Vec<f64> = row.iter().map(|&v| f64::from(v - row_max).exp()).collect();
            let full_sum: f64 = full_exps.iter().sum();
            for (e, &ev) in full_exps.iter().enumerate() {
                prob_mass[e] += ev / full_sum;
            }

            let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            // Deterministic tie-breaking by lowest expert ID when logits tie!
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(k);
            let max_v = pairs[0].1;
            let sum: f32 = pairs.iter().map(|(_, v)| (v - max_v).exp()).sum();
            for item in &mut pairs {
                item.1 = (item.1 - max_v).exp() / sum;
                assign_counts[item.0] += 1;
            }
            routes.push(pairs);
        }

        let total_assignments = (rows * k) as f64;
        let rows_f = rows as f64;
        let mut aux = 0.0_f64;
        for e in 0..n_exp {
            let f_e = (assign_counts[e] as f64) / total_assignments;
            let p_e = prob_mass[e] / rows_f;
            aux += f_e * p_e;
        }
        Ok((routes, (aux * (n_exp as f64)) as f32))
    }
}

/// Complete Sparse Mixture-of-Experts FFN layer grouping tokens per expert for batched GEMM dispatch
/// and combining with an optional always-active `shared_expert` (DeepSeekMoE / Qwen-MoE style).
#[derive(Clone, Debug)]
pub struct SparseMoeLayer {
    pub router: TopKMoeRouter,
    pub experts: Vec<SwiGluFfn>,
    pub shared_expert: Option<SwiGluFfn>,
    pub hidden_dim: usize,
}

impl SparseMoeLayer {
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<(Vec<f32>, f32)> {
        if x.len() != rows.saturating_mul(self.hidden_dim)
            || self.experts.len() != self.router.gate.out_features
        {
            return Err(CoreError::InvalidLayout(
                "SparseMoeLayer input or expert count mismatch",
            ));
        }
        let (routes, aux_loss) = self.router.route_with_aux_loss(x, rows, backend, ctx)?;
        let mut out = if let Some(shared) = &self.shared_expert {
            shared.forward(x, rows, backend, ctx)?
        } else {
            vec![0.0_f32; x.len()]
        };

        // Group token indices per expert so each active expert executes a single packed GEMM call!
        let mut expert_buckets: TokenExpertRoutes = vec![Vec::new(); self.experts.len()];
        for (tok_idx, choices) in routes.iter().enumerate() {
            for &(exp_id, weight) in choices {
                expert_buckets[exp_id].push((tok_idx, weight));
            }
        }

        for (exp_id, bucket) in expert_buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut packed_in = Vec::with_capacity(bucket.len() * self.hidden_dim);
            for &(tok_idx, _) in bucket {
                let s = tok_idx * self.hidden_dim;
                packed_in.extend_from_slice(&x[s..s + self.hidden_dim]);
            }
            let exp_out = self.experts[exp_id].forward(&packed_in, bucket.len(), backend, ctx)?;
            for (local_i, &(tok_idx, weight)) in bucket.iter().enumerate() {
                let dst = &mut out[tok_idx * self.hidden_dim..(tok_idx + 1) * self.hidden_dim];
                let src = &exp_out[local_i * self.hidden_dim..(local_i + 1) * self.hidden_dim];
                for (d, &sv) in dst.iter_mut().zip(src.iter()) {
                    *d = sv.mul_add(weight, *d);
                }
            }
        }
        Ok((out, aux_loss))
    }
}

/// Number of weights packed into each Q4_0 quantization block.
pub const Q4_0_BLOCK_SIZE: usize = 32;
/// Serialized byte footprint of one Q4_0 block (`2` bytes FP16 scale + `16` bytes packed 4-bit nibbles).
pub const Q4_0_BLOCK_BYTES: usize = 18;

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

pub(crate) fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        let nan_payload = if frac != 0 {
            0x0200 | ((frac >> 13) as u16)
        } else {
            0
        };
        return sign | 0x7C00 | nan_payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let mant = frac | 0x0080_0000;
        let shift = ((-14 - unbiased) as u32) + 13;
        let round_bit = 1_u32 << (shift - 1);
        let sub = (mant + round_bit) >> shift;
        return sign | (sub as u16);
    }

    let mut f16_exp = ((unbiased + 15) as u32) << 10;
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        f16_exp += 0x0400;
        if f16_exp >= 0x7C00 {
            return sign | 0x7C00;
        }
        return sign | (f16_exp as u16);
    }
    sign | (f16_exp as u16) | ((rounded >> 13) as u16)
}

pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let val = (frac as f32) * 2.0_f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// One 32-weight Q4_0 block: 18 bytes total (`scale_f16` + 16 nibble-packed bytes).
/// Low nibble of `qs[j]` stores element `2 * j`, high nibble stores element `2 * j + 1`,
/// each stored as unsigned `q + 8` in `0..=15` (representing signed `-8..=7`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4_0Block {
    pub scale_f16: u16,
    pub qs: [u8; 16],
}

impl Q4_0Block {
    pub fn quantize(values: &[f32]) -> Self {
        let mut max_abs = 0.0_f32;
        for &v in values.iter().take(Q4_0_BLOCK_SIZE) {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let scale_f32 = max_abs / 7.0_f32;
        let scale_f16 = f32_to_f16_bits(scale_f32);
        let eff_scale = f16_bits_to_f32(scale_f16);
        let inv_scale = if eff_scale > 0.0_f32 {
            1.0_f32 / eff_scale
        } else {
            0.0_f32
        };

        let mut qs = [0_u8; 16];
        for (j, byte) in qs.iter_mut().enumerate() {
            let v0 = values.get(2 * j).copied().unwrap_or(0.0_f32);
            let v1 = values.get(2 * j + 1).copied().unwrap_or(0.0_f32);
            let q0 = (v0 * inv_scale).round().clamp(-8.0_f32, 7.0_f32) as i8;
            let q1 = (v1 * inv_scale).round().clamp(-8.0_f32, 7.0_f32) as i8;
            let u0 = (q0 + 8) as u8;
            let u1 = (q1 + 8) as u8;
            *byte = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
        }
        Self { scale_f16, qs }
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        f16_bits_to_f32(self.scale_f16)
    }

    pub fn dequantize_into(&self, dst: &mut [f32]) {
        let scale = self.scale();
        let limit = dst.len().min(Q4_0_BLOCK_SIZE);
        for (j, &byte) in self.qs.iter().enumerate() {
            let idx0 = 2 * j;
            if idx0 >= limit {
                break;
            }
            let q0 = ((byte & 0x0F) as i8) - 8;
            dst[idx0] = f32::from(q0) * scale;
            let idx1 = idx0 + 1;
            if idx1 < limit {
                let q1 = (((byte >> 4) & 0x0F) as i8) - 8;
                dst[idx1] = f32::from(q1) * scale;
            }
        }
    }

    #[inline]
    pub fn dot_f32(&self, x: &[f32]) -> f32 {
        let scale = self.scale();
        let limit = x.len().min(Q4_0_BLOCK_SIZE);
        let mut acc = 0.0_f32;
        for (j, &byte) in self.qs.iter().enumerate() {
            let idx0 = 2 * j;
            if idx0 >= limit {
                break;
            }
            let q0 = f32::from(((byte & 0x0F) as i8) - 8);
            acc = q0.mul_add(x[idx0], acc);
            let idx1 = idx0 + 1;
            if idx1 < limit {
                let q1 = f32::from((((byte >> 4) & 0x0F) as i8) - 8);
                acc = q1.mul_add(x[idx1], acc);
            }
        }
        acc * scale
    }
}

/// Row-major `[out_features, in_features]` matrix stored in 32-weight Q4_0 blocks.
#[derive(Clone, Debug)]
pub struct Q4_0Matrix {
    pub in_features: usize,
    pub out_features: usize,
    pub blocks: Vec<Q4_0Block>,
}

impl Q4_0Matrix {
    #[inline]
    pub const fn blocks_per_row(in_features: usize) -> usize {
        in_features.div_ceil(Q4_0_BLOCK_SIZE)
    }

    /// Quantizes a row-major `[out_features, in_features]` FP32 weight matrix into Q4_0 blocks.
    pub fn quantize_from_f32(
        weights: &[f32],
        out_features: usize,
        in_features: usize,
    ) -> CoreResult<Self> {
        if out_features == 0
            || in_features == 0
            || weights.len() != out_features.saturating_mul(in_features)
        {
            return Err(CoreError::InvalidLayout(
                "Q4_0Matrix::quantize_from_f32 dimension mismatch",
            ));
        }
        let bpr = Self::blocks_per_row(in_features);
        let mut blocks = Vec::with_capacity(out_features * bpr);
        for row in 0..out_features {
            let row_slice = &weights[row * in_features..(row + 1) * in_features];
            for b in 0..bpr {
                let start = b * Q4_0_BLOCK_SIZE;
                let end = (start + Q4_0_BLOCK_SIZE).min(in_features);
                blocks.push(Q4_0Block::quantize(&row_slice[start..end]));
            }
        }
        Ok(Self {
            in_features,
            out_features,
            blocks,
        })
    }

    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        let bpr = Self::blocks_per_row(self.in_features);
        let mut out = vec![0.0_f32; self.out_features * self.in_features];
        for row in 0..self.out_features {
            let row_dst = &mut out[row * self.in_features..(row + 1) * self.in_features];
            for b in 0..bpr {
                let start = b * Q4_0_BLOCK_SIZE;
                let end = (start + Q4_0_BLOCK_SIZE).min(self.in_features);
                self.blocks[row * bpr + b].dequantize_into(&mut row_dst[start..end]);
            }
        }
        out
    }

    pub fn matvec(&self, x: &[f32]) -> CoreResult<Vec<f32>> {
        let bpr = Self::blocks_per_row(self.in_features);
        if x.len() != self.in_features || self.blocks.len() != self.out_features * bpr {
            return Err(CoreError::InvalidLayout(
                "Q4_0Matrix::matvec dimension mismatch",
            ));
        }
        let mut out = vec![0.0_f32; self.out_features];
        for (row, dst) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            let row_blocks = &self.blocks[row * bpr..(row + 1) * bpr];
            for (b, block) in row_blocks.iter().enumerate() {
                let start = b * Q4_0_BLOCK_SIZE;
                let end = (start + Q4_0_BLOCK_SIZE).min(self.in_features);
                sum += block.dot_f32(&x[start..end]);
            }
            *dst = sum;
        }
        Ok(out)
    }

    #[inline]
    pub fn storage_bytes(&self) -> usize {
        self.blocks.len() * Q4_0_BLOCK_BYTES
    }
}

/// Quantized SwiGLU expert weights stored in 32-weight Q4_0 blocks for `gate`, `up`, and `down`
/// projections (~3.55x smaller than FP16).
#[derive(Clone, Debug)]
pub struct QuantizedQ4ExpertWeights {
    pub gate_proj: Q4_0Matrix,
    pub up_proj: Q4_0Matrix,
    pub down_proj: Q4_0Matrix,
}

impl QuantizedQ4ExpertWeights {
    pub fn quantize_from_f32(
        gate_weights: &[f32],
        up_weights: &[f32],
        down_weights: &[f32],
        hidden_dim: usize,
        intermediate_dim: usize,
    ) -> CoreResult<Self> {
        Ok(Self {
            gate_proj: Q4_0Matrix::quantize_from_f32(gate_weights, intermediate_dim, hidden_dim)?,
            up_proj: Q4_0Matrix::quantize_from_f32(up_weights, intermediate_dim, hidden_dim)?,
            down_proj: Q4_0Matrix::quantize_from_f32(down_weights, hidden_dim, intermediate_dim)?,
        })
    }

    pub fn forward_token(&self, x: &[f32]) -> CoreResult<Vec<f32>> {
        let gate = self.gate_proj.matvec(x)?;
        let up = self.up_proj.matvec(x)?;
        if gate.len() != up.len() {
            return Err(CoreError::InvalidLayout(
                "QuantizedQ4ExpertWeights gate/up dimension mismatch",
            ));
        }
        let act: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();
        self.down_proj.matvec(&act)
    }

    #[inline]
    pub fn storage_bytes(&self) -> usize {
        self.gate_proj.storage_bytes()
            + self.up_proj.storage_bytes()
            + self.down_proj.storage_bytes()
    }
}

pub(crate) fn dense_matvec(
    weights: &[f32],
    x: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_features];
    for (row, dst) in out.iter_mut().enumerate() {
        let w_row = &weights[row * in_features..(row + 1) * in_features];
        let mut acc = 0.0_f32;
        for (&w, &xi) in w_row.iter().zip(x.iter()) {
            acc = w.mul_add(xi, acc);
        }
        *dst = acc;
    }
    out
}

/// Sigmoid-gated shared SwiGLU expert matching `Qwen4-35B-A3B`.
#[derive(Clone, Debug)]
pub struct GatedSharedExpert {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    /// `[intermediate_dim, hidden_dim]` row-major.
    pub gate_proj: Vec<f32>,
    /// `[intermediate_dim, hidden_dim]` row-major.
    pub up_proj: Vec<f32>,
    /// `[hidden_dim, intermediate_dim]` row-major.
    pub down_proj: Vec<f32>,
    /// `[hidden_dim]` scalar sigmoid gate vector.
    pub shared_expert_gate: Vec<f32>,
}

impl GatedSharedExpert {
    pub fn forward_token(&self, x: &[f32]) -> CoreResult<Vec<f32>> {
        if self.hidden_dim == 0
            || self.intermediate_dim == 0
            || x.len() != self.hidden_dim
            || self.gate_proj.len() != self.intermediate_dim * self.hidden_dim
            || self.up_proj.len() != self.intermediate_dim * self.hidden_dim
            || self.down_proj.len() != self.hidden_dim * self.intermediate_dim
            || self.shared_expert_gate.len() != self.hidden_dim
        {
            return Err(CoreError::InvalidLayout(
                "GatedSharedExpert dimension mismatch",
            ));
        }

        let gate = dense_matvec(&self.gate_proj, x, self.intermediate_dim, self.hidden_dim);
        let up = dense_matvec(&self.up_proj, x, self.intermediate_dim, self.hidden_dim);
        let act: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| silu_f32(g) * u)
            .collect();
        let mut out = dense_matvec(
            &self.down_proj,
            &act,
            self.hidden_dim,
            self.intermediate_dim,
        );

        let mut gate_dot = 0.0_f32;
        for (&w, &xi) in self.shared_expert_gate.iter().zip(x.iter()) {
            gate_dot = w.mul_add(xi, gate_dot);
        }
        let scalar_gate = sigmoid_f32(gate_dot);
        for v in &mut out {
            *v *= scalar_gate;
        }
        Ok(out)
    }
}

/// Multi-stream Hyper-Connection residual mixing block (`hc_count = 4` by default) using dynamic
/// low-rank mixing weights combined with static residual/branch bases.
#[derive(Clone, Debug)]
pub struct HyperConnectionBlock {
    pub hc_count: usize,
    pub hidden_dim: usize,
    pub low_rank: usize,
    /// `[low_rank, hidden_dim]` bottleneck projection from normalized stream summary.
    pub down_proj: Vec<f32>,
    /// `[hc_count * hc_count, low_rank]` dynamic residual mixing matrix generator.
    pub alpha_proj: Vec<f32>,
    /// `[hc_count, low_rank]` dynamic branch injection weight generator.
    pub beta_proj: Vec<f32>,
    /// `[hc_count, low_rank]` dynamic sub-layer input aggregation weight generator.
    pub input_proj: Vec<f32>,
    /// `[hc_count * hc_count]` static residual mixing base matrix.
    pub static_alpha: Vec<f32>,
    /// `[hc_count]` static branch injection weights.
    pub static_beta: Vec<f32>,
    /// `[hc_count]` static input aggregation weights.
    pub static_input: Vec<f32>,
    pub dynamic_scale: f32,
}

impl HyperConnectionBlock {
    pub fn identity_initialized(
        hc_count: usize,
        hidden_dim: usize,
        low_rank: usize,
    ) -> CoreResult<Self> {
        if hc_count == 0 || hidden_dim == 0 || low_rank == 0 {
            return Err(CoreError::Config(
                "HyperConnectionBlock requires positive hc_count, hidden_dim, and low_rank",
            ));
        }
        let mut static_alpha = vec![0.0_f32; hc_count * hc_count];
        for i in 0..hc_count {
            static_alpha[i * hc_count + i] = 1.0_f32;
        }
        let inv_n = 1.0_f32 / (hc_count as f32);
        Ok(Self {
            hc_count,
            hidden_dim,
            low_rank,
            down_proj: vec![0.0_f32; low_rank * hidden_dim],
            alpha_proj: vec![0.0_f32; hc_count * hc_count * low_rank],
            beta_proj: vec![0.0_f32; hc_count * low_rank],
            input_proj: vec![0.0_f32; hc_count * low_rank],
            static_alpha,
            static_beta: vec![1.0_f32; hc_count],
            static_input: vec![inv_n; hc_count],
            dynamic_scale: 0.1_f32,
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.hc_count == 0
            || self.hidden_dim == 0
            || self.low_rank == 0
            || !self.dynamic_scale.is_finite()
        {
            return Err(CoreError::Config("invalid HyperConnectionBlock parameters"));
        }
        let n = self.hc_count;
        if self.down_proj.len() != self.low_rank * self.hidden_dim
            || self.alpha_proj.len() != n * n * self.low_rank
            || self.beta_proj.len() != n * self.low_rank
            || self.input_proj.len() != n * self.low_rank
            || self.static_alpha.len() != n * n
            || self.static_beta.len() != n
            || self.static_input.len() != n
        {
            return Err(CoreError::InvalidLayout(
                "HyperConnectionBlock weight dimension mismatch",
            ));
        }
        Ok(())
    }

    fn compute_low_rank_state(&self, streams: &[f32]) -> Vec<f32> {
        const EPS: f32 = 1e-6_f32;
        let inv_n = 1.0_f32 / (self.hc_count as f32);
        let mut mean = vec![0.0_f32; self.hidden_dim];
        for s in 0..self.hc_count {
            let row = &streams[s * self.hidden_dim..(s + 1) * self.hidden_dim];
            for (m, &v) in mean.iter_mut().zip(row.iter()) {
                *m += v * inv_n;
            }
        }
        let mut sq_sum = 0.0_f32;
        for &v in &mean {
            sq_sum = v.mul_add(v, sq_sum);
        }
        let inv_rms = 1.0_f32 / (sq_sum / (self.hidden_dim as f32) + EPS).sqrt();
        for v in &mut mean {
            *v *= inv_rms;
        }
        dense_matvec(&self.down_proj, &mean, self.low_rank, self.hidden_dim)
    }

    /// Aggregates `[hc_count, hidden_dim]` streams into a single `[hidden_dim]` sub-layer input.
    pub fn mix_input(&self, streams: &[f32]) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if streams.len() != self.hc_count * self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "HyperConnectionBlock::mix_input streams length mismatch",
            ));
        }
        let z = self.compute_low_rank_state(streams);
        let dyn_in = dense_matvec(&self.input_proj, &z, self.hc_count, self.low_rank);
        let mut x_in = vec![0.0_f32; self.hidden_dim];
        for s in 0..self.hc_count {
            let w = self.static_input[s] + self.dynamic_scale * dyn_in[s].tanh();
            let row = &streams[s * self.hidden_dim..(s + 1) * self.hidden_dim];
            for (dst, &v) in x_in.iter_mut().zip(row.iter()) {
                *dst = w.mul_add(v, *dst);
            }
        }
        Ok(x_in)
    }

    /// Mixes `[hc_count, hidden_dim]` residual streams with a `[hidden_dim]` branch output and
    /// returns updated `[hc_count, hidden_dim]` streams.
    pub fn mix_residual(&self, streams: &[f32], branch_out: &[f32]) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if streams.len() != self.hc_count * self.hidden_dim || branch_out.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "HyperConnectionBlock::mix_residual dimension mismatch",
            ));
        }
        let n = self.hc_count;
        let z = self.compute_low_rank_state(streams);
        let dyn_alpha = dense_matvec(&self.alpha_proj, &z, n * n, self.low_rank);
        let dyn_beta = dense_matvec(&self.beta_proj, &z, n, self.low_rank);

        let mut out = vec![0.0_f32; n * self.hidden_dim];
        for i in 0..n {
            let dst_row = &mut out[i * self.hidden_dim..(i + 1) * self.hidden_dim];
            for j in 0..n {
                let a_ij =
                    self.static_alpha[i * n + j] + self.dynamic_scale * dyn_alpha[i * n + j].tanh();
                let src_row = &streams[j * self.hidden_dim..(j + 1) * self.hidden_dim];
                for (d, &sv) in dst_row.iter_mut().zip(src_row.iter()) {
                    *d = a_ij.mul_add(sv, *d);
                }
            }
            let b_i = self.static_beta[i] + self.dynamic_scale * dyn_beta[i].tanh();
            for (d, &bv) in dst_row.iter_mut().zip(branch_out.iter()) {
                *d = b_i.mul_add(bv, *d);
            }
        }
        Ok(out)
    }
}

/// Sparse Top-K Q4_0 Mixture-of-Experts layer that reads only the `top_k` active quantized experts
/// per token and combines them with an optional sigmoid-gated shared expert.
#[derive(Clone, Debug)]
pub struct SparseQuantizedMoeLayer {
    /// `[num_experts, hidden_dim]` row-major router gate weights.
    pub router_weight: Vec<f32>,
    pub top_k: usize,
    pub experts: Vec<QuantizedQ4ExpertWeights>,
    pub shared_expert: Option<GatedSharedExpert>,
    pub hidden_dim: usize,
}

impl SparseQuantizedMoeLayer {
    /// Routes a single token `x` (`[hidden_dim]`), evaluates strictly the `top_k` selected Q4_0
    /// experts (plus optional `shared_expert`), and returns `(output, active_expert_ids)`.
    pub fn forward_token(&self, x: &[f32]) -> CoreResult<(Vec<f32>, Vec<usize>)> {
        self.forward_with_ids(x, None)
    }

    // Only Q4Subset supplies original IDs. Legacy callers retain the original route policy.
    fn forward_with_ids(
        &self,
        x: &[f32],
        source_ids: Option<&[usize]>,
    ) -> CoreResult<(Vec<f32>, Vec<usize>)> {
        let original_id = |slot: usize| source_ids.map_or(slot, |ids| ids[slot]);
        let num_experts = self.experts.len();
        if num_experts == 0 || self.hidden_dim == 0 || self.top_k == 0 {
            return Err(CoreError::Config(
                "SparseQuantizedMoeLayer requires >= 1 expert, hidden_dim > 0, and top_k > 0",
            ));
        }
        if x.len() != self.hidden_dim || self.router_weight.len() != num_experts * self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "SparseQuantizedMoeLayer input or router_weight dimension mismatch",
            ));
        }

        let logits = dense_matvec(&self.router_weight, x, num_experts, self.hidden_dim);
        if source_ids.is_some() {
            q4_subset::finite(&logits)?;
        }
        let k = self.top_k.min(num_experts);
        let mut pairs: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        pairs.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| original_id(a.0).cmp(&original_id(b.0)))
        });
        pairs.truncate(k);

        let max_logit = pairs[0].1;
        let exp_sum: f32 = pairs.iter().map(|(_, v)| (v - max_logit).exp()).sum();
        for item in &mut pairs {
            item.1 = (item.1 - max_logit).exp() / exp_sum;
        }

        let mut out = if let Some(shared) = &self.shared_expert {
            shared.forward_token(x)?
        } else {
            vec![0.0_f32; self.hidden_dim]
        };

        let mut active_ids = Vec::with_capacity(k);
        for &(exp_id, weight) in &pairs {
            active_ids.push(original_id(exp_id));
            let exp_out = self.experts[exp_id].forward_token(x)?;
            if exp_out.len() != self.hidden_dim {
                return Err(CoreError::InvalidLayout(
                    "SparseQuantizedMoeLayer expert output dimension mismatch",
                ));
            }
            for (d, &ev) in out.iter_mut().zip(exp_out.iter()) {
                *d = ev.mul_add(weight, *d);
            }
        }
        Ok((out, active_ids))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_device::{BackendKind, DeviceDescriptor};
    use tensvode_core_dtype::DType;
    use tensvode_core_types::{ByteSize, DeviceId};

    struct MiniBackend(DeviceDescriptor);
    impl ComputeBackend for MiniBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            &self.0
        }
        fn supports_op(&self, _: tensvode_backend_core::LogicalOpKind, _: DType, _: bool) -> bool {
            true
        }
        fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut out = vec![0.0; m * n];
            for r in 0..m {
                for c in 0..n {
                    for p in 0..k {
                        out[r * n + c] += a[r * k + p] * b[p * n + c];
                    }
                }
            }
            Ok(out)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            _: &[f32],
            _: f32,
            _: usize,
            _: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            Ok(x.to_vec())
        }
    }

    #[test]
    fn sparse_moe_groups_tokens_combines_shared_expert_and_computes_aux_loss() {
        let b = MiniBackend(DeviceDescriptor {
            id: DeviceId(0),
            generation: 1,
            kind: BackendKind::Cpu,
            name: "mini".to_string(),
            arch_tag: "scalar".to_string(),
            unified_memory: true,
            total_memory: ByteSize(1024),
            warp_or_simd_width: 1,
            supported_dtypes: vec![DType::FP32],
        });
        let id2 = LinearLayer {
            weight: vec![1.0, 0.0, 0.0, 1.0],
            in_features: 2,
            out_features: 2,
        };
        let exp0 = SwiGluFfn {
            gate_proj: id2.clone(),
            up_proj: id2.clone(),
            down_proj: id2.clone(),
        };
        let exp1 = exp0.clone();
        let shared = exp0.clone();
        let moe = SparseMoeLayer {
            router: TopKMoeRouter {
                gate: id2,
                top_k: 1,
            },
            experts: vec![exp0, exp1],
            shared_expert: Some(shared),
            hidden_dim: 2,
        };
        let mut ctx = ExecutionContext::eager();
        let (out, aux) = moe.forward(&[2.0, 0.0, 0.0, 2.0], 2, &b, &mut ctx).unwrap();
        assert_eq!(out.len(), 4);
        assert!(aux > 0.5);
    }

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let v = ((i.wrapping_mul(53).wrapping_add(seed.wrapping_mul(97))) % 1009) as f32;
                ((v / 1009.0) - 0.5) * 2.0 * scale
            })
            .collect()
    }

    #[test]
    fn sparse_q4_top8_moe_matches_dequantized_reference_and_touches_only_top_k() {
        let num_experts = 64;
        let top_k = 8;
        let hidden_dim = 32;
        let intermediate_dim = 64;

        let router_weight = det_vec(num_experts * hidden_dim, 1, 0.5);
        let mut experts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let g = det_vec(intermediate_dim * hidden_dim, 10 + e * 3, 0.3);
            let u = det_vec(intermediate_dim * hidden_dim, 11 + e * 3, 0.3);
            let d = det_vec(hidden_dim * intermediate_dim, 12 + e * 3, 0.3);
            experts.push(
                QuantizedQ4ExpertWeights::quantize_from_f32(
                    &g,
                    &u,
                    &d,
                    hidden_dim,
                    intermediate_dim,
                )
                .unwrap(),
            );
        }

        // Verify ~3.55x memory reduction vs FP16 (64 bytes per 32 weights vs 18 bytes per 32 weights)
        let fp16_bytes = (3 * hidden_dim * intermediate_dim) * 2;
        let q4_bytes = experts[0].storage_bytes();
        let ratio = (fp16_bytes as f32) / (q4_bytes as f32);
        assert!(
            ratio > 3.5 && ratio < 3.6,
            "expected ~3.55x compression vs FP16, got {ratio}"
        );

        let shared_expert = GatedSharedExpert {
            hidden_dim,
            intermediate_dim,
            gate_proj: det_vec(intermediate_dim * hidden_dim, 901, 0.25),
            up_proj: det_vec(intermediate_dim * hidden_dim, 902, 0.25),
            down_proj: det_vec(hidden_dim * intermediate_dim, 903, 0.25),
            shared_expert_gate: det_vec(hidden_dim, 904, 0.4),
        };

        let layer = SparseQuantizedMoeLayer {
            router_weight: router_weight.clone(),
            top_k,
            experts,
            shared_expert: Some(shared_expert.clone()),
            hidden_dim,
        };

        let x = det_vec(hidden_dim, 777, 0.9);
        let (out, active_ids) = layer.forward_token(&x).unwrap();
        assert_eq!(out.len(), hidden_dim);
        assert_eq!(active_ids.len(), top_k);

        // Ensure all active expert IDs are unique and in range
        let mut sorted_ids = active_ids.clone();
        sorted_ids.sort_unstable();
        sorted_ids.dedup();
        assert_eq!(sorted_ids.len(), top_k);
        assert!(sorted_ids.iter().all(|&id| id < num_experts));

        // Build dense dequantized reference using the exact same Top-K routing weights
        let logits = dense_matvec(&router_weight, &x, num_experts, hidden_dim);
        let mut pairs: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(top_k);
        let max_l = pairs[0].1;
        let sum_e: f32 = pairs.iter().map(|(_, v)| (v - max_l).exp()).sum();
        for item in &mut pairs {
            item.1 = (item.1 - max_l).exp() / sum_e;
        }

        let mut ref_out = shared_expert.forward_token(&x).unwrap();
        for &(exp_id, weight) in &pairs {
            let exp = &layer.experts[exp_id];
            let g_f32 = exp.gate_proj.dequantize_to_f32();
            let u_f32 = exp.up_proj.dequantize_to_f32();
            let d_f32 = exp.down_proj.dequantize_to_f32();
            let g = dense_matvec(&g_f32, &x, intermediate_dim, hidden_dim);
            let u = dense_matvec(&u_f32, &x, intermediate_dim, hidden_dim);
            let act: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| silu_f32(gv) * uv)
                .collect();
            let e_out = dense_matvec(&d_f32, &act, hidden_dim, intermediate_dim);
            for (dst, &ev) in ref_out.iter_mut().zip(e_out.iter()) {
                *dst = ev.mul_add(weight, *dst);
            }
        }

        let mut max_abs_err = 0.0_f32;
        for (&a, &b) in out.iter().zip(ref_out.iter()) {
            let err = (a - b).abs();
            if err > max_abs_err {
                max_abs_err = err;
            }
        }
        assert!(
            max_abs_err < 1e-4,
            "max_abs_err {max_abs_err} exceeded 1e-4"
        );

        // Verify untouched experts are never read: corrupt every inactive expert's blocks and
        // confirm forward_token still produces the exact same output!
        let mut mutated = layer;
        for (e, exp) in mutated.experts.iter_mut().enumerate() {
            if !active_ids.contains(&e) {
                exp.gate_proj.blocks.clear();
            }
        }
        let (out_after, active_after) = mutated.forward_token(&x).unwrap();
        assert_eq!(active_after, active_ids);
        assert_eq!(out_after, out);
    }

    #[test]
    fn hyper_connection_block_preserves_shapes_and_finite_values() {
        let hc_count = 4;
        let hidden_dim = 16;
        let low_rank = 4;
        let mut hc =
            HyperConnectionBlock::identity_initialized(hc_count, hidden_dim, low_rank).unwrap();
        hc.down_proj = det_vec(low_rank * hidden_dim, 31, 0.2);
        hc.alpha_proj = det_vec(hc_count * hc_count * low_rank, 32, 0.2);
        hc.beta_proj = det_vec(hc_count * low_rank, 33, 0.2);
        hc.input_proj = det_vec(hc_count * low_rank, 34, 0.2);

        let streams = det_vec(hc_count * hidden_dim, 40, 1.0);
        let branch_in = hc.mix_input(&streams).unwrap();
        assert_eq!(branch_in.len(), hidden_dim);
        assert!(branch_in.iter().all(|v| v.is_finite()));

        let branch_out: Vec<f32> = branch_in.iter().map(|&v| silu_f32(v)).collect();
        let next_streams = hc.mix_residual(&streams, &branch_out).unwrap();
        assert_eq!(next_streams.len(), hc_count * hidden_dim);
        assert!(next_streams.iter().all(|v| v.is_finite()));
        assert_ne!(next_streams, streams);
    }
}
