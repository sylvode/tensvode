//! Complete real DeepSeek-V4.1-Flash-1214 forward pass and autoregressive generation engine
//! matching `/inference/model.py`, `/inference/kernel.py`, and `/inference/engram.py` across
//! both `R0` direct HF SafeTensors and `R1`/`R3`+ sealed `TVQPACK` v1.0 packages.
//!
//! Supports full 1M (`1,048,576`) context baseline via on-the-fly YaRN RoPE frequencies,
//! 4-stream Hyper-Connections (`1+19` Sinkhorn), all 4 heterogeneous attention classes
//! (`SWA-only`, `ratio=2 FP32 compressor + indexer`, `ratio=1 BF16 compressor + 2-level candidate
//! generator`, and `secondary indexer reuse`), SSD-paged L1/L14 Engram lookup & gated injection,
//! dual-bias `sqrtsoftplus` 384-expert MoE with `swiglu_limit=10.0` + `BeforeDownCast`, and
//! optional Apple Silicon Metal GPU acceleration (`ds41_real_metal`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    CancelToken, DS41_ENGRAM_DEAD, DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L14_MULTS, DS41_INIT_PRE_MIX,
    NgramHashState, bf16_to_f32, ds_hc_compute_coeffs_validated, ds41_engram_offsets,
    ds41_engram_primes, f32_to_bf16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32, hc_post_comb, hc_pre, linear_gemv, ue8m0_to_f32,
};

use crate::ds41_real_config::{Ds41RealConfig, Ds41RuntimeTokenizer};
use crate::ds41_real_cuda::{
    cuda_ds41_gpu_count, try_cuda_batch_gemm, try_cuda_batch_gemm_group,
    try_cuda_batch_moe_dedup_ep, try_cuda_batch_wo_ab, try_cuda_resident_gemv,
    try_cuda_resident_moe_ep,
};
use crate::ds41_real_metal::{
    DS41_VERIFY_MAX_BATCH, Ds41DecodePipe, Ds41VerifyPipe, Ds41WeightBuf, try_metal_batch_gemm,
    try_metal_batch_gemm_group, try_metal_batch_moe_dedup, try_metal_batch_sparse_attn_wo_ab,
    try_metal_indexer_score_fp4, try_metal_resident_gemv, try_metal_resident_gemv_pair,
    try_metal_resident_moe_fused, try_metal_resident_qkv_fused,
    try_metal_resident_sparse_attn_wo_ab, try_metal_resident_wo_ab,
};
use crate::ds41_real_weights::{
    Ds41CompressorWeights, Ds41EngramResidentWeights, Ds41ExpertWeights, Ds41IndexerWeights,
    Ds41LayerFixedWeights, Ds41LinearWeight, Ds41WeightProvider,
};

/// Result of a real DeepSeek-V4.1 forward/generation run.
#[derive(Clone, Debug)]
pub struct Ds41GenerateOutput {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub last_logits: Vec<f32>,
    pub text: String,
    pub finish_reason: &'static str,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub verified_weight_bytes_read: usize,
    pub verified_engram_rows_read: usize,
    pub backend_label: &'static str,
}

/// Result of one `M = 2..=8` speculative verification cycle with atomic O(1) rollback.
#[derive(Clone, Debug)]
pub struct Ds41VerifyStepResult {
    /// Emitted new tokens for this cycle (`accepted_draft_count` accepted drafts + 1 bonus/correction token).
    pub emitted_tokens: Vec<u32>,
    /// Number of candidate draft tokens accepted (`0..=draft_len`, excluding `block[0]`).
    pub accepted_draft_count: usize,
    /// New committed sequence position after rollback (`start_pos + accepted_draft_count + 1`).
    pub new_pos: usize,
    /// Final emitted token (becomes `block[0]` of the next speculative cycle).
    pub next_token: u32,
    /// Backbone logits at the final accepted position (`vocab_size`).
    pub last_logits: Vec<f32>,
    /// Captured `dspark_target_layer_ids` hidden states for the `accepted_draft_count + 1`
    /// committed positions `[start_pos .. new_pos)` (`[keep][n_targets * dim]`).
    pub accepted_main_hiddens: Vec<Vec<f32>>,
}

/// Multi-token expert deduplication telemetry captured during batched verification.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ds41VerifyDedupStats {
    pub total_routed_slots: usize,
    pub unique_routed_experts: usize,
    pub layers_measured: usize,
}

#[inline]
pub(crate) fn bf16_round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

#[inline]
fn fast_log2_ceil(x: f32) -> i32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    exp - 127 + i32::from(man != 0)
}

#[inline]
fn fast_pow2(exp: i32) -> f32 {
    let biased = (exp + 127).clamp(0, 254) as u32;
    f32::from_bits(biased << 23)
}

/// Exact `inference/kernel.py::act_quant_kernel(..., block_size=32, round_scale=True, inplace=True)`.
pub(crate) fn act_quant_fp8_ue8m0_inplace(x: &mut [f32]) {
    const FP8_MAX: f32 = 448.0;
    const FP8_MAX_INV: f32 = 1.0 / 448.0;
    for chunk in x.chunks_mut(32) {
        let amax = chunk
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(1e-4_f32);
        let scale = fast_pow2(fast_log2_ceil(amax * FP8_MAX_INV));
        let inv_s = 1.0 / scale;
        for v in chunk.iter_mut() {
            let clamped = (*v * inv_s).clamp(-FP8_MAX, FP8_MAX);
            let q = f32_to_fp8_e4m3_rne(clamped, true);
            *v = bf16_round(fp8_e4m3_to_f32(q) * scale);
        }
    }
}

/// Exact `inference/kernel.py::fp4_quant_kernel(..., block_size=32, scale_dtype=FE8M0, inplace=True)`.
fn fp4_act_quant_ue8m0_inplace(x: &mut [f32]) {
    const FP4_MAX: f32 = 6.0;
    const FP4_MAX_INV: f32 = 1.0 / 6.0;
    let floor = 6.0_f32 * f32::from_bits(1_u32 << 23); // 6 * 2^-126
    for chunk in x.chunks_mut(32) {
        let amax = chunk
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(floor);
        let scale = fast_pow2(fast_log2_ceil(amax * FP4_MAX_INV));
        let inv_s = 1.0 / scale;
        for v in chunk.iter_mut() {
            let clamped = (*v * inv_s).clamp(-FP4_MAX, FP4_MAX);
            let nib = f32_to_fp4_e2m1_rne(clamped).unwrap_or(0);
            *v = bf16_round(fp4_e2m1_to_f32(nib) * scale);
        }
    }
}

const FP4_LUT_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub(crate) fn rms_norm_bf16(x: &[f32], weight: &[f32], eps: f64) -> Vec<f32> {
    let n = x.len();
    let mut sum_sq = 0.0_f64;
    for &v in x {
        let vf = f64::from(v);
        sum_sq += vf * vf;
    }
    let inv = (sum_sq / (n as f64) + eps).sqrt().recip();
    let mut out = Vec::with_capacity(n);
    for (&v, &w) in x.iter().zip(weight.iter()) {
        out.push(bf16_round((f64::from(v) * inv * f64::from(w)) as f32));
    }
    out
}

fn precompute_rope_inv_freqs(
    dim: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f64> {
    let half = dim / 2;
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        freqs.push(1.0 / base.powf((2 * i) as f64 / (dim as f64)));
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f64| -> f64 {
            (dim as f64)
                * ((original_seq_len as f64) / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((dim - 1) as f64);
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }
    freqs
}

/// Precomputes `(sin, cos)` pairs once per `(pos, inv_freqs)` so 64 attention heads avoid 128x
/// redundant `f64::sin_cos()` evaluations.
pub(crate) fn precompute_rope_sincos(pos: usize, inv_freqs: &[f64]) -> Vec<(f64, f64)> {
    let p = pos as f64;
    inv_freqs.iter().map(|&f| (p * f).sin_cos()).collect()
}

/// Applies adjacent-pair complex rotary embedding to the LAST `2 * sincos.len()` elements of `vec`.
#[inline]
pub(crate) fn apply_rotary_emb_tail_sincos(vec: &mut [f32], sincos: &[(f64, f64)], inverse: bool) {
    let rd = sincos.len() * 2;
    let start = vec.len().saturating_sub(rd);
    let tail = &mut vec[start..];
    for (i, &(sin_a, cos_a)) in sincos.iter().enumerate() {
        let x0 = f64::from(tail[2 * i]);
        let x1 = f64::from(tail[2 * i + 1]);
        let (y0, y1) = if inverse {
            (x0 * cos_a + x1 * sin_a, -x0 * sin_a + x1 * cos_a)
        } else {
            (x0 * cos_a - x1 * sin_a, x0 * sin_a + x1 * cos_a)
        };
        tail[2 * i] = bf16_round(y0 as f32);
        tail[2 * i + 1] = bf16_round(y1 as f32);
    }
}

/// Applies adjacent-pair complex rotary embedding to the LAST `rope_dim` elements of `vec`.
fn apply_rotary_emb_tail(vec: &mut [f32], pos: usize, inv_freqs: &[f64], inverse: bool) {
    let sincos = precompute_rope_sincos(pos, inv_freqs);
    apply_rotary_emb_tail_sincos(vec, &sincos, inverse);
}

/// Executes a single-token linear projection `y[N] = x[K] @ W[N, K]^T` matching `inference/model.py::linear`.
/// Uses zero-copy resident Apple Metal GPU GEMV (with GPU-side dynamic FP8 act_quant) when
/// available, falling back to multi-threaded CPU row-tiling.
pub(crate) fn linear_vec(
    x: &[f32],
    w: &Ds41LinearWeight,
    round_out_bf16: bool,
) -> CoreResult<Vec<f32>> {
    if let Some(res) = try_metal_resident_gemv(w, x, round_out_bf16) {
        return res;
    }
    if let Some(res) = try_cuda_resident_gemv(w, x, round_out_bf16) {
        return res;
    }
    linear_vec_cpu(x, w, round_out_bf16)
}

fn linear_vec_cpu(
    x: &[f32],
    w: &Ds41LinearWeight,
    round_out_bf16: bool,
) -> CoreResult<Vec<f32>> {
    match w {
        Ds41LinearWeight::Fp8Block32 {
            rows,
            cols,
            weights,
            scales,
        } => {
            let mut x_q = x.to_vec();
            act_quant_fp8_ue8m0_inplace(&mut x_q);
            let mut y =
                cpu_fp8_block32_gemv(weights.as_bytes(), scales.as_bytes(), &x_q, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::Mxfp4 {
            rows,
            cols,
            i8_packed,
            scales,
        } => {
            let mut x_q = x.to_vec();
            act_quant_fp8_ue8m0_inplace(&mut x_q);
            let mut y = cpu_mxfp4_gemv(i8_packed.as_bytes(), scales.as_bytes(), &x_q, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::Bf16 { rows, cols, data } => {
            let mut y = cpu_bf16_gemv(data.as_u16_slice(), x, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::Ih4Swar {
            rows,
            cols,
            group_size,
            bits_per_4,
            swar_words,
            scales,
        } => {
            let mut y = cpu_ih4_swar_gemv(
                swar_words.as_u32_slice(),
                scales.as_bytes(),
                x,
                *rows,
                *cols,
                *group_size,
                *bits_per_4,
            );
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::F32 { rows, cols, data } => {
            let mut y = cpu_f32_gemv(data, x, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::QuantMatrix(mat) => {
            let cancel = CancelToken::new();
            let mut y = linear_gemv(x, mat, &cancel)?;
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
    }
}

/// Batched linear projection `Y[M, N] = X[M, K] @ W[N, K]^T` using Metal 4 NAX / IH-4 SWAR
/// when `2 <= M <= DS41_VERIFY_MAX_BATCH`, falling back cleanly to `linear_vec`.
pub(crate) fn linear_batch_vecs(
    xs: &[Vec<f32>],
    w: &Ds41LinearWeight,
    round_out_bf16: bool,
) -> CoreResult<Vec<Vec<f32>>> {
    let m = xs.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    if m == 1 {
        return Ok(vec![linear_vec(&xs[0], w, round_out_bf16)?]);
    }
    let rows = w.rows();
    let cols = w.cols();
    if m <= DS41_VERIFY_MAX_BATCH {
        let mut x_flat = Vec::with_capacity(m * cols);
        for x in xs {
            x_flat.extend_from_slice(x);
        }
        if let Some(res) = try_metal_batch_gemm(w, &x_flat, m, round_out_bf16)
            .or_else(|| try_cuda_batch_gemm(w, &x_flat, m, round_out_bf16))
        {
            let y_flat = res?;
            let mut out = Vec::with_capacity(m);
            for t in 0..m {
                out.push(y_flat[t * rows..(t + 1) * rows].to_vec());
            }
            return Ok(out);
        }
    }
    let mut out = Vec::with_capacity(m);
    for x in xs {
        out.push(linear_vec(x, w, round_out_bf16)?);
    }
    Ok(out)
}

/// Executes multiple batched linear projections sharing the SAME `xs[M, K]` concurrently in
/// ONE Metal command buffer (`1` upload, `1` optional `act_quant`, `1` sync), falling back
/// cleanly to `linear_batch_vecs` per weight.
pub(crate) fn linear_batch_group_vecs(
    xs: &[Vec<f32>],
    ws: &[(&Ds41LinearWeight, bool)],
) -> CoreResult<Vec<Vec<Vec<f32>>>> {
    let m = xs.len();
    if m == 0 || ws.is_empty() {
        return Ok(vec![Vec::new(); ws.len()]);
    }
    if (2..=DS41_VERIFY_MAX_BATCH).contains(&m) {
        let cols = ws[0].0.cols();
        if ws.iter().all(|(w, _)| w.cols() == cols) {
            let mut x_flat = Vec::with_capacity(m * cols);
            for x in xs {
                x_flat.extend_from_slice(x);
            }
            if let Some(res) = try_metal_batch_gemm_group(ws, &x_flat, m)
                .or_else(|| try_cuda_batch_gemm_group(ws, &x_flat, m))
            {
                let raw_outs = res?;
                let mut outs = Vec::with_capacity(ws.len());
                for (&(w, _), flat) in ws.iter().zip(raw_outs) {
                    let rows = w.rows();
                    let mut per_tok = Vec::with_capacity(m);
                    for t in 0..m {
                        per_tok.push(flat[t * rows..(t + 1) * rows].to_vec());
                    }
                    outs.push(per_tok);
                }
                return Ok(outs);
            }
        }
    }
    let mut outs = Vec::with_capacity(ws.len());
    for &(w, round_bf16) in ws {
        outs.push(linear_batch_vecs(xs, w, round_bf16)?);
    }
    Ok(outs)
}

#[derive(Default)]
struct PrecomputedHostAttn {
    comp_kvs: Option<Vec<Vec<f32>>>,
    comp_scores: Option<Vec<Vec<f32>>>,
    idx_w_proj: Option<Vec<Vec<f32>>>,
    idx_q: Option<Vec<Vec<f32>>>,
}

/// Parallel CPU block-diagonal `wo_a` fallback supporting both native FP8 (with bit-exact
/// `bf16(fp8 * scale)` weight rounding matching `convert.py`) and BF16 weights.
pub(crate) fn cpu_wo_a_grouped(
    wo_a: &Ds41LinearWeight,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    o_flat_q: &[f32],
) -> CoreResult<Vec<f32>> {
    let mut proj_o = vec![0.0_f32; o_groups * o_rank];
    match wo_a {
        Ds41LinearWeight::Fp8Block32 {
            weights, scales, ..
        } => {
            let w_bytes = weights.as_bytes();
            let s_bytes = scales.as_bytes();
            let s_cols = group_in.div_ceil(32);
            std::thread::scope(|s| {
                for (g, out_chunk) in proj_o.chunks_mut(o_rank).enumerate() {
                    let x_g = &o_flat_q[g * group_in..(g + 1) * group_in];
                    s.spawn(move || {
                        for (r, dst) in out_chunk.iter_mut().enumerate() {
                            let row = g * o_rank + r;
                            let sr = row / 32;
                            let w_row = &w_bytes[row * group_in..(row + 1) * group_in];
                            let s_row = &s_bytes[sr * s_cols..(sr + 1) * s_cols];
                            let mut acc = 0.0_f32;
                            for (bk, &s_byte) in s_row.iter().enumerate() {
                                let sc = ue8m0_to_f32(s_byte);
                                let k0 = bk * 32;
                                let k1 = (k0 + 32).min(group_in);
                                for k in k0..k1 {
                                    let wv = bf16_round(fp8_e4m3_to_f32(w_row[k]) * sc);
                                    acc += x_g[k] * wv;
                                }
                            }
                            *dst = bf16_round(acc);
                        }
                    });
                }
            });
            Ok(proj_o)
        }
        Ds41LinearWeight::Bf16 { data, .. } => {
            let w_u16 = data.as_u16_slice();
            std::thread::scope(|s| {
                for (g, out_chunk) in proj_o.chunks_mut(o_rank).enumerate() {
                    let x_g = &o_flat_q[g * group_in..(g + 1) * group_in];
                    s.spawn(move || {
                        for (r, dst) in out_chunk.iter_mut().enumerate() {
                            let w_base = (g * o_rank + r) * group_in;
                            let w_row = &w_u16[w_base..w_base + group_in];
                            let mut acc = 0.0_f32;
                            for d in 0..group_in {
                                acc += x_g[d] * bf16_to_f32(w_row[d]);
                            }
                            *dst = bf16_round(acc);
                        }
                    });
                }
            });
            Ok(proj_o)
        }
        Ds41LinearWeight::Ih4Swar {
            group_size,
            bits_per_4,
            swar_words,
            scales,
            ..
        } => {
            let words = swar_words.as_u32_slice();
            let sc_b = scales.as_bytes();
            let quads = group_in / 4;
            let wpr = (quads * usize::from(*bits_per_4)).div_ceil(32);
            let gpr = group_in.div_ceil((*group_size).max(4));
            std::thread::scope(|s| {
                for (g, out_chunk) in proj_o.chunks_mut(o_rank).enumerate() {
                    let x_g = &o_flat_q[g * group_in..(g + 1) * group_in];
                    s.spawn(move || {
                        for (r, dst) in out_chunk.iter_mut().enumerate() {
                            let row = g * o_rank + r;
                            let rw = &words[row * wpr..(row + 1) * wpr];
                            let rs = &sc_b[row * gpr * 2..(row + 1) * gpr * 2];
                            let acc = cpu_ih4_swar_row_dot(
                                rw,
                                rs,
                                x_g,
                                group_in,
                                *group_size,
                                *bits_per_4,
                            );
                            *dst = bf16_round(acc);
                        }
                    });
                }
            });
            Ok(proj_o)
        }
        other => Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "cpu_wo_a_grouped",
            format!(
                "unsupported wo_a variant ({}x{})",
                other.rows(),
                other.cols()
            ),
        )),
    }
}

fn f16_le_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14_i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        let m = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | m);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn cpu_ih4_swar_row_dot(
    row_words: &[u32],
    row_scales_f16: &[u8],
    x: &[f32],
    cols: usize,
    group_size: usize,
    bits_per_4: u8,
) -> f32 {
    let quads = cols / 4;
    let q_per_grp = (group_size / 4).max(1);
    let b4 = u32::from(bits_per_4);
    let code_mask = (1_u32 << b4) - 1;
    let b_hi = (b4 + 2) >> 2;
    let b_lo = b4 >> 2;
    let shift_lo = b_hi - b_lo;
    let mask_hi = (1_u32 << b_hi) - 1;
    let mask_lo = (1_u32 << b_lo) - 1;
    let bias_hi = 1_i32 << b_hi;
    let bias_lo = 1_i32 << b_lo;
    let sh2 = b_hi * 2;
    let sh3 = sh2 + b_lo;
    let lo_scale = (1_i32 << shift_lo) as f32;
    let mut acc = 0.0_f32;
    for q_idx in 0..quads {
        let bit_pos = q_idx * (b4 as usize);
        let wi = bit_pos >> 5;
        let bo = (bit_pos & 31) as u32;
        let mut raw = row_words[wi] >> bo;
        if bo + b4 > 32 {
            raw |= row_words[wi + 1] << (32 - bo);
        }
        let code = raw & code_mask;
        let gi = q_idx / q_per_grp;
        let half_s = 0.5_f32 * f16_le_to_f32(row_scales_f16[gi * 2], row_scales_f16[gi * 2 + 1]);
        let base = q_idx * 4;
        if b4 == 2 {
            let c0 = ((code & 1) as i32 * 2 - 1) as f32;
            let c1 = (((code >> 1) & 1) as i32 * 2 - 1) as f32;
            let t0 = c0 + c1;
            let t1 = c0 - c1;
            acc += half_s * (t0 * x[base] + t1 * x[base + 1] + t0 * x[base + 2] + t1 * x[base + 3]);
        } else {
            let c0 = (((code & mask_hi) as i32) * 2 + 1 - bias_hi) as f32;
            let c1 = ((((code >> b_hi) & mask_hi) as i32) * 2 + 1 - bias_hi) as f32;
            let c2 = ((((code >> sh2) & mask_lo) as i32) * 2 + 1 - bias_lo) as f32 * lo_scale;
            let c3 = ((((code >> sh3) & mask_lo) as i32) * 2 + 1 - bias_lo) as f32 * lo_scale;
            let t0 = c0 + c1;
            let t1 = c0 - c1;
            let t2 = c2 + c3;
            let t3 = c2 - c3;
            acc += half_s
                * ((t0 + t2) * x[base]
                    + (t1 + t3) * x[base + 1]
                    + (t0 - t2) * x[base + 2]
                    + (t1 - t3) * x[base + 3]);
        }
    }
    acc
}

fn cpu_ih4_swar_gemv(
    swar_words: &[u32],
    scales_f16: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
    bits_per_4: u8,
) -> Vec<f32> {
    let quads = cols / 4;
    let wpr = (quads * usize::from(bits_per_4)).div_ceil(32);
    let gpr = cols.div_ceil(group_size.max(4));
    let mut y = vec![0.0_f32; rows];
    let n_threads = if rows >= 256 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let r0 = t * chunk;
            s.spawn(move || {
                for (rel, dst) in y_chunk.iter_mut().enumerate() {
                    let r = r0 + rel;
                    *dst = cpu_ih4_swar_row_dot(
                        &swar_words[r * wpr..(r + 1) * wpr],
                        &scales_f16[r * gpr * 2..(r + 1) * gpr * 2],
                        x,
                        cols,
                        group_size,
                        bits_per_4,
                    );
                }
            });
        }
    });
    y
}

fn cpu_fp8_block32_gemv(
    weights: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let s_cols = cols.div_ceil(32);
    let mut y = vec![0.0_f32; rows];
    let n_threads = if rows >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };
    if n_threads <= 1 {
        fp8_block32_rows(weights, scales, x, cols, s_cols, 0, &mut y);
        return y;
    }
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t_idx, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let r_start = t_idx * chunk;
            s.spawn(move || {
                fp8_block32_rows(weights, scales, x, cols, s_cols, r_start, y_chunk);
            });
        }
    });
    y
}

fn fp8_block32_rows(
    weights: &[u8],
    scales: &[u8],
    x: &[f32],
    cols: usize,
    s_cols: usize,
    r_start: usize,
    y_out: &mut [f32],
) {
    for (local_r, dst) in y_out.iter_mut().enumerate() {
        let r = r_start + local_r;
        let sr = r / 32;
        let w_row = &weights[r * cols..(r + 1) * cols];
        let s_row = &scales[sr * s_cols..(sr + 1) * s_cols];
        let mut total = 0.0_f32;
        for (bk, &s_byte) in s_row.iter().enumerate() {
            let scale = ue8m0_to_f32(s_byte);
            let k0 = bk * 32;
            let k1 = (k0 + 32).min(cols);
            let mut blk_acc = 0.0_f32;
            for k in k0..k1 {
                blk_acc += fp8_e4m3_to_f32(w_row[k]) * x[k];
            }
            total += blk_acc * scale;
        }
        *dst = total;
    }
}

fn cpu_mxfp4_gemv(
    i8_packed: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let packed_cols = cols / 2;
    let s_cols = cols.div_ceil(32);
    let mut y = vec![0.0_f32; rows];
    let n_threads = if rows >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };
    if n_threads <= 1 {
        mxfp4_rows(i8_packed, scales, x, packed_cols, s_cols, 0, &mut y);
        return y;
    }
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t_idx, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let r_start = t_idx * chunk;
            s.spawn(move || {
                mxfp4_rows(i8_packed, scales, x, packed_cols, s_cols, r_start, y_chunk);
            });
        }
    });
    y
}

fn mxfp4_rows(
    i8_packed: &[u8],
    scales: &[u8],
    x: &[f32],
    packed_cols: usize,
    s_cols: usize,
    r_start: usize,
    y_out: &mut [f32],
) {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (local_r, dst) in y_out.iter_mut().enumerate() {
        let r = r_start + local_r;
        let w_row = &i8_packed[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales[r * s_cols..(r + 1) * s_cols];
        let mut total = 0.0_f32;
        for (bk, &s_byte) in s_row.iter().enumerate() {
            let scale = ue8m0_to_f32(s_byte);
            let p0 = bk * 16;
            let p1 = (p0 + 16).min(packed_cols);
            let mut blk_acc = 0.0_f32;
            for (rel, &byte) in w_row[p0..p1].iter().enumerate() {
                let k = (p0 + rel) * 2;
                blk_acc += LUT[(byte & 0x0F) as usize] * x[k]
                    + LUT[((byte >> 4) & 0x0F) as usize] * x[k + 1];
            }
            total += blk_acc * scale;
        }
        *dst = total;
    }
}

fn cpu_bf16_gemv(data: &[u16], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows];
    let n_threads = if rows >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };
    if n_threads <= 1 {
        bf16_rows(data, x, cols, 0, &mut y);
        return y;
    }
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t_idx, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let r_start = t_idx * chunk;
            s.spawn(move || {
                bf16_rows(data, x, cols, r_start, y_chunk);
            });
        }
    });
    y
}

fn bf16_rows(data: &[u16], x: &[f32], cols: usize, r_start: usize, y_out: &mut [f32]) {
    for (local_r, dst) in y_out.iter_mut().enumerate() {
        let r = r_start + local_r;
        let w_row = &data[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f32;
        for c in 0..cols {
            acc += bf16_to_f32(w_row[c]) * x[c];
        }
        *dst = acc;
    }
}

fn cpu_f32_gemv(data: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows];
    for (r, dst) in y.iter_mut().enumerate() {
        let w_row = &data[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f32;
        for c in 0..cols {
            acc += w_row[c] * x[c];
        }
        *dst = acc;
    }
    y
}

/// Level-one candidate block filter matching `inference/model.py::select_candidate_blocks`.
fn select_candidate_blocks(
    logits: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let width = logits.len();
    if width == 0 || block_size == 0 {
        return Vec::new();
    }
    let num_blocks = width.div_ceil(block_size);
    let mut block_scores = vec![f32::NEG_INFINITY; num_blocks];
    for (pos, &val) in logits.iter().enumerate() {
        let b = pos / block_size;
        if val > block_scores[b] {
            block_scores[b] = val;
        }
    }
    if compress_len > 0 {
        let last_block = (compress_len - 1) / block_size;
        if last_block < num_blocks {
            block_scores[last_block] = f32::INFINITY;
        }
    }
    let mut indexed: Vec<(usize, f32)> = block_scores.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let k = topk_blocks.min(num_blocks);
    let mut keep_block = vec![false; num_blocks];
    for &(b, val) in indexed.iter().take(k) {
        if val > f32::NEG_INFINITY {
            keep_block[b] = true;
        }
    }
    let mut mask = vec![false; width];
    for (pos, m) in mask.iter_mut().enumerate() {
        *m = keep_block[pos / block_size];
    }
    mask
}

/// Per-layer compressor state holding partial groups across decode steps (`ratio > 1`).
#[derive(Clone)]
struct CompressorState {
    kv_state: Vec<f32>,
    score_state: Vec<f32>,
}

impl CompressorState {
    fn new(ratio: usize, head_dim: usize) -> Self {
        Self {
            kv_state: vec![0.0_f32; ratio * head_dim],
            score_state: vec![f32::NEG_INFINITY; ratio * head_dim],
        }
    }
}

/// Native packed `FP4 E2M1 + E4M3(G=16)` compressed shared KV cache stored directly in UMA
/// [`Ds41WeightBuf`] (`288 B/slot` for `hd=512`, **`755 MB` total across all 4 KV source layers
/// at full 1M context**; zero-copy readable by GPU `tv_ds41_sparse_attn_64h`).
pub(crate) struct PackedCompressKvCache {
    head_dim: usize,
    packed_row: usize,
    scale_row: usize,
    len: usize,
    cap: usize,
    packed: Ds41WeightBuf,
    scales: Ds41WeightBuf,
}

impl PackedCompressKvCache {
    fn new(head_dim: usize) -> CoreResult<Self> {
        Ok(Self {
            head_dim,
            packed_row: head_dim / 2,
            scale_row: head_dim.div_ceil(16),
            len: 0,
            cap: 0,
            packed: Ds41WeightBuf::alloc_zeroed(0)?,
            scales: Ds41WeightBuf::alloc_zeroed(0)?,
        })
    }

    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub(crate) fn byte_len(&self) -> usize {
        self.len * (self.packed_row + self.scale_row)
    }

    pub(crate) fn truncate_to(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    fn ensure_cap(&mut self, min_slots: usize) -> CoreResult<()> {
        if min_slots <= self.cap {
            return Ok(());
        }
        let new_cap = min_slots.next_power_of_two().max(256);
        let mut new_packed = Ds41WeightBuf::alloc_zeroed(new_cap * self.packed_row)?;
        let mut new_scales = Ds41WeightBuf::alloc_zeroed(new_cap * self.scale_row)?;
        if self.len > 0 {
            let p_bytes = self.len * self.packed_row;
            let s_bytes = self.len * self.scale_row;
            new_packed.as_bytes_mut()[..p_bytes]
                .copy_from_slice(&self.packed.as_bytes()[..p_bytes]);
            new_scales.as_bytes_mut()[..s_bytes]
                .copy_from_slice(&self.scales.as_bytes()[..s_bytes]);
        }
        self.packed = new_packed;
        self.scales = new_scales;
        self.cap = new_cap;
        Ok(())
    }

    fn set_from_f32(&mut self, slot_idx: usize, x: &[f32]) -> CoreResult<()> {
        const FP4_MAX: f32 = 6.0;
        const FLOOR: f32 = 6.0 * (1.0 / 512.0);
        self.ensure_cap(slot_idx + 1)?;
        if slot_idx >= self.len {
            self.len = slot_idx + 1;
        }
        let p_dst = &mut self.packed.as_bytes_mut()
            [slot_idx * self.packed_row..(slot_idx + 1) * self.packed_row];
        let s_dst = &mut self.scales.as_bytes_mut()
            [slot_idx * self.scale_row..(slot_idx + 1) * self.scale_row];
        for (blk, chunk) in x.chunks(16).enumerate() {
            let amax = chunk
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
                .max(FLOOR);
            let s_fp8 = f32_to_fp8_e4m3_rne(amax / FP4_MAX, true);
            s_dst[blk] = s_fp8;
            let scale = fp8_e4m3_to_f32(s_fp8);
            let inv_s = 1.0 / scale;
            let p_base = blk * 8;
            for j in 0..(chunk.len() / 2) {
                let c0 = (chunk[2 * j] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let c1 = (chunk[2 * j + 1] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let n0 = f32_to_fp4_e2m1_rne(c0).unwrap_or(0) & 0x0F;
                let n1 = f32_to_fp4_e2m1_rne(c1).unwrap_or(0) & 0x0F;
                p_dst[p_base + j] = n0 | (n1 << 4);
            }
        }
        Ok(())
    }

    fn dequant_slot_into(&self, slot_idx: usize, dst: &mut [f32]) {
        let p_src =
            &self.packed.as_bytes()[slot_idx * self.packed_row..(slot_idx + 1) * self.packed_row];
        let s_src =
            &self.scales.as_bytes()[slot_idx * self.scale_row..(slot_idx + 1) * self.scale_row];
        for (blk, &s_fp8) in s_src.iter().enumerate() {
            let scale = fp8_e4m3_to_f32(s_fp8);
            let p_base = blk * 8;
            let d_base = blk * 16;
            let pairs = ((self.head_dim - d_base).min(16)) / 2;
            for j in 0..pairs {
                let byte = p_src[p_base + j];
                dst[d_base + 2 * j] = bf16_round(FP4_LUT_F32[(byte & 0x0F) as usize] * scale);
                dst[d_base + 2 * j + 1] =
                    bf16_round(FP4_LUT_F32[((byte >> 4) & 0x0F) as usize] * scale);
            }
        }
    }
}

/// Native packed `FP4 E2M1 + UE8M0(G=32)` Indexer K cache stored directly in UMA [`Ds41WeightBuf`]
/// (`68 B/slot` for `ihd=128`, **`178 MB` total across all 4 KV source layers at full 1M context**)
/// for zero-copy Metal GPU Indexer scoring (`tv_ds41_indexer_score_fp4`).
pub(crate) struct PackedIndexKCache {
    ihd: usize,
    packed_row: usize,
    scale_row: usize,
    len: usize,
    cap: usize,
    packed: Ds41WeightBuf,
    scales: Ds41WeightBuf,
}

impl PackedIndexKCache {
    fn new(ihd: usize) -> CoreResult<Self> {
        Ok(Self {
            ihd,
            packed_row: ihd / 2,
            scale_row: ihd.div_ceil(32),
            len: 0,
            cap: 0,
            packed: Ds41WeightBuf::alloc_zeroed(0)?,
            scales: Ds41WeightBuf::alloc_zeroed(0)?,
        })
    }

    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub(crate) fn byte_len(&self) -> usize {
        self.len * (self.packed_row + self.scale_row)
    }

    pub(crate) fn truncate_to(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    fn ensure_cap(&mut self, min_slots: usize) -> CoreResult<()> {
        if min_slots <= self.cap {
            return Ok(());
        }
        let new_cap = min_slots.next_power_of_two().max(256);
        let mut new_packed = Ds41WeightBuf::alloc_zeroed(new_cap * self.packed_row)?;
        let mut new_scales = Ds41WeightBuf::alloc_zeroed(new_cap * self.scale_row)?;
        if self.len > 0 {
            let p_bytes = self.len * self.packed_row;
            let s_bytes = self.len * self.scale_row;
            new_packed.as_bytes_mut()[..p_bytes]
                .copy_from_slice(&self.packed.as_bytes()[..p_bytes]);
            new_scales.as_bytes_mut()[..s_bytes]
                .copy_from_slice(&self.scales.as_bytes()[..s_bytes]);
        }
        self.packed = new_packed;
        self.scales = new_scales;
        self.cap = new_cap;
        Ok(())
    }

    fn set_from_f32(&mut self, slot_idx: usize, x: &[f32]) -> CoreResult<()> {
        const FP4_MAX: f32 = 6.0;
        const FP4_MAX_INV: f32 = 1.0 / 6.0;
        let floor = 6.0_f32 * f32::from_bits(1_u32 << 23);
        self.ensure_cap(slot_idx + 1)?;
        if slot_idx >= self.len {
            self.len = slot_idx + 1;
        }
        let p_dst = &mut self.packed.as_bytes_mut()
            [slot_idx * self.packed_row..(slot_idx + 1) * self.packed_row];
        let s_dst = &mut self.scales.as_bytes_mut()
            [slot_idx * self.scale_row..(slot_idx + 1) * self.scale_row];
        for (blk, chunk) in x.chunks(32).enumerate() {
            let amax = chunk
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
                .max(floor);
            let exp = fast_log2_ceil(amax * FP4_MAX_INV);
            let s_u8 = (exp + 127).clamp(0, 254) as u8;
            s_dst[blk] = s_u8;
            let scale = ue8m0_to_f32(s_u8);
            let inv_s = 1.0 / scale;
            let p_base = blk * 16;
            for j in 0..(chunk.len() / 2) {
                let c0 = (chunk[2 * j] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let c1 = (chunk[2 * j + 1] * inv_s).clamp(-FP4_MAX, FP4_MAX);
                let n0 = f32_to_fp4_e2m1_rne(c0).unwrap_or(0) & 0x0F;
                let n1 = f32_to_fp4_e2m1_rne(c1).unwrap_or(0) & 0x0F;
                p_dst[p_base + j] = n0 | (n1 << 4);
            }
        }
        Ok(())
    }

    fn score_cpu(
        &self,
        q: &[f32],
        w_proj: &[f32],
        avail_k: usize,
        q_comp_len: usize,
        n_ih: usize,
    ) -> Vec<f32> {
        let mut scores = vec![f32::NEG_INFINITY; avail_k];
        let active = avail_k.min(q_comp_len);
        if active == 0 {
            return scores;
        }
        let p_all = self.packed.as_bytes();
        let s_all = self.scales.as_bytes();
        let packed_row = self.packed_row;
        let scale_row = self.scale_row;
        let ihd = self.ihd;

        let score_range = |start: usize, out_slice: &mut [f32]| {
            let mut k_tmp = vec![0.0_f32; ihd];
            for (rel, dst) in out_slice.iter_mut().enumerate() {
                let j = start + rel;
                let kp = &p_all[j * packed_row..(j + 1) * packed_row];
                let ks = &s_all[j * scale_row..(j + 1) * scale_row];
                for (blk, &s_u8) in ks.iter().enumerate() {
                    let sc = ue8m0_to_f32(s_u8);
                    let p0 = blk * 16;
                    let d0 = blk * 32;
                    let pairs = ((ihd - d0).min(32)) / 2;
                    for p in 0..pairs {
                        let b = kp[p0 + p];
                        k_tmp[d0 + 2 * p] = bf16_round(FP4_LUT_F32[(b & 0x0F) as usize] * sc);
                        k_tmp[d0 + 2 * p + 1] =
                            bf16_round(FP4_LUT_F32[((b >> 4) & 0x0F) as usize] * sc);
                    }
                }
                let mut sum = 0.0_f32;
                for h in 0..n_ih {
                    let q_h = &q[h * ihd..(h + 1) * ihd];
                    let mut dot = 0.0_f32;
                    for d in 0..ihd {
                        dot += q_h[d] * k_tmp[d];
                    }
                    sum += dot.max(0.0) * w_proj[h];
                }
                *dst = sum;
            }
        };

        if active >= 512 {
            let n_threads = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .min(16);
            let chunk = active.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (t, sc_chunk) in scores[..active].chunks_mut(chunk).enumerate() {
                    let start = t * chunk;
                    s.spawn(move || score_range(start, sc_chunk));
                }
            });
        } else {
            score_range(0, &mut scores[..active]);
        }
        scores
    }
}

/// O(1) rollback snapshot covering ONLY the `<= M` (`<= 8`) mutated sliding-window KV slots,
/// partial compressor states, and rolling Engram hash state (`< 650 KB` even at 1M context!).
pub struct Ds41SessionRollback {
    start_pos: usize,
    max_tokens: usize,
    win_size: usize,
    head_dim: usize,
    saved_window_slots: BTreeMap<usize, Vec<(usize, Vec<f32>)>>,
    initial_comp_states: BTreeMap<usize, CompressorState>,
    initial_engram_state: NgramHashState,
    initial_compress_lens: BTreeMap<usize, usize>,
    initial_index_lens: BTreeMap<usize, usize>,
}

/// Turn-level O(1) rollback checkpoint for full-duplex realtime sessions that run inner
/// DSpark + `verify_draft_block` (`M = 6`) cycles while remaining interruptible at ANY token
/// boundary inside the turn without clobbering `step_comp_recorder` / `step_engram_recorder`.
pub struct Ds41TurnRollback {
    start_pos: usize,
    max_tokens: usize,
    head_dim: usize,
    saved_window_slots: BTreeMap<usize, Vec<(usize, Vec<f32>)>>,
    initial_comp_states: BTreeMap<usize, CompressorState>,
    initial_engram_state: NgramHashState,
    initial_compress_lens: BTreeMap<usize, usize>,
    initial_index_lens: BTreeMap<usize, usize>,
    per_step_comp: Vec<BTreeMap<usize, CompressorState>>,
    per_step_engram: Vec<NgramHashState>,
}

/// Dynamic session KV & Engram hash cache supporting arbitrary sequence lengths up to 1M tokens.
/// All three caches (`window_kv`, `compress_kv` `288 B/slot`, `index_k` `68 B/slot`) live directly
/// in UMA [`Ds41WeightBuf`] (`MTLBuffer`) for zero-copy GPU Sparse Attention & GPU Indexer!
pub struct Ds41SessionState {
    /// Per-layer ring buffer flat `[window_size * head_dim]` FP32 in UMA `MTLBuffer`.
    window_kv: BTreeMap<usize, Ds41WeightBuf>,
    /// Per `kv_source_layer` native packed FP4+E4M3 compressed KV (`288 B/slot` for `hd=512`).
    compress_kv: BTreeMap<usize, PackedCompressKvCache>,
    /// Per `kv_source_layer` native packed FP4+UE8M0 Indexer K in UMA buffer (`68 B/slot`).
    index_k: BTreeMap<usize, PackedIndexKCache>,
    /// Per `kv_source_layer` partial-group compressor buffer (`ratio > 1`).
    comp_states: BTreeMap<usize, CompressorState>,
    /// Engram rolling n-gram state.
    engram_state: NgramHashState,
    /// Per-step compressor state snapshots recorded ONLY while a verify snapshot is armed.
    step_comp_recorder: Option<BTreeMap<usize, Vec<CompressorState>>>,
    /// Per-step Engram state snapshots recorded ONLY while a verify snapshot is armed.
    step_engram_recorder: Option<Vec<NgramHashState>>,
    /// Kept prefix of per-step compressor states from the most recent `rollback_to` commit.
    last_verify_comp_steps: BTreeMap<usize, Vec<CompressorState>>,
    /// Kept prefix of per-step Engram states from the most recent `rollback_to` commit.
    last_verify_engram_steps: Vec<NgramHashState>,
}

impl Ds41SessionState {
    fn new(cfg: &Ds41RealConfig, tok: &Ds41RuntimeTokenizer) -> Self {
        let mut window_kv = BTreeMap::new();
        let win_bytes = cfg.sliding_window * cfg.head_dim * 4;
        for lid in 0..cfg.num_hidden_layers {
            if let Ok(buf) = Ds41WeightBuf::alloc_zeroed(win_bytes) {
                window_kv.insert(lid, buf);
            }
        }
        let mut compress_kv = BTreeMap::new();
        let mut index_k = BTreeMap::new();
        let mut comp_states = BTreeMap::new();
        for &lid in &cfg.kv_source_layers {
            if let Ok(ck) = PackedCompressKvCache::new(cfg.head_dim) {
                compress_kv.insert(lid, ck);
            }
            if let Ok(ik) = PackedIndexKCache::new(cfg.index_head_dim) {
                index_k.insert(lid, ik);
            }
            let r = cfg.compress_ratio_for(lid);
            if r > 1 {
                comp_states.insert(lid, CompressorState::new(r, cfg.head_dim));
            }
        }
        let comp_pad = tok
            .engram_compressed_map()
            .get(cfg.engram_pad_token_id as usize)
            .copied()
            .unwrap_or(0);
        Self {
            window_kv,
            compress_kv,
            index_k,
            comp_states,
            engram_state: NgramHashState::new(comp_pad),
            step_comp_recorder: None,
            step_engram_recorder: None,
            last_verify_comp_steps: BTreeMap::new(),
            last_verify_engram_steps: Vec::new(),
        }
    }

    /// Captures an O(1) rollback snapshot (`< 650 KB` even at 1M context) prior to verifying
    /// `max_tokens` (`<= 8`) speculative draft tokens starting at `start_pos`.
    pub fn snapshot_for_verify(
        &mut self,
        start_pos: usize,
        max_tokens: usize,
        cfg: &Ds41RealConfig,
    ) -> Ds41SessionRollback {
        let win = cfg.sliding_window.max(1);
        let hd = cfg.head_dim;
        let mut saved_window_slots = BTreeMap::new();
        for (&lid, buf) in &self.window_kv {
            let slice = buf.as_f32_slice();
            let mut entries = Vec::with_capacity(max_tokens);
            for t in 0..max_tokens {
                let slot = (start_pos + t) % win;
                let off = slot * hd;
                if off + hd <= slice.len() {
                    entries.push((slot, slice[off..off + hd].to_vec()));
                } else {
                    entries.push((slot, vec![0.0_f32; hd]));
                }
            }
            saved_window_slots.insert(lid, entries);
        }
        let initial_compress_lens = self
            .compress_kv
            .iter()
            .map(|(&lid, c)| (lid, c.len()))
            .collect();
        let initial_index_lens = self
            .index_k
            .iter()
            .map(|(&lid, k)| (lid, k.len()))
            .collect();
        self.step_comp_recorder = Some(BTreeMap::new());
        self.step_engram_recorder = Some(Vec::with_capacity(max_tokens));
        Ds41SessionRollback {
            start_pos,
            max_tokens,
            win_size: win,
            head_dim: hd,
            saved_window_slots,
            initial_comp_states: self.comp_states.clone(),
            initial_engram_state: self.engram_state,
            initial_compress_lens,
            initial_index_lens,
        }
    }

    /// Atomically rolls back ONLY the rejected suffix `[accepted .. snap.max_tokens)` in O(1)
    /// time (zero 1M KV copying; bit-identical to never having executed the rejected tokens).
    pub fn rollback_to(
        &mut self,
        snap: Ds41SessionRollback,
        accepted: usize,
        cfg: &Ds41RealConfig,
    ) {
        let recorded_comp = self.step_comp_recorder.take().unwrap_or_default();
        let recorded_eng = self.step_engram_recorder.take().unwrap_or_default();
        let keep = accepted.min(snap.max_tokens);
        let hd = snap.head_dim;

        // 1. Restore ONLY the rejected sliding-window ring slots `(start_pos + t) % win` in reverse order.
        if keep < snap.max_tokens {
            for (lid, entries) in &snap.saved_window_slots {
                if let Some(buf) = self.window_kv.get_mut(lid) {
                    let dst = buf.as_f32_slice_mut();
                    for t in (keep..snap.max_tokens).rev() {
                        if let Some((slot, saved)) = entries.get(t) {
                            let off = slot * hd;
                            if off + hd <= dst.len() && saved.len() == hd {
                                dst[off..off + hd].copy_from_slice(saved);
                            }
                        }
                    }
                }
            }
        }

        // 2. Truncate compressed KV and Indexer K caches in O(1) back to `(start_pos + keep) / ratio`.
        let new_end = snap.start_pos + keep;
        for (&lid, cache) in &mut self.compress_kv {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                snap.initial_compress_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }
        for (&lid, cache) in &mut self.index_k {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                snap.initial_index_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }

        // 3. Restore exact partial-group compressor state for `ratio > 1`.
        if keep == 0 {
            self.comp_states = snap.initial_comp_states;
        } else {
            for (lid, init_cs) in snap.initial_comp_states {
                if let Some(hist) = recorded_comp.get(&lid)
                    && let Some(exact) = hist.get(keep - 1)
                {
                    self.comp_states.insert(lid, exact.clone());
                } else {
                    self.comp_states.insert(lid, init_cs);
                }
            }
        }

        // 4. Restore exact Engram rolling n-gram state.
        if keep == 0 {
            self.engram_state = snap.initial_engram_state;
        } else if let Some(exact_eng) = recorded_eng.get(keep - 1) {
            self.engram_state = *exact_eng;
        } else {
            self.engram_state = snap.initial_engram_state;
        }
        // Preserve kept per-step states so an outer turn-level rollback checkpoint can replay
        // arbitrary mid-block truncation boundaries without conflicting with inner verify cycles.
        self.last_verify_comp_steps = recorded_comp
            .into_iter()
            .map(|(lid, mut v)| {
                v.truncate(keep);
                (lid, v)
            })
            .collect();
        self.last_verify_engram_steps = recorded_eng.into_iter().take(keep).collect();
        let _ = snap.win_size;
    }

    /// Captures a turn-level O(1) rollback checkpoint without touching inner verify recorders.
    #[must_use]
    pub fn begin_turn_rollback(
        &self,
        start_pos: usize,
        max_tokens: usize,
        cfg: &Ds41RealConfig,
    ) -> Ds41TurnRollback {
        let win = cfg.sliding_window.max(1);
        let cap = max_tokens.min(win);
        let hd = cfg.head_dim;
        let mut saved_window_slots = BTreeMap::new();
        for (&lid, buf) in &self.window_kv {
            let slice = buf.as_f32_slice();
            let mut entries = Vec::with_capacity(cap);
            for t in 0..cap {
                let slot = (start_pos + t) % win;
                let off = slot * hd;
                if off + hd <= slice.len() {
                    entries.push((slot, slice[off..off + hd].to_vec()));
                } else {
                    entries.push((slot, vec![0.0_f32; hd]));
                }
            }
            saved_window_slots.insert(lid, entries);
        }
        let initial_compress_lens = self
            .compress_kv
            .iter()
            .map(|(&lid, c)| (lid, c.len()))
            .collect();
        let initial_index_lens = self
            .index_k
            .iter()
            .map(|(&lid, k)| (lid, k.len()))
            .collect();
        Ds41TurnRollback {
            start_pos,
            max_tokens: cap,
            head_dim: hd,
            saved_window_slots,
            initial_comp_states: self.comp_states.clone(),
            initial_engram_state: self.engram_state,
            initial_compress_lens,
            initial_index_lens,
            per_step_comp: Vec::with_capacity(cap),
            per_step_engram: Vec::with_capacity(cap),
        }
    }

    /// Records the committed per-step compressor + Engram state after one M=1 decode token.
    pub fn record_turn_single_step(&self, rb: &mut Ds41TurnRollback) {
        rb.per_step_comp.push(self.comp_states.clone());
        rb.per_step_engram.push(self.engram_state);
    }

    /// Records the `keep` committed per-step states produced by the most recent `verify_draft_block`.
    pub fn record_turn_verify_steps(&self, rb: &mut Ds41TurnRollback, keep: usize) {
        for k in 0..keep {
            let mut cs = BTreeMap::new();
            for (&lid, cur) in &self.comp_states {
                let snap_c = self
                    .last_verify_comp_steps
                    .get(&lid)
                    .and_then(|v| v.get(k))
                    .cloned()
                    .unwrap_or_else(|| cur.clone());
                cs.insert(lid, snap_c);
            }
            let eng = self
                .last_verify_engram_steps
                .get(k)
                .copied()
                .unwrap_or(self.engram_state);
            rb.per_step_comp.push(cs);
            rb.per_step_engram.push(eng);
        }
    }

    /// Atomically rolls back a realtime turn to `rb.start_pos + keep` in O(1) time.
    pub fn rollback_turn(&mut self, rb: Ds41TurnRollback, keep: usize, cfg: &Ds41RealConfig) {
        let written = rb.per_step_engram.len().min(rb.max_tokens);
        let kept_clamped = keep.min(written);
        let hd = rb.head_dim;

        if kept_clamped < written {
            for (lid, entries) in &rb.saved_window_slots {
                if let Some(buf) = self.window_kv.get_mut(lid) {
                    let dst = buf.as_f32_slice_mut();
                    for t in (kept_clamped..written).rev() {
                        if let Some((slot, saved)) = entries.get(t) {
                            let off = slot * hd;
                            if off + hd <= dst.len() && saved.len() == hd {
                                dst[off..off + hd].copy_from_slice(saved);
                            }
                        }
                    }
                }
            }
        }

        let new_end = rb.start_pos + keep;
        for (&lid, cache) in &mut self.compress_kv {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                rb.initial_compress_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }
        for (&lid, cache) in &mut self.index_k {
            let ratio = cfg.compress_ratio_for(lid);
            let target = if keep == 0 {
                rb.initial_index_lens.get(&lid).copied().unwrap_or(0)
            } else {
                new_end.checked_div(ratio).unwrap_or(0)
            };
            cache.truncate_to(target);
        }

        if keep == 0 {
            self.comp_states = rb.initial_comp_states;
            self.engram_state = rb.initial_engram_state;
        } else {
            if let Some(exact_comp) = rb.per_step_comp.get(keep - 1) {
                self.comp_states = exact_comp.clone();
            } else {
                self.comp_states = rb.initial_comp_states;
            }
            if let Some(&exact_eng) = rb.per_step_engram.get(keep - 1) {
                self.engram_state = exact_eng;
            } else {
                self.engram_state = rb.initial_engram_state;
            }
        }
    }

    fn ensure_window_kv(
        &mut self,
        layer_id: usize,
        win_bytes: usize,
    ) -> CoreResult<&mut Ds41WeightBuf> {
        if let std::collections::btree_map::Entry::Vacant(e) = self.window_kv.entry(layer_id) {
            e.insert(Ds41WeightBuf::alloc_zeroed(win_bytes)?);
        }
        self.window_kv.get_mut(&layer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41SessionState::ensure_window_kv",
                "window_kv entry missing",
            )
        })
    }

    /// Returns total live byte footprint of SWA KV + packed FP4 compressed KV + packed FP4 Indexer K.
    #[must_use]
    pub fn kv_and_indexer_bytes(&self) -> usize {
        let win_b: usize = self.window_kv.values().map(Ds41WeightBuf::len).sum();
        let comp_b: usize = self
            .compress_kv
            .values()
            .map(PackedCompressKvCache::byte_len)
            .sum();
        let idx_b: usize = self.index_k.values().map(PackedIndexKCache::byte_len).sum();
        win_b + comp_b + idx_b
    }
}

/// Transient cross-layer shared attention slots matching `SharedAttentionRuntime` in `model.py`.
#[derive(Default)]
struct SharedAttnFrame {
    active_kv_source: Option<usize>,
    topk_idxs: Vec<Vec<i32>>,
    candidates: Vec<Vec<bool>>,
}

/// Complete real DeepSeek-V4.1 inference engine backed by either `R0` SafeTensors or `R1`+ `TVQPACK`.
pub struct Ds41RealEngine {
    cfg: Ds41RealConfig,
    tokenizer: Ds41RuntimeTokenizer,
    weights: Ds41WeightProvider,
    swa_inv_freqs: Vec<f64>,
    compress_inv_freqs: Vec<f64>,
    engram_primes: [[u64; 24]; 2],
    engram_offsets: [[u64; 24]; 2],
    gpu_pipe_enabled: bool,
    dedup_total_slots: AtomicUsize,
    dedup_unique_experts: AtomicUsize,
    dedup_layers_measured: AtomicUsize,
}

impl Ds41RealEngine {
    /// Opens an `R0` direct HuggingFace SafeTensors DeepSeek-V4.1 directory.
    pub fn open_hf_dir(dir: &Path) -> CoreResult<Self> {
        let cfg = Ds41RealConfig::from_dir(dir)?;
        let tokenizer = Ds41RuntimeTokenizer::load_from_dir(dir, &cfg);
        let weights = Ds41WeightProvider::open_hf_dir(dir, cfg.clone())?;
        Ok(Self::build(cfg, tokenizer, weights))
    }

    /// Opens a sealed `TVQPACK` v1.0 DeepSeek-V4.1 directory if it carries a full model tensor
    /// catalog (`__tvqpack__.tensor_catalog` + `assets/config.json`).
    pub fn try_open_tvqpack_dir(dir: &Path) -> CoreResult<Option<Self>> {
        let Ok(cfg) = Ds41RealConfig::from_dir(dir) else {
            return Ok(None);
        };
        let Some(weights) = Ds41WeightProvider::try_open_tvqpack(dir, cfg.clone())? else {
            return Ok(None);
        };
        let tokenizer = Ds41RuntimeTokenizer::load_from_dir(dir, &cfg);
        Ok(Some(Self::build(cfg, tokenizer, weights)))
    }

    fn build(
        cfg: Ds41RealConfig,
        tokenizer: Ds41RuntimeTokenizer,
        weights: Ds41WeightProvider,
    ) -> Self {
        let swa_inv_freqs = precompute_rope_inv_freqs(
            cfg.rope_head_dim,
            0,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let compress_inv_freqs = precompute_rope_inv_freqs(
            cfg.rope_head_dim,
            cfg.original_seq_len,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let engram_primes = ds41_engram_primes();
        let engram_offsets = ds41_engram_offsets(&engram_primes);
        Self {
            cfg,
            tokenizer,
            weights,
            swa_inv_freqs,
            compress_inv_freqs,
            engram_primes,
            engram_offsets,
            gpu_pipe_enabled: std::env::var_os("TV_DS41_DISABLE_PIPE").is_none(),
            dedup_total_slots: AtomicUsize::new(0),
            dedup_unique_experts: AtomicUsize::new(0),
            dedup_layers_measured: AtomicUsize::new(0),
        }
    }

    /// Returns `true` when Apple M5 / Metal 4 NAX Tensor Core batched kernels are active.
    #[must_use]
    pub fn metal4_nax_active() -> bool {
        crate::ds41_real_metal::metal4_nax_active()
    }

    /// Resets cumulative multi-token expert deduplication telemetry counters.
    pub fn reset_verify_dedup_stats(&self) {
        self.dedup_total_slots.store(0, Ordering::Relaxed);
        self.dedup_unique_experts.store(0, Ordering::Relaxed);
        self.dedup_layers_measured.store(0, Ordering::Relaxed);
    }

    /// Returns cumulative multi-token expert deduplication stats recorded by `Ds41VerifyPipe` / batched MoE.
    #[must_use]
    pub fn verify_dedup_stats(&self) -> Ds41VerifyDedupStats {
        Ds41VerifyDedupStats {
            total_routed_slots: self.dedup_total_slots.load(Ordering::Relaxed),
            unique_routed_experts: self.dedup_unique_experts.load(Ordering::Relaxed),
            layers_measured: self.dedup_layers_measured.load(Ordering::Relaxed),
        }
    }

    #[must_use]
    pub(crate) fn swa_inv_freqs(&self) -> &[f64] {
        &self.swa_inv_freqs
    }

    /// Enables or disables the 1-sync-per-layer pipelined Metal decode path (default: enabled).
    pub fn set_gpu_pipe_enabled(&mut self, enabled: bool) {
        self.gpu_pipe_enabled = enabled;
    }

    #[must_use]
    pub const fn config(&self) -> &Ds41RealConfig {
        &self.cfg
    }

    #[must_use]
    pub const fn tokenizer(&self) -> &Ds41RuntimeTokenizer {
        &self.tokenizer
    }

    #[must_use]
    pub const fn weights(&self) -> &Ds41WeightProvider {
        &self.weights
    }

    /// Returns the number of live NVIDIA CUDA GPUs participating in DS41 Expert Parallelism (`0` if inactive).
    #[must_use]
    pub fn cuda_ep_gpu_count() -> usize {
        cuda_ds41_gpu_count()
    }

    #[must_use]
    pub fn backend_label(&self) -> &'static str {
        let is_metal = cfg!(all(
            any(target_os = "macos", target_os = "ios"),
            feature = "metal"
        ));
        if is_metal {
            return if self.weights.is_tvqpack() {
                "tvqpack-ds41-metal"
            } else {
                "hf-ds41-r0-metal"
            };
        }
        let cuda_gpus = cuda_ds41_gpu_count();
        if cuda_gpus >= 2 {
            return if self.weights.is_tvqpack() {
                "tvqpack-ds41-cuda-ep"
            } else {
                "hf-ds41-r0-cuda-ep"
            };
        }
        if cuda_gpus == 1 {
            return if self.weights.is_tvqpack() {
                "tvqpack-ds41-cuda"
            } else {
                "hf-ds41-r0-cuda"
            };
        }
        if self.weights.is_tvqpack() {
            "tvqpack-ds41-cpu"
        } else {
            "hf-ds41-r0-cpu"
        }
    }

    #[must_use]
    pub fn new_session(&self) -> Ds41SessionState {
        Ds41SessionState::new(&self.cfg, &self.tokenizer)
    }

    /// Computes Engram row IDs for each token in `input_ids` for every configured Engram layer.
    fn compute_engram_hashes(
        &self,
        input_ids: &[u32],
        state: &mut NgramHashState,
        recorder: Option<&mut Vec<NgramHashState>>,
    ) -> Vec<Vec<Vec<u64>>> {
        let n_eng_layers = self.cfg.engram_layer_ids.len();
        let n_cols = self.cfg.engram_n_hash_cols();
        if n_eng_layers == 0 || n_cols == 0 {
            return Vec::new();
        }
        let mults = [DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L14_MULTS];
        let comp_map = self.tokenizer.engram_compressed_map();
        let mut out = Vec::with_capacity(input_ids.len());
        let mut rec = recorder;

        for &raw_id in input_ids {
            let is_text = raw_id != self.cfg.image_token_id;
            let comp_id = if is_text {
                comp_map.get(raw_id as usize).copied().unwrap_or(0)
            } else {
                0
            };
            let window = state.step(comp_id, is_text);
            if let Some(ref mut hist) = rec {
                hist.push(*state);
            }
            let mut per_layer = Vec::with_capacity(n_eng_layers);
            for l_idx in 0..n_eng_layers {
                let m = mults[l_idx % 2];
                let p0 = window[0].wrapping_mul(m[0]);
                let p1 = window[1].wrapping_mul(m[1]);
                let p2 = window[2].wrapping_mul(m[2]);
                let p3 = window[3].wrapping_mul(m[3]);
                let hashes = [p0 ^ p1, (p0 ^ p1) ^ p2, ((p0 ^ p1) ^ p2) ^ p3];
                let row_cap = self
                    .cfg
                    .engram_num_embeddings
                    .get(l_idx)
                    .copied()
                    .unwrap_or(1)
                    .max(1);
                let mut cols = Vec::with_capacity(n_cols);
                for c in 0..n_cols {
                    let ord = (c / self.cfg.engram_n_heads.max(1)).min(2);
                    let h_val = hashes[ord];
                    let row_id = if c < 24 && l_idx < 2 && row_cap > 16_000_000 {
                        let prime = self.engram_primes[l_idx][c];
                        let rem = h_val.rem_euclid(prime as i64) as u64;
                        self.engram_offsets[l_idx][c] + rem
                    } else {
                        h_val.rem_euclid(row_cap as i64) as u64
                    };
                    cols.push(row_id);
                }
                per_layer.push(cols);
            }
            out.push(per_layer);
        }
        let _ = DS41_ENGRAM_DEAD;
        out
    }

    /// Executes a full exact 40-layer (or 8-layer micro) forward step over `input_ids` starting at
    /// `start_pos`, returning the final-position FP32 vocabulary logits `[vocab_size]`.
    pub fn forward_logits(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
    ) -> CoreResult<Vec<f32>> {
        if input_ids.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_logits",
                "input_ids must be non-empty",
            ));
        }
        if start_pos + input_ids.len() > self.cfg.max_position_embeddings {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_logits",
                format!(
                    "sequence length {} exceeds 1M baseline {}",
                    start_pos + input_ids.len(),
                    self.cfg.max_position_embeddings
                ),
            ));
        }

        // Execute all layers through the pipelined zero-sync Metal decode path + 0-sync `lm_head`
        // when decoding single tokens (`seqlen == 1 && start_pos > 0`).
        let (h_streams, pre_mixes, maybe_logits, _) = self.forward_layers_impl(
            input_ids,
            start_pos,
            0..self.cfg.num_hidden_layers,
            session,
            true,
            false,
        )?;
        if let Some(mut logits_all) = maybe_logits
            && let Some(last) = logits_all.pop()
        {
            return Ok(last);
        }

        // Fallback / prefill: collapse final 4 streams with last layer's `ffn_pre`, apply final RMSNorm, project `lm_head`.
        let last = input_ids.len() - 1;
        let final_h = hc_pre(&h_streams[last], &pre_mixes[last], self.cfg.hidden_size)?;
        let norm_w = self.weights.load_final_norm()?;
        let final_normed = rms_norm_bf16(&final_h, &norm_w, self.cfg.rms_norm_eps);
        let lm_head = self.weights.load_lm_head()?;
        linear_vec(&final_normed, &lm_head, false)
    }

    /// Executes a batched forward step over `input_ids` (`M = 1..=8` speculative verification or
    /// arbitrary prefill) starting at `start_pos`, returning FP32 vocabulary logits `[M][vocab_size]`
    /// for EVERY position in `input_ids`.
    ///
    /// When `2 <= M <= DS41_VERIFY_MAX_BATCH && start_pos > 0`, engages [`Ds41VerifyPipe`] with
    /// Metal 4 NAX Tensor Cores, multi-token GPU expert deduplication, and 0-extra-sync `lm_head`.
    pub fn forward_batch_logits(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let (logits, _) =
            self.forward_batch_logits_with_hiddens(input_ids, start_pos, session, false)?;
        Ok(logits)
    }

    /// Same as [`Self::forward_batch_logits`], additionally returning `main_hiddens`
    /// (`[M][n_targets * dim]`) captured from `cfg.dspark_target_layer_ids` (`[37, 38, 39]`)
    /// matching `inference/model.py` lines 1268-1275 for the DSpark `mtp.0..2` drafter.
    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_batch_logits_with_hiddens(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
        capture_target_layers: bool,
    ) -> CoreResult<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        if input_ids.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_batch_logits",
                "input_ids must be non-empty",
            ));
        }
        if start_pos + input_ids.len() > self.cfg.max_position_embeddings {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_batch_logits",
                format!(
                    "sequence length {} exceeds 1M baseline {}",
                    start_pos + input_ids.len(),
                    self.cfg.max_position_embeddings
                ),
            ));
        }
        let (h_streams, pre_mixes, maybe_logits, main_hiddens) = self.forward_layers_impl(
            input_ids,
            start_pos,
            0..self.cfg.num_hidden_layers,
            session,
            true,
            capture_target_layers,
        )?;
        if let Some(logits_all) = maybe_logits {
            return Ok((logits_all, main_hiddens));
        }
        let norm_w = self.weights.load_final_norm()?;
        let lm_head = self.weights.load_lm_head()?;
        let mut normed_all = Vec::with_capacity(input_ids.len());
        for t in 0..input_ids.len() {
            let fh = hc_pre(&h_streams[t], &pre_mixes[t], self.cfg.hidden_size)?;
            normed_all.push(rms_norm_bf16(&fh, &norm_w, self.cfg.rms_norm_eps));
        }
        let logits_all = linear_batch_vecs(&normed_all, &lm_head, false)?;
        Ok((logits_all, main_hiddens))
    }

    /// Executes one atomic speculative verification cycle over `block_ids = [cur_tok, d1, ..., dK]`
    /// (`2 <= block_ids.len() <= DS41_VERIFY_MAX_BATCH`) at `start_pos > 0`:
    /// 1. Takes an O(1) rollback snapshot (`< 650 KB` even at 1M context).
    /// 2. Verifies all `M` tokens in ONE batched Metal 4 NAX + expert-deduplicated forward pass.
    /// 3. Compares `d_i` (`block_ids[i + 1]`) against exact backbone prediction from `logits[i]`.
    /// 4. Atomically rolls back ONLY rejected suffix slots `[accepted + 1 .. M)`.
    /// 5. Always emits `accepted_draft_count + 1` verified tokens (accepted drafts + bonus/correction).
    pub fn verify_draft_block(
        &self,
        block_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
        temperature: f32,
        capture_target_layers: bool,
    ) -> CoreResult<Ds41VerifyStepResult> {
        let m = block_ids.len();
        if !(2..=DS41_VERIFY_MAX_BATCH).contains(&m) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::verify_draft_block",
                format!("verify block length {m} must be in 2..={DS41_VERIFY_MAX_BATCH}"),
            ));
        }
        if start_pos == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::verify_draft_block",
                "verify_draft_block requires start_pos > 0 (prefill first)",
            ));
        }
        let snap = session.snapshot_for_verify(start_pos, m, &self.cfg);
        let (logits_all, mut main_hiddens) = self.forward_batch_logits_with_hiddens(
            block_ids,
            start_pos,
            session,
            capture_target_layers,
        )?;
        let draft_len = m - 1;
        let mut emitted = Vec::with_capacity(m);
        let mut accepted_drafts = 0_usize;
        let mut last_idx = 0_usize;

        for i in 0..draft_len {
            let pos_next = start_pos + i + 1;
            let target_tok =
                sample_logits_deterministic(&logits_all[i], temperature, pos_next as u64);
            if target_tok == block_ids[i + 1] {
                emitted.push(target_tok);
                accepted_drafts += 1;
                last_idx = i + 1;
            } else {
                emitted.push(target_tok);
                last_idx = i;
                break;
            }
        }
        if accepted_drafts == draft_len {
            let pos_bonus = start_pos + m;
            let bonus_tok =
                sample_logits_deterministic(&logits_all[draft_len], temperature, pos_bonus as u64);
            emitted.push(bonus_tok);
            last_idx = draft_len;
        }

        let keep = accepted_drafts + 1;
        session.rollback_to(snap, keep, &self.cfg);
        if main_hiddens.len() > keep {
            main_hiddens.truncate(keep);
        }
        let next_token = emitted.last().copied().unwrap_or(self.cfg.eos_token_id);
        Ok(Ds41VerifyStepResult {
            emitted_tokens: emitted,
            accepted_draft_count: accepted_drafts,
            new_pos: start_pos + keep,
            next_token,
            last_logits: logits_all[last_idx].clone(),
            accepted_main_hiddens: main_hiddens,
        })
    }

    /// Executes `embed -> layers[layer_range]` and returns the 4-stream hidden states + `pre_mix`
    /// vectors (used by full `forward_logits` and partial-shard layer verification).
    #[allow(clippy::type_complexity)]
    pub fn forward_layers_range(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        session: &mut Ds41SessionState,
    ) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
        let (h_streams, pre_mixes, _, _) =
            self.forward_layers_impl(input_ids, start_pos, layer_range, session, false, false)?;
        Ok((h_streams, pre_mixes))
    }

    #[allow(clippy::type_complexity, clippy::too_many_lines)]
    fn forward_layers_impl(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        session: &mut Ds41SessionState,
        finish_lm_head: bool,
        capture_target_layers: bool,
    ) -> CoreResult<(
        Vec<Vec<f32>>,
        Vec<[f32; 4]>,
        Option<Vec<Vec<f32>>>,
        Vec<Vec<f32>>,
    )> {
        let seqlen = input_ids.len();
        let dim = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let engram_hashes = self.compute_engram_hashes(
            input_ids,
            &mut session.engram_state,
            session.step_engram_recorder.as_mut(),
        );

        let mut h_streams: Vec<Vec<f32>> = Vec::with_capacity(seqlen);
        for &tid in input_ids {
            let emb = self.weights.read_embed_row(tid)?;
            let mut expanded = Vec::with_capacity(hc * dim);
            for _ in 0..hc {
                expanded.extend_from_slice(&emb);
            }
            h_streams.push(expanded);
        }
        let mut pre_mixes: Vec<[f32; 4]> = vec![DS41_INIT_PRE_MIX; seqlen];
        let mut shared = SharedAttnFrame::default();
        let has_image = input_ids.contains(&self.cfg.image_token_id);

        // Uninterrupted 40-layer pipelined Metal `Ds41VerifyPipe` for BOTH `M=1` (+24% faster by
        // staying resident across all 8 `kv_source`/`index_source` layers with concurrent MoE) AND
        // batched speculative `M=2..8`! Multimodal image tokens use `Ds41DecodePipe` (`gate_bias_vl`).
        let m1_legacy_pipe = std::env::var_os("TV_DS41_M1_LEGACY_PIPE").is_some();
        let use_gpu_pipe =
            seqlen == 1 && start_pos > 0 && self.gpu_pipe_enabled && (has_image || m1_legacy_pipe);
        let use_verify_pipe = (1..=DS41_VERIFY_MAX_BATCH).contains(&seqlen)
            && start_pos > 0
            && self.gpu_pipe_enabled
            && !has_image
            && !(seqlen == 1 && m1_legacy_pipe);
        let half_rd = self.swa_inv_freqs.len();
        let swa_sincos: Vec<(f32, f32)> = if use_gpu_pipe || use_verify_pipe {
            let mut flat = Vec::with_capacity(seqlen * half_rd);
            for m in 0..seqlen {
                for (s, c) in precompute_rope_sincos(start_pos + m, &self.swa_inv_freqs) {
                    flat.push((s as f32, c as f32));
                }
            }
            flat
        } else {
            Vec::new()
        };
        let comp_sincos: Vec<(f32, f32)> = if use_gpu_pipe || use_verify_pipe {
            let mut flat = Vec::with_capacity(seqlen * half_rd);
            for m in 0..seqlen {
                for (s, c) in precompute_rope_sincos(start_pos + m, &self.compress_inv_freqs) {
                    flat.push((s as f32, c as f32));
                }
            }
            flat
        } else {
            Vec::new()
        };
        let max_q_out = self.cfg.num_attention_heads * self.cfg.head_dim;
        let max_mid = self
            .cfg
            .q_lora_rank
            .max(self.cfg.o_groups * self.cfg.o_lora_rank)
            .max(dim);
        let max_inter = self
            .cfg
            .moe_intermediate_size
            .saturating_mul(self.cfg.n_shared_experts.max(1))
            .max(self.cfg.moe_intermediate_size);
        let max_routed_plus_shared = self.cfg.num_experts_per_tok + 1;
        let max_experts = self.cfg.n_routed_experts.max(16);
        let max_comp_idxs = self.cfg.index_topk.max(16);
        let max_vocab = if finish_lm_head {
            self.cfg.vocab_size
        } else {
            0
        };
        let scoring_mode: u32 = match self.cfg.scoring_func.as_str() {
            "sigmoid" => 1,
            "softmax" => 2,
            _ => 0,
        };
        let gate_inv_temp = 1.0_f32 / self.cfg.gate_temp.max(1e-6);

        // Pre-identify active Engram layers in `layer_range` and prefetch their SSD rows at `t = 0`
        // concurrently while the GPU runs earlier layers (0.00 ms Engram I/O stall!).
        let mut prefetch_targets: Vec<(usize, usize)> = Vec::new();
        for lid in layer_range.clone() {
            if let Some(eng_idx) = self.cfg.engram_layer_index(lid)
                && self.weights.has_engram_layer(lid)
                && input_ids.iter().any(|&tid| tid != self.cfg.image_token_id)
            {
                prefetch_targets.push((lid, eng_idx));
            }
        }

        let mut pipe: Option<Ds41DecodePipe> = None;
        let mut vpipe: Option<Ds41VerifyPipe> = None;
        let mut prev_experts: Vec<Arc<Ds41ExpertWeights>> = Vec::new();
        let mut prev_lw: Option<Arc<Ds41LayerFixedWeights>> = None;
        let mut main_hiddens: Vec<Vec<f32>> =
            if capture_target_layers && !self.cfg.dspark_target_layer_ids.is_empty() {
                vec![Vec::with_capacity(self.cfg.dspark_target_layer_ids.len() * dim); seqlen]
            } else {
                Vec::new()
            };

        std::thread::scope(|scope| -> CoreResult<()> {
            let mut engram_jobs: BTreeMap<
                usize,
                std::thread::ScopedJoinHandle<'_, CoreResult<Vec<Option<Vec<f32>>>>>,
            > = BTreeMap::new();
            for &(lid, eng_idx) in &prefetch_targets {
                let hashes_ref = &engram_hashes;
                let img_tok = self.cfg.image_token_id;
                let handle = scope.spawn(move || {
                    let mut rows_per_tok = Vec::with_capacity(seqlen);
                    for (t, &tid) in input_ids.iter().enumerate() {
                        if tid != img_tok {
                            rows_per_tok.push(Some(
                                self.weights
                                    .gather_engram_rows(lid, &hashes_ref[t][eng_idx])?,
                            ));
                        } else {
                            rows_per_tok.push(None);
                        }
                    }
                    Ok(rows_per_tok)
                });
                engram_jobs.insert(lid, handle);
            }

            for layer_id in layer_range {
                let lw = self.weights.load_layer_fixed(layer_id)?;
                let prof_layer = (std::env::var_os("TV_DS41_PROFILE_ALL_LAYERS").is_some()
                    || (std::env::var_os("TV_DS41_PROFILE_LAYER").is_some() && layer_id == 0))
                    && start_pos > 0;

                // Optional Engram SSD lookup (already prefetched at `t = 0`) + 4-stream gated injection.
                if let Some(eng_idx) = self.cfg.engram_layer_index(layer_id)
                    && let Some(ref eng_w) = lw.engram
                {
                    if let Some(mut p) = pipe.take() {
                        let (h4, pm) = p.sync_read_state()?;
                        h_streams[0] = h4;
                        pre_mixes[0] = pm;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    if let Some(mut vp) = vpipe.take() {
                        let (hs, pms) = vp.sync_read_state()?;
                        h_streams = hs;
                        pre_mixes = pms;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    let prefetched: Option<Vec<Option<Vec<f32>>>> =
                        if let Some(job) = engram_jobs.remove(&layer_id) {
                            Some(job.join().unwrap_or_else(|_| {
                                Err(CoreError::IoError(
                                    "Engram prefetch worker panicked".to_string(),
                                ))
                            })?)
                        } else {
                            None
                        };
                    for t in 0..seqlen {
                        if input_ids[t] != self.cfg.image_token_id {
                            if let Some(Some(rows)) = prefetched.as_ref().and_then(|v| v.get(t)) {
                                self.apply_engram_token_with_rows(rows, eng_w, &mut h_streams[t])?;
                            } else {
                                self.apply_engram_token(
                                    layer_id,
                                    &engram_hashes[t][eng_idx],
                                    eng_w,
                                    &mut h_streams[t],
                                )?;
                            }
                        }
                    }
                }

                // Capture DSpark target-layer attention inputs (`h.mean(dim=2)` AFTER Engram, BEFORE attention).
                if capture_target_layers && self.cfg.dspark_target_layer_ids.contains(&layer_id) {
                    if let Some(ref mut p) = pipe {
                        let (h4, pm) = p.sync_read_state()?;
                        h_streams[0] = h4;
                        pre_mixes[0] = pm;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    if let Some(ref mut vp) = vpipe {
                        let (hs, pms) = vp.sync_read_state()?;
                        h_streams = hs;
                        pre_mixes = pms;
                        prev_experts.clear();
                        prev_lw = None;
                    }
                    let inv_hc = 1.0_f32 / (hc as f32);
                    for t in 0..seqlen {
                        for d in 0..dim {
                            let mut s = 0.0_f32;
                            for c in 0..hc {
                                s += h_streams[t][c * dim + d];
                            }
                            main_hiddens[t].push(bf16_round(s * inv_hc));
                        }
                    }
                }

                // Fast path A: `M = 1` 1-sync-per-layer pipelined GPU decode.
                let pipe_eligible = use_gpu_pipe
                    && !self.cfg.is_kv_source(layer_id)
                    && !self.cfg.is_index_source(layer_id);
                if pipe_eligible {
                    if pipe.is_none() {
                        pipe = Ds41DecodePipe::try_begin(
                            &h_streams[0],
                            &pre_mixes[0],
                            dim,
                            max_q_out,
                            max_q_out,
                            max_mid,
                            max_inter,
                            max_routed_plus_shared,
                            max_experts,
                            max_comp_idxs,
                            max_vocab,
                        )
                        .transpose()?;
                    }
                    if let Some(ref mut p) = pipe {
                        let t_p0 = Instant::now();
                        let win = self.cfg.sliding_window;
                        let win_bytes = win * self.cfg.head_dim * 4;
                        let _ = session.ensure_window_kv(layer_id, win_bytes)?;
                        let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                            return Err(CoreError::InvalidLayout("window_kv"));
                        };
                        let ratio = self.cfg.compress_ratio_for(layer_id);
                        let sincos = if ratio > 0 { &comp_sincos } else { &swa_sincos };
                        let (comp_packed, comp_scales, comp_len, comp_idxs, comp_offset) =
                            if ratio > 0 {
                                let kv_src = shared.active_kv_source.unwrap_or(layer_id);
                                let cc = session.compress_kv.get(&kv_src);
                                (
                                    cc.map(|c| &c.packed),
                                    cc.map(|c| &c.scales),
                                    cc.map_or(0, PackedCompressKvCache::len),
                                    shared.topk_idxs.first().map_or(&[][..], Vec::as_slice),
                                    self.cfg.sliding_window as i32,
                                )
                            } else {
                                (None, None, 0, &[][..], 0)
                            };
                        let window_slot = start_pos % win;
                        let win_valid = (start_pos + 1).min(win);
                        let is_img = input_ids[0] == self.cfg.image_token_id;
                        if let Some(route_res) = p.try_run_layer_attn_through_gate(
                            &lw,
                            window_kv_buf,
                            window_slot,
                            win_valid,
                            comp_packed,
                            comp_scales,
                            comp_idxs,
                            comp_offset,
                            comp_len,
                            sincos,
                            self.cfg.num_attention_heads,
                            self.cfg.head_dim,
                            self.cfg.o_groups,
                            self.cfg.o_lora_rank,
                            is_img,
                            self.cfg.n_routed_experts,
                            self.cfg.num_experts_per_tok,
                            gate_inv_temp,
                            self.cfg.routed_scaling_factor,
                            scoring_mode,
                            self.cfg.norm_topk_prob,
                            self.cfg.rms_norm_eps,
                        ) {
                            let (expert_ids, route_weights) = route_res?;
                            let attn_gate_us = t_p0.elapsed().as_secs_f64() * 1e6;
                            prev_experts.clear();
                            prev_lw = None;

                            let t_e0 = Instant::now();
                            let experts = self
                                .weights
                                .load_routed_experts_batch(layer_id, &expert_ids)?;
                            let routed_refs: Vec<(&Ds41ExpertWeights, f32)> = experts
                                .iter()
                                .zip(route_weights.iter())
                                .map(|(arc, &rw)| (arc.as_ref(), rw))
                                .collect();
                            if let Some(enc_res) = p.try_encode_layer_moe_and_hc_post(
                                &routed_refs,
                                &lw.shared_w1,
                                &lw.shared_w2,
                                &lw.shared_w3,
                                self.cfg.swiglu_limit,
                            ) {
                                enc_res?;
                                prev_experts = experts;
                                prev_lw = Some(lw);
                                if prof_layer {
                                    let moe_q_us = t_e0.elapsed().as_secs_f64() * 1e6;
                                    eprintln!(
                                        "PROFILE_L{layer_id}_PIPE pos={start_pos}: attn_to_gate={attn_gate_us:.0}us load_and_queue_moe={moe_q_us:.0}us"
                                    );
                                }
                                continue;
                            }

                            let normed_x = p.read_normed_x()?;
                            let (h4_post_attn, _) = p.sync_read_state()?;
                            pipe = None;
                            let ffn_coeffs =
                                ds_hc_compute_coeffs_validated(&h4_post_attn, &lw.hc_ffn)?;
                            let mut moe_out = vec![0.0_f32; dim];
                            for (exp, &rw) in experts.iter().zip(route_weights.iter()) {
                                let out = self.run_expert_swiglu(
                                    &normed_x,
                                    &exp.w1,
                                    &exp.w2,
                                    &exp.w3,
                                    Some(rw),
                                )?;
                                for d in 0..dim {
                                    moe_out[d] += out[d];
                                }
                            }
                            let shared_out = self.run_expert_swiglu(
                                &normed_x,
                                &lw.shared_w1,
                                &lw.shared_w2,
                                &lw.shared_w3,
                                None,
                            )?;
                            for d in 0..dim {
                                moe_out[d] = bf16_round(moe_out[d] + shared_out[d]);
                            }
                            let updated = hc_post_comb(
                                &h4_post_attn,
                                &moe_out,
                                &ffn_coeffs.post,
                                &ffn_coeffs.comb,
                                dim,
                            )?;
                            h_streams[0] = updated.into_iter().map(bf16_round).collect();
                            pre_mixes[0] = ffn_coeffs.pre;
                            continue;
                        }
                    }
                }

                // Fast path B: Batched `M = 2..=8` Metal 4 NAX + Multi-Token Expert-Deduplicated Verify Pipe!
                // Phase 2E keeps `vpipe` ALIVE across ALL 40 layers including the 8 `kv_source`/`index_source`
                // layers (`L2, L8, L14, L20, L24, L28, L32, L36`), overlapping MoE across every boundary!
                if use_verify_pipe {
                    if vpipe.is_none() {
                        let mut h4_flat = Vec::with_capacity(seqlen * hc * dim);
                        for hs in &h_streams {
                            h4_flat.extend_from_slice(hs);
                        }
                        vpipe = Ds41VerifyPipe::try_begin(
                            &h4_flat,
                            &pre_mixes,
                            seqlen,
                            dim,
                            max_q_out,
                            max_mid,
                            max_inter,
                            max_experts,
                            max_comp_idxs,
                            max_vocab,
                        )
                        .transpose()?;
                    }
                    if let Some(ref mut vp) = vpipe {
                        let t_v0 = Instant::now();
                        let win = self.cfg.sliding_window;
                        let hd = self.cfg.head_dim;
                        let win_bytes = win * hd * 4;
                        let _ = session.ensure_window_kv(layer_id, win_bytes)?;
                        let ratio = self.cfg.compress_ratio_for(layer_id);
                        let sincos_flat = if ratio > 0 { &comp_sincos } else { &swa_sincos };
                        let is_src_layer =
                            self.cfg.is_kv_source(layer_id) || self.cfg.is_index_source(layer_id);

                        let dedup_opt = if is_src_layer {
                            let need_comp = ratio > 0
                                && self.cfg.is_kv_source(layer_id)
                                && lw.compressor.is_some();
                            let need_idx = ratio > 0
                                && self.cfg.is_index_source(layer_id)
                                && lw.indexer.is_some()
                                && (start_pos + seqlen) / ratio > 0;
                            let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                                return Err(CoreError::InvalidLayout("window_kv"));
                            };
                            if let Some(pre_res) = vp.try_run_layer_source_qkv_and_precomp(
                                &lw,
                                window_kv_buf,
                                win,
                                start_pos,
                                sincos_flat,
                                half_rd,
                                self.cfg.num_attention_heads,
                                hd,
                                self.cfg.o_groups,
                                self.cfg.o_lora_rank,
                                self.cfg.n_routed_experts,
                                self.cfg.num_experts_per_tok,
                                gate_inv_temp,
                                self.cfg.routed_scaling_factor,
                                scoring_mode,
                                self.cfg.norm_topk_prob,
                                self.cfg.rms_norm_eps,
                                need_comp,
                                ratio,
                                need_idx,
                            ) {
                                let pre_out = pre_res?;
                                prev_experts.clear();
                                prev_lw = None;

                                let precomp = PrecomputedHostAttn {
                                    comp_kvs: pre_out.comp_kvs,
                                    comp_scores: pre_out.comp_gates.map(|raw| {
                                        raw.into_iter()
                                            .map(|s_raw| {
                                                if s_raw.len() == 1 {
                                                    vec![s_raw[0]; hd]
                                                } else {
                                                    s_raw
                                                }
                                            })
                                            .collect()
                                    }),
                                    idx_q: pre_out.idx_q,
                                    idx_w_proj: pre_out.idx_w_proj,
                                };
                                let (comp_kv_src, comp_idxs_all): (Option<usize>, Vec<Vec<i32>>) =
                                    if ratio > 0 {
                                        let (kv_src, idxs) = self.forward_compress_kv(
                                            layer_id,
                                            &pre_out.xs,
                                            &pre_out.qrs,
                                            start_pos,
                                            win as i32,
                                            ratio,
                                            &self.compress_inv_freqs,
                                            &lw,
                                            session,
                                            &mut shared,
                                            precomp,
                                        )?;
                                        (Some(kv_src), idxs)
                                    } else {
                                        (None, Vec::new())
                                    };

                                let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                                    return Err(CoreError::InvalidLayout("window_kv"));
                                };
                                let (
                                    comp_packed,
                                    comp_scales,
                                    comp_len,
                                    comp_stride,
                                    n_comp,
                                    comp_offset,
                                    comp_idxs_flat,
                                ) = if ratio > 0 {
                                    let cc = comp_kv_src.and_then(|s| session.compress_kv.get(&s));
                                    let max_row =
                                        comp_idxs_all.iter().map(Vec::len).max().unwrap_or(0);
                                    let stride = max_row.max(1);
                                    let mut flat = vec![-1_i32; seqlen * stride];
                                    for (m, row) in comp_idxs_all.iter().enumerate().take(seqlen) {
                                        flat[m * stride..m * stride + row.len()]
                                            .copy_from_slice(row);
                                    }
                                    (
                                        cc.map(|c| &c.packed),
                                        cc.map(|c| &c.scales),
                                        cc.map_or(0, PackedCompressKvCache::len),
                                        stride,
                                        max_row,
                                        win as i32,
                                        flat,
                                    )
                                } else {
                                    (None, None, 0, 1, 0, 0, Vec::new())
                                };
                                vp.try_run_layer_post_qkv_through_gate_dedup(
                                    &lw,
                                    window_kv_buf,
                                    win,
                                    start_pos,
                                    comp_packed,
                                    comp_scales,
                                    &comp_idxs_flat,
                                    comp_stride,
                                    n_comp,
                                    comp_offset,
                                    comp_len,
                                    sincos_flat,
                                    half_rd,
                                    self.cfg.num_attention_heads,
                                    hd,
                                    self.cfg.o_groups,
                                    self.cfg.o_lora_rank,
                                    self.cfg.n_routed_experts,
                                    self.cfg.num_experts_per_tok,
                                    gate_inv_temp,
                                    self.cfg.routed_scaling_factor,
                                    scoring_mode,
                                    self.cfg.norm_topk_prob,
                                    self.cfg.rms_norm_eps,
                                )
                            } else {
                                None
                            }
                        } else {
                            let Some(window_kv_buf) = session.window_kv.get(&layer_id) else {
                                return Err(CoreError::InvalidLayout("window_kv"));
                            };
                            let (
                                comp_packed,
                                comp_scales,
                                comp_len,
                                comp_stride,
                                n_comp,
                                comp_offset,
                                comp_idxs_flat,
                            ) = if ratio > 0 {
                                let kv_src = shared.active_kv_source.unwrap_or(layer_id);
                                let cc = session.compress_kv.get(&kv_src);
                                let max_row =
                                    shared.topk_idxs.iter().map(Vec::len).max().unwrap_or(0);
                                let stride = max_row.max(1);
                                let mut flat = vec![-1_i32; seqlen * stride];
                                for (m, row) in shared.topk_idxs.iter().enumerate().take(seqlen) {
                                    flat[m * stride..m * stride + row.len()].copy_from_slice(row);
                                }
                                (
                                    cc.map(|c| &c.packed),
                                    cc.map(|c| &c.scales),
                                    cc.map_or(0, PackedCompressKvCache::len),
                                    stride,
                                    max_row,
                                    win as i32,
                                    flat,
                                )
                            } else {
                                (None, None, 0, 1, 0, 0, Vec::new())
                            };
                            vp.try_run_layer_attn_through_gate_dedup(
                                &lw,
                                window_kv_buf,
                                win,
                                start_pos,
                                comp_packed,
                                comp_scales,
                                &comp_idxs_flat,
                                comp_stride,
                                n_comp,
                                comp_offset,
                                comp_len,
                                sincos_flat,
                                half_rd,
                                self.cfg.num_attention_heads,
                                hd,
                                self.cfg.o_groups,
                                self.cfg.o_lora_rank,
                                self.cfg.n_routed_experts,
                                self.cfg.num_experts_per_tok,
                                gate_inv_temp,
                                self.cfg.routed_scaling_factor,
                                scoring_mode,
                                self.cfg.norm_topk_prob,
                                self.cfg.rms_norm_eps,
                            )
                        };

                        if let Some(dedup_res) = dedup_opt {
                            let dedup = dedup_res?;
                            let attn_gate_us = t_v0.elapsed().as_secs_f64() * 1e6;
                            prev_experts.clear();
                            prev_lw = None;

                            let n_unique = dedup.unique_expert_ids.len();
                            self.dedup_total_slots.fetch_add(
                                seqlen * self.cfg.num_experts_per_tok,
                                Ordering::Relaxed,
                            );
                            self.dedup_unique_experts
                                .fetch_add(n_unique, Ordering::Relaxed);
                            self.dedup_layers_measured.fetch_add(1, Ordering::Relaxed);

                            let t_e0 = Instant::now();
                            let experts = self
                                .weights
                                .load_routed_experts_batch(layer_id, &dedup.unique_expert_ids)?;
                            let routed_refs: Vec<(
                                &Ds41ExpertWeights,
                                u32,
                                [f32; DS41_VERIFY_MAX_BATCH],
                            )> = experts
                                .iter()
                                .zip(dedup.unique_masks.iter())
                                .zip(dedup.unique_weights.iter())
                                .map(|((arc, &mask), &w8)| (arc.as_ref(), mask, w8))
                                .collect();
                            if let Some(enc_res) = vp.try_encode_layer_moe_dedup_and_hc_post(
                                &routed_refs,
                                &lw.shared_w1,
                                &lw.shared_w2,
                                &lw.shared_w3,
                                self.cfg.swiglu_limit,
                            ) {
                                enc_res?;
                                prev_experts = experts;
                                prev_lw = Some(lw);
                                if prof_layer {
                                    let moe_q_us = t_e0.elapsed().as_secs_f64() * 1e6;
                                    let tag = if is_src_layer { "VPIPE_SRC" } else { "VPIPE" };
                                    eprintln!(
                                        "PROFILE_L{layer_id}_{tag} M={seqlen} pos={start_pos} unique={n_unique}/{}: attn_to_gate={attn_gate_us:.0}us load_and_queue_moe={moe_q_us:.0}us",
                                        seqlen * self.cfg.num_experts_per_tok
                                    );
                                }
                                continue;
                            }

                            // Non-GPU expert fallback: flush `vpipe` cleanly and run host MoE.
                            let (h_after_attn, pms_after_attn) = vp.sync_read_state()?;
                            h_streams = h_after_attn;
                            pre_mixes = pms_after_attn;
                            vpipe = None;
                            for t in 0..seqlen {
                                let ffn_coeffs =
                                    ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_ffn)?;
                                let collapsed = hc_pre(&h_streams[t], &pre_mixes[t], dim)?;
                                let normed =
                                    rms_norm_bf16(&collapsed, &lw.ffn_norm, self.cfg.rms_norm_eps);
                                let moe_out =
                                    self.forward_moe_token(layer_id, &normed, false, &lw)?;
                                let updated = hc_post_comb(
                                    &h_streams[t],
                                    &moe_out,
                                    &ffn_coeffs.post,
                                    &ffn_coeffs.comb,
                                    dim,
                                )?;
                                h_streams[t] = updated.into_iter().map(bf16_round).collect();
                                pre_mixes[t] = ffn_coeffs.pre;
                            }
                            continue;
                        }
                    }
                }

                // Flush & drop pipe before any host/Stage-1 Metal layer (compressor/indexer source,
                // prefill, or CPU fallback) so `rt.scratch` mutex is completely unlocked.
                if let Some(mut p) = pipe.take() {
                    let (h4, pm) = p.sync_read_state()?;
                    h_streams[0] = h4;
                    pre_mixes[0] = pm;
                    prev_experts.clear();
                    prev_lw = None;
                }
                if let Some(mut vp) = vpipe.take() {
                    let (hs, pms) = vp.sync_read_state()?;
                    h_streams = hs;
                    pre_mixes = pms;
                    prev_experts.clear();
                    prev_lw = None;
                }

                // 1. Attention sublayer inside 4-stream Hyper-Connections (parallel across tokens!).
                let t_hc0 = Instant::now();
                let (attn_coeffs, attn_inputs): (Vec<_>, Vec<_>) = if seqlen > 1 && dim >= 256 {
                    let pairs: Vec<CoreResult<_>> = std::thread::scope(|s| {
                        let hs = &h_streams;
                        let pms = &pre_mixes;
                        let hc_w = &lw.hc_attn;
                        let anorm = &lw.attn_norm;
                        let eps = self.cfg.rms_norm_eps;
                        let handles: Vec<_> = (0..seqlen)
                            .map(|t| {
                                s.spawn(move || {
                                    let coeffs = ds_hc_compute_coeffs_validated(&hs[t], hc_w)?;
                                    let collapsed = hc_pre(&hs[t], &pms[t], dim)?;
                                    let normed = rms_norm_bf16(&collapsed, anorm, eps);
                                    Ok((coeffs, normed))
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err(CoreError::IoError("hc_attn worker panicked".to_string()))
                                })
                            })
                            .collect()
                    });
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for p in pairs {
                        let (c, x) = p?;
                        cs.push(c);
                        ins.push(x);
                    }
                    (cs, ins)
                } else {
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for t in 0..seqlen {
                        let coeffs = ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_attn)?;
                        let collapsed = hc_pre(&h_streams[t], &pre_mixes[t], dim)?;
                        let normed =
                            rms_norm_bf16(&collapsed, &lw.attn_norm, self.cfg.rms_norm_eps);
                        cs.push(coeffs);
                        ins.push(normed);
                    }
                    (cs, ins)
                };
                let hc_attn_us = t_hc0.elapsed().as_secs_f64() * 1e6;

                let t_attn = Instant::now();
                let attn_outs = self.forward_attention(
                    layer_id,
                    &attn_inputs,
                    start_pos,
                    &lw,
                    session,
                    &mut shared,
                )?;
                let attn_us = t_attn.elapsed().as_secs_f64() * 1e6;

                let t_hc1 = Instant::now();
                for t in 0..seqlen {
                    let updated = hc_post_comb(
                        &h_streams[t],
                        &attn_outs[t],
                        &attn_coeffs[t].post,
                        &attn_coeffs[t].comb,
                        dim,
                    )?;
                    h_streams[t] = updated.into_iter().map(bf16_round).collect();
                }

                // 2. MoE FFN sublayer inside 4-stream Hyper-Connections (parallel HC + dedup MoE!).
                let (ffn_coeffs_all, ffn_normed_all): (Vec<_>, Vec<_>) = if seqlen > 1 && dim >= 256
                {
                    let pairs: Vec<CoreResult<_>> = std::thread::scope(|s| {
                        let hs = &h_streams;
                        let acs = &attn_coeffs;
                        let hc_w = &lw.hc_ffn;
                        let fnorm = &lw.ffn_norm;
                        let eps = self.cfg.rms_norm_eps;
                        let handles: Vec<_> = (0..seqlen)
                            .map(|t| {
                                s.spawn(move || {
                                    let ffn_coeffs = ds_hc_compute_coeffs_validated(&hs[t], hc_w)?;
                                    let collapsed = hc_pre(&hs[t], &acs[t].pre, dim)?;
                                    let normed = rms_norm_bf16(&collapsed, fnorm, eps);
                                    Ok((ffn_coeffs, normed))
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    Err(CoreError::IoError("hc_ffn worker panicked".to_string()))
                                })
                            })
                            .collect()
                    });
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for p in pairs {
                        let (c, x) = p?;
                        cs.push(c);
                        ins.push(x);
                    }
                    (cs, ins)
                } else {
                    let mut cs = Vec::with_capacity(seqlen);
                    let mut ins = Vec::with_capacity(seqlen);
                    for t in 0..seqlen {
                        let ffn_coeffs = ds_hc_compute_coeffs_validated(&h_streams[t], &lw.hc_ffn)?;
                        let collapsed = hc_pre(&h_streams[t], &attn_coeffs[t].pre, dim)?;
                        let normed = rms_norm_bf16(&collapsed, &lw.ffn_norm, self.cfg.rms_norm_eps);
                        cs.push(ffn_coeffs);
                        ins.push(normed);
                    }
                    (cs, ins)
                };
                let t_m = Instant::now();
                let moe_outs = if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen) && !has_image {
                    self.forward_moe_batch(layer_id, &ffn_normed_all, &lw)?
                } else {
                    let mut outs = Vec::with_capacity(seqlen);
                    for t in 0..seqlen {
                        let is_img = input_ids[t] == self.cfg.image_token_id;
                        outs.push(self.forward_moe_token(
                            layer_id,
                            &ffn_normed_all[t],
                            is_img,
                            &lw,
                        )?);
                    }
                    outs
                };
                let moe_us = t_m.elapsed().as_secs_f64() * 1e6;
                for t in 0..seqlen {
                    let updated = hc_post_comb(
                        &h_streams[t],
                        &moe_outs[t],
                        &ffn_coeffs_all[t].post,
                        &ffn_coeffs_all[t].comb,
                        dim,
                    )?;
                    h_streams[t] = updated.into_iter().map(bf16_round).collect();
                    pre_mixes[t] = ffn_coeffs_all[t].pre;
                }
                if prof_layer {
                    let hc_rest_us = t_hc1.elapsed().as_secs_f64() * 1e6 - moe_us;
                    eprintln!(
                        "PROFILE_L{layer_id}_HOST M={seqlen} pos={start_pos}: hc_attn={:.0}us attn={:.0}us hc_ffn={:.0}us moe={:.0}us total={:.0}us",
                        hc_attn_us,
                        attn_us,
                        hc_rest_us,
                        moe_us,
                        hc_attn_us + attn_us + hc_rest_us + moe_us
                    );
                }
            }
            Ok(())
        })?;

        // Finish pipe: either fuse final RMSNorm + `lm_head` directly onto the last layer's open
        // command buffer (0 extra GPU sync!), or flush `(h4, pre_mix)` back to host.
        if finish_lm_head && let Some(p) = pipe.take() {
            let final_norm_buf = self.weights.load_final_norm_buf()?;
            let lm_head = self.weights.load_lm_head()?;
            match p.try_finish_with_lm_head(&final_norm_buf, self.cfg.rms_norm_eps, &lm_head) {
                Ok(res) => {
                    let logits = res?;
                    drop(prev_experts);
                    drop(prev_lw);
                    return Ok((h_streams, pre_mixes, Some(vec![logits]), main_hiddens));
                }
                Err(mut p_back) => {
                    let (h4, pm) = p_back.sync_read_state()?;
                    h_streams[0] = h4;
                    pre_mixes[0] = pm;
                }
            }
        } else if finish_lm_head && let Some(vp) = vpipe.take() {
            let final_norm_buf = self.weights.load_final_norm_buf()?;
            let lm_head = self.weights.load_lm_head()?;
            match vp.try_finish_with_lm_head(&final_norm_buf, self.cfg.rms_norm_eps, &lm_head) {
                Ok(res) => {
                    let logits_all = res?;
                    drop(prev_experts);
                    drop(prev_lw);
                    return Ok((h_streams, pre_mixes, Some(logits_all), main_hiddens));
                }
                Err(mut vp_back) => {
                    let (hs, pms) = vp_back.sync_read_state()?;
                    h_streams = hs;
                    pre_mixes = pms;
                }
            }
        } else if let Some(mut p) = pipe.take() {
            let (h4, pm) = p.sync_read_state()?;
            h_streams[0] = h4;
            pre_mixes[0] = pm;
        } else if let Some(mut vp) = vpipe.take() {
            let (hs, pms) = vp.sync_read_state()?;
            h_streams = hs;
            pre_mixes = pms;
        }
        drop(prev_experts);
        drop(prev_lw);
        Ok((h_streams, pre_mixes, None, main_hiddens))
    }

    fn apply_engram_token(
        &self,
        layer_id: usize,
        row_ids: &[u64],
        eng_w: &Ds41EngramResidentWeights,
        h_4: &mut [f32],
    ) -> CoreResult<()> {
        let flat_emb = self.weights.gather_engram_rows(layer_id, row_ids)?;
        self.apply_engram_token_with_rows(&flat_emb, eng_w, h_4)
    }

    fn apply_engram_token_with_rows(
        &self,
        flat_emb: &[f32],
        eng_w: &Ds41EngramResidentWeights,
        h_4: &mut [f32],
    ) -> CoreResult<()> {
        let dim = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let kv = linear_vec(flat_emb, &eng_w.wkv, true)?;
        let key_all = &kv[..hc * dim];
        let val = &kv[hc * dim..hc * dim + dim];
        let eps = self.cfg.rms_norm_eps;
        let inv_sqrt_d = (dim as f64).sqrt().recip();

        for c in 0..hc {
            let h_c = &mut h_4[c * dim..(c + 1) * dim];
            let k_c = &key_all[c * dim..(c + 1) * dim];
            let w_c = &eng_w.qk_weight[c * dim..(c + 1) * dim];
            let mut h_sq = 0.0_f64;
            let mut k_sq = 0.0_f64;
            let mut dot = 0.0_f64;
            for d in 0..dim {
                let hv = f64::from(h_c[d]);
                let kv_v = f64::from(k_c[d]);
                h_sq += hv * hv;
                k_sq += kv_v * kv_v;
                dot += hv * f64::from(w_c[d]) * kv_v;
            }
            let rstd = (h_sq / (dim as f64) + eps).sqrt().recip()
                * (k_sq / (dim as f64) + eps).sqrt().recip();
            let scaled_dot = dot * rstd * inv_sqrt_d;
            let signed_sqrt = scaled_dot.abs().max(1e-6).sqrt().copysign(scaled_dot);
            let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
            for d in 0..dim {
                h_c[d] = bf16_round((f64::from(h_c[d]) + gate * f64::from(val[d])) as f32);
            }
        }
        Ok(())
    }

    fn forward_attention(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        start_pos: usize,
        lw: &Ds41LayerFixedWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let seqlen = xs.len();
        let n_heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let ratio = self.cfg.compress_ratio_for(layer_id);
        let inv_freqs = if ratio > 0 {
            &self.compress_inv_freqs
        } else {
            &self.swa_inv_freqs
        };

        // 1. Batched Zero-Spill (`M = 2..=8`) or fused `M = 1` QKV + compressor/indexer projections + RoPE.
        let mut qrs = Vec::with_capacity(seqlen);
        let mut qs = Vec::with_capacity(seqlen);
        let mut win_kvs_new = Vec::with_capacity(seqlen);
        let mut rope_sincos = Vec::with_capacity(seqlen);
        let mut precomp = PrecomputedHostAttn::default();
        if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen) && self.gpu_pipe_enabled {
            let need_comp = ratio > 0 && self.cfg.is_kv_source(layer_id) && lw.compressor.is_some();
            let need_idx = ratio > 0
                && self.cfg.is_index_source(layer_id)
                && lw.indexer.is_some()
                && (start_pos + seqlen) / ratio > 0;

            // Group 1: ALL projections sharing `xs` in ONE concurrent Metal command buffer!
            let mut x_ws: Vec<(&Ds41LinearWeight, bool)> = Vec::with_capacity(5);
            x_ws.push((&lw.wq_a, true));
            x_ws.push((&lw.wkv, true));
            let comp_kv_slot = if need_comp {
                let cw = lw
                    .compressor
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("compressor"))?;
                let slot = x_ws.len();
                x_ws.push((&cw.wkv, ratio == 1));
                Some(slot)
            } else {
                None
            };
            let comp_gate_slot = if need_comp && ratio > 1 {
                let cw = lw
                    .compressor
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("compressor"))?;
                cw.wgate.as_ref().map(|wg| {
                    let slot = x_ws.len();
                    x_ws.push((wg, false));
                    slot
                })
            } else {
                None
            };
            let idx_w_slot = if need_idx {
                let iw = lw
                    .indexer
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("indexer"))?;
                let slot = x_ws.len();
                x_ws.push((&iw.weights_proj, true));
                Some(slot)
            } else {
                None
            };
            let mut x_outs = linear_batch_group_vecs(xs, &x_ws)?;
            let qr_raw_all = std::mem::take(&mut x_outs[0]);
            let kv_raw_all = std::mem::take(&mut x_outs[1]);
            if let Some(s) = comp_kv_slot {
                precomp.comp_kvs = Some(std::mem::take(&mut x_outs[s]));
            }
            if let Some(s) = comp_gate_slot {
                let raw = std::mem::take(&mut x_outs[s]);
                precomp.comp_scores = Some(
                    raw.into_iter()
                        .map(|s_raw| {
                            if s_raw.len() == 1 {
                                vec![s_raw[0]; hd]
                            } else {
                                s_raw
                            }
                        })
                        .collect(),
                );
            }
            if let Some(s) = idx_w_slot {
                precomp.idx_w_proj = Some(std::mem::take(&mut x_outs[s]));
            }

            for qr_raw in &qr_raw_all {
                qrs.push(rms_norm_bf16(qr_raw, &lw.q_norm, self.cfg.rms_norm_eps));
            }

            // Group 2: ALL projections sharing `qrs` (`wq_b` + optional `indexer.wq_b`) in ONE concurrent CB!
            let mut q_ws: Vec<(&Ds41LinearWeight, bool)> = Vec::with_capacity(2);
            q_ws.push((&lw.wq_b, true));
            let idx_q_slot = if need_idx {
                let iw = lw
                    .indexer
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("indexer"))?;
                let slot = q_ws.len();
                q_ws.push((&iw.wq_b, true));
                Some(slot)
            } else {
                None
            };
            let mut q_outs = linear_batch_group_vecs(&qrs, &q_ws)?;
            let mut q_all = std::mem::take(&mut q_outs[0]);
            if let Some(s) = idx_q_slot {
                precomp.idx_q = Some(std::mem::take(&mut q_outs[s]));
            }

            // Parallelize per-token RoPE (64 heads) + `kv_norm` + FP8 `act_quant` across CPU cores!
            type KvStepOut = (Vec<f32>, Vec<(f64, f64)>);
            let mut kv_results: Vec<KvStepOut> = vec![(Vec::new(), Vec::new()); seqlen];
            let rms_eps = self.cfg.rms_norm_eps;
            let kv_norm = &lw.kv_norm;
            std::thread::scope(|s| {
                for (t, (q_flat, kv_slot)) in
                    q_all.iter_mut().zip(kv_results.iter_mut()).enumerate()
                {
                    let kv_raw = &kv_raw_all[t];
                    s.spawn(move || {
                        let pos = start_pos + t;
                        let sc = precompute_rope_sincos(pos, inv_freqs);
                        for h in 0..n_heads {
                            apply_rotary_emb_tail_sincos(
                                &mut q_flat[h * hd..(h + 1) * hd],
                                &sc,
                                false,
                            );
                        }
                        let mut kv = rms_norm_bf16(kv_raw, kv_norm, rms_eps);
                        apply_rotary_emb_tail_sincos(&mut kv, &sc, false);
                        act_quant_fp8_ue8m0_inplace(&mut kv);
                        *kv_slot = (kv, sc);
                    });
                }
            });
            for (kv, sc) in kv_results {
                win_kvs_new.push(kv);
                rope_sincos.push(sc);
            }
            qs = q_all;
        } else {
            for (t, x) in xs.iter().enumerate() {
                let pos = start_pos + t;
                let sc = precompute_rope_sincos(pos, inv_freqs);
                let (qr, mut q_flat, kv_raw) = if let Some(res) = try_metal_resident_qkv_fused(
                    &lw.wq_a,
                    &lw.q_norm,
                    self.cfg.rms_norm_eps,
                    &lw.wq_b,
                    &lw.wkv,
                    x,
                ) {
                    res?
                } else {
                    let (qr_raw, kv_raw) = if let Some(res) =
                        try_metal_resident_gemv_pair(&lw.wq_a, &lw.wkv, x, true)
                    {
                        res?
                    } else {
                        (
                            linear_vec(x, &lw.wq_a, true)?,
                            linear_vec(x, &lw.wkv, true)?,
                        )
                    };
                    let qr = rms_norm_bf16(&qr_raw, &lw.q_norm, self.cfg.rms_norm_eps);
                    let q_flat = linear_vec(&qr, &lw.wq_b, true)?;
                    (qr, q_flat, kv_raw)
                };
                for h in 0..n_heads {
                    apply_rotary_emb_tail_sincos(&mut q_flat[h * hd..(h + 1) * hd], &sc, false);
                }
                let mut kv = rms_norm_bf16(&kv_raw, &lw.kv_norm, self.cfg.rms_norm_eps);
                apply_rotary_emb_tail_sincos(&mut kv, &sc, false);
                act_quant_fp8_ue8m0_inplace(&mut kv);
                qrs.push(qr);
                qs.push(q_flat);
                win_kvs_new.push(kv);
                rope_sincos.push(sc);
            }
        }

        // Prepare sliding-window ring buffer. For `start_pos > 0 && seqlen > 1`, defer committing
        // `win_kvs_new` until AFTER causal attention so ring wraparound never clobbers old slots
        // still needed by earlier tokens in the batch!
        let win_bytes = win * hd * 4;
        let _ = session.ensure_window_kv(layer_id, win_bytes)?;
        let (window_pool_len, prefill_window_idxs): (usize, Vec<Vec<i32>>) = if start_pos == 0 {
            let wkv_mut = session
                .ensure_window_kv(layer_id, win_bytes)?
                .as_f32_slice_mut();
            if seqlen <= win {
                for (i, kv) in win_kvs_new.iter().enumerate() {
                    wkv_mut[i * hd..(i + 1) * hd].copy_from_slice(kv);
                }
            } else {
                let cutoff = seqlen % win;
                let tail = &win_kvs_new[seqlen - win..];
                for (i, kv) in tail.iter().enumerate().take(win - cutoff) {
                    let s = cutoff + i;
                    wkv_mut[s * hd..(s + 1) * hd].copy_from_slice(kv);
                }
                for (i, kv) in tail[win - cutoff..].iter().enumerate().take(cutoff) {
                    wkv_mut[i * hd..(i + 1) * hd].copy_from_slice(kv);
                }
            }
            let mut idxs = Vec::with_capacity(seqlen);
            let k_w = seqlen.min(win);
            for t in 0..seqlen {
                let lo = (t + 1).saturating_sub(win);
                let mut row = Vec::with_capacity(k_w);
                for j in 0..k_w {
                    let cand = lo + j;
                    row.push(if cand <= t { cand as i32 } else { -1 });
                }
                idxs.push(row);
            }
            (win_kvs_new.len(), idxs)
        } else {
            if seqlen == 1 {
                let wkv_mut = session
                    .ensure_window_kv(layer_id, win_bytes)?
                    .as_f32_slice_mut();
                let s = start_pos % win;
                wkv_mut[s * hd..(s + 1) * hd].copy_from_slice(&win_kvs_new[0]);
            }
            (win, Vec::new())
        };

        // 2. Optional compressed KV + sparse Indexer path (`compress_ratio > 0`), ZERO full-cache clone!
        let offset = window_pool_len as i32;
        let (comp_kv_src, comp_idxs_all): (Option<usize>, Vec<Vec<i32>>) = if ratio > 0 {
            let (kv_src, comp_idxs) = self.forward_compress_kv(
                layer_id, xs, &qrs, start_pos, offset, ratio, inv_freqs, lw, session, shared,
                precomp,
            )?;
            (Some(kv_src), comp_idxs)
        } else {
            (None, Vec::new())
        };

        // 3. Zero-copy GPU sparse multi-head attention + fused `wo_a -> wo_b` in 1 Metal command
        //    buffer for BOTH `M = 1` decode AND `M = 2..=8` speculative verification (`L2, L8, ...`)!
        let comp_cache = comp_kv_src.and_then(|src| session.compress_kv.get(&src));
        let o_groups = self.cfg.o_groups;
        let o_rank = self.cfg.o_lora_rank;
        let group_in = lw.wo_a_group_in;
        if seqlen == 1 && start_pos > 0 && self.gpu_pipe_enabled {
            let win_valid = (start_pos + 1).min(win);
            let comp_row: &[i32] = comp_idxs_all.first().map_or(&[], Vec::as_slice);
            let sc_f32: Vec<(f32, f32)> = rope_sincos[0]
                .iter()
                .map(|&(s, c)| (s as f32, c as f32))
                .collect();
            if let Some(window_kv_buf) = session.window_kv.get(&layer_id)
                && let Some(res) = try_metal_resident_sparse_attn_wo_ab(
                    &qs[0],
                    window_kv_buf,
                    win_valid,
                    comp_cache.map(|c| &c.packed),
                    comp_cache.map(|c| &c.scales),
                    comp_row,
                    offset,
                    comp_cache.map_or(0, PackedCompressKvCache::len),
                    &lw.attn_sink_buf,
                    &sc_f32,
                    n_heads,
                    hd,
                    &lw.wo_a,
                    o_groups,
                    o_rank,
                    group_in,
                    &lw.wo_b,
                )
            {
                return Ok(vec![res?]);
            }
        } else if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen)
            && start_pos > 0
            && self.gpu_pipe_enabled
        {
            let half_rd = inv_freqs.len();
            let mut q_flat_all = Vec::with_capacity(seqlen * n_heads * hd);
            let mut new_kv_flat = Vec::with_capacity(seqlen * hd);
            let mut sc_flat = Vec::with_capacity(seqlen * half_rd);
            for t in 0..seqlen {
                q_flat_all.extend_from_slice(&qs[t]);
                new_kv_flat.extend_from_slice(&win_kvs_new[t]);
                for &(s, c) in &rope_sincos[t] {
                    sc_flat.push((s as f32, c as f32));
                }
            }
            let max_row = comp_idxs_all.iter().map(Vec::len).max().unwrap_or(0);
            let comp_stride = max_row.max(1);
            let mut comp_flat = vec![-1_i32; seqlen * comp_stride];
            for (t, row) in comp_idxs_all.iter().enumerate() {
                comp_flat[t * comp_stride..t * comp_stride + row.len()].copy_from_slice(row);
            }
            if let Some(window_kv_buf) = session.window_kv.get(&layer_id)
                && let Some(res) = try_metal_batch_sparse_attn_wo_ab(
                    &q_flat_all,
                    &new_kv_flat,
                    window_kv_buf,
                    win,
                    start_pos,
                    seqlen,
                    true,
                    comp_cache.map(|c| &c.packed),
                    comp_cache.map(|c| &c.scales),
                    &comp_flat,
                    comp_stride,
                    max_row,
                    offset,
                    comp_cache.map_or(0, PackedCompressKvCache::len),
                    &lw.attn_sink_buf,
                    &sc_flat,
                    half_rd,
                    n_heads,
                    hd,
                    &lw.wo_a,
                    o_groups,
                    o_rank,
                    group_in,
                    &lw.wo_b,
                )
            {
                let y_flat = res?;
                let dim = self.cfg.hidden_size;
                let mut outs = Vec::with_capacity(seqlen);
                for t in 0..seqlen {
                    outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
                }
                return Ok(outs);
            }
        }

        // CPU fallback / prefill path: O(topk) dequant, parallel across 64 heads + fused `wo_ab`.
        let wkv_flat = session
            .window_kv
            .get(&layer_id)
            .map_or(&[][..], Ds41WeightBuf::as_f32_slice);
        let scale = (hd as f64).sqrt().recip();
        let o_flat_len = n_heads * hd;
        let mut o_flats_all = vec![0.0_f32; seqlen * o_flat_len];

        for t in 0..seqlen {
            // Gather ONLY the `<= topk` selected compressed KV vectors for token `t` (O(1) at 1M!).
            let comp_row: &[i32] = comp_idxs_all.get(t).map_or(&[], Vec::as_slice);
            let mut comp_gathered = vec![0.0_f32; comp_row.len() * hd];
            if let Some(cc) = comp_cache {
                for (ci, &idx) in comp_row.iter().enumerate() {
                    if idx >= offset {
                        let slot = (idx - offset) as usize;
                        if slot < cc.len() {
                            cc.dequant_slot_into(slot, &mut comp_gathered[ci * hd..(ci + 1) * hd]);
                        }
                    }
                }
            }

            // Build exact causal active key list (`[window_keys | comp_keys]`).
            let mut active_keys: Vec<&[f32]> = Vec::with_capacity(win + comp_row.len());
            if start_pos == 0 {
                for &idx in &prefill_window_idxs[t] {
                    if idx >= 0
                        && let Some(kv) = win_kvs_new.get(idx as usize)
                    {
                        active_keys.push(kv.as_slice());
                    }
                }
            } else if seqlen == 1 {
                let win_valid = (start_pos + 1).min(win);
                for slot in 0..win_valid {
                    if (slot + 1) * hd <= wkv_flat.len() {
                        active_keys.push(&wkv_flat[slot * hd..(slot + 1) * hd]);
                    }
                }
            } else {
                // Exact causal ring-wraparound attention for `start_pos > 0 && seqlen > 1`:
                // committed `[lo_pos .. start_pos)` from uncommitted `wkv_flat` + causal `[0 ..= t]` from `win_kvs_new`.
                let pos_t = start_pos + t;
                let lo_pos = (pos_t + 1).saturating_sub(win);
                for pos in lo_pos..start_pos {
                    let slot = pos % win;
                    if (slot + 1) * hd <= wkv_flat.len() {
                        active_keys.push(&wkv_flat[slot * hd..(slot + 1) * hd]);
                    }
                }
                for kv in win_kvs_new.iter().take(t + 1) {
                    active_keys.push(kv.as_slice());
                }
            }
            for (ci, &idx) in comp_row.iter().enumerate() {
                if idx >= offset
                    && comp_cache.is_some_and(|cc| ((idx - offset) as usize) < cc.len())
                {
                    active_keys.push(&comp_gathered[ci * hd..(ci + 1) * hd]);
                }
            }

            let o_flat = &mut o_flats_all[t * o_flat_len..(t + 1) * o_flat_len];
            let q_t = qs[t].as_slice();
            let sink = lw.attn_sink.as_slice();
            let sc_t = rope_sincos[t].as_slice();
            let run_head_range = |h_start: usize, out_slice: &mut [f32]| {
                let mut scores = vec![f64::NEG_INFINITY; active_keys.len()];
                let mut acc = vec![0.0_f64; hd];
                let n_local = out_slice.len() / hd;
                for local_h in 0..n_local {
                    let h = h_start + local_h;
                    let q_h = &q_t[h * hd..(h + 1) * hd];
                    let mut max_s = -1e30_f64;
                    for (k_i, &kv_v) in active_keys.iter().enumerate() {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += f64::from(q_h[d]) * f64::from(kv_v[d]);
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores[k_i] = s;
                    }
                    let mut sum_exp = 0.0_f64;
                    acc.fill(0.0);
                    for (&kv_v, &s) in active_keys.iter().zip(scores.iter()) {
                        if !s.is_finite() {
                            continue;
                        }
                        let w = (s - max_s).exp();
                        sum_exp += w;
                        for d in 0..hd {
                            acc[d] += w * f64::from(kv_v[d]);
                        }
                    }
                    sum_exp += (f64::from(sink[h]) - max_s).exp();
                    let inv_sum = if sum_exp > 0.0 { sum_exp.recip() } else { 0.0 };
                    let o_h = &mut out_slice[local_h * hd..(local_h + 1) * hd];
                    for d in 0..hd {
                        o_h[d] = bf16_round((acc[d] * inv_sum) as f32);
                    }
                    // Remove query's RoPE so shared compressed KV stays in one rotated form (`model.py` L782).
                    apply_rotary_emb_tail_sincos(o_h, sc_t, true);
                }
            };

            if n_heads >= 16 && active_keys.len() >= 128 {
                let n_threads = std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1)
                    .min(8);
                let heads_per_chunk = n_heads.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (c_idx, out_chunk) in o_flat.chunks_mut(heads_per_chunk * hd).enumerate() {
                        let h_start = c_idx * heads_per_chunk;
                        s.spawn(move || run_head_range(h_start, out_chunk));
                    }
                });
            } else {
                run_head_range(0, o_flat);
            }
        }

        // Fused `act_quant(o, 32, ue8m0) -> grouped wo_a -> wo_b`:
        // - NVIDIA CUDA: batched `M <= 8` chunks in 1 GPU stream submission (moves 1.34B/step off CPU!)
        // - Apple Metal fallback (`seqlen > 8` prefill): 1 fused Metal command buffer per token
        // - Pure CPU fallback: `act_quant + cpu_wo_a_grouped + linear_vec`
        let dim = self.cfg.hidden_size;
        let mut outputs = Vec::with_capacity(seqlen);
        let mut t0 = 0_usize;
        while t0 < seqlen {
            let chunk_m = (seqlen - t0).min(DS41_VERIFY_MAX_BATCH);
            let o_chunk = &o_flats_all[t0 * o_flat_len..(t0 + chunk_m) * o_flat_len];
            if let Some(res) = try_cuda_batch_wo_ab(
                &lw.wo_a, o_groups, o_rank, group_in, &lw.wo_b, o_chunk, chunk_m,
            ) {
                let y_flat = res?;
                for i in 0..chunk_m {
                    outputs.push(y_flat[i * dim..(i + 1) * dim].to_vec());
                }
            } else {
                for i in 0..chunk_m {
                    let o_slice =
                        &mut o_flats_all[(t0 + i) * o_flat_len..(t0 + i + 1) * o_flat_len];
                    let attn_out = if let Some(res) = try_metal_resident_wo_ab(
                        &lw.wo_a, o_groups, o_rank, group_in, &lw.wo_b, o_slice,
                    ) {
                        res?
                    } else {
                        act_quant_fp8_ue8m0_inplace(o_slice);
                        let proj_o =
                            cpu_wo_a_grouped(&lw.wo_a, o_groups, o_rank, group_in, o_slice)?;
                        linear_vec(&proj_o, &lw.wo_b, true)?
                    };
                    outputs.push(attn_out);
                }
            }
            t0 += chunk_m;
        }

        // Commit `win_kvs_new` into `window_kv` AFTER CPU causal attention for `start_pos > 0 && seqlen > 1`.
        if start_pos > 0 && seqlen > 1 {
            let wkv_mut = session
                .ensure_window_kv(layer_id, win_bytes)?
                .as_f32_slice_mut();
            for (t, kv) in win_kvs_new.iter().enumerate() {
                let s = (start_pos + t) % win;
                wkv_mut[s * hd..(s + 1) * hd].copy_from_slice(kv);
            }
        }
        Ok(outputs)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_compress_kv(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        qrs: &[Vec<f32>],
        start_pos: usize,
        offset: i32,
        ratio: usize,
        inv_freqs: &[f64],
        lw: &Ds41LayerFixedWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
        mut precomp: PrecomputedHostAttn,
    ) -> CoreResult<(usize, Vec<Vec<i32>>)> {
        let seqlen = xs.len();
        let end_pos = start_pos + seqlen;
        let compress_len = end_pos / ratio;
        let is_kv_source = self.cfg.is_kv_source(layer_id);
        let mut new_latents: Vec<(usize, Vec<f32>)> = Vec::new();

        if is_kv_source {
            if let Some(ref comp_w) = lw.compressor {
                new_latents = self.run_compressor(
                    layer_id,
                    xs,
                    start_pos,
                    ratio,
                    comp_w,
                    session,
                    precomp.comp_kvs.take(),
                    precomp.comp_scores.take(),
                )?;
            }
            shared.active_kv_source = Some(layer_id);
        }
        let kv_src = shared.active_kv_source.unwrap_or(layer_id);

        // Run indexer BEFORE rotating & FP4-quantizing `new_latents` (`model.py` L750).
        let idxs = if self.cfg.is_index_source(layer_id) {
            let computed = if compress_len == 0 {
                vec![Vec::new(); seqlen]
            } else if let Some(ref idx_w) = lw.indexer {
                self.run_indexer(
                    layer_id,
                    kv_src,
                    xs,
                    qrs,
                    &new_latents,
                    start_pos,
                    offset,
                    ratio,
                    inv_freqs,
                    idx_w,
                    session,
                    shared,
                    precomp.idx_q.take(),
                    precomp.idx_w_proj.take(),
                )?
            } else {
                vec![Vec::new(); seqlen]
            };
            shared.topk_idxs = computed.clone();
            computed
        } else {
            shared.topk_idxs.clone()
        };

        // Now rotate and pack native FP4+E4M3(G=16) newly produced latents (`288 B/slot`).
        if is_kv_source && !new_latents.is_empty() {
            if let std::collections::btree_map::Entry::Vacant(e) =
                session.compress_kv.entry(layer_id)
            {
                e.insert(PackedCompressKvCache::new(self.cfg.head_dim)?);
            }
            if let Some(cache) = session.compress_kv.get_mut(&layer_id) {
                for (g_idx, mut lat) in new_latents {
                    let rope_pos = g_idx * ratio;
                    apply_rotary_emb_tail(&mut lat, rope_pos, inv_freqs, false);
                    cache.set_from_f32(g_idx, &lat)?;
                }
            }
        }

        Ok((kv_src, idxs))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compressor(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        start_pos: usize,
        ratio: usize,
        cw: &Ds41CompressorWeights,
        session: &mut Ds41SessionState,
        pre_kvs: Option<Vec<Vec<f32>>>,
        pre_scores: Option<Vec<Vec<f32>>>,
    ) -> CoreResult<Vec<(usize, Vec<f32>)>> {
        let hd = self.cfg.head_dim;
        let seqlen = xs.len();
        if ratio == 1 {
            let kvs = match pre_kvs {
                Some(v) => v,
                None => linear_batch_vecs(xs, &cw.wkv, true)?,
            };
            let mut out = Vec::with_capacity(seqlen);
            for (t, kv) in kvs.into_iter().enumerate() {
                let g_idx = start_pos + t;
                out.push((g_idx, rms_norm_bf16(&kv, &cw.norm, self.cfg.rms_norm_eps)));
            }
            return Ok(out);
        }

        let (kvs_all, scores_all): (Vec<Vec<f32>>, Vec<Vec<f32>>) = if let Some(kvs) = pre_kvs {
            let scores = match pre_scores {
                Some(s) => s,
                None => vec![vec![0.0_f32; hd]; seqlen],
            };
            (kvs, scores)
        } else if (2..=DS41_VERIFY_MAX_BATCH).contains(&seqlen) && self.gpu_pipe_enabled {
            let kvs = linear_batch_vecs(xs, &cw.wkv, false)?;
            let scores = if let Some(ref wg) = cw.wgate {
                linear_batch_vecs(xs, wg, false)?
                    .into_iter()
                    .map(|s_raw| {
                        if s_raw.len() == 1 {
                            vec![s_raw[0]; hd]
                        } else {
                            s_raw
                        }
                    })
                    .collect()
            } else {
                vec![vec![0.0_f32; hd]; seqlen]
            };
            (kvs, scores)
        } else {
            let mut kvs = Vec::with_capacity(seqlen);
            let mut scores = Vec::with_capacity(seqlen);
            for x in xs {
                let (kv, score) = if let Some(ref wg) = cw.wgate {
                    if let Some(res) = try_metal_resident_gemv_pair(&cw.wkv, wg, x, false) {
                        let (kv_v, s_raw) = res?;
                        let sc = if s_raw.len() == 1 {
                            vec![s_raw[0]; hd]
                        } else {
                            s_raw
                        };
                        (kv_v, sc)
                    } else {
                        let kv_v = linear_vec(x, &cw.wkv, false)?;
                        let s_raw = linear_vec(x, wg, false)?;
                        let sc = if s_raw.len() == 1 {
                            vec![s_raw[0]; hd]
                        } else {
                            s_raw
                        };
                        (kv_v, sc)
                    }
                } else {
                    (linear_vec(x, &cw.wkv, false)?, vec![0.0_f32; hd])
                };
                kvs.push(kv);
                scores.push(score);
            }
            (kvs, scores)
        };

        let mut rec_steps = if session.step_comp_recorder.is_some() {
            Some(Vec::with_capacity(seqlen))
        } else {
            None
        };
        let state = session
            .comp_states
            .entry(layer_id)
            .or_insert_with(|| CompressorState::new(ratio, hd));
        let mut out = Vec::new();
        for t in 0..seqlen {
            let pos = start_pos + t;
            let slot = pos % ratio;
            state.kv_state[slot * hd..(slot + 1) * hd].copy_from_slice(&kvs_all[t]);
            state.score_state[slot * hd..(slot + 1) * hd].copy_from_slice(&scores_all[t]);
            if let Some(ref mut hist) = rec_steps {
                hist.push(state.clone());
            }

            if (pos + 1).is_multiple_of(ratio) {
                let mut pooled = vec![0.0_f32; hd];
                for d in 0..hd {
                    let mut m = f64::NEG_INFINITY;
                    for r in 0..ratio {
                        m = m.max(f64::from(state.score_state[r * hd + d]));
                    }
                    let mut sum_e = 0.0_f64;
                    let mut acc = 0.0_f64;
                    for r in 0..ratio {
                        let e = (f64::from(state.score_state[r * hd + d]) - m).exp();
                        sum_e += e;
                        acc += e * f64::from(state.kv_state[r * hd + d]);
                    }
                    pooled[d] = bf16_round((acc / sum_e) as f32);
                }
                out.push((
                    pos / ratio,
                    rms_norm_bf16(&pooled, &cw.norm, self.cfg.rms_norm_eps),
                ));
            }
        }
        if let (Some(rec_map), Some(steps)) = (session.step_comp_recorder.as_mut(), rec_steps) {
            rec_map.insert(layer_id, steps);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_indexer(
        &self,
        layer_id: usize,
        kv_src: usize,
        xs: &[Vec<f32>],
        qrs: &[Vec<f32>],
        new_latents: &[(usize, Vec<f32>)],
        start_pos: usize,
        offset: i32,
        ratio: usize,
        inv_freqs: &[f64],
        iw: &Ds41IndexerWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
        pre_q: Option<Vec<Vec<f32>>>,
        pre_w_proj: Option<Vec<Vec<f32>>>,
    ) -> CoreResult<Vec<Vec<i32>>> {
        let seqlen = xs.len();
        let end_pos = start_pos + seqlen;
        let compress_len = end_pos / ratio;
        let n_ih = self.cfg.index_n_heads;
        let ihd = self.cfg.index_head_dim;

        // If this layer owns K (is a kv_source_layer), append new native packed FP4+UE8M0 index keys.
        if self.cfg.is_kv_source(layer_id)
            && !new_latents.is_empty()
            && let (Some(wk), Some(k_norm)) = (&iw.wk, &iw.k_norm)
        {
            if let std::collections::btree_map::Entry::Vacant(e) = session.index_k.entry(layer_id) {
                e.insert(PackedIndexKCache::new(ihd)?);
            }
            if let Some(k_cache) = session.index_k.get_mut(&layer_id) {
                // Use direct CPU matvec for tiny `[128, 512]` `wk` whenever `pre_q` came from an
                // active `Ds41VerifyPipe` (avoids re-locking `DS41_VERIFY_RT.scratch` & GPU dispatch overhead).
                let k_raw_all: Vec<Vec<f32>> =
                    if pre_q.is_some() || wk.rows().saturating_mul(wk.cols()) <= 131_072 {
                        let mut out = Vec::with_capacity(new_latents.len());
                        for (_, v) in new_latents {
                            out.push(linear_vec_cpu(v, wk, true)?);
                        }
                        out
                    } else {
                        let lat_vecs: Vec<Vec<f32>> =
                            new_latents.iter().map(|(_, v)| v.clone()).collect();
                        linear_batch_vecs(&lat_vecs, wk, true)?
                    };
                for ((g_idx, _), k_raw) in new_latents.iter().zip(k_raw_all) {
                    let rope_pos = g_idx * ratio;
                    let mut k = rms_norm_bf16(&k_raw, k_norm, self.cfg.rms_norm_eps);
                    apply_rotary_emb_tail(&mut k, rope_pos, inv_freqs, false);
                    k_cache.set_from_f32(*g_idx, &k)?;
                }
            }
        }

        let Some(k_cache) = session.index_k.get(&kv_src) else {
            return Ok(vec![Vec::new(); seqlen]);
        };
        let avail_k = compress_len.min(k_cache.len());
        if avail_k == 0 {
            return Ok(vec![Vec::new(); seqlen]);
        }

        let w_scale = (ihd as f32).sqrt().recip() * (n_ih as f32).sqrt().recip();
        let is_cand_src = self.cfg.candidate_source_layer == Some(layer_id);
        let uses_cands = self
            .cfg
            .candidate_source_layer
            .is_some_and(|src| src < layer_id);
        let topk = self.cfg.index_topk.min(avail_k);

        let mut all_idxs = Vec::with_capacity(seqlen);
        let mut new_cands = if is_cand_src {
            Vec::with_capacity(seqlen)
        } else {
            Vec::new()
        };

        let mut q_all = match pre_q {
            Some(v) => v,
            None => linear_batch_vecs(qrs, &iw.wq_b, true)?,
        };
        let mut w_proj_all = match pre_w_proj {
            Some(v) => v,
            None => linear_batch_vecs(xs, &iw.weights_proj, true)?,
        };

        if seqlen > 1 && avail_k < 1024 {
            // Parallelize all `M` tokens' RoPE + FP4 act_quant + `score_cpu` + top-k across CPU cores!
            let mut par_idxs: Vec<Vec<i32>> = vec![Vec::new(); seqlen];
            let mut par_cands: Vec<Vec<bool>> = vec![Vec::new(); seqlen];
            let cand_topk_blocks = self.cfg.candidate_topk_blocks;
            let cand_block_size = self.cfg.candidate_block_size;
            let shared_cands = &shared.candidates;
            std::thread::scope(|s| {
                for (t, (((q_slice, w_slice), idx_dst), cand_slot)) in q_all
                    .iter_mut()
                    .zip(w_proj_all.iter_mut())
                    .zip(par_idxs.iter_mut())
                    .zip(par_cands.iter_mut())
                    .enumerate()
                {
                    let mask_opt = if uses_cands {
                        shared_cands.get(t).map(Vec::as_slice)
                    } else {
                        None
                    };
                    s.spawn(move || {
                        let pos = start_pos + t;
                        for h in 0..n_ih {
                            apply_rotary_emb_tail(
                                &mut q_slice[h * ihd..(h + 1) * ihd],
                                pos,
                                inv_freqs,
                                false,
                            );
                        }
                        fp4_act_quant_ue8m0_inplace(q_slice);
                        for w in w_slice.iter_mut() {
                            *w *= w_scale;
                        }
                        let q_comp_len = (pos + 1) / ratio;
                        let mut scores =
                            k_cache.score_cpu(q_slice, w_slice, avail_k, q_comp_len, n_ih);
                        if is_cand_src {
                            *cand_slot = select_candidate_blocks(
                                &scores,
                                q_comp_len,
                                cand_topk_blocks,
                                cand_block_size,
                            );
                        } else if let Some(mask) = mask_opt {
                            for (j, sc) in scores.iter_mut().enumerate() {
                                if !mask.get(j).copied().unwrap_or(false) {
                                    *sc = f32::NEG_INFINITY;
                                }
                            }
                        }
                        let mut order: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
                        if topk > 0 && topk < order.len() {
                            order.select_nth_unstable_by(topk - 1, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                        }
                        let mut picked: Vec<usize> =
                            order.iter().take(topk).map(|&(idx, _)| idx).collect();
                        picked.sort_unstable();
                        *idx_dst = picked
                            .into_iter()
                            .map(|idx| {
                                if idx < q_comp_len {
                                    (idx as i32) + offset
                                } else {
                                    -1
                                }
                            })
                            .collect();
                    });
                }
            });
            all_idxs = par_idxs;
            if is_cand_src {
                new_cands = par_cands;
            }
        } else {
            for t in 0..seqlen {
                let pos = start_pos + t;
                let q = &mut q_all[t];
                for h in 0..n_ih {
                    apply_rotary_emb_tail(&mut q[h * ihd..(h + 1) * ihd], pos, inv_freqs, false);
                }
                fp4_act_quant_ue8m0_inplace(q);
                let w_proj = &mut w_proj_all[t];
                for w in w_proj.iter_mut() {
                    *w *= w_scale;
                }

                let q_comp_len = (pos + 1) / ratio;
                let mut scores = if let Some(res) = try_metal_indexer_score_fp4(
                    &k_cache.packed,
                    &k_cache.scales,
                    q,
                    w_proj,
                    avail_k,
                    q_comp_len,
                    n_ih,
                    ihd,
                ) {
                    res?
                } else {
                    k_cache.score_cpu(q, w_proj, avail_k, q_comp_len, n_ih)
                };

                if is_cand_src {
                    let mask = select_candidate_blocks(
                        &scores,
                        q_comp_len,
                        self.cfg.candidate_topk_blocks,
                        self.cfg.candidate_block_size,
                    );
                    new_cands.push(mask);
                } else if uses_cands && let Some(mask) = shared.candidates.get(t) {
                    for (j, s) in scores.iter_mut().enumerate() {
                        if !mask.get(j).copied().unwrap_or(false) {
                            *s = f32::NEG_INFINITY;
                        }
                    }
                }

                // O(N) deterministic top-k selection (critical for 1M context where `avail_k = 1M`).
                let mut order: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
                if topk > 0 && topk < order.len() {
                    order.select_nth_unstable_by(topk - 1, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                }
                let mut picked: Vec<usize> = order.iter().take(topk).map(|&(idx, _)| idx).collect();
                picked.sort_unstable();
                let mapped: Vec<i32> = picked
                    .into_iter()
                    .map(|idx| {
                        if idx < q_comp_len {
                            (idx as i32) + offset
                        } else {
                            -1
                        }
                    })
                    .collect();
                all_idxs.push(mapped);
            }
        }

        if is_cand_src {
            shared.candidates = new_cands;
        }
        Ok(all_idxs)
    }

    /// Batched `M = 2..=8` multi-token expert-deduplicated MoE for non-pipe layers (`L2/L8/...`).
    /// Reads router gate ONCE, deduplicates active experts across all `M` tokens, loads each unique
    /// expert ONCE, and executes `try_metal_batch_moe_dedup` in 1 GPU command buffer!
    fn forward_moe_batch(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        lw: &Ds41LayerFixedWeights,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let m = xs.len();
        let dim = self.cfg.hidden_size;
        let raw_scores_all = linear_batch_vecs(xs, &lw.gate_weight, false)?;
        let inv_temp = 1.0 / self.cfg.gate_temp.max(1e-6);

        let mut unique_ids: Vec<usize> = Vec::new();
        let mut unique_masks: Vec<u32> = Vec::new();
        let mut unique_weights: Vec<[f32; DS41_VERIFY_MAX_BATCH]> = Vec::new();
        let mut eid_to_slot: BTreeMap<usize, usize> = BTreeMap::new();

        for (t, raw_scores) in raw_scores_all.iter().enumerate() {
            let mut scores = Vec::with_capacity(raw_scores.len());
            for &r in raw_scores {
                let v = f64::from(r * inv_temp);
                let s = match self.cfg.scoring_func.as_str() {
                    "sigmoid" => 1.0 / (1.0 + (-v).exp()),
                    _ => {
                        let sp = if v > 20.0 {
                            v
                        } else if v < -20.0 {
                            v.exp()
                        } else {
                            (1.0 + v.exp()).ln()
                        };
                        sp.sqrt()
                    }
                };
                scores.push(s as f32);
            }
            if self.cfg.scoring_func == "softmax" {
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f64;
                for s in &mut scores {
                    let e = (f64::from(*s - mx)).exp();
                    sum += e;
                    *s = e as f32;
                }
                for s in &mut scores {
                    *s = (f64::from(*s) / sum) as f32;
                }
            }
            let mut biased: Vec<(usize, f32)> = scores
                .iter()
                .enumerate()
                .map(|(i, &s)| (i, s + lw.gate_bias.get(i).copied().unwrap_or(0.0)))
                .collect();
            biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let k = self.cfg.num_experts_per_tok.min(biased.len());
            let mut w_sum = 0.0_f64;
            for &(eid, _) in biased.iter().take(k) {
                w_sum += f64::from(scores[eid]);
            }
            let denom = if self.cfg.norm_topk_prob && k > 1 {
                w_sum + 1e-20
            } else {
                1.0
            };
            for &(eid, _) in biased.iter().take(k) {
                let rw = ((f64::from(scores[eid]) / denom) as f32) * self.cfg.routed_scaling_factor;
                if let Some(&slot) = eid_to_slot.get(&eid) {
                    unique_masks[slot] |= 1_u32 << t;
                    unique_weights[slot][t] = rw;
                } else {
                    let slot = unique_ids.len();
                    eid_to_slot.insert(eid, slot);
                    unique_ids.push(eid);
                    unique_masks.push(1_u32 << t);
                    let mut w8 = [0.0_f32; DS41_VERIFY_MAX_BATCH];
                    w8[t] = rw;
                    unique_weights.push(w8);
                }
            }
        }

        self.dedup_total_slots
            .fetch_add(m * self.cfg.num_experts_per_tok, Ordering::Relaxed);
        self.dedup_unique_experts
            .fetch_add(unique_ids.len(), Ordering::Relaxed);
        self.dedup_layers_measured.fetch_add(1, Ordering::Relaxed);

        let experts = self
            .weights
            .load_routed_experts_batch(layer_id, &unique_ids)?;
        let mut x_flat = Vec::with_capacity(m * dim);
        for x in xs {
            x_flat.extend_from_slice(x);
        }
        let routed_refs: Vec<(&Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])> = experts
            .iter()
            .zip(unique_masks.iter())
            .zip(unique_weights.iter())
            .map(|((arc, &mask), &w8)| (arc.as_ref(), mask, w8))
            .collect();
        if let Some(res) = try_metal_batch_moe_dedup(
            &x_flat,
            m,
            &routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            let y_flat = res?;
            let mut outs = Vec::with_capacity(m);
            for t in 0..m {
                outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
            }
            return Ok(outs);
        }
        let cuda_routed_refs: Vec<(usize, &Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])> =
            unique_ids
                .iter()
                .zip(experts.iter())
                .zip(unique_masks.iter())
                .zip(unique_weights.iter())
                .map(|(((&eid, arc), &mask), &w8)| (eid, arc.as_ref(), mask, w8))
                .collect();
        if let Some(res) = try_cuda_batch_moe_dedup_ep(
            &x_flat,
            m,
            &cuda_routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            let y_flat = res?;
            let mut outs = Vec::with_capacity(m);
            for t in 0..m {
                outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
            }
            return Ok(outs);
        }

        // CPU fallback reusing deduplicated loaded experts.
        let mut outs = vec![vec![0.0_f32; dim]; m];
        for ((exp, &mask), &w8) in experts
            .iter()
            .zip(unique_masks.iter())
            .zip(unique_weights.iter())
        {
            for t in 0..m {
                if (mask & (1_u32 << t)) != 0 {
                    let y =
                        self.run_expert_swiglu(&xs[t], &exp.w1, &exp.w2, &exp.w3, Some(w8[t]))?;
                    for d in 0..dim {
                        outs[t][d] += y[d];
                    }
                }
            }
        }
        for t in 0..m {
            let sh =
                self.run_expert_swiglu(&xs[t], &lw.shared_w1, &lw.shared_w2, &lw.shared_w3, None)?;
            for d in 0..dim {
                outs[t][d] = bf16_round(outs[t][d] + sh[d]);
            }
        }
        Ok(outs)
    }

    fn forward_moe_token(
        &self,
        layer_id: usize,
        x: &[f32],
        is_image: bool,
        lw: &Ds41LayerFixedWeights,
    ) -> CoreResult<Vec<f32>> {
        let dim = self.cfg.hidden_size;
        // 1. Gate scores (`model.py` lines 813-829).
        let raw_scores = linear_vec(x, &lw.gate_weight, false)?;
        let inv_temp = 1.0 / self.cfg.gate_temp.max(1e-6);
        let mut scores = Vec::with_capacity(raw_scores.len());
        for &r in &raw_scores {
            let v = f64::from(r * inv_temp);
            let s = match self.cfg.scoring_func.as_str() {
                "sigmoid" => 1.0 / (1.0 + (-v).exp()),
                _ => {
                    // `sqrt(softplus(v))`
                    let sp = if v > 20.0 {
                        v
                    } else if v < -20.0 {
                        v.exp()
                    } else {
                        (1.0 + v.exp()).ln()
                    };
                    sp.sqrt()
                }
            };
            scores.push(s as f32);
        }
        if self.cfg.scoring_func == "softmax" {
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f64;
            for s in &mut scores {
                let e = (f64::from(*s - m)).exp();
                sum += e;
                *s = e as f32;
            }
            for s in &mut scores {
                *s = (f64::from(*s) / sum) as f32;
            }
        }

        let bias = if is_image {
            lw.gate_bias_vl.as_deref().unwrap_or(&lw.gate_bias)
        } else {
            &lw.gate_bias
        };
        let mut biased: Vec<(usize, f32)> = scores
            .iter()
            .enumerate()
            .map(|(i, &s)| (i, s + bias.get(i).copied().unwrap_or(0.0)))
            .collect();
        biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let k = self.cfg.num_experts_per_tok.min(biased.len());
        let mut indices = Vec::with_capacity(k);
        let mut weights = Vec::with_capacity(k);
        let mut w_sum = 0.0_f64;
        for &(eid, _) in biased.iter().take(k) {
            indices.push(eid);
            let w = scores[eid];
            weights.push(w);
            w_sum += f64::from(w);
        }
        if self.cfg.norm_topk_prob && k > 1 {
            let denom = w_sum + 1e-20;
            for w in &mut weights {
                *w = (f64::from(*w) / denom) as f32;
            }
        }
        for w in &mut weights {
            *w *= self.cfg.routed_scaling_factor;
        }

        // 2. Batch-load top-k routed experts (parallel NVMe `pread` into UMA buffers on misses).
        let experts = self.weights.load_routed_experts_batch(layer_id, &indices)?;

        // 3. Fused 1-command-buffer Metal GPU path for ALL 6 routed + 1 shared expert (21 GEMVs)!
        let routed_refs: Vec<(&Ds41ExpertWeights, f32)> = experts
            .iter()
            .zip(weights.iter())
            .map(|(arc, &rw)| (arc.as_ref(), rw))
            .collect();
        if let Some(res) = try_metal_resident_moe_fused(
            x,
            &routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            return res;
        }
        let cuda_routed_refs: Vec<(usize, &Ds41ExpertWeights, f32)> = indices
            .iter()
            .zip(experts.iter())
            .zip(weights.iter())
            .map(|((&eid, arc), &rw)| (eid, arc.as_ref(), rw))
            .collect();
        if let Some(res) = try_cuda_resident_moe_ep(
            x,
            &cuda_routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            return res;
        }

        // Fallback (CPU-only or `TVRQ` experts): per-expert SwiGLU + shared expert.
        let mut y = vec![0.0_f32; dim];
        for (exp, &rw) in experts.iter().zip(weights.iter()) {
            let out = self.run_expert_swiglu(x, &exp.w1, &exp.w2, &exp.w3, Some(rw))?;
            for d in 0..dim {
                y[d] += out[d];
            }
        }
        let shared_out =
            self.run_expert_swiglu(x, &lw.shared_w1, &lw.shared_w2, &lw.shared_w3, None)?;
        for d in 0..dim {
            y[d] = bf16_round(y[d] + shared_out[d]);
        }
        Ok(y)
    }

    fn run_expert_swiglu(
        &self,
        x: &[f32],
        w1: &Ds41LinearWeight,
        w2: &Ds41LinearWeight,
        w3: &Ds41LinearWeight,
        route_weight: Option<f32>,
    ) -> CoreResult<Vec<f32>> {
        let mut gate = linear_vec(x, w1, true)?;
        let mut up = linear_vec(x, w3, true)?;
        let limit = self.cfg.swiglu_limit;
        let rw = route_weight.unwrap_or(1.0);
        let mut act = Vec::with_capacity(gate.len());
        for (g, u) in gate.iter_mut().zip(up.iter_mut()) {
            if limit > 0.0 {
                *u = u.clamp(-limit, limit);
                *g = g.min(limit);
            }
            let gf = f64::from(*g);
            let silu = gf / (1.0 + (-gf).exp());
            let val = (silu * f64::from(*u) * f64::from(rw)) as f32;
            act.push(bf16_round(val));
        }
        linear_vec(&act, w2, true)
    }

    /// Runs prompt prefill followed by `max_new_tokens` autoregressive decode steps.
    pub fn generate_tokens(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> CoreResult<Ds41GenerateOutput> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(CoreError::Config(
                "temperature must be a finite value >= 0.0",
            ));
        }
        let max_new = max_new_tokens.max(1);
        let t_start = Instant::now();
        let prompt_tokens = self.tokenizer.encode_user_prompt(prompt)?;
        let mut session = self.new_session();

        let mut logits = self.forward_logits(&prompt_tokens, 0, &mut session)?;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_new);
        let mut cur_pos = prompt_tokens.len();
        let mut finish_reason = "length";

        let mut next_tok = sample_logits_deterministic(&logits, temperature, cur_pos as u64);
        generated.push(next_tok);
        if next_tok == self.cfg.eos_token_id {
            finish_reason = "stop";
        } else {
            for step in 1..max_new {
                logits = self.forward_logits(&[next_tok], cur_pos, &mut session)?;
                cur_pos += 1;
                next_tok =
                    sample_logits_deterministic(&logits, temperature, (cur_pos + step) as u64);
                generated.push(next_tok);
                if next_tok == self.cfg.eos_token_id {
                    finish_reason = "stop";
                    break;
                }
            }
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.001);
        let itl_ms = if generated.len() > 1 {
            decode_ms / ((generated.len() - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = (generated.len() as f64) / (total_ms / 1000.0).max(1e-6);
        let (wb, er) = self.weights.stats();
        let text = self.tokenizer.decode_tokens(&generated);

        Ok(Ds41GenerateOutput {
            prompt_tokens,
            generated_tokens: generated,
            last_logits: logits,
            text,
            finish_reason,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
            verified_weight_bytes_read: wb,
            verified_engram_rows_read: er,
            backend_label: self.backend_label(),
        })
    }
}

pub(crate) fn sample_logits_deterministic(logits: &[f32], temperature: f32, seed: u64) -> u32 {
    if temperature <= 0.0 || logits.is_empty() {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }
    let inv_t = 1.0 / temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut best_idx = 0_usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut rng = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    for (i, &v) in logits.iter().enumerate() {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = (((rng >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64);
        let gumbel = -(-u.ln()).ln();
        let score = f64::from((v - max_l) * inv_t) + gumbel;
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    best_idx as u32
}
