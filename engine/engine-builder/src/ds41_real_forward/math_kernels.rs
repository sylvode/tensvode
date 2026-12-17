//! Core DeepSeek-V4.1 math, FP8/FP4 activation quantization, YaRN RoPE, and linear/GEMV helpers.


use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    CancelToken, bf16_to_f32, f32_to_bf16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32, linear_gemv, ue8m0_to_f32,
};

use crate::ds41_real_cuda::{
    try_cuda_batch_gemm, try_cuda_batch_gemm_group, try_cuda_resident_gemv,
};
use crate::ds41_real_metal::{
    DS41_VERIFY_MAX_BATCH, try_metal_batch_gemm,
    try_metal_batch_gemm_group, try_metal_resident_gemv,
};
use crate::ds41_real_weights::Ds41LinearWeight;

pub(crate) fn bf16_round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

#[inline]
pub(super) fn fast_log2_ceil(x: f32) -> i32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    exp - 127 + i32::from(man != 0)
}

#[inline]
pub(super) fn fast_pow2(exp: i32) -> f32 {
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
pub(super) fn fp4_act_quant_ue8m0_inplace(x: &mut [f32]) {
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

pub(super) const FP4_LUT_F32: [f32; 16] = [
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

pub(super) fn precompute_rope_inv_freqs(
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
pub(super) fn apply_rotary_emb_tail(vec: &mut [f32], pos: usize, inv_freqs: &[f64], inverse: bool) {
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

pub(super) fn linear_vec_cpu(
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
pub(super) struct PrecomputedHostAttn {
    pub(super) comp_kvs: Option<Vec<Vec<f32>>>,
    pub(super) comp_scores: Option<Vec<Vec<f32>>>,
    pub(super) idx_w_proj: Option<Vec<Vec<f32>>>,
    pub(super) idx_q: Option<Vec<Vec<f32>>>,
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

pub(super) fn f16_le_to_f32(lo: u8, hi: u8) -> f32 {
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

pub(super) fn cpu_ih4_swar_row_dot(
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

pub(super) fn cpu_ih4_swar_gemv(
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

pub(super) fn cpu_fp8_block32_gemv(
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

pub(super) fn fp8_block32_rows(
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

pub(super) fn cpu_mxfp4_gemv(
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

pub(super) fn mxfp4_rows(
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

pub(super) fn cpu_bf16_gemv(data: &[u16], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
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

pub(super) fn bf16_rows(data: &[u16], x: &[f32], cols: usize, r_start: usize, y_out: &mut [f32]) {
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

pub(super) fn cpu_f32_gemv(data: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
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
pub(super) fn select_candidate_blocks(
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
