//! DeepSeek-V4.1 4-stream Hyper-Connections (`ds.hc_mix.v1`, `Q69`) and re-exports of
//! deterministic Engram lookup and gated injection (`engram.lookup_ids.v1`, `engram.inject.v1`,
//! `Q70`, `DS.3`, `DS.5`).

pub use crate::engram::{
    DS41_ENGRAM_COLS, DS41_ENGRAM_DEAD, DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L1_ROWS,
    DS41_ENGRAM_L14_MULTS, DS41_ENGRAM_L14_ROWS, DS41_ENGRAM_PRIME_BASE, EngramInjectOutput,
    EngramLookupOutput, NgramHashState, build_engram_vocab_map, ds41_engram_offsets,
    ds41_engram_primes, engram_inject, engram_lookup_ids, fold_engram_token_text,
};

use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};

/// Number of parallel Hyper-Connection residual streams in DeepSeek-V4.1.
pub const DS41_HC_STREAMS: usize = 4;
/// Initial `pre_mix` vector applied before Layer 0 attention (`[1, 0, 0, 0]`).
pub const DS41_INIT_PRE_MIX: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
/// RMS epsilon used in HC and Engram per-copy normalization (`1e-20`).
pub const DS41_RMS_EPS: f64 = 1e-20;
/// Sinkhorn stabilizer and `pre_mix` floor (`1e-6`).
pub const DS41_SINKHORN_EPS: f64 = 1e-6;
/// Number of alternating row/column Sinkhorn rounds AFTER round 1 (`1 + 19 = 20` total).
pub const DS41_SINKHORN_EXTRA_ROUNDS: usize = 19;

#[inline]
pub(crate) fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub(crate) fn check_finite_slice(vals: &[f32], ctx: &'static str) -> CoreResult<()> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            ctx,
            "non-finite float rejected",
        ));
    }
    Ok(())
}

/// Hyper-Connection parameters for a single sublayer (`attn` or `ffn`) (`ds.hc_mix.v1`).
#[derive(Clone, Debug, PartialEq)]
pub struct HcLayerParams {
    /// Row-major `[24, 4 * hidden_dim]` projection weights (canonical `[24, 20480]`).
    pub fn_w: Vec<f32>,
    /// Per-stream hidden dimension `D` (canonical `5120`).
    pub hidden_dim: usize,
    /// Additive bias `[24]` sliced as `pre[0..4]`, `post[4..8]`, `comb[8..24]`.
    pub base: [f32; 24],
    /// Multiplicative scales `[s_pre, s_post, s_comb]`.
    pub scale: [f32; 3],
}

impl HcLayerParams {
    /// Validates weight geometry and parameter finiteness.
    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_dim == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "HcLayerParams::validate",
                "hidden_dim must be >= 1",
            ));
        }
        let expected_w = 24_usize
            .checked_mul(DS41_HC_STREAMS)
            .and_then(|v| v.checked_mul(self.hidden_dim))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "HcLayerParams::validate",
                    "HC fn_w size overflow",
                )
            })?;
        if self.fn_w.len() != expected_w {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "HcLayerParams::validate",
                format!(
                    "fn_w len {} != expected 24*4*D ({expected_w})",
                    self.fn_w.len()
                ),
            ));
        }
        check_finite_slice(&self.fn_w, "HcLayerParams::validate")?;
        check_finite_slice(&self.base, "HcLayerParams::validate")?;
        check_finite_slice(&self.scale, "HcLayerParams::validate")?;
        Ok(())
    }
}

/// Sinkhorn-normalized Hyper-Connection mixing coefficients for one token (`ds.hc_mix.v1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcMixCoeffs {
    /// Next sublayer's collapse weights (`sigmoid(m[0..4]*s0 + base[0..4]) + 1e-6`).
    pub pre: [f32; 4],
    /// Sublayer output broadcast weights (`2 * sigmoid(m[4..8]*s1 + base[4..8])`).
    pub post: [f32; 4],
    /// Doubly-stochastic 4×4 combination matrix `comb[src_c][dst_j]` (`1 + 19` Sinkhorn rounds).
    pub comb: [[f32; 4]; 4],
}

/// Computes `(pre, post, comb)` for one token's 4-stream state `[4 * D]` (`ds.hc_mix.v1`, `Q69`).
pub fn ds_hc_compute_coeffs(
    h_4_streams: &[f32],
    params: &HcLayerParams,
) -> CoreResult<HcMixCoeffs> {
    params.validate()?;
    ds_hc_compute_coeffs_validated(h_4_streams, params)
}

/// Fast path for [`ds_hc_compute_coeffs`] when `params` has already been validated once at load
/// time (avoids scanning `491,520` `fn_w` floats twice per layer while using 4-way unrolled FP64
/// dot products for NEON auto-vectorization and exact FP64 numerical fidelity).
pub fn ds_hc_compute_coeffs_validated(
    h_4_streams: &[f32],
    params: &HcLayerParams,
) -> CoreResult<HcMixCoeffs> {
    let flat_len = DS41_HC_STREAMS * params.hidden_dim;
    if h_4_streams.len() != flat_len || params.fn_w.len() != 24 * flat_len {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.hc_mix.v1",
            format!("h_4_streams len {} != 4*D ({flat_len})", h_4_streams.len()),
        ));
    }

    let mut sum_sq0 = 0.0_f64;
    let mut sum_sq1 = 0.0_f64;
    let mut sum_sq2 = 0.0_f64;
    let mut sum_sq3 = 0.0_f64;
    let h_chunks = h_4_streams.chunks_exact(4);
    let h_rem = h_chunks.remainder();
    for c in h_chunks {
        let x0 = f64::from(c[0]);
        let x1 = f64::from(c[1]);
        let x2 = f64::from(c[2]);
        let x3 = f64::from(c[3]);
        sum_sq0 += x0 * x0;
        sum_sq1 += x1 * x1;
        sum_sq2 += x2 * x2;
        sum_sq3 += x3 * x3;
    }
    let mut sum_sq = (sum_sq0 + sum_sq1) + (sum_sq2 + sum_sq3);
    for &x in h_rem {
        let xf = f64::from(x);
        sum_sq += xf * xf;
    }
    if !sum_sq.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds.hc_mix.v1",
            "non-finite float rejected",
        ));
    }
    let inv_rms = (sum_sq / (flat_len as f64) + DS41_RMS_EPS).sqrt().recip();

    let mut m = [0.0_f64; 24];
    for (k, m_slot) in m.iter_mut().enumerate() {
        let w_row = &params.fn_w[k * flat_len..(k + 1) * flat_len];
        let mut d0 = 0.0_f64;
        let mut d1 = 0.0_f64;
        let mut d2 = 0.0_f64;
        let mut d3 = 0.0_f64;
        let hc = h_4_streams.chunks_exact(4);
        let wc = w_row.chunks_exact(4);
        let hr = hc.remainder();
        let wr = wc.remainder();
        for (hv, wv) in hc.zip(wc) {
            d0 += f64::from(hv[0]) * f64::from(wv[0]);
            d1 += f64::from(hv[1]) * f64::from(wv[1]);
            d2 += f64::from(hv[2]) * f64::from(wv[2]);
            d3 += f64::from(hv[3]) * f64::from(wv[3]);
        }
        let mut dot = (d0 + d1) + (d2 + d3);
        for (&hv, &wv) in hr.iter().zip(wr.iter()) {
            dot += f64::from(hv) * f64::from(wv);
        }
        *m_slot = dot * inv_rms;
    }

    let s0 = f64::from(params.scale[0]);
    let s1 = f64::from(params.scale[1]);
    let s2 = f64::from(params.scale[2]);

    let mut pre = [0.0_f32; 4];
    let mut post = [0.0_f32; 4];
    for j in 0..4 {
        pre[j] = (sigmoid_f64(m[j] * s0 + f64::from(params.base[j])) + DS41_SINKHORN_EPS) as f32;
        post[j] = (2.0 * sigmoid_f64(m[4 + j] * s1 + f64::from(params.base[4 + j]))) as f32;
    }

    let mut c = [[0.0_f64; 4]; 4];
    for (r, c_row) in c.iter_mut().enumerate() {
        let mut row_max = f64::NEG_INFINITY;
        let mut raw_row = [0.0_f64; 4];
        for (col, raw_slot) in raw_row.iter_mut().enumerate() {
            let idx = 8 + 4 * r + col;
            let v = m[idx] * s2 + f64::from(params.base[idx]);
            *raw_slot = v;
            row_max = row_max.max(v);
        }
        // Sinkhorn round 1: row-wise softmax + 1e-6, then column-normalize /(col_sum + 1e-6).
        let mut exp_sum = 0.0_f64;
        for (c_slot, &raw_val) in c_row.iter_mut().zip(raw_row.iter()) {
            let e = (raw_val - row_max).exp();
            *c_slot = e;
            exp_sum += e;
        }
        for c_slot in c_row.iter_mut() {
            *c_slot = *c_slot / exp_sum + DS41_SINKHORN_EPS;
        }
    }
    for col in 0..4 {
        let denom = c[0][col] + c[1][col] + c[2][col] + c[3][col] + DS41_SINKHORN_EPS;
        for row in &mut c {
            row[col] /= denom;
        }
    }
    for _ in 0..DS41_SINKHORN_EXTRA_ROUNDS {
        for row in &mut c {
            let denom = row[0] + row[1] + row[2] + row[3] + DS41_SINKHORN_EPS;
            for v in row.iter_mut() {
                *v /= denom;
            }
        }
        for col in 0..4 {
            let denom = c[0][col] + c[1][col] + c[2][col] + c[3][col] + DS41_SINKHORN_EPS;
            for row in &mut c {
                row[col] /= denom;
            }
        }
    }

    let mut comb = [[0.0_f32; 4]; 4];
    for r in 0..4 {
        for col in 0..4 {
            comb[r][col] = c[r][col] as f32;
        }
    }
    Ok(HcMixCoeffs { pre, post, comb })
}

/// Collapses 4 parallel HC streams `[4, D]` into a single stream `[D]` using `prev_pre_mix` (`DS.3`).
///
/// Used before `attn`, before `ffn`, and at final Layer 39 output before top `norm -> head`
/// (NEVER simple stream mean!).
pub fn hc_pre(
    h_4_streams: &[f32],
    prev_pre_mix: &[f32; 4],
    hidden_dim: usize,
) -> CoreResult<Vec<f32>> {
    if hidden_dim == 0 || h_4_streams.len() != DS41_HC_STREAMS * hidden_dim {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "hc_pre",
            "h_4_streams shape mismatch",
        ));
    }
    check_finite_slice(h_4_streams, "hc_pre")?;
    check_finite_slice(prev_pre_mix, "hc_pre")?;
    let mut out = vec![0.0_f32; hidden_dim];
    for (d, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (c, &w_c) in prev_pre_mix.iter().enumerate() {
            acc += f64::from(w_c) * f64::from(h_4_streams[c * hidden_dim + d]);
        }
        *dst = acc as f32;
    }
    Ok(out)
}

/// Updates 4 parallel HC streams: `h'[j] = post[j] * sublayer_out + sum_{c=0..3} comb[c][j] * h[c]`.
///
/// Sums strictly over SOURCE stream axis `c` (row index `c` of `comb`).
pub fn hc_post_comb(
    h_4_streams: &[f32],
    sublayer_out: &[f32],
    post: &[f32; 4],
    comb: &[[f32; 4]; 4],
    hidden_dim: usize,
) -> CoreResult<Vec<f32>> {
    if hidden_dim == 0
        || h_4_streams.len() != DS41_HC_STREAMS * hidden_dim
        || sublayer_out.len() != hidden_dim
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "hc_post_comb",
            "hc_post_comb input shape mismatch",
        ));
    }
    check_finite_slice(h_4_streams, "hc_post_comb")?;
    check_finite_slice(sublayer_out, "hc_post_comb")?;
    check_finite_slice(post, "hc_post_comb")?;
    for row in comb {
        check_finite_slice(row, "hc_post_comb")?;
    }
    let mut out = vec![0.0_f32; DS41_HC_STREAMS * hidden_dim];
    for j in 0..4 {
        let pj = f64::from(post[j]);
        for d in 0..hidden_dim {
            let mut acc = pj * f64::from(sublayer_out[d]);
            for (c, comb_row) in comb.iter().enumerate() {
                acc += f64::from(comb_row[j]) * f64::from(h_4_streams[c * hidden_dim + d]);
            }
            out[j * hidden_dim + d] = acc as f32;
        }
    }
    Ok(out)
}

/// Computes `h.mean(dim=stream)` across 4 HC streams — used ONLY for `L37/38/39` `main_hiddens`
/// fed to DSpark (`DS.3` #6), NEVER for final Layer 39 top `norm -> head`.
pub fn hc_dspark_mean(h_4_streams: &[f32], hidden_dim: usize) -> CoreResult<Vec<f32>> {
    if hidden_dim == 0 || h_4_streams.len() != DS41_HC_STREAMS * hidden_dim {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "hc_dspark_mean",
            "h_4_streams shape mismatch",
        ));
    }
    check_finite_slice(h_4_streams, "hc_dspark_mean")?;
    let mut out = vec![0.0_f32; hidden_dim];
    for (d, dst) in out.iter_mut().enumerate() {
        let sum = f64::from(h_4_streams[d])
            + f64::from(h_4_streams[hidden_dim + d])
            + f64::from(h_4_streams[2 * hidden_dim + d])
            + f64::from(h_4_streams[3 * hidden_dim + d]);
        *dst = (0.25 * sum) as f32;
    }
    Ok(out)
}

/// Batched output of `ds.hc_mix.v1`.
#[derive(Clone, Debug, PartialEq)]
pub struct DsHcMixOutput {
    pub updated_streams: Vec<f32>,
    pub next_pre_mix: Vec<[f32; 4]>,
    pub coeffs: Vec<HcMixCoeffs>,
}

/// Batched DeepSeek-V4.1 Hyper-Connection update (`ds.hc_mix.v1`, `Q69`).
pub fn ds_hc_mix(
    h_streams: &[f32],
    sublayer_out: &[f32],
    num_tokens: usize,
    params: &HcLayerParams,
    cancel: &CancelToken,
) -> CoreResult<DsHcMixOutput> {
    cancel.check("ds.hc_mix.v1")?;
    params.validate()?;
    let d = params.hidden_dim;
    let s_stride = DS41_HC_STREAMS * d;
    if num_tokens == 0
        || h_streams.len() != num_tokens * s_stride
        || sublayer_out.len() != num_tokens * d
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.hc_mix.v1",
            "batched ds_hc_mix shape mismatch",
        ));
    }
    let mut updated_streams = Vec::with_capacity(num_tokens * s_stride);
    let mut next_pre_mix = Vec::with_capacity(num_tokens);
    let mut coeffs = Vec::with_capacity(num_tokens);
    for tok in 0..num_tokens {
        if tok.is_multiple_of(32) {
            cancel.check("ds.hc_mix.v1")?;
        }
        let h_tok = &h_streams[tok * s_stride..(tok + 1) * s_stride];
        let y_tok = &sublayer_out[tok * d..(tok + 1) * d];
        let c = ds_hc_compute_coeffs(h_tok, params)?;
        let upd = hc_post_comb(h_tok, y_tok, &c.post, &c.comb, d)?;
        updated_streams.extend_from_slice(&upd);
        next_pre_mix.push(c.pre);
        coeffs.push(c);
    }
    Ok(DsHcMixOutput {
        updated_streams,
        next_pre_mix,
        coeffs,
    })
}
