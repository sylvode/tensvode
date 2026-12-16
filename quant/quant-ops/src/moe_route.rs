//! Synchronized MoE intermediate channel selection (`channel.select.v1`, `Q16`) and
//! DeepSeek-V4.1 dual-bias `sqrtsoftplus` routing (`ds.route.v1`, `Q68`, `DS.3`).

use crate::moe::{ExpertWeights, MoeActivation};
use crate::weights::QuantWeightMatrix;
use std::collections::BTreeSet;
use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, QuantErrorCode, checked_group_code_bytes,
    checked_groups_per_row,
};

/// DeepSeek-V4.1 routing weight scaling factor (`1.5 * s_i / (sum(s) + 1e-20)`).
pub const DS41_ROUTE_SCALE: f64 = 1.5;
/// DeepSeek-V4.1 routing denominator epsilon (`1e-20`).
pub const DS41_ROUTE_EPS: f64 = 1e-20;
/// DeepSeek-V4.1 default asymmetric SwiGLU activation clamp limit (`10.0`).
pub const DS41_SWIGLU_LIMIT: f32 = 10.0;

/// Output of synchronized intermediate channel selection (`channel.select.v1`, `Q16`).
#[derive(Clone, Debug)]
pub struct ChannelSelectOutput {
    pub expert: ExpertWeights,
    pub kept_channels: Vec<usize>,
    pub lossy_reencoded: bool,
}

/// Synchronized intermediate channel selection across `(gate?, up, down)` (`channel.select.v1`, `Q16`).
///
/// - Verifies IDENTICAL kept-channel sequence `S` across `(gate?, up, down)`; any mismatch returns
///   [`QuantErrorCode::ProjectionDesync`] (exit 55).
/// - If selection splits across any quant group/block boundary without `allow_requantize == true`,
///   returns [`QuantErrorCode::LossyNotAuthorized`] (exit 59).
#[allow(clippy::too_many_arguments)]
pub fn channel_select(
    kept_gate: Option<&[usize]>,
    kept_up: &[usize],
    kept_down: &[usize],
    expert: &ExpertWeights,
    activation: MoeActivation,
    allow_requantize: bool,
    cancel: &CancelToken,
) -> CoreResult<ChannelSelectOutput> {
    cancel.check("channel.select.v1")?;
    let (inter, _hidden) = expert.validate(activation)?;
    match (activation, kept_gate) {
        (MoeActivation::SiLuGated, None) | (MoeActivation::ReLu2TwoProj, Some(_)) => {
            return Err(CoreError::quant(
                QuantErrorCode::ProjectionDesync,
                "channel.select.v1",
                "kept_gate presence disagrees with MoeActivation",
            ));
        }
        _ => {}
    }
    if kept_up != kept_down {
        return Err(CoreError::quant(
            QuantErrorCode::ProjectionDesync,
            "channel.select.v1",
            "kept_up and kept_down channel sequences do not match",
        ));
    }
    if let Some(kg) = kept_gate
        && kg != kept_up
    {
        return Err(CoreError::quant(
            QuantErrorCode::ProjectionDesync,
            "channel.select.v1",
            "kept_gate sequence differs from kept_up/kept_down",
        ));
    }
    if kept_up.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "channel.select.v1",
            "kept channel sequence must be non-empty",
        ));
    }
    let mut seen = BTreeSet::new();
    for &ch in kept_up {
        if ch >= inter || !seen.insert(ch) {
            return Err(CoreError::quant(
                QuantErrorCode::ProjectionDesync,
                "channel.select.v1",
                format!("invalid or duplicate channel index {ch} for intermediate_size {inter}"),
            ));
        }
    }

    let (new_gate, gate_lossy) = match &expert.gate {
        Some(g) => {
            let (m, l) = slice_matrix_rows(g, kept_up, allow_requantize, cancel)?;
            (Some(m), l)
        }
        None => (None, false),
    };
    let (new_up, up_lossy) = slice_matrix_rows(&expert.up, kept_up, allow_requantize, cancel)?;
    let (new_down, down_lossy) =
        slice_matrix_cols(&expert.down, kept_up, allow_requantize, cancel)?;

    Ok(ChannelSelectOutput {
        expert: ExpertWeights {
            origin_id: expert.origin_id,
            gate: new_gate,
            up: new_up,
            down: new_down,
        },
        kept_channels: kept_up.to_vec(),
        lossy_reencoded: gate_lossy || up_lossy || down_lossy,
    })
}

fn check_intact_groups(selected: &[usize], total: usize, group_size: usize) -> Option<Vec<usize>> {
    if group_size <= 1 {
        return Some(selected.to_vec());
    }
    let mut pos = 0_usize;
    let mut groups = Vec::new();
    while pos < selected.len() {
        let first = selected[pos];
        if !first.is_multiple_of(group_size) {
            return None;
        }
        let g_idx = first / group_size;
        let g_len = (total - first).min(group_size);
        if pos + g_len > selected.len() {
            return None;
        }
        for offset in 0..g_len {
            if selected[pos + offset] != first + offset {
                return None;
            }
        }
        groups.push(g_idx);
        pos += g_len;
    }
    Some(groups)
}

fn slice_matrix_rows(
    mat: &QuantWeightMatrix,
    kept_rows: &[usize],
    allow_requantize: bool,
    cancel: &CancelToken,
) -> CoreResult<(QuantWeightMatrix, bool)> {
    let row_blk = mat.row_block_size();
    let aligned = check_intact_groups(kept_rows, mat.rows(), row_blk).is_some();
    if !aligned && !allow_requantize {
        return Err(CoreError::quant(
            QuantErrorCode::LossyNotAuthorized,
            "channel.select.v1",
            format!(
                "row selection splits coupled {row_blk}-row quant block in `{}` without allow_requantize",
                mat.format_id()
            ),
        ));
    }
    if row_blk == 1
        && let Some(sliced) = slice_independent_rows_lossless(mat, kept_rows)?
    {
        return Ok((sliced, false));
    }
    let cols = mat.cols();
    let new_rows = kept_rows.len();
    let mut dense = vec![0.0_f32; new_rows * cols];
    for (dst_r, &src_r) in kept_rows.iter().enumerate() {
        mat.decode_row_into(src_r, &mut dense[dst_r * cols..(dst_r + 1) * cols])?;
    }
    let rebuilt = reencode_matching_format(mat, &dense, new_rows, cols, cancel)?;
    Ok((rebuilt, !aligned))
}

fn slice_independent_rows_lossless(
    mat: &QuantWeightMatrix,
    kept_rows: &[usize],
) -> CoreResult<Option<QuantWeightMatrix>> {
    let new_rows = kept_rows.len();
    let cols = mat.cols();
    match mat {
        QuantWeightMatrix::SymInt {
            bits,
            group_size,
            scales_f16_le,
            packed_codes,
            ..
        } => {
            let gpr = checked_groups_per_row(cols as u64, *group_size as u64)? as usize;
            let gcb = checked_group_code_bytes(*group_size as u64, u64::from(*bits))? as usize;
            let mut ns = Vec::with_capacity(new_rows * gpr * 2);
            let mut nc = Vec::with_capacity(new_rows * gpr * gcb);
            for &r in kept_rows {
                ns.extend_from_slice(&scales_f16_le[r * gpr * 2..(r + 1) * gpr * 2]);
                nc.extend_from_slice(&packed_codes[r * gpr * gcb..(r + 1) * gpr * gcb]);
            }
            Ok(Some(QuantWeightMatrix::SymInt {
                rows: new_rows,
                cols,
                bits: *bits,
                group_size: *group_size,
                scales_f16_le: ns,
                packed_codes: nc,
            }))
        }
        QuantWeightMatrix::DsMxfp4 {
            i8_packed,
            ue8m0_scales,
            ..
        } => {
            let pcols = cols / 2;
            let scols = cols.div_ceil(32);
            let mut np = Vec::with_capacity(new_rows * pcols);
            let mut ns = Vec::with_capacity(new_rows * scols);
            for &r in kept_rows {
                np.extend_from_slice(&i8_packed[r * pcols..(r + 1) * pcols]);
                ns.extend_from_slice(&ue8m0_scales[r * scols..(r + 1) * scols]);
            }
            Ok(Some(QuantWeightMatrix::DsMxfp4 {
                rows: new_rows,
                cols,
                i8_packed: np,
                ue8m0_scales: ns,
            }))
        }
        QuantWeightMatrix::DenseF32 { data, .. } => {
            let mut nd = Vec::with_capacity(new_rows * cols);
            for &r in kept_rows {
                nd.extend_from_slice(&data[r * cols..(r + 1) * cols]);
            }
            Ok(Some(QuantWeightMatrix::DenseF32 {
                rows: new_rows,
                cols,
                data: nd,
            }))
        }
        _ => Ok(None),
    }
}

fn slice_matrix_cols(
    mat: &QuantWeightMatrix,
    kept_cols: &[usize],
    allow_requantize: bool,
    cancel: &CancelToken,
) -> CoreResult<(QuantWeightMatrix, bool)> {
    let gsize = mat.col_group_size();
    let intact_groups = check_intact_groups(kept_cols, mat.cols(), gsize);
    let aligned = intact_groups.is_some();
    if !aligned && !allow_requantize {
        return Err(CoreError::quant(
            QuantErrorCode::LossyNotAuthorized,
            "channel.select.v1",
            format!(
                "column selection splits K-axis group_size={gsize} in `{}` without allow_requantize",
                mat.format_id()
            ),
        ));
    }
    if let Some(groups) = intact_groups
        && let Some(sliced) = slice_cols_lossless_by_group(mat, kept_cols, &groups)?
    {
        return Ok((sliced, false));
    }
    let rows = mat.rows();
    let old_cols = mat.cols();
    let new_cols = kept_cols.len();
    let mut row_buf = vec![0.0_f32; old_cols];
    let mut dense = Vec::with_capacity(rows * new_cols);
    for r in 0..rows {
        mat.decode_row_into(r, &mut row_buf)?;
        for &c in kept_cols {
            dense.push(row_buf[c]);
        }
    }
    let rebuilt = reencode_matching_format(mat, &dense, rows, new_cols, cancel)?;
    Ok((rebuilt, !aligned))
}

fn slice_cols_lossless_by_group(
    mat: &QuantWeightMatrix,
    kept_cols: &[usize],
    groups: &[usize],
) -> CoreResult<Option<QuantWeightMatrix>> {
    let rows = mat.rows();
    let old_cols = mat.cols();
    let new_cols = kept_cols.len();
    match mat {
        QuantWeightMatrix::SymInt {
            bits,
            group_size,
            scales_f16_le,
            packed_codes,
            ..
        } => {
            if groups
                .iter()
                .take(groups.len().saturating_sub(1))
                .any(|&g| (old_cols - g * *group_size) < *group_size)
            {
                return Ok(None);
            }
            let old_gpr = checked_groups_per_row(old_cols as u64, *group_size as u64)? as usize;
            let gcb = checked_group_code_bytes(*group_size as u64, u64::from(*bits))? as usize;
            let mut ns = Vec::with_capacity(rows * groups.len() * 2);
            let mut nc = Vec::with_capacity(rows * groups.len() * gcb);
            for r in 0..rows {
                for &g in groups {
                    let gi = r * old_gpr + g;
                    ns.extend_from_slice(&scales_f16_le[gi * 2..gi * 2 + 2]);
                    nc.extend_from_slice(&packed_codes[gi * gcb..(gi + 1) * gcb]);
                }
            }
            Ok(Some(QuantWeightMatrix::SymInt {
                rows,
                cols: new_cols,
                bits: *bits,
                group_size: *group_size,
                scales_f16_le: ns,
                packed_codes: nc,
            }))
        }
        QuantWeightMatrix::DenseF32 { data, .. } => {
            let mut nd = Vec::with_capacity(rows * new_cols);
            for r in 0..rows {
                let row = &data[r * old_cols..(r + 1) * old_cols];
                for &c in kept_cols {
                    nd.push(row[c]);
                }
            }
            Ok(Some(QuantWeightMatrix::DenseF32 {
                rows,
                cols: new_cols,
                data: nd,
            }))
        }
        _ => Ok(None),
    }
}

fn reencode_matching_format(
    template: &QuantWeightMatrix,
    dense: &[f32],
    rows: usize,
    cols: usize,
    cancel: &CancelToken,
) -> CoreResult<QuantWeightMatrix> {
    match template {
        QuantWeightMatrix::SymInt {
            bits, group_size, ..
        } => QuantWeightMatrix::encode_sym_int(dense, rows, cols, *bits, *group_size),
        QuantWeightMatrix::AffineZp {
            bits, group_size, ..
        } => QuantWeightMatrix::encode_affine_zp(dense, rows, cols, *bits, *group_size),
        QuantWeightMatrix::AffineBias {
            bits, group_size, ..
        } => QuantWeightMatrix::encode_affine_bias(dense, rows, cols, *bits, *group_size),
        QuantWeightMatrix::Bin1 { group_size, .. } => {
            QuantWeightMatrix::encode_bin1(dense, rows, cols, *group_size)
        }
        QuantWeightMatrix::DsMxfp4 { .. } if cols.is_multiple_of(2) => {
            QuantWeightMatrix::encode_ds_mxfp4(dense, rows, cols)
        }
        QuantWeightMatrix::DsFp8_32x32 { .. } => {
            QuantWeightMatrix::encode_ds_fp8_32x32(dense, rows, cols)
        }
        QuantWeightMatrix::Ih4Swar {
            rate, group_size, ..
        } if cols.is_multiple_of(4) => {
            QuantWeightMatrix::encode_ih4_swar(dense, rows, cols, *rate, *group_size)
        }
        QuantWeightMatrix::OutPair(mat) => QuantWeightMatrix::encode_out_pair(
            dense,
            rows,
            cols,
            mat.bits_per_pair,
            0x5EED,
            8,
            cancel,
        ),
        _ => QuantWeightMatrix::dense_f32(rows, cols, dense.to_vec()),
    }
}

/// Output of DeepSeek-V4.1 dual-bias `sqrtsoftplus` router (`ds.route.v1`, `Q68`).
#[derive(Clone, Debug, PartialEq)]
pub struct DsRouteOutput {
    /// Selected original expert IDs (`[num_tokens, top_k]`).
    pub topk_orig_ids: Vec<u32>,
    /// Unbiased routing weights `1.5 * s_{e_i} / (sum(s_{e_j}) + 1e-20)` (`[num_tokens, top_k]`).
    pub weights: Vec<f32>,
    /// Top-k selected per token.
    pub top_k: usize,
}

#[inline]
fn stable_sqrt_softplus(z: f32) -> f64 {
    let z64 = f64::from(z);
    let sp = if z64 > 0.0 {
        z64 + (-z64).exp().ln_1p()
    } else {
        z64.exp().ln_1p()
    };
    sp.max(0.0).sqrt()
}

/// Exact DeepSeek-V4.1 dual-bias `sqrtsoftplus` router from input hidden states `x` and
/// `w_gate` (`ds.route.v1`, `Q68`, `DS.3`).
#[allow(clippy::too_many_arguments)]
pub fn ds_route(
    x: &[f32],
    num_tokens: usize,
    hidden: usize,
    w_gate: &[f32],
    num_experts: usize,
    bias: &[f32],
    bias_vl: Option<&[f32]>,
    image_mask: Option<&[bool]>,
    survival_mask: Option<&[bool]>,
    top_k: usize,
    gate_temp: f32,
    cancel: &CancelToken,
) -> CoreResult<DsRouteOutput> {
    cancel.check("ds.route.v1")?;
    if num_tokens == 0 || hidden == 0 || num_experts == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.route.v1",
            "num_tokens, hidden, and num_experts must be positive",
        ));
    }
    if x.len() != num_tokens * hidden || w_gate.len() != num_experts * hidden {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.route.v1",
            "router x or w_gate shape mismatch",
        ));
    }
    if !gate_temp.is_finite() || gate_temp <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds.route.v1",
            format!("gate_temp must be positive finite, got {gate_temp}"),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || w_gate.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds.route.v1",
            "non-finite input or router weight",
        ));
    }
    let mut logits = Vec::with_capacity(num_tokens * num_experts);
    for tok in 0..num_tokens {
        let x_row = &x[tok * hidden..(tok + 1) * hidden];
        for e in 0..num_experts {
            let w_row = &w_gate[e * hidden..(e + 1) * hidden];
            let mut acc = 0.0_f64;
            for d in 0..hidden {
                acc += f64::from(x_row[d]) * f64::from(w_row[d]);
            }
            let logit = (acc / f64::from(gate_temp)) as f32;
            if !logit.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "ds.route.v1",
                    "router logit overflowed f32",
                ));
            }
            logits.push(logit);
        }
    }
    ds_route_from_logits(
        &logits,
        num_tokens,
        num_experts,
        bias,
        bias_vl,
        image_mask,
        survival_mask,
        top_k,
        cancel,
    )
}

/// Exact DeepSeek-V4.1 dual-bias `sqrtsoftplus` router from precomputed FP32 `logits`
/// (`[num_tokens, num_experts]`) (`ds.route.v1`, `Q68`, `DS.3`).
#[allow(clippy::too_many_arguments)]
pub fn ds_route_from_logits(
    logits: &[f32],
    num_tokens: usize,
    num_experts: usize,
    bias: &[f32],
    bias_vl: Option<&[f32]>,
    image_mask: Option<&[bool]>,
    survival_mask: Option<&[bool]>,
    top_k: usize,
    cancel: &CancelToken,
) -> CoreResult<DsRouteOutput> {
    cancel.check("ds.route.v1")?;
    if num_tokens == 0 || num_experts == 0 || top_k == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.route.v1",
            "num_tokens, num_experts, and top_k must be >= 1",
        ));
    }
    if logits.len() != num_tokens * num_experts || bias.len() != num_experts {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.route.v1",
            "logits or bias length mismatch",
        ));
    }
    if let Some(bvl) = bias_vl
        && bvl.len() != num_experts
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.route.v1",
            "bias_vl length != num_experts",
        ));
    }
    if let Some(im) = image_mask
        && im.len() != num_tokens
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.route.v1",
            "image_mask length != num_tokens",
        ));
    }
    if let Some(sm) = survival_mask
        && sm.len() != num_experts
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.route.v1",
            "survival_mask length != num_experts",
        ));
    }
    let surviving = survival_mask.map_or(num_experts, |sm| sm.iter().filter(|&&ok| ok).count());
    if surviving < top_k {
        return Err(CoreError::quant(
            QuantErrorCode::ProjectionDesync,
            "ds.route.v1",
            format!("surviving experts ({surviving}) < required top_k ({top_k})"),
        ));
    }
    if logits.iter().any(|v| !v.is_finite())
        || bias.iter().any(|v| !v.is_finite())
        || bias_vl.is_some_and(|b| b.iter().any(|v| !v.is_finite()))
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds.route.v1",
            "non-finite router logits or bias rejected",
        ));
    }

    let mut topk_orig_ids = Vec::with_capacity(num_tokens * top_k);
    let mut weights = Vec::with_capacity(num_tokens * top_k);
    let mut scored: Vec<(u32, f64, f64)> = Vec::with_capacity(num_experts);

    for tok in 0..num_tokens {
        let is_image = image_mask.is_some_and(|im| im[tok]);
        let active_bias = if is_image {
            bias_vl.ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "ds.route.v1",
                    "image_mask=true requires bias_vl",
                )
            })?
        } else {
            bias
        };

        scored.clear();
        let row = &logits[tok * num_experts..(tok + 1) * num_experts];
        for e in 0..num_experts {
            let alive = survival_mask.is_none_or(|sm| sm[e]);
            let s_e = stable_sqrt_softplus(row[e]);
            let sel = if alive {
                s_e + f64::from(active_bias[e])
            } else {
                f64::NEG_INFINITY
            };
            scored.push((e as u32, sel, s_e));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut s_sum = 0.0_f64;
        for &(_, _, s_e) in scored.iter().take(top_k) {
            s_sum += s_e;
        }
        let denom = s_sum + DS41_ROUTE_EPS;
        for &(orig_id, _, s_e) in scored.iter().take(top_k) {
            topk_orig_ids.push(orig_id);
            weights.push((DS41_ROUTE_SCALE * s_e / denom) as f32);
        }
    }

    Ok(DsRouteOutput {
        topk_orig_ids,
        weights,
        top_k,
    })
}
