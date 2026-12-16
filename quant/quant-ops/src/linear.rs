//! Row/tile-level quantized linear algebra, tied alias projection, deduplicated table gather,
//! transform-domain low-rank correction, and sharded greedy candidate reduction
//! (`Q10`, `Q14`, `Q17`, `Q35`, `Q55`, `Q62`).

pub use crate::act_quant::{
    ActQuantMode, ActScales, QuantizedActivation, activation_dequantize, activation_quantize,
    dequantize_activation_row,
};
pub use crate::requant::{LossReport, RequantTarget, RequantizeOutput, weight_requantize};
pub use crate::weights::QuantWeightMatrix;

use crate::act_quant::check_finite;
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};
use tensvode_quant_ir::{Binding, CorrectionDescriptor, ParamRole};

const CORRECTION_FACTOR_DOMAIN: &str = "correction_factor";

/// Grouped dot product (`dot.grouped.v1`): `sum_g (s_a[g] * s_w[g] * sum_{i in g} a[i] * w[i])`.
pub fn dot_grouped(
    a_row: &[f32],
    w_row: &[f32],
    a_group_scales: &[f32],
    w_group_scales: &[f32],
    group_size: usize,
) -> CoreResult<f32> {
    if a_row.is_empty() || a_row.len() != w_row.len() || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "dot.grouped.v1",
            "dot_grouped requires non-empty equal-length vectors and group_size >= 1",
        ));
    }
    let num_groups = a_row.len().div_ceil(group_size);
    if a_group_scales.len() != num_groups || w_group_scales.len() != num_groups {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "dot.grouped.v1",
            format!(
                "group scales len ({}, {}) != expected {num_groups}",
                a_group_scales.len(),
                w_group_scales.len()
            ),
        ));
    }
    check_finite(a_row, "dot.grouped.v1")?;
    check_finite(w_row, "dot.grouped.v1")?;
    check_finite(a_group_scales, "dot.grouped.v1")?;
    check_finite(w_group_scales, "dot.grouped.v1")?;

    let mut total = 0.0_f64;
    for g in 0..num_groups {
        let start = g * group_size;
        let end = (start + group_size).min(a_row.len());
        let mut g_acc = 0.0_f64;
        for i in start..end {
            g_acc += f64::from(a_row[i]) * f64::from(w_row[i]);
        }
        total += g_acc * f64::from(a_group_scales[g]) * f64::from(w_group_scales[g]);
    }
    let out = total as f32;
    if !out.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "dot.grouped.v1",
            "grouped dot product overflowed f32",
        ));
    }
    Ok(out)
}

/// Fused linear epilogue activation (`linear.fused.v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Epilogue {
    None,
    SiLu,
    GeLu,
    ReLu2,
}

impl Epilogue {
    /// Applies the fused epilogue scalar function in FP64 then narrows to FP32.
    #[must_use]
    pub fn apply(self, x: f32) -> f32 {
        let xf = f64::from(x);
        match self {
            Self::None => x,
            Self::SiLu => {
                let sig = if xf >= 0.0 {
                    1.0 / (1.0 + (-xf).exp())
                } else {
                    let e = xf.exp();
                    e / (1.0 + e)
                };
                (xf * sig) as f32
            }
            Self::GeLu => {
                const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
                (0.5 * xf * (1.0 + erf_approx_f64(xf * INV_SQRT_2))) as f32
            }
            Self::ReLu2 => {
                let r = xf.max(0.0);
                (r * r) as f32
            }
        }
    }
}

fn erf_approx_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Row-tiled quantized GEMV (`linear.gemv.v1`): `X[1, K] @ W[N, K]^T -> Y[N]`.
///
/// Allocates strictly `O(K)` row scratch, never expanding `W` to dense `[N, K]` RAM.
pub fn linear_gemv(x: &[f32], w: &QuantWeightMatrix, cancel: &CancelToken) -> CoreResult<Vec<f32>> {
    linear_fused(x, 1, w, None, Epilogue::None, cancel)
}

/// Row-tiled quantized GEMM (`linear.gemm.v1`): `X[M, K] @ W[N, K]^T -> Y[M, N]`.
///
/// Decodes one weight row `n` at a time into an `O(K)` scratch buffer.
pub fn linear_gemm(
    x: &[f32],
    m: usize,
    w: &QuantWeightMatrix,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    linear_fused(x, m, w, None, Epilogue::None, cancel)
}

/// Fused row-tiled quantized GEMM + single bias add + epilogue (`linear.fused.v1`, `Q14`).
pub fn linear_fused(
    x: &[f32],
    m: usize,
    w: &QuantWeightMatrix,
    bias: Option<&[f32]>,
    epilogue: Epilogue,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("linear.fused.v1")?;
    w.validate()?;
    let n = w.rows();
    let k = w.cols();
    if m == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "linear.fused.v1",
            "batch dimension M must be >= 1",
        ));
    }
    let expected_x = m.checked_mul(k).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "linear.fused.v1",
            "M*K overflow",
        )
    })?;
    if x.len() != expected_x {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "linear.fused.v1",
            format!("input len {} != M({m}) * K({k}) = {expected_x}", x.len()),
        ));
    }
    check_finite(x, "linear.fused.v1")?;
    if let Some(b) = bias {
        if b.len() != n {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "linear.fused.v1",
                format!("bias len {} != N({n})", b.len()),
            ));
        }
        check_finite(b, "linear.fused.v1")?;
    }

    let out_len = m.checked_mul(n).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "linear.fused.v1",
            "M*N overflow",
        )
    })?;
    let mut y = vec![0.0_f32; out_len];
    let mut w_row = vec![0.0_f32; k];

    for row_n in 0..n {
        if row_n.is_multiple_of(32) {
            cancel.check("linear.fused.v1")?;
        }
        w.decode_row_into(row_n, &mut w_row)?;
        let b_val = bias.map_or(0.0_f64, |b| f64::from(b[row_n]));
        for tok in 0..m {
            let x_row = &x[tok * k..(tok + 1) * k];
            let mut acc = 0.0_f64;
            for col in 0..k {
                acc += f64::from(x_row[col]) * f64::from(w_row[col]);
            }
            let pre_ep = (acc + b_val) as f32;
            if !pre_ep.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "linear.fused.v1",
                    "linear accumulator overflowed f32",
                ));
            }
            y[tok * n + row_n] = epilogue.apply(pre_ep);
        }
    }
    Ok(y)
}

/// Row-tiled quantized GEMM taking a [`QuantizedActivation`] input (`O(K)` scratch for both A and W).
pub fn linear_gemm_quant_act(
    act: &QuantizedActivation,
    w: &QuantWeightMatrix,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("linear.gemm.v1")?;
    w.validate()?;
    if act.cols != w.cols() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "linear.gemm.v1",
            format!(
                "activation cols ({}) != weight cols ({})",
                act.cols,
                w.cols()
            ),
        ));
    }
    let m = act.rows;
    let n = w.rows();
    let k = w.cols();
    let mut y = vec![0.0_f32; m * n];
    let mut a_row = vec![0.0_f32; k];
    let mut w_row = vec![0.0_f32; k];
    for tok in 0..m {
        cancel.check("linear.gemm.v1")?;
        dequantize_activation_row(act, tok, &mut a_row)?;
        for row_n in 0..n {
            w.decode_row_into(row_n, &mut w_row)?;
            let mut acc = 0.0_f64;
            for col in 0..k {
                acc += f64::from(a_row[col]) * f64::from(w_row[col]);
            }
            y[tok * n + row_n] = acc as f32;
        }
    }
    Ok(y)
}

/// Dual execution role over a single tied embedding / LM-head binding (`alias.project.v1`, `Q17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AliasProjectMode {
    EmbedGather,
    LmHeadGemm,
}

/// Input payload matching [`AliasProjectMode`].
#[derive(Clone, Copy, Debug)]
pub enum AliasProjectInput<'a> {
    TokenIds(&'a [u32]),
    HiddenStates {
        data: &'a [f32],
        batch_tokens: usize,
    },
}

/// Executes either `EmbedGather` or `LmHeadGemm` over a SINGLE tied binding (`alias.project.v1`, `Q17`).
pub fn alias_project(
    binding: &Binding,
    weight: &QuantWeightMatrix,
    mode: AliasProjectMode,
    input: AliasProjectInput<'_>,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("alias.project.v1")?;
    binding.validate()?;
    if binding.param_key.alias_group.is_none()
        || !matches!(binding.param_key.role, ParamRole::Embed | ParamRole::LmHead)
    {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "alias.project.v1",
            "alias.project.v1 requires a tied Embed/LmHead binding with non-empty alias_group",
        ));
    }
    match (mode, input) {
        (AliasProjectMode::EmbedGather, AliasProjectInput::TokenIds(ids)) => {
            let (rows, _) = table_gather(ids, weight, cancel)?;
            Ok(rows)
        }
        (AliasProjectMode::LmHeadGemm, AliasProjectInput::HiddenStates { data, batch_tokens }) => {
            linear_gemm(data, batch_tokens, weight, cancel)
        }
        _ => Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "alias.project.v1",
            "AliasProjectMode does not match supplied AliasProjectInput variant",
        )),
    }
}

/// Deduplicated quantized table gather (`table.gather.v1`, `Q35`).
///
/// Decodes each unique row ID at most once, restores requested rows in original order,
/// and returns `(restored_rows, unique_fetches)`.
pub fn table_gather(
    row_ids: &[u32],
    table: &QuantWeightMatrix,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, usize)> {
    cancel.check("table.gather.v1")?;
    table.validate()?;
    if row_ids.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let rows = table.rows();
    let cols = table.cols();
    let mut unique_slots: BTreeMap<u32, usize> = BTreeMap::new();
    let mut unique_buf: Vec<f32> = Vec::new();
    let mut scratch = vec![0.0_f32; cols];

    for (idx, &rid) in row_ids.iter().enumerate() {
        if idx.is_multiple_of(64) {
            cancel.check("table.gather.v1")?;
        }
        let r_usize = rid as usize;
        if r_usize >= rows {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "table.gather.v1",
                format!("row_id {rid} out of bounds for table rows {rows}"),
            ));
        }
        if !unique_slots.contains_key(&rid) {
            table.decode_row_into(r_usize, &mut scratch)?;
            let slot = unique_slots.len();
            unique_slots.insert(rid, slot);
            unique_buf.extend_from_slice(&scratch);
        }
    }

    let unique_fetches = unique_slots.len();
    let mut restored = Vec::with_capacity(row_ids.len() * cols);
    for &rid in row_ids {
        let slot = unique_slots[&rid];
        restored.extend_from_slice(&unique_buf[slot * cols..(slot + 1) * cols]);
    }
    Ok((restored, unique_fetches))
}

/// Computes canonical `TVQ1:correction_factor` digest for low-rank correction factors `A`/`B`.
pub fn correction_factor_digest(rows: usize, cols: usize, data: &[f32]) -> CoreResult<Digest> {
    if rows == 0 || cols == 0 || data.len() != rows.saturating_mul(cols) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction_factor_digest",
            "invalid correction factor dimensions",
        ));
    }
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(rows as u64);
    enc.write_u64(cols as u64);
    for &v in data {
        enc.write_finite_f64(f64::from(v))?;
    }
    Ok(enc.finish_domain(CORRECTION_FACTOR_DOMAIN))
}

/// Applies transform-domain low-rank quantization correction `delta_Y = (X_rot @ B^T) @ A^T`
/// BEFORE bias (`correction.apply.v1`, `Q55`).
///
/// Rejects parent-prefix mismatch, coordinate-domain mismatch, factor digest mismatch,
/// `is_business_lora == true`, or any business LoRA `alpha/r` scaling with
/// [`QuantErrorCode::DomainMismatch`] (exit 54).
#[allow(clippy::too_many_arguments)]
pub fn correction_apply(
    x_rot: &[f32],
    m: usize,
    k_rot: usize,
    n_out: usize,
    desc: &CorrectionDescriptor,
    actual_prefix_digest: Digest,
    actual_coord_domain: Digest,
    a_mat: &[f32],
    b_mat: &[f32],
    business_lora_alpha: Option<f32>,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check("correction.apply.v1")?;
    if business_lora_alpha.is_some() {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "correction.apply.v1",
            "business LoRA alpha/r scaling is forbidden in quantization correction.apply.v1",
        ));
    }
    desc.validate_against_parent(actual_prefix_digest, actual_coord_domain)?;

    let r = desc.rank as usize;
    if m == 0 || k_rot == 0 || n_out == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction.apply.v1",
            "m, k_rot, and n_out must be positive",
        ));
    }
    if x_rot.len() != m * k_rot || a_mat.len() != n_out * r || b_mat.len() != r * k_rot {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "correction.apply.v1",
            "correction input or factor shape mismatch",
        ));
    }
    check_finite(x_rot, "correction.apply.v1")?;

    let a_dig = correction_factor_digest(n_out, r, a_mat)?;
    let b_dig = correction_factor_digest(r, k_rot, b_mat)?;
    if a_dig != desc.a_digest || b_dig != desc.b_digest {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "correction.apply.v1",
            "correction factor digest mismatch against CorrectionDescriptor",
        ));
    }

    let mut z = vec![0.0_f64; m * r];
    for tok in 0..m {
        let x_row = &x_rot[tok * k_rot..(tok + 1) * k_rot];
        for j in 0..r {
            let b_row = &b_mat[j * k_rot..(j + 1) * k_rot];
            let mut acc = 0.0_f64;
            for col in 0..k_rot {
                acc += f64::from(x_row[col]) * f64::from(b_row[col]);
            }
            z[tok * r + j] = acc;
        }
    }

    let mut delta_y = vec![0.0_f32; m * n_out];
    for tok in 0..m {
        let z_row = &z[tok * r..(tok + 1) * r];
        for out_n in 0..n_out {
            let a_row = &a_mat[out_n * r..(out_n + 1) * r];
            let mut acc = 0.0_f64;
            for j in 0..r {
                acc += z_row[j] * f64::from(a_row[j]);
            }
            let val = acc as f32;
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "correction.apply.v1",
                    "correction delta_Y overflowed f32",
                ));
            }
            delta_y[tok * n_out + out_n] = val;
        }
    }
    Ok(delta_y)
}

/// Combines `base_y + delta_y` strictly BEFORE adding optional `bias` and applying `epilogue`.
pub fn apply_correction_before_bias(
    base_y: &[f32],
    delta_y: &[f32],
    m: usize,
    n: usize,
    bias: Option<&[f32]>,
    epilogue: Epilogue,
) -> CoreResult<Vec<f32>> {
    if m == 0 || n == 0 || base_y.len() != m * n || delta_y.len() != m * n {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_correction_before_bias",
            "base_y and delta_y must have shape [m, n]",
        ));
    }
    if let Some(b) = bias
        && b.len() != n
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_correction_before_bias",
            "bias length mismatch",
        ));
    }
    let mut out = Vec::with_capacity(m * n);
    for tok in 0..m {
        for col in 0..n {
            let idx = tok * n + col;
            let b_val = bias.map_or(0.0_f64, |b| f64::from(b[col]));
            let pre = (f64::from(base_y[idx]) + f64::from(delta_y[idx]) + b_val) as f32;
            out.push(epilogue.apply(pre));
        }
    }
    Ok(out)
}

/// Sampling parameters governing whether sharded greedy reduction is legally permitted (`Q62`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingRequest {
    pub temperature: f32,
    pub top_p: f32,
    pub request_logprobs: bool,
}

impl SamplingRequest {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_p: 1.0,
        request_logprobs: false,
    };
}

/// One vocab shard's candidate scores and global token IDs.
#[derive(Clone, Copy, Debug)]
pub struct VocabShardScores<'a> {
    pub global_token_ids: &'a [u32],
    pub scores: &'a [f32],
}

/// Winning token candidate from sharded greedy reduction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadCandidate {
    pub token_id: u32,
    pub score: f32,
}

/// Explicit outcome enum for sharded vocab reduction with automatic full-distribution fallback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeadReduceOutcome {
    GreedyArgmax(HeadCandidate),
    FullDistributionRequired,
}

/// Checks whether sharded partial reduction is permitted or full vocab distribution is required.
pub fn head_reduce_candidates_checked(
    shards: &[VocabShardScores<'_>],
    sampling: &SamplingRequest,
    cancel: &CancelToken,
) -> CoreResult<HeadReduceOutcome> {
    cancel.check("head.reduce_candidates.v1")?;
    if !sampling.temperature.is_finite()
        || sampling.temperature < 0.0
        || !sampling.top_p.is_finite()
        || sampling.top_p <= 0.0
        || sampling.top_p > 1.0
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "head.reduce_candidates.v1",
            "invalid sampling parameters",
        ));
    }
    if sampling.request_logprobs || sampling.top_p < 1.0 || sampling.temperature > 0.0 {
        return Ok(HeadReduceOutcome::FullDistributionRequired);
    }
    let winner = reduce_greedy_shards(shards, cancel)?;
    Ok(HeadReduceOutcome::GreedyArgmax(winner))
}

/// Sharded constrained greedy argmax breaking equal finite score ties strictly by minimum
/// global token ID (`head.reduce_candidates.v1`, `Q62`).
///
/// Refuses partial reduction with [`QuantErrorCode::DomainMismatch`] (exit 54) whenever
/// `request_logprobs || top_p < 1.0 || temperature > 0.0`.
pub fn head_reduce_candidates(
    shards: &[VocabShardScores<'_>],
    sampling: &SamplingRequest,
    cancel: &CancelToken,
) -> CoreResult<HeadCandidate> {
    match head_reduce_candidates_checked(shards, sampling, cancel)? {
        HeadReduceOutcome::GreedyArgmax(cand) => Ok(cand),
        HeadReduceOutcome::FullDistributionRequired => Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "head.reduce_candidates.v1",
            "partial shard argmax refused: full distribution required for logprobs / top_p < 1.0 / temperature > 0.0",
        )),
    }
}

fn reduce_greedy_shards(
    shards: &[VocabShardScores<'_>],
    cancel: &CancelToken,
) -> CoreResult<HeadCandidate> {
    if shards.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "head.reduce_candidates.v1",
            "shards must be non-empty",
        ));
    }
    let mut seen_ids = BTreeSet::new();
    let mut best: Option<HeadCandidate> = None;

    for shard in shards {
        cancel.check("head.reduce_candidates.v1")?;
        if shard.global_token_ids.len() != shard.scores.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "head.reduce_candidates.v1",
                "shard global_token_ids and scores length mismatch",
            ));
        }
        for (&tok_id, &score) in shard.global_token_ids.iter().zip(shard.scores.iter()) {
            if !seen_ids.insert(tok_id) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "head.reduce_candidates.v1",
                    format!("duplicate global token_id {tok_id} across shards"),
                ));
            }
            if score.is_nan() || score == f32::INFINITY {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "head.reduce_candidates.v1",
                    format!("non-finite score ({score}) for token_id {tok_id}"),
                ));
            }
            if score == f32::NEG_INFINITY {
                continue;
            }
            best = match best {
                None => Some(HeadCandidate {
                    token_id: tok_id,
                    score,
                }),
                Some(cur) => {
                    if score > cur.score || (score == cur.score && tok_id < cur.token_id) {
                        Some(HeadCandidate {
                            token_id: tok_id,
                            score,
                        })
                    } else {
                        Some(cur)
                    }
                }
            };
        }
    }

    best.ok_or(CoreError::GrammarDeadlock(
        "head.reduce_candidates.v1: zero finite candidate scores",
    ))
}
