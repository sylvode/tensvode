//! FP64 reverse `LDLQ` block error feedback (`ldlq.fit_pairs.v1`, `Q76`, DS.6 item 2).
//!
//! Captures real post-clamp & pre-down-weighted `w2/down` activations
//! (`SiLU(min(g, 10)) * clamp(u, -10, 10) * w_i`), builds the damped Hessian
//! `H = (1/n) X'^T X' + lambda * I`, computes exact FP64 reverse LDL factorization
//! `H = L D L^T` (`L` unit lower triangular), and scans columns / 4D micro-blocks in reverse
//! order `j = K - 1` down to `0` using `T_j = W_j + sum_{i > j} (W_i - Q_i) * L_{i,j}` for
//! `IH-4 SWAR`, `OutPair`, and `ScalarSymInt` targets.

use crate::gptq::{apply_hessian_damping, compute_damped_hessian, explicit_quadratic_loss_tr};
use crate::ldlq_targets::{
    explicit_product_loss_f64, fit_ih4_swar_reverse, fit_out_pair_reverse, fit_sym_int_reverse,
    validate_ldlq_config,
};
use serde::{Deserialize, Serialize};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, OpId, QuantErrorCode,
};
use tensvode_quant_ops::{ActClampSpec, DS41_SWIGLU_LIMIT, Epilogue, RouteWeightSite};

pub use crate::sensitivity::{
    EndToEndSensitivityReport, LayerRateAllocation, LayerSensitivityInput, RateCandidateEval,
    SENSITIVITY_REPORT_DOMAIN, collect_end_to_end_layer_sensitivity,
};

/// Canonical `TVQ1:` domain tag for `ldlq.fit_pairs.v1` recipe digests.
pub const LDLQ_RECIPE_DOMAIN: &str = "ldlq_fit_pairs";

/// Specification for capturing true `w2/down` input activations (`DS.6` item 2, `Q76`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DownActivationCaptureSpec {
    pub clamp: ActClampSpec,
    pub weight_site: RouteWeightSite,
}

impl DownActivationCaptureSpec {
    /// DeepSeek-V4.1 canonical `w2/down` capture: asymmetric upper-only gate clamp `10.0`
    /// and pre-down routing weight multiplication `RouteWeightSite::BeforeDownCast`.
    #[must_use]
    pub const fn ds41_default() -> Self {
        Self {
            clamp: ActClampSpec::AsymmetricUpperGate {
                limit: DS41_SWIGLU_LIMIT,
            },
            weight_site: RouteWeightSite::BeforeDownCast,
        }
    }
}

/// Explicit provenance tag certifying how activations entering `ldlq_fit_pairs` were captured.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DownActivationProvenance {
    /// Standard projection (`gate`, `up`, attention, dense linear) without MoE down pre-weighting.
    StandardLinear,
    /// `w2/down` activations captured strictly after `SiLU(min(g, limit)) * clamp(u, -limit, limit) * w_i`.
    PostClampPreWeightedDown { clamp_limit: f32 },
    /// Unclamped or unweighted `w2/down` activations (rejected by `ldlq_fit_pairs`).
    UnclampedOrUnweightedDown,
}

/// Captures exact `w2/down` input activations after asymmetric gate clamping
/// `SiLU(min(g, limit)) * clamp(u, -limit, limit)` and pre-down route-weight multiplication `w_i`.
///
/// Matches `tensvode_quant_ops::moe_gate_up` + `moe_down(RouteWeightSite::BeforeDownCast)` bit-for-bit.
pub fn capture_down_proj_activations(
    gate_pre: &[f32],
    up_pre: &[f32],
    route_weights: &[f32],
    num_tokens: usize,
    inter_dim: usize,
    spec: DownActivationCaptureSpec,
) -> CoreResult<Vec<f32>> {
    if num_tokens == 0 || inter_dim == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "capture_down_proj_activations",
            "num_tokens and inter_dim must be >= 1",
        ));
    }
    let expected = num_tokens.checked_mul(inter_dim).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "capture_down_proj_activations",
            "num_tokens * inter_dim overflow",
        )
    })?;
    if gate_pre.len() != expected || up_pre.len() != expected || route_weights.len() != num_tokens {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "capture_down_proj_activations",
            "gate_pre, up_pre, or route_weights length mismatch",
        ));
    }
    let limit = match spec.clamp {
        ActClampSpec::AsymmetricUpperGate { limit } => {
            if !limit.is_finite() || limit <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "capture_down_proj_activations",
                    format!("clamp limit must be positive finite, got {limit}"),
                ));
            }
            limit
        }
        ActClampSpec::None => {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "capture_down_proj_activations",
                "w2/down activation capture requires AsymmetricUpperGate clamping",
            ));
        }
    };
    if spec.weight_site != RouteWeightSite::BeforeDownCast {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "capture_down_proj_activations",
            "w2/down activation capture requires RouteWeightSite::BeforeDownCast pre-weighting",
        ));
    }

    let mut out = Vec::with_capacity(expected);
    for (tok, &w_i) in route_weights.iter().enumerate() {
        if !w_i.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "capture_down_proj_activations",
                format!("non-finite route weight at token {tok}"),
            ));
        }
        let base = tok * inter_dim;
        for c in 0..inter_dim {
            let g_raw = gate_pre[base + c];
            let u_raw = up_pre[base + c];
            if !g_raw.is_finite() || !u_raw.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "capture_down_proj_activations",
                    format!("non-finite gate/up pre-activation at token {tok} channel {c}"),
                ));
            }
            let g = g_raw.min(limit);
            let u = u_raw.clamp(-limit, limit);
            let weighted = w_i * (Epilogue::SiLu.apply(g) * u);
            if !weighted.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "capture_down_proj_activations",
                    "non-finite weighted down activation",
                ));
            }
            out.push(weighted);
        }
    }
    Ok(out)
}

/// Target quantizer family for reverse `LDLQ` error feedback (`ldlq.fit_pairs.v1`, `Q76`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LdlqQuantTarget {
    /// Zero-LUT pure-ALU 4D implicit lattice SWAR (`tv.ds_ih4_swar_v1`, `B_4 in {2,4,...,18}`).
    Ih4Swar { rate_bits_per_4: u8 },
    /// 2D output-row paired codebook (`tv.ds_pair_v1`, `b in 1..=9`, min-index tie-breaking).
    OutPair {
        bits_per_pair: u8,
        codebook: Vec<[f32; 2]>,
    },
    /// Symmetric integer scalar quantization (`tv.sym_int{2,3,4,6,8}_v1`).
    ScalarSymInt { bits: u8, group_size: usize },
}

/// Feedback Hessian coupling structure — explicitly separated in `recipe_digest` (`Q76`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LdlqFeedbackMode {
    /// Full `K x K` reverse LDL factorization `H = L D L^T`.
    FullMatrix,
    /// Block-diagonal approximation zeroing off-block entries outside `block_diag_size`.
    BlockDiagonal,
}

/// Configuration for `ldlq.fit_pairs.v1` (`Q76`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LdlqConfig {
    pub target: LdlqQuantTarget,
    pub feedback_mode: LdlqFeedbackMode,
    /// Block size used when `feedback_mode == LdlqFeedbackMode::BlockDiagonal` (ignored for `FullMatrix`).
    pub block_diag_size: usize,
    /// Group size for `LdlqQuantTarget::Ih4Swar` (must be positive multiple of 4, e.g. `128`).
    pub ih4_group_size: usize,
    /// Relative diagonal Hessian damping ratio `alpha >= 0.0` (`lambda = alpha * mean(diag(H))`).
    pub damp_ratio: f64,
    /// Certified activation provenance (rejects unclamped/unweighted `w2/down`).
    pub provenance: DownActivationProvenance,
}

/// Target-specific encoded bitstream produced by reverse `LDLQ`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LdlqEncodedPayload {
    Ih4Swar {
        rate_bits_per_4: u8,
        group_size: usize,
        scales_f16_le: Vec<u8>,
        swar_words: Vec<u32>,
    },
    OutPair {
        bits_per_pair: u8,
        row_scales_f16: Vec<u16>,
        codebook_f16: Vec<[u16; 2]>,
        /// Full `u16` pair indices (preserving all 9 bits when `bits_per_pair == 9`).
        indices_u16: Vec<u16>,
        packed_indices: Vec<u8>,
    },
    ScalarSymInt {
        bits: u8,
        group_size: usize,
        scales_f16_le: Vec<u8>,
        packed_codes: Vec<u8>,
    },
}

impl LdlqEncodedPayload {
    fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Ih4Swar {
                rate_bits_per_4,
                group_size,
                scales_f16_le,
                swar_words,
            } => {
                enc.write_u8(0);
                enc.write_u8(*rate_bits_per_4);
                enc.write_u64(*group_size as u64);
                enc.write_bytes(scales_f16_le);
                enc.write_u64(swar_words.len() as u64);
                for &w in swar_words {
                    enc.write_u32(w);
                }
            }
            Self::OutPair {
                bits_per_pair,
                row_scales_f16,
                codebook_f16,
                indices_u16,
                packed_indices,
            } => {
                enc.write_u8(1);
                enc.write_u8(*bits_per_pair);
                enc.write_u64(row_scales_f16.len() as u64);
                for &s in row_scales_f16 {
                    enc.write_u32(u32::from(s));
                }
                enc.write_u64(codebook_f16.len() as u64);
                for &[c0, c1] in codebook_f16 {
                    enc.write_u32(u32::from(c0));
                    enc.write_u32(u32::from(c1));
                }
                enc.write_u64(indices_u16.len() as u64);
                for &idx in indices_u16 {
                    enc.write_u32(u32::from(idx));
                }
                enc.write_bytes(packed_indices);
            }
            Self::ScalarSymInt {
                bits,
                group_size,
                scales_f16_le,
                packed_codes,
            } => {
                enc.write_u8(2);
                enc.write_u8(*bits);
                enc.write_u64(*group_size as u64);
                enc.write_bytes(scales_f16_le);
                enc.write_bytes(packed_codes);
            }
        }
    }
}

/// Dual-verified result of FP64 reverse `LDLQ` quantization (`ldlq.fit_pairs.v1`, `Q76`).
#[derive(Clone, Debug, PartialEq)]
pub struct LdlqFitResult {
    pub rows: usize,
    pub cols: usize,
    pub feedback_mode: LdlqFeedbackMode,
    /// Reconstructed row-major `[rows, cols]` quantized weights.
    pub quantized_w: Vec<f32>,
    /// Encoded target bitstream (`Ih4Swar`, `OutPair`, or `ScalarSymInt`).
    pub payload: LdlqEncodedPayload,
    /// Exact quadratic loss via Hessian trace `tr((W - Q) H (W - Q)^T)`.
    pub quadratic_loss_tr: f64,
    /// Exact data-term loss via explicit matrix product `(1/n) * ||(W - Q) X'^T||_F^2`.
    pub explicit_act_loss: Option<f64>,
    /// Dual-verified damped loss `(1/n) * ||(W - Q) X'^T||_F^2 + lambda * ||W - Q||_F^2`.
    pub explicit_damped_loss: Option<f64>,
    /// Exact quadratic loss accumulated along the reverse LDL diagonal `sum d_j ((L^T e)_j)^2`.
    pub ldl_diagonal_loss: f64,
    /// Damping scalar `lambda = damp_ratio * mean(diag(H_raw))`.
    pub damping_lambda: f64,
    /// Canonical `TVQ1:ldlq_fit_pairs` digest separating `FullMatrix` vs `BlockDiagonal`.
    pub recipe_digest: Digest,
}

/// Computes exact FP64 reverse LDL factorization `H = L D L^T` where `L` is unit lower
/// triangular (`L[j,j] == 1.0`) and `D` has strictly positive diagonal entries `d[0..dim]`.
///
/// Scanning `j = dim - 1` down to `0` yields `(L^T e)_j = e_j + sum_{i > j} L[i,j] * e_i`.
pub fn reverse_ldl_factor_f64(h: &[f64], dim: usize) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    if dim == 0 || h.len() != dim * dim {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ldlq.fit_pairs.v1",
            format!("invalid Hessian dimensions {dim}x{dim} (len {})", h.len()),
        ));
    }
    let mut diag_sum = 0.0_f64;
    for i in 0..dim {
        let v = h[i * dim + i];
        if !v.is_finite() || v <= 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ldlq.fit_pairs.v1",
                format!("non-positive or non-finite Hessian diagonal [{i},{i}]={v}"),
            ));
        }
        diag_sum += v;
    }
    let mean_diag = diag_sum / (dim as f64);
    let pivot_tol = 1e-12 * mean_diag.max(1e-30);

    let mut l = vec![0.0_f64; dim * dim];
    let mut d = vec![0.0_f64; dim];

    for j in 0..dim {
        let mut dj = h[j * dim + j];
        for k in 0..j {
            let ljk = l[j * dim + k];
            dj -= ljk * ljk * d[k];
        }
        if !dj.is_finite() || dj <= pivot_tol {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ldlq.fit_pairs.v1",
                format!(
                    "singular or non-SPD Hessian in reverse LDL at pivot {j} (d={dj:e} <= {pivot_tol:e})"
                ),
            ));
        }
        d[j] = dj;
        l[j * dim + j] = 1.0_f64;
        for i in (j + 1)..dim {
            let mut sum = h[i * dim + j];
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k] * d[k];
            }
            let lij = sum / dj;
            if !lij.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "ldlq.fit_pairs.v1",
                    format!("non-finite L[{i},{j}] in reverse LDL"),
                ));
            }
            l[i * dim + j] = lij;
        }
    }
    Ok((l, d))
}

/// Runs FP64 reverse `LDLQ` quantization directly from `[num_samples, cols_k]` activations
/// with dual verification against BOTH `tr((W - Q) H (W - Q)^T)` and explicit `(W - Q) X'^T`
/// (`ldlq.fit_pairs.v1`, `Q76`).
pub fn ldlq_fit_pairs(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    activations: &[f32],
    num_samples: usize,
    cfg: &LdlqConfig,
    cancel: &CancelToken,
) -> CoreResult<LdlqFitResult> {
    cancel.check("ldlq.fit_pairs.v1")?;
    validate_ldlq_config(cfg, cols_k)?;
    let (h_full, damping_lambda) =
        compute_damped_hessian(activations, num_samples, cols_k, cfg.damp_ratio, cancel)?;
    ldlq_fit_core(
        weights,
        rows_n,
        cols_k,
        &h_full,
        damping_lambda,
        num_samples,
        Some(activations),
        cfg,
        cancel,
    )
}

/// Runs FP64 reverse `LDLQ` quantization from a pre-accumulated raw Hessian `H_raw`
/// (`num_samples >= 1` strictly enforced).
pub fn ldlq_fit_from_hessian(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    raw_hessian: &[f64],
    num_samples: usize,
    cfg: &LdlqConfig,
    cancel: &CancelToken,
) -> CoreResult<LdlqFitResult> {
    cancel.check("ldlq.fit_pairs.v1")?;
    if num_samples == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ldlq.fit_pairs.v1",
            "num_samples == 0; mark cold expert Insufficient with p90 prior instead of fitting n=0",
        ));
    }
    validate_ldlq_config(cfg, cols_k)?;
    let (h_full, damping_lambda) = apply_hessian_damping(raw_hessian, cols_k, cfg.damp_ratio)?;
    ldlq_fit_core(
        weights,
        rows_n,
        cols_k,
        &h_full,
        damping_lambda,
        num_samples,
        None,
        cfg,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn ldlq_fit_core(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    h_full: &[f64],
    damping_lambda: f64,
    num_samples: usize,
    activations_opt: Option<&[f32]>,
    cfg: &LdlqConfig,
    cancel: &CancelToken,
) -> CoreResult<LdlqFitResult> {
    if rows_n == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ldlq.fit_pairs.v1",
            "rows_n must be >= 1",
        ));
    }
    let total = rows_n.checked_mul(cols_k).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ldlq.fit_pairs.v1",
            "rows_n * cols_k overflow",
        )
    })?;
    if weights.len() != total {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ldlq.fit_pairs.v1",
            format!("weights len {} != expected {total}", weights.len()),
        ));
    }
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ldlq.fit_pairs.v1",
                format!("non-finite weight at index {idx}"),
            ));
        }
    }

    let h_eff = match cfg.feedback_mode {
        LdlqFeedbackMode::FullMatrix => h_full.to_vec(),
        LdlqFeedbackMode::BlockDiagonal => {
            let mut masked = vec![0.0_f64; cols_k * cols_k];
            let bs = cfg.block_diag_size;
            for i in 0..cols_k {
                let bi = i / bs;
                for j in 0..cols_k {
                    if j / bs == bi {
                        masked[i * cols_k + j] = h_full[i * cols_k + j];
                    }
                }
            }
            masked
        }
    };

    let (l_mat, d_vec) = reverse_ldl_factor_f64(&h_eff, cols_k)?;

    let (quantized_w, payload, ldl_diagonal_loss) = match &cfg.target {
        LdlqQuantTarget::Ih4Swar { rate_bits_per_4 } => fit_ih4_swar_reverse(
            weights,
            rows_n,
            cols_k,
            *rate_bits_per_4,
            cfg.ih4_group_size,
            &l_mat,
            &d_vec,
            cancel,
        )?,
        LdlqQuantTarget::OutPair {
            bits_per_pair,
            codebook,
        } => fit_out_pair_reverse(
            weights,
            rows_n,
            cols_k,
            *bits_per_pair,
            codebook,
            &l_mat,
            &d_vec,
            cancel,
        )?,
        LdlqQuantTarget::ScalarSymInt { bits, group_size } => fit_sym_int_reverse(
            weights,
            rows_n,
            cols_k,
            *bits,
            *group_size,
            &l_mat,
            &d_vec,
            cancel,
        )?,
    };

    let quadratic_loss_tr =
        explicit_quadratic_loss_tr(weights, &quantized_w, h_full, rows_n, cols_k)?;
    let eff_trace_loss = explicit_quadratic_loss_tr(weights, &quantized_w, &h_eff, rows_n, cols_k)?;
    let ldl_tol = 1e-6 * (1.0 + eff_trace_loss);
    if (ldl_diagonal_loss - eff_trace_loss).abs() > ldl_tol {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ldlq.fit_pairs.v1",
            format!(
                "reverse LDL loss mismatch: ldl={ldl_diagonal_loss:e} vs tr(E H_eff E^T)={eff_trace_loss:e}"
            ),
        ));
    }

    let (explicit_act_loss, explicit_damped_loss) = if let Some(acts) = activations_opt {
        let (act_loss, damped_loss) = explicit_product_loss_f64(
            weights,
            &quantized_w,
            acts,
            rows_n,
            cols_k,
            num_samples,
            damping_lambda,
        )?;
        let dual_tol = 1e-6 * (1.0 + quadratic_loss_tr);
        if (quadratic_loss_tr - damped_loss).abs() > dual_tol {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ldlq.fit_pairs.v1",
                format!(
                    "dual quadratic loss check failed: tr(E H E^T)={quadratic_loss_tr:e} vs explicit (E X'^T)={damped_loss:e}"
                ),
            ));
        }
        (Some(act_loss), Some(damped_loss))
    } else {
        (None, None)
    };

    let recipe_digest =
        compute_ldlq_recipe_digest(rows_n, cols_k, num_samples, damping_lambda, cfg, &payload)?;

    Ok(LdlqFitResult {
        rows: rows_n,
        cols: cols_k,
        feedback_mode: cfg.feedback_mode,
        quantized_w,
        payload,
        quadratic_loss_tr,
        explicit_act_loss,
        explicit_damped_loss,
        ldl_diagonal_loss,
        damping_lambda,
        recipe_digest,
    })
}

fn compute_ldlq_recipe_digest(
    rows_n: usize,
    cols_k: usize,
    num_samples: usize,
    damping_lambda: f64,
    cfg: &LdlqConfig,
    payload: &LdlqEncodedPayload,
) -> CoreResult<Digest> {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(OpId::LdlqFitPairsV1.as_str());
    enc.write_u64(rows_n as u64);
    enc.write_u64(cols_k as u64);
    enc.write_u64(num_samples as u64);
    match cfg.feedback_mode {
        LdlqFeedbackMode::FullMatrix => enc.write_u8(0),
        LdlqFeedbackMode::BlockDiagonal => {
            enc.write_u8(1);
            enc.write_u64(cfg.block_diag_size as u64);
        }
    }
    match cfg.provenance {
        DownActivationProvenance::StandardLinear => enc.write_u8(0),
        DownActivationProvenance::PostClampPreWeightedDown { clamp_limit } => {
            enc.write_u8(1);
            enc.write_finite_f64(f64::from(clamp_limit))?;
        }
        DownActivationProvenance::UnclampedOrUnweightedDown => enc.write_u8(2),
    }
    enc.write_finite_f64(cfg.damp_ratio)?;
    enc.write_finite_f64(damping_lambda)?;
    payload.canonical_encode(&mut enc);
    Ok(enc.finish_domain(LDLQ_RECIPE_DOMAIN))
}

/// Model family profile for generalized `ldlq.fit_pairs.v1` fitting beyond DeepSeek-V4.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelFamilyQuantProfile {
    DeepSeekV41,
    Inkling2,
    Qwen4,
    Gemma4,
    DenseHf,
}

impl ModelFamilyQuantProfile {
    /// Returns `true` when `tensor_name` is a protected non-FFN layer (`Router`, `Attention`,
    /// `Embed`, `LM-Head`, `JEV Head`, `dspark Head`) that must stay `>= 4-bit / FP8`.
    #[must_use]
    pub fn is_protected_tensor(tensor_name: &str) -> bool {
        let lower = tensor_name.to_ascii_lowercase();
        lower.contains("router")
            || lower.contains("ffn_gate_inp")
            || lower.ends_with(".gate.weight")
            || lower.contains("q_proj")
            || lower.contains("k_proj")
            || lower.contains("v_proj")
            || lower.contains("o_proj")
            || lower.contains("attn_q")
            || lower.contains("attn_k")
            || lower.contains("attn_v")
            || lower.contains("attn_output")
            || lower.contains("embed_tokens")
            || lower.contains("token_embd")
            || lower.contains("lm_head")
            || lower.contains("output.weight")
            || lower.contains("jev_head")
            || lower.contains("jev_mor")
            || lower.contains("readout.")
            || lower.contains("dspark")
            || lower.contains("mtp.")
    }

    /// Validates that a target quantization format respects the family protected-layer policy
    /// (blocking sub-4-bit `IH-4 SWAR` / `OutPair` / `< 4-bit` ScalarSymInt on protected layers).
    pub fn validate_target_for_tensor(
        self,
        tensor_name: &str,
        target: &LdlqQuantTarget,
    ) -> CoreResult<()> {
        if Self::is_protected_tensor(tensor_name) {
            let allowed = match target {
                LdlqQuantTarget::ScalarSymInt { bits, .. } => *bits >= 4,
                LdlqQuantTarget::Ih4Swar { .. } | LdlqQuantTarget::OutPair { .. } => false,
            };
            if !allowed {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    "ldlq.fit_pairs.v1",
                    format!(
                        "protected layer `{tensor_name}` on {:?} requires >= 4-bit / FP8; sub-4-bit target {target:?} refused",
                        self
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Family-generalized `ldlq.fit_pairs.v1` entrypoint supporting `Inkling-2`, `Qwen4`, `Gemma 4`,
/// `DenseHf`, and `DeepSeek-V4.1` while strictly enforcing the protected-layer precision floor.
#[allow(clippy::too_many_arguments)]
pub fn ldlq_fit_family_projection(
    family: ModelFamilyQuantProfile,
    tensor_name: &str,
    weights: &[f32],
    activations: &[f32],
    rows_n: usize,
    cols_k: usize,
    num_samples: usize,
    cfg: &LdlqConfig,
    cancel: &CancelToken,
) -> CoreResult<LdlqFitResult> {
    family.validate_target_for_tensor(tensor_name, &cfg.target)?;
    ldlq_fit_pairs(
        weights,
        rows_n,
        cols_k,
        activations,
        num_samples,
        cfg,
        cancel,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod family_tests {
    use super::*;

    #[test]
    fn t3_ldlq_generalized_inkling2_moe_ih4_and_protected_layer_guard() {
        let (rows_n, cols_k, num_samples) = (4_usize, 8_usize, 12_usize);
        let weights: Vec<f32> = (0..rows_n * cols_k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.08)
            .collect();
        let acts: Vec<f32> = (0..num_samples * cols_k)
            .map(|i| (((i * 11 + 7) % 19) as f32 - 9.0) * 0.12)
            .collect();

        let ih4_cfg = LdlqConfig {
            target: LdlqQuantTarget::Ih4Swar {
                rate_bits_per_4: 6,
            },
            ih4_group_size: 8,
            feedback_mode: LdlqFeedbackMode::FullMatrix,
            block_diag_size: 8,
            damp_ratio: 0.01,
            provenance: DownActivationProvenance::StandardLinear,
        };
        let cancel = CancelToken::new();

        // 1. Inkling-2 MoE expert FFN accepts sub-2bpw IH-4 SWAR LDLQ fitting cleanly!
        let moe_res = ldlq_fit_family_projection(
            ModelFamilyQuantProfile::Inkling2,
            "blk.4.ffn_down_exps.weight",
            &weights,
            &acts,
            rows_n,
            cols_k,
            num_samples,
            &ih4_cfg,
            &cancel,
        )
        .unwrap();
        assert_eq!(moe_res.quantized_w.len(), rows_n * cols_k);
        assert!(moe_res.quadratic_loss_tr.is_finite());

        // 2. Protected Inkling-2 layers (Router, Attention, JEV Head, dspark Head) REFUSE sub-4-bit IH-4!
        for protected_name in [
            "blk.0.ffn_gate_inp.weight",
            "blk.0.attn_q.weight",
            "jev_mor.expert_proj",
            "dspark.eh_proj.weight",
            "lm_head.weight",
        ] {
            let err = ldlq_fit_family_projection(
                ModelFamilyQuantProfile::Inkling2,
                protected_name,
                &weights,
                &acts,
                rows_n,
                cols_k,
                num_samples,
                &ih4_cfg,
                &cancel,
            )
            .unwrap_err();
            assert_eq!(
                err.quant_code(),
                Some(QuantErrorCode::LossyNotAuthorized),
                "{protected_name} should refuse sub-4-bit IH-4"
            );
        }

        // 3. Protected Inkling-2 attention layer succeeds at >= 4-bit!
        let int4_cfg = LdlqConfig {
            target: LdlqQuantTarget::ScalarSymInt {
                bits: 4,
                group_size: 8,
            },
            ..ih4_cfg
        };
        let ok_attn = ldlq_fit_family_projection(
            ModelFamilyQuantProfile::Inkling2,
            "blk.0.attn_q.weight",
            &weights,
            &acts,
            rows_n,
            cols_k,
            num_samples,
            &int4_cfg,
            &cancel,
        )
        .unwrap();
        assert_eq!(ok_attn.quantized_w.len(), rows_n * cols_k);
    }
}
