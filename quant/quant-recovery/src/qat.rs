//! Zero-folding-drift FP16-scale QAT (`qat.fake_quant.v1`, `qat.ste.v1`, `Q37`)
//! and re-exports of the frozen-base QLoRA / bare-GGUF training guards (§10).
//!
//! # Zero-Folding-Drift Guarantee
//!
//! `qat_fake_quant` narrows each group's scale `s_raw = max(|w|) / m` to IEEE-754 binary16 RNE
//! (`f32_to_f16`) and reads back `s = f16_to_f32(s_f16)` **before** rounding and clamping integer
//! codes `q = clamp(RNE(w / s), -m, +m)` and reconstructing `w_hat = s * q`. This matches
//! `tensvode_quant_codec::quantize_sym_int` + `dequantize_sym_int` bit-for-bit, guaranteeing
//! `max_abs(dequantize_sym_int(quantize_sym_int(w)) - qat_fake_quant(w)) == 0.0`.

pub use crate::frozen_base::{
    BaseSourceKind, FrozenBaseGuard, TRAIN_LORA_OR_SFT_DIRECT_ON_GGUF,
    guard_base_source_for_training,
};

use serde::{Deserialize, Serialize};
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_quant_codec::{SymIntBlockTensor, bits_pack_lsb0};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
    checked_group_code_bytes, checked_groups_per_row,
};

/// Canonical `TVQ1:` domain tag for frozen discrete code digests (`Q37`, `Q54`).
pub const QAT_DISCRETE_CODES_DOMAIN: &str = "qat_discrete_codes";

const MIN_POSITIVE_F16_BITS: u16 = 0x0001;

/// Configuration for grouped symmetric FP16-scale QAT (`qat.fake_quant.v1`, `qat.ste.v1`, `Q37`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QatGroupConfig {
    /// Symmetric integer bit width: must be in `{2, 3, 4, 6, 8}`.
    pub bits: u8,
    /// Number of consecutive weights sharing one FP16 scale.
    pub group_size: usize,
    /// Strict positive lower bound projected onto LSQ-updated scales (`s_new = (s - lr * dS).max(s_min)`).
    pub s_min: f32,
    /// When `true`, discrete integer indices are frozen (`dW = 0.0`, only positive scales train).
    pub freeze_discrete_indices: bool,
}

impl QatGroupConfig {
    /// Validates bit width, group size, and positive finite `s_min`, returning `m = 2^(b-1) - 1`.
    pub fn validate(&self) -> CoreResult<i32> {
        if !matches!(self.bits, 2 | 3 | 4 | 6 | 8) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QatGroupConfig::validate",
                format!(
                    "QAT symmetric bits must be in {{2, 3, 4, 6, 8}}, got {}",
                    self.bits
                ),
            ));
        }
        if self.group_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QatGroupConfig::validate",
                "QAT group_size must be >= 1",
            ));
        }
        if !self.s_min.is_finite() || self.s_min <= 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QatGroupConfig::validate",
                format!("QAT s_min must be finite and > 0.0, got {}", self.s_min),
            ));
        }
        Ok((1_i32 << (self.bits - 1)) - 1)
    }
}

/// Saved forward-pass state produced by [`qat_fake_quant`] and consumed by [`qat_ste_backward`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QatForwardSaved {
    /// Exact stored FP16 RNE per-group scales (little-endian bit representation).
    pub saved_f16_scales: Vec<u16>,
    /// Per-weight clipping mask: `true` iff `master_w[i]` falls strictly outside `[-m * s, +m * s]`.
    pub clip_mask: Vec<bool>,
    /// Exact symmetric integer codes in `[-m, +m]` (`m = 2^(bits - 1) - 1`).
    pub quantized_codes: Vec<i8>,
    /// Group size used during forward fake quantization.
    pub group_size: usize,
    /// Symmetric integer bit width used during forward fake quantization.
    pub bits: u8,
}

impl QatForwardSaved {
    /// Computes a deterministic `TVQ1:qat_discrete_codes` SHA-256 digest over the discrete codes.
    #[must_use]
    pub fn discrete_codes_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_u8(self.bits);
        enc.write_u64(self.group_size as u64);
        enc.write_u64(self.quantized_codes.len() as u64);
        for &c in &self.quantized_codes {
            enc.write_u8(c as u8);
        }
        enc.finish_domain(QAT_DISCRETE_CODES_DOMAIN)
    }

    /// Dequantizes the saved discrete codes and stored FP16 scales into dense FP32 weights.
    pub fn dequantize_f32(&self) -> CoreResult<Vec<f32>> {
        let sym = self.to_sym_int_tensor()?;
        tensvode_quant_codec::dequantize_sym_int(&sym)
    }

    /// Packs `(saved_f16_scales, quantized_codes)` directly into a canonical [`SymIntBlockTensor`]
    /// whose `dequantize_sym_int` output equals the forward fake-quant output with `0.0` drift.
    pub fn to_sym_int_tensor(&self) -> CoreResult<SymIntBlockTensor> {
        if !matches!(self.bits, 2 | 3 | 4 | 6 | 8)
            || self.group_size == 0
            || self.quantized_codes.is_empty()
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QatForwardSaved::to_sym_int_tensor",
                "invalid bits, group_size, or empty quantized_codes",
            ));
        }
        let m = (1_i32 << (self.bits - 1)) - 1;
        let num_groups =
            checked_groups_per_row(self.quantized_codes.len() as u64, self.group_size as u64)?
                as usize;
        if self.saved_f16_scales.len() != num_groups {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QatForwardSaved::to_sym_int_tensor",
                format!(
                    "saved_f16_scales len {} != expected {num_groups}",
                    self.saved_f16_scales.len()
                ),
            ));
        }
        let group_code_bytes =
            checked_group_code_bytes(self.group_size as u64, u64::from(self.bits))? as usize;
        let mask = (1_u32 << self.bits) - 1;

        let mut scales_f16_le = Vec::with_capacity(num_groups * 2);
        let mut packed_codes = Vec::with_capacity(num_groups * group_code_bytes);
        let mut group_codes = vec![0_u32; self.group_size];

        for (g, chunk) in self.quantized_codes.chunks(self.group_size).enumerate() {
            let s_f16 = self.saved_f16_scales[g];
            let _ = validate_non_negative_f16_scale(s_f16, "QatForwardSaved::to_sym_int_tensor")?;
            scales_f16_le.extend_from_slice(&s_f16.to_le_bytes());

            group_codes.fill(0);
            for (dst, &code) in group_codes.iter_mut().zip(chunk.iter()) {
                let q = i32::from(code);
                if q < -m || q > m {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QatForwardSaved::to_sym_int_tensor",
                        format!("quantized code {q} outside symmetric range [-{m}, {m}]"),
                    ));
                }
                *dst = (q as u32) & mask;
            }
            packed_codes.extend_from_slice(&bits_pack_lsb0(&group_codes, self.bits)?);
        }

        Ok(SymIntBlockTensor {
            bits: self.bits,
            group_size: self.group_size,
            num_elements: self.quantized_codes.len(),
            scales_f16_le,
            packed_codes,
        })
    }
}

/// Analytical STE weight gradients, LSQ scale gradients, and projected updated scales (`qat.ste.v1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QatSteGrads {
    /// Weight gradients `dW` (`0.0` where `clip_mask == true` or `freeze_discrete_indices == true`).
    pub grad_weights: Vec<f32>,
    /// Unscaled analytical scale gradients `∂L/∂s_g` (directly verifiable by central finite differences).
    pub grad_scales_raw: Vec<f32>,
    /// LSQ-scaled group-scale gradients `dS_g = grad_scales_raw[g] / sqrt(group_elems * m)`.
    pub grad_scales: Vec<f32>,
    /// Projected positive group scales `s_new = (s - lr_scale * grad_scales[g]).max(cfg.s_min)`.
    pub updated_scales: Vec<f32>,
    /// FP16-narrowed updated positive group scales (strictly finite and `> 0.0`).
    pub updated_f16_scales: Vec<u16>,
}

fn validate_non_negative_f16_scale(scale_bits: u16, context: &'static str) -> CoreResult<f32> {
    if scale_bits == 0x8000 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            "negative-zero FP16 scale (0x8000) is forbidden",
        ));
    }
    if (scale_bits & 0x8000) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("negative FP16 scale (0x{scale_bits:04x}) is forbidden"),
        ));
    }
    let s = f16_to_f32(scale_bits);
    if !s.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("non-finite FP16 scale (0x{scale_bits:04x}) is forbidden"),
        ));
    }
    Ok(s)
}

fn narrow_positive_scale_to_f16(
    s_in: f32,
    g: usize,
    context: &'static str,
) -> CoreResult<(u16, f32)> {
    if !s_in.is_finite() || s_in <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("group_scales[{g}] must be positive and finite, got {s_in}"),
        ));
    }
    let s_f16 = f32_to_f16(s_in);
    let s_eff = validate_non_negative_f16_scale(s_f16, context)?;
    if s_eff == 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("group_scales[{g}] = {s_in:e} underflowed FP16 to 0"),
        ));
    }
    Ok((s_f16, s_eff))
}

/// Zero-folding-drift grouped FP16-scale forward fake quantization (`qat.fake_quant.v1`, `Q37`).
///
/// Guarantees `max_abs(dequantize_sym_int(quantize_sym_int(w)) - qat_fake_quant(w)) == 0.0`.
pub fn qat_fake_quant(
    master_w: &[f32],
    cfg: &QatGroupConfig,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, QatForwardSaved)> {
    cancel.check("qat.fake_quant.v1")?;
    let m = cfg.validate()?;
    if master_w.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.fake_quant.v1",
            "master_w must be non-empty",
        ));
    }
    let num_groups = checked_groups_per_row(master_w.len() as u64, cfg.group_size as u64)? as usize;
    let m_f32 = m as f32;

    let mut reconstructed = Vec::with_capacity(master_w.len());
    let mut saved_f16_scales = Vec::with_capacity(num_groups);
    let mut clip_mask = Vec::with_capacity(master_w.len());
    let mut quantized_codes = Vec::with_capacity(master_w.len());

    for (g, chunk) in master_w.chunks(cfg.group_size).enumerate() {
        if g.is_multiple_of(256) {
            cancel.check("qat.fake_quant.v1")?;
        }
        let mut max_abs = 0.0_f32;
        for &v in chunk {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "qat.fake_quant.v1",
                    "non-finite master weight rejected in qat.fake_quant.v1",
                ));
            }
            max_abs = max_abs.max(v.abs());
        }

        let (scale_f16, scale_eff) = if max_abs == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            narrow_positive_scale_to_f16(max_abs / m_f32, g, "qat.fake_quant.v1")?
        };
        saved_f16_scales.push(scale_f16);

        if scale_eff == 0.0 {
            for _ in chunk {
                reconstructed.push(0.0_f32);
                quantized_codes.push(0_i8);
                clip_mask.push(false);
            }
        } else {
            let bound = m_f32 * scale_eff;
            for &v in chunk {
                let q = (v / scale_eff).round_ties_even().clamp(-m_f32, m_f32) as i32;
                reconstructed.push((q as f32) * scale_eff);
                quantized_codes.push(q as i8);
                clip_mask.push(v < -bound || v > bound);
            }
        }
    }

    Ok((
        reconstructed,
        QatForwardSaved {
            saved_f16_scales,
            clip_mask,
            quantized_codes,
            group_size: cfg.group_size,
            bits: cfg.bits,
        },
    ))
}

/// Forward FP16-scale fake quantization with explicit learnable per-group scales (`qat.fake_quant.v1`).
pub fn qat_fake_quant_with_scales(
    master_w: &[f32],
    group_scales: &[f32],
    cfg: &QatGroupConfig,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, QatForwardSaved)> {
    cancel.check("qat.fake_quant.v1")?;
    let m = cfg.validate()?;
    if master_w.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.fake_quant.v1",
            "master_w must be non-empty",
        ));
    }
    let num_groups = checked_groups_per_row(master_w.len() as u64, cfg.group_size as u64)? as usize;
    if group_scales.len() != num_groups {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.fake_quant.v1",
            format!(
                "group_scales len {} != expected {num_groups}",
                group_scales.len()
            ),
        ));
    }
    let m_f32 = m as f32;

    let mut reconstructed = Vec::with_capacity(master_w.len());
    let mut saved_f16_scales = Vec::with_capacity(num_groups);
    let mut clip_mask = Vec::with_capacity(master_w.len());
    let mut quantized_codes = Vec::with_capacity(master_w.len());

    for (g, chunk) in master_w.chunks(cfg.group_size).enumerate() {
        if g.is_multiple_of(256) {
            cancel.check("qat.fake_quant.v1")?;
        }
        let (s_f16, s_eff) = narrow_positive_scale_to_f16(group_scales[g], g, "qat.fake_quant.v1")?;
        saved_f16_scales.push(s_f16);
        let bound = m_f32 * s_eff;

        for &v in chunk {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "qat.fake_quant.v1",
                    "non-finite master weight rejected in qat_fake_quant_with_scales",
                ));
            }
            let q = (v / s_eff).round_ties_even().clamp(-m_f32, m_f32) as i32;
            reconstructed.push((q as f32) * s_eff);
            quantized_codes.push(q as i8);
            clip_mask.push(v < -bound || v > bound);
        }
    }

    Ok((
        reconstructed,
        QatForwardSaved {
            saved_f16_scales,
            clip_mask,
            quantized_codes,
            group_size: cfg.group_size,
            bits: cfg.bits,
        },
    ))
}

/// Forward reconstruction using strictly frozen discrete indices with updated FP16 scales (`Q37`, `Q54`).
pub fn qat_fake_quant_with_frozen_codes(
    frozen_codes: &[i8],
    group_scales: &[f32],
    cfg: &QatGroupConfig,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, QatForwardSaved)> {
    cancel.check("qat.fake_quant.v1")?;
    let m = cfg.validate()?;
    if frozen_codes.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.fake_quant.v1",
            "frozen_codes must be non-empty",
        ));
    }
    let num_groups =
        checked_groups_per_row(frozen_codes.len() as u64, cfg.group_size as u64)? as usize;
    if group_scales.len() != num_groups {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.fake_quant.v1",
            format!(
                "group_scales len {} != expected {num_groups}",
                group_scales.len()
            ),
        ));
    }

    let mut reconstructed = Vec::with_capacity(frozen_codes.len());
    let mut saved_f16_scales = Vec::with_capacity(num_groups);
    let clip_mask = vec![false; frozen_codes.len()];

    for (g, chunk) in frozen_codes.chunks(cfg.group_size).enumerate() {
        if g.is_multiple_of(256) {
            cancel.check("qat.fake_quant.v1")?;
        }
        let (s_f16, s_eff) = narrow_positive_scale_to_f16(group_scales[g], g, "qat.fake_quant.v1")?;
        saved_f16_scales.push(s_f16);
        for &c in chunk {
            let q = i32::from(c);
            if q < -m || q > m {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "qat.fake_quant.v1",
                    format!("frozen code {q} outside symmetric range [-{m}, {m}]"),
                ));
            }
            reconstructed.push((q as f32) * s_eff);
        }
    }

    Ok((
        reconstructed,
        QatForwardSaved {
            saved_f16_scales,
            clip_mask,
            quantized_codes: frozen_codes.to_vec(),
            group_size: cfg.group_size,
            bits: cfg.bits,
        },
    ))
}

/// Analytical STE weight backward pass + LSQ per-group scale gradient with positive lower-bound
/// projection (`qat.ste.v1`, `Q37`).
pub fn qat_ste_backward(
    grad_y: &[f32],
    master_w: &[f32],
    saved: &QatForwardSaved,
    cfg: &QatGroupConfig,
    lr_scale: f32,
) -> CoreResult<QatSteGrads> {
    qat_ste_backward_cancellable(grad_y, master_w, saved, cfg, lr_scale, &CancelToken::new())
}

/// Cooperative-cancellation variant of [`qat_ste_backward`].
pub fn qat_ste_backward_cancellable(
    grad_y: &[f32],
    master_w: &[f32],
    saved: &QatForwardSaved,
    cfg: &QatGroupConfig,
    lr_scale: f32,
    cancel: &CancelToken,
) -> CoreResult<QatSteGrads> {
    cancel.check("qat.ste.v1")?;
    let m = cfg.validate()?;
    if !lr_scale.is_finite() || lr_scale < 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "qat.ste.v1",
            format!("lr_scale must be finite and >= 0.0, got {lr_scale}"),
        ));
    }
    if grad_y.is_empty() || grad_y.len() != master_w.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.ste.v1",
            format!(
                "grad_y len {} and master_w len {} must be non-empty and equal",
                grad_y.len(),
                master_w.len()
            ),
        ));
    }
    if saved.bits != cfg.bits
        || saved.group_size != cfg.group_size
        || saved.clip_mask.len() != master_w.len()
        || saved.quantized_codes.len() != master_w.len()
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.ste.v1",
            "QatForwardSaved metadata or buffer lengths disagree with cfg/master_w",
        ));
    }
    let num_groups = checked_groups_per_row(master_w.len() as u64, cfg.group_size as u64)? as usize;
    if saved.saved_f16_scales.len() != num_groups {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "qat.ste.v1",
            format!(
                "saved_f16_scales len {} != expected {num_groups}",
                saved.saved_f16_scales.len()
            ),
        ));
    }

    let m_f64 = f64::from(m);
    let lr_f64 = f64::from(lr_scale);
    let s_min_f64 = f64::from(cfg.s_min);

    let mut grad_weights = vec![0.0_f32; master_w.len()];
    let mut grad_scales_raw = Vec::with_capacity(num_groups);
    let mut grad_scales = Vec::with_capacity(num_groups);
    let mut updated_scales = Vec::with_capacity(num_groups);
    let mut updated_f16_scales = Vec::with_capacity(num_groups);

    for g in 0..num_groups {
        if g.is_multiple_of(256) {
            cancel.check("qat.ste.v1")?;
        }
        let start = g * cfg.group_size;
        let end = (start + cfg.group_size).min(master_w.len());
        let chunk_len = end - start;
        let s = validate_non_negative_f16_scale(saved.saved_f16_scales[g], "qat.ste.v1")?;
        let s_f64 = f64::from(s);

        let mut ds_raw = 0.0_f64;
        for idx in start..end {
            let gy = grad_y[idx];
            let w = master_w[idx];
            if !gy.is_finite() || !w.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "qat.ste.v1",
                    "non-finite grad_y or master_w rejected in qat.ste.v1",
                ));
            }
            let q = i32::from(saved.quantized_codes[idx]);
            if q < -m || q > m {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "qat.ste.v1",
                    format!("saved quantized code {q} outside [-{m}, {m}]"),
                ));
            }
            let gy_f64 = f64::from(gy);

            if cfg.freeze_discrete_indices {
                grad_weights[idx] = 0.0_f32;
                ds_raw += gy_f64 * f64::from(q);
            } else if saved.clip_mask[idx] {
                grad_weights[idx] = 0.0_f32;
                let sign_m = if w < 0.0 || (w == 0.0 && q < 0) {
                    -m_f64
                } else {
                    m_f64
                };
                ds_raw += gy_f64 * sign_m;
            } else {
                grad_weights[idx] = gy;
                if s_f64 > 0.0 {
                    ds_raw += gy_f64 * (f64::from(q) - f64::from(w) / s_f64);
                }
            }
        }

        let lsq_factor = 1.0_f64 / ((chunk_len as f64) * m_f64).sqrt();
        let ds_scaled = ds_raw * lsq_factor;
        let s_new_f64 = (s_f64 - lr_f64 * ds_scaled).max(s_min_f64);

        let ds_raw_f32 = ds_raw as f32;
        let ds_scaled_f32 = ds_scaled as f32;
        let mut s_new_f32 = s_new_f64 as f32;
        if !ds_raw_f32.is_finite() || !ds_scaled_f32.is_finite() || !s_new_f32.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "qat.ste.v1",
                "LSQ scale gradient or updated scale overflowed f32",
            ));
        }

        let mut s_new_f16 = f32_to_f16(s_new_f32);
        let decoded_new = validate_non_negative_f16_scale(s_new_f16, "qat.ste.v1")?;
        if decoded_new == 0.0 {
            s_new_f16 = MIN_POSITIVE_F16_BITS;
            s_new_f32 = f16_to_f32(s_new_f16);
        }

        grad_scales_raw.push(ds_raw_f32);
        grad_scales.push(ds_scaled_f32);
        updated_scales.push(s_new_f32);
        updated_f16_scales.push(s_new_f16);
    }

    Ok(QatSteGrads {
        grad_weights,
        grad_scales_raw,
        grad_scales,
        updated_scales,
        updated_f16_scales,
    })
}
