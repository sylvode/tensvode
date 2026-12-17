//! Channel narrowing and quantization layout codec for GGUF MoE export (`A2.07`).
//!
//! Enforces strict layout compatibility (forbidding raw byte copies when `layout_in != layout_out`),
//! implements exact lossless Q4_0 nibble transcode between Tensvode adjacent layout
//! (`TvQ4_0AdjacentV1`) and standard GGUF split-half layout (`GgufQ4_0SplitV1`), and provides
//! synchronized SwiGLU (`gate` out, `up` out, `down` in) & ReLU-squared (`up` out, `down` in)
//! channel narrowing with quantization block boundary checks and explicit requantization error
//! reporting.

use std::collections::BTreeSet;
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{
    GGML_TYPE_F32, GGML_TYPE_NVFP4, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0,
    decode_ggml_bytes_to_f32, encode_q4_0_blocks, encode_q8_0_blocks,
};

/// Canonical quantization layout identifiers distinguishing wire formats even when
/// two layouts share a common short name (such as Q4_0 adjacent vs Q4_0 split-half).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantLayoutId {
    F32Row,
    TvQ4_0AdjacentV1,
    GgufQ4_0SplitV1,
    GgufQ4KM,
    GgufQ5K,
    GgufQ8_0,
    NvFp4,
}

impl QuantLayoutId {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32Row => "f32_row_v1",
            Self::TvQ4_0AdjacentV1 => "tv_q4_0_adjacent_v1",
            Self::GgufQ4_0SplitV1 => "gguf_q4_0_split_v1",
            Self::GgufQ4KM => "gguf_q4_k_m_v1",
            Self::GgufQ5K => "gguf_q5_k_v1",
            Self::GgufQ8_0 => "gguf_q8_0_v1",
            Self::NvFp4 => "nvfp4_e2m1_v1",
        }
    }

    #[must_use]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32Row => 1,
            Self::TvQ4_0AdjacentV1 | Self::GgufQ4_0SplitV1 | Self::GgufQ8_0 => 32,
            Self::NvFp4 => 64,
            Self::GgufQ4KM | Self::GgufQ5K => 256,
        }
    }

    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32Row => 4,
            Self::TvQ4_0AdjacentV1 | Self::GgufQ4_0SplitV1 => 18,
            Self::GgufQ8_0 => 34,
            Self::NvFp4 => 36,
            Self::GgufQ4KM => 144,
            Self::GgufQ5K => 176,
        }
    }

    #[must_use]
    pub const fn ggml_type_id(self) -> Option<u32> {
        match self {
            Self::F32Row => Some(GGML_TYPE_F32),
            Self::TvQ4_0AdjacentV1 => None,
            Self::GgufQ4_0SplitV1 => Some(GGML_TYPE_Q4_0),
            Self::GgufQ4KM => Some(GGML_TYPE_Q4_K),
            Self::GgufQ5K => Some(GGML_TYPE_Q5_K),
            Self::GgufQ8_0 => Some(GGML_TYPE_Q8_0),
            Self::NvFp4 => Some(GGML_TYPE_NVFP4),
        }
    }

    pub fn checked_byte_len(self, num_elements: usize) -> CoreResult<usize> {
        let blk = self.block_elements();
        if num_elements % blk != 0 {
            return Err(CoreError::InvalidLayout(
                "element count not aligned to QuantLayoutId block_elements",
            ));
        }
        (num_elements / blk)
            .checked_mul(self.block_bytes())
            .ok_or(CoreError::InvalidLayout(
                "QuantLayoutId byte length overflow",
            ))
    }
}

/// Expert FFN activation family dictating synchronized projection axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertActivation {
    /// SwiGLU: narrows `gate` out, `up` out, and `down` in synchronously.
    SwiGlu,
    /// ReLU-squared: narrows `up` out and `down` in synchronously (no `gate`).
    ReluSquared,
}

/// Policy for channel narrowing across quantization block boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NarrowingMode {
    /// Rejects any cross-block truncation; preserves exact quantization blocks verbatim.
    ExactBlockAligned,
    /// Explicitly dequantizes, narrows channels, requantizes, and reports requantization error.
    ExplicitDequantRequant,
}

/// Exact lossless Q4_0 nibble transcode: `TvQ4_0AdjacentV1` `(2j, 2j+1)` -> `GgufQ4_0SplitV1` `(j, j+16)`.
pub fn transcode_q4_0_tv_to_gguf(tv_bytes: &[u8]) -> CoreResult<Vec<u8>> {
    if tv_bytes.len() % 18 != 0 {
        return Err(CoreError::InvalidLayout(
            "transcode_q4_0_tv_to_gguf input length must be a multiple of 18 bytes",
        ));
    }
    let mut out = vec![0_u8; tv_bytes.len()];
    for (src, dst) in tv_bytes.chunks_exact(18).zip(out.chunks_exact_mut(18)) {
        let scale = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
        if !scale.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite FP16 scale in Q4_0 TV->GGUF transcode",
            ));
        }
        dst[0] = src[0];
        dst[1] = src[1];
        let mut nibbles = [0_u8; 32];
        for j in 0..16 {
            let b = src[2 + j];
            nibbles[2 * j] = b & 0x0F;
            nibbles[2 * j + 1] = (b >> 4) & 0x0F;
        }
        for j in 0..16 {
            dst[2 + j] = (nibbles[j] & 0x0F) | ((nibbles[j + 16] & 0x0F) << 4);
        }
    }
    Ok(out)
}

/// Exact lossless Q4_0 nibble transcode: `GgufQ4_0SplitV1` `(j, j+16)` -> `TvQ4_0AdjacentV1` `(2j, 2j+1)`.
pub fn transcode_q4_0_gguf_to_tv(gguf_bytes: &[u8]) -> CoreResult<Vec<u8>> {
    if gguf_bytes.len() % 18 != 0 {
        return Err(CoreError::InvalidLayout(
            "transcode_q4_0_gguf_to_tv input length must be a multiple of 18 bytes",
        ));
    }
    let mut out = vec![0_u8; gguf_bytes.len()];
    for (src, dst) in gguf_bytes.chunks_exact(18).zip(out.chunks_exact_mut(18)) {
        let scale = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
        if !scale.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite FP16 scale in Q4_0 GGUF->TV transcode",
            ));
        }
        dst[0] = src[0];
        dst[1] = src[1];
        let mut nibbles = [0_u8; 32];
        for j in 0..16 {
            let b = src[2 + j];
            nibbles[j] = b & 0x0F;
            nibbles[j + 16] = (b >> 4) & 0x0F;
        }
        for j in 0..16 {
            dst[2 + j] = (nibbles[2 * j] & 0x0F) | ((nibbles[2 * j + 1] & 0x0F) << 4);
        }
    }
    Ok(out)
}

/// Transfers quantized payload bytes between `layout_in` and `layout_out`.
///
/// Strictly rejects direct raw byte copy whenever `layout_in != layout_out` (including
/// same-name `TvQ4_0AdjacentV1` vs `GgufQ4_0SplitV1`) unless `allow_explicit_transcode` is `true`
/// and an exact lossless transcode exists.
pub fn copy_or_transcode_quant_bytes(
    src: &[u8],
    layout_in: QuantLayoutId,
    layout_out: QuantLayoutId,
    allow_explicit_transcode: bool,
) -> CoreResult<Vec<u8>> {
    if src.len() % layout_in.block_bytes() != 0 {
        return Err(CoreError::InvalidLayout(
            "quantized payload byte length not aligned to layout_in block_bytes",
        ));
    }
    if layout_in == layout_out {
        return Ok(src.to_vec());
    }
    if !allow_explicit_transcode {
        return Err(CoreError::InvalidLayout(
            "raw byte copy forbidden when layout_in != layout_out",
        ));
    }
    match (layout_in, layout_out) {
        (QuantLayoutId::TvQ4_0AdjacentV1, QuantLayoutId::GgufQ4_0SplitV1) => {
            transcode_q4_0_tv_to_gguf(src)
        }
        (QuantLayoutId::GgufQ4_0SplitV1, QuantLayoutId::TvQ4_0AdjacentV1) => {
            transcode_q4_0_gguf_to_tv(src)
        }
        _ => Err(CoreError::Unsupported(
            "explicit lossless transcode not available between requested layouts",
        )),
    }
}

/// Encodes `f32` values into `TvQ4_0AdjacentV1` blocks (18 bytes per 32 elements).
pub fn encode_tv_q4_0_adjacent(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.len() % 32 != 0 {
        return Err(CoreError::InvalidLayout(
            "TvQ4_0AdjacentV1 encoding requires multiple of 32 values",
        ));
    }
    let mut out = Vec::with_capacity((values.len() / 32) * 18);
    for blk in values.chunks_exact(32) {
        let mut max_abs = 0.0_f32;
        for &v in blk {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite value in TvQ4_0AdjacentV1 encoding",
                ));
            }
            max_abs = max_abs.max(v.abs());
        }
        let scale_f16 = f32_to_f16(if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 });
        let eff = f16_to_f32(scale_f16);
        if max_abs > 0.0 && (!eff.is_finite() || eff == 0.0) {
            return Err(CoreError::quant(
                tensvode_core_error::QuantErrorCode::ScaleUnderflowOrNan,
                "encode_tv_q4_0_adjacent",
                "FP16 scale underflow/overflow on non-zero Q4_0 block (D03)",
            ));
        }
        out.extend_from_slice(&scale_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = if eff == 0.0 {
                8_u8
            } else {
                ((blk[2 * j] / eff).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            let q1 = if eff == 0.0 {
                8_u8
            } else {
                ((blk[2 * j + 1] / eff).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    Ok(out)
}

/// Decodes a `QuantLayoutId` tensor buffer into `f32` elements.
pub fn decode_quant_layout_to_f32(
    layout: QuantLayoutId,
    bytes: &[u8],
    num_elements: usize,
) -> CoreResult<Vec<f32>> {
    let expected = layout.checked_byte_len(num_elements)?;
    if bytes.len() != expected {
        return Err(CoreError::InvalidLayout(
            "quantized payload byte length mismatch in decode_quant_layout_to_f32",
        ));
    }
    match layout {
        QuantLayoutId::TvQ4_0AdjacentV1 => {
            let gguf = transcode_q4_0_tv_to_gguf(bytes)?;
            decode_ggml_bytes_to_f32(GGML_TYPE_Q4_0, &gguf, num_elements)
        }
        other => {
            let ggml_ty = other.ggml_type_id().ok_or(CoreError::Unsupported(
                "missing GGML type ID for layout decode",
            ))?;
            decode_ggml_bytes_to_f32(ggml_ty, bytes, num_elements)
        }
    }
}

/// Encodes `f32` values into a supported `QuantLayoutId` buffer.
pub fn encode_f32_to_quant_layout(layout: QuantLayoutId, values: &[f32]) -> CoreResult<Vec<u8>> {
    match layout {
        QuantLayoutId::F32Row => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                if !v.is_finite() {
                    return Err(CoreError::NumericalFault("non-finite F32 value"));
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        QuantLayoutId::TvQ4_0AdjacentV1 => encode_tv_q4_0_adjacent(values),
        QuantLayoutId::GgufQ4_0SplitV1 => encode_q4_0_blocks(values),
        QuantLayoutId::GgufQ8_0 => encode_q8_0_blocks(values),
        _ => Err(CoreError::Unsupported(
            "requantization encoder supports F32Row, TvQ4_0AdjacentV1, GgufQ4_0SplitV1, and GgufQ8_0",
        )),
    }
}

/// Output of [`narrow_expert_channels`] with separate requantization error metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct NarrowedExpertWeights {
    pub activation: ExpertActivation,
    pub layout_in: QuantLayoutId,
    pub layout_out: QuantLayoutId,
    pub hidden_dim: usize,
    pub orig_inter_dim: usize,
    pub new_inter_dim: usize,
    pub kept_channels: Vec<usize>,
    pub gate_bytes: Option<Vec<u8>>,
    pub up_bytes: Vec<u8>,
    pub down_bytes: Vec<u8>,
    /// Maximum absolute weight error introduced by requantization (`0.0` in `ExactBlockAligned`).
    pub requant_max_abs_error: f32,
    /// RMS weight error introduced by requantization (`0.0` in `ExactBlockAligned`).
    pub requant_rms_error: f32,
}

/// Synchronized per-expert SwiGLU / ReLU-squared channel narrowing with layout validation
/// and quantization block boundary enforcement.
///
/// Tensor row-major shapes:
/// - `gate_bytes` (`SwiGlu` only): `[orig_inter_dim, hidden_dim]` (rows packed along `hidden_dim`)
/// - `up_bytes`: `[orig_inter_dim, hidden_dim]` (rows packed along `hidden_dim`)
/// - `down_bytes`: `[hidden_dim, orig_inter_dim]` (rows packed along `orig_inter_dim`)
#[allow(clippy::too_many_arguments)]
pub fn narrow_expert_channels(
    activation: ExpertActivation,
    layout_in: QuantLayoutId,
    layout_out: QuantLayoutId,
    mode: NarrowingMode,
    allow_explicit_transcode: bool,
    hidden_dim: usize,
    orig_inter_dim: usize,
    gate_bytes: Option<&[u8]>,
    up_bytes: &[u8],
    down_bytes: &[u8],
    gate_channels: Option<&[usize]>,
    up_channels: &[usize],
    down_in_channels: &[usize],
) -> CoreResult<NarrowedExpertWeights> {
    if hidden_dim == 0 || orig_inter_dim == 0 {
        return Err(CoreError::Config(
            "narrow_expert_channels requires positive hidden_dim and orig_inter_dim",
        ));
    }
    if layout_in != layout_out && !allow_explicit_transcode {
        return Err(CoreError::InvalidLayout(
            "cannot narrow across mismatched layouts without explicit transcode permission",
        ));
    }
    if up_channels.is_empty() || up_channels != down_in_channels {
        return Err(CoreError::InvalidLayout(
            "misaligned up/down channel map in narrow_expert_channels",
        ));
    }
    match activation {
        ExpertActivation::SwiGlu => {
            if gate_bytes.is_none() {
                return Err(CoreError::Config("SwiGlu expert requires gate_bytes"));
            }
            if gate_channels != Some(up_channels) {
                return Err(CoreError::InvalidLayout(
                    "misaligned gate/up/down channel map for SwiGlu expert",
                ));
            }
        }
        ExpertActivation::ReluSquared => {
            if gate_bytes.is_some() || gate_channels.is_some() {
                return Err(CoreError::Config(
                    "ReluSquared expert must not supply gate_bytes or gate_channels",
                ));
            }
        }
    }

    let mut seen = BTreeSet::new();
    for &ch in up_channels {
        if ch >= orig_inter_dim || !seen.insert(ch) {
            return Err(CoreError::InvalidLayout(
                "invalid or duplicate channel index in narrow_expert_channels",
            ));
        }
    }

    let row_bytes_h = layout_in.checked_byte_len(hidden_dim)?;
    let row_bytes_f = layout_in.checked_byte_len(orig_inter_dim)?;
    let expected_up = orig_inter_dim
        .checked_mul(row_bytes_h)
        .ok_or(CoreError::InvalidLayout("up projection byte overflow"))?;
    let expected_down = hidden_dim
        .checked_mul(row_bytes_f)
        .ok_or(CoreError::InvalidLayout("down projection byte overflow"))?;
    if up_bytes.len() != expected_up || down_bytes.len() != expected_down {
        return Err(CoreError::InvalidLayout(
            "up/down byte length mismatch with layout_in and dimensions",
        ));
    }
    if let Some(gb) = gate_bytes {
        if gb.len() != expected_up {
            return Err(CoreError::InvalidLayout(
                "gate byte length mismatch with layout_in and dimensions",
            ));
        }
    }

    let new_inter_dim = up_channels.len();
    let blk_elems = layout_in.block_elements();
    let blk_bytes = layout_in.block_bytes();
    let whole_blocks = is_whole_block_selection(up_channels, blk_elems);

    // Slice gate and up along outer row axis (F); then transcode to layout_out if requested.
    let slice_and_convert_rows = |src: &[u8]| -> CoreResult<Vec<u8>> {
        let mut sliced = Vec::with_capacity(new_inter_dim * row_bytes_h);
        for &ch in up_channels {
            let s = ch * row_bytes_h;
            sliced.extend_from_slice(&src[s..s + row_bytes_h]);
        }
        copy_or_transcode_quant_bytes(&sliced, layout_in, layout_out, allow_explicit_transcode)
    };
    let out_gate = match gate_bytes {
        Some(gb) => Some(slice_and_convert_rows(gb)?),
        None => None,
    };
    let out_up = slice_and_convert_rows(up_bytes)?;

    // Narrow down [H, F] along contiguous block-packed axis F.
    match mode {
        NarrowingMode::ExactBlockAligned => {
            if !whole_blocks {
                return Err(CoreError::InvalidLayout(
                    "cross-block quantization truncation rejected in ExactBlockAligned mode",
                ));
            }
            let kept_blocks = new_inter_dim / blk_elems;
            let mut sliced_down = Vec::with_capacity(hidden_dim * kept_blocks * blk_bytes);
            for h in 0..hidden_dim {
                let row_base = h * row_bytes_f;
                for kb in 0..kept_blocks {
                    let orig_blk = up_channels[kb * blk_elems] / blk_elems;
                    let bs = row_base + orig_blk * blk_bytes;
                    sliced_down.extend_from_slice(&down_bytes[bs..bs + blk_bytes]);
                }
            }
            let out_down = copy_or_transcode_quant_bytes(
                &sliced_down,
                layout_in,
                layout_out,
                allow_explicit_transcode,
            )?;
            Ok(NarrowedExpertWeights {
                activation,
                layout_in,
                layout_out,
                hidden_dim,
                orig_inter_dim,
                new_inter_dim,
                kept_channels: up_channels.to_vec(),
                gate_bytes: out_gate,
                up_bytes: out_up,
                down_bytes: out_down,
                requant_max_abs_error: 0.0,
                requant_rms_error: 0.0,
            })
        }
        NarrowingMode::ExplicitDequantRequant => {
            if new_inter_dim % layout_out.block_elements() != 0 {
                return Err(CoreError::InvalidLayout(
                    "ExplicitDequantRequant output channels must be divisible by layout_out block_elements",
                ));
            }
            let down_f32 =
                decode_quant_layout_to_f32(layout_in, down_bytes, hidden_dim * orig_inter_dim)?;
            let mut narrowed_f32 = Vec::with_capacity(hidden_dim * new_inter_dim);
            for h in 0..hidden_dim {
                let row = &down_f32[h * orig_inter_dim..(h + 1) * orig_inter_dim];
                for &ch in up_channels {
                    narrowed_f32.push(row[ch]);
                }
            }
            let out_down = encode_f32_to_quant_layout(layout_out, &narrowed_f32)?;
            let decoded_after =
                decode_quant_layout_to_f32(layout_out, &out_down, hidden_dim * new_inter_dim)?;
            let mut max_abs = 0.0_f32;
            let mut sq_sum = 0.0_f64;
            for (&a, &b) in narrowed_f32.iter().zip(decoded_after.iter()) {
                let err = (a - b).abs();
                if err > max_abs {
                    max_abs = err;
                }
                sq_sum += f64::from(err) * f64::from(err);
            }
            let rms = (sq_sum / (narrowed_f32.len().max(1) as f64)).sqrt() as f32;

            Ok(NarrowedExpertWeights {
                activation,
                layout_in,
                layout_out,
                hidden_dim,
                orig_inter_dim,
                new_inter_dim,
                kept_channels: up_channels.to_vec(),
                gate_bytes: out_gate,
                up_bytes: out_up,
                down_bytes: out_down,
                requant_max_abs_error: max_abs,
                requant_rms_error: rms,
            })
        }
    }
}

/// Evaluates an expert's forward pass on token `x` (`[hidden_dim]`) with an optional
/// boolean intermediate channel mask (used as exact masked reference in parity tests).
#[allow(clippy::too_many_arguments)]
pub fn eval_expert_forward_reference(
    activation: ExpertActivation,
    layout: QuantLayoutId,
    hidden_dim: usize,
    inter_dim: usize,
    gate_bytes: Option<&[u8]>,
    up_bytes: &[u8],
    down_bytes: &[u8],
    channel_mask: Option<&[bool]>,
    x: &[f32],
) -> CoreResult<Vec<f32>> {
    if x.len() != hidden_dim {
        return Err(CoreError::InvalidLayout(
            "x length mismatch with hidden_dim",
        ));
    }
    let up_w = decode_quant_layout_to_f32(layout, up_bytes, inter_dim * hidden_dim)?;
    let down_w = decode_quant_layout_to_f32(layout, down_bytes, hidden_dim * inter_dim)?;

    let mut act = vec![0.0_f32; inter_dim];
    match activation {
        ExpertActivation::SwiGlu => {
            let gate_b = gate_bytes.ok_or(CoreError::Config("SwiGlu missing gate_bytes"))?;
            let gate_w = decode_quant_layout_to_f32(layout, gate_b, inter_dim * hidden_dim)?;
            for ch in 0..inter_dim {
                if channel_mask.is_some_and(|m| !m[ch]) {
                    continue;
                }
                let g = dot(&gate_w[ch * hidden_dim..(ch + 1) * hidden_dim], x);
                let u = dot(&up_w[ch * hidden_dim..(ch + 1) * hidden_dim], x);
                let silu = g / (1.0_f32 + (-g).exp());
                act[ch] = silu * u;
            }
        }
        ExpertActivation::ReluSquared => {
            for ch in 0..inter_dim {
                if channel_mask.is_some_and(|m| !m[ch]) {
                    continue;
                }
                let u = dot(&up_w[ch * hidden_dim..(ch + 1) * hidden_dim], x);
                let r = u.max(0.0);
                act[ch] = r * r;
            }
        }
    }

    let mut out = vec![0.0_f32; hidden_dim];
    for h in 0..hidden_dim {
        out[h] = dot(&down_w[h * inter_dim..(h + 1) * inter_dim], &act);
    }
    Ok(out)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = x.mul_add(y, acc);
    }
    acc
}

fn is_whole_block_selection(channels: &[usize], blk_elems: usize) -> bool {
    if blk_elems <= 1 {
        return true;
    }
    if channels.len() % blk_elems != 0 {
        return false;
    }
    for chunk in channels.chunks_exact(blk_elems) {
        let base = chunk[0];
        if base % blk_elems != 0 {
            return false;
        }
        for (off, &ch) in chunk.iter().enumerate() {
            if ch != base + off {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t_a2_07_pos() {
        // 1. Exhaustive 32 x 32 = 1024 basis vector pairs exact dot-product match after Q4_0 transcode.
        let mut verified_pairs = 0_usize;
        for i in 0..32_usize {
            let mut basis_i = [0.0_f32; 32];
            basis_i[i] = 7.0_f32;
            let tv_bytes = encode_tv_q4_0_adjacent(&basis_i).unwrap();
            let gguf_bytes = transcode_q4_0_tv_to_gguf(&tv_bytes).unwrap();
            assert_eq!(transcode_q4_0_gguf_to_tv(&gguf_bytes).unwrap(), tv_bytes);

            let decoded =
                decode_quant_layout_to_f32(QuantLayoutId::GgufQ4_0SplitV1, &gguf_bytes, 32)
                    .unwrap();
            for j in 0..32_usize {
                let mut basis_j = [0.0_f32; 32];
                basis_j[j] = 1.0_f32;
                let prod = dot(&decoded, &basis_j);
                let expected = if i == j { 7.0_f32 } else { 0.0_f32 };
                assert!(
                    (prod - expected).abs() < 1e-6,
                    "basis pair ({i},{j}) dot mismatch: {prod} vs {expected}"
                );
                verified_pairs += 1;
            }
        }
        assert_eq!(verified_pairs, 1024);

        // 2. Same-layout whole-block SwiGLU channel narrowing on GgufQ4_0SplitV1 matches masked reference!
        let h = 32_usize;
        let f_orig = 64_usize;
        let gate_f32: Vec<f32> = (0..f_orig * h)
            .map(|i| (((i * 3) % 15) as f32 - 7.0) * 0.1)
            .collect();
        let up_f32: Vec<f32> = (0..f_orig * h)
            .map(|i| (((i * 5 + 1) % 15) as f32 - 7.0) * 0.1)
            .collect();
        let down_f32: Vec<f32> = (0..h * f_orig)
            .map(|i| (((i * 7 + 2) % 15) as f32 - 7.0) * 0.1)
            .collect();
        let gate_q4 = encode_q4_0_blocks(&gate_f32).unwrap();
        let up_q4 = encode_q4_0_blocks(&up_f32).unwrap();
        let down_q4 = encode_q4_0_blocks(&down_f32).unwrap();

        // Keep second complete Q4_0 block (channels 32..64).
        let keep_block1: Vec<usize> = (32..64).collect();
        let narrowed = narrow_expert_channels(
            ExpertActivation::SwiGlu,
            QuantLayoutId::GgufQ4_0SplitV1,
            QuantLayoutId::GgufQ4_0SplitV1,
            NarrowingMode::ExactBlockAligned,
            false,
            h,
            f_orig,
            Some(&gate_q4),
            &up_q4,
            &down_q4,
            Some(&keep_block1),
            &keep_block1,
            &keep_block1,
        )
        .unwrap();
        assert_eq!(narrowed.new_inter_dim, 32);
        assert_eq!(narrowed.requant_max_abs_error, 0.0);

        let x: Vec<f32> = (0..h).map(|i| (i as f32 - 16.0) * 0.05).collect();
        let mut mask = vec![false; f_orig];
        for &c in &keep_block1 {
            mask[c] = true;
        }
        let ref_out = eval_expert_forward_reference(
            ExpertActivation::SwiGlu,
            QuantLayoutId::GgufQ4_0SplitV1,
            h,
            f_orig,
            Some(&gate_q4),
            &up_q4,
            &down_q4,
            Some(&mask),
            &x,
        )
        .unwrap();
        let narrow_out = eval_expert_forward_reference(
            ExpertActivation::SwiGlu,
            QuantLayoutId::GgufQ4_0SplitV1,
            h,
            32,
            narrowed.gate_bytes.as_deref(),
            &narrowed.up_bytes,
            &narrowed.down_bytes,
            None,
            &x,
        )
        .unwrap();
        for (&a, &b) in ref_out.iter().zip(narrow_out.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "SwiGLU masked vs narrowed mismatch: {a} vs {b}"
            );
        }

        // 3. ReLU-squared same-layout channel narrowing on F32Row matches masked reference identically!
        let up_f32_bytes = encode_f32_to_quant_layout(QuantLayoutId::F32Row, &up_f32).unwrap();
        let down_f32_bytes = encode_f32_to_quant_layout(QuantLayoutId::F32Row, &down_f32).unwrap();
        let relu_keep = vec![1_usize, 5, 19, 42, 63];
        let narrowed_relu = narrow_expert_channels(
            ExpertActivation::ReluSquared,
            QuantLayoutId::F32Row,
            QuantLayoutId::F32Row,
            NarrowingMode::ExactBlockAligned,
            false,
            h,
            f_orig,
            None,
            &up_f32_bytes,
            &down_f32_bytes,
            None,
            &relu_keep,
            &relu_keep,
        )
        .unwrap();
        let mut rmask = vec![false; f_orig];
        for &c in &relu_keep {
            rmask[c] = true;
        }
        let relu_ref = eval_expert_forward_reference(
            ExpertActivation::ReluSquared,
            QuantLayoutId::F32Row,
            h,
            f_orig,
            None,
            &up_f32_bytes,
            &down_f32_bytes,
            Some(&rmask),
            &x,
        )
        .unwrap();
        let relu_narrow = eval_expert_forward_reference(
            ExpertActivation::ReluSquared,
            QuantLayoutId::F32Row,
            h,
            relu_keep.len(),
            None,
            &narrowed_relu.up_bytes,
            &narrowed_relu.down_bytes,
            None,
            &x,
        )
        .unwrap();
        for (&a, &b) in relu_ref.iter().zip(relu_narrow.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "ReLU^2 masked vs narrowed mismatch: {a} vs {b}"
            );
        }

        // 4. Explicit dequant -> narrow -> requant allows cross-block selection and reports error!
        let cross_block_keep: Vec<usize> = (0..32).map(|i| i * 2).collect(); // even channels across both blocks
        let requant = narrow_expert_channels(
            ExpertActivation::SwiGlu,
            QuantLayoutId::GgufQ4_0SplitV1,
            QuantLayoutId::GgufQ4_0SplitV1,
            NarrowingMode::ExplicitDequantRequant,
            false,
            h,
            f_orig,
            Some(&gate_q4),
            &up_q4,
            &down_q4,
            Some(&cross_block_keep),
            &cross_block_keep,
            &cross_block_keep,
        )
        .unwrap();
        assert_eq!(requant.new_inter_dim, 32);
        assert!(requant.requant_max_abs_error.is_finite());
        assert!(requant.requant_rms_error.is_finite());
    }

    #[test]
    fn t_a2_07_neg() {
        let h = 32_usize;
        let f_orig = 64_usize;
        let q4_up = encode_q4_0_blocks(&vec![0.25_f32; f_orig * h]).unwrap();
        let q4_down = encode_q4_0_blocks(&vec![0.25_f32; h * f_orig]).unwrap();

        // 1. Cross-block truncation in ExactBlockAligned mode MUST be rejected.
        let half_block: Vec<usize> = (0..16).collect();
        assert!(
            narrow_expert_channels(
                ExpertActivation::SwiGlu,
                QuantLayoutId::GgufQ4_0SplitV1,
                QuantLayoutId::GgufQ4_0SplitV1,
                NarrowingMode::ExactBlockAligned,
                false,
                h,
                f_orig,
                Some(&q4_up),
                &q4_up,
                &q4_down,
                Some(&half_block),
                &half_block,
                &half_block,
            )
            .is_err()
        );
        let shifted_block: Vec<usize> = (1..33).collect();
        assert!(
            narrow_expert_channels(
                ExpertActivation::SwiGlu,
                QuantLayoutId::GgufQ4_0SplitV1,
                QuantLayoutId::GgufQ4_0SplitV1,
                NarrowingMode::ExactBlockAligned,
                false,
                h,
                f_orig,
                Some(&q4_up),
                &q4_up,
                &q4_down,
                Some(&shifted_block),
                &shifted_block,
                &shifted_block,
            )
            .is_err()
        );

        // 2. Direct raw copy across same-name different layouts (TvQ4_0AdjacentV1 -> GgufQ4_0SplitV1) rejected!
        let tv_bytes = encode_tv_q4_0_adjacent(&[0.5_f32; 32]).unwrap();
        assert!(
            copy_or_transcode_quant_bytes(
                &tv_bytes,
                QuantLayoutId::TvQ4_0AdjacentV1,
                QuantLayoutId::GgufQ4_0SplitV1,
                false,
            )
            .is_err()
        );

        // 3. Misaligned gate/up/down channel map MUST be rejected.
        let blk0: Vec<usize> = (0..32).collect();
        let blk1: Vec<usize> = (32..64).collect();
        assert!(
            narrow_expert_channels(
                ExpertActivation::SwiGlu,
                QuantLayoutId::GgufQ4_0SplitV1,
                QuantLayoutId::GgufQ4_0SplitV1,
                NarrowingMode::ExactBlockAligned,
                false,
                h,
                f_orig,
                Some(&q4_up),
                &q4_up,
                &q4_down,
                Some(&blk0),
                &blk1,
                &blk0,
            )
            .is_err()
        );
        assert!(
            narrow_expert_channels(
                ExpertActivation::ReluSquared,
                QuantLayoutId::GgufQ4_0SplitV1,
                QuantLayoutId::GgufQ4_0SplitV1,
                NarrowingMode::ExactBlockAligned,
                false,
                h,
                f_orig,
                None,
                &q4_up,
                &q4_down,
                None,
                &blk0,
                &blk1,
            )
            .is_err()
        );
    }
}
