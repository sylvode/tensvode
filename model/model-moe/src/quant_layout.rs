//! Quantization layout identifiers, exact lossless Q4_0 nibble transcode between
//! Tensvode adjacent-nibble layout (`TvQ4_0AdjacentV1`) and GGUF split-half layout
//! (`GgufQ4_0SplitV1`), and block-boundary-checked channel narrowing (`A2.07`).

use std::collections::BTreeSet;
use tensvode_core_error::{CoreError, CoreResult};

use crate::{Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE, Q4_0Block, f16_bits_to_f32, f32_to_f16_bits};

/// Canonical quantization and tensor packing layout identifiers.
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
    /// Stable versioned layout identifier string used in manifests and digests.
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

    /// Number of logical elements packed into each contiguous quantization block.
    #[must_use]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32Row => 1,
            Self::TvQ4_0AdjacentV1 | Self::GgufQ4_0SplitV1 | Self::GgufQ8_0 => 32,
            Self::NvFp4 => 64,
            Self::GgufQ4KM | Self::GgufQ5K => 256,
        }
    }

    /// Serialized wire bytes per quantization block.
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

    /// Computes exact checked byte length for `num_elements` under this layout.
    pub fn checked_byte_len(self, num_elements: usize) -> CoreResult<usize> {
        let blk_elems = self.block_elements();
        if !num_elements.is_multiple_of(blk_elems) {
            return Err(CoreError::InvalidLayout(
                "element count not aligned to QuantLayoutId block_elements",
            ));
        }
        (num_elements / blk_elems)
            .checked_mul(self.block_bytes())
            .ok_or(CoreError::InvalidLayout(
                "QuantLayoutId byte length overflow",
            ))
    }
}

/// Expert FFN activation family governing synchronized channel narrowing axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertActivationKind {
    /// `down(silu(gate(x)) * up(x))`: narrows `gate` out, `up` out, and `down` in synchronously.
    SwiGlu,
    /// `down(relu(up(x))^2)`: narrows `up` out and `down` in synchronously (no `gate`).
    ReluSquared,
}

/// Policy for handling channel maps relative to quantization block boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelNarrowMode {
    /// Strict whole-block slicing only; rejects any cross-block truncation.
    ExactBlockAligned,
    /// Explicitly dequantizes, narrows channels, requantizes, and reports requantization error.
    ExplicitDequantRequant,
}

/// Lossless exact nibble transcode from `TvQ4_0AdjacentV1` (`(2j, 2j+1)`)
/// to `GgufQ4_0SplitV1` (`(j, j+16)`) per 18-byte 32-element block.
pub fn transcode_q4_0_tv_to_gguf(tv_bytes: &[u8]) -> CoreResult<Vec<u8>> {
    if !tv_bytes.len().is_multiple_of(Q4_0_BLOCK_BYTES) {
        return Err(CoreError::InvalidLayout(
            "transcode_q4_0_tv_to_gguf requires multiple of 18-byte Q4_0 blocks",
        ));
    }
    let mut out = vec![0_u8; tv_bytes.len()];
    for (src, dst) in tv_bytes
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q4_0_BLOCK_BYTES>().0.iter_mut())
    {
        let scale_bits = u16::from_le_bytes([src[0], src[1]]);
        if !f16_bits_to_f32(scale_bits).is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite Q4_0 block scale during TV->GGUF transcode",
            ));
        }
        dst[0] = src[0];
        dst[1] = src[1];
        let mut nibbles = [0_u8; Q4_0_BLOCK_SIZE];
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

/// Lossless exact nibble transcode from `GgufQ4_0SplitV1` (`(j, j+16)`)
/// to `TvQ4_0AdjacentV1` (`(2j, 2j+1)`) per 18-byte 32-element block.
pub fn transcode_q4_0_gguf_to_tv(gguf_bytes: &[u8]) -> CoreResult<Vec<u8>> {
    if !gguf_bytes.len().is_multiple_of(Q4_0_BLOCK_BYTES) {
        return Err(CoreError::InvalidLayout(
            "transcode_q4_0_gguf_to_tv requires multiple of 18-byte Q4_0 blocks",
        ));
    }
    let mut out = vec![0_u8; gguf_bytes.len()];
    for (src, dst) in gguf_bytes
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q4_0_BLOCK_BYTES>().0.iter_mut())
    {
        let scale_bits = u16::from_le_bytes([src[0], src[1]]);
        if !f16_bits_to_f32(scale_bits).is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite Q4_0 block scale during GGUF->TV transcode",
            ));
        }
        dst[0] = src[0];
        dst[1] = src[1];
        let mut nibbles = [0_u8; Q4_0_BLOCK_SIZE];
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

/// Copies raw tensor bytes ONLY when `layout_in == layout_out`, rejecting raw cross-layout
/// copies (including same-name `TvQ4_0AdjacentV1` vs `GgufQ4_0SplitV1`) unless `allow_transcode`
/// is explicitly enabled for a supported lossless transcode pair.
pub fn transfer_quant_payload(
    src: &[u8],
    layout_in: QuantLayoutId,
    layout_out: QuantLayoutId,
    allow_transcode: bool,
) -> CoreResult<Vec<u8>> {
    if !src.len().is_multiple_of(layout_in.block_bytes()) {
        return Err(CoreError::InvalidLayout(
            "source payload byte length is not aligned to layout_in block_bytes",
        ));
    }
    if layout_in == layout_out {
        return Ok(src.to_vec());
    }
    if !allow_transcode {
        return Err(CoreError::InvalidLayout(
            "direct raw copy forbidden when layout_in != layout_out",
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
            "no lossless nibble transcode defined between requested quantization layouts",
        )),
    }
}

/// Serializes `Q4_0Block` slices in `TvQ4_0AdjacentV1` wire order (`scale_f16` LE + `qs[16]`).
#[must_use]
pub fn serialize_tv_q4_0_blocks(blocks: &[Q4_0Block]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * Q4_0_BLOCK_BYTES);
    for blk in blocks {
        out.extend_from_slice(&blk.scale_f16.to_le_bytes());
        out.extend_from_slice(&blk.qs);
    }
    out
}

/// Deserializes `TvQ4_0AdjacentV1` wire bytes into `Q4_0Block` structs.
pub fn deserialize_tv_q4_0_blocks(bytes: &[u8]) -> CoreResult<Vec<Q4_0Block>> {
    if !bytes.len().is_multiple_of(Q4_0_BLOCK_BYTES) {
        return Err(CoreError::InvalidLayout(
            "deserialize_tv_q4_0_blocks requires multiple of 18 bytes",
        ));
    }
    let mut blocks = Vec::with_capacity(bytes.len() / Q4_0_BLOCK_BYTES);
    for chunk in bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
        let scale_f16 = u16::from_le_bytes([chunk[0], chunk[1]]);
        if !f16_bits_to_f32(scale_f16).is_finite() {
            return Err(CoreError::NumericalFault("non-finite Q4_0 scale"));
        }
        let mut qs = [0_u8; 16];
        qs.copy_from_slice(&chunk[2..18]);
        blocks.push(Q4_0Block { scale_f16, qs });
    }
    Ok(blocks)
}

/// Decodes a `GgufQ4_0SplitV1` payload into `f32` values.
pub fn decode_gguf_q4_0_split(bytes: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let expected = QuantLayoutId::GgufQ4_0SplitV1.checked_byte_len(num_elements)?;
    if bytes.len() != expected {
        return Err(CoreError::InvalidLayout(
            "GgufQ4_0SplitV1 byte length mismatch",
        ));
    }
    let mut out = vec![0.0_f32; num_elements];
    for (b, chunk) in bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
        let scale = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        if !scale.is_finite() {
            return Err(CoreError::NumericalFault("non-finite GGUF Q4_0 scale"));
        }
        let base = b * Q4_0_BLOCK_SIZE;
        for j in 0..16 {
            let packed = chunk[2 + j];
            let lo = i32::from(packed & 0x0F) - 8;
            let hi = i32::from((packed >> 4) & 0x0F) - 8;
            out[base + j] = (lo as f32) * scale;
            out[base + j + 16] = (hi as f32) * scale;
        }
    }
    Ok(out)
}

/// Encodes `f32` values into `GgufQ4_0SplitV1` blocks.
pub fn encode_gguf_q4_0_split(values: &[f32]) -> CoreResult<Vec<u8>> {
    if !values.len().is_multiple_of(Q4_0_BLOCK_SIZE) {
        return Err(CoreError::InvalidLayout(
            "encode_gguf_q4_0_split requires element count divisible by 32",
        ));
    }
    let mut out = Vec::with_capacity((values.len() / Q4_0_BLOCK_SIZE) * Q4_0_BLOCK_BYTES);
    for blk in values.as_chunks::<Q4_0_BLOCK_SIZE>().0 {
        let mut max_abs = 0.0_f32;
        for &v in blk {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault("non-finite value in Q4_0 encode"));
            }
            max_abs = max_abs.max(v.abs());
        }
        let scale_f16 = f32_to_f16_bits(if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 });
        let eff_scale = f16_bits_to_f32(scale_f16);
        if max_abs > 0.0 && (!eff_scale.is_finite() || eff_scale == 0.0) {
            return Err(CoreError::quant(
                tensvode_core_error::QuantErrorCode::ScaleUnderflowOrNan,
                "encode_gguf_q4_0_split",
                "FP16 scale underflow/overflow on non-zero Q4_0 block (D03)",
            ));
        }
        out.extend_from_slice(&scale_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = if eff_scale == 0.0 {
                8_u8
            } else {
                ((blk[j] / eff_scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            let q1 = if eff_scale == 0.0 {
                8_u8
            } else {
                ((blk[j + 16] / eff_scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    Ok(out)
}

/// Output of synchronized per-expert channel narrowing (`SwiGlu` or `ReluSquared`).
#[derive(Clone, Debug, PartialEq)]
pub struct NarrowedExpertPayload {
    pub activation: ExpertActivationKind,
    pub layout: QuantLayoutId,
    pub hidden_dim: usize,
    pub orig_inter_dim: usize,
    pub new_inter_dim: usize,
    pub kept_channels: Vec<usize>,
    pub gate_bytes: Option<Vec<u8>>,
    pub up_bytes: Vec<u8>,
    pub down_bytes: Vec<u8>,
    pub requant_max_abs_error: f32,
    pub requant_rms_error: f32,
}

/// Synchronized per-expert SwiGLU (`gate` out, `up` out, `down` in) and ReLU-squared
/// (`up` out, `down` in) channel narrowing with strict quantization block boundary checks.
#[allow(clippy::too_many_arguments)]
pub fn narrow_expert_channels(
    activation: ExpertActivationKind,
    layout: QuantLayoutId,
    mode: ChannelNarrowMode,
    hidden_dim: usize,
    orig_inter_dim: usize,
    gate_bytes: Option<&[u8]>,
    up_bytes: &[u8],
    down_bytes: &[u8],
    gate_channels: Option<&[usize]>,
    up_channels: &[usize],
    down_in_channels: &[usize],
) -> CoreResult<NarrowedExpertPayload> {
    if hidden_dim == 0 || orig_inter_dim == 0 {
        return Err(CoreError::Config(
            "narrow_expert_channels requires positive hidden_dim and orig_inter_dim",
        ));
    }
    if up_channels.is_empty() || up_channels != down_in_channels {
        return Err(CoreError::InvalidLayout(
            "misaligned up/down channel map in narrow_expert_channels",
        ));
    }
    match activation {
        ExpertActivationKind::SwiGlu => {
            if gate_bytes.is_none() {
                return Err(CoreError::Config("SwiGlu narrowing requires gate_bytes"));
            }
            if gate_channels != Some(up_channels) {
                return Err(CoreError::InvalidLayout(
                    "misaligned gate/up/down channel map for SwiGlu expert",
                ));
            }
        }
        ExpertActivationKind::ReluSquared => {
            if gate_bytes.is_some() || gate_channels.is_some() {
                return Err(CoreError::Config(
                    "ReluSquared expert must not provide gate projection or gate_channels",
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

    let row_bytes_h = layout.checked_byte_len(hidden_dim)?;
    let row_bytes_f = layout.checked_byte_len(orig_inter_dim)?;
    let expected_up = orig_inter_dim
        .checked_mul(row_bytes_h)
        .ok_or(CoreError::InvalidLayout("up projection byte overflow"))?;
    let expected_down = hidden_dim
        .checked_mul(row_bytes_f)
        .ok_or(CoreError::InvalidLayout("down projection byte overflow"))?;
    if up_bytes.len() != expected_up || down_bytes.len() != expected_down {
        return Err(CoreError::InvalidLayout(
            "up/down payload byte length mismatch with dimensions and layout",
        ));
    }
    if let Some(gb) = gate_bytes
        && gb.len() != expected_up
    {
        return Err(CoreError::InvalidLayout(
            "gate payload byte length mismatch with dimensions and layout",
        ));
    }

    let new_inter_dim = up_channels.len();
    let blk_elems = layout.block_elements();
    let blk_bytes = layout.block_bytes();
    let is_whole_blocks = is_whole_quant_block_selection(up_channels, blk_elems);

    // Gate & Up are row-sliced along output axis F (block axis is H, untouched!).
    let slice_rows = |src: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(new_inter_dim * row_bytes_h);
        for &ch in up_channels {
            let s = ch * row_bytes_h;
            out.extend_from_slice(&src[s..s + row_bytes_h]);
        }
        out
    };
    let narrowed_gate = gate_bytes.map(slice_rows);
    let narrowed_up = slice_rows(up_bytes);

    // Down has shape [H, F] where F IS the block-packed axis.
    match mode {
        ChannelNarrowMode::ExactBlockAligned => {
            if !is_whole_blocks {
                return Err(CoreError::InvalidLayout(
                    "cross-block quantization truncation rejected in ExactBlockAligned mode",
                ));
            }
            let num_kept_blocks = new_inter_dim / blk_elems;
            let new_row_bytes_f = num_kept_blocks * blk_bytes;
            let mut narrowed_down = Vec::with_capacity(hidden_dim * new_row_bytes_f);
            for h in 0..hidden_dim {
                let row_base = h * row_bytes_f;
                for kb in 0..num_kept_blocks {
                    let orig_block_idx = up_channels[kb * blk_elems] / blk_elems;
                    let bs = row_base + orig_block_idx * blk_bytes;
                    narrowed_down.extend_from_slice(&down_bytes[bs..bs + blk_bytes]);
                }
            }
            Ok(NarrowedExpertPayload {
                activation,
                layout,
                hidden_dim,
                orig_inter_dim,
                new_inter_dim,
                kept_channels: up_channels.to_vec(),
                gate_bytes: narrowed_gate,
                up_bytes: narrowed_up,
                down_bytes: narrowed_down,
                requant_max_abs_error: 0.0,
                requant_rms_error: 0.0,
            })
        }
        ChannelNarrowMode::ExplicitDequantRequant => {
            if !new_inter_dim.is_multiple_of(blk_elems) {
                return Err(CoreError::InvalidLayout(
                    "ExplicitDequantRequant requires kept channel count divisible by block_elements",
                ));
            }
            let down_f32 = decode_layout_to_f32(layout, down_bytes, hidden_dim * orig_inter_dim)?;
            let mut narrowed_down_f32 = Vec::with_capacity(hidden_dim * new_inter_dim);
            for h in 0..hidden_dim {
                let row = &down_f32[h * orig_inter_dim..(h + 1) * orig_inter_dim];
                for &ch in up_channels {
                    narrowed_down_f32.push(row[ch]);
                }
            }
            let narrowed_down_bytes = encode_f32_to_layout(layout, &narrowed_down_f32)?;
            let roundtrip_f32 =
                decode_layout_to_f32(layout, &narrowed_down_bytes, hidden_dim * new_inter_dim)?;

            let mut max_abs = 0.0_f32;
            let mut sq_sum = 0.0_f64;
            for (&a, &b) in narrowed_down_f32.iter().zip(roundtrip_f32.iter()) {
                let err = (a - b).abs();
                if err > max_abs {
                    max_abs = err;
                }
                sq_sum += f64::from(err) * f64::from(err);
            }
            let rms = (sq_sum / (narrowed_down_f32.len().max(1) as f64)).sqrt() as f32;

            Ok(NarrowedExpertPayload {
                activation,
                layout,
                hidden_dim,
                orig_inter_dim,
                new_inter_dim,
                kept_channels: up_channels.to_vec(),
                gate_bytes: narrowed_gate,
                up_bytes: narrowed_up,
                down_bytes: narrowed_down_bytes,
                requant_max_abs_error: max_abs,
                requant_rms_error: rms,
            })
        }
    }
}

fn is_whole_quant_block_selection(channels: &[usize], blk_elems: usize) -> bool {
    if blk_elems <= 1 {
        return true;
    }
    if !channels.len().is_multiple_of(blk_elems) {
        return false;
    }
    for chunk in channels.chunks_exact(blk_elems) {
        let base = chunk[0];
        if !base.is_multiple_of(blk_elems) {
            return false;
        }
        for (offset, &ch) in chunk.iter().enumerate() {
            if ch != base + offset {
                return false;
            }
        }
    }
    true
}

fn decode_layout_to_f32(layout: QuantLayoutId, bytes: &[u8], elems: usize) -> CoreResult<Vec<f32>> {
    match layout {
        QuantLayoutId::F32Row => {
            if bytes.len() != elems * 4 {
                return Err(CoreError::InvalidLayout("F32Row byte length mismatch"));
            }
            let mut out = Vec::with_capacity(elems);
            for c in bytes.as_chunks::<4>().0 {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !v.is_finite() {
                    return Err(CoreError::NumericalFault("non-finite F32Row value"));
                }
                out.push(v);
            }
            Ok(out)
        }
        QuantLayoutId::TvQ4_0AdjacentV1 => {
            let blocks = deserialize_tv_q4_0_blocks(bytes)?;
            if blocks.len() * Q4_0_BLOCK_SIZE != elems {
                return Err(CoreError::InvalidLayout(
                    "TvQ4_0AdjacentV1 element mismatch",
                ));
            }
            let mut out = vec![0.0_f32; elems];
            for (b, blk) in blocks.iter().enumerate() {
                blk.dequantize_into(&mut out[b * Q4_0_BLOCK_SIZE..(b + 1) * Q4_0_BLOCK_SIZE]);
            }
            Ok(out)
        }
        QuantLayoutId::GgufQ4_0SplitV1 => decode_gguf_q4_0_split(bytes, elems),
        _ => Err(CoreError::Unsupported(
            "ExplicitDequantRequant decode only supported for F32Row and Q4_0 layouts in model-moe",
        )),
    }
}

fn encode_f32_to_layout(layout: QuantLayoutId, values: &[f32]) -> CoreResult<Vec<u8>> {
    match layout {
        QuantLayoutId::F32Row => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                if !v.is_finite() {
                    return Err(CoreError::NumericalFault("non-finite value in F32Row"));
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        QuantLayoutId::TvQ4_0AdjacentV1 => {
            if !values.len().is_multiple_of(Q4_0_BLOCK_SIZE) {
                return Err(CoreError::InvalidLayout(
                    "TvQ4_0AdjacentV1 requires 32-aligned values",
                ));
            }
            let blocks: Vec<Q4_0Block> = values
                .as_chunks::<Q4_0_BLOCK_SIZE>()
                .0
                .iter()
                .map(|blk| Q4_0Block::quantize(blk))
                .collect();
            Ok(serialize_tv_q4_0_blocks(&blocks))
        }
        QuantLayoutId::GgufQ4_0SplitV1 => encode_gguf_q4_0_split(values),
        _ => Err(CoreError::Unsupported(
            "ExplicitDequantRequant encode only supported for F32Row and Q4_0 layouts in model-moe",
        )),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_nibble_transcode_preserves_all_1024_basis_dot_products() {
        for i in 0..32_usize {
            let mut basis_i = [0.0_f32; 32];
            basis_i[i] = 7.0_f32;
            let tv_blk = Q4_0Block::quantize(&basis_i);
            let tv_bytes = serialize_tv_q4_0_blocks(&[tv_blk]);
            let gguf_bytes = transcode_q4_0_tv_to_gguf(&tv_bytes).unwrap();
            let roundtrip_tv = transcode_q4_0_gguf_to_tv(&gguf_bytes).unwrap();
            assert_eq!(roundtrip_tv, tv_bytes);

            let decoded = decode_gguf_q4_0_split(&gguf_bytes, 32).unwrap();
            for j in 0..32_usize {
                let mut basis_j = [0.0_f32; 32];
                basis_j[j] = 1.0_f32;
                let dot: f32 = decoded.iter().zip(basis_j.iter()).map(|(a, b)| a * b).sum();
                let expected = if i == j { 7.0_f32 } else { 0.0_f32 };
                assert!(
                    (dot - expected).abs() < 1e-6,
                    "basis ({i}, {j}) mismatch: got {dot}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn raw_copy_across_mismatched_q4_layouts_is_rejected() {
        let blk = Q4_0Block::quantize(&[1.0_f32; 32]);
        let tv_bytes = serialize_tv_q4_0_blocks(&[blk]);
        assert!(
            transfer_quant_payload(
                &tv_bytes,
                QuantLayoutId::TvQ4_0AdjacentV1,
                QuantLayoutId::GgufQ4_0SplitV1,
                false
            )
            .is_err()
        );
        let ok = transfer_quant_payload(
            &tv_bytes,
            QuantLayoutId::TvQ4_0AdjacentV1,
            QuantLayoutId::GgufQ4_0SplitV1,
            true,
        )
        .unwrap();
        assert_eq!(ok.len(), 18);
    }
}
