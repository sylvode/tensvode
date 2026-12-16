//! NF4 single/double quantization (`nf4.lookup.v1`, `scale.nested.v1`, Q04), dual NVFP4
//! (`nvfp4.micro_scale.v1`, D05 / Q51), standalone GGML `IQ2_S` reference decoder (`ggml.iq2_s_v1`,
//! Q56), and re-exports of standard GGML `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` codecs (`Q10` / `D03`).

pub use crate::ggml_std::{
    decode_q4_0_standard, decode_q4_k_standard, decode_q6_k_standard, decode_q8_0_standard,
    encode_q4_0_standard, encode_q4_k_standard, encode_q6_k_standard, encode_q8_0_standard,
};

use crate::iq2s_grid::iq2s_grid_bytes;
use tensvode_core_dtype::{
    f16_to_f32, f32_to_f16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// Canonical 16-level NormalFloat4 (`NF4`) quantile table for `N(0, 1)` weights.
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// Doubled FP4 E2M1 table used by GGML type 40 `block_nvfp4` (`G=64`, `36 B`).
pub const KVALUES_FP4_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

pub(crate) fn check_block_layout(
    raw_len: usize,
    num_elements: usize,
    block_elems: usize,
    block_bytes: usize,
    context: &'static str,
) -> CoreResult<usize> {
    if num_elements == 0 || !num_elements.is_multiple_of(block_elems) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!("num_elements {num_elements} must be a positive multiple of {block_elems}"),
        ));
    }
    let blocks = num_elements / block_elems;
    let expected = blocks.checked_mul(block_bytes).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            "byte count overflow",
        )
    })?;
    if raw_len != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!("raw byte length {raw_len} != expected {expected}"),
        ));
    }
    Ok(blocks)
}

pub(crate) fn check_finite_slice(values: &[f32], context: &'static str) -> CoreResult<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            "non-finite f32 input rejected",
        ));
    }
    Ok(())
}

pub(crate) fn decode_finite_f16(lo: u8, hi: u8, context: &'static str) -> CoreResult<f32> {
    let bits = u16::from_le_bytes([lo, hi]);
    let val = f16_to_f32(bits);
    if !val.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("non-finite FP16 scale 0x{bits:04x}"),
        ));
    }
    Ok(val)
}

pub(crate) fn encode_nonzero_f16_scale(
    s_raw: f32,
    context: &'static str,
) -> CoreResult<(u16, f32)> {
    let bits = f32_to_f16(s_raw);
    let eff = f16_to_f32(bits);
    if !eff.is_finite() || eff <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("non-zero scale {s_raw:e} underflowed/overflowed FP16 (bits=0x{bits:04x})"),
        ));
    }
    Ok((bits, eff))
}

/// Finds the nearest NF4 codebook index using deterministic minimum-index tie breaking.
#[must_use]
pub fn nearest_nf4_nibble(normalized: f32) -> u8 {
    let mut best_idx = 0_u8;
    let mut best_err = f32::INFINITY;
    for (idx, &code) in NF4_CODEBOOK.iter().enumerate() {
        let err = (normalized - code).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// General `nf4.lookup.v1` tile decoder from packed low/high nibbles and per-group FP32 absmax scales.
pub fn nf4_lookup_tile(
    packed_nibbles: &[u8],
    absmax_scales: &[f32],
    group_size: usize,
    num_elements: usize,
) -> CoreResult<Vec<f32>> {
    if num_elements == 0 || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "nf4.lookup.v1",
            "num_elements and group_size must be non-zero",
        ));
    }
    let expected_nib_bytes = num_elements.div_ceil(2);
    let expected_groups = num_elements.div_ceil(group_size);
    if packed_nibbles.len() != expected_nib_bytes || absmax_scales.len() != expected_groups {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "nf4.lookup.v1",
            "NF4 nibble or scale slice length mismatch",
        ));
    }
    if num_elements % 2 == 1 && (packed_nibbles[expected_nib_bytes - 1] >> 4) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "nf4.lookup.v1",
            "non-zero high padding nibble in odd-length NF4 payload",
        ));
    }
    for (g, &s) in absmax_scales.iter().enumerate() {
        if !s.is_finite() || s.is_sign_negative() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "nf4.lookup.v1",
                format!("invalid NF4 absmax scale {s} at group {g}"),
            ));
        }
    }
    let mut out = Vec::with_capacity(num_elements);
    for idx in 0..num_elements {
        let byte = packed_nibbles[idx / 2];
        let nib = if idx % 2 == 0 { byte & 0x0f } else { byte >> 4 };
        let scale = absmax_scales[idx / group_size];
        out.push(NF4_CODEBOOK[usize::from(nib)] * scale);
    }
    Ok(out)
}

/// Encodes `values` (length divisible by 64) into `tv.nf4_v1` blocks (`4 B` FP32 absmax + `32 B` nibbles = `36 B`).
pub fn encode_nf4_blocks(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.is_empty() || !values.len().is_multiple_of(64) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_nf4_blocks",
            "NF4 encoding requires positive length divisible by 64",
        ));
    }
    check_finite_slice(values, "encode_nf4_blocks")?;
    let mut out = Vec::with_capacity((values.len() / 64) * 36);
    for blk in values.as_chunks::<64>().0 {
        let absmax = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        out.extend_from_slice(&absmax.to_le_bytes());
        for pair in blk.as_chunks::<2>().0 {
            let n0 = if absmax == 0.0 {
                7_u8
            } else {
                nearest_nf4_nibble((pair[0] / absmax).clamp(-1.0, 1.0))
            };
            let n1 = if absmax == 0.0 {
                7_u8
            } else {
                nearest_nf4_nibble((pair[1] / absmax).clamp(-1.0, 1.0))
            };
            out.push((n0 & 0x0f) | ((n1 & 0x0f) << 4));
        }
    }
    Ok(out)
}

/// Decodes `tv.nf4_v1` blocks (`36 B` per `64` elements) to `Vec<f32>`.
pub fn decode_nf4_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(raw.len(), num_elements, 64, 36, "decode_nf4_blocks")?;
    let mut out = Vec::with_capacity(num_elements);
    for (b, blk) in raw.as_chunks::<36>().0.iter().enumerate() {
        let absmax = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        if !absmax.is_finite() || absmax.is_sign_negative() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "decode_nf4_blocks",
                format!("invalid NF4 absmax {absmax} in block {b}"),
            ));
        }
        for &byte in &blk[4..36] {
            out.push(NF4_CODEBOOK[usize::from(byte & 0x0f)] * absmax);
            out.push(NF4_CODEBOOK[usize::from(byte >> 4)] * absmax);
        }
    }
    Ok(out)
}

/// Decodes nested 8-bit double-quantized NF4 absmax scales (`scale.nested.v1`):
/// `effective_scale[i] = f32::from(quant_sub_scales[i]) * super_scale + offset`.
pub fn decode_nested_nf4_scales(
    quant_sub_scales: &[u8],
    super_scale: f32,
    offset: f32,
) -> CoreResult<Vec<f32>> {
    if quant_sub_scales.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "scale.nested.v1",
            "quant_sub_scales must be non-empty",
        ));
    }
    if !super_scale.is_finite() || super_scale.is_sign_negative() || !offset.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "scale.nested.v1",
            format!("invalid nested scale super_scale={super_scale}, offset={offset}"),
        ));
    }
    let mut out = Vec::with_capacity(quant_sub_scales.len());
    for (i, &q) in quant_sub_scales.iter().enumerate() {
        let eff = f32::from(q) * super_scale + offset;
        if !eff.is_finite() || eff.is_sign_negative() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "scale.nested.v1",
                format!("decoded nested NF4 scale {eff} invalid at index {i}"),
            ));
        }
        out.push(eff);
    }
    Ok(out)
}

/// Double-quantized NF4 tensor (`tv.nf4_dq_v1`, Q04).
#[derive(Clone, Debug, PartialEq)]
pub struct Nf4DoubleQuantTensor {
    pub num_elements: usize,
    pub block_size: usize,
    pub packed_nibbles: Vec<u8>,
    pub quant_block_scales: Vec<u8>,
    pub super_scale: f32,
    pub scale_offset: f32,
}

/// Encodes `values` into `tv.nf4_dq_v1` using nested 8-bit absmax scales.
pub fn encode_nf4_double_quant(
    values: &[f32],
    block_size: usize,
) -> CoreResult<Nf4DoubleQuantTensor> {
    if values.is_empty() || block_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_nf4_double_quant",
            "values and block_size must be non-empty",
        ));
    }
    check_finite_slice(values, "encode_nf4_double_quant")?;
    let num_blocks = values.len().div_ceil(block_size);
    let mut raw_scales = Vec::with_capacity(num_blocks);
    for chunk in values.chunks(block_size) {
        let amax = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        raw_scales.push(amax);
    }
    let max_scale = raw_scales.iter().copied().fold(0.0_f32, f32::max);
    let super_scale = if max_scale > 0.0 {
        max_scale / 255.0
    } else {
        0.0
    };
    let quant_block_scales: Vec<u8> = raw_scales
        .iter()
        .map(|&s| {
            if super_scale == 0.0 {
                0
            } else {
                (s / super_scale).round_ties_even().clamp(0.0, 255.0) as u8
            }
        })
        .collect();
    let eff_scales = decode_nested_nf4_scales(&quant_block_scales, super_scale, 0.0)?;
    let mut packed_nibbles = vec![0_u8; values.len().div_ceil(2)];
    for (idx, &v) in values.iter().enumerate() {
        let s = eff_scales[idx / block_size];
        let nib = if s > 0.0 {
            nearest_nf4_nibble((v / s).clamp(-1.0, 1.0))
        } else {
            7_u8
        };
        if idx % 2 == 0 {
            packed_nibbles[idx / 2] |= nib & 0x0f;
        } else {
            packed_nibbles[idx / 2] |= (nib & 0x0f) << 4;
        }
    }
    Ok(Nf4DoubleQuantTensor {
        num_elements: values.len(),
        block_size,
        packed_nibbles,
        quant_block_scales,
        super_scale,
        scale_offset: 0.0,
    })
}

/// Decodes a `tv.nf4_dq_v1` tensor via `scale.nested.v1` and `nf4.lookup.v1`.
pub fn decode_nf4_double_quant(tensor: &Nf4DoubleQuantTensor) -> CoreResult<Vec<f32>> {
    let eff_scales = decode_nested_nf4_scales(
        &tensor.quant_block_scales,
        tensor.super_scale,
        tensor.scale_offset,
    )?;
    nf4_lookup_tile(
        &tensor.packed_nibbles,
        &eff_scales,
        tensor.block_size,
        tensor.num_elements,
    )
}

/// Unpacks 6-bit `(scale, min)` for sub-block `j in 0..8` from GGML `Q4_K` / `Q5_K` 12-byte scales.
#[inline]
#[must_use]
pub fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

/// Decodes nested `Q4_K` sub-block effective `(scales[8], mins[8])` (`scale.nested.v1`).
pub fn decode_nested_kquant_scales_q4k(
    d: f32,
    dmin: f32,
    packed_12b: &[u8; 12],
) -> CoreResult<([f32; 8], [f32; 8])> {
    if !d.is_finite() || !dmin.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "scale.nested.v1",
            "non-finite Q4_K super-scale or dmin",
        ));
    }
    let mut scales = [0.0_f32; 8];
    let mut mins = [0.0_f32; 8];
    for j in 0..8 {
        let (sc, mn) = get_scale_min_k4(j, packed_12b);
        scales[j] = d * f32::from(sc);
        mins[j] = dmin * f32::from(mn);
    }
    Ok((scales, mins))
}

/// Decodes nested `Q6_K` sub-block effective scales (`scale.nested.v1`).
pub fn decode_nested_kquant_scales_q6k(d: f32, sub_scales: &[i8; 16]) -> CoreResult<[f32; 16]> {
    if !d.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "scale.nested.v1",
            "non-finite Q6_K super-scale",
        ));
    }
    let mut out = [0.0_f32; 16];
    for (dst, &sc) in out.iter_mut().zip(sub_scales.iter()) {
        *dst = d * f32::from(sc);
    }
    Ok(out)
}

/// Decodes GGML `block_nvfp4` unsigned `UE4M3 * 0.5` sub-block scale (`D05` / `Q51`).
///
/// Rejects invalid sign bit (`>= 0x80`) or `NaN` (`0x7F`) with [`QuantErrorCode::ScaleUnderflowOrNan`].
pub fn ue4m3_half_to_f32(byte: u8) -> CoreResult<f32> {
    if byte == 0x7F || (byte & 0x80) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "nvfp4.micro_scale.v1",
            format!("invalid GGML UE4M3 micro-scale byte 0x{byte:02x}"),
        ));
    }
    if byte == 0 {
        return Ok(0.0);
    }
    let exp = i32::from((byte >> 3) & 0x0F);
    let man = f32::from(byte & 0x07);
    let raw = if exp == 0 {
        man * 2.0_f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0_f32.powi(exp - 7)
    };
    Ok(raw * 0.5)
}

/// Decodes GGML type 40 `NVFP4` (`ggml.nvfp4.g64_ue4m3_v1`: `G=64`, `36 B` = 4 `UE4M3*0.5`
/// sub-block scales + 32B split-half doubled E2M1 nibbles) (`nvfp4.micro_scale.v1`, D05 / Q51).
pub fn decode_ggml_nvfp4_g64(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(raw.len(), num_elements, 64, 36, "decode_ggml_nvfp4_g64")?;
    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.as_chunks::<36>().0.iter().enumerate() {
        let d = &blk[0..4];
        let qs = &blk[4..36];
        let base = b * 64;
        for s in 0..4 {
            let scale = ue4m3_half_to_f32(d[s])?;
            let sub_base = base + s * 16;
            for j in 0..8 {
                let byte = qs[s * 8 + j];
                out[sub_base + j] =
                    f32::from(KVALUES_FP4_DOUBLED[usize::from(byte & 0x0f)]) * scale;
                out[sub_base + j + 8] =
                    f32::from(KVALUES_FP4_DOUBLED[usize::from(byte >> 4)]) * scale;
            }
        }
    }
    Ok(out)
}

/// Blackwell `tcgen05` NVFP4 tensor (`tv.nvfp4.g16_e4m3_global_v1`: `G=16` `E4M3FN` micro-scales
/// + tensor-level `FP32` global scale, `9 B` per 16 weights) (`nvfp4.micro_scale.v1`, D05 / Q51).
#[derive(Clone, Debug, PartialEq)]
pub struct BlackwellNvfp4Tensor {
    pub num_elements: usize,
    pub global_scale: f32,
    /// `9 B` per 16-element micro-block: `[s_e4m3: u8, nibbles: [u8; 8]]` (low nibble = even col `2j`).
    pub raw_blocks: Vec<u8>,
}

/// Encodes `values` (length divisible by 16) into `tv.nvfp4.g16_e4m3_global_v1`.
pub fn encode_blackwell_nvfp4_g16(values: &[f32]) -> CoreResult<BlackwellNvfp4Tensor> {
    if values.is_empty() || !values.len().is_multiple_of(16) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_blackwell_nvfp4_g16",
            "Blackwell NVFP4 requires positive length divisible by 16",
        ));
    }
    check_finite_slice(values, "encode_blackwell_nvfp4_g16")?;
    let tensor_amax = values.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let num_blocks = values.len() / 16;
    if tensor_amax == 0.0 {
        return Ok(BlackwellNvfp4Tensor {
            num_elements: values.len(),
            global_scale: 0.0,
            raw_blocks: vec![0_u8; num_blocks * 9],
        });
    }

    let global_scale = tensor_amax / (448.0_f32 * 6.0_f32);
    if !global_scale.is_finite() || global_scale <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "encode_blackwell_nvfp4_g16",
            "Blackwell NVFP4 global scale underflowed/overflowed",
        ));
    }
    let mut raw_blocks = Vec::with_capacity(num_blocks * 9);
    for blk in values.as_chunks::<16>().0 {
        let blk_amax = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        if blk_amax == 0.0 {
            raw_blocks.extend_from_slice(&[0_u8; 9]);
            continue;
        }
        let s_raw = (blk_amax / 6.0_f32) / global_scale;
        let s_byte = f32_to_fp8_e4m3_rne(s_raw, true);
        let s_eff = fp8_e4m3_to_f32(s_byte) * global_scale;
        if !s_eff.is_finite() || s_eff <= 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "encode_blackwell_nvfp4_g16",
                format!("Blackwell NVFP4 micro-scale underflowed for block max {blk_amax:e}"),
            ));
        }
        raw_blocks.push(s_byte);
        for pair in blk.as_chunks::<2>().0 {
            let n0 = f32_to_fp4_e2m1_rne(pair[0] / s_eff).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "encode_blackwell_nvfp4_g16",
                    "non-finite E2M1 quantization value",
                )
            })?;
            let n1 = f32_to_fp4_e2m1_rne(pair[1] / s_eff).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "encode_blackwell_nvfp4_g16",
                    "non-finite E2M1 quantization value",
                )
            })?;
            raw_blocks.push((n0 & 0x0f) | ((n1 & 0x0f) << 4));
        }
    }
    Ok(BlackwellNvfp4Tensor {
        num_elements: values.len(),
        global_scale,
        raw_blocks,
    })
}

/// Decodes raw `tv.nvfp4.g16_e4m3_global_v1` blocks (`9 B` / `16` elems) with tensor-level `global_scale`.
pub fn decode_blackwell_nvfp4_g16_raw(
    raw_blocks: &[u8],
    global_scale: f32,
    num_elements: usize,
) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(
        raw_blocks.len(),
        num_elements,
        16,
        9,
        "decode_blackwell_nvfp4_g16",
    )?;
    if !global_scale.is_finite() || global_scale.is_sign_negative() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "decode_blackwell_nvfp4_g16",
            format!("invalid Blackwell NVFP4 global_scale {global_scale}"),
        ));
    }
    let mut out = Vec::with_capacity(num_elements);
    for (b, blk) in raw_blocks.as_chunks::<9>().0.iter().enumerate() {
        let s_byte = blk[0];
        if s_byte == 0x7F || (s_byte & 0x80) != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "decode_blackwell_nvfp4_g16",
                format!("invalid Blackwell E4M3 micro-scale 0x{s_byte:02x} in block {b}"),
            ));
        }
        let s_eff = fp8_e4m3_to_f32(s_byte) * global_scale;
        if !s_eff.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "decode_blackwell_nvfp4_g16",
                "Blackwell NVFP4 effective scale overflowed f32",
            ));
        }
        for &byte in &blk[1..9] {
            out.push(fp4_e2m1_to_f32(byte & 0x0f) * s_eff);
            out.push(fp4_e2m1_to_f32(byte >> 4) * s_eff);
        }
    }
    Ok(out)
}

/// Decodes a [`BlackwellNvfp4Tensor`] to `Vec<f32>`.
pub fn decode_blackwell_nvfp4_g16(tensor: &BlackwellNvfp4Tensor) -> CoreResult<Vec<f32>> {
    decode_blackwell_nvfp4_g16_raw(&tensor.raw_blocks, tensor.global_scale, tensor.num_elements)
}

/// Standalone reference decoder for GGML `IQ2_S` (`ggml.iq2_s_v1`, type 22, Q56).
///
/// Wire layout (`82 B` per `256` elements = exact `2.5625 bpw`):
/// - `d: f16` (bytes `0..2`)
/// - `qs: [u8; 32]` (bytes `2..34`, low 8 bits of 32 10-bit `iq2s_grid` indices)
/// - `signs: [u8; 32]` (bytes `34..66`, 256 sign bits: bit `1` => `-1.0`, bit `0` => `+1.0`)
/// - `qh: [u8; 8]` (bytes `66..74`, high 2 bits of 4 grid indices per 32-element group)
/// - `scales: [u8; 8]` (bytes `74..82`, two 4-bit scales per 32-element group)
pub fn decode_iq2_s_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(raw.len(), num_elements, 256, 82, "decode_iq2_s_blocks")?;
    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.as_chunks::<82>().0 {
        let d = decode_finite_f16(blk[0], blk[1], "decode_iq2_s_blocks")?;
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];

        for ib32 in 0..8 {
            let db = [
                d * (0.5_f32 + f32::from(scales[ib32] & 0x0f)) * 0.25_f32,
                d * (0.5_f32 + f32::from(scales[ib32] >> 4)) * 0.25_f32,
            ];
            let qh_byte = qh[ib32];
            for l in 0..4 {
                let dl = db[l / 2];
                let idx_lo = usize::from(qs[ib32 * 4 + l]);
                let idx_hi = usize::from((qh_byte >> (2 * l)) & 0x03) << 8;
                let grid = iq2s_grid_bytes(idx_lo | idx_hi);
                let sign_byte = signs[ib32 * 4 + l];
                for (j, &g_val) in grid.iter().enumerate() {
                    let sign = if (sign_byte & (1_u8 << j)) != 0 {
                        -1.0_f32
                    } else {
                        1.0_f32
                    };
                    out.push(dl * f32::from(g_val) * sign);
                }
            }
        }
    }
    Ok(out)
}
