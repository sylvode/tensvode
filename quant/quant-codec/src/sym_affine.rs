//! LSB0 bit packing/unpacking (`bits.pack.v1`, `bits.unpack.v1`), block range validation
//! (`block.validate.v1`), symmetric integer quantization (`tv.sym_int{2,3,4,6,8}_v1`, Q09),
//! 1-bit sign base (`tv.bin1_v1`), and re-exports of separated affine codecs (`Q10`).

pub use crate::affine::{
    AffineBiasBlockTensor, AffineZpBlockTensor, decode_affine_bias, decode_affine_zp,
    decode_mlx_affine_u32, quantize_affine_bias, quantize_affine_zp,
    try_float_bias_to_exact_zero_point,
};

use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{
    FormatDescriptor, checked_group_code_bytes, checked_groups_per_row, checked_numel_u64,
};

/// Result of validating raw quantized storage against a canonical [`FormatDescriptor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedBlockRange {
    pub num_elements: u64,
    pub num_blocks: u64,
    pub expected_bytes: u64,
}

/// Validates `raw_bytes_len` and `logical_shape` against `desc.geometry` (`block.validate.v1`).
pub fn validate_block_storage(
    desc: &FormatDescriptor,
    raw_bytes_len: u64,
    logical_shape: &[u64],
) -> CoreResult<ValidatedBlockRange> {
    let num_elements = checked_numel_u64(logical_shape)?;
    let blk_elems = desc.geometry.block_elems;
    let blk_bytes = desc.geometry.block_bytes;
    if blk_elems == 0 || blk_bytes == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "block.validate.v1",
            format!("invalid zero block geometry on format `{}`", desc.key.id),
        ));
    }
    if !num_elements.is_multiple_of(blk_elems) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "block.validate.v1",
            format!(
                "element count {num_elements} is not divisible by block_elems {blk_elems} for `{}`",
                desc.key.id
            ),
        ));
    }
    let num_blocks = num_elements / blk_elems;
    let expected_bytes = num_blocks.checked_mul(blk_bytes).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "block.validate.v1",
            "block byte count u64 overflow",
        )
    })?;
    if raw_bytes_len != expected_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "block.validate.v1",
            format!(
                "raw byte length {raw_bytes_len} != expected {expected_bytes} for `{}`",
                desc.key.id
            ),
        ));
    }
    Ok(ValidatedBlockRange {
        num_elements,
        num_blocks,
        expected_bytes,
    })
}

/// Packs unsigned `bits`-wide integer codes into a compact LSB0 byte stream (`bits.pack.v1`).
///
/// Unused trailing bits in the final byte are strictly zero-padded.
pub fn bits_pack_lsb0(codes: &[u32], bits: u8) -> CoreResult<Vec<u8>> {
    if bits == 0 || bits > 32 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "bits.pack.v1",
            format!("bit width {bits} outside 1..=32"),
        ));
    }
    let mask: u32 = if bits == 32 {
        u32::MAX
    } else {
        (1_u32 << bits) - 1
    };
    let total_bits = codes.len().checked_mul(usize::from(bits)).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "bits.pack.v1",
            "packed bit count overflow",
        )
    })?;
    let mut out = Vec::with_capacity(total_bits.div_ceil(8));
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    let b = u32::from(bits);
    for (idx, &code) in codes.iter().enumerate() {
        if code > mask {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "bits.pack.v1",
                format!("code[{idx}] = 0x{code:x} exceeds {bits}-bit mask 0x{mask:x}"),
            ));
        }
        acc |= u64::from(code) << acc_bits;
        acc_bits += b;
        while acc_bits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if acc_bits > 0 {
        out.push((acc & 0xFF) as u8);
    }
    Ok(out)
}

/// Unpacks `count` unsigned `bits`-wide integer codes from a compact LSB0 byte stream (`bits.unpack.v1`).
///
/// Any non-zero trailing padding bits in the final byte are rejected with
/// [`QuantErrorCode::BlockGeometry`] (exit 52).
pub fn bits_unpack_lsb0(bytes: &[u8], count: usize, bits: u8) -> CoreResult<Vec<u32>> {
    if bits == 0 || bits > 32 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "bits.unpack.v1",
            format!("bit width {bits} outside 1..=32"),
        ));
    }
    let total_bits = count.checked_mul(usize::from(bits)).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "bits.unpack.v1",
            "unpacked bit count overflow",
        )
    })?;
    let expected_bytes = total_bits.div_ceil(8);
    if bytes.len() != expected_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "bits.unpack.v1",
            format!(
                "packed byte length {} != expected {} for count={count}, bits={bits}",
                bytes.len(),
                expected_bytes
            ),
        ));
    }
    let rem_bits = total_bits % 8;
    if rem_bits != 0
        && let Some(&last) = bytes.last()
    {
        let tail_mask = !((1_u8 << rem_bits) - 1);
        if (last & tail_mask) != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "bits.unpack.v1",
                format!("dirty non-zero tail padding bits in final byte 0x{last:02x}"),
            ));
        }
    }

    let mask: u64 = if bits == 32 {
        u64::from(u32::MAX)
    } else {
        (1_u64 << bits) - 1
    };
    let b = u32::from(bits);
    let mut out = Vec::with_capacity(count);
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    let mut byte_idx = 0_usize;
    for _ in 0..count {
        while acc_bits < b {
            acc |= u64::from(bytes[byte_idx]) << acc_bits;
            byte_idx += 1;
            acc_bits += 8;
        }
        out.push((acc & mask) as u32);
        acc >>= b;
        acc_bits -= b;
    }
    Ok(out)
}

fn validate_sym_bits(bits: u8, context: &'static str) -> CoreResult<i32> {
    if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!("symmetric integer bits must be in {{2, 3, 4, 6, 8}}, got {bits}"),
        ));
    }
    Ok((1_i32 << (bits - 1)) - 1)
}

pub(crate) fn validate_positive_or_zero_f16_scale(
    scale_bits: u16,
    context: &'static str,
) -> CoreResult<f32> {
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

/// Encoded canonical symmetric integer tensor (`tv.sym_int{2,3,4,6,8}_v1`, Q09 / D07).
///
/// Uses symmetric range `[-m, m]` where `m = 2^(b-1) - 1`, reserving two's-complement `-2^(b-1)`
/// as an illegal sentinel, with store-then-read FP16 per-group scales and LSB0 group packing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymIntBlockTensor {
    pub bits: u8,
    pub group_size: usize,
    pub num_elements: usize,
    /// Little-endian FP16 scales (`2` bytes per group).
    pub scales_f16_le: Vec<u8>,
    /// Packed LSB0 two's-complement codes (`ceil(group_size * bits / 8)` bytes per group).
    pub packed_codes: Vec<u8>,
}

/// Quantizes `values` into `tv.sym_int{2,3,4,6,8}_v1` (`weight.quantize.v1`, Q09).
pub fn quantize_sym_int(
    values: &[f32],
    bits: u8,
    group_size: usize,
) -> CoreResult<SymIntBlockTensor> {
    let m = validate_sym_bits(bits, "weight.quantize.v1")?;
    if values.is_empty() || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "weight.quantize.v1",
            "values and group_size must be non-empty",
        ));
    }
    let num_groups = checked_groups_per_row(values.len() as u64, group_size as u64)? as usize;
    let group_code_bytes = checked_group_code_bytes(group_size as u64, u64::from(bits))? as usize;
    let mask = (1_u32 << bits) - 1;
    let m_f32 = m as f32;

    let mut scales_f16_le = Vec::with_capacity(num_groups * 2);
    let mut packed_codes = Vec::with_capacity(num_groups * group_code_bytes);
    let mut group_codes = vec![0_u32; group_size];

    for chunk in values.chunks(group_size) {
        let mut max_abs = 0.0_f32;
        for &v in chunk {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "weight.quantize.v1",
                    "non-finite input rejected during symmetric quantization",
                ));
            }
            max_abs = max_abs.max(v.abs());
        }

        let (scale_f16, scale_eff) = if max_abs == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            let s_raw = max_abs / m_f32;
            let s_f16 = f32_to_f16(s_raw);
            let s_eff = validate_positive_or_zero_f16_scale(s_f16, "weight.quantize.v1")?;
            if s_eff == 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "weight.quantize.v1",
                    format!("non-zero group scale {s_raw:e} underflowed FP16 to 0"),
                ));
            }
            (s_f16, s_eff)
        };
        scales_f16_le.extend_from_slice(&scale_f16.to_le_bytes());

        group_codes.fill(0);
        if scale_eff > 0.0 {
            for (dst, &v) in group_codes.iter_mut().zip(chunk.iter()) {
                let q = (v / scale_eff).round_ties_even().clamp(-m_f32, m_f32) as i32;
                *dst = (q as u32) & mask;
            }
        }
        packed_codes.extend_from_slice(&bits_pack_lsb0(&group_codes, bits)?);
    }

    Ok(SymIntBlockTensor {
        bits,
        group_size,
        num_elements: values.len(),
        scales_f16_le,
        packed_codes,
    })
}

/// Dequantizes a [`SymIntBlockTensor`] back to `Vec<f32>` (`weight.dequantize.v1`, Q09).
pub fn dequantize_sym_int(tensor: &SymIntBlockTensor) -> CoreResult<Vec<f32>> {
    let _m = validate_sym_bits(tensor.bits, "weight.dequantize.v1")?;
    if tensor.num_elements == 0 || tensor.group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "weight.dequantize.v1",
            "num_elements and group_size must be non-zero",
        ));
    }
    let num_groups =
        checked_groups_per_row(tensor.num_elements as u64, tensor.group_size as u64)? as usize;
    let group_code_bytes =
        checked_group_code_bytes(tensor.group_size as u64, u64::from(tensor.bits))? as usize;

    if tensor.scales_f16_le.len() != num_groups * 2 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "weight.dequantize.v1",
            format!(
                "scales byte length {} != expected {}",
                tensor.scales_f16_le.len(),
                num_groups * 2
            ),
        ));
    }
    let expected_code_bytes = num_groups.checked_mul(group_code_bytes).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "weight.dequantize.v1",
            "code byte length overflow",
        )
    })?;
    if tensor.packed_codes.len() != expected_code_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "weight.dequantize.v1",
            format!(
                "packed_codes byte length {} != expected {}",
                tensor.packed_codes.len(),
                expected_code_bytes
            ),
        ));
    }

    let sign_bit = 1_u32 << (tensor.bits - 1);
    let modulus = 1_i32 << tensor.bits;
    let mut out = Vec::with_capacity(tensor.num_elements);

    for g in 0..num_groups {
        let s_bits =
            u16::from_le_bytes([tensor.scales_f16_le[g * 2], tensor.scales_f16_le[g * 2 + 1]]);
        let scale = validate_positive_or_zero_f16_scale(s_bits, "weight.dequantize.v1")?;
        let raw_group = &tensor.packed_codes[g * group_code_bytes..(g + 1) * group_code_bytes];
        let codes = bits_unpack_lsb0(raw_group, tensor.group_size, tensor.bits)?;

        let valid_len = (tensor.num_elements - g * tensor.group_size).min(tensor.group_size);
        for (pos, &code) in codes.iter().enumerate() {
            if code == sign_bit {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "weight.dequantize.v1",
                    format!("reserved symmetric min code 0x{code:x} at group {g} pos {pos}"),
                ));
            }
            if pos >= valid_len {
                if code != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "weight.dequantize.v1",
                        format!("dirty non-zero tail element 0x{code:x} at group {g} pos {pos}"),
                    ));
                }
                continue;
            }
            let signed = if (code & sign_bit) != 0 {
                (code as i32) - modulus
            } else {
                code as i32
            };
            out.push((signed as f32) * scale);
        }
    }

    Ok(out)
}

/// Encoded 1-bit sign base tensor (`tv.bin1_v1`, Q09):
/// - Per-group FP16 scale = `FP16(FP32(sum(|x|) / valid_count))`
/// - Bit `1` encodes `-s` (strictly negative input), bit `0` encodes `+s` (non-negative input).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bin1BlockTensor {
    pub group_size: usize,
    pub num_elements: usize,
    /// Little-endian FP16 scales (`2` bytes per group).
    pub scales_f16_le: Vec<u8>,
    /// Packed LSB0 sign bits (`ceil(group_size / 8)` bytes per group).
    pub packed_bits: Vec<u8>,
}

/// Quantizes `values` into `tv.bin1_v1`.
pub fn quantize_bin1(values: &[f32], group_size: usize) -> CoreResult<Bin1BlockTensor> {
    if values.is_empty() || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quantize_bin1",
            "values and group_size must be non-empty",
        ));
    }
    let num_groups = checked_groups_per_row(values.len() as u64, group_size as u64)? as usize;
    let group_code_bytes = checked_group_code_bytes(group_size as u64, 1)? as usize;

    let mut scales_f16_le = Vec::with_capacity(num_groups * 2);
    let mut packed_bits = Vec::with_capacity(num_groups * group_code_bytes);
    let mut group_codes = vec![0_u32; group_size];

    for chunk in values.chunks(group_size) {
        let mut sum_abs = 0.0_f32;
        for &v in chunk {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "quantize_bin1",
                    "non-finite input rejected during bin1 quantization",
                ));
            }
            sum_abs += v.abs();
        }
        let scale_f16 = if sum_abs == 0.0 {
            0x0000_u16
        } else {
            let mean_abs = sum_abs / (chunk.len() as f32);
            let s_f16 = f32_to_f16(mean_abs);
            let s_eff = validate_positive_or_zero_f16_scale(s_f16, "quantize_bin1")?;
            if s_eff == 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "quantize_bin1",
                    format!("non-zero bin1 scale {mean_abs:e} underflowed FP16 to 0"),
                ));
            }
            s_f16
        };
        scales_f16_le.extend_from_slice(&scale_f16.to_le_bytes());

        group_codes.fill(0);
        for (dst, &v) in group_codes.iter_mut().zip(chunk.iter()) {
            *dst = u32::from(v < 0.0);
        }
        packed_bits.extend_from_slice(&bits_pack_lsb0(&group_codes, 1)?);
    }

    Ok(Bin1BlockTensor {
        group_size,
        num_elements: values.len(),
        scales_f16_le,
        packed_bits,
    })
}

/// Decodes a `tv.bin1_v1` tensor (`bit 1 -> -s`, `bit 0 -> +s`).
pub fn decode_bin1(tensor: &Bin1BlockTensor) -> CoreResult<Vec<f32>> {
    if tensor.num_elements == 0 || tensor.group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_bin1",
            "num_elements and group_size must be non-zero",
        ));
    }
    let num_groups =
        checked_groups_per_row(tensor.num_elements as u64, tensor.group_size as u64)? as usize;
    let group_code_bytes = checked_group_code_bytes(tensor.group_size as u64, 1)? as usize;
    if tensor.scales_f16_le.len() != num_groups * 2
        || tensor.packed_bits.len() != num_groups * group_code_bytes
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_bin1",
            "bin1 buffer length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(tensor.num_elements);
    for g in 0..num_groups {
        let s_bits =
            u16::from_le_bytes([tensor.scales_f16_le[g * 2], tensor.scales_f16_le[g * 2 + 1]]);
        let scale = validate_positive_or_zero_f16_scale(s_bits, "decode_bin1")?;
        let raw_group = &tensor.packed_bits[g * group_code_bytes..(g + 1) * group_code_bytes];
        let bits = bits_unpack_lsb0(raw_group, tensor.group_size, 1)?;
        let valid_len = (tensor.num_elements - g * tensor.group_size).min(tensor.group_size);
        for (pos, &b) in bits.iter().enumerate() {
            if pos >= valid_len {
                if b != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "decode_bin1",
                        format!("dirty tail sign bit at group {g} pos {pos}"),
                    ));
                }
                continue;
            }
            out.push(if b != 0 { -scale } else { scale });
        }
    }
    Ok(out)
}
