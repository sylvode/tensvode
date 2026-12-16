//! Separated affine integer zero-point (`tv.affine_zp_v1`), affine float-bias
//! (`tv.affine_bias_v1`), and MLX `U32` affine (`mlx.affine{4,8}_v1`, `affine.decode.v1`, Q10).

use crate::sym_affine::{bits_pack_lsb0, bits_unpack_lsb0, validate_positive_or_zero_f16_scale};
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::{checked_group_code_bytes, checked_groups_per_row};

/// Encoded affine integer-zero-point tensor (`tv.affine_zp_v1`): `x_hat = s * (u - z)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineZpBlockTensor {
    pub bits: u8,
    pub group_size: usize,
    pub num_elements: usize,
    /// Little-endian FP16 scales (`2` bytes per group).
    pub scales_f16_le: Vec<u8>,
    /// Unsigned integer zero-point `z in 0..=(2^b - 1)` per group.
    pub zero_points: Vec<u8>,
    /// Packed LSB0 unsigned codes (`ceil(group_size * bits / 8)` bytes per group).
    pub packed_codes: Vec<u8>,
}

/// Quantizes `values` into `tv.affine_zp_v1` (`x_hat = s * (u - z)`).
pub fn quantize_affine_zp(
    values: &[f32],
    bits: u8,
    group_size: usize,
) -> CoreResult<AffineZpBlockTensor> {
    if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quantize_affine_zp",
            format!("affine_zp bits must be in {{2, 3, 4, 6, 8}}, got {bits}"),
        ));
    }
    if values.is_empty() || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quantize_affine_zp",
            "values and group_size must be non-empty",
        ));
    }
    let num_groups = checked_groups_per_row(values.len() as u64, group_size as u64)? as usize;
    let group_code_bytes = checked_group_code_bytes(group_size as u64, u64::from(bits))? as usize;
    let qmax = (1_u32 << bits) - 1;
    let qmax_f32 = qmax as f32;

    let mut scales_f16_le = Vec::with_capacity(num_groups * 2);
    let mut zero_points = Vec::with_capacity(num_groups);
    let mut packed_codes = Vec::with_capacity(num_groups * group_code_bytes);
    let mut group_codes = vec![0_u32; group_size];

    for chunk in values.chunks(group_size) {
        let mut rmin = 0.0_f32;
        let mut rmax = 0.0_f32;
        for &v in chunk {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "quantize_affine_zp",
                    "non-finite input rejected during affine_zp quantization",
                ));
            }
            rmin = rmin.min(v);
            rmax = rmax.max(v);
        }

        let span = rmax - rmin;
        let (scale_f16, scale_eff, zp) = if span == 0.0 {
            (0x0000_u16, 0.0_f32, 0_u8)
        } else {
            let s_raw = span / qmax_f32;
            let s_f16 = f32_to_f16(s_raw);
            let s_eff = validate_positive_or_zero_f16_scale(s_f16, "quantize_affine_zp")?;
            if s_eff == 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "quantize_affine_zp",
                    format!("non-zero affine_zp scale {s_raw:e} underflowed FP16 to 0"),
                ));
            }
            let z = (-rmin / s_eff).round_ties_even().clamp(0.0, qmax_f32) as u8;
            (s_f16, s_eff, z)
        };

        scales_f16_le.extend_from_slice(&scale_f16.to_le_bytes());
        zero_points.push(zp);
        group_codes.fill(0);
        if scale_eff > 0.0 {
            let z_f32 = f32::from(zp);
            for (dst, &v) in group_codes.iter_mut().zip(chunk.iter()) {
                let u = (v / scale_eff + z_f32)
                    .round_ties_even()
                    .clamp(0.0, qmax_f32) as u32;
                *dst = u;
            }
        }
        packed_codes.extend_from_slice(&bits_pack_lsb0(&group_codes, bits)?);
    }

    Ok(AffineZpBlockTensor {
        bits,
        group_size,
        num_elements: values.len(),
        scales_f16_le,
        zero_points,
        packed_codes,
    })
}

/// Decodes a `tv.affine_zp_v1` tensor via `s * (u - z)`.
pub fn decode_affine_zp(tensor: &AffineZpBlockTensor) -> CoreResult<Vec<f32>> {
    if !matches!(tensor.bits, 2 | 3 | 4 | 6 | 8) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            format!(
                "affine_zp bits must be in {{2, 3, 4, 6, 8}}, got {}",
                tensor.bits
            ),
        ));
    }
    if tensor.num_elements == 0 || tensor.group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            "num_elements and group_size must be non-zero",
        ));
    }
    let num_groups =
        checked_groups_per_row(tensor.num_elements as u64, tensor.group_size as u64)? as usize;
    let group_code_bytes =
        checked_group_code_bytes(tensor.group_size as u64, u64::from(tensor.bits))? as usize;
    let qmax = ((1_u32 << tensor.bits) - 1) as u8;

    if tensor.scales_f16_le.len() != num_groups * 2
        || tensor.zero_points.len() != num_groups
        || tensor.packed_codes.len() != num_groups * group_code_bytes
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            "affine_zp buffer length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(tensor.num_elements);
    for g in 0..num_groups {
        let s_bits =
            u16::from_le_bytes([tensor.scales_f16_le[g * 2], tensor.scales_f16_le[g * 2 + 1]]);
        let scale = validate_positive_or_zero_f16_scale(s_bits, "affine.decode.v1")?;
        let z = tensor.zero_points[g];
        if z > qmax {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "affine.decode.v1",
                format!("zero_point {z} exceeds qmax {qmax} at group {g}"),
            ));
        }
        let raw_group = &tensor.packed_codes[g * group_code_bytes..(g + 1) * group_code_bytes];
        let codes = bits_unpack_lsb0(raw_group, tensor.group_size, tensor.bits)?;
        let valid_len = (tensor.num_elements - g * tensor.group_size).min(tensor.group_size);
        let z_f32 = f32::from(z);
        for (pos, &u) in codes.iter().enumerate() {
            if pos >= valid_len {
                if u != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "affine.decode.v1",
                        format!("dirty tail code {u} in affine_zp group {g} pos {pos}"),
                    ));
                }
                continue;
            }
            out.push(scale * ((u as f32) - z_f32));
        }
    }
    Ok(out)
}

/// Encoded affine float-bias tensor (`tv.affine_bias_v1` / MLX): `x_hat = s * u + a`.
///
/// Strictly separated from [`AffineZpBlockTensor`]; never coerces floating-point bias `a` into
/// an integer zero-point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineBiasBlockTensor {
    pub bits: u8,
    pub group_size: usize,
    pub num_elements: usize,
    /// Little-endian FP16 scales (`2` bytes per group).
    pub scales_f16_le: Vec<u8>,
    /// Little-endian FP16 float biases `a` (`2` bytes per group).
    pub biases_f16_le: Vec<u8>,
    /// Packed LSB0 unsigned codes (`ceil(group_size * bits / 8)` bytes per group).
    pub packed_codes: Vec<u8>,
}

/// Quantizes `values` into `tv.affine_bias_v1` (`x_hat = s * u + a`).
pub fn quantize_affine_bias(
    values: &[f32],
    bits: u8,
    group_size: usize,
) -> CoreResult<AffineBiasBlockTensor> {
    if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quantize_affine_bias",
            format!("affine_bias bits must be in {{2, 3, 4, 6, 8}}, got {bits}"),
        ));
    }
    if values.is_empty() || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quantize_affine_bias",
            "values and group_size must be non-empty",
        ));
    }
    let num_groups = checked_groups_per_row(values.len() as u64, group_size as u64)? as usize;
    let group_code_bytes = checked_group_code_bytes(group_size as u64, u64::from(bits))? as usize;
    let qmax = (1_u32 << bits) - 1;
    let qmax_f32 = qmax as f32;

    let mut scales_f16_le = Vec::with_capacity(num_groups * 2);
    let mut biases_f16_le = Vec::with_capacity(num_groups * 2);
    let mut packed_codes = Vec::with_capacity(num_groups * group_code_bytes);
    let mut group_codes = vec![0_u32; group_size];

    for chunk in values.chunks(group_size) {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in chunk {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "quantize_affine_bias",
                    "non-finite input rejected during affine_bias quantization",
                ));
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }

        let bias_f16 = f32_to_f16(if min_v == 0.0 { 0.0 } else { min_v });
        let bias_eff = f16_to_f32(bias_f16);
        if !bias_eff.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "quantize_affine_bias",
                "affine bias overflowed FP16",
            ));
        }

        let span = (max_v - bias_eff).max(0.0);
        let (scale_f16, scale_eff) = if span == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            let s_raw = span / qmax_f32;
            let s_f16 = f32_to_f16(s_raw);
            let s_eff = validate_positive_or_zero_f16_scale(s_f16, "quantize_affine_bias")?;
            if s_eff == 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "quantize_affine_bias",
                    format!("non-zero affine_bias scale {s_raw:e} underflowed FP16 to 0"),
                ));
            }
            (s_f16, s_eff)
        };

        scales_f16_le.extend_from_slice(&scale_f16.to_le_bytes());
        biases_f16_le.extend_from_slice(&bias_f16.to_le_bytes());
        group_codes.fill(0);
        if scale_eff > 0.0 {
            for (dst, &v) in group_codes.iter_mut().zip(chunk.iter()) {
                let u = ((v - bias_eff) / scale_eff)
                    .round_ties_even()
                    .clamp(0.0, qmax_f32) as u32;
                *dst = u;
            }
        }
        packed_codes.extend_from_slice(&bits_pack_lsb0(&group_codes, bits)?);
    }

    Ok(AffineBiasBlockTensor {
        bits,
        group_size,
        num_elements: values.len(),
        scales_f16_le,
        biases_f16_le,
        packed_codes,
    })
}

/// Decodes a `tv.affine_bias_v1` tensor via `s * u + a` (`affine.decode.v1`).
pub fn decode_affine_bias(tensor: &AffineBiasBlockTensor) -> CoreResult<Vec<f32>> {
    if !matches!(tensor.bits, 2 | 3 | 4 | 6 | 8) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            format!(
                "affine_bias bits must be in {{2, 3, 4, 6, 8}}, got {}",
                tensor.bits
            ),
        ));
    }
    if tensor.num_elements == 0 || tensor.group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            "num_elements and group_size must be non-zero",
        ));
    }
    let num_groups =
        checked_groups_per_row(tensor.num_elements as u64, tensor.group_size as u64)? as usize;
    let group_code_bytes =
        checked_group_code_bytes(tensor.group_size as u64, u64::from(tensor.bits))? as usize;

    if tensor.scales_f16_le.len() != num_groups * 2
        || tensor.biases_f16_le.len() != num_groups * 2
        || tensor.packed_codes.len() != num_groups * group_code_bytes
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            "affine_bias buffer length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(tensor.num_elements);
    for g in 0..num_groups {
        let s_bits =
            u16::from_le_bytes([tensor.scales_f16_le[g * 2], tensor.scales_f16_le[g * 2 + 1]]);
        let scale = validate_positive_or_zero_f16_scale(s_bits, "affine.decode.v1")?;
        let b_bits =
            u16::from_le_bytes([tensor.biases_f16_le[g * 2], tensor.biases_f16_le[g * 2 + 1]]);
        let bias = f16_to_f32(b_bits);
        if !bias.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "affine.decode.v1",
                format!("non-finite affine bias FP16 bits 0x{b_bits:04x}"),
            ));
        }

        let raw_group = &tensor.packed_codes[g * group_code_bytes..(g + 1) * group_code_bytes];
        let codes = bits_unpack_lsb0(raw_group, tensor.group_size, tensor.bits)?;
        let valid_len = (tensor.num_elements - g * tensor.group_size).min(tensor.group_size);
        for (pos, &u) in codes.iter().enumerate() {
            if pos >= valid_len {
                if u != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "affine.decode.v1",
                        format!("dirty tail code {u} in affine_bias group {g} pos {pos}"),
                    ));
                }
                continue;
            }
            out.push(scale * (u as f32) + bias);
        }
    }
    Ok(out)
}

/// Decodes MLX `U32`-packed affine float-bias weights (`mlx.affine4_v1` / `mlx.affine8_v1`)
/// directly via `s * u + a` without converting float biases to integer zero-points (`Q10`).
pub fn decode_mlx_affine_u32(
    packed_u32: &[u32],
    scales: &[f32],
    biases: &[f32],
    bits: u8,
    group_size: usize,
) -> CoreResult<Vec<f32>> {
    if !matches!(bits, 4 | 8) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            format!("MLX affine bits must be 4 or 8, got {bits}"),
        ));
    }
    if !matches!(group_size, 32 | 64 | 128) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            format!("MLX affine group_size must be 32, 64, or 128, got {group_size}"),
        ));
    }
    let elems_per_word = 32 / usize::from(bits);
    let num_elements = packed_u32
        .len()
        .checked_mul(elems_per_word)
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "affine.decode.v1",
                "MLX element count overflow",
            )
        })?;
    if num_elements == 0 || !num_elements.is_multiple_of(group_size) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            "MLX element count must be a positive multiple of group_size",
        ));
    }
    let num_groups = num_elements / group_size;
    if scales.len() != num_groups || biases.len() != num_groups {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "affine.decode.v1",
            format!(
                "MLX scales ({}) / biases ({}) count != expected groups ({num_groups})",
                scales.len(),
                biases.len()
            ),
        ));
    }

    let words_per_group = group_size / elems_per_word;
    let mask = (1_u32 << bits) - 1;
    let mut out = Vec::with_capacity(num_elements);
    for g in 0..num_groups {
        let s = scales[g];
        let a = biases[g];
        if !s.is_finite() || s.is_sign_negative() || !a.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "affine.decode.v1",
                format!("invalid MLX scale ({s}) or bias ({a}) at group {g}"),
            ));
        }
        for &word in &packed_u32[g * words_per_group..(g + 1) * words_per_group] {
            for k in 0..elems_per_word {
                let u = (word >> (k * usize::from(bits))) & mask;
                out.push(s * (u as f32) + a);
            }
        }
    }
    Ok(out)
}

/// Checks whether a float-bias pair `(scale, bias)` can be converted losslessly into an integer
/// zero-point `z in 0..=(2^bits - 1)` without rounding drift (`Q10`).
///
/// Rejects non-exact float-bias-to-integer-zero-point coercion with
/// [`QuantErrorCode::LossyNotAuthorized`] (exit 59).
pub fn try_float_bias_to_exact_zero_point(scale: f32, bias: f32, bits: u8) -> CoreResult<u8> {
    if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "try_float_bias_to_exact_zero_point",
            format!("invalid bit width {bits}"),
        ));
    }
    if !scale.is_finite() || scale <= 0.0 || !bias.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "try_float_bias_to_exact_zero_point",
            "scale must be positive finite and bias must be finite",
        ));
    }
    let qmax = (1_u32 << bits) - 1;
    let z_f = -bias / scale;
    let z_round = z_f.round_ties_even();
    if z_round < 0.0 || z_round > (qmax as f32) || (z_f - z_round).abs() > 1e-6 {
        return Err(CoreError::quant(
            QuantErrorCode::LossyNotAuthorized,
            "try_float_bias_to_exact_zero_point",
            format!(
                "refusing lossy coercion of float bias {bias} (scale {scale}) to integer zero-point"
            ),
        ));
    }
    Ok(z_round as u8)
}
