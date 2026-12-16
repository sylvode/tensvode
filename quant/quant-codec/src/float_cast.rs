//! Exact single-step bit-level floating-point conversions (`float.cast.v1`, Q06)
//! and DeepSeek dynamic power-of-two FP8 activation quantization (`UE8M0`).

use tensvode_core_dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne,
    f32_to_fp8_e5m2, f32_to_ue8m0_ceil_pow2, fp4_e2m1_to_f32, fp8_e4m3_to_f32, fp8_e5m2_to_f32,
    ue8m0_to_f32,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// Canonical floating-point wire formats supported by `float.cast.v1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatFormat {
    Fp32,
    Fp16,
    Bf16,
    Fp8E4M3FnSat,
    Fp8E4M3FnNoSat,
    Fp8E5M2,
    Ue8m0,
    Fp4E2M1,
}

impl FloatFormat {
    /// Bit width of an encoded scalar in this format.
    #[must_use]
    pub const fn bit_width(self) -> u8 {
        match self {
            Self::Fp32 => 32,
            Self::Fp16 | Self::Bf16 => 16,
            Self::Fp8E4M3FnSat | Self::Fp8E4M3FnNoSat | Self::Fp8E5M2 | Self::Ue8m0 => 8,
            Self::Fp4E2M1 => 4,
        }
    }

    /// Bit mask covering all legal raw bit positions for this format.
    #[must_use]
    pub const fn max_raw_bits(self) -> u32 {
        match self {
            Self::Fp32 => u32::MAX,
            Self::Fp16 | Self::Bf16 => 0xFFFF,
            Self::Fp8E4M3FnSat | Self::Fp8E4M3FnNoSat | Self::Fp8E5M2 | Self::Ue8m0 => 0xFF,
            Self::Fp4E2M1 => 0x0F,
        }
    }
}

/// Validation policy for special values (`NaN` / `±Inf`) during `float.cast.v1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CastPolicy {
    /// Follows IEEE-754 / OCP special-value rules for formats that encode them, while still
    /// rejecting `UE8M0 0xFF` / non-positive `UE8M0` and non-finite `FP4 E2M1`.
    Standard,
    /// Rejects any `NaN` or `±Inf` input or decoded/overflowed output with
    /// [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
    StrictFinite,
}

/// Converts an `f32` value into raw encoded bits of `dst` using single-step bit-level RNE.
///
/// Always rejects non-positive/non-finite/out-of-range inputs for [`FloatFormat::Ue8m0`] and
/// non-finite inputs for [`FloatFormat::Fp4E2M1`] with [`QuantErrorCode::ScaleUnderflowOrNan`].
pub fn cast_f32_to_bits(val: f32, dst: FloatFormat) -> CoreResult<u32> {
    cast_f32_to_bits_with_policy(val, dst, CastPolicy::Standard)
}

/// Strict finite-only variant of [`cast_f32_to_bits`], rejecting any `NaN`/`±Inf` input or
/// non-finite encoded output with [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
pub fn cast_f32_to_bits_strict(val: f32, dst: FloatFormat) -> CoreResult<u32> {
    cast_f32_to_bits_with_policy(val, dst, CastPolicy::StrictFinite)
}

/// Converts an `f32` value into raw bits of `dst` under an explicit [`CastPolicy`].
pub fn cast_f32_to_bits_with_policy(
    val: f32,
    dst: FloatFormat,
    policy: CastPolicy,
) -> CoreResult<u32> {
    if policy == CastPolicy::StrictFinite && !val.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "float.cast.v1",
            format!("strict finite cast rejected non-finite f32 input for {dst:?}"),
        ));
    }

    let bits = match dst {
        FloatFormat::Fp32 => val.to_bits(),
        FloatFormat::Fp16 => u32::from(f32_to_f16(val)),
        FloatFormat::Bf16 => u32::from(f32_to_bf16(val)),
        FloatFormat::Fp8E4M3FnSat => u32::from(f32_to_fp8_e4m3_rne(val, true)),
        FloatFormat::Fp8E4M3FnNoSat => u32::from(f32_to_fp8_e4m3_rne(val, false)),
        FloatFormat::Fp8E5M2 => u32::from(f32_to_fp8_e5m2(val)),
        FloatFormat::Ue8m0 => {
            let u = f32_to_ue8m0_ceil_pow2(val).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "float.cast.v1",
                    format!("UE8M0 requires positive finite value in 2^-127..=2^127, got {val}"),
                )
            })?;
            u32::from(u)
        }
        FloatFormat::Fp4E2M1 => {
            let nib = f32_to_fp4_e2m1_rne(val).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "float.cast.v1",
                    "FP4 E2M1 does not encode NaN or Inf",
                )
            })?;
            u32::from(nib)
        }
    };

    if policy == CastPolicy::StrictFinite {
        let roundtrip = cast_bits_to_f32_with_policy(bits, dst, CastPolicy::Standard)?;
        if !roundtrip.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "float.cast.v1",
                format!("strict finite cast overflowed to non-finite {dst:?} bits 0x{bits:x}"),
            ));
        }
    }

    Ok(bits)
}

/// Decodes raw encoded bits of `src` into an `f32` value.
///
/// Rejects bits outside `src.max_raw_bits()` with [`QuantErrorCode::BlockGeometry`] (exit 52)
/// and always rejects `UE8M0 0xFF` with [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
pub fn cast_bits_to_f32(bits: u32, src: FloatFormat) -> CoreResult<f32> {
    cast_bits_to_f32_with_policy(bits, src, CastPolicy::Standard)
}

/// Strict finite-only variant of [`cast_bits_to_f32`], rejecting any decoded `NaN`/`±Inf` with
/// [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
pub fn cast_bits_to_f32_strict(bits: u32, src: FloatFormat) -> CoreResult<f32> {
    cast_bits_to_f32_with_policy(bits, src, CastPolicy::StrictFinite)
}

/// Decodes raw encoded bits of `src` into `f32` under an explicit [`CastPolicy`].
pub fn cast_bits_to_f32_with_policy(
    bits: u32,
    src: FloatFormat,
    policy: CastPolicy,
) -> CoreResult<f32> {
    if bits > src.max_raw_bits() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "float.cast.v1",
            format!(
                "raw bits 0x{bits:x} exceed {}-bit width of {src:?}",
                src.bit_width()
            ),
        ));
    }

    let val = match src {
        FloatFormat::Fp32 => f32::from_bits(bits),
        FloatFormat::Fp16 => f16_to_f32(bits as u16),
        FloatFormat::Bf16 => bf16_to_f32(bits as u16),
        FloatFormat::Fp8E4M3FnSat | FloatFormat::Fp8E4M3FnNoSat => fp8_e4m3_to_f32(bits as u8),
        FloatFormat::Fp8E5M2 => fp8_e5m2_to_f32(bits as u8),
        FloatFormat::Ue8m0 => {
            let b = bits as u8;
            if b == 0xFF {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "float.cast.v1",
                    "UE8M0 scale byte 0xFF encodes NaN and is forbidden",
                ));
            }
            ue8m0_to_f32(b)
        }
        FloatFormat::Fp4E2M1 => fp4_e2m1_to_f32(bits as u8),
    };

    if policy == CastPolicy::StrictFinite && !val.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "float.cast.v1",
            format!("strict finite decode rejected non-finite {src:?} bits 0x{bits:x}"),
        ));
    }

    Ok(val)
}

/// Batch converts a slice of raw bits in `src` format into raw bits in `dst` format.
pub fn float_cast_slice(
    src_bits: &[u32],
    src: FloatFormat,
    dst: FloatFormat,
    policy: CastPolicy,
) -> CoreResult<Vec<u32>> {
    let mut out = Vec::with_capacity(src_bits.len());
    for &raw in src_bits {
        let f = cast_bits_to_f32_with_policy(raw, src, policy)?;
        out.push(cast_f32_to_bits_with_policy(f, dst, policy)?);
    }
    Ok(out)
}

/// Batch converts an `&[f32]` slice into encoded raw bits of `dst`.
pub fn float_cast_f32_slice_to_bits(
    values: &[f32],
    dst: FloatFormat,
    policy: CastPolicy,
) -> CoreResult<Vec<u32>> {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        out.push(cast_f32_to_bits_with_policy(v, dst, policy)?);
    }
    Ok(out)
}

/// Batch converts raw bits of `src` into `Vec<f32>`.
pub fn float_cast_bits_slice_to_f32(
    src_bits: &[u32],
    src: FloatFormat,
    policy: CastPolicy,
) -> CoreResult<Vec<f32>> {
    let mut out = Vec::with_capacity(src_bits.len());
    for &raw in src_bits {
        out.push(cast_bits_to_f32_with_policy(raw, src, policy)?);
    }
    Ok(out)
}

/// Exact IEEE-754 bit-level DeepSeek-V4.1 dynamic FP8 activation quantization (`DS.2` / `Q66`):
///
/// - `a = max(max_i |x_i|, 1e-4)`
/// - `s = 2^ceil(log2(a / 448.0))` computed via exact IEEE-754 bit manipulation
///   ([`f32_to_ue8m0_ceil_pow2`]), avoiding floating-point `log2f` boundary drift
/// - `q_i = cast_e4m3fn_sat(clamp(x_i / s, -448.0, 448.0))`
///
/// Returns `(ue8m0_scale_byte, fp8_e4m3_codes)`.
pub fn ds_act_quant_ue8m0(group: &[f32]) -> CoreResult<(u8, Vec<u8>)> {
    if group.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds_act_quant_ue8m0",
            "activation group must be non-empty",
        ));
    }

    let mut amax = 0.0_f32;
    for &x in group {
        if !x.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ds_act_quant_ue8m0",
                "non-finite activation value rejected",
            ));
        }
        amax = amax.max(x.abs());
    }

    let a = amax.max(1e-4_f32);
    let ratio = a / 448.0_f32;
    let scale_u8 = f32_to_ue8m0_ceil_pow2(ratio).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds_act_quant_ue8m0",
            format!("activation scale ratio {ratio} outside representable UE8M0 range"),
        )
    })?;
    let scale = ue8m0_to_f32(scale_u8);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds_act_quant_ue8m0",
            "decoded UE8M0 activation scale must be positive and finite",
        ));
    }

    let mut codes = Vec::with_capacity(group.len());
    for &x in group {
        let scaled = (x / scale).clamp(-448.0_f32, 448.0_f32);
        codes.push(f32_to_fp8_e4m3_rne(scaled, true));
    }
    Ok((scale_u8, codes))
}

/// Dequantizes a DeepSeek-V4.1 dynamic FP8 activation group (`q_i * ue8m0_to_f32(scale_u8)`).
///
/// Rejects `scale_u8 == 0xFF` and any `FP8 E4M3FN` `NaN` code (`0x7F` / `0xFF`) with
/// [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
pub fn ds_act_dequant_ue8m0(scale_u8: u8, q_bytes: &[u8]) -> CoreResult<Vec<f32>> {
    if scale_u8 == 0xFF {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds_act_dequant_ue8m0",
            "UE8M0 scale byte 0xFF encodes NaN",
        ));
    }
    let scale = ue8m0_to_f32(scale_u8);
    let mut out = Vec::with_capacity(q_bytes.len());
    for &q in q_bytes {
        let v = fp8_e4m3_to_f32(q);
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ds_act_dequant_ue8m0",
                format!("non-finite FP8 E4M3FN activation code 0x{q:02x}"),
            ));
        }
        let prod = v * scale;
        if !prod.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ds_act_dequant_ue8m0",
                "dequantized activation overflowed f32",
            ));
        }
        out.push(prod);
    }
    Ok(out)
}
