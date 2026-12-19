//! `tensvode-core-dtype` — Scalar precision types, IEEE-754 (`half::f16` / `half::bf16`) + OCP `FP8`
//! conversions, zero-copy `bytemuck` pod slice casting, and block quantization descriptors.

pub use half::{bf16 as Bf16Scalar, f16 as F16Scalar};

/// Scalar element precision supported across Tensvode tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    FP32,
    FP16,
    BF16,
    FP8E4M3,
    FP8E5M2,
    /// Unsigned power-of-two exponent-only scale (`F8_E8M0` / `UE8M0`): `0..=254` encodes `2^(u-127)`, `255` is `NaN`.
    FP8E8M0,
    INT8,
    INT32,
}

impl DType {
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::FP32 | Self::INT32 => 4,
            Self::FP16 | Self::BF16 => 2,
            Self::FP8E4M3 | Self::FP8E5M2 | Self::FP8E8M0 | Self::INT8 => 1,
        }
    }

    #[must_use]
    pub const fn natural_align(self) -> usize {
        self.element_bytes()
    }

    #[must_use]
    pub const fn is_floating_point(self) -> bool {
        !matches!(self, Self::INT8 | Self::INT32)
    }

    #[must_use]
    pub const fn safetensors_code(self) -> &'static str {
        match self {
            Self::FP32 => "F32",
            Self::FP16 => "F16",
            Self::BF16 => "BF16",
            Self::FP8E4M3 => "F8_E4M3",
            Self::FP8E5M2 => "F8_E5M2",
            Self::FP8E8M0 => "F8_E8M0",
            Self::INT8 => "I8",
            Self::INT32 => "I32",
        }
    }

    #[must_use]
    pub fn from_safetensors_code(code: &str) -> Option<Self> {
        match code {
            "F32" => Some(Self::FP32),
            "F16" => Some(Self::FP16),
            "BF16" => Some(Self::BF16),
            "F8_E4M3" => Some(Self::FP8E4M3),
            "F8_E5M2" => Some(Self::FP8E5M2),
            "F8_E8M0" => Some(Self::FP8E8M0),
            "I8" => Some(Self::INT8),
            "I32" => Some(Self::INT32),
            _ => None,
        }
    }
}

/// Converts BF16 raw bits to `f32` via `half::bf16`.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    Bf16Scalar::from_bits(bits).to_f32()
}

/// Converts `f32` to round-to-nearest-even BF16 raw bits via `half::bf16`.
#[must_use]
pub fn f32_to_bf16(val: f32) -> u16 {
    Bf16Scalar::from_f32(val).to_bits()
}

/// Converts IEEE-754 binary16 (`FP16`) raw bits to `f32` via `half::f16`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    F16Scalar::from_bits(bits).to_f32()
}

/// Converts `f32` to round-to-nearest-even IEEE-754 binary16 (`FP16`) raw bits via `half::f16`.
#[must_use]
pub fn f32_to_f16(val: f32) -> u16 {
    F16Scalar::from_f32(val).to_bits()
}

/// Safe zero-copy aligned byte-to-`f32` slice cast using `bytemuck::try_cast_slice`.
#[must_use]
pub fn try_cast_bytes_to_f32(bytes: &[u8]) -> Option<&[f32]> {
    bytemuck::try_cast_slice(bytes).ok()
}

/// Safe zero-copy aligned byte-to-`F16Scalar` (`half::f16`) slice cast using `bytemuck::try_cast_slice`.
#[must_use]
pub fn try_cast_bytes_to_f16(bytes: &[u8]) -> Option<&[F16Scalar]> {
    bytemuck::try_cast_slice(bytes).ok()
}

/// Safe zero-copy aligned byte-to-`Bf16Scalar` (`half::bf16`) slice cast using `bytemuck::try_cast_slice`.
#[must_use]
pub fn try_cast_bytes_to_bf16(bytes: &[u8]) -> Option<&[Bf16Scalar]> {
    bytemuck::try_cast_slice(bytes).ok()
}

/// Converts little-endian `FP16` byte payload (zero-copy when 2B-aligned, byte-chunk fallback when unaligned) to `Vec<f32>`.
#[must_use]
pub fn decode_f16_le_bytes_to_f32(bytes: &[u8]) -> Option<Vec<f32>> {
    if bytes.len() % 2 != 0 {
        return None;
    }
    if let Some(slice) = try_cast_bytes_to_f16(bytes) {
        if cfg!(target_endian = "little") {
            return Some(slice.iter().copied().map(F16Scalar::to_f32).collect());
        }
    }
    Some(
        bytes
            .chunks_exact(2)
            .map(|c| F16Scalar::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
    )
}

/// Converts little-endian `BF16` byte payload to `Vec<f32>`.
#[must_use]
pub fn decode_bf16_le_bytes_to_f32(bytes: &[u8]) -> Option<Vec<f32>> {
    if bytes.len() % 2 != 0 {
        return None;
    }
    if let Some(slice) = try_cast_bytes_to_bf16(bytes) {
        if cfg!(target_endian = "little") {
            return Some(slice.iter().copied().map(Bf16Scalar::to_f32).collect());
        }
    }
    Some(
        bytes
            .chunks_exact(2)
            .map(|c| Bf16Scalar::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
    )
}

/// Encodes an `&[f32]` slice to little-endian `FP16` bytes.
#[must_use]
pub fn encode_f32_to_f16_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&F16Scalar::from_f32(v).to_le_bytes());
    }
    out
}

/// Encodes an `&[f32]` slice to little-endian `BF16` bytes.
#[must_use]
pub fn encode_f32_to_bf16_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&Bf16Scalar::from_f32(v).to_le_bytes());
    }
    out
}

/// Converts OCP `FP8 E4M3FN` (bias 7, no Inf, `0x7F`/`0xFF` = NaN, max finite `±448.0`) to `f32`.
#[must_use]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp = (byte >> 3) & 0x0f;
    let mant = byte & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return 0.0_f32.copysign(sign);
        }
        return sign * (f32::from(mant) / 8.0) * 2.0_f32.powi(-6);
    }
    sign * (1.0 + f32::from(mant) / 8.0) * 2.0_f32.powi(i32::from(exp) - 7)
}

/// Converts `f32` to OCP `FP8 E4M3FN` using exact single-step bit-level round-to-nearest-even (RNE).
///
/// When `saturate` is `true`, overflows and `±Inf` clamp to `±448.0` (`0x7E`/`0xFE`);
/// when `saturate` is `false`, overflows and `±Inf` produce `NaN` (`0x7F`/`0xFF`).
#[must_use]
pub fn f32_to_fp8_e4m3_rne(val: f32, saturate: bool) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let exp32 = ((bits >> 23) & 0xff) as i32;
    let mant32 = bits & 0x007f_ffff;
    if exp32 == 0xff {
        if mant32 != 0 {
            return sign | 0x7f;
        }
        return if saturate { sign | 0x7e } else { sign | 0x7f };
    }
    if exp32 == 0 {
        // Zero and IEEE-754 f32 subnormals (|v| < 2^-126 << 2^-10) round to signed zero.
        return sign;
    }
    let unbiased = exp32 - 127;
    if unbiased < -10 {
        return sign;
    }
    if unbiased < -6 {
        // Subnormal E4M3FN range: steps of 2^-9, midpoint to 1*2^-9 is 2^-10.
        let sig = 0x0080_0000_u32 | mant32;
        let shift = (14 - unbiased) as u32; // in 21..=24
        let q = sig >> shift;
        let guard_bit = 1_u32 << (shift - 1);
        let guard = (sig & guard_bit) != 0;
        let sticky = (sig & (guard_bit - 1)) != 0;
        let round_up = guard && (sticky || (q & 1) != 0);
        let q_rounded = q + u32::from(round_up);
        if q_rounded >= 8 {
            return sign | (1_u8 << 3);
        }
        return sign | (q_rounded as u8);
    }
    let mut exp_out = unbiased + 7;
    let guard = (mant32 & (1_u32 << 19)) != 0;
    let sticky = (mant32 & ((1_u32 << 19) - 1)) != 0;
    let lsb = ((mant32 >> 20) & 1) != 0;
    let round_up = guard && (sticky || lsb);
    let mut mant_out = (mant32 >> 20) + u32::from(round_up);
    if mant_out >= 8 {
        mant_out = 0;
        exp_out += 1;
    }
    if exp_out > 15 || (exp_out == 15 && mant_out >= 7) {
        return if saturate { sign | 0x7e } else { sign | 0x7f };
    }
    sign | ((exp_out as u8) << 3) | (mant_out as u8)
}

/// Converts `f32` to saturating OCP `FP8 E4M3FN` byte via exact single-step bit-level RNE.
#[must_use]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    f32_to_fp8_e4m3_rne(val, true)
}

/// Converts `FP8 E5M2` (bias 15, IEEE-754 Inf/NaN rules) to `f32`.
#[must_use]
pub fn fp8_e5m2_to_f32(byte: u8) -> f32 {
    f16_to_f32(u16::from(byte) << 8)
}

/// Converts `f32` to `FP8 E5M2` using exact single-step bit-level RNE (no FP16 double rounding).
#[must_use]
pub fn f32_to_fp8_e5m2(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let exp32 = ((bits >> 23) & 0xff) as i32;
    let mant32 = bits & 0x007f_ffff;
    if exp32 == 0xff {
        if mant32 != 0 {
            let payload = ((mant32 >> 21) as u8) & 0x03;
            return sign | 0x7c | payload.max(1);
        }
        return sign | 0x7c;
    }
    if exp32 == 0 {
        return sign;
    }
    let unbiased = exp32 - 127;
    if unbiased < -17 {
        return sign;
    }
    if unbiased < -14 {
        let sig = 0x0080_0000_u32 | mant32;
        let shift = (7 - unbiased) as u32; // in 22..=24
        let q = sig >> shift;
        let guard_bit = 1_u32 << (shift - 1);
        let guard = (sig & guard_bit) != 0;
        let sticky = (sig & (guard_bit - 1)) != 0;
        let round_up = guard && (sticky || (q & 1) != 0);
        let q_rounded = q + u32::from(round_up);
        if q_rounded >= 4 {
            return sign | (1_u8 << 2);
        }
        return sign | (q_rounded as u8);
    }
    let mut exp_out = unbiased + 15;
    let guard = (mant32 & (1_u32 << 20)) != 0;
    let sticky = (mant32 & ((1_u32 << 20) - 1)) != 0;
    let lsb = ((mant32 >> 21) & 1) != 0;
    let round_up = guard && (sticky || lsb);
    let mut mant_out = (mant32 >> 21) + u32::from(round_up);
    if mant_out >= 4 {
        mant_out = 0;
        exp_out += 1;
    }
    if exp_out >= 31 {
        return sign | 0x7c;
    }
    sign | ((exp_out as u8) << 2) | (mant_out as u8)
}

/// Decodes an OCP `F8_E8M0` (`UE8M0`) unsigned power-of-two scale byte to `f32`.
///
/// - `u == 255` (`0xFF`) decodes to `f32::NAN`.
/// - `u == 0` decodes to `2^-127` (`0x0040_0000`, IEEE-754 subnormal).
/// - `u in 1..=254` decodes exactly to `2^(u - 127)` via `f32::from_bits(u32::from(u) << 23)`.
#[must_use]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    match byte {
        255 => f32::NAN,
        0 => f32::from_bits(0x0040_0000),
        u => f32::from_bits(u32::from(u) << 23),
    }
}

/// Computes exact IEEE-754 bit-level `ceil(log2(v))` power-of-two `UE8M0` exponent byte for positive finite `v`.
///
/// Matches DeepSeek-V4.1 `act_quant` scale formula `s = 2^ceil(log2(max(amax, 1e-4) / 448.0))`
/// without floating-point `log2f` boundary drift. Returns `None` for non-positive, non-finite,
/// or out-of-range (`u > 254`) values.
#[must_use]
pub fn f32_to_ue8m0_ceil_pow2(val: f32) -> Option<u8> {
    if !val.is_finite() || val <= 0.0 {
        return None;
    }
    let bits = val.to_bits();
    let exp_bits = ((bits >> 23) & 0xff) as i32;
    let mant_bits = bits & 0x007f_ffff;
    let biased = if exp_bits == 0 {
        // Positive subnormal: val <= 2^-126 -> ceil(log2(val)) <= -126.
        // Only values in (2^-128, 2^-127] (`0x0020_0001..=0x0040_0000`) map to u=0, and
        // (2^-127, 2^-126) (`> 0x0040_0000`) map to u=1; values <= 2^-128 are out of range (A1-M1).
        if bits > 0x0040_0000 {
            1
        } else if bits > 0x0020_0000 {
            0
        } else {
            return None;
        }
    } else {
        exp_bits + i32::from(mant_bits != 0)
    };
    if (0..=254).contains(&biased) {
        Some(biased as u8)
    } else {
        None
    }
}

/// Canonical 16-entry OCP `FP4 E2M1` lookup table (bit 3 = sign, bits 2..0 = magnitude).
pub const FP4_E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decodes a 4-bit OCP `FP4 E2M1` nibble (`0..16`) to `f32`.
#[must_use]
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    FP4_E2M1_TABLE[usize::from(nibble & 0x0f)]
}

/// Converts a finite `f32` to OCP `FP4 E2M1` nibble using exact IEEE-754 RNE (ties to even LSB).
///
/// The 7 positive midpoints `{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}` tie-break to the even-LSB
/// codepoints `{0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0}` (`codes 0, 2, 2, 4, 4, 6, 6`).
/// Returns `None` for non-finite inputs (`NaN` / `±Inf`) when strict validation is required.
#[must_use]
pub fn f32_to_fp4_e2m1_rne(val: f32) -> Option<u8> {
    if !val.is_finite() {
        return None;
    }
    let sign = if val.is_sign_negative() { 0x08_u8 } else { 0 };
    let a = val.abs();
    let mag: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    Some(sign | mag)
}

/// Registered float encoding kind separating numeric value codecs from power-of-two scale codecs (`D02A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatEncodingKind {
    Value,
    ScaleExponentCeilPow2,
}

/// Overflow semantics registered per low-bit float encoding (`D02A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatOverflowPolicy {
    SaturateFiniteMax,
    ProduceNan,
    ProduceInfinity,
    RejectOutOfRange,
}

/// Complete mathematical specification descriptor for a low-bit float or scale format (`D02A`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowBitFormatRule {
    pub format_id: &'static str,
    pub bit_width: u8,
    pub kind: FloatEncodingKind,
    pub exponent_bits: u8,
    pub mantissa_bits: u8,
    pub exponent_bias: i16,
    pub has_signed_zero: bool,
    pub has_infinity: bool,
    pub preserves_subnormals: bool,
    pub max_finite: f32,
    pub default_overflow: FloatOverflowPolicy,
}

/// Canonical format rules for FP4 E2M1, FP8 E4M3FN, FP8 E5M2, and UE8M0 (`D02A`).
pub const LOW_BIT_FORMAT_RULES: [LowBitFormatRule; 4] = [
    LowBitFormatRule {
        format_id: "fp4_e2m1",
        bit_width: 4,
        kind: FloatEncodingKind::Value,
        exponent_bits: 2,
        mantissa_bits: 1,
        exponent_bias: 1,
        has_signed_zero: true,
        has_infinity: false,
        preserves_subnormals: true,
        max_finite: 6.0,
        default_overflow: FloatOverflowPolicy::SaturateFiniteMax,
    },
    LowBitFormatRule {
        format_id: "fp8_e4m3fn",
        bit_width: 8,
        kind: FloatEncodingKind::Value,
        exponent_bits: 4,
        mantissa_bits: 3,
        exponent_bias: 7,
        has_signed_zero: true,
        has_infinity: false,
        preserves_subnormals: true,
        max_finite: 448.0,
        default_overflow: FloatOverflowPolicy::SaturateFiniteMax,
    },
    LowBitFormatRule {
        format_id: "fp8_e5m2",
        bit_width: 8,
        kind: FloatEncodingKind::Value,
        exponent_bits: 5,
        mantissa_bits: 2,
        exponent_bias: 15,
        has_signed_zero: true,
        has_infinity: true,
        preserves_subnormals: true,
        max_finite: 57_344.0,
        default_overflow: FloatOverflowPolicy::ProduceInfinity,
    },
    LowBitFormatRule {
        format_id: "ue8m0_scale",
        bit_width: 8,
        kind: FloatEncodingKind::ScaleExponentCeilPow2,
        exponent_bits: 8,
        mantissa_bits: 0,
        exponent_bias: 127,
        has_signed_zero: false,
        has_infinity: false,
        preserves_subnormals: false,
        max_finite: f32::from_bits(254_u32 << 23),
        default_overflow: FloatOverflowPolicy::RejectOutOfRange,
    },
];

/// Strict-policy FP8 E4M3FN encoder rejecting non-finite inputs when `strict_finite` is `true` (`D02A`).
#[must_use]
pub fn f32_to_fp8_e4m3_checked(val: f32, saturate: bool, strict_finite: bool) -> Option<u8> {
    if strict_finite && !val.is_finite() {
        return None;
    }
    Some(f32_to_fp8_e4m3_rne(val, saturate))
}

/// Strict-policy FP8 E5M2 encoder rejecting non-finite inputs when `strict_finite` is `true` (`D02A`).
#[must_use]
pub fn f32_to_fp8_e5m2_checked(val: f32, strict_finite: bool) -> Option<u8> {
    if strict_finite && !val.is_finite() {
        return None;
    }
    Some(f32_to_fp8_e5m2(val))
}

/// Block quantization layouts (standard wire geometry: `Q40 = 18 B`, `Q80 = 34 B` with FP16 scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    Q40,
    Q4K,
    Q6K,
    Q80,
    Nf4,
}

impl QuantFormat {
    #[must_use]
    pub const fn elements_per_block(self) -> usize {
        match self {
            Self::Q40 | Self::Q80 => 32,
            Self::Nf4 => 64,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    /// Standard wire bytes per block (`Q4_0 = 18 B` FP16 scale, `Q8_0 = 34 B` FP16 scale,
    /// `NF4 = 36 B` in TVQPACK, `Q4_K = 144 B`, `Q6_K = 210 B`).
    #[must_use]
    pub const fn bytes_per_block(self) -> usize {
        match self {
            Self::Q40 => 18,
            Self::Q80 => 34,
            Self::Nf4 => 36,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// Legacy v0 read-only FP32-scale block byte length (`20 B` for Q40, `36 B` for Q80),
    /// isolated strictly for migration of proven legacy artifacts (`legacy.tv_q{40,80}_f32s_v0`).
    #[must_use]
    pub const fn legacy_f32s_bytes_per_block(self) -> Option<usize> {
        match self {
            Self::Q40 => Some(20),
            Self::Q80 => Some(36),
            _ => None,
        }
    }

    /// Fallible GGUF wire type ID mapping (D02 fix: `NF4` has NO standard GGUF type ID; type `30` is `BF16`).
    #[must_use]
    pub const fn try_gguf_tensor_type_id(self) -> Option<u32> {
        match self {
            Self::Q40 => Some(2),
            Self::Q80 => Some(8),
            Self::Q4K => Some(12),
            Self::Q6K => Some(14),
            Self::Nf4 => None,
        }
    }

    #[must_use]
    pub const fn from_gguf_tensor_type_id(type_id: u32) -> Option<Self> {
        match type_id {
            2 => Some(Self::Q40),
            8 => Some(Self::Q80),
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            _ => None,
        }
    }

    /// Validates that `num_elements` and `slice_offset` align strictly to block boundaries.
    #[must_use]
    pub const fn validate_block_storage(
        self,
        num_elements: usize,
        slice_elem_offset: usize,
        storage_bytes: usize,
    ) -> bool {
        let blk_elems = self.elements_per_block();
        if num_elements % blk_elems != 0 || slice_elem_offset % blk_elems != 0 {
            return false;
        }
        let num_blocks = num_elements / blk_elems;
        match num_blocks.checked_mul(self.bytes_per_block()) {
            Some(req_bytes) => req_bytes <= storage_bytes,
            None => false,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_and_quant_alignment() {
        let v = -3.5_f32;
        assert!((bf16_to_f32(f32_to_bf16(v)) - v).abs() < 1e-3);
        // Standard GGUF Q8_0 is 34B/32 elems -> 64 elems = 68B.
        assert!(QuantFormat::Q80.validate_block_storage(64, 32, 68));
        assert!(!QuantFormat::Q80.validate_block_storage(64, 16, 68));
        assert!(!QuantFormat::Q80.validate_block_storage(64, 0, 66));
        assert_eq!(QuantFormat::Q40.bytes_per_block(), 18);
        assert_eq!(QuantFormat::Q80.bytes_per_block(), 34);
        assert_eq!(QuantFormat::Nf4.try_gguf_tensor_type_id(), None);
        assert_eq!(QuantFormat::from_gguf_tensor_type_id(30), None);
    }

    #[test]
    fn d04_d10_exact_bit_level_rne_and_ue8m0_exhaustive() {
        // D04 probe: E4M3FN RNE tie-to-even at 1.0625 -> 0x38 (1.0), subnormal carry at 0.01513671875 -> 0x08.
        assert_eq!(f32_to_fp8_e4m3(1.0625), 0x38);
        assert_eq!(f32_to_fp8_e4m3(0.015_136_719), 0x08);
        assert_eq!(f32_to_fp8_e4m3_rne(f32::INFINITY, false), 0x7f);
        assert_eq!(f32_to_fp8_e4m3_rne(f32::INFINITY, true), 0x7e);
        assert_eq!(f32_to_fp8_e4m3(-0.0), 0x80);
        // E5M2 single-step RNE (no double rounding through FP16).
        for b in 0..=255_u8 {
            let v = fp8_e5m2_to_f32(b);
            if !v.is_nan() {
                assert_eq!(f32_to_fp8_e5m2(v), b, "E5M2 roundtrip failed for 0x{b:02x}");
            }
        }
        // D10 UE8M0 exhaustive 256 codepoints.
        assert!(ue8m0_to_f32(255).is_nan());
        for u in 0..=254_u8 {
            let expected = 2.0_f32.powi(i32::from(u) - 127);
            assert_eq!(ue8m0_to_f32(u).to_bits(), expected.to_bits(), "UE8M0 u={u}");
        }
        // DeepSeek act_quant ceil-pow2 bit formula.
        assert_eq!(f32_to_ue8m0_ceil_pow2(1.0), Some(127));
        assert_eq!(f32_to_ue8m0_ceil_pow2(1.0001), Some(128));
        assert_eq!(f32_to_ue8m0_ceil_pow2(2.0), Some(128));
        // E2M1 all 7 positive midpoints tie-to-even LSB.
        let mids = [
            (0.25_f32, 0.0_f32),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
        ];
        for (x, exp) in mids {
            let c = f32_to_fp4_e2m1_rne(x).unwrap();
            assert_eq!(fp4_e2m1_to_f32(c), exp, "E2M1 midpoint {x}");
        }
        assert_eq!(f32_to_fp4_e2m1_rne(f32::NAN), None);
    }

    #[test]
    fn f16_normals_subnormals_specials_and_bytemuck_zero_copy_slices() {
        for &v in &[0.0_f32, -0.0, 1.0, -2.75, 65504.0, 1.0e-5] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            let tol = v.abs() * 2e-3 + 1e-7;
            assert!((back - v).abs() <= tol, "v={v} back={back}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());

        let vals = [1.25_f32, -4.5, 0.0, 128.0];
        let f16_bytes = encode_f32_to_f16_le_bytes(&vals);
        let decoded = decode_f16_le_bytes_to_f32(&f16_bytes).unwrap();
        assert_eq!(decoded, vals);

        // Misaligned 1-byte shifted buffer cleanly rejects zero-copy cast without UB while decode fallback works!
        let mut shifted = vec![0xAA_u8];
        shifted.extend_from_slice(&f16_bytes);
        assert!(try_cast_bytes_to_f16(&shifted[1..]).is_none());
        assert_eq!(decode_f16_le_bytes_to_f32(&shifted[1..]).unwrap(), vals);
    }

    #[test]
    fn fp8_e4m3_and_e5m2_preserve_range_and_saturation() {
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(1.5)), 1.5);
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(-600.0)), -448.0);
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
        let e5 = fp8_e5m2_to_f32(f32_to_fp8_e5m2(-12.0));
        assert!((e5 - (-12.0)).abs() < 0.5);
    }
}
