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
    INT8,
    INT32,
}

impl DType {
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::FP32 | Self::INT32 => 4,
            Self::FP16 | Self::BF16 => 2,
            Self::FP8E4M3 | Self::FP8E5M2 | Self::INT8 => 1,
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

/// Converts OCP `FP8 E4M3` (bias 7, no Inf, `0x7F`/`0xFF` = NaN, max finite `±448.0`) to `f32`.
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

/// Converts `f32` to saturating OCP `FP8 E4M3` byte.
#[must_use]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7f;
    }
    let sign = if val.is_sign_negative() {
        0x80_u8
    } else {
        0x00_u8
    };
    let abs_v = val.abs();
    if abs_v == 0.0 {
        return sign;
    }
    if abs_v >= 448.0 {
        return sign | 0x7e;
    }
    let min_normal = 2.0_f32.powi(-6);
    if abs_v < min_normal {
        let sub = (abs_v / (2.0_f32.powi(-9))).round().clamp(0.0, 7.0) as u8;
        return sign | sub;
    }
    let e = abs_v.log2().floor() as i32;
    let biased = (e + 7).clamp(1, 15);
    let norm = abs_v / 2.0_f32.powi(biased - 7) - 1.0;
    let mut m = (norm * 8.0).round() as i32;
    let mut exp_out = biased;
    if m >= 8 {
        m = 0;
        exp_out += 1;
    }
    if exp_out > 15 || (exp_out == 15 && m >= 7) {
        return sign | 0x7e;
    }
    sign | ((exp_out as u8) << 3) | (m as u8 & 0x07)
}

/// Converts `FP8 E5M2` (bias 15, IEEE-754 Inf/NaN rules) to `f32`.
#[must_use]
pub fn fp8_e5m2_to_f32(byte: u8) -> f32 {
    f16_to_f32(u16::from(byte) << 8)
}

/// Converts `f32` to `FP8 E5M2` via round-to-nearest-even over binary16 upper byte.
#[must_use]
pub fn f32_to_fp8_e5m2(val: f32) -> u8 {
    let h = f32_to_f16(val);
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x03ff;
    if exp == 0x1f {
        if mant != 0 {
            return ((h >> 8) as u8) | 0x01;
        }
        return (h >> 8) as u8;
    }
    let lsb = (h >> 8) & 1;
    let rounded = h.wrapping_add(0x007f + lsb);
    (rounded >> 8) as u8
}

/// Block quantization layouts.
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

    #[must_use]
    pub const fn bytes_per_block(self) -> usize {
        match self {
            Self::Q40 => 20,
            Self::Q80 => 36,
            Self::Nf4 => 36,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    #[must_use]
    pub const fn gguf_tensor_type_id(self) -> u32 {
        match self {
            Self::Q40 => 2,
            Self::Q80 => 8,
            Self::Q4K => 12,
            Self::Q6K => 14,
            Self::Nf4 => 30,
        }
    }

    #[must_use]
    pub const fn from_gguf_tensor_type_id(type_id: u32) -> Option<Self> {
        match type_id {
            2 => Some(Self::Q40),
            8 => Some(Self::Q80),
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            30 => Some(Self::Nf4),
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
        assert!(QuantFormat::Q80.validate_block_storage(64, 32, 72));
        assert!(!QuantFormat::Q80.validate_block_storage(64, 16, 72));
        assert!(!QuantFormat::Q80.validate_block_storage(64, 0, 70));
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
