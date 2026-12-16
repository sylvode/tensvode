//! `tensvode-loader-quant` — Quantized block integrity verification, scale finiteness promotion,
//! and checked load-time cross-format transcoding.

use tensvode_core_dtype::{DType, QuantFormat, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult};

/// Summary of promoted FP32 block scales extracted during load-time validation.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantScaleAudit {
    pub format: QuantFormat,
    pub num_blocks: usize,
    pub min_abs_scale: f32,
    pub max_abs_scale: f32,
    pub zero_scale_blocks: usize,
}

/// Validates exact block storage alignment and rejects any non-finite (`NaN`/`Inf`) scale headers inside quantized blocks.
pub fn verify_quantized_payload(
    format: QuantFormat,
    num_elements: usize,
    raw: &[u8],
) -> CoreResult<()> {
    let _ = audit_and_promote_scales(format, num_elements, raw)?;
    Ok(())
}

/// Inspects every block header of `raw`, promoting FP16/FP32 block scales to FP32 and rejecting `NaN` or `Inf` scales.
pub fn audit_and_promote_scales(
    format: QuantFormat,
    num_elements: usize,
    raw: &[u8],
) -> CoreResult<(Vec<f32>, QuantScaleAudit)> {
    let blk_elems = format.elements_per_block();
    let blk_bytes = format.bytes_per_block();
    if num_elements == 0
        || num_elements % blk_elems != 0
        || raw.len() != (num_elements / blk_elems) * blk_bytes
    {
        return Err(CoreError::ArtifactCorrupted(
            "quantized tensor payload violates exact block geometry",
        ));
    }
    let num_blocks = num_elements / blk_elems;
    let mut scales = Vec::with_capacity(num_blocks);
    let mut min_abs = f32::INFINITY;
    let mut max_abs = 0.0_f32;
    let mut zeros = 0_usize;

    for b in 0..num_blocks {
        let off = b * blk_bytes;
        let sc = match format {
            QuantFormat::Q40 | QuantFormat::Q80 => {
                f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]))
            }
            QuantFormat::Nf4 => {
                f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
            }
            QuantFormat::Q4K => {
                let d = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                if !dmin.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite FP16 dmin scale inside Q4_K superblock",
                    ));
                }
                d
            }
            QuantFormat::Q6K => f16_to_f32(u16::from_le_bytes([raw[off + 208], raw[off + 209]])),
        };
        if !sc.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite block scale detected in quantized tensor payload",
            ));
        }
        let a = sc.abs();
        if a == 0.0 {
            zeros += 1;
        }
        min_abs = min_abs.min(a);
        max_abs = max_abs.max(a);
        scales.push(sc);
    }

    Ok((
        scales,
        QuantScaleAudit {
            format,
            num_blocks,
            min_abs_scale: if min_abs.is_finite() { min_abs } else { 0.0 },
            max_abs_scale: max_abs,
            zero_scale_blocks: zeros,
        },
    ))
}

/// Checked load-time conversion from `Q80` / `Q40` blocks into dense `FP32`, `FP16`, or `BF16` byte buffers
/// for backends lacking native fused quantized kernels for a given layer.
pub fn dequantize_for_target_dtype(
    format: QuantFormat,
    num_elements: usize,
    raw: &[u8],
    target_dtype: DType,
) -> CoreResult<Vec<u8>> {
    let _ = audit_and_promote_scales(format, num_elements, raw)?;
    let fp32_vals = match format {
        QuantFormat::Q80 => {
            let mut v = Vec::with_capacity(num_elements);
            for chunk in raw.chunks_exact(34) {
                let sc = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                for &b in &chunk[2..34] {
                    v.push(f32::from(b as i8) * sc);
                }
            }
            v
        }
        QuantFormat::Q40 => {
            let mut v = vec![0.0_f32; num_elements];
            for (bi, chunk) in raw.chunks_exact(18).enumerate() {
                let sc = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                for i in 0..16 {
                    let byte = chunk[2 + i];
                    v[bi * 32 + i] = ((i32::from(byte & 0x0f) - 8) as f32) * sc;
                    v[bi * 32 + 16 + i] = ((i32::from((byte >> 4) & 0x0f) - 8) as f32) * sc;
                }
            }
            v
        }
        _ => {
            return Err(CoreError::Unsupported(
                "load-time dense promotion only enabled for Q40/Q80 base blocks in loader-quant",
            ));
        }
    };

    match target_dtype {
        DType::FP32 => {
            let mut bytes = Vec::with_capacity(fp32_vals.len() * 4);
            for val in fp32_vals {
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            Ok(bytes)
        }
        DType::FP16 => {
            let mut bytes = Vec::with_capacity(fp32_vals.len() * 2);
            for val in fp32_vals {
                bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
            }
            Ok(bytes)
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(fp32_vals.len() * 2);
            for val in fp32_vals {
                bytes.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
            }
            Ok(bytes)
        }
        _ => Err(CoreError::Unsupported(
            "unsupported target dense dtype for quantized promotion",
        )),
    }
}

/// Converts dense `FP16` or `BF16` weight bytes to `FP32` values with checked length validation.
pub fn promote_half_bytes_to_f32(dtype: DType, raw: &[u8]) -> CoreResult<Vec<f32>> {
    if raw.len() % 2 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "odd byte length in 16-bit floating-point tensor",
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let v = match dtype {
            DType::FP16 => f16_to_f32(bits),
            DType::BF16 => bf16_to_f32(bits),
            _ => {
                return Err(CoreError::Unsupported(
                    "promote_half_bytes_to_f32 expects FP16 or BF16",
                ));
            }
        };
        if !v.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite weight value encountered during 16-bit promotion",
            ));
        }
        out.push(v);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nan_scale_and_promotes_q80_to_bf16_cleanly() {
        let mut raw = vec![0_u8; 34];
        raw[0..2].copy_from_slice(&f32_to_f16(0.25_f32).to_le_bytes());
        for i in 0..32 {
            raw[2 + i] = (i as i8) as u8;
        }
        let (scales, audit) = audit_and_promote_scales(QuantFormat::Q80, 32, &raw).unwrap();
        assert_eq!(scales, vec![0.25]);
        assert_eq!(audit.num_blocks, 1);

        let bf16_bytes =
            dequantize_for_target_dtype(QuantFormat::Q80, 32, &raw, DType::BF16).unwrap();
        let promoted = promote_half_bytes_to_f32(DType::BF16, &bf16_bytes).unwrap();
        assert_eq!(promoted.len(), 32);
        assert!((promoted[4] - 1.0).abs() < 1e-3);

        // Standard 18B Q4_0 FP16-scale promotion check.
        let mut raw_q4 = vec![0_u8; 18];
        raw_q4[0..2].copy_from_slice(&f32_to_f16(0.5_f32).to_le_bytes());
        raw_q4[2..18].fill(0x99); // +1 * 0.5 = 0.5 everywhere
        let q4_f32_bytes =
            dequantize_for_target_dtype(QuantFormat::Q40, 32, &raw_q4, DType::FP32).unwrap();
        let q4_vals: Vec<f32> = q4_f32_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(q4_vals, vec![0.5_f32; 32]);

        // Corrupt FP16 scale to NaN (0x7e00) -> must fail deterministically
        raw[0..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        assert!(matches!(
            verify_quantized_payload(QuantFormat::Q80, 32, &raw),
            Err(CoreError::ArtifactCorrupted(_))
        ));
    }
}
