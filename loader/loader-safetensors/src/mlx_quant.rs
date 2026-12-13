//! Native MLX 4-bit / 8-bit affine group-quantized Safetensors loader & zero-alloc parallel GEMV,
//! plus header-only HuggingFace / MLX directory probing (`P2-10`).
//!
//! Directly reads MLX quantized weight triplets (`<name>.weight` as `U32` packed bits,
//! `<name>.scales` and `<name>.biases` as `F16`/`BF16`/`F32`) without converting to GGUF.

use std::path::Path;

use safetensors::SafeTensors;
use tensvode_core_dtype::{bf16_to_f32, f16_to_f32};
use tensvode_core_error::{CoreError, CoreResult};

/// MLX affine group quantization parameters (`weight_f32 = q * scale + bias`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlxQuantConfig {
    /// Bit width per quantized weight (`4` or `8`).
    pub bits: u8,
    /// Number of weights sharing one `(scale, bias)` pair (`32`, `64`, or `128`).
    pub group_size: usize,
}

impl MlxQuantConfig {
    #[must_use]
    pub const fn mlx_4bit_g64() -> Self {
        Self {
            bits: 4,
            group_size: 64,
        }
    }

    pub fn validate(self) -> CoreResult<()> {
        if !matches!(self.bits, 4 | 8) {
            return Err(CoreError::Config("MLX quant bits must be 4 or 8"));
        }
        if !matches!(self.group_size, 32 | 64 | 128) {
            return Err(CoreError::Config(
                "MLX quant group_size must be 32, 64, or 128",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub const fn elems_per_u32(self) -> usize {
        32 / (self.bits as usize)
    }
}

/// Compact MLX affine-quantized 2D matrix loaded directly from Safetensors without FP32 expansion.
#[derive(Clone, Debug)]
pub struct MlxAffineMatrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub config: MlxQuantConfig,
    /// Raw little-endian `u32` packed weights `[out_dim, in_dim / elems_per_u32]`.
    pub packed_u32: Vec<u32>,
    /// Per-group scales `[out_dim, in_dim / group_size]`.
    pub scales: Vec<f32>,
    /// Per-group affine biases `[out_dim, in_dim / group_size]`.
    pub biases: Vec<f32>,
}

impl MlxAffineMatrix {
    /// Loads `<prefix>.weight` (`U32`), `<prefix>.scales`, and `<prefix>.biases` directly from
    /// a Safetensors buffer.
    pub fn from_safetensors(
        raw_st: &[u8],
        prefix: &str,
        config: MlxQuantConfig,
    ) -> CoreResult<Self> {
        config.validate()?;
        let st = SafeTensors::deserialize(raw_st)
            .map_err(|_| CoreError::ArtifactCorrupted("failed parsing MLX Safetensors buffer"))?;

        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");

        let w_view = st
            .tensor(&w_name)
            .map_err(|_| CoreError::ArtifactCorrupted("missing MLX .weight tensor"))?;
        if w_view.dtype() != safetensors::Dtype::U32 || w_view.shape().len() != 2 {
            return Err(CoreError::InvalidLayout(
                "MLX .weight must be 2D U32 packed tensor",
            ));
        }
        let out_dim = w_view.shape()[0];
        let packed_cols = w_view.shape()[1];
        let in_dim = packed_cols
            .checked_mul(config.elems_per_u32())
            .ok_or(CoreError::InvalidLayout("MLX in_dim overflow"))?;
        if in_dim == 0 || in_dim % config.group_size != 0 {
            return Err(CoreError::InvalidLayout(
                "MLX in_dim must be a positive multiple of group_size",
            ));
        }
        let groups_per_row = in_dim / config.group_size;

        let packed_u32: Vec<u32> = w_view
            .data()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let s_view = st
            .tensor(&s_name)
            .map_err(|_| CoreError::ArtifactCorrupted("missing MLX .scales tensor"))?;
        let b_view = st
            .tensor(&b_name)
            .map_err(|_| CoreError::ArtifactCorrupted("missing MLX .biases tensor"))?;

        let scales = decode_st_scalar_f32(s_view.dtype(), s_view.data())?;
        let biases = decode_st_scalar_f32(b_view.dtype(), b_view.data())?;
        let expected_groups = out_dim
            .checked_mul(groups_per_row)
            .ok_or(CoreError::InvalidLayout("MLX group count overflow"))?;
        if scales.len() != expected_groups || biases.len() != expected_groups {
            return Err(CoreError::ArtifactCorrupted(
                "MLX scales/biases element count mismatch",
            ));
        }

        Ok(Self {
            out_dim,
            in_dim,
            config,
            packed_u32,
            scales,
            biases,
        })
    }

    /// Computes zero-allocation fused `y = W * x` directly over MLX packed weights using
    /// multi-threaded row sharding for large matrices.
    pub fn matvec(&self, x: &[f32]) -> CoreResult<Vec<f32>> {
        if x.len() != self.in_dim {
            return Err(CoreError::InvalidLayout(
                "MlxAffineMatrix x length mismatch",
            ));
        }
        let mut out = vec![0.0_f32; self.out_dim];
        let packed_cols = self.in_dim / self.config.elems_per_u32();
        let groups_per_row = self.in_dim / self.config.group_size;
        let bits = self.config.bits;
        let group_size = self.config.group_size;

        let eval_row = |r: usize| -> f32 {
            let p_row = &self.packed_u32[r * packed_cols..(r + 1) * packed_cols];
            let s_row = &self.scales[r * groups_per_row..(r + 1) * groups_per_row];
            let b_row = &self.biases[r * groups_per_row..(r + 1) * groups_per_row];
            if bits == 4 {
                dot_mlx_q4_row_f32(p_row, s_row, b_row, group_size, x)
            } else {
                dot_mlx_q8_row_f32(p_row, s_row, b_row, group_size, x)
            }
        };

        let max_threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16);
        if max_threads <= 1 || self.out_dim < 128 || self.out_dim * self.in_dim < 65_536 {
            for (r, dst) in out.iter_mut().enumerate() {
                *dst = eval_row(r);
            }
        } else {
            let chunk = self.out_dim.div_ceil(max_threads);
            std::thread::scope(|scope| {
                for (ci, slice) in out.chunks_mut(chunk).enumerate() {
                    let row_start = ci * chunk;
                    scope.spawn(move || {
                        for (local_r, dst) in slice.iter_mut().enumerate() {
                            *dst = eval_row(row_start + local_r);
                        }
                    });
                }
            });
        }
        Ok(out)
    }
}

/// Zero-allocation fused MLX 4-bit affine dot product (`w = q * scale + bias`).
#[inline]
#[must_use]
pub fn dot_mlx_q4_row_f32(
    packed_u32: &[u32],
    scales: &[f32],
    biases: &[f32],
    group_size: usize,
    x: &[f32],
) -> f32 {
    let words_per_group = group_size / 8;
    let mut total = 0.0_f32;
    for (g, (&sc, &bi)) in scales.iter().zip(biases.iter()).enumerate() {
        let w_slice = &packed_u32[g * words_per_group..(g + 1) * words_per_group];
        let x_slice = &x[g * group_size..(g + 1) * group_size];
        let mut sq = 0.0_f32;
        let mut sx = 0.0_f32;
        for (wi, &word) in w_slice.iter().enumerate() {
            let base = wi * 8;
            for n in 0..8 {
                let q = ((word >> (n * 4)) & 0x0f) as f32;
                let xv = x_slice[base + n];
                sq = q.mul_add(xv, sq);
                sx += xv;
            }
        }
        total += sc.mul_add(sq, bi * sx);
    }
    total
}

/// Zero-allocation fused MLX 8-bit affine dot product (`w = q * scale + bias`).
#[inline]
#[must_use]
pub fn dot_mlx_q8_row_f32(
    packed_u32: &[u32],
    scales: &[f32],
    biases: &[f32],
    group_size: usize,
    x: &[f32],
) -> f32 {
    let words_per_group = group_size / 4;
    let mut total = 0.0_f32;
    for (g, (&sc, &bi)) in scales.iter().zip(biases.iter()).enumerate() {
        let w_slice = &packed_u32[g * words_per_group..(g + 1) * words_per_group];
        let x_slice = &x[g * group_size..(g + 1) * group_size];
        let mut sq = 0.0_f32;
        let mut sx = 0.0_f32;
        for (wi, &word) in w_slice.iter().enumerate() {
            let base = wi * 4;
            for n in 0..4 {
                let q = ((word >> (n * 8)) & 0xff) as f32;
                let xv = x_slice[base + n];
                sq = q.mul_add(xv, sq);
                sx += xv;
            }
        }
        total += sc.mul_add(sq, bi * sx);
    }
    total
}

fn decode_st_scalar_f32(dtype: safetensors::Dtype, data: &[u8]) -> CoreResult<Vec<f32>> {
    match dtype {
        safetensors::Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        safetensors::Dtype::F16 => Ok(data
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        safetensors::Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        _ => Err(CoreError::Unsupported(
            "MLX scales/biases require F16, BF16, or F32 dtype",
        )),
    }
}

/// Header-only probe summary for a HuggingFace or MLX Safetensors model directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsDirProbe {
    pub shard_count: usize,
    pub total_disk_bytes: u64,
    pub has_config_json: bool,
    pub is_mlx_quantized: bool,
    pub detected_model_type: String,
}

/// Probes a local HuggingFace/MLX Safetensors model directory without loading weight payloads.
pub fn probe_safetensors_dir(dir: &Path) -> CoreResult<SafetensorsDirProbe> {
    if !dir.is_dir() {
        return Err(CoreError::Config(
            "probe_safetensors_dir expects a directory",
        ));
    }
    let mut shard_count = 0_usize;
    let mut total_disk_bytes = 0_u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| CoreError::IoError(format!("failed reading safetensors dir: {e}")))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            shard_count += 1;
            if let Ok(meta) = entry.metadata() {
                total_disk_bytes = total_disk_bytes.saturating_add(meta.len());
            }
        }
    }
    let cfg_path = dir.join("config.json");
    let has_config_json = cfg_path.exists();
    let cfg_text = std::fs::read_to_string(&cfg_path).unwrap_or_default();
    let is_mlx_quantized =
        cfg_text.contains("\"quantization\"") && cfg_text.contains("\"group_size\"");
    let detected_model_type =
        extract_json_str_field(&cfg_text, "model_type").unwrap_or_else(|| "unknown".to_string());

    Ok(SafetensorsDirProbe {
        shard_count,
        total_disk_bytes,
        has_config_json,
        is_mlx_quantized,
        detected_model_type,
    })
}

fn extract_json_str_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let after = after.strip_prefix('"')?;
    let end = after.find('"')?;
    Some(after[..end].to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use tensvode_core_dtype::f32_to_f16;

    #[test]
    fn mlx_4bit_safetensors_direct_load_and_fused_matvec_match_exact_affine_ref() {
        let out_dim = 4_usize;
        let in_dim = 64_usize;
        let cfg = MlxQuantConfig::mlx_4bit_g64();
        let packed_cols = in_dim / 8;

        let mut packed_u32 = vec![0_u32; out_dim * packed_cols];
        for (i, w) in packed_u32.iter_mut().enumerate() {
            *w = 0x1234_5678_u32.wrapping_add((i as u32) * 0x0101_0101);
        }
        let scales_f32 = [0.125_f32, 0.25, 0.0625, 0.5];
        let biases_f32 = [-0.5_f32, -0.25, 0.125, -1.0];

        let w_bytes: Vec<u8> = packed_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let s_bytes: Vec<u8> = scales_f32
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = biases_f32
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();

        let tensors = [
            (
                "layer.0.weight",
                TensorView::new(StDtype::U32, vec![out_dim, packed_cols], &w_bytes).unwrap(),
            ),
            (
                "layer.0.scales",
                TensorView::new(StDtype::F16, vec![out_dim, 1], &s_bytes).unwrap(),
            ),
            (
                "layer.0.biases",
                TensorView::new(StDtype::F16, vec![out_dim, 1], &b_bytes).unwrap(),
            ),
        ];
        let st_bytes = safetensors::serialize(tensors, &None).unwrap();

        let mat = MlxAffineMatrix::from_safetensors(&st_bytes, "layer.0", cfg).unwrap();
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.13).sin()).collect();
        let got = mat.matvec(&x).unwrap();

        for r in 0..out_dim {
            let mut ref_acc = 0.0_f64;
            for c in 0..in_dim {
                let word = packed_u32[r * packed_cols + (c / 8)];
                let q = ((word >> ((c % 8) * 4)) & 0x0f) as f64;
                let w = q * f64::from(scales_f32[r]) + f64::from(biases_f32[r]);
                ref_acc += w * f64::from(x[c]);
            }
            assert!(
                (f64::from(got[r]) - ref_acc).abs() < 1e-4,
                "MLX 4-bit matvec mismatch at row {r}: got={} ref={ref_acc}",
                got[r]
            );
        }
    }
}
