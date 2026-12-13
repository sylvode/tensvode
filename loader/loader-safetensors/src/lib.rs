//! `tensvode-loader-safetensors` — Strict zero-hole contiguous SafeTensors parser with official
//! HuggingFace `safetensors` crate bidirectional verification, multi-dtype decoding, and native
//! MLX 4-bit/8-bit affine group-quantized direct loading.

pub mod mlx_quant;
pub use mlx_quant::{
    MlxAffineMatrix, MlxQuantConfig, SafetensorsDirProbe, dot_mlx_q4_row_f32, dot_mlx_q8_row_f32,
    probe_safetensors_dir,
};

use safetensors::SafeTensors;
use std::collections::BTreeMap;
use tensvode_core_dtype::{
    DType, decode_bf16_le_bytes_to_f32, decode_f16_le_bytes_to_f32, fp8_e4m3_to_f32,
    fp8_e5m2_to_f32,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::Shape;

pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeTensorEntry {
    pub name: String,
    pub dtype: DType,
    pub shape: Shape,
    pub data_start: usize,
    pub data_end: usize,
}

#[derive(Clone, Debug)]
pub struct ParsedSafeTensors {
    pub entries: BTreeMap<String, SafeTensorEntry>,
    pub header_len: usize,
}

fn map_official_dtype(dt: safetensors::Dtype) -> CoreResult<DType> {
    match dt {
        safetensors::Dtype::F32 => Ok(DType::FP32),
        safetensors::Dtype::F16 => Ok(DType::FP16),
        safetensors::Dtype::BF16 => Ok(DType::BF16),
        safetensors::Dtype::F8_E4M3 => Ok(DType::FP8E4M3),
        safetensors::Dtype::F8_E5M2 => Ok(DType::FP8E5M2),
        safetensors::Dtype::I8 => Ok(DType::INT8),
        safetensors::Dtype::I32 => Ok(DType::INT32),
        _ => Err(CoreError::ArtifactCorrupted(
            "unsupported official SafeTensors dtype",
        )),
    }
}

impl ParsedSafeTensors {
    /// Parses SafeTensors bytes via both official `safetensors::SafeTensors::deserialize` AND
    /// Strict contiguous zero-hole data-offset validation:
    /// sorted `[data_start, data_end)` intervals MUST start at `0`, touch end-to-end with zero unindexed
    /// padding holes or overlaps, match `shape.checked_numel() * dtype.element_bytes()`, and end at EOF.
    pub fn parse_and_validate(raw: &[u8]) -> CoreResult<Self> {
        if raw.len() < 8 {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors shorter than 8-byte header length",
            ));
        }
        let mut hdr_len_bytes = [0_u8; 8];
        hdr_len_bytes.copy_from_slice(&raw[..8]);
        let hdr_len_u64 = u64::from_le_bytes(hdr_len_bytes);
        let hdr_len = usize::try_from(hdr_len_u64)
            .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors header size usize overflow"))?;
        if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors header size zero or exceeds 16 MiB",
            ));
        }
        let data_section_offset = 8_usize
            .checked_add(hdr_len)
            .ok_or(CoreError::ArtifactCorrupted("SafeTensors offset overflow"))?;
        if data_section_offset > raw.len() {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors header extends past EOF",
            ));
        }
        let data_section_len = raw.len() - data_section_offset;

        // Parse via official `safetensors` crate (validates JSON syntax, duplicate keys, metadata, and bounds)
        let (_hdr_check, meta) = SafeTensors::read_metadata(raw).map_err(|_| {
            CoreError::ArtifactCorrupted("official SafeTensors metadata validation failed")
        })?;
        let st = SafeTensors::deserialize(raw)
            .map_err(|_| CoreError::ArtifactCorrupted("official SafeTensors deserialize failed"))?;

        let mut parsed_entries = BTreeMap::new();
        for (name, info) in meta.tensors() {
            let dtype = map_official_dtype(info.dtype)?;
            let shape = Shape::new(&info.shape)?;
            let (start, end) = info.data_offsets;
            let expected_bytes = shape
                .checked_numel()
                .and_then(|n| n.checked_mul(dtype.element_bytes()))
                .ok_or(CoreError::ArtifactCorrupted(
                    "SafeTensors byte size overflow",
                ))?;
            if end < start || (end - start) != expected_bytes {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors data_offsets size mismatch with shape*dtype",
                ));
            }
            let view = st
                .tensor(&name)
                .map_err(|_| CoreError::ArtifactCorrupted("SafeTensors view lookup failed"))?;
            if view.data().len() != expected_bytes {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors tensor view byte count mismatch",
                ));
            }
            parsed_entries.insert(
                name.clone(),
                SafeTensorEntry {
                    name,
                    dtype,
                    shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        // Enforce zero-hole contiguity (unindexed padding holes between tensors or before EOF are rejected).
        let mut intervals: Vec<(usize, usize)> = parsed_entries
            .values()
            .map(|e| (e.data_start, e.data_end))
            .collect();
        intervals.sort_unstable_by_key(|p| p.0);

        let mut cursor = 0_usize;
        for (start, end) in intervals {
            if start != cursor || start > end {
                return Err(CoreError::ArtifactCorrupted(
                    "SafeTensors non-contiguous unindexed hole or overlapping data_offsets",
                ));
            }
            cursor = end;
        }
        if cursor != data_section_len {
            return Err(CoreError::ArtifactCorrupted(
                "SafeTensors data_offsets do not cover exact data section length",
            ));
        }

        Ok(Self {
            entries: parsed_entries,
            header_len: hdr_len,
        })
    }

    pub fn raw_tensor_bytes<'a>(&self, raw: &'a [u8], name: &str) -> CoreResult<&'a [u8]> {
        let entry = self.entries.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested tensor missing in SafeTensors",
        ))?;
        let base = 8 + self.header_len;
        raw.get(base + entry.data_start..base + entry.data_end)
            .ok_or(CoreError::ArtifactCorrupted(
                "SafeTensors slice out of range",
            ))
    }

    pub fn tensor_f32_slice(&self, raw: &[u8], name: &str) -> CoreResult<Vec<f32>> {
        let entry = self.entries.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested tensor missing in SafeTensors",
        ))?;
        if entry.dtype != DType::FP32 {
            return Err(CoreError::ArtifactCorrupted("tensor dtype is not F32"));
        }
        self.tensor_as_f32_checked(raw, name)
    }

    /// Decodes `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, or `I32` tensors into finite `Vec<f32>`,
    /// allowing HuggingFace `BF16`/`FP16` open-source weights (Qwen2.5, Llama-3.2, ModernBERT) to load seamlessly.
    pub fn tensor_as_f32_checked(&self, raw: &[u8], name: &str) -> CoreResult<Vec<f32>> {
        let entry = self.entries.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested tensor missing in SafeTensors",
        ))?;
        let bytes = self.raw_tensor_bytes(raw, name)?;
        let values: Vec<f32> = match entry.dtype {
            DType::FP32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            DType::FP16 => decode_f16_le_bytes_to_f32(bytes)
                .ok_or(CoreError::ArtifactCorrupted("invalid F16 byte length"))?,
            DType::BF16 => decode_bf16_le_bytes_to_f32(bytes)
                .ok_or(CoreError::ArtifactCorrupted("invalid BF16 byte length"))?,
            DType::FP8E4M3 => bytes.iter().copied().map(fp8_e4m3_to_f32).collect(),
            DType::FP8E5M2 => bytes.iter().copied().map(fp8_e5m2_to_f32).collect(),
            DType::INT8 => bytes.iter().map(|&b| f32::from(b as i8)).collect(),
            DType::INT32 => bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect(),
        };
        if values.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite weight value in SafeTensors",
            ));
        }
        Ok(values)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use tensvode_core_dtype::encode_f32_to_bf16_le_bytes;

    #[test]
    fn rejects_unindexed_alignment_hole_and_interoperates_with_official_safetensors() {
        // Contiguity check: [0, 12) followed by 4084-byte hole [4096, 4100) MUST fail!
        let bad_hdr = br#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4096,4100]}}"#;
        let mut raw = Vec::new();
        raw.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(bad_hdr);
        raw.extend_from_slice(&vec![0_u8; 4100]);
        assert!(ParsedSafeTensors::parse_and_validate(&raw).is_err());

        // Official `safetensors::serialize` output with BF16 + F32 tensors loads cleanly!
        let f32_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16_bytes = encode_f32_to_bf16_le_bytes(&[-4.0_f32, 8.5]);
        let views = vec![
            (
                "w_f32",
                TensorView::new(safetensors::Dtype::F32, vec![3], &f32_bytes).unwrap(),
            ),
            (
                "w_bf16",
                TensorView::new(safetensors::Dtype::BF16, vec![2], &bf16_bytes).unwrap(),
            ),
        ];
        let official_bytes = safetensors::serialize(views, &None).unwrap();
        let parsed = ParsedSafeTensors::parse_and_validate(&official_bytes).unwrap();
        assert_eq!(
            parsed.tensor_f32_slice(&official_bytes, "w_f32").unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            parsed
                .tensor_as_f32_checked(&official_bytes, "w_bf16")
                .unwrap(),
            vec![-4.0, 8.5]
        );
    }
}
