//! `tensvode-export-gguf` — Self-contained GGUF v3 artifact writer bundling architecture hyperparameters,
//! tokenizer vocabulary, and 32-byte aligned dense/quantized tensor blocks.

use tensvode_core_dtype::{DType, QuantFormat};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{GgufStorageType, GgufValue};

pub mod bundle_export;
pub mod channel_quant;
pub mod subnet_extract;

pub use bundle_export::{
    BundleKind, InversePatchBundle, InversePatchKind, IsolatedVerificationReceipt,
    RemovedTensorSlabs, RestoreReceipt, ShardRestoreSpec, StandaloneBundleManifest,
    apply_inverse_patch_to_restore, export_standalone_bundle, verify_isolated_bundle,
};
pub use channel_quant::{
    ExpertActivation, NarrowedExpertWeights, NarrowingMode, QuantLayoutId,
    copy_or_transcode_quant_bytes, decode_quant_layout_to_f32, encode_f32_to_quant_layout,
    encode_tv_q4_0_adjacent, eval_expert_forward_reference, narrow_expert_channels,
    transcode_q4_0_gguf_to_tv, transcode_q4_0_tv_to_gguf,
};
pub use subnet_extract::{
    ExtractedSubnetBundle, IsolatedSubnetRuntime, SubnetForwardPair, TrainedSharedExpert,
    TrainedSupernetExpert, TrainedSupernetPool, extract_subnet_bundle,
    reinsert_subnet_experts_into_target, reload_isolated_subnet,
};

#[derive(Clone, Debug)]
struct PendingGgufTensor {
    name: String,
    dimensions: Vec<usize>,
    storage: GgufStorageType,
    raw_bytes: Vec<u8>,
}

/// Deterministic GGUF v3 bundle builder producing 32-byte aligned single-file edge inference artifacts.
#[derive(Clone, Debug)]
pub struct GgufV3Builder {
    alignment: usize,
    kv_entries: Vec<(String, GgufValue)>,
    tensors: Vec<PendingGgufTensor>,
}

impl Default for GgufV3Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufV3Builder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            alignment: 32,
            kv_entries: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_metadata(&mut self, key: impl Into<String>, value: GgufValue) {
        self.kv_entries.push((key.into(), value));
    }

    pub fn add_arch_and_vocab(
        &mut self,
        arch: &str,
        context_length: u32,
        embedding_length: u32,
        block_count: u32,
        vocab_tokens: &[String],
    ) {
        self.add_metadata("general.architecture", GgufValue::Str(arch.to_string()));
        self.add_metadata("general.alignment", GgufValue::U32(self.alignment as u32));
        self.add_metadata(
            format!("{arch}.context_length"),
            GgufValue::U32(context_length),
        );
        self.add_metadata(
            format!("{arch}.embedding_length"),
            GgufValue::U32(embedding_length),
        );
        self.add_metadata(format!("{arch}.block_count"), GgufValue::U32(block_count));
        self.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vocab_tokens.iter().cloned().map(GgufValue::Str).collect()),
        );
    }

    pub fn add_f32_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        values: &[f32],
    ) -> CoreResult<()> {
        let elems = check_dims(&dimensions)?;
        if elems != values.len() {
            return Err(CoreError::InvalidLayout(
                "GGUF f32 tensor element count mismatch",
            ));
        }
        let mut raw_bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault(
                    "refusing to export non-finite f32 weight into GGUF",
                ));
            }
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push(PendingGgufTensor {
            name: name.into(),
            dimensions,
            storage: GgufStorageType::Dense(DType::FP32),
            raw_bytes,
        });
        Ok(())
    }

    pub fn add_quantized_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        format: QuantFormat,
        raw_blocks: Vec<u8>,
    ) -> CoreResult<()> {
        let elems = check_dims(&dimensions)?;
        let storage = GgufStorageType::Quantized(format);
        let expected_bytes = storage.byte_len_for_elements(elems)?;
        if raw_blocks.len() != expected_bytes {
            return Err(CoreError::InvalidLayout(
                "GGUF quantized tensor byte count mismatch",
            ));
        }
        self.tensors.push(PendingGgufTensor {
            name: name.into(),
            dimensions,
            storage,
            raw_bytes: raw_blocks,
        });
        Ok(())
    }

    /// Serializes the complete GGUF v3 binary stream with 32-byte aligned tensor offsets.
    pub fn serialize(&self) -> CoreResult<Vec<u8>> {
        let mut out =
            build_minimal_gguf_v3_header(self.tensors.len() as u64, self.kv_entries.len() as u64);
        for (k, v) in &self.kv_entries {
            write_gguf_string(&mut out, k);
            write_typed_gguf_value(&mut out, v)?;
        }

        let mut rel_offsets = Vec::with_capacity(self.tensors.len());
        let mut cur_rel = 0_usize;
        for t in &self.tensors {
            cur_rel = cur_rel.div_ceil(self.alignment) * self.alignment;
            rel_offsets.push(cur_rel);
            cur_rel = cur_rel
                .checked_add(t.raw_bytes.len())
                .ok_or(CoreError::InvalidLayout("GGUF data section size overflow"))?;
        }

        for (t, &rel_off) in self.tensors.iter().zip(rel_offsets.iter()) {
            write_gguf_string(&mut out, &t.name);
            out.extend_from_slice(&(t.dimensions.len() as u32).to_le_bytes());
            for &d in &t.dimensions {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            let type_id: u32 = match t.storage {
                GgufStorageType::Dense(DType::FP32) => 0,
                GgufStorageType::Dense(DType::FP16) => 1,
                GgufStorageType::Dense(DType::INT8) => 24,
                GgufStorageType::Dense(DType::INT32) => 26,
                GgufStorageType::Dense(_) => {
                    return Err(CoreError::Unsupported(
                        "unsupported dense DType in GGUF writer",
                    ));
                }
                GgufStorageType::Quantized(qf) => qf.gguf_tensor_type_id(),
            };
            out.extend_from_slice(&type_id.to_le_bytes());
            out.extend_from_slice(&(rel_off as u64).to_le_bytes());
        }

        if !self.tensors.is_empty() {
            let pad_to = out.len().div_ceil(self.alignment) * self.alignment;
            out.resize(pad_to, 0);
            let data_base = out.len();
            for (t, &rel_off) in self.tensors.iter().zip(rel_offsets.iter()) {
                let target_pos = data_base + rel_off;
                if out.len() < target_pos {
                    out.resize(target_pos, 0);
                }
                out.extend_from_slice(&t.raw_bytes);
            }
        }
        Ok(out)
    }
}

fn check_dims(dimensions: &[usize]) -> CoreResult<usize> {
    if dimensions.is_empty() || dimensions.len() > 8 {
        return Err(CoreError::InvalidLayout(
            "GGUF tensor rank must be in 1..=8",
        ));
    }
    let mut prod = 1_usize;
    for &d in dimensions {
        if d == 0 {
            return Err(CoreError::InvalidLayout(
                "GGUF tensor dimension must be >= 1",
            ));
        }
        prod = prod
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("GGUF dimension product overflow"))?;
    }
    Ok(prod)
}

fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn gguf_value_type_tag(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::Str(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_typed_gguf_value(out: &mut Vec<u8>, v: &GgufValue) -> CoreResult<()> {
    out.extend_from_slice(&gguf_value_type_tag(v).to_le_bytes());
    write_raw_gguf_value(out, v)
}

fn write_raw_gguf_value(out: &mut Vec<u8>, v: &GgufValue) -> CoreResult<()> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Bool(b) => out.push(u8::from(*b)),
        GgufValue::Str(s) => write_gguf_string(out, s),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Array(items) => {
            let elem_tag = items.first().map_or(8, gguf_value_type_tag);
            for item in items {
                if gguf_value_type_tag(item) != elem_tag || matches!(item, GgufValue::Array(_)) {
                    return Err(CoreError::InvalidLayout(
                        "GGUF arrays must be homogeneous and non-nested",
                    ));
                }
            }
            out.extend_from_slice(&elem_tag.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_raw_gguf_value(out, item)?;
            }
        }
    }
    Ok(())
}

#[must_use]
pub fn build_minimal_gguf_v3_header(tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_loader_gguf::parse_gguf_complete;

    #[test]
    fn gguf_v3_builder_roundtrips_metadata_vocab_and_quantized_tensors() {
        let mut builder = GgufV3Builder::new();
        builder.add_arch_and_vocab(
            "tv-sec-hybrid",
            4096,
            128,
            3,
            &[
                "<bos>".to_string(),
                "SELECT".to_string(),
                "DROP".to_string(),
            ],
        );
        builder
            .add_f32_tensor("output_norm.weight", vec![4], &[1.0, 1.25, 0.75, 1.5])
            .unwrap();
        let mut q8_block = vec![0_u8; 36];
        q8_block[0..4].copy_from_slice(&0.125_f32.to_le_bytes());
        q8_block[4..36].fill(4);
        builder
            .add_quantized_tensor(
                "blk.0.attn_q.weight",
                vec![1, 32],
                QuantFormat::Q80,
                q8_block.clone(),
            )
            .unwrap();

        let bytes = builder.serialize().unwrap();
        let parsed = parse_gguf_complete(&bytes).unwrap();
        assert_eq!(parsed.summary.version, 3);
        assert_eq!(parsed.summary.tensor_count, 2);
        assert_eq!(
            parsed.metadata.get("general.architecture"),
            Some(&GgufValue::Str("tv-sec-hybrid".to_string()))
        );
        assert_eq!(
            parsed.tensor_bytes(&bytes, "blk.0.attn_q.weight").unwrap(),
            &q8_block[..]
        );
    }
}
