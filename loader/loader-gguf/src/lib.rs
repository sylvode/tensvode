//! `tensvode-loader-gguf` — Hardened GGUF v2/v3 full metadata + tensor directory parser with checked
//! integer arithmetic, string/array/KV caps, and non-overlapping 32-byte aligned payload verification.

use std::collections::BTreeMap;
use tensvode_core_dtype::{
    DType, QuantFormat, encode_f32_to_bf16_le_bytes, encode_f32_to_f16_le_bytes, f16_to_f32,
    f32_to_f16,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

pub mod digest;
pub mod iq2s_grid;
pub mod kquants;
pub mod kquants_dot;
pub mod moe_rewrite;
pub mod sharded;
pub mod tokenizer;

pub use digest::{Sha256, bytes_to_hex, sha256_file_hex, sha256_hex};
pub use kquants::{
    BLOCK_NVFP4_BYTES, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I8, GGML_TYPE_I32,
    GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_NVFP4, GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, KVALUES_FP4, KVALUES_IQ4NL, QK_K, QK_NVFP4,
    QK_NVFP4_SUB, decode_ggml_bytes_to_f32, decode_iq2_s_blocks, decode_iq4_nl_blocks,
    decode_iq4_xs_blocks, decode_nvfp4_blocks, decode_q2_k_blocks, decode_q3_k_blocks,
    decode_q4_1_blocks, decode_q4_k_blocks, decode_q5_0_blocks, decode_q5_1_blocks,
    decode_q5_k_blocks, decode_q6_k_blocks, dequantize_nvfp4_row, dequantize_row_ggml,
    dot_nvfp4_f32, get_scale_min_k4, ggml_tensor_byte_len, ggml_type_block_size,
    ggml_type_block_spec, ue4m3_to_f32,
};
pub use kquants_dot::{dot_ggml_row_f32, gemv_ggml_parallel_into};
pub use moe_rewrite::{
    LayerExpertRetainSpec, MoeRewritePlan, RewriteManifest, RewriteShardRecord,
    RewriteTensorRecord, SyntheticQwen4Config, build_synthetic_sharded_qwen4_gguf,
    checked_expert_slab_span, parse_moe_expert_tensor_layer, rewrite_gguf_moe_sharded,
};
pub use sharded::{
    Inkling2LoopMetadata, MAX_GGUF_HEADER_BYTES, ShardedGgufReader, ShardedReadHandle,
    ShardedTensorLocation,
};
pub use tokenizer::{GGML_TOKEN_TYPE_CONTROL, GgufEmbeddedTokenizer, build_gpt2_byte_unicode_maps};

pub const MAX_GGUF_KV_COUNT: u64 = 65_536;
pub const MAX_GGUF_TENSORS: u64 = 65_536;
pub const MAX_GGUF_STRING_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_GGUF_ARRAY_LEN: usize = 65_536;
pub const MAX_GGUF_TOKENIZER_ARRAY_LEN: usize = 1_000_000;
pub const MAX_GGUF_DIMS: u32 = 8;

pub(crate) fn array_len_cap_for_key(key: &str) -> usize {
    if matches!(
        key,
        "tokenizer.ggml.tokens"
            | "tokenizer.ggml.merges"
            | "tokenizer.ggml.token_type"
            | "tokenizer.ggml.scores"
    ) {
        MAX_GGUF_TOKENIZER_ARRAY_LEN
    } else {
        MAX_GGUF_ARRAY_LEN
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufHeaderSummary {
    pub version: u32,
    pub tensor_count: usize,
    pub kv_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufStorageType {
    Dense(DType),
    Quantized(QuantFormat),
    /// Standard GGML quantized wire type IDs not represented in the 5-variant `QuantFormat` enum
    /// (e.g., `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_NL`, `IQ2_S`, `IQ4_XS`, `NVFP4`).
    GgmlType(u32),
}

impl GgufStorageType {
    pub fn from_ggml_type_id(id: u32) -> CoreResult<Self> {
        match id {
            0 => Ok(Self::Dense(DType::FP32)),
            1 => Ok(Self::Dense(DType::FP16)),
            24 => Ok(Self::Dense(DType::INT8)),
            26 => Ok(Self::Dense(DType::INT32)),
            30 => Ok(Self::Dense(DType::BF16)),
            other => {
                if let Some(qf) = QuantFormat::from_gguf_tensor_type_id(other) {
                    Ok(Self::Quantized(qf))
                } else if ggml_type_block_spec(other).is_ok() {
                    Ok(Self::GgmlType(other))
                } else {
                    Err(CoreError::quant(
                        QuantErrorCode::UnknownFormat,
                        "loader-gguf",
                        format!("unsupported GGML tensor type ID {other} in GGUF"),
                    ))
                }
            }
        }
    }

    pub fn byte_len_for_elements(self, num_elements: usize) -> CoreResult<usize> {
        match self {
            Self::Dense(dt) => {
                num_elements
                    .checked_mul(dt.element_bytes())
                    .ok_or(CoreError::ArtifactCorrupted(
                        "GGUF dense tensor byte overflow",
                    ))
            }
            Self::Quantized(qf) => {
                let blk = qf.elements_per_block();
                if num_elements % blk != 0 {
                    return Err(CoreError::ArtifactCorrupted(
                        "GGUF quantized tensor element count not aligned to block size",
                    ));
                }
                (num_elements / blk)
                    .checked_mul(qf.bytes_per_block())
                    .ok_or(CoreError::ArtifactCorrupted(
                        "GGUF quantized tensor byte overflow",
                    ))
            }
            Self::GgmlType(type_id) => ggml_tensor_byte_len(type_id, num_elements),
        }
    }

    /// Returns the standard GGUF wire byte length for `num_elements`.
    ///
    /// Standard GGUF Q4_0 uses 18 bytes per 32-element block (2-byte FP16 scale + 16 packed nibble bytes)
    /// and Q8_0 uses 34 bytes per 32-element block (2-byte FP16 scale + 32 signed 8-bit weights).
    pub fn gguf_wire_byte_len_for_elements(self, num_elements: usize) -> CoreResult<usize> {
        self.byte_len_for_elements(num_elements)
    }
}

/// Standard transformer and MoE model hyperparameters extracted from GGUF metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct GgufModelHyperparams {
    pub architecture: String,
    pub block_count: usize,
    pub embedding_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub feed_forward_length: usize,
    pub expert_feed_forward_length: Option<usize>,
    pub context_length: u32,
    pub rope_freq_base: f32,
    pub rope_dimension_count: Option<usize>,
    pub rms_norm_eps: f32,
    pub expert_count: Option<usize>,
    pub expert_used_count: Option<usize>,
    pub nextn_predict_layers: Option<usize>,
    pub vocab_size: Option<usize>,
    pub tokens: Option<Vec<String>>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensorDescriptor {
    pub name: String,
    pub dimensions: Vec<usize>,
    pub storage: GgufStorageType,
    pub ggml_type: u32,
    pub rel_offset: usize,
    pub byte_len: usize,
}

#[derive(Clone, Debug)]
pub struct ParsedGgufFile {
    pub summary: GgufHeaderSummary,
    pub alignment: usize,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorDescriptor>,
    pub data_section_offset: usize,
}

impl ParsedGgufFile {
    /// Parses and validates a complete GGUF v2/v3 binary buffer.
    pub fn parse_and_validate(raw: &[u8]) -> CoreResult<Self> {
        parse_gguf_complete(raw)
    }

    pub fn tensor_bytes<'a>(&self, raw: &'a [u8], name: &str) -> CoreResult<&'a [u8]> {
        let desc = self.tensors.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested GGUF tensor missing",
        ))?;
        let start = self
            .data_section_offset
            .checked_add(desc.rel_offset)
            .ok_or(CoreError::ArtifactCorrupted("GGUF tensor start overflow"))?;
        let end = start
            .checked_add(desc.byte_len)
            .ok_or(CoreError::ArtifactCorrupted("GGUF tensor end overflow"))?;
        if end > raw.len() {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF tensor payload truncated",
            ));
        }
        Ok(&raw[start..end])
    }

    /// Decodes a tensor payload to finite `f32` values.
    ///
    /// Supports GGUF tensor types:
    /// - `0` (F32), `1` (F16), `30` (BF16)
    /// - `2` (Q4_0), `8` (Q8_0)
    /// - `12` (Q4_K), `13` (Q5_K), `14` (Q6_K)
    /// - `20` (IQ4_NL), `23` (IQ4_XS)
    pub fn decode_tensor_to_f32(&self, raw: &[u8], name: &str) -> CoreResult<Vec<f32>> {
        let desc = self.tensors.get(name).ok_or(CoreError::ArtifactCorrupted(
            "requested GGUF tensor missing",
        ))?;
        let bytes = self.tensor_bytes(raw, name)?;
        let elem_count = desc
            .dimensions
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::ArtifactCorrupted(
                "GGUF tensor element count overflow",
            ))?;
        decode_ggml_bytes_to_f32(desc.ggml_type, bytes, elem_count)
    }

    /// Extracts standard transformer and MoE hyperparameters (including `qwen4exp`) and optional
    /// tokenizer metadata from GGUF KV entries.
    pub fn extract_model_hyperparams(&self) -> CoreResult<GgufModelHyperparams> {
        extract_hyperparams_from_parts(&self.metadata, || {
            self.tensors.get("token_embd.weight").and_then(|desc| {
                desc.dimensions
                    .iter()
                    .copied()
                    .try_fold(1_usize, usize::checked_mul)
            })
        })
    }

    /// Extracts a native embedded ByteLevel BPE tokenizer from `tokenizer.ggml.*` metadata.
    pub fn extract_embedded_tokenizer(&self) -> CoreResult<GgufEmbeddedTokenizer> {
        GgufEmbeddedTokenizer::from_gguf_metadata(&self.metadata)
    }
}

pub(crate) fn extract_hyperparams_from_parts<F>(
    metadata: &BTreeMap<String, GgufValue>,
    token_embd_elems: F,
) -> CoreResult<GgufModelHyperparams>
where
    F: FnOnce() -> Option<usize>,
{
    let architecture = match metadata.get("general.architecture") {
        Some(GgufValue::Str(s)) if !s.is_empty() => s.clone(),
        _ => {
            return Err(CoreError::Config(
                "missing or invalid general.architecture in GGUF metadata",
            ));
        }
    };

    let req_usize = |suffix: &str| -> CoreResult<usize> {
        let key = format!("{architecture}.{suffix}");
        metadata
            .get(&key)
            .and_then(gguf_value_as_usize)
            .filter(|&v| v > 0)
            .ok_or(CoreError::Config(
                "missing or invalid required integer hyperparameter in GGUF metadata",
            ))
    };

    let opt_usize = |suffix: &str| -> Option<usize> {
        let key = format!("{architecture}.{suffix}");
        metadata
            .get(&key)
            .and_then(gguf_value_as_usize)
            .filter(|&v| v > 0)
    };

    let opt_usize_any = |suffix: &str| -> Option<usize> {
        let key = format!("{architecture}.{suffix}");
        metadata.get(&key).and_then(gguf_value_as_usize)
    };

    let opt_f32 = |suffix: &str| -> Option<f32> {
        let key = format!("{architecture}.{suffix}");
        metadata
            .get(&key)
            .and_then(gguf_value_as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
    };

    let opt_usize_or_first = |suffix: &str| -> Option<usize> {
        let key = format!("{architecture}.{suffix}");
        match metadata.get(&key)? {
            GgufValue::Array(arr) => arr.first().and_then(gguf_value_as_usize).filter(|&v| v > 0),
            other => gguf_value_as_usize(other).filter(|&v| v > 0),
        }
    };

    let block_count = req_usize("block_count")?;
    let embedding_length = req_usize("embedding_length")?;
    let head_count = opt_usize_or_first("attention.head_count").ok_or(CoreError::Config(
        "missing or invalid attention.head_count in GGUF metadata",
    ))?;
    let head_count_kv = opt_usize_or_first("attention.head_count_kv").unwrap_or(head_count);
    if head_count_kv == 0 || head_count % head_count_kv != 0 {
        return Err(CoreError::Config(
            "GGUF attention.head_count must be divisible by attention.head_count_kv",
        ));
    }
    let head_dim = opt_usize("attention.key_length").unwrap_or(embedding_length / head_count);
    if head_dim == 0 {
        return Err(CoreError::Config("GGUF derived head_dim must be non-zero"));
    }
    let expert_feed_forward_length = opt_usize("expert_feed_forward_length");
    let feed_forward_length = opt_usize("feed_forward_length")
        .or(expert_feed_forward_length)
        .ok_or(CoreError::Config(
            "missing or invalid feed_forward_length / expert_feed_forward_length in GGUF metadata",
        ))?;
    let context_length = opt_usize("context_length")
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(8192);
    let rope_freq_base = opt_f32("rope.freq_base").unwrap_or(10_000.0);
    let rope_dimension_count = opt_usize("rope.dimension_count");
    let rms_norm_eps = opt_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
    let expert_count = opt_usize("expert_count");
    let expert_used_count = opt_usize("expert_used_count");
    let nextn_predict_layers = opt_usize_any("nextn_predict_layers");

    let tokens = match metadata.get("tokenizer.ggml.tokens") {
        Some(GgufValue::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match item {
                    GgufValue::Str(s) => out.push(s.clone()),
                    _ => {
                        return Err(CoreError::ArtifactCorrupted(
                            "tokenizer.ggml.tokens contains non-string entry",
                        ));
                    }
                }
            }
            if out.is_empty() { None } else { Some(out) }
        }
        Some(_) => {
            return Err(CoreError::ArtifactCorrupted(
                "tokenizer.ggml.tokens must be a string array",
            ));
        }
        None => None,
    };

    let bos_token_id = metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(gguf_value_as_u32);
    let eos_token_id = metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(gguf_value_as_u32);

    let vocab_size = tokens.as_ref().map(Vec::len).or_else(|| {
        let elems = token_embd_elems()?;
        if elems % embedding_length == 0 {
            Some(elems / embedding_length)
        } else {
            None
        }
    });

    Ok(GgufModelHyperparams {
        architecture,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        head_dim,
        feed_forward_length,
        expert_feed_forward_length,
        context_length,
        rope_freq_base,
        rope_dimension_count,
        rms_norm_eps,
        expert_count,
        expert_used_count,
        nextn_predict_layers,
        vocab_size,
        tokens,
        bos_token_id,
        eos_token_id,
    })
}

pub(crate) fn gguf_value_as_u32(val: &GgufValue) -> Option<u32> {
    match val {
        GgufValue::U8(x) => Some(u32::from(*x)),
        GgufValue::U16(x) => Some(u32::from(*x)),
        GgufValue::U32(x) => Some(*x),
        GgufValue::U64(x) => u32::try_from(*x).ok(),
        GgufValue::I8(x) => u32::try_from(*x).ok(),
        GgufValue::I16(x) => u32::try_from(*x).ok(),
        GgufValue::I32(x) => u32::try_from(*x).ok(),
        GgufValue::I64(x) => u32::try_from(*x).ok(),
        _ => None,
    }
}

pub(crate) fn gguf_value_as_usize(val: &GgufValue) -> Option<usize> {
    match val {
        GgufValue::U8(x) => Some(usize::from(*x)),
        GgufValue::U16(x) => Some(usize::from(*x)),
        GgufValue::U32(x) => usize::try_from(*x).ok(),
        GgufValue::U64(x) => usize::try_from(*x).ok(),
        GgufValue::I8(x) => usize::try_from(*x).ok(),
        GgufValue::I16(x) => usize::try_from(*x).ok(),
        GgufValue::I32(x) => usize::try_from(*x).ok(),
        GgufValue::I64(x) => usize::try_from(*x).ok(),
        _ => None,
    }
}

pub(crate) fn gguf_value_as_f32(val: &GgufValue) -> Option<f32> {
    match val {
        GgufValue::F32(x) => Some(*x),
        GgufValue::F64(x) => Some(*x as f32),
        _ => None,
    }
}

pub(crate) fn decode_q4_0_bytes(bytes: &[u8], elem_count: usize) -> CoreResult<Vec<f32>> {
    if elem_count % 32 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q4_0 element count must be divisible by 32",
        ));
    }
    let blocks = elem_count / 32;
    let wire_bytes = blocks
        .checked_mul(18)
        .ok_or(CoreError::ArtifactCorrupted("Q4_0 byte length overflow"))?;
    if bytes.len() == wire_bytes {
        let mut out = vec![0.0_f32; elem_count];
        for (b, chunk) in bytes.chunks_exact(18).enumerate() {
            let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let base = b * 32;
            for j in 0..16 {
                let packed = chunk[2 + j];
                let lo = i32::from(packed & 0x0f) - 8;
                let hi = i32::from(packed >> 4) - 8;
                out[base + j] = (lo as f32) * scale;
                out[base + j + 16] = (hi as f32) * scale;
            }
        }
        return Ok(out);
    }
    if blocks > 0 && bytes.len() == blocks.saturating_mul(20) {
        return Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            "loader-gguf",
            "unproven legacy 20B FP32-scale Q4_0 payload refused; standard GGUF Q4_0 is 18B/block",
        ));
    }
    Err(CoreError::ArtifactCorrupted(
        "GGUF Q4_0 tensor byte length mismatch",
    ))
}

pub(crate) fn decode_q8_0_bytes(bytes: &[u8], elem_count: usize) -> CoreResult<Vec<f32>> {
    if elem_count % 32 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q8_0 element count must be divisible by 32",
        ));
    }
    let blocks = elem_count / 32;
    let wire_bytes = blocks
        .checked_mul(34)
        .ok_or(CoreError::ArtifactCorrupted("Q8_0 byte length overflow"))?;
    if bytes.len() == wire_bytes {
        let mut out = vec![0.0_f32; elem_count];
        for (b, chunk) in bytes.chunks_exact(34).enumerate() {
            let scale = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let base = b * 32;
            for j in 0..32 {
                out[base + j] = f32::from(chunk[2 + j] as i8) * scale;
            }
        }
        return Ok(out);
    }
    if blocks > 0 && bytes.len() == blocks.saturating_mul(36) {
        return Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            "loader-gguf",
            "unproven legacy 36B FP32-scale Q8_0 payload refused; standard GGUF Q8_0 is 34B/block",
        ));
    }
    Err(CoreError::ArtifactCorrupted(
        "GGUF Q8_0 tensor byte length mismatch",
    ))
}

/// Encodes `f32` values (length divisible by 32) into standard GGUF Q4_0 blocks (18 bytes per 32 weights).
pub fn encode_q4_0_blocks(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.len() % 32 != 0 {
        return Err(CoreError::InvalidLayout(
            "Q4_0 encoding requires element count divisible by 32",
        ));
    }
    let mut out = Vec::with_capacity((values.len() / 32) * 18);
    for blk in values.chunks_exact(32) {
        let mut max_abs = 0.0_f32;
        for &v in blk {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault(
                    "cannot encode non-finite value to Q4_0",
                ));
            }
            max_abs = max_abs.max(v.abs());
        }
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        let scale_f16 = f32_to_f16(scale);
        let eff_scale = f16_to_f32(scale_f16);
        if max_abs > 0.0 && (!eff_scale.is_finite() || eff_scale == 0.0) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "loader-gguf",
                "non-zero Q4_0 block FP16 scale underflowed to zero or overflowed",
            ));
        }
        out.extend_from_slice(&scale_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = if eff_scale == 0.0 {
                8_u8
            } else {
                ((blk[j] / eff_scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            let q1 = if eff_scale == 0.0 {
                8_u8
            } else {
                ((blk[j + 16] / eff_scale).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8
            };
            out.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
        }
    }
    Ok(out)
}

/// Encodes `f32` values (length divisible by 32) into standard GGUF Q8_0 blocks (34 bytes per 32 weights).
pub fn encode_q8_0_blocks(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.len() % 32 != 0 {
        return Err(CoreError::InvalidLayout(
            "Q8_0 encoding requires element count divisible by 32",
        ));
    }
    let mut out = Vec::with_capacity((values.len() / 32) * 34);
    for blk in values.chunks_exact(32) {
        let mut max_abs = 0.0_f32;
        for &v in blk {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault(
                    "cannot encode non-finite value to Q8_0",
                ));
            }
            max_abs = max_abs.max(v.abs());
        }
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        let scale_f16 = f32_to_f16(scale);
        let eff_scale = f16_to_f32(scale_f16);
        if max_abs > 0.0 && (!eff_scale.is_finite() || eff_scale == 0.0) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "loader-gguf",
                "non-zero Q8_0 block FP16 scale underflowed to zero or overflowed",
            ));
        }
        out.extend_from_slice(&scale_f16.to_le_bytes());
        for &v in blk {
            let q = if eff_scale == 0.0 {
                0_i8
            } else {
                (v / eff_scale).round_ties_even().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    Ok(out)
}

pub fn parse_gguf_header_hardened(raw: &[u8]) -> CoreResult<GgufHeaderSummary> {
    if raw.len() < 24 || &raw[..4] != b"GGUF" {
        return Err(CoreError::ArtifactCorrupted(
            "invalid or truncated GGUF magic header",
        ));
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != 2 && version != 3 {
        return Err(CoreError::ArtifactCorrupted(
            "unsupported GGUF version (expected v2 or v3)",
        ));
    }
    let tensor_count = u64::from_le_bytes([
        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
    ]);
    let kv_count = u64::from_le_bytes([
        raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
    ]);
    if tensor_count > MAX_GGUF_TENSORS || kv_count > MAX_GGUF_KV_COUNT {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF header exceeds hardened tensor/KV count cap",
        ));
    }
    Ok(GgufHeaderSummary {
        version,
        tensor_count: tensor_count as usize,
        kv_count: kv_count as usize,
    })
}

/// Parses the complete GGUF v2/v3 metadata KV map, tensor directory, and verifies non-overlapping tensor slices.
pub fn parse_gguf_complete(raw: &[u8]) -> CoreResult<ParsedGgufFile> {
    let summary = parse_gguf_header_hardened(raw)?;
    let mut cur = ByteCursor { buf: raw, pos: 24 };

    let mut metadata = BTreeMap::new();
    for _ in 0..summary.kv_count {
        let key = cur.read_string()?;
        let vtype = cur.read_u32()?;
        let max_array_len = array_len_cap_for_key(&key);
        let val = cur.read_value(vtype, 0, max_array_len)?;
        if metadata.insert(key, val).is_some() {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate metadata key in GGUF header",
            ));
        }
    }

    let alignment = match metadata.get("general.alignment") {
        Some(GgufValue::U32(a)) => *a as usize,
        _ => 32_usize,
    };
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 65_536 {
        return Err(CoreError::ArtifactCorrupted(
            "invalid GGUF general.alignment",
        ));
    }

    struct RawTensorEntry {
        name: String,
        dimensions: Vec<usize>,
        elem_count: usize,
        storage: GgufStorageType,
        ggml_type: u32,
        rel_offset: usize,
    }

    let mut raw_entries = Vec::with_capacity(summary.tensor_count);
    for _ in 0..summary.tensor_count {
        let name = cur.read_string()?;
        let ndims = cur.read_u32()?;
        if ndims == 0 || ndims > MAX_GGUF_DIMS {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF tensor ndims outside [1, 8]",
            ));
        }
        let mut dimensions = Vec::with_capacity(ndims as usize);
        let mut elem_count = 1_usize;
        for _ in 0..ndims {
            let d = usize::try_from(cur.read_u64()?)
                .map_err(|_| CoreError::ArtifactCorrupted("GGUF dimension overflow"))?;
            if d == 0 {
                return Err(CoreError::ArtifactCorrupted(
                    "zero dimension in GGUF tensor",
                ));
            }
            elem_count = elem_count
                .checked_mul(d)
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF element product overflow",
                ))?;
            dimensions.push(d);
        }
        let type_id = cur.read_u32()?;
        let _ = ggml_type_block_spec(type_id)?;
        let storage = GgufStorageType::from_ggml_type_id(type_id)?;
        let rel_offset = usize::try_from(cur.read_u64()?)
            .map_err(|_| CoreError::ArtifactCorrupted("GGUF offset overflow"))?;
        if rel_offset % alignment != 0 {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF tensor offset violates general.alignment",
            ));
        }
        raw_entries.push(RawTensorEntry {
            name,
            dimensions,
            elem_count,
            storage,
            ggml_type: type_id,
            rel_offset,
        });
    }

    let data_section_offset = if summary.tensor_count == 0 {
        cur.pos
    } else {
        cur.pos.div_ceil(alignment) * alignment
    };
    if data_section_offset > raw.len() {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF data section alignment padding truncated",
        ));
    }

    let mut order: Vec<usize> = (0..raw_entries.len()).collect();
    order.sort_unstable_by_key(|&idx| raw_entries[idx].rel_offset);

    let mut tensors = BTreeMap::new();
    let mut prev_end = 0_usize;
    for &idx in &order {
        let entry = &raw_entries[idx];
        let byte_len = ggml_tensor_byte_len(entry.ggml_type, entry.elem_count)?;
        if entry.rel_offset < prev_end {
            return Err(CoreError::ArtifactCorrupted(
                "overlapping tensor payloads in GGUF data section",
            ));
        }
        let rel_end = entry
            .rel_offset
            .checked_add(byte_len)
            .ok_or(CoreError::ArtifactCorrupted("GGUF tensor end overflow"))?;
        let abs_end =
            data_section_offset
                .checked_add(rel_end)
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF absolute tensor end overflow",
                ))?;
        if abs_end > raw.len() {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF tensor payload exceeds file bounds",
            ));
        }
        prev_end = rel_end;
        if tensors
            .insert(
                entry.name.clone(),
                GgufTensorDescriptor {
                    name: entry.name.clone(),
                    dimensions: entry.dimensions.clone(),
                    storage: entry.storage,
                    ggml_type: entry.ggml_type,
                    rel_offset: entry.rel_offset,
                    byte_len,
                },
            )
            .is_some()
        {
            return Err(CoreError::ArtifactCorrupted(
                "duplicate tensor name in GGUF directory",
            ));
        }
    }

    Ok(ParsedGgufFile {
        summary,
        alignment,
        metadata,
        tensors,
        data_section_offset,
    })
}

#[derive(Clone, Debug)]
struct PendingWriterTensor {
    name: String,
    dimensions: Vec<usize>,
    type_id: u32,
    raw_bytes: Vec<u8>,
}

/// Lightweight GGUF v3 binary writer producing 32-byte aligned single-file GGUF artifacts.
#[derive(Clone, Debug)]
pub struct GgufV3Writer {
    alignment: usize,
    kv_entries: Vec<(String, GgufValue)>,
    tensors: Vec<PendingWriterTensor>,
}

impl Default for GgufV3Writer {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufV3Writer {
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

    pub fn add_f32_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        values: &[f32],
    ) -> CoreResult<()> {
        let elems = checked_dim_product(&dimensions)?;
        if elems != values.len() {
            return Err(CoreError::InvalidLayout(
                "GGUF F32 tensor element count mismatch",
            ));
        }
        let mut raw_bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            if !v.is_finite() {
                return Err(CoreError::NumericalFault(
                    "refusing to write non-finite F32 weight to GGUF",
                ));
            }
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push(PendingWriterTensor {
            name: name.into(),
            dimensions,
            type_id: 0,
            raw_bytes,
        });
        Ok(())
    }

    pub fn add_f16_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        values: &[f32],
    ) -> CoreResult<()> {
        let elems = checked_dim_product(&dimensions)?;
        if elems != values.len() {
            return Err(CoreError::InvalidLayout(
                "GGUF F16 tensor element count mismatch",
            ));
        }
        let raw_bytes = encode_f32_to_f16_le_bytes(values);
        self.tensors.push(PendingWriterTensor {
            name: name.into(),
            dimensions,
            type_id: 1,
            raw_bytes,
        });
        Ok(())
    }

    pub fn add_bf16_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        values: &[f32],
    ) -> CoreResult<()> {
        let elems = checked_dim_product(&dimensions)?;
        if elems != values.len() {
            return Err(CoreError::InvalidLayout(
                "GGUF BF16 tensor element count mismatch",
            ));
        }
        let raw_bytes = encode_f32_to_bf16_le_bytes(values);
        self.tensors.push(PendingWriterTensor {
            name: name.into(),
            dimensions,
            type_id: 30,
            raw_bytes,
        });
        Ok(())
    }

    pub fn add_q4_0_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        values: &[f32],
    ) -> CoreResult<()> {
        let elems = checked_dim_product(&dimensions)?;
        if elems != values.len() {
            return Err(CoreError::InvalidLayout(
                "GGUF Q4_0 tensor element count mismatch",
            ));
        }
        let raw_bytes = encode_q4_0_blocks(values)?;
        self.tensors.push(PendingWriterTensor {
            name: name.into(),
            dimensions,
            type_id: 2,
            raw_bytes,
        });
        Ok(())
    }

    pub fn add_q8_0_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        values: &[f32],
    ) -> CoreResult<()> {
        let elems = checked_dim_product(&dimensions)?;
        if elems != values.len() {
            return Err(CoreError::InvalidLayout(
                "GGUF Q8_0 tensor element count mismatch",
            ));
        }
        let raw_bytes = encode_q8_0_blocks(values)?;
        self.tensors.push(PendingWriterTensor {
            name: name.into(),
            dimensions,
            type_id: 8,
            raw_bytes,
        });
        Ok(())
    }

    pub fn add_raw_tensor(
        &mut self,
        name: impl Into<String>,
        dimensions: Vec<usize>,
        ggml_type: u32,
        raw_bytes: Vec<u8>,
    ) -> CoreResult<()> {
        let elems = checked_dim_product(&dimensions)?;
        let expected_len = ggml_tensor_byte_len(ggml_type, elems)?;
        if raw_bytes.len() != expected_len {
            return Err(CoreError::InvalidLayout(
                "GGUF raw tensor byte length mismatch",
            ));
        }
        self.tensors.push(PendingWriterTensor {
            name: name.into(),
            dimensions,
            type_id: ggml_type,
            raw_bytes,
        });
        Ok(())
    }

    /// Serializes the GGUF v3 stream with 32-byte aligned tensor payloads.
    pub fn serialize(&self) -> CoreResult<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv_entries.len() as u64).to_le_bytes());

        for (k, v) in &self.kv_entries {
            write_gguf_str(&mut out, k);
            write_gguf_value_typed(&mut out, v)?;
        }

        let mut rel_offsets = Vec::with_capacity(self.tensors.len());
        let mut cur_rel = 0_usize;
        for t in &self.tensors {
            cur_rel = cur_rel.div_ceil(self.alignment) * self.alignment;
            rel_offsets.push(cur_rel);
            cur_rel = cur_rel
                .checked_add(t.raw_bytes.len())
                .ok_or(CoreError::InvalidLayout("GGUF data section overflow"))?;
        }

        for (t, &rel_off) in self.tensors.iter().zip(rel_offsets.iter()) {
            write_gguf_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dimensions.len() as u32).to_le_bytes());
            for &d in &t.dimensions {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&t.type_id.to_le_bytes());
            out.extend_from_slice(&(rel_off as u64).to_le_bytes());
        }

        if !self.tensors.is_empty() {
            let pad_to = out.len().div_ceil(self.alignment) * self.alignment;
            out.resize(pad_to, 0);
            let data_base = out.len();
            for (t, &rel_off) in self.tensors.iter().zip(rel_offsets.iter()) {
                let target = data_base + rel_off;
                if out.len() < target {
                    out.resize(target, 0);
                }
                out.extend_from_slice(&t.raw_bytes);
            }
        }
        Ok(out)
    }
}

fn checked_dim_product(dimensions: &[usize]) -> CoreResult<usize> {
    if dimensions.is_empty() || dimensions.len() > MAX_GGUF_DIMS as usize {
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

pub(crate) fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn gguf_type_tag(v: &GgufValue) -> u32 {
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

pub(crate) fn write_gguf_value_typed(out: &mut Vec<u8>, v: &GgufValue) -> CoreResult<()> {
    out.extend_from_slice(&gguf_type_tag(v).to_le_bytes());
    write_gguf_value_raw(out, v)
}

fn write_gguf_value_raw(out: &mut Vec<u8>, v: &GgufValue) -> CoreResult<()> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Bool(b) => out.push(u8::from(*b)),
        GgufValue::Str(s) => write_gguf_str(out, s),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Array(items) => {
            let elem_tag = items.first().map_or(8, gguf_type_tag);
            for item in items {
                if gguf_type_tag(item) != elem_tag || matches!(item, GgufValue::Array(_)) {
                    return Err(CoreError::InvalidLayout(
                        "GGUF arrays must be homogeneous and non-nested",
                    ));
                }
            }
            out.extend_from_slice(&elem_tag.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_gguf_value_raw(out, item)?;
            }
        }
    }
    Ok(())
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn take(&mut self, n: usize) -> CoreResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(CoreError::ArtifactCorrupted("GGUF cursor overflow"))?;
        if end > self.buf.len() {
            return Err(CoreError::ArtifactCorrupted("truncated GGUF stream"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> CoreResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> CoreResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> CoreResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> CoreResult<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> CoreResult<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| CoreError::ArtifactCorrupted("GGUF string length overflow"))?;
        if len > MAX_GGUF_STRING_BYTES {
            return Err(CoreError::ArtifactCorrupted(
                "GGUF string exceeds MAX_GGUF_STRING_BYTES cap",
            ));
        }
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(ToOwned::to_owned)
            .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 string in GGUF"))
    }

    fn read_value(&mut self, vtype: u32, depth: u8, max_array_len: usize) -> CoreResult<GgufValue> {
        if depth > 1 {
            return Err(CoreError::ArtifactCorrupted(
                "nested GGUF arrays forbidden by hardened parser",
            ));
        }
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => match self.read_u8()? {
                0 => Ok(GgufValue::Bool(false)),
                1 => Ok(GgufValue::Bool(true)),
                _ => Err(CoreError::ArtifactCorrupted("non-canonical GGUF bool byte")),
            },
            8 => Ok(GgufValue::Str(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)
                    .map_err(|_| CoreError::ArtifactCorrupted("GGUF array count overflow"))?;
                if count > max_array_len {
                    return Err(CoreError::ArtifactCorrupted(
                        "GGUF array length exceeds hardened cap",
                    ));
                }
                let mut arr = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    arr.push(self.read_value(elem_type, depth + 1, max_array_len)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            _ => Err(CoreError::ArtifactCorrupted(
                "unknown GGUF metadata value type",
            )),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn hardened_parser_rejects_excessive_counts_and_truncated_streams() {
        let mut bad = Vec::new();
        bad.extend_from_slice(b"GGUF");
        bad.extend_from_slice(&3_u32.to_le_bytes());
        bad.extend_from_slice(&(MAX_GGUF_TENSORS + 1).to_le_bytes());
        bad.extend_from_slice(&0_u64.to_le_bytes());
        assert!(matches!(
            parse_gguf_header_hardened(&bad),
            Err(CoreError::ArtifactCorrupted(_))
        ));
    }

    #[test]
    fn roundtrips_synthetic_gguf_v3_with_f32_f16_bf16_q4_0_q8_0_and_hyperparams() {
        let mut writer = GgufV3Writer::new();
        writer.add_metadata("general.architecture", GgufValue::Str("qwen2".to_string()));
        writer.add_metadata("qwen2.block_count", GgufValue::U32(2));
        writer.add_metadata("qwen2.embedding_length", GgufValue::U32(32));
        writer.add_metadata("qwen2.attention.head_count", GgufValue::U32(4));
        writer.add_metadata("qwen2.attention.head_count_kv", GgufValue::U32(2));
        writer.add_metadata("qwen2.feed_forward_length", GgufValue::U32(64));
        writer.add_metadata("qwen2.context_length", GgufValue::U32(2048));
        writer.add_metadata("qwen2.rope.freq_base", GgufValue::F32(1_000_000.0));
        writer.add_metadata(
            "qwen2.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        writer.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::Str("<bos>".to_string()),
                GgufValue::Str("hello".to_string()),
                GgufValue::Str("world".to_string()),
                GgufValue::Str("<eos>".to_string()),
            ]),
        );
        writer.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
        writer.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(3));

        let f32_vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let f16_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.5).collect();
        let bf16_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.5).collect();
        let q4_vals: Vec<f32> = (0..64).map(|i| ((i % 15) as f32 - 7.0) * 0.1).collect();
        let q8_vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.05).collect();

        writer
            .add_f32_tensor("output_norm.weight", vec![32], &f32_vals)
            .unwrap();
        writer
            .add_f16_tensor("blk.0.attn_norm.weight", vec![16], &f16_vals)
            .unwrap();
        writer
            .add_bf16_tensor("blk.0.ffn_norm.weight", vec![16], &bf16_vals)
            .unwrap();
        writer
            .add_q4_0_tensor("blk.0.attn_q.weight", vec![32, 2], &q4_vals)
            .unwrap();
        writer
            .add_q8_0_tensor("blk.0.attn_k.weight", vec![32, 1], &q8_vals)
            .unwrap();

        let bytes = writer.serialize().unwrap();
        let parsed = ParsedGgufFile::parse_and_validate(&bytes).unwrap();
        let hp = parsed.extract_model_hyperparams().unwrap();
        assert_eq!(hp.architecture, "qwen2");
        assert_eq!(hp.block_count, 2);
        assert_eq!(hp.embedding_length, 32);
        assert_eq!(hp.head_count, 4);
        assert_eq!(hp.head_count_kv, 2);
        assert_eq!(hp.head_dim, 8);
        assert_eq!(hp.feed_forward_length, 64);
        assert_eq!(hp.context_length, 2048);
        assert!((hp.rope_freq_base - 1_000_000.0).abs() < 1.0);
        assert!((hp.rms_norm_eps - 1e-6).abs() < 1e-10);
        assert_eq!(hp.vocab_size, Some(4));
        assert_eq!(hp.bos_token_id, Some(0));
        assert_eq!(hp.eos_token_id, Some(3));

        assert_eq!(
            parsed
                .decode_tensor_to_f32(&bytes, "output_norm.weight")
                .unwrap(),
            f32_vals
        );
        assert_eq!(
            parsed
                .decode_tensor_to_f32(&bytes, "blk.0.attn_norm.weight")
                .unwrap(),
            f16_vals
        );
        assert_eq!(
            parsed
                .decode_tensor_to_f32(&bytes, "blk.0.ffn_norm.weight")
                .unwrap(),
            bf16_vals
        );

        let decoded_q4 = parsed
            .decode_tensor_to_f32(&bytes, "blk.0.attn_q.weight")
            .unwrap();
        assert_eq!(decoded_q4.len(), q4_vals.len());
        for (a, b) in decoded_q4.iter().zip(q4_vals.iter()) {
            assert!((a - b).abs() < 0.05, "q4 mismatch: {a} vs {b}");
        }

        let decoded_q8 = parsed
            .decode_tensor_to_f32(&bytes, "blk.0.attn_k.weight")
            .unwrap();
        assert_eq!(decoded_q8.len(), q8_vals.len());
        for (a, b) in decoded_q8.iter().zip(q8_vals.iter()) {
            assert!((a - b).abs() < 0.02, "q8 mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn parsed_gguf_delegates_kquants_and_iq4_decoding() {
        let mut writer = GgufV3Writer::new();
        writer.add_metadata("general.architecture", GgufValue::Str("qwen2".to_string()));

        let mut q4k = vec![0_u8; 144];
        q4k[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        q4k[4] = 1;
        q4k[16] = 0x24;

        let mut q5k = vec![0_u8; 176];
        q5k[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        q5k[4] = 1;
        q5k[16] = 1;
        q5k[48] = 0x03;

        let mut q6k = vec![0_u8; 210];
        q6k[0] = 0x05;
        q6k[128] = 0x02;
        q6k[192] = 1;
        q6k[208..210].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());

        let mut iq4nl = vec![0_u8; 18];
        iq4nl[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        iq4nl[2] = 0x80;

        let mut iq4xs = vec![0_u8; 136];
        iq4xs[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        iq4xs[2..4].copy_from_slice(&2_u16.to_le_bytes()); // ls_hi = 32
        iq4xs[4] = 1; // ls = 33 -> dl = 1.0
        iq4xs[8] = 0x98;

        writer
            .add_raw_tensor("t.q4k", vec![256], GGML_TYPE_Q4_K, q4k)
            .unwrap();
        writer
            .add_raw_tensor("t.q5k", vec![256], GGML_TYPE_Q5_K, q5k)
            .unwrap();
        writer
            .add_raw_tensor("t.q6k", vec![256], GGML_TYPE_Q6_K, q6k)
            .unwrap();
        writer
            .add_raw_tensor("t.iq4nl", vec![32], GGML_TYPE_IQ4_NL, iq4nl)
            .unwrap();
        writer
            .add_raw_tensor("t.iq4xs", vec![256], GGML_TYPE_IQ4_XS, iq4xs)
            .unwrap();

        let bytes = writer.serialize().unwrap();
        let parsed = ParsedGgufFile::parse_and_validate(&bytes).unwrap();

        let d_q4k = parsed.decode_tensor_to_f32(&bytes, "t.q4k").unwrap();
        assert!((d_q4k[0] - 4.0).abs() < 1e-6);

        let d_q5k = parsed.decode_tensor_to_f32(&bytes, "t.q5k").unwrap();
        assert!((d_q5k[0] - 19.0).abs() < 1e-6);

        let d_q6k = parsed.decode_tensor_to_f32(&bytes, "t.q6k").unwrap();
        assert!((d_q6k[0] - 5.0).abs() < 1e-6);

        let d_iq4nl = parsed.decode_tensor_to_f32(&bytes, "t.iq4nl").unwrap();
        assert!((d_iq4nl[0] - f32::from(KVALUES_IQ4NL[0])).abs() < 1e-6);
        assert!((d_iq4nl[16] - f32::from(KVALUES_IQ4NL[8])).abs() < 1e-6);

        let d_iq4xs = parsed.decode_tensor_to_f32(&bytes, "t.iq4xs").unwrap();
        assert!((d_iq4xs[0] - f32::from(KVALUES_IQ4NL[8])).abs() < 1e-6);
        assert!((d_iq4xs[16] - f32::from(KVALUES_IQ4NL[9])).abs() < 1e-6);
    }

    #[test]
    fn d01_two_tensor_aligned_q4_0_and_q8_0_roundtrip_exact_half_and_rejects_ambiguous_legacy() {
        // Construct exact 0.5 weights for both first and last tensors in 32B-aligned GGUF streams.
        let mut q4_blk = vec![0_u8; 18];
        q4_blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q4_blk[2..18].fill(0x99); // lo = 9-8 = +1 -> 0.5, hi = 9-8 = +1 -> 0.5

        let mut q8_blk = vec![0_u8; 34];
        q8_blk[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q8_blk[2..34].fill(2); // 2 * 0.25 = 0.5

        let mut w_q4 = GgufV3Writer::new();
        w_q4.add_metadata("general.architecture", GgufValue::Str("qwen2".to_string()));
        w_q4.add_raw_tensor("first.q4", vec![32], GGML_TYPE_Q4_0, q4_blk.clone())
            .unwrap();
        w_q4.add_raw_tensor("last.q4", vec![32], GGML_TYPE_Q4_0, q4_blk)
            .unwrap();
        let bytes_q4 = w_q4.serialize().unwrap();
        let parsed_q4 = ParsedGgufFile::parse_and_validate(&bytes_q4).unwrap();
        assert_eq!(parsed_q4.tensors.get("first.q4").unwrap().byte_len, 18);
        assert_eq!(parsed_q4.tensors.get("last.q4").unwrap().byte_len, 18);
        assert_eq!(
            parsed_q4
                .decode_tensor_to_f32(&bytes_q4, "first.q4")
                .unwrap(),
            vec![0.5_f32; 32]
        );
        assert_eq!(
            parsed_q4
                .decode_tensor_to_f32(&bytes_q4, "last.q4")
                .unwrap(),
            vec![0.5_f32; 32]
        );

        let mut w_q8 = GgufV3Writer::new();
        w_q8.add_metadata("general.architecture", GgufValue::Str("qwen2".to_string()));
        w_q8.add_raw_tensor("first.q8", vec![32], GGML_TYPE_Q8_0, q8_blk.clone())
            .unwrap();
        w_q8.add_raw_tensor("last.q8", vec![32], GGML_TYPE_Q8_0, q8_blk)
            .unwrap();
        let bytes_q8 = w_q8.serialize().unwrap();
        let parsed_q8 = ParsedGgufFile::parse_and_validate(&bytes_q8).unwrap();
        assert_eq!(parsed_q8.tensors.get("first.q8").unwrap().byte_len, 34);
        assert_eq!(parsed_q8.tensors.get("last.q8").unwrap().byte_len, 34);
        assert_eq!(
            parsed_q8
                .decode_tensor_to_f32(&bytes_q8, "first.q8")
                .unwrap(),
            vec![0.5_f32; 32]
        );
        assert_eq!(
            parsed_q8
                .decode_tensor_to_f32(&bytes_q8, "last.q8")
                .unwrap(),
            vec![0.5_f32; 32]
        );

        // Unproven legacy 20B Q4_0 / 36B Q8_0 payloads must fail with AmbiguousLegacy (exit 51).
        let legacy_q4 = vec![0_u8; 20];
        assert_eq!(
            decode_ggml_bytes_to_f32(GGML_TYPE_Q4_0, &legacy_q4, 32)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::AmbiguousLegacy)
        );
        let legacy_q8 = vec![0_u8; 36];
        assert_eq!(
            decode_ggml_bytes_to_f32(GGML_TYPE_Q8_0, &legacy_q8, 32)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::AmbiguousLegacy)
        );
    }

    #[test]
    fn d02_and_q56_unknown_type_id_fails_type_30_is_bf16_and_iq2_s_roundtrips() {
        // Type 30 strictly decodes as Dense(BF16), NEVER NF4.
        assert_eq!(
            GgufStorageType::from_ggml_type_id(30).unwrap(),
            GgufStorageType::Dense(DType::BF16)
        );
        // Unknown type_id fails cleanly with UnknownFormat (exit 50), NEVER defaults to Q4K.
        assert_eq!(
            GgufStorageType::from_ggml_type_id(99)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::UnknownFormat)
        );
        assert_eq!(
            GgufStorageType::from_ggml_type_id(GGML_TYPE_IQ2_S).unwrap(),
            GgufStorageType::GgmlType(GGML_TYPE_IQ2_S)
        );

        // Craft raw GGUF with unknown type_id = 99 -> parse_gguf_complete MUST return UnknownFormat!
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3_u32.to_le_bytes());
        raw.extend_from_slice(&1_u64.to_le_bytes()); // 1 tensor
        raw.extend_from_slice(&0_u64.to_le_bytes()); // 0 kv
        write_gguf_str(&mut raw, "bad.weight");
        raw.extend_from_slice(&1_u32.to_le_bytes()); // ndims = 1
        raw.extend_from_slice(&32_u64.to_le_bytes()); // dim = 32
        raw.extend_from_slice(&99_u32.to_le_bytes()); // unknown type_id
        raw.extend_from_slice(&0_u64.to_le_bytes()); // rel_offset
        let err = ParsedGgufFile::parse_and_validate(&raw).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::UnknownFormat));

        // Craft GGUF with BF16 (type 30) and IQ2_S (type 22) -> both parse and decode cleanly!
        let mut writer = GgufV3Writer::new();
        writer.add_metadata("general.architecture", GgufValue::Str("qwen2".to_string()));
        writer
            .add_bf16_tensor("norm.bf16", vec![4], &[1.0, -2.5, 0.25, 4.0])
            .unwrap();
        let mut iq2s = vec![0_u8; 82];
        iq2s[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        iq2s[74] = 0x01; // scales[0] lo = 1 -> db0 = 1.0 * 1.5 * 0.25 = 0.375; grid[0] = [8; 8] -> 3.0
        writer
            .add_raw_tensor("blk.0.iq2s", vec![256], GGML_TYPE_IQ2_S, iq2s)
            .unwrap();
        let bytes = writer.serialize().unwrap();
        let parsed = ParsedGgufFile::parse_and_validate(&bytes).unwrap();
        assert_eq!(
            parsed.tensors.get("norm.bf16").unwrap().storage,
            GgufStorageType::Dense(DType::BF16)
        );
        assert_eq!(
            parsed.decode_tensor_to_f32(&bytes, "norm.bf16").unwrap(),
            vec![1.0, -2.5, 0.25, 4.0]
        );
        let dec_iq2s = parsed.decode_tensor_to_f32(&bytes, "blk.0.iq2s").unwrap();
        assert!((dec_iq2s[0] - 3.0).abs() < 1e-6);
    }
}
