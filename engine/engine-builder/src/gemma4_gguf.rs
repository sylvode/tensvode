//! Native Gemma 4 GGUF inference engine (`general.architecture == "gemma4"`).
//!
//! Supports Apple Silicon Metal single-command-buffer GPU execution (zero FP32 weight expansion,
//! batched 24-layer prefill, 1M dynamic Global KV growth, SWA ring-buffer KV, multi-slot GPU L1
//! prefix cache with pinned system-prompt boundaries, and immediate atomic cancellation) plus a
//! bit-accurate CPU reference fallback.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_loader_gguf::{
    GgufValue, ShardedGgufReader, decode_ggml_bytes_to_f32, gemv_ggml_parallel_into,
    ggml_tensor_byte_len,
};

use crate::qwen4_agent_cache::{
    Qwen4GenerateOptions, apply_presence_frequency_penalties, apply_repetition_penalty,
    sample_token_with_top_p_min_p, trim_at_stop_sequence,
};
use crate::qwen4_gguf::{QuantizedGgmlMatrix, Qwen4GenerateReport};

#[path = "gemma4_gguf_cuda.rs"]
mod gemma4_gguf_cuda;
#[path = "gemma4_gguf_metal.rs"]
mod gemma4_gguf_metal;

use gemma4_gguf_cuda::Gemma4CudaDriver;
use gemma4_gguf_metal::Gemma4MetalDriver;

/// Re-export of generation options used by `Gemma4GgufEngine`.
pub type Gemma4GenerateOptions = Qwen4GenerateOptions;
/// Re-export of generation report produced by `Gemma4GgufEngine`.
pub type Gemma4GenerateReport = Qwen4GenerateReport;

pub(crate) type DeltaCallback<'a> = &'a mut dyn FnMut(&str) -> CoreResult<()>;

/// Default maximum 1M logical context ceiling (`1,048,576` tokens).
pub const GEMMA4_BASELINE_MAX_SEQ_LEN: usize = 1_048_576;
const DEFAULT_PLE_CACHE_ENTRIES: usize = 2048;

/// Dense GQA GGUF architectures executed natively by `Gemma4GgufEngine` (CPU + Metal 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseGgufArch {
    Gemma4,
    Gemma3,
    HunyuanDense,
    Qwen3,
}

impl DenseGgufArch {
    #[must_use]
    pub const fn gguf_arch_str(self) -> &'static str {
        match self {
            Self::Gemma4 => "gemma4",
            Self::Gemma3 => "gemma3",
            Self::HunyuanDense => "hunyuan-dense",
            Self::Qwen3 => "qwen3",
        }
    }

    #[must_use]
    pub fn from_gguf_arch(arch: &str) -> Option<Self> {
        match arch {
            "gemma4" => Some(Self::Gemma4),
            "gemma3" => Some(Self::Gemma3),
            "hunyuan-dense" => Some(Self::HunyuanDense),
            "qwen3" => Some(Self::Qwen3),
            _ => None,
        }
    }

    #[must_use]
    pub const fn serve_backend_label(self, resident_gpu: bool) -> &'static str {
        match (self, resident_gpu) {
            (Self::Gemma4, true) => "metal-gemma4",
            (Self::Gemma4, false) => "cpu-gemma4",
            (Self::Gemma3, true) => "metal-gemma3",
            (Self::Gemma3, false) => "cpu-gemma3",
            (Self::HunyuanDense, true) => "metal-hunyuan-dense",
            (Self::HunyuanDense, false) => "cpu-hunyuan-dense",
            (Self::Qwen3, true) => "metal-qwen3",
            (Self::Qwen3, false) => "cpu-qwen3",
        }
    }

    #[must_use]
    pub const fn cuda_serve_backend_label(self) -> &'static str {
        match self {
            Self::Gemma4 => "cuda-gemma4",
            Self::Gemma3 => "cuda-gemma3",
            Self::HunyuanDense => "cuda-hunyuan-dense",
            Self::Qwen3 => "cuda-qwen3",
        }
    }
}

/// Architecture-specific math toggles shared by CPU and Metal dense GQA execution paths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseArchMath {
    pub embed_scale: f32,
    pub attn_scale: f32,
    pub use_v_norm: bool,
    pub qk_norm_after_rope: bool,
    pub use_post_norms: bool,
    pub use_swiglu: bool,
    pub rope_scaling_factor_global: f32,
}

impl DenseArchMath {
    #[must_use]
    pub fn effective_embed_scale(self, hidden_dim: usize) -> f32 {
        if self.embed_scale > 0.0 && self.embed_scale.is_finite() {
            self.embed_scale
        } else {
            (hidden_dim as f32).sqrt()
        }
    }
}

/// Fast header-only probe returning the dense GQA architecture if `path` is a supported
/// Gemma 4, Gemma 3 (`translategemma`), or HunYuanDenseV1 (`HY-MT1.5`) GGUF artifact.
#[must_use]
pub fn detect_dense_gguf_arch(path: &Path) -> Option<DenseGgufArch> {
    let reader = ShardedGgufReader::open(path).ok()?;
    match reader.metadata().get("general.architecture") {
        Some(GgufValue::Str(arch)) => DenseGgufArch::from_gguf_arch(arch),
        _ => None,
    }
}

/// Fast header-only probe returning `true` iff `path` is a valid GGUF artifact with
/// `general.architecture == "gemma4"`.
#[must_use]
pub fn is_gemma4_gguf(path: &Path) -> bool {
    detect_dense_gguf_arch(path) == Some(DenseGgufArch::Gemma4)
}

/// Formats the canonical Gemma 4 reusable system prompt prefix (`<|turn>system\n...<turn|>\n`),
/// suitable for passing as `opts.shared_prefix_hint` to pin system KV in the GPU L1 prefix cache.
#[must_use]
pub fn format_gemma4_system_prefix(system: Option<&str>, enable_thinking: bool) -> Option<String> {
    let trimmed = system.map(str::trim).filter(|s| !s.is_empty());
    if trimmed.is_none() && !enable_thinking {
        return None;
    }
    let mut out = String::from("<|turn>system\n");
    if enable_thinking {
        out.push_str("<|think|>\n");
    }
    if let Some(sys) = trimmed {
        out.push_str(sys);
    }
    out.push_str("<turn|>\n");
    Some(out)
}

/// Formats a canonical single-turn Gemma 4 chat prompt without duplicating `<bos>` (the Gemma 4
/// embedded tokenizer automatically prepends `<bos>` when `add_bos_token == true`).
#[must_use]
pub fn format_gemma4_chat_prompt(
    system: Option<&str>,
    user: &str,
    enable_thinking: bool,
) -> String {
    let mut prompt = format_gemma4_system_prefix(system, enable_thinking).unwrap_or_default();
    prompt.push_str("<|turn>user\n");
    prompt.push_str(user.trim());
    prompt.push_str("<turn|>\n<|turn>model\n");
    prompt
}

/// Parsed Gemma 4 / Gemma 3 / HunYuanDense hyperparameters and KV-sharing layout from GGUF.
#[derive(Clone, Debug)]
pub struct Gemma4Metadata {
    pub arch: DenseGgufArch,
    pub arch_math: DenseArchMath,
    pub block_count: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub layer_ffn_dims: Vec<usize>,
    pub vocab_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim_swa: usize,
    pub head_dim_global: usize,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    pub shared_kv_layers: usize,
    pub n_layer_kv: usize,
    pub kv_source: Vec<usize>,
    pub ple_dim: usize,
    pub rms_eps: f32,
    pub rope_freq_base_swa: f32,
    pub rope_freq_base_global: f32,
    pub final_logit_softcapping: f32,
    pub model_context_length: usize,
    pub effective_max_seq_len: usize,
    pub rope_freqs_global: Option<Vec<f32>>,
}

fn meta_usize(meta: &BTreeMap<String, GgufValue>, key: &str) -> Option<usize> {
    match meta.get(key)? {
        GgufValue::U8(v) => Some(usize::from(*v)),
        GgufValue::I8(v) => usize::try_from(*v).ok(),
        GgufValue::U16(v) => Some(usize::from(*v)),
        GgufValue::I16(v) => usize::try_from(*v).ok(),
        GgufValue::U32(v) => usize::try_from(*v).ok(),
        GgufValue::I32(v) => usize::try_from(*v).ok(),
        GgufValue::U64(v) => usize::try_from(*v).ok(),
        GgufValue::I64(v) => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn meta_f32(meta: &BTreeMap<String, GgufValue>, key: &str) -> Option<f32> {
    match meta.get(key)? {
        GgufValue::F32(v) => Some(*v),
        GgufValue::F64(v) => Some(*v as f32),
        GgufValue::U32(v) => Some(*v as f32),
        GgufValue::I32(v) => Some(*v as f32),
        _ => None,
    }
}

fn meta_usize_array(meta: &BTreeMap<String, GgufValue>, key: &str) -> Option<Vec<usize>> {
    let GgufValue::Array(items) = meta.get(key)? else {
        return None;
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let v = match item {
            GgufValue::U8(v) => usize::from(*v),
            GgufValue::I8(v) => usize::try_from(*v).ok()?,
            GgufValue::U16(v) => usize::from(*v),
            GgufValue::I16(v) => usize::try_from(*v).ok()?,
            GgufValue::U32(v) => usize::try_from(*v).ok()?,
            GgufValue::I32(v) => usize::try_from(*v).ok()?,
            GgufValue::U64(v) => usize::try_from(*v).ok()?,
            GgufValue::I64(v) => usize::try_from(*v).ok()?,
            _ => return None,
        };
        out.push(v);
    }
    Some(out)
}

fn meta_bool_array(meta: &BTreeMap<String, GgufValue>, key: &str) -> Option<Vec<bool>> {
    let GgufValue::Array(items) = meta.get(key)? else {
        return None;
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            GgufValue::Bool(b) => out.push(*b),
            GgufValue::U8(v) => out.push(*v != 0),
            GgufValue::I8(v) => out.push(*v != 0),
            GgufValue::U32(v) => out.push(*v != 0),
            GgufValue::I32(v) => out.push(*v != 0),
            _ => return None,
        }
    }
    Some(out)
}

fn resolve_effective_max_seq_len(model_context_length: usize) -> usize {
    for var in ["TV_GEMMA4_MAX_SEQ_LEN", "TV_MAX_SEQ_LEN"] {
        if let Ok(raw) = std::env::var(var) {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed > 0 {
                    return parsed.min(GEMMA4_BASELINE_MAX_SEQ_LEN);
                }
            }
        }
    }
    model_context_length.clamp(1, GEMMA4_BASELINE_MAX_SEQ_LEN)
}

impl Gemma4Metadata {
    /// Extracts and validates Gemma 4 / Gemma 3 / HunYuanDense hyperparameters from `reader`.
    pub fn from_reader(reader: &ShardedGgufReader) -> CoreResult<Self> {
        let m = reader.metadata();
        let arch = match m.get("general.architecture") {
            Some(GgufValue::Str(a)) => {
                DenseGgufArch::from_gguf_arch(a).ok_or(CoreError::Unsupported(
                    "GGUF general.architecture is not a supported dense GQA arch",
                ))?
            }
            _ => {
                return Err(CoreError::Unsupported(
                    "GGUF general.architecture missing or unsupported",
                ));
            }
        };
        let pfx = arch.gguf_arch_str();
        let k = |suffix: &str| format!("{pfx}.{suffix}");
        let block_count = meta_usize(m, &k("block_count"))
            .filter(|&v| v > 0)
            .ok_or(CoreError::ArtifactCorrupted("missing block_count"))?;
        let hidden_dim = meta_usize(m, &k("embedding_length"))
            .filter(|&v| v > 0)
            .ok_or(CoreError::ArtifactCorrupted("missing embedding_length"))?;
        let ffn_key = k("feed_forward_length");
        let layer_ffn_dims = if let Some(arr) = meta_usize_array(m, &ffn_key) {
            if arr.len() != block_count || arr.contains(&0) {
                return Err(CoreError::InvalidLayout(
                    "feed_forward_length array length != block_count or contains 0",
                ));
            }
            arr
        } else {
            let single = meta_usize(m, &ffn_key)
                .filter(|&v| v > 0)
                .ok_or(CoreError::ArtifactCorrupted("missing feed_forward_length"))?;
            vec![single; block_count]
        };
        let ffn_dim = layer_ffn_dims.iter().copied().max().unwrap_or(0);
        let num_q_heads = meta_usize(m, &k("attention.head_count"))
            .filter(|&v| v > 0)
            .ok_or(CoreError::ArtifactCorrupted("missing attention.head_count"))?;
        let num_kv_heads = meta_usize(m, &k("attention.head_count_kv"))
            .filter(|&v| v > 0)
            .unwrap_or(num_q_heads);
        if num_q_heads % num_kv_heads != 0 {
            return Err(CoreError::InvalidLayout(
                "attention.head_count not divisible by head_count_kv",
            ));
        }

        let head_dim_global = meta_usize(m, &k("attention.key_length"))
            .filter(|&v| v > 0)
            .unwrap_or(hidden_dim / num_q_heads);
        let head_dim_swa = meta_usize(m, &k("attention.key_length_swa"))
            .filter(|&v| v > 0)
            .unwrap_or(head_dim_global);
        if head_dim_global == 0
            || head_dim_swa == 0
            || head_dim_global % 2 != 0
            || head_dim_swa % 2 != 0
        {
            return Err(CoreError::InvalidLayout(
                "head_dim_global and head_dim_swa must be positive and even",
            ));
        }

        let sliding_window = meta_usize(m, &k("attention.sliding_window")).unwrap_or(0);
        let is_swa = match meta_bool_array(m, &k("attention.sliding_window_pattern")) {
            Some(pat) if pat.len() == block_count => pat,
            Some(_) => {
                return Err(CoreError::InvalidLayout(
                    "attention.sliding_window_pattern length != block_count",
                ));
            }
            None if arch == DenseGgufArch::Gemma3 && sliding_window > 0 => {
                (0..block_count).map(|l| (l + 1) % 6 != 0).collect()
            }
            None => vec![false; block_count],
        };
        if is_swa.iter().any(|&s| s) && sliding_window == 0 {
            return Err(CoreError::InvalidLayout(
                "attention.sliding_window must be > 0 when SWA layers exist",
            ));
        }

        let shared_kv_layers = meta_usize(m, &k("attention.shared_kv_layers")).unwrap_or(0);
        if shared_kv_layers >= block_count {
            return Err(CoreError::InvalidLayout(
                "attention.shared_kv_layers >= block_count",
            ));
        }
        let n_layer_kv = block_count - shared_kv_layers;

        let mut kv_source = Vec::with_capacity(block_count);
        for (l, &swa) in is_swa.iter().enumerate() {
            if l < n_layer_kv {
                kv_source.push(l);
            } else {
                let src = (0..n_layer_kv)
                    .rev()
                    .find(|&cand| is_swa[cand] == swa)
                    .ok_or(CoreError::InvalidLayout(
                        "shared-KV layer has no matching-type KV donor layer",
                    ))?;
                kv_source.push(src);
            }
        }

        let ple_dim = meta_usize(m, &k("embedding_length_per_layer_input")).unwrap_or(0);
        let default_eps = if arch == DenseGgufArch::HunyuanDense {
            1e-5_f32
        } else {
            1e-6_f32
        };
        let rms_eps = meta_f32(m, &k("attention.layer_norm_rms_epsilon")).unwrap_or(default_eps);
        let rope_freq_base_global = meta_f32(m, &k("rope.freq_base")).unwrap_or(1_000_000.0_f32);
        let rope_freq_base_swa = meta_f32(m, &k("rope.freq_base_swa")).unwrap_or(10_000.0_f32);
        let final_logit_softcapping = meta_f32(m, &k("final_logit_softcapping")).unwrap_or(0.0_f32);
        let model_context_length =
            meta_usize(m, &k("context_length")).unwrap_or(GEMMA4_BASELINE_MAX_SEQ_LEN);
        let effective_max_seq_len = resolve_effective_max_seq_len(model_context_length);

        let linear_rope_factor = match m.get(&k("rope.scaling.type")) {
            Some(GgufValue::Str(s)) if s == "linear" => meta_f32(m, &k("rope.scaling.factor"))
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(1.0_f32),
            _ => 1.0_f32,
        };
        let arch_math = match arch {
            DenseGgufArch::Gemma4 => DenseArchMath {
                embed_scale: 0.0,
                attn_scale: 1.0,
                use_v_norm: true,
                qk_norm_after_rope: false,
                use_post_norms: true,
                use_swiglu: false,
                rope_scaling_factor_global: 1.0,
            },
            DenseGgufArch::Gemma3 => {
                let q_scalar = meta_f32(m, &k("attention.query_pre_attn_scalar"))
                    .filter(|&v| v.is_finite() && v > 0.0)
                    .unwrap_or(head_dim_global as f32);
                DenseArchMath {
                    embed_scale: 0.0,
                    attn_scale: 1.0 / q_scalar.sqrt(),
                    use_v_norm: false,
                    qk_norm_after_rope: false,
                    use_post_norms: true,
                    use_swiglu: false,
                    rope_scaling_factor_global: linear_rope_factor,
                }
            }
            DenseGgufArch::HunyuanDense => DenseArchMath {
                embed_scale: 1.0,
                attn_scale: 1.0 / (head_dim_global as f32).sqrt(),
                use_v_norm: false,
                qk_norm_after_rope: true,
                use_post_norms: false,
                use_swiglu: true,
                rope_scaling_factor_global: linear_rope_factor,
            },
            DenseGgufArch::Qwen3 => DenseArchMath {
                embed_scale: 1.0,
                attn_scale: 1.0 / (head_dim_global as f32).sqrt(),
                use_v_norm: false,
                qk_norm_after_rope: false,
                use_post_norms: false,
                use_swiglu: true,
                rope_scaling_factor_global: linear_rope_factor,
            },
        };

        let emb_info =
            reader
                .tensor_info("token_embd.weight")
                .ok_or(CoreError::ArtifactCorrupted(
                    "GGUF missing token_embd.weight",
                ))?;
        if emb_info.dims.len() != 2 || emb_info.dims[0] != hidden_dim {
            return Err(CoreError::InvalidLayout(
                "token_embd.weight shape mismatch with embedding_length",
            ));
        }
        let vocab_size = emb_info.dims[1];
        if vocab_size == 0 {
            return Err(CoreError::InvalidLayout("vocab_size must be > 0"));
        }

        let rope_freqs_global = load_1d_f32_optional(reader, "rope_freqs.weight")?;
        if let Some(ref rf) = rope_freqs_global {
            if rf.len() != head_dim_global / 2 {
                return Err(CoreError::InvalidLayout(
                    "rope_freqs.weight length != head_dim_global / 2",
                ));
            }
        }

        Ok(Self {
            arch,
            arch_math,
            block_count,
            hidden_dim,
            ffn_dim,
            layer_ffn_dims,
            vocab_size,
            num_q_heads,
            num_kv_heads,
            head_dim_swa,
            head_dim_global,
            sliding_window,
            is_swa,
            shared_kv_layers,
            n_layer_kv,
            kv_source,
            ple_dim,
            rms_eps,
            rope_freq_base_swa,
            rope_freq_base_global,
            final_logit_softcapping,
            model_context_length,
            effective_max_seq_len,
            rope_freqs_global,
        })
    }
}

pub(crate) fn load_1d_f32_optional(
    reader: &ShardedGgufReader,
    name: &str,
) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(reader.read_tensor_f32(name)?))
}

pub(crate) fn load_1d_f32_required(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    load_1d_f32_optional(reader, name)?.ok_or(CoreError::ArtifactCorrupted(
        "required 1D Gemma4 norm/scale tensor missing",
    ))
}

pub(crate) fn is_cancelled(opts: &Qwen4GenerateOptions, cancel: Option<&AtomicBool>) -> bool {
    opts.is_cancelled() || cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Incremental UTF-8-safe streaming text emitter with stop-sequence holdback so multi-byte UTF-8
/// Returns the byte length of the longest trailing suffix of `s` that is a proper prefix of any
/// configured stop sequence, so non-matching tokens flush immediately with zero artificial latency.
fn partial_stop_suffix_len(s: &str, stops: &[String]) -> usize {
    let sb = s.as_bytes();
    let mut keep = 0_usize;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        let tb = stop.as_bytes();
        let max_n = sb.len().min(tb.len().saturating_sub(1));
        for n in (keep + 1..=max_n).rev() {
            if s.is_char_boundary(sb.len() - n) && tb.starts_with(&sb[sb.len() - n..]) {
                keep = n;
                break;
            }
        }
    }
    keep
}

/// Incremental UTF-8 & stop-sequence-safe token byte emitter shared by CPU and Metal paths so
/// byte-fallback tokens never emit split characters and stop sequences never leak to SSE clients
/// without holding back ordinary non-matching tokens.
pub(crate) struct StreamingUtf8Emitter {
    stop_sequences: Vec<String>,
    raw_bytes: Vec<u8>,
    emitted_len: usize,
    stopped_text: Option<String>,
}

impl StreamingUtf8Emitter {
    pub(crate) fn new(stop_sequences: &[String]) -> Self {
        Self {
            stop_sequences: stop_sequences.to_vec(),
            raw_bytes: Vec::with_capacity(256),
            emitted_len: 0,
            stopped_text: None,
        }
    }

    /// Appends decoded token bytes and emits safe UTF-8 deltas. Returns `Ok(true)` if a stop
    /// sequence matched and generation should halt immediately.
    pub(crate) fn push_bytes(
        &mut self,
        bytes: &[u8],
        on_delta: &mut Option<DeltaCallback<'_>>,
    ) -> CoreResult<bool> {
        self.raw_bytes.extend_from_slice(bytes);
        let valid_len = match std::str::from_utf8(&self.raw_bytes) {
            Ok(_) => self.raw_bytes.len(),
            Err(err) => err.valid_up_to(),
        };
        let Ok(valid_str) = std::str::from_utf8(&self.raw_bytes[..valid_len]) else {
            return Ok(false);
        };

        if let Some(prefix) = trim_at_stop_sequence(valid_str, &self.stop_sequences) {
            if prefix.len() > self.emitted_len {
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb(&prefix[self.emitted_len..])?;
                }
                self.emitted_len = prefix.len();
            }
            self.stopped_text = Some(prefix.to_string());
            return Ok(true);
        }

        let hold = partial_stop_suffix_len(valid_str, &self.stop_sequences);
        let safe_end = floor_char_boundary(valid_str, valid_str.len().saturating_sub(hold));
        if safe_end > self.emitted_len {
            if let Some(cb) = on_delta.as_deref_mut() {
                cb(&valid_str[self.emitted_len..safe_end])?;
            }
            self.emitted_len = safe_end;
        }
        Ok(false)
    }

    /// Flushes any remaining non-stopped trailing text and returns the final decoded output string.
    pub(crate) fn finish(self, on_delta: &mut Option<DeltaCallback<'_>>) -> CoreResult<String> {
        if let Some(text) = self.stopped_text {
            return Ok(text);
        }
        let full = String::from_utf8_lossy(&self.raw_bytes);
        let final_str =
            trim_at_stop_sequence(full.as_ref(), &self.stop_sequences).unwrap_or(full.as_ref());
        if final_str.len() > self.emitted_len && final_str.is_char_boundary(self.emitted_len) {
            if let Some(cb) = on_delta.as_deref_mut() {
                cb(&final_str[self.emitted_len..])?;
            }
        }
        Ok(final_str.to_string())
    }
}

struct PleCacheInner {
    entries: HashMap<u32, (u64, Vec<f32>)>,
    tick: u64,
    max_entries: usize,
}

/// On-demand streaming reader + bounded LRU cache for `per_layer_token_embd.weight` (~2.3 GB on
/// Gemma 4 E4B) so repeated system/voice tokens hit RAM in nanoseconds without inflating VRAM.
pub(crate) struct PleTokenCache {
    tensor_name: String,
    ggml_type: u32,
    vocab_size: usize,
    row_elems: usize,
    row_bytes: usize,
    cache: Mutex<PleCacheInner>,
}

impl PleTokenCache {
    fn from_reader(
        reader: &ShardedGgufReader,
        expected_vocab: usize,
        expected_row_elems: usize,
    ) -> CoreResult<Option<Self>> {
        let name = "per_layer_token_embd.weight";
        let Some(loc) = reader.tensor_info(name) else {
            return Ok(None);
        };
        if loc.dims.len() < 2 {
            return Err(CoreError::InvalidLayout(
                "per_layer_token_embd.weight must have >= 2 dims",
            ));
        }
        let vocab_size = *loc
            .dims
            .last()
            .ok_or(CoreError::InvalidLayout("empty PLE dims"))?;
        if vocab_size != expected_vocab {
            return Err(CoreError::InvalidLayout(
                "per_layer_token_embd.weight vocab dim mismatch",
            ));
        }
        let row_elems = loc.dims[..loc.dims.len() - 1]
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::InvalidLayout("PLE row_elems overflow"))?;
        if row_elems != expected_row_elems {
            return Err(CoreError::InvalidLayout(
                "per_layer_token_embd.weight row_elems != num_layers * ple_dim",
            ));
        }
        let row_bytes = ggml_tensor_byte_len(loc.ggml_type, row_elems)?;
        let max_entries = std::env::var("TV_GEMMA4_PLE_CACHE_ENTRIES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_PLE_CACHE_ENTRIES);
        Ok(Some(Self {
            tensor_name: name.to_string(),
            ggml_type: loc.ggml_type,
            vocab_size,
            row_elems,
            row_bytes,
            cache: Mutex::new(PleCacheInner {
                entries: HashMap::with_capacity(max_entries.min(4096)),
                tick: 0,
                max_entries,
            }),
        }))
    }

    pub(crate) fn append_token_prefix(
        &self,
        reader: &ShardedGgufReader,
        token_id: u32,
        take_elems: usize,
        dst: &mut Vec<f32>,
    ) -> CoreResult<()> {
        let tid = token_id as usize;
        if tid >= self.vocab_size {
            return Err(CoreError::InvalidLayout("PLE token_id out of range"));
        }
        let count = take_elems.min(self.row_elems);
        if let Ok(mut guard) = self.cache.lock() {
            let next_tick = guard.tick.saturating_add(1);
            if let Some(entry) = guard.entries.get_mut(&token_id) {
                entry.0 = next_tick;
                dst.extend_from_slice(&entry.1[..count]);
                guard.tick = next_tick;
                return Ok(());
            }
        }
        let byte_off = (tid as u64)
            .checked_mul(self.row_bytes as u64)
            .ok_or(CoreError::InvalidLayout("PLE byte offset overflow"))?;
        let raw = reader.read_tensor_subrange(&self.tensor_name, byte_off, self.row_bytes)?;
        let decoded = decode_ggml_bytes_to_f32(self.ggml_type, &raw, self.row_elems)?;
        dst.extend_from_slice(&decoded[..count]);
        if let Ok(mut guard) = self.cache.lock() {
            if guard.entries.len() >= guard.max_entries {
                if let Some(&evict_key) = guard
                    .entries
                    .iter()
                    .min_by_key(|(_, (t, _))| *t)
                    .map(|(k, _)| k)
                {
                    guard.entries.remove(&evict_key);
                }
            }
            guard.tick = guard.tick.saturating_add(1);
            let now = guard.tick;
            guard.entries.insert(token_id, (now, decoded));
        }
        Ok(())
    }
}

fn compute_gemma4_inv_freqs(head_dim: usize, base: f32, divisors: Option<&[f32]>) -> Vec<f32> {
    let half = head_dim / 2;
    let (base_f, hd_f) = (f64::from(base), head_dim as f64);
    let mut inv: Vec<f32> = (0..half)
        .map(|i| (1.0_f64 / base_f.powf((2 * i) as f64 / hd_f)) as f32)
        .collect();
    if let Some(divs) = divisors {
        for (dst, &div) in inv.iter_mut().zip(divs.iter()) {
            if div.is_finite() && div > 0.0 {
                *dst = (f64::from(*dst) / f64::from(div)) as f32;
            }
        }
    }
    inv
}

fn rms_norm_into(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv = (1.0_f64 / (mean_sq + f64::from(eps)).sqrt()) as f32;
    match w {
        Some(ww) => {
            for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(ww.iter()) {
                *dst = xv * inv * wv;
            }
        }
        None => {
            for (dst, &xv) in out.iter_mut().zip(x.iter()) {
                *dst = xv * inv;
            }
        }
    }
}

fn rms_norm_in_place(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv = (1.0_f64 / (mean_sq + f64::from(eps)).sqrt()) as f32;
    match w {
        Some(ww) => {
            for (v, &wv) in x.iter_mut().zip(ww.iter()) {
                *v = *v * inv * wv;
            }
        }
        None => {
            for v in x.iter_mut() {
                *v *= inv;
            }
        }
    }
}

fn apply_neox_rope_in_place(v: &mut [f32], pos: usize, inv_freqs: &[f32]) {
    let half = v.len() / 2;
    let pf = pos as f64;
    for (i, &inv_f) in inv_freqs.iter().enumerate().take(half) {
        let (sn, cs) = (pf * f64::from(inv_f)).sin_cos();
        let (x0, x1) = (f64::from(v[i]), f64::from(v[i + half]));
        v[i] = (x0 * cs - x1 * sn) as f32;
        v[i + half] = (x0 * sn + x1 * cs) as f32;
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    let c = x.clamp(-15.0_f32, 15.0_f32);
    let inner = 0.797_884_6_f32 * (c + 0.044_715_f32 * c * c * c);
    0.5_f32 * x * (1.0_f32 + inner.tanh())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

fn matvec_quant(mat: &QuantizedGgmlMatrix, x: &[f32], out: &mut [f32]) -> CoreResult<()> {
    gemv_ggml_parallel_into(
        mat.ggml_type,
        &mat.raw_bytes,
        mat.in_dim,
        mat.out_dim,
        x,
        1.0,
        out,
    )
}

fn matvec_quant_prefix(
    mat: &QuantizedGgmlMatrix,
    x: &[f32],
    out_rows: usize,
    out: &mut [f32],
) -> CoreResult<()> {
    let row_bytes = ggml_tensor_byte_len(mat.ggml_type, mat.in_dim)?;
    let slice_bytes = row_bytes
        .checked_mul(out_rows)
        .ok_or(CoreError::InvalidLayout("matvec prefix byte overflow"))?;
    gemv_ggml_parallel_into(
        mat.ggml_type,
        &mat.raw_bytes[..slice_bytes],
        mat.in_dim,
        out_rows,
        x,
        1.0,
        &mut out[..out_rows],
    )
}

struct Gemma4CpuLayer {
    attn_norm: Vec<f32>,
    wq: QuantizedGgmlMatrix,
    wk: Option<QuantizedGgmlMatrix>,
    wv: Option<QuantizedGgmlMatrix>,
    wo: QuantizedGgmlMatrix,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Option<Vec<f32>>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: QuantizedGgmlMatrix,
    ffn_up: QuantizedGgmlMatrix,
    ffn_down: QuantizedGgmlMatrix,
    post_ffw_norm: Vec<f32>,
    inp_gate: Option<QuantizedGgmlMatrix>,
    proj: Option<QuantizedGgmlMatrix>,
    post_norm: Option<Vec<f32>>,
    layer_output_scale: f32,
}

struct Gemma4CpuWeights {
    token_embd: QuantizedGgmlMatrix,
    output_head: Option<QuantizedGgmlMatrix>,
    output_norm: Vec<f32>,
    per_layer_model_proj: Option<QuantizedGgmlMatrix>,
    per_layer_proj_norm: Option<Vec<f32>>,
    inv_freqs_swa: Vec<f32>,
    inv_freqs_global: Vec<f32>,
    layers: Vec<Gemma4CpuLayer>,
    resident_bytes: usize,
}

impl Gemma4CpuWeights {
    fn from_reader(reader: &ShardedGgufReader, meta: &Gemma4Metadata) -> CoreResult<Self> {
        let token_embd = QuantizedGgmlMatrix::from_reader(reader, "token_embd.weight")?;
        let output_head = QuantizedGgmlMatrix::try_from_reader(reader, "output.weight")?;
        let output_norm = load_1d_f32_required(reader, "output_norm.weight")?;
        let mut resident_bytes =
            token_embd.raw_bytes.len() + output_head.as_ref().map_or(0, |m| m.raw_bytes.len());

        let (per_layer_model_proj, per_layer_proj_norm) = if meta.ple_dim > 0 {
            let mp = QuantizedGgmlMatrix::from_reader(reader, "per_layer_model_proj.weight")?;
            resident_bytes += mp.raw_bytes.len();
            let pn = load_1d_f32_required(reader, "per_layer_proj_norm.weight")?;
            (Some(mp), Some(pn))
        } else {
            (None, None)
        };

        let mut layers = Vec::with_capacity(meta.block_count);
        for l in 0..meta.block_count {
            let wq = QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.attn_q.weight"))?;
            let wo =
                QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.attn_output.weight"))?;
            let ffn_gate =
                QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.ffn_gate.weight"))?;
            let ffn_up =
                QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.ffn_up.weight"))?;
            let ffn_down =
                QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.ffn_down.weight"))?;
            resident_bytes += wq.raw_bytes.len()
                + wo.raw_bytes.len()
                + ffn_gate.raw_bytes.len()
                + ffn_up.raw_bytes.len()
                + ffn_down.raw_bytes.len();

            let (wk, wv, attn_k_norm) = if l < meta.n_layer_kv {
                let k =
                    QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.attn_k.weight"))?;
                let v = QuantizedGgmlMatrix::try_from_reader(
                    reader,
                    &format!("blk.{l}.attn_v.weight"),
                )?;
                resident_bytes += k.raw_bytes.len() + v.as_ref().map_or(0, |m| m.raw_bytes.len());
                let kn = load_1d_f32_required(reader, &format!("blk.{l}.attn_k_norm.weight"))?;
                (Some(k), v, Some(kn))
            } else {
                (None, None, None)
            };

            let (inp_gate, proj, post_norm) = if meta.ple_dim > 0 {
                let ig =
                    QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.inp_gate.weight"))?;
                let pr = QuantizedGgmlMatrix::from_reader(reader, &format!("blk.{l}.proj.weight"))?;
                resident_bytes += ig.raw_bytes.len() + pr.raw_bytes.len();
                let pn = load_1d_f32_required(reader, &format!("blk.{l}.post_norm.weight"))?;
                (Some(ig), Some(pr), Some(pn))
            } else {
                (None, None, None)
            };

            let layer_output_scale =
                load_1d_f32_optional(reader, &format!("blk.{l}.layer_output_scale.weight"))?
                    .and_then(|v| v.first().copied())
                    .unwrap_or(1.0_f32);

            let (post_attention_norm, post_ffw_norm) = if meta.arch_math.use_post_norms {
                (
                    load_1d_f32_required(reader, &format!("blk.{l}.post_attention_norm.weight"))?,
                    load_1d_f32_required(reader, &format!("blk.{l}.post_ffw_norm.weight"))?,
                )
            } else {
                (Vec::new(), Vec::new())
            };
            layers.push(Gemma4CpuLayer {
                attn_norm: load_1d_f32_required(reader, &format!("blk.{l}.attn_norm.weight"))?,
                wq,
                wk,
                wv,
                wo,
                attn_q_norm: load_1d_f32_required(reader, &format!("blk.{l}.attn_q_norm.weight"))?,
                attn_k_norm,
                post_attention_norm,
                ffn_norm: load_1d_f32_required(reader, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm,
                inp_gate,
                proj,
                post_norm,
                layer_output_scale,
            });
        }

        let inv_freqs_swa =
            compute_gemma4_inv_freqs(meta.head_dim_swa, meta.rope_freq_base_swa, None);
        let mut inv_freqs_global = compute_gemma4_inv_freqs(
            meta.head_dim_global,
            meta.rope_freq_base_global,
            meta.rope_freqs_global.as_deref(),
        );
        let rf_glob = meta.arch_math.rope_scaling_factor_global;
        if rf_glob.is_finite() && rf_glob > 0.0 && (rf_glob - 1.0).abs() > f32::EPSILON {
            let sc = f64::from(rf_glob);
            for dst in &mut inv_freqs_global {
                *dst = (f64::from(*dst) / sc) as f32;
            }
        }

        Ok(Self {
            token_embd,
            output_head,
            output_norm,
            per_layer_model_proj,
            per_layer_proj_norm,
            inv_freqs_swa,
            inv_freqs_global,
            layers,
            resident_bytes,
        })
    }

    fn decode_token_embed(
        &self,
        token_id: u32,
        hidden_dim: usize,
        embed_scale: f32,
    ) -> CoreResult<Vec<f32>> {
        let tid = token_id as usize;
        if tid >= self.token_embd.out_dim {
            return Err(CoreError::InvalidLayout("token_id >= vocab_size"));
        }
        let row_bytes = ggml_tensor_byte_len(self.token_embd.ggml_type, hidden_dim)?;
        let off = tid * row_bytes;
        let mut h = decode_ggml_bytes_to_f32(
            self.token_embd.ggml_type,
            &self.token_embd.raw_bytes[off..off + row_bytes],
            hidden_dim,
        )?;
        if (embed_scale - 1.0).abs() > f32::EPSILON {
            for v in &mut h {
                *v *= embed_scale;
            }
        }
        Ok(h)
    }
}

struct CpuKvState {
    k: Vec<Vec<Vec<f32>>>,
    v: Vec<Vec<Vec<f32>>>,
}

impl CpuKvState {
    fn new(n_layer_kv: usize) -> Self {
        Self {
            k: vec![Vec::new(); n_layer_kv],
            v: vec![Vec::new(); n_layer_kv],
        }
    }
}

fn compute_gemma4_fingerprint(reader: &ShardedGgufReader, meta: &Gemma4Metadata) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(meta.arch.gguf_arch_str().as_bytes());
    mix(&(meta.block_count as u64).to_le_bytes());
    mix(&(meta.hidden_dim as u64).to_le_bytes());
    mix(&(meta.vocab_size as u64).to_le_bytes());
    mix(&(meta.ple_dim as u64).to_le_bytes());
    if let Some(loc) = reader.tensor_info("token_embd.weight") {
        mix(&(loc.ggml_type as u64).to_le_bytes());
        mix(&loc.file_byte_offset.to_le_bytes());
    }
    if let Some(loc) = reader.tensor_info("blk.0.attn_q.weight") {
        mix(&(loc.ggml_type as u64).to_le_bytes());
        mix(&loc.file_byte_offset.to_le_bytes());
    }
    h
}

/// Native Gemma 4 GGUF inference engine with Apple Silicon Metal GPU resident acceleration,
/// multi-slot L1 prefix cache, immediate atomic cancellation, and CPU reference fallback.
pub struct Gemma4GgufEngine {
    reader: ShardedGgufReader,
    meta: Gemma4Metadata,
    tokenizer: Arc<dyn Tokenizer>,
    json_vocab_pieces: std::sync::OnceLock<Arc<Vec<String>>>,
    eos_token: TokenId,
    turn_end_token: Option<TokenId>,
    stop_tokens: Vec<TokenId>,
    hunyuan_extra_template: bool,
    ple_cache: Option<PleTokenCache>,
    metal_driver: Option<Gemma4MetalDriver>,
    cuda_driver: Option<Gemma4CudaDriver>,
    cpu_weights: Option<Gemma4CpuWeights>,
    load_ms: f64,
}

impl Gemma4GgufEngine {
    /// Opens a Gemma 4 GGUF model, enabling Apple Silicon Metal GPU resident execution when
    /// available (unless `TV_GEMMA4_FORCE_CPU=1`), falling back cleanly to CPU reference weights.
    pub fn open(path: &Path) -> CoreResult<Self> {
        Self::open_inner(path, true)
    }

    /// Opens a Gemma 4 GGUF model strictly on the CPU reference path (for parity verification).
    pub fn open_cpu_only(path: &Path) -> CoreResult<Self> {
        Self::open_inner(path, false)
    }

    fn open_inner(path: &Path, allow_metal: bool) -> CoreResult<Self> {
        let t_load = Instant::now();
        let reader = ShardedGgufReader::open(path)?;
        let meta = Gemma4Metadata::from_reader(&reader)?;
        let embedded_tok = reader.extract_embedded_tokenizer()?;
        let eos_token = embedded_tok.eos_token();
        let hunyuan_extra_template = meta.arch == DenseGgufArch::HunyuanDense
            && embedded_tok.token_id_by_str("<|extra_0|>").is_some()
            && embedded_tok.token_id_by_str("<|startoftext|>").is_some();
        let turn_end_token = match meta.arch {
            DenseGgufArch::Gemma4 => embedded_tok.token_id_by_str("<turn|>"),
            DenseGgufArch::Gemma3 => embedded_tok.token_id_by_str("<end_of_turn>"),
            DenseGgufArch::HunyuanDense if hunyuan_extra_template => {
                embedded_tok.token_id_by_str("<|eos|>")
            }
            DenseGgufArch::HunyuanDense => embedded_tok
                .token_id_by_str("<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>"),
            DenseGgufArch::Qwen3 => embedded_tok.token_id_by_str("<|im_end|>"),
        };
        let mut stop_tokens = vec![eos_token];
        if let Some(te) = turn_end_token {
            if !stop_tokens.contains(&te) {
                stop_tokens.push(te);
            }
        }
        if meta.arch == DenseGgufArch::HunyuanDense {
            let extra_tags: &[&str] = if hunyuan_extra_template {
                &["<|eos|>", "<|extra_0|>"]
            } else {
                &[
                    "<\u{FF5C}hy_end\u{2581}of\u{2581}sentence\u{FF5C}>",
                    "<\u{FF5C}hy_EOT\u{FF5C}>",
                ]
            };
            for tag in extra_tags {
                if let Some(tid) = embedded_tok.token_id_by_str(tag) {
                    if !stop_tokens.contains(&tid) {
                        stop_tokens.push(tid);
                    }
                }
            }
        } else if meta.arch == DenseGgufArch::Qwen3 {
            for tag in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(tid) = embedded_tok.token_id_by_str(tag) {
                    if !stop_tokens.contains(&tid) {
                        stop_tokens.push(tid);
                    }
                }
            }
        }
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(embedded_tok);

        let ple_cache = if meta.ple_dim > 0 {
            let expected = meta.block_count * meta.ple_dim;
            let cache = PleTokenCache::from_reader(&reader, meta.vocab_size, expected)?;
            if cache.is_none() {
                return Err(CoreError::ArtifactCorrupted(
                    "Gemma4 PLE enabled but per_layer_token_embd.weight missing",
                ));
            }
            cache
        } else {
            None
        };

        let fingerprint = compute_gemma4_fingerprint(&reader, &meta);
        let metal_driver = if allow_metal {
            Gemma4MetalDriver::try_build(&reader, &meta, fingerprint)?
        } else {
            None
        };
        let cuda_driver = if allow_metal && metal_driver.is_none() {
            Gemma4CudaDriver::try_build(&reader, &meta, fingerprint)?
        } else {
            None
        };
        let cpu_weights = if metal_driver.is_none() && cuda_driver.is_none() {
            Some(Gemma4CpuWeights::from_reader(&reader, &meta)?)
        } else {
            None
        };

        Ok(Self {
            reader,
            meta,
            tokenizer,
            json_vocab_pieces: std::sync::OnceLock::new(),
            eos_token,
            turn_end_token,
            stop_tokens,
            hunyuan_extra_template,
            ple_cache,
            metal_driver,
            cuda_driver,
            cpu_weights,
            load_ms: t_load.elapsed().as_secs_f64() * 1000.0,
        })
    }

    #[must_use]
    pub const fn arch(&self) -> DenseGgufArch {
        self.meta.arch
    }

    /// Returns `true` when this `HunyuanDense` checkpoint uses the `<|startoftext|>` /
    /// `<|extra_4|>` / `<|extra_0|>` / `<|eos|>` chat template (`HY-MT1.5-7B`) rather than the
    /// `<|hy_User|>` / `<|hy_Assistant|>` template (`HY-MT1.5-1.8B`).
    #[must_use]
    pub const fn uses_hunyuan_extra_template(&self) -> bool {
        self.hunyuan_extra_template
    }

    #[must_use]
    pub fn serve_backend_label(&self) -> &'static str {
        if self.metal_driver.is_some() {
            self.meta.arch.serve_backend_label(true)
        } else if self.cuda_driver.is_some() {
            self.meta.arch.cuda_serve_backend_label()
        } else {
            self.meta.arch.serve_backend_label(false)
        }
    }

    #[must_use]
    pub const fn metadata(&self) -> &Gemma4Metadata {
        &self.meta
    }

    #[must_use]
    pub fn tokenizer(&self) -> &Arc<dyn Tokenizer> {
        &self.tokenizer
    }

    #[must_use]
    pub fn count_prompt_tokens(&self, prompt: &str) -> Option<usize> {
        self.tokenizer
            .encode_bytes(prompt.as_bytes(), Some(prompt))
            .ok()
            .map(|e| e.tokens.len().max(1))
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.meta.vocab_size
    }

    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.meta.hidden_dim
    }

    #[must_use]
    pub const fn effective_max_seq_len(&self) -> usize {
        self.meta.effective_max_seq_len
    }

    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.load_ms
    }

    #[must_use]
    pub fn is_resident_gpu_active(&self) -> bool {
        self.metal_driver.is_some() || self.cuda_driver.is_some()
    }

    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        if let Some(ref drv) = self.metal_driver {
            drv.resident_bytes()
        } else if let Some(ref drv) = self.cuda_driver {
            drv.resident_bytes()
        } else if let Some(ref cpu) = self.cpu_weights {
            cpu.resident_bytes
        } else {
            0
        }
    }

    #[must_use]
    pub const fn eos_token(&self) -> TokenId {
        self.eos_token
    }

    #[must_use]
    pub const fn turn_end_token(&self) -> Option<TokenId> {
        self.turn_end_token
    }

    #[must_use]
    pub fn prefix_cache_slot_count(&self) -> usize {
        if let Some(ref drv) = self.metal_driver {
            drv.prefix_cache_slot_count()
        } else if let Some(ref drv) = self.cuda_driver {
            drv.prefix_cache_slot_count()
        } else {
            0
        }
    }

    #[must_use]
    pub fn prefix_cache_total_bytes(&self) -> usize {
        if let Some(ref drv) = self.metal_driver {
            drv.prefix_cache_total_bytes()
        } else if let Some(ref drv) = self.cuda_driver {
            drv.prefix_cache_total_bytes()
        } else {
            0
        }
    }

    pub fn clear_prefix_cache(&self) {
        if let Some(ref drv) = self.metal_driver {
            drv.clear_prefix_cache();
        }
        if let Some(ref drv) = self.cuda_driver {
            drv.clear_prefix_cache();
        }
    }

    fn encode_prompt(&self, prompt: &str) -> CoreResult<Vec<TokenId>> {
        let mut ids = self
            .tokenizer
            .encode_bytes(prompt.as_bytes(), Some(prompt))?
            .tokens;
        if ids.is_empty() {
            ids.push(self.tokenizer.bos_token().unwrap_or(TokenId(0)));
        }
        if ids.len() > self.meta.effective_max_seq_len {
            return Err(CoreError::Config(
                "prompt token count exceeds Gemma4 effective_max_seq_len",
            ));
        }
        Ok(ids)
    }

    /// Evaluates `prompt` and returns the final-token softcapped vocabulary logits (`[vocab_size]`).
    pub fn eval_prompt_logits(&self, prompt: &str) -> CoreResult<Vec<f32>> {
        let prompt_ids = self.encode_prompt(prompt)?;
        if let Some(ref drv) = self.metal_driver {
            return drv.eval_prompt_logits(&prompt_ids, self.ple_cache.as_ref(), &self.reader);
        }
        if let Some(ref drv) = self.cuda_driver {
            return drv.eval_prompt_logits(&prompt_ids, self.ple_cache.as_ref(), &self.reader);
        }
        let cpu = self
            .cpu_weights
            .as_ref()
            .ok_or(CoreError::Unsupported("Gemma4 CPU weights unavailable"))?;
        let mut kv = CpuKvState::new(self.meta.n_layer_kv);
        let last_idx = prompt_ids.len() - 1;
        for (pos, &tok) in prompt_ids[..last_idx].iter().enumerate() {
            let _ = self.step_cpu_token(cpu, &mut kv, pos, tok.0, false)?;
        }
        self.step_cpu_token(cpu, &mut kv, last_idx, prompt_ids[last_idx].0, true)?
            .ok_or(CoreError::NumericalFault("CPU step returned no logits"))
    }

    /// Runs greedy autoregressive generation (`temperature = 0.0`).
    pub fn generate_greedy(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_with_options(prompt, &Qwen4GenerateOptions::new(max_new_tokens, 0.0))
    }

    /// Runs autoregressive generation with configurable temperature (`<= 0.0` for greedy).
    pub fn generate_tokens(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_with_options(
            prompt,
            &Qwen4GenerateOptions::new(max_new_tokens, temperature),
        )
    }

    /// Runs autoregressive generation with full sampling, stop-sequence, and cache-isolation options.
    pub fn generate_with_options(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_impl(prompt, opts, None, None)
    }

    /// Runs autoregressive generation while streaming UTF-8-safe text deltas to `on_delta` and
    /// polling `cancel` (as well as `opts.cancel`) before every prefill chunk (`<= 8` tokens) and
    /// every decode step, returning `Err(CoreError::Cancelled("SSE client disconnected"))` on abort.
    pub fn generate_with_callback<F: FnMut(&str) -> CoreResult<()>>(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
        cancel: Option<&AtomicBool>,
        mut on_delta: F,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_impl(prompt, opts, cancel, Some(&mut on_delta))
    }

    fn generate_impl(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
        cancel: Option<&AtomicBool>,
        on_delta: Option<DeltaCallback<'_>>,
    ) -> CoreResult<Qwen4GenerateReport> {
        if is_cancelled(opts, cancel) {
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        let mut schema_decoder = crate::json_schema_decoder::JsonSchemaDecoder::from_options(
            opts,
            &self.json_vocab_pieces,
            self.tokenizer.as_ref(),
            &self.stop_tokens,
        )?;
        let prompt_ids = self.encode_prompt(prompt)?;
        if let Some(ref drv) = self.metal_driver {
            return drv.generate(
                &prompt_ids,
                opts,
                cancel,
                self.tokenizer.as_ref(),
                &self.stop_tokens,
                self.ple_cache.as_ref(),
                &self.reader,
                self.load_ms,
                schema_decoder.as_mut(),
                on_delta,
            );
        }
        if let Some(ref drv) = self.cuda_driver {
            return drv.generate(
                &prompt_ids,
                opts,
                cancel,
                self.tokenizer.as_ref(),
                &self.stop_tokens,
                self.ple_cache.as_ref(),
                &self.reader,
                self.load_ms,
                schema_decoder.as_mut(),
                on_delta,
            );
        }
        self.generate_cpu(&prompt_ids, opts, cancel, schema_decoder.as_mut(), on_delta)
    }

    fn generate_cpu(
        &self,
        prompt_ids: &[TokenId],
        opts: &Qwen4GenerateOptions,
        cancel: Option<&AtomicBool>,
        mut schema_decoder: Option<&mut crate::json_schema_decoder::JsonSchemaDecoder>,
        mut on_delta: Option<DeltaCallback<'_>>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let cpu = self
            .cpu_weights
            .as_ref()
            .ok_or(CoreError::Unsupported("Gemma4 CPU weights unavailable"))?;
        let t_start = Instant::now();
        let mut kv = CpuKvState::new(self.meta.n_layer_kv);
        let prefix_len = prompt_ids.len() - 1;
        for (pos, &tok) in prompt_ids[..prefix_len].iter().enumerate() {
            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let _ = self.step_cpu_token(cpu, &mut kv, pos, tok.0, false)?;
        }

        let rep_penalty = opts.effective_repetition_penalty();
        let mut generated: Vec<TokenId> = Vec::with_capacity(opts.max_tokens.min(1024));
        let mut emitter = StreamingUtf8Emitter::new(&opts.stop_sequences);
        let mut rng_state = 0x5EED_6E44_A400_0001_u64 ^ (prompt_ids.len() as u64);
        let mut cur_tok = prompt_ids[prefix_len].0;
        let mut cur_pos = prefix_len;
        let mut ttft_ms = 0.0_f64;
        let mut t_first_tok: Option<Instant> = None;
        let mut finish_reason: &'static str = "length";

        if opts.max_tokens == 0 {
            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let _ = self.step_cpu_token(cpu, &mut kv, cur_pos, cur_tok, true)?;
            ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            return Ok(Qwen4GenerateReport {
                prompt_tokens: prompt_ids.len(),
                restored_prefix: 0,
                generated_tokens: Vec::new(),
                generated_token_count: 0,
                text: String::new(),
                finish_reason: "length",
                load_ms: self.load_ms,
                ttft_ms,
                itl_ms: 0.0,
                decode_tok_s: 0.0,
                total_ms: ttft_ms,
            });
        }

        for step in 0..opts.max_tokens {
            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let mut logits = self
                .step_cpu_token(cpu, &mut kv, cur_pos, cur_tok, true)?
                .ok_or(CoreError::NumericalFault(
                    "CPU decode step returned no logits",
                ))?;
            apply_repetition_penalty(&mut logits, &generated, rep_penalty);
            apply_presence_frequency_penalties(
                &mut logits,
                &generated,
                opts.presence_penalty,
                opts.frequency_penalty,
            );
            if let Some(dec) = schema_decoder.as_deref() {
                dec.mask_logits(&mut logits)?;
            }
            let next_tok = sample_token_with_top_p_min_p(
                &logits,
                opts.temperature,
                opts.top_p,
                opts.min_p,
                &mut rng_state,
            );

            if step == 0 {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                t_first_tok = Some(Instant::now());
            }

            if self.stop_tokens.contains(&next_tok) {
                finish_reason = "stop";
                break;
            }

            generated.push(next_tok);
            let piece = self.tokenizer.token_bytes(next_tok)?;
            if emitter.push_bytes(piece, &mut on_delta)? {
                finish_reason = "stop";
                break;
            }
            if let Some(dec) = schema_decoder.as_deref_mut() {
                dec.observe_bytes(piece);
                if dec.should_stop_after_commit() {
                    finish_reason = "stop";
                    break;
                }
            }
            cur_tok = next_tok.0;
            cur_pos += 1;
            if cur_pos >= self.meta.effective_max_seq_len {
                break;
            }
        }

        let text = emitter.finish(&mut on_delta)?;
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let gen_count = generated.len();
        let decode_after_first = gen_count.saturating_sub(1);
        let decode_ms = t_first_tok.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let itl_ms = if decode_after_first > 0 {
            decode_ms / (decode_after_first as f64)
        } else {
            0.0
        };
        let decode_tok_s = if decode_after_first > 0 && decode_ms > 0.0 {
            (decode_after_first as f64) / (decode_ms / 1000.0)
        } else if gen_count == 1 && total_ms > 0.0 {
            1000.0 / total_ms
        } else {
            0.0
        };

        Ok(Qwen4GenerateReport {
            prompt_tokens: prompt_ids.len(),
            restored_prefix: 0,
            generated_tokens: generated,
            generated_token_count: gen_count,
            text,
            finish_reason,
            load_ms: self.load_ms,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
        })
    }

    fn step_cpu_token(
        &self,
        cpu: &Gemma4CpuWeights,
        kv: &mut CpuKvState,
        pos: usize,
        token_id: u32,
        need_logits: bool,
    ) -> CoreResult<Option<Vec<f32>>> {
        let m = &self.meta;
        let active_layers = if need_logits {
            m.block_count
        } else {
            m.n_layer_kv
        };
        let mut h = cpu.decode_token_embed(
            token_id,
            m.hidden_dim,
            m.arch_math.effective_embed_scale(m.hidden_dim),
        )?;

        let mut inp_ple = Vec::new();
        if m.ple_dim > 0 {
            let active_ple = active_layers * m.ple_dim;
            let mut ple_tok = Vec::with_capacity(active_ple);
            let cache = self
                .ple_cache
                .as_ref()
                .ok_or(CoreError::ArtifactCorrupted("missing PLE token cache"))?;
            cache.append_token_prefix(&self.reader, token_id, active_ple, &mut ple_tok)?;
            let proj_mat = cpu
                .per_layer_model_proj
                .as_ref()
                .ok_or(CoreError::ArtifactCorrupted("missing per_layer_model_proj"))?;
            let proj_norm = cpu
                .per_layer_proj_norm
                .as_deref()
                .ok_or(CoreError::ArtifactCorrupted("missing per_layer_proj_norm"))?;
            let mut raw_proj = vec![0.0_f32; active_ple];
            matvec_quant_prefix(proj_mat, &h, active_ple, &mut raw_proj)?;

            let inv_s2 = core::f32::consts::FRAC_1_SQRT_2;
            let tok_scale = (m.ple_dim as f32).sqrt() * inv_s2;
            let proj_eps = m.rms_eps * (m.hidden_dim as f32);
            inp_ple.resize(active_ple, 0.0_f32);
            let mut norm_tmp = vec![0.0_f32; m.ple_dim];
            for l in 0..active_layers {
                let off = l * m.ple_dim;
                rms_norm_into(
                    &raw_proj[off..off + m.ple_dim],
                    Some(proj_norm),
                    proj_eps,
                    &mut norm_tmp,
                );
                for i in 0..m.ple_dim {
                    inp_ple[off + i] = norm_tmp[i] * inv_s2 + ple_tok[off + i] * tok_scale;
                }
            }
        }

        let mut x_norm = vec![0.0_f32; m.hidden_dim];
        let mut branch = vec![0.0_f32; m.hidden_dim];
        let mut gate_buf = vec![0.0_f32; m.ffn_dim];
        let mut up_buf = vec![0.0_f32; m.ffn_dim];
        let mut ple_gate_buf = vec![0.0_f32; m.ple_dim.max(1)];
        let group_size = m.num_q_heads / m.num_kv_heads;

        for (l, ly) in cpu.layers[..active_layers].iter().enumerate() {
            let swa = m.is_swa[l];
            let hd = if swa {
                m.head_dim_swa
            } else {
                m.head_dim_global
            };
            let inv_f = if swa {
                &cpu.inv_freqs_swa
            } else {
                &cpu.inv_freqs_global
            };

            rms_norm_into(&h, Some(&ly.attn_norm), m.rms_eps, &mut x_norm);
            let mut q = vec![0.0_f32; m.num_q_heads * hd];
            matvec_quant(&ly.wq, &x_norm, &mut q)?;
            for qh in 0..m.num_q_heads {
                let sl = &mut q[qh * hd..(qh + 1) * hd];
                if m.arch_math.qk_norm_after_rope {
                    apply_neox_rope_in_place(sl, pos, inv_f);
                    rms_norm_in_place(sl, Some(&ly.attn_q_norm), m.rms_eps);
                } else {
                    rms_norm_in_place(sl, Some(&ly.attn_q_norm), m.rms_eps);
                    apply_neox_rope_in_place(sl, pos, inv_f);
                }
            }

            if l < m.n_layer_kv {
                let wk = ly
                    .wk
                    .as_ref()
                    .ok_or(CoreError::ArtifactCorrupted("missing blk attn_k"))?;
                let mut k = vec![0.0_f32; m.num_kv_heads * hd];
                matvec_quant(wk, &x_norm, &mut k)?;
                let mut v = if let Some(ref wv) = ly.wv {
                    let mut vv = vec![0.0_f32; m.num_kv_heads * hd];
                    matvec_quant(wv, &x_norm, &mut vv)?;
                    vv
                } else {
                    k.clone()
                };
                for kvh in 0..m.num_kv_heads {
                    let ksl = &mut k[kvh * hd..(kvh + 1) * hd];
                    if m.arch_math.qk_norm_after_rope {
                        apply_neox_rope_in_place(ksl, pos, inv_f);
                        rms_norm_in_place(ksl, ly.attn_k_norm.as_deref(), m.rms_eps);
                    } else {
                        rms_norm_in_place(ksl, ly.attn_k_norm.as_deref(), m.rms_eps);
                        apply_neox_rope_in_place(ksl, pos, inv_f);
                    }
                    if m.arch_math.use_v_norm {
                        let vsl = &mut v[kvh * hd..(kvh + 1) * hd];
                        rms_norm_in_place(vsl, None, m.rms_eps);
                    }
                }
                kv.k[l].push(k);
                kv.v[l].push(v);
            }

            let kv_src = m.kv_source[l];
            let start = if swa {
                pos.saturating_sub(m.sliding_window.saturating_sub(1))
            } else {
                0
            };
            let mut ctx = vec![0.0_f32; m.num_q_heads * hd];
            let win_len = pos + 1 - start;
            let mut scores = Vec::with_capacity(win_len);
            let attn_scale = f64::from(m.arch_math.attn_scale);
            for qh in 0..m.num_q_heads {
                let kvh = qh / group_size;
                let qsl = &q[qh * hd..(qh + 1) * hd];
                scores.clear();
                let mut max_s = f64::NEG_INFINITY;
                for k_row in &kv.k[kv_src][start..=pos] {
                    let ksl = &k_row[kvh * hd..(kvh + 1) * hd];
                    let dot: f64 = qsl
                        .iter()
                        .zip(ksl.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * attn_scale;
                    if dot > max_s {
                        max_s = dot;
                    }
                    scores.push(dot);
                }
                let mut denom = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_den = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let out_sl = &mut ctx[qh * hd..(qh + 1) * hd];
                for (i, &w) in scores.iter().enumerate() {
                    let wt = (w * inv_den) as f32;
                    let vsl = &kv.v[kv_src][start + i][kvh * hd..(kvh + 1) * hd];
                    for (dst, &vv) in out_sl.iter_mut().zip(vsl.iter()) {
                        *dst += wt * vv;
                    }
                }
            }

            matvec_quant(&ly.wo, &ctx, &mut branch)?;
            if m.arch_math.use_post_norms {
                rms_norm_in_place(&mut branch, Some(&ly.post_attention_norm), m.rms_eps);
            }
            for (hv, &bv) in h.iter_mut().zip(branch.iter()) {
                *hv += bv;
            }

            rms_norm_into(&h, Some(&ly.ffn_norm), m.rms_eps, &mut x_norm);
            let ffn = ly.ffn_gate.out_dim;
            let gate_sl = &mut gate_buf[..ffn];
            let up_sl = &mut up_buf[..ffn];
            matvec_quant(&ly.ffn_gate, &x_norm, gate_sl)?;
            matvec_quant(&ly.ffn_up, &x_norm, up_sl)?;
            if m.arch_math.use_swiglu {
                for (g, &u) in gate_sl.iter_mut().zip(up_sl.iter()) {
                    *g = silu(*g) * u;
                }
            } else {
                for (g, &u) in gate_sl.iter_mut().zip(up_sl.iter()) {
                    *g = gelu_tanh(*g) * u;
                }
            }
            matvec_quant(&ly.ffn_down, gate_sl, &mut branch)?;
            if m.arch_math.use_post_norms {
                rms_norm_in_place(&mut branch, Some(&ly.post_ffw_norm), m.rms_eps);
            }
            for (hv, &bv) in h.iter_mut().zip(branch.iter()) {
                *hv += bv;
            }

            if m.ple_dim > 0 {
                if let (Some(ig), Some(pr), Some(pn)) = (&ly.inp_gate, &ly.proj, &ly.post_norm) {
                    let g_sl = &mut ple_gate_buf[..m.ple_dim];
                    matvec_quant(ig, &h, g_sl)?;
                    let ple_off = l * m.ple_dim;
                    for i in 0..m.ple_dim {
                        g_sl[i] = gelu_tanh(g_sl[i]) * inp_ple[ple_off + i];
                    }
                    matvec_quant(pr, g_sl, &mut branch)?;
                    rms_norm_in_place(&mut branch, Some(pn), m.rms_eps);
                    for (hv, &bv) in h.iter_mut().zip(branch.iter()) {
                        *hv += bv;
                    }
                }
            }

            if (ly.layer_output_scale - 1.0).abs() > f32::EPSILON {
                for hv in &mut h {
                    *hv *= ly.layer_output_scale;
                }
            }
        }

        if !need_logits {
            return Ok(None);
        }

        rms_norm_into(&h, Some(&cpu.output_norm), m.rms_eps, &mut x_norm);
        let head = cpu.output_head.as_ref().unwrap_or(&cpu.token_embd);
        let mut logits = vec![0.0_f32; m.vocab_size];
        matvec_quant(head, &x_norm, &mut logits)?;
        if m.final_logit_softcapping > 0.0 {
            let cap = m.final_logit_softcapping;
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(Some(logits))
    }
}

#[cfg(test)]
#[path = "gemma4_gguf_tests.rs"]
mod tests;
