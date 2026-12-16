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

#[path = "gemma4_gguf_metal.rs"]
mod gemma4_gguf_metal;

use gemma4_gguf_metal::Gemma4MetalDriver;

/// Re-export of generation options used by `Gemma4GgufEngine`.
pub type Gemma4GenerateOptions = Qwen4GenerateOptions;
/// Re-export of generation report produced by `Gemma4GgufEngine`.
pub type Gemma4GenerateReport = Qwen4GenerateReport;

pub(crate) type DeltaCallback<'a> = &'a mut dyn FnMut(&str) -> CoreResult<()>;

/// Default maximum 1M logical context ceiling (`1,048,576` tokens).
pub const GEMMA4_BASELINE_MAX_SEQ_LEN: usize = 1_048_576;
const DEFAULT_PLE_CACHE_ENTRIES: usize = 2048;

/// Fast header-only probe returning `true` iff `path` is a valid GGUF artifact with
/// `general.architecture == "gemma4"`.
#[must_use]
pub fn is_gemma4_gguf(path: &Path) -> bool {
    let Ok(reader) = ShardedGgufReader::open(path) else {
        return false;
    };
    matches!(
        reader.metadata().get("general.architecture"),
        Some(GgufValue::Str(arch)) if arch == "gemma4"
    )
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

/// Parsed Gemma 4 architecture hyperparameters and KV-sharing layout from GGUF metadata.
#[derive(Clone, Debug)]
pub struct Gemma4Metadata {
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
    /// Extracts and validates Gemma 4 hyperparameters and KV-sharing topology from `reader`.
    pub fn from_reader(reader: &ShardedGgufReader) -> CoreResult<Self> {
        let m = reader.metadata();
        match m.get("general.architecture") {
            Some(GgufValue::Str(a)) if a == "gemma4" => {}
            _ => {
                return Err(CoreError::Unsupported(
                    "GGUF general.architecture is not \"gemma4\"",
                ));
            }
        }
        let block_count = meta_usize(m, "gemma4.block_count")
            .filter(|&v| v > 0)
            .ok_or(CoreError::ArtifactCorrupted("missing gemma4.block_count"))?;
        let hidden_dim = meta_usize(m, "gemma4.embedding_length")
            .filter(|&v| v > 0)
            .ok_or(CoreError::ArtifactCorrupted(
                "missing gemma4.embedding_length",
            ))?;
        let layer_ffn_dims = if let Some(arr) = meta_usize_array(m, "gemma4.feed_forward_length") {
            if arr.len() != block_count || arr.contains(&0) {
                return Err(CoreError::InvalidLayout(
                    "gemma4.feed_forward_length array length != block_count or contains 0",
                ));
            }
            arr
        } else {
            let single = meta_usize(m, "gemma4.feed_forward_length")
                .filter(|&v| v > 0)
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing gemma4.feed_forward_length",
                ))?;
            vec![single; block_count]
        };
        let ffn_dim = layer_ffn_dims.iter().copied().max().unwrap_or(0);
        let num_q_heads = meta_usize(m, "gemma4.attention.head_count")
            .filter(|&v| v > 0)
            .ok_or(CoreError::ArtifactCorrupted(
                "missing gemma4.attention.head_count",
            ))?;
        let num_kv_heads = meta_usize(m, "gemma4.attention.head_count_kv")
            .filter(|&v| v > 0)
            .unwrap_or(num_q_heads);
        if num_q_heads % num_kv_heads != 0 {
            return Err(CoreError::InvalidLayout(
                "gemma4.attention.head_count not divisible by head_count_kv",
            ));
        }

        let head_dim_global = meta_usize(m, "gemma4.attention.key_length")
            .filter(|&v| v > 0)
            .unwrap_or(hidden_dim / num_q_heads);
        let head_dim_swa = meta_usize(m, "gemma4.attention.key_length_swa")
            .filter(|&v| v > 0)
            .unwrap_or(head_dim_global);
        if head_dim_global == 0
            || head_dim_swa == 0
            || head_dim_global % 2 != 0
            || head_dim_swa % 2 != 0
        {
            return Err(CoreError::InvalidLayout(
                "Gemma4 head_dim_global and head_dim_swa must be positive and even",
            ));
        }

        let sliding_window = meta_usize(m, "gemma4.attention.sliding_window").unwrap_or(0);
        let is_swa = match meta_bool_array(m, "gemma4.attention.sliding_window_pattern") {
            Some(pat) if pat.len() == block_count => pat,
            Some(_) => {
                return Err(CoreError::InvalidLayout(
                    "gemma4.attention.sliding_window_pattern length != block_count",
                ));
            }
            None => vec![false; block_count],
        };
        if is_swa.iter().any(|&s| s) && sliding_window == 0 {
            return Err(CoreError::InvalidLayout(
                "gemma4.attention.sliding_window must be > 0 when SWA layers exist",
            ));
        }

        let shared_kv_layers = meta_usize(m, "gemma4.attention.shared_kv_layers").unwrap_or(0);
        if shared_kv_layers >= block_count {
            return Err(CoreError::InvalidLayout(
                "gemma4.attention.shared_kv_layers >= block_count",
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
                        "shared-KV Gemma4 layer has no matching-type KV donor layer",
                    ))?;
                kv_source.push(src);
            }
        }

        let ple_dim = meta_usize(m, "gemma4.embedding_length_per_layer_input").unwrap_or(0);
        let rms_eps = meta_f32(m, "gemma4.attention.layer_norm_rms_epsilon").unwrap_or(1e-6_f32);
        let rope_freq_base_global = meta_f32(m, "gemma4.rope.freq_base").unwrap_or(1_000_000.0_f32);
        let rope_freq_base_swa = meta_f32(m, "gemma4.rope.freq_base_swa").unwrap_or(10_000.0_f32);
        let final_logit_softcapping =
            meta_f32(m, "gemma4.final_logit_softcapping").unwrap_or(0.0_f32);
        let model_context_length =
            meta_usize(m, "gemma4.context_length").unwrap_or(GEMMA4_BASELINE_MAX_SEQ_LEN);
        let effective_max_seq_len = resolve_effective_max_seq_len(model_context_length);

        let emb_info =
            reader
                .tensor_info("token_embd.weight")
                .ok_or(CoreError::ArtifactCorrupted(
                    "Gemma4 GGUF missing token_embd.weight",
                ))?;
        if emb_info.dims.len() != 2 || emb_info.dims[0] != hidden_dim {
            return Err(CoreError::InvalidLayout(
                "Gemma4 token_embd.weight shape mismatch with embedding_length",
            ));
        }
        let vocab_size = emb_info.dims[1];
        if vocab_size == 0 {
            return Err(CoreError::InvalidLayout("Gemma4 vocab_size must be > 0"));
        }

        let rope_freqs_global = load_1d_f32_optional(reader, "rope_freqs.weight")?;
        if let Some(ref rf) = rope_freqs_global {
            if rf.len() != head_dim_global / 2 {
                return Err(CoreError::InvalidLayout(
                    "Gemma4 rope_freqs.weight length != head_dim_global / 2",
                ));
            }
        }

        Ok(Self {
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
/// byte-fallback tokens never emit split characters and stop sequences never leak to SSE clients.
pub(crate) struct StreamingUtf8Emitter {
    stop_sequences: Vec<String>,
    holdback_bytes: usize,
    raw_bytes: Vec<u8>,
    emitted_len: usize,
    stopped_text: Option<String>,
}

impl StreamingUtf8Emitter {
    pub(crate) fn new(stop_sequences: &[String]) -> Self {
        let holdback_bytes = stop_sequences
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stop_sequences: stop_sequences.to_vec(),
            holdback_bytes,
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

        let safe_end = floor_char_boundary(
            valid_str,
            valid_str.len().saturating_sub(self.holdback_bytes),
        );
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

            layers.push(Gemma4CpuLayer {
                attn_norm: load_1d_f32_required(reader, &format!("blk.{l}.attn_norm.weight"))?,
                wq,
                wk,
                wv,
                wo,
                attn_q_norm: load_1d_f32_required(reader, &format!("blk.{l}.attn_q_norm.weight"))?,
                attn_k_norm,
                post_attention_norm: load_1d_f32_required(
                    reader,
                    &format!("blk.{l}.post_attention_norm.weight"),
                )?,
                ffn_norm: load_1d_f32_required(reader, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm: load_1d_f32_required(
                    reader,
                    &format!("blk.{l}.post_ffw_norm.weight"),
                )?,
                inp_gate,
                proj,
                post_norm,
                layer_output_scale,
            });
        }

        let inv_freqs_swa =
            compute_gemma4_inv_freqs(meta.head_dim_swa, meta.rope_freq_base_swa, None);
        let inv_freqs_global = compute_gemma4_inv_freqs(
            meta.head_dim_global,
            meta.rope_freq_base_global,
            meta.rope_freqs_global.as_deref(),
        );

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

    fn decode_token_embed(&self, token_id: u32, hidden_dim: usize) -> CoreResult<Vec<f32>> {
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
        let scale = (hidden_dim as f32).sqrt();
        for v in &mut h {
            *v *= scale;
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
    mix(b"gemma4");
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
    eos_token: TokenId,
    turn_end_token: Option<TokenId>,
    ple_cache: Option<PleTokenCache>,
    metal_driver: Option<Gemma4MetalDriver>,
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
        let turn_end_token = embedded_tok.token_id_by_str("<turn|>");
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
        let cpu_weights = if metal_driver.is_none() {
            Some(Gemma4CpuWeights::from_reader(&reader, &meta)?)
        } else {
            None
        };

        Ok(Self {
            reader,
            meta,
            tokenizer,
            eos_token,
            turn_end_token,
            ple_cache,
            metal_driver,
            cpu_weights,
            load_ms: t_load.elapsed().as_secs_f64() * 1000.0,
        })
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
        self.metal_driver.is_some()
    }

    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        if let Some(ref drv) = self.metal_driver {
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
        self.metal_driver
            .as_ref()
            .map_or(0, Gemma4MetalDriver::prefix_cache_slot_count)
    }

    #[must_use]
    pub fn prefix_cache_total_bytes(&self) -> usize {
        self.metal_driver
            .as_ref()
            .map_or(0, Gemma4MetalDriver::prefix_cache_total_bytes)
    }

    pub fn clear_prefix_cache(&self) {
        if let Some(ref drv) = self.metal_driver {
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
        let prompt_ids = self.encode_prompt(prompt)?;
        if let Some(ref drv) = self.metal_driver {
            return drv.generate(
                &prompt_ids,
                opts,
                cancel,
                self.tokenizer.as_ref(),
                self.eos_token,
                self.turn_end_token,
                self.ple_cache.as_ref(),
                &self.reader,
                self.load_ms,
                on_delta,
            );
        }
        self.generate_cpu(&prompt_ids, opts, cancel, on_delta)
    }

    fn generate_cpu(
        &self,
        prompt_ids: &[TokenId],
        opts: &Qwen4GenerateOptions,
        cancel: Option<&AtomicBool>,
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

            if next_tok == self.eos_token || Some(next_tok) == self.turn_end_token {
                finish_reason = "stop";
                break;
            }

            generated.push(next_tok);
            let piece = self.tokenizer.token_bytes(next_tok)?;
            if emitter.push_bytes(piece, &mut on_delta)? {
                finish_reason = "stop";
                break;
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
        let mut h = cpu.decode_token_embed(token_id, m.hidden_dim)?;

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
                rms_norm_in_place(sl, Some(&ly.attn_q_norm), m.rms_eps);
                apply_neox_rope_in_place(sl, pos, inv_f);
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
                    rms_norm_in_place(ksl, ly.attn_k_norm.as_deref(), m.rms_eps);
                    apply_neox_rope_in_place(ksl, pos, inv_f);
                    let vsl = &mut v[kvh * hd..(kvh + 1) * hd];
                    rms_norm_in_place(vsl, None, m.rms_eps);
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
                        .sum();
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
            rms_norm_in_place(&mut branch, Some(&ly.post_attention_norm), m.rms_eps);
            for (hv, &bv) in h.iter_mut().zip(branch.iter()) {
                *hv += bv;
            }

            rms_norm_into(&h, Some(&ly.ffn_norm), m.rms_eps, &mut x_norm);
            let ffn = ly.ffn_gate.out_dim;
            let gate_sl = &mut gate_buf[..ffn];
            let up_sl = &mut up_buf[..ffn];
            matvec_quant(&ly.ffn_gate, &x_norm, gate_sl)?;
            matvec_quant(&ly.ffn_up, &x_norm, up_sl)?;
            for (g, &u) in gate_sl.iter_mut().zip(up_sl.iter()) {
                *g = gelu_tanh(*g) * u;
            }
            matvec_quant(&ly.ffn_down, gate_sl, &mut branch)?;
            rms_norm_in_place(&mut branch, Some(&ly.post_ffw_norm), m.rms_eps);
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
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tensvode_loader_gguf::{GGML_TYPE_F32, GgufV3Writer};

    fn make_f32_bytes(len: usize, seed: usize, scale: f32) -> Vec<u8> {
        let mut raw = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = (((i * 31 + seed * 17 + 11) % 89) as f32 - 44.0) * scale;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw
    }

    fn make_norm_bytes(len: usize, seed: usize, base: f32) -> Vec<u8> {
        let mut raw = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = base + ((i + seed) % 7) as f32 * 0.04;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw
    }

    fn build_synthetic_gemma4_gguf() -> Vec<u8> {
        build_synthetic_gemma4_gguf_with(None, 2)
    }

    fn build_synthetic_gemma4_gguf_with(ffn_per_layer: Option<&[usize]>, n_kvh: usize) -> Vec<u8> {
        let (vocab, hidden, ffn_default, layers, shared_kv) = (64, 32, 64, 4, 2);
        let (n_qh, hd_swa, hd_glob, window, ple_dim) = (4, 16, 32, 4, 16);
        let is_swa = [true, false, true, false];
        let n_layer_kv = layers - shared_kv;
        let ffn_dims: Vec<usize> = ffn_per_layer
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![ffn_default; layers]);

        let mut tokens: Vec<String> = Vec::with_capacity(vocab);
        let mut token_types: Vec<i32> = Vec::with_capacity(vocab);
        tokens.push("<pad>".to_string());
        token_types.push(3);
        tokens.push("<eos>".to_string());
        token_types.push(3);
        tokens.push("<bos>".to_string());
        token_types.push(3);
        tokens.push("<unk>".to_string());
        token_types.push(2);
        tokens.push("<|turn>".to_string());
        token_types.push(3);
        tokens.push("<turn|>".to_string());
        token_types.push(3);
        tokens.push("\n".to_string());
        token_types.push(1);
        for b in b'a'..=b'z' {
            tokens.push((b as char).to_string());
            token_types.push(1);
        }
        tokens.push("\u{2581}".to_string());
        token_types.push(1);
        while tokens.len() < vocab {
            let idx = tokens.len();
            tokens.push(format!("<0x{idx:02X}>"));
            token_types.push(6);
        }

        let mut w = GgufV3Writer::new();
        w.add_metadata("general.architecture", GgufValue::Str("gemma4".to_string()));
        w.add_metadata("gemma4.block_count", GgufValue::U32(layers as u32));
        w.add_metadata("gemma4.context_length", GgufValue::U32(4096));
        w.add_metadata("gemma4.embedding_length", GgufValue::U32(hidden as u32));
        if let Some(arr) = ffn_per_layer {
            w.add_metadata(
                "gemma4.feed_forward_length",
                GgufValue::Array(arr.iter().map(|&v| GgufValue::U32(v as u32)).collect()),
            );
        } else {
            w.add_metadata(
                "gemma4.feed_forward_length",
                GgufValue::U32(ffn_default as u32),
            );
        }
        w.add_metadata("gemma4.attention.head_count", GgufValue::U32(n_qh as u32));
        w.add_metadata(
            "gemma4.attention.head_count_kv",
            GgufValue::U32(n_kvh as u32),
        );
        w.add_metadata(
            "gemma4.attention.key_length",
            GgufValue::U32(hd_glob as u32),
        );
        w.add_metadata(
            "gemma4.attention.key_length_swa",
            GgufValue::U32(hd_swa as u32),
        );
        w.add_metadata(
            "gemma4.attention.sliding_window",
            GgufValue::U32(window as u32),
        );
        w.add_metadata(
            "gemma4.attention.sliding_window_pattern",
            GgufValue::Array(is_swa.iter().map(|&b| GgufValue::Bool(b)).collect()),
        );
        w.add_metadata(
            "gemma4.attention.shared_kv_layers",
            GgufValue::U32(shared_kv as u32),
        );
        w.add_metadata(
            "gemma4.embedding_length_per_layer_input",
            GgufValue::U32(ple_dim as u32),
        );
        w.add_metadata(
            "gemma4.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6_f32),
        );
        w.add_metadata("gemma4.rope.freq_base", GgufValue::F32(1_000_000.0_f32));
        w.add_metadata("gemma4.rope.freq_base_swa", GgufValue::F32(10_000.0_f32));
        w.add_metadata("gemma4.final_logit_softcapping", GgufValue::F32(30.0_f32));
        w.add_metadata("tokenizer.ggml.model", GgufValue::Str("gemma4".to_string()));
        w.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(tokens.into_iter().map(GgufValue::Str).collect()),
        );
        w.add_metadata(
            "tokenizer.ggml.token_type",
            GgufValue::Array(token_types.into_iter().map(GgufValue::I32).collect()),
        );
        w.add_metadata("tokenizer.ggml.merges", GgufValue::Array(Vec::new()));
        w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(2));
        w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(1));
        w.add_metadata("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
        w.add_metadata("tokenizer.ggml.add_space_prefix", GgufValue::Bool(false));

        let add_t = |wr: &mut GgufV3Writer, name: &str, dims: &[usize], raw: Vec<u8>| {
            wr.add_raw_tensor(name, dims.to_vec(), GGML_TYPE_F32, raw)
                .unwrap();
        };
        add_t(
            &mut w,
            "token_embd.weight",
            &[hidden, vocab],
            make_f32_bytes(hidden * vocab, 1, 0.02),
        );
        add_t(
            &mut w,
            "output_norm.weight",
            &[hidden],
            make_norm_bytes(hidden, 2, 0.85),
        );
        add_t(
            &mut w,
            "per_layer_model_proj.weight",
            &[hidden, layers * ple_dim],
            make_f32_bytes(hidden * layers * ple_dim, 3, 0.015),
        );
        add_t(
            &mut w,
            "per_layer_proj_norm.weight",
            &[ple_dim],
            make_norm_bytes(ple_dim, 4, 0.75),
        );
        add_t(
            &mut w,
            "per_layer_token_embd.weight",
            &[layers * ple_dim, vocab],
            make_f32_bytes(layers * ple_dim * vocab, 5, 0.02),
        );
        let mut rf_bytes = Vec::with_capacity((hd_glob / 2) * 4);
        for i in 0..(hd_glob / 2) {
            let v: f32 = if i < 4 { 1.0 } else { 1e30 };
            rf_bytes.extend_from_slice(&v.to_le_bytes());
        }
        add_t(&mut w, "rope_freqs.weight", &[hd_glob / 2], rf_bytes);

        for (l, &swa) in is_swa.iter().enumerate() {
            let hd = if swa { hd_swa } else { hd_glob };
            let (qd, kvd) = (n_qh * hd, n_kvh * hd);
            add_t(
                &mut w,
                &format!("blk.{l}.attn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 10 + l, 0.85),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q.weight"),
                &[hidden, qd],
                make_f32_bytes(hidden * qd, 20 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 21 + l * 10, 0.9),
            );
            if l < n_layer_kv {
                add_t(
                    &mut w,
                    &format!("blk.{l}.attn_k.weight"),
                    &[hidden, kvd],
                    make_f32_bytes(hidden * kvd, 22 + l * 10, 0.015),
                );
                add_t(
                    &mut w,
                    &format!("blk.{l}.attn_v.weight"),
                    &[hidden, kvd],
                    make_f32_bytes(hidden * kvd, 23 + l * 10, 0.015),
                );
                add_t(
                    &mut w,
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &[hd],
                    make_norm_bytes(hd, 24 + l * 10, 0.95),
                );
            }
            add_t(
                &mut w,
                &format!("blk.{l}.attn_output.weight"),
                &[qd, hidden],
                make_f32_bytes(qd * hidden, 25 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.post_attention_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 26 + l * 10, 0.8),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 27 + l * 10, 0.9),
            );
            let ffn = ffn_dims[l];
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_gate.weight"),
                &[hidden, ffn],
                make_f32_bytes(hidden * ffn, 28 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_up.weight"),
                &[hidden, ffn],
                make_f32_bytes(hidden * ffn, 29 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_down.weight"),
                &[ffn, hidden],
                make_f32_bytes(ffn * hidden, 30 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.post_ffw_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 31 + l * 10, 0.8),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.inp_gate.weight"),
                &[hidden, ple_dim],
                make_f32_bytes(hidden * ple_dim, 32 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.proj.weight"),
                &[ple_dim, hidden],
                make_f32_bytes(ple_dim * hidden, 33 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.post_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 34 + l * 10, 0.85),
            );
            let sc = 0.65_f32 + 0.08_f32 * (l as f32);
            add_t(
                &mut w,
                &format!("blk.{l}.layer_output_scale.weight"),
                &[1],
                sc.to_le_bytes().to_vec(),
            );
        }
        w.serialize().unwrap()
    }

    fn temp_gguf_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("tensvode_gemma4_{tag}_{}.gguf", std::process::id()))
    }

    #[test]
    fn format_gemma4_chat_prompt_matches_canonical_template() {
        assert_eq!(
            format_gemma4_chat_prompt(Some("Translate."), "hello", false),
            "<|turn>system\nTranslate.<turn|>\n<|turn>user\nhello<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            format_gemma4_chat_prompt(Some("Translate."), "hello", true),
            "<|turn>system\n<|think|>\nTranslate.<turn|>\n<|turn>user\nhello<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            format_gemma4_chat_prompt(None, "hello", false),
            "<|turn>user\nhello<turn|>\n<|turn>model\n"
        );
    }

    #[test]
    fn streaming_utf8_emitter_handles_multibyte_splits_and_stop_sequences() {
        let stops = vec!["END".to_string()];
        let mut em = StreamingUtf8Emitter::new(&stops);
        let mut chunks = Vec::new();
        let mut cb = |d: &str| {
            chunks.push(d.to_string());
            Ok(())
        };
        let mut opt_cb: Option<DeltaCallback<'_>> = Some(&mut cb);
        let zh = "\u{4f60}\u{597d}".as_bytes();
        assert!(!em.push_bytes(&zh[..2], &mut opt_cb).unwrap());
        assert!(!em.push_bytes(&zh[2..], &mut opt_cb).unwrap());
        assert!(em.push_bytes(b"okENDtail", &mut opt_cb).unwrap());
        let text = em.finish(&mut opt_cb).unwrap();
        assert_eq!(text, "\u{4f60}\u{597d}ok");
        assert_eq!(chunks.concat(), "\u{4f60}\u{597d}ok");
    }

    #[test]
    fn synthetic_gemma4_gguf_cpu_and_metal_parity_prefix_cache_and_cancel() {
        let path = temp_gguf_path("parity");
        std::fs::write(&path, build_synthetic_gemma4_gguf()).unwrap();
        assert!(is_gemma4_gguf(&path));

        let cpu = Gemma4GgufEngine::open_cpu_only(&path).unwrap();
        let gpu = Gemma4GgufEngine::open(&path).unwrap();
        assert_eq!(cpu.turn_end_token(), Some(TokenId(5)));

        let sys_a = "<|turn>system\nabcdefghijklmnop<turn|>\n";
        let sys_b = "<|turn>system\nzyxwvutsrqponmlk<turn|>\n";
        let p_a1 = format!("{sys_a}<|turn>user\nhello<turn|>\n<|turn>model\n");
        let p_a2 = format!("{sys_a}<|turn>user\nworld<turn|>\n<|turn>model\n");
        let p_b1 = format!("{sys_b}<|turn>user\nhello<turn|>\n<|turn>model\n");

        let cpu_logits = cpu.eval_prompt_logits(&p_a1).unwrap();
        let gpu_logits = gpu.eval_prompt_logits(&p_a1).unwrap();
        let max_err = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1.5e-2, "CPU vs Metal logits err={max_err}");

        let cpu_rep = cpu.generate_greedy(&p_a1, 4).unwrap();
        let opts_a = Qwen4GenerateOptions::new(4, 0.0).with_shared_prefix_hint(sys_a);
        let opts_b = Qwen4GenerateOptions::new(4, 0.0).with_shared_prefix_hint(sys_b);
        let r_a1 = gpu.generate_with_options(&p_a1, &opts_a).unwrap();
        assert_eq!(r_a1.generated_tokens, cpu_rep.generated_tokens);

        let _r_b1 = gpu.generate_with_options(&p_b1, &opts_b).unwrap();
        let r_a2 = gpu.generate_with_options(&p_a2, &opts_a).unwrap();
        if gpu.is_resident_gpu_active() {
            assert!(
                r_a2.restored_prefix >= 16,
                "expected pinned sys_a prefix hit, got {}",
                r_a2.restored_prefix
            );
            assert!(gpu.prefix_cache_slot_count() >= 2);
        }

        let cancel = AtomicBool::new(true);
        let err = gpu
            .generate_with_callback(&p_a1, &opts_a, Some(&cancel), |_| Ok(()))
            .unwrap_err();
        assert!(matches!(err, CoreError::Cancelled(_)));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn synthetic_gemma4_e2b_per_layer_ffn_array_and_mqa_cpu_metal_parity() {
        let path = temp_gguf_path("e2b_var_ffn");
        let e2b_ffns = [32_usize, 32, 64, 64];
        std::fs::write(&path, build_synthetic_gemma4_gguf_with(Some(&e2b_ffns), 1)).unwrap();

        let cpu = Gemma4GgufEngine::open_cpu_only(&path).unwrap();
        let gpu = Gemma4GgufEngine::open(&path).unwrap();
        assert_eq!(cpu.metadata().layer_ffn_dims, e2b_ffns);
        assert_eq!(cpu.metadata().ffn_dim, 64);
        assert_eq!(cpu.metadata().num_kv_heads, 1);

        let prompt =
            "<|turn>system\nabcdefghijklmnop<turn|>\n<|turn>user\nhello<turn|>\n<|turn>model\n";
        let cpu_logits = cpu.eval_prompt_logits(prompt).unwrap();
        let gpu_logits = gpu.eval_prompt_logits(prompt).unwrap();
        let max_err = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1.5e-2, "E2B CPU vs Metal logits err={max_err}");
        let cpu_rep = cpu.generate_greedy(prompt, 4).unwrap();
        let gpu_rep = gpu.generate_greedy(prompt, 4).unwrap();
        assert_eq!(gpu_rep.generated_tokens, cpu_rep.generated_tokens);

        let _ = std::fs::remove_file(&path);
    }
}
