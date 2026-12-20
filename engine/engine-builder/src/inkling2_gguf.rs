//! Zero-FP32-expansion GGUF execution engine for `general.architecture == "inkling2_loop"`
//! looped MoE models (`Inkling 2 Mini` and `TML-d24-varloop-research`).
//!
//! Architecture summary:
//! - Prelude (`0..loop_start`), multi-pass looped core (`loop_start..loop_end` repeated
//!   `loop_count` times with cross-pass message mixing and low-rank forget/gain gating),
//!   and postlude (`loop_end..block_count`), each effective pass maintaining its own KV
//!   and causal short-convolution state slot.
//! - Hybrid 5:1 sliding-window attention (1024 window) + global full attention with
//!   relative-position bias (`attn_rel_bias`, zero RoPE), per-query attention sinks,
//!   L2 Q/K/R clipping, no-gamma RMS value norm, logarithmic position scaling on global
//!   layers, and static/dynamic causal short convolutions.
//! - Block attention residuals (`attn_res_block_size`) and 128-expert Top-8 MoE with
//!   sigmoid routing + selection bias, SITU soft-capped activation, and native Metal 4
//!   `GGML_TYPE_NVFP4` / `Q5_K` / `Q8_0` execution.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_loader_gguf::{
    GGML_TYPE_NVFP4, GgufValue, Inkling2LoopMetadata, ShardedGgufReader, decode_ggml_bytes_to_f32,
    dot_nvfp4_f32, ggml_tensor_byte_len,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_loader_gguf::{GGML_TYPE_Q5_K, GGML_TYPE_Q8_0};

use crate::inkling2_resident_wire::ResidentInkling2Driver;
use crate::qwen4_agent_cache::Qwen4GenerateOptions;
use crate::qwen4_gguf::{
    QuantizedGgmlMatrix, QuantizedGgmlMoeSlab, Qwen4GenerateReport, matvec_quantized,
};
use crate::vision_gguf::{MmprojGgufVisionEncoder, discover_sibling_mmproj};

static NEXT_INKLING2_ENGINE_ID: AtomicU64 = AtomicU64::new(1);

/// Result of single-pass Loop-1 (`pass == 0`) hidden extraction with optional Zone-A prefix reuse.
#[derive(Clone, Debug)]
pub struct Inkling2Loop1HiddenOutcome {
    pub hidden: Vec<f32>,
    pub used_resident_gpu: bool,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub loop_passes_executed: u8,
    pub layers_executed: usize,
    pub truncated_tokens: usize,
    pub feature_mode: &'static str,
}

/// Fast header-only probe returning `true` iff `path` is a valid GGUF artifact with
/// `general.architecture == "inkling2_loop"`.
#[must_use]
pub fn is_inkling2_loop_gguf(path: &Path) -> bool {
    let Ok(reader) = ShardedGgufReader::open(path) else {
        return false;
    };
    matches!(
        reader.metadata().get("general.architecture"),
        Some(GgufValue::Str(arch)) if arch == "inkling2_loop"
    )
}

#[derive(Clone, Debug)]
struct DenseF32Matrix {
    in_dim: usize,
    out_dim: usize,
    data: Vec<f32>,
}

impl DenseF32Matrix {
    fn from_reader(reader: &ShardedGgufReader, name: &str) -> CoreResult<Self> {
        let loc = reader
            .tensor_info(name)
            .ok_or(CoreError::ArtifactCorrupted(
                "required 2D tensor missing from inkling2_loop GGUF",
            ))?;
        if loc.dims.len() != 2 {
            return Err(CoreError::InvalidLayout(
                "expected 2D tensor for DenseF32Matrix",
            ));
        }
        let in_dim = loc.dims[0];
        let out_dim = loc.dims[1];
        let raw = reader.read_tensor_raw_bytes(name)?;
        let count = in_dim.checked_mul(out_dim).ok_or(CoreError::InvalidLayout(
            "DenseF32Matrix dimension overflow",
        ))?;
        let data = decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?;
        Ok(Self {
            in_dim,
            out_dim,
            data,
        })
    }

    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.out_dim];
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0_f32;
            for (&w, &xv) in row.iter().zip(x.iter()) {
                acc += w * xv;
            }
            *dst = acc;
        }
        out
    }
}

fn read_f32_tensor(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "required tensor missing from inkling2_loop GGUF",
        ))?;
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("tensor element count overflow"))?;
    }
    let raw = reader.read_tensor_raw_bytes(name)?;
    decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)
}

fn try_read_f32_tensor(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_f32_tensor(reader, name)?))
}

#[derive(Clone, Debug)]
struct LoopControllerWeights {
    ctrl_down: DenseF32Matrix,   // [2*n_embd -> rank]
    ctrl_gain: DenseF32Matrix,   // [rank -> n_embd]
    ctrl_forget: DenseF32Matrix, // [rank -> n_embd]
}

#[derive(Clone, Debug)]
struct LoopLayerWeights {
    msg_query: Vec<f32>, // [4 * n_embd]
    ctrls: [LoopControllerWeights; 4],
}

#[derive(Clone, Debug)]
enum AttnInputNorm {
    SharedSwa(Vec<f32>),
    SeparateFull {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        k_conv_proj: DenseF32Matrix, // [n_embd -> n_conv * n_head_kv]
        v_conv_proj: DenseF32Matrix, // [n_embd -> n_conv * n_head_kv]
    },
}

#[derive(Clone, Debug)]
struct Inkling2LayerWeights {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rel_extent: usize,
    attn_res_query: Option<Vec<f32>>, // [n_embd] or [3 * n_embd]
    attn_inp_norm: AttnInputNorm,
    wq: QuantizedGgmlMatrix,
    wk: QuantizedGgmlMatrix,
    wv: QuantizedGgmlMatrix,
    wo: QuantizedGgmlMatrix,
    wqkv_gate: QuantizedGgmlMatrix,
    attn_rel: QuantizedGgmlMatrix,
    attn_sink_proj: DenseF32Matrix, // [n_embd -> n_head]
    attn_q_clip: Vec<f32>,          // [n_head * head_dim]
    attn_rel_clip: Vec<f32>,        // [n_head * d_rel]
    attn_rel_bias: Vec<f32>,        // [rel_extent * d_rel]
    attn_k_conv: Vec<f32>,          // [n_embd_kv * n_conv]
    attn_v_conv: Vec<f32>,          // [n_embd_kv * n_conv]
    attn_post_conv: Vec<f32>,       // [n_embd * n_conv]
    ffn_res_query: Vec<f32>,        // [n_embd]
    ffn_norm: Vec<f32>,             // [n_embd]
    ffn_gate_inp: DenseF32Matrix,   // [n_embd -> n_expert]
    exp_probs_b: Option<Vec<f32>>,  // [n_expert]
    ffn_gate_up_exps: QuantizedGgmlMoeSlab,
    ffn_gate_up_scales: Vec<f32>, // [n_expert]
    ffn_down_exps: QuantizedGgmlMoeSlab,
    ffn_down_scales: Vec<f32>, // [n_expert]
    ffn_post_conv: Vec<f32>,   // [n_embd * n_conv]
}

#[derive(Clone, Debug)]
struct CausalShortConvState {
    channels: usize,
    hist_len: usize, // n_conv - 1
    buf: Vec<f32>,   // [channels * hist_len], oldest to newest
}

impl CausalShortConvState {
    fn new(channels: usize, n_conv: usize) -> Self {
        let hist_len = n_conv.saturating_sub(1);
        Self {
            channels,
            hist_len,
            buf: vec![0.0_f32; channels * hist_len],
        }
    }

    /// Runs causal short convolution with residual and normalization:
    /// `out = (cur + ssm_conv(hist ++ cur, w) + dynamic_conv) / sqrt((dynamic ? 2 : 1)*n_conv + 1)`.
    fn step(
        &mut self,
        cur: &[f32],
        weight: &[f32],
        dynamic: Option<&[f32]>,
        n_conv: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.channels];
        let hlen = self.hist_len;
        let dyn_heads = dynamic.map_or(0, |d| d.len() / n_conv);
        let head_dim = self.channels.checked_div(dyn_heads).unwrap_or(0);
        let scale =
            1.0_f32 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();

        for c in 0..self.channels {
            let h_off = c * hlen;
            let w_off = c * n_conv;
            let mut acc = 0.0_f32;
            for k in 0..hlen {
                acc += self.buf[h_off + k] * weight[w_off + k];
            }
            acc += cur[c] * weight[w_off + hlen];

            if let Some(dyn_taps) = dynamic {
                let head = c / head_dim;
                let t_off = head * n_conv;
                // lag 0 -> cur, lag 1 -> hist[hlen - 1], ..., lag hlen -> hist[0]
                acc += cur[c] * dyn_taps[t_off];
                for lag in 1..n_conv {
                    let h_idx = hlen - lag;
                    acc += self.buf[h_off + h_idx] * dyn_taps[t_off + lag];
                }
            }

            // Shift history left by 1 and append current input.
            if hlen > 1 {
                self.buf.copy_within(h_off + 1..h_off + hlen, h_off);
            }
            if hlen > 0 {
                self.buf[h_off + hlen - 1] = cur[c];
            }

            out[c] = (cur[c] + acc) * scale;
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SlotKvConvState {
    is_swa: bool,
    swa_window: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pos_cache: Vec<usize>,
    k_conv: CausalShortConvState,
    v_conv: CausalShortConvState,
    attn_post_conv: CausalShortConvState,
    ffn_post_conv: CausalShortConvState,
}

impl SlotKvConvState {
    fn new(
        is_swa: bool,
        swa_window: usize,
        n_head_kv: usize,
        head_dim: usize,
        n_embd: usize,
        n_conv: usize,
    ) -> Self {
        let kv_dim = n_head_kv * head_dim;
        Self {
            is_swa,
            swa_window,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            pos_cache: Vec::new(),
            k_conv: CausalShortConvState::new(kv_dim, n_conv),
            v_conv: CausalShortConvState::new(kv_dim, n_conv),
            attn_post_conv: CausalShortConvState::new(n_embd, n_conv),
            ffn_post_conv: CausalShortConvState::new(n_embd, n_conv),
        }
    }

    fn append_kv(&mut self, pos: usize, k: Vec<f32>, v: Vec<f32>) {
        if self.is_swa && self.k_cache.len() == self.swa_window {
            let slot = pos % self.swa_window;
            self.k_cache[slot] = k;
            self.v_cache[slot] = v;
            self.pos_cache[slot] = pos;
        } else {
            self.k_cache.push(k);
            self.v_cache.push(v);
            self.pos_cache.push(pos);
        }
    }
}

/// Real zero-FP32-expansion GGUF inference engine for `inkling2_loop` models.
pub struct Inkling2GgufEngine {
    #[cfg_attr(
        not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
        allow(dead_code)
    )]
    engine_id: u64,
    model_path: PathBuf,
    reader: ShardedGgufReader,
    meta: Inkling2LoopMetadata,
    tokenizer: Arc<dyn Tokenizer>,
    json_vocab_pieces: std::sync::OnceLock<Arc<Vec<String>>>,
    eos_token_id: u32,
    token_embd_ggml_type: u32,
    token_embd_row_bytes: usize,
    token_embd_norm: Vec<f32>,
    output_weight: Option<QuantizedGgmlMatrix>,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    layers: Vec<Inkling2LayerWeights>,
    loop_layers: Vec<LoopLayerWeights>,
    resident_gpu: Option<ResidentInkling2Driver>,
    gpu_mutation_epoch: AtomicU64,
    vision_encoder: Mutex<Option<(PathBuf, Arc<MmprojGgufVisionEncoder>)>>,
    lm_head_lora: Option<Inkling2LmHeadLora>,
}

impl Inkling2GgufEngine {
    /// Opens an `inkling2_loop` GGUF file (or directory containing it) and loads all
    /// compact quantized weights without FP32 expansion.
    /// Opens a sharded or single-file `inkling2_loop` GGUF with default metadata loop count.
    pub fn open(path: &Path) -> CoreResult<Self> {
        let env_passes = std::env::var("TV_INKLING2_LOOP_PASSES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let allow_override = std::env::var("TV_INKLING2_ALLOW_VARLOOP_OVERRIDE")
            .ok()
            .as_deref()
            == Some("1");
        Self::open_with_loop_passes_override(path, env_passes, allow_override)
    }

    /// Opens an `inkling2_loop` GGUF validating `inkling2_loop.loop.varying` and requested
    /// depth against the permitted depth set (`F04` / `C04`).
    pub fn open_with_loop_passes(path: &Path, requested_passes: Option<usize>) -> CoreResult<Self> {
        Self::open_with_loop_passes_inner(path, requested_passes, false)
    }

    fn open_with_loop_passes_inner(
        path: &Path,
        requested_passes: Option<usize>,
        allow_varloop_override: bool,
    ) -> CoreResult<Self> {
        let reader = ShardedGgufReader::open(path)?;
        let mut meta = reader.inkling2_loop_metadata()?;
        let effective_passes = requested_passes.unwrap_or(meta.loop_count);
        let policy = if meta.loop_varying || allow_varloop_override {
            tensvode_model_config::loop_models::LoopDepthPolicy::VarLoop {
                default_passes: meta.loop_count,
                allowed_depths: vec![1, 2, 3, 4, 5],
            }
        } else {
            tensvode_model_config::loop_models::LoopDepthPolicy::FixedDepth {
                declared_passes: meta.loop_count,
            }
        };
        let _schedule = tensvode_model_config::loop_models::LoopExecutionSchedule::resolve_checked(
            meta.block_count,
            meta.loop_start,
            meta.loop_end,
            policy,
            effective_passes,
        )?;
        meta.loop_count = effective_passes;

        let tokenizer: Arc<dyn Tokenizer> = Arc::new(reader.extract_embedded_tokenizer()?);
        let tok_vocab = tokenizer.vocab_size();
        if tok_vocab > 0 {
            meta.vocab_size_unpadded = meta.vocab_size_unpadded.min(tok_vocab);
        }
        let eos_token_id = match reader.metadata().get("tokenizer.ggml.eos_token_id") {
            Some(GgufValue::U32(v)) => *v,
            Some(GgufValue::I32(v)) if *v >= 0 => *v as u32,
            _ => 200_006,
        };

        let embd_loc =
            reader
                .tensor_info("token_embd.weight")
                .ok_or(CoreError::ArtifactCorrupted(
                    "missing token_embd.weight in inkling2_loop GGUF",
                ))?;
        let token_embd_ggml_type = embd_loc.ggml_type;
        let token_embd_row_bytes =
            ggml_tensor_byte_len(token_embd_ggml_type, meta.embedding_length)?;

        if let Some(gpu) = ResidentInkling2Driver::try_open(path, &reader, &meta)? {
            return Ok(Self {
                engine_id: NEXT_INKLING2_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
                model_path: path.to_path_buf(),
                reader,
                meta,
                tokenizer,
                json_vocab_pieces: std::sync::OnceLock::new(),
                eos_token_id,
                token_embd_ggml_type,
                token_embd_row_bytes,
                token_embd_norm: Vec::new(),
                output_weight: None,
                output_norm: Vec::new(),
                output_res_query: Vec::new(),
                layers: Vec::new(),
                loop_layers: Vec::new(),
                resident_gpu: Some(gpu),
                gpu_mutation_epoch: AtomicU64::new(0),
                vision_encoder: Mutex::new(None),
                lm_head_lora: None,
            });
        }

        let token_embd_norm = read_f32_tensor(&reader, "token_embd_norm.weight")?;

        // Slice output.weight to vocab_size_unpadded rows so padded vocabulary rows are never computed.
        let mut output_weight = QuantizedGgmlMatrix::from_reader(&reader, "output.weight")?;
        if meta.vocab_size_unpadded > 0 && meta.vocab_size_unpadded < output_weight.out_dim {
            let out_row_bytes =
                ggml_tensor_byte_len(output_weight.ggml_type, output_weight.in_dim)?;
            let keep_bytes = out_row_bytes
                .checked_mul(meta.vocab_size_unpadded)
                .ok_or(CoreError::InvalidLayout("output.weight byte overflow"))?;
            output_weight.raw_bytes.truncate(keep_bytes);
            output_weight.out_dim = meta.vocab_size_unpadded;
        }
        let output_norm = read_f32_tensor(&reader, "output_norm.weight")?;
        let output_res_query = read_f32_tensor(&reader, "output_res_query.weight")?;

        let mut layers = Vec::with_capacity(meta.block_count);
        for i in 0..meta.block_count {
            let is_swa = meta.sliding_window_pattern.get(i).copied().unwrap_or(true);
            let n_head = meta.head_count.get(i).copied().unwrap_or(24);
            let n_head_kv = meta.head_count_kv.get(i).copied().unwrap_or(8);
            let head_dim = meta.key_length;
            let rel_extent = if is_swa {
                meta.sliding_window
            } else {
                meta.relative_extent
            };

            let attn_res_query = if i > 0 {
                Some(read_f32_tensor(
                    &reader,
                    &format!("blk.{i}.attn_res_query.weight"),
                )?)
            } else {
                None
            };

            let attn_inp_norm = if is_swa {
                AttnInputNorm::SharedSwa(read_f32_tensor(
                    &reader,
                    &format!("blk.{i}.attn_norm.weight"),
                )?)
            } else {
                AttnInputNorm::SeparateFull {
                    q: read_f32_tensor(&reader, &format!("blk.{i}.attn_q_inp_norm.weight"))?,
                    k: read_f32_tensor(&reader, &format!("blk.{i}.attn_k_inp_norm.weight"))?,
                    v: read_f32_tensor(&reader, &format!("blk.{i}.attn_v_inp_norm.weight"))?,
                    k_conv_proj: DenseF32Matrix::from_reader(
                        &reader,
                        &format!("blk.{i}.attn_k_conv_proj.weight"),
                    )?,
                    v_conv_proj: DenseF32Matrix::from_reader(
                        &reader,
                        &format!("blk.{i}.attn_v_conv_proj.weight"),
                    )?,
                }
            };

            let ffn_gate_up_exps = QuantizedGgmlMoeSlab::try_from_reader(
                &reader,
                &format!("blk.{i}.ffn_gate_up_exps.weight"),
            )?
            .ok_or(CoreError::ArtifactCorrupted(
                "missing ffn_gate_up_exps.weight in inkling2_loop GGUF",
            ))?;
            let ffn_gate_up_scales =
                try_read_f32_tensor(&reader, &format!("blk.{i}.ffn_gate_up_exps.scale"))?
                    .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);

            let ffn_down_exps = QuantizedGgmlMoeSlab::try_from_reader(
                &reader,
                &format!("blk.{i}.ffn_down_exps.weight"),
            )?
            .ok_or(CoreError::ArtifactCorrupted(
                "missing ffn_down_exps.weight in inkling2_loop GGUF",
            ))?;
            let ffn_down_scales =
                try_read_f32_tensor(&reader, &format!("blk.{i}.ffn_down_exps.scale"))?
                    .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);

            layers.push(Inkling2LayerWeights {
                is_swa,
                n_head,
                n_head_kv,
                head_dim,
                rel_extent,
                attn_res_query,
                attn_inp_norm,
                wq: QuantizedGgmlMatrix::from_reader(&reader, &format!("blk.{i}.attn_q.weight"))?,
                wk: QuantizedGgmlMatrix::from_reader(&reader, &format!("blk.{i}.attn_k.weight"))?,
                wv: QuantizedGgmlMatrix::from_reader(&reader, &format!("blk.{i}.attn_v.weight"))?,
                wo: QuantizedGgmlMatrix::from_reader(
                    &reader,
                    &format!("blk.{i}.attn_output.weight"),
                )?,
                wqkv_gate: QuantizedGgmlMatrix::from_reader(
                    &reader,
                    &format!("blk.{i}.attn_gate.weight"),
                )?,
                attn_rel: QuantizedGgmlMatrix::from_reader(
                    &reader,
                    &format!("blk.{i}.attn_rel.weight"),
                )?,
                attn_sink_proj: DenseF32Matrix::from_reader(
                    &reader,
                    &format!("blk.{i}.attn_sink_proj.weight"),
                )?,
                attn_q_clip: read_f32_tensor(&reader, &format!("blk.{i}.attn_q_clip.weight"))?,
                attn_rel_clip: read_f32_tensor(&reader, &format!("blk.{i}.attn_rel_clip.weight"))?,
                attn_rel_bias: read_f32_tensor(&reader, &format!("blk.{i}.attn_rel_bias.weight"))?,
                attn_k_conv: read_f32_tensor(&reader, &format!("blk.{i}.attn_k_conv.weight"))?,
                attn_v_conv: read_f32_tensor(&reader, &format!("blk.{i}.attn_v_conv.weight"))?,
                attn_post_conv: read_f32_tensor(
                    &reader,
                    &format!("blk.{i}.attn_post_conv.weight"),
                )?,
                ffn_res_query: read_f32_tensor(&reader, &format!("blk.{i}.ffn_res_query.weight"))?,
                ffn_norm: read_f32_tensor(&reader, &format!("blk.{i}.ffn_norm.weight"))?,
                ffn_gate_inp: DenseF32Matrix::from_reader(
                    &reader,
                    &format!("blk.{i}.ffn_gate_inp.weight"),
                )?,
                exp_probs_b: try_read_f32_tensor(&reader, &format!("blk.{i}.exp_probs_b.bias"))?,
                ffn_gate_up_exps,
                ffn_gate_up_scales,
                ffn_down_exps,
                ffn_down_scales,
                ffn_post_conv: read_f32_tensor(&reader, &format!("blk.{i}.ffn_post_conv.weight"))?,
            });
        }

        let mut loop_layers = Vec::with_capacity(meta.loop_end - meta.loop_start);
        for ip in meta.loop_start..meta.loop_end {
            let msg_query = read_f32_tensor(&reader, &format!("blk.{ip}.loop_msg_query.weight"))?;
            let names = ["q", "k", "v", "ffn"];
            let mut ctrl_vec = Vec::with_capacity(4);
            for c_name in names {
                ctrl_vec.push(LoopControllerWeights {
                    ctrl_down: DenseF32Matrix::from_reader(
                        &reader,
                        &format!("blk.{ip}.loop_{c_name}_ctrl_down.weight"),
                    )?,
                    ctrl_gain: DenseF32Matrix::from_reader(
                        &reader,
                        &format!("blk.{ip}.loop_{c_name}_ctrl_gain.weight"),
                    )?,
                    ctrl_forget: DenseF32Matrix::from_reader(
                        &reader,
                        &format!("blk.{ip}.loop_{c_name}_ctrl_forget.weight"),
                    )?,
                });
            }
            let ctrls: [LoopControllerWeights; 4] = ctrl_vec
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 loop controllers"))?;
            loop_layers.push(LoopLayerWeights { msg_query, ctrls });
        }

        Ok(Self {
            engine_id: NEXT_INKLING2_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
            model_path: path.to_path_buf(),
            reader,
            meta,
            tokenizer,
            eos_token_id,
            token_embd_ggml_type,
            token_embd_row_bytes,
            token_embd_norm,
            output_weight: Some(output_weight),
            output_norm,
            output_res_query,
            layers,
            loop_layers,
            resident_gpu: None,
            gpu_mutation_epoch: AtomicU64::new(0),
            json_vocab_pieces: std::sync::OnceLock::new(),
            vision_encoder: Mutex::new(None),
            lm_head_lora: None,
        })
    }

    #[must_use]
    pub fn metadata(&self) -> &Inkling2LoopMetadata {
        &self.meta
    }

    /// Returns the exact token count for `prompt` using the loaded GGUF tokenizer.
    #[must_use]
    pub fn count_prompt_tokens(&self, prompt: &str) -> Option<usize> {
        self.tokenizer
            .encode_bytes(prompt.as_bytes(), Some(prompt))
            .ok()
            .map(|e| e.tokens.len().max(1))
    }

    /// Returns the active logical maximum context length in tokens (default 500K).
    #[must_use]
    pub fn max_context_length(&self) -> usize {
        if let Some(ref gpu) = self.resident_gpu {
            return gpu.max_seq_len();
        }
        std::env::var("TV_INKLING2_MAX_SEQ_LEN")
            .ok()
            .or_else(|| std::env::var("TV_MAX_SEQ_LEN").ok())
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(1_048_576)
    }

    /// Returns `true` when the Metal GPU-resident Inkling2 backend is active.
    #[must_use]
    pub fn is_resident_gpu_active(&self) -> bool {
        self.resident_gpu.is_some()
    }

    /// Returns the monotonic mutation epoch of the shared resident GPU KV/SConv buffers.
    /// Incremented on every HTTP or realtime GPU turn so concurrent sessions can detect
    /// ownership changes and restore their O(1) GPU-Blit checkpoints before appending Turn 2+.
    #[must_use]
    pub fn resident_gpu_epoch(&self) -> u64 {
        self.gpu_mutation_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn bump_resident_gpu_epoch(&self) -> u64 {
        self.gpu_mutation_epoch
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1)
    }

    /// Returns the current live sequence position of the resident GPU driver (or `None` on CPU).
    #[must_use]
    pub fn resident_gpu_seq_pos(&self) -> Option<usize> {
        self.resident_gpu
            .as_ref()
            .and_then(|gpu| gpu.seq_pos().ok())
    }

    /// Computes canonical Inkling-2 L1 prefix cache anchor token positions (`>= 32` tokens)
    /// shared identically between HTTP `/v1/chat/completions` and `tv-tcp/v1` realtime sessions.
    pub(crate) fn compute_inkling2_prefix_anchors(
        &self,
        prompt: &str,
        prompt_u32: &[u32],
        shared_prefix_hint: Option<&str>,
    ) -> Vec<usize> {
        let mut anchors = Vec::with_capacity(3);
        let mut try_push_prefix = |prefix_str: &str| {
            if prefix_str.is_empty() {
                return;
            }
            if let Ok(enc) = self
                .tokenizer
                .encode_bytes(prefix_str.as_bytes(), Some(prefix_str))
            {
                let n = enc.tokens.len();
                if n >= 32
                    && n < prompt_u32.len().saturating_sub(1)
                    && !anchors.contains(&n)
                    && enc
                        .tokens
                        .iter()
                        .zip(prompt_u32.iter())
                        .all(|(a, &b)| a.0 == b)
                {
                    anchors.push(n);
                }
            }
        };
        if let Some(hint) = shared_prefix_hint
            && !hint.is_empty()
            && prompt.starts_with(hint)
        {
            try_push_prefix(hint);
        }
        let end_tag = "<|end_message|>";
        if prompt.starts_with("<|message_system|>")
            && let Some(end_idx) = prompt.find(end_tag)
        {
            try_push_prefix(&prompt[..end_idx + end_tag.len()]);
        }
        if let Some(user_idx) = prompt.find("<|message_user|>")
            && user_idx > 0
        {
            try_push_prefix(&prompt[..user_idx]);
        }
        anchors
    }

    /// Returns the actual resident GPU backend kind when GPU-resident execution is active (`F25`).
    #[must_use]
    pub fn resident_backend_kind(&self) -> Option<tensvode_model_ir::ResidentGpuBackend> {
        self.resident_gpu
            .as_ref()
            .map(|drv| drv.resident_backend_kind())
    }

    /// Returns the active execution backend for this Inkling2 session (`F25` truthful Metal/CUDA).
    #[must_use]
    pub fn effective_backend(&self) -> crate::qwen4_expert_pool::ExecutionBackendKind {
        match self.resident_backend_kind() {
            Some(tensvode_model_ir::ResidentGpuBackend::Metal) => {
                crate::qwen4_expert_pool::ExecutionBackendKind::FullResidentMetal
            }
            Some(tensvode_model_ir::ResidentGpuBackend::Cuda { .. }) => {
                crate::qwen4_expert_pool::ExecutionBackendKind::FullResidentCuda
            }
            None => crate::qwen4_expert_pool::ExecutionBackendKind::CpuFullResident,
        }
    }

    #[must_use]
    pub fn effective_layer_count(&self) -> usize {
        self.meta.block_count
            + (self.meta.loop_count.saturating_sub(1)) * (self.meta.loop_end - self.meta.loop_start)
    }

    fn alloc_slot_states(&self) -> Vec<SlotKvConvState> {
        if self.resident_gpu.is_some() || self.layers.len() < self.meta.block_count {
            return Vec::new();
        }
        let n_slots = self.effective_layer_count();
        let n_phys = self.meta.block_count;
        let core_len = self.meta.loop_end - self.meta.loop_start;
        let mut slots = Vec::with_capacity(n_slots);
        for slot in 0..n_slots {
            let ip = if slot < n_phys {
                slot
            } else {
                self.meta.loop_start + (slot - n_phys) % core_len
            };
            let layer = &self.layers[ip];
            slots.push(SlotKvConvState::new(
                layer.is_swa,
                self.meta.sliding_window,
                layer.n_head_kv,
                layer.head_dim,
                self.meta.embedding_length,
                self.meta.shortconv_l_cache,
            ));
        }
        slots
    }

    fn read_token_embedding(&self, token_id: u32, scratch: &mut Vec<u8>) -> CoreResult<Vec<f32>> {
        let row_idx = token_id as usize;
        if row_idx >= self.meta.vocab_size {
            return Err(CoreError::InvalidLayout("token id exceeds vocab_size"));
        }
        let byte_off = (row_idx as u64)
            .checked_mul(self.token_embd_row_bytes as u64)
            .ok_or(CoreError::InvalidLayout("token_embd byte offset overflow"))?;
        scratch.resize(self.token_embd_row_bytes, 0_u8);
        self.reader
            .read_tensor_subrange_into("token_embd.weight", byte_off, scratch)?;
        let emb = decode_ggml_bytes_to_f32(
            self.token_embd_ggml_type,
            scratch,
            self.meta.embedding_length,
        )?;
        Ok(rms_norm_with_weight(
            &emb,
            &self.token_embd_norm,
            self.meta.rms_norm_eps,
        ))
    }

    /// Runs a single forward step for `token_id` at sequence position `pos`.
    /// When `compute_logits` is `false`, skips the 200K LM head projection during prompt prefill.
    fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        slots: &mut [SlotKvConvState],
        emb_scratch: &mut Vec<u8>,
        compute_logits: bool,
    ) -> CoreResult<Vec<f32>> {
        let cur = self.read_token_embedding(token_id, emb_scratch)?;
        self.forward_embedding(cur, pos, slots, compute_logits)
    }

    fn forward_embedding(
        &self,
        mut cur: Vec<f32>,
        pos: usize,
        slots: &mut [SlotKvConvState],
        compute_logits: bool,
    ) -> CoreResult<Vec<f32>> {
        if self.is_resident_gpu_active() || self.layers.len() < self.meta.block_count {
            return Err(CoreError::Unsupported(
                "Inkling2 host CPU forward is unavailable when GPU-resident session is active (re-open with TV_INKLING2_CPU=1)",
            ));
        }
        if slots.len() < self.effective_layer_count() {
            return Err(CoreError::InvalidLayout(
                "Inkling2 slot state buffer shorter than effective_layer_count",
            ));
        }
        let n_embd = self.meta.embedding_length;
        let start = self.meta.loop_start;
        let end = self.meta.loop_end;
        let n_phys = self.meta.block_count;
        let tau = 1.0_f32
            + self.meta.log_scale_alpha
                * (((pos + 1) as f32) / (self.meta.log_scale_floor as f32))
                    .max(1.0_f32)
                    .ln();

        // Store normalized block residual vectors directly so repeated `mix()` calls never re-normalize.
        let mut blocks_norm: Vec<Vec<f32>> = Vec::new();

        for (ip, slot_st) in slots.iter_mut().enumerate().take(start) {
            cur = self.run_layer(ip, ip, pos, tau, cur, &mut blocks_norm, None, slot_st)?;
        }

        let prelude = cur.clone();
        let prelude_blocks = blocks_norm.clone();
        for pass in 0..self.meta.loop_count {
            let mut bank_norm: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Option<Vec<f32>> = None;
            if pass > 0 {
                let split_at = (prelude_blocks.len() + 1).min(blocks_norm.len());
                bank_norm.extend_from_slice(&blocks_norm[split_at..]);
                bank_out = Some(cur);
                cur = prelude.clone();
                blocks_norm = prelude_blocks.clone();
            }
            for ip in start..end {
                let slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * (end - start) + (ip - start)
                };
                if pass == 0 {
                    cur = self.run_layer(
                        slot,
                        ip,
                        pos,
                        tau,
                        cur,
                        &mut blocks_norm,
                        None,
                        &mut slots[slot],
                    )?;
                } else {
                    let loop_w = &self.loop_layers[ip - start];
                    let b_out = bank_out.as_deref().unwrap_or(&cur);
                    let msgs = mix_depth(&bank_norm, b_out, &loop_w.msg_query, 4, n_embd);
                    cur = self.run_layer(
                        slot,
                        ip,
                        pos,
                        tau,
                        cur,
                        &mut blocks_norm,
                        Some((&msgs, loop_w)),
                        &mut slots[slot],
                    )?;
                }
            }
        }

        for (ip, slot_st) in slots.iter_mut().enumerate().take(n_phys).skip(end) {
            cur = self.run_layer(ip, ip, pos, tau, cur, &mut blocks_norm, None, slot_st)?;
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        let mixed = mix_depth(&blocks_norm, &cur, &self.output_res_query, 1, n_embd);
        let normed = rms_norm_with_weight(&mixed[0], &self.output_norm, self.meta.rms_norm_eps);
        let output_weight = self
            .output_weight
            .as_ref()
            .ok_or(CoreError::InvalidLayout("host output_weight unavailable"))?;
        let mut logits = matvec_quantized(output_weight, &normed)?;
        let cap = self.meta.final_logit_softcapping;
        if cap > 0.0_f32 {
            let inv_cap = 1.0_f32 / cap;
            for l in &mut logits {
                *l = cap * (*l * inv_cap).tanh();
            }
        }
        Ok(logits)
    }

    /// Public composition step executing `token_id` on a fresh or caller-managed chat session
    /// with 4-site host tap collection and optional LM-head skipping (`C10`, `F07`).
    ///
    /// Fails closed with `CoreError::Unsupported` when host layers were moved to a GPU-resident
    /// session (`TV-18`) rather than indexing empty CPU layer slabs or slots.
    pub fn compose_step_token(
        &self,
        session: &mut Inkling2ChatSession,
        token_id: u32,
        need_final_hidden: bool,
        need_logits: bool,
        collector: Option<&mut crate::inkling2_tap::Inkling2HostTapCollector>,
    ) -> CoreResult<crate::inkling2_tap::Inkling2ComposeStepOutput> {
        if self.is_resident_gpu_active() || self.layers.len() < self.meta.block_count {
            return Err(CoreError::Unsupported(
                "Inkling2 compose_step_token host tap trace is unavailable when GPU-resident session is active (re-open with TV_INKLING2_CPU=1)",
            ));
        }
        let out = self.forward_token_with_compose_taps(
            token_id,
            session.pos,
            &mut session.slots,
            &mut session.emb_scratch,
            need_final_hidden,
            need_logits,
            collector,
        )?;
        session.pos = session.pos.saturating_add(1);
        Ok(out)
    }

    /// Composition-aware host forward step exposing all 4 canonical Inkling 2 sites (`prelude.out`,
    /// `loop.pass_end`, `loop.msg`, `epilogue.post_mix_norm`), zero-init gated writeback,
    /// decoupled `need_final_hidden` vs `need_logits`, and atomic KV/tap rollback on overflow
    /// (`A1.09`, `C10`, `F07`, `TV-18`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token_with_compose_taps(
        &self,
        token_id: u32,
        pos: usize,
        slots: &mut [SlotKvConvState],
        emb_scratch: &mut Vec<u8>,
        need_final_hidden: bool,
        need_logits: bool,
        mut collector: Option<&mut crate::inkling2_tap::Inkling2HostTapCollector>,
    ) -> CoreResult<crate::inkling2_tap::Inkling2ComposeStepOutput> {
        if self.is_resident_gpu_active() || self.layers.len() < self.meta.block_count {
            return Err(CoreError::Unsupported(
                "Inkling2 host compose tap trace is unavailable when GPU-resident session is active (re-open with TV_INKLING2_CPU=1)",
            ));
        }
        if slots.len() < self.effective_layer_count() {
            return Err(CoreError::InvalidLayout(
                "Inkling2 slot state buffer shorter than effective_layer_count",
            ));
        }
        let slots_backup = slots.to_vec();
        let col_snap = collector
            .as_deref()
            .map(crate::inkling2_tap::Inkling2HostTapCollector::snapshot);
        let step_start_len = col_snap.map_or(0, |s| s.captured_len);
        let res = self.forward_token_with_compose_taps_inner(
            token_id,
            pos,
            slots,
            emb_scratch,
            need_final_hidden,
            need_logits,
            collector.as_deref_mut(),
            step_start_len,
        );
        if res.is_err() {
            slots.clone_from_slice(&slots_backup);
            if let (Some(col), Some(snap)) = (collector, col_snap) {
                col.rollback_to(snap);
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_with_compose_taps_inner(
        &self,
        token_id: u32,
        pos: usize,
        slots: &mut [SlotKvConvState],
        emb_scratch: &mut Vec<u8>,
        need_final_hidden: bool,
        need_logits: bool,
        mut collector: Option<&mut crate::inkling2_tap::Inkling2HostTapCollector>,
        step_start_len: usize,
    ) -> CoreResult<crate::inkling2_tap::Inkling2ComposeStepOutput> {
        let mut cur = self.read_token_embedding(token_id, emb_scratch)?;
        let n_embd = self.meta.embedding_length;
        let start = self.meta.loop_start;
        let end = self.meta.loop_end;
        let n_phys = self.meta.block_count;
        let tau = 1.0_f32
            + self.meta.log_scale_alpha
                * (((pos + 1) as f32) / (self.meta.log_scale_floor as f32))
                    .max(1.0_f32)
                    .ln();
        let mut blocks_norm: Vec<Vec<f32>> = Vec::new();

        for (ip, slot_st) in slots.iter_mut().enumerate().take(start) {
            cur = self.run_layer(ip, ip, pos, tau, cur, &mut blocks_norm, None, slot_st)?;
        }
        if let Some(col) = collector.as_deref_mut() {
            col.maybe_apply_writeback(crate::inkling2_tap::SITE_PRELUDE_OUT, &mut cur);
            col.record_site(
                crate::inkling2_tap::SITE_PRELUDE_OUT,
                start.saturating_sub(1),
                0,
                start.saturating_sub(1),
                tensvode_model_ir::SiteStage::BeforeVisit,
                &cur,
            )?;
        }

        let prelude = cur.clone();
        let prelude_blocks = blocks_norm.clone();
        for pass in 0..self.meta.loop_count {
            let mut bank_norm: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Option<Vec<f32>> = None;
            if pass > 0 {
                let split_at = (prelude_blocks.len() + 1).min(blocks_norm.len());
                bank_norm.extend_from_slice(&blocks_norm[split_at..]);
                bank_out = Some(cur);
                cur = prelude.clone();
                blocks_norm = prelude_blocks.clone();
            }
            for ip in start..end {
                let slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * (end - start) + (ip - start)
                };
                if pass == 0 {
                    cur = self.run_layer(
                        slot,
                        ip,
                        pos,
                        tau,
                        cur,
                        &mut blocks_norm,
                        None,
                        &mut slots[slot],
                    )?;
                } else {
                    let loop_w = &self.loop_layers[ip - start];
                    let b_out = bank_out.as_deref().unwrap_or(&cur);
                    let msgs = mix_depth(&bank_norm, b_out, &loop_w.msg_query, 4, n_embd);
                    if let Some(col) = collector.as_deref_mut() {
                        let visit = tensvode_model_ir::ExecutionSite::compute_visit(
                            ip,
                            pass,
                            start,
                            end,
                            self.meta.loop_count,
                        )?;
                        let flat_msgs: Vec<f32> = msgs.iter().flatten().copied().collect();
                        col.record_site(
                            crate::inkling2_tap::SITE_LOOP_MSG,
                            ip,
                            pass,
                            visit,
                            tensvode_model_ir::SiteStage::BeforeVisit,
                            &flat_msgs,
                        )?;
                    }
                    cur = self.run_layer(
                        slot,
                        ip,
                        pos,
                        tau,
                        cur,
                        &mut blocks_norm,
                        Some((&msgs, loop_w)),
                        &mut slots[slot],
                    )?;
                }
            }
            if let Some(col) = collector.as_deref_mut() {
                let visit = tensvode_model_ir::ExecutionSite::compute_visit(
                    end.saturating_sub(1),
                    pass,
                    start,
                    end,
                    self.meta.loop_count,
                )?;
                col.maybe_apply_writeback(crate::inkling2_tap::SITE_LOOP_PASS_END, &mut cur);
                let _ = col.maybe_apply_pass_aware_writeback(
                    end.saturating_sub(1),
                    pass,
                    crate::inkling2_tap::SITE_LOOP_PASS_END,
                    &mut cur,
                )?;
                col.record_site(
                    crate::inkling2_tap::SITE_LOOP_PASS_END,
                    end.saturating_sub(1),
                    pass,
                    visit,
                    tensvode_model_ir::SiteStage::PassEndBeforeReset,
                    &cur,
                )?;
            }
        }

        for (ip, slot_st) in slots.iter_mut().enumerate().take(n_phys).skip(end) {
            cur = self.run_layer(ip, ip, pos, tau, cur, &mut blocks_norm, None, slot_st)?;
        }

        let (post_mix_norm, logits, lm_head_gemv_calls) = if need_final_hidden || need_logits {
            let mixed = mix_depth(&blocks_norm, &cur, &self.output_res_query, 1, n_embd);
            let mut normed =
                rms_norm_with_weight(&mixed[0], &self.output_norm, self.meta.rms_norm_eps);
            if let Some(col) = collector.as_deref_mut() {
                col.maybe_apply_writeback(
                    crate::inkling2_tap::SITE_EPILOGUE_POST_MIX_NORM,
                    &mut normed,
                );
                let final_visit = start + self.meta.loop_count * (end - start) + (n_phys - end);
                col.record_site(
                    crate::inkling2_tap::SITE_EPILOGUE_POST_MIX_NORM,
                    n_phys.saturating_sub(1),
                    0,
                    final_visit,
                    tensvode_model_ir::SiteStage::PostFinalNorm,
                    &normed,
                )?;
            }
            if need_logits {
                let output_weight = self
                    .output_weight
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("host output_weight unavailable"))?;
                let mut lg = matvec_quantized(output_weight, &normed)?;
                let cap = self.meta.final_logit_softcapping;
                if cap > 0.0_f32 {
                    let inv_cap = 1.0_f32 / cap;
                    for v in &mut lg {
                        *v = cap * (*v * inv_cap).tanh();
                    }
                }
                (
                    if need_final_hidden {
                        Some(normed)
                    } else {
                        None
                    },
                    Some(lg),
                    1_u64,
                )
            } else {
                (Some(normed), None, 0_u64)
            }
        } else {
            (None, None, 0_u64)
        };

        let observed = collector.map_or_else(Vec::new, |c| c.step_delta(step_start_len));
        Ok(crate::inkling2_tap::Inkling2ComposeStepOutput {
            logits,
            post_mix_norm,
            observed,
            lm_head_gemv_calls,
            metadata: std::collections::BTreeMap::from([
                ("loop_passes".to_string(), self.meta.loop_count.to_string()),
                (
                    "loop_varying".to_string(),
                    self.meta.loop_varying.to_string(),
                ),
            ]),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        slot: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        cur: Vec<f32>,
        blocks_norm: &mut Vec<Vec<f32>>,
        loop_ctx: Option<(&[Vec<f32>], &LoopLayerWeights)>,
        state: &mut SlotKvConvState,
    ) -> CoreResult<Vec<f32>> {
        let (out, _, _) =
            self.run_layer_traced(slot, ip, pos, tau, cur, blocks_norm, loop_ctx, state)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_layer_traced(
        &self,
        _slot: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        cur: Vec<f32>,
        blocks_norm: &mut Vec<Vec<f32>>,
        loop_ctx: Option<(&[Vec<f32>], &LoopLayerWeights)>,
        state: &mut SlotKvConvState,
    ) -> CoreResult<(Vec<f32>, Vec<usize>, Vec<f32>)> {
        let layer = &self.layers[ip];
        let n_embd = self.meta.embedding_length;
        let eps = self.meta.rms_norm_eps;
        let n_conv = self.meta.shortconv_l_cache;
        let inp_sa = cur;

        // 1. Attention residual depth mixing.
        let mut inputs: [Vec<f32>; 3] = if let Some(ref rq) = layer.attn_res_query {
            if layer.is_swa {
                let m = mix_depth(blocks_norm, &inp_sa, rq, 1, n_embd);
                [m[0].clone(), m[0].clone(), m[0].clone()]
            } else {
                let m = mix_depth(blocks_norm, &inp_sa, rq, 3, n_embd);
                let mut it = m.into_iter();
                let i0 = it.next().unwrap_or_default();
                let i1 = it.next().unwrap_or_default();
                let i2 = it.next().unwrap_or_default();
                [i0, i1, i2]
            }
        } else {
            [inp_sa.clone(), inp_sa.clone(), inp_sa.clone()]
        };

        // 2. Cross-pass loop controller gating on Q, K, V inputs (pass > 0).
        if let Some((msgs, loop_w)) = loop_ctx {
            for j in 0..3 {
                inputs[j] = apply_loop_control(&inputs[j], &msgs[j], &loop_w.ctrls[j]);
            }
        }

        // 3. Attention input RMSNorm.
        match &layer.attn_inp_norm {
            AttnInputNorm::SharedSwa(w) => {
                if loop_ctx.is_some() {
                    for inp in &mut inputs {
                        *inp = rms_norm_with_weight(inp, w, eps);
                    }
                } else {
                    let n0 = rms_norm_with_weight(&inputs[0], w, eps);
                    inputs[1] = n0.clone();
                    inputs[2] = n0.clone();
                    inputs[0] = n0;
                }
            }
            AttnInputNorm::SeparateFull { q, k, v, .. } => {
                inputs[0] = rms_norm_with_weight(&inputs[0], q, eps);
                inputs[1] = rms_norm_with_weight(&inputs[1], k, eps);
                inputs[2] = rms_norm_with_weight(&inputs[2], v, eps);
            }
        }

        // 4. Q, K, V, R, Gate, and sink projections + causal short convolutions.
        let (mut q_vec, k_raw, v_raw, mut r_vec, gate_logits) =
            self.project_attn_inputs(ip, layer, &inputs)?;
        let (k_dyn, v_dyn) = match &layer.attn_inp_norm {
            AttnInputNorm::SharedSwa(_) => (None, None),
            AttnInputNorm::SeparateFull {
                k_conv_proj,
                v_conv_proj,
                ..
            } => (
                Some(k_conv_proj.matvec(&inputs[1])),
                Some(v_conv_proj.matvec(&inputs[2])),
            ),
        };
        let mut k_vec = state
            .k_conv
            .step(&k_raw, &layer.attn_k_conv, k_dyn.as_deref(), n_conv);
        let mut v_vec = state
            .v_conv
            .step(&v_raw, &layer.attn_v_conv, v_dyn.as_deref(), n_conv);
        let sinks = layer.attn_sink_proj.matvec(&inputs[0]);

        // 5. Q/K/R L2 clipping, no-gamma RMS value norm, and global tau scaling.
        let hd = layer.head_dim;
        let d_rel = self.meta.relative_length;
        for h in 0..layer.n_head {
            let qs = &mut q_vec[h * hd..(h + 1) * hd];
            let qscale = &layer.attn_q_clip[h * hd..(h + 1) * hd];
            l2_clip_scaled_in_place(qs, Some(qscale), self.meta.qk_clip);

            let rs = &mut r_vec[h * d_rel..(h + 1) * d_rel];
            let rscale = &layer.attn_rel_clip[h * d_rel..(h + 1) * d_rel];
            l2_clip_scaled_in_place(rs, Some(rscale), self.meta.relative_clip);

            if !layer.is_swa {
                for x in qs.iter_mut() {
                    *x *= tau;
                }
                for x in rs.iter_mut() {
                    *x *= tau;
                }
            }
        }
        for kh in 0..layer.n_head_kv {
            let ks = &mut k_vec[kh * hd..(kh + 1) * hd];
            l2_clip_scaled_in_place(ks, None, self.meta.qk_clip);
            let vs = &mut v_vec[kh * hd..(kh + 1) * hd];
            rms_norm_no_gamma_in_place(vs, eps);
        }

        // 6. Update KV cache and compute GQA with relative-position bias and per-query zero sink.
        state.append_kv(pos, k_vec, v_vec);
        let mut attn_out = vec![0.0_f32; layer.n_head * hd];
        let qk_scale = 1.0_f32 / (hd as f32).sqrt();
        let group_size = layer.n_head / layer.n_head_kv;
        let cache_len = state.k_cache.len();
        let mut scores = vec![0.0_f32; cache_len];

        for h in 0..layer.n_head {
            let kh = h / group_size;
            let qh = &q_vec[h * hd..(h + 1) * hd];
            let rh = &r_vec[h * d_rel..(h + 1) * d_rel];
            let sink_h = sinks[h];

            let mut max_score = 0.0_f32; // Virtual zero-logit attention sink.
            for (idx, score_slot) in scores.iter_mut().enumerate().take(cache_len) {
                let k_pos = state.pos_cache[idx];
                let dist = pos.saturating_sub(k_pos);
                let kh_vec = &state.k_cache[idx][kh * hd..(kh + 1) * hd];
                let mut dot = 0.0_f32;
                for (&a, &b) in qh.iter().zip(kh_vec.iter()) {
                    dot += a * b;
                }
                let rel_b = if dist < layer.rel_extent {
                    let rb = &layer.attn_rel_bias[dist * d_rel..(dist + 1) * d_rel];
                    let mut rdot = 0.0_f32;
                    for (&a, &b) in rh.iter().zip(rb.iter()) {
                        rdot += a * b;
                    }
                    rdot
                } else {
                    0.0_f32
                };
                let s = dot * qk_scale + rel_b - sink_h;
                *score_slot = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut denom = (-max_score).exp(); // Virtual zero-logit attention sink contribution.
            for s in &mut scores {
                *s = (*s - max_score).exp();
                denom += *s;
            }
            let inv_denom = 1.0_f32 / denom;
            let out_h = &mut attn_out[h * hd..(h + 1) * hd];
            for (idx, &w_raw) in scores.iter().enumerate() {
                let w = w_raw * inv_denom;
                let vh_vec = &state.v_cache[idx][kh * hd..(kh + 1) * hd];
                for (dst, &vv) in out_h.iter_mut().zip(vh_vec.iter()) {
                    *dst += w * vv;
                }
            }
        }

        // 7. Sigmoid output gate, W_o, and post-attention short convolution.
        for (o, &g) in attn_out.iter_mut().zip(gate_logits.iter()) {
            *o *= sigmoid_f32(g);
        }
        let wo_out = matvec_quantized(&layer.wo, &attn_out)?;
        let mut cur_after_attn =
            state
                .attn_post_conv
                .step(&wo_out, &layer.attn_post_conv, None, n_conv);

        // 8. Block attention residual boundary.
        if ip % self.meta.attn_res_block_size == 0 {
            blocks_norm.push(rms_norm_no_gamma(&inp_sa, 1e-6_f32));
        } else {
            for (d, &s) in cur_after_attn.iter_mut().zip(inp_sa.iter()) {
                *d += s;
            }
        }
        let ffn_inp = cur_after_attn;

        // 9. MoE FFN with depth mix, optional loop control, sigmoid+bias Top-8 router, and SITU.
        let mut ffn_in = mix_depth(blocks_norm, &ffn_inp, &layer.ffn_res_query, 1, n_embd)
            .into_iter()
            .next()
            .unwrap_or_default();
        if let Some((msgs, loop_w)) = loop_ctx {
            ffn_in = apply_loop_control(&ffn_in, &msgs[3], &loop_w.ctrls[3]);
        }
        let ffn_normed = rms_norm_with_weight(&ffn_in, &layer.ffn_norm, eps);
        let router_logits = layer.ffn_gate_inp.matvec(&ffn_normed);
        let (exp_ids, exp_weights) = select_top_k_sigmoid(
            &router_logits,
            layer.exp_probs_b.as_deref(),
            self.meta.expert_used_count,
            self.meta.expert_weights_scale,
        );

        let moe_out = self.run_moe_experts(ip, layer, &ffn_normed, &exp_ids, &exp_weights)?;
        let mut ffn_out = state
            .ffn_post_conv
            .step(&moe_out, &layer.ffn_post_conv, None, n_conv);
        for (d, &s) in ffn_out.iter_mut().zip(ffn_inp.iter()) {
            *d += s;
        }
        Ok((ffn_out, exp_ids, exp_weights))
    }

    fn run_moe_experts(
        &self,
        ip: usize,
        layer: &Inkling2LayerWeights,
        x: &[f32],
        exp_ids: &[usize],
        exp_weights: &[f32],
    ) -> CoreResult<Vec<f32>> {
        let top_k = exp_ids.len();
        let n_ff = self.meta.expert_feed_forward_length;
        let n_embd = self.meta.embedding_length;

        // Gate + Up projection for selected Top-K experts.
        let gate_up_flat = self.dispatch_moe_slab(
            ip,
            0,
            &layer.ffn_gate_up_exps,
            &layer.ffn_gate_up_scales,
            exp_ids,
            x,
            true,
        )?;

        // SITU activation: beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb).
        let beta = self.meta.situ_beta;
        let inv_beta = 1.0_f32 / beta;
        let lb = self.meta.situ_linear_beta;
        let inv_lb = 1.0_f32 / lb;
        let mut hidden_slots = vec![0.0_f32; top_k * n_ff];
        for slot in 0..top_k {
            let gu = &gate_up_flat[slot * (2 * n_ff)..(slot + 1) * (2 * n_ff)];
            let gate = &gu[..n_ff];
            let up = &gu[n_ff..];
            let dst = &mut hidden_slots[slot * n_ff..(slot + 1) * n_ff];
            for j in 0..n_ff {
                let g = gate[j];
                let u = up[j];
                let g_act = beta * (g * inv_beta).tanh() * sigmoid_f32(g);
                let u_act = if lb > 0.0_f32 {
                    lb * (u * inv_lb).tanh()
                } else {
                    u
                };
                dst[j] = g_act * u_act;
            }
        }

        // Down projection per selected expert and weighted accumulation.
        let down_flat = self.dispatch_moe_slab(
            ip,
            1,
            &layer.ffn_down_exps,
            &layer.ffn_down_scales,
            exp_ids,
            &hidden_slots,
            false,
        )?;
        let mut acc = vec![0.0_f32; n_embd];
        for (slot, &w) in exp_weights.iter().enumerate() {
            let d_slot = &down_flat[slot * n_embd..(slot + 1) * n_embd];
            for (dst, &v) in acc.iter_mut().zip(d_slot.iter()) {
                *dst += w * v;
            }
        }
        Ok(acc)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_moe_slab(
        &self,
        ip: usize,
        kind_tag: u64,
        slab: &QuantizedGgmlMoeSlab,
        scales: &[f32],
        exp_ids: &[usize],
        x: &[f32],
        single_x: bool,
    ) -> CoreResult<Vec<f32>> {
        let top_k = exp_ids.len();

        #[cfg(feature = "cuda")]
        {
            if tensvode_cuda_core::ggml_cuda_block_layout(slab.ggml_type).is_some() {
                if let Ok(exec) = tensvode_cuda_core::CudaGgufSlabExecutor::global() {
                    let cache_key = (self.engine_id << 24) | ((ip as u64) << 4) | kind_tag;
                    let ids_u32: Vec<u32> = exp_ids.iter().map(|&id| id as u32).collect();
                    let exp_scales: Vec<f32> = exp_ids
                        .iter()
                        .map(|&id| scales.get(id).copied().unwrap_or(1.0_f32))
                        .collect();
                    if let Ok(res) = exec.moe_topk_slots(
                        cache_key,
                        slab.ggml_type,
                        &slab.raw_bytes,
                        slab.num_experts,
                        slab.out_dim,
                        slab.in_dim,
                        &ids_u32,
                        &exp_scales,
                        x,
                        single_x,
                    ) {
                        return Ok(res);
                    }
                }
            }
        }

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            if slab.ggml_type == GGML_TYPE_NVFP4 {
                if let Ok(exec) = tensvode_metal_core::MetalGpuNvfp4Executor::global() {
                    let cache_key = (self.engine_id << 24) | ((ip as u64) << 4) | kind_tag;
                    let ids_u32: Vec<u32> = exp_ids.iter().map(|&id| id as u32).collect();
                    let exp_scales: Vec<f32> = exp_ids
                        .iter()
                        .map(|&id| scales.get(id).copied().unwrap_or(1.0_f32))
                        .collect();
                    if let Ok(res) = exec.moe_topk_nvfp4_cached(
                        cache_key,
                        &slab.raw_bytes,
                        slab.num_experts,
                        slab.out_dim,
                        slab.in_dim,
                        &ids_u32,
                        &exp_scales,
                        x,
                        single_x,
                    ) {
                        return Ok(res);
                    }
                }
            } else if slab.ggml_type == GGML_TYPE_Q5_K {
                let row_bytes = ggml_tensor_byte_len(slab.ggml_type, slab.in_dim)?;
                let exp_bytes = row_bytes * slab.out_dim;
                let mut flat = Vec::with_capacity(top_k * slab.out_dim);
                let mut ok = true;
                for (slot, &eid) in exp_ids.iter().enumerate() {
                    let x_slot = if single_x {
                        x
                    } else {
                        &x[slot * slab.in_dim..(slot + 1) * slab.in_dim]
                    };
                    let off = eid * exp_bytes;
                    let slice = &slab.raw_bytes[off..off + exp_bytes];
                    if let Ok(mut y) =
                        tensvode_metal_core::gpu_gemv_q5_k(x_slot, slice, slab.in_dim, slab.out_dim)
                    {
                        let sc = scales.get(eid).copied().unwrap_or(1.0_f32);
                        if (sc - 1.0_f32).abs() > f32::EPSILON {
                            for v in &mut y {
                                *v *= sc;
                            }
                        }
                        flat.extend_from_slice(&y);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Ok(flat);
                }
            } else if slab.ggml_type == GGML_TYPE_Q8_0 {
                if let Ok(exec) = tensvode_metal_core::MetalGpuNvfp4Executor::global() {
                    let cache_key = (self.engine_id << 24) | ((ip as u64) << 4) | kind_tag;
                    let ids_u32: Vec<u32> = exp_ids.iter().map(|&id| id as u32).collect();
                    let exp_scales: Vec<f32> = exp_ids
                        .iter()
                        .map(|&id| scales.get(id).copied().unwrap_or(1.0_f32))
                        .collect();
                    if let Ok(res) = exec.moe_topk_q8_0_cached(
                        cache_key,
                        &slab.raw_bytes,
                        slab.num_experts,
                        slab.out_dim,
                        slab.in_dim,
                        &ids_u32,
                        &exp_scales,
                        x,
                        single_x,
                    ) {
                        return Ok(res);
                    }
                }
            }
        }

        let _ = (ip, kind_tag);
        let row_bytes = ggml_tensor_byte_len(slab.ggml_type, slab.in_dim)?;
        let exp_bytes = row_bytes * slab.out_dim;
        let mut flat = vec![0.0_f32; top_k * slab.out_dim];
        for (slot, &eid) in exp_ids.iter().enumerate() {
            let x_slot = if single_x {
                x
            } else {
                &x[slot * slab.in_dim..(slot + 1) * slab.in_dim]
            };
            let sc = scales.get(eid).copied().unwrap_or(1.0_f32);
            let exp_off = eid * exp_bytes;
            let dst = &mut flat[slot * slab.out_dim..(slot + 1) * slab.out_dim];
            for (r, out_v) in dst.iter_mut().enumerate() {
                let off = exp_off + r * row_bytes;
                let row_raw = &slab.raw_bytes[off..off + row_bytes];
                let dot = if slab.ggml_type == GGML_TYPE_NVFP4 {
                    dot_nvfp4_f32(row_raw, x_slot)?
                } else {
                    let dec = decode_ggml_bytes_to_f32(slab.ggml_type, row_raw, slab.in_dim)?;
                    let mut sum = 0.0_f32;
                    for (&w, &xv) in dec.iter().zip(x_slot.iter()) {
                        sum += w * xv;
                    }
                    sum
                };
                *out_v = dot * sc;
            }
        }
        Ok(flat)
    }

    #[allow(clippy::type_complexity)]
    fn project_attn_inputs(
        &self,
        ip: usize,
        layer: &Inkling2LayerWeights,
        inputs: &[Vec<f32>; 3],
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            if layer.wq.ggml_type == GGML_TYPE_Q8_0
                && layer.wk.ggml_type == GGML_TYPE_Q8_0
                && layer.wv.ggml_type == GGML_TYPE_Q8_0
                && layer.attn_rel.ggml_type == GGML_TYPE_Q8_0
                && layer.wqkv_gate.ggml_type == GGML_TYPE_Q8_0
            {
                if let Ok(exec) = tensvode_metal_core::MetalGpuNvfp4Executor::global() {
                    let base = (self.engine_id << 24) | (1_u64 << 20) | ((ip as u64) << 4);
                    let jobs = [
                        (
                            base | 1,
                            layer.wq.raw_bytes.as_slice(),
                            layer.wq.out_dim,
                            layer.wq.in_dim,
                            inputs[0].as_slice(),
                        ),
                        (
                            base | 2,
                            layer.wk.raw_bytes.as_slice(),
                            layer.wk.out_dim,
                            layer.wk.in_dim,
                            inputs[1].as_slice(),
                        ),
                        (
                            base | 3,
                            layer.wv.raw_bytes.as_slice(),
                            layer.wv.out_dim,
                            layer.wv.in_dim,
                            inputs[2].as_slice(),
                        ),
                        (
                            base | 4,
                            layer.attn_rel.raw_bytes.as_slice(),
                            layer.attn_rel.out_dim,
                            layer.attn_rel.in_dim,
                            inputs[0].as_slice(),
                        ),
                        (
                            base | 5,
                            layer.wqkv_gate.raw_bytes.as_slice(),
                            layer.wqkv_gate.out_dim,
                            layer.wqkv_gate.in_dim,
                            inputs[0].as_slice(),
                        ),
                    ];
                    if let Ok(mut outs) = exec.batch_gemv_q8_0_cached(&jobs) {
                        if outs.len() == 5 {
                            let gate = outs.pop().unwrap_or_default();
                            let r = outs.pop().unwrap_or_default();
                            let v = outs.pop().unwrap_or_default();
                            let k = outs.pop().unwrap_or_default();
                            let q = outs.pop().unwrap_or_default();
                            return Ok((q, k, v, r, gate));
                        }
                    }
                }
            }
        }
        let _ = ip;
        let q = matvec_quantized(&layer.wq, &inputs[0])?;
        let k = matvec_quantized(&layer.wk, &inputs[1])?;
        let v = matvec_quantized(&layer.wv, &inputs[2])?;
        let r = matvec_quantized(&layer.attn_rel, &inputs[0])?;
        let gate = matvec_quantized(&layer.wqkv_gate, &inputs[0])?;
        Ok((q, k, v, r, gate))
    }

    /// Extracts a single-pass Loop-1 (`pass == 0`) normalized hidden vector for sub-8 ms
    /// `/v1/decisions` and in-loop `JevMoRDecisionHead` evaluation with ZERO 200K LM-head GEMV
    /// calls (`lm_head_gemv_calls == 0`).
    ///
    /// Returns `(hidden_f32[embedding_length], used_resident_gpu)`.
    pub fn extract_loop1_decision_hidden(&self, prompt: &str) -> CoreResult<(Vec<f32>, bool)> {
        let out = self.extract_loop1_decision_hidden_with_zone_a(&[], prompt)?;
        Ok((out.hidden, out.used_resident_gpu))
    }

    /// Pins a Zone-A prefix string in the resident GPU's L1 prefix checkpoint slot so subsequent
    /// `StateTick` frames can roll back in O(1) and incrementally prefill only the Zone-C delta.
    /// Returns `(zone_a_tokens, pinned_on_gpu_tokens)`.
    pub fn pin_zone_a_prefix_text(&self, zone_a_text: &str) -> CoreResult<(Vec<u32>, usize)> {
        if zone_a_text.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let tokens: Vec<u32> = self
            .encode_text(zone_a_text)?
            .into_iter()
            .map(|t| t.0)
            .collect();
        if tokens.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if let Some(gpu) = self.resident_gpu.as_ref() {
            let _lease = gpu.acquire_session_lease()?;
            let pinned = gpu.pin_zone_a_prefix_tokens(&tokens)?;
            return Ok((tokens, pinned));
        }
        Ok((tokens, 0))
    }

    /// Extracts a single-pass Loop-1 (`pass == 0`, 18 layers, zero LM-head) hidden state with
    /// optional O(1) Zone-A L1 prefix cache reuse and batched Metal Loop-1 prefill over Zone-C.
    pub fn extract_loop1_decision_hidden_with_zone_a(
        &self,
        zone_a_tokens: &[u32],
        zone_c_prompt: &str,
    ) -> CoreResult<Inkling2Loop1HiddenOutcome> {
        let mut zone_c_tokens: Vec<u32> = self
            .encode_text(zone_c_prompt)?
            .into_iter()
            .map(|t| t.0)
            .collect();
        if zone_c_tokens.is_empty() {
            zone_c_tokens.push(1);
        }
        let max_ctx = self.meta.context_length.max(64);
        let available_for_c = max_ctx.saturating_sub(zone_a_tokens.len()).max(1);
        let truncated_tokens = if zone_c_tokens.len() > available_for_c {
            let drain = zone_c_tokens.len() - available_for_c;
            zone_c_tokens.drain(..drain);
            drain
        } else {
            0
        };
        let total_tokens = zone_a_tokens.len() + zone_c_tokens.len();

        if let Some(gpu) = self.resident_gpu.as_ref() {
            let _lease = gpu.acquire_session_lease()?;
            let (hidden, cached_prefix_tokens) = if zone_a_tokens.is_empty() {
                gpu.reset_state()?;
                let h = gpu.step_loop1_hidden_for_prompt(&zone_c_tokens)?;
                let _ = gpu.reset_state();
                (h, 0)
            } else {
                gpu.eval_loop1_hidden_with_zone_a(zone_a_tokens, &zone_c_tokens)?
            };
            return Ok(Inkling2Loop1HiddenOutcome {
                hidden,
                used_resident_gpu: true,
                prompt_tokens: total_tokens,
                cached_prefix_tokens,
                loop_passes_executed: 1,
                layers_executed: self.meta.loop_end,
                truncated_tokens,
                feature_mode: "causal_loop1_gpu",
            });
        }

        if self.layers.len() < self.meta.block_count {
            return Err(CoreError::Unsupported(
                "Inkling2 Loop-1 hidden extraction requires resident GPU or host CPU layers",
            ));
        }

        let mut token_ids = Vec::with_capacity(total_tokens);
        token_ids.extend_from_slice(zone_a_tokens);
        token_ids.extend_from_slice(&zone_c_tokens);
        let mut sess = self.start_chat_session();
        let last_idx = token_ids.len() - 1;
        let mut final_hidden = Vec::new();
        for (idx, &tok) in token_ids.iter().enumerate() {
            let out = self.compose_step_token(&mut sess, tok, idx == last_idx, false, None)?;
            if idx == last_idx
                && let Some(h) = out.post_mix_norm
            {
                final_hidden = h;
            }
        }
        if final_hidden.is_empty() {
            return Err(CoreError::InvalidLayout(
                "Inkling2 host compose_step_token produced empty hidden state",
            ));
        }
        let passes_run = self.meta.loop_count.max(1);
        let core_len = self.meta.loop_end.saturating_sub(self.meta.loop_start);
        let eff_layers =
            self.meta.block_count + core_len.saturating_mul(passes_run.saturating_sub(1));
        Ok(Inkling2Loop1HiddenOutcome {
            hidden: final_hidden,
            used_resident_gpu: false,
            prompt_tokens: total_tokens,
            cached_prefix_tokens: 0,
            loop_passes_executed: passes_run as u8,
            layers_executed: eff_layers,
            truncated_tokens,
            feature_mode: "causal_full_depth_cpu_post_mix_norm",
        })
    }

    /// Configures Stage 2b in-loop gated residual writeback (`pass=1 -> pass=2`) on the active
    /// resident GPU backend (CUDA or Metal). `gate_scalar == 0.0` is a bit-exact no-op.
    pub fn set_pass1_to_pass2_writeback(&self, gate_scalar: f32, delta: &[f32]) -> CoreResult<()> {
        if let Some(gpu) = self.resident_gpu.as_ref() {
            let _lease = gpu.acquire_session_lease()?;
            return gpu.set_pass1_to_pass2_writeback(gate_scalar, delta);
        }
        Err(CoreError::Unsupported(
            "set_pass1_to_pass2_writeback on Inkling2GgufEngine requires resident CUDA or Metal GPU",
        ))
    }

    /// Computes exact next-token vocabulary logits for `prompt` (on-device GPU or host CPU).
    pub fn first_token_logits_exact(&self, prompt: &str) -> CoreResult<Vec<f32>> {
        let mut token_ids: Vec<u32> = self.encode_text(prompt)?.into_iter().map(|t| t.0).collect();
        if token_ids.is_empty() {
            token_ids.push(1);
        }
        if let Some(gpu) = self.resident_gpu.as_ref() {
            let _lease = gpu.acquire_session_lease()?;
            gpu.reset_state()?;
            if token_ids.len() > 1 {
                gpu.prefill_tokens(&token_ids[..token_ids.len() - 1])?;
            }
            let last_tok = *token_ids.last().unwrap_or(&1);
            let logits = gpu.step_logits(last_tok)?;
            let _ = gpu.reset_state();
            return Ok(logits);
        }
        if self.layers.len() < self.meta.block_count {
            return Err(CoreError::Unsupported(
                "Inkling2 first-token logits require resident GPU or host CPU layers",
            ));
        }
        let mut sess = self.start_chat_session();
        let last_idx = token_ids.len() - 1;
        for (idx, &tok) in token_ids.iter().enumerate() {
            let out = self.compose_step_token(&mut sess, tok, false, idx == last_idx, None)?;
            if idx == last_idx
                && let Some(lg) = out.logits
            {
                return Ok(lg);
            }
        }
        Err(CoreError::InvalidLayout(
            "Inkling2 host compose_step_token produced empty logits",
        ))
    }

    /// Creates a persistent stateful chat session that retains KV and short-convolution state
    /// across conversation turns so subsequent turns only prefill newly appended tokens.
    #[must_use]
    pub fn start_chat_session(&self) -> Inkling2ChatSession {
        Inkling2ChatSession {
            slots: self.alloc_slot_states(),
            emb_scratch: Vec::with_capacity(self.token_embd_row_bytes),
            pos: 0,
            system_initialized: false,
            pending_token: None,
        }
    }

    /// Runs greedy autoregressive generation and returns timing and output telemetry.
    pub fn generate_greedy(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut noop = |_delta: &str| {};
        self.generate_with_callback(prompt, max_new_tokens, &[], &mut noop)
    }

    /// Runs multimodal greedy generation with one or more image paths or OpenAI `image_url`
    /// data URIs using the sibling (or explicitly supplied) `mmproj-*.gguf` vision encoder.
    pub fn generate_greedy_with_images(
        &self,
        prompt: &str,
        image_urls_or_paths: &[String],
        mmproj_override: Option<&Path>,
        max_new_tokens: usize,
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut noop = |_delta: &str| {};
        self.generate_with_images_and_callback(
            prompt,
            image_urls_or_paths,
            mmproj_override,
            max_new_tokens,
            &[],
            &mut noop,
        )
    }

    fn get_or_load_vision_encoder(
        &self,
        mmproj_override: Option<&Path>,
    ) -> CoreResult<Arc<MmprojGgufVisionEncoder>> {
        let mmproj_path = mmproj_override
            .map(Path::to_path_buf)
            .or_else(|| discover_sibling_mmproj(&self.model_path))
            .ok_or(CoreError::Config(
                "no sibling mmproj-*.gguf found; pass --mmproj <path> or set TV_MMPROJ_PATH",
            ))?;
        let mut guard = self
            .vision_encoder
            .lock()
            .map_err(|_| CoreError::Config("vision encoder cache lock poisoned"))?;
        if let Some((ref cached_path, ref enc)) = *guard {
            if cached_path == &mmproj_path {
                return Ok(Arc::clone(enc));
            }
        }
        let enc = Arc::new(MmprojGgufVisionEncoder::open(&mmproj_path)?);
        *guard = Some((mmproj_path, Arc::clone(&enc)));
        Ok(enc)
    }
}

#[path = "inkling2_diy_ops.rs"]
mod inkling2_diy_ops;
pub use inkling2_diy_ops::{
    Inkling2DiyCheckpoint, Inkling2LmHeadLora, Inkling2SlotRouterTrace,
    parse_expert_mask_selection_file,
};

#[path = "inkling2_gguf_generate.rs"]
mod inkling2_gguf_generate;
pub use inkling2_gguf_generate::{Inkling2ChatSession, format_inkling2_turn_prompt};

include!("inkling2_gguf_math.rs");
