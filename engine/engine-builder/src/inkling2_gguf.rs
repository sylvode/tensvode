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
struct SlotKvConvState {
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
    vision_encoder: Mutex<Option<(PathBuf, Arc<MmprojGgufVisionEncoder>)>>,
}

impl Inkling2GgufEngine {
    /// Opens an `inkling2_loop` GGUF file (or directory containing it) and loads all
    /// compact quantized weights without FP32 expansion.
    pub fn open(path: &Path) -> CoreResult<Self> {
        let reader = ShardedGgufReader::open(path)?;
        let meta = reader.inkling2_loop_metadata()?;
        if meta.loop_start >= meta.loop_end
            || meta.loop_end > meta.block_count
            || meta.loop_count == 0
        {
            return Err(CoreError::Config(
                "invalid inkling2_loop core bounds or loop_count",
            ));
        }

        let tokenizer: Arc<dyn Tokenizer> = Arc::new(reader.extract_embedded_tokenizer()?);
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
                vision_encoder: Mutex::new(None),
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
            vision_encoder: Mutex::new(None),
        })
    }

    #[must_use]
    pub fn metadata(&self) -> &Inkling2LoopMetadata {
        &self.meta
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

    /// Returns the active execution backend for this Inkling2 session.
    #[must_use]
    pub fn effective_backend(&self) -> crate::qwen4_expert_pool::ExecutionBackendKind {
        if self.resident_gpu.is_some() {
            crate::qwen4_expert_pool::ExecutionBackendKind::FullResidentMetal
        } else {
            crate::qwen4_expert_pool::ExecutionBackendKind::CpuFullResident
        }
    }

    #[must_use]
    pub fn effective_layer_count(&self) -> usize {
        self.meta.block_count
            + (self.meta.loop_count.saturating_sub(1)) * (self.meta.loop_end - self.meta.loop_start)
    }

    fn alloc_slot_states(&self) -> Vec<SlotKvConvState> {
        if self.resident_gpu.is_some() {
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

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        _slot: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        cur: Vec<f32>,
        blocks_norm: &mut Vec<Vec<f32>>,
        loop_ctx: Option<(&[Vec<f32>], &LoopLayerWeights)>,
        state: &mut SlotKvConvState,
    ) -> CoreResult<Vec<f32>> {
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
        Ok(ffn_out)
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

    /// Creates a persistent stateful chat session that retains KV and short-convolution state
    /// across conversation turns so subsequent turns only prefill newly appended tokens.
    #[must_use]
    pub fn start_chat_session(&self) -> Inkling2ChatSession {
        Inkling2ChatSession {
            slots: self.alloc_slot_states(),
            emb_scratch: Vec::with_capacity(self.token_embd_row_bytes),
            pos: 0,
            system_initialized: false,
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

    /// Runs multimodal generation with progressive UTF-8 text streaming callback.
    pub fn generate_with_images_and_callback(
        &self,
        prompt: &str,
        image_urls_or_paths: &[String],
        mmproj_override: Option<&Path>,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str),
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut ok_cb = |d: &str| {
            on_delta(d);
            Ok(())
        };
        self.generate_with_images_fallible(
            prompt,
            image_urls_or_paths,
            mmproj_override,
            max_new_tokens,
            stop_sequences,
            &mut ok_cb,
        )
    }

    /// Runs multimodal generation with a fallible streaming callback and exclusive GPU session lease (`TV-01` / `TV-06`).
    pub fn generate_with_images_fallible(
        &self,
        prompt: &str,
        image_urls_or_paths: &[String],
        mmproj_override: Option<&Path>,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        if image_urls_or_paths.is_empty() {
            return self.generate_with_fallible_callback(
                prompt,
                max_new_tokens,
                stop_sequences,
                on_delta,
            );
        }
        let t_total = Instant::now();
        let encoder = self.get_or_load_vision_encoder(mmproj_override)?;
        let mut encoded_images = Vec::with_capacity(image_urls_or_paths.len());
        for src in image_urls_or_paths {
            let vis = encoder.encode_image_url_or_path(src)?;
            if vis.hidden_dim != self.meta.embedding_length {
                return Err(CoreError::InvalidLayout(
                    "mmproj vision projection_dim does not match text embedding_length",
                ));
            }
            encoded_images.push(vis);
        }

        let apply_embd_norm = std::env::var("TV_INKLING2_VISION_NORM").ok().as_deref() == Some("1");
        let effort = std::env::var("TV_INKLING2_EFFORT")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "0".to_string());
        let header = format!(
            "<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        );
        let img_open = "<|message_user|><|content_image|>";
        let img_close = "<|end_message|>";

        let mut session = self.start_chat_session();
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(|g| g.acquire_session_lease())
            .transpose()?;
        if let Some(gpu) = &self.resident_gpu {
            gpu.reset_state()?;
        }

        let prefill_text_chunk =
            |session: &mut Inkling2ChatSession, text: &str| -> CoreResult<()> {
                let enc = self.tokenizer.encode_bytes(text.as_bytes(), Some(text))?;
                if let Some(gpu) = &self.resident_gpu {
                    let ids: Vec<u32> = enc.tokens.iter().map(|t| t.0).collect();
                    gpu.prefill_tokens(&ids)?;
                    session.pos = gpu.seq_pos()?;
                } else {
                    for &tok in &enc.tokens {
                        let _ = self.forward_token(
                            tok.0,
                            session.pos,
                            &mut session.slots,
                            &mut session.emb_scratch,
                            false,
                        )?;
                        session.pos += 1;
                    }
                }
                Ok(())
            };

        prefill_text_chunk(&mut session, &header)?;
        let n_embd = self.meta.embedding_length;
        for vis in &encoded_images {
            prefill_text_chunk(&mut session, img_open)?;
            if let Some(gpu) = &self.resident_gpu {
                gpu.prefill_embeddings(&vis.embeddings, n_embd, apply_embd_norm)?;
                session.pos = gpu.seq_pos()?;
            } else {
                for t in 0..vis.num_tokens {
                    let raw_emb = &vis.embeddings[t * n_embd..(t + 1) * n_embd];
                    let cur = if apply_embd_norm {
                        rms_norm_with_weight(raw_emb, &self.token_embd_norm, self.meta.rms_norm_eps)
                    } else {
                        raw_emb.to_vec()
                    };
                    let _ = self.forward_embedding(cur, session.pos, &mut session.slots, false)?;
                    session.pos += 1;
                }
            }
            prefill_text_chunk(&mut session, img_close)?;
        }

        let user_suffix = if prompt.contains("<|message_") {
            prompt.to_string()
        } else {
            format_inkling2_turn_prompt(prompt, &effort, false)
        };
        let mut mm_opts = Qwen4GenerateOptions::new(max_new_tokens, 0.0);
        mm_opts.stop_sequences = stop_sequences.to_vec();
        let mut report = self.generate_in_session_locked(
            &mut session,
            &user_suffix,
            &mm_opts,
            t_total,
            on_delta,
        )?;
        report.restored_prefix = 0;
        Ok(report)
    }

    /// Runs greedy autoregressive generation with progressive UTF-8 text streaming callback.
    pub fn generate_with_callback(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str),
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut ok_cb = |d: &str| {
            on_delta(d);
            Ok(())
        };
        self.generate_with_fallible_callback(prompt, max_new_tokens, stop_sequences, &mut ok_cb)
    }

    /// Runs generation with full sampling/penalty options and a fallible streaming callback.
    pub fn generate_with_options_fallible(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let t_total = Instant::now();
        let mut session = self.start_chat_session();
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(|g| g.acquire_session_lease())
            .transpose()?;
        self.generate_in_session_locked(&mut session, prompt, opts, t_total, on_delta)
    }

    /// Runs greedy generation with a fallible streaming callback and exclusive GPU session lease (`TV-01` / `TV-06`).
    pub fn generate_with_fallible_callback(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut opts = Qwen4GenerateOptions::new(max_new_tokens, 0.0);
        opts.stop_sequences = stop_sequences.to_vec();
        self.generate_with_options_fallible(prompt, &opts, on_delta)
    }

    /// Appends `chunk_prompt` to an existing stateful `Inkling2ChatSession`, advancing only the
    /// newly appended tokens and streaming generated output tokens via `on_delta`.
    pub fn generate_in_session(
        &self,
        session: &mut Inkling2ChatSession,
        chunk_prompt: &str,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str),
    ) -> CoreResult<Qwen4GenerateReport> {
        let t_total = Instant::now();
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(|g| g.acquire_session_lease())
            .transpose()?;
        let mut ok_cb = |d: &str| {
            on_delta(d);
            Ok(())
        };
        let mut opts = Qwen4GenerateOptions::new(max_new_tokens, 0.0);
        opts.stop_sequences = stop_sequences.to_vec();
        self.generate_in_session_locked(session, chunk_prompt, &opts, t_total, &mut ok_cb)
    }

    fn generate_in_session_locked(
        &self,
        session: &mut Inkling2ChatSession,
        chunk_prompt: &str,
        opts: &Qwen4GenerateOptions,
        t_total: Instant,
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let max_new_tokens = opts.max_tokens;
        let stop_sequences = opts.stop_sequences.as_slice();
        let use_sampling = (opts.temperature.is_finite() && opts.temperature > 0.0)
            || opts.effective_repetition_penalty() > 1.0
            || opts.presence_penalty != 0.0
            || opts.frequency_penalty != 0.0;
        let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64
            ^ (chunk_prompt.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (t_total.elapsed().as_nanos() as u64);
        let encoded = self
            .tokenizer
            .encode_bytes(chunk_prompt.as_bytes(), Some(chunk_prompt))?;
        if encoded.tokens.is_empty() {
            return Err(CoreError::Config("prompt encoded to zero tokens"));
        }

        let prompt_len = encoded.tokens.len();

        if let Some(gpu) = &self.resident_gpu {
            let prompt_u32: Vec<u32> = encoded.tokens.iter().map(|t| t.0).collect();
            let full_prompt_mode = session.pos == 0;
            let (restored_prefix, cached_first) = if full_prompt_mode {
                let mut anchors = Vec::with_capacity(2);
                let end_tag = "<|end_message|>";
                if chunk_prompt.starts_with("<|message_system|>") {
                    if let Some(end_idx) = chunk_prompt.find(end_tag) {
                        let s1 = &chunk_prompt[..end_idx + end_tag.len()];
                        if let Ok(enc1) = self.tokenizer.encode_bytes(s1.as_bytes(), Some(s1)) {
                            let n1 = enc1.tokens.len();
                            if n1 >= 64
                                && n1 < prompt_u32.len().saturating_sub(1)
                                && enc1
                                    .tokens
                                    .iter()
                                    .zip(prompt_u32.iter())
                                    .all(|(a, &b)| a.0 == b)
                            {
                                anchors.push(n1);
                            }
                        }
                    }
                }
                if let Some(user_idx) = chunk_prompt.find("<|message_user|>") {
                    if user_idx > 0 {
                        let s2 = &chunk_prompt[..user_idx];
                        if let Ok(enc2) = self.tokenizer.encode_bytes(s2.as_bytes(), Some(s2)) {
                            let n2 = enc2.tokens.len();
                            if n2 >= 64
                                && n2 < prompt_u32.len().saturating_sub(1)
                                && !anchors.contains(&n2)
                                && enc2
                                    .tokens
                                    .iter()
                                    .zip(prompt_u32.iter())
                                    .all(|(a, &b)| a.0 == b)
                            {
                                anchors.push(n2);
                            }
                        }
                    }
                }
                gpu.prepare_prefill_with_prefix_cache(&prompt_u32, &anchors)?
            } else {
                let prev = gpu.seq_pos()?;
                if prompt_u32.len() > 1 {
                    gpu.prefill_tokens(&prompt_u32[..prompt_u32.len() - 1])?;
                }
                (prev, None)
            };
            let total_prompt_tokens = if full_prompt_mode {
                prompt_len
            } else {
                restored_prefix + prompt_len
            };
            let mut generated: Vec<TokenId> = Vec::with_capacity(max_new_tokens);
            let mut next_tok = match cached_first {
                Some(tok) => tok,
                None if use_sampling => {
                    let mut logits = gpu.step_logits(prompt_u32[prompt_u32.len() - 1])?;
                    sample_inkling2_logits(&mut logits, &generated, opts, &mut rng_state)
                }
                None => gpu.step_first_token(prompt_u32[prompt_u32.len() - 1])?,
            };
            let ttft_ms = t_total.elapsed().as_secs_f64() * 1000.0;

            let mut finish_reason = "length";
            let mut emitted_text = String::new();
            let mut decoded_cursor = 0_usize;
            let mut eos_committed = false;

            let emit_delta = |generated: &[TokenId],
                              decoded_cursor: &mut usize,
                              emitted_text: &mut String,
                              on_delta: &mut dyn FnMut(&str) -> CoreResult<()>|
             -> CoreResult<()> {
                if *decoded_cursor >= generated.len() {
                    return Ok(());
                }
                let chunk = self
                    .tokenizer
                    .decode_batch_lossy(&generated[*decoded_cursor..])?;
                if !chunk.is_empty() && !chunk.ends_with('\u{FFFD}') {
                    on_delta(&chunk)?;
                    emitted_text.push_str(&chunk);
                    *decoded_cursor = generated.len();
                }
                Ok(())
            };

            if next_tok == self.eos_token_id {
                finish_reason = "eos";
            } else {
                generated.push(TokenId(next_tok));
                // Preserve resident GPU prefix cache when client disconnects before decode starts
                // so immediate client retries hit 100% cached prompt tokens with ~0 ms TTFT.
                emit_delta(&generated, &mut decoded_cursor, &mut emitted_text, on_delta)?;
            }

            let t_decode = Instant::now();
            let mut decode_steps = 0_usize;
            while finish_reason == "length" && generated.len() < max_new_tokens {
                if gpu.remaining_ctx_tokens()? <= 8 || has_exact_repeat_loop(&generated) {
                    break;
                }
                if !stop_sequences.is_empty()
                    && stop_sequences
                        .iter()
                        .any(|s| !s.is_empty() && emitted_text.contains(s.as_str()))
                {
                    finish_reason = "stop";
                    break;
                }
                if !use_sampling && gpu.has_dspark() {
                    let rem = max_new_tokens.saturating_sub(generated.len());
                    let step = gpu.speculative_step(next_tok, rem, self.eos_token_id)?;
                    if !step.emitted.is_empty() {
                        decode_steps += step.emitted.len();
                        for &t in &step.emitted {
                            generated.push(TokenId(t));
                        }
                        if let Err(e) =
                            emit_delta(&generated, &mut decoded_cursor, &mut emitted_text, on_delta)
                        {
                            let _ = gpu.reset_state();
                            return Err(e);
                        }
                    }
                    if step.hit_eos {
                        finish_reason = "eos";
                        eos_committed = true;
                        break;
                    }
                    next_tok = step.next_anchor;
                } else {
                    next_tok = if use_sampling {
                        let mut logits = gpu.step_logits(next_tok)?;
                        sample_inkling2_logits(&mut logits, &generated, opts, &mut rng_state)
                    } else {
                        gpu.step_argmax(next_tok)?
                    };
                    decode_steps += 1;
                    if next_tok == self.eos_token_id {
                        finish_reason = "eos";
                        break;
                    }
                    generated.push(TokenId(next_tok));
                    if let Err(e) =
                        emit_delta(&generated, &mut decoded_cursor, &mut emitted_text, on_delta)
                    {
                        let _ = gpu.reset_state();
                        return Err(e);
                    }
                }
            }
            if decoded_cursor < generated.len() {
                if let Ok(tail) = self
                    .tokenizer
                    .decode_batch_lossy(&generated[decoded_cursor..])
                {
                    if !tail.is_empty() {
                        let _ = on_delta(&tail);
                        emitted_text.push_str(&tail);
                    }
                }
            }

            if finish_reason == "eos" && !eos_committed {
                let _ = gpu.prefill_tokens(&[self.eos_token_id]);
            }
            session.pos = gpu.seq_pos()?;

            let decode_secs = t_decode.elapsed().as_secs_f64();
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            let decode_tok_s = if decode_steps > 0 && decode_secs > 0.0 {
                (decode_steps as f64) / decode_secs
            } else {
                0.0
            };
            let itl_ms = if decode_steps > 0 {
                (decode_secs * 1000.0) / (decode_steps as f64)
            } else {
                0.0
            };
            let mut text = if emitted_text.is_empty() && !generated.is_empty() {
                self.tokenizer.decode_batch_lossy(&generated)?
            } else {
                emitted_text
            };
            if finish_reason == "stop" {
                for s in stop_sequences {
                    if let Some(pos) = text.find(s.as_str()) {
                        text.truncate(pos);
                        break;
                    }
                }
            }
            return Ok(Qwen4GenerateReport {
                prompt_tokens: total_prompt_tokens,
                generated_token_count: generated.len(),
                generated_tokens: generated,
                text,
                finish_reason,
                restored_prefix,
                load_ms: 0.0,
                ttft_ms,
                itl_ms,
                decode_tok_s,
                total_ms,
            });
        }

        let restored_prefix = session.pos;
        let mut last_logits = Vec::new();

        for (i, &tok) in encoded.tokens.iter().enumerate() {
            let need_logits = i + 1 == prompt_len;
            last_logits = self.forward_token(
                tok.0,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
                need_logits,
            )?;
            session.pos += 1;
        }

        let mut generated: Vec<TokenId> = Vec::with_capacity(max_new_tokens);
        let mut finish_reason = "length";
        let mut next_tok = argmax_f32(&last_logits);
        let ttft_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let mut emitted_text = String::new();

        let emit_delta = |generated: &[TokenId],
                          emitted_text: &mut String,
                          on_delta: &mut dyn FnMut(&str) -> CoreResult<()>|
         -> CoreResult<()> {
            let full = self.tokenizer.decode_batch_lossy(generated)?;
            if full.len() > emitted_text.len() && full.starts_with(emitted_text.as_str()) {
                let delta = &full[emitted_text.len()..];
                if !delta.is_empty() {
                    on_delta(delta)?;
                }
                *emitted_text = full;
            }
            Ok(())
        };

        if next_tok == self.eos_token_id {
            finish_reason = "eos";
        } else {
            generated.push(TokenId(next_tok));
            emit_delta(&generated, &mut emitted_text, on_delta)?;
        }

        let t_decode = Instant::now();
        let mut decode_steps = 0_usize;
        while finish_reason == "length" && generated.len() < max_new_tokens {
            if !stop_sequences.is_empty()
                && stop_sequences
                    .iter()
                    .any(|s| !s.is_empty() && emitted_text.contains(s.as_str()))
            {
                finish_reason = "stop";
                break;
            }
            let logits = self.forward_token(
                next_tok,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
                true,
            )?;
            session.pos += 1;
            next_tok = argmax_f32(&logits);
            decode_steps += 1;
            if next_tok == self.eos_token_id {
                finish_reason = "eos";
                break;
            }
            generated.push(TokenId(next_tok));
            emit_delta(&generated, &mut emitted_text, on_delta)?;
        }

        // Advance session by EOS/end-of-turn token if needed so next turn starts cleanly.
        if finish_reason == "eos" {
            let _ = self.forward_token(
                self.eos_token_id,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
                false,
            );
            session.pos += 1;
        }

        let decode_secs = t_decode.elapsed().as_secs_f64();
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if decode_steps > 0 && decode_secs > 0.0 {
            (decode_steps as f64) / decode_secs
        } else {
            0.0
        };
        let itl_ms = if decode_steps > 0 {
            (decode_secs * 1000.0) / (decode_steps as f64)
        } else {
            0.0
        };

        let mut text = if emitted_text.is_empty() && !generated.is_empty() {
            self.tokenizer.decode_batch_lossy(&generated)?
        } else {
            emitted_text
        };
        if finish_reason == "stop" {
            for s in stop_sequences {
                if let Some(pos) = text.find(s.as_str()) {
                    text.truncate(pos);
                    break;
                }
            }
        }
        Ok(Qwen4GenerateReport {
            prompt_tokens: restored_prefix + prompt_len,
            generated_token_count: generated.len(),
            generated_tokens: generated,
            text,
            finish_reason,
            restored_prefix,
            load_ms: 0.0,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
        })
    }
}

/// Persistent multi-turn KV and short-convolution state for `Inkling2GgufEngine`.
pub struct Inkling2ChatSession {
    slots: Vec<SlotKvConvState>,
    emb_scratch: Vec<u8>,
    pos: usize,
    pub system_initialized: bool,
}

impl Inkling2ChatSession {
    /// Returns the number of tokens currently cached in the session KV/conv state.
    #[must_use]
    pub fn cached_tokens(&self) -> usize {
        self.pos
    }
}

/// Formats a single user turn in the official `Inkling 2` chat template format.
#[must_use]
pub fn format_inkling2_turn_prompt(
    user_text: &str,
    reasoning_effort: &str,
    include_header: bool,
) -> String {
    let lower = reasoning_effort.trim().to_ascii_lowercase();
    let effort_num = match lower.as_str() {
        "none" | "0" | "0.0" => "0",
        "minimal" => "0.1",
        "low" => "0.2",
        "medium" => "0.7",
        "high" => "0.9",
        "xhigh" | "max" => "0.99",
        other => other,
    };
    let mut out = String::new();
    if include_header {
        out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        out.push_str(effort_num);
        out.push_str("<|end_message|>");
    }
    out.push_str("<|message_user|><|content_text|>");
    out.push_str(user_text);
    out.push_str("<|end_message|><|message_model|>");
    if effort_num == "0" {
        out.push_str("<|content_text|>");
    }
    out
}

include!("inkling2_gguf_math.rs");
