//! Zero-FP32-expansion sharded GGUF execution engine for `general.architecture == "qwen4exp"`
//! hybrid Gated DeltaNet + Partial-RoPE GQA + Sparse MoE + 4-Stream Hyper-Connection models.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_NL, GgufModelHyperparams, GgufValue, ShardedGgufReader, decode_ggml_bytes_to_f32,
    ggml_tensor_byte_len,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use tensvode_loader_tokenizer::ByteSecurityTokenizer;

pub use crate::qwen4_agent_cache::Qwen4GenerateOptions;
use crate::qwen4_agent_cache::{apply_repetition_penalty, trim_at_stop_sequence};
use crate::qwen4_math::{
    CausalConv1dState, HcModuleWeights, PleConfig, PleLayerWeights, PleState, apply_partial_rope,
    apply_per_head_rmsnorm, build_hc_combine, build_hc_mix, build_ple, compute_ple_ngram_rows,
    inject_ple_for_layer, l2_normalize_in_place, mix_hc_streams, run_deltanet_recurrence,
    scatter_hc_streams,
};
use crate::qwen4_mtp::{Qwen4MtpStats, Qwen4NativeMtpPredictor, run_generate_greedy_with_mtp};
use crate::qwen4_resident_wire::{
    ResidentBuildParams, ResidentQwen4MetalDriver, ResidentRunContext,
    try_build_resident_gpu_driver,
};

use crate::qwen4_expert_les::ExpertScheduler;

#[path = "qwen4_budget.rs"]
mod qwen4_budget;
pub(crate) use qwen4_budget::moe_single_expert_matvec_into;
pub use qwen4_budget::{
    Qwen4MemoryMode, StreamingMoeSlabRef, moe_top_k_matvec_streaming,
    moe_top_k_matvec_streaming_into,
};
use qwen4_budget::{
    Qwen4MoeSlabStorage, build_default_streaming_scheduler, compute_engine_memory_footprint,
    compute_model_fingerprint, load_moe_slab, run_moe_layer_streaming_aware,
};

/// Fast header-only probe returning `true` iff `path` is a valid single or sharded GGUF
/// artifact with `general.architecture == "qwen4exp"`.
#[must_use]
pub fn is_qwen4exp_gguf(path: &Path) -> bool {
    let Ok(reader) = ShardedGgufReader::open(path) else {
        return false;
    };
    matches!(
        reader.metadata().get("general.architecture"),
        Some(GgufValue::Str(arch)) if arch == "qwen4exp"
    )
}

/// Compact 2D weight matrix stored in its original GGML quantized or dense wire bytes
/// without expanding to FP32 in host memory.
///
/// GGML layout: `out_dim` contiguous rows, each of `in_dim` quantized elements.
#[derive(Clone, Debug)]
pub struct QuantizedGgmlMatrix {
    pub in_dim: usize,
    pub out_dim: usize,
    pub ggml_type: u32,
    pub raw_bytes: Vec<u8>,
}

impl QuantizedGgmlMatrix {
    /// Loads a required 2D tensor directly in its raw GGML wire format.
    pub fn from_reader(reader: &ShardedGgufReader, name: &str) -> CoreResult<Self> {
        Self::try_from_reader(reader, name)?.ok_or(CoreError::ArtifactCorrupted(
            "required 2D quantized tensor missing from qwen4exp GGUF",
        ))
    }

    /// Loads an optional 2D tensor in its raw GGML wire format.
    pub fn try_from_reader(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Self>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Ok(None);
        };
        if loc.dims.len() != 2 {
            return Err(CoreError::InvalidLayout(
                "expected 2D tensor for QuantizedGgmlMatrix",
            ));
        }
        let in_dim = loc.dims[0];
        let out_dim = loc.dims[1];
        if in_dim == 0 || out_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "QuantizedGgmlMatrix dimensions must be > 0",
            ));
        }
        let raw_bytes = reader.read_tensor_raw_bytes(name)?;
        let expected = ggml_tensor_byte_len(loc.ggml_type, in_dim)?
            .checked_mul(out_dim)
            .ok_or(CoreError::InvalidLayout(
                "QuantizedGgmlMatrix byte length overflow",
            ))?;
        if raw_bytes.len() != expected {
            return Err(CoreError::ArtifactCorrupted(
                "QuantizedGgmlMatrix byte length mismatch",
            ));
        }
        Ok(Some(Self {
            in_dim,
            out_dim,
            ggml_type: loc.ggml_type,
            raw_bytes,
        }))
    }
}

/// Compact 3D MoE expert slab stored in its original GGML quantized or dense wire bytes
/// without expanding to FP32 in host memory.
///
/// GGML layout: `num_experts` contiguous expert matrices, each `[out_dim, in_dim]`.
#[derive(Clone, Debug)]
pub struct QuantizedGgmlMoeSlab {
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_experts: usize,
    pub ggml_type: u32,
    pub raw_bytes: Vec<u8>,
}

impl QuantizedGgmlMoeSlab {
    /// Loads an optional 3D MoE expert slab directly in its raw GGML wire format.
    pub fn try_from_reader(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Self>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Ok(None);
        };
        if loc.dims.len() != 3 {
            return Err(CoreError::InvalidLayout(
                "expected 3D tensor for QuantizedGgmlMoeSlab",
            ));
        }
        let in_dim = loc.dims[0];
        let out_dim = loc.dims[1];
        let num_experts = loc.dims[2];
        if in_dim == 0 || out_dim == 0 || num_experts == 0 {
            return Err(CoreError::InvalidLayout(
                "QuantizedGgmlMoeSlab dimensions must be > 0",
            ));
        }
        let raw_bytes = reader.read_tensor_raw_bytes(name)?;
        let row_bytes = ggml_tensor_byte_len(loc.ggml_type, in_dim)?;
        let expected = row_bytes
            .checked_mul(out_dim)
            .and_then(|v| v.checked_mul(num_experts))
            .ok_or(CoreError::InvalidLayout(
                "QuantizedGgmlMoeSlab byte length overflow",
            ))?;
        if raw_bytes.len() != expected {
            return Err(CoreError::ArtifactCorrupted(
                "QuantizedGgmlMoeSlab byte length mismatch",
            ));
        }
        Ok(Some(Self {
            in_dim,
            out_dim,
            num_experts,
            ggml_type: loc.ggml_type,
            raw_bytes,
        }))
    }
}

/// Computes `y = W * x` directly over a compact GGML quantized or dense matrix without
/// expanding the full matrix into FP32 memory.
///
/// Dispatches `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` to Apple Metal GPU kernels when built
/// on macOS/iOS with `feature = "metal"`, falling back to row-by-row streaming decode on CPU.
pub fn matvec_quantized(mat: &QuantizedGgmlMatrix, x: &[f32]) -> CoreResult<Vec<f32>> {
    if x.len() != mat.in_dim {
        return Err(CoreError::InvalidLayout(
            "matvec_quantized input vector length mismatch",
        ));
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        let gpu_res = match mat.ggml_type {
            GGML_TYPE_Q8_0 => Some(tensvode_metal_core::gpu_gemv_q8_0(
                x,
                &mat.raw_bytes,
                mat.in_dim,
                mat.out_dim,
            )),
            GGML_TYPE_Q4_K => Some(tensvode_metal_core::gpu_gemv_q4_k(
                x,
                &mat.raw_bytes,
                mat.in_dim,
                mat.out_dim,
            )),
            GGML_TYPE_Q5_K => Some(tensvode_metal_core::gpu_gemv_q5_k(
                x,
                &mat.raw_bytes,
                mat.in_dim,
                mat.out_dim,
            )),
            GGML_TYPE_Q6_K => Some(tensvode_metal_core::gpu_gemv_q6_k(
                x,
                &mat.raw_bytes,
                mat.in_dim,
                mat.out_dim,
            )),
            _ => None,
        };
        if let Some(Ok(out)) = gpu_res {
            return Ok(out);
        }
    }

    #[cfg(feature = "cuda")]
    {
        if tensvode_cuda_core::ggml_cuda_block_layout(mat.ggml_type).is_some() {
            if let Ok(exec) = tensvode_cuda_core::CudaGgufSlabExecutor::global() {
                if let Ok(out) =
                    exec.gemv_ggml(mat.ggml_type, x, &mat.raw_bytes, mat.in_dim, mat.out_dim)
                {
                    return Ok(out);
                }
            }
        }
    }

    matvec_quantized_cpu(mat, x)
}

fn matvec_quantized_cpu(mat: &QuantizedGgmlMatrix, x: &[f32]) -> CoreResult<Vec<f32>> {
    let mut out = vec![0.0_f32; mat.out_dim];
    tensvode_loader_gguf::gemv_ggml_parallel_into(
        mat.ggml_type,
        &mat.raw_bytes,
        mat.in_dim,
        mat.out_dim,
        x,
        1.0_f32,
        &mut out,
    )?;
    Ok(out)
}

/// Executes sparse Top-K MoE weighted GEMV directly over a compact 3D GGML expert slab.
///
/// Dispatches `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` to Apple Metal GPU kernels when built
/// on macOS/iOS with `feature = "metal"`. On CPU fallback, slices and decodes only the
/// `top_k` active experts row-by-row without touching inactive experts.
pub fn moe_top_k_matvec(
    slab: &QuantizedGgmlMoeSlab,
    x: &[f32],
    expert_ids: &[u32],
    expert_weights: &[f32],
) -> CoreResult<Vec<f32>> {
    if x.len() != slab.in_dim {
        return Err(CoreError::InvalidLayout(
            "moe_top_k_matvec input vector length mismatch",
        ));
    }
    if expert_ids.len() != expert_weights.len() {
        return Err(CoreError::InvalidLayout(
            "moe_top_k_matvec expert_ids and expert_weights length mismatch",
        ));
    }
    if expert_ids.is_empty() {
        return Ok(vec![0.0_f32; slab.out_dim]);
    }
    for &eid in expert_ids {
        if (eid as usize) >= slab.num_experts {
            return Err(CoreError::InvalidLayout(
                "moe_top_k_matvec expert ID out of bounds",
            ));
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        let gpu_res = match slab.ggml_type {
            GGML_TYPE_Q2_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q2_k(
                x,
                &slab.raw_bytes,
                slab.num_experts,
                expert_ids,
                expert_weights,
                slab.in_dim,
                slab.out_dim,
            )),
            GGML_TYPE_Q3_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q3_k(
                x,
                &slab.raw_bytes,
                slab.num_experts,
                expert_ids,
                expert_weights,
                slab.in_dim,
                slab.out_dim,
            )),
            GGML_TYPE_IQ4_XS => Some(tensvode_metal_core::gpu_moe_top_k_gemv_iq4_xs(
                x,
                &slab.raw_bytes,
                slab.num_experts,
                expert_ids,
                expert_weights,
                slab.in_dim,
                slab.out_dim,
            )),
            GGML_TYPE_Q4_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q4_k(
                x,
                &slab.raw_bytes,
                slab.num_experts,
                expert_ids,
                expert_weights,
                slab.in_dim,
                slab.out_dim,
            )),
            GGML_TYPE_Q5_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q5_k(
                x,
                &slab.raw_bytes,
                slab.num_experts,
                expert_ids,
                expert_weights,
                slab.in_dim,
                slab.out_dim,
            )),
            GGML_TYPE_Q6_K => Some(tensvode_metal_core::gpu_moe_top_k_gemv_q6_k(
                x,
                &slab.raw_bytes,
                slab.num_experts,
                expert_ids,
                expert_weights,
                slab.in_dim,
                slab.out_dim,
            )),
            _ => None,
        };
        if let Some(Ok(out)) = gpu_res {
            return Ok(out);
        }
    }

    #[cfg(feature = "cuda")]
    {
        if tensvode_cuda_core::ggml_cuda_block_layout(slab.ggml_type).is_some() {
            if let Ok(exec) = tensvode_cuda_core::CudaGgufSlabExecutor::global() {
                if let Ok(out) = exec.moe_topk_weighted(
                    slab.ggml_type,
                    x,
                    &slab.raw_bytes,
                    slab.num_experts,
                    expert_ids,
                    expert_weights,
                    slab.in_dim,
                    slab.out_dim,
                ) {
                    return Ok(out);
                }
            }
        }
    }

    moe_top_k_matvec_cpu(slab, x, expert_ids, expert_weights)
}

fn moe_top_k_matvec_cpu(
    slab: &QuantizedGgmlMoeSlab,
    x: &[f32],
    expert_ids: &[u32],
    expert_weights: &[f32],
) -> CoreResult<Vec<f32>> {
    let row_bytes = ggml_tensor_byte_len(slab.ggml_type, slab.in_dim)?;
    let expert_bytes = row_bytes
        .checked_mul(slab.out_dim)
        .ok_or(CoreError::InvalidLayout("MoE expert byte size overflow"))?;
    let total_bytes = expert_bytes
        .checked_mul(slab.num_experts)
        .ok_or(CoreError::InvalidLayout("MoE slab byte size overflow"))?;
    if slab.raw_bytes.len() != total_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "QuantizedGgmlMoeSlab payload length mismatch",
        ));
    }

    let mut out = vec![0.0_f32; slab.out_dim];
    let mut part = vec![0.0_f32; slab.out_dim];
    for (&eid, &weight) in expert_ids.iter().zip(expert_weights.iter()) {
        if weight == 0.0 {
            continue;
        }
        let e_start = (eid as usize) * expert_bytes;
        let e_slice = &slab.raw_bytes[e_start..e_start + expert_bytes];
        tensvode_loader_gguf::gemv_ggml_parallel_into(
            slab.ggml_type,
            e_slice,
            slab.in_dim,
            slab.out_dim,
            x,
            weight,
            &mut part,
        )?;
        for (slot, &p) in out.iter_mut().zip(part.iter()) {
            *slot += p;
        }
    }
    Ok(out)
}

/// Streaming row lookup specification for large vocabulary or per-layer embedding tables
/// kept on disk and read one token row at a time via `ShardedGgufReader::read_tensor_subrange`.
#[derive(Clone, Debug)]
pub(crate) struct StreamingEmbeddingSpec {
    tensor_name: String,
    ggml_type: u32,
    vocab_size: usize,
    pub(crate) row_elems: usize,
    row_bytes: usize,
}

impl StreamingEmbeddingSpec {
    fn from_reader(
        reader: &ShardedGgufReader,
        name: &str,
        expected_vocab: usize,
    ) -> CoreResult<Option<Self>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Ok(None);
        };
        if loc.dims.len() < 2 {
            return Err(CoreError::InvalidLayout(
                "streaming embedding tensor must have at least 2 dimensions",
            ));
        }
        let vocab_size = *loc
            .dims
            .last()
            .ok_or(CoreError::InvalidLayout("empty embedding dims"))?;
        if expected_vocab > 0 && vocab_size != expected_vocab {
            return Err(CoreError::InvalidLayout(
                "streaming embedding vocabulary dimension mismatch",
            ));
        }
        let row_elems = loc.dims[..loc.dims.len() - 1]
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::InvalidLayout(
                "streaming embedding row element count overflow",
            ))?;
        let row_bytes = ggml_tensor_byte_len(loc.ggml_type, row_elems)?;
        Ok(Some(Self {
            tensor_name: name.to_string(),
            ggml_type: loc.ggml_type,
            vocab_size,
            row_elems,
            row_bytes,
        }))
    }

    pub(crate) fn lookup_row(
        &self,
        reader: &ShardedGgufReader,
        token_id: u32,
    ) -> CoreResult<Vec<f32>> {
        let idx = (token_id as usize).min(self.vocab_size.saturating_sub(1));
        let byte_offset = (idx as u64)
            .checked_mul(self.row_bytes as u64)
            .ok_or(CoreError::InvalidLayout("embedding row offset overflow"))?;
        let raw = reader.read_tensor_subrange(&self.tensor_name, byte_offset, self.row_bytes)?;
        if self.ggml_type == GGML_TYPE_IQ4_NL {
            return decode_iq4_nl_row(&raw, self.row_elems);
        }
        decode_ggml_bytes_to_f32(self.ggml_type, &raw, self.row_elems)
    }
}

fn decode_iq4_nl_row(raw: &[u8], dim: usize) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        tensvode_metal_core::iq4_nl_lookup_row_f32(raw, dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        decode_ggml_bytes_to_f32(GGML_TYPE_IQ4_NL, raw, dim)
    }
}

/// Recurrent Gated DeltaNet weights for a linear-attention layer.
#[derive(Clone, Debug)]
pub(crate) struct DeltaNetLayerWeights {
    pub(crate) qkv_proj: QuantizedGgmlMatrix,
    pub(crate) fused_qkv_gate: bool,
    pub(crate) gate_proj: Option<QuantizedGgmlMatrix>,
    pub(crate) beta_alpha_proj: Option<QuantizedGgmlMatrix>,
    pub(crate) alpha_proj: Option<QuantizedGgmlMatrix>,
    pub(crate) beta_proj: Option<QuantizedGgmlMatrix>,
    pub(crate) ssm_conv1d: Option<Vec<f32>>,
    pub(crate) ssm_conv_kernel: usize,
    pub(crate) ssm_a: Option<Vec<f32>>,
    pub(crate) ssm_dt_bias: Option<Vec<f32>>,
    pub(crate) ssm_norm: Option<Vec<f32>>,
    pub(crate) ssm_out: QuantizedGgmlMatrix,
    pub(crate) num_k_heads: usize,
    pub(crate) num_v_heads: usize,
    pub(crate) k_dim: usize,
    pub(crate) v_dim: usize,
}

/// Partial-RoPE GQA weights with Q/K RMSNorm and optional sigmoid output gate.
#[derive(Clone, Debug)]
pub(crate) struct PartialRopeGqaWeights {
    pub(crate) q_proj: QuantizedGgmlMatrix,
    pub(crate) k_proj: QuantizedGgmlMatrix,
    pub(crate) v_proj: QuantizedGgmlMatrix,
    pub(crate) o_proj: QuantizedGgmlMatrix,
    pub(crate) gate_proj: Option<QuantizedGgmlMatrix>,
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) fused_q_gate: bool,
}

#[derive(Clone, Debug)]
pub(crate) enum Qwen4MixerWeights {
    GatedDeltaNet(DeltaNetLayerWeights),
    PartialRopeGqa(PartialRopeGqaWeights),
}

/// Sparse Top-K MoE + Gated Shared Expert weights kept in compact GGML bytes
/// or indexed on disk for on-demand Top-K streaming.
#[derive(Clone, Debug)]
pub(crate) struct Qwen4MoeWeights {
    pub(crate) router: QuantizedGgmlMatrix,
    gate_exps: Qwen4MoeSlabStorage,
    up_exps: Qwen4MoeSlabStorage,
    down_exps: Qwen4MoeSlabStorage,
    pub(crate) shared_gate: Option<QuantizedGgmlMatrix>,
    pub(crate) shared_up: Option<QuantizedGgmlMatrix>,
    pub(crate) shared_down: Option<QuantizedGgmlMatrix>,
    pub(crate) shared_gate_inp: Option<Vec<f32>>,
}

impl Qwen4MoeWeights {
    #[cfg(any(
        all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
        feature = "cuda"
    ))]
    pub(crate) fn resident_slabs(
        &self,
    ) -> Option<(
        &QuantizedGgmlMoeSlab,
        &QuantizedGgmlMoeSlab,
        &QuantizedGgmlMoeSlab,
    )> {
        if let (
            Qwen4MoeSlabStorage::Resident(g),
            Qwen4MoeSlabStorage::Resident(u),
            Qwen4MoeSlabStorage::Resident(d),
        ) = (&self.gate_exps, &self.up_exps, &self.down_exps)
        {
            Some((g, u, d))
        } else {
            None
        }
    }

    #[cfg(any(
        all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
        feature = "cuda"
    ))]
    #[allow(clippy::type_complexity)]
    pub(crate) fn into_resident_parts(
        self,
    ) -> Option<(
        QuantizedGgmlMatrix,
        Option<Vec<f32>>,
        QuantizedGgmlMoeSlab,
        QuantizedGgmlMoeSlab,
        QuantizedGgmlMoeSlab,
        Option<QuantizedGgmlMatrix>,
        Option<QuantizedGgmlMatrix>,
        Option<QuantizedGgmlMatrix>,
    )> {
        if let (
            Qwen4MoeSlabStorage::Resident(g),
            Qwen4MoeSlabStorage::Resident(u),
            Qwen4MoeSlabStorage::Resident(d),
        ) = (self.gate_exps, self.up_exps, self.down_exps)
        {
            Some((
                self.router,
                self.shared_gate_inp,
                g,
                u,
                d,
                self.shared_gate,
                self.shared_up,
                self.shared_down,
            ))
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Qwen4LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_hc_in: Option<Vec<f32>>,
    attn_hc_out: Option<Vec<f32>>,
    ffn_hc_in: Option<Vec<f32>>,
    ffn_hc_out: Option<Vec<f32>>,
    pub(crate) hc_attn: Option<HcModuleWeights>,
    pub(crate) hc_ffn: Option<HcModuleWeights>,
    pub(crate) ple: Option<PleLayerWeights>,
    pub(crate) mixer: Qwen4MixerWeights,
    pub(crate) moe: Qwen4MoeWeights,
}

/// Generation metrics and decoded output produced by `Qwen4ExpGgufEngine::generate_greedy`.
#[derive(Clone, Debug)]
pub struct Qwen4GenerateReport {
    pub prompt_tokens: usize,
    pub restored_prefix: usize,
    pub generated_tokens: Vec<TokenId>,
    pub generated_token_count: usize,
    pub text: String,
    pub finish_reason: &'static str,
    pub load_ms: f64,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
}

/// Zero-FP32-expansion execution engine for sharded `qwen4exp` GGUF models.
///
/// Keeps all 2D/3D decoder weights in their original GGML quantized byte format and streams
/// `token_embd.weight` and optional `per_layer_token_embd.weight` one token row at a time
/// directly from the GGUF shards on disk.
pub struct Qwen4ExpGgufEngine {
    reader: ShardedGgufReader,
    hyperparams: GgufModelHyperparams,
    tokenizer: Arc<dyn Tokenizer>,
    vocab_size: usize,
    hidden_dim: usize,
    main_layers: usize,
    hc_streams: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rms_eps: f32,
    top_k: usize,
    token_embd: StreamingEmbeddingSpec,
    ple_embd: Option<StreamingEmbeddingSpec>,
    ple_config: Option<PleConfig>,
    ple_embd_scale: f32,
    layers: Vec<Qwen4LayerWeights>,
    output_hc: Option<Vec<f32>>,
    output_hc_module: Option<HcModuleWeights>,
    output_norm: Vec<f32>,
    output_head: Option<QuantizedGgmlMatrix>,
    mtp_predictor: Option<Qwen4NativeMtpPredictor>,
    resident_gpu: Option<ResidentQwen4MetalDriver>,
    memory_mode: Qwen4MemoryMode,
    model_fingerprint: u64,
    expert_scheduler: Mutex<Option<ExpertScheduler>>,
    load_ms: f64,
}

impl std::fmt::Debug for Qwen4ExpGgufEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4ExpGgufEngine")
            .field("architecture", &self.hyperparams.architecture)
            .field("vocab_size", &self.vocab_size)
            .field("hidden_dim", &self.hidden_dim)
            .field("main_layers", &self.main_layers)
            .field("hc_streams", &self.hc_streams)
            .field("has_ple", &self.ple_embd.is_some())
            .field("has_mtp", &self.mtp_predictor.is_some())
            .field("resident_gpu", &self.resident_gpu.is_some())
            .field("memory_mode", &self.memory_mode)
            .field("load_ms", &self.load_ms)
            .finish()
    }
}

impl Qwen4ExpGgufEngine {
    /// Opens a single or sharded `qwen4exp` GGUF model directory without expanding quantized
    /// weights or large embedding tables into FP32 memory.
    ///
    /// Automatically activates `Qwen4MemoryMode::StreamingExperts32Gb` when `TV_LOW_MEM_32G=1`
    /// is set in the environment.
    pub fn open(path: &Path) -> CoreResult<Self> {
        Self::open_with_mode(path, Qwen4MemoryMode::from_env())
    }

    /// Opens a single or sharded `qwen4exp` GGUF model directory with an explicit
    /// `Qwen4MemoryMode` residency policy.
    pub fn open_with_mode(path: &Path, memory_mode: Qwen4MemoryMode) -> CoreResult<Self> {
        let t_load = Instant::now();
        let reader = ShardedGgufReader::open(path)?;
        let hyperparams = reader.extract_model_hyperparams()?;
        if hyperparams.architecture != "qwen4exp" {
            return Err(CoreError::Config(
                "Qwen4ExpGgufEngine requires general.architecture == \"qwen4exp\"",
            ));
        }

        let vocab_size = hyperparams.vocab_size.ok_or(CoreError::Config(
            "unable to determine vocab_size from qwen4exp GGUF metadata",
        ))?;
        let hidden_dim = hyperparams.embedding_length;
        let nextn = hyperparams.nextn_predict_layers.unwrap_or(0);
        let main_layers = hyperparams.block_count.saturating_sub(nextn).max(1);
        let hc_streams = extract_hc_stream_count(reader.metadata());
        let num_q_heads = hyperparams.head_count;
        let num_kv_heads = hyperparams.head_count_kv;
        let head_dim = hyperparams.head_dim;
        let rotary_dim = hyperparams
            .rope_dimension_count
            .unwrap_or(head_dim / 4)
            .clamp(2, head_dim)
            & !1;
        let rope_theta = hyperparams.rope_freq_base;
        let rms_eps = hyperparams.rms_norm_eps;
        let top_k = hyperparams.expert_used_count.unwrap_or(2).max(1);

        let tokenizer: Arc<dyn Tokenizer> = match reader.extract_embedded_tokenizer() {
            Ok(embedded) => Arc::new(embedded),
            Err(_) => Arc::new(ByteSecurityTokenizer::tier0_micro_1024()),
        };

        let token_embd = StreamingEmbeddingSpec::from_reader(&reader, "token_embd.weight", 0)?
            .ok_or(CoreError::ArtifactCorrupted(
                "qwen4exp GGUF missing token_embd.weight",
            ))?;
        let vocab_size = token_embd.vocab_size.max(vocab_size);
        let ple_embd =
            StreamingEmbeddingSpec::from_reader(&reader, "per_layer_token_embd.weight", 0)?;
        let ple_config = PleConfig::from_metadata(
            reader.metadata(),
            ple_embd.as_ref().map_or(0, |spec| spec.row_elems),
        );
        let ple_embd_scale = read_optional_1d_f32(&reader, "per_layer_token_embd.scale")?
            .and_then(|v| v.first().copied())
            .unwrap_or(1.0_f32);

        let mut layers = Vec::with_capacity(main_layers);
        for layer_idx in 0..main_layers {
            layers.push(load_qwen4_layer(
                &reader,
                layer_idx,
                hidden_dim,
                num_q_heads,
                num_kv_heads,
                head_dim,
                ple_config.as_ref(),
                memory_mode,
            )?);
        }

        let output_hc = read_optional_1d_f32(&reader, "output_hc.weight")?;
        let mut output_hc_module = HcModuleWeights::try_from_reader_head(&reader)?;
        let output_norm = read_optional_1d_f32(&reader, "output_norm.weight")?
            .unwrap_or_else(|| vec![1.0_f32; hidden_dim]);
        let mut output_head = QuantizedGgmlMatrix::try_from_reader(&reader, "output.weight")?;
        let mtp_predictor =
            Qwen4NativeMtpPredictor::try_from_reader(&reader, main_layers, hidden_dim)?;

        let resident_params = ResidentBuildParams::from_hyperparams(
            &hyperparams,
            memory_mode,
            vocab_size,
            hc_streams,
            rotary_dim,
            top_k,
            ple_embd.as_ref(),
            ple_config.as_ref(),
        );
        let resident_gpu = try_build_resident_gpu_driver(
            &resident_params,
            &mut layers,
            &mut output_hc_module,
            &mut output_head,
        )?;

        let model_fingerprint =
            compute_model_fingerprint(&reader, &hyperparams.architecture, main_layers, vocab_size);
        let expert_scheduler =
            build_default_streaming_scheduler(memory_mode, model_fingerprint, &layers)?;

        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            reader,
            hyperparams,
            tokenizer,
            vocab_size,
            hidden_dim,
            main_layers,
            hc_streams,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            rms_eps,
            top_k,
            token_embd,
            ple_embd,
            ple_config,
            ple_embd_scale,
            layers,
            output_hc,
            output_hc_module,
            output_norm,
            output_head,
            mtp_predictor,
            resident_gpu,
            memory_mode,
            model_fingerprint,
            expert_scheduler: Mutex::new(expert_scheduler),
            load_ms,
        })
    }

    /// Returns the active memory residency mode.
    #[must_use]
    pub fn memory_mode(&self) -> Qwen4MemoryMode {
        self.memory_mode
    }

    /// Returns `(resident_bytes, streamed_on_demand_bytes)` accounting for all loaded
    /// decoder weights versus on-disk streamed embeddings and MoE expert slabs.
    #[must_use]
    pub fn memory_footprint_bytes(&self) -> (usize, usize) {
        let (resident, streamed) = compute_engine_memory_footprint(
            &self.token_embd,
            self.ple_embd.as_ref(),
            &self.layers,
            self.output_hc.as_deref(),
            &self.output_norm,
            self.output_head.as_ref(),
        );
        let mtp_bytes = self
            .mtp_predictor
            .as_ref()
            .map_or(0, Qwen4NativeMtpPredictor::resident_bytes);
        let mut extra_resident = self
            .output_hc_module
            .as_ref()
            .map_or(0, HcModuleWeights::resident_bytes)
            .saturating_add(mtp_bytes);
        for layer in &self.layers {
            extra_resident = extra_resident
                .saturating_add(
                    layer
                        .hc_attn
                        .as_ref()
                        .map_or(0, HcModuleWeights::resident_bytes),
                )
                .saturating_add(
                    layer
                        .hc_ffn
                        .as_ref()
                        .map_or(0, HcModuleWeights::resident_bytes),
                )
                .saturating_add(
                    layer
                        .ple
                        .as_ref()
                        .map_or(0, PleLayerWeights::resident_bytes),
                );
            if let Qwen4MixerWeights::GatedDeltaNet(dn) = &layer.mixer {
                extra_resident = extra_resident
                    .saturating_add(dn.beta_alpha_proj.as_ref().map_or(0, |m| m.raw_bytes.len()))
                    .saturating_add(
                        dn.ssm_conv1d
                            .as_ref()
                            .map_or(0, |v| v.len().saturating_mul(4)),
                    )
                    .saturating_add(dn.ssm_a.as_ref().map_or(0, |v| v.len().saturating_mul(4)))
                    .saturating_add(
                        dn.ssm_dt_bias
                            .as_ref()
                            .map_or(0, |v| v.len().saturating_mul(4)),
                    );
            }
        }
        let gpu_bytes = self
            .resident_gpu
            .as_ref()
            .map_or(0, ResidentQwen4MetalDriver::resident_bytes);
        (
            resident
                .saturating_add(extra_resident)
                .saturating_add(gpu_bytes),
            streamed,
        )
    }

    /// Returns `true` when the single-`MTLCommandBuffer` GPU-resident Qwen4 session is active.
    #[must_use]
    pub fn is_resident_gpu_active(&self) -> bool {
        self.resident_gpu.is_some()
    }

    #[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    pub(crate) fn cpu_layer_slab_count(&self) -> usize {
        self.layers.len()
    }

    fn resident_run_ctx(&self) -> ResidentRunContext<'_> {
        ResidentRunContext {
            reader: &self.reader,
            tokenizer: self.tokenizer.as_ref(),
            token_embd: &self.token_embd,
            ple_embd: self.ple_embd.as_ref(),
            ple_config: self.ple_config.as_ref(),
            ple_embd_scale: self.ple_embd_scale,
            load_ms: self.load_ms,
        }
    }

    /// Runs a single token forward pass and returns the full vocabulary logits vector.
    pub fn step_token_logits(&self, token: TokenId, pos: usize) -> CoreResult<Vec<f32>> {
        if let Some(driver) = &self.resident_gpu {
            return driver.step_token_logits(&self.resident_run_ctx(), token, pos);
        }
        let mut layer_states = self.init_layer_states();
        self.forward_token(token, pos, &mut layer_states)
    }

    /// Returns the loaded native `blk.{main_layers}` MTP predictor, if present in the GGUF.
    #[must_use]
    pub fn mtp_predictor(&self) -> Option<&Qwen4NativeMtpPredictor> {
        self.mtp_predictor.as_ref()
    }
    pub(crate) fn init_layer_states_pub(&self) -> Vec<Qwen4LayerRuntimeState> {
        self.init_layer_states()
    }
    pub(crate) fn encode_prompt_tokens(&self, prompt: &str) -> CoreResult<Vec<TokenId>> {
        Ok(self
            .tokenizer
            .encode_bytes(prompt.as_bytes(), Some(prompt))?
            .tokens)
    }
    pub(crate) fn bos_or_zero_token(&self) -> TokenId {
        self.tokenizer.bos_token().unwrap_or(TokenId(0))
    }
    pub(crate) fn eos_token(&self) -> TokenId {
        self.tokenizer.eos_token()
    }
    pub(crate) fn decode_tokens_lossy(&self, tokens: &[TokenId]) -> CoreResult<String> {
        self.tokenizer.decode_batch_lossy(tokens)
    }
    pub(crate) fn lookup_token_embedding(&self, token: TokenId) -> CoreResult<Vec<f32>> {
        self.token_embd.lookup_row(&self.reader, token.0)
    }
    pub(crate) fn output_head_ref(&self) -> Option<&QuantizedGgmlMatrix> {
        self.output_head.as_ref()
    }
    pub(crate) fn rms_eps(&self) -> f32 {
        self.rms_eps
    }

    /// Runs greedy generation with optional zero-relaxation native MTP speculative drafting
    /// and exact target verification + rollback.
    pub fn generate_greedy_with_mtp(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        enable_mtp: bool,
    ) -> CoreResult<(Qwen4GenerateReport, Qwen4MtpStats)> {
        if self.resident_gpu.is_some() {
            let report = self.generate_greedy(prompt, max_new_tokens)?;
            return Ok((
                report,
                Qwen4MtpStats {
                    mtp_loaded: self.mtp_predictor.is_some(),
                    ..Default::default()
                },
            ));
        }
        run_generate_greedy_with_mtp(self, prompt, max_new_tokens, enable_mtp)
    }

    pub(crate) fn init_layer_states(&self) -> Vec<Qwen4LayerRuntimeState> {
        let hc_dim = self.hc_streams * self.hidden_dim;
        self.layers
            .iter()
            .map(|layer| {
                let ple_state = layer
                    .ple
                    .as_ref()
                    .map(|p| PleState::new(hc_dim, p.conv_kernel, p.ngram_size));
                match &layer.mixer {
                    Qwen4MixerWeights::GatedDeltaNet(dn) => {
                        let conv_channels =
                            2 * dn.num_k_heads * dn.k_dim + dn.num_v_heads * dn.v_dim;
                        let conv_state = if dn.ssm_conv1d.is_some() && dn.ssm_conv_kernel > 0 {
                            Some(CausalConv1dState::new(conv_channels, dn.ssm_conv_kernel, 1))
                        } else {
                            None
                        };
                        Qwen4LayerRuntimeState::DeltaNet {
                            state: vec![0.0_f32; dn.num_v_heads * dn.k_dim * dn.v_dim],
                            conv_state,
                            ple_state,
                        }
                    }
                    Qwen4MixerWeights::PartialRopeGqa(_) => Qwen4LayerRuntimeState::GqaKv {
                        k_cache: Vec::new(),
                        v_cache: Vec::new(),
                        ple_state,
                    },
                }
            })
            .collect()
    }

    /// Returns the number of active decoder layers loaded (excluding MTP layers).
    #[must_use]
    pub fn main_layer_count(&self) -> usize {
        self.main_layers
    }

    /// Returns whether a streaming `per_layer_token_embd.weight` table is indexed.
    #[must_use]
    pub fn has_per_layer_embeddings(&self) -> bool {
        self.ple_embd.is_some()
    }

    /// Returns the measured open/load time in milliseconds.
    #[must_use]
    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Returns the extracted GGUF hyperparameters.
    #[must_use]
    pub fn hyperparams(&self) -> &GgufModelHyperparams {
        &self.hyperparams
    }

    /// Returns the actual effective maximum context length (tokens) active on this engine,
    /// reflecting the resident GPU session configuration (`TV_QWEN4_MAX_SEQ_LEN` + GGUF ceiling).
    #[must_use]
    pub fn effective_max_seq_len(&self) -> usize {
        if let Some(ref gpu) = self.resident_gpu {
            let gpu_len = gpu.max_seq_len();
            if gpu_len > 0 {
                return gpu_len;
            }
        }
        crate::qwen4_resident_wire::resolve_effective_max_seq_len(
            self.hyperparams.context_length as usize,
        )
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

    /// Runs greedy autoregressive generation over the full `qwen4exp` hybrid layer stack
    /// and returns decoded output text together with exact TTFT, ITL, and throughput metrics.
    pub fn generate_greedy(
        &self,
        prompt: &str,
        max_new_tokens: usize,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_with_options(prompt, &Qwen4GenerateOptions::new(max_new_tokens, 0.0))
    }

    /// Runs autoregressive generation with stop sequences, optional CTRL repetition penalty,
    /// and optional JSON grammar constraints.
    pub fn generate_with_options(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_impl(prompt, opts, None)
    }

    /// Runs autoregressive generation while streaming newly decoded UTF-8 text deltas to
    /// `on_delta` right after the frontier token and after each decode step / verified batch.
    pub fn generate_with_callback<F: FnMut(&str) -> CoreResult<()>>(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
        mut on_delta: F,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_impl(prompt, opts, Some(&mut on_delta))
    }

    /// Executes `1..=4` concurrent prompts in a true cross-request shared-weight Metal GPU
    /// decode batch (`Audit Work Package E` / `T09`), optionally cancelling one slot mid-flight.
    pub fn generate_concurrent_batch_greedy(
        &self,
        prompts: &[&str],
        max_new_tokens: usize,
        cancel_slot_at_step: Option<(usize, usize)>,
    ) -> CoreResult<crate::qwen4_multislot_wire::Qwen4MultiSlotBatchReport> {
        let limits = vec![max_new_tokens.max(1); prompts.len()];
        self.generate_concurrent_batch_greedy_per_slot(prompts, &limits, cancel_slot_at_step)
    }

    /// Executes `1..=4` concurrent prompts in a shared-weight Metal GPU decode batch with
    /// independent per-slot `max_tokens` ceilings so short requests stop immediately without
    /// waiting for longer siblings.
    pub fn generate_concurrent_batch_greedy_per_slot(
        &self,
        prompts: &[&str],
        per_slot_max_tokens: &[usize],
        cancel_slot_at_step: Option<(usize, usize)>,
    ) -> CoreResult<crate::qwen4_multislot_wire::Qwen4MultiSlotBatchReport> {
        if per_slot_max_tokens.len() != prompts.len() {
            return Err(CoreError::Config(
                "per_slot_max_tokens length must match prompts length",
            ));
        }
        let mut prompt_id_lists = Vec::with_capacity(prompts.len());
        for &prompt in prompts {
            let mut ids = self
                .tokenizer
                .encode_bytes(prompt.as_bytes(), Some(prompt))?
                .tokens;
            if ids.is_empty() {
                ids.push(self.tokenizer.bos_token().unwrap_or(TokenId(0)));
            }
            prompt_id_lists.push(ids);
        }
        if let Some(driver) = &self.resident_gpu {
            return crate::qwen4_multislot_wire::run_qwen4_multislot_batch_metal_per_slot(
                driver,
                &self.resident_run_ctx(),
                &prompt_id_lists,
                per_slot_max_tokens,
                cancel_slot_at_step,
            );
        }
        Err(CoreError::Unsupported(
            "generate_concurrent_batch_greedy requires resident Metal GPU backend",
        ))
    }

    fn generate_impl(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
        mut on_delta: crate::qwen4_resident_wire::DeltaCallback<'_>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut prompt_ids = self
            .tokenizer
            .encode_bytes(prompt.as_bytes(), Some(prompt))?
            .tokens;
        if prompt_ids.is_empty() {
            prompt_ids.push(self.tokenizer.bos_token().unwrap_or(TokenId(0)));
        }
        if let Some(driver) = &self.resident_gpu {
            return driver.generate_with_options_callback(
                &self.resident_run_ctx(),
                &prompt_ids,
                opts,
                on_delta,
            );
        }
        let max_tokens = opts.max_tokens.max(1);
        let rep_pen = opts.effective_repetition_penalty();
        let has_stops = !opts.stop_sequences.is_empty();
        let mut emitted_bytes = 0_usize;
        let mut layer_states = self.init_layer_states();

        let t_start = Instant::now();
        let mut pos = 0_usize;
        let mut last_logits = vec![0.0_f32; self.vocab_size];
        for &tok in &prompt_ids {
            last_logits = self.forward_token(tok, pos, &mut layer_states)?;
            pos += 1;
        }

        let eos = self.tokenizer.eos_token();
        let mut generated_tokens = Vec::with_capacity(max_tokens);
        let mut finish_reason = "Length";
        let first_tok = argmax_logits(&last_logits);
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        if first_tok == eos {
            finish_reason = "Eos";
        } else {
            generated_tokens.push(first_tok);
            let mut cur_tok = first_tok;
            let mut stopped = has_stops
                && trim_at_stop_sequence(
                    &self.tokenizer.decode_batch_lossy(&generated_tokens)?,
                    &opts.stop_sequences,
                )
                .is_some();
            if stopped {
                finish_reason = "Stop";
            } else {
                crate::qwen4_resident_wire::emit_decoded_delta(
                    self.tokenizer.as_ref(),
                    &generated_tokens,
                    &mut emitted_bytes,
                    &mut on_delta,
                )?;
            }
            while !stopped && generated_tokens.len() < max_tokens {
                let mut logits = self.forward_token(cur_tok, pos, &mut layer_states)?;
                pos += 1;
                if rep_pen > 1.0 {
                    apply_repetition_penalty(&mut logits, &generated_tokens, rep_pen);
                }
                let next_tok = argmax_logits(&logits);
                if next_tok == eos {
                    finish_reason = "Eos";
                    break;
                }
                generated_tokens.push(next_tok);
                if has_stops
                    && trim_at_stop_sequence(
                        &self.tokenizer.decode_batch_lossy(&generated_tokens)?,
                        &opts.stop_sequences,
                    )
                    .is_some()
                {
                    finish_reason = "Stop";
                    stopped = true;
                } else {
                    crate::qwen4_resident_wire::emit_decoded_delta(
                        self.tokenizer.as_ref(),
                        &generated_tokens,
                        &mut emitted_bytes,
                        &mut on_delta,
                    )?;
                }
                cur_tok = next_tok;
            }
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.0);
        let decode_tokens = generated_tokens.len().saturating_sub(1);
        let decode_tok_s = if decode_tokens > 0 && decode_ms > 0.0 {
            (decode_tokens as f64) / (decode_ms / 1000.0)
        } else if !generated_tokens.is_empty() && total_ms > 0.0 {
            (generated_tokens.len() as f64) / (total_ms / 1000.0)
        } else {
            0.0
        };
        let itl_ms = if decode_tokens > 0 {
            decode_ms / (decode_tokens as f64)
        } else {
            0.0
        };

        let mut text = self.tokenizer.decode_batch_lossy(&generated_tokens)?;
        if has_stops {
            if let Some(trimmed) = trim_at_stop_sequence(&text, &opts.stop_sequences) {
                text = trimmed.to_owned();
                finish_reason = "Stop";
            }
        }
        if let Some(cb) = on_delta {
            if text.len() > emitted_bytes && text.is_char_boundary(emitted_bytes) {
                cb(&text[emitted_bytes..])?;
            }
        }
        Ok(Qwen4GenerateReport {
            prompt_tokens: prompt_ids.len(),
            restored_prefix: 0,
            generated_token_count: generated_tokens.len(),
            generated_tokens,
            text,
            finish_reason,
            load_ms: self.load_ms,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
        })
    }

    fn forward_token(
        &self,
        token: TokenId,
        pos: usize,
        layer_states: &mut [Qwen4LayerRuntimeState],
    ) -> CoreResult<Vec<f32>> {
        Ok(self.forward_token_with_hidden(token, pos, layer_states)?.0)
    }

    pub(crate) fn forward_token_with_hidden(
        &self,
        token: TokenId,
        pos: usize,
        layer_states: &mut [Qwen4LayerRuntimeState],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let base_emb = self.token_embd.lookup_row(&self.reader, token.0)?;
        if base_emb.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "token embedding row length does not match hidden_dim",
            ));
        }

        let legacy_ple_row = match (&self.ple_config, &self.ple_embd) {
            (None, Some(spec)) => Some(spec.lookup_row(&self.reader, token.0)?),
            _ => None,
        };

        let mut streams: Vec<Vec<f32>> = (0..self.hc_streams).map(|_| base_emb.clone()).collect();

        if let Ok(mut sched_guard) = self.expert_scheduler.lock() {
            if let Some(sched) = sched_guard.as_mut() {
                sched.begin_decode_step();
            }
        }

        for (layer_idx, (layer, state)) in
            self.layers.iter().zip(layer_states.iter_mut()).enumerate()
        {
            // 1) Per-Layer Embedding (PLE) residual injection (exact n-gram PLE or synthetic fallback)
            if let (Some(ple_cfg), Some(ple_spec), Some(ple_weights)) =
                (&self.ple_config, &self.ple_embd, &layer.ple)
            {
                let ple_state_slot = match state {
                    Qwen4LayerRuntimeState::DeltaNet { ple_state, .. }
                    | Qwen4LayerRuntimeState::GqaKv { ple_state, .. } => ple_state.as_mut(),
                };
                if let Some(pstate) = ple_state_slot {
                    let rows = compute_ple_ngram_rows(ple_cfg, token.0, &pstate.prev_tokens);
                    let mut emb = Vec::with_capacity(ple_cfg.n_heads * ple_spec.row_elems);
                    for row in rows {
                        let r = ple_spec.lookup_row(&self.reader, row)?;
                        emb.extend_from_slice(&r);
                    }
                    if (self.ple_embd_scale - 1.0_f32).abs() > f32::EPSILON {
                        for v in &mut emb {
                            *v *= self.ple_embd_scale;
                        }
                    }
                    pstate.record_token(token.0, ple_cfg.ngram_size.saturating_sub(1));
                    build_ple(&mut streams, &emb, ple_weights, pstate, self.rms_eps)?;
                }
            } else if let Some(ple) = &legacy_ple_row {
                inject_ple_for_layer(&mut streams, ple, layer_idx, self.main_layers);
            }

            // 2) Hyper-Connection mix -> Attention / Gated DeltaNet -> HC combine
            let (x_attn, attn_inject) = if let Some(hc_attn) = &layer.hc_attn {
                build_hc_mix(&streams, hc_attn, self.rms_eps)?
            } else {
                let h_attn_in = mix_hc_streams(&streams, layer.attn_hc_in.as_deref());
                (
                    rms_norm_f32(&h_attn_in, &layer.attn_norm, self.rms_eps),
                    None,
                )
            };
            let y_attn = match (&layer.mixer, state) {
                (
                    Qwen4MixerWeights::GatedDeltaNet(dn),
                    Qwen4LayerRuntimeState::DeltaNet {
                        state: dn_state,
                        conv_state,
                        ..
                    },
                ) => run_gated_deltanet_layer(
                    dn,
                    &x_attn,
                    dn_state,
                    conv_state.as_mut(),
                    self.rms_eps,
                )?,
                (
                    Qwen4MixerWeights::PartialRopeGqa(gqa),
                    Qwen4LayerRuntimeState::GqaKv {
                        k_cache, v_cache, ..
                    },
                ) => run_partial_rope_gqa_layer(
                    gqa,
                    &x_attn,
                    pos,
                    self.num_q_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.rotary_dim,
                    self.rope_theta,
                    self.rms_eps,
                    k_cache,
                    v_cache,
                )?,
                _ => {
                    return Err(CoreError::InvalidLayout(
                        "mismatched layer mixer and runtime state variant",
                    ));
                }
            };
            if let Some(inj) = &attn_inject {
                build_hc_combine(&mut streams, &y_attn, inj);
            } else {
                scatter_hc_streams(&mut streams, &y_attn, layer.attn_hc_out.as_deref());
            }

            // 3) Hyper-Connection mix -> Sparse Top-K MoE + Shared Expert -> HC combine
            let (x_ffn, ffn_inject) = if let Some(hc_ffn) = &layer.hc_ffn {
                build_hc_mix(&streams, hc_ffn, self.rms_eps)?
            } else {
                let h_ffn_in = mix_hc_streams(&streams, layer.ffn_hc_in.as_deref());
                (rms_norm_f32(&h_ffn_in, &layer.ffn_norm, self.rms_eps), None)
            };
            let next_moe = self.layers.get(layer_idx + 1).map(|l| &l.moe);
            let y_ffn = {
                let mut sched_guard = self.expert_scheduler.lock().map_err(|_| {
                    CoreError::IoError("expert_scheduler mutex poisoned".to_string())
                })?;
                run_moe_layer_streaming_aware(
                    &self.reader,
                    layer_idx,
                    &layer.moe,
                    next_moe,
                    &x_ffn,
                    self.top_k,
                    sched_guard.as_mut(),
                )?
            };
            if let Some(inj) = &ffn_inject {
                build_hc_combine(&mut streams, &y_ffn, inj);
            } else {
                scatter_hc_streams(&mut streams, &y_ffn, layer.ffn_hc_out.as_deref());
            }
        }

        // Collapse 4-stream Hyper-Connection residual via output_hc_module (or legacy fallback)
        if let Some(head_hc) = &self.output_hc_module {
            let (cur, _) = build_hc_mix(&streams, head_hc, self.rms_eps)?;
            let logits = self.compute_logits(&cur)?;
            let mut h_nextn = Vec::with_capacity(self.hc_streams * self.hidden_dim);
            for stream in &streams {
                h_nextn.extend_from_slice(stream);
            }
            Ok((logits, h_nextn))
        } else {
            let collapsed = mix_hc_streams(&streams, self.output_hc.as_deref());
            let normed = rms_norm_f32(&collapsed, &self.output_norm, self.rms_eps);
            let logits = self.compute_logits(&normed)?;
            Ok((logits, collapsed))
        }
    }

    fn compute_logits(&self, hidden: &[f32]) -> CoreResult<Vec<f32>> {
        if let Some(head) = &self.output_head {
            return matvec_quantized(head, hidden);
        }
        // Tied-embedding fallback: stream rows of token_embd.weight without expanding the table.
        let mut logits = vec![0.0_f32; self.vocab_size];
        for (tok_id, slot) in logits.iter_mut().enumerate() {
            let row = self.token_embd.lookup_row(&self.reader, tok_id as u32)?;
            *slot = dot_f32(&row, hidden);
        }
        Ok(logits)
    }
}

#[derive(Clone)]
pub(crate) enum Qwen4LayerRuntimeState {
    DeltaNet {
        state: Vec<f32>,
        conv_state: Option<CausalConv1dState>,
        ple_state: Option<PleState>,
    },
    GqaKv {
        k_cache: Vec<Vec<f32>>,
        v_cache: Vec<Vec<f32>>,
        ple_state: Option<PleState>,
    },
}

fn extract_hc_stream_count(metadata: &std::collections::BTreeMap<String, GgufValue>) -> usize {
    for key in [
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hc.stream_count",
        "qwen4exp.hyper_connection_streams",
        "qwen4exp.num_hc_streams",
    ] {
        if let Some(val) = metadata.get(key) {
            let n = match val {
                GgufValue::U8(v) => usize::from(*v),
                GgufValue::U16(v) => usize::from(*v),
                GgufValue::U32(v) => *v as usize,
                GgufValue::I32(v) if *v > 0 => *v as usize,
                GgufValue::U64(v) => usize::try_from(*v).unwrap_or(0),
                _ => 0,
            };
            if n > 0 && n <= 16 {
                return n;
            }
        }
    }
    4
}

pub(crate) fn read_optional_1d_f32(
    reader: &ShardedGgufReader,
    name: &str,
) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(reader.read_tensor_f32(name)?))
}

#[allow(clippy::too_many_arguments)]
fn load_qwen4_layer(
    reader: &ShardedGgufReader,
    layer_idx: usize,
    hidden_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    ple_config: Option<&PleConfig>,
    memory_mode: Qwen4MemoryMode,
) -> CoreResult<Qwen4LayerWeights> {
    let prefix = format!("blk.{layer_idx}");
    let attn_norm = read_optional_1d_f32(reader, &format!("{prefix}.attn_norm.weight"))?
        .unwrap_or_else(|| vec![1.0_f32; hidden_dim]);
    let ffn_norm = read_optional_1d_f32(reader, &format!("{prefix}.ffn_norm.weight"))?
        .or(read_optional_1d_f32(
            reader,
            &format!("{prefix}.post_attention_norm.weight"),
        )?)
        .unwrap_or_else(|| vec![1.0_f32; hidden_dim]);

    let attn_hc_in = read_optional_1d_f32(reader, &format!("{prefix}.attn_hc_in.weight"))?;
    let attn_hc_out = read_optional_1d_f32(reader, &format!("{prefix}.attn_hc_out.weight"))?;
    let ffn_hc_in = read_optional_1d_f32(reader, &format!("{prefix}.ffn_hc_in.weight"))?;
    let ffn_hc_out = read_optional_1d_f32(reader, &format!("{prefix}.ffn_hc_out.weight"))?;

    let hc_attn = HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_attn")?;
    let hc_ffn = HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_ffn")?;
    let ple = match ple_config {
        Some(cfg) if cfg.is_ple_layer(layer_idx) => {
            PleLayerWeights::try_from_reader(reader, layer_idx, cfg.conv_kernel, cfg.ngram_size)?
        }
        _ => None,
    };

    let is_deltanet = reader
        .tensor_info(&format!("{prefix}.ssm_out.weight"))
        .is_some()
        || reader
            .tensor_info(&format!("{prefix}.attn_qkv_gate.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.attn_qkv.weight"))
            .is_some();

    let mixer = if is_deltanet {
        let (qkv_proj, fused_qkv_gate) = if let Some(m) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_qkv_gate.weight"))?
        {
            (m, true)
        } else if let Some(m) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_qkv.weight"))?
        {
            (m, false)
        } else {
            (
                QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ssm_in.weight"))?,
                false,
            )
        };
        let gate_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_gate.weight"))?;
        let beta_alpha_proj =
            match QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ssm_ba.weight"))?
            {
                Some(m) => Some(m),
                None => QuantizedGgmlMatrix::try_from_reader(
                    reader,
                    &format!("{prefix}.ssm_beta_alpha.weight"),
                )?,
            };
        let alpha_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ssm_alpha.weight"))?;
        let beta_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ssm_beta.weight"))?;
        let conv_name = format!("{prefix}.ssm_conv1d.weight");
        let ssm_conv_kernel = reader
            .tensor_info(&conv_name)
            .and_then(|loc| loc.dims.first().copied())
            .unwrap_or(0);
        let ssm_conv1d = read_optional_1d_f32(reader, &conv_name)?;
        let ssm_a = read_optional_1d_f32(reader, &format!("{prefix}.ssm_a"))?;
        let ssm_dt_bias = read_optional_1d_f32(reader, &format!("{prefix}.ssm_dt.bias"))?;
        let ssm_norm = read_optional_1d_f32(reader, &format!("{prefix}.ssm_norm.weight"))?;
        let ssm_out =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ssm_out.weight"))?;

        let v_total = ssm_out.in_dim;
        let num_v_heads = beta_alpha_proj
            .as_ref()
            .map(|m| (m.out_dim / 2).max(1))
            .or_else(|| alpha_proj.as_ref().map(|m| m.out_dim.max(1)))
            .or_else(|| ssm_a.as_ref().map(|v| v.len().max(1)))
            .unwrap_or(num_q_heads)
            .max(1);
        let v_dim = (v_total / num_v_heads).max(1);
        let qk_total = if fused_qkv_gate {
            qkv_proj.out_dim.saturating_sub(2 * v_total)
        } else {
            qkv_proj.out_dim.saturating_sub(v_total)
        };
        let num_k_heads = if qk_total >= 2 * v_dim && qk_total % (2 * v_dim) == 0 {
            (qk_total / (2 * v_dim)).min(num_v_heads).max(1)
        } else {
            num_kv_heads.min(num_v_heads).max(1)
        };
        let k_dim = if qk_total >= 2 * num_k_heads {
            (qk_total / (2 * num_k_heads)).max(1)
        } else {
            v_dim
        };

        Qwen4MixerWeights::GatedDeltaNet(DeltaNetLayerWeights {
            qkv_proj,
            fused_qkv_gate,
            gate_proj,
            beta_alpha_proj,
            alpha_proj,
            beta_proj,
            ssm_conv1d,
            ssm_conv_kernel,
            ssm_a,
            ssm_dt_bias,
            ssm_norm,
            ssm_out,
            num_k_heads,
            num_v_heads,
            k_dim,
            v_dim,
        })
    } else {
        let q_proj = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_q.weight"))?;
        let k_proj = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_k.weight"))?;
        let v_proj = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_v.weight"))?;
        let o_proj =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_output.weight"))?;
        let gate_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_gate.weight"))?;
        let q_norm = read_optional_1d_f32(reader, &format!("{prefix}.attn_q_norm.weight"))?;
        let k_norm = read_optional_1d_f32(reader, &format!("{prefix}.attn_k_norm.weight"))?;
        let fused_q_gate = q_proj.out_dim == 2 * num_q_heads * head_dim;

        Qwen4MixerWeights::PartialRopeGqa(PartialRopeGqaWeights {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            q_norm,
            k_norm,
            fused_q_gate,
        })
    };

    let router =
        QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ffn_gate_inp.weight"))?;
    let gate_exps = load_moe_slab(
        reader,
        &format!("{prefix}.ffn_gate_exps.weight"),
        memory_mode,
        "qwen4exp layer missing ffn_gate_exps.weight",
    )?;
    let up_exps = load_moe_slab(
        reader,
        &format!("{prefix}.ffn_up_exps.weight"),
        memory_mode,
        "qwen4exp layer missing ffn_up_exps.weight",
    )?;
    let down_exps = load_moe_slab(
        reader,
        &format!("{prefix}.ffn_down_exps.weight"),
        memory_mode,
        "qwen4exp layer missing ffn_down_exps.weight",
    )?;

    let shared_gate =
        QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ffn_gate_shexp.weight"))?;
    let shared_up =
        QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ffn_up_shexp.weight"))?;
    let shared_down =
        QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ffn_down_shexp.weight"))?;
    let shared_gate_inp =
        read_optional_1d_f32(reader, &format!("{prefix}.ffn_gate_inp_shexp.weight"))?;

    Ok(Qwen4LayerWeights {
        attn_norm,
        ffn_norm,
        attn_hc_in,
        attn_hc_out,
        ffn_hc_in,
        ffn_hc_out,
        hc_attn,
        hc_ffn,
        ple,
        mixer,
        moe: Qwen4MoeWeights {
            router,
            gate_exps,
            up_exps,
            down_exps,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
        },
    })
}

fn run_gated_deltanet_layer(
    dn: &DeltaNetLayerWeights,
    x: &[f32],
    state: &mut [f32],
    conv_state: Option<&mut CausalConv1dState>,
    rms_eps: f32,
) -> CoreResult<Vec<f32>> {
    let qkv = matvec_quantized(&dn.qkv_proj, x)?;
    let k_total = dn.num_k_heads * dn.k_dim;
    let v_total = dn.num_v_heads * dn.v_dim;
    let conv_channels = 2 * k_total + v_total;
    if qkv.len() < conv_channels {
        return Err(CoreError::InvalidLayout(
            "Gated DeltaNet qkv projection smaller than required Q+K+V dimensions",
        ));
    }

    let z = if dn.fused_qkv_gate && qkv.len() >= conv_channels + v_total {
        qkv[conv_channels..conv_channels + v_total].to_vec()
    } else if let Some(gp) = &dn.gate_proj {
        matvec_quantized(gp, x)?
    } else {
        vec![0.0_f32; v_total]
    };

    let qkv_conv = match (&dn.ssm_conv1d, conv_state) {
        (Some(conv_w), Some(cs)) => cs.step_and_silu(&qkv[..conv_channels], conv_w)?,
        _ => qkv[..conv_channels].to_vec(),
    };

    let mut q = qkv_conv[..k_total].to_vec();
    let mut k = qkv_conv[k_total..2 * k_total].to_vec();
    let v = &qkv_conv[2 * k_total..conv_channels];

    // L2-normalize Q and K per key head for recurrent stability.
    for kh in 0..dn.num_k_heads {
        let base = kh * dn.k_dim;
        l2_normalize_in_place(&mut q[base..base + dn.k_dim], rms_eps);
        l2_normalize_in_place(&mut k[base..base + dn.k_dim], rms_eps);
    }

    let (alpha_raw, beta): (Vec<f32>, Vec<f32>) = if let Some(ba_proj) = &dn.beta_alpha_proj {
        let ba = matvec_quantized(ba_proj, x)?;
        let n_vh = dn.num_v_heads;
        let b_vec: Vec<f32> = (0..n_vh)
            .map(|vh| sigmoid_f32(ba.get(vh).copied().unwrap_or(0.0)))
            .collect();
        let a_vec: Vec<f32> = (0..n_vh)
            .map(|vh| ba.get(n_vh + vh).copied().unwrap_or(0.0))
            .collect();
        (a_vec, b_vec)
    } else {
        let a_vec: Vec<f32> = match &dn.alpha_proj {
            Some(ap) => matvec_quantized(ap, x)?,
            None => vec![0.0_f32; dn.num_v_heads],
        };
        let b_vec: Vec<f32> = match &dn.beta_proj {
            Some(bp) => matvec_quantized(bp, x)?
                .into_iter()
                .map(sigmoid_f32)
                .collect(),
            None => vec![0.1_f32; dn.num_v_heads],
        };
        (a_vec, b_vec)
    };

    let decay: Vec<f32> = if let Some(ssm_a) = &dn.ssm_a {
        (0..dn.num_v_heads)
            .map(|vh| {
                let a_in = alpha_raw.get(vh).copied().unwrap_or(0.0)
                    + dn.ssm_dt_bias
                        .as_ref()
                        .and_then(|d| d.get(vh).copied())
                        .unwrap_or(0.0);
                let softplus = if a_in > 20.0 {
                    a_in
                } else {
                    (1.0_f32 + a_in.exp()).ln()
                };
                let a_neg = ssm_a.get(vh).copied().unwrap_or(-1.0);
                (softplus * a_neg).exp()
            })
            .collect()
    } else {
        alpha_raw.into_iter().map(sigmoid_f32).collect()
    };

    let y = run_deltanet_recurrence(
        &q,
        &k,
        v,
        &z,
        &decay,
        &beta,
        dn.ssm_norm.as_deref(),
        state,
        dn.num_k_heads,
        dn.num_v_heads,
        dn.k_dim,
        dn.v_dim,
        rms_eps,
    );

    matvec_quantized(&dn.ssm_out, &y)
}

#[allow(clippy::too_many_arguments)]
fn run_partial_rope_gqa_layer(
    gqa: &PartialRopeGqaWeights,
    x: &[f32],
    pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rms_eps: f32,
    k_cache: &mut Vec<Vec<f32>>,
    v_cache: &mut Vec<Vec<f32>>,
) -> CoreResult<Vec<f32>> {
    let q_raw = matvec_quantized(&gqa.q_proj, x)?;
    let q_total = num_q_heads * head_dim;
    let (mut q, fused_gate) = if gqa.fused_q_gate && q_raw.len() == 2 * q_total {
        let mut q_part = vec![0.0_f32; q_total];
        let mut g_part = vec![0.0_f32; q_total];
        for h in 0..num_q_heads {
            let src = h * 2 * head_dim;
            let dst = h * head_dim;
            q_part[dst..dst + head_dim].copy_from_slice(&q_raw[src..src + head_dim]);
            g_part[dst..dst + head_dim].copy_from_slice(&q_raw[src + head_dim..src + 2 * head_dim]);
        }
        (q_part, Some(g_part))
    } else {
        (q_raw, None)
    };

    let mut k = matvec_quantized(&gqa.k_proj, x)?;
    let v = matvec_quantized(&gqa.v_proj, x)?;

    if let Some(qn) = &gqa.q_norm {
        apply_per_head_rmsnorm(&mut q, num_q_heads, head_dim, qn, rms_eps);
    }
    if let Some(kn) = &gqa.k_norm {
        apply_per_head_rmsnorm(&mut k, num_kv_heads, head_dim, kn, rms_eps);
    }

    let q_rot = apply_partial_rope(&q, pos, num_q_heads, head_dim, rotary_dim, rope_theta)?;
    let k_rot = apply_partial_rope(&k, pos, num_kv_heads, head_dim, rotary_dim, rope_theta)?;

    k_cache.push(k_rot);
    v_cache.push(v);

    let seq_len = k_cache.len();
    let group_size = (num_q_heads / num_kv_heads).max(1);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut ctx = vec![0.0_f32; q_total];

    for qh in 0..num_q_heads {
        let kvh = (qh / group_size).min(num_kv_heads.saturating_sub(1));
        let q_head = &q_rot[qh * head_dim..(qh + 1) * head_dim];
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_score = f32::NEG_INFINITY;
        for k_step in k_cache.iter() {
            let k_head = &k_step[kvh * head_dim..(kvh + 1) * head_dim];
            let s = dot_f32(q_head, k_head) * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }
        let mut denom = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            denom += *s;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let dst = &mut ctx[qh * head_dim..(qh + 1) * head_dim];
        for (t, &prob_unnorm) in scores.iter().enumerate() {
            let prob = prob_unnorm * inv_denom;
            let v_head = &v_cache[t][kvh * head_dim..(kvh + 1) * head_dim];
            for (o, &vv) in dst.iter_mut().zip(v_head.iter()) {
                *o = prob.mul_add(vv, *o);
            }
        }
    }

    let gate = match fused_gate {
        Some(g) => Some(g),
        None => match &gqa.gate_proj {
            Some(gp) => Some(matvec_quantized(gp, x)?),
            None => None,
        },
    };
    if let Some(g_vec) = gate {
        for (c, &gv) in ctx.iter_mut().zip(g_vec.iter()) {
            *c *= sigmoid_f32(gv);
        }
    }

    matvec_quantized(&gqa.o_proj, &ctx)
}

pub(crate) fn rms_norm_f32(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv_rms * weight.get(i).copied().unwrap_or(1.0))
        .collect()
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f32, |acc, (&x, &y)| x.mul_add(y, acc))
}

pub(crate) fn argmax_logits(logits: &[f32]) -> TokenId {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    TokenId(best_idx as u32)
}

#[cfg(test)]
#[path = "qwen4_gguf_tests.rs"]
pub(crate) mod tests;
