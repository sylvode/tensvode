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
    ResidentBuildParams, ResidentQwen4MetalDriver, ResidentRunContext, driver_is_qwen35_dense,
    try_build_resident_gpu_driver,
};

use crate::qwen4_expert_les::ExpertScheduler;

#[path = "qwen4_budget.rs"]
mod qwen4_budget;
pub(crate) use qwen4_budget::moe_single_expert_matvec_into;
pub use qwen4_budget::{
    Qwen4MemoryMode, Qwen4MoeLayerTrace, StreamingMoeSlabRef, moe_top_k_matvec_streaming,
    moe_top_k_matvec_streaming_into,
};
use qwen4_budget::{
    Qwen4MoeSlabStorage, build_default_streaming_scheduler, compute_engine_memory_footprint,
    compute_model_fingerprint, load_moe_slab, run_moe_layer_streaming_aware_masked,
};

/// Fast header-only probe returning `true` iff `path` is a valid single or sharded GGUF
/// artifact with `general.architecture` in `{"qwen4exp", "qwen35", "qwen35moe"}`.
#[must_use]
pub fn is_qwen4exp_gguf(path: &Path) -> bool {
    let Ok(reader) = ShardedGgufReader::open(path) else {
        return false;
    };
    matches!(
        reader.metadata().get("general.architecture"),
        Some(GgufValue::Str(arch))
            if matches!(arch.as_str(), "qwen4exp" | "qwen35" | "qwen35moe")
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
    MoeOnlyBypass,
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
    pub(crate) fn empty_dense_placeholder() -> Self {
        let empty_mat = QuantizedGgmlMatrix {
            in_dim: 0,
            out_dim: 0,
            ggml_type: tensvode_loader_gguf::GGML_TYPE_F32,
            raw_bytes: Vec::new(),
        };
        let empty_slab = || {
            Qwen4MoeSlabStorage::Resident(QuantizedGgmlMoeSlab {
                in_dim: 0,
                out_dim: 0,
                num_experts: 0,
                ggml_type: tensvode_loader_gguf::GGML_TYPE_F32,
                raw_bytes: Vec::new(),
            })
        };
        Self {
            router: empty_mat,
            gate_exps: empty_slab(),
            up_exps: empty_slab(),
            down_exps: empty_slab(),
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_gate_inp: None,
        }
    }
}

/// Dense SwiGLU FFN weights (`ffn_gate`, `ffn_up`, `ffn_down`) used by dense `qwen35` layers.
#[derive(Clone, Debug)]
pub(crate) struct Qwen4DenseFfnWeights {
    pub(crate) gate_proj: QuantizedGgmlMatrix,
    pub(crate) up_proj: QuantizedGgmlMatrix,
    pub(crate) down_proj: QuantizedGgmlMatrix,
}

#[derive(Clone, Debug)]
pub(crate) struct Qwen4LayerWeights {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) ffn_norm: Vec<f32>,
    attn_hc_in: Option<Vec<f32>>,
    attn_hc_out: Option<Vec<f32>>,
    ffn_hc_in: Option<Vec<f32>>,
    ffn_hc_out: Option<Vec<f32>>,
    pub(crate) hc_attn: Option<HcModuleWeights>,
    pub(crate) hc_ffn: Option<HcModuleWeights>,
    pub(crate) ple: Option<PleLayerWeights>,
    pub(crate) mixer: Qwen4MixerWeights,
    pub(crate) moe: Qwen4MoeWeights,
    pub(crate) dense_ffn: Option<Qwen4DenseFfnWeights>,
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
    rope_neox: bool,
    deltanet_silu_gate: bool,
    deltanet_grouped_k_heads: bool,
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
    strict_shared: bool,
    degraded_warnings: Vec<String>,
    expert_mask: Option<crate::qwen4_surgery::ExpertLayerMask>,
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
        if !matches!(
            hyperparams.architecture.as_str(),
            "qwen4exp" | "qwen35" | "qwen35moe"
        ) {
            return Err(CoreError::Config(
                "Qwen4ExpGgufEngine requires general.architecture in {\"qwen4exp\", \"qwen35\", \"qwen35moe\"}",
            ));
        }
        let is_qwen35 = matches!(hyperparams.architecture.as_str(), "qwen35" | "qwen35moe");
        let rope_neox = is_qwen35;
        let deltanet_silu_gate = is_qwen35;
        // GGUF Qwen3.5 GDN tensors are stored in `ggml_repeat` modulo order (`kh = vh % n_k_heads`).
        let deltanet_grouped_k_heads = false;

        let vocab_size = hyperparams.vocab_size.ok_or(CoreError::Config(
            "unable to determine vocab_size from qwen4exp GGUF metadata",
        ))?;
        let hidden_dim = hyperparams.embedding_length;
        let nextn = hyperparams.nextn_predict_layers.unwrap_or(0);
        let main_layers = hyperparams.block_count.saturating_sub(nextn).max(1);
        let hc_streams = derive_hc_stream_count(&reader, hidden_dim);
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

        let mut degraded_warnings = Vec::new();
        let ple_row_elems = ple_embd.as_ref().map_or(0, |spec| spec.row_elems);
        if ple_config.is_some() && ple_embd.is_none() {
            degraded_warnings.push(
                "degraded_ple: qwen4exp.ple.* declared in metadata but per_layer_token_embd.weight is missing"
                    .to_string(),
            );
        }
        let mut layers = Vec::with_capacity(main_layers);
        for layer_idx in 0..main_layers {
            layers.push(load_qwen4_layer(
                &reader,
                layer_idx,
                hidden_dim,
                hc_streams,
                num_q_heads,
                num_kv_heads,
                head_dim,
                ple_config.as_ref(),
                ple_row_elems,
                memory_mode,
                &mut degraded_warnings,
            )?);
        }

        let output_hc = read_optional_1d_f32(&reader, "output_hc.weight")?;
        let mut output_hc_module = HcModuleWeights::try_from_reader_head(&reader)?;
        let output_norm = read_optional_1d_f32(&reader, "output_norm.weight")?
            .unwrap_or_else(|| vec![1.0_f32; hidden_dim]);
        let mut output_head = QuantizedGgmlMatrix::try_from_reader(&reader, "output.weight")?;
        if output_head.is_none() && hyperparams.architecture == "qwen35" {
            output_head = QuantizedGgmlMatrix::try_from_reader(&reader, "token_embd.weight")?;
        }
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
            &output_norm,
            rope_neox,
            deltanet_silu_gate,
            deltanet_grouped_k_heads,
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
            rope_neox,
            deltanet_silu_gate,
            deltanet_grouped_k_heads,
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
            strict_shared: false,
            degraded_warnings,
            expert_mask: None,
            model_fingerprint,
            expert_scheduler: Mutex::new(expert_scheduler),
            load_ms,
        })
    }

    /// Strict fail-closed loader (`A1.10`, `A2.08`, `TV-13`): runs [`crate::qwen4_surgery::preflight_qwen4_gguf_strict`],
    /// requires explicit `expert_count`, `expert_used_count`, real tokenizer, complete shared expert
    /// branch (`ffn_gate_inp_shexp` length == `H`), complete PLE tensors when PLE is declared,
    /// real `hc_streams`, and strict MTP verification when `nextn_predict_layers > 0`.
    pub fn open_with_mode_strict(path: &Path, memory_mode: Qwen4MemoryMode) -> CoreResult<Self> {
        Self::open_with_mode_strict_inner(path, memory_mode, true)
    }

    /// Strict fail-closed CPU loader that retains all host layer weights and never moves them
    /// into a GPU-resident session, enabling stateful CPU evaluation, masking, and layer tracing
    /// even on Metal/CUDA hosts (`TV-03`, `TV-04`, `TV-18`).
    pub fn open_with_mode_strict_cpu(
        path: &Path,
        memory_mode: Qwen4MemoryMode,
    ) -> CoreResult<Self> {
        Self::open_with_mode_strict_inner(path, memory_mode, false)
    }

    fn open_with_mode_strict_inner(
        path: &Path,
        memory_mode: Qwen4MemoryMode,
        allow_resident_gpu: bool,
    ) -> CoreResult<Self> {
        let t_load = Instant::now();
        let preflight = crate::qwen4_surgery::preflight_qwen4_gguf_strict(path)?;
        let open_path = crate::qwen4_surgery::resolve_sharded_gguf_path(path);
        let reader = ShardedGgufReader::open(&open_path)?;
        let hyperparams = reader.extract_model_hyperparams()?;
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(reader.extract_embedded_tokenizer()?);

        let token_embd = StreamingEmbeddingSpec::from_reader(
            &reader,
            "token_embd.weight",
            preflight.vocab_size,
        )?
        .ok_or(CoreError::ArtifactCorrupted(
            "strict qwen4exp GGUF missing token_embd.weight",
        ))?;
        let ple_embd =
            StreamingEmbeddingSpec::from_reader(&reader, "per_layer_token_embd.weight", 0)?;
        let ple_row_elems = ple_embd.as_ref().map_or(0, |spec| spec.row_elems);
        let ple_config = PleConfig::from_metadata(reader.metadata(), ple_row_elems);
        let ple_embd_scale = read_optional_1d_f32(&reader, "per_layer_token_embd.scale")?
            .and_then(|v| v.first().copied())
            .unwrap_or(1.0_f32);

        let mut degraded_warnings = Vec::new();
        let mut layers = Vec::with_capacity(preflight.main_layers);
        for layer_idx in 0..preflight.main_layers {
            layers.push(load_qwen4_layer_checked(
                &reader,
                layer_idx,
                preflight.hidden_dim,
                preflight.components.hc_streams,
                hyperparams.head_count,
                hyperparams.head_count_kv,
                hyperparams.head_dim,
                ple_config.as_ref(),
                ple_row_elems,
                memory_mode,
                true,
                &mut degraded_warnings,
            )?);
        }

        let output_hc = read_optional_1d_f32(&reader, "output_hc.weight")?;
        let mut output_hc_module = HcModuleWeights::try_from_reader_head(&reader)?;
        let output_norm = match read_optional_1d_f32(&reader, "output_norm.weight")? {
            Some(v) => v,
            None if output_hc_module.is_some() => vec![1.0_f32; preflight.hidden_dim],
            None => {
                return Err(CoreError::ArtifactCorrupted(
                    "strict qwen4exp GGUF missing output_norm.weight or output_hc_norm.weight",
                ));
            }
        };
        let mut output_head = QuantizedGgmlMatrix::try_from_reader(&reader, "output.weight")?;
        if output_head.is_none() && hyperparams.architecture == "qwen35" {
            output_head = QuantizedGgmlMatrix::try_from_reader(&reader, "token_embd.weight")?;
        }
        let mtp_predictor = if preflight.nextn_predict_layers > 0 {
            Some(Qwen4NativeMtpPredictor::try_from_reader_strict(
                &reader,
                preflight.main_layers,
                preflight.hidden_dim,
                preflight.expert_count,
                preflight.expert_used_count,
            )?)
        } else {
            None
        };

        let rotary_dim = hyperparams
            .rope_dimension_count
            .unwrap_or(hyperparams.head_dim / 4)
            .clamp(2, hyperparams.head_dim.max(2))
            & !1;
        let resident_params = ResidentBuildParams::from_hyperparams(
            &hyperparams,
            memory_mode,
            preflight.vocab_size,
            preflight.components.hc_streams,
            rotary_dim,
            preflight.expert_used_count,
            ple_embd.as_ref(),
            ple_config.as_ref(),
            &output_norm,
            false,
            false,
            false,
        );
        let resident_gpu = if allow_resident_gpu {
            try_build_resident_gpu_driver(
                &resident_params,
                &mut layers,
                &mut output_hc_module,
                &mut output_head,
            )?
        } else {
            None
        };
        let model_fingerprint = compute_model_fingerprint(
            &reader,
            &hyperparams.architecture,
            preflight.main_layers,
            preflight.vocab_size,
        );
        let expert_scheduler =
            build_default_streaming_scheduler(memory_mode, model_fingerprint, &layers)?;

        let num_q_heads = hyperparams.head_count;
        let num_kv_heads = hyperparams.head_count_kv;
        let head_dim = hyperparams.head_dim;
        let rope_theta = hyperparams.rope_freq_base;
        let rms_eps = hyperparams.rms_norm_eps;
        Ok(Self {
            reader,
            hyperparams,
            tokenizer,
            vocab_size: preflight.vocab_size,
            hidden_dim: preflight.hidden_dim,
            main_layers: preflight.main_layers,
            hc_streams: preflight.components.hc_streams,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            rope_neox: false,
            deltanet_silu_gate: false,
            deltanet_grouped_k_heads: false,
            rms_eps,
            top_k: preflight.expert_used_count,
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
            strict_shared: true,
            degraded_warnings,
            expert_mask: None,
            model_fingerprint,
            expert_scheduler: Mutex::new(expert_scheduler),
            load_ms: t_load.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Returns any explicit degradation notices recorded during non-strict loading (`TV-13`).
    #[must_use]
    pub fn degraded_warnings(&self) -> &[String] {
        &self.degraded_warnings
    }

    /// Creates a persistent stateful CPU evaluation session preserving KV cache, Gated DeltaNet
    /// recurrent + conv1d states, and PLE rolling history across tokens (`TV-03`, `TV-04`).
    ///
    /// Fails closed with `CoreError::Unsupported` when host layers were moved into a GPU-resident
    /// session (`TV-18`) rather than silently running 0 layers.
    pub fn new_stateful_cpu_session(&self) -> CoreResult<Qwen4CpuEvalSession<'_>> {
        Qwen4CpuEvalSession::new(self)
    }

    /// Configures optional pre-selection logical expert masking (`A1.10`).
    pub fn set_expert_mask(&mut self, mask: Option<crate::qwen4_surgery::ExpertLayerMask>) {
        self.expert_mask = mask;
    }

    #[must_use]
    pub fn expert_mask(&self) -> Option<&crate::qwen4_surgery::ExpertLayerMask> {
        self.expert_mask.as_ref()
    }

    #[must_use]
    pub const fn hc_streams(&self) -> usize {
        self.hc_streams
    }

    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub(crate) fn compute_logits_pub(&self, hidden: &[f32]) -> CoreResult<Vec<f32>> {
        self.compute_logits(hidden)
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
            if let Some(dense) = &layer.dense_ffn {
                extra_resident = extra_resident
                    .saturating_add(dense.gate_proj.raw_bytes.len())
                    .saturating_add(dense.up_proj.raw_bytes.len())
                    .saturating_add(dense.down_proj.raw_bytes.len());
            }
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

    /// Returns `true` when this engine executes a dense-FFN Qwen3.5 (`arch == "qwen35"`) model.
    #[must_use]
    pub fn is_qwen35_dense(&self) -> bool {
        self.hyperparams.architecture == "qwen35"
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
            model_fingerprint: self.model_fingerprint,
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

    /// Returns the exact BPE token count for `prompt` using the loaded GGUF tokenizer.
    #[must_use]
    pub fn count_prompt_tokens(&self, prompt: &str) -> Option<usize> {
        self.encode_prompt_tokens(prompt)
            .ok()
            .map(|t| t.len().max(1))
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
                    Qwen4MixerWeights::PartialRopeGqa(_) | Qwen4MixerWeights::MoeOnlyBypass => {
                        Qwen4LayerRuntimeState::GqaKv {
                            k_cache: Vec::new(),
                            v_cache: Vec::new(),
                            ple_state,
                        }
                    }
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
            if driver_is_qwen35_dense(driver) {
                return Err(CoreError::Unsupported(
                    "concurrent multi-slot batching is not supported for dense qwen35 sessions",
                ));
            }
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
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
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
                if opts.is_cancelled() {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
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
        let out = self.forward_token_compose_hidden(token, pos, layer_states, true)?;
        let logits = out.logits.unwrap_or_default();
        if self.output_hc_module.is_some() {
            Ok((logits, out.hc_streams_raw))
        } else {
            Ok((logits, out.post_mix_norm))
        }
    }

    /// Executes one token forward pass capturing per-layer MoE routing IDs, weights, expert
    /// output L2 norms, router margin gap, and layer outputs (`A1.10`, `A2.02`).
    pub(crate) fn forward_token_with_layer_traces(
        &self,
        token: TokenId,
        pos: usize,
        layer_states: &mut [Qwen4LayerRuntimeState],
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<Qwen4MoeLayerTrace>)> {
        let mut traces = Vec::with_capacity(self.layers.len());
        let out = self.forward_token_compose_hidden_traced(
            token,
            pos,
            layer_states,
            true,
            Some(&mut traces),
        )?;
        let logits = out.logits.unwrap_or_default();
        let hidden = if self.output_hc_module.is_some() {
            out.hc_streams_raw
        } else {
            out.post_mix_norm
        };
        Ok((logits, hidden, traces))
    }

    /// Unified composition forward step exposing `[H]` `epilogue.post_mix_norm`, `[hc*H]`
    /// `epilogue.hc_streams_raw`, and optional LM-head `logits` (skipping LM-head GEMV when
    /// `!compute_logits`, `C21`/`F26`).
    pub(crate) fn forward_token_compose_hidden(
        &self,
        token: TokenId,
        pos: usize,
        layer_states: &mut [Qwen4LayerRuntimeState],
        compute_logits: bool,
    ) -> CoreResult<Qwen4ComposeHiddenOutput> {
        self.forward_token_compose_hidden_traced(token, pos, layer_states, compute_logits, None)
    }

    pub(crate) fn forward_token_compose_hidden_traced(
        &self,
        token: TokenId,
        pos: usize,
        layer_states: &mut [Qwen4LayerRuntimeState],
        compute_logits: bool,
        mut layer_traces: Option<&mut Vec<Qwen4MoeLayerTrace>>,
    ) -> CoreResult<Qwen4ComposeHiddenOutput> {
        if self.is_resident_gpu_active()
            || self.layers.is_empty()
            || self.layers.len() != self.main_layers
        {
            return Err(CoreError::Unsupported(
                "Qwen4 host CPU forward/compose/trace unavailable when host layers were moved to GPU-resident session (open with open_with_mode_strict_cpu, TV_QWEN4_CPU_REF=1, or StreamingExperts32Gb)",
            ));
        }
        if layer_states.len() != self.layers.len() {
            return Err(CoreError::InvalidLayout(
                "Qwen4 layer_states length does not match loaded main_layers",
            ));
        }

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
            if self.strict_shared
                && self
                    .ple_config
                    .as_ref()
                    .is_some_and(|cfg| cfg.is_ple_layer(layer_idx))
                && (self.ple_embd.is_none() || layer.ple.is_none())
            {
                return Err(CoreError::compose(
                    tensvode_core_error::ComposeDiagnostic::new(
                        tensvode_core_error::ComposeErrorCode::WeightDigest,
                        "",
                        Some(format!("blk.{layer_idx}")),
                        Some(format!("blk.{layer_idx}.ple_key.weight")),
                        "loaded PLE weights and per_layer_token_embd.weight for declared PLE layer",
                        "missing PLE weights at strict inference time",
                        "ensure strict preflight validates all required PLE tensors",
                    ),
                ));
            }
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
                    self.deltanet_silu_gate,
                    self.deltanet_grouped_k_heads,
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
                    self.rope_neox,
                    self.rms_eps,
                    k_cache,
                    v_cache,
                )?,
                (Qwen4MixerWeights::MoeOnlyBypass, _) => vec![0.0_f32; self.hidden_dim],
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
            let allowed_ids = self
                .expert_mask
                .as_ref()
                .and_then(|m| m.allowed_for_layer(layer_idx));
            let mut single_trace = Qwen4MoeLayerTrace {
                layer_idx,
                selected_expert_ids: Vec::new(),
                selected_expert_weights: Vec::new(),
                expert_output_l2_norms: Vec::new(),
                router_margin_gap: 0.0,
                layer_output: Vec::new(),
                layer_hidden_norm: 0.0,
            };
            let capture_trace = layer_traces.is_some();
            let y_ffn = if let Some(dense) = &layer.dense_ffn {
                run_dense_swiglu_ffn(
                    dense,
                    &x_ffn,
                    layer_idx,
                    capture_trace.then_some(&mut single_trace),
                )?
            } else {
                let next_moe = self
                    .layers
                    .get(layer_idx + 1)
                    .filter(|l| l.dense_ffn.is_none())
                    .map(|l| &l.moe);
                let mut sched_guard = self.expert_scheduler.lock().map_err(|_| {
                    CoreError::IoError("expert_scheduler mutex poisoned".to_string())
                })?;
                run_moe_layer_streaming_aware_masked(
                    &self.reader,
                    layer_idx,
                    &layer.moe,
                    next_moe,
                    &x_ffn,
                    self.top_k,
                    sched_guard.as_mut(),
                    allowed_ids,
                    self.strict_shared,
                    capture_trace.then_some(&mut single_trace),
                )?
            };
            if let Some(inj) = &ffn_inject {
                build_hc_combine(&mut streams, &y_ffn, inj);
            } else {
                scatter_hc_streams(&mut streams, &y_ffn, layer.ffn_hc_out.as_deref());
            }
            if let Some(traces) = layer_traces.as_deref_mut() {
                let post_layer = mix_hc_streams(&streams, None);
                single_trace.layer_hidden_norm =
                    post_layer.iter().map(|&v| v * v).sum::<f32>().sqrt();
                traces.push(single_trace);
            }
        }

        let mut hc_streams_raw = Vec::with_capacity(self.hc_streams * self.hidden_dim);
        for stream in &streams {
            hc_streams_raw.extend_from_slice(stream);
        }
        // Unified [H] post-mix normalized hidden state across BOTH branches (`F26` fix!)
        let post_mix_norm = if let Some(head_hc) = &self.output_hc_module {
            let (cur, _) = build_hc_mix(&streams, head_hc, self.rms_eps)?;
            cur
        } else {
            let collapsed = mix_hc_streams(&streams, self.output_hc.as_deref());
            rms_norm_f32(&collapsed, &self.output_norm, self.rms_eps)
        };
        let (logits, lm_head_gemv_calls) = if compute_logits {
            (Some(self.compute_logits(&post_mix_norm)?), 1_u64)
        } else {
            (None, 0_u64)
        };
        Ok(Qwen4ComposeHiddenOutput {
            post_mix_norm,
            hc_streams_raw,
            logits,
            lm_head_gemv_calls,
        })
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

#[path = "qwen4_gguf_state.rs"]
mod qwen4_gguf_state;
pub(crate) use qwen4_gguf_state::*;
pub use qwen4_gguf_state::{
    Qwen4ComposeHiddenOutput, Qwen4CpuEvalSession, Qwen4ObservedLayerRoute, Qwen4ObservedStep,
};

#[cfg(test)]
#[path = "qwen4_gguf_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "qwen35_dense_tests.rs"]
mod qwen35_dense_tests;
