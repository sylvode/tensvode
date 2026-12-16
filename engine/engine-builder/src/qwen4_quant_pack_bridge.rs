//! Compact GGML quantized 2D/3D weight containers, streaming embedding row lookup,
//! and backend-dispatched quantized GEMV / Top-K MoE matvec bridge for `Qwen4ExpGgufEngine`.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_NL, ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};

use crate::qwen4_math::{HcModuleWeights, PleLayerWeights};

use super::Qwen4MoeSlabStorage;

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
    pub(super) tensor_name: String,
    pub(super) ggml_type: u32,
    pub(super) vocab_size: usize,
    pub(crate) row_elems: usize,
    pub(super) row_bytes: usize,
}

impl StreamingEmbeddingSpec {
    pub(super) fn from_reader(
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
    pub(super) gate_exps: Qwen4MoeSlabStorage,
    pub(super) up_exps: Qwen4MoeSlabStorage,
    pub(super) down_exps: Qwen4MoeSlabStorage,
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
    pub(super) attn_hc_in: Option<Vec<f32>>,
    pub(super) attn_hc_out: Option<Vec<f32>>,
    pub(super) ffn_hc_in: Option<Vec<f32>>,
    pub(super) ffn_hc_out: Option<Vec<f32>>,
    pub(crate) hc_attn: Option<HcModuleWeights>,
    pub(crate) hc_ffn: Option<HcModuleWeights>,
    pub(crate) ple: Option<PleLayerWeights>,
    pub(crate) mixer: Qwen4MixerWeights,
    pub(crate) moe: Qwen4MoeWeights,
    pub(crate) dense_ffn: Option<Qwen4DenseFfnWeights>,
}
