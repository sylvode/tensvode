//! Full GPU-resident NVIDIA CUDA wiring layer connecting `Qwen4ExpGgufEngine`
//! to `tensvode_cuda_core::CudaResidentQwen4Session` (SM70 V100..SM120 Blackwell).
//!
//! Moves all 40 decoder layers' quantized weights & 128-expert slabs directly into GPU VRAM
//! without retaining duplicate host copies, streams `token_embd` & Layer-1 PLE rows on demand,
//! and executes every token through all 40 layers + GPU Argmax in a single CUDA stream.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_cuda_core::{
    CudaBackendHandle, CudaQwen4AttnUpload, CudaQwen4Config, CudaQwen4DeltaNetUpload,
    CudaQwen4ExpertSlabUpload, CudaQwen4FullAttnUpload, CudaQwen4HcUpload, CudaQwen4LayerUpload,
    CudaQwen4MatrixUpload, CudaQwen4ModelUpload, CudaQwen4MoeUpload, CudaQwen4PleUpload,
    CudaQwen4PrefixSnapshot, CudaResidentQwen4Session, qwen4_cuda_block_layout,
};
use tensvode_loader_gguf::{
    GGML_TYPE_F32, ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};

use crate::qwen4_agent_cache::{
    MIN_PREFIX_MATCH_LEN, PREFILL_CANCEL_CHUNK, Qwen4GenerateOptions,
    apply_presence_frequency_penalties, apply_repetition_penalty, prefix_cache_enabled,
    sample_token_with_top_p_min_p, trim_at_stop_sequence,
};
use crate::qwen4_gguf::{
    QuantizedGgmlMatrix, QuantizedGgmlMoeSlab, Qwen4GenerateReport, Qwen4LayerWeights,
    Qwen4MemoryMode, Qwen4MixerWeights,
};
use crate::qwen4_math::{HcModuleWeights, PleLayerWeights, compute_ple_ngram_rows};
use crate::qwen4_prefix_cache::{
    BoundedPrefixLruCache, PrefixSnapshotHandle, collect_pinned_prefix_boundaries,
    default_model_context_digest, prune_pinned_boundaries, resolve_prefix_cache_scope,
    resolve_shared_prefix_hint_boundary, strict_serve_isolation_enabled,
};
use crate::qwen4_resident_wire::{
    DeltaCallback, ResidentBuildParams, ResidentRunContext, emit_decoded_delta,
};

const TOKEN_EMBD_TENSOR_NAME: &str = "token_embd.weight";
const PLE_EMBD_TENSOR_NAME: &str = "per_layer_token_embd.weight";
const TOKEN_EMBD_CACHE_CAP: usize = 16_384;
const PLE_ROW_CACHE_CAP: usize = 65_536;

#[derive(Clone, Copy)]
struct EmbeddingLayout {
    ggml_type: u32,
    vocab_size: usize,
    row_elems: usize,
    row_bytes: usize,
}

impl PrefixSnapshotHandle for CudaQwen4PrefixSnapshot {
    fn approx_bytes(&self) -> usize {
        self.approx_bytes()
    }

    fn zeroize_snapshot(&mut self) {
        self.zeroize_now();
    }
}

/// Probed NVIDIA CUDA device SM architecture and effective TP degree (`TV-29`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbedCudaResidentMeta {
    pub sm_major: u8,
    pub sm_minor: u8,
    pub effective_tp_size: u16,
}

impl ProbedCudaResidentMeta {
    #[must_use]
    pub(crate) const fn new(sm_major: u8, sm_minor: u8, effective_tp_size: u16) -> Self {
        Self {
            sm_major,
            sm_minor,
            effective_tp_size: if effective_tp_size == 0 {
                1
            } else {
                effective_tp_size
            },
        }
    }

    #[must_use]
    pub(crate) const fn sm_arch(self) -> u16 {
        (self.sm_major as u16) * 10 + (self.sm_minor as u16)
    }

    #[must_use]
    pub(crate) const fn to_resident_backend_kind(self) -> tensvode_model_ir::ResidentGpuBackend {
        tensvode_model_ir::ResidentGpuBackend::Cuda {
            sm: self.sm_arch(),
            tp: self.effective_tp_size,
        }
    }
}

struct CudaQwen4State {
    session: CudaResidentQwen4Session,
    prev_tokens: Vec<u32>,
    prefix_cache: BoundedPrefixLruCache<CudaQwen4PrefixSnapshot>,
    token_embd_layout: Option<EmbeddingLayout>,
    ple_embd_layout: Option<EmbeddingLayout>,
    token_embd_cache: HashMap<u32, Vec<f32>>,
    ple_row_cache: HashMap<u32, Vec<f32>>,
    raw_row_scratch: Vec<u8>,
    emb_scratch: Vec<f32>,
    ple_scratch: Vec<f32>,
}

/// GPU-resident single-stream CUDA driver wrapping `CudaResidentQwen4Session`.
pub(crate) struct ResidentQwen4CudaDriver {
    state: Mutex<CudaQwen4State>,
    resident_bytes: usize,
    max_seq_len: usize,
    probed_meta: ProbedCudaResidentMeta,
}

impl std::fmt::Debug for ResidentQwen4CudaDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResidentQwen4CudaDriver")
            .field("resident_bytes", &self.resident_bytes)
            .field("max_seq_len", &self.max_seq_len)
            .field("probed_meta", &self.probed_meta)
            .finish()
    }
}

fn matrix_compatible(
    mat: &QuantizedGgmlMatrix,
    expected_rows: usize,
    expected_cols: usize,
) -> bool {
    if mat.out_dim != expected_rows || mat.in_dim != expected_cols {
        return false;
    }
    let Some((be, bb)) = qwen4_cuda_block_layout(mat.ggml_type) else {
        return false;
    };
    mat.in_dim > 0
        && mat.in_dim % be == 0
        && (mat.in_dim / be)
            .saturating_mul(bb)
            .saturating_mul(mat.out_dim)
            == mat.raw_bytes.len()
}

fn slab_compatible(
    slab: &QuantizedGgmlMoeSlab,
    expected_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
) -> bool {
    if slab.num_experts != expected_experts
        || slab.out_dim != expected_rows
        || slab.in_dim != expected_cols
    {
        return false;
    }
    let Some((be, bb)) = qwen4_cuda_block_layout(slab.ggml_type) else {
        return false;
    };
    slab.in_dim > 0
        && slab.in_dim % be == 0
        && (slab.in_dim / be)
            .saturating_mul(bb)
            .saturating_mul(slab.out_dim)
            .saturating_mul(slab.num_experts)
            == slab.raw_bytes.len()
}

fn hc_compatible(
    hc: &HcModuleWeights,
    hc_dim: usize,
    hc_low_rank: usize,
    inject_rows: usize,
) -> bool {
    if hc.norm.len() != hc_dim || !matrix_compatible(&hc.up, hc_dim, hc_low_rank) {
        return false;
    }
    if inject_rows == 0 {
        if let Some(d) = &hc.down {
            return matrix_compatible(d, hc_low_rank, hc_dim);
        }
        if let Some(di) = &hc.down_inject {
            return matrix_compatible(di, hc_low_rank, hc_dim);
        }
        return false;
    }
    if let Some(di) = &hc.down_inject {
        return matrix_compatible(di, hc_low_rank + inject_rows, hc_dim);
    }
    if let (Some(d), Some(inj)) = (&hc.down, &hc.inject) {
        return matrix_compatible(d, hc_low_rank, hc_dim)
            && matrix_compatible(inj, inject_rows, hc_dim);
    }
    false
}

fn matrix_to_f32_vec(mat: QuantizedGgmlMatrix) -> CoreResult<Vec<f32>> {
    if mat.ggml_type == GGML_TYPE_F32 {
        return Ok(mat
            .raw_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect());
    }
    let row_bytes = ggml_tensor_byte_len(mat.ggml_type, mat.in_dim)?;
    let mut out = Vec::with_capacity(mat.out_dim * mat.in_dim);
    for r in 0..mat.out_dim {
        let slice = &mat.raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        out.extend_from_slice(&decode_ggml_bytes_to_f32(mat.ggml_type, slice, mat.in_dim)?);
    }
    Ok(out)
}

fn matrix_to_upload(mat: QuantizedGgmlMatrix) -> CudaQwen4MatrixUpload {
    CudaQwen4MatrixUpload {
        ggml_type: mat.ggml_type,
        rows: mat.out_dim,
        cols: mat.in_dim,
        raw_bytes: mat.raw_bytes,
    }
}

fn concat_matrices(
    a: QuantizedGgmlMatrix,
    b: QuantizedGgmlMatrix,
) -> CoreResult<CudaQwen4MatrixUpload> {
    let rows = a.out_dim + b.out_dim;
    let cols = a.in_dim;
    if a.ggml_type == b.ggml_type {
        let mut raw = a.raw_bytes;
        raw.extend_from_slice(&b.raw_bytes);
        return Ok(CudaQwen4MatrixUpload {
            ggml_type: a.ggml_type,
            rows,
            cols,
            raw_bytes: raw,
        });
    }
    let mut raw = Vec::with_capacity(rows * cols * 4);
    for m in [a, b] {
        for v in matrix_to_f32_vec(m)? {
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(CudaQwen4MatrixUpload {
        ggml_type: GGML_TYPE_F32,
        rows,
        cols,
        raw_bytes: raw,
    })
}

fn convert_hc(hc: HcModuleWeights, inject_rows: usize) -> CoreResult<CudaQwen4HcUpload> {
    let down_inject = if inject_rows == 0 {
        let m = hc
            .down
            .or(hc.down_inject)
            .ok_or(CoreError::InvalidLayout("output_hc missing down"))?;
        matrix_to_upload(m)
    } else if let Some(di) = hc.down_inject {
        matrix_to_upload(di)
    } else {
        let d = hc.down.ok_or(CoreError::InvalidLayout("hc missing down"))?;
        let inj = hc
            .inject
            .ok_or(CoreError::InvalidLayout("hc missing inject"))?;
        concat_matrices(d, inj)?
    };
    Ok(CudaQwen4HcUpload {
        norm: hc.norm,
        down_inject,
        up: matrix_to_upload(hc.up),
    })
}

fn convert_ple(ple: PleLayerWeights) -> CoreResult<CudaQwen4PleUpload> {
    let in_dim = ple.value.in_dim;
    Ok(CudaQwen4PleUpload {
        key: matrix_to_f32_vec(ple.key)?,
        value: matrix_to_f32_vec(ple.value)?,
        norm_key: ple.norm_key,
        norm_query: ple.norm_query,
        norm_conv: ple.norm_conv,
        conv1d: ple.conv1d,
        in_dim,
    })
}

fn resolve_embedding_layout(
    reader: &ShardedGgufReader,
    tensor_name: &str,
    expected_row_elems: usize,
) -> CoreResult<EmbeddingLayout> {
    let loc = reader
        .tensor_info(tensor_name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing Qwen4 embedding tensor",
        ))?;
    let vocab_size = *loc
        .dims
        .last()
        .ok_or(CoreError::InvalidLayout("empty embedding dims"))?;
    let row_elems = loc.dims[..loc.dims.len() - 1]
        .iter()
        .copied()
        .try_fold(1_usize, usize::checked_mul)
        .ok_or(CoreError::InvalidLayout("embedding row overflow"))?;
    if row_elems != expected_row_elems {
        return Err(CoreError::InvalidLayout("embedding row mismatch"));
    }
    let row_bytes = ggml_tensor_byte_len(loc.ggml_type, row_elems)?;
    Ok(EmbeddingLayout {
        ggml_type: loc.ggml_type,
        vocab_size,
        row_elems,
        row_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn lookup_cached_row_into(
    reader: &ShardedGgufReader,
    tensor_name: &str,
    layout: EmbeddingLayout,
    row_id: u32,
    cache: &mut HashMap<u32, Vec<f32>>,
    cache_cap: usize,
    raw_row_scratch: &mut Vec<u8>,
    dst: &mut [f32],
) -> CoreResult<()> {
    let clamped_id = (row_id as usize).min(layout.vocab_size.saturating_sub(1)) as u32;
    if let Some(cached) = cache.get(&clamped_id) {
        dst.copy_from_slice(cached);
        return Ok(());
    }
    let byte_offset = (clamped_id as u64)
        .checked_mul(layout.row_bytes as u64)
        .ok_or(CoreError::InvalidLayout("embedding offset overflow"))?;
    raw_row_scratch.resize(layout.row_bytes, 0);
    reader.read_tensor_subrange_into(tensor_name, byte_offset, raw_row_scratch)?;
    let decoded = decode_ggml_bytes_to_f32(layout.ggml_type, raw_row_scratch, layout.row_elems)?;
    dst.copy_from_slice(&decoded);
    if cache.len() < cache_cap {
        cache.insert(clamped_id, decoded);
    }
    Ok(())
}

fn prepare_step_inputs_into(
    st: &mut CudaQwen4State,
    ctx: &ResidentRunContext<'_>,
    token: TokenId,
) -> CoreResult<bool> {
    let token_layout = match st.token_embd_layout {
        Some(l) => l,
        None => {
            let l = resolve_embedding_layout(
                ctx.reader,
                TOKEN_EMBD_TENSOR_NAME,
                ctx.token_embd.row_elems,
            )?;
            st.token_embd_layout = Some(l);
            l
        }
    };
    st.emb_scratch.resize(token_layout.row_elems, 0.0);
    lookup_cached_row_into(
        ctx.reader,
        TOKEN_EMBD_TENSOR_NAME,
        token_layout,
        token.0,
        &mut st.token_embd_cache,
        TOKEN_EMBD_CACHE_CAP,
        &mut st.raw_row_scratch,
        &mut st.emb_scratch,
    )?;

    if let (Some(ple_cfg), Some(ple_spec)) = (ctx.ple_config, ctx.ple_embd) {
        let ple_layout = match st.ple_embd_layout {
            Some(l) => l,
            None => {
                let l =
                    resolve_embedding_layout(ctx.reader, PLE_EMBD_TENSOR_NAME, ple_spec.row_elems)?;
                st.ple_embd_layout = Some(l);
                l
            }
        };
        let rows = compute_ple_ngram_rows(ple_cfg, token.0, &st.prev_tokens);
        let total_elems = ple_cfg.n_heads.saturating_mul(ple_layout.row_elems);
        st.ple_scratch.resize(total_elems, 0.0);
        for (head_idx, row) in rows.into_iter().enumerate() {
            let start = head_idx * ple_layout.row_elems;
            let end = start + ple_layout.row_elems;
            lookup_cached_row_into(
                ctx.reader,
                PLE_EMBD_TENSOR_NAME,
                ple_layout,
                row,
                &mut st.ple_row_cache,
                PLE_ROW_CACHE_CAP,
                &mut st.raw_row_scratch,
                &mut st.ple_scratch[start..end],
            )?;
        }
        if (ctx.ple_embd_scale - 1.0_f32).abs() > f32::EPSILON {
            for v in &mut st.ple_scratch {
                *v *= ctx.ple_embd_scale;
            }
        }
        let max_prev = ple_cfg.ngram_size.saturating_sub(1);
        if max_prev == 0 {
            st.prev_tokens.clear();
        } else {
            if st.prev_tokens.len() >= max_prev {
                let excess = st.prev_tokens.len() + 1 - max_prev;
                st.prev_tokens.drain(0..excess);
            }
            st.prev_tokens.push(token.0);
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

pub(crate) fn try_build_resident_cuda_driver(
    params: &ResidentBuildParams<'_>,
    layers: &mut Vec<Qwen4LayerWeights>,
    output_hc_module: &mut Option<HcModuleWeights>,
    output_head: &mut Option<QuantizedGgmlMatrix>,
) -> CoreResult<Option<ResidentQwen4CudaDriver>> {
    if params.memory_mode != Qwen4MemoryMode::FullResident {
        return Ok(None);
    }
    if matches!(
        std::env::var("TV_QWEN4_CPU_REF").unwrap_or_default().trim(),
        "1" | "true"
    ) || matches!(
        std::env::var("TV_DISABLE_CUDA").unwrap_or_default().trim(),
        "1" | "true"
    ) || matches!(
        std::env::var("TV_CUDA_QWEN4_RESIDENT")
            .unwrap_or_default()
            .trim(),
        "0" | "false"
    ) {
        return Ok(None);
    }

    let handle = CudaBackendHandle::new_sm80();
    let Some((driver, primary_ctx)) = handle.live_driver_and_ctx() else {
        return Ok(None);
    };
    let sm = handle.device_profile().sm;
    let gpu_name = handle.descriptor().name.clone();
    let total_vram = handle.device_profile().descriptor.total_memory.0;

    // Validate eligibility before moving ownership out of `layers`.
    let Some(out_hc) = output_hc_module.as_ref() else {
        return Ok(None);
    };
    let Some(out_head) = output_head.as_ref() else {
        return Ok(None);
    };
    if layers.is_empty()
        || params.hidden_dim == 0
        || params.hc_streams == 0
        || params.vocab_size == 0
    {
        return Ok(None);
    }
    let hc_dim = params.hc_streams * params.hidden_dim;
    let hc_low_rank = out_hc.up.in_dim;
    if hc_low_rank == 0
        || !hc_compatible(out_hc, hc_dim, hc_low_rank, 0)
        || !matrix_compatible(out_head, params.vocab_size, params.hidden_dim)
    {
        return Ok(None);
    }

    let Ok(moe_spec) = crate::qwen4_pool_parity::validate_qwen4_layer_weights_moe_uniformity(
        layers,
        params.hidden_dim,
        params.top_k,
    ) else {
        return Ok(None);
    };

    let mut dn_dims: Option<(usize, usize, usize, usize, usize)> = None;
    let mut ple_conv_kernel = 0_usize;
    let mut ple_conv_dilation = 1_usize;
    let mut ple_in_dim = 0_usize;
    let mut est_weight_bytes = out_head.raw_bytes.len();

    for layer in layers.iter() {
        let Some(hc_attn) = layer.hc_attn.as_ref() else {
            return Ok(None);
        };
        let Some(hc_ffn) = layer.hc_ffn.as_ref() else {
            return Ok(None);
        };
        if !hc_compatible(hc_attn, hc_dim, hc_low_rank, params.hc_streams)
            || !hc_compatible(hc_ffn, hc_dim, hc_low_rank, params.hc_streams)
        {
            return Ok(None);
        }
        if let Some(ple) = &layer.ple {
            ple_conv_kernel = ple.conv_kernel;
            ple_conv_dilation = ple.ngram_size;
            ple_in_dim = ple.value.in_dim;
        }
        match &layer.mixer {
            Qwen4MixerWeights::GatedDeltaNet(dn) => {
                let cur_dn = (
                    dn.num_k_heads,
                    dn.num_v_heads,
                    dn.k_dim,
                    dn.v_dim,
                    dn.ssm_conv_kernel,
                );
                if let Some(prev) = dn_dims {
                    if prev != cur_dn {
                        return Ok(None);
                    }
                } else {
                    dn_dims = Some(cur_dn);
                }
                est_weight_bytes += dn.qkv_proj.raw_bytes.len() + dn.ssm_out.raw_bytes.len();
            }
            Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                if gqa.gate_proj.is_some() || gqa.q_norm.is_none() || gqa.k_norm.is_none() {
                    return Ok(None);
                }
                est_weight_bytes += gqa.q_proj.raw_bytes.len()
                    + gqa.k_proj.raw_bytes.len()
                    + gqa.v_proj.raw_bytes.len()
                    + gqa.o_proj.raw_bytes.len();
            }
            Qwen4MixerWeights::MoeOnlyBypass => return Ok(None),
        }
        let Some((gate_s, up_s, down_s)) = layer.moe.resident_slabs() else {
            return Ok(None);
        };
        let (Some(sg), Some(su), Some(sd)) = (
            layer.moe.shared_gate.as_ref(),
            layer.moe.shared_up.as_ref(),
            layer.moe.shared_down.as_ref(),
        ) else {
            return Ok(None);
        };
        if !slab_compatible(
            gate_s,
            moe_spec.num_experts,
            moe_spec.expert_ffn_dim,
            params.hidden_dim,
        ) || !slab_compatible(
            up_s,
            moe_spec.num_experts,
            moe_spec.expert_ffn_dim,
            params.hidden_dim,
        ) || !slab_compatible(
            down_s,
            moe_spec.num_experts,
            params.hidden_dim,
            moe_spec.expert_ffn_dim,
        ) || !matrix_compatible(sg, moe_spec.shared_ffn_dim, params.hidden_dim)
            || !matrix_compatible(su, moe_spec.shared_ffn_dim, params.hidden_dim)
            || !matrix_compatible(sd, params.hidden_dim, moe_spec.shared_ffn_dim)
        {
            return Ok(None);
        }
        est_weight_bytes += gate_s.raw_bytes.len() + up_s.raw_bytes.len() + down_s.raw_bytes.len();
    }

    // Require enough GPU VRAM (weights + 2 GiB headroom for KV/states/scratch).
    if est_weight_bytes + 2 * 1024 * 1024 * 1024 > total_vram {
        return Ok(None);
    }
    let (num_experts, expert_ffn_dim, shared_ffn_dim) = (
        moe_spec.num_experts,
        moe_spec.expert_ffn_dim,
        moe_spec.shared_ffn_dim,
    );
    let (dn_kh, dn_vh, dn_kd, dn_vd, dn_ck) = dn_dims.unwrap_or((0, 0, 0, 0, 0));

    let default_seq = if total_vram >= 64 * 1024 * 1024 * 1024 {
        16_384
    } else {
        4_096
    };
    let max_seq_len = std::env::var("TV_QWEN4_MAX_SEQ_LEN")
        .ok()
        .or_else(|| std::env::var("TV_MAX_SEQ_LEN").ok())
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 256)
        .unwrap_or(default_seq)
        .min(params.context_length.max(256));

    let config = CudaQwen4Config {
        num_layers: layers.len(),
        hidden_size: params.hidden_dim,
        hc_count: params.hc_streams,
        hc_low_rank,
        vocab_size: params.vocab_size,
        max_seq_len,
        rms_eps: params.rms_eps,
        rope_theta: params.rope_theta,
        partial_rotary_dim: params.rotary_dim,
        full_attn_heads: params.num_q_heads,
        full_attn_kv_heads: params.num_kv_heads,
        full_attn_head_dim: params.head_dim,
        deltanet_num_k_heads: dn_kh,
        deltanet_num_v_heads: dn_vh,
        deltanet_k_dim: dn_kd,
        deltanet_v_dim: dn_vd,
        deltanet_conv_kernel: dn_ck,
        num_experts,
        expert_top_k: params.top_k,
        expert_ffn_dim,
        shared_ffn_dim,
        ple_conv_kernel,
        ple_conv_dilation,
        ple_in_dim,
    };

    let owned_layers = std::mem::take(layers);
    let owned_out_hc = output_hc_module
        .take()
        .ok_or(CoreError::InvalidLayout("missing output_hc_module"))?;
    let owned_out_head = output_head
        .take()
        .ok_or(CoreError::InvalidLayout("missing output_head"))?;

    let mut gpu_layers = Vec::with_capacity(owned_layers.len());
    for layer in owned_layers {
        let hc_attn = convert_hc(
            layer
                .hc_attn
                .ok_or(CoreError::InvalidLayout("missing hc_attn"))?,
            config.hc_count,
        )?;
        let ple = match layer.ple {
            Some(p) => Some(convert_ple(p)?),
            None => None,
        };
        let attn = match layer.mixer {
            Qwen4MixerWeights::GatedDeltaNet(dn) => {
                let qkv_gate = if dn.fused_qkv_gate {
                    matrix_to_upload(dn.qkv_proj)
                } else {
                    let gp = dn
                        .gate_proj
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing gate_proj"))?;
                    concat_matrices(dn.qkv_proj, gp)?
                };
                let beta_alpha = if let Some(ba) = dn.beta_alpha_proj {
                    matrix_to_upload(ba)
                } else {
                    let b = dn
                        .beta_proj
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing beta_proj"))?;
                    let a = dn
                        .alpha_proj
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing alpha_proj"))?;
                    concat_matrices(b, a)?
                };
                CudaQwen4AttnUpload::DeltaNet(CudaQwen4DeltaNetUpload {
                    qkv_gate,
                    beta_alpha,
                    conv1d: dn
                        .ssm_conv1d
                        .ok_or(CoreError::InvalidLayout("missing ssm_conv1d"))?,
                    ssm_a: dn.ssm_a.ok_or(CoreError::InvalidLayout("missing ssm_a"))?,
                    dt_bias: dn
                        .ssm_dt_bias
                        .ok_or(CoreError::InvalidLayout("missing ssm_dt_bias"))?,
                    ssm_norm: dn
                        .ssm_norm
                        .ok_or(CoreError::InvalidLayout("missing ssm_norm"))?,
                    ssm_out: matrix_to_upload(dn.ssm_out),
                })
            }
            Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                CudaQwen4AttnUpload::FullAttn(CudaQwen4FullAttnUpload {
                    wq: matrix_to_upload(gqa.q_proj),
                    wk: matrix_to_upload(gqa.k_proj),
                    wv: matrix_to_upload(gqa.v_proj),
                    wo: matrix_to_upload(gqa.o_proj),
                    q_norm: gqa
                        .q_norm
                        .ok_or(CoreError::InvalidLayout("missing q_norm"))?,
                    k_norm: gqa
                        .k_norm
                        .ok_or(CoreError::InvalidLayout("missing k_norm"))?,
                })
            }
            Qwen4MixerWeights::MoeOnlyBypass => {
                return Err(CoreError::InvalidLayout(
                    "MoeOnlyBypass layer cannot upload to full hybrid CUDA driver",
                ));
            }
        };
        let hc_ffn = convert_hc(
            layer
                .hc_ffn
                .ok_or(CoreError::InvalidLayout("missing hc_ffn"))?,
            config.hc_count,
        )?;
        let (router, sgi_opt, gate_s, up_s, down_s, sg_opt, su_opt, sd_opt) = layer
            .moe
            .into_resident_parts()
            .ok_or(CoreError::InvalidLayout("MoE slabs not resident"))?;
        gpu_layers.push(CudaQwen4LayerUpload {
            hc_attn,
            ple,
            attn,
            hc_ffn,
            moe: CudaQwen4MoeUpload {
                router_w: matrix_to_f32_vec(router)?,
                shexp_gate_inp: sgi_opt
                    .ok_or(CoreError::InvalidLayout("missing shexp_gate_inp"))?,
                gate_exps: CudaQwen4ExpertSlabUpload {
                    ggml_type: gate_s.ggml_type,
                    num_experts: gate_s.num_experts,
                    rows: gate_s.out_dim,
                    cols: gate_s.in_dim,
                    raw_bytes: gate_s.raw_bytes,
                },
                up_exps: CudaQwen4ExpertSlabUpload {
                    ggml_type: up_s.ggml_type,
                    num_experts: up_s.num_experts,
                    rows: up_s.out_dim,
                    cols: up_s.in_dim,
                    raw_bytes: up_s.raw_bytes,
                },
                down_exps: CudaQwen4ExpertSlabUpload {
                    ggml_type: down_s.ggml_type,
                    num_experts: down_s.num_experts,
                    rows: down_s.out_dim,
                    cols: down_s.in_dim,
                    raw_bytes: down_s.raw_bytes,
                },
                shexp_gate: matrix_to_upload(
                    sg_opt.ok_or(CoreError::InvalidLayout("missing shared_gate"))?,
                ),
                shexp_up: matrix_to_upload(
                    su_opt.ok_or(CoreError::InvalidLayout("missing shared_up"))?,
                ),
                shexp_down: matrix_to_upload(
                    sd_opt.ok_or(CoreError::InvalidLayout("missing shared_down"))?,
                ),
            },
        });
    }

    let upload = CudaQwen4ModelUpload {
        config,
        layers: gpu_layers,
        output_hc: convert_hc(owned_out_hc, 0)?,
        output_weight: matrix_to_upload(owned_out_head),
    };
    let session = CudaResidentQwen4Session::new(Arc::clone(&driver), primary_ctx, sm, upload)?;
    let resident_bytes = session.allocated_vram_bytes();
    eprintln!(
        "[tv-cuda-qwen4] full GPU-resident MoE active: {} max_seq={} vram={:.2} GiB compiler={}",
        gpu_name,
        max_seq_len,
        resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        session.compiler_used(),
    );

    let probed_meta = ProbedCudaResidentMeta::new(sm.major, sm.minor, 1);
    Ok(Some(ResidentQwen4CudaDriver {
        state: Mutex::new(CudaQwen4State {
            session,
            prev_tokens: Vec::new(),
            prefix_cache: BoundedPrefixLruCache::new(),
            token_embd_layout: None,
            ple_embd_layout: None,
            token_embd_cache: HashMap::new(),
            ple_row_cache: HashMap::new(),
            raw_row_scratch: Vec::new(),
            emb_scratch: Vec::with_capacity(params.hidden_dim),
            ple_scratch: Vec::with_capacity(ple_in_dim),
        }),
        resident_bytes,
        max_seq_len,
        probed_meta,
    }))
}

fn prefill_token_slice(
    st: &mut CudaQwen4State,
    ctx: &ResidentRunContext<'_>,
    tokens: &[TokenId],
    start_pos: usize,
    opts: &Qwen4GenerateOptions,
) -> CoreResult<()> {
    let mut offset = 0_usize;
    for chunk in tokens.chunks(PREFILL_CANCEL_CHUNK) {
        if opts.is_cancelled() {
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        let chunk_pos = start_pos + offset;
        for (off, &tok) in chunk.iter().enumerate() {
            let has_ple = prepare_step_inputs_into(st, ctx, tok)?;
            let CudaQwen4State {
                session,
                emb_scratch,
                ple_scratch,
                ..
            } = &mut *st;
            session.step_token_prefill_only(
                emb_scratch,
                has_ple.then_some(ple_scratch.as_slice()),
                chunk_pos + off,
            )?;
        }
        offset += chunk.len();
    }
    Ok(())
}

impl ResidentQwen4CudaDriver {
    #[must_use]
    pub(crate) fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    #[must_use]
    pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
        self.probed_meta.to_resident_backend_kind()
    }

    #[must_use]
    pub(crate) fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[allow(dead_code)]
    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("resident Qwen4 CUDA mutex poisoned"))?;
        st.session.reset_state()?;
        st.prev_tokens.clear();
        Ok(())
    }

    pub(crate) fn step_token_logits(
        &self,
        ctx: &ResidentRunContext<'_>,
        token: TokenId,
        pos: usize,
    ) -> CoreResult<Vec<f32>> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("resident Qwen4 CUDA mutex poisoned"))?;
        if pos == 0 {
            st.session.reset_state()?;
            st.prev_tokens.clear();
        }
        let has_ple = prepare_step_inputs_into(&mut st, ctx, token)?;
        let CudaQwen4State {
            session,
            emb_scratch,
            ple_scratch,
            ..
        } = &mut *st;
        session.step_token_logits(emb_scratch, has_ple.then_some(ple_scratch.as_slice()), pos)
    }

    #[allow(dead_code)]
    pub(crate) fn generate_tokens(
        &self,
        ctx: &ResidentRunContext<'_>,
        prompt_ids: &[TokenId],
        max_new_tokens: usize,
        temperature: f32,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_with_options(
            ctx,
            prompt_ids,
            &Qwen4GenerateOptions::new(max_new_tokens, temperature),
        )
    }

    pub(crate) fn generate_with_options(
        &self,
        ctx: &ResidentRunContext<'_>,
        prompt_ids: &[TokenId],
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<Qwen4GenerateReport> {
        self.generate_with_options_callback(ctx, prompt_ids, opts, None)
    }

    pub(crate) fn generate_with_options_callback(
        &self,
        ctx: &ResidentRunContext<'_>,
        prompt_ids: &[TokenId],
        opts: &Qwen4GenerateOptions,
        mut on_delta: DeltaCallback<'_>,
    ) -> CoreResult<Qwen4GenerateReport> {
        if opts.is_cancelled() {
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        let max_tokens = opts.max_tokens.max(1);
        let temperature = opts.temperature;
        let rep_pen = opts.effective_repetition_penalty();
        let has_stops = !opts.stop_sequences.is_empty();
        let mut emitted_bytes = 0_usize;
        let t_start = Instant::now();
        let mut st = self
            .state
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("resident Qwen4 CUDA mutex poisoned"))?;

        let Some(&last_prompt) = prompt_ids.last() else {
            return Err(CoreError::Config("prompt_ids must be non-empty"));
        };
        let prefix_len_total = prompt_ids.len().saturating_sub(1);
        let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
        let default_digest = default_model_context_digest(ctx.model_fingerprint);
        let scope = resolve_prefix_cache_scope(
            opts,
            &default_digest,
            prefix_cache_enabled(),
            strict_serve_isolation_enabled(),
        );
        let mut restored_prefix = 0_usize;

        if let Some(ref sc) = scope {
            if prefix_len_total >= MIN_PREFIX_MATCH_LEN {
                let CudaQwen4State {
                    session,
                    prev_tokens,
                    prefix_cache,
                    ..
                } = &mut *st;
                if let Some((snap, cached_prev, matched_len)) =
                    prefix_cache.find_best_prefix(sc.domain_id, &sc.context_digest, &prompt_u32)
                {
                    if session.restore_prefix_snapshot(snap, sc.domain_id).is_ok() {
                        prev_tokens.clear();
                        prev_tokens.extend_from_slice(cached_prev);
                        restored_prefix = matched_len;
                    }
                }
            }
        }

        if restored_prefix == 0 {
            st.session.reset_state()?;
            st.prev_tokens.clear();
        }

        let eos = ctx.tokenizer.eos_token();
        let mut cur_pos = restored_prefix;
        let mut captured_full_pinned = false;

        if let Some(ref sc) = scope {
            let shared_hint = resolve_shared_prefix_hint_boundary(
                &prompt_u32,
                ctx.tokenizer,
                opts.shared_prefix_hint.as_deref(),
            );
            let raw = collect_pinned_prefix_boundaries(&prompt_u32, ctx.tokenizer, opts, None);
            let candidates = prune_pinned_boundaries(&raw, shared_hint, None);
            for candidate in candidates {
                if candidate > cur_pos && candidate <= prefix_len_total {
                    prefill_token_slice(
                        &mut st,
                        ctx,
                        &prompt_ids[cur_pos..candidate],
                        cur_pos,
                        opts,
                    )?;
                    cur_pos = candidate;
                    if let Ok(snap) = st.session.capture_prefix_snapshot(candidate, sc.domain_id) {
                        let prev_copy = st.prev_tokens.clone();
                        st.prefix_cache.insert_with_priority(
                            sc.domain_id,
                            sc.context_digest.clone(),
                            prompt_u32[..candidate].to_vec(),
                            prev_copy,
                            snap,
                            true,
                        );
                        if candidate == prefix_len_total {
                            captured_full_pinned = true;
                        }
                    }
                }
            }
        }

        if cur_pos < prefix_len_total {
            prefill_token_slice(
                &mut st,
                ctx,
                &prompt_ids[cur_pos..prefix_len_total],
                cur_pos,
                opts,
            )?;
            cur_pos = prefix_len_total;
        }

        if let Some(ref sc) = scope {
            if !captured_full_pinned
                && prefix_len_total >= 48
                && prefix_len_total >= restored_prefix.saturating_add(32)
            {
                if let Ok(snap) = st
                    .session
                    .capture_prefix_snapshot(prefix_len_total, sc.domain_id)
                {
                    let prev_copy = st.prev_tokens.clone();
                    st.prefix_cache.insert_with_priority(
                        sc.domain_id,
                        sc.context_digest.clone(),
                        prompt_u32[..prefix_len_total].to_vec(),
                        prev_copy,
                        snap,
                        false,
                    );
                }
            }
        }
        st.session.flush_stream()?;
        let mut pos = cur_pos;
        let use_logits_path = rep_pen > 1.0
            || temperature > 0.0
            || opts.presence_penalty != 0.0
            || opts.frequency_penalty != 0.0;

        let mut generated = Vec::with_capacity(max_tokens);
        let mut finish_reason = "Length";
        let mut cur_tok = last_prompt;
        let mut rng = pos as u64;
        let mut ttft_ms = 0.0_f64;

        while generated.len() < max_tokens {
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let is_first = generated.is_empty();
            let has_ple = prepare_step_inputs_into(&mut st, ctx, cur_tok)?;
            let next_id = if use_logits_path {
                let mut logits = {
                    let CudaQwen4State {
                        session,
                        emb_scratch,
                        ple_scratch,
                        ..
                    } = &mut *st;
                    session.step_token_logits(
                        emb_scratch,
                        has_ple.then_some(ple_scratch.as_slice()),
                        pos,
                    )?
                };
                if !is_first {
                    apply_repetition_penalty(&mut logits, &generated, rep_pen);
                    apply_presence_frequency_penalties(
                        &mut logits,
                        &generated,
                        opts.presence_penalty,
                        opts.frequency_penalty,
                    );
                }
                if temperature <= 0.0 {
                    logits
                        .iter()
                        .enumerate()
                        .fold((0_usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                            if v > bv { (i, v) } else { (bi, bv) }
                        })
                        .0 as u32
                } else {
                    sample_token_with_top_p_min_p(
                        &logits,
                        temperature,
                        opts.top_p,
                        opts.min_p,
                        &mut rng,
                    )
                    .0
                }
            } else {
                let CudaQwen4State {
                    session,
                    emb_scratch,
                    ple_scratch,
                    ..
                } = &mut *st;
                session.step_token_argmax(
                    emb_scratch,
                    has_ple.then_some(ple_scratch.as_slice()),
                    pos,
                )?
            };
            pos += 1;
            if is_first {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            }
            let next_tok = TokenId(next_id);
            if next_tok == eos {
                finish_reason = "Eos";
                break;
            }
            generated.push(next_tok);
            if has_stops
                && trim_at_stop_sequence(
                    &ctx.tokenizer.decode_batch_lossy(&generated)?,
                    &opts.stop_sequences,
                )
                .is_some()
            {
                finish_reason = "Stop";
                break;
            }
            emit_decoded_delta(ctx.tokenizer, &generated, &mut emitted_bytes, &mut on_delta)?;
            cur_tok = next_tok;
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.0);
        let decode_tokens = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_tokens > 0 && decode_ms > 0.0 {
            (decode_tokens as f64) / (decode_ms / 1000.0)
        } else if !generated.is_empty() && total_ms > 0.0 {
            (generated.len() as f64) / (total_ms / 1000.0)
        } else {
            0.0
        };
        let itl_ms = if decode_tokens > 0 {
            decode_ms / (decode_tokens as f64)
        } else {
            0.0
        };

        let mut text = ctx.tokenizer.decode_batch_lossy(&generated)?;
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
            restored_prefix,
            generated_token_count: generated.len(),
            generated_tokens: generated,
            text,
            finish_reason,
            load_ms: ctx.load_ms,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::qwen4_agent_cache::MAX_PREFIX_SNAPSHOTS;

    struct DummySnap {
        payload: Vec<u8>,
    }

    impl PrefixSnapshotHandle for DummySnap {
        fn approx_bytes(&self) -> usize {
            self.payload.len()
        }

        fn zeroize_snapshot(&mut self) {
            self.payload.fill(0);
        }
    }

    #[test]
    fn cuda_prefix_cache_selects_longest_domain_and_context_match_and_evicts_lru() {
        let mut cache: BoundedPrefixLruCache<DummySnap> = BoundedPrefixLruCache::new();
        let short: Vec<u32> = (1..=16).collect();
        let longer: Vec<u32> = (1..=24).collect();
        cache.insert(
            7,
            "ctx-v1".into(),
            short.clone(),
            vec![15, 16],
            DummySnap {
                payload: vec![1; 8],
            },
        );
        cache.insert(
            7,
            "ctx-v1".into(),
            longer.clone(),
            vec![23, 24],
            DummySnap {
                payload: vec![2; 8],
            },
        );
        cache.insert(
            99,
            "ctx-v1".into(),
            longer.clone(),
            vec![23, 24],
            DummySnap {
                payload: vec![9; 8],
            },
        );

        let mut query = longer.clone();
        query.push(100);
        let (snap, prev, len) = cache.find_best_prefix(7, "ctx-v1", &query).unwrap();
        assert_eq!(len, 24);
        assert_eq!(prev, &[23, 24]);
        assert_eq!(snap.payload[0], 2);

        // Tenant isolation: domain 8 cannot match domain 7 or 99 prefixes.
        assert!(cache.find_best_prefix(8, "ctx-v1", &query).is_none());
        // Context digest isolation: switching plan/snapshot/adapter context misses cleanly.
        assert!(cache.find_best_prefix(7, "ctx-v2", &query).is_none());
        // Exact full-length prompt (no remaining last token) must not match.
        assert!(cache.find_best_prefix(7, "ctx-v1", &short).is_none());

        // Fill past MAX_PREFIX_SNAPSHOTS and ensure bounded LRU capacity.
        for d in 10..(10 + MAX_PREFIX_SNAPSHOTS as u64 + 4) {
            let toks: Vec<u32> = (100..120).map(|x| x + d as u32).collect();
            cache.insert(
                d,
                "ctx-v1".into(),
                toks,
                vec![1],
                DummySnap {
                    payload: vec![d as u8; 4],
                },
            );
        }
        assert_eq!(cache.len(), MAX_PREFIX_SNAPSHOTS);
    }

    #[test]
    fn tv29_probed_cuda_resident_meta_reports_exact_sm_and_tp() {
        let sm70_tp1 = ProbedCudaResidentMeta::new(7, 0, 1);
        let sm80_tp1 = ProbedCudaResidentMeta::new(8, 0, 1);
        let sm89_tp1 = ProbedCudaResidentMeta::new(8, 9, 1);
        let sm90_tp2 = ProbedCudaResidentMeta::new(9, 0, 2);
        let sm120_tp4 = ProbedCudaResidentMeta::new(12, 0, 4);

        assert_eq!(
            sm70_tp1.to_resident_backend_kind(),
            tensvode_model_ir::ResidentGpuBackend::Cuda { sm: 70, tp: 1 }
        );
        assert_eq!(
            sm80_tp1.to_resident_backend_kind(),
            tensvode_model_ir::ResidentGpuBackend::Cuda { sm: 80, tp: 1 }
        );
        assert_eq!(
            sm89_tp1.to_resident_backend_kind(),
            tensvode_model_ir::ResidentGpuBackend::Cuda { sm: 89, tp: 1 }
        );
        assert_eq!(
            sm90_tp2.to_resident_backend_kind(),
            tensvode_model_ir::ResidentGpuBackend::Cuda { sm: 90, tp: 2 }
        );
        assert_eq!(
            sm120_tp4.to_resident_backend_kind(),
            tensvode_model_ir::ResidentGpuBackend::Cuda { sm: 120, tp: 4 }
        );
        assert_eq!(
            sm90_tp2.to_resident_backend_kind().effective_label(),
            "cuda-sm90-tp2"
        );
        // Zero TP degree is safely normalized to 1.
        assert_eq!(
            ProbedCudaResidentMeta::new(9, 0, 0).to_resident_backend_kind(),
            tensvode_model_ir::ResidentGpuBackend::Cuda { sm: 90, tp: 1 }
        );
    }
}
