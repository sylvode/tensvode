//! Full GPU-resident NVIDIA CUDA wiring layer connecting `Qwen4ExpGgufEngine`
//! (dense `general.architecture == "qwen35"`) to `tensvode_cuda_core::CudaResidentQwen35Session`
//! (SM70 Volta through SM121 Blackwell).
//!
//! Moves all decoder layers' quantized weights directly into GPU VRAM without retaining
//! duplicate host copies, streams `token_embd.weight` rows via a bounded host cache
//! (`16_384` entries), caches VRAM-to-VRAM prefix snapshots in a root-protected
//! `BoundedPrefixLruCache` (`16` slots / `1 GiB` default), and executes batched prefill +
//! single-stream GPU argmax/logits decode with cooperative SSE cancellation.

#![cfg_attr(
    any(
        not(feature = "cuda"),
        all(any(target_os = "macos", target_os = "ios"), feature = "metal")
    ),
    allow(dead_code)
)]

#[cfg(feature = "cuda")]
mod imp {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::TokenId;
    use tensvode_cuda_core::{
        CudaBackendHandle, CudaQwen35AttnUpload, CudaQwen35Config, CudaQwen35DeltaNetUpload,
        CudaQwen35DenseFfnUpload, CudaQwen35FullAttnUpload, CudaQwen35LayerUpload,
        CudaQwen35MatrixUpload, CudaQwen35ModelUpload, CudaQwen35PrefixSnapshot,
        CudaResidentQwen35Session, qwen35_cuda_block_layout,
    };
    use tensvode_loader_gguf::{
        GGML_TYPE_F32, ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
    };

    use crate::gemma4_gguf::StreamingUtf8Emitter;
    use crate::qwen4_agent_cache::{
        MIN_PREFIX_MATCH_LEN, Qwen4GenerateOptions, StreamingToolJsonValidator,
        apply_presence_frequency_penalties, apply_repetition_penalty, prefix_cache_enabled,
        sample_token_with_top_p_min_p, select_constrained_token,
    };
    use crate::qwen4_gguf::{
        QuantizedGgmlMatrix, Qwen4GenerateReport, Qwen4LayerWeights, Qwen4MemoryMode,
        Qwen4MixerWeights,
    };
    use crate::qwen4_prefix_cache::{
        BoundedPrefixLruCache, PrefixSnapshotHandle, collect_pinned_prefix_boundaries,
        default_model_context_digest, is_substantial_lcp, prefix_cache_max_slots,
        prune_pinned_boundaries, qwen35_prefix_cache_max_bytes,
        resolve_pre_turn_end_system_body_boundary, resolve_prefix_cache_scope,
        resolve_shared_prefix_hint_boundary, strict_serve_isolation_enabled,
    };
    use crate::qwen4_resident_wire::{
        DEFAULT_QWEN4_MAX_SEQ_LEN, DeltaCallback, ResidentBuildParams, ResidentRunContext,
    };

    const TOKEN_EMBD_TENSOR_NAME: &str = "token_embd.weight";
    const TOKEN_EMBD_CACHE_CAP: usize = 16_384;
    const Q35_CANCEL_CHUNK: usize = 64;
    const VRAM_HEADROOM_BYTES: usize = 512 * 1024 * 1024;

    #[derive(Clone, Copy)]
    struct EmbeddingLayout {
        ggml_type: u32,
        vocab_size: usize,
        row_elems: usize,
        row_bytes: usize,
    }

    impl PrefixSnapshotHandle for CudaQwen35PrefixSnapshot {
        fn approx_bytes(&self) -> usize {
            self.approx_bytes()
        }

        fn zeroize_snapshot(&mut self) {
            self.zeroize_now();
        }
    }

    struct CudaQwen35State {
        session: CudaResidentQwen35Session,
        prefix_cache: BoundedPrefixLruCache<CudaQwen35PrefixSnapshot>,
        token_embd_layout: Option<EmbeddingLayout>,
        token_embd_cache: HashMap<u32, Vec<f32>>,
        raw_row_scratch: Vec<u8>,
        emb_scratch: Vec<f32>,
    }

    /// GPU-resident single-stream NVIDIA CUDA driver for dense Qwen3.5 (`arch == "qwen35"`).
    pub(crate) struct ResidentQwen35CudaDriver {
        state: Mutex<CudaQwen35State>,
        resident_bytes: usize,
        max_seq_len: usize,
        sm_arch: (u8, u8),
    }

    impl std::fmt::Debug for ResidentQwen35CudaDriver {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ResidentQwen35CudaDriver")
                .field("resident_bytes", &self.resident_bytes)
                .field("max_seq_len", &self.max_seq_len)
                .field("sm_arch", &self.sm_arch)
                .finish()
        }
    }

    pub(super) fn resolve_qwen35_cuda_max_seq_len_with_override(
        env_override: Option<&str>,
    ) -> usize {
        if let Some(raw) = env_override {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed >= 256 {
                    return parsed.min(DEFAULT_QWEN4_MAX_SEQ_LEN);
                }
            }
        }
        DEFAULT_QWEN4_MAX_SEQ_LEN
    }

    fn resolve_qwen35_cuda_max_seq_len() -> usize {
        let env_raw = std::env::var("TV_QWEN4_MAX_SEQ_LEN")
            .ok()
            .or_else(|| std::env::var("TV_MAX_SEQ_LEN").ok());
        resolve_qwen35_cuda_max_seq_len_with_override(env_raw.as_deref())
    }

    pub(super) fn matrix_compatible(
        mat: &QuantizedGgmlMatrix,
        expected_rows: usize,
        expected_cols: usize,
    ) -> bool {
        if mat.out_dim != expected_rows || mat.in_dim != expected_cols || mat.in_dim == 0 {
            return false;
        }
        let Some((be, bb)) = qwen35_cuda_block_layout(mat.ggml_type) else {
            return false;
        };
        mat.in_dim % be == 0
            && (mat.in_dim / be)
                .checked_mul(bb)
                .and_then(|rb| rb.checked_mul(mat.out_dim))
                == Some(mat.raw_bytes.len())
    }

    fn matrix_to_f32_vec(mat: QuantizedGgmlMatrix) -> CoreResult<Vec<f32>> {
        if mat.ggml_type == GGML_TYPE_F32 {
            let mut out = Vec::with_capacity(mat.out_dim * mat.in_dim);
            for chunk in mat.raw_bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            return Ok(out);
        }
        let row_bytes = ggml_tensor_byte_len(mat.ggml_type, mat.in_dim)?;
        let mut out = Vec::with_capacity(mat.out_dim * mat.in_dim);
        for row_idx in 0..mat.out_dim {
            let slice = &mat.raw_bytes[row_idx * row_bytes..(row_idx + 1) * row_bytes];
            let decoded = decode_ggml_bytes_to_f32(mat.ggml_type, slice, mat.in_dim)?;
            out.extend_from_slice(&decoded);
        }
        Ok(out)
    }

    fn matrix_to_upload(mat: QuantizedGgmlMatrix) -> CudaQwen35MatrixUpload {
        CudaQwen35MatrixUpload {
            ggml_type: mat.ggml_type,
            rows: mat.out_dim,
            cols: mat.in_dim,
            raw_bytes: mat.raw_bytes,
        }
    }

    fn concat_matrices(
        a: QuantizedGgmlMatrix,
        b: QuantizedGgmlMatrix,
    ) -> CoreResult<CudaQwen35MatrixUpload> {
        let rows = a.out_dim + b.out_dim;
        let cols = a.in_dim;
        if a.ggml_type == b.ggml_type {
            let mut raw = a.raw_bytes;
            raw.extend_from_slice(&b.raw_bytes);
            return Ok(CudaQwen35MatrixUpload {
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
        Ok(CudaQwen35MatrixUpload {
            ggml_type: GGML_TYPE_F32,
            rows,
            cols,
            raw_bytes: raw,
        })
    }

    fn resolve_embedding_layout(
        reader: &ShardedGgufReader,
        expected_row_elems: usize,
    ) -> CoreResult<EmbeddingLayout> {
        let loc = reader
            .tensor_info(TOKEN_EMBD_TENSOR_NAME)
            .ok_or(CoreError::ArtifactCorrupted("missing token_embd.weight"))?;
        if loc.dims.len() < 2 {
            return Err(CoreError::InvalidLayout(
                "token_embd.weight must have at least 2 dimensions",
            ));
        }
        let vocab_size = *loc
            .dims
            .last()
            .ok_or(CoreError::InvalidLayout("empty token_embd dims"))?;
        let row_elems = loc.dims[..loc.dims.len() - 1]
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::InvalidLayout("token_embd row overflow"))?;
        if row_elems != expected_row_elems {
            return Err(CoreError::InvalidLayout("token_embd row_elems mismatch"));
        }
        let row_bytes = ggml_tensor_byte_len(loc.ggml_type, row_elems)?;
        Ok(EmbeddingLayout {
            ggml_type: loc.ggml_type,
            vocab_size,
            row_elems,
            row_bytes,
        })
    }

    fn load_token_emb_into(
        st: &mut CudaQwen35State,
        ctx: &ResidentRunContext<'_>,
        token: TokenId,
    ) -> CoreResult<()> {
        let layout = match st.token_embd_layout {
            Some(l) => l,
            None => {
                let l = resolve_embedding_layout(ctx.reader, ctx.token_embd.row_elems)?;
                st.token_embd_layout = Some(l);
                l
            }
        };
        let clamped_id = (token.0 as usize).min(layout.vocab_size.saturating_sub(1)) as u32;
        if let Some(cached) = st.token_embd_cache.get(&clamped_id) {
            st.emb_scratch.clear();
            st.emb_scratch.extend_from_slice(cached);
            return Ok(());
        }
        let byte_offset = (clamped_id as u64)
            .checked_mul(layout.row_bytes as u64)
            .ok_or(CoreError::InvalidLayout("token_embd offset overflow"))?;
        st.raw_row_scratch.resize(layout.row_bytes, 0);
        ctx.reader.read_tensor_subrange_into(
            TOKEN_EMBD_TENSOR_NAME,
            byte_offset,
            &mut st.raw_row_scratch,
        )?;
        let decoded =
            decode_ggml_bytes_to_f32(layout.ggml_type, &st.raw_row_scratch, layout.row_elems)?;
        if st.token_embd_cache.len() >= TOKEN_EMBD_CACHE_CAP {
            st.token_embd_cache.clear();
        }
        st.token_embd_cache.insert(clamped_id, decoded.clone());
        st.emb_scratch = decoded;
        Ok(())
    }

    fn prefill_token_slice(
        st: &mut CudaQwen35State,
        ctx: &ResidentRunContext<'_>,
        tokens: &[TokenId],
        start_pos: usize,
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<()> {
        let mut offset = 0_usize;
        for chunk in tokens.chunks(Q35_CANCEL_CHUNK) {
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let mut emb_storage: Vec<Vec<f32>> = Vec::with_capacity(chunk.len());
            for &tok in chunk {
                load_token_emb_into(st, ctx, tok)?;
                emb_storage.push(st.emb_scratch.clone());
            }
            let emb_refs: Vec<&[f32]> = emb_storage.iter().map(Vec::as_slice).collect();
            st.session.prefill_tokens(&emb_refs, start_pos + offset)?;
            offset += chunk.len();
        }
        Ok(())
    }

    /// Validates eligibility and, if a live NVIDIA CUDA GPU with sufficient VRAM is available,
    /// moves all dense Qwen3.5 weights into a `ResidentQwen35CudaDriver`.
    pub(crate) fn try_build_resident_qwen35_cuda_driver(
        params: &ResidentBuildParams<'_>,
        layers: &mut Vec<Qwen4LayerWeights>,
        output_head: &mut Option<QuantizedGgmlMatrix>,
    ) -> CoreResult<Option<ResidentQwen35CudaDriver>> {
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
            std::env::var("TV_CUDA_QWEN35_RESIDENT")
                .unwrap_or_default()
                .trim(),
            "0" | "false"
        ) || matches!(
            std::env::var("TV_CUDA_QWEN4_RESIDENT")
                .unwrap_or_default()
                .trim(),
            "0" | "false"
        ) {
            return Ok(None);
        }

        // Validate dense Qwen3.5 structural eligibility before touching CUDA or moving weights.
        if layers.is_empty()
            || params.hidden_dim == 0
            || params.hc_streams != 1
            || params.vocab_size == 0
            || params.output_norm.len() != params.hidden_dim
        {
            return Ok(None);
        }
        let Some(out_head) = output_head.as_ref() else {
            return Ok(None);
        };
        if !matrix_compatible(out_head, params.vocab_size, params.hidden_dim) {
            return Ok(None);
        }

        let mut ffn_dim_opt: Option<usize> = None;
        let mut dn_dims: Option<(usize, usize, usize, usize, usize)> = None;
        let mut est_weight_bytes = out_head
            .raw_bytes
            .len()
            .saturating_add(params.output_norm.len().saturating_mul(4));

        for layer in layers.iter() {
            if layer.hc_attn.is_some()
                || layer.hc_ffn.is_some()
                || layer.ple.is_some()
                || layer.attn_norm.len() != params.hidden_dim
                || layer.ffn_norm.len() != params.hidden_dim
            {
                return Ok(None);
            }
            let Some(dense) = layer.dense_ffn.as_ref() else {
                return Ok(None);
            };
            let ffn_dim = dense.gate_proj.out_dim;
            if ffn_dim == 0 {
                return Ok(None);
            }
            if let Some(prev) = ffn_dim_opt {
                if prev != ffn_dim {
                    return Ok(None);
                }
            } else {
                ffn_dim_opt = Some(ffn_dim);
            }
            if !matrix_compatible(&dense.gate_proj, ffn_dim, params.hidden_dim)
                || !matrix_compatible(&dense.up_proj, ffn_dim, params.hidden_dim)
                || !matrix_compatible(&dense.down_proj, params.hidden_dim, ffn_dim)
            {
                return Ok(None);
            }
            est_weight_bytes = est_weight_bytes
                .saturating_add(dense.gate_proj.raw_bytes.len())
                .saturating_add(dense.up_proj.raw_bytes.len())
                .saturating_add(dense.down_proj.raw_bytes.len())
                .saturating_add(
                    layer
                        .attn_norm
                        .len()
                        .saturating_add(layer.ffn_norm.len())
                        .saturating_mul(4),
                );

            match &layer.mixer {
                Qwen4MixerWeights::GatedDeltaNet(dn) => {
                    if dn.num_k_heads == 0
                        || dn.num_v_heads == 0
                        || dn.k_dim == 0
                        || dn.v_dim == 0
                        || dn.k_dim > 256
                        || dn.v_dim > 256
                        || dn.ssm_conv_kernel == 0
                    {
                        return Ok(None);
                    }
                    let cur = (
                        dn.num_k_heads,
                        dn.num_v_heads,
                        dn.k_dim,
                        dn.v_dim,
                        dn.ssm_conv_kernel,
                    );
                    if let Some(prev) = dn_dims {
                        if prev != cur {
                            return Ok(None);
                        }
                    } else {
                        dn_dims = Some(cur);
                    }
                    let k_total = dn.num_k_heads * dn.k_dim;
                    let v_total = dn.num_v_heads * dn.v_dim;
                    let conv_ch = 2 * k_total + v_total;
                    let qkv_ok = if dn.fused_qkv_gate {
                        matrix_compatible(&dn.qkv_proj, conv_ch + v_total, params.hidden_dim)
                    } else if let Some(gp) = &dn.gate_proj {
                        matrix_compatible(&dn.qkv_proj, conv_ch, params.hidden_dim)
                            && matrix_compatible(gp, v_total, params.hidden_dim)
                    } else {
                        false
                    };
                    if !qkv_ok {
                        return Ok(None);
                    }
                    let ba_ok = if let Some(ba) = &dn.beta_alpha_proj {
                        matrix_compatible(ba, 2 * dn.num_v_heads, params.hidden_dim)
                    } else if let (Some(b), Some(a)) = (&dn.beta_proj, &dn.alpha_proj) {
                        matrix_compatible(b, dn.num_v_heads, params.hidden_dim)
                            && matrix_compatible(a, dn.num_v_heads, params.hidden_dim)
                    } else {
                        false
                    };
                    let (Some(conv1d), Some(ssm_a), Some(dt_bias), Some(ssm_norm)) = (
                        dn.ssm_conv1d.as_ref(),
                        dn.ssm_a.as_ref(),
                        dn.ssm_dt_bias.as_ref(),
                        dn.ssm_norm.as_ref(),
                    ) else {
                        return Ok(None);
                    };
                    if !ba_ok
                        || conv1d.len() != conv_ch * dn.ssm_conv_kernel
                        || ssm_a.len() != dn.num_v_heads
                        || dt_bias.len() != dn.num_v_heads
                        || ssm_norm.len() != dn.v_dim
                        || !matrix_compatible(&dn.ssm_out, params.hidden_dim, v_total)
                    {
                        return Ok(None);
                    }
                    est_weight_bytes = est_weight_bytes
                        .saturating_add(dn.qkv_proj.raw_bytes.len())
                        .saturating_add(dn.gate_proj.as_ref().map_or(0, |g| g.raw_bytes.len()))
                        .saturating_add(dn.ssm_out.raw_bytes.len());
                }
                Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                    if params.num_q_heads == 0
                        || params.num_kv_heads == 0
                        || params.head_dim == 0
                        || params.head_dim > 256
                        || params.num_q_heads % params.num_kv_heads != 0
                        || params.rotary_dim > params.head_dim
                        || params.rotary_dim % 2 != 0
                        || gqa.gate_proj.is_some()
                    {
                        return Ok(None);
                    }
                    let q_total = params.num_q_heads * params.head_dim;
                    let kv_total = params.num_kv_heads * params.head_dim;
                    let wq_rows = if gqa.fused_q_gate {
                        2 * q_total
                    } else {
                        q_total
                    };
                    let (Some(qn), Some(kn)) = (gqa.q_norm.as_ref(), gqa.k_norm.as_ref()) else {
                        return Ok(None);
                    };
                    if !matrix_compatible(&gqa.q_proj, wq_rows, params.hidden_dim)
                        || !matrix_compatible(&gqa.k_proj, kv_total, params.hidden_dim)
                        || !matrix_compatible(&gqa.v_proj, kv_total, params.hidden_dim)
                        || !matrix_compatible(&gqa.o_proj, params.hidden_dim, q_total)
                        || qn.len() != params.head_dim
                        || kn.len() != params.head_dim
                    {
                        return Ok(None);
                    }
                    est_weight_bytes = est_weight_bytes
                        .saturating_add(gqa.q_proj.raw_bytes.len())
                        .saturating_add(gqa.k_proj.raw_bytes.len())
                        .saturating_add(gqa.v_proj.raw_bytes.len())
                        .saturating_add(gqa.o_proj.raw_bytes.len());
                }
                Qwen4MixerWeights::MoeOnlyBypass => return Ok(None),
            }
        }

        let Some(ffn_dim) = ffn_dim_opt else {
            return Ok(None);
        };

        let handle = CudaBackendHandle::new_sm80();
        let Some((driver, primary_ctx)) = handle.live_driver_and_ctx() else {
            return Ok(None);
        };
        let sm = handle.device_profile().sm;
        let gpu_name = handle.descriptor().name.clone();
        let total_vram = handle.device_profile().descriptor.total_memory.0;
        if est_weight_bytes.saturating_add(VRAM_HEADROOM_BYTES) > total_vram {
            return Ok(None);
        }

        let (dn_kh, dn_vh, dn_kd, dn_vd, dn_ck) = dn_dims.unwrap_or((0, 0, 0, 0, 0));
        let max_seq_len = resolve_qwen35_cuda_max_seq_len();

        let config = CudaQwen35Config {
            num_layers: layers.len(),
            hidden_size: params.hidden_dim,
            ffn_dim,
            vocab_size: params.vocab_size,
            max_seq_len,
            rms_eps: params.rms_eps,
            rope_theta: params.rope_theta,
            partial_rotary_dim: params.rotary_dim,
            rope_neox: params.rope_neox,
            full_attn_heads: params.num_q_heads,
            full_attn_kv_heads: params.num_kv_heads,
            full_attn_head_dim: params.head_dim,
            deltanet_num_k_heads: dn_kh,
            deltanet_num_v_heads: dn_vh,
            deltanet_k_dim: dn_kd,
            deltanet_v_dim: dn_vd,
            deltanet_conv_kernel: dn_ck,
            deltanet_silu_gate: params.deltanet_silu_gate,
            deltanet_grouped_k_heads: params.deltanet_grouped_k_heads,
        };

        let owned_layers = std::mem::take(layers);
        let owned_out_head = output_head
            .take()
            .ok_or(CoreError::InvalidLayout("missing Qwen3.5 output_head"))?;

        let mut gpu_layers = Vec::with_capacity(owned_layers.len());
        for layer in owned_layers {
            let attn = match layer.mixer {
                Qwen4MixerWeights::GatedDeltaNet(dn) => {
                    let (qkv, gate) = if dn.fused_qkv_gate {
                        (matrix_to_upload(dn.qkv_proj), None)
                    } else {
                        let gp = dn.gate_proj.ok_or(CoreError::InvalidLayout(
                            "Qwen3.5 DeltaNet missing gate_proj",
                        ))?;
                        (matrix_to_upload(dn.qkv_proj), Some(matrix_to_upload(gp)))
                    };
                    let beta_alpha = if let Some(ba) = dn.beta_alpha_proj {
                        matrix_to_upload(ba)
                    } else {
                        let b = dn.beta_proj.ok_or(CoreError::InvalidLayout(
                            "Qwen3.5 DeltaNet missing beta_proj",
                        ))?;
                        let a = dn.alpha_proj.ok_or(CoreError::InvalidLayout(
                            "Qwen3.5 DeltaNet missing alpha_proj",
                        ))?;
                        concat_matrices(b, a)?
                    };
                    CudaQwen35AttnUpload::DeltaNet(CudaQwen35DeltaNetUpload {
                        qkv,
                        gate,
                        beta_alpha,
                        conv1d: dn.ssm_conv1d.ok_or(CoreError::InvalidLayout(
                            "Qwen3.5 DeltaNet missing ssm_conv1d",
                        ))?,
                        ssm_a: dn
                            .ssm_a
                            .ok_or(CoreError::InvalidLayout("Qwen3.5 DeltaNet missing ssm_a"))?,
                        dt_bias: dn.ssm_dt_bias.ok_or(CoreError::InvalidLayout(
                            "Qwen3.5 DeltaNet missing ssm_dt_bias",
                        ))?,
                        ssm_norm: dn.ssm_norm.ok_or(CoreError::InvalidLayout(
                            "Qwen3.5 DeltaNet missing ssm_norm",
                        ))?,
                        ssm_out: matrix_to_upload(dn.ssm_out),
                    })
                }
                Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                    CudaQwen35AttnUpload::FullAttn(CudaQwen35FullAttnUpload {
                        wq: matrix_to_upload(gqa.q_proj),
                        wk: matrix_to_upload(gqa.k_proj),
                        wv: matrix_to_upload(gqa.v_proj),
                        wo: matrix_to_upload(gqa.o_proj),
                        q_norm: gqa
                            .q_norm
                            .ok_or(CoreError::InvalidLayout("Qwen3.5 FullAttn missing q_norm"))?,
                        k_norm: gqa
                            .k_norm
                            .ok_or(CoreError::InvalidLayout("Qwen3.5 FullAttn missing k_norm"))?,
                    })
                }
                Qwen4MixerWeights::MoeOnlyBypass => {
                    return Err(CoreError::InvalidLayout(
                        "MoeOnlyBypass layer cannot upload to dense Qwen3.5 CUDA driver",
                    ));
                }
            };
            let dense = layer
                .dense_ffn
                .ok_or(CoreError::InvalidLayout("Qwen3.5 layer missing dense_ffn"))?;
            gpu_layers.push(CudaQwen35LayerUpload {
                attn_norm: layer.attn_norm,
                attn,
                ffn_norm: layer.ffn_norm,
                ffn: CudaQwen35DenseFfnUpload {
                    gate: matrix_to_upload(dense.gate_proj),
                    up: matrix_to_upload(dense.up_proj),
                    down: matrix_to_upload(dense.down_proj),
                },
            });
        }

        let upload = CudaQwen35ModelUpload {
            config,
            layers: gpu_layers,
            output_norm: params.output_norm.to_vec(),
            output_weight: matrix_to_upload(owned_out_head),
        };
        let session = CudaResidentQwen35Session::from_driver_and_ctx(
            Arc::clone(&driver),
            primary_ctx,
            sm,
            upload,
        )?;
        let resident_bytes = session.resident_bytes();
        let sm_arch = session.sm_arch();
        eprintln!(
            "[tv-cuda-qwen35] dense GPU-resident active: {} sm={}{} max_seq={} init_kv={} vram={:.2} GiB compiler={}",
            gpu_name,
            sm_arch.0,
            sm_arch.1,
            max_seq_len,
            session.kv_capacity(),
            resident_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            session.compiler_used(),
        );

        Ok(Some(ResidentQwen35CudaDriver {
            state: Mutex::new(CudaQwen35State {
                session,
                prefix_cache: BoundedPrefixLruCache::with_limits(
                    prefix_cache_max_slots(),
                    qwen35_prefix_cache_max_bytes(),
                ),
                token_embd_layout: None,
                token_embd_cache: HashMap::new(),
                raw_row_scratch: Vec::new(),
                emb_scratch: Vec::with_capacity(params.hidden_dim),
            }),
            resident_bytes,
            max_seq_len,
            sm_arch,
        }))
    }

    impl ResidentQwen35CudaDriver {
        #[must_use]
        pub(crate) fn resident_bytes(&self) -> usize {
            self.resident_bytes
        }

        #[must_use]
        pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
            tensvode_model_ir::ResidentGpuBackend::Cuda {
                sm: u16::from(self.sm_arch.0) * 10 + u16::from(self.sm_arch.1),
                tp: 1,
            }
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
                .map_err(|_| CoreError::HandlePoisoned("resident Qwen3.5 CUDA mutex poisoned"))?;
            st.session.reset_state()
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
                .map_err(|_| CoreError::HandlePoisoned("resident Qwen3.5 CUDA mutex poisoned"))?;
            if pos == 0 {
                st.session.reset_state()?;
            }
            load_token_emb_into(&mut st, ctx, token)?;
            let CudaQwen35State {
                session,
                emb_scratch,
                ..
            } = &mut *st;
            session.step_token_logits(emb_scratch, pos)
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
            let Some(&last_prompt) = prompt_ids.last() else {
                return Err(CoreError::Config("prompt_ids must be non-empty"));
            };
            let t_start = Instant::now();
            let mut st = self
                .state
                .lock()
                .map_err(|_| CoreError::HandlePoisoned("resident Qwen3.5 CUDA mutex poisoned"))?;

            let prefix_len_total = prompt_ids.len().saturating_sub(1);
            let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
            let default_digest = default_model_context_digest(ctx.model_fingerprint);
            let scope = resolve_prefix_cache_scope(
                opts,
                &default_digest,
                prefix_cache_enabled(),
                strict_serve_isolation_enabled(),
            );

            let (restored_prefix, substantial_lcp, candidates) = if let Some(ref sc) = scope {
                let mut restored = 0_usize;
                if prefix_len_total >= MIN_PREFIX_MATCH_LEN {
                    let CudaQwen35State {
                        session,
                        prefix_cache,
                        ..
                    } = &mut *st;
                    if let Some((snap, _prev, matched_len)) =
                        prefix_cache.find_best_prefix(sc.domain_id, &sc.context_digest, &prompt_u32)
                    {
                        if session.restore_prefix_snapshot(snap, sc.domain_id).is_ok() {
                            restored = matched_len;
                        }
                    }
                }
                let sub_lcp = st
                    .prefix_cache
                    .discover_lcp_boundary_with_ref_len(
                        sc.domain_id,
                        &sc.context_digest,
                        &prompt_u32,
                    )
                    .and_then(|(lcp, ref_len)| is_substantial_lcp(lcp, ref_len).then_some(lcp))
                    .filter(|&b| b <= prefix_len_total);
                let shared_hint = resolve_shared_prefix_hint_boundary(
                    &prompt_u32,
                    ctx.tokenizer,
                    opts.shared_prefix_hint.as_deref(),
                );
                // Capture pre-delimiter system-body root before `<|im_end|>\n` so recurrent
                // DeltaNet matches immediately when rolling context is appended inside system turn.
                let sys_body = resolve_pre_turn_end_system_body_boundary(
                    &prompt_u32,
                    ctx.tokenizer,
                    shared_hint,
                );
                let mut raw =
                    collect_pinned_prefix_boundaries(&prompt_u32, ctx.tokenizer, opts, None);
                if let Some(body) = sys_body {
                    raw.push(body);
                }
                if let Some(lcp) = sub_lcp {
                    raw.push(lcp);
                }
                let preferred_hint = sys_body.or(shared_hint);
                let pruned = prune_pinned_boundaries(&raw, preferred_hint, sub_lcp);
                st.prefix_cache.record_prompt_history(
                    sc.domain_id,
                    sc.context_digest.clone(),
                    &prompt_u32[..prefix_len_total],
                );
                (restored, sub_lcp, pruned)
            } else {
                (0_usize, None, Vec::new())
            };

            if restored_prefix == 0 {
                st.session.reset_state()?;
            }

            let mut cur_pos = restored_prefix;
            let mut captured_full_pinned = false;

            if let Some(ref sc) = scope {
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
                        if let Ok(snap) =
                            st.session.capture_prefix_snapshot(candidate, sc.domain_id)
                        {
                            if substantial_lcp == Some(candidate) {
                                st.prefix_cache.insert_promoted_lcp(
                                    sc.domain_id,
                                    sc.context_digest.clone(),
                                    prompt_u32[..candidate].to_vec(),
                                    Vec::new(),
                                    snap,
                                );
                            } else {
                                st.prefix_cache.insert_with_priority(
                                    sc.domain_id,
                                    sc.context_digest.clone(),
                                    prompt_u32[..candidate].to_vec(),
                                    Vec::new(),
                                    snap,
                                    true,
                                );
                            }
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
                        st.prefix_cache.insert_with_priority(
                            sc.domain_id,
                            sc.context_digest.clone(),
                            prompt_u32[..prefix_len_total].to_vec(),
                            Vec::new(),
                            snap,
                            false,
                        );
                    }
                }
            }

            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }

            let max_tokens = opts.max_tokens.max(1);
            let temperature = opts.temperature;
            let rep_pen = opts.effective_repetition_penalty();
            let use_json = opts.effective_json_grammar();
            let fast_argmax = !use_json
                && (!temperature.is_finite() || temperature <= 0.0)
                && (!rep_pen.is_finite() || rep_pen <= 1.0)
                && opts.presence_penalty == 0.0
                && opts.frequency_penalty == 0.0;
            let eos = ctx.tokenizer.eos_token();

            let mut validator = use_json
                .then(|| StreamingToolJsonValidator::for_schema(opts.json_schema.as_deref()));
            let mut emitter = StreamingUtf8Emitter::new(&opts.stop_sequences);
            let mut generated: Vec<TokenId> = Vec::with_capacity(max_tokens.min(1024));
            let mut rng = cur_pos as u64;
            let mut cur_tok = last_prompt;
            let mut ttft_ms = 0.0_f64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason: &'static str = "Length";

            for step in 0..max_tokens {
                let pos = cur_pos + step;
                if opts.is_cancelled() {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                load_token_emb_into(&mut st, ctx, cur_tok)?;
                let next_id = if fast_argmax {
                    let CudaQwen35State {
                        session,
                        emb_scratch,
                        ..
                    } = &mut *st;
                    session.step_token_argmax(emb_scratch, pos)?
                } else {
                    let mut logits = {
                        let CudaQwen35State {
                            session,
                            emb_scratch,
                            ..
                        } = &mut *st;
                        session.step_token_logits(emb_scratch, pos)?
                    };
                    if step > 0 {
                        apply_repetition_penalty(&mut logits, &generated, rep_pen);
                        apply_presence_frequency_penalties(
                            &mut logits,
                            &generated,
                            opts.presence_penalty,
                            opts.frequency_penalty,
                        );
                    }
                    if let Some(val) = validator.as_mut() {
                        select_constrained_token(&logits, ctx.tokenizer, eos, val)
                    } else if !temperature.is_finite() || temperature <= 0.0 {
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
                };

                if step == 0 {
                    ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                    t_first_tok = Some(Instant::now());
                }
                let next_tok = TokenId(next_id);
                if next_tok == eos {
                    finish_reason = "Eos";
                    break;
                }
                generated.push(next_tok);
                let piece = ctx.tokenizer.token_bytes(next_tok)?;
                if emitter.push_bytes(piece, &mut on_delta)? {
                    finish_reason = "Stop";
                    break;
                }
                cur_tok = next_tok;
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
                restored_prefix,
                generated_token_count: gen_count,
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
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::TokenId;

    use crate::qwen4_agent_cache::Qwen4GenerateOptions;
    use crate::qwen4_gguf::{QuantizedGgmlMatrix, Qwen4GenerateReport, Qwen4LayerWeights};
    use crate::qwen4_resident_wire::{DeltaCallback, ResidentBuildParams, ResidentRunContext};

    /// Stub driver for builds compiled without `feature = "cuda"`.
    #[derive(Debug)]
    pub(crate) struct ResidentQwen35CudaDriver;

    impl ResidentQwen35CudaDriver {
        #[must_use]
        pub(crate) fn resident_bytes(&self) -> usize {
            0
        }

        #[must_use]
        pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
            tensvode_model_ir::ResidentGpuBackend::Cuda { sm: 0, tp: 1 }
        }

        #[must_use]
        pub(crate) fn max_seq_len(&self) -> usize {
            0
        }

        #[allow(dead_code)]
        pub(crate) fn reset_state(&self) -> CoreResult<()> {
            Ok(())
        }

        pub(crate) fn step_token_logits(
            &self,
            _ctx: &ResidentRunContext<'_>,
            _token: TokenId,
            _pos: usize,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "resident Qwen3.5 CUDA driver requires feature = \"cuda\"",
            ))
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
            _ctx: &ResidentRunContext<'_>,
            _prompt_ids: &[TokenId],
            _opts: &Qwen4GenerateOptions,
            _on_delta: DeltaCallback<'_>,
        ) -> CoreResult<Qwen4GenerateReport> {
            Err(CoreError::Unsupported(
                "resident Qwen3.5 CUDA driver requires feature = \"cuda\"",
            ))
        }
    }

    #[allow(clippy::ptr_arg)]
    pub(crate) fn try_build_resident_qwen35_cuda_driver(
        _params: &ResidentBuildParams<'_>,
        _layers: &mut Vec<Qwen4LayerWeights>,
        _output_head: &mut Option<QuantizedGgmlMatrix>,
    ) -> CoreResult<Option<ResidentQwen35CudaDriver>> {
        Ok(None)
    }
}

pub(crate) use imp::{ResidentQwen35CudaDriver, try_build_resident_qwen35_cuda_driver};

#[cfg(all(test, feature = "cuda"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::imp::{matrix_compatible, resolve_qwen35_cuda_max_seq_len_with_override};
    use crate::qwen4_gguf::QuantizedGgmlMatrix;
    use crate::qwen4_prefix_cache::{
        BoundedPrefixLruCache, PrefixSnapshotHandle, prefix_cache_max_slots,
        qwen35_prefix_cache_max_bytes,
    };
    use crate::qwen4_resident_wire::DEFAULT_QWEN4_MAX_SEQ_LEN;

    struct DummyQ35Snap {
        bytes: usize,
        zeroed: bool,
    }

    impl PrefixSnapshotHandle for DummyQ35Snap {
        fn approx_bytes(&self) -> usize {
            self.bytes
        }

        fn zeroize_snapshot(&mut self) {
            self.zeroed = true;
        }
    }

    #[test]
    fn qwen35_cuda_max_seq_len_defaults_to_1m_and_honors_override() {
        assert_eq!(
            resolve_qwen35_cuda_max_seq_len_with_override(None),
            DEFAULT_QWEN4_MAX_SEQ_LEN
        );
        assert_eq!(
            resolve_qwen35_cuda_max_seq_len_with_override(Some("32768")),
            32_768
        );
        assert_eq!(
            resolve_qwen35_cuda_max_seq_len_with_override(Some("2000000")),
            DEFAULT_QWEN4_MAX_SEQ_LEN
        );
    }

    #[test]
    fn qwen35_cuda_matrix_compatibility_checks_q4k_q8_and_q4_0() {
        let q4k = QuantizedGgmlMatrix {
            in_dim: 256,
            out_dim: 4,
            ggml_type: 12,
            raw_bytes: vec![0_u8; 4 * 144],
        };
        assert!(matrix_compatible(&q4k, 4, 256));
        assert!(!matrix_compatible(&q4k, 5, 256));

        let q4_0 = QuantizedGgmlMatrix {
            in_dim: 64,
            out_dim: 2,
            ggml_type: 2,
            raw_bytes: vec![0_u8; 2 * 2 * 18],
        };
        assert!(matrix_compatible(&q4_0, 2, 64));

        let bad_bytes = QuantizedGgmlMatrix {
            in_dim: 256,
            out_dim: 4,
            ggml_type: 12,
            raw_bytes: vec![0_u8; 10],
        };
        assert!(!matrix_compatible(&bad_bytes, 4, 256));
    }

    #[test]
    fn qwen35_cuda_prefix_cache_retains_four_direction_roots_under_burst() {
        let mut cache = BoundedPrefixLruCache::with_limits(
            prefix_cache_max_slots().max(16),
            qwen35_prefix_cache_max_bytes(),
        );
        let domain = 7_u64;
        let digest = "qwen35-4b".to_string();
        let snap_bytes = 50 * 1024 * 1024;
        let roots: Vec<Vec<u32>> = (0..4_u32)
            .map(|dir| {
                let mut v = vec![100 + dir; 24];
                v.extend(1000..1020);
                v
            })
            .collect();
        for root in &roots {
            cache.insert_with_priority(
                domain,
                digest.clone(),
                root.clone(),
                Vec::new(),
                DummyQ35Snap {
                    bytes: snap_bytes,
                    zeroed: false,
                },
                true,
            );
        }
        // Burst 20 ephemeral leaves on direction 0; all 4 pinned roots must survive.
        for turn in 0..20_u32 {
            let mut leaf = roots[0].clone();
            leaf.extend(2000 + turn * 32..2032 + turn * 32);
            cache.insert_with_priority(
                domain,
                digest.clone(),
                leaf,
                Vec::new(),
                DummyQ35Snap {
                    bytes: snap_bytes,
                    zeroed: false,
                },
                false,
            );
        }
        for root in &roots {
            let mut probe = root.clone();
            probe.push(9999);
            assert!(
                cache.find_best_prefix(domain, &digest, &probe).is_some(),
                "pinned direction root must survive ephemeral leaf burst"
            );
        }
    }
}
