//! Zero-duplicate-RAM streaming CUDA upload & execution bridge connecting `ShardedGgufReader`
//! to `CudaResidentInkling2Session` on NVIDIA GPUs (SM70 V100..SM120 Blackwell).

use std::path::Path;
use std::sync::{Arc, Mutex};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;
use tensvode_cuda_core::{
    CudaBackendHandle, CudaInk2MoeQuantKind, CudaInkling2Config, CudaInkling2HeaderUpload,
    CudaInkling2LayerUpload, CudaInkling2LoopLayerUpload, CudaResidentInkling2Session,
};
use tensvode_loader_gguf::{
    GGML_TYPE_NVFP4, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, Inkling2LoopMetadata, ShardedGgufReader,
    decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};

use crate::inkling2_resident_wire::{Inkling2SpecStepResult, SessionLeaseGate, SessionLeaseGuard};

struct CudaInkling2Inner {
    session: CudaResidentInkling2Session,
    cached_tokens: Vec<u32>,
    last_first_token: Option<u32>,
    max_seq_len: usize,
}

pub(crate) struct CudaResidentInkling2Driver {
    session_gate: SessionLeaseGate,
    inner: Mutex<CudaInkling2Inner>,
    sm_arch: u16,
    effective_tp_size: u16,
}

fn read_f32_vec(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required Inkling2 tensor",
        ))?;
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count.checked_mul(d).ok_or(CoreError::InvalidLayout(
            "Inkling2 tensor element count overflow",
        ))?;
    }
    let raw = reader.read_tensor_raw_bytes(name)?;
    decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)
}

fn try_read_f32_vec(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_f32_vec(reader, name)?))
}

impl CudaResidentInkling2Driver {
    pub(crate) fn try_open(
        _model_path: &Path,
        reader: &ShardedGgufReader,
        meta: &Inkling2LoopMetadata,
    ) -> CoreResult<Option<Self>> {
        if matches!(
            std::env::var("TV_INKLING2_CPU").unwrap_or_default().trim(),
            "1" | "true"
        ) || matches!(
            std::env::var("TV_DISABLE_CUDA").unwrap_or_default().trim(),
            "1" | "true"
        ) || matches!(
            std::env::var("TV_CUDA_INKLING2_RESIDENT")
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

        let emb_loc = reader
            .tensor_info("token_embd.weight")
            .ok_or(CoreError::ArtifactCorrupted("missing token_embd.weight"))?;
        let out_loc = reader
            .tensor_info("output.weight")
            .ok_or(CoreError::ArtifactCorrupted("missing output.weight"))?;
        if emb_loc.ggml_type != GGML_TYPE_Q8_0 || out_loc.ggml_type != GGML_TYPE_Q8_0 {
            return Ok(None);
        }

        // Validate per-layer expert formats before allocating VRAM.
        for i in 0..meta.block_count {
            let gu_loc = reader
                .tensor_info(&format!("blk.{i}.ffn_gate_up_exps.weight"))
                .ok_or(CoreError::ArtifactCorrupted("missing ffn_gate_up_exps"))?;
            if !matches!(gu_loc.ggml_type, GGML_TYPE_NVFP4 | GGML_TYPE_Q5_K) {
                return Ok(None);
            }
            let dn_loc = reader
                .tensor_info(&format!("blk.{i}.ffn_down_exps.weight"))
                .ok_or(CoreError::ArtifactCorrupted("missing ffn_down_exps"))?;
            if !matches!(dn_loc.ggml_type, GGML_TYPE_NVFP4 | GGML_TYPE_Q8_0) {
                return Ok(None);
            }
        }

        // Default global KV budget adapts cleanly to 24-32 GB (8192) vs 80+ GB (32768).
        let default_seq = if total_vram >= 64 * 1024 * 1024 * 1024 {
            32_768
        } else {
            8_192
        };
        let max_seq_len = std::env::var("TV_INKLING2_MAX_SEQ_LEN")
            .ok()
            .or_else(|| std::env::var("TV_MAX_SEQ_LEN").ok())
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(default_seq);

        let token_embd_q8 = reader.read_tensor_raw_bytes("token_embd.weight")?;
        let token_embd_norm = read_f32_vec(reader, "token_embd_norm.weight")?;

        let mut output_weight_q8 = reader.read_tensor_raw_bytes("output.weight")?;
        let out_row_bytes = ggml_tensor_byte_len(GGML_TYPE_Q8_0, meta.embedding_length)?;
        let keep_vocab = meta.vocab_size_unpadded.min(out_loc.dims[1]);
        output_weight_q8.truncate(out_row_bytes * keep_vocab);

        let output_norm = read_f32_vec(reader, "output_norm.weight")?;
        let output_res_query = read_f32_vec(reader, "output_res_query.weight")?;

        let mut loop_layers = Vec::with_capacity(meta.loop_end - meta.loop_start);
        for ip in meta.loop_start..meta.loop_end {
            let msg_query = read_f32_vec(reader, &format!("blk.{ip}.loop_msg_query.weight"))?;
            let names = ["q", "k", "v", "ffn"];
            let mut cd = Vec::with_capacity(4);
            let mut cg = Vec::with_capacity(4);
            let mut cf = Vec::with_capacity(4);
            for cn in names {
                cd.push(read_f32_vec(
                    reader,
                    &format!("blk.{ip}.loop_{cn}_ctrl_down.weight"),
                )?);
                cg.push(read_f32_vec(
                    reader,
                    &format!("blk.{ip}.loop_{cn}_ctrl_gain.weight"),
                )?);
                cf.push(read_f32_vec(
                    reader,
                    &format!("blk.{ip}.loop_{cn}_ctrl_forget.weight"),
                )?);
            }
            let ctrl_down: [Vec<f32>; 4] = cd
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 ctrl_down"))?;
            let ctrl_gain: [Vec<f32>; 4] = cg
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 ctrl_gain"))?;
            let ctrl_forget: [Vec<f32>; 4] = cf
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 ctrl_forget"))?;
            loop_layers.push(CudaInkling2LoopLayerUpload {
                msg_query,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            });
        }

        let config = CudaInkling2Config {
            block_count: meta.block_count,
            loop_start: meta.loop_start,
            loop_end: meta.loop_end,
            loop_count: meta.loop_count,
            loop_gate_rank: meta.loop_gate_rank,
            attn_res_block_size: meta.attn_res_block_size,
            n_embd: meta.embedding_length,
            n_ff_exp: meta.expert_feed_forward_length,
            n_expert: meta.expert_count,
            n_expert_used: meta.expert_used_count,
            n_head: meta.head_count.first().copied().unwrap_or(24),
            n_head_kv: meta.head_count_kv.first().copied().unwrap_or(8),
            head_dim: meta.key_length,
            d_rel: meta.relative_length,
            rel_extent: meta.relative_extent,
            sliding_window: meta.sliding_window,
            shortconv_l_cache: meta.shortconv_l_cache,
            vocab_size_unpadded: keep_vocab,
            max_seq_len,
            rms_norm_eps: meta.rms_norm_eps,
            qk_clip: meta.qk_clip,
            rel_clip: meta.relative_clip,
            log_scale_floor: meta.log_scale_floor,
            log_scale_alpha: meta.log_scale_alpha,
            expert_weights_scale: meta.expert_weights_scale,
            situ_beta: meta.situ_beta,
            situ_linear_beta: meta.situ_linear_beta,
            final_logit_softcapping: meta.final_logit_softcapping,
        };

        let header = CudaInkling2HeaderUpload {
            config,
            token_embd_q8,
            token_embd_norm,
            output_weight_q8,
            output_norm,
            output_res_query,
            loop_layers,
        };

        let session = CudaResidentInkling2Session::new_streaming(
            Arc::clone(&driver),
            primary_ctx,
            sm,
            header,
            |i| {
                let is_swa = meta.sliding_window_pattern.get(i).copied().unwrap_or(true);
                let gu_name = format!("blk.{i}.ffn_gate_up_exps.weight");
                let gu_loc = reader
                    .tensor_info(&gu_name)
                    .ok_or(CoreError::ArtifactCorrupted("missing ffn_gate_up_exps"))?;
                let gu_kind = match gu_loc.ggml_type {
                    GGML_TYPE_NVFP4 => CudaInk2MoeQuantKind::Nvfp4,
                    GGML_TYPE_Q5_K => CudaInk2MoeQuantKind::Q5K,
                    _ => return Err(CoreError::Unsupported("unsupported Inkling2 gate_up quant")),
                };
                let dn_name = format!("blk.{i}.ffn_down_exps.weight");
                let dn_loc = reader
                    .tensor_info(&dn_name)
                    .ok_or(CoreError::ArtifactCorrupted("missing ffn_down_exps"))?;
                let dn_kind = match dn_loc.ggml_type {
                    GGML_TYPE_NVFP4 => CudaInk2MoeQuantKind::Nvfp4,
                    GGML_TYPE_Q8_0 => CudaInk2MoeQuantKind::Q80,
                    _ => return Err(CoreError::Unsupported("unsupported Inkling2 down quant")),
                };
                let ffn_gate_up_scales =
                    try_read_f32_vec(reader, &format!("blk.{i}.ffn_gate_up_exps.scale"))?
                        .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);
                let ffn_down_scales =
                    try_read_f32_vec(reader, &format!("blk.{i}.ffn_down_exps.scale"))?
                        .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);
                Ok(CudaInkling2LayerUpload {
                    is_swa,
                    attn_res_query: if i > 0 {
                        Some(read_f32_vec(
                            reader,
                            &format!("blk.{i}.attn_res_query.weight"),
                        )?)
                    } else {
                        None
                    },
                    attn_norm_swa: if is_swa {
                        Some(read_f32_vec(reader, &format!("blk.{i}.attn_norm.weight"))?)
                    } else {
                        None
                    },
                    attn_q_inp_norm: if !is_swa {
                        Some(read_f32_vec(
                            reader,
                            &format!("blk.{i}.attn_q_inp_norm.weight"),
                        )?)
                    } else {
                        None
                    },
                    attn_k_inp_norm: if !is_swa {
                        Some(read_f32_vec(
                            reader,
                            &format!("blk.{i}.attn_k_inp_norm.weight"),
                        )?)
                    } else {
                        None
                    },
                    attn_v_inp_norm: if !is_swa {
                        Some(read_f32_vec(
                            reader,
                            &format!("blk.{i}.attn_v_inp_norm.weight"),
                        )?)
                    } else {
                        None
                    },
                    attn_k_conv_proj: if !is_swa {
                        Some(read_f32_vec(
                            reader,
                            &format!("blk.{i}.attn_k_conv_proj.weight"),
                        )?)
                    } else {
                        None
                    },
                    attn_v_conv_proj: if !is_swa {
                        Some(read_f32_vec(
                            reader,
                            &format!("blk.{i}.attn_v_conv_proj.weight"),
                        )?)
                    } else {
                        None
                    },
                    wq_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_q.weight"))?,
                    wk_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k.weight"))?,
                    wv_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v.weight"))?,
                    wo_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_output.weight"))?,
                    wqkv_gate_q8: reader
                        .read_tensor_raw_bytes(&format!("blk.{i}.attn_gate.weight"))?,
                    attn_rel_q8: reader
                        .read_tensor_raw_bytes(&format!("blk.{i}.attn_rel.weight"))?,
                    attn_sink_proj: read_f32_vec(
                        reader,
                        &format!("blk.{i}.attn_sink_proj.weight"),
                    )?,
                    attn_q_clip: read_f32_vec(reader, &format!("blk.{i}.attn_q_clip.weight"))?,
                    attn_rel_clip: read_f32_vec(reader, &format!("blk.{i}.attn_rel_clip.weight"))?,
                    attn_rel_bias: read_f32_vec(reader, &format!("blk.{i}.attn_rel_bias.weight"))?,
                    attn_k_conv: read_f32_vec(reader, &format!("blk.{i}.attn_k_conv.weight"))?,
                    attn_v_conv: read_f32_vec(reader, &format!("blk.{i}.attn_v_conv.weight"))?,
                    attn_post_conv: read_f32_vec(
                        reader,
                        &format!("blk.{i}.attn_post_conv.weight"),
                    )?,
                    ffn_res_query: read_f32_vec(reader, &format!("blk.{i}.ffn_res_query.weight"))?,
                    ffn_norm: read_f32_vec(reader, &format!("blk.{i}.ffn_norm.weight"))?,
                    ffn_gate_inp: read_f32_vec(reader, &format!("blk.{i}.ffn_gate_inp.weight"))?,
                    exp_probs_b: try_read_f32_vec(reader, &format!("blk.{i}.exp_probs_b.bias"))?,
                    ffn_gate_up_kind: gu_kind,
                    ffn_gate_up_bytes: reader.read_tensor_raw_bytes(&gu_name)?,
                    ffn_gate_up_scales,
                    ffn_down_kind: dn_kind,
                    ffn_down_bytes: reader.read_tensor_raw_bytes(&dn_name)?,
                    ffn_down_scales,
                    ffn_post_conv: read_f32_vec(reader, &format!("blk.{i}.ffn_post_conv.weight"))?,
                })
            },
        )?;

        eprintln!(
            "[tv-cuda-inkling2] full GPU-resident MoE active: {} max_seq={} vram={:.2} GiB compiler={}",
            gpu_name,
            max_seq_len,
            session.allocated_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            session.compiler_used(),
        );

        let sm_arch = u16::from(sm.major) * 10 + u16::from(sm.minor);
        Ok(Some(Self {
            session_gate: SessionLeaseGate::new(),
            inner: Mutex::new(CudaInkling2Inner {
                session,
                cached_tokens: Vec::new(),
                last_first_token: None,
                max_seq_len,
            }),
            sm_arch,
            effective_tp_size: 1,
        }))
    }

    #[must_use]
    pub(crate) fn has_dspark(&self) -> bool {
        false
    }

    #[must_use]
    pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
        tensvode_model_ir::ResidentGpuBackend::Cuda {
            sm: self.sm_arch,
            tp: self.effective_tp_size,
        }
    }

    pub(crate) fn acquire_session_lease(&self) -> CoreResult<SessionLeaseGuard<'_>> {
        self.session_gate.acquire()
    }

    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        guard.session.reset_state()?;
        guard.cached_tokens.clear();
        guard.last_first_token = None;
        Ok(())
    }

    pub(crate) fn reset_live_state_preserve_prefix_cache(&self) -> CoreResult<()> {
        self.reset_state()
    }

    pub(crate) fn prepare_prefill_with_prefix_cache(
        &self,
        prompt_u32: &[u32],
        _anchor_positions: &[usize],
        allow_cached_first: bool,
    ) -> CoreResult<(usize, Option<u32>)> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        let prefill_end = prompt_u32.len().saturating_sub(1);
        let cached_len = guard.cached_tokens.len();
        if allow_cached_first
            && cached_len > 0
            && cached_len == prompt_u32.len()
            && cached_len == guard.session.seq_pos()
            && guard.cached_tokens.as_slice() == prompt_u32
        {
            if let Some(first_tok) = guard.last_first_token {
                return Ok((cached_len, Some(first_tok)));
            }
        }
        let start_idx = if cached_len > 0
            && cached_len <= prefill_end
            && cached_len == guard.session.seq_pos()
            && prompt_u32.starts_with(&guard.cached_tokens)
        {
            guard.last_first_token = None;
            cached_len
        } else {
            guard.session.reset_state()?;
            guard.cached_tokens.clear();
            guard.last_first_token = None;
            0
        };
        if start_idx < prefill_end {
            let delta = &prompt_u32[start_idx..prefill_end];
            guard.session.prefill_tokens(delta)?;
            guard.cached_tokens.extend_from_slice(delta);
        }
        Ok((start_idx, None))
    }

    pub(crate) fn seq_pos(&self) -> CoreResult<usize> {
        let guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        Ok(guard.session.seq_pos())
    }

    pub(crate) fn remaining_ctx_tokens(&self) -> CoreResult<usize> {
        let guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        Ok(guard.max_seq_len.saturating_sub(guard.session.seq_pos()))
    }

    #[allow(dead_code)]
    pub(crate) fn max_seq_len(&self) -> usize {
        self.inner.lock().map(|g| g.max_seq_len).unwrap_or(8_192)
    }

    pub(crate) fn prefill_tokens(&self, tokens: &[u32]) -> CoreResult<()> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        guard.last_first_token = None;
        guard.session.prefill_tokens(tokens)?;
        guard.cached_tokens.extend_from_slice(tokens);
        Ok(())
    }

    pub(crate) fn prefill_embeddings(
        &self,
        _embeds: &[f32],
        _n_embd: usize,
        _apply_embd_norm: bool,
    ) -> CoreResult<()> {
        Err(CoreError::Unsupported(
            "prefill_embeddings not yet enabled on CUDA Inkling2 resident engine",
        ))
    }

    pub(crate) fn step_first_token(&self, token_id: u32) -> CoreResult<u32> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        let tok = guard.session.step_token_argmax(token_id)?;
        guard.cached_tokens.push(token_id);
        guard.last_first_token = Some(tok);
        Ok(tok)
    }

    pub(crate) fn step_argmax(&self, token_id: u32) -> CoreResult<u32> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        guard.last_first_token = None;
        let tok = guard.session.step_token_argmax(token_id)?;
        guard.cached_tokens.push(token_id);
        Ok(tok)
    }

    pub(crate) fn step_logits(&self, token_id: u32) -> CoreResult<Vec<f32>> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        guard.last_first_token = None;
        let logits = guard.session.step_token_logits(token_id)?;
        guard.cached_tokens.push(token_id);
        Ok(logits)
    }

    pub(crate) fn step_logits_and_hidden(&self, token_id: u32) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        guard.last_first_token = None;
        let out = guard.session.step_token_logits_and_hidden(token_id)?;
        guard.cached_tokens.push(token_id);
        Ok(out)
    }

    pub(crate) fn step_loop1_hidden_no_lm_head(&self, token_id: u32) -> CoreResult<Vec<f32>> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        guard.last_first_token = None;
        let hidden = guard.session.step_token_loop1_hidden_no_lm_head(token_id)?;
        guard.cached_tokens.clear();
        Ok(hidden)
    }

    pub(crate) fn set_pass1_to_pass2_writeback(
        &self,
        gate_scalar: f32,
        delta: &[f32],
    ) -> CoreResult<()> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident CUDA mutex poisoned",
        })?;
        guard
            .session
            .set_pass1_to_pass2_writeback(gate_scalar, delta)
    }

    pub(crate) fn apply_expert_keep_mask(
        &self,
        _layer_keep_masks: &std::collections::BTreeMap<usize, Vec<usize>>,
    ) -> CoreResult<()> {
        Err(CoreError::Unsupported(
            "apply_expert_keep_mask not yet enabled on CUDA Inkling2 resident engine",
        ))
    }

    pub(crate) fn step_token_router_trace(
        &self,
        _token_id: u32,
    ) -> CoreResult<Vec<crate::inkling2_gguf::Inkling2SlotRouterTrace>> {
        Err(CoreError::Unsupported(
            "step_token_router_trace not yet enabled on CUDA Inkling2 resident engine",
        ))
    }

    pub(crate) fn dspark_stats(&self) -> (usize, usize) {
        (0, 0)
    }

    pub(crate) fn speculative_step(
        &self,
        anchor_tok: u32,
        _remaining_budget: usize,
        eos_token_id: u32,
    ) -> CoreResult<Inkling2SpecStepResult> {
        let next = self.step_argmax(anchor_tok)?;
        if next == eos_token_id {
            let _ = self.prefill_tokens(&[eos_token_id]);
            return Ok(Inkling2SpecStepResult {
                emitted: Vec::new(),
                hit_eos: true,
                next_anchor: next,
            });
        }
        Ok(Inkling2SpecStepResult {
            emitted: vec![next],
            hit_eos: false,
            next_anchor: next,
        })
    }
}
