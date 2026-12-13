//! Zero-duplicate-RAM upload & execution bridge connecting `ShardedGgufReader` to
//! `MetalResidentInkling2Session` on Apple Silicon Metal.

use std::sync::Mutex;

use tensvode_core_error::{CoreError, CoreResult};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_core_types::DeviceId;
use tensvode_loader_gguf::{
    GGML_TYPE_NVFP4, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, Inkling2LoopMetadata, ShardedGgufReader,
    decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_metal_core::{
    Ink2MoeQuantKind, Inkling2LayerUpload, Inkling2LoopLayerUpload, Inkling2ModelUpload,
    Inkling2ResidentConfig, MetalResidentInkling2Session,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) struct ResidentInkling2Driver {
    session: Mutex<MetalResidentInkling2Session>,
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub(crate) struct ResidentInkling2Driver;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
impl ResidentInkling2Driver {
    pub(crate) fn try_open(
        reader: &ShardedGgufReader,
        meta: &Inkling2LoopMetadata,
    ) -> CoreResult<Option<Self>> {
        if std::env::var("TV_INKLING2_CPU").ok().as_deref() == Some("1") {
            return Ok(None);
        }
        // Verify required tensor quantization compatibility for resident Metal path.
        let emb_loc = reader
            .tensor_info("token_embd.weight")
            .ok_or(CoreError::ArtifactCorrupted("missing token_embd.weight"))?;
        let out_loc = reader
            .tensor_info("output.weight")
            .ok_or(CoreError::ArtifactCorrupted("missing output.weight"))?;
        if emb_loc.ggml_type != GGML_TYPE_Q8_0 || out_loc.ggml_type != GGML_TYPE_Q8_0 {
            return Ok(None);
        }

        let max_seq_len = std::env::var("TV_INKLING2_MAX_SEQ_LEN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(8192);

        let token_embd_q8 = reader.read_tensor_raw_bytes("token_embd.weight")?;
        let token_embd_norm = read_f32_vec(reader, "token_embd_norm.weight")?;

        let mut output_weight_q8 = reader.read_tensor_raw_bytes("output.weight")?;
        let out_row_bytes = ggml_tensor_byte_len(GGML_TYPE_Q8_0, meta.embedding_length)?;
        let keep_vocab = meta.vocab_size_unpadded.min(out_loc.dims[1]);
        output_weight_q8.truncate(out_row_bytes * keep_vocab);

        let output_norm = read_f32_vec(reader, "output_norm.weight")?;
        let output_res_query = read_f32_vec(reader, "output_res_query.weight")?;

        let mut layers = Vec::with_capacity(meta.block_count);
        for i in 0..meta.block_count {
            let is_swa = meta.sliding_window_pattern.get(i).copied().unwrap_or(true);
            let wq = reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_q.weight"))?;
            let wk = reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k.weight"))?;
            let wv = reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v.weight"))?;
            let wo = reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_output.weight"))?;
            let wqkv_gate = reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_gate.weight"))?;
            let attn_rel = reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_rel.weight"))?;

            let gu_name = format!("blk.{i}.ffn_gate_up_exps.weight");
            let gu_loc = reader
                .tensor_info(&gu_name)
                .ok_or(CoreError::ArtifactCorrupted("missing ffn_gate_up_exps"))?;
            let gu_kind = match gu_loc.ggml_type {
                GGML_TYPE_NVFP4 => Ink2MoeQuantKind::Nvfp4,
                GGML_TYPE_Q5_K => Ink2MoeQuantKind::Q5K,
                _ => return Ok(None),
            };
            let dn_name = format!("blk.{i}.ffn_down_exps.weight");
            let dn_loc = reader
                .tensor_info(&dn_name)
                .ok_or(CoreError::ArtifactCorrupted("missing ffn_down_exps"))?;
            let dn_kind = match dn_loc.ggml_type {
                GGML_TYPE_NVFP4 => Ink2MoeQuantKind::Nvfp4,
                GGML_TYPE_Q8_0 => Ink2MoeQuantKind::Q80,
                _ => return Ok(None),
            };

            let ffn_gate_up_scales =
                try_read_f32_vec(reader, &format!("blk.{i}.ffn_gate_up_exps.scale"))?
                    .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);
            let ffn_down_scales =
                try_read_f32_vec(reader, &format!("blk.{i}.ffn_down_exps.scale"))?
                    .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);

            layers.push(Inkling2LayerUpload {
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
                wq_q8: wq,
                wk_q8: wk,
                wv_q8: wv,
                wo_q8: wo,
                wqkv_gate_q8: wqkv_gate,
                attn_rel_q8: attn_rel,
                attn_sink_proj: read_f32_vec(reader, &format!("blk.{i}.attn_sink_proj.weight"))?,
                attn_q_clip: read_f32_vec(reader, &format!("blk.{i}.attn_q_clip.weight"))?,
                attn_rel_clip: read_f32_vec(reader, &format!("blk.{i}.attn_rel_clip.weight"))?,
                attn_rel_bias: read_f32_vec(reader, &format!("blk.{i}.attn_rel_bias.weight"))?,
                attn_k_conv: read_f32_vec(reader, &format!("blk.{i}.attn_k_conv.weight"))?,
                attn_v_conv: read_f32_vec(reader, &format!("blk.{i}.attn_v_conv.weight"))?,
                attn_post_conv: read_f32_vec(reader, &format!("blk.{i}.attn_post_conv.weight"))?,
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
            });
        }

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
            loop_layers.push(Inkling2LoopLayerUpload {
                msg_query,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            });
        }

        let config = Inkling2ResidentConfig {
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

        let upload = Inkling2ModelUpload {
            config,
            token_embd_q8,
            token_embd_norm,
            output_weight_q8,
            output_norm,
            output_res_query,
            layers,
            loop_layers,
        };
        let session =
            MetalResidentInkling2Session::new(upload).map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MetalResidentInkling2Session init failed",
            })?;
        Ok(Some(Self {
            session: Mutex::new(session),
        }))
    }

    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        let mut guard = self.session.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.reset_state();
        Ok(())
    }

    pub(crate) fn seq_pos(&self) -> CoreResult<usize> {
        let guard = self.session.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        Ok(guard.seq_pos())
    }

    pub(crate) fn prefill_tokens(&self, tokens: &[u32]) -> CoreResult<()> {
        let mut guard = self.session.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard
            .prefill_tokens_batch(tokens)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal prefill failed",
            })
    }

    pub(crate) fn step_argmax(&self, token_id: u32) -> CoreResult<u32> {
        let mut guard = self.session.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard
            .step_token_argmax(token_id)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal step_argmax failed",
            })
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
impl ResidentInkling2Driver {
    pub(crate) fn try_open(
        _reader: &ShardedGgufReader,
        _meta: &Inkling2LoopMetadata,
    ) -> CoreResult<Option<Self>> {
        let _ = (
            GGML_TYPE_NVFP4,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q8_0,
            decode_ggml_bytes_to_f32,
            ggml_tensor_byte_len,
            Mutex::<()>::new(()),
        );
        Ok(None)
    }

    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        Ok(())
    }

    pub(crate) fn seq_pos(&self) -> CoreResult<usize> {
        Ok(0)
    }

    pub(crate) fn prefill_tokens(&self, _tokens: &[u32]) -> CoreResult<()> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn step_argmax(&self, _token_id: u32) -> CoreResult<u32> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn read_f32_vec(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted("missing required tensor"))?;
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("tensor count overflow"))?;
    }
    let raw = reader.read_tensor_raw_bytes(name)?;
    decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn try_read_f32_vec(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_f32_vec(reader, name)?))
}
