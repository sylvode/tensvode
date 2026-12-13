//! Zero-duplicate-RAM upload & execution bridge connecting `ShardedGgufReader` to
//! `MetalResidentInkling2Session` and optional sibling `MetalInkling2DsparkDrafter`
//! on Apple Silicon Metal.

use std::path::Path;
use std::sync::Mutex;

use tensvode_core_error::{CoreError, CoreResult};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_core_types::DeviceId;
use tensvode_loader_gguf::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_NVFP4, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GgufValue,
    Inkling2LoopMetadata, ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_metal_core::{
    DsparkConfig, DsparkLayerUpload, DsparkModelUpload, Ink2MoeQuantKind, Inkling2HeaderUpload,
    Inkling2LayerUpload, Inkling2LoopLayerUpload, Inkling2ResidentConfig,
    MetalInkling2DsparkDrafter, MetalResidentInkling2Session,
};

/// Result of one lossless speculative verification step (`1..=8` exact tokens).
#[derive(Clone, Debug)]
pub(crate) struct Inkling2SpecStepResult {
    /// Emitted verified tokens (guaranteed 100% greedy-exact, excludes `eos_token_id`).
    pub(crate) emitted: Vec<u32>,
    /// True if `eos_token_id` was encountered (KV + DSpark already advanced past EOS).
    pub(crate) hit_eos: bool,
    /// Next anchor token to evaluate if `!hit_eos` and budget remains.
    pub(crate) next_anchor: u32,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
struct ResidentInkling2Inner {
    session: MetalResidentInkling2Session,
    drafter: Option<MetalInkling2DsparkDrafter>,
    draft_k: usize,
    profile: bool,
    spec_steps: usize,
    spec_accepted_total: usize,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) struct ResidentInkling2Driver {
    inner: Mutex<ResidentInkling2Inner>,
    has_dspark: bool,
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub(crate) struct ResidentInkling2Driver;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
impl ResidentInkling2Driver {
    pub(crate) fn try_open(
        model_path: &Path,
        reader: &ShardedGgufReader,
        meta: &Inkling2LoopMetadata,
    ) -> CoreResult<Option<Self>> {
        if std::env::var("TV_INKLING2_CPU").ok().as_deref() == Some("1") {
            return Ok(None);
        }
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

        // Validate every layer's expert quantization format up front before allocating Metal memory.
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

        let header = Inkling2HeaderUpload {
            config,
            token_embd_q8,
            token_embd_norm,
            output_weight_q8,
            output_norm,
            output_res_query,
            loop_layers,
        };
        let session = MetalResidentInkling2Session::new_streaming(header, |i| {
            let is_swa = meta.sliding_window_pattern.get(i).copied().unwrap_or(true);
            let gu_name = format!("blk.{i}.ffn_gate_up_exps.weight");
            let gu_loc = reader
                .tensor_info(&gu_name)
                .ok_or_else(|| "missing ffn_gate_up_exps".to_string())?;
            let gu_kind = match gu_loc.ggml_type {
                GGML_TYPE_NVFP4 => Ink2MoeQuantKind::Nvfp4,
                GGML_TYPE_Q5_K => Ink2MoeQuantKind::Q5K,
                _ => return Err("unsupported gate_up quant".to_string()),
            };
            let dn_name = format!("blk.{i}.ffn_down_exps.weight");
            let dn_loc = reader
                .tensor_info(&dn_name)
                .ok_or_else(|| "missing ffn_down_exps".to_string())?;
            let dn_kind = match dn_loc.ggml_type {
                GGML_TYPE_NVFP4 => Ink2MoeQuantKind::Nvfp4,
                GGML_TYPE_Q8_0 => Ink2MoeQuantKind::Q80,
                _ => return Err("unsupported down quant".to_string()),
            };
            let ffn_gate_up_scales =
                try_read_f32_vec(reader, &format!("blk.{i}.ffn_gate_up_exps.scale"))
                    .map_err(|e| format!("{e}"))?
                    .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);
            let ffn_down_scales = try_read_f32_vec(reader, &format!("blk.{i}.ffn_down_exps.scale"))
                .map_err(|e| format!("{e}"))?
                .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);
            Ok(Inkling2LayerUpload {
                is_swa,
                attn_res_query: if i > 0 {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_res_query.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_norm_swa: if is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_q_inp_norm: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_q_inp_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_k_inp_norm: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_k_inp_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_v_inp_norm: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_v_inp_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_k_conv_proj: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_k_conv_proj.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_v_conv_proj: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_v_conv_proj.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                wq_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_q.weight"))
                    .map_err(|e| format!("{e}"))?,
                wk_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_k.weight"))
                    .map_err(|e| format!("{e}"))?,
                wv_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_v.weight"))
                    .map_err(|e| format!("{e}"))?,
                wo_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_output.weight"))
                    .map_err(|e| format!("{e}"))?,
                wqkv_gate_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_gate.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_rel_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_rel.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_sink_proj: read_f32_vec(reader, &format!("blk.{i}.attn_sink_proj.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_q_clip: read_f32_vec(reader, &format!("blk.{i}.attn_q_clip.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_rel_clip: read_f32_vec(reader, &format!("blk.{i}.attn_rel_clip.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_rel_bias: read_f32_vec(reader, &format!("blk.{i}.attn_rel_bias.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_k_conv: read_f32_vec(reader, &format!("blk.{i}.attn_k_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_v_conv: read_f32_vec(reader, &format!("blk.{i}.attn_v_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_post_conv: read_f32_vec(reader, &format!("blk.{i}.attn_post_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
                ffn_res_query: read_f32_vec(reader, &format!("blk.{i}.ffn_res_query.weight"))
                    .map_err(|e| format!("{e}"))?,
                ffn_norm: read_f32_vec(reader, &format!("blk.{i}.ffn_norm.weight"))
                    .map_err(|e| format!("{e}"))?,
                ffn_gate_inp: read_f32_vec(reader, &format!("blk.{i}.ffn_gate_inp.weight"))
                    .map_err(|e| format!("{e}"))?,
                exp_probs_b: try_read_f32_vec(reader, &format!("blk.{i}.exp_probs_b.bias"))
                    .map_err(|e| format!("{e}"))?,
                ffn_gate_up_kind: gu_kind,
                ffn_gate_up_bytes: reader
                    .read_tensor_raw_bytes(&gu_name)
                    .map_err(|e| format!("{e}"))?,
                ffn_gate_up_scales,
                ffn_down_kind: dn_kind,
                ffn_down_bytes: reader
                    .read_tensor_raw_bytes(&dn_name)
                    .map_err(|e| format!("{e}"))?,
                ffn_down_scales,
                ffn_post_conv: read_f32_vec(reader, &format!("blk.{i}.ffn_post_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
            })
        })
        .map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MetalResidentInkling2Session init failed",
        })?;

        let drafter = try_load_dspark_drafter(model_path, &session, keep_vocab, max_seq_len)?;
        let has_dspark = drafter.is_some();
        let max_k = drafter
            .as_ref()
            .map(MetalInkling2DsparkDrafter::max_draft_tokens)
            .unwrap_or(0);
        // Measured Apple Silicon M5 Max sweet spot for 128-expert Top-8 MoE verification is K=3 (M=4);
        // users can override up to max_k (7) via `TV_INKLING2_DRAFT_K`.
        let default_k = max_k.min(3);
        let draft_k = std::env::var("TV_INKLING2_DRAFT_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&k| k >= 1 && k <= max_k)
            .unwrap_or(default_k);
        let profile = std::env::var("TV_INKLING2_PROFILE")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);

        Ok(Some(Self {
            inner: Mutex::new(ResidentInkling2Inner {
                session,
                drafter,
                draft_k,
                profile,
                spec_steps: 0,
                spec_accepted_total: 0,
            }),
            has_dspark,
        }))
    }

    #[must_use]
    pub(crate) fn has_dspark(&self) -> bool {
        self.has_dspark
    }

    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.session.reset_state();
        if let Some(ref mut d) = guard.drafter {
            d.reset_state();
        }
        guard.spec_steps = 0;
        guard.spec_accepted_total = 0;
        Ok(())
    }

    pub(crate) fn seq_pos(&self) -> CoreResult<usize> {
        let guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        Ok(guard.session.seq_pos())
    }

    pub(crate) fn prefill_tokens(&self, tokens: &[u32]) -> CoreResult<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session, drafter, ..
        } = &mut *guard;
        if let Some(d) = drafter.as_mut() {
            for chunk in tokens.chunks(8) {
                let start_pos = session.seq_pos();
                session
                    .verify_tokens_batch(chunk, false, true)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Inkling2 Metal batched prefill failed",
                    })?;
                session
                    .commit_verified_batch(chunk.len())
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Inkling2 Metal prefill commit failed",
                    })?;
                d.inject_from_target(session, start_pos, chunk.len())
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "DSpark prefill context inject failed",
                    })?;
            }
            Ok(())
        } else {
            session
                .prefill_tokens_batch(tokens)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal prefill failed",
                })
        }
    }

    /// Evaluates the final prompt token, returning the first generated token and injecting
    /// its target features into DSpark when attached.
    pub(crate) fn step_first_token(&self, token_id: u32) -> CoreResult<u32> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session, drafter, ..
        } = &mut *guard;
        if let Some(d) = drafter.as_mut() {
            let start_pos = session.seq_pos();
            let toks = session
                .verify_tokens_batch(&[token_id], true, true)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal first-token verify failed",
                })?;
            session
                .commit_verified_batch(1)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal first-token commit failed",
                })?;
            d.inject_from_target(session, start_pos, 1)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "DSpark first-token context inject failed",
                })?;
            Ok(toks[0])
        } else {
            session
                .step_token_argmax(token_id)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal step_argmax failed",
                })
        }
    }

    pub(crate) fn step_argmax(&self, token_id: u32) -> CoreResult<u32> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard
            .session
            .step_token_argmax(token_id)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal step_argmax failed",
            })
    }

    /// Executes one lossless DSpark Block-8 draft + batched target verification + rollback step.
    pub(crate) fn speculative_step(
        &self,
        anchor_tok: u32,
        remaining_budget: usize,
        eos_token_id: u32,
    ) -> CoreResult<Inkling2SpecStepResult> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session,
            drafter,
            draft_k,
            profile,
            spec_steps,
            spec_accepted_total,
        } = &mut *guard;
        let Some(d) = drafter.as_mut() else {
            let next =
                session
                    .step_token_argmax(anchor_tok)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Inkling2 Metal step_argmax failed",
                    })?;
            if next == eos_token_id {
                let _ = session.prefill_tokens_batch(&[eos_token_id]);
                return Ok(Inkling2SpecStepResult {
                    emitted: Vec::new(),
                    hit_eos: true,
                    next_anchor: next,
                });
            }
            return Ok(Inkling2SpecStepResult {
                emitted: vec![next],
                hit_eos: false,
                next_anchor: next,
            });
        };

        let anchor_pos = session.seq_pos();
        let n_draft = (*draft_k).min(remaining_budget.saturating_sub(1));
        if n_draft == 0 {
            let targets = session
                .verify_tokens_batch(&[anchor_tok], true, true)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal 1-token verify failed",
                })?;
            d.commit_and_inject(session, anchor_pos, 1)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "DSpark fused 1-token commit+inject failed",
                })?;
            let next = targets[0];
            if next == eos_token_id {
                let eos_pos = session.seq_pos();
                let _ = session.verify_tokens_batch(&[eos_token_id], false, true);
                let _ = d.commit_and_inject(session, eos_pos, 1);
                return Ok(Inkling2SpecStepResult {
                    emitted: Vec::new(),
                    hit_eos: true,
                    next_anchor: next,
                });
            }
            return Ok(Inkling2SpecStepResult {
                emitted: vec![next],
                hit_eos: false,
                next_anchor: next,
            });
        }

        // 1. Draft n_draft tokens on GPU with DSpark Block-8.
        let drafts = d
            .draft_block(session, anchor_tok, anchor_pos, n_draft)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "DSpark draft_block failed",
            })?;

        // 2. Verify [anchor_tok, draft_1..draft_{n_draft}] in ONE batched target GPU pass!
        let mut block = Vec::with_capacity(1 + n_draft);
        block.push(anchor_tok);
        block.extend_from_slice(&drafts);
        let targets = session
            .verify_tokens_batch(&block, true, true)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal batched verify failed",
            })?;

        // 3. Exact lossless greedy verification.
        let mut raw_emitted = Vec::with_capacity(1 + n_draft);
        let mut n_matched = 0_usize;
        for i in 0..n_draft {
            let tgt = targets[i];
            raw_emitted.push(tgt);
            if tgt == drafts[i] {
                n_matched += 1;
            } else {
                break;
            }
        }
        if n_matched == n_draft {
            raw_emitted.push(targets[n_draft]);
        }

        // Truncate at EOS or remaining_budget and compute exact commit length.
        let mut emitted = Vec::with_capacity(raw_emitted.len());
        let mut hit_eos = false;
        let mut eos_was_in_block = false;
        for (idx, &tok) in raw_emitted.iter().enumerate() {
            if emitted.len() >= remaining_budget {
                break;
            }
            if tok == eos_token_id {
                hit_eos = true;
                eos_was_in_block = idx < n_matched;
                break;
            }
            emitted.push(tok);
        }

        // Number of input tokens in `block` whose KV/conv/DSpark state must be committed:
        // - Normal: `emitted.len()` tokens were generated from `block[0..emitted.len()]`.
        // - If `hit_eos && eos_was_in_block`: `block[emitted.len() + 1]` IS `eos_token_id`,
        //   so committing `emitted.len() + 2` leaves KV/DSpark right after EOS!
        // - If `hit_eos && !eos_was_in_block`: commit `emitted.len() + 1` then feed EOS.
        let n_commit = if hit_eos {
            if eos_was_in_block {
                emitted.len() + 2
            } else {
                emitted.len() + 1
            }
        } else {
            emitted.len()
        };

        d.commit_and_inject(session, anchor_pos, n_commit)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "DSpark fused commit_and_inject failed",
            })?;

        if hit_eos && !eos_was_in_block {
            let eos_pos = session.seq_pos();
            let _ = session.verify_tokens_batch(&[eos_token_id], false, true);
            let _ = d.commit_and_inject(session, eos_pos, 1);
        }

        *spec_steps += 1;
        *spec_accepted_total += raw_emitted.len();
        if *profile {
            let avg = (*spec_accepted_total as f64) / (*spec_steps as f64);
            eprintln!(
                "[dspark-spec] step={} matched={}/{} emitted={} avg_tok_per_step={avg:.2}",
                *spec_steps,
                n_matched,
                n_draft,
                raw_emitted.len()
            );
        }

        let next_anchor = emitted.last().copied().unwrap_or(eos_token_id);
        Ok(Inkling2SpecStepResult {
            emitted,
            hit_eos,
            next_anchor,
        })
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
impl ResidentInkling2Driver {
    pub(crate) fn try_open(
        _model_path: &Path,
        _reader: &ShardedGgufReader,
        _meta: &Inkling2LoopMetadata,
    ) -> CoreResult<Option<Self>> {
        let _ = (
            GGML_TYPE_BF16,
            GGML_TYPE_F16,
            GGML_TYPE_NVFP4,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q8_0,
            GgufValue::Bool(false),
            decode_ggml_bytes_to_f32,
            ggml_tensor_byte_len,
            Mutex::<()>::new(()),
        );
        Ok(None)
    }

    #[must_use]
    pub(crate) fn has_dspark(&self) -> bool {
        false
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

    pub(crate) fn step_first_token(&self, _token_id: u32) -> CoreResult<u32> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn step_argmax(&self, _token_id: u32) -> CoreResult<u32> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn speculative_step(
        &self,
        _anchor_tok: u32,
        _remaining_budget: usize,
        _eos_token_id: u32,
    ) -> CoreResult<Inkling2SpecStepResult> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn discover_dspark_path(model_path: &Path) -> Option<std::path::PathBuf> {
    if std::env::var("TV_INKLING2_DRAFT").ok().as_deref() == Some("0") {
        return None;
    }
    if let Ok(explicit) = std::env::var("TV_INKLING2_DRAFT_GGUF") {
        let p = std::path::PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let entries = std::fs::read_dir(dir).ok()?;
    let mut candidates: Vec<std::path::PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        let lower = n.to_ascii_lowercase();
                        lower.starts_with("dspark") && lower.ends_with(".gguf")
                    })
                    .unwrap_or(false)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn try_load_dspark_drafter(
    model_path: &Path,
    target: &MetalResidentInkling2Session,
    target_vocab_size: usize,
    max_seq_len: usize,
) -> CoreResult<Option<MetalInkling2DsparkDrafter>> {
    let Some(draft_path) = discover_dspark_path(model_path) else {
        return Ok(None);
    };
    let reader = match ShardedGgufReader::open(&draft_path) {
        Ok(r) => r,
        Err(_) => return Ok(None),
    };
    let meta = reader.metadata();
    let arch = match meta.get("general.architecture") {
        Some(GgufValue::Str(s)) => s.as_str(),
        _ => return Ok(None),
    };
    if arch != "dflash" {
        return Ok(None);
    }
    let get_usize = |key: &str, default: usize| -> usize {
        match meta.get(key) {
            Some(GgufValue::U32(v)) => *v as usize,
            Some(GgufValue::U64(v)) => *v as usize,
            Some(GgufValue::I32(v)) if *v >= 0 => *v as usize,
            _ => default,
        }
    };
    let get_f32 = |key: &str, default: f32| -> f32 {
        match meta.get(key) {
            Some(GgufValue::F32(v)) => *v,
            Some(GgufValue::F64(v)) => *v as f32,
            _ => default,
        }
    };
    let block_count = get_usize("dflash.block_count", 3);
    let n_embd = get_usize("dflash.embedding_length", 2304);
    let n_ff = get_usize("dflash.feed_forward_length", 9216);
    let n_head = get_usize("dflash.attention.head_count", 24);
    let n_head_kv = get_usize("dflash.attention.head_count_kv", 8);
    let head_dim = get_usize("dflash.attention.key_length", 128);
    let block_size = get_usize("dflash.block_size", 8);
    let sliding_window = get_usize("dflash.attention.sliding_window", 1025);
    let rms_norm_eps = get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    let rope_freq_base = get_f32("dflash.rope.freq_base", 1_000_000.0);
    let is_swa_layer = match meta.get("dflash.attention.sliding_window_pattern") {
        Some(GgufValue::Array(arr)) if arr.len() == block_count => arr
            .iter()
            .map(|v| matches!(v, GgufValue::Bool(true)))
            .collect(),
        _ => vec![false; block_count],
    };
    let n_target = match meta.get("dflash.target_layers") {
        Some(GgufValue::Array(arr)) => arr.len(),
        _ => 4,
    };

    let w1_loc = match reader.tensor_info("markov_w1.weight") {
        Some(loc) => loc,
        None => return Ok(None),
    };
    let markov_rank = w1_loc.dims[0];
    let vocab_size = w1_loc.dims[1].min(target_vocab_size);

    let token_embd_norm = read_f32_vec(&reader, "token_embd_norm.weight")?;
    let mask_embd = read_f32_vec(&reader, "mask_embd.weight")?;
    let output_norm = read_f32_vec(&reader, "output_norm.weight")?;
    let markov_ctx_mix = read_f32_vec(&reader, "markov_ctx_mix.weight")?;
    let markov_ctx_norm = read_f32_vec(&reader, "markov_ctx_norm.weight")?;
    let joint_proj_f16 = read_tensor_as_f16_bytes(&reader, "joint_proj.weight")?;
    let joint_proj_bias = read_f32_vec(&reader, "joint_proj.bias")?;
    let markov_w1_f16 = read_tensor_as_f16_bytes(&reader, "markov_w1.weight")?;
    let markov_w2_q8 = read_tensor_as_q8_0_bytes(&reader, "markov_w2.weight", markov_rank)?;
    let markov_w2_bias = read_f32_vec(&reader, "markov_w2.bias")?;

    let mut layers = Vec::with_capacity(block_count);
    for i in 0..block_count {
        layers.push(DsparkLayerUpload {
            ctx_mix: read_f32_vec(&reader, &format!("blk.{i}.ctx_mix.weight"))?,
            ctx_norm: read_f32_vec(&reader, &format!("blk.{i}.ctx_norm.weight"))?,
            attn_k_ctx_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k_ctx.weight"))?,
            attn_v_ctx_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v_ctx.weight"))?,
            attn_k_ctx_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_k_ctx_norm.weight"))?,
            attn_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_norm.weight"))?,
            wq_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_q.weight"))?,
            wk_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k.weight"))?,
            wv_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v.weight"))?,
            attn_q_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_q_norm.weight"))?,
            attn_k_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_k_norm.weight"))?,
            wo_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_output.weight"))?,
            ffn_norm: read_f32_vec(&reader, &format!("blk.{i}.ffn_norm.weight"))?,
            ffn_gate_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_gate.weight"))?,
            ffn_up_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_up.weight"))?,
            ffn_down_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_down.weight"))?,
        });
    }

    let upload = DsparkModelUpload {
        config: DsparkConfig {
            block_count,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            block_size,
            markov_rank,
            n_target,
            sliding_window,
            is_swa_layer,
            rms_norm_eps,
            rope_freq_base,
            max_seq_len,
        },
        token_embd_norm,
        mask_embd,
        output_norm,
        markov_ctx_mix,
        markov_ctx_norm,
        joint_proj_f16,
        joint_proj_bias,
        markov_w1_f16,
        markov_w2_q8,
        markov_w2_bias,
        layers,
    };

    let drafter =
        MetalInkling2DsparkDrafter::new(target, upload).map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MetalInkling2DsparkDrafter init failed",
        })?;
    Ok(Some(drafter))
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let m = mant | 0x0080_0000;
        let half = 1_u32 << (shift - 1);
        let rem = m & ((1_u32 << shift) - 1);
        let q = m >> shift;
        let inc = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + inc) as u16);
    }
    let rem = mant & 0x1FFF;
    let q = mant >> 13;
    let inc = u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    let res = (((new_exp as u32) << 10) + q + inc).min(0x7C00);
    sign | (res as u16)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn read_tensor_as_f16_bytes(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<u8>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required dspark tensor",
        ))?;
    let raw = reader.read_tensor_raw_bytes(name)?;
    if loc.ggml_type == GGML_TYPE_F16 {
        return Ok(raw);
    }
    if loc.ggml_type == GGML_TYPE_BF16 {
        let mut out = Vec::with_capacity(raw.len());
        for chunk in raw.chunks_exact(2) {
            let bf = u16::from_le_bytes([chunk[0], chunk[1]]);
            let f = f32::from_bits((bf as u32) << 16);
            out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
        }
        return Ok(out);
    }
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("tensor count overflow"))?;
    }
    let vals = decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    Ok(out)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn read_tensor_as_q8_0_bytes(
    reader: &ShardedGgufReader,
    name: &str,
    row_len: usize,
) -> CoreResult<Vec<u8>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required dspark tensor",
        ))?;
    let raw = reader.read_tensor_raw_bytes(name)?;
    if loc.ggml_type == GGML_TYPE_Q8_0 {
        return Ok(raw);
    }
    let blocks_per_row = row_len.div_ceil(32);
    let n_rows = loc.dims.get(1).copied().unwrap_or(1);
    let mut out = Vec::with_capacity(n_rows * blocks_per_row * 34);
    let mut blk_vals = [0.0_f32; 32];
    if loc.ggml_type == GGML_TYPE_BF16 {
        for r in 0..n_rows {
            let row_off = r * row_len * 2;
            for b in 0..blocks_per_row {
                let mut amax = 0.0_f32;
                for (j, slot) in blk_vals.iter_mut().enumerate() {
                    let k = b * 32 + j;
                    let v = if k < row_len {
                        let o = row_off + k * 2;
                        let bf = u16::from_le_bytes([raw[o], raw[o + 1]]);
                        f32::from_bits((bf as u32) << 16)
                    } else {
                        0.0
                    };
                    *slot = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let d = amax / 127.0_f32;
                let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for &v in &blk_vals {
                    let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
        }
        return Ok(out);
    }
    let count = n_rows * row_len;
    let vals = decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?;
    for r in 0..n_rows {
        let row = &vals[r * row_len..(r + 1) * row_len];
        for b in 0..blocks_per_row {
            let mut amax = 0.0_f32;
            for (j, slot) in blk_vals.iter_mut().enumerate() {
                let k = b * 32 + j;
                let v = if k < row_len { row[k] } else { 0.0 };
                *slot = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0_f32;
            let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0 };
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for &v in &blk_vals {
                let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    Ok(out)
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
