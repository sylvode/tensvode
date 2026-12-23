//! Apple Silicon Metal GPU-resident accelerator bridge for `Inkling2CausalDecodeSession` and
//! full-graph batched prefill/decode via [`tensvode_metal_core::MetalInk2BatchedCausalGraph`].
//!
//! Keeps all physical layers' BF16 attention/router/controller weights, zero-copy UMA per-group-32
//! (`Group32Q4` / `Group32Q2`) MoE expert slabs, and BF16 LM-head resident in `MTLBuffer`
//! (`StorageModeShared`) allocations, executing multi-token prompt prefill in 2 `MTLCommandBuffer`s
//! per 128-token tile (and Loop-1 extraction in 1 `MTLCommandBuffer` per tile) with fail-closed
//! error propagation and zero silent CPU fallback.

#[cfg(all(feature = "metal", target_os = "macos"))]
mod imp {
    use std::sync::Arc;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_engine_core::realtime::CancellationToken;
    use tensvode_metal_core::{
        Ds41SharedBuffer, MetalInk2BatchedCausalGraph, MetalInk2CausalGraphConfig,
        MetalInk2HostSlotRef, MetalInk2LayerInit, MetalInk2LoopLayerInit, MetalInkling2CausalExec,
        gpu_ds41_recommended_working_set_bytes,
    };
    use tensvode_model_head::{JevMoRDecisionHead, ZeroInitGatedWritebackModule};

    use crate::inkling2_fused_decode::{
        Inkling2CausalComputeAccel, Inkling2CausalDecodeSession, Inkling2CausalStepOutput,
        compute_batch_jev_and_writeback, rms_norm_with_weight,
    };
    use crate::inkling2_fused_tvqpack::Inkling2WritebackEvalMode;
    use crate::inkling2_group_quant::{Inkling2ExpertQuantFormat, Inkling2PackedExpertSlab};
    use crate::inkling2_native_bridge::{INKLING2_CONTEXT_BASELINE_1M, Inkling2WorkingWeights};

    #[inline]
    fn f32_to_bf16_rne(v: f32) -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let lsb = (bits >> 16) & 1;
        let rounding_bias = 0x7FFF_u32 + lsb;
        (bits.wrapping_add(rounding_bias) >> 16) as u16
    }

    struct Bf16ResidentMat {
        buf: Arc<Ds41SharedBuffer>,
        rows: usize,
        cols: usize,
    }

    impl Bf16ResidentMat {
        fn upload_f32(w: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
            let expected = rows
                .checked_mul(cols)
                .ok_or(CoreError::InvalidLayout("Metal BF16 matrix size overflow"))?;
            if w.len() != expected {
                return Err(CoreError::InvalidLayout(
                    "Metal BF16 matrix length mismatch",
                ));
            }
            let bf16: Vec<u16> = w.iter().copied().map(f32_to_bf16_rne).collect();
            let buf = Arc::new(Ds41SharedBuffer::from_u16_slice(&bf16)?);
            Ok(Self { buf, rows, cols })
        }

        #[inline]
        fn as_tuple(&self) -> (&Ds41SharedBuffer, usize, usize) {
            (&self.buf, self.rows, self.cols)
        }
    }

    struct MetalLayerResident {
        wq: Bf16ResidentMat,
        wk: Bf16ResidentMat,
        wv: Bf16ResidentMat,
        wo: Bf16ResidentMat,
        sink: Bf16ResidentMat,
        rel: Option<Bf16ResidentMat>,
        gate: Option<Bf16ResidentMat>,
        router: Bf16ResidentMat,
        w13_packed: Arc<Ds41SharedBuffer>,
        w13_scales: Arc<Ds41SharedBuffer>,
        w13_exp_bytes: u64,
        w13_exp_groups: u64,
        w2_packed: Arc<Ds41SharedBuffer>,
        w2_scales: Arc<Ds41SharedBuffer>,
        w2_exp_bytes: u64,
        w2_exp_groups: u64,
        expert_bits: u32,
    }

    struct MetalLoopCtrlResident {
        down: Bf16ResidentMat,
        gain: Bf16ResidentMat,
        forget: Bf16ResidentMat,
    }

    /// Apple Silicon Metal GPU-resident causal & Loop-1 accelerator for `Inkling2FusedRuntime`.
    pub struct MetalInkling2CausalResident {
        exec: MetalInkling2CausalExec,
        graph: MetalInk2BatchedCausalGraph,
        layers: Vec<MetalLayerResident>,
        loop_ctrls: Vec<[MetalLoopCtrlResident; 4]>,
        lm_head: Bf16ResidentMat,
        hidden_size: usize,
        intermediate_size: usize,
        loaded_session_uid: u64,
        loaded_pos: usize,
        loaded_full_causal: bool,
    }

    impl MetalInkling2CausalResident {
        /// Uploads dense layer projections, cross-pass controllers, and LM-head into UMA Metal
        /// `MTLBuffer`s, promotes packed per-group-32 MoE slabs into zero-copy shared UMA
        /// `MTLBuffer`s in place, and compiles the full-graph batched prefill/decode pipelines.
        pub(crate) fn try_build_in_place(
            weights: &mut Inkling2WorkingWeights,
        ) -> CoreResult<Option<Self>> {
            if std::env::var("TV_INKLING2_CAUSAL_FORCE_CPU")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            {
                return Ok(None);
            }
            if gpu_ds41_recommended_working_set_bytes().is_none() {
                return Ok(None);
            }

            let spec = &weights.spec;
            let h = spec.hidden_size;
            let q_dim = spec.q_dim();
            let kv_dim = spec.kv_dim();
            let n_head = spec.num_attention_heads;
            let d_rel = weights.causal_global.relative_length.max(1);
            let n_exp = spec.n_routed_experts;
            let max_top_k = spec.num_experts_per_tok.min(n_exp).max(1);
            let inter = spec.intermediate_size;
            let vocab = spec.vocab_size;

            let exec = MetalInkling2CausalExec::try_new(
                h, q_dim, kv_dim, n_head, d_rel, inter, max_top_k, vocab,
            )?;

            let n_threads = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4);
            let fallback_fmt = Inkling2ExpertQuantFormat::default_from_env();

            let mut layers = Vec::with_capacity(weights.layers.len());
            for l in &mut weights.layers {
                let rel = match l.causal.attn_rel_proj.as_deref() {
                    Some(r) => Some(Bf16ResidentMat::upload_f32(r, n_head * d_rel, h)?),
                    None => None,
                };
                let gate = match l.causal.attn_gate_proj.as_deref() {
                    Some(g) => Some(Bf16ResidentMat::upload_f32(g, q_dim, h)?),
                    None => None,
                };
                if l.packed_w13.is_none() {
                    let s13 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                        &l.experts_w13,
                        2 * inter,
                        h,
                        fallback_fmt,
                        n_threads,
                    )?;
                    l.packed_w13 = Some(s13);
                }
                if l.packed_w2.is_none() {
                    let s2 = Inkling2PackedExpertSlab::pack_from_f32_experts(
                        &l.experts_w2,
                        h,
                        inter,
                        fallback_fmt,
                        n_threads,
                    )?;
                    l.packed_w2 = Some(s2);
                }
                let s13 = l
                    .packed_w13
                    .as_mut()
                    .ok_or(CoreError::InvalidLayout("missing packed_w13 slab"))?;
                let expert_bits = u32::from(s13.format.bits());
                let w13_exp_bytes = s13.expert_packed_bytes as u64;
                let w13_exp_groups = s13.expert_groups as u64;
                let (w13_packed, w13_scales) = s13.promote_to_metal_shared()?;

                let s2 = l
                    .packed_w2
                    .as_mut()
                    .ok_or(CoreError::InvalidLayout("missing packed_w2 slab"))?;
                if u32::from(s2.format.bits()) != expert_bits {
                    return Err(CoreError::InvalidLayout(
                        "Metal MoE w13/w2 expert_bits mismatch",
                    ));
                }
                let w2_exp_bytes = s2.expert_packed_bytes as u64;
                let w2_exp_groups = s2.expert_groups as u64;
                let (w2_packed, w2_scales) = s2.promote_to_metal_shared()?;

                layers.push(MetalLayerResident {
                    wq: Bf16ResidentMat::upload_f32(&l.wq_du, q_dim, h)?,
                    wk: Bf16ResidentMat::upload_f32(&l.wk_dv, kv_dim, h)?,
                    wv: Bf16ResidentMat::upload_f32(&l.wv_dv, kv_dim, h)?,
                    wo: Bf16ResidentMat::upload_f32(&l.wo_ud, h, q_dim)?,
                    sink: Bf16ResidentMat::upload_f32(&l.causal.attn_sink_proj, n_head, h)?,
                    rel,
                    gate,
                    router: Bf16ResidentMat::upload_f32(&l.router_weight, n_exp, h)?,
                    w13_packed,
                    w13_scales,
                    w13_exp_bytes,
                    w13_exp_groups,
                    w2_packed,
                    w2_scales,
                    w2_exp_bytes,
                    w2_exp_groups,
                    expert_bits,
                });
            }

            let mut loop_ctrls = Vec::with_capacity(weights.causal_global.loop_layers.len());
            for lw in &weights.causal_global.loop_layers {
                let mut arr = Vec::with_capacity(4);
                for c in &lw.ctrls {
                    arr.push(MetalLoopCtrlResident {
                        down: Bf16ResidentMat::upload_f32(&c.ctrl_down, c.rank, 2 * h)?,
                        gain: Bf16ResidentMat::upload_f32(&c.ctrl_gain, h, c.rank)?,
                        forget: Bf16ResidentMat::upload_f32(&c.ctrl_forget, h, c.rank)?,
                    });
                }
                let [c0, c1, c2, c3]: [MetalLoopCtrlResident; 4] = arr
                    .try_into()
                    .map_err(|_| CoreError::InvalidLayout("loop controller slot count != 4"))?;
                loop_ctrls.push([c0, c1, c2, c3]);
            }

            let lm_head = Bf16ResidentMat::upload_f32(&weights.lm_head, vocab, h)?;

            let g = &weights.causal_global;
            let cfg = MetalInk2CausalGraphConfig {
                hidden_size: h,
                num_hidden_layers: weights.layers.len(),
                loop_start: spec.loop_start.min(weights.layers.len()),
                loop_end: spec.loop_end.min(weights.layers.len()),
                num_passes: spec.num_passes.max(1),
                gate_rank: spec.gate_rank.max(1),
                num_attention_heads: n_head,
                num_key_value_heads: spec.num_key_value_heads.max(1),
                head_dim: spec.head_dim,
                n_routed_experts: n_exp,
                num_experts_per_tok: max_top_k,
                intermediate_size: inter,
                route_scale: spec.route_scale,
                vocab_size: vocab,
                unpadded_vocab_size: spec.effective_unpadded_vocab(),
                rms_norm_eps: spec.rms_norm_eps,
                sliding_window_size: spec.sliding_window_size.max(1),
                attn_res_block_size: spec.attn_res_block_size.max(1),
                sconv_kernel_size: spec.sconv_kernel_size.max(1),
                d_rel,
                qk_clip: g.qk_clip,
                relative_clip: g.relative_clip,
                log_scale_floor: g.log_scale_floor.max(1),
                log_scale_alpha: g.log_scale_alpha,
                situ_beta: g.situ_beta,
                situ_linear_beta: g.situ_linear_beta,
                final_logit_softcapping: g.final_logit_softcapping,
                context_limit: (spec.context_baseline_tokens as usize)
                    .max(INKLING2_CONTEXT_BASELINE_1M as usize),
            };

            let layer_inits: Vec<MetalInk2LayerInit<'_>> = weights
                .layers
                .iter()
                .zip(layers.iter())
                .map(|(wl, ml)| {
                    let cp = &wl.causal;
                    MetalInk2LayerInit {
                        is_swa: cp.is_swa,
                        rel_extent: cp.rel_extent,
                        attn_res_query: cp.attn_res_query.as_deref(),
                        ffn_res_query: &cp.ffn_res_query,
                        attn_q_norm: cp.attn_q_inp_norm.as_deref().unwrap_or(&wl.attn_norm),
                        attn_k_norm: cp.attn_k_inp_norm.as_deref().unwrap_or(&wl.attn_norm),
                        attn_v_norm: cp.attn_v_inp_norm.as_deref().unwrap_or(&wl.attn_norm),
                        mlp_norm: &wl.mlp_norm,
                        attn_k_conv: &cp.attn_k_conv,
                        attn_v_conv: &cp.attn_v_conv,
                        attn_k_conv_proj: cp.attn_k_conv_proj.as_deref(),
                        attn_v_conv_proj: cp.attn_v_conv_proj.as_deref(),
                        attn_post_conv: &cp.attn_post_conv,
                        ffn_post_conv: &cp.ffn_post_conv,
                        attn_q_clip: &cp.attn_q_clip,
                        attn_rel_clip: &cp.attn_rel_clip,
                        attn_rel_bias: &cp.attn_rel_bias,
                        router_bias: &wl.router_bias,
                        wq_bf16: Arc::clone(&ml.wq.buf),
                        wk_bf16: Arc::clone(&ml.wk.buf),
                        wv_bf16: Arc::clone(&ml.wv.buf),
                        wo_bf16: Arc::clone(&ml.wo.buf),
                        sink_bf16: Arc::clone(&ml.sink.buf),
                        rel_bf16: ml.rel.as_ref().map(|m| Arc::clone(&m.buf)),
                        gate_bf16: ml.gate.as_ref().map(|m| Arc::clone(&m.buf)),
                        router_bf16: Arc::clone(&ml.router.buf),
                        w13_packed: Arc::clone(&ml.w13_packed),
                        w13_scales: Arc::clone(&ml.w13_scales),
                        w13_exp_bytes: ml.w13_exp_bytes,
                        w13_exp_groups: ml.w13_exp_groups,
                        w2_packed: Arc::clone(&ml.w2_packed),
                        w2_scales: Arc::clone(&ml.w2_scales),
                        w2_exp_bytes: ml.w2_exp_bytes,
                        w2_exp_groups: ml.w2_exp_groups,
                        expert_bits: ml.expert_bits,
                    }
                })
                .collect();

            let loop_inits: Vec<MetalInk2LoopLayerInit<'_>> = g
                .loop_layers
                .iter()
                .zip(loop_ctrls.iter())
                .map(|(lw, mc)| MetalInk2LoopLayerInit {
                    msg_query: &lw.msg_query,
                    ctrls: [
                        (
                            Arc::clone(&mc[0].down.buf),
                            Arc::clone(&mc[0].gain.buf),
                            Arc::clone(&mc[0].forget.buf),
                        ),
                        (
                            Arc::clone(&mc[1].down.buf),
                            Arc::clone(&mc[1].gain.buf),
                            Arc::clone(&mc[1].forget.buf),
                        ),
                        (
                            Arc::clone(&mc[2].down.buf),
                            Arc::clone(&mc[2].gain.buf),
                            Arc::clone(&mc[2].forget.buf),
                        ),
                        (
                            Arc::clone(&mc[3].down.buf),
                            Arc::clone(&mc[3].gain.buf),
                            Arc::clone(&mc[3].forget.buf),
                        ),
                    ],
                })
                .collect();

            let graph = MetalInk2BatchedCausalGraph::try_new(
                cfg,
                &layer_inits,
                &loop_inits,
                &g.output_res_query,
                &weights.final_norm,
                Arc::clone(&lm_head.buf),
            )?;

            Ok(Some(Self {
                exec,
                graph,
                layers,
                loop_ctrls,
                lm_head,
                hidden_size: h,
                intermediate_size: inter,
                loaded_session_uid: 0,
                loaded_pos: 0,
                loaded_full_causal: false,
            }))
        }

        fn ensure_session_loaded(
            &mut self,
            session: &Inkling2CausalDecodeSession,
            require_full_causal: bool,
        ) -> CoreResult<()> {
            let compatible_mode = if require_full_causal {
                self.loaded_full_causal
            } else {
                true
            };
            if self.loaded_session_uid == session.uid
                && self.loaded_pos == session.pos
                && compatible_mode
            {
                return Ok(());
            }
            if session.pos == 0 && session.slots.iter().all(|s| s.pos_cache.is_empty()) {
                self.graph.reset_slots();
            } else {
                let refs: Vec<MetalInk2HostSlotRef<'_>> = session
                    .slots
                    .iter()
                    .map(|s| MetalInk2HostSlotRef {
                        k_flat: &s.k_flat,
                        v_flat: &s.v_flat,
                        pos_cache: &s.pos_cache,
                        k_conv_hist: &s.k_conv.buf,
                        v_conv_hist: &s.v_conv.buf,
                        attn_post_hist: &s.attn_post_conv.buf,
                        ffn_post_hist: &s.ffn_post_conv.buf,
                    })
                    .collect();
                self.graph.import_host_slots(&refs)?;
            }
            self.loaded_session_uid = session.uid;
            self.loaded_pos = session.pos;
            self.loaded_full_causal = require_full_causal;
            Ok(())
        }

        fn build_norm_embeddings(weights: &Inkling2WorkingWeights, chunk: &[u32]) -> Vec<f32> {
            let h = weights.spec.hidden_size;
            let eps = weights.spec.rms_norm_eps;
            let max_tok = (weights.embed_tokens.len() / h.max(1)).saturating_sub(1);
            let mut batch = Vec::with_capacity(chunk.len() * h);
            for &tid in chunk {
                let idx = (tid as usize).min(max_tok);
                let raw = &weights.embed_tokens[idx * h..(idx + 1) * h];
                let normed = rms_norm_with_weight(raw, &weights.causal_global.embed_norm, eps);
                batch.extend_from_slice(&normed);
            }
            batch
        }

        /// Executes causal Loop-1 (`Prelude + Pass 1`, zero Pass 2/3/Postlude/LM-Head) across
        /// `tokens` in `128`-token batched Metal chunks (`1` `MTLCommandBuffer` per tile),
        /// advancing `session` and returning the terminal token's `loop1_hidden`.
        pub(crate) fn prefill_loop1_batch(
            &mut self,
            session: &mut Inkling2CausalDecodeSession,
            weights: &Inkling2WorkingWeights,
            tokens: &[u32],
        ) -> CoreResult<Vec<f32>> {
            if tokens.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "empty token slice in MetalInkling2CausalResident::prefill_loop1_batch",
                ));
            }
            if session.pos.saturating_add(tokens.len()) > session.context_limit {
                return Err(CoreError::ResourceExhausted(
                    "Inkling2CausalDecodeSession reached context_limit",
                ));
            }
            self.ensure_session_loaded(session, false)?;
            self.loaded_full_causal = false;

            let tile_m = self.graph.tile_size().max(1);
            let h = weights.spec.hidden_size;
            let end = weights.spec.loop_end.min(weights.layers.len());
            let mut last_loop1 = Vec::new();

            for chunk in tokens.chunks(tile_m) {
                let batch_m = chunk.len();
                let start_pos = session.pos;
                let norm_emb = Self::build_norm_embeddings(weights, chunk);
                let loop1_batch = match self
                    .graph
                    .run_chunk_pass0(start_pos, &norm_emb, batch_m, true)
                {
                    Ok(v) => v,
                    Err(e) => {
                        self.loaded_session_uid = 0;
                        return Err(e);
                    }
                };
                for (slot_idx, slot) in session.slots.iter_mut().enumerate().take(end) {
                    let prev_len = slot.pos_cache.len();
                    self.graph.sync_slot_tail_to_host(
                        slot_idx,
                        prev_len,
                        batch_m,
                        &mut slot.k_flat,
                        &mut slot.v_flat,
                        &mut slot.pos_cache,
                        &mut slot.k_conv.buf,
                        &mut slot.v_conv.buf,
                        &mut slot.attn_post_conv.buf,
                        &mut slot.ffn_post_conv.buf,
                    );
                }
                session.pos = start_pos + batch_m;
                self.loaded_pos = session.pos;
                last_loop1 = loop1_batch[(batch_m - 1) * h..batch_m * h].to_vec();
            }
            Ok(last_loop1)
        }

        /// Executes scratch causal Loop-1 (`Prelude + Pass 1`, zero Pass 2/3/Postlude/LM-Head and
        /// zero host KV copyback) from `pos = 0` across `tokens`, returning `[tokens.len(), h]`
        /// per-position Loop-1 hidden vectors for sliding-window `/v1/decisions` risk probing.
        pub(crate) fn prefill_loop1_window_sequence(
            &mut self,
            weights: &Inkling2WorkingWeights,
            tokens: &[u32],
        ) -> CoreResult<Vec<f32>> {
            if tokens.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "empty token slice in MetalInkling2CausalResident::prefill_loop1_window_sequence",
                ));
            }
            self.loaded_session_uid = 0;
            self.loaded_pos = 0;
            self.loaded_full_causal = false;
            self.graph.reset_slots();

            let tile_m = self.graph.tile_size().max(1);
            let h = weights.spec.hidden_size;
            let mut all_loop1 = Vec::with_capacity(tokens.len() * h);
            let mut start_pos = 0_usize;

            for chunk in tokens.chunks(tile_m) {
                let batch_m = chunk.len();
                let norm_emb = Self::build_norm_embeddings(weights, chunk);
                let loop1_batch = match self
                    .graph
                    .run_chunk_pass0(start_pos, &norm_emb, batch_m, true)
                {
                    Ok(v) => v,
                    Err(e) => {
                        self.loaded_session_uid = 0;
                        return Err(e);
                    }
                };
                all_loop1.extend_from_slice(&loop1_batch);
                start_pos += batch_m;
            }
            self.loaded_session_uid = 0;
            Ok(all_loop1)
        }

        /// Executes full 3-pass causal prefill or single-step decode across `tokens` in `128`-token
        /// batched Metal chunks (`2` `MTLCommandBuffer`s per tile, including embedded Loop-1
        /// `JevMoRDecisionHead` + `layer=17, pass=2` gated writeback), syncing updated KV/ShortConv
        /// tails back into `session` fail-closed.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn prefill_or_step_causal_batch(
            &mut self,
            session: &mut Inkling2CausalDecodeSession,
            weights: &Inkling2WorkingWeights,
            tokens: &[u32],
            mode: Inkling2WritebackEvalMode,
            embedded_head: Option<&JevMoRDecisionHead>,
            embedded_writeback: Option<&ZeroInitGatedWritebackModule>,
            compute_last_logits: bool,
            cancel: Option<&CancellationToken>,
        ) -> CoreResult<Inkling2CausalStepOutput> {
            if tokens.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "empty token slice in MetalInkling2CausalResident::prefill_or_step_causal_batch",
                ));
            }
            if session.pos.saturating_add(tokens.len()) > session.context_limit {
                return Err(CoreError::ResourceExhausted(
                    "Inkling2CausalDecodeSession reached context_limit",
                ));
            }
            if let Some(wb) = embedded_writeback
                && (wb.site_id.pass < 2 || wb.site_id.site_name != "loop.pass_end")
            {
                self.loaded_session_uid = 0;
                let last_idx = tokens.len() - 1;
                let mut last_out = None;
                for (i, &tok) in tokens.iter().enumerate() {
                    if cancel.is_some_and(CancellationToken::is_cancelled) {
                        return Err(CoreError::Cancelled(
                            "fused Inkling2 TVQPACK prefill cancelled",
                        ));
                    }
                    let out = session.step_token_with_accel(
                        weights,
                        tok,
                        mode,
                        embedded_head,
                        embedded_writeback,
                        compute_last_logits && i == last_idx,
                        Some(self as &mut dyn Inkling2CausalComputeAccel),
                    )?;
                    if i == last_idx {
                        last_out = Some(out);
                    }
                }
                return last_out.ok_or(CoreError::InvalidLayout(
                    "Metal sequential fallback produced no output",
                ));
            }

            if std::env::var("TV_INKLING2_METAL_FORCE_SEQ")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            {
                self.loaded_session_uid = 0;
                let last_idx = tokens.len() - 1;
                let mut last_out = None;
                for (i, &tok) in tokens.iter().enumerate() {
                    if cancel.is_some_and(CancellationToken::is_cancelled) {
                        return Err(CoreError::Cancelled(
                            "fused Inkling2 TVQPACK prefill cancelled",
                        ));
                    }
                    let out = session.step_token_with_accel(
                        weights,
                        tok,
                        mode,
                        embedded_head,
                        embedded_writeback,
                        compute_last_logits && i == last_idx,
                        Some(self as &mut dyn Inkling2CausalComputeAccel),
                    )?;
                    if i == last_idx {
                        last_out = Some(out);
                    }
                }
                return last_out.ok_or(CoreError::InvalidLayout(
                    "Metal sequential mode produced no output",
                ));
            }

            self.ensure_session_loaded(session, true)?;

            let tile_m = self.graph.tile_size().max(1);
            let h = weights.spec.hidden_size;
            let wb_site_opt = embedded_writeback.map(|w| w.site_id.clone());
            let mut total_head_calls = 0_usize;
            let mut total_head_clones = 0_usize;
            let mut last_out = None;
            let mut offset = 0_usize;

            while offset < tokens.len() {
                if cancel.is_some_and(CancellationToken::is_cancelled) {
                    return Err(CoreError::Cancelled(
                        "fused Inkling2 TVQPACK prefill cancelled",
                    ));
                }
                let end_off = (offset + tile_m).min(tokens.len());
                let chunk = &tokens[offset..end_off];
                let batch_m = chunk.len();
                let is_last_chunk = end_off == tokens.len();
                let want_logits = is_last_chunk && compute_last_logits;
                let start_pos = session.pos;
                let norm_emb = Self::build_norm_embeddings(weights, chunk);

                let loop1_batch = match self
                    .graph
                    .run_chunk_pass0(start_pos, &norm_emb, batch_m, false)
                {
                    Ok(v) => v,
                    Err(e) => {
                        self.loaded_session_uid = 0;
                        return Err(e);
                    }
                };

                let (
                    wb_site_pair,
                    wb_deltas,
                    last_decision,
                    wb_applied,
                    eff_alpha,
                    h_calls,
                    h_clones,
                ) = match compute_batch_jev_and_writeback(
                    &loop1_batch,
                    batch_m,
                    h,
                    mode,
                    embedded_head,
                    embedded_writeback,
                ) {
                    Ok(res) => res,
                    Err(e) => {
                        self.loaded_session_uid = 0;
                        return Err(e);
                    }
                };
                total_head_calls += h_calls;
                total_head_clones += h_clones;

                let (final_hidden, logits) = match self.graph.run_chunk_remaining_passes(
                    start_pos,
                    batch_m,
                    wb_site_pair,
                    wb_deltas.as_deref(),
                    want_logits,
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        self.loaded_session_uid = 0;
                        return Err(e);
                    }
                };

                for (slot_idx, slot) in session.slots.iter_mut().enumerate() {
                    let prev_len = slot.pos_cache.len();
                    self.graph.sync_slot_tail_to_host(
                        slot_idx,
                        prev_len,
                        batch_m,
                        &mut slot.k_flat,
                        &mut slot.v_flat,
                        &mut slot.pos_cache,
                        &mut slot.k_conv.buf,
                        &mut slot.v_conv.buf,
                        &mut slot.attn_post_conv.buf,
                        &mut slot.ffn_post_conv.buf,
                    );
                }
                session.pos = start_pos + batch_m;
                self.loaded_pos = session.pos;

                if is_last_chunk {
                    let last_loop1 = loop1_batch[(batch_m - 1) * h..batch_m * h].to_vec();
                    last_out = Some(Inkling2CausalStepOutput {
                        loop1_hidden: last_loop1,
                        final_hidden,
                        logits,
                        decision_16d: last_decision,
                        writeback_applied: wb_applied,
                        writeback_site: wb_site_opt.clone(),
                        writeback_gate_alpha: eff_alpha,
                        head_eval_calls: total_head_calls,
                        head_weight_clones: total_head_clones,
                    });
                }
                offset = end_off;
            }

            last_out.ok_or(CoreError::InvalidLayout(
                "Metal batched causal prefill produced no terminal output",
            ))
        }
    }

    impl Inkling2CausalComputeAccel for MetalInkling2CausalResident {
        fn device_label(&self) -> &'static str {
            "metal-resident"
        }

        fn project_attn_inputs(
            &mut self,
            layer_idx: usize,
            q_in: &[f32],
            k_in: &[f32],
            v_in: &[f32],
        ) -> CoreResult<(
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Option<Vec<f32>>,
            Option<Vec<f32>>,
        )> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            let out = self.exec.batch_project_attn_inputs(
                l.wq.as_tuple(),
                l.wk.as_tuple(),
                l.wv.as_tuple(),
                l.sink.as_tuple(),
                l.rel.as_ref().map(Bf16ResidentMat::as_tuple),
                l.gate.as_ref().map(Bf16ResidentMat::as_tuple),
                q_in,
                k_in,
                v_in,
            )?;
            Ok((out.q, out.k, out.v, out.sink, out.rel, out.gate))
        }

        fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            self.exec
                .gemv_bf16(&l.wo.buf, l.wo.rows, l.wo.cols, attn_out)
        }

        fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
            let l = self
                .layers
                .get(layer_idx)
                .ok_or(CoreError::InvalidLayout("Metal layer_idx out of bounds"))?;
            self.exec
                .gemv_bf16(&l.router.buf, l.router.rows, l.router.cols, ffn_normed)
        }

        fn run_moe_2bit_situ(
            &mut self,
            layer_idx: usize,
            x: &[f32],
            exp_ids: &[usize],
            exp_weights: &[f32],
            situ_beta: f32,
            situ_linear_beta: f32,
        ) -> CoreResult<Vec<f32>> {
            let l = self.layers.get(layer_idx).ok_or(CoreError::InvalidLayout(
                "Metal MoE layer_idx out of bounds",
            ))?;
            let ids_u32: Vec<u32> = exp_ids.iter().map(|&id| id as u32).collect();
            self.exec.batch_run_moe_g32_situ(
                &l.w13_packed,
                &l.w13_scales,
                l.w13_exp_bytes,
                l.w13_exp_groups,
                &l.w2_packed,
                &l.w2_scales,
                l.w2_exp_bytes,
                l.w2_exp_groups,
                l.expert_bits,
                self.hidden_size,
                self.intermediate_size,
                x,
                &ids_u32,
                exp_weights,
                situ_beta,
                situ_linear_beta,
            )
        }

        fn run_loop_controller(
            &mut self,
            core_idx: usize,
            slot: usize,
            gate_in_2h: &[f32],
        ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
            let ctrls = self
                .loop_ctrls
                .get(core_idx)
                .ok_or(CoreError::InvalidLayout(
                    "Metal loop controller core_idx out of bounds",
                ))?;
            let c = ctrls
                .get(slot)
                .ok_or(CoreError::InvalidLayout("Metal loop controller slot >= 4"))?;
            self.exec.batch_run_loop_controller(
                c.down.as_tuple(),
                c.gain.as_tuple(),
                c.forget.as_tuple(),
                gate_in_2h,
            )
        }

        fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
            self.exec.gemv_bf16(
                &self.lm_head.buf,
                self.lm_head.rows,
                self.lm_head.cols,
                final_hidden,
            )
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use imp::MetalInkling2CausalResident;
