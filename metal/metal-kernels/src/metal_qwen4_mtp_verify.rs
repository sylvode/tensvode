// Generalized M<=8 batched Q8_0 speculative verification with GPU expert-deduplicated MoE,
// GPU state snapshot/rollback, and batched prompt prefill for `MetalResidentQwen4Session`.

impl MetalResidentQwen4Session {
        fn ensure_verify_m_state(&mut self, needed_snap_slots: usize) -> Result<(), String> {
            if self.kv_mode != crate::metal_qwen4_kv_sparse_wire::KvStorageMode::Fp16 {
                return Err("multi-token verify/batch decode requires FP16 KV mode".to_string());
            }
            if self.mtp.is_none() {
                self.mtp = Some(MtpResidentGpuState::new_lazy(&self.device)?);
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.ensure_verify_m(
                    &self.device,
                    &self.config,
                    self.ple_in_dim,
                    &self.layers,
                    needed_snap_slots,
                )?;
            }
            Ok(())
        }

        fn restore_post_token_m_state(
            &self,
            mtp: &MtpResidentGpuState,
            vm: &VerifyMScratch,
            slot: usize,
        ) -> Result<(), String> {
            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;
            let hc_bytes =
                self.config.hc_count * self.config.hidden_size * core::mem::size_of::<f32>();
            encode_copy_f32_offsets(
                &encoder,
                &mtp.psos.copy_f32,
                &vm.res_hc,
                slot * hc_bytes,
                &self.scratch.res_hc,
                0,
                hc_bytes,
            );
            let mut dn_idx = 0usize;
            let mut ple_idx = 0usize;
            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    encode_copy_f32(
                        &encoder,
                        &mtp.psos.copy_f32,
                        &vm.snap_ple_hist[slot][ple_idx],
                        &ple.conv_hist,
                        ple.conv_hist_bytes,
                    );
                    ple_idx += 1;
                }
                if let GpuAttnLayer::DeltaNet(dn) = &layer.attn {
                    encode_copy_f32(
                        &encoder,
                        &mtp.psos.copy_f32,
                        &vm.snap_dn_states[slot][dn_idx],
                        &dn.state,
                        dn.state_bytes,
                    );
                    encode_copy_f32(
                        &encoder,
                        &mtp.psos.copy_f32,
                        &vm.snap_dn_conv_hist[slot][dn_idx],
                        &dn.conv_hist,
                        dn.conv_hist_bytes,
                    );
                    dn_idx += 1;
                }
            }
            finish_and_wait(&cmd_buf, &encoder, "M-token rollback")
        }

        fn encode_verify_m_forward(
            &self,
            encoder: &AnyObject,
            mtp: &MtpResidentGpuState,
            vm: &VerifyMScratch,
            ples: &[Option<&[f32]>],
            pos0: usize,
            m: usize,
        ) {
            let c = &self.config;
            let hidden = c.hidden_size;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let hc_dim = c.hc_count * hidden;
            let hc_bytes = hc_dim * f32_sz;

            // Broadcast all M token embeddings across Hyper-Connection streams concurrently.
            let hc_params = Q4aHcParams {
                hidden_size: hidden as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
            };
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.broadcast_hc,
                    &[(&vm.token_embd, i * hidden * f32_sz), (&vm.res_hc, i * hc_bytes)],
                    Some((
                        core::ptr::from_ref(&hc_params).cast::<c_void>(),
                        core::mem::size_of::<Q4aHcParams>(),
                        2,
                    )),
                    mtl_sz(hc_dim.div_ceil(256), 1),
                    mtl_sz(256, 1),
                );
            }
            memory_barrier(encoder);

            let conv_step0 = self.conv_step;
            let mut dn_idx = 0usize;
            let mut ple_idx = 0usize;

            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    for (i, ple_opt) in ples.iter().enumerate().take(m) {
                        if ple_opt.is_some() {
                            self.encode_ple_on_offset(
                                encoder,
                                ple,
                                conv_step0 + i,
                                &vm.ple_emb,
                                i * self.ple_in_dim * f32_sz,
                                &vm.res_hc,
                                i * hc_bytes,
                            );
                        }
                        if i + 1 < m {
                            encode_copy_f32(
                                encoder,
                                &mtp.psos.copy_f32,
                                &ple.conv_hist,
                                &vm.snap_ple_hist[i][ple_idx],
                                ple.conv_hist_bytes,
                            );
                            memory_barrier(encoder);
                        }
                    }
                    ple_idx += 1;
                }

                self.encode_hc_mix_m(encoder, &mtp.psos, vm, &layer.hc_attn, c.hc_count, m);
                match &layer.attn {
                    GpuAttnLayer::DeltaNet(dn) => {
                        self.encode_deltanet_m(
                            encoder,
                            &mtp.psos,
                            vm,
                            dn,
                            Some(dn_idx),
                            conv_step0,
                            m,
                        );
                        dn_idx += 1;
                    }
                    GpuAttnLayer::FullAttn(fa) => {
                        self.encode_full_attn_m(encoder, &mtp.psos, vm, fa, pos0, m);
                    }
                }

                self.encode_hc_mix_m(encoder, &mtp.psos, vm, &layer.hc_ffn, c.hc_count, m);
                self.encode_moe_m(encoder, &mtp.psos, vm, &layer.moe, m);
            }

            // Final head: output_hc (M-batched) + output.weight (M-batched) + M-way GPU Argmax.
            // Copy res_hc[m - 1] -> self.scratch.res_hc concurrently so full accept needs zero extra CB.
            self.encode_hc_mix_m(encoder, &mtp.psos, vm, &self.output_hc, 0, m);
            encode_copy_f32_offsets(
                encoder,
                &mtp.psos.copy_f32,
                &vm.res_hc,
                (m - 1) * hc_bytes,
                &self.scratch.res_hc,
                0,
                hc_bytes,
            );
            self.encode_quant_gemm_m(
                encoder,
                &mtp.psos,
                &vm.cur,
                &self.output_weight,
                &vm.logits,
                m,
            );
            memory_barrier(encoder);

            let vocab_p = Q4aVecParams {
                count: c.vocab_size as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let logits_stride = c.vocab_size * f32_sz;
            let s1_vals_stride = 256 * f32_sz;
            let s1_idxs_stride = 256 * u32_sz;
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.argmax_stage1,
                    &[
                        (&vm.logits, i * logits_stride),
                        (&vm.argmax_s1_vals, i * s1_vals_stride),
                        (&vm.argmax_s1_idxs, i * s1_idxs_stride),
                    ],
                    Some((
                        core::ptr::from_ref(&vocab_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aVecParams>(),
                        3,
                    )),
                    mtl_sz(256, 1),
                    mtl_sz(256, 1),
                );
            }
            memory_barrier(encoder);
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.argmax_stage2,
                    &[
                        (&vm.argmax_s1_vals, i * s1_vals_stride),
                        (&vm.argmax_s1_idxs, i * s1_idxs_stride),
                        (&vm.argmax_out, i * u32_sz),
                    ],
                    None,
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
            }
        }

        /// Executes generalized M-token (`2 <= M <= 4`) batched speculative verification in
        /// a single `MTLCommandBuffer`, reading every Q8_0 weight matrix once across all M
        /// tokens with concurrent M-token sparse MoE and exact prefix rollback (`0..=M-1`).
        ///
        /// Returns `(verified_tokens, accepted_drafts)` where `accepted_drafts in 0..=M-1`
        /// and `verified_tokens.len() == accepted_drafts + 1`. Upon return, GPU recurrent/conv
        /// states and `self.scratch.res_hc` match the exact post-last-accepted-token state.
        pub fn step_verify_m_tokens_argmax(
            &mut self,
            embs: &[&[f32]],
            ples: &[Option<&[f32]>],
            pos0: usize,
            draft_tokens: &[u32],
        ) -> Result<(Vec<u32>, usize), String> {
            let m = embs.len();
            if !(2..=MAX_VERIFY_M).contains(&m) {
                return Err(format!(
                    "step_verify_m_tokens_argmax requires 2 <= M <= {MAX_VERIFY_M}, got {m}"
                ));
            }
            if ples.len() != m {
                return Err(format!(
                    "ples len ({}) must match embs len ({m})",
                    ples.len()
                ));
            }
            if draft_tokens.len() != m - 1 {
                return Err(format!(
                    "draft_tokens len ({}) must equal M - 1 ({})",
                    draft_tokens.len(),
                    m - 1
                ));
            }
            let hidden = self.config.hidden_size;
            if pos0.saturating_add(m) > self.config.max_seq_len {
                return Err(format!(
                    "pos0 ({pos0}) + M ({m}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            for i in 0..m {
                if embs[i].len() != hidden {
                    return Err(format!(
                        "embs[{i}] len ({}) must match hidden_size ({hidden})",
                        embs[i].len()
                    ));
                }
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        if p.len() != self.ple_in_dim {
                            return Err(format!(
                                "ples[{i}] len ({}) does not match PLE input dim ({})",
                                p.len(),
                                self.ple_in_dim
                            ));
                        }
                    }
                }
            }

            self.ensure_verify_m_state(m - 1)?;
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "missing MtpResidentGpuState".to_string())?;
            let vm = mtp
                .vm
                .as_ref()
                .ok_or_else(|| "missing VerifyMScratch".to_string())?;

            for i in 0..m {
                write_shared_f32_at(&vm.token_embd, i * hidden, embs[i]);
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        write_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, p);
                    } else {
                        zero_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, self.ple_in_dim);
                    }
                }
            }

            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;
            self.encode_verify_m_forward(&encoder, mtp, vm, ples, pos0, m);
            finish_and_wait(&cmd_buf, &encoder, "M-token verify")?;

            let y = read_shared_u32_slice(&vm.argmax_out, m)
                .map_err(|e| format!("read verify_m argmax outputs: {e}"))?;

            let mut accepted_drafts = 0usize;
            while accepted_drafts < m - 1 && y[accepted_drafts] == draft_tokens[accepted_drafts] {
                accepted_drafts += 1;
            }
            let verified_tokens = y[..=accepted_drafts].to_vec();

            if accepted_drafts == m - 1 {
                self.conv_step = self.conv_step.saturating_add(m);
            } else {
                self.restore_post_token_m_state(mtp, vm, accepted_drafts)?;
                self.conv_step = self.conv_step.saturating_add(accepted_drafts + 1);
            }

            Ok((verified_tokens, accepted_drafts))
        }

        /// Executes M=2 speculative verification + GPU conditional `token_embd` lookup +
        /// conditional `blk.40` MTP next-token drafting inside **ONE SINGLE `MTLCommandBuffer`**.
        ///
        /// Returns `(y0, Some(y1), true, next_draft)` when `y0 == draft_tok` (accepted; zero
        /// rollback and zero second command buffer), or `(y0, None, false, next_draft)` when
        /// `y0 != draft_tok` (rejected; restores post-token-0 recurrent/conv/residual state,
        /// with `next_draft` already computed on GPU from `res_hc0` and `token_embd[y0]`).
        #[allow(clippy::too_many_arguments)]
        pub fn step_verify_2_and_draft_next_argmax(
            &mut self,
            emb0: &[f32],
            ple0: Option<&[f32]>,
            emb1: &[f32],
            ple1: Option<&[f32]>,
            pos0: usize,
            draft_tok: u32,
            mtp_pos: usize,
        ) -> Result<(u32, Option<u32>, bool, u32), String> {
            let hidden = self.config.hidden_size;
            if emb0.len() != hidden || emb1.len() != hidden {
                return Err(format!(
                    "emb0/emb1 len ({}, {}) must match hidden_size ({hidden})",
                    emb0.len(),
                    emb1.len()
                ));
            }
            if pos0.saturating_add(2) > self.config.max_seq_len {
                return Err(format!(
                    "pos0 ({pos0}) + 2 exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            if mtp_pos >= self.config.max_seq_len {
                return Err(format!(
                    "mtp_pos ({mtp_pos}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            let ples = [ple0, ple1];
            if self.ple_in_dim > 0 {
                for (i, p_opt) in ples.iter().enumerate() {
                    if let Some(p) = p_opt {
                        if p.len() != self.ple_in_dim {
                            return Err(format!(
                                "ple{i} len ({}) does not match PLE input dim ({})",
                                p.len(),
                                self.ple_in_dim
                            ));
                        }
                    }
                }
            }

            self.ensure_verify_m_state(1)?;
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "missing MtpResidentGpuState".to_string())?;
            let head = mtp
                .head
                .as_ref()
                .ok_or_else(|| "MTP head not attached; call attach_mtp first".to_string())?;
            let tok_embd_mat = mtp.token_embd.as_ref().ok_or_else(|| {
                "GPU token_embd not attached; call attach_token_embd first".to_string()
            })?;
            let vm = mtp
                .vm
                .as_ref()
                .ok_or_else(|| "missing VerifyMScratch".to_string())?;

            let embs = [emb0, emb1];
            for i in 0..2 {
                write_shared_f32_at(&vm.token_embd, i * hidden, embs[i]);
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        write_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, p);
                    } else {
                        zero_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, self.ple_in_dim);
                    }
                }
            }

            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let hc_bytes = c.hc_count * hidden * f32_sz;

            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;

            // 1) All trunk layers M=2 verify + output_hc + output.weight + argmax0 & argmax1.
            self.encode_verify_m_forward(&encoder, mtp, vm, &ples, pos0, 2);
            memory_barrier(&encoder);

            // 2) GPU conditional token_embd lookup into head.mtp_tok_embd for (accepted ? y1 : y0).
            let blocks_per_row = tok_embd_mat.cols / tok_embd_mat.kind.block_elems();
            let lookup_p = Q4mCondLookupParams {
                hidden_size: hidden as u32,
                vocab_size: c.vocab_size as u32,
                draft_tok,
                blocks_per_row: blocks_per_row as u32,
            };
            let lookup_pso = match tok_embd_mat.kind {
                Qwen4QuantKind::Q5K => &mtp.psos.cond_lookup_embd_q5_k,
                Qwen4QuantKind::Q8_0 => &mtp.psos.cond_lookup_embd_q8_0,
                Qwen4QuantKind::F32 => &mtp.psos.cond_lookup_embd_f32,
                other => {
                    return Err(format!(
                        "unsupported token_embd quant kind {:?} for fused lookup",
                        other
                    ));
                }
            };
            encode_dispatch_offsets(
                &encoder,
                lookup_pso,
                &[
                    (&tok_embd_mat.buf, 0),
                    (&vm.argmax_out, 0),
                    (&vm.argmax_out, u32_sz),
                    (&head.mtp_tok_embd, 0),
                ],
                Some((
                    core::ptr::from_ref(&lookup_p).cast::<c_void>(),
                    core::mem::size_of::<Q4mCondLookupParams>(),
                    4,
                )),
                mtl_sz(1, 1),
                mtl_sz(256, 1),
            );
            memory_barrier(&encoder);

            // 3) GPU conditional enorm + global hnorm(accepted ? res_hc1 : res_hc0) + concat.
            let cond_norm_p = Q4mCondNextnNormParams {
                hidden_size: hidden as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                draft_tok,
            };
            encode_dispatch_offsets(
                &encoder,
                &mtp.psos.cond_nextn_enorm_hnorm_concat,
                &[
                    (&head.mtp_tok_embd, 0),
                    (&vm.res_hc, 0),
                    (&vm.res_hc, hc_bytes),
                    (&vm.argmax_out, 0),
                    (&head.enorm, 0),
                    (&head.hnorm, 0),
                    (&head.eh_in, 0),
                ],
                Some((
                    core::ptr::from_ref(&cond_norm_p).cast::<c_void>(),
                    core::mem::size_of::<Q4mCondNextnNormParams>(),
                    7,
                )),
                mtl_sz(1, 1),
                mtl_sz(256, 1),
            );
            memory_barrier(&encoder);

            // 4) MTP blk.40 body + hc_head + output.weight + argmax -> self.scratch.argmax_out.
            self.encode_mtp_body_and_head(&encoder, mtp, head, mtp_pos, false);

            // 5) ONE SINGLE commit + wait for both M=2 verify and blk.40 MTP draft!
            finish_and_wait(&cmd_buf, &encoder, "fused verify2 + MTP draft")?;

            let y = read_shared_u32_slice(&vm.argmax_out, 2)
                .map_err(|e| format!("read fused verify2 argmax outputs: {e}"))?;
            let next_draft = read_shared_u32_scalar(&self.scratch.argmax_out)
                .map_err(|e| format!("read fused MTP argmax scalar: {e}"))?;

            if y[0] == draft_tok {
                self.conv_step = self.conv_step.saturating_add(2);
                Ok((y[0], Some(y[1]), true, next_draft))
            } else {
                self.restore_post_token_m_state(mtp, vm, 0)?;
                self.conv_step = self.conv_step.saturating_add(1);
                Ok((y[0], None, false, next_draft))
            }
        }

        /// Executes M=2 batched speculative verification for `(emb0, ple0)` at `pos0` and
        /// `(emb1, ple1)` at `pos0 + 1` inside a single `MTLCommandBuffer`, reading every
        /// Q8_0 weight matrix once for both tokens.
        ///
        /// Returns `(y0, Some(y1), true)` when `y0 == draft_tok` (accepted; `self.scratch.res_hc`
        /// holds token 1's final trunk residual), or `(y0, None, false)` when `y0 != draft_tok`
        /// (rejected; GPU recurrent/conv states and `self.scratch.res_hc` are restored to the
        /// exact post-token-0 state).
        pub fn step_verify_2_tokens_argmax(
            &mut self,
            emb0: &[f32],
            ple0: Option<&[f32]>,
            emb1: &[f32],
            ple1: Option<&[f32]>,
            pos0: usize,
            draft_tok: u32,
        ) -> Result<(u32, Option<u32>, bool), String> {
            let (verified, accepted) = self.step_verify_m_tokens_argmax(
                &[emb0, emb1],
                &[ple0, ple1],
                pos0,
                &[draft_tok],
            )?;
            if accepted == 1 {
                Ok((verified[0], Some(verified[1]), true))
            } else {
                Ok((verified[0], None, false))
            }
        }

        /// Executes all decoder layers for an even-length slice of prompt tokens using M=4
        /// quad-batched Q8_0 GEMMs + concurrent MoE (with M=2 for any trailing pair), skipping
        /// state snapshots and the LM head.
        pub(crate) fn prefill_tokens_quad_batch(
            &mut self,
            token_embds: &[&[f32]],
            ple_embs: &[Option<&[f32]>],
            start_pos: usize,
        ) -> Result<(), String> {
            const PREFILL_CHUNK_TOKENS: usize = 16;
            let n_tokens = token_embds.len();
            if n_tokens == 0 {
                return Ok(());
            }
            if n_tokens % 2 != 0 {
                return Err(format!(
                    "prefill_tokens_quad_batch requires an even token count, got {n_tokens}"
                ));
            }
            if ple_embs.len() != n_tokens {
                return Err(format!(
                    "ple_embs len ({}) does not match token_embds len ({n_tokens})",
                    ple_embs.len()
                ));
            }
            let hidden = self.config.hidden_size;
            if start_pos.saturating_add(n_tokens) > self.config.max_seq_len {
                return Err(format!(
                    "start_pos ({start_pos}) + n_tokens ({n_tokens}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            for (i, tok) in token_embds.iter().enumerate() {
                if tok.len() != hidden {
                    return Err(format!(
                        "token_embds[{i}] len ({}) does not match hidden_size ({hidden})",
                        tok.len()
                    ));
                }
                if self.ple_in_dim > 0 {
                    if let Some(pe) = ple_embs[i] {
                        if pe.len() != self.ple_in_dim {
                            return Err(format!(
                                "ple_embs[{i}] len ({}) does not match PLE input dim ({})",
                                pe.len(),
                                self.ple_in_dim
                            ));
                        }
                    }
                }
            }

            self.ensure_verify_m_state(0)?;

            let req_cap = n_tokens.min(PREFILL_CHUNK_TOKENS);
            let f32_sz = core::mem::size_of::<f32>();
            if self
                .batch_token_staging
                .as_ref()
                .is_none_or(|(_, cap)| *cap < req_cap)
            {
                let buf = alloc_zeroed_buf(&self.device, req_cap * hidden * f32_sz)?;
                self.batch_token_staging = Some((buf, req_cap));
            }
            let ple_dim = self.ple_in_dim.max(1);
            if self
                .batch_ple_staging
                .as_ref()
                .is_none_or(|(_, cap)| *cap < req_cap)
            {
                let buf = alloc_zeroed_buf(&self.device, req_cap * ple_dim * f32_sz)?;
                self.batch_ple_staging = Some((buf, req_cap));
            }

            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "missing MtpResidentGpuState".to_string())?;
            let vm = mtp
                .vm
                .as_ref()
                .ok_or_else(|| "missing VerifyMScratch".to_string())?;
            let hc_count = self.config.hc_count;
            let hc_dim = hc_count * hidden;
            let hc_bytes = hc_dim * f32_sz;
            let load_count = hc_dim.max(self.ple_in_dim);

            let mut offset = 0usize;
            while offset < n_tokens {
                let chunk_len = (n_tokens - offset).min(PREFILL_CHUNK_TOKENS);
                let tok_buf = self
                    .batch_token_staging
                    .as_ref()
                    .ok_or_else(|| "missing batch_token_staging".to_string())?
                    .0
                    .clone();
                let ple_buf = self
                    .batch_ple_staging
                    .as_ref()
                    .ok_or_else(|| "missing batch_ple_staging".to_string())?
                    .0
                    .clone();

                for t in 0..chunk_len {
                    write_shared_f32_at(&tok_buf, t * hidden, token_embds[offset + t]);
                    if self.ple_in_dim > 0 {
                        if let Some(pe) = ple_embs[offset + t] {
                            write_shared_f32_at(&ple_buf, t * self.ple_in_dim, pe);
                        } else {
                            zero_shared_f32_at(&ple_buf, t * self.ple_in_dim, self.ple_in_dim);
                        }
                    }
                }

                let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;

                let mut t = 0usize;
                let mut last_m = 2usize;
                while t < chunk_len {
                    let m = if t + MAX_VERIFY_M <= chunk_len {
                        MAX_VERIFY_M
                    } else if t + 4 <= chunk_len {
                        4
                    } else {
                        2
                    };
                    last_m = m;
                    for i in 0..m {
                        let has_ple = ple_embs[offset + t + i].is_some();
                        let load_p = Q4aBatchLoadParams {
                            hidden_size: hidden as u32,
                            hc_count: hc_count as u32,
                            ple_dim: self.ple_in_dim as u32,
                            token_idx: (t + i) as u32,
                            has_ple: u32::from(self.ple_in_dim > 0 && has_ple),
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        };
                        encode_dispatch_offsets(
                            &encoder,
                            &self.psos.load_batch_token,
                            &[
                                (&tok_buf, 0),
                                (&ple_buf, 0),
                                (&vm.res_hc, i * hc_bytes),
                                (&vm.ple_emb, i * self.ple_in_dim * f32_sz),
                            ],
                            Some((
                                core::ptr::from_ref(&load_p).cast::<c_void>(),
                                core::mem::size_of::<Q4aBatchLoadParams>(),
                                4,
                            )),
                            mtl_sz(load_count.div_ceil(256), 1),
                            mtl_sz(256, 1),
                        );
                    }
                    memory_barrier(&encoder);

                    let pos0 = start_pos + offset + t;
                    let conv_step0 = self.conv_step + t;
                    for layer in &self.layers {
                        if let Some(ple) = &layer.ple {
                            for i in 0..m {
                                if ple_embs[offset + t + i].is_some() {
                                    self.encode_ple_on_offset(
                                        &encoder,
                                        ple,
                                        conv_step0 + i,
                                        &vm.ple_emb,
                                        i * self.ple_in_dim * f32_sz,
                                        &vm.res_hc,
                                        i * hc_bytes,
                                    );
                                }
                            }
                        }

                        self.encode_hc_mix_m(&encoder, &mtp.psos, vm, &layer.hc_attn, hc_count, m);
                        match &layer.attn {
                            GpuAttnLayer::DeltaNet(dn) => {
                                self.encode_deltanet_m(&encoder, &mtp.psos, vm, dn, None, conv_step0, m);
                            }
                            GpuAttnLayer::FullAttn(fa) => {
                                self.encode_full_attn_m(&encoder, &mtp.psos, vm, fa, pos0, m);
                            }
                        }

                        self.encode_hc_mix_m(&encoder, &mtp.psos, vm, &layer.hc_ffn, hc_count, m);
                        self.encode_moe_m(&encoder, &mtp.psos, vm, &layer.moe, m);
                    }
                    t += m;
                }

                // Preserve last token's trunk residual in self.scratch.res_hc.
                encode_copy_f32_offsets(
                    &encoder,
                    &mtp.psos.copy_f32,
                    &vm.res_hc,
                    (last_m - 1) * hc_bytes,
                    &self.scratch.res_hc,
                    0,
                    hc_bytes,
                );

                finish_and_wait(&cmd_buf, &encoder, "M=4 batch prefill")?;
                self.conv_step = self.conv_step.saturating_add(chunk_len);
                offset += chunk_len;
            }
            Ok(())
        }

        /// Executes all decoder layers for an even-length slice of prompt tokens, using M=4
        /// quads whenever 4 or more tokens remain before finishing any trailing 2-token pair.
        pub(crate) fn prefill_tokens_pair_batch(
            &mut self,
            token_embds: &[&[f32]],
            ple_embs: &[Option<&[f32]>],
            start_pos: usize,
        ) -> Result<(), String> {
            self.prefill_tokens_quad_batch(token_embds, ple_embs, start_pos)
        }
}

include!("metal_qwen4_mtp_quant_bind.rs");
