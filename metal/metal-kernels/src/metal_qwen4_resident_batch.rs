impl MetalResidentQwen4Session {
    /// Executes all decoder layers for a batch of prompt tokens in chunks of up to 256
    /// tokens per `MTLCommandBuffer` (skipping LM head and argmax).
    pub fn prefill_tokens_batch(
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

        if self.kv_mode == KvStorageMode::Fp16
            && n_tokens >= 16
            && std::env::var("TV_QWEN4_PREFILL64").as_deref() != Ok("0")
        {
            let n16 = n_tokens & !15;
            self.prefill_tokens_tile16(&token_embds[..n16], &ple_embs[..n16], start_pos)?;
            if n16 == n_tokens {
                return Ok(());
            }
            return self.prefill_tokens_batch(
                &token_embds[n16..],
                &ple_embs[n16..],
                start_pos + n16,
            );
        }
        if self.kv_mode == KvStorageMode::Fp16 && n_tokens >= 2 {
            let even = n_tokens & !1;
            self.prefill_tokens_pair_batch(&token_embds[..even], &ple_embs[..even], start_pos)?;
            if even == n_tokens {
                return Ok(());
            }
            return self.step_token_prefill_only(
                token_embds[even],
                ple_embs[even],
                start_pos + even,
            );
        }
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
        let hc_dim = self.config.hc_count * hidden;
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

            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`;
            // `computeCommandEncoderWithDispatchType:` with `MTLDispatchTypeConcurrent` (1)
            // returns an autoreleased `id<MTLComputeCommandEncoder>` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1usize] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoderWithDispatchType returned nil"
                    .to_string()
            })?;

            for t in 0..chunk_len {
                let has_ple = ple_embs[offset + t].is_some();
                let load_p = Q4aBatchLoadParams {
                    hidden_size: hidden as u32,
                    hc_count: self.config.hc_count as u32,
                    ple_dim: self.ple_in_dim as u32,
                    token_idx: t as u32,
                    has_ple: u32::from(self.ple_in_dim > 0 && has_ple),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch(
                    &encoder,
                    &self.psos.load_batch_token,
                    &[
                        &tok_buf,
                        &ple_buf,
                        &self.scratch.res_hc,
                        &self.scratch.ple_emb,
                    ],
                    Some((
                        core::ptr::from_ref(&load_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aBatchLoadParams>(),
                        4,
                    )),
                    mtl_sz(load_count.div_ceil(256), 1),
                    mtl_sz(256, 1),
                );
                memory_barrier(&encoder);
                self.encode_decoder_layers(
                    &encoder,
                    start_pos + offset + t,
                    self.conv_step + t,
                    has_ple,
                );
            }

            // SAFETY: Ends the single compute command encoder for this chunk command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("Metal batch prefill command buffer failed: {e}"))?;
            self.conv_step = self.conv_step.saturating_add(chunk_len);
            offset += chunk_len;
        }
        Ok(())
    }

    fn run_step(
        &mut self,
        token_embd: &[f32],
        ple_emb: Option<&[f32]>,
        pos: usize,
        prefill_only: bool,
        run_argmax: bool,
    ) -> Result<(), String> {
        let c = &self.config;
        if token_embd.len() != c.hidden_size {
            return Err(format!(
                "token_embd len ({}) does not match hidden_size ({})",
                token_embd.len(),
                c.hidden_size
            ));
        }
        if pos >= c.max_seq_len {
            return Err(format!(
                "pos ({pos}) exceeds max_seq_len ({})",
                c.max_seq_len
            ));
        }
        if self.ple_in_dim > 0 {
            if let Some(pe) = ple_emb {
                if pe.len() != self.ple_in_dim {
                    return Err(format!(
                        "ple_emb len ({}) does not match PLE input dim ({})",
                        pe.len(),
                        self.ple_in_dim
                    ));
                }
                write_shared_f32(&self.scratch.ple_emb, pe);
            } else {
                zero_shared_buffer(
                    &self.scratch.ple_emb,
                    self.ple_in_dim * core::mem::size_of::<f32>(),
                );
            }
        }
        write_shared_f32(&self.scratch.token_embd, token_embd);

        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
        // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`;
        // `computeCommandEncoderWithDispatchType:` with `MTLDispatchTypeConcurrent` (1)
        // returns an autoreleased `id<MTLComputeCommandEncoder>` or nil.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1usize] };
        let encoder = encoder.ok_or_else(|| {
            "MTLCommandBuffer::computeCommandEncoderWithDispatchType returned nil".to_string()
        })?;

        // Broadcast token embedding across all Hyper-Connection streams.
        let hc_dim = c.hc_count * c.hidden_size;
        let hc_params = Q4aHcParams {
            hidden_size: c.hidden_size as u32,
            hc_count: c.hc_count as u32,
            eps: c.rms_eps,
            inv_hc: 1.0_f32 / (c.hc_count as f32),
        };
        encode_dispatch(
            &encoder,
            &self.psos.broadcast_hc,
            &[&self.scratch.token_embd, &self.scratch.res_hc],
            Some((
                core::ptr::from_ref(&hc_params).cast::<c_void>(),
                core::mem::size_of::<Q4aHcParams>(),
                2,
            )),
            mtl_sz(hc_dim.div_ceil(256), 1),
            mtl_sz(256, 1),
        );
        memory_barrier(&encoder);

        let t_enc_start = std::time::Instant::now();
        // Encode all decoder layers in this single command buffer.
        self.encode_decoder_layers(&encoder, pos, self.conv_step, ple_emb.is_some());

        if !prefill_only {
            self.encode_hc_mix(&encoder, &self.output_hc, 0, &self.scratch.res_hc);
            self.encode_quant_gemv(
                &encoder,
                &self.scratch.cur,
                &self.output_weight,
                &self.scratch.logits,
            );
            if run_argmax {
                memory_barrier(&encoder);
                let vocab_p = Q4aVecParams {
                    count: c.vocab_size as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch(
                    &encoder,
                    &self.psos.argmax_stage1,
                    &[
                        &self.scratch.logits,
                        &self.scratch.argmax_s1_vals,
                        &self.scratch.argmax_s1_idxs,
                    ],
                    Some((
                        core::ptr::from_ref(&vocab_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aVecParams>(),
                        3,
                    )),
                    mtl_sz(256, 1),
                    mtl_sz(256, 1),
                );
                memory_barrier(&encoder);
                encode_dispatch(
                    &encoder,
                    &self.psos.argmax_stage2,
                    &[
                        &self.scratch.argmax_s1_vals,
                        &self.scratch.argmax_s1_idxs,
                        &self.scratch.argmax_out,
                    ],
                    None,
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
            }
        }

        // SAFETY: Ends the single compute command encoder for this command buffer.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        let enc_ms = t_enc_start.elapsed().as_secs_f64() * 1000.0;
        let t_wait_start = std::time::Instant::now();

        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        let wait_ms = t_wait_start.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("TV_QWEN4_PROFILE").is_some() && !prefill_only && pos % 16 == 0 {
            // SAFETY: Reading `GPUStartTime` / `GPUEndTime` after `waitUntilCompleted`.
            let (gpu_s, gpu_e): (f64, f64) = unsafe {
                let s: f64 = msg_send![&*cmd_buf, GPUStartTime];
                let e: f64 = msg_send![&*cmd_buf, GPUEndTime];
                (s, e)
            };
            eprintln!(
                "[qwen4_profile] pos={pos} enc_ms={enc_ms:.2} wait_ms={wait_ms:.2} gpu_hw_ms={:.2}",
                (gpu_e - gpu_s) * 1000.0
            );
        }
        check_command_buffer_status(&cmd_buf)
            .map_err(|e| format!("Metal command buffer failed: {e}"))?;
        self.conv_step = self.conv_step.saturating_add(1);
        Ok(())
    }

    /// Executes all decoder layers + `output_hc` final mix/norm (`epilogue.post_mix_norm`, `[H]`)
    /// while SKIPPING the LM-head GEMV (`lm_head_gemv_calls == 0`, `C21`/`F26`).
    pub fn step_token_post_mix_norm(
        &mut self,
        token_embd: &[f32],
        ple_emb: Option<&[f32]>,
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let c = &self.config;
        if token_embd.len() != c.hidden_size {
            return Err(format!(
                "token_embd len ({}) != hidden_size ({})",
                token_embd.len(),
                c.hidden_size
            ));
        }
        write_shared_f32(&self.scratch.token_embd, token_embd);
        if let Some(pe) = ple_emb {
            write_shared_f32(&self.scratch.ple_emb, pe);
        }
        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
        // SAFETY: Concurrent compute encoder within a single command buffer.
        let encoder: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1_usize] };
        let encoder = encoder.ok_or_else(|| {
            "MTLCommandBuffer::computeCommandEncoderWithDispatchType returned nil".to_string()
        })?;
        let hc_dim = c.hc_count * c.hidden_size;
        let hc_params = Q4aHcParams {
            hidden_size: c.hidden_size as u32,
            hc_count: c.hc_count as u32,
            eps: c.rms_eps,
            inv_hc: 1.0_f32 / (c.hc_count as f32),
        };
        encode_dispatch(
            &encoder,
            &self.psos.broadcast_hc,
            &[&self.scratch.token_embd, &self.scratch.res_hc],
            Some((
                core::ptr::from_ref(&hc_params).cast::<c_void>(),
                core::mem::size_of::<Q4aHcParams>(),
                2,
            )),
            mtl_sz(hc_dim.div_ceil(256), 1),
            mtl_sz(256, 1),
        );
        memory_barrier(&encoder);
        self.encode_decoder_layers(&encoder, pos, self.conv_step, ple_emb.is_some());
        // Run ONLY output_hc into `scratch.cur` (`[H]`); skip `output_weight` GEMV completely!
        self.encode_hc_mix(&encoder, &self.output_hc, 0, &self.scratch.res_hc);
        // SAFETY: End encoding for this single command buffer.
        unsafe {
            let _: () = msg_send![&*encoder, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)
            .map_err(|e| format!("Metal command buffer failed: {e}"))?;
        self.conv_step = self.conv_step.saturating_add(1);
        read_shared_output_buffer(&self.scratch.cur, c.hidden_size)
            .map_err(|e| format!("read epilogue.post_mix_norm buffer: {e}"))
    }
}
