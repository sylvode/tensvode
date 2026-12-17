//! Streaming multimodal generation loop and multi-turn chat session for `Inkling2GgufEngine`.

use super::*;

impl Inkling2GgufEngine {
    /// Runs multimodal generation with progressive UTF-8 text streaming callback.
    pub fn generate_with_images_and_callback(
        &self,
        prompt: &str,
        image_urls_or_paths: &[String],
        mmproj_override: Option<&Path>,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str),
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut ok_cb = |d: &str| {
            on_delta(d);
            Ok(())
        };
        self.generate_with_images_fallible(
            prompt,
            image_urls_or_paths,
            mmproj_override,
            max_new_tokens,
            stop_sequences,
            &mut ok_cb,
        )
    }

    /// Runs multimodal generation with a fallible streaming callback and exclusive GPU session lease (`TV-01` / `TV-06`).
    pub fn generate_with_images_fallible(
        &self,
        prompt: &str,
        image_urls_or_paths: &[String],
        mmproj_override: Option<&Path>,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut mm_opts = Qwen4GenerateOptions::new(max_new_tokens, 0.0);
        mm_opts.stop_sequences = stop_sequences.to_vec();
        self.generate_with_images_options_fallible(
            prompt,
            image_urls_or_paths,
            mmproj_override,
            &mm_opts,
            on_delta,
        )
    }

    /// Runs multimodal generation with full sampling/JSON Schema options and a fallible streaming callback.
    pub fn generate_with_images_options_fallible(
        &self,
        prompt: &str,
        image_urls_or_paths: &[String],
        mmproj_override: Option<&Path>,
        opts: &Qwen4GenerateOptions,
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        if image_urls_or_paths.is_empty() {
            return self.generate_with_options_fallible(prompt, opts, on_delta);
        }
        let t_total = Instant::now();
        let encoder = self.get_or_load_vision_encoder(mmproj_override)?;
        let mut encoded_images = Vec::with_capacity(image_urls_or_paths.len());
        for src in image_urls_or_paths {
            let vis = encoder.encode_image_url_or_path(src)?;
            if vis.hidden_dim != self.meta.embedding_length {
                return Err(CoreError::InvalidLayout(
                    "mmproj vision projection_dim does not match text embedding_length",
                ));
            }
            encoded_images.push(vis);
        }

        let apply_embd_norm = std::env::var("TV_INKLING2_VISION_NORM").ok().as_deref() == Some("1");
        let effort = std::env::var("TV_INKLING2_EFFORT")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "0".to_string());
        let header = format!(
            "<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        );
        let img_open = "<|message_user|><|content_image|>";
        let img_close = "<|end_message|>";

        let mut session = self.start_chat_session();
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(|g| g.acquire_session_lease())
            .transpose()?;
        if let Some(gpu) = &self.resident_gpu {
            gpu.reset_state()?;
        }

        let prefill_text_chunk =
            |session: &mut Inkling2ChatSession, text: &str| -> CoreResult<()> {
                let enc = self.tokenizer.encode_bytes(text.as_bytes(), Some(text))?;
                if let Some(gpu) = &self.resident_gpu {
                    let ids: Vec<u32> = enc.tokens.iter().map(|t| t.0).collect();
                    gpu.prefill_tokens(&ids)?;
                    session.pos = gpu.seq_pos()?;
                } else {
                    for &tok in &enc.tokens {
                        let _ = self.forward_token(
                            tok.0,
                            session.pos,
                            &mut session.slots,
                            &mut session.emb_scratch,
                            false,
                        )?;
                        session.pos += 1;
                    }
                }
                Ok(())
            };

        prefill_text_chunk(&mut session, &header)?;
        let n_embd = self.meta.embedding_length;
        for vis in &encoded_images {
            prefill_text_chunk(&mut session, img_open)?;
            if let Some(gpu) = &self.resident_gpu {
                gpu.prefill_embeddings(&vis.embeddings, n_embd, apply_embd_norm)?;
                session.pos = gpu.seq_pos()?;
            } else {
                for t in 0..vis.num_tokens {
                    let raw_emb = &vis.embeddings[t * n_embd..(t + 1) * n_embd];
                    let cur = if apply_embd_norm {
                        rms_norm_with_weight(raw_emb, &self.token_embd_norm, self.meta.rms_norm_eps)
                    } else {
                        raw_emb.to_vec()
                    };
                    let _ = self.forward_embedding(cur, session.pos, &mut session.slots, false)?;
                    session.pos += 1;
                }
            }
            prefill_text_chunk(&mut session, img_close)?;
        }

        let user_suffix = if prompt.contains("<|message_") {
            prompt.to_string()
        } else {
            format_inkling2_turn_prompt(prompt, &effort, false)
        };
        let mut report = self.generate_in_session_locked(
            &mut session,
            &user_suffix,
            opts,
            t_total,
            on_delta,
        )?;
        report.restored_prefix = 0;
        Ok(report)
    }

    /// Runs greedy autoregressive generation with progressive UTF-8 text streaming callback.
    pub fn generate_with_callback(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str),
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut ok_cb = |d: &str| {
            on_delta(d);
            Ok(())
        };
        self.generate_with_fallible_callback(prompt, max_new_tokens, stop_sequences, &mut ok_cb)
    }

    /// Runs generation with full sampling/penalty options and a fallible streaming callback.
    pub fn generate_with_options_fallible(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let t_total = Instant::now();
        let mut session = self.start_chat_session();
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(|g| g.acquire_session_lease())
            .transpose()?;
        self.generate_in_session_locked(&mut session, prompt, opts, t_total, on_delta)
    }

    /// Runs greedy generation with a fallible streaming callback and exclusive GPU session lease (`TV-01` / `TV-06`).
    pub fn generate_with_fallible_callback(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut opts = Qwen4GenerateOptions::new(max_new_tokens, 0.0);
        opts.stop_sequences = stop_sequences.to_vec();
        self.generate_with_options_fallible(prompt, &opts, on_delta)
    }

    /// Appends `chunk_prompt` to an existing stateful `Inkling2ChatSession`, advancing only the
    /// newly appended tokens and streaming generated output tokens via `on_delta`.
    pub fn generate_in_session(
        &self,
        session: &mut Inkling2ChatSession,
        chunk_prompt: &str,
        max_new_tokens: usize,
        stop_sequences: &[String],
        on_delta: &mut dyn FnMut(&str),
    ) -> CoreResult<Qwen4GenerateReport> {
        let t_total = Instant::now();
        let _lease = self
            .resident_gpu
            .as_ref()
            .map(|g| g.acquire_session_lease())
            .transpose()?;
        let mut ok_cb = |d: &str| {
            on_delta(d);
            Ok(())
        };
        let mut opts = Qwen4GenerateOptions::new(max_new_tokens, 0.0);
        opts.stop_sequences = stop_sequences.to_vec();
        self.generate_in_session_locked(session, chunk_prompt, &opts, t_total, &mut ok_cb)
    }

    fn generate_in_session_locked(
        &self,
        session: &mut Inkling2ChatSession,
        chunk_prompt: &str,
        opts: &Qwen4GenerateOptions,
        t_total: Instant,
        on_delta: &mut dyn FnMut(&str) -> CoreResult<()>,
    ) -> CoreResult<Qwen4GenerateReport> {
        let mut schema_decoder = crate::json_schema_decoder::JsonSchemaDecoder::from_options(
            opts,
            &self.json_vocab_pieces,
            self.tokenizer.as_ref(),
            &[TokenId(self.eos_token_id)],
        )?;
        let max_new_tokens = opts.max_tokens;
        let stop_sequences = opts.stop_sequences.as_slice();
        let use_sampling = (opts.temperature.is_finite() && opts.temperature > 0.0)
            || opts.effective_repetition_penalty() > 1.0
            || opts.presence_penalty != 0.0
            || opts.frequency_penalty != 0.0;
        let use_logits = use_sampling || schema_decoder.is_some() || self.lm_head_lora.is_some();
        let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64
            ^ (chunk_prompt.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (t_total.elapsed().as_nanos() as u64);
        let encoded = self
            .tokenizer
            .encode_bytes(chunk_prompt.as_bytes(), Some(chunk_prompt))?;
        if encoded.tokens.is_empty() {
            return Err(CoreError::Config("prompt encoded to zero tokens"));
        }

        let prompt_len = encoded.tokens.len();

        if let Some(gpu) = &self.resident_gpu {
            let prompt_u32: Vec<u32> = encoded.tokens.iter().map(|t| t.0).collect();
            let full_prompt_mode = session.pos == 0;
            let (restored_prefix, cached_first) = if full_prompt_mode {
                let mut anchors = Vec::with_capacity(2);
                let end_tag = "<|end_message|>";
                if chunk_prompt.starts_with("<|message_system|>") {
                    if let Some(end_idx) = chunk_prompt.find(end_tag) {
                        let s1 = &chunk_prompt[..end_idx + end_tag.len()];
                        if let Ok(enc1) = self.tokenizer.encode_bytes(s1.as_bytes(), Some(s1)) {
                            let n1 = enc1.tokens.len();
                            if n1 >= 64
                                && n1 < prompt_u32.len().saturating_sub(1)
                                && enc1
                                    .tokens
                                    .iter()
                                    .zip(prompt_u32.iter())
                                    .all(|(a, &b)| a.0 == b)
                            {
                                anchors.push(n1);
                            }
                        }
                    }
                }
                if let Some(user_idx) = chunk_prompt.find("<|message_user|>") {
                    if user_idx > 0 {
                        let s2 = &chunk_prompt[..user_idx];
                        if let Ok(enc2) = self.tokenizer.encode_bytes(s2.as_bytes(), Some(s2)) {
                            let n2 = enc2.tokens.len();
                            if n2 >= 64
                                && n2 < prompt_u32.len().saturating_sub(1)
                                && !anchors.contains(&n2)
                                && enc2
                                    .tokens
                                    .iter()
                                    .zip(prompt_u32.iter())
                                    .all(|(a, &b)| a.0 == b)
                            {
                                anchors.push(n2);
                            }
                        }
                    }
                }
                gpu.prepare_prefill_with_prefix_cache(&prompt_u32, &anchors, !use_logits)?
            } else {
                let prev = gpu.seq_pos()?;
                if prompt_u32.len() > 1 {
                    gpu.prefill_tokens(&prompt_u32[..prompt_u32.len() - 1])?;
                }
                (prev, None)
            };
            let total_prompt_tokens = if full_prompt_mode {
                prompt_len
            } else {
                restored_prefix + prompt_len
            };
            let mut generated: Vec<TokenId> = Vec::with_capacity(max_new_tokens);
            let mut next_tok = if use_logits {
                let mut logits = if let Some(ref lora) = self.lm_head_lora {
                    let (mut l, hidden) =
                        gpu.step_logits_and_hidden(prompt_u32[prompt_u32.len() - 1])?;
                    lora.apply_to_logits(&hidden, &mut l)?;
                    l
                } else {
                    gpu.step_logits(prompt_u32[prompt_u32.len() - 1])?
                };
                sample_inkling2_logits(
                    &mut logits,
                    &generated,
                    opts,
                    schema_decoder.as_ref(),
                    &mut rng_state,
                )?
            } else if let Some(tok) = cached_first {
                tok
            } else {
                gpu.step_first_token(prompt_u32[prompt_u32.len() - 1])?
            };
            let ttft_ms = t_total.elapsed().as_secs_f64() * 1000.0;

            let mut finish_reason = "length";
            let mut emitted_text = String::new();
            let mut decoded_cursor = 0_usize;
            let mut eos_committed = false;

            let emit_delta = |generated: &[TokenId],
                              decoded_cursor: &mut usize,
                              emitted_text: &mut String,
                              on_delta: &mut dyn FnMut(&str) -> CoreResult<()>|
             -> CoreResult<()> {
                if *decoded_cursor >= generated.len() {
                    return Ok(());
                }
                let chunk = self
                    .tokenizer
                    .decode_batch_lossy(&generated[*decoded_cursor..])?;
                if !chunk.is_empty() && !chunk.ends_with('\u{FFFD}') {
                    on_delta(&chunk)?;
                    emitted_text.push_str(&chunk);
                    *decoded_cursor = generated.len();
                }
                Ok(())
            };

            if next_tok == self.eos_token_id {
                finish_reason = "eos";
            } else {
                generated.push(TokenId(next_tok));
                // Preserve resident GPU prefix cache when client disconnects before decode starts
                // so immediate client retries hit 100% cached prompt tokens with ~0 ms TTFT.
                emit_delta(&generated, &mut decoded_cursor, &mut emitted_text, on_delta)?;
                if let Some(dec) = schema_decoder.as_mut() {
                    let piece = self.tokenizer.token_bytes(TokenId(next_tok))?;
                    dec.observe_bytes(piece);
                    if dec.should_stop_after_commit() {
                        finish_reason = "stop";
                    }
                }
            }

            let t_decode = Instant::now();
            let mut decode_steps = 0_usize;
            while finish_reason == "length" && generated.len() < max_new_tokens {
                if gpu.remaining_ctx_tokens()? <= 8 || has_exact_repeat_loop(&generated) {
                    break;
                }
                if !stop_sequences.is_empty()
                    && stop_sequences
                        .iter()
                        .any(|s| !s.is_empty() && emitted_text.contains(s.as_str()))
                {
                    finish_reason = "stop";
                    break;
                }
                if !use_logits && gpu.has_dspark() {
                    let rem = max_new_tokens.saturating_sub(generated.len());
                    let step = gpu.speculative_step(next_tok, rem, self.eos_token_id)?;
                    if !step.emitted.is_empty() {
                        decode_steps += step.emitted.len();
                        for &t in &step.emitted {
                            generated.push(TokenId(t));
                        }
                        if let Err(e) =
                            emit_delta(&generated, &mut decoded_cursor, &mut emitted_text, on_delta)
                        {
                            let _ = gpu.reset_state();
                            return Err(e);
                        }
                    }
                    if step.hit_eos {
                        finish_reason = "eos";
                        eos_committed = true;
                        break;
                    }
                    next_tok = step.next_anchor;
                } else {
                    next_tok = if use_logits {
                        let mut logits = if let Some(ref lora) = self.lm_head_lora {
                            let (mut l, hidden) = gpu.step_logits_and_hidden(next_tok)?;
                            lora.apply_to_logits(&hidden, &mut l)?;
                            l
                        } else {
                            gpu.step_logits(next_tok)?
                        };
                        sample_inkling2_logits(
                            &mut logits,
                            &generated,
                            opts,
                            schema_decoder.as_ref(),
                            &mut rng_state,
                        )?
                    } else {
                        gpu.step_argmax(next_tok)?
                    };
                    decode_steps += 1;
                    if next_tok == self.eos_token_id {
                        finish_reason = "eos";
                        break;
                    }
                    generated.push(TokenId(next_tok));
                    if let Err(e) =
                        emit_delta(&generated, &mut decoded_cursor, &mut emitted_text, on_delta)
                    {
                        let _ = gpu.reset_state();
                        return Err(e);
                    }
                    if let Some(dec) = schema_decoder.as_mut() {
                        let piece = self.tokenizer.token_bytes(TokenId(next_tok))?;
                        dec.observe_bytes(piece);
                        if dec.should_stop_after_commit() {
                            finish_reason = "stop";
                            break;
                        }
                    }
                }
            }
            if decoded_cursor < generated.len() {
                if let Ok(tail) = self
                    .tokenizer
                    .decode_batch_lossy(&generated[decoded_cursor..])
                {
                    if !tail.is_empty() {
                        let _ = on_delta(&tail);
                        emitted_text.push_str(&tail);
                    }
                }
            }

            if finish_reason == "eos" && !eos_committed {
                let _ = gpu.prefill_tokens(&[self.eos_token_id]);
            }
            session.pos = gpu.seq_pos()?;

            let decode_secs = t_decode.elapsed().as_secs_f64();
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            let decode_tok_s = if decode_steps > 0 && decode_secs > 0.0 {
                (decode_steps as f64) / decode_secs
            } else {
                0.0
            };
            let itl_ms = if decode_steps > 0 {
                (decode_secs * 1000.0) / (decode_steps as f64)
            } else {
                0.0
            };
            let mut text = if emitted_text.is_empty() && !generated.is_empty() {
                self.tokenizer.decode_batch_lossy(&generated)?
            } else {
                emitted_text
            };
            if finish_reason == "stop" {
                for s in stop_sequences {
                    if let Some(pos) = text.find(s.as_str()) {
                        text.truncate(pos);
                        break;
                    }
                }
            }
            return Ok(Qwen4GenerateReport {
                prompt_tokens: total_prompt_tokens,
                generated_token_count: generated.len(),
                generated_tokens: generated,
                text,
                finish_reason,
                restored_prefix,
                load_ms: 0.0,
                ttft_ms,
                itl_ms,
                decode_tok_s,
                total_ms,
            });
        }

        if self.lm_head_lora.is_some() {
            return Err(CoreError::Unsupported(
                "TV_INKLING2_LORA requires resident Metal Inkling2 session",
            ));
        }

        let restored_prefix = session.pos;
        let mut last_logits = Vec::new();

        for (i, &tok) in encoded.tokens.iter().enumerate() {
            let need_logits = i + 1 == prompt_len;
            last_logits = self.forward_token(
                tok.0,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
                need_logits,
            )?;
            session.pos += 1;
        }

        let mut generated: Vec<TokenId> = Vec::with_capacity(max_new_tokens);
        let mut finish_reason = "length";
        let mut next_tok = if use_logits {
            sample_inkling2_logits(
                &mut last_logits,
                &generated,
                opts,
                schema_decoder.as_ref(),
                &mut rng_state,
            )?
        } else {
            argmax_f32(&last_logits)
        };
        let ttft_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let mut emitted_text = String::new();

        let emit_delta = |generated: &[TokenId],
                          emitted_text: &mut String,
                          on_delta: &mut dyn FnMut(&str) -> CoreResult<()>|
         -> CoreResult<()> {
            let full = self.tokenizer.decode_batch_lossy(generated)?;
            if full.len() > emitted_text.len() && full.starts_with(emitted_text.as_str()) {
                let delta = &full[emitted_text.len()..];
                if !delta.is_empty() {
                    on_delta(delta)?;
                }
                *emitted_text = full;
            }
            Ok(())
        };

        if next_tok == self.eos_token_id {
            finish_reason = "eos";
        } else {
            generated.push(TokenId(next_tok));
            emit_delta(&generated, &mut emitted_text, on_delta)?;
            if let Some(dec) = schema_decoder.as_mut() {
                let piece = self.tokenizer.token_bytes(TokenId(next_tok))?;
                dec.observe_bytes(piece);
                if dec.should_stop_after_commit() {
                    finish_reason = "stop";
                }
            }
        }

        let t_decode = Instant::now();
        let mut decode_steps = 0_usize;
        while finish_reason == "length" && generated.len() < max_new_tokens {
            if !stop_sequences.is_empty()
                && stop_sequences
                    .iter()
                    .any(|s| !s.is_empty() && emitted_text.contains(s.as_str()))
            {
                finish_reason = "stop";
                break;
            }
            let mut logits = self.forward_token(
                next_tok,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
                true,
            )?;
            session.pos += 1;
            next_tok = if use_logits {
                sample_inkling2_logits(
                    &mut logits,
                    &generated,
                    opts,
                    schema_decoder.as_ref(),
                    &mut rng_state,
                )?
            } else {
                argmax_f32(&logits)
            };
            decode_steps += 1;
            if next_tok == self.eos_token_id {
                finish_reason = "eos";
                break;
            }
            generated.push(TokenId(next_tok));
            emit_delta(&generated, &mut emitted_text, on_delta)?;
            if let Some(dec) = schema_decoder.as_mut() {
                let piece = self.tokenizer.token_bytes(TokenId(next_tok))?;
                dec.observe_bytes(piece);
                if dec.should_stop_after_commit() {
                    finish_reason = "stop";
                    break;
                }
            }
        }

        // Advance session by EOS/end-of-turn token if needed so next turn starts cleanly.
        if finish_reason == "eos" {
            let _ = self.forward_token(
                self.eos_token_id,
                session.pos,
                &mut session.slots,
                &mut session.emb_scratch,
                false,
            );
            session.pos += 1;
        }

        let decode_secs = t_decode.elapsed().as_secs_f64();
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if decode_steps > 0 && decode_secs > 0.0 {
            (decode_steps as f64) / decode_secs
        } else {
            0.0
        };
        let itl_ms = if decode_steps > 0 {
            (decode_secs * 1000.0) / (decode_steps as f64)
        } else {
            0.0
        };

        let mut text = if emitted_text.is_empty() && !generated.is_empty() {
            self.tokenizer.decode_batch_lossy(&generated)?
        } else {
            emitted_text
        };
        if finish_reason == "stop" {
            for s in stop_sequences {
                if let Some(pos) = text.find(s.as_str()) {
                    text.truncate(pos);
                    break;
                }
            }
        }
        Ok(Qwen4GenerateReport {
            prompt_tokens: restored_prefix + prompt_len,
            generated_token_count: generated.len(),
            generated_tokens: generated,
            text,
            finish_reason,
            restored_prefix,
            load_ms: 0.0,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
        })
    }
}

/// Persistent multi-turn KV and short-convolution state for `Inkling2GgufEngine`.
pub struct Inkling2ChatSession {
    pub(super) slots: Vec<SlotKvConvState>,
    pub(super) emb_scratch: Vec<u8>,
    pub(super) pos: usize,
    pub system_initialized: bool,
}

impl Inkling2ChatSession {
    /// Returns the number of tokens currently cached in the session KV/conv state.
    #[must_use]
    pub fn cached_tokens(&self) -> usize {
        self.pos
    }
}

/// Formats a single user turn in the official `Inkling 2` chat template format.
#[must_use]
pub fn format_inkling2_turn_prompt(
    user_text: &str,
    reasoning_effort: &str,
    include_header: bool,
) -> String {
    let lower = reasoning_effort.trim().to_ascii_lowercase();
    let effort_num = match lower.as_str() {
        "none" | "0" | "0.0" => "0",
        "minimal" => "0.1",
        "low" => "0.2",
        "medium" => "0.7",
        "high" => "0.9",
        "xhigh" | "max" => "0.99",
        other => other,
    };
    let mut out = String::new();
    if include_header {
        out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        out.push_str(effort_num);
        out.push_str("<|end_message|>");
    }
    out.push_str("<|message_user|><|content_text|>");
    out.push_str(user_text);
    out.push_str("<|end_message|><|message_model|>");
    if effort_num == "0" {
        out.push_str("<|content_text|>");
    }
    out
}
