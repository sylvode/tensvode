//! Apple Silicon Metal GPU-resident execution driver and multi-slot L1 prefix cache
//! for `Gemma4GgufEngine`.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::{DeviceId, TokenId};
    use tensvode_loader_gguf::ShardedGgufReader;
    use tensvode_metal_core::{
        GEMMA4_MAX_PREFILL_BATCH, Gemma4LayerUpload, Gemma4ModelUpload, Gemma4PrefixSnapshot,
        Gemma4QuantKind, Gemma4QuantMatrixUpload, Gemma4ResidentConfig, MetalResidentGemma4Session,
    };

    use crate::gemma4_gguf::{
        DeltaCallback, Gemma4Metadata, PleTokenCache, StreamingUtf8Emitter, is_cancelled,
        load_1d_f32_optional, load_1d_f32_required,
    };
    use crate::qwen4_agent_cache::{
        MIN_PREFIX_MATCH_LEN, Qwen4GenerateOptions, apply_presence_frequency_penalties,
        apply_repetition_penalty, sample_token_with_top_p_min_p,
    };
    use crate::qwen4_gguf::Qwen4GenerateReport;
    use crate::qwen4_prefix_cache::{
        BoundedPrefixLruCache, PrefixSnapshotHandle, collect_pinned_prefix_boundaries,
        prefix_cache_max_bytes, prefix_cache_max_slots, resolve_prefix_cache_scope,
        strict_serve_isolation_enabled,
    };

    impl PrefixSnapshotHandle for Gemma4PrefixSnapshot {
        fn approx_bytes(&self) -> usize {
            Gemma4PrefixSnapshot::approx_bytes(self)
        }

        fn zeroize_snapshot(&mut self) {
            Gemma4PrefixSnapshot::zeroize_now(self);
        }
    }

    fn gemma4_prefix_cache_enabled() -> bool {
        std::env::var("TV_GEMMA4_PREFIX_CACHE").as_deref() != Ok("0")
            && std::env::var("TV_QWEN4_PREFIX_CACHE").as_deref() != Ok("0")
    }

    fn force_cpu_env() -> bool {
        matches!(
            std::env::var("TV_GEMMA4_FORCE_CPU")
                .unwrap_or_default()
                .trim(),
            "1" | "true" | "TRUE" | "yes" | "YES"
        )
    }

    fn load_upload_matrix_optional(
        reader: &ShardedGgufReader,
        name: &str,
    ) -> CoreResult<Option<Gemma4QuantMatrixUpload>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Ok(None);
        };
        if loc.dims.len() != 2 {
            return Err(CoreError::InvalidLayout("expected 2D Gemma4 weight tensor"));
        }
        let Some(kind) = Gemma4QuantKind::from_ggml_type(loc.ggml_type) else {
            return Ok(None);
        };
        let (in_dim, out_dim) = (loc.dims[0], loc.dims[1]);
        let raw_bytes = reader.read_tensor_raw_bytes(name)?;
        let expected = kind
            .expected_bytes(in_dim, out_dim)
            .ok_or(CoreError::InvalidLayout(
                "Gemma4 matrix alignment or size overflow",
            ))?;
        if raw_bytes.len() != expected {
            return Err(CoreError::ArtifactCorrupted(
                "Gemma4 tensor payload length mismatch",
            ));
        }
        Ok(Some(Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind,
            raw_bytes,
        }))
    }

    fn load_upload_matrix_if_supported(
        reader: &ShardedGgufReader,
        name: &str,
    ) -> CoreResult<Option<Gemma4QuantMatrixUpload>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Err(CoreError::ArtifactCorrupted(
                "required Gemma4 2D tensor missing",
            ));
        };
        if Gemma4QuantKind::from_ggml_type(loc.ggml_type).is_none() {
            return Ok(None);
        }
        load_upload_matrix_optional(reader, name)
    }

    struct Gemma4MetalState {
        session: MetalResidentGemma4Session,
        prefix_cache: BoundedPrefixLruCache<Gemma4PrefixSnapshot>,
    }

    pub(crate) struct Gemma4MetalDriver {
        state: Mutex<Gemma4MetalState>,
        default_context_digest: String,
        n_layer_kv: usize,
        num_layers: usize,
        ple_dim: usize,
        resident_bytes: usize,
    }

    impl Gemma4MetalDriver {
        pub(crate) fn try_build(
            reader: &ShardedGgufReader,
            meta: &Gemma4Metadata,
            model_fingerprint: u64,
        ) -> CoreResult<Option<Self>> {
            if force_cpu_env() {
                return Ok(None);
            }
            let Some(token_embd) = load_upload_matrix_if_supported(reader, "token_embd.weight")?
            else {
                return Ok(None);
            };
            let output_head = if let Some(loc) = reader.tensor_info("output.weight") {
                if Gemma4QuantKind::from_ggml_type(loc.ggml_type).is_none() {
                    return Ok(None);
                }
                load_upload_matrix_optional(reader, "output.weight")?
            } else {
                None
            };
            let output_norm = load_1d_f32_required(reader, "output_norm.weight")?;
            let (per_layer_model_proj, per_layer_proj_norm) = if meta.ple_dim > 0 {
                let Some(mp) =
                    load_upload_matrix_if_supported(reader, "per_layer_model_proj.weight")?
                else {
                    return Ok(None);
                };
                let pn = load_1d_f32_required(reader, "per_layer_proj_norm.weight")?;
                (Some(mp), Some(pn))
            } else {
                (None, None)
            };

            let mut layers = Vec::with_capacity(meta.block_count);
            for l in 0..meta.block_count {
                let Some(wq) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.attn_q.weight"))?
                else {
                    return Ok(None);
                };
                let Some(wo) = load_upload_matrix_if_supported(
                    reader,
                    &format!("blk.{l}.attn_output.weight"),
                )?
                else {
                    return Ok(None);
                };
                let Some(ffn_gate) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.ffn_gate.weight"))?
                else {
                    return Ok(None);
                };
                let Some(ffn_up) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.ffn_up.weight"))?
                else {
                    return Ok(None);
                };
                let Some(ffn_down) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.ffn_down.weight"))?
                else {
                    return Ok(None);
                };

                let (wk, wv, attn_k_norm) = if l < meta.n_layer_kv {
                    let Some(k) =
                        load_upload_matrix_if_supported(reader, &format!("blk.{l}.attn_k.weight"))?
                    else {
                        return Ok(None);
                    };
                    let v_name = format!("blk.{l}.attn_v.weight");
                    let v = if let Some(loc) = reader.tensor_info(&v_name) {
                        if Gemma4QuantKind::from_ggml_type(loc.ggml_type).is_none() {
                            return Ok(None);
                        }
                        load_upload_matrix_optional(reader, &v_name)?
                    } else {
                        None
                    };
                    let kn = load_1d_f32_required(reader, &format!("blk.{l}.attn_k_norm.weight"))?;
                    (Some(k), v, Some(kn))
                } else {
                    (None, None, None)
                };

                let (inp_gate, proj, post_norm) = if meta.ple_dim > 0 {
                    let Some(ig) = load_upload_matrix_if_supported(
                        reader,
                        &format!("blk.{l}.inp_gate.weight"),
                    )?
                    else {
                        return Ok(None);
                    };
                    let Some(pr) =
                        load_upload_matrix_if_supported(reader, &format!("blk.{l}.proj.weight"))?
                    else {
                        return Ok(None);
                    };
                    let pn = load_1d_f32_required(reader, &format!("blk.{l}.post_norm.weight"))?;
                    (Some(ig), Some(pr), Some(pn))
                } else {
                    (None, None, None)
                };

                let layer_output_scale =
                    load_1d_f32_optional(reader, &format!("blk.{l}.layer_output_scale.weight"))?
                        .and_then(|v| v.first().copied())
                        .unwrap_or(1.0_f32);

                layers.push(Gemma4LayerUpload {
                    attn_norm: load_1d_f32_required(reader, &format!("blk.{l}.attn_norm.weight"))?,
                    wq,
                    wk,
                    wv,
                    wo,
                    attn_q_norm: load_1d_f32_required(
                        reader,
                        &format!("blk.{l}.attn_q_norm.weight"),
                    )?,
                    attn_k_norm,
                    post_attention_norm: load_1d_f32_required(
                        reader,
                        &format!("blk.{l}.post_attention_norm.weight"),
                    )?,
                    ffn_norm: load_1d_f32_required(reader, &format!("blk.{l}.ffn_norm.weight"))?,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    post_ffw_norm: load_1d_f32_required(
                        reader,
                        &format!("blk.{l}.post_ffw_norm.weight"),
                    )?,
                    inp_gate,
                    proj,
                    post_norm,
                    layer_output_scale,
                });
            }

            let upload = Gemma4ModelUpload {
                config: Gemma4ResidentConfig {
                    vocab_size: meta.vocab_size,
                    hidden_dim: meta.hidden_dim,
                    ffn_dim: meta.ffn_dim,
                    num_layers: meta.block_count,
                    n_layer_kv: meta.n_layer_kv,
                    num_q_heads: meta.num_q_heads,
                    num_kv_heads: meta.num_kv_heads,
                    head_dim_swa: meta.head_dim_swa,
                    head_dim_global: meta.head_dim_global,
                    sliding_window: meta.sliding_window,
                    is_swa: meta.is_swa.clone(),
                    kv_source: meta.kv_source.clone(),
                    ple_dim: meta.ple_dim,
                    rms_eps: meta.rms_eps,
                    rope_freq_base_swa: meta.rope_freq_base_swa,
                    rope_freq_base_global: meta.rope_freq_base_global,
                    final_logit_softcapping: meta.final_logit_softcapping,
                    max_seq_len: meta.effective_max_seq_len,
                    rope_freqs_global: meta.rope_freqs_global.clone(),
                },
                token_embd,
                output_head,
                output_norm,
                per_layer_model_proj,
                per_layer_proj_norm,
                layers,
            };

            let Ok(session) = MetalResidentGemma4Session::new(upload) else {
                return Ok(None);
            };
            let resident_bytes = session.resident_bytes();
            let prefix_cache = BoundedPrefixLruCache::with_limits(
                prefix_cache_max_slots(),
                prefix_cache_max_bytes(),
            );
            Ok(Some(Self {
                state: Mutex::new(Gemma4MetalState {
                    session,
                    prefix_cache,
                }),
                default_context_digest: format!("gemma4-model-fp:{model_fingerprint:016x}"),
                n_layer_kv: meta.n_layer_kv,
                num_layers: meta.block_count,
                ple_dim: meta.ple_dim,
                resident_bytes,
            }))
        }

        pub(crate) fn resident_bytes(&self) -> usize {
            self.resident_bytes
        }

        pub(crate) fn prefix_cache_slot_count(&self) -> usize {
            self.state.lock().map(|g| g.prefix_cache.len()).unwrap_or(0)
        }

        pub(crate) fn prefix_cache_total_bytes(&self) -> usize {
            self.state
                .lock()
                .map(|g| g.prefix_cache.total_bytes())
                .unwrap_or(0)
        }

        pub(crate) fn clear_prefix_cache(&self) {
            if let Ok(mut guard) = self.state.lock() {
                guard.prefix_cache = BoundedPrefixLruCache::with_limits(
                    prefix_cache_max_slots(),
                    prefix_cache_max_bytes(),
                );
            }
        }

        pub(crate) fn eval_prompt_logits(
            &self,
            prompt_ids: &[TokenId],
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
        ) -> CoreResult<Vec<f32>> {
            if prompt_ids.is_empty() {
                return Err(CoreError::Config("prompt must produce at least one token"));
            }
            let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
            let mut guard = self
                .state
                .lock()
                .map_err(|_| CoreError::HandlePoisoned("Gemma4 Metal session mutex poisoned"))?;
            guard.session.reset_state();
            let prefix_len = prompt_u32.len() - 1;
            let mut cursor = 0_usize;
            let mut ple_batch = Vec::new();
            while cursor < prefix_len {
                let end = (cursor + GEMMA4_MAX_PREFILL_BATCH).min(prefix_len);
                let ple_opt = self.gather_ple_batch(
                    ple_cache,
                    reader,
                    &prompt_u32[cursor..end],
                    &mut ple_batch,
                )?;
                guard
                    .session
                    .prefill_tokens_batch(&prompt_u32[cursor..end], ple_opt)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Gemma4 Metal prefill batch failed",
                    })?;
                cursor = end;
            }
            let last_tok = prompt_u32[prefix_len];
            let mut ple_one = Vec::new();
            let ple_opt = self.gather_ple_one(ple_cache, reader, last_tok, &mut ple_one)?;
            guard
                .session
                .step_token_logits(last_tok, ple_opt)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Gemma4 Metal step_token_logits failed",
                })
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn generate(
            &self,
            prompt_ids: &[TokenId],
            opts: &Qwen4GenerateOptions,
            cancel: Option<&AtomicBool>,
            tokenizer: &dyn Tokenizer,
            eos_token: TokenId,
            turn_end_token: Option<TokenId>,
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
            load_ms: f64,
            mut on_delta: Option<DeltaCallback<'_>>,
        ) -> CoreResult<Qwen4GenerateReport> {
            if prompt_ids.is_empty() {
                return Err(CoreError::Config("prompt must produce at least one token"));
            }
            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let t_start = Instant::now();
            let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
            let prefix_len_total = prompt_u32.len() - 1;

            let scope = resolve_prefix_cache_scope(
                opts,
                &self.default_context_digest,
                gemma4_prefix_cache_enabled(),
                strict_serve_isolation_enabled(),
            );
            let pinned_boundaries = if scope.is_some() {
                collect_pinned_prefix_boundaries(&prompt_u32, tokenizer, opts, None)
            } else {
                Vec::new()
            };

            let mut guard = self
                .state
                .lock()
                .map_err(|_| CoreError::HandlePoisoned("Gemma4 Metal session mutex poisoned"))?;
            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }

            let mut restored_prefix = 0_usize;
            if let Some(ref sc) = scope {
                let state = &mut *guard;
                if let Some((snap, _, matched)) = state.prefix_cache.find_best_prefix(
                    sc.domain_id,
                    &sc.context_digest,
                    &prompt_u32,
                ) {
                    if state.session.restore_prefix(snap, sc.domain_id).is_ok() {
                        restored_prefix = matched;
                    }
                }
            }
            if restored_prefix == 0 {
                guard.session.reset_state();
            }

            let mut ple_batch = Vec::new();
            let mut cursor = restored_prefix;
            let mut next_pin_idx = pinned_boundaries
                .iter()
                .position(|&b| b > cursor)
                .unwrap_or(pinned_boundaries.len());
            let mut last_captured_boundary = restored_prefix;

            while cursor < prefix_len_total {
                if is_cancelled(opts, cancel) {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                let target = if next_pin_idx < pinned_boundaries.len() {
                    pinned_boundaries[next_pin_idx].min(prefix_len_total)
                } else {
                    prefix_len_total
                };
                let end = (cursor + GEMMA4_MAX_PREFILL_BATCH).min(target);
                let ple_opt = self.gather_ple_batch(
                    ple_cache,
                    reader,
                    &prompt_u32[cursor..end],
                    &mut ple_batch,
                )?;
                guard
                    .session
                    .prefill_tokens_batch(&prompt_u32[cursor..end], ple_opt)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Gemma4 Metal prefill batch failed",
                    })?;
                cursor = end;

                if next_pin_idx < pinned_boundaries.len()
                    && cursor == pinned_boundaries[next_pin_idx]
                {
                    if let Some(ref sc) = scope {
                        if let Ok(snap) = guard.session.snapshot_prefix(cursor, sc.domain_id) {
                            guard.prefix_cache.insert_with_priority(
                                sc.domain_id,
                                sc.context_digest.clone(),
                                prompt_u32[..cursor].to_vec(),
                                Vec::new(),
                                snap,
                                true,
                            );
                            last_captured_boundary = cursor;
                        }
                    }
                    next_pin_idx += 1;
                }
            }

            if let Some(ref sc) = scope {
                if prefix_len_total >= MIN_PREFIX_MATCH_LEN
                    && prefix_len_total > last_captured_boundary
                {
                    if let Ok(snap) = guard
                        .session
                        .snapshot_prefix(prefix_len_total, sc.domain_id)
                    {
                        guard.prefix_cache.insert_with_priority(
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

            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }

            let rep_penalty = opts.effective_repetition_penalty();
            let fast_gpu_argmax = (!opts.temperature.is_finite() || opts.temperature <= 0.0)
                && (!rep_penalty.is_finite() || rep_penalty <= 1.0)
                && opts.presence_penalty == 0.0
                && opts.frequency_penalty == 0.0;

            let max_new = opts.max_tokens;
            let mut generated: Vec<TokenId> = Vec::with_capacity(max_new.min(1024));
            let mut emitter = StreamingUtf8Emitter::new(&opts.stop_sequences);
            let mut rng_state = 0x5EED_6E44_A400_0001_u64 ^ (prompt_ids.len() as u64);
            let mut ple_one = Vec::new();
            let mut cur_tok = prompt_u32[prefix_len_total];
            let mut ttft_ms = 0.0_f64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason: &'static str = "length";

            if max_new == 0 {
                let ple_opt = self.gather_ple_one(ple_cache, reader, cur_tok, &mut ple_one)?;
                let _ = guard
                    .session
                    .step_token_argmax(cur_tok, ple_opt)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Gemma4 Metal frontier step failed",
                    })?;
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(Qwen4GenerateReport {
                    prompt_tokens: prompt_ids.len(),
                    restored_prefix,
                    generated_tokens: Vec::new(),
                    generated_token_count: 0,
                    text: String::new(),
                    finish_reason: "length",
                    load_ms,
                    ttft_ms,
                    itl_ms: 0.0,
                    decode_tok_s: 0.0,
                    total_ms: ttft_ms,
                });
            }

            for step in 0..max_new {
                if is_cancelled(opts, cancel) {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                let ple_opt = self.gather_ple_one(ple_cache, reader, cur_tok, &mut ple_one)?;
                let next_tok = if fast_gpu_argmax {
                    let id = guard
                        .session
                        .step_token_argmax(cur_tok, ple_opt)
                        .map_err(|_| CoreError::DeviceFault {
                            device: DeviceId(0),
                            reason: "Gemma4 Metal step_token_argmax failed",
                        })?;
                    TokenId(id)
                } else {
                    let mut logits =
                        guard
                            .session
                            .step_token_logits(cur_tok, ple_opt)
                            .map_err(|_| CoreError::DeviceFault {
                                device: DeviceId(0),
                                reason: "Gemma4 Metal step_token_logits failed",
                            })?;
                    apply_repetition_penalty(&mut logits, &generated, rep_penalty);
                    apply_presence_frequency_penalties(
                        &mut logits,
                        &generated,
                        opts.presence_penalty,
                        opts.frequency_penalty,
                    );
                    sample_token_with_top_p_min_p(
                        &logits,
                        opts.temperature,
                        opts.top_p,
                        opts.min_p,
                        &mut rng_state,
                    )
                };

                if step == 0 {
                    ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                    t_first_tok = Some(Instant::now());
                }

                if next_tok == eos_token || Some(next_tok) == turn_end_token {
                    finish_reason = "stop";
                    break;
                }

                generated.push(next_tok);
                let piece = tokenizer.token_bytes(next_tok)?;
                if emitter.push_bytes(piece, &mut on_delta)? {
                    finish_reason = "stop";
                    break;
                }
                cur_tok = next_tok.0;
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
                generated_tokens: generated,
                generated_token_count: gen_count,
                text,
                finish_reason,
                load_ms,
                ttft_ms,
                itl_ms,
                decode_tok_s,
                total_ms,
            })
        }

        fn gather_ple_batch<'a>(
            &self,
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
            toks: &[u32],
            out: &'a mut Vec<f32>,
        ) -> CoreResult<Option<&'a [f32]>> {
            if self.ple_dim == 0 {
                return Ok(None);
            }
            let Some(cache) = ple_cache else {
                return Err(CoreError::ArtifactCorrupted(
                    "Gemma4 PLE enabled but per_layer_token_embd missing",
                ));
            };
            let active_elems = self.n_layer_kv * self.ple_dim;
            out.clear();
            out.reserve(toks.len() * active_elems);
            for &tok in toks {
                cache.append_token_prefix(reader, tok, active_elems, out)?;
            }
            Ok(Some(out.as_slice()))
        }

        fn gather_ple_one<'a>(
            &self,
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
            tok: u32,
            out: &'a mut Vec<f32>,
        ) -> CoreResult<Option<&'a [f32]>> {
            if self.ple_dim == 0 {
                return Ok(None);
            }
            let Some(cache) = ple_cache else {
                return Err(CoreError::ArtifactCorrupted(
                    "Gemma4 PLE enabled but per_layer_token_embd missing",
                ));
            };
            let full_elems = self.num_layers * self.ple_dim;
            out.clear();
            out.reserve(full_elems);
            cache.append_token_prefix(reader, tok, full_elems, out)?;
            Ok(Some(out.as_slice()))
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use std::sync::atomic::AtomicBool;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::TokenId;
    use tensvode_loader_gguf::ShardedGgufReader;

    use crate::gemma4_gguf::{DeltaCallback, Gemma4Metadata, PleTokenCache};
    use crate::qwen4_agent_cache::Qwen4GenerateOptions;
    use crate::qwen4_gguf::Qwen4GenerateReport;

    pub(crate) struct Gemma4MetalDriver;

    impl Gemma4MetalDriver {
        pub(crate) fn try_build(
            _reader: &ShardedGgufReader,
            _meta: &Gemma4Metadata,
            _model_fingerprint: u64,
        ) -> CoreResult<Option<Self>> {
            Ok(None)
        }

        pub(crate) fn resident_bytes(&self) -> usize {
            0
        }

        pub(crate) fn prefix_cache_slot_count(&self) -> usize {
            0
        }

        pub(crate) fn prefix_cache_total_bytes(&self) -> usize {
            0
        }

        pub(crate) fn clear_prefix_cache(&self) {}

        pub(crate) fn eval_prompt_logits(
            &self,
            _prompt_ids: &[TokenId],
            _ple_cache: Option<&PleTokenCache>,
            _reader: &ShardedGgufReader,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "Gemma4 Metal driver unavailable on this target/feature set",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn generate(
            &self,
            _prompt_ids: &[TokenId],
            _opts: &Qwen4GenerateOptions,
            _cancel: Option<&AtomicBool>,
            _tokenizer: &dyn Tokenizer,
            _eos_token: TokenId,
            _turn_end_token: Option<TokenId>,
            _ple_cache: Option<&PleTokenCache>,
            _reader: &ShardedGgufReader,
            _load_ms: f64,
            _on_delta: Option<DeltaCallback<'_>>,
        ) -> CoreResult<Qwen4GenerateReport> {
            Err(CoreError::Unsupported(
                "Gemma4 Metal driver unavailable on this target/feature set",
            ))
        }
    }
}

pub(crate) use imp::Gemma4MetalDriver;
