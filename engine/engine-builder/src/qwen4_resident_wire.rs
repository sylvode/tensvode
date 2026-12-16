//! Single-`MTLCommandBuffer` GPU-resident Qwen4 wiring layer connecting `Qwen4ExpGgufEngine`
//! to `tensvode_metal_core::MetalResidentQwen4Session`.
//!
//! Moves loaded quantized weight slabs directly into `Qwen4ModelUpload` without retaining
//! duplicate host copies, streams `token_embd` and Layer-1 PLE n-gram rows on demand, and
//! executes prefill-only, greedy GPU argmax, and full-logit steps inside a single Metal
//! command buffer per token.

use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;
use tensvode_loader_gguf::{GgufModelHyperparams, ShardedGgufReader};

use crate::qwen4_gguf::{Qwen4MemoryMode, StreamingEmbeddingSpec};
use crate::qwen4_math::PleConfig;

/// Default maximum sequence length for Qwen4 resident sessions when no `TV_QWEN4_MAX_SEQ_LEN` / `TV_MAX_SEQ_LEN` override is set (1M).
pub(crate) const DEFAULT_QWEN4_MAX_SEQ_LEN: usize = 1_048_576;

/// Resolves effective Qwen4 context ceiling from GGUF `context_length` and optional `TV_QWEN4_MAX_SEQ_LEN`.
#[must_use]
pub(crate) fn resolve_effective_max_seq_len_with_override(
    context_length: usize,
    env_override: Option<&str>,
) -> usize {
    let model_cap = context_length.max(1);
    if let Some(raw) = env_override {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            if parsed > 0 {
                return parsed.min(DEFAULT_QWEN4_MAX_SEQ_LEN);
            }
        }
    }
    model_cap.min(DEFAULT_QWEN4_MAX_SEQ_LEN)
}

/// Resolves effective Qwen4 context ceiling from GGUF `context_length` and `TV_QWEN4_MAX_SEQ_LEN`.
#[must_use]
pub(crate) fn resolve_effective_max_seq_len(context_length: usize) -> usize {
    let env_raw = std::env::var("TV_QWEN4_MAX_SEQ_LEN")
        .ok()
        .or_else(|| std::env::var("TV_MAX_SEQ_LEN").ok());
    resolve_effective_max_seq_len_with_override(context_length, env_raw.as_deref())
}

/// Parameters passed from `Qwen4ExpGgufEngine::open_with_mode` when attempting to construct
/// a GPU-resident `MetalResidentQwen4Session`.
#[allow(dead_code)]
pub(crate) struct ResidentBuildParams<'a> {
    pub memory_mode: Qwen4MemoryMode,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub hc_streams: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub top_k: usize,
    pub context_length: usize,
    pub ple_embd: Option<&'a StreamingEmbeddingSpec>,
    pub ple_config: Option<&'a PleConfig>,
    pub output_norm: &'a [f32],
    pub rope_neox: bool,
    pub deltanet_silu_gate: bool,
    pub deltanet_grouped_k_heads: bool,
}

impl<'a> ResidentBuildParams<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_hyperparams(
        hp: &GgufModelHyperparams,
        memory_mode: Qwen4MemoryMode,
        vocab_size: usize,
        hc_streams: usize,
        rotary_dim: usize,
        top_k: usize,
        ple_embd: Option<&'a StreamingEmbeddingSpec>,
        ple_config: Option<&'a PleConfig>,
        output_norm: &'a [f32],
        rope_neox: bool,
        deltanet_silu_gate: bool,
        deltanet_grouped_k_heads: bool,
    ) -> Self {
        Self {
            memory_mode,
            vocab_size,
            hidden_dim: hp.embedding_length,
            hc_streams,
            num_q_heads: hp.head_count,
            num_kv_heads: hp.head_count_kv,
            head_dim: hp.head_dim,
            rotary_dim,
            rope_theta: hp.rope_freq_base,
            rms_eps: hp.rms_norm_eps,
            top_k,
            context_length: hp.context_length as usize,
            ple_embd,
            ple_config,
            output_norm,
            rope_neox,
            deltanet_silu_gate,
            deltanet_grouped_k_heads,
        }
    }
}

/// Runtime context borrowed from `Qwen4ExpGgufEngine` during resident GPU token execution.
#[allow(dead_code)]
pub(crate) struct ResidentRunContext<'a> {
    pub reader: &'a ShardedGgufReader,
    pub tokenizer: &'a dyn Tokenizer,
    pub token_embd: &'a StreamingEmbeddingSpec,
    pub ple_embd: Option<&'a StreamingEmbeddingSpec>,
    pub ple_config: Option<&'a PleConfig>,
    pub ple_embd_scale: f32,
    pub load_ms: f64,
    pub model_fingerprint: u64,
}

pub(crate) type DeltaCallback<'a> =
    Option<&'a mut dyn FnMut(&str) -> tensvode_core_error::CoreResult<()>>;

/// Emits newly decoded UTF-8-complete text deltas to `on_delta` without splitting multi-byte
/// UTF-8 sequences (skips emission when the trailing character is `\u{FFFD}`).
pub(crate) fn emit_decoded_delta(
    tokenizer: &dyn Tokenizer,
    tokens: &[TokenId],
    emitted_bytes: &mut usize,
    on_delta: &mut DeltaCallback<'_>,
) -> tensvode_core_error::CoreResult<()> {
    let Some(cb) = on_delta.as_deref_mut() else {
        return Ok(());
    };
    let full = tokenizer.decode_batch_lossy(tokens)?;
    if full.len() > *emitted_bytes
        && !full.ends_with('\u{FFFD}')
        && full.is_char_boundary(*emitted_bytes)
    {
        cb(&full[*emitted_bytes..])?;
        *emitted_bytes = full.len();
    }
    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Instant;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::TokenId;
    use tensvode_loader_gguf::{ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len};
    use tensvode_metal_core::{
        MetalBackendHandle, MetalResidentQwen4Session, Qwen4ResidentConfig, Qwen4SparseIndexerGpu,
    };

    use crate::qwen4_agent_cache::{
        Qwen4GenerateOptions, Qwen4PrefixLruCache, StreamingToolJsonValidator,
        apply_presence_frequency_penalties, apply_repetition_penalty, metal_hooks,
        sample_token_with_top_p_min_p, select_constrained_token, trim_at_stop_sequence,
    };
    use crate::qwen4_gguf::{
        QuantizedGgmlMatrix, Qwen4GenerateReport, Qwen4LayerWeights, Qwen4MemoryMode,
        Qwen4MixerWeights,
    };
    use crate::qwen4_math::{HcModuleWeights, compute_ple_ngram_rows};

    use super::{ResidentBuildParams, ResidentRunContext};

    const TOKEN_EMBD_TENSOR_NAME: &str = "token_embd.weight";
    const PLE_EMBD_TENSOR_NAME: &str = "per_layer_token_embd.weight";
    const TOKEN_EMBD_CACHE_CAP: usize = 16_384;
    const PLE_ROW_CACHE_CAP: usize = 65_536;

    #[derive(Clone, Copy)]
    struct EmbeddingTensorLayout {
        ggml_type: u32,
        vocab_size: usize,
        row_elems: usize,
        row_bytes: usize,
    }

    pub(crate) struct ResidentQwen4State {
        pub(crate) session: MetalResidentQwen4Session,
        pub(crate) config: Qwen4ResidentConfig,
        pub(crate) full_attn_layer_indices: Vec<usize>,
        pub(crate) sparse_indexer_attempted: bool,
        pub(crate) sparse_indexer: Option<Qwen4SparseIndexerGpu>,
        pub(crate) mtp_attempted: bool,
        pub(crate) has_mtp: bool,
        pub(crate) prev_tokens: Vec<u32>,
        pub(crate) prefix_cache: Qwen4PrefixLruCache,
        token_embd_layout: Option<EmbeddingTensorLayout>,
        ple_embd_layout: Option<EmbeddingTensorLayout>,
        token_embd_cache: HashMap<u32, Vec<f32>>,
        ple_row_cache: HashMap<u32, Vec<f32>>,
        raw_row_scratch: Vec<u8>,
        pub(crate) emb_scratch: Vec<f32>,
        pub(crate) ple_scratch: Vec<f32>,
    }

    /// GPU-resident single-`MTLCommandBuffer` driver wrapping `MetalResidentQwen4Session`
    /// and rolling Layer-1 PLE n-gram token history (or a concurrent `Qwen35SlotPool` for
    /// dense Qwen3.5 models).
    pub(crate) struct ResidentQwen4MetalDriver {
        state: Option<Mutex<ResidentQwen4State>>,
        qwen35_pool: Option<crate::qwen35_slot_pool::imp::Qwen35SlotPool>,
        resident_bytes: usize,
        max_seq_len: usize,
        is_qwen35_dense: bool,
    }

    impl std::fmt::Debug for ResidentQwen4MetalDriver {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ResidentQwen4MetalDriver")
                .field("resident_bytes", &self.resident_bytes)
                .field("max_seq_len", &self.max_seq_len)
                .finish()
        }
    }

    impl ResidentQwen4MetalDriver {
        /// Returns total weight bytes moved into GPU-resident Metal buffers.
        #[must_use]
        pub(crate) fn resident_bytes(&self) -> usize {
            self.resident_bytes
        }

        #[must_use]
        pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
            tensvode_model_ir::ResidentGpuBackend::Metal
        }

        /// Returns the effective maximum sequence length allocated for this resident session.
        #[must_use]
        pub(crate) fn max_seq_len(&self) -> usize {
            self.max_seq_len
        }

        #[must_use]
        pub(crate) const fn is_qwen35_dense(&self) -> bool {
            self.is_qwen35_dense
        }

        pub(crate) fn lock_state(
            &self,
        ) -> CoreResult<std::sync::MutexGuard<'_, ResidentQwen4State>> {
            let st = self.state.as_ref().ok_or(CoreError::Unsupported(
                "lock_state is only available for Qwen4 MoE sessions",
            ))?;
            st.lock().map_err(|_| {
                CoreError::HandlePoisoned("resident Qwen4 Metal session lock poisoned")
            })
        }

        /// Resets all GPU-resident recurrent states, KV caches, and PLE token history.
        #[allow(dead_code)]
        pub(crate) fn reset_state(&self) -> CoreResult<()> {
            if let Some(pool) = &self.qwen35_pool {
                return pool.reset_all_idle();
            }
            let mut st = self.lock_state()?;
            st.session.reset_state();
            if let Some(idx) = &mut st.sparse_indexer {
                idx.reset_state();
            }
            st.prev_tokens.clear();
            Ok(())
        }

        /// Runs one token step on GPU and returns the full vocabulary logits vector.
        pub(crate) fn step_token_logits(
            &self,
            ctx: &ResidentRunContext<'_>,
            token: TokenId,
            pos: usize,
        ) -> CoreResult<Vec<f32>> {
            if let Some(pool) = &self.qwen35_pool {
                return pool.step_token_logits(ctx, token, pos);
            }
            let mut st = self.lock_state()?;
            if !self.is_qwen35_dense {
                crate::qwen4_indexer_wire::try_attach_sparse_indexer_from_reader(
                    &mut st, ctx.reader,
                );
            }
            if pos == 0 {
                st.session.reset_state();
                if let Some(idx) = &mut st.sparse_indexer {
                    idx.reset_state();
                }
                st.prev_tokens.clear();
            }
            let has_ple = prepare_step_inputs_into(&mut st, ctx, token)?;
            let ResidentQwen4State {
                session,
                emb_scratch,
                ple_scratch,
                ..
            } = &mut *st;
            let ple_slice = has_ple.then_some(ple_scratch.as_slice());
            session
                .step_token_logits(emb_scratch, ple_slice, pos)
                .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))
        }

        /// Runs prompt prefill and autoregressive decoding using default `Qwen4GenerateOptions`.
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

        /// Runs prompt prefill followed by autoregressive decoding with stop sequences,
        /// optional CTRL repetition penalty, and optional JSON grammar constraints.
        #[allow(dead_code)]
        pub(crate) fn generate_with_options(
            &self,
            ctx: &ResidentRunContext<'_>,
            prompt_ids: &[TokenId],
            opts: &Qwen4GenerateOptions,
        ) -> CoreResult<Qwen4GenerateReport> {
            self.generate_with_options_callback(ctx, prompt_ids, opts, None)
        }

        /// Runs prompt prefill and decoding while streaming newly decoded UTF-8 text deltas
        /// to `on_delta` right after the frontier token and each verified decode batch.
        pub(crate) fn generate_with_options_callback(
            &self,
            ctx: &ResidentRunContext<'_>,
            prompt_ids: &[TokenId],
            opts: &Qwen4GenerateOptions,
            mut on_delta: super::DeltaCallback<'_>,
        ) -> CoreResult<Qwen4GenerateReport> {
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            if let Some(pool) = &self.qwen35_pool {
                return pool.generate_with_options_callback(ctx, prompt_ids, opts, on_delta);
            }
            let max_tokens = opts.max_tokens.max(1);
            let temperature = opts.temperature;
            let rep_pen = opts.effective_repetition_penalty();
            let has_stops = !opts.stop_sequences.is_empty();
            let mut emitted_bytes = 0_usize;
            let t_start = Instant::now();
            let mut st = self.lock_state()?;
            if !self.is_qwen35_dense {
                crate::qwen4_mtp_wire::try_attach_mtp_from_reader(&mut st, ctx.reader);
                crate::qwen4_indexer_wire::try_attach_sparse_indexer_from_reader(
                    &mut st, ctx.reader,
                );
            }

            let Some(&last_prompt) = prompt_ids.last() else {
                return Err(CoreError::Config("prompt_ids must be non-empty"));
            };

            let (mut pos, restored_prefix) =
                metal_hooks::prefill_with_prefix_cache(&mut st, ctx, prompt_ids, opts)?;
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }

            let eos = ctx.tokenizer.eos_token();
            let use_json = opts.effective_json_grammar();
            let mut think = ThinkTracker::new(opts, ctx.tokenizer, prompt_ids);
            let use_logits_path = use_json
                || rep_pen > 1.0
                || temperature > 0.0
                || opts.presence_penalty != 0.0
                || opts.frequency_penalty != 0.0;
            let (generated_tokens, mut finish_reason, ttft_ms) = if use_logits_path {
                if on_delta.is_none() && think.is_none() {
                    metal_hooks::run_logits_decode(
                        &mut st,
                        ctx,
                        last_prompt,
                        pos,
                        max_tokens,
                        opts,
                        rep_pen,
                        use_json,
                        eos,
                        t_start,
                    )?
                } else {
                    let mut validator = use_json.then(|| {
                        StreamingToolJsonValidator::for_schema(opts.json_schema.as_deref())
                    });
                    let mut generated = Vec::with_capacity(max_tokens);
                    let mut reason = "Length";
                    let mut cur_tok = last_prompt;
                    let mut rng = pos as u64;
                    let mut ttft = 0.0_f64;
                    while generated.len() < max_tokens {
                        if opts.is_cancelled() {
                            return Err(CoreError::Cancelled("SSE client disconnected"));
                        }
                        let is_first = generated.is_empty();
                        let has_ple = prepare_step_inputs_into(&mut st, ctx, cur_tok)?;
                        let mut logits = {
                            let ResidentQwen4State {
                                session,
                                emb_scratch,
                                ple_scratch,
                                ..
                            } = &mut *st;
                            session
                                .step_token_logits(
                                    emb_scratch,
                                    has_ple.then_some(ple_scratch.as_slice()),
                                    pos,
                                )
                                .map_err(|e| {
                                    CoreError::IoError(format!("MetalResidentQwen4Session: {e}"))
                                })?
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
                        let next_id = if let Some(val) = validator.as_mut() {
                            select_constrained_token(&logits, ctx.tokenizer, eos, val)
                        } else if temperature <= 0.0 {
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
                        };
                        pos += 1;
                        if is_first {
                            ttft = t_start.elapsed().as_secs_f64() * 1000.0;
                        }
                        let next_tok = TokenId(next_id);
                        if next_tok == eos {
                            reason = "Eos";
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
                            reason = "Stop";
                            break;
                        }
                        super::emit_decoded_delta(
                            ctx.tokenizer,
                            &generated,
                            &mut emitted_bytes,
                            &mut on_delta,
                        )?;
                        cur_tok = next_tok;
                        if let Some(tr) = think.as_mut() {
                            tr.on_token(
                                &mut st,
                                ctx,
                                &mut cur_tok,
                                &mut pos,
                                max_tokens,
                                &mut generated,
                                &mut emitted_bytes,
                                &mut on_delta,
                            )?;
                        }
                    }
                    (generated, reason, ttft)
                }
            } else {
                // Zero-overhead fast path (unpenalized, unconstrained).
                let first_id = step_fast_token(&mut st, ctx, last_prompt, pos, temperature)?;
                pos += 1;

                let first_tok = TokenId(first_id);
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let mut generated_tokens = Vec::with_capacity(max_tokens);
                let mut finish_reason = "Length";

                if first_tok == eos {
                    finish_reason = "Eos";
                } else {
                    generated_tokens.push(first_tok);
                    let first_stopped = has_stops
                        && trim_at_stop_sequence(
                            &ctx.tokenizer.decode_batch_lossy(&generated_tokens)?,
                            &opts.stop_sequences,
                        )
                        .is_some();
                    if first_stopped {
                        finish_reason = "Stop";
                    } else {
                        super::emit_decoded_delta(
                            ctx.tokenizer,
                            &generated_tokens,
                            &mut emitted_bytes,
                            &mut on_delta,
                        )?;
                        let mut cur_tok = first_tok;
                        if let Some(tr) = think.as_mut() {
                            tr.on_token(
                                &mut st,
                                ctx,
                                &mut cur_tok,
                                &mut pos,
                                max_tokens,
                                &mut generated_tokens,
                                &mut emitted_bytes,
                                &mut on_delta,
                            )?;
                            while tr.active && generated_tokens.len() < max_tokens {
                                if opts.is_cancelled() {
                                    return Err(CoreError::Cancelled("SSE client disconnected"));
                                }
                                let next_id =
                                    step_fast_token(&mut st, ctx, cur_tok, pos, temperature)?;
                                pos += 1;
                                let next_tok = TokenId(next_id);
                                if next_tok == eos {
                                    finish_reason = "Eos";
                                    break;
                                }
                                generated_tokens.push(next_tok);
                                if has_stops
                                    && trim_at_stop_sequence(
                                        &ctx.tokenizer.decode_batch_lossy(&generated_tokens)?,
                                        &opts.stop_sequences,
                                    )
                                    .is_some()
                                {
                                    finish_reason = "Stop";
                                    break;
                                }
                                super::emit_decoded_delta(
                                    ctx.tokenizer,
                                    &generated_tokens,
                                    &mut emitted_bytes,
                                    &mut on_delta,
                                )?;
                                cur_tok = next_tok;
                                tr.on_token(
                                    &mut st,
                                    ctx,
                                    &mut cur_tok,
                                    &mut pos,
                                    max_tokens,
                                    &mut generated_tokens,
                                    &mut emitted_bytes,
                                    &mut on_delta,
                                )?;
                            }
                        }
                        if finish_reason == "Length" && generated_tokens.len() < max_tokens {
                            if st.has_mtp
                                && temperature <= 0.0
                                && max_tokens >= 2
                                && crate::qwen4_mtp_wire::mtp_env_enabled()
                            {
                                let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
                                finish_reason = if has_stops && on_delta.is_none() {
                                    metal_hooks::run_speculative_with_stops(
                                        &mut st,
                                        ctx,
                                        &prompt_u32,
                                        cur_tok,
                                        pos,
                                        max_tokens,
                                        eos,
                                        &opts.stop_sequences,
                                        &mut generated_tokens,
                                    )?
                                } else if has_stops {
                                    let (mut cur_pos, mut reason) = (pos, "Length");
                                    while generated_tokens.len() < max_tokens {
                                        if opts.is_cancelled() {
                                            return Err(CoreError::Cancelled(
                                                "SSE client disconnected",
                                            ));
                                        }
                                        let prev_len = generated_tokens.len();
                                        let chunk_target = (prev_len + 16).min(max_tokens);
                                        reason = crate::qwen4_mtp_wire::run_speculative_greedy_decode_with_callback(
                                            &mut st, ctx, &prompt_u32, cur_tok, cur_pos, chunk_target, eos, &mut generated_tokens, &mut emitted_bytes, &mut on_delta,
                                        )?;
                                        cur_pos += generated_tokens.len().saturating_sub(prev_len);
                                        if trim_at_stop_sequence(
                                            &ctx.tokenizer.decode_batch_lossy(&generated_tokens)?,
                                            &opts.stop_sequences,
                                        )
                                        .is_some()
                                        {
                                            reason = "Stop";
                                            break;
                                        }
                                        if reason == "Eos" || generated_tokens.len() == prev_len {
                                            break;
                                        }
                                        if let Some(&last) = generated_tokens.last() {
                                            cur_tok = last;
                                        }
                                    }
                                    reason
                                } else {
                                    crate::qwen4_mtp_wire::run_speculative_greedy_decode_with_callback(
                                        &mut st, ctx, &prompt_u32, cur_tok, pos, max_tokens, eos, &mut generated_tokens, &mut emitted_bytes, &mut on_delta,
                                    )?
                                };
                            } else if !self.is_qwen35_dense && temperature <= 0.0 && max_tokens >= 2
                            {
                                let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
                                let (reason, _new_pos) =
                                    crate::qwen4_dflash_wire::metal_spec::run_external_spec_greedy_decode(
                                        &mut st,
                                        ctx,
                                        &prompt_u32,
                                        cur_tok,
                                        pos,
                                        max_tokens,
                                        eos,
                                        &opts.stop_sequences,
                                        &mut generated_tokens,
                                        &mut emitted_bytes,
                                        &mut on_delta,
                                    )?;
                                finish_reason = reason;
                            } else {
                                while generated_tokens.len() < max_tokens {
                                    if opts.is_cancelled() {
                                        return Err(CoreError::Cancelled(
                                            "SSE client disconnected",
                                        ));
                                    }
                                    let next_id =
                                        step_fast_token(&mut st, ctx, cur_tok, pos, temperature)?;
                                    pos += 1;
                                    let next_tok = TokenId(next_id);
                                    if next_tok == eos {
                                        finish_reason = "Eos";
                                        break;
                                    }
                                    generated_tokens.push(next_tok);
                                    if has_stops
                                        && trim_at_stop_sequence(
                                            &ctx.tokenizer.decode_batch_lossy(&generated_tokens)?,
                                            &opts.stop_sequences,
                                        )
                                        .is_some()
                                    {
                                        finish_reason = "Stop";
                                        break;
                                    }
                                    super::emit_decoded_delta(
                                        ctx.tokenizer,
                                        &generated_tokens,
                                        &mut emitted_bytes,
                                        &mut on_delta,
                                    )?;
                                    cur_tok = next_tok;
                                }
                            }
                        }
                    }
                }
                (generated_tokens, finish_reason, ttft_ms)
            };

            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let decode_ms = (total_ms - ttft_ms).max(0.0);
            let decode_tokens = generated_tokens.len().saturating_sub(1);
            let decode_tok_s = if decode_tokens > 0 && decode_ms > 0.0 {
                (decode_tokens as f64) / (decode_ms / 1000.0)
            } else if !generated_tokens.is_empty() && total_ms > 0.0 {
                (generated_tokens.len() as f64) / (total_ms / 1000.0)
            } else {
                0.0
            };
            let itl_ms = if decode_tokens > 0 {
                decode_ms / (decode_tokens as f64)
            } else {
                0.0
            };

            let mut text = ctx.tokenizer.decode_batch_lossy(&generated_tokens)?;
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
                generated_token_count: generated_tokens.len(),
                generated_tokens,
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

    struct ThinkTracker {
        budget: usize,
        end_tok: TokenId,
        nl_tok: Option<TokenId>,
        count: usize,
        active: bool,
    }

    impl ThinkTracker {
        fn new(
            opts: &Qwen4GenerateOptions,
            tok: &dyn tensvode_core_traits::Tokenizer,
            prompt_ids: &[TokenId],
        ) -> Option<Self> {
            let budget = opts.effective_think_budget()?;
            let enc = |s: &str| {
                tok.encode_bytes(s.as_bytes(), Some(s))
                    .ok()
                    .filter(|e| e.tokens.len() == 1)
                    .map(|e| e.tokens[0])
            };
            let end_tok = enc("</think>")?;
            if prompt_ids.iter().rev().take(3).any(|&t| t == end_tok) {
                return None;
            }
            Some(Self {
                budget,
                end_tok,
                nl_tok: enc("\n"),
                count: 0,
                active: true,
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn on_token(
            &mut self,
            st: &mut ResidentQwen4State,
            ctx: &ResidentRunContext<'_>,
            cur_tok: &mut TokenId,
            pos: &mut usize,
            max_tokens: usize,
            generated: &mut Vec<TokenId>,
            emitted: &mut usize,
            cb: &mut super::DeltaCallback<'_>,
        ) -> CoreResult<()> {
            if !self.active {
                return Ok(());
            }
            if *cur_tok == self.end_tok {
                self.active = false;
                return Ok(());
            }
            self.count += 1;
            if self.count < self.budget
                || generated.len() + 2 >= max_tokens
                || *pos + 2 >= st.config.max_seq_len
            {
                return Ok(());
            }
            for tok in [*cur_tok]
                .into_iter()
                .chain(self.nl_tok.map(|_| self.end_tok))
            {
                let has_ple = prepare_step_inputs_into(st, ctx, tok)?;
                let ResidentQwen4State {
                    session,
                    emb_scratch,
                    ple_scratch,
                    ..
                } = &mut *st;
                session
                    .step_token_prefill_only(
                        emb_scratch,
                        has_ple.then_some(ple_scratch.as_slice()),
                        *pos,
                    )
                    .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))?;
                *pos += 1;
            }
            generated.push(self.end_tok);
            if let Some(nl) = self.nl_tok {
                generated.push(nl);
                *cur_tok = nl;
            } else {
                *cur_tok = self.end_tok;
            }
            super::emit_decoded_delta(ctx.tokenizer, generated, emitted, cb)?;
            self.active = false;
            Ok(())
        }
    }

    fn step_fast_token(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        tok: TokenId,
        pos: usize,
        temperature: f32,
    ) -> CoreResult<u32> {
        let has_ple = prepare_step_inputs_into(st, ctx, tok)?;
        let ResidentQwen4State {
            session,
            emb_scratch,
            ple_scratch,
            ..
        } = &mut *st;
        let ple_slice = has_ple.then_some(ple_scratch.as_slice());
        if temperature <= 0.0 {
            session
                .step_token_argmax(emb_scratch, ple_slice, pos)
                .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))
        } else {
            let logits = session
                .step_token_logits(emb_scratch, ple_slice, pos)
                .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))?;
            Ok(sample_temperature_logits(&logits, temperature, pos))
        }
    }

    /// Attempts to move all loaded decoder weights directly into `MetalResidentQwen4Session`.
    ///
    /// Returns `Ok(None)` without mutating `layers`, `output_hc_module`, or `output_head`
    /// whenever the model or runtime environment is not eligible (e.g. `StreamingExperts32Gb`,
    /// `TV_QWEN4_CPU_REF=1`, missing Hyper-Connection tensors, or incompatible quant kinds).
    /// When eligible, moves weight buffers directly into GPU upload and leaves `layers` empty
    /// to avoid retaining a duplicate host copy.
    pub(crate) fn try_build_resident_gpu_driver(
        params: &ResidentBuildParams<'_>,
        layers: &mut Vec<Qwen4LayerWeights>,
        output_hc_module: &mut Option<HcModuleWeights>,
        output_head: &mut Option<QuantizedGgmlMatrix>,
    ) -> CoreResult<Option<ResidentQwen4MetalDriver>> {
        if params.memory_mode != Qwen4MemoryMode::FullResident {
            return Ok(None);
        }
        if std::env::var("TV_QWEN4_CPU_REF").as_deref() == Ok("1") {
            return Ok(None);
        }
        if !MetalBackendHandle::new().capability_axes().is_executable() {
            return Ok(None);
        }

        if let Some(config) = check_resident_eligibility(
            params,
            layers,
            output_hc_module.as_ref(),
            output_head.as_ref(),
        ) {
            let full_attn_layer_indices: Vec<usize> = layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| {
                    matches!(l.mixer, Qwen4MixerWeights::PartialRopeGqa(_)).then_some(i)
                })
                .collect();
            let owned_layers = std::mem::take(layers);
            let owned_out_hc = output_hc_module
                .take()
                .ok_or(CoreError::InvalidLayout("missing output_hc_module"))?;
            let owned_out_head = output_head
                .take()
                .ok_or(CoreError::InvalidLayout("missing output_head"))?;

            let (upload, resident_bytes) =
                build_model_upload(config.clone(), owned_layers, owned_out_hc, owned_out_head)?;
            let session = MetalResidentQwen4Session::new(upload)
                .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session::new: {e}")))?;

            let ple_scratch_cap = match (params.ple_config, params.ple_embd) {
                (Some(cfg), Some(spec)) => cfg.n_heads.saturating_mul(spec.row_elems),
                _ => 0,
            };

            let max_seq_len = config.max_seq_len;
            return Ok(Some(ResidentQwen4MetalDriver {
                state: Some(Mutex::new(ResidentQwen4State {
                    session,
                    config,
                    full_attn_layer_indices,
                    sparse_indexer_attempted: false,
                    sparse_indexer: None,
                    mtp_attempted: false,
                    has_mtp: false,
                    prev_tokens: Vec::new(),
                    prefix_cache: Qwen4PrefixLruCache::new(),
                    token_embd_layout: None,
                    ple_embd_layout: None,
                    token_embd_cache: HashMap::new(),
                    ple_row_cache: HashMap::new(),
                    raw_row_scratch: Vec::new(),
                    emb_scratch: Vec::with_capacity(params.hidden_dim),
                    ple_scratch: Vec::with_capacity(ple_scratch_cap),
                })),
                qwen35_pool: None,
                resident_bytes,
                max_seq_len,
                is_qwen35_dense: false,
            }));
        }

        let Some(dense_cfg) = check_qwen35_dense_eligibility(params, layers, output_head.as_ref())
        else {
            return Ok(None);
        };
        let full_attn_layer_indices: Vec<usize> = layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                matches!(l.mixer, Qwen4MixerWeights::PartialRopeGqa(_)).then_some(i)
            })
            .collect();
        let owned_layers = std::mem::take(layers);
        let owned_out_head = output_head
            .take()
            .ok_or(CoreError::InvalidLayout("missing output_head"))?;
        let (upload, resident_bytes) = build_qwen35_dense_upload(
            dense_cfg.clone(),
            owned_layers,
            params.output_norm.to_vec(),
            owned_out_head,
        )?;
        let session = MetalResidentQwen4Session::new_qwen35_dense(upload).map_err(|e| {
            CoreError::IoError(format!("MetalResidentQwen4Session::new_qwen35_dense: {e}"))
        })?;
        let max_seq_len = dense_cfg.max_seq_len;
        let pool = crate::qwen35_slot_pool::imp::Qwen35SlotPool::new(session, params.hidden_dim)?;
        let _ = full_attn_layer_indices;
        Ok(Some(ResidentQwen4MetalDriver {
            state: None,
            qwen35_pool: Some(pool),
            resident_bytes,
            max_seq_len,
            is_qwen35_dense: true,
        }))
    }

    pub(crate) const fn driver_is_qwen35_dense(driver: &ResidentQwen4MetalDriver) -> bool {
        driver.is_qwen35_dense()
    }

    pub(crate) use super::upload::{
        build_model_upload, build_qwen35_dense_upload, check_qwen35_dense_eligibility,
        check_resident_eligibility, convert_hc, matrix_to_f32_vec, matrix_to_quant_spec,
        slab_to_expert_spec,
    };

    fn resolve_embedding_layout(
        reader: &ShardedGgufReader,
        tensor_name: &str,
        expected_row_elems: usize,
    ) -> CoreResult<EmbeddingTensorLayout> {
        let loc = reader
            .tensor_info(tensor_name)
            .ok_or(CoreError::ArtifactCorrupted(
                "streaming embedding tensor missing from GGUF index",
            ))?;
        if loc.dims.len() < 2 {
            return Err(CoreError::InvalidLayout(
                "streaming embedding tensor must have at least 2 dimensions",
            ));
        }
        let vocab_size = *loc
            .dims
            .last()
            .ok_or(CoreError::InvalidLayout("empty embedding dims"))?;
        let row_elems = loc.dims[..loc.dims.len() - 1]
            .iter()
            .copied()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or(CoreError::InvalidLayout(
                "streaming embedding row element count overflow",
            ))?;
        if row_elems != expected_row_elems {
            return Err(CoreError::InvalidLayout(
                "streaming embedding row width mismatch",
            ));
        }
        let row_bytes = ggml_tensor_byte_len(loc.ggml_type, row_elems)?;
        Ok(EmbeddingTensorLayout {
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
        layout: EmbeddingTensorLayout,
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
            .ok_or(CoreError::InvalidLayout("embedding row offset overflow"))?;
        raw_row_scratch.resize(layout.row_bytes, 0);
        reader.read_tensor_subrange_into(tensor_name, byte_offset, raw_row_scratch)?;
        let decoded =
            decode_ggml_bytes_to_f32(layout.ggml_type, raw_row_scratch, layout.row_elems)?;
        dst.copy_from_slice(&decoded);
        if cache.len() < cache_cap {
            cache.insert(clamped_id, decoded);
        }
        Ok(())
    }

    pub(crate) fn prepare_step_inputs_into(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        token: TokenId,
    ) -> CoreResult<bool> {
        let token_layout = match st.token_embd_layout {
            Some(layout) => layout,
            None => {
                let layout = resolve_embedding_layout(
                    ctx.reader,
                    TOKEN_EMBD_TENSOR_NAME,
                    ctx.token_embd.row_elems,
                )?;
                st.token_embd_layout = Some(layout);
                layout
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
                Some(layout) => layout,
                None => {
                    let layout = resolve_embedding_layout(
                        ctx.reader,
                        PLE_EMBD_TENSOR_NAME,
                        ple_spec.row_elems,
                    )?;
                    st.ple_embd_layout = Some(layout);
                    layout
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

    /// Deterministic temperature-scaled categorical sampler for `temperature > 0.0`.
    pub(crate) fn sample_temperature_logits(
        logits: &[f32],
        temperature: f32,
        step_seed: usize,
    ) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let inv_temp = 1.0_f32 / temperature.max(1e-5_f32);
        let max_val = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_val.is_finite() {
            return 0;
        }
        let mut probs = Vec::with_capacity(logits.len());
        let mut sum = 0.0_f64;
        for &v in logits {
            let p = if v.is_finite() {
                f64::from(((v - max_val) * inv_temp).exp())
            } else {
                0.0
            };
            sum += p;
            probs.push(p);
        }
        if sum <= 0.0 || !sum.is_finite() {
            return 0;
        }
        let mut x = (step_seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let u = ((x >> 11) as f64) * (1.0_f64 / ((1_u64 << 53) as f64));
        let target = u * sum;
        let mut cdf = 0.0_f64;
        for (idx, &p) in probs.iter().enumerate() {
            cdf += p;
            if cdf >= target {
                return idx as u32;
            }
        }
        (probs.len() - 1) as u32
    }

    impl ResidentBuildParams<'_> {
        pub(crate) const fn hidden_size_zero_or_invalid(&self) -> bool {
            self.hidden_dim == 0 || self.hc_streams == 0
        }
    }
}

#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "cuda"
))]
mod imp {
    use tensvode_core_error::CoreResult;
    use tensvode_core_types::TokenId;

    use crate::qwen4_agent_cache::Qwen4GenerateOptions;
    use crate::qwen4_cuda_wire::{ResidentQwen4CudaDriver, try_build_resident_cuda_driver};
    use crate::qwen4_gguf::{QuantizedGgmlMatrix, Qwen4GenerateReport, Qwen4LayerWeights};
    use crate::qwen4_math::HcModuleWeights;
    use crate::qwen35_cuda_wire::{
        ResidentQwen35CudaDriver, try_build_resident_qwen35_cuda_driver,
    };

    use super::{DeltaCallback, ResidentBuildParams, ResidentRunContext};

    /// Unified CUDA GPU-resident driver for Qwen4 MoE (`qwen4exp`) and dense Qwen3.5 (`qwen35`).
    #[derive(Debug)]
    pub(crate) enum ResidentQwen4MetalDriver {
        Qwen4(Box<ResidentQwen4CudaDriver>),
        Qwen35Dense(Box<ResidentQwen35CudaDriver>),
    }

    impl ResidentQwen4MetalDriver {
        #[must_use]
        pub(crate) fn resident_bytes(&self) -> usize {
            match self {
                Self::Qwen4(d) => d.resident_bytes(),
                Self::Qwen35Dense(d) => d.resident_bytes(),
            }
        }

        #[must_use]
        pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
            match self {
                Self::Qwen4(d) => d.resident_backend_kind(),
                Self::Qwen35Dense(d) => d.resident_backend_kind(),
            }
        }

        #[must_use]
        pub(crate) fn max_seq_len(&self) -> usize {
            match self {
                Self::Qwen4(d) => d.max_seq_len(),
                Self::Qwen35Dense(d) => d.max_seq_len(),
            }
        }

        #[allow(dead_code)]
        pub(crate) fn reset_state(&self) -> CoreResult<()> {
            match self {
                Self::Qwen4(d) => d.reset_state(),
                Self::Qwen35Dense(d) => d.reset_state(),
            }
        }

        pub(crate) fn step_token_logits(
            &self,
            ctx: &ResidentRunContext<'_>,
            token: TokenId,
            pos: usize,
        ) -> CoreResult<Vec<f32>> {
            match self {
                Self::Qwen4(d) => d.step_token_logits(ctx, token, pos),
                Self::Qwen35Dense(d) => d.step_token_logits(ctx, token, pos),
            }
        }

        #[allow(dead_code)]
        pub(crate) fn generate_tokens(
            &self,
            ctx: &ResidentRunContext<'_>,
            prompt_ids: &[TokenId],
            max_new_tokens: usize,
            temperature: f32,
        ) -> CoreResult<Qwen4GenerateReport> {
            match self {
                Self::Qwen4(d) => d.generate_tokens(ctx, prompt_ids, max_new_tokens, temperature),
                Self::Qwen35Dense(d) => {
                    d.generate_tokens(ctx, prompt_ids, max_new_tokens, temperature)
                }
            }
        }

        #[allow(dead_code)]
        pub(crate) fn generate_with_options(
            &self,
            ctx: &ResidentRunContext<'_>,
            prompt_ids: &[TokenId],
            opts: &Qwen4GenerateOptions,
        ) -> CoreResult<Qwen4GenerateReport> {
            match self {
                Self::Qwen4(d) => d.generate_with_options(ctx, prompt_ids, opts),
                Self::Qwen35Dense(d) => d.generate_with_options(ctx, prompt_ids, opts),
            }
        }

        pub(crate) fn generate_with_options_callback(
            &self,
            ctx: &ResidentRunContext<'_>,
            prompt_ids: &[TokenId],
            opts: &Qwen4GenerateOptions,
            on_delta: DeltaCallback<'_>,
        ) -> CoreResult<Qwen4GenerateReport> {
            match self {
                Self::Qwen4(d) => d.generate_with_options_callback(ctx, prompt_ids, opts, on_delta),
                Self::Qwen35Dense(d) => {
                    d.generate_with_options_callback(ctx, prompt_ids, opts, on_delta)
                }
            }
        }
    }

    pub(crate) fn try_build_resident_gpu_driver(
        params: &ResidentBuildParams<'_>,
        layers: &mut Vec<Qwen4LayerWeights>,
        output_hc_module: &mut Option<HcModuleWeights>,
        output_head: &mut Option<QuantizedGgmlMatrix>,
    ) -> CoreResult<Option<ResidentQwen4MetalDriver>> {
        if output_hc_module.is_none() && params.hc_streams == 1 {
            if let Some(q35) = try_build_resident_qwen35_cuda_driver(params, layers, output_head)? {
                return Ok(Some(ResidentQwen4MetalDriver::Qwen35Dense(Box::new(q35))));
            }
        }
        Ok(
            try_build_resident_cuda_driver(params, layers, output_hc_module, output_head)?
                .map(|drv| ResidentQwen4MetalDriver::Qwen4(Box::new(drv))),
        )
    }

    pub(crate) const fn driver_is_qwen35_dense(driver: &ResidentQwen4MetalDriver) -> bool {
        matches!(driver, ResidentQwen4MetalDriver::Qwen35Dense(_))
    }
}

#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    not(feature = "cuda")
))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::TokenId;

    use crate::qwen4_agent_cache::Qwen4GenerateOptions;
    use crate::qwen4_gguf::{QuantizedGgmlMatrix, Qwen4GenerateReport, Qwen4LayerWeights};
    use crate::qwen4_math::HcModuleWeights;

    use super::{ResidentBuildParams, ResidentRunContext};

    /// Stub driver for non-macOS or non-`metal` builds.
    #[derive(Debug)]
    pub(crate) struct ResidentQwen4MetalDriver;

    impl ResidentQwen4MetalDriver {
        #[must_use]
        pub(crate) fn resident_bytes(&self) -> usize {
            0
        }

        #[must_use]
        pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
            tensvode_model_ir::ResidentGpuBackend::Metal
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
                "resident Metal Qwen4 driver requires macOS with feature = \"metal\"",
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

        #[allow(dead_code)]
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
            _on_delta: super::DeltaCallback<'_>,
        ) -> CoreResult<Qwen4GenerateReport> {
            Err(CoreError::Unsupported(
                "resident Metal Qwen4 driver requires macOS with feature = \"metal\"",
            ))
        }
    }

    #[allow(clippy::ptr_arg)]
    pub(crate) fn try_build_resident_gpu_driver(
        _params: &ResidentBuildParams<'_>,
        _layers: &mut Vec<Qwen4LayerWeights>,
        _output_hc_module: &mut Option<HcModuleWeights>,
        _output_head: &mut Option<QuantizedGgmlMatrix>,
    ) -> CoreResult<Option<ResidentQwen4MetalDriver>> {
        Ok(None)
    }

    pub(crate) const fn driver_is_qwen35_dense(_driver: &ResidentQwen4MetalDriver) -> bool {
        false
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[path = "qwen4_resident_upload.rs"]
mod upload;

pub(crate) use imp::{
    ResidentQwen4MetalDriver, driver_is_qwen35_dense, try_build_resident_gpu_driver,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) use imp::{
    ResidentQwen4State, convert_hc, matrix_to_f32_vec, matrix_to_quant_spec,
    prepare_step_inputs_into, slab_to_expert_spec,
};

#[cfg(test)]
#[path = "qwen4_resident_wire_tests.rs"]
pub(crate) mod tests;
