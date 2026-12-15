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
                return parsed.min(model_cap);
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
    use tensvode_loader_gguf::{
        GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, ShardedGgufReader,
        decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
    };
    const GGML_TYPE_Q4_0: u32 = 2;
    const GGML_TYPE_Q2_K: u32 = 10;
    const GGML_TYPE_Q3_K: u32 = 11;
    use tensvode_metal_core::{
        MetalBackendHandle, MetalResidentQwen4Session, Qwen4AttnUpload, Qwen4DeltaNetUpload,
        Qwen4ExpertTensorSpec, Qwen4FullAttnUpload, Qwen4HcUpload, Qwen4LayerUpload,
        Qwen4MoEUpload, Qwen4ModelUpload, Qwen4PleUpload, Qwen4QuantKind, Qwen4QuantMatrixSpec,
        Qwen4ResidentConfig, Qwen4SparseIndexerGpu, repack_q8_0_to_q4_0,
    };

    use crate::qwen4_agent_cache::{
        Qwen4GenerateOptions, Qwen4PrefixLruCache, StreamingToolJsonValidator,
        apply_presence_frequency_penalties, apply_repetition_penalty, metal_hooks,
        sample_token_with_top_p_min_p, select_constrained_token, trim_at_stop_sequence,
    };
    use crate::qwen4_gguf::{
        QuantizedGgmlMatrix, QuantizedGgmlMoeSlab, Qwen4GenerateReport, Qwen4LayerWeights,
        Qwen4MemoryMode, Qwen4MixerWeights,
    };
    use crate::qwen4_math::{HcModuleWeights, PleLayerWeights, compute_ple_ngram_rows};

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
    /// and rolling Layer-1 PLE n-gram token history.
    pub(crate) struct ResidentQwen4MetalDriver {
        state: Mutex<ResidentQwen4State>,
        resident_bytes: usize,
        max_seq_len: usize,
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

        /// Returns the effective maximum sequence length allocated for this resident session.
        #[must_use]
        pub(crate) fn max_seq_len(&self) -> usize {
            self.max_seq_len
        }

        pub(crate) fn lock_state(
            &self,
        ) -> CoreResult<std::sync::MutexGuard<'_, ResidentQwen4State>> {
            self.state.lock().map_err(|_| {
                CoreError::HandlePoisoned("resident Qwen4 Metal session lock poisoned")
            })
        }

        /// Resets all GPU-resident recurrent states, KV caches, and PLE token history.
        #[allow(dead_code)]
        pub(crate) fn reset_state(&self) -> CoreResult<()> {
            let mut st = self.state.lock().map_err(|_| {
                CoreError::HandlePoisoned("resident Qwen4 Metal session lock poisoned")
            })?;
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
            let mut st = self.state.lock().map_err(|_| {
                CoreError::HandlePoisoned("resident Qwen4 Metal session lock poisoned")
            })?;
            crate::qwen4_indexer_wire::try_attach_sparse_indexer_from_reader(&mut st, ctx.reader);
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
            let max_tokens = opts.max_tokens.max(1);
            let temperature = opts.temperature;
            let rep_pen = opts.effective_repetition_penalty();
            let has_stops = !opts.stop_sequences.is_empty();
            let mut emitted_bytes = 0_usize;
            let t_start = Instant::now();
            let mut st = self.state.lock().map_err(|_| {
                CoreError::HandlePoisoned("resident Qwen4 Metal session lock poisoned")
            })?;
            crate::qwen4_mtp_wire::try_attach_mtp_from_reader(&mut st, ctx.reader);
            crate::qwen4_indexer_wire::try_attach_sparse_indexer_from_reader(&mut st, ctx.reader);

            let Some(&last_prompt) = prompt_ids.last() else {
                return Err(CoreError::Config("prompt_ids must be non-empty"));
            };

            let (mut pos, restored_prefix) =
                metal_hooks::prefill_with_prefix_cache(&mut st, ctx, prompt_ids)?;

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
                            } else {
                                while generated_tokens.len() < max_tokens {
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

        let Some(config) = check_resident_eligibility(
            params,
            layers,
            output_hc_module.as_ref(),
            output_head.as_ref(),
        ) else {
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
        Ok(Some(ResidentQwen4MetalDriver {
            state: Mutex::new(ResidentQwen4State {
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
            }),
            resident_bytes,
            max_seq_len,
        }))
    }

    fn map_direct_quant_kind(ggml_type: u32) -> Option<Qwen4QuantKind> {
        match ggml_type {
            GGML_TYPE_F32 => Some(Qwen4QuantKind::F32),
            GGML_TYPE_Q8_0 => Some(Qwen4QuantKind::Q8_0),
            GGML_TYPE_Q4_K => Some(Qwen4QuantKind::Q4K),
            GGML_TYPE_Q5_K => Some(Qwen4QuantKind::Q5K),
            GGML_TYPE_Q6_K => Some(Qwen4QuantKind::Q6K),
            GGML_TYPE_IQ4_XS => Some(Qwen4QuantKind::Iq4Xs),
            GGML_TYPE_Q3_K => Some(Qwen4QuantKind::Q3K),
            GGML_TYPE_Q2_K => Some(Qwen4QuantKind::Q2K),
            _ => None,
        }
    }

    fn matrix_is_compatible(
        mat: &QuantizedGgmlMatrix,
        expected_rows: usize,
        expected_cols: usize,
    ) -> bool {
        if mat.out_dim != expected_rows || mat.in_dim != expected_cols {
            return false;
        }
        if let Some(kind) = map_direct_quant_kind(mat.ggml_type) {
            return kind.expected_matrix_bytes(mat.out_dim, mat.in_dim)
                == Some(mat.raw_bytes.len());
        }
        matches!(mat.ggml_type, GGML_TYPE_F16 | GGML_TYPE_BF16)
    }

    fn slab_is_compatible(
        slab: &QuantizedGgmlMoeSlab,
        expected_experts: usize,
        expected_rows: usize,
        expected_cols: usize,
    ) -> bool {
        if slab.num_experts != expected_experts
            || slab.out_dim != expected_rows
            || slab.in_dim != expected_cols
        {
            return false;
        }
        let Some(kind) = map_direct_quant_kind(slab.ggml_type) else {
            return false;
        };
        kind.expected_expert_bytes(slab.num_experts, slab.out_dim, slab.in_dim)
            == Some(slab.raw_bytes.len())
    }

    fn hc_is_compatible(
        hc: &HcModuleWeights,
        hc_dim: usize,
        hc_low_rank: usize,
        inject_rows: usize,
    ) -> bool {
        if hc.norm.len() != hc_dim {
            return false;
        }
        if !matrix_is_compatible(&hc.up, hc_dim, hc_low_rank) {
            return false;
        }
        if inject_rows == 0 {
            if let Some(d) = &hc.down {
                return matrix_is_compatible(d, hc_low_rank, hc_dim);
            }
            if let Some(di) = &hc.down_inject {
                return matrix_is_compatible(di, hc_low_rank, hc_dim);
            }
            return false;
        }
        if let Some(di) = &hc.down_inject {
            return matrix_is_compatible(di, hc_low_rank + inject_rows, hc_dim);
        }
        if let (Some(d), Some(inj)) = (&hc.down, &hc.inject) {
            return matrix_is_compatible(d, hc_low_rank, hc_dim)
                && matrix_is_compatible(inj, inject_rows, hc_dim);
        }
        false
    }

    fn resolve_max_seq_len(context_length: usize) -> usize {
        super::resolve_effective_max_seq_len(context_length)
    }

    fn check_resident_eligibility(
        params: &ResidentBuildParams<'_>,
        layers: &[Qwen4LayerWeights],
        output_hc_module: Option<&HcModuleWeights>,
        output_head: Option<&QuantizedGgmlMatrix>,
    ) -> Option<Qwen4ResidentConfig> {
        if layers.is_empty()
            || params.hidden_size_zero_or_invalid()
            || params.vocab_size == 0
            || params.top_k == 0
        {
            return None;
        }

        let out_hc = output_hc_module?;
        let out_head = output_head?;
        let hc_dim = params.hc_streams.checked_mul(params.hidden_dim)?;
        let hc_low_rank = out_hc.up.in_dim;
        if hc_low_rank == 0 {
            return None;
        }

        if !hc_is_compatible(out_hc, hc_dim, hc_low_rank, 0) {
            return None;
        }
        if !matrix_is_compatible(out_head, params.vocab_size, params.hidden_dim) {
            return None;
        }

        let mut dn_dims: Option<(usize, usize, usize, usize, usize)> = None;
        let mut moe_dims: Option<(usize, usize, usize)> = None;
        let mut ple_layer_idx: Option<usize> = None;
        let mut ple_conv_kernel = 0_usize;
        let mut ple_conv_dilation = 1_usize;
        let mut ple_in_dim_expected: Option<usize> = None;

        for (idx, layer) in layers.iter().enumerate() {
            let hc_attn = layer.hc_attn.as_ref()?;
            let hc_ffn = layer.hc_ffn.as_ref()?;
            if !hc_is_compatible(hc_attn, hc_dim, hc_low_rank, params.hc_streams)
                || !hc_is_compatible(hc_ffn, hc_dim, hc_low_rank, params.hc_streams)
            {
                return None;
            }

            if let Some(ple) = &layer.ple {
                if params.ple_embd.is_none() || params.ple_config.is_none() {
                    return None;
                }
                if ple.conv_kernel == 0
                    || ple.ngram_size == 0
                    || ple.value.out_dim != params.hidden_dim
                    || ple.value.in_dim == 0
                    || ple.key.out_dim != hc_dim
                    || ple.key.in_dim != ple.value.in_dim
                    || ple.norm_key.len() != hc_dim
                    || ple.norm_query.len() != hc_dim
                    || ple.norm_conv.len() != hc_dim
                    || ple.conv1d.len() != hc_dim * ple.conv_kernel
                {
                    return None;
                }
                if let Some(prev_in) = ple_in_dim_expected {
                    if prev_in != ple.value.in_dim {
                        return None;
                    }
                } else {
                    ple_in_dim_expected = Some(ple.value.in_dim);
                    ple_layer_idx = Some(idx);
                    ple_conv_kernel = ple.conv_kernel;
                    ple_conv_dilation = ple.ngram_size;
                }
            }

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
                        return None;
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
                            return None;
                        }
                    } else {
                        dn_dims = Some(cur);
                    }

                    let k_total = dn.num_k_heads * dn.k_dim;
                    let v_total = dn.num_v_heads * dn.v_dim;
                    let conv_ch = 2 * k_total + v_total;

                    let qkv_ok = if dn.fused_qkv_gate {
                        matrix_is_compatible(&dn.qkv_proj, conv_ch + v_total, params.hidden_dim)
                    } else if let Some(gp) = &dn.gate_proj {
                        matrix_is_compatible(&dn.qkv_proj, conv_ch, params.hidden_dim)
                            && matrix_is_compatible(gp, v_total, params.hidden_dim)
                    } else {
                        false
                    };
                    if !qkv_ok {
                        return None;
                    }

                    let ba_ok = if let Some(ba) = &dn.beta_alpha_proj {
                        matrix_is_compatible(ba, 2 * dn.num_v_heads, params.hidden_dim)
                    } else if let (Some(b), Some(a)) = (&dn.beta_proj, &dn.alpha_proj) {
                        matrix_is_compatible(b, dn.num_v_heads, params.hidden_dim)
                            && matrix_is_compatible(a, dn.num_v_heads, params.hidden_dim)
                    } else {
                        false
                    };
                    if !ba_ok {
                        return None;
                    }

                    if dn.ssm_conv1d.as_ref()?.len() != conv_ch * dn.ssm_conv_kernel
                        || dn.ssm_a.as_ref()?.len() != dn.num_v_heads
                        || dn.ssm_dt_bias.as_ref()?.len() != dn.num_v_heads
                        || dn.ssm_norm.as_ref()?.len() != dn.v_dim
                        || !matrix_is_compatible(&dn.ssm_out, params.hidden_dim, v_total)
                    {
                        return None;
                    }
                }
                Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                    if params.num_q_heads == 0
                        || params.num_kv_heads == 0
                        || params.head_dim == 0
                        || params.head_dim > 256
                        || params.num_q_heads % params.num_kv_heads != 0
                        || gqa.gate_proj.is_some()
                    {
                        return None;
                    }
                    let q_total = params.num_q_heads * params.head_dim;
                    let kv_total = params.num_kv_heads * params.head_dim;
                    let wq_rows = if gqa.fused_q_gate {
                        2 * q_total
                    } else {
                        q_total
                    };
                    if !matrix_is_compatible(&gqa.q_proj, wq_rows, params.hidden_dim)
                        || !matrix_is_compatible(&gqa.k_proj, kv_total, params.hidden_dim)
                        || !matrix_is_compatible(&gqa.v_proj, kv_total, params.hidden_dim)
                        || !matrix_is_compatible(&gqa.o_proj, params.hidden_dim, q_total)
                        || gqa.q_norm.as_ref()?.len() != params.head_dim
                        || gqa.k_norm.as_ref()?.len() != params.head_dim
                    {
                        return None;
                    }
                }
            }

            let moe = &layer.moe;
            let num_experts = moe.router.out_dim;
            if num_experts == 0
                || num_experts > 512
                || params.top_k > 32
                || params.top_k > num_experts
                || moe.router.in_dim != params.hidden_dim
            {
                return None;
            }
            if moe.shared_gate_inp.as_ref()?.len() != params.hidden_dim {
                return None;
            }
            let (gate_s, up_s, down_s) = moe.resident_slabs()?;
            let sg = moe.shared_gate.as_ref()?;
            let su = moe.shared_up.as_ref()?;
            let sd = moe.shared_down.as_ref()?;

            let expert_ffn_dim = gate_s.out_dim;
            let shared_ffn_dim = sg.out_dim;
            if expert_ffn_dim == 0 || shared_ffn_dim == 0 {
                return None;
            }
            let cur_moe = (num_experts, expert_ffn_dim, shared_ffn_dim);
            if let Some(prev) = moe_dims {
                if prev != cur_moe {
                    return None;
                }
            } else {
                moe_dims = Some(cur_moe);
            }

            if !slab_is_compatible(gate_s, num_experts, expert_ffn_dim, params.hidden_dim)
                || !slab_is_compatible(up_s, num_experts, expert_ffn_dim, params.hidden_dim)
                || !slab_is_compatible(down_s, num_experts, params.hidden_dim, expert_ffn_dim)
                || !matrix_is_compatible(sg, shared_ffn_dim, params.hidden_dim)
                || !matrix_is_compatible(su, shared_ffn_dim, params.hidden_dim)
                || !matrix_is_compatible(sd, params.hidden_dim, shared_ffn_dim)
            {
                return None;
            }
        }

        let (num_experts, expert_ffn_dim, shared_ffn_dim) = moe_dims?;
        let (dn_kh, dn_vh, dn_kd, dn_vd, dn_ck) = dn_dims.unwrap_or((0, 0, 0, 0, 0));

        Some(Qwen4ResidentConfig {
            num_layers: layers.len(),
            hidden_size: params.hidden_dim,
            hc_count: params.hc_streams,
            hc_low_rank,
            vocab_size: params.vocab_size,
            max_seq_len: resolve_max_seq_len(params.context_length),
            rms_eps: params.rms_eps,
            rope_theta: params.rope_theta,
            partial_rotary_dim: params.rotary_dim,
            full_attn_heads: params.num_q_heads,
            full_attn_kv_heads: params.num_kv_heads,
            full_attn_head_dim: params.head_dim,
            deltanet_num_k_heads: dn_kh,
            deltanet_num_v_heads: dn_vh,
            deltanet_k_dim: dn_kd,
            deltanet_v_dim: dn_vd,
            deltanet_conv_kernel: dn_ck,
            num_experts,
            expert_top_k: params.top_k,
            expert_ffn_dim,
            shared_ffn_dim,
            ple_layer_idx,
            ple_conv_kernel,
            ple_conv_dilation,
        })
    }

    pub(crate) fn matrix_to_f32_vec(mat: QuantizedGgmlMatrix) -> CoreResult<Vec<f32>> {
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
            let row = &mat.raw_bytes[row_idx * row_bytes..(row_idx + 1) * row_bytes];
            let decoded = decode_ggml_bytes_to_f32(mat.ggml_type, row, mat.in_dim)?;
            out.extend_from_slice(&decoded);
        }
        Ok(out)
    }

    fn q4_fast_mode() -> u8 {
        match std::env::var("TV_QWEN4_Q4_FAST").as_deref() {
            Ok("2") => 2,
            Ok("1") => 1,
            _ => 0,
        }
    }

    fn matrix_to_quant_spec_with_q4(
        mat: QuantizedGgmlMatrix,
        allow_q4: bool,
    ) -> CoreResult<Qwen4QuantMatrixSpec> {
        if let Some(kind) = map_direct_quant_kind(mat.ggml_type) {
            if allow_q4 && kind == Qwen4QuantKind::Q8_0 && mat.in_dim % 32 == 0 {
                let raw_bytes = repack_q8_0_to_q4_0(&mat.raw_bytes, mat.out_dim, mat.in_dim)
                    .map_err(|e| CoreError::IoError(format!("repack_q8_0_to_q4_0 failed: {e}")))?;
                return Ok(Qwen4QuantMatrixSpec {
                    rows: mat.out_dim,
                    cols: mat.in_dim,
                    kind: Qwen4QuantKind::Q4_0,
                    raw_bytes,
                });
            }
            return Ok(Qwen4QuantMatrixSpec {
                rows: mat.out_dim,
                cols: mat.in_dim,
                kind,
                raw_bytes: mat.raw_bytes,
            });
        }
        let (rows, cols) = (mat.out_dim, mat.in_dim);
        let vals = matrix_to_f32_vec(mat)?;
        let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Qwen4QuantMatrixSpec {
            rows,
            cols,
            kind: Qwen4QuantKind::F32,
            raw_bytes,
        })
    }

    pub(crate) fn matrix_to_quant_spec(
        mat: QuantizedGgmlMatrix,
    ) -> CoreResult<Qwen4QuantMatrixSpec> {
        matrix_to_quant_spec_with_q4(mat, q4_fast_mode() >= 1)
    }

    fn concat_matrix_specs(
        a: QuantizedGgmlMatrix,
        b: QuantizedGgmlMatrix,
        allow_q4: bool,
    ) -> CoreResult<Qwen4QuantMatrixSpec> {
        let sa = matrix_to_quant_spec_with_q4(a, allow_q4)?;
        let sb = matrix_to_quant_spec_with_q4(b, allow_q4)?;
        if sa.kind == sb.kind {
            let mut raw_bytes = sa.raw_bytes;
            raw_bytes.extend_from_slice(&sb.raw_bytes);
            return Ok(Qwen4QuantMatrixSpec {
                rows: sa.rows + sb.rows,
                cols: sa.cols,
                kind: sa.kind,
                raw_bytes,
            });
        }
        // Mixed quant types on small stacked matrices: convert both to F32.
        let mut raw = Vec::with_capacity((sa.rows + sb.rows) * sa.cols * 4);
        for spec in [sa, sb] {
            if spec.kind == Qwen4QuantKind::F32 {
                raw.extend_from_slice(&spec.raw_bytes);
            } else {
                let ggml_t = quant_kind_to_ggml(spec.kind);
                let row_bytes = ggml_tensor_byte_len(ggml_t, spec.cols)?;
                for r in 0..spec.rows {
                    let slice = &spec.raw_bytes[r * row_bytes..(r + 1) * row_bytes];
                    let dec = decode_ggml_bytes_to_f32(ggml_t, slice, spec.cols)?;
                    for v in dec {
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        Ok(Qwen4QuantMatrixSpec {
            rows: raw.len() / 4,
            cols: 0,
            kind: Qwen4QuantKind::F32,
            raw_bytes: raw,
        })
    }

    fn concat_matrix_specs_checked(
        a: QuantizedGgmlMatrix,
        b: QuantizedGgmlMatrix,
        allow_q4: bool,
    ) -> CoreResult<Qwen4QuantMatrixSpec> {
        let rows = a.out_dim + b.out_dim;
        let cols = a.in_dim;
        let mut spec = concat_matrix_specs(a, b, allow_q4)?;
        spec.rows = rows;
        spec.cols = cols;
        Ok(spec)
    }

    const fn quant_kind_to_ggml(kind: Qwen4QuantKind) -> u32 {
        match kind {
            Qwen4QuantKind::F32 => GGML_TYPE_F32,
            Qwen4QuantKind::Q4_0 => GGML_TYPE_Q4_0,
            Qwen4QuantKind::Q8_0 => GGML_TYPE_Q8_0,
            Qwen4QuantKind::Q4K => GGML_TYPE_Q4_K,
            Qwen4QuantKind::Q5K => GGML_TYPE_Q5_K,
            Qwen4QuantKind::Q6K => GGML_TYPE_Q6_K,
            Qwen4QuantKind::Iq4Xs => GGML_TYPE_IQ4_XS,
            Qwen4QuantKind::Q3K => GGML_TYPE_Q3_K,
            Qwen4QuantKind::Q2K => GGML_TYPE_Q2_K,
        }
    }

    pub(crate) fn slab_to_expert_spec(
        slab: QuantizedGgmlMoeSlab,
    ) -> CoreResult<Qwen4ExpertTensorSpec> {
        let kind = map_direct_quant_kind(slab.ggml_type).ok_or(CoreError::InvalidLayout(
            "unsupported MoE expert slab quantization format for MetalResidentQwen4Session",
        ))?;
        Ok(Qwen4ExpertTensorSpec {
            num_experts: slab.num_experts,
            rows: slab.out_dim,
            cols: slab.in_dim,
            kind,
            raw_bytes: slab.raw_bytes,
        })
    }

    pub(crate) fn convert_hc(
        hc: HcModuleWeights,
        inject_rows: usize,
    ) -> CoreResult<(Qwen4HcUpload, usize)> {
        let allow_q4 = q4_fast_mode() >= 2;
        let down_inject = if inject_rows == 0 {
            let m = hc
                .down
                .or(hc.down_inject)
                .ok_or(CoreError::InvalidLayout("output_hc missing down matrix"))?;
            matrix_to_quant_spec_with_q4(m, allow_q4)?
        } else if let Some(di) = hc.down_inject {
            matrix_to_quant_spec_with_q4(di, allow_q4)?
        } else {
            let d = hc
                .down
                .ok_or(CoreError::InvalidLayout("hc missing down matrix"))?;
            let inj = hc
                .inject
                .ok_or(CoreError::InvalidLayout("hc missing inject matrix"))?;
            concat_matrix_specs_checked(d, inj, allow_q4)?
        };
        let up = matrix_to_quant_spec_with_q4(hc.up, allow_q4)?;
        let bytes = hc
            .norm
            .len()
            .saturating_mul(4)
            .saturating_add(down_inject.raw_bytes.len())
            .saturating_add(up.raw_bytes.len());
        Ok((
            Qwen4HcUpload {
                norm: hc.norm,
                down_inject,
                up,
            },
            bytes,
        ))
    }

    fn convert_ple(ple: PleLayerWeights) -> CoreResult<(Qwen4PleUpload, usize)> {
        let key = matrix_to_f32_vec(ple.key)?;
        let value = matrix_to_f32_vec(ple.value)?;
        let bytes = (key.len()
            + value.len()
            + ple.norm_key.len()
            + ple.norm_query.len()
            + ple.norm_conv.len()
            + ple.conv1d.len())
        .saturating_mul(4);
        Ok((
            Qwen4PleUpload {
                key,
                value,
                norm_key: ple.norm_key,
                norm_query: ple.norm_query,
                norm_conv: ple.norm_conv,
                conv1d: ple.conv1d,
            },
            bytes,
        ))
    }

    fn build_model_upload(
        config: Qwen4ResidentConfig,
        owned_layers: Vec<Qwen4LayerWeights>,
        owned_out_hc: HcModuleWeights,
        owned_out_head: QuantizedGgmlMatrix,
    ) -> CoreResult<(Qwen4ModelUpload, usize)> {
        let q4_mode = q4_fast_mode();
        let allow_body_q4 = q4_mode >= 1;
        let allow_head_q4 = q4_mode >= 2;
        let mut total_bytes = 0_usize;
        let mut gpu_layers = Vec::with_capacity(owned_layers.len());

        for layer in owned_layers {
            let hc_attn_src = layer
                .hc_attn
                .ok_or(CoreError::InvalidLayout("layer missing hc_attn"))?;
            let (hc_attn, b) = convert_hc(hc_attn_src, config.hc_count)?;
            total_bytes = total_bytes.saturating_add(b);

            let ple = match layer.ple {
                Some(p) => {
                    let (up, pb) = convert_ple(p)?;
                    total_bytes = total_bytes.saturating_add(pb);
                    Some(up)
                }
                None => None,
            };

            let attn = match layer.mixer {
                Qwen4MixerWeights::GatedDeltaNet(dn) => {
                    let qkv_gate = if dn.fused_qkv_gate {
                        matrix_to_quant_spec_with_q4(dn.qkv_proj, allow_body_q4)?
                    } else {
                        let gp = dn
                            .gate_proj
                            .ok_or(CoreError::InvalidLayout("DeltaNet missing gate_proj"))?;
                        concat_matrix_specs_checked(dn.qkv_proj, gp, allow_body_q4)?
                    };
                    let beta_alpha = if let Some(ba) = dn.beta_alpha_proj {
                        matrix_to_quant_spec_with_q4(ba, allow_body_q4)?
                    } else {
                        let b_m = dn
                            .beta_proj
                            .ok_or(CoreError::InvalidLayout("DeltaNet missing beta_proj"))?;
                        let a_m = dn
                            .alpha_proj
                            .ok_or(CoreError::InvalidLayout("DeltaNet missing alpha_proj"))?;
                        concat_matrix_specs_checked(b_m, a_m, allow_body_q4)?
                    };
                    let conv1d = dn
                        .ssm_conv1d
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_conv1d"))?;
                    let ssm_a = dn
                        .ssm_a
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_a"))?;
                    let dt_bias = dn
                        .ssm_dt_bias
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_dt_bias"))?;
                    let ssm_norm = dn
                        .ssm_norm
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_norm"))?;
                    let ssm_out = matrix_to_quant_spec_with_q4(dn.ssm_out, allow_body_q4)?;
                    total_bytes = total_bytes
                        .saturating_add(qkv_gate.raw_bytes.len())
                        .saturating_add(beta_alpha.raw_bytes.len())
                        .saturating_add(
                            (conv1d.len() + ssm_a.len() + dt_bias.len() + ssm_norm.len())
                                .saturating_mul(4),
                        )
                        .saturating_add(ssm_out.raw_bytes.len());
                    Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
                        qkv_gate,
                        beta_alpha,
                        conv1d,
                        ssm_a,
                        dt_bias,
                        ssm_norm,
                        ssm_out,
                    })
                }
                Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                    let wq = matrix_to_quant_spec_with_q4(gqa.q_proj, allow_body_q4)?;
                    let wk = matrix_to_quant_spec_with_q4(gqa.k_proj, allow_body_q4)?;
                    let wv = matrix_to_quant_spec_with_q4(gqa.v_proj, allow_body_q4)?;
                    let wo = matrix_to_quant_spec_with_q4(gqa.o_proj, allow_body_q4)?;
                    let q_norm = gqa
                        .q_norm
                        .ok_or(CoreError::InvalidLayout("FullAttn missing q_norm"))?;
                    let k_norm = gqa
                        .k_norm
                        .ok_or(CoreError::InvalidLayout("FullAttn missing k_norm"))?;
                    total_bytes = total_bytes
                        .saturating_add(wq.raw_bytes.len())
                        .saturating_add(wk.raw_bytes.len())
                        .saturating_add(wv.raw_bytes.len())
                        .saturating_add(wo.raw_bytes.len())
                        .saturating_add((q_norm.len() + k_norm.len()).saturating_mul(4));
                    Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                        wq,
                        wk,
                        wv,
                        wo,
                        q_norm,
                        k_norm,
                    })
                }
            };

            let hc_ffn_src = layer
                .hc_ffn
                .ok_or(CoreError::InvalidLayout("layer missing hc_ffn"))?;
            let (hc_ffn, fb) = convert_hc(hc_ffn_src, config.hc_count)?;
            total_bytes = total_bytes.saturating_add(fb);

            let (router, shexp_gate_inp_opt, gate_s, up_s, down_s, sg_opt, su_opt, sd_opt) = layer
                .moe
                .into_resident_parts()
                .ok_or(CoreError::InvalidLayout("MoE slabs not resident"))?;
            let router_w = matrix_to_f32_vec(router)?;
            let shexp_gate_inp = shexp_gate_inp_opt
                .ok_or(CoreError::InvalidLayout("MoE missing shared_gate_inp"))?;
            let gate_exps = slab_to_expert_spec(gate_s)?;
            let up_exps = slab_to_expert_spec(up_s)?;
            let down_exps = slab_to_expert_spec(down_s)?;
            let shexp_gate = matrix_to_quant_spec_with_q4(
                sg_opt.ok_or(CoreError::InvalidLayout("MoE missing shared_gate"))?,
                allow_body_q4,
            )?;
            let shexp_up = matrix_to_quant_spec_with_q4(
                su_opt.ok_or(CoreError::InvalidLayout("MoE missing shared_up"))?,
                allow_body_q4,
            )?;
            let shexp_down = matrix_to_quant_spec_with_q4(
                sd_opt.ok_or(CoreError::InvalidLayout("MoE missing shared_down"))?,
                allow_body_q4,
            )?;

            total_bytes = total_bytes
                .saturating_add((router_w.len() + shexp_gate_inp.len()).saturating_mul(4))
                .saturating_add(gate_exps.raw_bytes.len())
                .saturating_add(up_exps.raw_bytes.len())
                .saturating_add(down_exps.raw_bytes.len())
                .saturating_add(shexp_gate.raw_bytes.len())
                .saturating_add(shexp_up.raw_bytes.len())
                .saturating_add(shexp_down.raw_bytes.len());

            gpu_layers.push(Qwen4LayerUpload {
                hc_attn,
                ple,
                attn,
                hc_ffn,
                moe: Qwen4MoEUpload {
                    router_w,
                    shexp_gate_inp,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                },
            });
        }

        let (output_hc, ohb) = convert_hc(owned_out_hc, 0)?;
        let output_weight = matrix_to_quant_spec_with_q4(owned_out_head, allow_head_q4)?;
        total_bytes = total_bytes
            .saturating_add(ohb)
            .saturating_add(output_weight.raw_bytes.len());

        Ok((
            Qwen4ModelUpload {
                config,
                layers: gpu_layers,
                output_hc,
                output_weight,
            },
            total_bytes,
        ))
    }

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
        const fn hidden_size_zero_or_invalid(&self) -> bool {
            self.hidden_dim == 0 || self.hc_streams == 0
        }
    }
}

#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "cuda"
))]
mod imp {
    pub(crate) use crate::qwen4_cuda_wire::{
        ResidentQwen4CudaDriver as ResidentQwen4MetalDriver,
        try_build_resident_cuda_driver as try_build_resident_gpu_driver,
    };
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
}

pub(crate) use imp::{ResidentQwen4MetalDriver, try_build_resident_gpu_driver};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) use imp::{
    ResidentQwen4State, convert_hc, matrix_to_f32_vec, matrix_to_quant_spec,
    prepare_step_inputs_into, slab_to_expert_spec,
};

#[cfg(test)]
#[path = "qwen4_resident_wire_tests.rs"]
pub(crate) mod tests;
