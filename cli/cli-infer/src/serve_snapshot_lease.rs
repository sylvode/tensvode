//! Resident inference backend dispatch and snapshot-pinned `/v1/chat/completions`
//! lease execution extracted from `openai_serve.rs`.

use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_sdk::{
    DS41_REAL_BASELINE_CONTEXT_1M, Ds41RealEngine, Gemma4GgufEngine, Inkling2GgufEngine,
    Qwen4ExpGgufEngine, Qwen4GenerateOptions, TvqPackRuntimeEngine,
};
use tensvode_runtime_request::{GenerateRequest, LengthOverflowPolicy};

use super::{
    BackendGenerateOutput, ChatCompletionRequest, LiveSseEmitter, ServerState, SseStreamMode,
    ToolStreamPhase, continuous_batch, ext, extract_shared_prefix,
    format_chat_completion_json_with_logprobs, parse_assistant_output,
    parse_chat_completion_request, route_admission, serve_security, serve_voice_ext,
    write_http_response, write_json_error, write_json_string,
};

#[cfg(test)]
pub(super) type MockBackendFn =
    Box<dyn Fn(&str, usize, f32) -> CoreResult<BackendGenerateOutput> + Send + Sync>;

#[cfg(test)]
pub(super) type MockBackendOptsFn = Box<
    dyn Fn(&str, &Qwen4GenerateOptions, IsolationDomainId) -> CoreResult<BackendGenerateOutput>
        + Send
        + Sync,
>;

#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(super) type MockBackendStreamFn = Box<
    dyn Fn(
            &str,
            &Qwen4GenerateOptions,
            IsolationDomainId,
            Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
        ) -> CoreResult<BackendGenerateOutput>
        + Send
        + Sync,
>;

pub(crate) enum ServeBackend {
    Gemma4(Box<Gemma4GgufEngine>),
    Qwen4(Box<Qwen4ExpGgufEngine>),
    Inkling2(Box<Inkling2GgufEngine>),
    Ds41(Arc<Ds41RealEngine>),
    TvqPack(Box<TvqPackRuntimeEngine>),
    Tier0(Box<TensvodeEngine>),
    #[cfg(test)]
    Mock(MockBackendFn),
    #[cfg(test)]
    MockWithOpts(MockBackendOptsFn),
    #[cfg(test)]
    MockStreaming(MockBackendStreamFn),
}

impl ServeBackend {
    /// Returns a shared handle to the resident DeepSeek-V4.1 engine when mounted either directly
    /// from an HF SafeTensors directory or inside a sealed `TVQPACK` v1.0 package.
    pub(crate) fn ds41_real_engine(&self) -> Option<Arc<Ds41RealEngine>> {
        match self {
            Self::Ds41(engine) => Some(Arc::clone(engine)),
            Self::TvqPack(engine) => engine.real_ds41_engine_arc(),
            _ => None,
        }
    }

    /// Returns a borrowed reference to the resident `Inkling2GgufEngine` when mounted.
    pub(crate) fn inkling2_engine(&self) -> Option<&Inkling2GgufEngine> {
        match self {
            Self::Inkling2(engine) => Some(engine.as_ref()),
            _ => None,
        }
    }

    /// Counts prompt tokens for KV admission control (`TV-25`) and `/v1/messages/count_tokens`.
    /// Uses the loaded model's exact embedded tokenizer when available, falling back to the
    /// conservative upper bound `prompt.len().max(1)` (exact for Tier0 byte-level tokenization).
    pub(super) fn count_prompt_tokens(&self, prompt: &str) -> usize {
        let exact = match self {
            Self::Gemma4(engine) => engine.count_prompt_tokens(prompt),
            Self::Qwen4(engine) => engine.count_prompt_tokens(prompt),
            Self::Inkling2(engine) => engine.count_prompt_tokens(prompt),
            Self::Ds41(engine) => engine
                .tokenizer()
                .encode_user_prompt(prompt)
                .ok()
                .map(|v| v.len().max(1)),
            Self::TvqPack(engine) => Some(engine.count_prompt_tokens(prompt)),
            Self::Tier0(engine) => engine
                .tokenizer()
                .encode_bytes(prompt.as_bytes(), Some(prompt))
                .ok()
                .map(|enc| enc.tokens.len().max(1)),
            #[cfg(test)]
            Self::Mock(_) | Self::MockWithOpts(_) | Self::MockStreaming(_) => None,
        };
        continuous_batch::count_prompt_tokens_with(prompt, Some(|_: &str| exact))
    }

    pub(super) fn backend_label(&self) -> &'static str {
        match self {
            Self::Gemma4(engine) => engine.serve_backend_label(),
            Self::Qwen4(engine) => match engine.resident_backend_kind() {
                Some(kind) => kind.qwen4_serve_label(),
                None => "cpu-qwen4",
            },
            Self::Inkling2(engine) => match engine.resident_backend_kind() {
                Some(kind) => kind.inkling2_serve_label(),
                None => "cpu-inkling2",
            },
            Self::Ds41(engine) => engine.backend_label(),
            Self::TvqPack(engine) => engine.backend_label(),
            Self::Tier0(engine) => {
                if engine.has_resident_session() {
                    let tag = engine.backend_arch_tag();
                    if tag.starts_with("sm_") {
                        "cuda-resident"
                    } else if tag.starts_with("apple") {
                        "metal-resident"
                    } else {
                        "gpu-resident"
                    }
                } else {
                    "tier0-cpu"
                }
            }
            #[cfg(test)]
            Self::Mock(_) | Self::MockWithOpts(_) | Self::MockStreaming(_) => "metal-qwen4",
        }
    }

    pub(super) fn ssd_kv_stats(&self) -> Option<tensvode_engine_sdk::SsdKvBridgeStats> {
        match self {
            Self::TvqPack(engine) => engine.ssd_kv_stats(),
            _ => None,
        }
    }

    pub(super) fn causal_decode_device(&self) -> Option<&'static str> {
        match self {
            Self::TvqPack(engine) => engine.causal_decode_device(),
            _ => None,
        }
    }

    /// Executes `ServeBackend::TvqPack` directly, returning `(metrics, token_logprobs, writeback_applied, writeback_gate_alpha)`
    /// on the caller's stack with zero redundant prefill and zero cross-request state.
    #[allow(clippy::type_complexity)]
    pub(super) fn generate_tvqpack_with_details(
        &self,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
        domain: IsolationDomainId,
        hints: &serve_voice_ext::ServeExecutionHints,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> Option<
        CoreResult<(
            BackendGenerateOutput,
            Vec<tensvode_engine_sdk::TvqPackTokenLogprob>,
            bool,
            f32,
        )>,
    > {
        let Self::TvqPack(engine) = self else {
            return None;
        };
        Some((|| {
            let cancel_flag = hints.cancel.clone().or_else(|| opts.cancel.clone());
            let cancel_tok = hints.cancel_token.clone().unwrap_or_default();
            if cancel_flag
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Acquire))
                || cancel_tok.is_cancelled()
            {
                cancel_tok.cancel(serve_voice_ext::monotonic_cancel_ts_ns());
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let shared_prefix_hint = hints
                .shared_prefix_hint
                .clone()
                .filter(|s| !s.is_empty())
                .or_else(|| opts.shared_prefix_hint.clone().filter(|s| !s.is_empty()));
            let tvq_opts = tensvode_engine_sdk::TvqPackGenerateOptions {
                max_tokens: opts.max_tokens.max(1),
                temperature: opts.temperature,
                top_p: opts.top_p,
                seed: None,
                stop_sequences: opts.stop_sequences.clone(),
                json_schema: opts.json_schema.clone(),
                json_grammar: opts.json_grammar,
                shared_prefix_hint,
                cache_context_digest: opts.cache_context_digest.clone(),
                logprobs: opts.logprobs,
                top_logprobs: opts.top_logprobs,
                disable_writeback: opts.disable_writeback,
                writeback_alpha_override: opts.writeback_alpha_override,
            };
            let r = match on_delta {
                Some(cb) => {
                    let cb_flag = cancel_flag.clone();
                    let cb_tok = cancel_tok.clone();
                    let mut guarded_cb = |delta: &str| -> CoreResult<()> {
                        if cb_flag.as_ref().is_some_and(|f| f.load(Ordering::Acquire))
                            || cb_tok.is_cancelled()
                        {
                            cb_tok.cancel(serve_voice_ext::monotonic_cancel_ts_ns());
                            return Err(CoreError::Cancelled("SSE client disconnected"));
                        }
                        cb(delta)
                    };
                    engine.generate_tokens_streaming_with_options(
                        domain,
                        prompt,
                        &tvq_opts,
                        Some(&cancel_tok),
                        Some(&mut guarded_cb),
                    )?
                }
                None => engine.generate_tokens_streaming_with_options(
                    domain,
                    prompt,
                    &tvq_opts,
                    Some(&cancel_tok),
                    None,
                )?,
            };
            Ok((
                BackendGenerateOutput {
                    text: r.text,
                    prompt_tokens: r.prompt_tokens,
                    completion_tokens: r.generated_token_count,
                    restored_prefix: r.restored_prefix,
                    finish_reason: r.finish_reason,
                    ttft_ms: r.ttft_ms,
                    itl_ms: r.itl_ms,
                    decode_tok_s: r.decode_tok_s,
                },
                r.token_logprobs,
                r.writeback_applied,
                r.writeback_gate_alpha,
            ))
        })())
    }

    pub(super) fn context_length(&self) -> usize {
        match self {
            Self::Gemma4(engine) => engine.effective_max_seq_len(),
            Self::Inkling2(engine) => engine.max_context_length(),
            Self::Qwen4(engine) => engine.effective_max_seq_len(),
            Self::Ds41(engine) => engine
                .config()
                .max_position_embeddings
                .max(DS41_REAL_BASELINE_CONTEXT_1M),
            Self::TvqPack(engine) => engine.context_length(),
            Self::Tier0(engine) => ext::resolve_tier0_context_length(engine.has_resident_session()),
            #[cfg(test)]
            Self::Mock(_) | Self::MockWithOpts(_) | Self::MockStreaming(_) => 32_768,
        }
    }

    pub(super) fn generate_with_domain(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
        domain: IsolationDomainId,
    ) -> CoreResult<BackendGenerateOutput> {
        self.generate_with_callback_and_domain(prompt, images, opts, req_seq, domain, None)
    }

    #[allow(dead_code, clippy::type_complexity)]
    pub(super) fn generate_with_callback(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<BackendGenerateOutput> {
        self.generate_with_callback_and_domain(
            prompt,
            images,
            opts,
            req_seq,
            IsolationDomainId::authorized_public(),
            on_delta,
        )
    }

    #[allow(dead_code, clippy::type_complexity)]
    pub(super) fn generate_with_callback_and_domain(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
        domain: IsolationDomainId,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<BackendGenerateOutput> {
        let hints = serve_voice_ext::ServeExecutionHints {
            shared_prefix_hint: opts.shared_prefix_hint.clone(),
            cancel: opts.cancel.clone(),
            cancel_token: None,
        };
        self.generate_with_callback_and_hints(
            prompt, images, opts, req_seq, domain, &hints, on_delta,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn generate_with_callback_and_hints(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
        domain: IsolationDomainId,
        hints: &serve_voice_ext::ServeExecutionHints,
        mut on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<BackendGenerateOutput> {
        if hints.is_cancelled() || opts.is_cancelled() {
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        match self {
            Self::Gemma4(engine) => {
                let mut effective_opts = if opts.isolation_domain_id == Some(domain.raw())
                    && opts.cache_context_digest.is_some()
                {
                    opts.clone()
                } else {
                    let fallback_ctx = opts
                        .cache_context_digest
                        .clone()
                        .unwrap_or_else(|| format!("domain:{}", domain.raw()));
                    opts.clone()
                        .with_cache_isolation(domain.raw(), fallback_ctx)
                };
                serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut effective_opts, hints);
                let cancel_flag = effective_opts.cancel.clone();
                let r = match on_delta {
                    Some(cb) => {
                        let mut guarded_cb = |delta: &str| -> CoreResult<()> {
                            if cancel_flag
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire))
                            {
                                return Err(CoreError::Cancelled("SSE client disconnected"));
                            }
                            cb(delta)
                        };
                        engine.generate_with_callback(
                            prompt,
                            &effective_opts,
                            cancel_flag.as_deref(),
                            &mut guarded_cb,
                        )?
                    }
                    None => engine.generate_with_options(prompt, &effective_opts)?,
                };
                Ok(BackendGenerateOutput {
                    text: r.text,
                    prompt_tokens: r.prompt_tokens,
                    completion_tokens: r.generated_token_count,
                    restored_prefix: r.restored_prefix,
                    finish_reason: r.finish_reason,
                    ttft_ms: r.ttft_ms,
                    itl_ms: r.itl_ms,
                    decode_tok_s: r.decode_tok_s,
                })
            }
            Self::Qwen4(engine) => {
                let mut effective_opts = if opts.isolation_domain_id == Some(domain.raw())
                    && opts.cache_context_digest.is_some()
                {
                    opts.clone()
                } else {
                    let fallback_ctx = opts
                        .cache_context_digest
                        .clone()
                        .unwrap_or_else(|| format!("domain:{}", domain.raw()));
                    opts.clone()
                        .with_cache_isolation(domain.raw(), fallback_ctx)
                };
                serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut effective_opts, hints);
                let cancel_flag = effective_opts.cancel.clone();
                let r = match on_delta {
                    Some(cb) => {
                        let mut guarded_cb = |delta: &str| -> CoreResult<()> {
                            if cancel_flag
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire))
                            {
                                return Err(CoreError::Cancelled("SSE client disconnected"));
                            }
                            cb(delta)
                        };
                        engine.generate_with_callback(prompt, &effective_opts, &mut guarded_cb)?
                    }
                    None => engine.generate_with_options(prompt, &effective_opts)?,
                };
                Ok(BackendGenerateOutput {
                    text: r.text,
                    prompt_tokens: r.prompt_tokens,
                    completion_tokens: r.generated_token_count,
                    restored_prefix: r.restored_prefix,
                    finish_reason: r.finish_reason,
                    ttft_ms: r.ttft_ms,
                    itl_ms: r.itl_ms,
                    decode_tok_s: r.decode_tok_s,
                })
            }
            Self::Inkling2(engine) => {
                let mut ink_opts = opts.clone();
                ink_opts.max_tokens = ink_opts.max_tokens.max(1);
                if ink_opts.isolation_domain_id.is_none() {
                    ink_opts.isolation_domain_id = Some(domain.raw());
                }
                serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut ink_opts, hints);
                let cancel_flag = ink_opts.cancel.clone();
                let r = match on_delta {
                    Some(cb) => {
                        let mut guarded_cb = |delta: &str| -> CoreResult<()> {
                            if cancel_flag
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire))
                            {
                                return Err(CoreError::Cancelled("SSE client disconnected"));
                            }
                            cb(delta)
                        };
                        if images.is_empty() {
                            engine.generate_with_options_fallible(
                                prompt,
                                &ink_opts,
                                &mut guarded_cb,
                            )?
                        } else {
                            engine.generate_with_images_options_fallible(
                                prompt,
                                images,
                                None,
                                &ink_opts,
                                &mut guarded_cb,
                            )?
                        }
                    }
                    None => {
                        if images.is_empty() {
                            let mut noop = |_: &str| {
                                if cancel_flag
                                    .as_ref()
                                    .is_some_and(|f| f.load(Ordering::Acquire))
                                {
                                    return Err(CoreError::Cancelled("SSE client disconnected"));
                                }
                                Ok(())
                            };
                            engine.generate_with_options_fallible(prompt, &ink_opts, &mut noop)?
                        } else {
                            let mut noop = |_: &str| {
                                if cancel_flag
                                    .as_ref()
                                    .is_some_and(|f| f.load(Ordering::Acquire))
                                {
                                    return Err(CoreError::Cancelled("SSE client disconnected"));
                                }
                                Ok(())
                            };
                            engine.generate_with_images_options_fallible(
                                prompt, images, None, &ink_opts, &mut noop,
                            )?
                        }
                    }
                };
                Ok(BackendGenerateOutput {
                    text: r.text,
                    prompt_tokens: r.prompt_tokens,
                    completion_tokens: r.generated_token_count,
                    restored_prefix: r.restored_prefix,
                    finish_reason: r.finish_reason,
                    ttft_ms: r.ttft_ms,
                    itl_ms: r.itl_ms,
                    decode_tok_s: r.decode_tok_s,
                })
            }
            Self::Ds41(engine) => {
                let cancel_flag = hints.cancel.clone().or_else(|| opts.cancel.clone());
                let cancel_tok = hints.cancel_token.clone().unwrap_or_default();
                if cancel_flag
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Acquire))
                    || cancel_tok.is_cancelled()
                {
                    cancel_tok.cancel(serve_voice_ext::monotonic_cancel_ts_ns());
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                let out = match on_delta {
                    Some(cb) => {
                        let cb_flag = cancel_flag.clone();
                        let cb_tok = cancel_tok.clone();
                        let mut guarded_cb = |delta: &str| -> CoreResult<()> {
                            if cb_flag.as_ref().is_some_and(|f| f.load(Ordering::Acquire))
                                || cb_tok.is_cancelled()
                            {
                                cb_tok.cancel(serve_voice_ext::monotonic_cancel_ts_ns());
                                return Err(CoreError::Cancelled("SSE client disconnected"));
                            }
                            cb(delta)
                        };
                        engine
                            .generate_tokens_speculative_streaming(
                                prompt,
                                opts.max_tokens.max(1),
                                opts.temperature,
                                Some(&cancel_tok),
                                Some(&mut guarded_cb),
                            )?
                            .base
                    }
                    None => {
                        engine
                            .generate_tokens_speculative_streaming(
                                prompt,
                                opts.max_tokens.max(1),
                                opts.temperature,
                                Some(&cancel_tok),
                                None,
                            )?
                            .base
                    }
                };
                Ok(BackendGenerateOutput {
                    text: out.text,
                    prompt_tokens: out.prompt_tokens.len().max(1),
                    completion_tokens: out.generated_tokens.len(),
                    restored_prefix: 0,
                    finish_reason: out.finish_reason,
                    ttft_ms: out.ttft_ms,
                    itl_ms: out.itl_ms,
                    decode_tok_s: out.decode_tok_s,
                })
            }
            Self::TvqPack(_) => {
                if (opts.disable_writeback || opts.writeback_alpha_override.is_some())
                    && self
                        .generate_tvqpack_with_details(prompt, opts, domain, hints, None)
                        .is_none()
                {
                    return Err(CoreError::Unsupported(
                        "online writeback ablation is only supported on fused Inkling-2 TVQPACK",
                    ));
                }
                let (out, _, _, _) = self
                    .generate_tvqpack_with_details(prompt, opts, domain, hints, on_delta)
                    .ok_or(CoreError::Unsupported("missing TVQPACK runtime"))??;
                Ok(out)
            }
            Self::Tier0(engine) => {
                let req = GenerateRequest {
                    request_id: RequestId(req_seq),
                    domain,
                    prompt: prompt.as_bytes().to_vec(),
                    max_new_tokens: opts.max_tokens.max(1),
                    sampling: SamplingParams {
                        temperature: f64::from(opts.temperature),
                        json_schema: opts.json_schema.clone().or_else(|| {
                            opts.json_grammar
                                .then(|| r#"{"type":"object"}"#.to_string())
                        }),
                        ..SamplingParams::default()
                    },
                    stop_strings: opts.stop_sequences.clone(),
                    draft_k: 0,
                    overflow_policy: LengthOverflowPolicy::RejectOverflow,
                    priority: 0,
                };
                let cancel = hints.cancel_token.clone().unwrap_or_default();
                let cancel_flag = hints.cancel.clone().or_else(|| opts.cancel.clone());
                if cancel_flag
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Acquire))
                {
                    cancel.cancel(serve_voice_ext::monotonic_cancel_ts_ns());
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                let t_start = Instant::now();
                let mut ttft_ms: Option<f64> = None;
                let resp = engine.generate_with_callback(&req, &cancel, |chunk| {
                    if cancel_flag
                        .as_ref()
                        .is_some_and(|f| f.load(Ordering::Acquire))
                    {
                        cancel.cancel(serve_voice_ext::monotonic_cancel_ts_ns());
                        return Err(CoreError::Cancelled("SSE client disconnected"));
                    }
                    if ttft_ms.is_none() && !chunk.is_empty() {
                        ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    if let Some(cb) = on_delta.as_deref_mut() {
                        if !chunk.is_empty() {
                            cb(chunk)?;
                        }
                    }
                    Ok(())
                })?;
                let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let ttft = ttft_ms.unwrap_or(total_ms);
                let decode_ms = (total_ms - ttft).max(0.0);
                let dec_toks = resp.generated_token_count.saturating_sub(1);
                let decode_tok_s = if dec_toks > 0 && decode_ms > 0.0 {
                    (dec_toks as f64) / (decode_ms / 1000.0)
                } else if resp.generated_token_count > 0 && total_ms > 0.0 {
                    (resp.generated_token_count as f64) / (total_ms / 1000.0)
                } else {
                    0.0
                };
                let itl_ms = if dec_toks > 0 {
                    decode_ms / (dec_toks as f64)
                } else {
                    0.0
                };
                Ok(BackendGenerateOutput {
                    text: resp.text,
                    prompt_tokens: resp.truncation.original_tokens,
                    completion_tokens: resp.generated_token_count,
                    restored_prefix: resp.restored_prefix_tokens,
                    finish_reason: "stop",
                    ttft_ms: ttft,
                    itl_ms,
                    decode_tok_s,
                })
            }
            #[cfg(test)]
            Self::Mock(func) => {
                let out = func(prompt, opts.max_tokens, opts.temperature)?;
                if hints.is_cancelled() || opts.is_cancelled() {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                if let Some(cb) = on_delta {
                    if !out.text.is_empty() {
                        cb(&out.text)?;
                    }
                }
                Ok(out)
            }
            #[cfg(test)]
            Self::MockWithOpts(func) => {
                let mut effective_opts = opts.clone();
                serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut effective_opts, hints);
                let out = func(prompt, &effective_opts, domain)?;
                if hints.is_cancelled() || effective_opts.is_cancelled() {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                if let Some(cb) = on_delta {
                    if !out.text.is_empty() {
                        cb(&out.text)?;
                    }
                }
                Ok(out)
            }
            #[cfg(test)]
            Self::MockStreaming(func) => {
                let mut effective_opts = opts.clone();
                serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut effective_opts, hints);
                func(prompt, &effective_opts, domain, on_delta)
            }
        }
    }
}

pub(super) fn handle_chat_completions(mut stream: TcpStream, state: &ServerState, raw_body: &[u8]) {
    let request_arrival = Instant::now();
    let Ok(body_str) = std::str::from_utf8(raw_body) else {
        write_json_error(
            &mut stream,
            400,
            "Bad Request",
            "request body must be UTF-8 JSON",
            "invalid_request_error",
        );
        return;
    };
    let chat_req = match parse_chat_completion_request(body_str) {
        Ok(parsed) => parsed,
        Err(msg) => {
            write_json_error(
                &mut stream,
                400,
                "Bad Request",
                &msg,
                "invalid_request_error",
            );
            return;
        }
    };
    if let Some(native_rt) = state.native_runtime() {
        handle_native_chat_completions_on_shared_trunk(stream, &native_rt, &chat_req);
        return;
    }
    let snap = state.active_payload();
    // B2.09: pin the active compose snapshot ONCE at request start and bind KV isolation domain.
    let (_pinned_compose, compose_prov) = match state
        .compose_hotswap
        .pin_for_request(chat_req.tensvode_isolation_domain.as_deref())
    {
        Ok(pair) => pair,
        Err(e) => {
            write_json_error(
                &mut stream,
                409,
                "Conflict",
                &e.to_string(),
                "compose_isolation_error",
            );
            return;
        }
    };
    // Q43/Q78: pin the active quant generation ONCE at request start; fail closed on lease fault.
    let quant_lease = match state
        .quant_control
        .acquire_request_lease_checked(&compose_prov.isolation_domain_label)
    {
        Ok(lease) => lease,
        Err(err) => {
            write_json_error(
                &mut stream,
                503,
                "Service Unavailable",
                &err.to_string(),
                "quant_lease_unavailable",
            );
            return;
        }
    };
    let prompt = serve_voice_ext::render_chat_prompt_for_backend(
        &snap.backend,
        &state.model_id,
        chat_req.model.as_deref(),
        &chat_req.messages,
        &chat_req.tools,
        chat_req.enable_thinking,
    );
    let rendered_shared_prefix = extract_shared_prefix(
        &snap.backend,
        &state.model_id,
        chat_req.model.as_deref(),
        &chat_req.messages,
        &chat_req.tools,
        chat_req.enable_thinking,
    );
    let _ = state
        .compose_hotswap
        .observe_isolated_prefix(&compose_prov, &prompt);
    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let rendered_prompts = [prompt.as_str()];
    let Some(mut admission) = route_admission::AdmittedHttpInference::admit_or_write_error(
        &mut stream,
        state,
        &snap.backend,
        route_admission::HttpInferenceAdmissionRequest {
            request_id: req_seq,
            isolation_domain: compose_prov.isolation_domain_id,
            shared_prefix: rendered_shared_prefix.clone(),
            rendered_prompts: &rendered_prompts,
            max_new_tokens_per_prompt: chat_req.max_tokens,
            max_tokens_explicit: chat_req.max_tokens_explicit,
            priority: chat_req.priority,
            queue_timeout_ms: chat_req.queue_timeout_ms,
        },
    ) else {
        return;
    };
    eprintln!(
        "[tv-serve] req={req_seq} start stream={} msgs={} tools={} prompt_bytes={} max_tokens={} temp={:.2}",
        chat_req.stream,
        chat_req.messages.len(),
        chat_req.tools.len(),
        prompt.len(),
        chat_req.max_tokens,
        chat_req.temperature,
    );
    let completion_id = format!("chatcmpl-tv-{req_seq}");
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let model_name = chat_req.model.as_deref().unwrap_or(&state.model_id);
    let has_tools = !chat_req.tools.is_empty();
    let mut cache_ctx_digest = state.qwen4_cache_context_digest(&snap, &compose_prov);
    if let Some(ref ql) = quant_lease {
        let qs = ql.snapshot();
        cache_ctx_digest = format!(
            "{cache_ctx_digest}|qgen={}|qbind={}|qplan={}",
            qs.generation,
            qs.binding_id.to_hex(),
            qs.plan_id.to_hex()
        );
    }
    let mut gen_opts = chat_req
        .to_qwen4_options_with_isolation(compose_prov.isolation_domain_id, cache_ctx_digest);
    serve_voice_ext::ensure_backend_stop_sequences(
        &snap.backend,
        &state.model_id,
        chat_req.model.as_deref(),
        &mut gen_opts.stop_sequences,
    );
    let exec_hints = serve_voice_ext::ServeExecutionHints {
        shared_prefix_hint: (!rendered_shared_prefix.is_empty()).then_some(rendered_shared_prefix),
        cancel: None,
        cancel_token: None,
    };
    serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut gen_opts, &exec_hints);

    if chat_req.stream {
        let cors = serve_security::format_active_cors_headers();
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{cors}Cache-Control: no-cache\r\nConnection: close\r\n\r\n: tv-prefill\n\n"
        );
        if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let disconnect_watcher = serve_voice_ext::SseDisconnectWatcher::watch(&stream);
        let cancel_flag = disconnect_watcher.cancel_flag();
        let cancel_token = disconnect_watcher.cancel_token();
        let stream_hints = serve_voice_ext::ServeExecutionHints {
            shared_prefix_hint: exec_hints.shared_prefix_hint.clone(),
            cancel: Some(Arc::clone(&cancel_flag)),
            cancel_token: Some(cancel_token.clone()),
        };
        let mut stream_gen_opts = gen_opts.clone();
        serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut stream_gen_opts, &stream_hints);
        let hb_stop = Arc::new(AtomicBool::new(false));
        let hb_handle = stream.try_clone().ok().map(|mut hb_stream| {
            let stop_flag = Arc::clone(&hb_stop);
            let hb_cancel = Arc::clone(&cancel_flag);
            let hb_cancel_tok = cancel_token.clone();
            std::thread::spawn(move || {
                while !stop_flag.load(Ordering::Acquire) && !hb_cancel.load(Ordering::Acquire) {
                    let wait_start = Instant::now();
                    let keepalive_interval = Duration::from_secs(5);
                    while wait_start.elapsed() < keepalive_interval {
                        if stop_flag.load(Ordering::Acquire) || hb_cancel.load(Ordering::Acquire) {
                            return;
                        }
                        let rem = keepalive_interval.saturating_sub(wait_start.elapsed());
                        std::thread::park_timeout(rem.min(Duration::from_millis(250)));
                    }
                    if stop_flag.load(Ordering::Acquire) || hb_cancel.load(Ordering::Acquire) {
                        return;
                    }
                    if hb_stream.write_all(b": keep-alive\n\n").is_err()
                        || hb_stream.flush().is_err()
                    {
                        hb_cancel.store(true, Ordering::Release);
                        hb_cancel_tok.cancel(serve_voice_ext::monotonic_cancel_ts_ns());
                        return;
                    }
                }
            })
        });
        let mut sse_writer = serve_voice_ext::CancellableSseWriter::new(
            &mut stream,
            Arc::clone(&cancel_flag),
            cancel_token,
        );
        let mut emitter = LiveSseEmitter {
            stream: &mut sse_writer,
            completion_id: &completion_id,
            created,
            model_id: model_name,
            has_tools,
            role_sent: false,
            mode: SseStreamMode::Start,
            tool_phase: ToolStreamPhase::SeekingName,
            streamed_tool_calls: 0,
            pending: String::new(),
            hb_stop,
            hb_handle,
            last_keepalive: Instant::now(),
            request_arrival,
            first_content_ms: None,
            write_failed: false,
        };
        let cb_cancel = Arc::clone(&cancel_flag);
        let mut on_delta = |delta: &str| -> CoreResult<()> {
            if cb_cancel.load(Ordering::Acquire) {
                emitter.write_failed = true;
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            admission.on_stream_delta(delta);
            emitter.push_delta_cancellable(delta, &cb_cancel)
        };
        if (chat_req.disable_writeback || chat_req.writeback_alpha_override.is_some())
            && !matches!(*snap.backend, ServeBackend::TvqPack(_))
        {
            emitter.stop_heartbeat();
            let err_sse = "data: {\"error\":{\"message\":\"online writeback ablation is only supported on fused Inkling-2 TVQPACK\",\"type\":\"unsupported_error\"}}\n\ndata: [DONE]\n\n";
            let _ = emitter.stream.write_all(err_sse.as_bytes());
            let _ = emitter.stream.flush();
            return;
        }
        let mut tvq_stream_lps: Option<Vec<tensvode_engine_sdk::TvqPackTokenLogprob>> = None;
        let gen_res = if let Some(tvq_res) = snap.backend.generate_tvqpack_with_details(
            &prompt,
            &stream_gen_opts,
            compose_prov.isolation_domain_id,
            &stream_hints,
            Some(&mut on_delta),
        ) {
            tvq_res.map(|(out, lps, _, _)| {
                tvq_stream_lps = Some(lps);
                out
            })
        } else {
            snap.backend.generate_with_callback_and_hints(
                &prompt,
                &chat_req.image_urls,
                &stream_gen_opts,
                req_seq,
                compose_prov.isolation_domain_id,
                &stream_hints,
                Some(&mut on_delta),
            )
        };
        let metrics = match gen_res {
            Ok(out) => out,
            Err(e) => {
                eprintln!("[tv-serve] req={req_seq} error={e}");
                emitter.stop_heartbeat();
                if !emitter.write_failed && !disconnect_watcher.is_disconnected() {
                    let mut err_sse = String::from("data: {\"error\":{\"message\":");
                    write_json_string(&mut err_sse, &e.to_string());
                    err_sse.push_str(",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n");
                    let _ = emitter.stream.write_all(err_sse.as_bytes());
                    let _ = emitter.stream.flush();
                }
                return;
            }
        };
        let mut parsed = parse_assistant_output(
            &metrics.text,
            &stream_gen_opts.stop_sequences,
            has_tools,
            metrics.finish_reason,
        );
        for (idx, tc) in parsed.tool_calls.iter_mut().enumerate() {
            tc.id = format!("call_tv_{created}_{req_seq}_{idx}");
        }
        eprintln!(
            "[tv-serve] req={req_seq} done stream=true prompt={} cached={} gen={} ttft_ms={:.1} first_content_ms={:.1} tok_s={:.2} tool_calls={} finish={}",
            metrics.prompt_tokens,
            metrics.restored_prefix,
            metrics.completion_tokens,
            metrics.ttft_ms,
            emitter.first_content_ms.unwrap_or(metrics.ttft_ms),
            metrics.decode_tok_s,
            parsed.tool_calls.len(),
            parsed.finish_reason,
        );
        if parsed.finish_reason == "length"
            && std::env::var("TV_INKLING2_PROFILE")
                .ok()
                .is_some_and(|v| !v.is_empty() && v != "0")
        {
            let tail_start = metrics
                .text
                .char_indices()
                .rev()
                .nth(240)
                .map_or(0, |(idx, _)| idx);
            eprintln!(
                "[tv-serve] req={req_seq} length_tail={:?}",
                &metrics.text[tail_start..]
            );
        }
        if chat_req.logprobs && !emitter.write_failed {
            let lp_res = if let Some(ref lps) = tvq_stream_lps
                && !lps.is_empty()
            {
                Ok(super::serve_decisions_window::format_tvqpack_chat_logprobs_json(lps))
            } else {
                super::serve_decisions_http::compute_first_token_logprobs_json(
                    &snap.backend,
                    &prompt,
                    &parsed.content,
                    chat_req.top_logprobs,
                )
            };
            match lp_res {
                Ok(lp_json) => {
                    let mut lp_chunk = String::with_capacity(256);
                    lp_chunk.push_str("data: {\"id\":");
                    write_json_string(&mut lp_chunk, &completion_id);
                    lp_chunk.push_str(&format!(
                        ",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":"
                    ));
                    write_json_string(&mut lp_chunk, model_name);
                    lp_chunk.push_str(",\"choices\":[{\"index\":0,\"delta\":{},\"logprobs\":");
                    lp_chunk.push_str(&lp_json);
                    lp_chunk.push_str(",\"finish_reason\":null}]}\n\n");
                    let _ = emitter.stream.write_all(lp_chunk.as_bytes());
                    let _ = emitter.stream.flush();
                }
                Err(e) => {
                    let mut err_chunk = String::with_capacity(192);
                    err_chunk.push_str("data: {\"error\":{\"message\":");
                    write_json_string(&mut err_chunk, &e.to_string());
                    err_chunk.push_str(",\"type\":\"unsupported_error\"}}\n\n");
                    let _ = emitter.stream.write_all(err_chunk.as_bytes());
                    let _ = emitter.stream.flush();
                }
            }
        }
        emitter.finish(&parsed, &metrics);
        let write_failed = emitter.write_failed;
        drop(emitter);
        drop(disconnect_watcher);
        if !write_failed {
            admission.settle_once(
                metrics.prompt_tokens,
                metrics.completion_tokens,
                metrics.restored_prefix,
            );
        }
        drop(quant_lease);
    } else {
        if (chat_req.disable_writeback || chat_req.writeback_alpha_override.is_some())
            && !matches!(*snap.backend, ServeBackend::TvqPack(_))
        {
            write_json_error(
                &mut stream,
                501,
                "Not Implemented",
                "online writeback ablation is only supported on fused Inkling-2 TVQPACK",
                "unsupported_error",
            );
            return;
        }
        let mut tvq_nonstream_lps: Option<Vec<tensvode_engine_sdk::TvqPackTokenLogprob>> = None;
        let mut tvq_wb_info: Option<(bool, f32)> = None;
        let gen_res = if chat_req.image_urls.is_empty()
            && let Some(tvq_res) = snap.backend.generate_tvqpack_with_details(
                &prompt,
                &gen_opts,
                compose_prov.isolation_domain_id,
                &exec_hints,
                None,
            ) {
            tvq_res.map(|(out, lps, wb_app, wb_alpha)| {
                tvq_nonstream_lps = Some(lps);
                tvq_wb_info = Some((wb_app, wb_alpha));
                out
            })
        } else {
            state.generate_batched_or_single_on_snap(
                &snap,
                &prompt,
                &chat_req.image_urls,
                &gen_opts,
                req_seq,
                compose_prov.isolation_domain_id,
            )
        };
        let metrics = match gen_res {
            Ok(out) => {
                admission.settle_once(
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.restored_prefix,
                );
                out
            }
            Err(e @ CoreError::Config(_)) => {
                write_json_error(
                    &mut stream,
                    400,
                    "Bad Request",
                    &e.to_string(),
                    "invalid_request_error",
                );
                return;
            }
            Err(e @ CoreError::Unsupported(_)) => {
                write_json_error(
                    &mut stream,
                    501,
                    "Not Implemented",
                    &e.to_string(),
                    "unsupported_error",
                );
                return;
            }
            Err(e) => {
                write_json_error(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &e.to_string(),
                    "server_error",
                );
                return;
            }
        };
        let mut parsed = parse_assistant_output(
            &metrics.text,
            &gen_opts.stop_sequences,
            has_tools,
            metrics.finish_reason,
        );
        for (idx, tc) in parsed.tool_calls.iter_mut().enumerate() {
            tc.id = format!("call_tv_{created}_{req_seq}_{idx}");
        }
        eprintln!(
            "[tv-serve] req={req_seq} done stream=false prompt={} cached={} gen={} ttft_ms={:.1} tok_s={:.2} tool_calls={} finish={}",
            metrics.prompt_tokens,
            metrics.restored_prefix,
            metrics.completion_tokens,
            metrics.ttft_ms,
            metrics.decode_tok_s,
            parsed.tool_calls.len(),
            parsed.finish_reason,
        );
        let logprobs_json = if chat_req.logprobs {
            if let Some(ref lps) = tvq_nonstream_lps
                && !lps.is_empty()
            {
                Some(super::serve_decisions_window::format_tvqpack_chat_logprobs_json(lps))
            } else {
                match super::serve_decisions_http::compute_first_token_logprobs_json(
                    &snap.backend,
                    &prompt,
                    &parsed.content,
                    chat_req.top_logprobs,
                ) {
                    Ok(lp) => Some(lp),
                    Err(e) => {
                        write_json_error(
                            &mut stream,
                            501,
                            "Not Implemented",
                            &e.to_string(),
                            "unsupported_error",
                        );
                        return;
                    }
                }
            }
        } else {
            None
        };
        let mut json = format_chat_completion_json_with_logprobs(
            &completion_id,
            created,
            model_name,
            &parsed,
            &metrics,
            logprobs_json.as_deref(),
        );
        if json.ends_with('}') {
            json.pop();
            if let Some((wb_app, wb_alpha)) = tvq_wb_info {
                json.push_str(&format!(
                    ",\"tensvode_writeback\":{{\"applied\":{},\"gate_alpha\":{:.6}}}",
                    wb_app, wb_alpha
                ));
            }
            compose_prov.append_json_field(&mut json);
            if let Some(ref ql) = quant_lease {
                crate::quant_control_http::append_quant_provenance_json(&mut json, ql);
            }
            json.push('}');
        }
        drop(quant_lease);
        write_http_response(&mut stream, 200, "OK", "application/json", json.as_bytes());
    }
}

fn handle_native_chat_completions_on_shared_trunk(
    mut stream: TcpStream,
    native_rt: &crate::serve_native_http::NativeBundleRuntime,
    chat_req: &ChatCompletionRequest,
) {
    let Ok(lease) = native_rt.acquire_lease() else {
        return write_json_error(
            &mut stream,
            503,
            "Service Unavailable",
            "draining",
            "draining",
        );
    };
    let _ = lease.bundle.record_surface_access("http.chat_completions");
    let parts: Vec<String> = chat_req
        .messages
        .iter()
        .map(|m| format!("{}: {}", m.role, m.content))
        .collect();
    let req_id = format!(
        "chatcmpl-native-{}",
        lease.bundle.generation.activation_epoch
    );
    let t0 = Instant::now();
    let max_t = chat_req.max_tokens.clamp(1, 64);
    let Ok((text, rcpt)) =
        lease
            .bundle
            .generate_text_on_single_trunk(&req_id, &parts.join("\n"), max_t, None, None)
    else {
        return write_json_error(
            &mut stream,
            500,
            "Internal Server Error",
            "gen error",
            "error",
        );
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let metrics = BackendGenerateOutput {
        text: text.clone(),
        prompt_tokens: rcpt.prefill_tokens.max(1),
        completion_tokens: rcpt.decode_tokens.max(1),
        restored_prefix: 0,
        finish_reason: "stop",
        ttft_ms: ms,
        itl_ms: 0.0,
        decode_tok_s: (rcpt.decode_tokens.max(1) as f64) / (ms / 1000.0).max(1e-6),
    };
    let parsed = parse_assistant_output(&text, &chat_req.stop, !chat_req.tools.is_empty(), "stop");
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let model = chat_req
        .model
        .as_deref()
        .unwrap_or(&lease.bundle.manifest.release_id);
    let (ct, body) = if chat_req.stream {
        (
            "text/event-stream",
            super::format_chat_completion_sse(&req_id, created, model, &parsed, &metrics),
        )
    } else {
        (
            "application/json",
            super::format_chat_completion_json(&req_id, created, model, &parsed, &metrics),
        )
    };
    write_http_response(&mut stream, 200, "OK", ct, body.as_bytes());
}

impl crate::serve_native_http::NativeBundleRuntime {
    pub(crate) fn evaluate_forecasts_compat(
        &self,
        goal: &str,
        texts: &[String],
    ) -> CoreResult<serde_json::Value> {
        use serde_json::json;
        use tensvode_engine_builder::native_model::NativeModel;
        use tensvode_model_ir::{ActionCandidateV1, NativeRequestMode, sha256_hex};
        let lease = self.acquire_lease()?;
        let b = &lease.bundle;
        let _ = b.record_surface_access("http.forecasts");
        if texts.is_empty() {
            return Ok(
                json!({"schema": "tv-jev-forecast/v3", "needs_candidates": true, "candidates": []}),
            );
        }
        let mut cands: Vec<ActionCandidateV1> = Vec::with_capacity(texts.len());
        for (i, s) in texts.iter().enumerate() {
            let cv = json!({"action_id": format!("cand_{i}"), "operation": "forecast.candidate", "description": s, "object_ref": format!("obj_{i}"), "args_digest": sha256_hex(s.as_bytes()), "kind": "bound", "cost_estimate_ms": 25});
            cands.push(serde_json::from_value(cv).map_err(|_| CoreError::Config("cand"))?);
        }
        let mut act =
            crate::serve_native_http::build_probe_action_req(b, "fc-compat-1", 900, cands)?;
        (act.goal, act.observation) = (goal.into(), goal.into());
        act.request_digest = act.compute_digest()?;
        let nreq = crate::serve_native_http::mk_native_action_req(
            &b.manifest.release_id,
            "fc-compat-1",
            NativeRequestMode::Forecast,
            act,
        );
        let r = NativeModel::new(Arc::clone(&b.generation))
            .forward(&nreq, &b.default_route_caps(900, false))?;
        Ok(
            json!({"schema": "tv-jev-forecast/v3", "needs_candidates": false, "release_id": r.executed_release, "generation_id": r.generation_id, "activation_epoch": r.activation_epoch, "scores": r.payload.get("scores"), "route_receipt": r.route_receipt}),
        )
    }
}
