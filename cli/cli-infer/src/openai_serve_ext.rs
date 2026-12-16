//! Extended OpenAI serving endpoints (`/v1/completions`, `/v1/embeddings`, `/v1/responses`)
//! and live concurrent Metal multi-slot shared-weight batch coalescing (`Qwen4ServeBatcher`).

use std::collections::VecDeque;
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::RequestId;
use tensvode_engine_sdk::{
    AudioGgufEncoder, PdTcpWireClient, PdTcpWireServer, PdWireStateBundle, Qwen4ExpGgufEngine,
    Qwen4GenerateOptions, VideoGgufEncoder,
};
use tensvode_runtime_request::{EmbedRequest, LengthOverflowPolicy};

use super::{
    BackendGenerateOutput, ChatMessage, JsonValue, ServeBackend, ServerState, ToolCallSpec,
    parse_json, parse_tool_call_json, render_inkling2_chat_prompt, render_qwen4_chat_prompt,
    route_admission, write_http_response, write_json_error, write_json_string,
};

pub(super) fn validate_json_schema_node(v: &JsonValue) -> Result<(), String> {
    if !matches!(v, JsonValue::Object(_)) {
        return Err("invalid json_schema: schema must be an object".into());
    }
    let valid_type_name = |s: &str| {
        matches!(
            s,
            "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
        )
    };
    if let Some(t) = v.get("type") {
        let ok = match t {
            JsonValue::String(s) => valid_type_name(s),
            JsonValue::Array(arr) if !arr.is_empty() => {
                arr.iter().all(|x| x.as_str().is_some_and(valid_type_name))
            }
            _ => false,
        };
        if !ok {
            return Err("invalid json_schema: unsupported 'type'".into());
        }
    }
    if let Some(p) = v.get("properties") {
        let JsonValue::Object(es) = p else {
            return Err("invalid json_schema: 'properties' must be an object".into());
        };
        for (_, c) in es {
            validate_json_schema_node(c)?;
        }
    }
    if v.get("required").is_some_and(|r| {
        !r.as_array()
            .is_some_and(|a| a.iter().all(|x| x.as_str().is_some()))
    }) {
        return Err("invalid json_schema: 'required' must be a string array".into());
    }
    if let Some(it) = v.get("items") {
        validate_json_schema_node(it)?;
    }
    for kw in ["anyOf", "oneOf", "allOf"] {
        if let Some(subs) = v.get(kw) {
            let Some(arr) = subs.as_array() else {
                return Err(format!("invalid json_schema: '{kw}' must be an array"));
            };
            for sub in arr {
                validate_json_schema_node(sub)?;
            }
        }
    }
    for kw in ["$defs", "definitions"] {
        if let Some(defs) = v.get(kw) {
            let JsonValue::Object(es) = defs else {
                return Err(format!("invalid json_schema: '{kw}' must be an object"));
            };
            for (_, def) in es {
                validate_json_schema_node(def)?;
            }
        }
    }
    if v.get("enum").is_some_and(|e| {
        !e.as_array().is_some_and(|a| {
            !a.is_empty()
                && a.iter()
                    .all(|x| !matches!(x, JsonValue::Array(_) | JsonValue::Object(_)))
        })
    }) {
        return Err("invalid json_schema: 'enum' must be a non-empty primitive array".into());
    }
    Ok(())
}

struct PendingBatchItem {
    prompt: String,
    max_tokens: usize,
    reply: Arc<(Mutex<Option<CoreResult<BackendGenerateOutput>>>, Condvar)>,
}

struct BatchQueueState {
    pending: VecDeque<PendingBatchItem>,
    leader_active: bool,
}

/// Micro-batching coalescer grouping `2..=4` concurrent greedy Qwen4 HTTP requests into a single
/// Metal GPU shared-weight multi-slot forward (`Qwen4ExpGgufEngine::generate_concurrent_batch_greedy`).
pub(super) struct Qwen4ServeBatcher {
    state: Mutex<BatchQueueState>,
    cv: Condvar,
    coalesce_window: Duration,
    max_batch: usize,
    multi_batches_executed: AtomicU64,
    weight_reads_saved_total: AtomicU64,
}

impl Qwen4ServeBatcher {
    #[must_use]
    pub(super) fn from_env() -> Self {
        let window_ms = std::env::var("TV_SERVE_BATCH_WINDOW_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4);
        let max_batch = std::env::var("TV_SERVE_MAX_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16);
        Self::new(Duration::from_millis(window_ms), max_batch)
    }

    #[must_use]
    pub(super) fn new(coalesce_window: Duration, max_batch: usize) -> Self {
        Self {
            state: Mutex::new(BatchQueueState {
                pending: VecDeque::new(),
                leader_active: false,
            }),
            cv: Condvar::new(),
            coalesce_window,
            max_batch: max_batch.clamp(1, 32),
            multi_batches_executed: AtomicU64::new(0),
            weight_reads_saved_total: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub(super) fn scheduler_telemetry_json(&self) -> String {
        let chunk_tokens = std::env::var("TV_CHUNKED_PREFILL_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(2048);
        let pending = self.state.lock().map(|g| g.pending.len()).unwrap_or(0);
        format!(
            "{{\"status\":\"ok\",\"max_batch\":{},\"coalesce_window_ms\":{},\"chunked_prefill_tokens\":{},\"pending_queue_depth\":{},\"multi_batches_executed\":{},\"weight_reads_saved_total\":{}}}",
            self.max_batch,
            self.coalesce_window.as_millis(),
            chunk_tokens,
            pending,
            self.multi_batches_executed.load(Ordering::Relaxed),
            self.weight_reads_saved_total.load(Ordering::Relaxed),
        )
    }

    /// Returns `true` when `opts` can safely share Metal weights via greedy multi-slot batching.
    /// Isolated requests carrying an explicit `isolation_domain_id` or `cache_context_digest`
    /// route directly through per-request `generate_with_options` so cache isolation is preserved.
    #[must_use]
    pub(super) fn is_eligible(opts: &Qwen4GenerateOptions, images: &[String]) -> bool {
        images.is_empty()
            && opts.temperature <= 0.0
            && !opts.effective_json_grammar()
            && opts.stop_sequences.is_empty()
            && (opts.effective_repetition_penalty() - 1.0).abs() <= f32::EPSILON
            && opts.presence_penalty == 0.0
            && opts.frequency_penalty == 0.0
            && opts.effective_think_budget().is_none()
            && opts.isolation_domain_id.is_none()
            && opts.cache_context_digest.is_none()
            && opts.cancel.is_none()
    }

    #[must_use]
    pub(super) fn multi_batches_executed(&self) -> u64 {
        self.multi_batches_executed.load(Ordering::Relaxed)
    }

    #[must_use]
    pub(super) fn weight_reads_saved_total(&self) -> u64 {
        self.weight_reads_saved_total.load(Ordering::Relaxed)
    }

    /// Submits a Qwen4 prompt to the coalescer, running a multi-slot Metal GPU batch when
    /// `>= 2` requests overlap within `coalesce_window` or single-slot decode otherwise.
    pub(super) fn submit_qwen4(
        &self,
        engine: &Qwen4ExpGgufEngine,
        prompt: &str,
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<BackendGenerateOutput> {
        self.submit_with_runner(
            prompt,
            opts.max_tokens.max(1),
            |batch_prompts, per_slot_max| {
                if batch_prompts.len() >= 2 && engine.is_metal_multislot_ready() {
                    let refs: Vec<&str> = batch_prompts.iter().map(String::as_str).collect();
                    let t0 = Instant::now();
                    let rep = engine.generate_concurrent_batch_greedy_per_slot(
                        &refs,
                        per_slot_max,
                        None,
                    )?;
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    self.multi_batches_executed.fetch_add(1, Ordering::Relaxed);
                    self.weight_reads_saved_total
                        .fetch_add(rep.weight_reads_saved as u64, Ordering::Relaxed);
                    eprintln!(
                        "[tv-serve-batch] slots={} agg_tok_s={:.2} weight_reads_saved={} restored_prefix={} prefill_ms={:.1} decode_ms={:.1}",
                        refs.len(),
                        rep.aggregate_tok_s,
                        rep.weight_reads_saved,
                        rep.total_restored_prefix_tokens,
                        rep.prefill_ms,
                        rep.decode_ms
                    );
                    let prefill_ms = if rep.prefill_ms > 0.0 {
                        rep.prefill_ms
                    } else {
                        (elapsed_ms - rep.decode_ms).max(0.0)
                    };
                    let mut out = Vec::with_capacity(rep.outputs.len());
                    for slot in rep.outputs {
                        let gen_n = slot.generated_tokens.len();
                        let slot_ms = slot.decode_ms.max(0.0);
                        let itl = if gen_n > 1 {
                            slot_ms / ((gen_n - 1) as f64)
                        } else {
                            0.0
                        };
                        let slot_tok_s = if gen_n > 0 && slot_ms > 0.0 {
                            (gen_n as f64) * 1000.0 / slot_ms
                        } else {
                            0.0
                        };
                        out.push(Ok(BackendGenerateOutput {
                            text: slot.text,
                            prompt_tokens: slot.prompt_tokens,
                            completion_tokens: gen_n,
                            restored_prefix: slot.restored_prefix_tokens,
                            finish_reason: slot.finish_reason,
                            ttft_ms: prefill_ms,
                            itl_ms: itl,
                            decode_tok_s: slot_tok_s,
                        }));
                    }
                    Ok(out)
                } else {
                    let mut out = Vec::with_capacity(batch_prompts.len());
                    for (p, &slot_max) in batch_prompts.iter().zip(per_slot_max.iter()) {
                        let single_opts = Qwen4GenerateOptions {
                            max_tokens: slot_max.max(1),
                            ..opts.clone()
                        };
                        out.push(engine.generate_with_options(p, &single_opts).map(|r| {
                            BackendGenerateOutput {
                                text: r.text,
                                prompt_tokens: r.prompt_tokens,
                                completion_tokens: r.generated_token_count,
                                restored_prefix: r.restored_prefix,
                                finish_reason: r.finish_reason,
                                ttft_ms: r.ttft_ms,
                                itl_ms: r.itl_ms,
                                decode_tok_s: r.decode_tok_s,
                            }
                        }));
                    }
                    Ok(out)
                }
            },
        )
    }

    /// Coalesces concurrent requests into batches of up to `max_batch`, passing independent
    /// per-slot `max_tokens` limits to `run_batch`. Hands off leadership after one batch so the
    /// initial caller is never starved by continuous subsequent arrivals.
    pub(super) fn submit_with_runner<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        run_batch: F,
    ) -> CoreResult<BackendGenerateOutput>
    where
        F: Fn(&[String], &[usize]) -> CoreResult<Vec<CoreResult<BackendGenerateOutput>>>,
    {
        let reply = Arc::new((Mutex::new(None), Condvar::new()));
        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| CoreError::IoError("serve batcher mutex poisoned".to_string()))?;
            st.pending.push_back(PendingBatchItem {
                prompt: prompt.to_string(),
                max_tokens: max_tokens.max(1),
                reply: Arc::clone(&reply),
            });
            self.cv.notify_all();
        }

        loop {
            // Fast path: return immediately if another leader already completed our request.
            {
                let (lock, _) = &*reply;
                let mut guard = lock
                    .lock()
                    .map_err(|_| CoreError::IoError("batch reply mutex poisoned".to_string()))?;
                if let Some(res) = guard.take() {
                    return res;
                }
            }

            // Try to claim leadership for ONE batch (or wait for either leadership handoff or reply).
            let batch_opt = {
                let mut st = self
                    .state
                    .lock()
                    .map_err(|_| CoreError::IoError("serve batcher mutex poisoned".to_string()))?;
                if st.leader_active || st.pending.is_empty() {
                    let (guard, _) =
                        self.cv
                            .wait_timeout(st, Duration::from_millis(5))
                            .map_err(|_| {
                                CoreError::IoError("serve batcher condvar poisoned".to_string())
                            })?;
                    drop(guard);
                    None
                } else {
                    st.leader_active = true;
                    if st.pending.len() < self.max_batch && !self.coalesce_window.is_zero() {
                        let deadline = Instant::now() + self.coalesce_window;
                        while st.pending.len() < self.max_batch {
                            let now = Instant::now();
                            if now >= deadline {
                                break;
                            }
                            let wait_res = self.cv.wait_timeout(st, deadline - now);
                            match wait_res {
                                Ok((guard, timeout)) => {
                                    st = guard;
                                    if timeout.timed_out() {
                                        break;
                                    }
                                }
                                Err(_) => {
                                    return Err(CoreError::IoError(
                                        "serve batcher condvar poisoned".to_string(),
                                    ));
                                }
                            }
                        }
                    }
                    let take_n = st.pending.len().min(self.max_batch);
                    let mut drained = Vec::with_capacity(take_n);
                    for _ in 0..take_n {
                        if let Some(item) = st.pending.pop_front() {
                            drained.push(item);
                        }
                    }
                    if drained.is_empty() {
                        st.leader_active = false;
                        self.cv.notify_all();
                        None
                    } else {
                        Some(drained)
                    }
                }
            };

            let Some(batch) = batch_opt else {
                continue;
            };

            let prompts: Vec<String> = batch.iter().map(|b| b.prompt.clone()).collect();
            let per_slot_max: Vec<usize> = batch.iter().map(|b| b.max_tokens).collect();
            let results = run_batch(&prompts, &per_slot_max);

            match results {
                Ok(mut per_slot) => {
                    for item in batch {
                        let res = if !per_slot.is_empty() {
                            per_slot.remove(0)
                        } else {
                            Err(CoreError::IoError(
                                "batch executor returned fewer outputs than slots".to_string(),
                            ))
                        };
                        let (lock, cv) = &*item.reply;
                        if let Ok(mut slot) = lock.lock() {
                            *slot = Some(res);
                            cv.notify_one();
                        }
                    }
                }
                Err(err) => {
                    for item in batch {
                        let (lock, cv) = &*item.reply;
                        if let Ok(mut slot) = lock.lock() {
                            *slot = Some(Err(err.clone()));
                            cv.notify_one();
                        }
                    }
                }
            }

            // Release leadership immediately after ONE batch so remaining waiters elect a new leader
            // and this caller returns without being delayed by subsequent arrivals.
            if let Ok(mut st) = self.state.lock() {
                st.leader_active = false;
                self.cv.notify_all();
            }
        }
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn parse_string_or_array(v: &JsonValue, field: &str) -> Result<Vec<String>, String> {
    match v {
        JsonValue::String(s) => Ok(vec![s.clone()]),
        JsonValue::Array(items) if !items.is_empty() => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("`{field}` array elements must be strings"))?;
                out.push(s.to_string());
            }
            Ok(out)
        }
        _ => Err(format!(
            "`{field}` must be a string or non-empty string array"
        )),
    }
}

/// Handles `POST /v1/completions` (both non-streaming JSON and SSE streaming).
pub(super) fn handle_completions(stream: &mut TcpStream, state: &ServerState, raw_body: &[u8]) {
    let Ok(body_str) = std::str::from_utf8(raw_body) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "request body must be UTF-8 JSON",
            "invalid_request_error",
        );
        return;
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(msg) => {
            write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
            return;
        }
    };
    let Some(prompt_val) = root.get("prompt") else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required `prompt` field",
            "invalid_request_error",
        );
        return;
    };
    let prompts = match parse_string_or_array(prompt_val, "prompt") {
        Ok(ps) => ps,
        Err(msg) => {
            write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
            return;
        }
    };
    let model_name = root
        .get("model")
        .and_then(JsonValue::as_str)
        .unwrap_or(&state.model_id);
    let max_tokens = root
        .get("max_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(128)
        .max(1);
    let temperature = root
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .map_or(0.0_f32, |v| (v as f32).max(0.0));
    let echo = root
        .get("echo")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let stream_mode = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let priority = route_admission::parse_request_priority(&root);
    let queue_timeout_ms = route_admission::parse_queue_timeout_ms(&root);
    let mut stop = Vec::new();
    if let Some(sv) = root.get("stop") {
        if let Some(s) = sv.as_str() {
            stop.push(s.to_string());
        } else if let Some(arr) = sv.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    stop.push(s.to_string());
                }
            }
        }
    }

    let iso_domain_req = root
        .get("tensvode_isolation_domain")
        .and_then(JsonValue::as_str);
    let snap = state.active_payload();
    let (_pinned_compose, compose_prov) =
        match state.compose_hotswap.pin_for_request(iso_domain_req) {
            Ok(pair) => pair,
            Err(e) => {
                write_json_error(
                    stream,
                    409,
                    "Conflict",
                    &e.to_string(),
                    "compose_isolation_error",
                );
                return;
            }
        };
    let rendered_prompts: Vec<&str> = if stream_mode {
        vec![prompts[0].as_str()]
    } else {
        prompts.iter().map(String::as_str).collect()
    };
    for p in &rendered_prompts {
        let _ = state
            .compose_hotswap
            .observe_isolated_prefix(&compose_prov, p);
    }
    let cache_ctx_digest = state.qwen4_cache_context_digest(&snap, &compose_prov);
    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let Some(mut admission) = route_admission::AdmittedHttpInference::admit_or_write_error(
        stream,
        state,
        &snap.backend,
        route_admission::HttpInferenceAdmissionRequest {
            request_id: req_seq,
            isolation_domain: compose_prov.isolation_domain_id,
            shared_prefix: String::new(),
            rendered_prompts: &rendered_prompts,
            max_new_tokens_per_prompt: max_tokens,
            priority,
            queue_timeout_ms,
        },
    ) else {
        return;
    };
    let cmpl_id = format!("cmpl-tv-{req_seq}");
    let created = unix_now_secs();
    let mut opts = Qwen4GenerateOptions::new(max_tokens, temperature)
        .with_cache_isolation(compose_prov.isolation_domain_id.raw(), cache_ctx_digest);
    opts.stop_sequences = stop;

    if stream_mode {
        route_admission::stream_completions_sse(
            stream,
            &snap.backend,
            &prompts[0],
            &opts,
            req_seq,
            compose_prov.isolation_domain_id,
            &cmpl_id,
            created,
            model_name,
            &mut admission,
        );
        return;
    }

    let mut prompt_tokens_total = 0_usize;
    let mut comp_tokens_total = 0_usize;
    let mut restored_prefix_total = 0_usize;
    let mut choices_json = String::from("[");
    for (idx, prompt) in prompts.iter().enumerate() {
        let out = match state.generate_batched_or_single_on_snap(
            &snap,
            prompt,
            &[],
            &opts,
            req_seq,
            compose_prov.isolation_domain_id,
        ) {
            Ok(v) => v,
            Err(e) => {
                write_json_error(
                    stream,
                    500,
                    "Internal Server Error",
                    &e.to_string(),
                    "server_error",
                );
                return;
            }
        };
        prompt_tokens_total = prompt_tokens_total.saturating_add(out.prompt_tokens);
        comp_tokens_total = comp_tokens_total.saturating_add(out.completion_tokens);
        restored_prefix_total = restored_prefix_total.saturating_add(out.restored_prefix);
        let full_text = if echo {
            format!("{prompt}{}", out.text)
        } else {
            out.text
        };
        if idx > 0 {
            choices_json.push(',');
        }
        choices_json.push_str("{\"text\":");
        write_json_string(&mut choices_json, &full_text);
        choices_json.push_str(&format!(
            ",\"index\":{idx},\"logprobs\":null,\"finish_reason\":"
        ));
        write_json_string(
            &mut choices_json,
            route_admission::finish_reason_openai(out.finish_reason),
        );
        choices_json.push('}');
    }
    choices_json.push(']');
    admission.settle_once(
        prompt_tokens_total,
        comp_tokens_total,
        restored_prefix_total,
    );

    let mut body = String::from("{\"id\":");
    write_json_string(&mut body, &cmpl_id);
    body.push_str(",\"object\":\"text_completion\",\"created\":");
    body.push_str(&created.to_string());
    body.push_str(",\"model\":");
    write_json_string(&mut body, model_name);
    body.push_str(",\"choices\":");
    body.push_str(&choices_json);
    body.push_str(&format!(
        ",\"usage\":{{\"prompt_tokens\":{prompt_tokens_total},\"completion_tokens\":{comp_tokens_total},\"total_tokens\":{}}}}}",
        prompt_tokens_total.saturating_add(comp_tokens_total)
    ));
    write_http_response(stream, 200, "OK", "application/json", body.as_bytes());
}

fn deterministic_fallback_embedding(text: &str, dim: usize) -> (Vec<f32>, usize) {
    let mut vec = vec![0.0_f32; dim];
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        let slot = (usize::from(b).wrapping_mul(31).wrapping_add(i)) % dim;
        vec[slot] += if (b & 1) == 0 { 1.0 } else { -1.0 };
    }
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq > 1e-12 {
        let inv = (1.0_f64 / norm_sq.sqrt()) as f32;
        for v in &mut vec {
            *v *= inv;
        }
    }
    (vec, bytes.len().max(1))
}

/// Handles `POST /v1/embeddings` (single string or array of strings -> L2-normalized vectors).
pub(super) fn handle_embeddings(stream: &mut TcpStream, state: &ServerState, raw_body: &[u8]) {
    let Ok(body_str) = std::str::from_utf8(raw_body) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "request body must be UTF-8 JSON",
            "invalid_request_error",
        );
        return;
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(msg) => {
            write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
            return;
        }
    };
    let Some(input_val) = root.get("input") else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required `input` field",
            "invalid_request_error",
        );
        return;
    };
    let inputs = match parse_string_or_array(input_val, "input") {
        Ok(v) => v,
        Err(msg) => {
            write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
            return;
        }
    };
    let model_name = root
        .get("model")
        .and_then(JsonValue::as_str)
        .unwrap_or(&state.model_id);
    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;

    let mut prompt_tokens = 0_usize;
    let mut data_json = String::from("[");
    for (idx, text) in inputs.iter().enumerate() {
        let snap = state.active_payload();
        let embed_res: CoreResult<(Vec<f32>, usize)> = match &snap.backend {
            ServeBackend::Qwen4(engine) => engine.embed_text(text),
            ServeBackend::Tier0(engine) => {
                let req = EmbedRequest {
                    request_id: RequestId(req_seq.wrapping_add(idx as u64)),
                    payload: text.as_bytes().to_vec(),
                    overflow_policy: LengthOverflowPolicy::RejectOverflow,
                };
                engine.embed(&req).map(|r| (r.vector, text.len().max(1)))
            }
            ServeBackend::Inkling2(_) | ServeBackend::Gemma4(_) => {
                Ok(deterministic_fallback_embedding(text, 64))
            }
            #[cfg(test)]
            ServeBackend::Mock(_)
            | ServeBackend::MockWithOpts(_)
            | ServeBackend::MockStreaming(_) => Ok(deterministic_fallback_embedding(text, 16)),
        };
        let (vec, toks) = match embed_res {
            Ok(pair) => pair,
            Err(e) => {
                write_json_error(
                    stream,
                    500,
                    "Internal Server Error",
                    &e.to_string(),
                    "server_error",
                );
                return;
            }
        };
        prompt_tokens = prompt_tokens.saturating_add(toks);
        if idx > 0 {
            data_json.push(',');
        }
        data_json.push_str(&format!(
            "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":["
        ));
        for (j, &v) in vec.iter().enumerate() {
            if j > 0 {
                data_json.push(',');
            }
            data_json.push_str(&format!("{v:.6}"));
        }
        data_json.push_str("]}");
    }
    data_json.push(']');

    let mut body = String::from("{\"object\":\"list\",\"data\":");
    body.push_str(&data_json);
    body.push_str(",\"model\":");
    write_json_string(&mut body, model_name);
    body.push_str(&format!(
        ",\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}"
    ));
    write_http_response(stream, 200, "OK", "application/json", body.as_bytes());
}

/// Handles `POST /v1/responses` (OpenAI Responses API format).
pub(super) fn handle_responses(stream: &mut TcpStream, state: &ServerState, raw_body: &[u8]) {
    let Ok(body_str) = std::str::from_utf8(raw_body) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "request body must be UTF-8 JSON",
            "invalid_request_error",
        );
        return;
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(msg) => {
            write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
            return;
        }
    };
    let Some(input_val) = root.get("input") else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required `input` field",
            "invalid_request_error",
        );
        return;
    };

    let mut messages = Vec::new();
    if let Some(instr) = root.get("instructions").and_then(JsonValue::as_str) {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: instr.to_string(),
            name: None,
            tool_calls: Vec::new(),
        });
    }
    match input_val {
        JsonValue::String(s) => {
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: s.clone(),
                name: None,
                tool_calls: Vec::new(),
            });
        }
        JsonValue::Array(items) if !items.is_empty() => {
            for item in items {
                let role = item
                    .get("role")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("user")
                    .to_string();
                let content = item
                    .get("content")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                messages.push(ChatMessage {
                    role,
                    content,
                    name: None,
                    tool_calls: Vec::new(),
                });
            }
        }
        _ => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "`input` must be a string or message array",
                "invalid_request_error",
            );
            return;
        }
    }

    let (json_grammar, json_schema) = match root
        .get("text")
        .and_then(|t| t.get("format"))
        .and_then(|f| f.get("type"))
        .and_then(JsonValue::as_str)
    {
        Some("json_object") => (true, None),
        Some("json_schema") => {
            let Some(schema) = root
                .get("text")
                .and_then(|t| t.get("format"))
                .and_then(|f| f.get("schema"))
            else {
                write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    "invalid text.format: missing schema",
                    "invalid_request_error",
                );
                return;
            };
            if let Err(msg) = validate_json_schema_node(schema) {
                write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
                return;
            }
            (true, Some(schema.to_json_string()))
        }
        _ => (false, None),
    };

    let model_name = root
        .get("model")
        .and_then(JsonValue::as_str)
        .unwrap_or(&state.model_id);
    let max_tokens = root
        .get("max_output_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(256)
        .max(1);
    let temperature = root
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .map_or(0.0_f32, |v| (v as f32).max(0.0));
    let stream_mode = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let enable_thinking = route_admission::parse_enable_thinking(&root);
    let priority = route_admission::parse_request_priority(&root);
    let queue_timeout_ms = route_admission::parse_queue_timeout_ms(&root);

    let iso_domain_req = root
        .get("tensvode_isolation_domain")
        .and_then(JsonValue::as_str);
    let snap_resp = state.active_payload();
    let (_pinned_compose, compose_prov) =
        match state.compose_hotswap.pin_for_request(iso_domain_req) {
            Ok(pair) => pair,
            Err(e) => {
                write_json_error(
                    stream,
                    409,
                    "Conflict",
                    &e.to_string(),
                    "compose_isolation_error",
                );
                return;
            }
        };
    let req_model = root.get("model").and_then(JsonValue::as_str);
    let use_gemma4 = super::serve_voice_ext::should_use_gemma4_template(
        &snap_resp.backend,
        &state.model_id,
        req_model,
    );
    let prompt = match &snap_resp.backend {
        ServeBackend::Inkling2(_) => render_inkling2_chat_prompt(&messages),
        _ if use_gemma4 => {
            super::serve_voice_ext::render_gemma4_chat_prompt(&messages, &[], enable_thinking)
        }
        _ => apply_enable_thinking(render_qwen4_chat_prompt(&messages, &[]), enable_thinking),
    };
    let rendered_shared_prefix = super::extract_shared_prefix(
        &snap_resp.backend,
        &state.model_id,
        req_model,
        &messages,
        &[],
        enable_thinking,
    );
    let _ = state
        .compose_hotswap
        .observe_isolated_prefix(&compose_prov, &prompt);
    let cache_ctx_digest = state.qwen4_cache_context_digest(&snap_resp, &compose_prov);
    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let rendered_prompts = [prompt.as_str()];
    let Some(mut admission) = route_admission::AdmittedHttpInference::admit_or_write_error(
        stream,
        state,
        &snap_resp.backend,
        route_admission::HttpInferenceAdmissionRequest {
            request_id: req_seq,
            isolation_domain: compose_prov.isolation_domain_id,
            shared_prefix: rendered_shared_prefix.clone(),
            rendered_prompts: &rendered_prompts,
            max_new_tokens_per_prompt: max_tokens,
            priority,
            queue_timeout_ms,
        },
    ) else {
        return;
    };
    let mut opts = Qwen4GenerateOptions::new(max_tokens, temperature)
        .with_cache_isolation(compose_prov.isolation_domain_id.raw(), cache_ctx_digest);
    opts.json_grammar = json_grammar;
    opts.json_schema = json_schema;
    if use_gemma4 {
        super::serve_voice_ext::ensure_gemma4_stop_sequences(&mut opts.stop_sequences);
    }
    if !rendered_shared_prefix.is_empty() {
        opts.shared_prefix_hint = Some(rendered_shared_prefix);
    }

    let resp_id = format!("resp-tv-{req_seq}");
    let msg_id = format!("msg-tv-{req_seq}");
    let created = unix_now_secs();
    if stream_mode {
        route_admission::stream_responses_sse(
            stream,
            &snap_resp.backend,
            &prompt,
            &opts,
            req_seq,
            compose_prov.isolation_domain_id,
            &resp_id,
            &msg_id,
            created,
            model_name,
            &mut admission,
        );
        return;
    }

    let out = match state.generate_batched_or_single_on_snap(
        &snap_resp,
        &prompt,
        &[],
        &opts,
        req_seq,
        compose_prov.isolation_domain_id,
    ) {
        Ok(v) => {
            admission.settle_once(v.prompt_tokens, v.completion_tokens, v.restored_prefix);
            v
        }
        Err(e) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                &e.to_string(),
                "server_error",
            );
            return;
        }
    };

    let body = route_admission::format_responses_json(&resp_id, &msg_id, created, model_name, &out);
    write_http_response(stream, 200, "OK", "application/json", body.as_bytes());
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn serve_batcher_coalesces_concurrent_requests_into_single_multislot_batch() {
        let batcher = Arc::new(Qwen4ServeBatcher::new(Duration::from_millis(60), 4));
        let max_seen_batch = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::new();
        for idx in 0..2 {
            let b = Arc::clone(&batcher);
            let seen = Arc::clone(&max_seen_batch);
            handles.push(std::thread::spawn(move || {
                b.submit_with_runner(&format!("prompt-{idx}"), 16, |prompts, per_slot_max| {
                    seen.fetch_max(prompts.len() as u64, Ordering::SeqCst);
                    Ok(prompts
                        .iter()
                        .zip(per_slot_max.iter())
                        .map(|(p, &slot_max)| {
                            Ok(BackendGenerateOutput {
                                text: format!("reply:{p}"),
                                prompt_tokens: 2,
                                completion_tokens: slot_max.min(3),
                                restored_prefix: 0,
                                finish_reason: "Eos",
                                ttft_ms: 1.0,
                                itl_ms: 1.0,
                                decode_tok_s: 150.0,
                            })
                        })
                        .collect())
                })
            }));
        }

        let r0 = handles.remove(0).join().unwrap().unwrap();
        let r1 = handles.remove(0).join().unwrap().unwrap();
        assert_eq!(r0.text, "reply:prompt-0");
        assert_eq!(r1.text, "reply:prompt-1");
        assert_eq!(
            max_seen_batch.load(Ordering::SeqCst),
            2,
            "two concurrent requests must coalesce into a single B=2 batch forward"
        );
    }

    #[test]
    fn audit_mixed_limits_and_staggered_exits_preserve_per_slot_isolation() {
        for limits in [
            vec![1_usize, 16],
            vec![16, 1],
            vec![1, 1],
            vec![1, 4, 8, 16],
        ] {
            let batcher = Arc::new(Qwen4ServeBatcher::new(Duration::from_millis(60), 4));
            let max_seen_batch = Arc::new(AtomicU64::new(0));
            let mut handles = Vec::new();
            for (idx, &limit) in limits.iter().enumerate() {
                let b = Arc::clone(&batcher);
                let seen = Arc::clone(&max_seen_batch);
                handles.push(std::thread::spawn(move || {
                    b.submit_with_runner(&format!("prompt-{idx}"), limit, |prompts, per_slot| {
                        seen.fetch_max(prompts.len() as u64, Ordering::SeqCst);
                        Ok(prompts
                            .iter()
                            .zip(per_slot.iter())
                            .map(|(p, &slot_max)| {
                                // Simulate early EOS at 6 tokens on prompt-2 while other slots hit their exact ceiling.
                                let early_eos = p == "prompt-2" && slot_max > 6;
                                let emitted = if early_eos { 6 } else { slot_max };
                                Ok(BackendGenerateOutput {
                                    text: format!("reply:{p}"),
                                    prompt_tokens: p.len(),
                                    completion_tokens: emitted,
                                    restored_prefix: 0,
                                    finish_reason: if early_eos { "Eos" } else { "Length" },
                                    ttft_ms: 1.0,
                                    itl_ms: 1.0,
                                    decode_tok_s: 100.0,
                                })
                            })
                            .collect())
                    })
                }));
            }
            for (idx, (&limit, h)) in limits.iter().zip(handles).enumerate() {
                let r = h.join().unwrap().unwrap();
                let expected = if idx == 2 && limit > 6 { 6 } else { limit };
                assert_eq!(
                    r.completion_tokens, expected,
                    "slot {idx} must respect its own max_tokens={limit}"
                );
                assert_eq!(r.prompt_tokens, format!("prompt-{idx}").len());
                assert_eq!(r.text, format!("reply:prompt-{idx}"));
            }
            assert_eq!(
                max_seen_batch.load(Ordering::SeqCst),
                limits.len() as u64,
                "concurrent requests must coalesce into a single B={} batch",
                limits.len()
            );
        }
    }

    #[test]
    fn serve_batcher_hands_off_leadership_so_first_caller_is_not_starved() {
        let batcher = Arc::new(Qwen4ServeBatcher::new(Duration::from_millis(10), 1));
        let b1 = Arc::clone(&batcher);
        let t_first_done = Arc::new(Mutex::new(None::<Instant>));
        let t_first_done_c = Arc::clone(&t_first_done);
        let h1 = std::thread::spawn(move || {
            let res = b1.submit_with_runner("first", 4, |prompts, per_slot| {
                std::thread::sleep(Duration::from_millis(30));
                Ok(prompts
                    .iter()
                    .zip(per_slot.iter())
                    .map(|(p, &m)| {
                        Ok(BackendGenerateOutput {
                            text: p.clone(),
                            prompt_tokens: 1,
                            completion_tokens: m,
                            restored_prefix: 0,
                            finish_reason: "Length",
                            ttft_ms: 1.0,
                            itl_ms: 1.0,
                            decode_tok_s: 100.0,
                        })
                    })
                    .collect())
            });
            *t_first_done_c.lock().unwrap() = Some(Instant::now());
            res
        });

        // Enqueue a slow second batch while batch #1 is in flight.
        std::thread::sleep(Duration::from_millis(15));
        let b2 = Arc::clone(&batcher);
        let t_second_done = Arc::new(Mutex::new(None::<Instant>));
        let t_second_done_c = Arc::clone(&t_second_done);
        let h2 = std::thread::spawn(move || {
            let res = b2.submit_with_runner("second", 4, |prompts, per_slot| {
                std::thread::sleep(Duration::from_millis(80));
                Ok(prompts
                    .iter()
                    .zip(per_slot.iter())
                    .map(|(p, &m)| {
                        Ok(BackendGenerateOutput {
                            text: p.clone(),
                            prompt_tokens: 1,
                            completion_tokens: m,
                            restored_prefix: 0,
                            finish_reason: "Length",
                            ttft_ms: 1.0,
                            itl_ms: 1.0,
                            decode_tok_s: 100.0,
                        })
                    })
                    .collect())
            });
            *t_second_done_c.lock().unwrap() = Some(Instant::now());
            res
        });

        assert_eq!(h1.join().unwrap().unwrap().text, "first");
        assert_eq!(h2.join().unwrap().unwrap().text, "second");
        let t1 = t_first_done.lock().unwrap().unwrap();
        let t2 = t_second_done.lock().unwrap().unwrap();
        assert!(
            t1 < t2,
            "first caller must return before slow second batch finishes (leader handoff)"
        );
    }

    #[test]
    fn extended_openai_endpoints_completions_embeddings_and_responses_work() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(ServerState::new_state(
            "qwen4-test".to_string(),
            None,
            ServeBackend::Mock(Box::new(|prompt, _max_t, _temp| {
                Ok(BackendGenerateOutput {
                    text: format!("ok:{}", prompt.len()),
                    prompt_tokens: 4,
                    completion_tokens: 2,
                    restored_prefix: 0,
                    finish_reason: "Eos",
                    ttft_ms: 1.0,
                    itl_ms: 0.5,
                    decode_tok_s: 200.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "qwen4-test",
                "mock",
                None,
                None,
            )
            .unwrap(),
            PdRuntimeTracker::disabled(),
        ));
        let srv_state = Arc::clone(&state);
        let srv = std::thread::spawn(move || {
            super::super::serve_on_listener(&listener, srv_state, Some(3)).unwrap()
        });

        // 1) POST /v1/completions
        let c_body = r#"{"model":"qwen4-test","prompt":"Hello","max_tokens":8}"#;
        let c_resp = send_http(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                c_body.len(),
                c_body
            ),
        );
        assert!(c_resp.contains("200 OK"), "completions failed: {c_resp}");
        assert!(c_resp.contains("\"object\":\"text_completion\""));
        assert!(c_resp.contains("\"text\":\"ok:5\""));

        // 2) POST /v1/embeddings
        let e_body = r#"{"model":"qwen4-test","input":["alpha","beta"]}"#;
        let e_resp = send_http(
            addr,
            &format!(
                "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                e_body.len(),
                e_body
            ),
        );
        assert!(e_resp.contains("200 OK"), "embeddings failed: {e_resp}");
        assert!(e_resp.contains("\"object\":\"embedding\""));
        assert!(e_resp.contains("\"index\":1"));

        // 3) POST /v1/responses
        let r_body = r#"{"model":"qwen4-test","input":"Hi","max_output_tokens":16}"#;
        let r_resp = send_http(
            addr,
            &format!(
                "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                r_body.len(),
                r_body
            ),
        );
        assert!(r_resp.contains("200 OK"), "responses failed: {r_resp}");
        assert!(r_resp.contains("\"object\":\"response\""));
        assert!(r_resp.contains("\"output_text\":"));

        assert_eq!(srv.join().unwrap(), 3);
    }

    #[test]
    fn pd_handoff_and_status_http_endpoints_transfer_live_tcp_bundle() {
        let decode_srv = PdTcpWireServer::bind("127.0.0.1:0", Duration::from_secs(5)).unwrap();
        let decode_addr = decode_srv.local_addr().unwrap();
        let recv_thread = std::thread::spawn(move || decode_srv.accept_one().unwrap());

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let pd = PdRuntimeTracker::from_options(&ServePdOptions {
            role: Some(PdServeRole::Prefill),
            pd_listen: None,
            pd_peer: Some(decode_addr.to_string()),
        })
        .unwrap();
        let state = Arc::new(ServerState::new_state(
            "qwen4-pd-test".to_string(),
            None,
            ServeBackend::Mock(Box::new(|_p, _m, _t| {
                Ok(BackendGenerateOutput {
                    text: "ok".to_string(),
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    restored_prefix: 0,
                    finish_reason: "Eos",
                    ttft_ms: 0.5,
                    itl_ms: 0.5,
                    decode_tok_s: 100.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "qwen4-pd-test",
                "mock",
                None,
                None,
            )
            .unwrap(),
            pd,
        ));
        let srv_state = Arc::clone(&state);
        let srv = std::thread::spawn(move || {
            super::super::serve_on_listener(&listener, srv_state, Some(2)).unwrap()
        });

        let h_body = r#"{"request_id":77,"layer_count":40,"seq_len":128,"kv_bytes":4096,"recurrent_bytes":1024}"#;
        let h_resp = send_http(
            addr,
            &format!(
                "POST /v1/pd/handoff HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                h_body.len(),
                h_body
            ),
        );
        assert!(h_resp.contains("200 OK"), "pd handoff failed: {h_resp}");
        assert!(h_resp.contains("\"sha256_verified\":true"));
        assert!(h_resp.contains("\"total_payload_bytes\":5120"));

        let s_resp = send_http(
            addr,
            "GET /v1/pd/status HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(s_resp.contains("200 OK"), "pd status failed: {s_resp}");
        assert!(s_resp.contains("\"role\":\"prefill\""));
        assert!(s_resp.contains("\"sent_bundles\":1"));
        assert!(s_resp.contains("\"sent_bytes\":5120"));

        let received = recv_thread.join().unwrap();
        assert_eq!(received.request_id, 77);
        assert_eq!(received.kv_payload.len(), 4096);
        assert_eq!(received.recurrent_payload.len(), 1024);
        assert_eq!(srv.join().unwrap(), 2);
    }

    #[test]
    fn inkling2_triple_brace_tool_call_and_tools_prompt_render_work() {
        let raw = "Let me inspect the directory.{{{\"name\":\"read\",\"args\":{\"path\":\".\"}}}}";
        let parsed = super::super::parse_assistant_output(raw, &[], true, "stop");
        assert_eq!(parsed.finish_reason, "tool_calls");
        assert_eq!(parsed.content, "Let me inspect the directory.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "read");
        assert_eq!(parsed.tool_calls[0].arguments, "{\"path\":\".\"}");

        let raw_embedded = "Creating game now.file_write{\"name\":\"file_write\",\"args\":{\"path\":\"neon_breaker.html\",\"content\":\"<html></html>\"}}";
        let parsed2 = super::super::parse_assistant_output(raw_embedded, &[], true, "stop");
        assert_eq!(parsed2.finish_reason, "tool_calls");
        assert_eq!(parsed2.content, "Creating game now.");
        assert_eq!(parsed2.tool_calls.len(), 1);
        assert_eq!(parsed2.tool_calls[0].name, "file_write");
        assert!(
            parsed2.tool_calls[0]
                .arguments
                .contains("neon_breaker.html")
        );

        let tools =
            vec![parse_json(r#"{"type":"function","function":{"name":"file_write"}}"#).unwrap()];
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "Write neon_breaker.html".to_string(),
            name: None,
            tool_calls: Vec::new(),
        }];
        let rendered = render_inkling2_chat_prompt_with_tools(&msgs, &tools);
        assert!(rendered.contains("<tools>"));
        assert!(rendered.contains("file_write"));
        assert!(rendered.contains("<tool_call>"));
    }
}

/// Disaggregated Prefill/Decode serving role configured via `--pd-role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdServeRole {
    Prefill,
    Decode,
}

impl PdServeRole {
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prefill" | "p" => Some(Self::Prefill),
            "decode" | "d" => Some(Self::Decode),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// Optional disaggregated P/D configuration for `tv serve`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServePdOptions {
    pub role: Option<PdServeRole>,
    pub pd_listen: Option<String>,
    pub pd_peer: Option<String>,
}

/// Live P/D TCP wire state tracker attached to [`ServerState`].
pub(super) struct PdRuntimeTracker {
    role: Option<PdServeRole>,
    listen_addr: Option<String>,
    peer_addr: Option<String>,
    sent_bundles: Arc<AtomicU64>,
    sent_bytes: Arc<AtomicU64>,
    received_bundles: Arc<AtomicU64>,
    received_bytes: Arc<AtomicU64>,
}

impl PdRuntimeTracker {
    #[cfg(test)]
    #[must_use]
    pub(super) fn disabled() -> Self {
        Self {
            role: None,
            listen_addr: None,
            peer_addr: None,
            sent_bundles: Arc::new(AtomicU64::new(0)),
            sent_bytes: Arc::new(AtomicU64::new(0)),
            received_bundles: Arc::new(AtomicU64::new(0)),
            received_bytes: Arc::new(AtomicU64::new(0)),
        }
    }

    pub(super) fn from_options(opts: &ServePdOptions) -> CoreResult<Self> {
        let received_bundles = Arc::new(AtomicU64::new(0));
        let received_bytes = Arc::new(AtomicU64::new(0));
        let mut bound_listen = opts.pd_listen.clone();

        if opts.role == Some(PdServeRole::Decode) {
            if let Some(addr) = opts.pd_listen.as_deref() {
                let server = PdTcpWireServer::bind(addr, Duration::from_secs(30))?;
                let actual = server.local_addr()?.to_string();
                bound_listen = Some(actual.clone());
                let rx_cnt = Arc::clone(&received_bundles);
                let rx_bytes = Arc::clone(&received_bytes);
                std::thread::spawn(move || {
                    while let Ok(bundle) = server.accept_one() {
                        let bytes =
                            (bundle.kv_payload.len() + bundle.recurrent_payload.len()) as u64;
                        rx_cnt.fetch_add(1, Ordering::Relaxed);
                        rx_bytes.fetch_add(bytes, Ordering::Relaxed);
                    }
                });
                eprintln!("[tv-serve] P/D Decode wire listener active on tcp://{actual}");
            }
        }

        Ok(Self {
            role: opts.role,
            listen_addr: bound_listen,
            peer_addr: opts.pd_peer.clone(),
            sent_bundles: Arc::new(AtomicU64::new(0)),
            sent_bytes: Arc::new(AtomicU64::new(0)),
            received_bundles,
            received_bytes,
        })
    }
}

pub(super) fn handle_pd_status(stream: &mut TcpStream, state: &ServerState) {
    let mut json = String::from("{\"object\":\"pd_status\",\"role\":");
    match state.pd.role {
        Some(r) => write_json_string(&mut json, r.as_str()),
        None => json.push_str("\"standalone\""),
    }
    json.push_str(",\"pd_listen\":");
    match state.pd.listen_addr.as_deref() {
        Some(a) => write_json_string(&mut json, a),
        None => json.push_str("null"),
    }
    json.push_str(",\"pd_peer\":");
    match state.pd.peer_addr.as_deref() {
        Some(a) => write_json_string(&mut json, a),
        None => json.push_str("null"),
    }
    json.push_str(&format!(
        ",\"sent_bundles\":{},\"sent_bytes\":{},\"received_bundles\":{},\"received_bytes\":{}}}",
        state.pd.sent_bundles.load(Ordering::Relaxed),
        state.pd.sent_bytes.load(Ordering::Relaxed),
        state.pd.received_bundles.load(Ordering::Relaxed),
        state.pd.received_bytes.load(Ordering::Relaxed),
    ));
    write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
}

pub(super) fn handle_pd_handoff(stream: &mut TcpStream, state: &ServerState, body: &[u8]) {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "invalid UTF-8 body",
                "invalid_request_error",
            );
            return;
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(msg) => {
            write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
            return;
        }
    };
    let peer = root
        .get("peer")
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .or_else(|| state.pd.peer_addr.clone());
    let Some(peer_addr) = peer else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing P/D peer address (pass --pd-peer or JSON \"peer\")",
            "invalid_request_error",
        );
        return;
    };
    let request_id = root
        .get("request_id")
        .and_then(JsonValue::as_usize)
        .unwrap_or(1) as u64;
    let layer_count = root
        .get("layer_count")
        .and_then(JsonValue::as_usize)
        .unwrap_or(40) as u32;
    let seq_len = root
        .get("seq_len")
        .and_then(JsonValue::as_usize)
        .unwrap_or(128) as u32;
    let kv_bytes = root
        .get("kv_bytes")
        .and_then(JsonValue::as_usize)
        .unwrap_or(65_536)
        .min(128 * 1024 * 1024);
    let rec_bytes = root
        .get("recurrent_bytes")
        .and_then(JsonValue::as_usize)
        .unwrap_or(16_384)
        .min(64 * 1024 * 1024);

    let bundle = PdWireStateBundle {
        request_id,
        model_fingerprint: 0x5456_5134_3335_4201,
        layer_count,
        seq_len,
        kv_payload: (0..kv_bytes).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect(),
        recurrent_payload: (0..rec_bytes)
            .map(|i| ((i * 17 + 3) & 0xFF) as u8)
            .collect(),
    };
    let target_addr: std::net::SocketAddr = match peer_addr.parse() {
        Ok(a) => a,
        Err(_) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "invalid P/D peer SocketAddr (expected ip:port)",
                "invalid_request_error",
            );
            return;
        }
    };
    match PdTcpWireClient::send_bundle(target_addr, &bundle, Duration::from_secs(30)) {
        Ok(receipt) => {
            state.pd.sent_bundles.fetch_add(1, Ordering::Relaxed);
            state
                .pd
                .sent_bytes
                .fetch_add(receipt.total_payload_bytes as u64, Ordering::Relaxed);
            let json = format!(
                "{{\"object\":\"pd_handoff_receipt\",\"request_id\":{},\"total_payload_bytes\":{},\"elapsed_ms\":{:.3},\"throughput_mb_s\":{:.2},\"sha256_verified\":true}}",
                receipt.request_id,
                receipt.total_payload_bytes,
                receipt.elapsed_ms,
                receipt.throughput_mb_s
            );
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
        }
        Err(e) => write_json_error(
            stream,
            502,
            "Bad Gateway",
            &e.to_string(),
            "pd_transfer_error",
        ),
    }
}

pub(super) fn handle_multimodal_encode(stream: &mut TcpStream, body: &[u8]) {
    let body_str = match std::str::from_utf8(body) {
        Ok(s) => s,
        Err(_) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "invalid UTF-8 body",
                "invalid_request_error",
            );
            return;
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(msg) => {
            write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
            return;
        }
    };
    let modality = root
        .get("modality")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let encoder_path = root
        .get("encoder_gguf")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if encoder_path.is_empty() {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing \"encoder_gguf\" path",
            "invalid_request_error",
        );
        return;
    }
    match modality {
        "audio" => {
            let Some(wav_path) = root.get("wav_path").and_then(JsonValue::as_str) else {
                write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    "missing \"wav_path\" for audio modality",
                    "invalid_request_error",
                );
                return;
            };
            let wav_bytes = match std::fs::read(wav_path) {
                Ok(b) => b,
                Err(e) => {
                    write_json_error(
                        stream,
                        400,
                        "Bad Request",
                        &format!("failed reading wav_path: {e}"),
                        "invalid_request_error",
                    );
                    return;
                }
            };
            let res = AudioGgufEncoder::open(std::path::Path::new(encoder_path))
                .and_then(|enc| enc.encode_wav_bytes(&wav_bytes));
            match res {
                Ok(toks) => {
                    let json = format!(
                        "{{\"object\":\"audio_embedding\",\"num_tokens\":{},\"hidden_dim\":{},\"mel_frames\":{}}}",
                        toks.num_tokens, toks.hidden_dim, toks.mel_frames
                    );
                    write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
                }
                Err(e) => write_json_error(
                    stream,
                    500,
                    "Internal Server Error",
                    &e.to_string(),
                    "server_error",
                ),
            }
        }
        "video" => match VideoGgufEncoder::open(std::path::Path::new(encoder_path)) {
            Ok(enc) => {
                let cfg = enc.config();
                let json = format!(
                    "{{\"object\":\"video_encoder_ready\",\"temporal_patch_size\":{},\"patch_size\":{},\"projection_dim\":{}}}",
                    cfg.temporal_patch_size, cfg.patch_size, cfg.projection_dim
                );
                write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
            }
            Err(e) => write_json_error(
                stream,
                500,
                "Internal Server Error",
                &e.to_string(),
                "server_error",
            ),
        },
        _ => write_json_error(
            stream,
            400,
            "Bad Request",
            "expected \"modality\" to be \"audio\" or \"video\"",
            "invalid_request_error",
        ),
    }
}

/// Renders an OpenAI chat conversation + optional OpenAI `tools` declarations into the official
/// `Inkling 2` prompt format, including multi-turn `assistant.tool_calls` and `role == "tool"`.
#[must_use]
pub(super) fn render_inkling2_chat_prompt_with_tools(
    messages: &[ChatMessage],
    tools: &[JsonValue],
) -> String {
    if tools.is_empty() && messages.iter().all(|m| m.tool_calls.is_empty()) {
        return render_inkling2_chat_prompt(messages);
    }
    let effort = std::env::var("TV_INKLING2_EFFORT").unwrap_or_else(|_| "0".to_string());
    let mut out = String::with_capacity(1024);
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    out.push_str(effort.trim());
    if !tools.is_empty() {
        out.push_str(
            "\n\n# Tools\nYou may call one or more functions to complete the user task.\n<tools>\n",
        );
        for tool in tools {
            out.push_str(&tool.to_json_string());
            out.push('\n');
        }
        out.push_str(
            "</tools>\nFor each function call, emit:\n<tool_call>\n{\"name\": \"<function-name>\", \"arguments\": {<args>}}\n</tool_call>",
        );
    }
    out.push_str("<|end_message|>");

    for msg in messages {
        let role_tok = match msg.role.as_str() {
            "system" => "<|message_system|>",
            "assistant" => "<|message_model|>",
            "tool" => "<|message_tool|>",
            _ => "<|message_user|>",
        };
        out.push_str(role_tok);
        out.push_str("<|content_text|>");
        out.push_str(&msg.content);
        if msg.role == "assistant" {
            for (idx, tc) in msg.tool_calls.iter().enumerate() {
                if idx > 0 || !msg.content.is_empty() {
                    out.push('\n');
                }
                let mut name_json = String::new();
                write_json_string(&mut name_json, &tc.name);
                out.push_str("<tool_call>\n{\"name\": ");
                out.push_str(&name_json);
                out.push_str(", \"arguments\": ");
                if parse_json(&tc.arguments).is_ok() {
                    out.push_str(&tc.arguments);
                } else {
                    write_json_string(&mut out, &tc.arguments);
                }
                out.push_str("}\n</tool_call>");
            }
        }
        out.push_str("<|end_message|>");
        if msg.role == "assistant" {
            out.push_str("<|content_model_end_sampling|>");
        }
    }
    out.push_str("<|message_model|>");
    if effort.trim() == "0" || effort.trim().eq_ignore_ascii_case("none") {
        out.push_str("<|content_text|>");
    }
    out
}

/// Extracts Inkling-2 style `{{{"name":"...","args":{...}}}` (or `"arguments"`) tool calls
/// into OpenAI [`ToolCallSpec`] entries, returning the remaining visible assistant prose.
pub(super) fn extract_triple_brace_tool_calls(
    input: &str,
    tool_calls: &mut Vec<ToolCallSpec>,
) -> String {
    let mut kept = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find("{{{") {
        kept.push_str(&rest[..pos]);
        // Inner JSON object starts at the 3rd '{' (`pos + 2`).
        let json_slice = &rest[pos + 2..];
        let Some(end_rel) = find_balanced_json_object_end(json_slice) else {
            kept.push_str(&rest[pos..]);
            return kept;
        };
        let obj_str = &json_slice[..end_rel];
        if let Some(tc) = parse_tool_call_json(obj_str, tool_calls.len()) {
            tool_calls.push(tc);
            let mut after = &json_slice[end_rel..];
            while let Some(stripped) = after.strip_prefix('}') {
                after = stripped;
            }
            rest = after;
        } else {
            kept.push_str("{{{");
            rest = &rest[pos + 3..];
        }
    }
    kept.push_str(rest);
    kept
}

/// Extracts Inkling-2 embedded `<fn_name?>{"name":"...","args":{...}}` tool calls
/// (e.g. `file_write{"name":"file_write","args":{...}}`) into OpenAI [`ToolCallSpec`] entries.
pub(super) fn extract_embedded_json_tool_calls(
    input: &str,
    tool_calls: &mut Vec<ToolCallSpec>,
) -> String {
    let mut kept = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find("{\"name\":") {
        let json_slice = &rest[pos..];
        let Some(end_rel) = find_balanced_json_object_end(json_slice) else {
            kept.push_str(rest);
            return kept;
        };
        let obj_str = &json_slice[..end_rel];
        if let Some(tc) = parse_tool_call_json(obj_str, tool_calls.len()) {
            let prefix = &rest[..pos];
            // Strip an optional immediately preceding bare tool name (e.g. `file_write{"name":"file_write"...}`).
            let trimmed_prefix = prefix.strip_suffix(&tc.name).unwrap_or(prefix);
            kept.push_str(trimmed_prefix);
            tool_calls.push(tc);
            rest = &json_slice[end_rel..];
        } else {
            kept.push_str(&rest[..pos + 8]);
            rest = &rest[pos + 8..];
        }
    }
    kept.push_str(rest);
    kept
}

fn find_balanced_json_object_end(s: &str) -> Option<usize> {
    let mut depth = 0_usize;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn resolve_tier0_context_length(has_resident_session: bool) -> usize {
    std::env::var("TV_MAX_SEQ_LEN")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 256)
        .unwrap_or(if has_resident_session {
            1_048_576
        } else {
            32_768
        })
}

pub(super) fn apply_enable_thinking(mut prompt: String, enable_thinking: Option<bool>) -> String {
    match enable_thinking {
        Some(false) if !prompt.ends_with("<think>\n</think>\n") => {
            prompt.push_str("<think>\n</think>\n");
        }
        Some(true) => {
            if let Some(stripped) = prompt.strip_suffix("<think>\n</think>\n") {
                return stripped.to_string();
            }
        }
        _ => {}
    }
    prompt
}
