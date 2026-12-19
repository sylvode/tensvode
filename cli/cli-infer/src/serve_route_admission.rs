//! Shared KV token-budget admission, streaming progress, cancel/disconnect refund,
//! and single-settlement helpers across `/v1/chat/completions`, `/v1/completions`,
//! and `/v1/responses` (`TV-25`).

use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_sdk::Qwen4GenerateOptions;

use super::{
    BackendGenerateOutput, JsonValue, ServeBackend, ServerState, continuous_batch, serve_voice_ext,
    write_json_error, write_json_string,
};

pub(super) fn parse_request_priority(root: &JsonValue) -> i32 {
    root.get("priority")
        .or_else(|| root.get("tensvode_priority"))
        .and_then(JsonValue::as_f64)
        .filter(|n| n.is_finite())
        .map_or(0, |n| n.clamp(-1000.0, 1000.0) as i32)
}

pub(super) fn parse_queue_timeout_ms(root: &JsonValue) -> Option<u64> {
    root.get("queue_timeout_ms")
        .or_else(|| root.get("tensvode_queue_timeout_ms"))
        .and_then(JsonValue::as_usize)
        .map(|v| v as u64)
}

pub(super) fn parse_enable_thinking(root: &JsonValue) -> Option<bool> {
    root.get("enable_thinking")
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
        })
        .and_then(JsonValue::as_bool)
}

pub(super) fn finish_reason_openai(reason: &str) -> &'static str {
    match reason {
        "Eos" | "Stop" | "StopSequence" => "stop",
        _ => "length",
    }
}

pub(super) struct HttpInferenceAdmissionRequest<'a> {
    pub(super) request_id: u64,
    pub(super) isolation_domain: IsolationDomainId,
    pub(super) shared_prefix: String,
    pub(super) rendered_prompts: &'a [&'a str],
    pub(super) max_new_tokens_per_prompt: usize,
    pub(super) max_tokens_explicit: bool,
    pub(super) priority: i32,
    pub(super) queue_timeout_ms: Option<u64>,
}

/// RAII admission wrapper shared by `/v1/chat/completions`, `/v1/completions`, and
/// `/v1/responses` (both streaming and non-streaming).
///
/// Counts tokens AFTER rendering the route's final prompt/template, reserves
/// `prompt_tokens + max_new_tokens` in `ContinuousBatchScheduler`, settles exact
/// backend token accounting ONCE on completion, and automatically refunds 100% of
/// reserved KV/slot capacity on drop (error, write failure, or client disconnect).
pub(super) struct AdmittedHttpInference {
    guard: continuous_batch::AdmittedSlotGuard,
    prompt_tokens: usize,
    prefill_recorded: bool,
}

impl AdmittedHttpInference {
    pub(super) fn admit_or_write_error(
        stream: &mut TcpStream,
        state: &ServerState,
        backend: &ServeBackend,
        req: HttpInferenceAdmissionRequest<'_>,
    ) -> Option<Self> {
        let ctx_limit = backend.context_length();
        let requested_max_new = req.max_new_tokens_per_prompt.max(1);
        let mut prompt_tokens = 0_usize;
        let mut effective_max_new_per_prompt = requested_max_new;
        for p in req.rendered_prompts {
            let p_toks = backend.count_prompt_tokens(p);
            let prompt_overflow = p_toks >= ctx_limit;
            let explicit_total_overflow =
                req.max_tokens_explicit && p_toks.saturating_add(requested_max_new) > ctx_limit;
            if prompt_overflow || explicit_total_overflow {
                write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        "prompt_tokens ({p_toks}) + max_tokens ({requested_max_new}) exceeds model context_length ({ctx_limit})"
                    ),
                    "context_length_exceeded",
                );
                return None;
            }
            if !req.max_tokens_explicit {
                effective_max_new_per_prompt =
                    effective_max_new_per_prompt.min(ctx_limit.saturating_sub(p_toks).max(1));
            }
            prompt_tokens = prompt_tokens.saturating_add(p_toks);
        }
        let prompt_count = req.rendered_prompts.len().max(1);
        let max_new_tokens = effective_max_new_per_prompt.saturating_mul(prompt_count);
        match state
            .batch_scheduler()
            .submit_request(continuous_batch::BatchRequestSpec {
                request_id: req.request_id,
                isolation_domain: req.isolation_domain,
                shared_prefix: req.shared_prefix,
                prompt_tokens,
                max_new_tokens,
                priority: req.priority,
                wait_timeout: req.queue_timeout_ms.map(Duration::from_millis),
            }) {
            Ok(guard) => Some(Self {
                guard,
                prompt_tokens,
                prefill_recorded: false,
            }),
            Err(err) => {
                let status = err.http_status();
                let reason = if status == 429 {
                    "Too Many Requests"
                } else {
                    "Internal Server Error"
                };
                write_json_error(stream, status, reason, &err.to_string(), err.error_code());
                None
            }
        }
    }

    pub(super) fn on_stream_delta(&mut self, delta: &str) {
        if !delta.is_empty() {
            if !self.prefill_recorded {
                self.guard.record_prefill_complete(self.prompt_tokens);
                self.prefill_recorded = true;
            }
            self.guard.record_decode_step(1);
        }
    }

    pub(super) fn settle_once(
        &mut self,
        actual_prompt_tokens: usize,
        actual_completion_tokens: usize,
        restored_prefix_tokens: usize,
    ) {
        self.guard.settle_completion(
            actual_prompt_tokens,
            actual_completion_tokens,
            restored_prefix_tokens,
        );
    }
}

pub(super) fn format_responses_json(
    resp_id: &str,
    msg_id: &str,
    created: u64,
    model_name: &str,
    out: &BackendGenerateOutput,
) -> String {
    let mut body = String::from("{\"id\":");
    write_json_string(&mut body, resp_id);
    body.push_str(",\"object\":\"response\",\"created_at\":");
    body.push_str(&created.to_string());
    body.push_str(",\"status\":\"completed\",\"model\":");
    write_json_string(&mut body, model_name);
    body.push_str(",\"output\":[{\"id\":");
    write_json_string(&mut body, msg_id);
    body.push_str(
        ",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":",
    );
    write_json_string(&mut body, &out.text);
    body.push_str(",\"annotations\":[]}]}],\"output_text\":");
    write_json_string(&mut body, &out.text);
    body.push_str(&format!(
        ",\"usage\":{{\"input_tokens\":{},\"output_tokens\":{},\"total_tokens\":{}}}}}",
        out.prompt_tokens,
        out.completion_tokens,
        out.prompt_tokens.saturating_add(out.completion_tokens)
    ));
    body
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stream_completions_sse(
    stream: &mut TcpStream,
    backend: &ServeBackend,
    prompt: &str,
    opts: &Qwen4GenerateOptions,
    req_seq: u64,
    domain: IsolationDomainId,
    cmpl_id: &str,
    created: u64,
    model_name: &str,
    admission: &mut AdmittedHttpInference,
) {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }
    let disconnect_watcher = serve_voice_ext::SseDisconnectWatcher::watch(stream);
    let cancel_flag = disconnect_watcher.cancel_flag();
    let hints = serve_voice_ext::ServeExecutionHints {
        shared_prefix_hint: opts.shared_prefix_hint.clone(),
        cancel: Some(Arc::clone(&cancel_flag)),
        cancel_token: Some(disconnect_watcher.cancel_token()),
    };
    let mut stream_opts = opts.clone();
    serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut stream_opts, &hints);
    let mut write_failed = false;
    let cb_cancel = Arc::clone(&cancel_flag);
    let mut on_delta = |delta: &str| -> CoreResult<()> {
        if cb_cancel.load(Ordering::Acquire) {
            write_failed = true;
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        if delta.is_empty() {
            return Ok(());
        }
        admission.on_stream_delta(delta);
        let mut chunk = String::from("data: {\"id\":");
        write_json_string(&mut chunk, cmpl_id);
        chunk.push_str(",\"object\":\"text_completion\",\"created\":");
        chunk.push_str(&created.to_string());
        chunk.push_str(",\"model\":");
        write_json_string(&mut chunk, model_name);
        chunk.push_str(",\"choices\":[{\"text\":");
        write_json_string(&mut chunk, delta);
        chunk.push_str(",\"index\":0,\"finish_reason\":null}]}\n\n");
        if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
            write_failed = true;
            disconnect_watcher.mark_disconnected();
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        Ok(())
    };
    match backend.generate_with_callback_and_hints(
        prompt,
        &[],
        &stream_opts,
        req_seq,
        domain,
        &hints,
        Some(&mut on_delta),
    ) {
        Ok(out) => {
            if cancel_flag.load(Ordering::Acquire) {
                write_failed = true;
            } else {
                let mut fin = String::from("data: {\"id\":");
                write_json_string(&mut fin, cmpl_id);
                fin.push_str(",\"object\":\"text_completion\",\"created\":");
                fin.push_str(&created.to_string());
                fin.push_str(",\"model\":");
                write_json_string(&mut fin, model_name);
                fin.push_str(",\"choices\":[{\"text\":\"\",\"index\":0,\"finish_reason\":");
                write_json_string(&mut fin, finish_reason_openai(out.finish_reason));
                fin.push_str(&format!(
                    "}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.prompt_tokens.saturating_add(out.completion_tokens)
                ));
                if stream.write_all(fin.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                    disconnect_watcher.mark_disconnected();
                }
            }
            if !write_failed {
                admission.settle_once(
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.restored_prefix,
                );
            }
        }
        Err(e) if !write_failed && !disconnect_watcher.is_disconnected() => {
            let mut err_sse = String::from("data: {\"error\":{\"message\":");
            write_json_string(&mut err_sse, &e.to_string());
            err_sse.push_str(",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n");
            let _ = stream.write_all(err_sse.as_bytes());
            let _ = stream.flush();
        }
        Err(_) => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stream_responses_sse(
    stream: &mut TcpStream,
    backend: &ServeBackend,
    prompt: &str,
    opts: &Qwen4GenerateOptions,
    req_seq: u64,
    domain: IsolationDomainId,
    resp_id: &str,
    msg_id: &str,
    created: u64,
    model_name: &str,
    admission: &mut AdmittedHttpInference,
) {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }
    let mut created_evt = String::from(
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":",
    );
    write_json_string(&mut created_evt, resp_id);
    created_evt.push_str(",\"object\":\"response\",\"created_at\":");
    created_evt.push_str(&created.to_string());
    created_evt.push_str(",\"status\":\"in_progress\",\"model\":");
    write_json_string(&mut created_evt, model_name);
    created_evt.push_str("}}\n\n");
    if stream.write_all(created_evt.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    let disconnect_watcher = serve_voice_ext::SseDisconnectWatcher::watch(stream);
    let cancel_flag = disconnect_watcher.cancel_flag();
    let hints = serve_voice_ext::ServeExecutionHints {
        shared_prefix_hint: opts.shared_prefix_hint.clone(),
        cancel: Some(Arc::clone(&cancel_flag)),
        cancel_token: Some(disconnect_watcher.cancel_token()),
    };
    let mut stream_opts = opts.clone();
    serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut stream_opts, &hints);
    let mut write_failed = false;
    let cb_cancel = Arc::clone(&cancel_flag);
    let mut on_delta = |delta: &str| -> CoreResult<()> {
        if cb_cancel.load(Ordering::Acquire) {
            write_failed = true;
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        if delta.is_empty() {
            return Ok(());
        }
        admission.on_stream_delta(delta);
        let mut evt = String::from(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"response_id\":",
        );
        write_json_string(&mut evt, resp_id);
        evt.push_str(",\"item_id\":");
        write_json_string(&mut evt, msg_id);
        evt.push_str(",\"output_index\":0,\"content_index\":0,\"delta\":");
        write_json_string(&mut evt, delta);
        evt.push_str("}\n\n");
        if stream.write_all(evt.as_bytes()).is_err() || stream.flush().is_err() {
            write_failed = true;
            disconnect_watcher.mark_disconnected();
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        Ok(())
    };

    match backend.generate_with_callback_and_hints(
        prompt,
        &[],
        &stream_opts,
        req_seq,
        domain,
        &hints,
        Some(&mut on_delta),
    ) {
        Ok(out) => {
            if cancel_flag.load(Ordering::Acquire) {
                write_failed = true;
            } else {
                let resp_json = format_responses_json(resp_id, msg_id, created, model_name, &out);
                let mut fin = String::from(
                    "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":",
                );
                fin.push_str(&resp_json);
                fin.push_str("}\n\ndata: [DONE]\n\n");
                if stream.write_all(fin.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                    disconnect_watcher.mark_disconnected();
                }
            }
            if !write_failed {
                admission.settle_once(
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.restored_prefix,
                );
            }
        }
        Err(e) if !write_failed && !disconnect_watcher.is_disconnected() => {
            let mut err_sse =
                String::from("event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":");
            write_json_string(&mut err_sse, &e.to_string());
            err_sse.push_str(",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n");
            let _ = stream.write_all(err_sse.as_bytes());
            let _ = stream.flush();
        }
        Err(_) => {}
    }
}
