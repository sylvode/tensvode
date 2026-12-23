//! Extended OpenAI HTTP endpoint handlers (`/v1/completions`, `/v1/embeddings`,
//! `/v1/responses`, `/v1/multimodal/encode`) extracted from `openai_serve_ext.rs`.

use std::net::TcpStream;
use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::RequestId;
use tensvode_engine_sdk::{AudioGgufEncoder, Qwen4GenerateOptions, VideoGgufEncoder};
use tensvode_runtime_request::{EmbedRequest, LengthOverflowPolicy};

use super::super::{
    ChatMessage, JsonValue, ServeBackend, ServerState, parse_json, route_admission,
    write_http_response, write_json_error, write_json_string,
};
use super::validate_json_schema_node;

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
pub(in super::super) fn handle_completions(
    stream: &mut TcpStream,
    state: &ServerState,
    raw_body: &[u8],
) {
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
    let max_tokens_opt = root.get("max_tokens").and_then(JsonValue::as_usize);
    let max_tokens_explicit = max_tokens_opt.is_some();
    let max_tokens = max_tokens_opt.unwrap_or(128).max(1);
    let temperature = root
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .map_or(0.0_f32, |v| (v as f32).max(0.0));
    let echo = root
        .get("echo")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let req_logprobs_k: Option<usize> = match root.get("logprobs") {
        Some(JsonValue::Number(n)) if *n > 0.0 => Some((*n as usize).clamp(1, 20)),
        Some(JsonValue::Bool(true)) => Some(5),
        _ => None,
    };
    let stream_mode = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let priority = route_admission::parse_request_priority(&root);
    let queue_timeout_ms = route_admission::parse_queue_timeout_ms(&root);
    let (disable_writeback, writeback_alpha_override) =
        match super::super::serve_decisions_window::parse_online_writeback_controls(&root) {
            Ok(pair) => pair,
            Err(msg) => {
                write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
                return;
            }
        };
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
            max_tokens_explicit,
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
    opts.logprobs = req_logprobs_k.is_some();
    opts.top_logprobs = req_logprobs_k.unwrap_or(0);
    opts.disable_writeback = disable_writeback;
    opts.writeback_alpha_override = writeback_alpha_override;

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
    let mut last_tvq_wb: Option<(bool, f32)> = None;
    let mut choices_json = String::from("[");
    for (idx, prompt) in prompts.iter().enumerate() {
        let exec_hints = super::super::serve_voice_ext::ServeExecutionHints::default();
        let (out, tvq_lp) = if let Some(tvq_res) = snap.backend.generate_tvqpack_with_details(
            prompt,
            &opts,
            compose_prov.isolation_domain_id,
            &exec_hints,
            None,
        ) {
            match tvq_res {
                Ok((m, lps, wb_app, wb_alpha)) => {
                    last_tvq_wb = Some((wb_app, wb_alpha));
                    (m, Some(lps))
                }
                Err(e @ CoreError::Config(_)) => {
                    write_json_error(
                        stream,
                        400,
                        "Bad Request",
                        &e.to_string(),
                        "invalid_request_error",
                    );
                    return;
                }
                Err(e @ CoreError::Unsupported(_)) => {
                    write_json_error(
                        stream,
                        501,
                        "Not Implemented",
                        &e.to_string(),
                        "unsupported_error",
                    );
                    return;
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
            }
        } else {
            match state.generate_batched_or_single_on_snap(
                &snap,
                prompt,
                &[],
                &opts,
                req_seq,
                compose_prov.isolation_domain_id,
            ) {
                Ok(v) => (v, None),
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
            }
        };
        prompt_tokens_total = prompt_tokens_total.saturating_add(out.prompt_tokens);
        comp_tokens_total = comp_tokens_total.saturating_add(out.completion_tokens);
        restored_prefix_total = restored_prefix_total.saturating_add(out.restored_prefix);
        let logprobs_json = match req_logprobs_k {
            Some(k) => {
                if let Some(ref lps) = tvq_lp
                    && !lps.is_empty()
                {
                    super::super::serve_decisions_window::format_tvqpack_completions_logprobs_json(
                        lps,
                    )
                } else {
                    match super::super::serve_decisions_http::compute_completions_first_token_logprobs_json(
                        &snap.backend,
                        prompt,
                        &out.text,
                        k,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            write_json_error(
                                stream,
                                501,
                                "Not Implemented",
                                &e.to_string(),
                                "unsupported_error",
                            );
                            return;
                        }
                    }
                }
            }
            None => "null".to_string(),
        };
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
            ",\"index\":{idx},\"logprobs\":{logprobs_json},\"finish_reason\":"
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
        ",\"usage\":{{\"prompt_tokens\":{prompt_tokens_total},\"completion_tokens\":{comp_tokens_total},\"total_tokens\":{}}}",
        prompt_tokens_total.saturating_add(comp_tokens_total)
    ));
    if let Some((wb_app, wb_alpha)) = last_tvq_wb {
        body.push_str(&format!(
            ",\"tensvode_writeback\":{{\"applied\":{wb_app},\"gate_alpha\":{wb_alpha:.6}}}"
        ));
    }
    body.push('}');
    write_http_response(stream, 200, "OK", "application/json", body.as_bytes());
}

#[cfg(test)]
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

/// Computes a real embedding vector for `backend`, failing closed with `CoreError::Unsupported`
/// on backends that do not wire a real embedding path (never silently returning synthetic vectors).
pub(in super::super) fn embed_text_for_backend(
    backend: &ServeBackend,
    text: &str,
    req_id: u64,
) -> CoreResult<(Vec<f32>, usize)> {
    match backend {
        ServeBackend::Qwen4(engine) => engine.embed_text(text),
        ServeBackend::Tier0(engine) => {
            let req = EmbedRequest {
                request_id: RequestId(req_id),
                payload: text.as_bytes().to_vec(),
                overflow_policy: LengthOverflowPolicy::RejectOverflow,
            };
            engine.embed(&req).map(|r| (r.vector, text.len().max(1)))
        }
        ServeBackend::Inkling2(_)
        | ServeBackend::Gemma4(_)
        | ServeBackend::Ds41(_)
        | ServeBackend::TvqPack(_) => Err(CoreError::Unsupported(
            "POST /v1/embeddings is unsupported for this model backend (no real embedding pooling path wired; refusing synthetic fallback)",
        )),
        #[cfg(test)]
        ServeBackend::Mock(_) | ServeBackend::MockWithOpts(_) | ServeBackend::MockStreaming(_) => {
            Ok(deterministic_fallback_embedding(text, 16))
        }
    }
}

/// Handles `POST /v1/embeddings` (single string or array of strings -> L2-normalized vectors).
pub(in super::super) fn handle_embeddings(
    stream: &mut TcpStream,
    state: &ServerState,
    raw_body: &[u8],
) {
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
        let embed_res = embed_text_for_backend(
            snap.backend.as_ref(),
            text,
            req_seq.wrapping_add(idx as u64),
        );
        let (vec, toks) = match embed_res {
            Ok(pair) => pair,
            Err(CoreError::Unsupported(msg)) => {
                write_json_error(stream, 501, "Not Implemented", msg, "unsupported_operation");
                return;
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
pub(in super::super) fn handle_responses(
    stream: &mut TcpStream,
    state: &ServerState,
    raw_body: &[u8],
) {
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
    let max_tokens_opt = root
        .get("max_output_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(JsonValue::as_usize);
    let max_tokens_explicit = max_tokens_opt.is_some();
    let max_tokens = max_tokens_opt.unwrap_or(256).max(1);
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
    let (disable_writeback, writeback_alpha_override) =
        match super::super::serve_decisions_window::parse_online_writeback_controls(&root) {
            Ok(pair) => pair,
            Err(msg) => {
                write_json_error(stream, 400, "Bad Request", &msg, "invalid_request_error");
                return;
            }
        };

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
    let prompt = super::super::serve_voice_ext::render_chat_prompt_for_backend(
        &snap_resp.backend,
        &state.model_id,
        req_model,
        &messages,
        &[],
        enable_thinking,
    );
    let rendered_shared_prefix = super::super::extract_shared_prefix(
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
            max_tokens_explicit,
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
    opts.disable_writeback = disable_writeback;
    opts.writeback_alpha_override = writeback_alpha_override;
    super::super::serve_voice_ext::ensure_backend_stop_sequences(
        &snap_resp.backend,
        &state.model_id,
        req_model,
        &mut opts.stop_sequences,
    );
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

pub(in super::super) fn handle_multimodal_encode(stream: &mut TcpStream, body: &[u8]) {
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
