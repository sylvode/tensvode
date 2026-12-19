//! Anthropic Messages API compatibility for `tv serve`:
//! - `POST /v1/messages` (streaming SSE `message_start` / `content_block_start` /
//!   `content_block_delta` / `content_block_stop` / `message_delta` / `message_stop`
//!   and non-streaming JSON).
//! - `POST /v1/messages/count_tokens` returning `{"input_tokens": N}`.
//!
//! Reuses `AdmittedHttpInference` (KV budget 429, 1M context baseline, single settlement),
//! `SseDisconnectWatcher` (<50ms client-disconnect cancel and slot release), and dual-prefix
//! `shared_prefix_hint` L1 cache pinning.

use std::fmt::Write as _;
use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::Qwen4GenerateOptions;

use super::{
    BackendGenerateOutput, ChatMessage, JsonValue, ParsedAssistantOutput, ServeBackend,
    ServerState, ToolCallSpec, extract_shared_prefix, parse_assistant_output, parse_json,
    route_admission, serve_security, serve_voice_ext, write_http_response, write_json_string,
};

const BUILTIN_STOP_MARKERS: [&str; 7] = [
    "<|im_end|>",
    "<|endoftext|>",
    "<turn|>",
    "<end_of_turn>",
    "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>",
    "<\u{FF5C}hy_end\u{2581}of\u{2581}sentence\u{FF5C}>",
    "<\u{FF5C}hy_EOT\u{FF5C}>",
];
const THINK_OPEN_TAGS: [&str; 3] = ["<think>", "<|channel>thought\n", "<|channel>thought"];
const THINK_CLOSE_TAGS: [&str; 2] = ["</think>", "<channel|>"];

/// Parsed Anthropic `/v1/messages` (or `/v1/messages/count_tokens`) request.
#[derive(Clone, Debug)]
pub(super) struct AnthropicMessagesRequest {
    pub(super) model: Option<String>,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) image_urls: Vec<String>,
    pub(super) tools: Vec<JsonValue>,
    pub(super) max_tokens: usize,
    pub(super) temperature: f32,
    pub(super) top_p: f32,
    pub(super) stop_sequences: Vec<String>,
    pub(super) stream: bool,
    pub(super) enable_thinking: Option<bool>,
    pub(super) think_budget_tokens: Option<usize>,
    pub(super) tensvode_isolation_domain: Option<String>,
    pub(super) priority: i32,
    pub(super) queue_timeout_ms: Option<u64>,
}

/// Dispatches Anthropic Messages API routes; returns `true` when the request was handled.
pub(super) fn try_handle_anthropic_route(
    method: &str,
    path: &str,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) -> bool {
    match (method, path) {
        ("POST", "/v1/messages") => {
            handle_messages(stream, state, body);
            true
        }
        ("POST", "/v1/messages/count_tokens") => {
            handle_count_tokens(stream, state, body);
            true
        }
        _ => false,
    }
}

fn write_anthropic_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    err_type: &str,
    msg: &str,
) {
    let mut out = String::from("{\"type\":\"error\",\"error\":{\"type\":");
    write_json_string(&mut out, err_type);
    out.push_str(",\"message\":");
    write_json_string(&mut out, msg);
    out.push_str("}}");
    write_http_response(stream, status, reason, "application/json", out.as_bytes());
}

fn extract_text_from_content_value(val: &JsonValue) -> String {
    match val {
        JsonValue::String(s) => s.clone(),
        JsonValue::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    parts.push(s);
                } else if let Some(txt) = item.get("text").and_then(JsonValue::as_str) {
                    parts.push(txt);
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn parse_system_prompt(root: &JsonValue) -> Result<Option<String>, String> {
    match root.get("system") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok((!s.is_empty()).then(|| s.clone())),
        Some(JsonValue::Array(blocks)) => {
            let mut parts = Vec::new();
            for block in blocks {
                if let Some(s) = block.as_str() {
                    if !s.is_empty() {
                        parts.push(s);
                    }
                    continue;
                }
                if let Some(txt) = block.get("text").and_then(JsonValue::as_str) {
                    if !txt.is_empty() {
                        parts.push(txt);
                    }
                }
            }
            if parts.is_empty() {
                Ok(None)
            } else {
                Ok(Some(parts.join("\n\n")))
            }
        }
        Some(_) => Err("`system` must be a string or array of text blocks".to_string()),
    }
}

fn normalize_anthropic_tool(tool: &JsonValue) -> JsonValue {
    if tool.get("function").is_some() {
        return tool.clone();
    }
    let Some(name) = tool.get("name").and_then(JsonValue::as_str) else {
        return tool.clone();
    };
    let mut fn_entries = vec![("name".to_string(), JsonValue::String(name.to_string()))];
    if let Some(desc) = tool.get("description").and_then(JsonValue::as_str) {
        fn_entries.push((
            "description".to_string(),
            JsonValue::String(desc.to_string()),
        ));
    }
    if let Some(schema) = tool.get("input_schema").or_else(|| tool.get("parameters")) {
        fn_entries.push(("parameters".to_string(), schema.clone()));
    }
    JsonValue::Object(vec![
        (
            "type".to_string(),
            JsonValue::String("function".to_string()),
        ),
        ("function".to_string(), JsonValue::Object(fn_entries)),
    ])
}

pub(super) fn parse_anthropic_messages_request(
    body: &str,
) -> Result<AnthropicMessagesRequest, String> {
    let root = parse_json(body)?;
    let model = root
        .get("model")
        .and_then(JsonValue::as_str)
        .map(String::from);
    let system = parse_system_prompt(&root)?;

    let raw_msgs = root
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing or invalid `messages` array".to_string())?;
    if raw_msgs.is_empty() {
        return Err("`messages` array must not be empty".to_string());
    }

    let mut messages = Vec::with_capacity(raw_msgs.len() + usize::from(system.is_some()));
    if let Some(sys_text) = system {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: sys_text,
            name: None,
            tool_calls: Vec::new(),
        });
    }

    let mut image_urls = Vec::new();
    for msg in raw_msgs {
        let role = msg
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "message missing `role`".to_string())?;
        if !matches!(role, "user" | "assistant") {
            return Err(format!("unsupported Anthropic message role `{role}`"));
        }
        match msg.get("content") {
            Some(JsonValue::String(s)) => {
                messages.push(ChatMessage {
                    role: role.to_string(),
                    content: s.clone(),
                    name: None,
                    tool_calls: Vec::new(),
                });
            }
            Some(JsonValue::Array(blocks)) => {
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results: Vec<(Option<String>, String)> = Vec::new();
                for block in blocks {
                    if let Some(s) = block.as_str() {
                        text_parts.push(s.to_string());
                        continue;
                    }
                    let btype = block.get("type").and_then(JsonValue::as_str);
                    match btype {
                        Some("text") => {
                            if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                                text_parts.push(t.to_string());
                            }
                        }
                        Some("tool_use") => {
                            if let Some(name) = block.get("name").and_then(JsonValue::as_str) {
                                let id = block.get("id").and_then(JsonValue::as_str).map_or_else(
                                    || format!("toolu_tv_{}", tool_calls.len()),
                                    String::from,
                                );
                                let arguments = match block.get("input") {
                                    Some(JsonValue::String(s)) => s.clone(),
                                    Some(other) => other.to_json_string(),
                                    None => "{}".to_string(),
                                };
                                tool_calls.push(ToolCallSpec {
                                    id,
                                    name: name.to_string(),
                                    arguments,
                                });
                            }
                        }
                        Some("tool_result") => {
                            let tool_use_id = block
                                .get("tool_use_id")
                                .and_then(JsonValue::as_str)
                                .map(String::from);
                            let res_text = block
                                .get("content")
                                .map_or_else(String::new, extract_text_from_content_value);
                            tool_results.push((tool_use_id, res_text));
                        }
                        Some("image") => {
                            if let Some(src) = block.get("source") {
                                let stype = src.get("type").and_then(JsonValue::as_str);
                                if stype == Some("url") {
                                    if let Some(u) = src.get("url").and_then(JsonValue::as_str) {
                                        if !u.trim().is_empty() {
                                            image_urls.push(u.trim().to_string());
                                        }
                                    }
                                } else if stype == Some("base64") {
                                    let media = src
                                        .get("media_type")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or("image/png");
                                    if let Some(data) = src.get("data").and_then(JsonValue::as_str)
                                    {
                                        if !data.trim().is_empty() {
                                            image_urls.push(format!(
                                                "data:{media};base64,{}",
                                                data.trim()
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        Some("thinking") => {}
                        _ => {
                            if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                                text_parts.push(t.to_string());
                            }
                        }
                    }
                }
                for (tool_id, res_text) in tool_results {
                    messages.push(ChatMessage {
                        role: "tool".to_string(),
                        content: res_text,
                        name: tool_id,
                        tool_calls: Vec::new(),
                    });
                }
                if !text_parts.is_empty() || !tool_calls.is_empty() || blocks.is_empty() {
                    messages.push(ChatMessage {
                        role: role.to_string(),
                        content: text_parts.join("\n"),
                        name: None,
                        tool_calls,
                    });
                }
            }
            _ => {
                return Err("message `content` must be a string or array of blocks".to_string());
            }
        }
    }

    let tools = root
        .get("tools")
        .and_then(JsonValue::as_array)
        .map_or_else(Vec::new, |arr| {
            arr.iter().map(normalize_anthropic_tool).collect()
        });

    let max_tokens = match root.get("max_tokens") {
        Some(v) => {
            let n = v
                .as_usize()
                .ok_or_else(|| "`max_tokens` must be a positive integer".to_string())?;
            if n == 0 {
                return Err("`max_tokens` must be >= 1".to_string());
            }
            n
        }
        None => 4096,
    };

    let temperature = root
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite())
        .map_or(0.0_f32, |v| (v as f32).max(0.0));
    let top_p = root
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite())
        .map_or(1.0_f32, |v| (v as f32).clamp(0.0, 1.0));

    let mut stop_sequences = Vec::new();
    if let Some(arr) = root.get("stop_sequences").and_then(JsonValue::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.is_empty() {
                    stop_sequences.push(s.to_string());
                }
            }
        }
    }

    let stream = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let mut enable_thinking = route_admission::parse_enable_thinking(&root);
    let mut think_budget_tokens = None;
    if let Some(thinking) = root.get("thinking") {
        match thinking.get("type").and_then(JsonValue::as_str) {
            Some("enabled" | "adaptive") => {
                enable_thinking = Some(true);
                if let Some(b) = thinking
                    .get("budget_tokens")
                    .and_then(JsonValue::as_usize)
                    .filter(|&n| n > 0)
                {
                    think_budget_tokens = Some(b);
                }
            }
            Some("disabled") => {
                enable_thinking = Some(false);
            }
            _ => {}
        }
    }
    if enable_thinking.is_none() {
        // Anthropic Messages API keeps extended thinking disabled unless explicitly requested
        // via `"thinking": {"type": "enabled" | "adaptive"}` (or explicit `enable_thinking`).
        enable_thinking = Some(false);
    }

    let tensvode_isolation_domain = root
        .get("tensvode_isolation_domain")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let priority = route_admission::parse_request_priority(&root);
    let queue_timeout_ms = route_admission::parse_queue_timeout_ms(&root);

    Ok(AnthropicMessagesRequest {
        model,
        messages,
        image_urls,
        tools,
        max_tokens,
        temperature,
        top_p,
        stop_sequences,
        stream,
        enable_thinking,
        think_budget_tokens,
        tensvode_isolation_domain,
        priority,
        queue_timeout_ms,
    })
}

fn render_prompt_for_backend(
    backend: &ServeBackend,
    state_model_id: &str,
    req: &AnthropicMessagesRequest,
) -> (String, bool) {
    let prompt = serve_voice_ext::render_chat_prompt_for_backend(
        backend,
        state_model_id,
        req.model.as_deref(),
        &req.messages,
        &req.tools,
        req.enable_thinking,
    );
    let use_gemma4 =
        serve_voice_ext::should_use_gemma4_template(backend, state_model_id, req.model.as_deref());
    (prompt, use_gemma4)
}

fn find_matched_custom_stop(raw_text: &str, custom_stops: &[String]) -> Option<String> {
    let builtin_pos = BUILTIN_STOP_MARKERS
        .iter()
        .filter_map(|m| raw_text.find(m))
        .min();
    let best_custom = custom_stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| raw_text.find(s.as_str()).map(|pos| (pos, s)))
        .min_by_key(|(pos, _)| *pos);
    match (best_custom, builtin_pos) {
        (Some((cpos, seq)), Some(bpos)) if cpos <= bpos => Some(seq.clone()),
        (Some((_, seq)), None) => Some(seq.clone()),
        _ => None,
    }
}

fn map_anthropic_stop_reason<'a>(
    parsed: &ParsedAssistantOutput,
    matched_custom_stop: Option<&'a str>,
) -> (&'static str, Option<&'a str>) {
    if !parsed.tool_calls.is_empty() {
        ("tool_use", None)
    } else if let Some(seq) = matched_custom_stop {
        ("stop_sequence", Some(seq))
    } else if parsed.finish_reason == "length" {
        ("max_tokens", None)
    } else {
        ("end_turn", None)
    }
}

fn write_tool_input_json(out: &mut String, arguments: &str) {
    if let Ok(val) = parse_json(arguments) {
        if matches!(val, JsonValue::Object(_)) {
            out.push_str(&val.to_json_string());
            return;
        }
    }
    out.push_str("{\"raw\":");
    write_json_string(out, arguments);
    out.push('}');
}

/// Formats a non-streaming Anthropic Messages API JSON response.
#[must_use]
pub(super) fn format_anthropic_message_json(
    msg_id: &str,
    model_name: &str,
    parsed: &ParsedAssistantOutput,
    metrics: &BackendGenerateOutput,
    matched_custom_stop: Option<&str>,
) -> String {
    let (stop_reason, stop_seq) = map_anthropic_stop_reason(parsed, matched_custom_stop);
    let mut out = String::with_capacity(512);
    out.push_str("{\"id\":");
    write_json_string(&mut out, msg_id);
    out.push_str(",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    write_json_string(&mut out, model_name);
    out.push_str(",\"content\":[");

    let mut wrote_block = false;
    if let Some(ref thought) = parsed.reasoning_content {
        if !thought.is_empty() {
            out.push_str("{\"type\":\"thinking\",\"thinking\":");
            write_json_string(&mut out, thought);
            out.push('}');
            wrote_block = true;
        }
    }
    if !parsed.content.is_empty() || (!wrote_block && parsed.tool_calls.is_empty()) {
        if wrote_block {
            out.push(',');
        }
        out.push_str("{\"type\":\"text\",\"text\":");
        write_json_string(&mut out, &parsed.content);
        out.push('}');
        wrote_block = true;
    }
    for tc in &parsed.tool_calls {
        if wrote_block {
            out.push(',');
        }
        out.push_str("{\"type\":\"tool_use\",\"id\":");
        write_json_string(&mut out, &tc.id);
        out.push_str(",\"name\":");
        write_json_string(&mut out, &tc.name);
        out.push_str(",\"input\":");
        write_tool_input_json(&mut out, &tc.arguments);
        out.push('}');
        wrote_block = true;
    }

    out.push_str("],\"stop_reason\":");
    write_json_string(&mut out, stop_reason);
    out.push_str(",\"stop_sequence\":");
    match stop_seq {
        Some(seq) => write_json_string(&mut out, seq),
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"usage\":{{\"input_tokens\":{},\"output_tokens\":{},\"cache_read_input_tokens\":{}}}}}",
        metrics.prompt_tokens, metrics.completion_tokens, metrics.restored_prefix
    );
    out
}

fn handle_count_tokens(stream: &mut TcpStream, state: &ServerState, raw_body: &[u8]) {
    let Ok(body_str) = std::str::from_utf8(raw_body) else {
        write_anthropic_error(
            stream,
            400,
            "Bad Request",
            "invalid_request_error",
            "request body must be UTF-8 JSON",
        );
        return;
    };
    let req = match parse_anthropic_messages_request(body_str) {
        Ok(parsed) => parsed,
        Err(msg) => {
            write_anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
    };
    let snap = state.active_payload();
    let (prompt, _) = render_prompt_for_backend(&snap.backend, &state.model_id, &req);
    let input_tokens = snap.backend.count_prompt_tokens(&prompt);
    let body = format!("{{\"input_tokens\":{input_tokens}}}");
    write_http_response(stream, 200, "OK", "application/json", body.as_bytes());
}

fn handle_messages(stream: &mut TcpStream, state: &ServerState, raw_body: &[u8]) {
    let Ok(body_str) = std::str::from_utf8(raw_body) else {
        write_anthropic_error(
            stream,
            400,
            "Bad Request",
            "invalid_request_error",
            "request body must be UTF-8 JSON",
        );
        return;
    };
    let req = match parse_anthropic_messages_request(body_str) {
        Ok(parsed) => parsed,
        Err(msg) => {
            write_anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
    };

    let snap = state.active_payload();
    let (_pinned_compose, compose_prov) = match state
        .compose_hotswap
        .pin_for_request(req.tensvode_isolation_domain.as_deref())
    {
        Ok(pair) => pair,
        Err(e) => {
            write_anthropic_error(
                stream,
                409,
                "Conflict",
                "compose_isolation_error",
                &e.to_string(),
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
            write_anthropic_error(
                stream,
                503,
                "Service Unavailable",
                "quant_lease_unavailable",
                &err.to_string(),
            );
            return;
        }
    };

    let (prompt, use_gemma4) = render_prompt_for_backend(&snap.backend, &state.model_id, &req);
    let rendered_shared_prefix = extract_shared_prefix(
        &snap.backend,
        &state.model_id,
        req.model.as_deref(),
        &req.messages,
        &req.tools,
        req.enable_thinking,
    );
    let _ = state
        .compose_hotswap
        .observe_isolated_prefix(&compose_prov, &prompt);

    let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let rendered_prompts = [prompt.as_str()];
    let Some(mut admission) = route_admission::AdmittedHttpInference::admit_or_write_error(
        stream,
        state,
        &snap.backend,
        route_admission::HttpInferenceAdmissionRequest {
            request_id: req_seq,
            isolation_domain: compose_prov.isolation_domain_id,
            shared_prefix: rendered_shared_prefix.clone(),
            rendered_prompts: &rendered_prompts,
            max_new_tokens_per_prompt: req.max_tokens,
            max_tokens_explicit: true,
            priority: req.priority,
            queue_timeout_ms: req.queue_timeout_ms,
        },
    ) else {
        return;
    };

    let msg_id = format!("msg_tv_{req_seq}");
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let model_name = req.model.as_deref().unwrap_or(&state.model_id);
    let has_tools = !req.tools.is_empty();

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
    let mut gen_opts = Qwen4GenerateOptions::new(req.max_tokens.max(1), req.temperature)
        .with_cache_isolation(compose_prov.isolation_domain_id.raw(), cache_ctx_digest);
    gen_opts.top_p = req.top_p;
    gen_opts.stop_sequences = req.stop_sequences.clone();
    gen_opts.think_budget_tokens = req.think_budget_tokens;
    let _ = use_gemma4;
    serve_voice_ext::ensure_backend_stop_sequences(
        &snap.backend,
        &state.model_id,
        req.model.as_deref(),
        &mut gen_opts.stop_sequences,
    );
    let exec_hints = serve_voice_ext::ServeExecutionHints {
        shared_prefix_hint: (!rendered_shared_prefix.is_empty()).then_some(rendered_shared_prefix),
        cancel: None,
        cancel_token: None,
    };
    serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut gen_opts, &exec_hints);

    if req.stream {
        let est_input_tokens = snap.backend.count_prompt_tokens(&prompt);
        stream_anthropic_sse(
            stream,
            &snap.backend,
            &prompt,
            &req.image_urls,
            &gen_opts,
            &req.stop_sequences,
            req_seq,
            created,
            compose_prov.isolation_domain_id,
            &msg_id,
            model_name,
            has_tools,
            est_input_tokens,
            &exec_hints,
            &mut admission,
        );
        drop(quant_lease);
    } else {
        let metrics = match state.generate_batched_or_single_on_snap(
            &snap,
            &prompt,
            &req.image_urls,
            &gen_opts,
            req_seq,
            compose_prov.isolation_domain_id,
        ) {
            Ok(out) => {
                admission.settle_once(
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.restored_prefix,
                );
                out
            }
            Err(e) => {
                write_anthropic_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "api_error",
                    &e.to_string(),
                );
                return;
            }
        };
        let matched_stop = find_matched_custom_stop(&metrics.text, &req.stop_sequences);
        let mut parsed = parse_assistant_output(
            &metrics.text,
            &gen_opts.stop_sequences,
            has_tools,
            metrics.finish_reason,
        );
        for (idx, tc) in parsed.tool_calls.iter_mut().enumerate() {
            tc.id = format!("toolu_tv_{created}_{req_seq}_{idx}");
        }
        let mut json = format_anthropic_message_json(
            &msg_id,
            model_name,
            &parsed,
            &metrics,
            matched_stop.as_deref(),
        );
        if let Some(ref ql) = quant_lease
            && json.ends_with('}')
        {
            json.pop();
            crate::quant_control_http::append_quant_provenance_json(&mut json, ql);
            json.push('}');
        }
        drop(quant_lease);
        write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveSseBlock {
    Thinking,
    Text,
}

struct AnthropicSseWriter<'a> {
    stream: &'a mut TcpStream,
    watcher: &'a serve_voice_ext::SseDisconnectWatcher,
    next_index: usize,
    active_block: Option<(usize, ActiveSseBlock)>,
    emitted_blocks: usize,
    in_thinking: bool,
    suppressing_tools: bool,
    stopped: bool,
    has_tools: bool,
    custom_stops: &'a [String],
    pending: String,
    write_failed: bool,
}

impl<'a> AnthropicSseWriter<'a> {
    fn write_event(&mut self, event_name: &str, data_json: &str) -> CoreResult<()> {
        if self.watcher.is_disconnected() {
            self.write_failed = true;
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        let payload = format!("event: {event_name}\ndata: {data_json}\n\n");
        if self.stream.write_all(payload.as_bytes()).is_err() || self.stream.flush().is_err() {
            self.write_failed = true;
            self.watcher.mark_disconnected();
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        Ok(())
    }

    fn ensure_block(&mut self, kind: ActiveSseBlock) -> CoreResult<usize> {
        if let Some((idx, cur)) = self.active_block {
            if cur == kind {
                return Ok(idx);
            }
            self.close_active_block()?;
        }
        let idx = self.next_index;
        self.next_index += 1;
        let data = match kind {
            ActiveSseBlock::Text => format!(
                "{{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
            ),
            ActiveSseBlock::Thinking => format!(
                "{{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
            ),
        };
        self.write_event("content_block_start", &data)?;
        self.active_block = Some((idx, kind));
        self.emitted_blocks += 1;
        Ok(idx)
    }

    fn emit_delta(&mut self, kind: ActiveSseBlock, text: &str) -> CoreResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        let idx = self.ensure_block(kind)?;
        let mut data = format!("{{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":");
        match kind {
            ActiveSseBlock::Text => {
                data.push_str("{\"type\":\"text_delta\",\"text\":");
                write_json_string(&mut data, text);
                data.push_str("}}");
            }
            ActiveSseBlock::Thinking => {
                data.push_str("{\"type\":\"thinking_delta\",\"thinking\":");
                write_json_string(&mut data, text);
                data.push_str("}}");
            }
        }
        self.write_event("content_block_delta", &data)
    }

    fn close_active_block(&mut self) -> CoreResult<()> {
        if let Some((idx, _)) = self.active_block.take() {
            let data = format!("{{\"type\":\"content_block_stop\",\"index\":{idx}}}");
            self.write_event("content_block_stop", &data)?;
        }
        Ok(())
    }

    fn push_raw_delta(&mut self, delta: &str) -> CoreResult<()> {
        if self.stopped || self.suppressing_tools || delta.is_empty() {
            return Ok(());
        }
        self.pending.push_str(delta);
        self.drain_pending(false)
    }

    fn flush_remaining(&mut self) -> CoreResult<()> {
        if !self.stopped && !self.suppressing_tools {
            self.drain_pending(true)?;
        }
        self.close_active_block()
    }

    fn drain_pending(&mut self, final_flush: bool) -> CoreResult<()> {
        loop {
            if self.pending.is_empty() {
                return Ok(());
            }
            if let Some(pos) = earliest_stop_pos(&self.pending, self.custom_stops) {
                let before = self.pending[..pos].to_string();
                self.pending.clear();
                self.stopped = true;
                if !before.is_empty() {
                    let kind = if self.in_thinking {
                        ActiveSseBlock::Thinking
                    } else {
                        ActiveSseBlock::Text
                    };
                    self.emit_delta(kind, &before)?;
                }
                return Ok(());
            }

            if self.in_thinking {
                if let Some((pos, len)) = earliest_tag_match(&self.pending, &THINK_CLOSE_TAGS) {
                    let thought = self.pending[..pos].to_string();
                    self.pending.drain(..pos + len);
                    if !thought.is_empty() {
                        self.emit_delta(ActiveSseBlock::Thinking, &thought)?;
                    }
                    self.close_active_block()?;
                    self.in_thinking = false;
                    continue;
                }
            } else {
                let think_match = earliest_tag_match(&self.pending, &THINK_OPEN_TAGS);
                let tool_match = self
                    .has_tools
                    .then(|| self.pending.find("<tool_call>"))
                    .flatten();
                match (think_match, tool_match) {
                    (Some((tpos, tlen)), Some(cpos)) if tpos <= cpos => {
                        let visible = self.pending[..tpos].to_string();
                        self.pending.drain(..tpos + tlen);
                        if !visible.is_empty() {
                            self.emit_delta(ActiveSseBlock::Text, &visible)?;
                        }
                        self.close_active_block()?;
                        self.in_thinking = true;
                        continue;
                    }
                    (Some((tpos, tlen)), None) => {
                        let visible = self.pending[..tpos].to_string();
                        self.pending.drain(..tpos + tlen);
                        if !visible.is_empty() {
                            self.emit_delta(ActiveSseBlock::Text, &visible)?;
                        }
                        self.close_active_block()?;
                        self.in_thinking = true;
                        continue;
                    }
                    (_, Some(cpos)) => {
                        let visible = self.pending[..cpos].to_string();
                        self.pending.clear();
                        if !visible.is_empty() {
                            self.emit_delta(ActiveSseBlock::Text, &visible)?;
                        }
                        self.close_active_block()?;
                        self.suppressing_tools = true;
                        return Ok(());
                    }
                    (None, None) => {}
                }
            }

            let hold = if final_flush {
                0
            } else {
                trailing_partial_marker_len(&self.pending, self.has_tools, self.custom_stops)
            };
            let flush_len = self.pending.len().saturating_sub(hold);
            if flush_len == 0 {
                return Ok(());
            }
            let chunk = self.pending[..flush_len].to_string();
            self.pending.drain(..flush_len);
            let kind = if self.in_thinking {
                ActiveSseBlock::Thinking
            } else {
                ActiveSseBlock::Text
            };
            self.emit_delta(kind, &chunk)?;
            if hold > 0 {
                return Ok(());
            }
        }
    }

    fn emit_tool_use_block(&mut self, tc: &ToolCallSpec) -> CoreResult<()> {
        self.close_active_block()?;
        let idx = self.next_index;
        self.next_index += 1;
        let mut start = format!(
            "{{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":"
        );
        write_json_string(&mut start, &tc.id);
        start.push_str(",\"name\":");
        write_json_string(&mut start, &tc.name);
        start.push_str(",\"input\":{}}}");
        self.write_event("content_block_start", &start)?;
        self.emitted_blocks += 1;

        let mut input_json = String::new();
        write_tool_input_json(&mut input_json, &tc.arguments);
        let mut delta = format!(
            "{{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":"
        );
        write_json_string(&mut delta, &input_json);
        delta.push_str("}}");
        self.write_event("content_block_delta", &delta)?;

        let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{idx}}}");
        self.write_event("content_block_stop", &stop)
    }
}

fn earliest_stop_pos(s: &str, custom_stops: &[String]) -> Option<usize> {
    let builtin = BUILTIN_STOP_MARKERS.iter().filter_map(|m| s.find(m)).min();
    let custom = custom_stops
        .iter()
        .filter(|seq| !seq.is_empty())
        .filter_map(|seq| s.find(seq.as_str()))
        .min();
    [builtin, custom].into_iter().flatten().min()
}

fn earliest_tag_match(s: &str, tags: &[&str]) -> Option<(usize, usize)> {
    tags.iter()
        .filter_map(|t| s.find(t).map(|pos| (pos, t.len())))
        .min_by_key(|(pos, len)| (*pos, std::cmp::Reverse(*len)))
}

fn trailing_partial_marker_len(s: &str, has_tools: bool, custom_stops: &[String]) -> usize {
    let mut max_hold = 0_usize;
    let s_bytes = s.as_bytes();
    let check_marker = |marker: &str, hold: &mut usize| {
        let m_bytes = marker.as_bytes();
        let max_k = m_bytes.len().saturating_sub(1).min(s_bytes.len());
        for k in (1..=max_k).rev() {
            if s.is_char_boundary(s_bytes.len() - k) && s_bytes.ends_with(&m_bytes[..k]) {
                if k > *hold {
                    *hold = k;
                }
                break;
            }
        }
    };
    if s.contains('<') {
        for m in BUILTIN_STOP_MARKERS {
            check_marker(m, &mut max_hold);
        }
        for m in THINK_OPEN_TAGS {
            check_marker(m, &mut max_hold);
        }
        for m in THINK_CLOSE_TAGS {
            check_marker(m, &mut max_hold);
        }
        if has_tools {
            check_marker("<tool_call>", &mut max_hold);
        }
    }
    for seq in custom_stops {
        if !seq.is_empty() {
            check_marker(seq, &mut max_hold);
        }
    }
    max_hold
}

#[allow(clippy::too_many_arguments)]
fn stream_anthropic_sse(
    stream: &mut TcpStream,
    backend: &ServeBackend,
    prompt: &str,
    images: &[String],
    gen_opts: &Qwen4GenerateOptions,
    custom_stops: &[String],
    req_seq: u64,
    created: u64,
    domain: tensvode_core_types::IsolationDomainId,
    msg_id: &str,
    model_name: &str,
    has_tools: bool,
    est_input_tokens: usize,
    base_hints: &serve_voice_ext::ServeExecutionHints,
    admission: &mut route_admission::AdmittedHttpInference,
) {
    let cors_headers = serve_security::format_active_cors_headers();
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{cors_headers}Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    let disconnect_watcher = serve_voice_ext::SseDisconnectWatcher::watch(stream);
    let cancel_flag = disconnect_watcher.cancel_flag();
    let stream_hints = serve_voice_ext::ServeExecutionHints {
        shared_prefix_hint: base_hints.shared_prefix_hint.clone(),
        cancel: Some(Arc::clone(&cancel_flag)),
        cancel_token: Some(disconnect_watcher.cancel_token()),
    };
    let mut stream_opts = gen_opts.clone();
    serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut stream_opts, &stream_hints);

    let mut emitter = AnthropicSseWriter {
        stream,
        watcher: &disconnect_watcher,
        next_index: 0,
        active_block: None,
        emitted_blocks: 0,
        in_thinking: false,
        suppressing_tools: false,
        stopped: false,
        has_tools,
        custom_stops,
        pending: String::new(),
        write_failed: false,
    };

    let mut start_json = String::from("{\"type\":\"message_start\",\"message\":{\"id\":");
    write_json_string(&mut start_json, msg_id);
    start_json.push_str(",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    write_json_string(&mut start_json, model_name);
    let _ = write!(
        start_json,
        ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{est_input_tokens},\"output_tokens\":0}}}}}}"
    );
    if emitter.write_event("message_start", &start_json).is_err() {
        drop(emitter);
        drop(disconnect_watcher);
        return;
    }

    let cb_cancel = Arc::clone(&cancel_flag);
    let mut on_delta = |delta: &str| -> CoreResult<()> {
        if cb_cancel.load(Ordering::Acquire) {
            emitter.write_failed = true;
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        admission.on_stream_delta(delta);
        emitter.push_raw_delta(delta)
    };

    let gen_res = backend.generate_with_callback_and_hints(
        prompt,
        images,
        &stream_opts,
        req_seq,
        domain,
        &stream_hints,
        Some(&mut on_delta),
    );

    match gen_res {
        Ok(out) => {
            if cancel_flag.load(Ordering::Acquire) {
                emitter.write_failed = true;
            } else {
                let matched_stop = find_matched_custom_stop(&out.text, custom_stops);
                let mut parsed = parse_assistant_output(
                    &out.text,
                    &stream_opts.stop_sequences,
                    has_tools,
                    out.finish_reason,
                );
                for (idx, tc) in parsed.tool_calls.iter_mut().enumerate() {
                    tc.id = format!("toolu_tv_{created}_{req_seq}_{idx}");
                }
                let _ = emitter.flush_remaining();
                if !emitter.write_failed {
                    for tc in &parsed.tool_calls {
                        if emitter.emit_tool_use_block(tc).is_err() {
                            break;
                        }
                    }
                }
                if !emitter.write_failed
                    && emitter.emitted_blocks == 0
                    && emitter.ensure_block(ActiveSseBlock::Text).is_ok()
                {
                    let _ = emitter.close_active_block();
                }
                if !emitter.write_failed {
                    let (stop_reason, stop_seq) =
                        map_anthropic_stop_reason(&parsed, matched_stop.as_deref());
                    let mut delta_json =
                        String::from("{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":");
                    write_json_string(&mut delta_json, stop_reason);
                    delta_json.push_str(",\"stop_sequence\":");
                    match stop_seq {
                        Some(seq) => write_json_string(&mut delta_json, seq),
                        None => delta_json.push_str("null"),
                    }
                    let _ = write!(
                        delta_json,
                        "}},\"usage\":{{\"output_tokens\":{},\"input_tokens\":{},\"cache_read_input_tokens\":{}}}}}",
                        out.completion_tokens, out.prompt_tokens, out.restored_prefix
                    );
                    if emitter.write_event("message_delta", &delta_json).is_ok() {
                        let _ = emitter.write_event("message_stop", "{\"type\":\"message_stop\"}");
                    }
                }
            }
            let write_failed = emitter.write_failed;
            drop(emitter);
            drop(disconnect_watcher);
            if !write_failed {
                admission.settle_once(
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.restored_prefix,
                );
            }
        }
        Err(e) => {
            let write_failed = emitter.write_failed;
            let disconnected = disconnect_watcher.is_disconnected();
            if !write_failed && !disconnected {
                let mut err_json = String::from(
                    "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":",
                );
                write_json_string(&mut err_json, &e.to_string());
                err_json.push_str("}}");
                let _ = emitter.write_event("error", &err_json);
            }
            drop(emitter);
            drop(disconnect_watcher);
        }
    }
}
