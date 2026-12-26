//! Pure-Rust OpenAI-compatible HTTP/1.1 inference server (`tv serve`).
//!
//! Keeps one resident `Qwen4ExpGgufEngine` (or fallback `TensvodeEngine`) across
//! requests so multi-turn coding-agent conversations reuse the GPU prefix cache.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_sdk::Qwen4GenerateOptions;

const DEFAULT_MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONFIGURABLE_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_JSON_DEPTH: usize = 128;
const MAX_CONCURRENT_CONNECTIONS: usize = 64;

fn max_http_body_bytes() -> usize {
    std::env::var("TV_SERVE_MAX_HTTP_BODY_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_MAX_HTTP_BODY_BYTES, |v| {
            v.clamp(1024, MAX_CONFIGURABLE_HTTP_BODY_BYTES)
        })
}

// --- Minimal Pure-Rust Recursive-Descent JSON Parser & Serializer ---

#[path = "openai_serve_json.rs"]
mod openai_serve_json;
use openai_serve_json::parse_tool_call_json;
pub use openai_serve_json::{JsonValue, ParsedAssistantOutput, parse_json, write_json_string};
pub use serve_voice_ext::{
    extract_gemma3_shared_prefix, extract_gemma4_shared_prefix,
    extract_hunyuan_extra_shared_prefix, extract_hunyuan_shared_prefix,
    extract_qwen3_shared_prefix, is_gemma4_model_id_or_hint, render_gemma3_chat_prompt,
    render_gemma4_chat_prompt, render_hunyuan_chat_prompt, render_hunyuan_extra_chat_prompt,
    render_qwen3_chat_prompt,
};

/// Applies stop sequences (including `<|im_end|>`, `<|endoftext|>`, and Gemma 4 `<turn|>`),
/// extracts `<think>...</think>` and `<|channel>thought\n...<channel|>` into
/// `reasoning_content`, and extracts tool calls into `tool_calls`.
#[must_use]
pub fn parse_assistant_output(
    raw_text: &str,
    stop_sequences: &[String],
    has_tools: bool,
    raw_finish_reason: &str,
) -> ParsedAssistantOutput {
    serve_voice_ext::parse_assistant_output_with_gemma4(
        raw_text,
        stop_sequences,
        has_tools,
        raw_finish_reason,
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallSpec {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub name: Option<String>,
    pub tool_calls: Vec<ToolCallSpec>,
}

#[derive(Clone, Debug)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub image_urls: Vec<String>,
    pub tools: Vec<JsonValue>,
    pub max_tokens: usize,
    pub max_tokens_explicit: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub json_grammar: bool,
    pub json_schema: Option<String>,
    pub stream: bool,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub stop: Vec<String>,
    pub enable_thinking: Option<bool>,
    pub tensvode_isolation_domain: Option<String>,
    pub priority: i32,
    pub queue_timeout_ms: Option<u64>,
    pub disable_writeback: bool,
    pub writeback_alpha_override: Option<f32>,
}

impl ChatCompletionRequest {
    /// Converts parsed OpenAI request parameters into `Qwen4GenerateOptions`, propagating
    /// any explicit `tensvode_isolation_domain` into `isolation_domain_id`.
    #[must_use]
    pub fn to_qwen4_options(&self) -> Qwen4GenerateOptions {
        let mut opts = Qwen4GenerateOptions::new(self.max_tokens.max(1), self.temperature);
        opts.top_p = self.top_p;
        opts.min_p = self.min_p;
        opts.presence_penalty = self.presence_penalty;
        opts.frequency_penalty = self.frequency_penalty;
        opts.repetition_penalty = self.repetition_penalty;
        opts.json_grammar = self.json_grammar;
        opts.json_schema = self.json_schema.clone();
        opts.stop_sequences = self.stop.clone();
        opts.logprobs = self.logprobs;
        opts.top_logprobs = self.top_logprobs;
        opts.disable_writeback = self.disable_writeback;
        opts.writeback_alpha_override = self.writeback_alpha_override;
        if let Some(ref dom) = self.tensvode_isolation_domain {
            opts.isolation_domain_id =
                Some(compose_http::derive_isolation_domain_id("default", dom).raw());
        }
        opts
    }

    /// Converts parsed OpenAI request parameters into `Qwen4GenerateOptions` with explicit
    /// per-request isolation domain and immutable cache context digest (`TV-26`).
    #[must_use]
    pub fn to_qwen4_options_with_isolation(
        &self,
        domain_id: IsolationDomainId,
        cache_context_digest: impl Into<String>,
    ) -> Qwen4GenerateOptions {
        self.to_qwen4_options()
            .with_cache_isolation(domain_id.raw(), cache_context_digest)
    }
}

use ext::validate_json_schema_node;

pub fn parse_chat_completion_request(body: &str) -> Result<ChatCompletionRequest, String> {
    let root = parse_json(body)?;
    let model = root
        .get("model")
        .and_then(JsonValue::as_str)
        .map(String::from);
    let raw_msgs = root
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing or invalid `messages` array".to_string())?;
    if raw_msgs.is_empty() {
        return Err("`messages` array must not be empty".to_string());
    }

    let mut messages = Vec::with_capacity(raw_msgs.len());
    let mut image_urls = Vec::new();
    for msg in raw_msgs {
        let role = msg
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "message missing `role`".to_string())?
            .to_string();
        let content = match msg.get("content") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(JsonValue::Array(parts)) => {
                let mut text_parts = Vec::new();
                for p in parts {
                    if let Some(s) = p.as_str() {
                        text_parts.push(s);
                        continue;
                    }
                    let ptype = p.get("type").and_then(JsonValue::as_str);
                    if matches!(ptype, Some("image_url" | "input_image" | "image")) {
                        if let Some(url) = p
                            .get("image_url")
                            .and_then(|iu| {
                                iu.as_str()
                                    .or_else(|| iu.get("url").and_then(JsonValue::as_str))
                            })
                            .or_else(|| p.get("url").and_then(JsonValue::as_str))
                        {
                            if !url.trim().is_empty() {
                                image_urls.push(url.trim().to_string());
                            }
                        }
                    } else if let Some(txt) = p.get("text").and_then(JsonValue::as_str) {
                        text_parts.push(txt);
                    }
                }
                text_parts.join("\n")
            }
            _ => String::new(),
        };
        let name = msg
            .get("name")
            .and_then(JsonValue::as_str)
            .map(String::from);
        let mut tool_calls = Vec::new();
        if let Some(arr) = msg.get("tool_calls").and_then(JsonValue::as_array) {
            for (idx, tc) in arr.iter().enumerate() {
                if let Some(func) = tc.get("function") {
                    if let Some(fname) = func.get("name").and_then(JsonValue::as_str) {
                        let id = tc
                            .get("id")
                            .and_then(JsonValue::as_str)
                            .map_or_else(|| format!("call_tv_{idx}"), String::from);
                        let arguments = match func.get("arguments") {
                            Some(JsonValue::String(s)) => s.clone(),
                            Some(other) => other.to_json_string(),
                            None => "{}".to_string(),
                        };
                        tool_calls.push(ToolCallSpec {
                            id,
                            name: fname.to_string(),
                            arguments,
                        });
                    }
                }
            }
        }
        messages.push(ChatMessage {
            role,
            content,
            name,
            tool_calls,
        });
    }

    let tools = root
        .get("tools")
        .and_then(JsonValue::as_array)
        .map_or_else(Vec::new, <[JsonValue]>::to_vec);
    let max_tokens_opt = root
        .get("max_tokens")
        .or_else(|| root.get("max_completion_tokens"))
        .and_then(JsonValue::as_usize);
    let max_tokens_explicit = max_tokens_opt.is_some();
    let max_tokens = max_tokens_opt.unwrap_or(32768).max(1);
    let temperature = root
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .map_or(0.0_f32, |v| (v as f32).max(0.0));
    let top_p = root
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .map_or(1.0_f32, |v| {
            if v.is_finite() {
                (v as f32).clamp(0.0, 1.0)
            } else {
                1.0
            }
        });
    let min_p = root
        .get("min_p")
        .and_then(JsonValue::as_f64)
        .map_or(0.0_f32, |v| {
            if v.is_finite() {
                (v as f32).clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
    let presence_penalty = root
        .get("presence_penalty")
        .and_then(JsonValue::as_f64)
        .map_or(0.0_f32, |v| {
            if v.is_finite() {
                (v as f32).clamp(-2.0, 2.0)
            } else {
                0.0
            }
        });
    let frequency_penalty = root
        .get("frequency_penalty")
        .and_then(JsonValue::as_f64)
        .map_or(0.0_f32, |v| {
            if v.is_finite() {
                (v as f32).clamp(-2.0, 2.0)
            } else {
                0.0
            }
        });
    let repetition_penalty = root
        .get("repetition_penalty")
        .and_then(JsonValue::as_f64)
        .map_or(1.0_f32, |v| {
            if v.is_finite() && v > 0.0 {
                v as f32
            } else {
                1.0
            }
        });
    let (json_grammar, json_schema) = match root
        .get("response_format")
        .and_then(|rf| rf.get("type"))
        .and_then(JsonValue::as_str)
    {
        Some("json_object") => (true, None),
        Some("json_schema") => {
            let schema = root
                .get("response_format")
                .and_then(|rf| rf.get("json_schema"))
                .and_then(|js| js.get("schema"))
                .ok_or_else(|| "invalid response_format: missing json_schema.schema".to_string())?;
            validate_json_schema_node(schema)?;
            (true, Some(schema.to_json_string()))
        }
        _ => (false, None),
    };
    let stream = root
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let logprobs = root
        .get("logprobs")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let top_logprobs = root
        .get("top_logprobs")
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map_or(if logprobs { 5 } else { 0 }, |n| (n as usize).min(20));
    let mut stop = Vec::new();
    match root.get("stop") {
        Some(JsonValue::String(s)) if !s.is_empty() => stop.push(s.clone()),
        Some(JsonValue::Array(arr)) => {
            for s in arr
                .iter()
                .filter_map(JsonValue::as_str)
                .filter(|s| !s.is_empty())
            {
                stop.push(s.to_string());
            }
        }
        _ => {}
    }

    let enable_thinking = route_admission::parse_enable_thinking(&root);

    let tensvode_isolation_domain = root
        .get("tensvode_isolation_domain")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let priority = route_admission::parse_request_priority(&root);
    let queue_timeout_ms = route_admission::parse_queue_timeout_ms(&root);
    let (disable_writeback, writeback_alpha_override) =
        serve_decisions_window::parse_online_writeback_controls(&root)?;

    Ok(ChatCompletionRequest {
        model,
        messages,
        image_urls,
        tools,
        max_tokens,
        max_tokens_explicit,
        temperature,
        top_p,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        json_grammar,
        json_schema,
        stream,
        logprobs,
        top_logprobs,
        stop,
        enable_thinking,
        tensvode_isolation_domain,
        priority,
        queue_timeout_ms,
        disable_writeback,
        writeback_alpha_override,
    })
}

/// Renders an OpenAI chat conversation into the official `Inkling 2` prompt format.
fn render_inkling2_chat_prompt(messages: &[ChatMessage]) -> String {
    let effort = std::env::var("TV_INKLING2_EFFORT").unwrap_or_else(|_| "0".to_string());
    let mut out = String::with_capacity(512);
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    out.push_str(effort.trim());
    out.push_str("<|end_message|>");
    for msg in messages {
        let role_tok = match msg.role.as_str() {
            "system" | "developer" => "<|message_system|>",
            "assistant" => "<|message_model|>",
            "tool" => "<|message_tool|>",
            _ => "<|message_user|>",
        };
        out.push_str(role_tok);
        out.push_str("<|content_text|>");
        out.push_str(&msg.content);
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

/// Renders an OpenAI chat conversation + optional tools into the deterministic Qwen4
/// `<|im_start|>`/`<|im_end|>` template so Turn 2+ hits the GPU prefix cache automatically.
#[must_use]
pub fn render_qwen4_chat_prompt(messages: &[ChatMessage], tools: &[JsonValue]) -> String {
    let mut prompt = String::with_capacity(512);
    let system_parts: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "system" && !m.content.is_empty())
        .map(|m| m.content.as_str())
        .collect();

    if !system_parts.is_empty() || !tools.is_empty() {
        prompt.push_str("<|im_start|>system\n");
        if system_parts.is_empty() {
            prompt.push_str("You are a helpful assistant.");
        } else {
            prompt.push_str(&system_parts.join("\n\n"));
        }
        if !tools.is_empty() {
            prompt.push_str(
                "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for tool in tools {
                prompt.push_str(&tool.to_json_string());
                prompt.push('\n');
            }
            prompt.push_str(
                "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
            );
        }
        prompt.push_str("<|im_end|>\n");
    }

    for msg in messages {
        match msg.role.as_str() {
            "system" => {}
            "user" => {
                let _ = write!(prompt, "<|im_start|>user\n{}<|im_end|>\n", msg.content);
            }
            "assistant" => {
                prompt.push_str("<|im_start|>assistant\n");
                prompt.push_str(&msg.content);
                for (idx, tc) in msg.tool_calls.iter().enumerate() {
                    if idx > 0 || !msg.content.is_empty() {
                        prompt.push('\n');
                    }
                    let args_raw = if parse_json(&tc.arguments).is_ok() {
                        tc.arguments.clone()
                    } else {
                        let mut escaped = String::new();
                        write_json_string(&mut escaped, &tc.arguments);
                        escaped
                    };
                    let mut name_json = String::new();
                    write_json_string(&mut name_json, &tc.name);
                    let _ = write!(
                        prompt,
                        "<tool_call>\n{{\"name\": {name_json}, \"arguments\": {args_raw}}}\n</tool_call>"
                    );
                }
                prompt.push_str("<|im_end|>\n");
            }
            "tool" => {
                let _ = write!(
                    prompt,
                    "<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n",
                    msg.content
                );
            }
            other => {
                let _ = write!(prompt, "<|im_start|>{other}\n{}<|im_end|>\n", msg.content);
            }
        }
    }

    prompt.push_str("<|im_start|>assistant\n");
    if std::env::var("TV_SERVE_NO_THINK").as_deref() == Ok("1") {
        prompt.push_str("<think>\n</think>\n");
    }
    prompt
}

// --- Assistant Output Parser (<think>, <tool_call>, Stop Sequences) ---

#[derive(Clone, Debug)]
pub struct BackendGenerateOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub restored_prefix: usize,
    pub finish_reason: &'static str,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub decode_tok_s: f64,
}

#[must_use]
pub fn format_chat_completion_json(
    completion_id: &str,
    created: u64,
    model_id: &str,
    parsed: &ParsedAssistantOutput,
    metrics: &BackendGenerateOutput,
) -> String {
    format_chat_completion_json_with_logprobs(
        completion_id,
        created,
        model_id,
        parsed,
        metrics,
        None,
    )
}

#[must_use]
pub fn format_chat_completion_json_with_logprobs(
    completion_id: &str,
    created: u64,
    model_id: &str,
    parsed: &ParsedAssistantOutput,
    metrics: &BackendGenerateOutput,
    logprobs_json: Option<&str>,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\"id\":");
    write_json_string(&mut out, completion_id);
    let _ = write!(
        out,
        ",\"object\":\"chat.completion\",\"created\":{created},\"model\":"
    );
    write_json_string(&mut out, model_id);
    out.push_str(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
        out.push_str("null");
    } else {
        write_json_string(&mut out, &parsed.content);
    }
    if let Some(reasoning) = &parsed.reasoning_content {
        out.push_str(",\"reasoning_content\":");
        write_json_string(&mut out, reasoning);
    }
    if !parsed.tool_calls.is_empty() {
        out.push_str(",\"tool_calls\":[");
        for (i, tc) in parsed.tool_calls.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_tool_call_object(&mut out, None, tc);
        }
        out.push(']');
    }
    out.push_str("},");
    if let Some(lp) = logprobs_json {
        out.push_str("\"logprobs\":");
        out.push_str(lp);
        out.push(',');
    }
    out.push_str("\"finish_reason\":");
    write_json_string(&mut out, parsed.finish_reason);
    out.push_str("}],");
    append_usage_and_metrics(&mut out, metrics);
    out.push('}');
    out
}

#[must_use]
pub fn format_chat_completion_sse(
    completion_id: &str,
    created: u64,
    model_id: &str,
    parsed: &ParsedAssistantOutput,
    metrics: &BackendGenerateOutput,
) -> String {
    let mut sse = String::with_capacity(512);
    let mut delta_role = String::from("{\"role\":\"assistant\"");
    if let Some(reasoning) = &parsed.reasoning_content {
        delta_role.push_str(",\"reasoning_content\":");
        write_json_string(&mut delta_role, reasoning);
    }
    delta_role.push('}');
    push_sse_chunk(
        &mut sse,
        completion_id,
        created,
        model_id,
        &delta_role,
        None,
        None,
    );

    if !parsed.content.is_empty() {
        let mut delta = String::from("{\"content\":");
        write_json_string(&mut delta, &parsed.content);
        delta.push('}');
        push_sse_chunk(
            &mut sse,
            completion_id,
            created,
            model_id,
            &delta,
            None,
            None,
        );
    }
    for (idx, tc) in parsed.tool_calls.iter().enumerate() {
        let mut delta = String::from("{\"tool_calls\":[");
        write_tool_call_object(&mut delta, Some(idx), tc);
        delta.push_str("]}");
        push_sse_chunk(
            &mut sse,
            completion_id,
            created,
            model_id,
            &delta,
            None,
            None,
        );
    }
    push_sse_chunk(
        &mut sse,
        completion_id,
        created,
        model_id,
        "{}",
        Some(parsed.finish_reason),
        Some(metrics),
    );
    sse.push_str("data: [DONE]\n\n");
    sse
}

fn write_tool_call_object(out: &mut String, stream_index: Option<usize>, tc: &ToolCallSpec) {
    out.push('{');
    if let Some(idx) = stream_index {
        let _ = write!(out, "\"index\":{idx},");
    }
    out.push_str("\"id\":");
    write_json_string(out, &tc.id);
    out.push_str(",\"type\":\"function\",\"function\":{\"name\":");
    write_json_string(out, &tc.name);
    out.push_str(",\"arguments\":");
    write_json_string(out, &tc.arguments);
    out.push_str("}}");
}

fn push_sse_chunk(
    out: &mut String,
    completion_id: &str,
    created: u64,
    model_id: &str,
    delta_json: &str,
    finish_reason: Option<&str>,
    metrics: Option<&BackendGenerateOutput>,
) {
    out.push_str("data: {\"id\":");
    write_json_string(out, completion_id);
    let _ = write!(
        out,
        ",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":"
    );
    write_json_string(out, model_id);
    let _ = write!(
        out,
        ",\"choices\":[{{\"index\":0,\"delta\":{delta_json},\"finish_reason\":"
    );
    match finish_reason {
        Some(reason) => write_json_string(out, reason),
        None => out.push_str("null"),
    }
    out.push_str("}]");
    if let Some(m) = metrics {
        out.push(',');
        append_usage_and_metrics(out, m);
    }
    out.push_str("}\n\n");
}

fn append_usage_and_metrics(out: &mut String, m: &BackendGenerateOutput) {
    let total = m.prompt_tokens.saturating_add(m.completion_tokens);
    let _ = write!(
        out,
        "\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}},\"tensvode_metrics\":{{\"ttft_ms\":{:.2},\"itl_ms\":{:.2},\"decode_tok_s\":{:.2},\"restored_prefix\":{}}}",
        m.prompt_tokens,
        m.completion_tokens,
        total,
        m.restored_prefix,
        m.ttft_ms,
        m.itl_ms,
        m.decode_tok_s,
        m.restored_prefix
    );
}

// --- Resident Engine Backend & HTTP/1.1 Server ---

#[path = "serve_snapshot_lease.rs"]
mod serve_snapshot_lease;
pub(crate) use serve_snapshot_lease::ServeBackend;

include!("openai_serve_sse.rs");

#[path = "serve_component_http.rs"]
mod component_http;
#[path = "serve_compose_http.rs"]
mod compose_http;
#[path = "continuous_batch.rs"]
pub mod continuous_batch;
#[path = "openai_serve_ext.rs"]
pub(crate) mod ext;
#[path = "serve_hotswap_http.rs"]
mod hotswap_http;
pub(crate) use hotswap_http::LiveSnapshotPayload;
#[path = "serve_identity.rs"]
pub(crate) mod identity;
#[path = "serve_route_admission.rs"]
mod route_admission;
#[path = "serve_anthropic_http.rs"]
mod serve_anthropic_http;
#[path = "serve_candidate_parse.rs"]
mod serve_candidate_parse;
#[path = "serve_decisions_http.rs"]
pub(crate) mod serve_decisions_http;
#[path = "serve_decisions_window.rs"]
mod serve_decisions_window;
#[path = "serve_forecasts_http.rs"]
mod serve_forecasts_http;
#[path = "serve_forecasts_v3.rs"]
mod serve_forecasts_v3;
#[path = "serve_realtime_bridge.rs"]
mod serve_realtime_bridge;
#[path = "serve_security.rs"]
mod serve_security;
#[path = "serve_voice_ext.rs"]
mod serve_voice_ext;

pub(crate) struct ServerState {
    model_id: String,
    model_path: Option<PathBuf>,
    pub(crate) execution_config: tensvode_engine_sdk::RequestedExecutionConfig,
    hotswap: hotswap_http::LiveHotSwapRuntime,
    compose_hotswap: compose_http::LiveComposeHotSwap,
    component_jobs: component_http::ComponentJobStore,
    pub(crate) quant_control: crate::quant_control_http::LiveQuantControlPlane,
    request_counter: AtomicU64,
    batcher: ext::Qwen4ServeBatcher,
    pd: ext::PdRuntimeTracker,
    pub(crate) realtime: Arc<serve_realtime_bridge::ServeRealtimeRuntime>,
    pub(crate) decisions: serve_decisions_http::LiveDecisionRuntime,
}

impl ServerState {
    pub(super) fn batch_scheduler(&self) -> &Arc<continuous_batch::ContinuousBatchScheduler> {
        &self.compose_hotswap.batch_scheduler
    }

    pub(crate) fn native_runtime(
        &self,
    ) -> Option<Arc<crate::serve_native_http::NativeBundleRuntime>> {
        crate::serve_native_http::lookup_server_native_runtime(Arc::as_ptr(&self.realtime) as usize)
    }

    pub(crate) fn attach_native_runtime(
        &self,
        runtime: Arc<crate::serve_native_http::NativeBundleRuntime>,
    ) {
        crate::serve_native_http::register_server_native_runtime(
            Arc::as_ptr(&self.realtime) as usize,
            runtime,
        );
    }

    pub(crate) fn score_mounted_jev_options(
        &self,
        question_prompt: &str,
        instructions_text: &str,
        option_descriptions: &[String],
    ) -> CoreResult<Vec<f32>> {
        let snap = self.active_payload();
        let (head, _, src) = snap.decision_lease.require_mounted_head()?;
        let (hidden, _) = serve_decisions_http::extract_single_pass_hidden(
            &snap.backend,
            question_prompt,
            head.hidden_dim,
            src,
        )?;
        let mut embs = Vec::with_capacity(option_descriptions.len());
        for desc in option_descriptions {
            let tag = format!("{instructions_text}::{desc}");
            embs.push(tensvode_model_head::deterministic_action_embedding(
                &tag,
                head.action_dim,
            ));
        }
        let (raw, _) = head.score_candidates_raw(&hidden, &embs)?;
        Ok(
            tensvode_model_head::calibrate_once(&raw, head.calibration_temp)?
                .as_slice()
                .to_vec(),
        )
    }

    #[cfg(test)]
    pub(super) fn with_batch_scheduler(
        mut self,
        scheduler: Arc<continuous_batch::ContinuousBatchScheduler>,
    ) -> Self {
        self.compose_hotswap.batch_scheduler = scheduler;
        self
    }
}

impl Drop for ServerState {
    fn drop(&mut self) {
        crate::serve_native_http::unregister_server_native_runtime(
            Arc::as_ptr(&self.realtime) as usize
        );
    }
}

fn extract_shared_prefix(
    backend: &ServeBackend,
    state_model_id: &str,
    request_model: Option<&str>,
    messages: &[ChatMessage],
    tools: &[JsonValue],
    enable_thinking: Option<bool>,
) -> String {
    serve_voice_ext::extract_rendered_shared_prefix(
        backend,
        state_model_id,
        request_model,
        messages,
        tools,
        enable_thinking,
    )
}

struct HttpRequest {
    method: String,
    path: String,
    query: Option<String>,
    version: String,
    headers: HashMap<String, String>,
    duplicate_host: bool,
    body: Vec<u8>,
    /// Unread bytes already buffered inside the HTTP header `BufReader` (forwarded to WebSocket
    /// upgrade handlers so pipelined/coalesced client frames are never lost).
    leftover: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, (u16, &'static str)> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    if reader
        .read_line(&mut request_line)
        .map_err(|_| (400, "failed to read request line"))?
        == 0
    {
        return Err((400, "empty HTTP request"));
    }
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or((400, "missing HTTP method"))?
        .to_string();
    let raw_target = parts.next().ok_or((400, "missing HTTP path"))?;
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q.to_string())),
        None => (raw_target.to_string(), None),
    };
    let version = parts.next().unwrap_or("HTTP/1.1").to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut duplicate_host = false;
    let mut header_bytes = request_line.len();
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|_| (400, "failed to read header"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes = header_bytes.saturating_add(n);
        if header_bytes > MAX_HTTP_HEADER_BYTES || headers.len() >= MAX_HTTP_HEADERS {
            return Err((431, "request header fields too large"));
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            if key == "host" && headers.contains_key("host") {
                duplicate_host = true;
            }
            headers.insert(key, v.trim().to_string());
        }
    }

    let max_body = max_http_body_bytes();
    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let body = if is_chunked {
        read_chunked_body(&mut reader, max_body)?
    } else if let Some(len_str) = headers.get("content-length") {
        let len = len_str
            .parse::<usize>()
            .map_err(|_| (400, "invalid Content-Length"))?;
        if len > max_body {
            return Err((413, "request body too large"));
        }
        let mut buf = vec![0_u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|_| (400, "truncated request body"))?;
        buf
    } else {
        Vec::new()
    };
    let leftover = if !is_chunked && !headers.contains_key("content-length") {
        reader.buffer().to_vec()
    } else {
        Vec::new()
    };
    Ok(HttpRequest {
        method,
        path,
        query,
        version,
        headers,
        duplicate_host,
        body,
        leftover,
    })
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    max_body: usize,
) -> Result<Vec<u8>, (u16, &'static str)> {
    let mut body = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader
            .read_line(&mut size_line)
            .map_err(|_| (400, "failed to read chunk size"))?
            == 0
        {
            return Err((400, "unexpected EOF in chunked body"));
        }
        let hex = size_line
            .trim()
            .split_once(';')
            .map_or(size_line.trim(), |(h, _)| h.trim());
        let chunk_len = usize::from_str_radix(hex, 16).map_err(|_| (400, "invalid chunk hex"))?;
        if chunk_len == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        if body.len().saturating_add(chunk_len) > max_body {
            return Err((413, "chunked request body too large"));
        }
        let start = body.len();
        body.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut body[start..])
            .map_err(|_| (400, "truncated chunk data"))?;
        let mut crlf = [0_u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|_| (400, "missing chunk CRLF"))?;
    }
    Ok(body)
}

pub(crate) fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) {
    let cors = serve_security::format_active_cors_headers();
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{cors}Cache-Control: no-cache\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

pub(crate) fn write_json_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    msg: &str,
    err_type: &str,
) {
    let mut out = String::from("{\"error\":{\"message\":");
    write_json_string(&mut out, msg);
    out.push_str(",\"type\":");
    write_json_string(&mut out, err_type);
    out.push_str("}}");
    write_http_response(stream, status, reason, "application/json", out.as_bytes());
}

fn handle_connection(
    mut stream: TcpStream,
    state: Arc<ServerState>,
    security: &serve_security::ServeSecurityConfig,
    started_at: Instant,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));

    // Same-port raw binary TCP (`tv-tcp/v1`) auto-detection via 2-byte `b"TV"` magic peek.
    if tensvode_server_ws::is_raw_binary_tcp_stream(&stream) {
        serve_realtime_bridge::handle_binary_tcp(stream, state, security);
        return;
    }

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err((code, msg)) => {
            let reason = match code {
                413 => "Payload Too Large",
                431 => "Request Header Fields Too Large",
                _ => "Bad Request",
            };
            write_json_error(&mut stream, code, reason, msg, "invalid_request_error");
            let _ = stream.shutdown(std::net::Shutdown::Write);
            // Bounded lingering drain (RFC 7230 section 6.6) so clients still flushing an
            // oversized body over loopback receive HTTP 413 cleanly instead of a TCP RST, while
            // never allocating heap memory or blocking longer than 200 ms.
            if code == 413 {
                let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
                let deadline = Instant::now() + Duration::from_millis(200);
                let mut sink = [0_u8; 16 * 1024];
                while Instant::now() < deadline {
                    match stream.read(&mut sink) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                }
            }
            return;
        }
    };

    if !security.is_host_allowed(
        &req.version,
        req.headers.get("host").map(String::as_str),
        req.duplicate_host,
    ) {
        serve_security::write_dns_rebinding_error(&mut stream);
        return;
    }

    let matched_cors = security.matched_cors_origin(req.headers.get("origin").map(String::as_str));
    let _cors_guard = serve_security::CorsHeaderGuard::enter(matched_cors);
    let rt_health = state.realtime.health_snapshot();
    let _rt_hdr_guard = serve_security::RealtimeHeaderGuard::enter(
        rt_health.tcp_ws_ready,
        rt_health.quic_udp_ready,
    );

    if req.method == "OPTIONS" {
        serve_security::handle_options_preflight(&mut stream);
        return;
    }

    if !security.is_authorized(req.method.as_str(), req.path.as_str(), &req.headers) {
        serve_security::write_auth_error(&mut stream, req.path.as_str());
        return;
    }

    // Same-port RFC 6455 WebSocket upgrade on `GET /v1/realtime` (honoring DNS-rebinding & Bearer auth).
    let Some(mut stream) = serve_realtime_bridge::try_handle_ws_upgrade(
        req.method.as_str(),
        req.path.as_str(),
        &req.headers,
        &req.leftover,
        stream,
        Arc::clone(&state),
    ) else {
        return;
    };

    if req.method == "GET" && req.path == "/metrics" {
        serve_security::handle_metrics(&mut stream, &state, started_at);
        return;
    }

    if crate::quant_control_http::try_handle_quant_route(
        req.method.as_str(),
        req.path.as_str(),
        req.query.as_deref(),
        &req.headers,
        &req.body,
        &mut stream,
        &state,
    ) {
        return;
    }

    if serve_anthropic_http::try_handle_anthropic_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        &state,
    ) {
        return;
    }

    if compose_http::try_handle_compose_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        &state,
    ) {
        return;
    }

    if component_http::try_handle_component_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        &state,
    ) {
        return;
    }

    if hotswap_http::try_handle_hotswap_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        &state,
    ) {
        return;
    }

    if crate::serve_native_http::try_handle_native_route(
        req.method.as_str(),
        req.path.as_str(),
        req.query.as_deref(),
        &req.headers,
        &req.body,
        &mut stream,
        &state,
    ) {
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let body = identity::format_health_json(&state);
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("GET", "/v1/models") => {
            let body = identity::format_models_json(&state);
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("GET", "/v1/tensvode/receipt") => {
            let body = state.active_payload().receipt.to_json_string();
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("GET", "/v1/tensvode/load-plan") => {
            let selected = match req.query.as_deref() {
                Some(q) if q.split('&').any(|kv| kv == "scope=active") => {
                    state.active_sd_load_plan()
                }
                Some(q) if q.split('&').any(|kv| kv == "scope=staged") => {
                    state.staged_sd_load_plan()
                }
                _ => state.last_emitted_sd_load_plan(),
            };
            match selected {
                Some(plan) => match plan.to_json_string() {
                    Ok(body) => write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        body.as_bytes(),
                    ),
                    Err(e) => write_json_error(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &e.to_string(),
                        "load_plan_error",
                    ),
                },
                None => write_json_error(
                    &mut stream,
                    422,
                    "Unprocessable Entity",
                    "built-in demo model has no on-disk model load plan; start `tv serve --model <path>`",
                    "load_plan_unavailable",
                ),
            }
        }
        ("GET", "/v1/tensvode/load-plan/active") => match state.active_sd_load_plan() {
            Some(plan) => match plan.to_json_string() {
                Ok(body) => {
                    write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())
                }
                Err(e) => write_json_error(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &e.to_string(),
                    "load_plan_error",
                ),
            },
            None => write_json_error(
                &mut stream,
                422,
                "Unprocessable Entity",
                "no active on-disk model load plan available",
                "load_plan_unavailable",
            ),
        },
        ("GET", "/v1/tensvode/load-plan/staged") => match state.staged_sd_load_plan() {
            Some(plan) => match plan.to_json_string() {
                Ok(body) => {
                    write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes())
                }
                Err(e) => write_json_error(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &e.to_string(),
                    "load_plan_error",
                ),
            },
            None => write_json_error(
                &mut stream,
                404,
                "Not Found",
                "no candidate model load plan currently staged",
                "staged_load_plan_unavailable",
            ),
        },
        ("POST", "/v1/chat/completions") => {
            serve_snapshot_lease::handle_chat_completions(stream, &state, &req.body);
        }
        ("POST", "/v1/decisions") => {
            serve_decisions_http::handle_decisions_http(&mut stream, &state, &req.body);
        }
        ("POST", "/v1/systemone") => {
            crate::serve_decisions_multiquery::handle_system_one_http(
                &mut stream,
                &state,
                &req.body,
                &req.headers,
            );
        }
        ("POST", "/v1/action-decisions") => {
            crate::serve_action_decisions_http::handle_action_decisions_http(
                &mut stream,
                &state,
                &req.body,
            );
        }
        ("POST", "/v1/forecasts") => {
            if let Some(native_rt) = state.native_runtime() {
                serve_forecasts_v3::handle_native_forecasts_compat(
                    &mut stream,
                    &native_rt,
                    &req.body,
                );
            } else {
                serve_forecasts_http::handle_forecasts_http(&mut stream, &state, &req.body);
            }
        }
        ("POST", "/v1/forecasts/rollback") => {
            serve_forecasts_v3::handle_forecasts_rollback_http(&mut stream, &state, &req.body);
        }
        ("POST", "/v1/completions") => ext::handle_completions(&mut stream, &state, &req.body),
        ("POST", "/v1/embeddings") => ext::handle_embeddings(&mut stream, &state, &req.body),
        ("POST", "/v1/responses") => ext::handle_responses(&mut stream, &state, &req.body),
        ("GET", "/v1/pd/status") => ext::handle_pd_status(&mut stream, &state),
        ("POST", "/v1/pd/handoff") => ext::handle_pd_handoff(&mut stream, &state, &req.body),
        ("POST", "/v1/multimodal/encode") => ext::handle_multimodal_encode(&mut stream, &req.body),
        _ => write_json_error(
            &mut stream,
            404,
            "Not Found",
            "not found",
            "invalid_request_error",
        ),
    }
}

struct ActiveConnGuard(Arc<AtomicUsize>);

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
pub(crate) fn serve_on_listener(
    listener: &TcpListener,
    state: Arc<ServerState>,
    max_requests: Option<usize>,
) -> CoreResult<usize> {
    let bind_port = listener.local_addr().ok().map(|a| a.port());
    let security = Arc::new(serve_security::ServeSecurityConfig {
        bind_port,
        ..serve_security::ServeSecurityConfig::default()
    });
    serve_on_listener_with_security(listener, state, security, max_requests)
}

fn serve_on_listener_with_security(
    listener: &TcpListener,
    state: Arc<ServerState>,
    security: Arc<serve_security::ServeSecurityConfig>,
    max_requests: Option<usize>,
) -> CoreResult<usize> {
    let started_at = Instant::now();
    let active = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    let mut served = 0_usize;
    for incoming in listener.incoming() {
        let mut stream = incoming.map_err(|e| CoreError::IoError(e.to_string()))?;
        let prev = active.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_CONNECTIONS {
            active.fetch_sub(1, Ordering::AcqRel);
            write_json_error(
                &mut stream,
                503,
                "Service Unavailable",
                "too many concurrent connections",
                "server_error",
            );
        } else {
            let guard = ActiveConnGuard(Arc::clone(&active));
            let st = Arc::clone(&state);
            let sec = Arc::clone(&security);
            let handle = std::thread::spawn(move || {
                let _guard = guard;
                handle_connection(stream, st, &sec, started_at);
            });
            if max_requests.is_some() {
                handles.push(handle);
            }
        }
        served += 1;
        if max_requests.is_some_and(|limit| served >= limit) {
            break;
        }
    }
    for handle in handles {
        let _ = handle.join();
    }
    Ok(served)
}

pub use ext::{PdServeRole, ServePdOptions};
pub use identity::ServeRuntimeOptions;
pub use serve_security::{
    ServeAccessMode, ServeSecurityConfig, constant_time_eq, generate_api_key,
};

std::thread_local! {
    static SCOPED_EXECUTION_CONFIG: std::cell::Cell<tensvode_engine_sdk::RequestedExecutionConfig> =
        std::cell::Cell::new(tensvode_engine_sdk::RequestedExecutionConfig::default());
}

/// Returns the thread-scoped [`tensvode_engine_sdk::RequestedExecutionConfig`] (defaulting to
/// `Auto` / ordinal `0` / `Resident`).
#[must_use]
pub fn current_scoped_execution_config() -> tensvode_engine_sdk::RequestedExecutionConfig {
    SCOPED_EXECUTION_CONFIG.with(std::cell::Cell::get)
}

/// Executes `f` under an explicit scoped [`tensvode_engine_sdk::RequestedExecutionConfig`],
/// restoring the prior thread-local value even on early error return.
pub fn with_scoped_execution_config<T>(
    cfg: tensvode_engine_sdk::RequestedExecutionConfig,
    f: impl FnOnce() -> CoreResult<T>,
) -> CoreResult<T> {
    struct RestoreGuard(tensvode_engine_sdk::RequestedExecutionConfig);
    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            SCOPED_EXECUTION_CONFIG.with(|c| c.set(self.0));
        }
    }
    let prev = SCOPED_EXECUTION_CONFIG.with(|c| c.replace(cfg));
    let _guard = RestoreGuard(prev);
    f()
}

impl ServeRuntimeOptions {
    /// Starts `tv serve` enforcing an explicit [`tensvode_engine_sdk::RequestedExecutionConfig`] (`D14`).
    pub fn run_with_execution(
        self,
        model_dir: Option<&Path>,
        host: &str,
        port: u16,
        execution_config: tensvode_engine_sdk::RequestedExecutionConfig,
    ) -> CoreResult<String> {
        run_cli_serve_with_runtime_and_execution(model_dir, host, port, self, execution_config)
    }
}

/// Starts the OpenAI-compatible HTTP/1.1 server on `http://{host}:{port}` with one resident
/// model engine across all requests for automatic multi-turn prefix cache reuse.
pub fn run_cli_serve_with_options(
    model_dir: Option<&Path>,
    host: &str,
    port: u16,
) -> CoreResult<String> {
    run_cli_serve_with_pd(model_dir, host, port, ServePdOptions::default())
}

/// Same as [`run_cli_serve_with_options`] with optional disaggregated P/D TCP wire options.
pub fn run_cli_serve_with_pd(
    model_dir: Option<&Path>,
    host: &str,
    port: u16,
    pd_opts: ServePdOptions,
) -> CoreResult<String> {
    run_cli_serve_with_runtime(
        model_dir,
        host,
        port,
        ServeRuntimeOptions {
            pd: pd_opts,
            ..ServeRuntimeOptions::default()
        },
    )
}

/// Starts the OpenAI-compatible HTTP/1.1 server with full J1/J3 runtime options (strict real-model
/// enforcement, verified LoRA adapter loading, and cryptographic identity receipts).
pub fn run_cli_serve_with_runtime(
    model_dir: Option<&Path>,
    host: &str,
    port: u16,
    opts: ServeRuntimeOptions,
) -> CoreResult<String> {
    let cfg = current_scoped_execution_config();
    run_cli_serve_with_runtime_and_execution(model_dir, host, port, opts, cfg)
}

/// Starts the OpenAI-compatible HTTP/1.1 server enforcing an explicit
/// [`tensvode_engine_sdk::RequestedExecutionConfig`] (`--backend`, `--device`, `--execution`)
/// fail-closed without silent CPU fallback (`D14`).
pub fn run_cli_serve_with_runtime_and_execution(
    model_dir: Option<&Path>,
    host: &str,
    port: u16,
    opts: ServeRuntimeOptions,
    execution_config: tensvode_engine_sdk::RequestedExecutionConfig,
) -> CoreResult<String> {
    if host.trim().is_empty() {
        return Err(CoreError::Config("expected non-empty --host value"));
    }
    crate::validate_requested_execution_config(&execution_config)?;
    opts.realtime.validate()?;
    #[cfg(not(feature = "quic"))]
    if opts.realtime.enable_quic || opts.realtime.enable_webtransport {
        return Err(CoreError::realtime(
            tensvode_core_error::RealtimeErrorCode::QuicFeatureDisabled,
            "tv serve",
            "QUIC/WebTransport requested but binary was compiled without `--features quic`",
        ));
    }
    with_scoped_execution_config(execution_config, || {
        let native_dir = opts.native_bundle_path.as_deref().or_else(|| {
            model_dir.filter(|p| {
                p.join("native.json").is_file() || p.join("native_generations.json").is_file()
            })
        });
        let t_load = Instant::now();
        let (native_rt_opt, (model_id, backend, receipt)) = if let Some(nb_dir) = native_dir {
            let nrt =
                crate::serve_native_http::NativeBundleRuntime::open(nb_dir, execution_config)?;
            let triple = identity::build_native_serve_identity(&nrt, nb_dir, &opts)?;
            (Some(nrt), triple)
        } else {
            let triple = identity::load_serve_backend_and_receipt(model_dir, &opts)?;
            if model_dir.is_some() {
                crate::verify_loaded_backend_matches_policy(
                    triple.1.backend_label(),
                    &execution_config,
                )?;
            }
            (None, triple)
        };
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let listener = TcpListener::bind((host, port))
            .map_err(|e| CoreError::IoError(format!("failed to bind {host}:{port}: {e}")))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let security = Arc::new(serve_security::ServeSecurityConfig::from_runtime_options(
            host,
            local_addr.port(),
            &opts,
        )?);
        eprintln!(
            "{}",
            identity::format_startup_banner(local_addr, &receipt, load_ms)
        );
        if security.api_key_auto_generated {
            if let Some(ref key) = security.api_key {
                eprintln!(
                    "tensvode LAN access enabled | generated 128-bit API key (Authorization: Bearer / x-api-key): {key}"
                );
            }
        }

        let pd = ext::PdRuntimeTracker::from_options(&opts.pd)?;
        let state = Arc::new(ServerState::try_new_state_with_jev(
            model_id,
            model_dir.map(Path::to_path_buf),
            backend,
            receipt,
            pd,
            opts.jev_head_path.as_deref(),
            opts.effective_allow_builtin_jev(),
        )?);
        if let Some(nrt) = native_rt_opt {
            state.attach_native_runtime(nrt);
        }
        state
            .realtime
            .configure(local_addr.port(), &opts.realtime)?;
        #[cfg(feature = "quic")]
        let _quic_handle = serve_realtime_bridge::start_quic_if_enabled(
            host,
            local_addr.port(),
            &opts,
            &security,
            Arc::clone(&state),
        )?;
        #[cfg(feature = "quic")]
        if let Some(ref qh) = _quic_handle {
            eprintln!(
                "tensvode QUIC/WebTransport listening on udp://{} | webtransport={} | cert_der_sha256={}",
                qh.local_addr(),
                opts.realtime.enable_webtransport,
                qh.cert_der_sha256()
            );
        }
        let served = serve_on_listener_with_security(&listener, state, security, None)?;
        Ok(format!("served_requests={served}"))
    })
}

/// Serves an exact number of HTTP requests on a pre-bound loopback `TcpListener` backed by an
/// already-verified [`tensvode_engine_sdk::TvqPackRuntimeEngine`] (preventing duplicate multi-GiB
/// weight allocations on 32 GB Apple Silicon hosts during live integration tests).
pub fn serve_tvqpack_on_listener_bounded(
    listener: &TcpListener,
    engine: tensvode_engine_sdk::TvqPackRuntimeEngine,
    model_id: &str,
    jev_head_override: Option<&Path>,
    max_requests: usize,
) -> CoreResult<usize> {
    let bind_port = listener.local_addr().ok().map(|a| a.port());
    let security = Arc::new(serve_security::ServeSecurityConfig {
        bind_port,
        ..serve_security::ServeSecurityConfig::default()
    });
    let receipt = engine.identity_receipt(model_id, Some("live-tvqpack-bounded"));
    let pd = ext::PdRuntimeTracker::from_options(&ServePdOptions::default())?;
    let state = Arc::new(ServerState::try_new_state_with_jev(
        model_id.to_string(),
        None,
        ServeBackend::TvqPack(Box::new(engine)),
        receipt,
        pd,
        jev_head_override,
        false,
    )?);
    serve_on_listener_with_security(listener, state, security, Some(max_requests))
}

/// Serves an exact number of HTTP requests on a pre-bound loopback `TcpListener` for a real
/// on-disk model directory (`HF SafeTensors`, `GGUF`, or `TVQPACK`) with full hot-swap,
/// rollback, and `sd.model-load-plan/1` lifecycle support.
pub fn serve_model_dir_on_listener_bounded(
    listener: &TcpListener,
    model_dir: &Path,
    opts: ServeRuntimeOptions,
    max_requests: usize,
) -> CoreResult<usize> {
    serve_model_dir_on_listener_bounded_with_execution(
        listener,
        model_dir,
        opts,
        current_scoped_execution_config(),
        max_requests,
    )
}

/// Same as [`serve_model_dir_on_listener_bounded`] with an explicit
/// [`tensvode_engine_sdk::RequestedExecutionConfig`] (`D14`).
pub fn serve_model_dir_on_listener_bounded_with_execution(
    listener: &TcpListener,
    model_dir: &Path,
    opts: ServeRuntimeOptions,
    execution_config: tensvode_engine_sdk::RequestedExecutionConfig,
    max_requests: usize,
) -> CoreResult<usize> {
    crate::validate_requested_execution_config(&execution_config)?;
    with_scoped_execution_config(execution_config, || {
        let bind_port = listener.local_addr().ok().map(|a| a.port());
        let security = Arc::new(serve_security::ServeSecurityConfig {
            bind_port,
            access: opts.access,
            api_key: opts.api_key.clone(),
            cors_origin: opts.cors_origin.clone(),
            ..serve_security::ServeSecurityConfig::default()
        });
        let (model_id, backend, receipt) =
            identity::load_serve_backend_and_receipt(Some(model_dir), &opts)?;
        crate::verify_loaded_backend_matches_policy(backend.backend_label(), &execution_config)?;
        let pd = ext::PdRuntimeTracker::from_options(&opts.pd)?;
        let state = Arc::new(ServerState::try_new_state_with_jev(
            model_id,
            Some(model_dir.to_path_buf()),
            backend,
            receipt,
            pd,
            opts.jev_head_path.as_deref(),
            opts.effective_allow_builtin_jev(),
        )?);
        serve_on_listener_with_security(listener, state, security, Some(max_requests))
    })
}

/// Serves an exact number of HTTP requests on a pre-bound loopback `TcpListener` backed by a
/// single-load `tv-native-composite/v1` release directory or release root (`D21`, `C09`).
pub fn serve_native_bundle_on_listener_bounded(
    listener: &TcpListener,
    bundle_dir: &Path,
    opts: ServeRuntimeOptions,
    max_requests: usize,
) -> CoreResult<usize> {
    let exec_cfg = current_scoped_execution_config();
    crate::validate_requested_execution_config(&exec_cfg)?;
    let nrt = crate::serve_native_http::NativeBundleRuntime::open(bundle_dir, exec_cfg)?;
    let (model_id, backend, rcpt) = identity::build_native_serve_identity(&nrt, bundle_dir, &opts)?;
    let bind_port = listener.local_addr().ok().map(|a| a.port());
    let security = Arc::new(serve_security::ServeSecurityConfig {
        bind_port,
        access: opts.access,
        api_key: opts.api_key.clone(),
        cors_origin: opts.cors_origin.clone(),
        ..serve_security::ServeSecurityConfig::default()
    });
    let pd = ext::PdRuntimeTracker::from_options(&opts.pd)?;
    let state = Arc::new(ServerState::try_new_state_with_jev(
        model_id, None, backend, rcpt, pd, None, false,
    )?);
    state.attach_native_runtime(nrt);
    serve_on_listener_with_security(listener, state, security, Some(max_requests))
}

#[cfg(test)]
#[path = "openai_serve_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "openai_serve_tv25_tests.rs"]
mod tv25_tests;

#[cfg(test)]
#[path = "openai_serve_voice_tests.rs"]
mod voice_tests;

#[cfg(test)]
#[path = "serve_anthropic_security_tests.rs"]
mod anthropic_security_tests;

#[cfg(test)]
#[path = "serve_fused_tvqpack_tests.rs"]
mod fused_tvqpack_tests;
