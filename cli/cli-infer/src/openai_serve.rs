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
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_sdk::{
    Gemma4GgufEngine, Inkling2GgufEngine, Qwen4ExpGgufEngine, Qwen4GenerateOptions,
};
use tensvode_runtime_request::{GenerateRequest, LengthOverflowPolicy};

const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 128;
const MAX_CONCURRENT_CONNECTIONS: usize = 64;

// --- Minimal Pure-Rust Recursive-Descent JSON Parser & Serializer ---

#[path = "openai_serve_json.rs"]
mod openai_serve_json;
use openai_serve_json::parse_tool_call_json;
pub use openai_serve_json::{JsonValue, ParsedAssistantOutput, parse_json, write_json_string};
pub use serve_voice_ext::{
    extract_gemma4_shared_prefix, is_gemma4_model_id_or_hint, render_gemma4_chat_prompt,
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
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub json_grammar: bool,
    pub json_schema: Option<String>,
    pub stream: bool,
    pub stop: Vec<String>,
    pub enable_thinking: Option<bool>,
    pub tensvode_isolation_domain: Option<String>,
    pub priority: i32,
    pub queue_timeout_ms: Option<u64>,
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
    let max_tokens = root
        .get("max_tokens")
        .or_else(|| root.get("max_completion_tokens"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(32768)
        .max(1);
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

    Ok(ChatCompletionRequest {
        model,
        messages,
        image_urls,
        tools,
        max_tokens,
        temperature,
        top_p,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        json_grammar,
        json_schema,
        stream,
        stop,
        enable_thinking,
        tensvode_isolation_domain,
        priority,
        queue_timeout_ms,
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
            "system" => "<|message_system|>",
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
    out.push_str("},\"finish_reason\":");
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

#[cfg(test)]
type MockBackendFn =
    Box<dyn Fn(&str, usize, f32) -> CoreResult<BackendGenerateOutput> + Send + Sync>;

#[cfg(test)]
type MockBackendOptsFn = Box<
    dyn Fn(&str, &Qwen4GenerateOptions, IsolationDomainId) -> CoreResult<BackendGenerateOutput>
        + Send
        + Sync,
>;

#[cfg(test)]
#[allow(clippy::type_complexity)]
type MockBackendStreamFn = Box<
    dyn Fn(
            &str,
            &Qwen4GenerateOptions,
            IsolationDomainId,
            Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
        ) -> CoreResult<BackendGenerateOutput>
        + Send
        + Sync,
>;

enum ServeBackend {
    Gemma4(Box<Gemma4GgufEngine>),
    Qwen4(Box<Qwen4ExpGgufEngine>),
    Inkling2(Box<Inkling2GgufEngine>),
    Tier0(Box<TensvodeEngine>),
    #[cfg(test)]
    Mock(MockBackendFn),
    #[cfg(test)]
    MockWithOpts(MockBackendOptsFn),
    #[cfg(test)]
    MockStreaming(MockBackendStreamFn),
}

impl ServeBackend {
    /// Counts prompt tokens for KV admission control (`TV-25`) and `/v1/messages/count_tokens`.
    /// Uses the loaded model's exact embedded tokenizer when available, falling back to the
    /// conservative upper bound `prompt.len().max(1)` (exact for Tier0 byte-level tokenization).
    pub(super) fn count_prompt_tokens(&self, prompt: &str) -> usize {
        let exact = match self {
            Self::Gemma4(engine) => engine.count_prompt_tokens(prompt),
            Self::Qwen4(engine) => engine.count_prompt_tokens(prompt),
            Self::Inkling2(engine) => engine.count_prompt_tokens(prompt),
            _ => None,
        };
        continuous_batch::count_prompt_tokens_with(prompt, Some(|_: &str| exact))
    }

    fn backend_label(&self) -> &'static str {
        match self {
            Self::Gemma4(engine) => {
                if engine.is_resident_gpu_active() {
                    "metal-gemma4"
                } else {
                    "cpu-gemma4"
                }
            }
            Self::Qwen4(engine) => match engine.resident_backend_kind() {
                Some(kind) => kind.qwen4_serve_label(),
                None => "cpu-qwen4",
            },
            Self::Inkling2(engine) => match engine.resident_backend_kind() {
                Some(kind) => kind.inkling2_serve_label(),
                None => "cpu-inkling2",
            },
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

    fn context_length(&self) -> usize {
        match self {
            Self::Gemma4(engine) => engine.effective_max_seq_len(),
            Self::Inkling2(engine) => engine.max_context_length(),
            Self::Qwen4(engine) => engine.effective_max_seq_len(),
            Self::Tier0(engine) => ext::resolve_tier0_context_length(engine.has_resident_session()),
            #[cfg(test)]
            Self::Mock(_) | Self::MockWithOpts(_) | Self::MockStreaming(_) => 32_768,
        }
    }

    fn generate_with_domain(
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
    fn generate_with_callback(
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
    fn generate_with_callback_and_domain(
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
    fn generate_with_callback_and_hints(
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
                            engine.generate_with_images_fallible(
                                prompt,
                                images,
                                None,
                                ink_opts.max_tokens,
                                &ink_opts.stop_sequences,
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
                            engine.generate_greedy_with_images(
                                prompt,
                                images,
                                None,
                                ink_opts.max_tokens,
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

include!("openai_serve_sse.rs");

#[path = "serve_component_http.rs"]
mod component_http;
#[path = "serve_compose_http.rs"]
mod compose_http;
#[path = "continuous_batch.rs"]
pub mod continuous_batch;
#[path = "openai_serve_ext.rs"]
mod ext;
#[path = "serve_hotswap_http.rs"]
mod hotswap_http;
#[path = "serve_identity.rs"]
mod identity;
#[path = "serve_route_admission.rs"]
mod route_admission;
#[path = "serve_anthropic_http.rs"]
mod serve_anthropic_http;
#[path = "serve_security.rs"]
mod serve_security;
#[path = "serve_voice_ext.rs"]
mod serve_voice_ext;

struct ServerState {
    model_id: String,
    model_path: Option<PathBuf>,
    hotswap: hotswap_http::LiveHotSwapRuntime,
    compose_hotswap: compose_http::LiveComposeHotSwap,
    component_jobs: component_http::ComponentJobStore,
    request_counter: AtomicU64,
    batcher: ext::Qwen4ServeBatcher,
    pd: ext::PdRuntimeTracker,
}

impl ServerState {
    pub(super) fn batch_scheduler(&self) -> &Arc<continuous_batch::ContinuousBatchScheduler> {
        &self.compose_hotswap.batch_scheduler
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
    version: String,
    headers: HashMap<String, String>,
    duplicate_host: bool,
    body: Vec<u8>,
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
    let path = raw_target
        .split_once('?')
        .map_or(raw_target, |(p, _)| p)
        .to_string();
    let version = parts.next().unwrap_or("HTTP/1.1").to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut duplicate_host = false;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|_| (400, "failed to read header"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            if key == "host" && headers.contains_key("host") {
                duplicate_host = true;
            }
            headers.insert(key, v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len_str) = headers.get("content-length") {
        let len = len_str
            .parse::<usize>()
            .map_err(|_| (400, "invalid Content-Length"))?;
        if len > MAX_HTTP_BODY_BYTES {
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
    Ok(HttpRequest {
        method,
        path,
        version,
        headers,
        duplicate_host,
        body,
    })
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, (u16, &'static str)> {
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
        if body.len().saturating_add(chunk_len) > MAX_HTTP_BODY_BYTES {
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

fn write_http_response(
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

fn write_json_error(stream: &mut TcpStream, status: u16, reason: &str, msg: &str, err_type: &str) {
    let mut out = String::from("{\"error\":{\"message\":");
    write_json_string(&mut out, msg);
    out.push_str(",\"type\":");
    write_json_string(&mut out, err_type);
    out.push_str("}}");
    write_http_response(stream, status, reason, "application/json", out.as_bytes());
}

fn handle_connection(
    mut stream: TcpStream,
    state: &ServerState,
    security: &serve_security::ServeSecurityConfig,
    started_at: Instant,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err((code, msg)) => {
            let reason = if code == 413 {
                "Payload Too Large"
            } else {
                "Bad Request"
            };
            write_json_error(&mut stream, code, reason, msg, "invalid_request_error");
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

    if req.method == "OPTIONS" {
        serve_security::handle_options_preflight(&mut stream);
        return;
    }

    if !security.is_authorized(req.method.as_str(), req.path.as_str(), &req.headers) {
        serve_security::write_auth_error(&mut stream, req.path.as_str());
        return;
    }

    if req.method == "GET" && req.path == "/metrics" {
        serve_security::handle_metrics(&mut stream, state, started_at);
        return;
    }

    if serve_anthropic_http::try_handle_anthropic_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        state,
    ) {
        return;
    }

    if compose_http::try_handle_compose_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        state,
    ) {
        return;
    }

    if component_http::try_handle_component_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        state,
    ) {
        return;
    }

    if hotswap_http::try_handle_hotswap_route(
        req.method.as_str(),
        req.path.as_str(),
        &req.body,
        &mut stream,
        state,
    ) {
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let body = identity::format_health_json(state);
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("GET", "/v1/models") => {
            let body = identity::format_models_json(state);
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("GET", "/v1/tensvode/receipt") => {
            let body = state.active_payload().receipt.to_json_string();
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("POST", "/v1/chat/completions") => {
            let request_arrival = Instant::now();
            let Ok(body_str) = std::str::from_utf8(&req.body) else {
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
            let use_gemma4 = serve_voice_ext::should_use_gemma4_template(
                &snap.backend,
                &state.model_id,
                chat_req.model.as_deref(),
            );
            let prompt = match &snap.backend {
                ServeBackend::Inkling2(_) => {
                    ext::render_inkling2_chat_prompt_with_tools(&chat_req.messages, &chat_req.tools)
                }
                _ if use_gemma4 => serve_voice_ext::render_gemma4_chat_prompt(
                    &chat_req.messages,
                    &chat_req.tools,
                    chat_req.enable_thinking,
                ),
                _ => ext::apply_enable_thinking(
                    render_qwen4_chat_prompt(&chat_req.messages, &chat_req.tools),
                    chat_req.enable_thinking,
                ),
            };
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
            let cache_ctx_digest = state.qwen4_cache_context_digest(&snap, &compose_prov);
            let mut gen_opts = chat_req.to_qwen4_options_with_isolation(
                compose_prov.isolation_domain_id,
                cache_ctx_digest,
            );
            if use_gemma4 {
                serve_voice_ext::ensure_gemma4_stop_sequences(&mut gen_opts.stop_sequences);
            }
            let exec_hints = serve_voice_ext::ServeExecutionHints {
                shared_prefix_hint: (!rendered_shared_prefix.is_empty())
                    .then_some(rendered_shared_prefix),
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
                serve_voice_ext::apply_execution_hints_to_qwen4_opts(
                    &mut stream_gen_opts,
                    &stream_hints,
                );
                let hb_stop = Arc::new(AtomicBool::new(false));
                let hb_handle = stream.try_clone().ok().map(|mut hb_stream| {
                    let stop_flag = Arc::clone(&hb_stop);
                    let hb_cancel = Arc::clone(&cancel_flag);
                    let hb_cancel_tok = cancel_token.clone();
                    std::thread::spawn(move || {
                        while !stop_flag.load(Ordering::Acquire)
                            && !hb_cancel.load(Ordering::Acquire)
                        {
                            for _ in 0..1000 {
                                if stop_flag.load(Ordering::Acquire)
                                    || hb_cancel.load(Ordering::Acquire)
                                {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(5));
                            }
                            if stop_flag.load(Ordering::Acquire)
                                || hb_cancel.load(Ordering::Acquire)
                            {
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
                let gen_res = snap.backend.generate_with_callback_and_hints(
                    &prompt,
                    &chat_req.image_urls,
                    &stream_gen_opts,
                    req_seq,
                    compose_prov.isolation_domain_id,
                    &stream_hints,
                    Some(&mut on_delta),
                );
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
            } else {
                let metrics = match state.generate_batched_or_single_on_snap(
                    &snap,
                    &prompt,
                    &chat_req.image_urls,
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
                let mut json = format_chat_completion_json(
                    &completion_id,
                    created,
                    model_name,
                    &parsed,
                    &metrics,
                );
                if json.ends_with('}') {
                    json.pop();
                    compose_prov.append_json_field(&mut json);
                    json.push('}');
                }
                write_http_response(&mut stream, 200, "OK", "application/json", json.as_bytes());
            }
        }
        ("POST", "/v1/completions") => ext::handle_completions(&mut stream, state, &req.body),
        ("POST", "/v1/embeddings") => ext::handle_embeddings(&mut stream, state, &req.body),
        ("POST", "/v1/responses") => ext::handle_responses(&mut stream, state, &req.body),
        ("GET", "/v1/pd/status") => ext::handle_pd_status(&mut stream, state),
        ("POST", "/v1/pd/handoff") => ext::handle_pd_handoff(&mut stream, state, &req.body),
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
fn serve_on_listener(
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
                handle_connection(stream, &st, &sec, started_at);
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
    if host.trim().is_empty() {
        return Err(CoreError::Config("expected non-empty --host value"));
    }
    let t_load = Instant::now();
    let (model_id, backend, receipt) = identity::load_serve_backend_and_receipt(model_dir, &opts)?;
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
    let state = Arc::new(ServerState::new_state(
        model_id,
        model_dir.map(Path::to_path_buf),
        backend,
        receipt,
        pd,
    ));
    let served = serve_on_listener_with_security(&listener, state, security, None)?;
    Ok(format!("served_requests={served}"))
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
