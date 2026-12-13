//! Pure-Rust OpenAI-compatible HTTP/1.1 inference server (`tv serve`).
//!
//! Keeps one resident `Qwen4ExpGgufEngine` (or fallback `TensvodeEngine`) across
//! requests so multi-turn coding-agent conversations reuse the GPU prefix cache.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_core::{CancellationToken, TensvodeEngine};
use tensvode_engine_sdk::{
    Inkling2GgufEngine, Qwen4ExpGgufEngine, Qwen4GenerateOptions, create_tier0_engine,
    is_inkling2_loop_gguf, is_qwen4exp_gguf, load_local_model_engine,
};
use tensvode_runtime_request::{GenerateRequest, LengthOverflowPolicy};

const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 128;
const MAX_CONCURRENT_CONNECTIONS: usize = 64;

// --- Minimal Pure-Rust Recursive-Descent JSON Parser & Serializer ---

/// Order-preserving JSON value for OpenAI request parsing and deterministic tool rendering.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64()
            .filter(|n| n.is_finite() && *n >= 0.0 && *n <= (usize::MAX as f64))
            .map(|n| n as usize)
    }
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(e) => e.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut s = String::new();
        self.write_json(&mut s);
        s
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) if !n.is_finite() => out.push_str("null"),
            Self::Number(n)
                if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) =>
            {
                let _ = write!(out, "{}", *n as i64);
            }
            Self::Number(n) => {
                let _ = write!(out, "{n}");
            }
            Self::String(s) => write_json_string(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_string(out, k);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Appends a JSON-escaped quoted string to `out`.
pub fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parses a UTF-8 JSON document into a `JsonValue`.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing bytes at offset {}", parser.pos));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl JsonParser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("maximum JSON nesting depth exceeded".into());
        }
        self.skip_ws();
        match self
            .peek()
            .ok_or_else(|| "unexpected end of JSON".to_string())?
        {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            b => Err(format!(
                "unexpected byte `{}` at offset {}",
                b as char, self.pos
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected `:` at offset {}", self.pos));
            }
            self.pos += 1;
            entries.push((key, self.parse_value(depth)?));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(format!("expected `,` or `}}` at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected `,` or `]` at offset {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let scalar = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("missing low surrogate escape".into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate".into());
                                }
                                0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00))
                            } else {
                                u32::from(code)
                            };
                            out.push(
                                char::from_u32(scalar)
                                    .ok_or_else(|| "invalid unicode escape".to_string())?,
                            );
                        }
                        _ => return Err(format!("invalid escape `\\{}`", esc as char)),
                    }
                }
                _ => {
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| "invalid UTF-8".to_string())?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| "unterminated string".to_string())?;
                    if (ch as u32) < 0x20 {
                        return Err("unescaped control character".into());
                    }
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated \\uXXXX".to_string())?;
        let s = std::str::from_utf8(slice).map_err(|_| "invalid \\uXXXX bytes".to_string())?;
        let val = u16::from_str_radix(s, 16).map_err(|_| "invalid hex in \\uXXXX".to_string())?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number".to_string())?;
        s.parse::<f64>()
            .map(JsonValue::Number)
            .map_err(|_| format!("invalid JSON number `{s}`"))
    }
}

// --- OpenAI Chat Request & Qwen4 Chat+Tools Template Renderer ---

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
}

impl ChatCompletionRequest {
    /// Converts parsed OpenAI request parameters into `Qwen4GenerateOptions`.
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
        opts
    }
}

fn validate_json_schema_node(v: &JsonValue) -> Result<(), String> {
    if !matches!(v, JsonValue::Object(_)) {
        return Err("invalid json_schema: schema must be an object".into());
    }
    if v.get("type").is_some_and(|t| {
        !matches!(
            t.as_str(),
            Some("object" | "array" | "string" | "number" | "integer" | "boolean" | "null")
        )
    }) {
        return Err("invalid json_schema: unsupported 'type'".into());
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCallSpec>,
    pub finish_reason: &'static str,
}

/// Applies stop sequences, extracts `<think>...</think>` into `reasoning_content`,
/// and extracts `<tool_call>...</tool_call>` (or raw tool JSON fallback) into `tool_calls`.
#[must_use]
pub fn parse_assistant_output(
    raw_text: &str,
    stop_sequences: &[String],
    has_tools: bool,
    raw_finish_reason: &str,
) -> ParsedAssistantOutput {
    let mut text = raw_text.to_string();
    let mut stopped_by_seq = false;

    for marker in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(pos) = text.find(marker) {
            text.truncate(pos);
            stopped_by_seq = true;
        }
    }
    if let Some(pos) = stop_sequences
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
    {
        text.truncate(pos);
        stopped_by_seq = true;
    }

    let mut reasoning_parts = Vec::new();
    let mut without_think = String::with_capacity(text.len());
    let mut cursor = text.as_str();
    while let Some(start) = cursor.find("<think>") {
        without_think.push_str(&cursor[..start]);
        let after = &cursor[start + "<think>".len()..];
        let (chunk, next) = match after.find("</think>") {
            Some(end) => (after[..end].trim(), &after[end + "</think>".len()..]),
            None => (after.trim(), ""),
        };
        if !chunk.is_empty() {
            reasoning_parts.push(chunk.to_string());
        }
        cursor = next;
    }
    without_think.push_str(cursor);
    let reasoning_content = (!reasoning_parts.is_empty()).then(|| reasoning_parts.join("\n"));

    let mut tool_calls = Vec::new();
    let mut visible = String::with_capacity(without_think.len());
    let mut rest = without_think.as_str();
    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let _ = parse_tool_call_block(&after[..end], &mut tool_calls);
            rest = &after[end + "</tool_call>".len()..];
        } else {
            if !parse_tool_call_block(after, &mut tool_calls) {
                visible.push_str(&rest[start..]);
            }
            rest = "";
        }
    }
    visible.push_str(rest);
    let mut content = visible.trim().to_string();

    if tool_calls.is_empty() && has_tools && !content.is_empty() {
        if content.contains("<function=") {
            let kept = extract_xml_function_calls(&content, &mut tool_calls);
            if !tool_calls.is_empty() {
                content = kept.trim().to_string();
            }
        }
        if tool_calls.is_empty() && content.contains("{{{") {
            let kept = ext::extract_triple_brace_tool_calls(&content, &mut tool_calls);
            if !tool_calls.is_empty() {
                content = kept.trim().to_string();
            }
        }
        if tool_calls.is_empty() && content.contains("{\"name\":") {
            let kept = ext::extract_embedded_json_tool_calls(&content, &mut tool_calls);
            if !tool_calls.is_empty() {
                content = kept.trim().to_string();
            }
        }
        let candidate = strip_code_fence(&content);
        if tool_calls.is_empty() && candidate.starts_with('{') {
            if let Some(tc) = parse_tool_call_json(candidate, 0) {
                tool_calls.push(tc);
                content.clear();
            }
        }
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if stopped_by_seq {
        "stop"
    } else if raw_finish_reason.eq_ignore_ascii_case("length")
        || raw_finish_reason.eq_ignore_ascii_case("maxtokens")
    {
        "length"
    } else {
        "stop"
    };

    ParsedAssistantOutput {
        content,
        reasoning_content,
        tool_calls,
        finish_reason,
    }
}

fn extract_xml_function_calls(input: &str, tool_calls: &mut Vec<ToolCallSpec>) -> String {
    let mut xml_rest = input;
    let mut kept = String::new();
    while let Some(f_start) = xml_rest.find("<function=") {
        kept.push_str(&xml_rest[..f_start]);
        let after_eq = &xml_rest[f_start + "<function=".len()..];
        let Some(gt) = after_eq.find('>') else {
            kept.push_str(&xml_rest[f_start..]);
            xml_rest = "";
            break;
        };
        let fname = after_eq[..gt].trim();
        let body_start = &after_eq[gt + 1..];
        let (body, next_rest) = match body_start.find("</function>") {
            Some(end) => (&body_start[..end], &body_start[end + "</function>".len()..]),
            None => (body_start, ""),
        };
        let mut args_obj = String::from("{");
        let mut first_arg = true;
        let mut p_rest = body;
        while let Some(p_start) = p_rest.find("<parameter=") {
            let p_after = &p_rest[p_start + "<parameter=".len()..];
            let Some(pgt) = p_after.find('>') else { break };
            let pname = p_after[..pgt].trim();
            let pv_start = &p_after[pgt + 1..];
            let (pval, p_next) = match pv_start.find("</parameter>") {
                Some(pend) => (
                    pv_start[..pend].trim(),
                    &pv_start[pend + "</parameter>".len()..],
                ),
                None => (pv_start.trim(), ""),
            };
            if !first_arg {
                args_obj.push(',');
            }
            first_arg = false;
            write_json_string(&mut args_obj, pname);
            args_obj.push(':');
            if parse_json(pval).is_ok() {
                args_obj.push_str(pval);
            } else {
                write_json_string(&mut args_obj, pval);
            }
            p_rest = p_next;
        }
        args_obj.push('}');
        if !fname.is_empty() {
            tool_calls.push(ToolCallSpec {
                id: format!("call_tv_{}", tool_calls.len()),
                name: fname.to_string(),
                arguments: args_obj,
            });
        }
        xml_rest = next_rest;
    }
    kept.push_str(xml_rest);
    kept
}

fn parse_tool_call_block(body: &str, tool_calls: &mut Vec<ToolCallSpec>) -> bool {
    let trimmed = body.trim();
    if let Some(tc) = parse_tool_call_json(trimmed, tool_calls.len()) {
        tool_calls.push(tc);
        return true;
    }
    if trimmed.contains("<function=") {
        let before = tool_calls.len();
        let _ = extract_xml_function_calls(trimmed, tool_calls);
        return tool_calls.len() > before;
    }
    false
}

fn strip_code_fence(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(after) = trimmed.strip_prefix("```") {
        let body = after.find('\n').map_or(after, |nl| &after[nl + 1..]);
        if let Some(stripped) = body.strip_suffix("```") {
            return stripped.trim();
        }
    }
    trimmed
}

fn sanitize_llm_tool_json(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 64);
    let mut in_str = false;
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if !in_str {
            if ch == '"' {
                in_str = true;
            }
            out.push(ch);
            continue;
        }
        match ch {
            '"' => {
                in_str = false;
                out.push('"');
            }
            '\\' => {
                if let Some(&next) = chars.peek() {
                    if matches!(next, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') {
                        out.push('\\');
                        out.push(next);
                        let _ = chars.next();
                    } else if next == '\'' {
                        out.push('\'');
                        let _ = chars.next();
                    } else {
                        out.push_str("\\\\");
                    }
                } else {
                    out.push_str("\\\\");
                }
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

fn parse_tool_call_json(raw: &str, idx: usize) -> Option<ToolCallSpec> {
    let val = parse_json(raw)
        .or_else(|_| parse_json(&sanitize_llm_tool_json(raw)))
        .ok()?;
    let name = val.get("name")?.as_str()?.to_string();
    let arguments = match val.get("arguments").or_else(|| val.get("args")) {
        Some(JsonValue::String(s)) => s.clone(),
        Some(other) => other.to_json_string(),
        None => "{}".to_string(),
    };
    Some(ToolCallSpec {
        id: format!("call_tv_{idx}"),
        name,
        arguments,
    })
}

// --- OpenAI JSON & SSE Response Formatting ---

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

enum ServeBackend {
    Qwen4(Box<Qwen4ExpGgufEngine>),
    Inkling2(Box<Inkling2GgufEngine>),
    Tier0(Box<TensvodeEngine>),
    #[cfg(test)]
    Mock(MockBackendFn),
}

impl ServeBackend {
    fn backend_label(&self) -> &'static str {
        match self {
            Self::Qwen4(engine) => {
                if engine.is_resident_gpu_active() {
                    "metal-qwen4"
                } else {
                    "cpu-qwen4"
                }
            }
            Self::Inkling2(engine) => {
                if engine.is_resident_gpu_active() {
                    "metal-inkling2"
                } else {
                    "cpu-inkling2"
                }
            }
            Self::Tier0(_) => "tier0-cpu",
            #[cfg(test)]
            Self::Mock(_) => "metal-qwen4",
        }
    }

    fn context_length(&self) -> usize {
        match self {
            Self::Inkling2(engine) => engine.max_context_length(),
            Self::Qwen4(engine) => engine.effective_max_seq_len(),
            Self::Tier0(_) => 32_768,
            #[cfg(test)]
            Self::Mock(_) => 32_768,
        }
    }

    fn generate(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
    ) -> CoreResult<BackendGenerateOutput> {
        self.generate_with_callback(prompt, images, opts, req_seq, None)
    }

    #[allow(clippy::type_complexity)]
    fn generate_with_callback(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
        mut on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<BackendGenerateOutput> {
        match self {
            Self::Qwen4(engine) => {
                let r = match on_delta {
                    Some(cb) => engine.generate_with_callback(prompt, opts, cb)?,
                    None => engine.generate_with_options(prompt, opts)?,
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
                let r = match on_delta {
                    Some(cb) => {
                        if images.is_empty() {
                            engine.generate_with_options_fallible(prompt, &ink_opts, cb)?
                        } else {
                            engine.generate_with_images_fallible(
                                prompt,
                                images,
                                None,
                                ink_opts.max_tokens,
                                &ink_opts.stop_sequences,
                                cb,
                            )?
                        }
                    }
                    None => {
                        if images.is_empty() {
                            let mut noop = |_: &str| Ok(());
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
                    domain: IsolationDomainId::authorized_public(),
                    prompt: prompt.as_bytes().to_vec(),
                    max_new_tokens: opts.max_tokens.max(1),
                    sampling: SamplingParams {
                        temperature: f64::from(opts.temperature),
                        ..SamplingParams::default()
                    },
                    stop_strings: Vec::new(),
                    draft_k: 0,
                    overflow_policy: LengthOverflowPolicy::RejectOverflow,
                    priority: 0,
                };
                let cancel = CancellationToken::new();
                let t_start = Instant::now();
                let mut ttft_ms: Option<f64> = None;
                let resp = engine.generate_with_callback(&req, &cancel, |chunk| {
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
                    prompt_tokens: prompt.len().div_ceil(4),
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
                if let Some(cb) = on_delta {
                    if !out.text.is_empty() {
                        cb(&out.text)?;
                    }
                }
                Ok(out)
            }
        }
    }
}

include!("openai_serve_sse.rs");

#[path = "openai_serve_ext.rs"]
mod ext;

struct ServerState {
    model_id: String,
    backend: ServeBackend,
    request_counter: AtomicU64,
    batcher: ext::Qwen4ServeBatcher,
    pd: ext::PdRuntimeTracker,
}

impl ServerState {
    fn generate_batched_or_single(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
    ) -> CoreResult<BackendGenerateOutput> {
        if let ServeBackend::Qwen4(engine) = &self.backend {
            if engine.is_metal_multislot_ready()
                && ext::Qwen4ServeBatcher::is_eligible(opts, images)
            {
                return self.batcher.submit_qwen4(engine, prompt, opts);
            }
        }
        self.backend.generate(prompt, images, opts, req_seq)
    }
}

struct HttpRequest {
    method: String,
    path: String,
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

    let mut headers: HashMap<String, String> = HashMap::new();
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|_| (400, "failed to read header"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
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
    Ok(HttpRequest { method, path, body })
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
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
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

fn handle_connection(mut stream: TcpStream, state: &ServerState) {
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

    if req.method == "OPTIONS" {
        write_http_response(&mut stream, 204, "No Content", "text/plain", b"");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let mut body = String::from("{\"status\":\"ok\",\"model\":");
            write_json_string(&mut body, &state.model_id);
            body.push_str(",\"backend\":");
            write_json_string(&mut body, state.backend.backend_label());
            body.push_str(&format!(
                ",\"multi_batches\":{},\"weight_reads_saved\":{}}}",
                state.batcher.multi_batches_executed(),
                state.batcher.weight_reads_saved_total()
            ));
            write_http_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        ("GET", "/v1/models") => {
            let ctx = state.backend.context_length();
            let mut body = String::from("{\"object\":\"list\",\"data\":[{\"id\":");
            write_json_string(&mut body, &state.model_id);
            body.push_str(&format!(
                ",\"object\":\"model\",\"owned_by\":\"tensvode\",\"context_length\":{ctx},\"max_model_len\":{ctx}}}]}}"
            ));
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
            let prompt = match &state.backend {
                ServeBackend::Inkling2(_) => {
                    ext::render_inkling2_chat_prompt_with_tools(&chat_req.messages, &chat_req.tools)
                }
                _ => render_qwen4_chat_prompt(&chat_req.messages, &chat_req.tools),
            };
            let req_seq = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;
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
            let gen_opts = chat_req.to_qwen4_options();

            if chat_req.stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n: tv-prefill\n\n";
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.flush();
                let hb_stop = Arc::new(AtomicBool::new(false));
                let hb_handle = stream.try_clone().ok().map(|mut hb_stream| {
                    let stop_flag = Arc::clone(&hb_stop);
                    std::thread::spawn(move || {
                        while !stop_flag.load(Ordering::Acquire) {
                            for _ in 0..250 {
                                if stop_flag.load(Ordering::Acquire) {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(20));
                            }
                            if stop_flag.load(Ordering::Acquire) {
                                return;
                            }
                            if hb_stream.write_all(b": keep-alive\n\n").is_err()
                                || hb_stream.flush().is_err()
                            {
                                return;
                            }
                        }
                    })
                });
                let mut emitter = LiveSseEmitter {
                    stream: &mut stream,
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
                let mut on_delta = |delta: &str| -> CoreResult<()> { emitter.push_delta(delta) };
                let gen_res = state.backend.generate_with_callback(
                    &prompt,
                    &chat_req.image_urls,
                    &gen_opts,
                    req_seq,
                    Some(&mut on_delta),
                );
                let metrics = match gen_res {
                    Ok(out) => out,
                    Err(e) => {
                        eprintln!("[tv-serve] req={req_seq} error={e}");
                        emitter.stop_heartbeat();
                        if !emitter.write_failed {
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
                    &chat_req.stop,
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
            } else {
                let metrics = match state.generate_batched_or_single(
                    &prompt,
                    &chat_req.image_urls,
                    &gen_opts,
                    req_seq,
                ) {
                    Ok(out) => out,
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
                    &chat_req.stop,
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
                let json = format_chat_completion_json(
                    &completion_id,
                    created,
                    model_name,
                    &parsed,
                    &metrics,
                );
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

fn serve_on_listener(
    listener: &TcpListener,
    state: Arc<ServerState>,
    max_requests: Option<usize>,
) -> CoreResult<usize> {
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
            let handle = std::thread::spawn(move || {
                let _guard = guard;
                handle_connection(stream, &st);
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
    if host.trim().is_empty() {
        return Err(CoreError::Config("expected non-empty --host value"));
    }
    let t_load = Instant::now();
    let (model_id, backend) = match model_dir {
        Some(p) if is_qwen4exp_gguf(p) => {
            let engine = Qwen4ExpGgufEngine::open(p)?;
            let id = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("qwen4-35b-a3b")
                .to_string();
            (id, ServeBackend::Qwen4(Box::new(engine)))
        }
        Some(p) if is_inkling2_loop_gguf(p) => {
            let engine = Inkling2GgufEngine::open(p)?;
            let id = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("inkling2-mini")
                .to_string();
            (id, ServeBackend::Inkling2(Box::new(engine)))
        }
        Some(p) => {
            let engine = load_local_model_engine(p)?;
            let id = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("tensvode-local")
                .to_string();
            (id, ServeBackend::Tier0(Box::new(engine)))
        }
        None => (
            "tensvode-tier0".to_string(),
            ServeBackend::Tier0(Box::new(create_tier0_engine())),
        ),
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let listener = TcpListener::bind((host, port))
        .map_err(|e| CoreError::IoError(format!("failed to bind {host}:{port}: {e}")))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    eprintln!(
        "tensvode OpenAI server listening on http://{local_addr} | model={model_id} | load_ms={load_ms:.1}"
    );

    let pd = ext::PdRuntimeTracker::from_options(&pd_opts)?;
    let state = Arc::new(ServerState {
        model_id,
        backend,
        request_counter: AtomicU64::new(0),
        batcher: ext::Qwen4ServeBatcher::from_env(),
        pd,
    });
    let served = serve_on_listener(&listener, state, None)?;
    Ok(format!("served_requests={served}"))
}

#[cfg(test)]
#[path = "openai_serve_tests.rs"]
mod tests;
