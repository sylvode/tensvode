//! Zero-dependency JSON parser/serializer and assistant reasoning/tool-call parser for `tv serve`.

use std::fmt::Write;
use super::{MAX_JSON_DEPTH, ToolCallSpec, ext};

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

pub(super) fn parse_tool_call_json(raw: &str, idx: usize) -> Option<ToolCallSpec> {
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

