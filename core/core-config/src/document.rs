//! Structured JSON and TOML document AST parser (`F22` fix).
//!
//! Supports nested JSON objects/arrays and TOML tables (`[section]`), arrays of tables
//! (`[[observers]]`, `[[edits]]`), inline tables (`{k = v}`), and nested array literals
//! (`[1, 2, "a"]`) with zero external dependencies.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use tensvode_core_error::{CoreError, CoreResult};

const MAX_DOC_DEPTH: usize = 64;

/// Structured configuration document node shared by JSON and TOML manifests.
#[derive(Clone, Debug, PartialEq)]
pub enum DocValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<DocValue>),
    Table(BTreeMap<String, DocValue>),
}

impl DocValue {
    #[must_use]
    pub fn as_table(&self) -> Option<&BTreeMap<String, DocValue>> {
        match self {
            Self::Table(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_table_mut(&mut self) -> Option<&mut BTreeMap<String, DocValue>> {
        match self {
            Self::Table(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[DocValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Int(i) if *i >= 0 => usize::try_from(*i).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&DocValue> {
        self.as_table().and_then(|m| m.get(key))
    }

    /// Serializes this value into deterministic canonical JSON with lexicographically sorted keys.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        self.write_canonical_json(&mut out);
        out
    }

    fn write_canonical_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Self::Float(f) => {
                if f.is_finite() {
                    if f.fract() == 0.0 && f.abs() < 1e15 {
                        let _ = write!(out, "{f:.1}");
                    } else {
                        let _ = write!(out, "{f}");
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::Str(s) => write_json_str(out, s),
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_canonical_json(out);
                }
                out.push(']');
            }
            Self::Table(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_json_str(out, k);
                    out.push(':');
                    v.write_canonical_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Writes a properly escaped JSON string literal.
pub fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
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

/// Auto-detects JSON (`{...}`) vs TOML and parses into a unified [`DocValue::Table`].
pub fn parse_manifest_doc(input: &str) -> CoreResult<DocValue> {
    let trimmed = input.trim();
    if trimmed.starts_with('{') {
        parse_json_doc(trimmed)
    } else {
        parse_toml_doc(trimmed)
    }
}

/// Parses a full nested JSON document into a [`DocValue`].
pub fn parse_json_doc(input: &str) -> CoreResult<DocValue> {
    let mut parser = JsonDocParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(CoreError::Config("trailing tokens after JSON document"));
    }
    Ok(val)
}

struct JsonDocParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl JsonDocParser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> CoreResult<DocValue> {
        if depth > MAX_DOC_DEPTH {
            return Err(CoreError::Config("JSON nesting depth exceeds limit"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(DocValue::Str),
            Some(b't') => self.expect_lit(b"true", DocValue::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", DocValue::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", DocValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(CoreError::Config("unexpected token in JSON value")),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: DocValue) -> CoreResult<DocValue> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(CoreError::Config("invalid JSON literal"))
        }
    }

    fn parse_object(&mut self, depth: usize) -> CoreResult<DocValue> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(DocValue::Table(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CoreError::Config("expected `:` after JSON object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(DocValue::Table(map));
                }
                _ => return Err(CoreError::Config("expected `,` or `}` in JSON object")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> CoreResult<DocValue> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(DocValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(DocValue::Array(items));
                }
                _ => return Err(CoreError::Config("expected `,` or `]` in JSON array")),
            }
        }
    }

    fn parse_string(&mut self) -> CoreResult<String> {
        if self.peek() != Some(b'"') {
            return Err(CoreError::Config("expected opening quote for string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or(CoreError::Config("unterminated escape sequence"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = char::from_u32(u32::from(code))
                                .ok_or(CoreError::Config("invalid unicode escape"))?;
                            out.push(ch);
                        }
                        _ => return Err(CoreError::Config("unsupported JSON escape sequence")),
                    }
                }
                _ => {
                    let start = self.pos - 1;
                    let mut end = self.pos;
                    while end < self.bytes.len() && (self.bytes[end] & 0xC0) == 0x80 {
                        end += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| CoreError::Config("invalid UTF-8 in JSON string"))?;
                    out.push_str(slice);
                    self.pos = end;
                }
            }
        }
        Err(CoreError::Config("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> CoreResult<u16> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or(CoreError::Config("truncated unicode escape"))?;
        let s = std::str::from_utf8(slice).map_err(|_| CoreError::Config("invalid hex escape"))?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| CoreError::Config("invalid hex digits in escape"))
    }

    fn parse_number(&mut self) -> CoreResult<DocValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else if matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                if (b == b'+' || b == b'-') && self.pos > start {
                    let prev = self.bytes[self.pos - 1];
                    if prev != b'e' && prev != b'E' {
                        break;
                    }
                }
                is_float = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CoreError::Config("invalid UTF-8 in number"))?;
        if is_float {
            let v = s
                .parse::<f64>()
                .map_err(|_| CoreError::Config("invalid float literal"))?;
            if !v.is_finite() {
                return Err(CoreError::Config("non-finite float literal"));
            }
            Ok(DocValue::Float(v))
        } else {
            let v = s
                .parse::<i64>()
                .map_err(|_| CoreError::Config("invalid integer literal"))?;
            Ok(DocValue::Int(v))
        }
    }
}

/// Parses a structured TOML document supporting `[table]`, `[[array_of_tables]]`,
/// nested array literals (`[...]`), inline tables (`{k = v}`), strings, numbers, and booleans.
pub fn parse_toml_doc(input: &str) -> CoreResult<DocValue> {
    let mut root = BTreeMap::new();
    let mut current_path: Vec<(String, bool)> = Vec::new();
    let logical_lines = coalesce_toml_lines(input)?;

    for line in logical_lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("[[") && trimmed.ends_with("]]") {
            let inner = trimmed[2..trimmed.len() - 2].trim();
            let parts = parse_toml_key_path(inner)?;
            ensure_aot_entry(&mut root, &parts)?;
            current_path = parts
                .iter()
                .enumerate()
                .map(|(i, p)| (p.clone(), i + 1 == parts.len()))
                .collect();
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let inner = trimmed[1..trimmed.len() - 1].trim();
            let parts = parse_toml_key_path(inner)?;
            ensure_table_path(&mut root, &parts)?;
            current_path = parts.into_iter().map(|p| (p, false)).collect();
            continue;
        }
        let Some((lhs, rhs)) = split_first_unquoted(trimmed, b'=') else {
            return Err(CoreError::Config("malformed TOML key = value line"));
        };
        let key_parts = parse_toml_key_path(lhs.trim())?;
        let val = parse_toml_value(rhs.trim(), 0)?;
        let target = resolve_current_table_mut(&mut root, &current_path)?;
        insert_nested_key(target, &key_parts, val)?;
    }

    Ok(DocValue::Table(root))
}

fn coalesce_toml_lines(input: &str) -> CoreResult<Vec<String>> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut bracket_depth: i32 = 0;
    let mut brace_depth: i32 = 0;

    for raw in input.lines() {
        let clean = strip_comment_respecting_quotes(raw);
        let t = clean.trim();
        if t.is_empty() && bracket_depth == 0 && brace_depth == 0 {
            continue;
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(t);
        let (db, dbr) = count_delimiters_outside_quotes(t);
        bracket_depth += db;
        brace_depth += dbr;
        if bracket_depth < 0 || brace_depth < 0 {
            return Err(CoreError::Config("unbalanced brackets or braces in TOML"));
        }
        if bracket_depth == 0 && brace_depth == 0 {
            out.push(std::mem::take(&mut buf));
        }
    }
    if bracket_depth != 0 || brace_depth != 0 {
        return Err(CoreError::Config("unclosed array or inline table in TOML"));
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    Ok(out)
}

fn strip_comment_respecting_quotes(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && !in_single && (i == 0 || bytes[i - 1] != b'\\') {
            in_double = !in_double;
        } else if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == b'#' && !in_double && !in_single {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn count_delimiters_outside_quotes(line: &str) -> (i32, i32) {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut db = 0_i32;
    let mut dbr = 0_i32;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && !in_single && (i == 0 || bytes[i - 1] != b'\\') {
            in_double = !in_double;
        } else if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if !in_double && !in_single {
            match b {
                b'[' => db += 1,
                b']' => db -= 1,
                b'{' => dbr += 1,
                b'}' => dbr -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    (db, dbr)
}

fn split_first_unquoted(s: &str, needle: u8) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && !in_single && (i == 0 || bytes[i - 1] != b'\\') {
            in_double = !in_double;
        } else if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == needle && !in_double && !in_single {
            return Some((&s[..i], &s[i + 1..]));
        }
        i += 1;
    }
    None
}

fn split_top_level(s: &str, delim: u8) -> CoreResult<Vec<&str>> {
    let bytes = s.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut depth = 0_i32;
    let mut start = 0;
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' && !in_single && (i == 0 || bytes[i - 1] != b'\\') {
            in_double = !in_double;
        } else if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if !in_double && !in_single {
            match b {
                b'[' | b'{' => depth += 1,
                b']' | b'}' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(CoreError::Config("unbalanced nested delimiter"));
                    }
                }
                x if x == delim && depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if in_double || in_single || depth != 0 {
        return Err(CoreError::Config("unterminated string or nested group"));
    }
    out.push(&s[start..]);
    Ok(out)
}

fn parse_toml_key_path(raw: &str) -> CoreResult<Vec<String>> {
    if raw.is_empty() {
        return Err(CoreError::Config("empty TOML key path"));
    }
    let segs = split_top_level(raw, b'.')?;
    let mut out = Vec::with_capacity(segs.len());
    for seg in segs {
        let t = seg.trim();
        if t.is_empty() {
            return Err(CoreError::Config("empty segment in TOML key path"));
        }
        if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
            let v = parse_json_doc(t)?;
            out.push(
                v.as_str()
                    .ok_or(CoreError::Config("invalid quoted TOML key"))?
                    .to_string(),
            );
        } else if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
            out.push(t[1..t.len() - 1].to_string());
        } else {
            out.push(t.to_string());
        }
    }
    Ok(out)
}

fn parse_toml_value(raw: &str, depth: usize) -> CoreResult<DocValue> {
    if depth > MAX_DOC_DEPTH {
        return Err(CoreError::Config("TOML value nesting exceeds limit"));
    }
    let s = raw.trim();
    if s.is_empty() {
        return Err(CoreError::Config("empty TOML value"));
    }
    if s == "true" {
        return Ok(DocValue::Bool(true));
    }
    if s == "false" {
        return Ok(DocValue::Bool(false));
    }
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return parse_json_doc(s);
    }
    if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        return Ok(DocValue::Str(s[1..s.len() - 1].to_string()));
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(DocValue::Array(Vec::new()));
        }
        let mut items = Vec::new();
        for elem in split_top_level(inner, b',')? {
            let et = elem.trim();
            if et.is_empty() {
                continue;
            }
            items.push(parse_toml_value(et, depth + 1)?);
        }
        return Ok(DocValue::Array(items));
    }
    if s.starts_with('{') && s.ends_with('}') {
        let inner = s[1..s.len() - 1].trim();
        let mut map = BTreeMap::new();
        if inner.is_empty() {
            return Ok(DocValue::Table(map));
        }
        for pair in split_top_level(inner, b',')? {
            let pt = pair.trim();
            if pt.is_empty() {
                continue;
            }
            let Some((k, v)) = split_first_unquoted(pt, b'=') else {
                return Err(CoreError::Config("malformed TOML inline table entry"));
            };
            let kp = parse_toml_key_path(k.trim())?;
            let val = parse_toml_value(v.trim(), depth + 1)?;
            insert_nested_key(&mut map, &kp, val)?;
        }
        return Ok(DocValue::Table(map));
    }
    let cleaned = s.replace('_', "");
    if let Ok(iv) = cleaned.parse::<i64>() {
        return Ok(DocValue::Int(iv));
    }
    if let Ok(fv) = cleaned.parse::<f64>() {
        if fv.is_finite() {
            return Ok(DocValue::Float(fv));
        }
    }
    Err(CoreError::Config("unrecognized TOML value literal"))
}

fn ensure_table_path(root: &mut BTreeMap<String, DocValue>, parts: &[String]) -> CoreResult<()> {
    let mut cur = root;
    for part in parts {
        let entry = cur
            .entry(part.clone())
            .or_insert_with(|| DocValue::Table(BTreeMap::new()));
        match entry {
            DocValue::Table(m) => cur = m,
            DocValue::Array(arr) => {
                let last = arr
                    .last_mut()
                    .and_then(DocValue::as_table_mut)
                    .ok_or(CoreError::Config("TOML path traverses non-table array"))?;
                cur = last;
            }
            _ => return Err(CoreError::Config("TOML table collides with scalar key")),
        }
    }
    Ok(())
}

fn ensure_aot_entry(root: &mut BTreeMap<String, DocValue>, parts: &[String]) -> CoreResult<()> {
    if parts.is_empty() {
        return Err(CoreError::Config("empty TOML array-of-tables path"));
    }
    let mut cur = root;
    for part in &parts[..parts.len() - 1] {
        let entry = cur
            .entry(part.clone())
            .or_insert_with(|| DocValue::Table(BTreeMap::new()));
        match entry {
            DocValue::Table(m) => cur = m,
            DocValue::Array(arr) => {
                let last = arr
                    .last_mut()
                    .and_then(DocValue::as_table_mut)
                    .ok_or(CoreError::Config("TOML AOT parent is not a table array"))?;
                cur = last;
            }
            _ => return Err(CoreError::Config("TOML AOT parent collides with scalar")),
        }
    }
    let last_key = &parts[parts.len() - 1];
    let entry = cur
        .entry(last_key.clone())
        .or_insert_with(|| DocValue::Array(Vec::new()));
    match entry {
        DocValue::Array(arr) => {
            arr.push(DocValue::Table(BTreeMap::new()));
            Ok(())
        }
        _ => Err(CoreError::Config(
            "TOML array-of-tables collides with non-array",
        )),
    }
}

fn resolve_current_table_mut<'a>(
    root: &'a mut BTreeMap<String, DocValue>,
    path: &[(String, bool)],
) -> CoreResult<&'a mut BTreeMap<String, DocValue>> {
    let mut cur = root;
    for (part, is_aot) in path {
        let val = cur
            .get_mut(part)
            .ok_or(CoreError::Config("missing TOML section table"))?;
        if *is_aot {
            let arr = match val {
                DocValue::Array(a) => a,
                _ => return Err(CoreError::Config("expected array of tables")),
            };
            cur = arr
                .last_mut()
                .and_then(DocValue::as_table_mut)
                .ok_or(CoreError::Config("empty array of tables"))?;
        } else {
            match val {
                DocValue::Table(m) => cur = m,
                DocValue::Array(arr) => {
                    cur = arr
                        .last_mut()
                        .and_then(DocValue::as_table_mut)
                        .ok_or(CoreError::Config("expected table inside array"))?;
                }
                _ => return Err(CoreError::Config("expected table at path segment")),
            }
        }
    }
    Ok(cur)
}

fn insert_nested_key(
    target: &mut BTreeMap<String, DocValue>,
    parts: &[String],
    val: DocValue,
) -> CoreResult<()> {
    if parts.is_empty() {
        return Err(CoreError::Config("empty key path"));
    }
    let mut cur = target;
    for part in &parts[..parts.len() - 1] {
        let entry = cur
            .entry(part.clone())
            .or_insert_with(|| DocValue::Table(BTreeMap::new()));
        cur = entry
            .as_table_mut()
            .ok_or(CoreError::Config("dotted key collides with non-table"))?;
    }
    cur.insert(parts[parts.len() - 1].clone(), val);
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn toml_aot_and_json_produce_identical_canonical_json() {
        let toml_src = r#"
schema = "tv-compose/v1"
depths = [2, 3, 4]

[[observers]]
id = "obs_final"
site = "epilogue.post_mix_norm"
max_bytes = 65536
meta = { token_selector = "LastValid", dtype = "FP32" }

[[observers]]
id = "obs_pass"
site = "loop.pass_end"
max_bytes = 131072
"#;
        let json_src = r#"{
  "depths": [2, 3, 4],
  "observers": [
    {
      "id": "obs_final",
      "max_bytes": 65536,
      "meta": {"dtype": "FP32", "token_selector": "LastValid"},
      "site": "epilogue.post_mix_norm"
    },
    {
      "id": "obs_pass",
      "max_bytes": 131072,
      "site": "loop.pass_end"
    }
  ],
  "schema": "tv-compose/v1"
}"#;
        let t = parse_manifest_doc(toml_src).unwrap();
        let j = parse_manifest_doc(json_src).unwrap();
        assert_eq!(t.to_canonical_json(), j.to_canonical_json());
        assert_eq!(t.get("observers").unwrap().as_array().unwrap().len(), 2);
    }
}
