//! Minimal zero-dependency JSON parser and serializer for `tv-train` RSI data, manifests, and eval.

use std::fmt::Write as _;

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug, PartialEq)]
pub enum RsiJson {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<RsiJson>),
    Object(Vec<(String, RsiJson)>),
}

impl RsiJson {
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
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64()
            .filter(|&n| n >= 0.0 && n.fract() == 0.0 && n <= (usize::MAX as f64))
            .map(|n| n as usize)
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[RsiJson]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&RsiJson> {
        match self {
            Self::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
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
            Self::String(s) => write_escaped_str(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_to(out);
                }
                out.push(']');
            }
            Self::Object(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(out, k);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

pub fn write_escaped_str(out: &mut String, s: &str) {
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

pub fn parse_json(raw: &str) -> CoreResult<RsiJson> {
    let mut p = Parser {
        b: raw.as_bytes(),
        i: 0,
    };
    let val = p.parse_val(0)?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(CoreError::InvalidLayout("trailing bytes after JSON value"));
    }
    Ok(val)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn parse_val(&mut self, depth: usize) -> CoreResult<RsiJson> {
        if depth > 64 {
            return Err(CoreError::InvalidLayout("JSON nesting too deep"));
        }
        self.skip_ws();
        let ch = *self
            .b
            .get(self.i)
            .ok_or(CoreError::InvalidLayout("unexpected EOF in JSON"))?;
        match ch {
            b'"' => Ok(RsiJson::String(self.parse_str()?)),
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b't' => self.expect_lit(b"true", RsiJson::Bool(true)),
            b'f' => self.expect_lit(b"false", RsiJson::Bool(false)),
            b'n' => self.expect_lit(b"null", RsiJson::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(CoreError::InvalidLayout("invalid JSON token")),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: RsiJson) -> CoreResult<RsiJson> {
        if self.b.get(self.i..self.i + lit.len()) == Some(lit) {
            self.i += lit.len();
            Ok(val)
        } else {
            Err(CoreError::InvalidLayout("invalid JSON literal"))
        }
    }

    fn parse_num(&mut self) -> CoreResult<RsiJson> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while self.i < self.b.len()
            && matches!(
                self.b[self.i],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| CoreError::InvalidLayout("non-UTF8 JSON number"))?;
        let n = s
            .parse::<f64>()
            .map_err(|_| CoreError::InvalidLayout("malformed JSON number"))?;
        Ok(RsiJson::Number(n))
    }

    fn parse_str(&mut self) -> CoreResult<String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err(CoreError::InvalidLayout("expected JSON string"));
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                let esc = *self
                    .b
                    .get(self.i)
                    .ok_or(CoreError::InvalidLayout("unterminated JSON escape"))?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        let hex = self
                            .b
                            .get(self.i..self.i + 4)
                            .ok_or(CoreError::InvalidLayout("short \\u escape"))?;
                        let s = std::str::from_utf8(hex)
                            .map_err(|_| CoreError::InvalidLayout("bad \\u escape"))?;
                        let code = u32::from_str_radix(s, 16)
                            .map_err(|_| CoreError::InvalidLayout("bad \\u hex"))?;
                        self.i += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => return Err(CoreError::InvalidLayout("unsupported JSON escape")),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                // Multi-byte UTF-8 sequence
                let start = self.i - 1;
                let width = if (c & 0xE0) == 0xC0 {
                    2
                } else if (c & 0xF0) == 0xE0 {
                    3
                } else if (c & 0xF8) == 0xF0 {
                    4
                } else {
                    return Err(CoreError::InvalidLayout("invalid UTF-8 lead byte in JSON"));
                };
                let end = start + width;
                let slice = self
                    .b
                    .get(start..end)
                    .ok_or(CoreError::InvalidLayout("truncated UTF-8 in JSON"))?;
                let s = std::str::from_utf8(slice)
                    .map_err(|_| CoreError::InvalidLayout("invalid UTF-8 in JSON"))?;
                out.push_str(s);
                self.i = end;
            }
        }
        Err(CoreError::InvalidLayout("unterminated JSON string"))
    }

    fn parse_arr(&mut self, depth: usize) -> CoreResult<RsiJson> {
        self.i += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(RsiJson::Array(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Ok(RsiJson::Array(items));
                }
                _ => {
                    return Err(CoreError::InvalidLayout(
                        "expected ',' or ']' in JSON array",
                    ));
                }
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> CoreResult<RsiJson> {
        self.i += 1;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(RsiJson::Object(pairs));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(CoreError::InvalidLayout("expected ':' in JSON object"));
            }
            self.i += 1;
            let v = self.parse_val(depth)?;
            pairs.push((k, v));
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(RsiJson::Object(pairs));
                }
                _ => {
                    return Err(CoreError::InvalidLayout(
                        "expected ',' or '}' in JSON object",
                    ));
                }
            }
        }
    }
}
