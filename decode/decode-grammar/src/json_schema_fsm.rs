//! Pure-Rust JSON Schema constrained decoding FSM (`JsonSchemaFsm`).
//!
//! Parses standard JSON Schema objects (including OpenAI `response_format.json_schema.schema`
//! payloads) with zero external dependencies and provides incremental prefix validation,
//! completion checks, and fast vocabulary logit masking.

/// Primitive or container JSON Schema type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonType {
    Object,
    Array,
    String,
    Number,
    Integer,
    Boolean,
    Null,
}

/// Compiled JSON Schema node supporting nested objects, typed arrays, enums, and strict keys.
#[derive(Clone, Debug)]
pub struct SchemaNode {
    pub ty: Option<JsonType>,
    pub properties: Vec<(String, SchemaNode)>,
    pub required: Vec<String>,
    pub additional_properties: bool,
    pub items: Option<Box<SchemaNode>>,
    /// Allowed enum values encoded as canonical JSON literal strings.
    pub enum_values: Option<Vec<String>>,
}

impl SchemaNode {
    fn any() -> Self {
        Self {
            ty: None,
            properties: Vec::new(),
            required: Vec::new(),
            additional_properties: true,
            items: None,
            enum_values: None,
        }
    }
}

/// Finite-state incremental validator and logit masker for a compiled JSON Schema.
#[derive(Clone, Debug)]
pub struct JsonSchemaFsm {
    root: SchemaNode,
}

impl JsonSchemaFsm {
    /// Parses a JSON Schema string (raw schema or OpenAI `response_format` wrapper).
    pub fn from_schema_json(schema_json: &str) -> Result<Self, String> {
        let (b, mut pos) = (schema_json.as_bytes(), 0);
        let val = parse_json_val(b, &mut pos)?;
        skip_ws(b, &mut pos);
        if pos != b.len() {
            return Err(format!("trailing bytes at {pos}"));
        }
        Ok(Self {
            root: compile_schema(unwrap_openai_schema(&val))?,
        })
    }

    #[must_use]
    pub fn root(&self) -> &SchemaNode {
        &self.root
    }

    /// Returns `true` if `text` is a valid prefix of a JSON document conforming to this schema.
    #[must_use]
    pub fn is_prefix_valid(&self, text: &str) -> bool {
        let (b, mut pos) = (text.as_bytes(), 0);
        match validate_node(&self.root, b, &mut pos) {
            Ok(Status::Incomplete) => true,
            Ok(Status::Complete) => {
                skip_ws(b, &mut pos);
                pos == b.len()
            }
            Err(()) => false,
        }
    }

    /// Returns `true` if `text` is a complete, valid JSON document conforming to this schema.
    #[must_use]
    pub fn is_complete_valid(&self, text: &str) -> bool {
        let (b, mut pos) = (text.as_bytes(), 0);
        validate_node(&self.root, b, &mut pos) == Ok(Status::Complete) && {
            skip_ws(b, &mut pos);
            pos == b.len()
        }
    }

    /// Masks `logits` in place, setting tokens that cannot legally extend `prefix` to
    /// `f32::NEG_INFINITY`. Uses top-K shortlist filtering and an ASCII first-byte prefilter
    /// for large vocabularies (e.g., 248K tokens).
    pub fn mask_logits_for_vocab(&self, prefix: &str, vocab_pieces: &[String], logits: &mut [f32]) {
        let n = vocab_pieces.len().min(logits.len());
        let mut buf = String::with_capacity(prefix.len() + 32);
        buf.push_str(prefix);
        let mut ascii_ok = [false; 128];
        for (b, slot) in ascii_ok.iter_mut().enumerate() {
            buf.truncate(prefix.len());
            buf.push(b as u8 as char);
            *slot = self.is_prefix_valid(&buf);
        }
        let byte_ok = |p: &str| {
            !p.is_empty() && (p.as_bytes()[0] >= 128 || ascii_ok[p.as_bytes()[0] as usize])
        };
        const LARGE_VOCAB: usize = 4096;
        const TOP_K: usize = 2048;
        if n > LARGE_VOCAB {
            let mut cands: Vec<usize> = (0..n)
                .filter(|&i| logits[i].is_finite() && byte_ok(&vocab_pieces[i]))
                .collect();
            if cands.len() > TOP_K {
                cands.select_nth_unstable_by(TOP_K, |&a, &b| logits[b].total_cmp(&logits[a]));
                cands.truncate(TOP_K);
            }
            let valid: Vec<usize> = cands
                .into_iter()
                .filter(|&idx| {
                    buf.truncate(prefix.len());
                    buf.push_str(&vocab_pieces[idx]);
                    self.is_prefix_valid(&buf)
                })
                .collect();
            if !valid.is_empty() {
                let mut keep = vec![false; n];
                for idx in valid {
                    keep[idx] = true;
                }
                for (i, l) in logits.iter_mut().enumerate() {
                    if i >= n || !keep[i] {
                        *l = f32::NEG_INFINITY;
                    }
                }
                return;
            }
        }
        for i in 0..n {
            let p = &vocab_pieces[i];
            if !logits[i].is_finite() || !byte_ok(p) {
                logits[i] = f32::NEG_INFINITY;
                continue;
            }
            buf.truncate(prefix.len());
            buf.push_str(p);
            if !self.is_prefix_valid(&buf) {
                logits[i] = f32::NEG_INFINITY;
            }
        }
        for l in logits.iter_mut().skip(n) {
            *l = f32::NEG_INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency JSON parser and schema compiler
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(e) = self {
            e.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        } else {
            None
        }
    }
    fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }
    fn to_literal(&self) -> Result<String, String> {
        match self {
            JsonVal::Null => Ok("null".into()),
            JsonVal::Bool(true) => Ok("true".into()),
            JsonVal::Bool(false) => Ok("false".into()),
            JsonVal::Num(n) => Ok(n.clone()),
            JsonVal::Str(s) => Ok(json_quote(s)),
            JsonVal::Arr(_) | JsonVal::Obj(_) => Err("enum values must be primitives".into()),
        }
    }
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn unwrap_openai_schema(val: &JsonVal) -> &JsonVal {
    if let Some(inner) = val.get("json_schema").and_then(|js| js.get("schema")) {
        return inner;
    }
    if val.get("type").is_none()
        && val.get("properties").is_none()
        && val.get("enum").is_none()
        && val.get("items").is_none()
    {
        if let Some(inner) = val.get("schema") {
            return inner;
        }
    }
    val
}

/// TV-20: Explicit declaration of JSON Schema keywords enforced by [`JsonSchemaFsm`].
/// Any unsupported constraint keyword (`$ref`, `allOf`, `anyOf`, `oneOf`, `not`, `pattern`,
/// `patternProperties`, `minLength`, `maxLength`, `minimum`, `maximum`, `minItems`, `maxItems`,
/// `format`, `const`, `if`/`then`/`else`, etc.) is explicitly rejected rather than silently ignored.
pub const SUPPORTED_JSON_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "title",
    "description",
    "default",
    "$schema",
    "name",
    "strict",
    "schema",
];

const UNSUPPORTED_CONSTRAINT_KEYWORDS: &[&str] = &[
    "$ref",
    "$defs",
    "definitions",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "pattern",
    "patternProperties",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "format",
    "const",
    "if",
    "then",
    "else",
    "dependentRequired",
    "dependentSchemas",
];

fn compile_schema(val: &JsonVal) -> Result<SchemaNode, String> {
    let JsonVal::Obj(top_entries) = val else {
        return Err("schema node must be a JSON object".into());
    };
    for (k, _) in top_entries {
        if UNSUPPORTED_CONSTRAINT_KEYWORDS.contains(&k.as_str()) {
            return Err(format!(
                "unsupported JSON Schema constraint keyword `{k}` (supported subset: {})",
                SUPPORTED_JSON_SCHEMA_KEYWORDS.join(", ")
            ));
        }
    }
    let mut ty = match val.get("type") {
        Some(t) => Some(match t.as_str() {
            Some("object") => JsonType::Object,
            Some("array") => JsonType::Array,
            Some("string") => JsonType::String,
            Some("number") => JsonType::Number,
            Some("integer") => JsonType::Integer,
            Some("boolean") => JsonType::Boolean,
            Some("null") => JsonType::Null,
            _ => return Err("unsupported schema 'type'".into()),
        }),
        None => None,
    };
    let mut properties = Vec::new();
    if let Some(pv) = val.get("properties") {
        let JsonVal::Obj(entries) = pv else {
            return Err("'properties' must be an object".into());
        };
        for (k, v) in entries {
            properties.push((k.clone(), compile_schema(v)?));
        }
        ty = ty.or(Some(JsonType::Object));
    }
    let required = match val.get("required") {
        Some(JsonVal::Arr(arr)) => arr
            .iter()
            .map(|i| {
                i.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "'required' items must be strings".into())
            })
            .collect::<Result<Vec<_>, String>>()?,
        Some(_) => return Err("'required' must be an array".into()),
        None => Vec::new(),
    };
    let additional_properties =
        !matches!(val.get("additionalProperties"), Some(JsonVal::Bool(false)));
    let items = match val.get("items") {
        Some(it) => {
            ty = ty.or(Some(JsonType::Array));
            Some(Box::new(compile_schema(it)?))
        }
        None => None,
    };
    let enum_values = match val.get("enum") {
        Some(JsonVal::Arr(vals)) if !vals.is_empty() => Some(
            vals.iter()
                .map(JsonVal::to_literal)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Some(_) => return Err("'enum' must be a non-empty array".into()),
        None => None,
    };
    Ok(SchemaNode {
        ty,
        properties,
        required,
        additional_properties,
        items,
        enum_values,
    })
}

fn parse_json_val(b: &[u8], pos: &mut usize) -> Result<JsonVal, String> {
    skip_ws(b, pos);
    let &ch = b.get(*pos).ok_or("unexpected EOF")?;
    match ch {
        b'{' => {
            *pos += 1;
            let mut entries = Vec::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&b'}') {
                *pos += 1;
                return Ok(JsonVal::Obj(entries));
            }
            loop {
                skip_ws(b, pos);
                let mut key = String::new();
                if scan_string(b, pos, Some(&mut key)) != Ok(Status::Complete) {
                    return Err("bad key".into());
                }
                skip_ws(b, pos);
                if b.get(*pos) != Some(&b':') {
                    return Err("expected ':'".into());
                }
                *pos += 1;
                entries.push((key, parse_json_val(b, pos)?));
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b'}') => {
                        *pos += 1;
                        return Ok(JsonVal::Obj(entries));
                    }
                    _ => return Err("expected ',' or '}'".into()),
                }
            }
        }
        b'[' => {
            *pos += 1;
            let mut items = Vec::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&b']') {
                *pos += 1;
                return Ok(JsonVal::Arr(items));
            }
            loop {
                items.push(parse_json_val(b, pos)?);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b']') => {
                        *pos += 1;
                        return Ok(JsonVal::Arr(items));
                    }
                    _ => return Err("expected ',' or ']'".into()),
                }
            }
        }
        b'"' => {
            let mut s = String::new();
            (scan_string(b, pos, Some(&mut s)) == Ok(Status::Complete))
                .then_some(JsonVal::Str(s))
                .ok_or_else(|| "bad string".into())
        }
        b't' if b[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(JsonVal::Bool(true))
        }
        b'f' if b[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(JsonVal::Bool(false))
        }
        b'n' if b[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(JsonVal::Null)
        }
        b'-' | b'0'..=b'9' => {
            let start = *pos;
            if validate_number(b, pos, false) == Ok(Status::Complete) {
                core::str::from_utf8(&b[start..*pos])
                    .map(|s| JsonVal::Num(s.into()))
                    .map_err(|_| "bad UTF-8".into())
            } else {
                Err("bad number".into())
            }
        }
        _ => Err(format!("unexpected byte 0x{ch:02x}")),
    }
}

// ---------------------------------------------------------------------------
// Prefix-aware recursive-descent JSON Schema validator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Complete,
    Incomplete,
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while matches!(b.get(*pos), Some(b' ' | b'\t' | b'\r' | b'\n')) {
        *pos += 1;
    }
}

fn scan_string(b: &[u8], pos: &mut usize, mut out: Option<&mut String>) -> Result<Status, ()> {
    if b.get(*pos) != Some(&b'"') {
        return Err(());
    }
    *pos += 1;
    while let Some(&ch) = b.get(*pos) {
        *pos += 1;
        match ch {
            b'"' => return Ok(Status::Complete),
            b'\\' => {
                let Some(&esc) = b.get(*pos) else {
                    return Ok(Status::Incomplete);
                };
                *pos += 1;
                if esc == b'u' {
                    let start = *pos;
                    for _ in 0..4 {
                        match b.get(*pos) {
                            Some(&h) if h.is_ascii_hexdigit() => *pos += 1,
                            Some(_) => return Err(()),
                            None => return Ok(Status::Incomplete),
                        }
                    }
                    if let Some(buf) = out.as_deref_mut() {
                        let hex = core::str::from_utf8(&b[start..start + 4]).map_err(|_| ())?;
                        if let Some(c) = u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
                        {
                            buf.push(c);
                        }
                    }
                } else {
                    let mapped = match esc {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{08}',
                        b'f' => '\u{0C}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        _ => return Err(()),
                    };
                    if let Some(buf) = out.as_deref_mut() {
                        buf.push(mapped);
                    }
                }
            }
            0x00..=0x1F => return Err(()),
            _ => {
                if let Some(buf) = out.as_deref_mut() {
                    let start = *pos - 1;
                    if let Some(c) = core::str::from_utf8(&b[start..])
                        .map_err(|_| ())?
                        .chars()
                        .next()
                    {
                        buf.push(c);
                        *pos = start + c.len_utf8();
                    }
                }
            }
        }
    }
    Ok(Status::Incomplete)
}

fn validate_node(node: &SchemaNode, b: &[u8], pos: &mut usize) -> Result<Status, ()> {
    skip_ws(b, pos);
    if *pos == b.len() {
        return Ok(Status::Incomplete);
    }
    if let Some(allowed) = &node.enum_values {
        return validate_enum(allowed, b, pos);
    }
    match node.ty {
        Some(JsonType::Object) => validate_object(node, b, pos),
        Some(JsonType::Array) => validate_array(node, b, pos),
        Some(JsonType::String) => scan_string(b, pos, None),
        Some(JsonType::Number) => validate_number(b, pos, false),
        Some(JsonType::Integer) => validate_number(b, pos, true),
        Some(JsonType::Boolean) => {
            validate_lit(if b[*pos] == b't' { b"true" } else { b"false" }, b, pos)
        }
        Some(JsonType::Null) => validate_lit(b"null", b, pos),
        None => match b[*pos] {
            b'{' => validate_object(node, b, pos),
            b'[' => validate_array(node, b, pos),
            b'"' => scan_string(b, pos, None),
            b't' => validate_lit(b"true", b, pos),
            b'f' => validate_lit(b"false", b, pos),
            b'n' => validate_lit(b"null", b, pos),
            b'-' | b'0'..=b'9' => validate_number(b, pos, false),
            _ => Err(()),
        },
    }
}

fn validate_enum(allowed: &[String], b: &[u8], pos: &mut usize) -> Result<Status, ()> {
    let start = *pos;
    if b[start] == b'"' {
        let status = scan_string(b, pos, None)?;
        let slice = &b[start..*pos];
        let ok = match status {
            Status::Complete => allowed.iter().any(|l| l.as_bytes() == slice),
            Status::Incomplete => allowed.iter().any(|l| l.as_bytes().starts_with(slice)),
        };
        if ok { Ok(status) } else { Err(()) }
    } else {
        let mut end = start;
        while matches!(b.get(end), Some(&c) if !matches!(c, b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']'))
        {
            end += 1;
        }
        let slice = &b[start..end];
        if slice.is_empty() {
            return Err(());
        }
        if allowed.iter().any(|l| l.as_bytes() == slice) {
            *pos = end;
            Ok(Status::Complete)
        } else if end == b.len() && allowed.iter().any(|l| l.as_bytes().starts_with(slice)) {
            *pos = end;
            Ok(Status::Incomplete)
        } else {
            Err(())
        }
    }
}

fn validate_lit(target: &[u8], b: &[u8], pos: &mut usize) -> Result<Status, ()> {
    for &exp in target {
        match b.get(*pos) {
            Some(&c) if c == exp => *pos += 1,
            Some(_) => return Err(()),
            None => return Ok(Status::Incomplete),
        }
    }
    Ok(Status::Complete)
}

fn validate_digits(b: &[u8], pos: &mut usize) -> Result<Status, ()> {
    match b.get(*pos) {
        Some(b'0'..=b'9') => {
            while matches!(b.get(*pos), Some(b'0'..=b'9')) {
                *pos += 1;
            }
            Ok(Status::Complete)
        }
        Some(_) => Err(()),
        None => Ok(Status::Incomplete),
    }
}

fn validate_number(b: &[u8], pos: &mut usize, int_only: bool) -> Result<Status, ()> {
    if b.get(*pos) == Some(&b'-') {
        *pos += 1;
        if *pos == b.len() {
            return Ok(Status::Incomplete);
        }
    }
    match b.get(*pos) {
        Some(&b'0') => {
            *pos += 1;
            if matches!(b.get(*pos), Some(b'0'..=b'9')) {
                return Err(());
            }
        }
        Some(b'1'..=b'9') => {
            while matches!(b.get(*pos), Some(b'0'..=b'9')) {
                *pos += 1;
            }
        }
        _ => return Err(()),
    }
    if b.get(*pos) == Some(&b'.') {
        if int_only {
            return Err(());
        }
        *pos += 1;
        if validate_digits(b, pos)? == Status::Incomplete {
            return Ok(Status::Incomplete);
        }
    }
    if matches!(b.get(*pos), Some(b'e' | b'E')) {
        if int_only {
            return Err(());
        }
        *pos += 1;
        if matches!(b.get(*pos), Some(b'+' | b'-')) {
            *pos += 1;
        }
        return validate_digits(b, pos);
    }
    Ok(Status::Complete)
}

fn validate_array(node: &SchemaNode, b: &[u8], pos: &mut usize) -> Result<Status, ()> {
    if b.get(*pos) != Some(&b'[') {
        return Err(());
    }
    *pos += 1;
    skip_ws(b, pos);
    if *pos == b.len() {
        return Ok(Status::Incomplete);
    }
    if b[*pos] == b']' {
        *pos += 1;
        return Ok(Status::Complete);
    }
    let any = SchemaNode::any();
    let item_schema = node.items.as_deref().unwrap_or(&any);
    loop {
        if validate_node(item_schema, b, pos)? == Status::Incomplete {
            return Ok(Status::Incomplete);
        }
        skip_ws(b, pos);
        if *pos == b.len() {
            return Ok(Status::Incomplete);
        }
        match b[*pos] {
            b']' => {
                *pos += 1;
                return Ok(Status::Complete);
            }
            b',' => {
                *pos += 1;
                skip_ws(b, pos);
                if *pos == b.len() {
                    return Ok(Status::Incomplete);
                }
            }
            _ => return Err(()),
        }
    }
}

fn validate_object(node: &SchemaNode, b: &[u8], pos: &mut usize) -> Result<Status, ()> {
    if b.get(*pos) != Some(&b'{') {
        return Err(());
    }
    *pos += 1;
    let mut seen: Vec<String> = Vec::new();
    skip_ws(b, pos);
    if *pos == b.len() {
        return Ok(Status::Incomplete);
    }
    if b[*pos] == b'}' {
        return if node.required.is_empty() {
            *pos += 1;
            Ok(Status::Complete)
        } else {
            Err(())
        };
    }
    let any = SchemaNode::any();
    loop {
        if b.get(*pos) != Some(&b'"') {
            return Err(());
        }
        let (key_start, mut key) = (*pos, String::new());
        if scan_string(b, pos, Some(&mut key))? == Status::Incomplete {
            let raw = &b[key_start..*pos];
            if !node.additional_properties
                && !node
                    .properties
                    .iter()
                    .any(|(k, _)| !seen.contains(k) && json_quote(k).as_bytes().starts_with(raw))
            {
                return Err(());
            }
            return Ok(Status::Incomplete);
        }
        if seen.contains(&key) {
            return Err(());
        }
        let prop = match node.properties.iter().find(|(k, _)| k == &key) {
            Some((_, s)) => s,
            None if node.additional_properties => &any,
            None => return Err(()),
        };
        seen.push(key);
        skip_ws(b, pos);
        if *pos == b.len() {
            return Ok(Status::Incomplete);
        }
        if b[*pos] != b':' {
            return Err(());
        }
        *pos += 1;
        if validate_node(prop, b, pos)? == Status::Incomplete {
            return Ok(Status::Incomplete);
        }
        skip_ws(b, pos);
        if *pos == b.len() {
            return Ok(Status::Incomplete);
        }
        match b[*pos] {
            b'}' => {
                if !node.required.iter().all(|r| seen.contains(r)) {
                    return Err(());
                }
                *pos += 1;
                return Ok(Status::Complete);
            }
            b',' => {
                if !node.additional_properties && seen.len() >= node.properties.len() {
                    return Err(());
                }
                *pos += 1;
                skip_ws(b, pos);
                if *pos == b.len() {
                    return Ok(Status::Incomplete);
                }
            }
            _ => return Err(()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const ORDER_SCHEMA: &str = r#"{"type":"object","additionalProperties":false,"required":["id","status","items","meta"],"properties":{"id":{"type":"integer"},"status":{"type":"string","enum":["pending","shipped","cancelled"]},"discount":{"type":"number"},"urgent":{"type":"boolean"},"note":{"type":"null"},"items":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["sku","qty"],"properties":{"sku":{"type":"string"},"qty":{"type":"integer"}}}},"meta":{"type":"object","additionalProperties":false,"required":["region"],"properties":{"region":{"type":"string","enum":["us","eu"]}}}}}"#;

    #[test]
    fn validates_nested_objects_required_fields_enums_and_typed_arrays() {
        let fsm = JsonSchemaFsm::from_schema_json(ORDER_SCHEMA).unwrap();
        let valid = r#"{"id": 42, "status": "shipped", "discount": 12.5, "urgent": true, "note": null, "items": [{"sku": "A-1", "qty": 3}], "meta": {"region": "us"}}"#;
        for i in 0..=valid.len() {
            assert!(
                fsm.is_prefix_valid(&valid[..i]),
                "failed at {i}: {:?}",
                &valid[..i]
            );
        }
        assert!(fsm.is_complete_valid(valid));
        assert!(!fsm.is_complete_valid(&valid[..valid.len() - 1]));
    }

    #[test]
    fn rejects_missing_required_unknown_keys_bad_enums_and_wrong_types() {
        let fsm = JsonSchemaFsm::from_schema_json(ORDER_SCHEMA).unwrap();
        for bad in [
            "{}",
            r#"{"unknown""#,
            r#"{"z"#,
            r#"{"status": "paid""#,
            r#"{"status": "p""#,
            r#"{"id": 1.5"#,
            r#"{"id": 1e2"#,
            r#"{"items": [123]"#,
            r#"{"items": [{"sku": "X"}]"#,
            r#"{"items": [{"sku": "X", "qty": "two"}]"#,
            r#"{"meta": {"region": "ap"}}"#,
        ] {
            assert!(!fsm.is_prefix_valid(bad), "expected reject: {bad}");
        }
        assert!(!fsm.is_complete_valid(r#"{"id": 1, "status": "pending"}"#));
        assert!(fsm.is_prefix_valid(r#"{"st"#));
        assert!(fsm.is_prefix_valid(r#"{"status": "pen"#));
        assert!(fsm.is_prefix_valid(r#"{"discount": 1.5e-2"#));

        let mini = JsonSchemaFsm::from_schema_json(
            r#"{"type":"object","additionalProperties":false,"required":["a"],"properties":{"a":{"type":"integer"}}}"#,
        ).unwrap();
        assert!(!mini.is_prefix_valid(r#"{"a": 1,"#));
        assert!(mini.is_complete_valid(r#"{"a": 1}"#));
    }

    #[test]
    fn parses_openai_response_format_wrapper_and_primitive_enums() {
        let wrapped = r#"{"type":"json_schema","json_schema":{"name":"rating","strict":true,"schema":{"type":"object","additionalProperties":false,"required":["score","ok"],"properties":{"score":{"type":"integer","enum":[1,2,10]},"ok":{"type":"boolean","enum":[true]}}}}}"#;
        let fsm = JsonSchemaFsm::from_schema_json(wrapped).unwrap();
        assert!(fsm.is_complete_valid(r#"{"score": 10, "ok": true}"#));
        assert!(fsm.is_complete_valid(r#"{"score": 1, "ok": true}"#));
        assert!(!fsm.is_prefix_valid(r#"{"score": 3"#));
        assert!(!fsm.is_prefix_valid(r#"{"score": 1, "ok": false"#));
    }

    #[test]
    fn mask_logits_for_vocab_filters_small_and_large_vocabularies() {
        let fsm = JsonSchemaFsm::from_schema_json(
            r#"{"type":"object","additionalProperties":false,"required":["level"],"properties":{"level":{"type":"string","enum":["low","high"]}}}"#,
        ).unwrap();
        let vocab = vec![
            "\"low\"".into(),
            "\"high\"".into(),
            "\"medium\"".into(),
            "123".into(),
            "{".into(),
        ];
        let mut logits = vec![1.0, 2.0, 9.0, 8.0, 5.0];
        fsm.mask_logits_for_vocab(r#"{"level": "#, &vocab, &mut logits);
        assert!(logits[0].is_finite() && logits[1].is_finite());
        assert!(
            logits[2..]
                .iter()
                .all(|v| v.is_infinite() && v.is_sign_negative())
        );

        let mut big_vocab: Vec<String> = (0..5000).map(|i| format!("bad_{i}")).collect();
        big_vocab[4999] = "\"high\"".into();
        let mut big_logits = vec![5.0_f32; 5000];
        big_logits[4999] = -1.0;
        fsm.mask_logits_for_vocab(r#"{"level": "#, &big_vocab, &mut big_logits);
        assert!(big_logits[4999].is_finite());
        assert_eq!(big_logits.iter().filter(|v| v.is_finite()).count(), 1);
    }
}
