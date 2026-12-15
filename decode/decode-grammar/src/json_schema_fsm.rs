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

/// Compiled JSON Schema node supporting nested objects, typed arrays, enums, unions,
/// `$ref`/`$defs`, `allOf`, `const`, and string/array/numeric bounds.
#[derive(Clone, Debug)]
pub struct SchemaNode {
    pub ty: Option<JsonType>,
    pub properties: Vec<(String, SchemaNode)>,
    pub required: Vec<String>,
    pub additional_properties: bool,
    pub items: Option<Box<SchemaNode>>,
    /// Allowed enum/const values encoded as canonical JSON literal strings.
    pub enum_values: Option<Vec<String>>,
    /// `anyOf` union branches (valid if at least one branch matches).
    pub any_of: Option<Vec<SchemaNode>>,
    /// `oneOf` exclusive union branches (valid on completion if exactly one branch matches).
    pub one_of: Option<Vec<SchemaNode>>,
    pub min_length: Option<usize>,
    pub max_length: Option<usize>,
    pub min_items: Option<usize>,
    pub max_items: Option<usize>,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub exclusive_minimum: Option<f64>,
    pub exclusive_maximum: Option<f64>,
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
            any_of: None,
            one_of: None,
            min_length: None,
            max_length: None,
            min_items: None,
            max_items: None,
            minimum: None,
            maximum: None,
            exclusive_minimum: None,
            exclusive_maximum: None,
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
        let unwrapped = unwrap_openai_schema(&val);
        let mut ref_stack = Vec::new();
        Ok(Self {
            root: compile_schema(unwrapped, unwrapped, &mut ref_stack)?,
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
        && val.get("const").is_none()
        && val.get("items").is_none()
        && val.get("anyOf").is_none()
        && val.get("oneOf").is_none()
        && val.get("allOf").is_none()
        && val.get("$ref").is_none()
    {
        if let Some(inner) = val.get("schema") {
            return inner;
        }
    }
    val
}

/// TV-20: Explicit declaration of JSON Schema keywords enforced by [`JsonSchemaFsm`].
/// Supports full OpenAI Structured Outputs subset (`$defs`/`definitions`, local `$ref`, `anyOf`,
/// `oneOf`, `allOf`, `const`, `enum`, `minLength`/`maxLength`, `minItems`/`maxItems`,
/// `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`, type arrays) while explicitly
/// rejecting unsupported constraint keywords (`not`, `pattern`, `patternProperties`, `format`,
/// `if`/`then`/`else`, etc.) fail-closed rather than silently ignoring them.
pub const SUPPORTED_JSON_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "$defs",
    "definitions",
    "$ref",
    "anyOf",
    "oneOf",
    "allOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "title",
    "description",
    "default",
    "$schema",
    "name",
    "strict",
    "schema",
];

const UNSUPPORTED_CONSTRAINT_KEYWORDS: &[&str] = &[
    "not",
    "pattern",
    "patternProperties",
    "multipleOf",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "format",
    "if",
    "then",
    "else",
    "dependentRequired",
    "dependentSchemas",
];

fn parse_json_type_name(s: &str) -> Result<JsonType, String> {
    match s {
        "object" => Ok(JsonType::Object),
        "array" => Ok(JsonType::Array),
        "string" => Ok(JsonType::String),
        "number" => Ok(JsonType::Number),
        "integer" => Ok(JsonType::Integer),
        "boolean" => Ok(JsonType::Boolean),
        "null" => Ok(JsonType::Null),
        _ => Err(format!("unsupported schema 'type' `{s}`")),
    }
}

fn parse_nonneg_usize(v: &JsonVal, key: &str) -> Result<usize, String> {
    let JsonVal::Num(s) = v else {
        return Err(format!("'{key}' must be a non-negative integer"));
    };
    s.parse::<usize>()
        .map_err(|_| format!("'{key}' must be a non-negative integer"))
}

fn parse_bound_f64(v: &JsonVal, key: &str) -> Result<f64, String> {
    let JsonVal::Num(s) = v else {
        return Err(format!("'{key}' must be a finite number"));
    };
    let f = s
        .parse::<f64>()
        .map_err(|_| format!("'{key}' must be a finite number"))?;
    if !f.is_finite() {
        return Err(format!("'{key}' must be a finite number"));
    }
    Ok(f)
}

fn resolve_local_ref<'a>(root: &'a JsonVal, ref_str: &str) -> Result<&'a JsonVal, String> {
    let Some(pointer) = ref_str.strip_prefix("#/") else {
        return Err(format!(
            "only local JSON Pointer $ref ('#/...') is supported, got `{ref_str}`"
        ));
    };
    let mut cur = root;
    for raw_seg in pointer.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur
            .get(&seg)
            .ok_or_else(|| format!("unresolved local $ref `{ref_str}` at segment `{seg}`"))?;
    }
    Ok(cur)
}

fn merge_schema_nodes(mut base: SchemaNode, other: SchemaNode) -> Result<SchemaNode, String> {
    if let Some(ot) = other.ty {
        match base.ty {
            None => base.ty = Some(ot),
            Some(bt) if bt == ot => {}
            Some(JsonType::Number) if ot == JsonType::Integer => base.ty = Some(JsonType::Integer),
            Some(JsonType::Integer) if ot == JsonType::Number => {}
            Some(bt) => {
                return Err(format!("incompatible 'allOf' types: {bt:?} vs {ot:?}"));
            }
        }
    }
    for (k, v) in other.properties {
        if let Some(existing) = base.properties.iter_mut().find(|(ek, _)| ek == &k) {
            let prev = std::mem::replace(&mut existing.1, SchemaNode::any());
            existing.1 = merge_schema_nodes(prev, v)?;
        } else {
            base.properties.push((k, v));
        }
    }
    for req in other.required {
        if !base.required.contains(&req) {
            base.required.push(req);
        }
    }
    base.additional_properties = base.additional_properties && other.additional_properties;
    if let Some(oi) = other.items {
        base.items = match base.items {
            None => Some(oi),
            Some(bi) => Some(Box::new(merge_schema_nodes(*bi, *oi)?)),
        };
    }
    if let Some(oe) = other.enum_values {
        base.enum_values = match base.enum_values {
            None => Some(oe),
            Some(be) => {
                let inter: Vec<String> = be.into_iter().filter(|x| oe.contains(x)).collect();
                if inter.is_empty() {
                    return Err("empty intersection of 'enum'/'const' in 'allOf'".into());
                }
                Some(inter)
            }
        };
    }
    if other.any_of.is_some() {
        base.any_of = other.any_of;
    }
    if other.one_of.is_some() {
        base.one_of = other.one_of;
    }
    base.min_length = match (base.min_length, other.min_length) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    base.max_length = match (base.max_length, other.max_length) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    base.min_items = match (base.min_items, other.min_items) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    base.max_items = match (base.max_items, other.max_items) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    base.minimum = match (base.minimum, other.minimum) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    base.maximum = match (base.maximum, other.maximum) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    base.exclusive_minimum = match (base.exclusive_minimum, other.exclusive_minimum) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    base.exclusive_maximum = match (base.exclusive_maximum, other.exclusive_maximum) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    Ok(base)
}

fn compile_schema(
    val: &JsonVal,
    root: &JsonVal,
    ref_stack: &mut Vec<String>,
) -> Result<SchemaNode, String> {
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

    let mut base_node = if let Some(ref_val) = val.get("$ref") {
        let ref_str = ref_val
            .as_str()
            .ok_or_else(|| "'$ref' must be a string".to_string())?;
        if ref_stack.iter().any(|r| r == ref_str) {
            return Err(format!("cyclic '$ref' detected: `{ref_str}`"));
        }
        let target = resolve_local_ref(root, ref_str)?;
        ref_stack.push(ref_str.to_string());
        let compiled = compile_schema(target, root, ref_stack);
        ref_stack.pop();
        compiled?
    } else {
        SchemaNode::any()
    };

    if let Some(all_of_val) = val.get("allOf") {
        let JsonVal::Arr(subs) = all_of_val else {
            return Err("'allOf' must be an array".into());
        };
        if subs.is_empty() {
            return Err("'allOf' must be non-empty".into());
        }
        for sub in subs {
            let compiled = compile_schema(sub, root, ref_stack)?;
            base_node = merge_schema_nodes(base_node, compiled)?;
        }
    }

    let mut ty = base_node.ty;
    let mut any_of = base_node.any_of.clone();
    if let Some(t) = val.get("type") {
        match t {
            JsonVal::Str(s) => {
                ty = Some(parse_json_type_name(s)?);
            }
            JsonVal::Arr(arr) if !arr.is_empty() => {
                let mut branches = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| "'type' array items must be strings".to_string())?;
                    let mut n = SchemaNode::any();
                    n.ty = Some(parse_json_type_name(s)?);
                    branches.push(n);
                }
                any_of = Some(branches);
            }
            _ => return Err("unsupported schema 'type'".into()),
        }
    }

    let mut properties = base_node.properties;
    if let Some(pv) = val.get("properties") {
        let JsonVal::Obj(entries) = pv else {
            return Err("'properties' must be an object".into());
        };
        for (k, v) in entries {
            let compiled = compile_schema(v, root, ref_stack)?;
            if let Some(existing) = properties.iter_mut().find(|(ek, _)| ek == k) {
                existing.1 = compiled;
            } else {
                properties.push((k.clone(), compiled));
            }
        }
        ty = ty.or(Some(JsonType::Object));
    }

    let mut required = base_node.required;
    if let Some(req_v) = val.get("required") {
        let JsonVal::Arr(arr) = req_v else {
            return Err("'required' must be an array".into());
        };
        for item in arr {
            let name = item
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| "'required' items must be strings".to_string())?;
            if !required.contains(&name) {
                required.push(name);
            }
        }
    }

    let additional_properties = match val.get("additionalProperties") {
        Some(JsonVal::Bool(false)) => false,
        Some(JsonVal::Bool(true)) => true,
        None => base_node.additional_properties,
        Some(_) => base_node.additional_properties,
    };

    let items = match val.get("items") {
        Some(it) => {
            ty = ty.or(Some(JsonType::Array));
            Some(Box::new(compile_schema(it, root, ref_stack)?))
        }
        None => base_node.items,
    };

    let mut enum_values = base_node.enum_values;
    if let Some(ev) = val.get("enum") {
        let JsonVal::Arr(vals) = ev else {
            return Err("'enum' must be a non-empty array".into());
        };
        if vals.is_empty() {
            return Err("'enum' must be a non-empty array".into());
        }
        enum_values = Some(
            vals.iter()
                .map(JsonVal::to_literal)
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    if let Some(cv) = val.get("const") {
        enum_values = Some(vec![cv.to_literal()?]);
    }

    if let Some(ao) = val.get("anyOf") {
        let JsonVal::Arr(subs) = ao else {
            return Err("'anyOf' must be a non-empty array".into());
        };
        if subs.is_empty() {
            return Err("'anyOf' must be a non-empty array".into());
        }
        let mut branches = Vec::with_capacity(subs.len());
        for sub in subs {
            branches.push(compile_schema(sub, root, ref_stack)?);
        }
        any_of = Some(branches);
    }

    let one_of = if let Some(oo) = val.get("oneOf") {
        let JsonVal::Arr(subs) = oo else {
            return Err("'oneOf' must be a non-empty array".into());
        };
        if subs.is_empty() {
            return Err("'oneOf' must be a non-empty array".into());
        }
        let mut branches = Vec::with_capacity(subs.len());
        for sub in subs {
            branches.push(compile_schema(sub, root, ref_stack)?);
        }
        Some(branches)
    } else {
        base_node.one_of
    };

    let min_length = match val.get("minLength") {
        Some(v) => Some(parse_nonneg_usize(v, "minLength")?),
        None => base_node.min_length,
    };
    let max_length = match val.get("maxLength") {
        Some(v) => Some(parse_nonneg_usize(v, "maxLength")?),
        None => base_node.max_length,
    };
    if let (Some(lo), Some(hi)) = (min_length, max_length) {
        if lo > hi {
            return Err("schema has minLength > maxLength".into());
        }
    }
    let min_items = match val.get("minItems") {
        Some(v) => Some(parse_nonneg_usize(v, "minItems")?),
        None => base_node.min_items,
    };
    let max_items = match val.get("maxItems") {
        Some(v) => Some(parse_nonneg_usize(v, "maxItems")?),
        None => base_node.max_items,
    };
    if let (Some(lo), Some(hi)) = (min_items, max_items) {
        if lo > hi {
            return Err("schema has minItems > maxItems".into());
        }
    }
    let minimum = match val.get("minimum") {
        Some(v) => Some(parse_bound_f64(v, "minimum")?),
        None => base_node.minimum,
    };
    let maximum = match val.get("maximum") {
        Some(v) => Some(parse_bound_f64(v, "maximum")?),
        None => base_node.maximum,
    };
    let exclusive_minimum = match val.get("exclusiveMinimum") {
        Some(v) => Some(parse_bound_f64(v, "exclusiveMinimum")?),
        None => base_node.exclusive_minimum,
    };
    let exclusive_maximum = match val.get("exclusiveMaximum") {
        Some(v) => Some(parse_bound_f64(v, "exclusiveMaximum")?),
        None => base_node.exclusive_maximum,
    };

    Ok(SchemaNode {
        ty,
        properties,
        required,
        additional_properties,
        items,
        enum_values,
        any_of,
        one_of,
        min_length,
        max_length,
        min_items,
        max_items,
        minimum,
        maximum,
        exclusive_minimum,
        exclusive_maximum,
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
    if let Some(branches) = &node.any_of {
        let mut best_complete: Option<usize> = None;
        let mut saw_incomplete = false;
        for br in branches {
            let mut sub_pos = *pos;
            match validate_node(br, b, &mut sub_pos) {
                Ok(Status::Complete) => {
                    if best_complete.is_none_or(|best| sub_pos > best) {
                        best_complete = Some(sub_pos);
                    }
                }
                Ok(Status::Incomplete) => saw_incomplete = true,
                Err(()) => {}
            }
        }
        if let Some(end_pos) = best_complete {
            *pos = end_pos;
            return Ok(Status::Complete);
        }
        return if saw_incomplete {
            *pos = b.len();
            Ok(Status::Incomplete)
        } else {
            Err(())
        };
    }
    if let Some(branches) = &node.one_of {
        let mut complete_matches: Vec<usize> = Vec::new();
        let mut saw_incomplete = false;
        for br in branches {
            let mut sub_pos = *pos;
            match validate_node(br, b, &mut sub_pos) {
                Ok(Status::Complete) => complete_matches.push(sub_pos),
                Ok(Status::Incomplete) => saw_incomplete = true,
                Err(()) => {}
            }
        }
        if complete_matches.len() == 1 && !saw_incomplete {
            *pos = complete_matches[0];
            return Ok(Status::Complete);
        }
        if complete_matches.len() == 1 && saw_incomplete {
            // If trailing bytes remain after the matched value (e.g. `,` or `}`), the value is delimited.
            let end_pos = complete_matches[0];
            if end_pos < b.len() {
                *pos = end_pos;
                return Ok(Status::Complete);
            }
            *pos = b.len();
            return Ok(Status::Incomplete);
        }
        if saw_incomplete {
            *pos = b.len();
            return Ok(Status::Incomplete);
        }
        return Err(());
    }
    if let Some(allowed) = &node.enum_values {
        return validate_enum(allowed, b, pos);
    }
    match node.ty {
        Some(JsonType::Object) => validate_object(node, b, pos),
        Some(JsonType::Array) => validate_array(node, b, pos),
        Some(JsonType::String) => validate_string_bounded(node, b, pos),
        Some(JsonType::Number) => validate_number_bounded(node, b, pos, false),
        Some(JsonType::Integer) => validate_number_bounded(node, b, pos, true),
        Some(JsonType::Boolean) => {
            validate_lit(if b[*pos] == b't' { b"true" } else { b"false" }, b, pos)
        }
        Some(JsonType::Null) => validate_lit(b"null", b, pos),
        None => match b[*pos] {
            b'{' => validate_object(node, b, pos),
            b'[' => validate_array(node, b, pos),
            b'"' => validate_string_bounded(node, b, pos),
            b't' => validate_lit(b"true", b, pos),
            b'f' => validate_lit(b"false", b, pos),
            b'n' => validate_lit(b"null", b, pos),
            b'-' | b'0'..=b'9' => validate_number_bounded(node, b, pos, false),
            _ => Err(()),
        },
    }
}

fn validate_string_bounded(node: &SchemaNode, b: &[u8], pos: &mut usize) -> Result<Status, ()> {
    if node.min_length.is_none() && node.max_length.is_none() {
        return scan_string(b, pos, None);
    }
    let mut decoded = String::new();
    let status = scan_string(b, pos, Some(&mut decoded))?;
    let char_len = decoded.chars().count();
    if let Some(max_len) = node.max_length {
        if char_len > max_len {
            return Err(());
        }
    }
    if status == Status::Complete {
        if let Some(min_len) = node.min_length {
            if char_len < min_len {
                return Err(());
            }
        }
    }
    Ok(status)
}

fn number_satisfies_bounds(node: &SchemaNode, val: f64) -> bool {
    if let Some(min_v) = node.minimum {
        if val < min_v {
            return false;
        }
    }
    if let Some(max_v) = node.maximum {
        if val > max_v {
            return false;
        }
    }
    if let Some(emin) = node.exclusive_minimum {
        if val <= emin {
            return false;
        }
    }
    if let Some(emax) = node.exclusive_maximum {
        if val >= emax {
            return false;
        }
    }
    true
}

fn validate_number_bounded(
    node: &SchemaNode,
    b: &[u8],
    pos: &mut usize,
    int_only: bool,
) -> Result<Status, ()> {
    let start = *pos;
    if b.get(start) == Some(&b'-') {
        let nonneg_only = node.minimum.is_some_and(|m| m >= 0.0)
            || node.exclusive_minimum.is_some_and(|m| m >= 0.0);
        if nonneg_only {
            return Err(());
        }
    }
    let status = validate_number(b, pos, int_only)?;
    let has_bounds = node.minimum.is_some()
        || node.maximum.is_some()
        || node.exclusive_minimum.is_some()
        || node.exclusive_maximum.is_some();
    if !has_bounds || status == Status::Incomplete {
        return Ok(status);
    }
    let slice = core::str::from_utf8(&b[start..*pos]).map_err(|_| ())?;
    let val = slice.parse::<f64>().map_err(|_| ())?;
    if !val.is_finite() {
        return Err(());
    }
    if number_satisfies_bounds(node, val) {
        return Ok(Status::Complete);
    }
    // If delimited by a following byte (`,`, `}`, `]`, whitespace), the number is finished -> reject!
    if *pos < b.len() {
        return Err(());
    }
    // At end of prefix buffer: check if extending with more digits can still satisfy bounds.
    if int_only {
        if val > 0.0
            && (node.maximum.is_some_and(|m| val > m)
                || node.exclusive_maximum.is_some_and(|m| val >= m))
        {
            return Err(());
        }
        if val < 0.0
            && (node.minimum.is_some_and(|m| val < m)
                || node.exclusive_minimum.is_some_and(|m| val <= m))
        {
            return Err(());
        }
    }
    // Could still become valid when more digits arrive; report Incomplete so prefix is valid
    // while `is_complete_valid` rejects the out-of-bounds value.
    Ok(Status::Incomplete)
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
        if node.min_items.is_some_and(|min_i| min_i > 0) {
            return Err(());
        }
        *pos += 1;
        return Ok(Status::Complete);
    }
    if node.max_items == Some(0) {
        return Err(());
    }
    let any = SchemaNode::any();
    let item_schema = node.items.as_deref().unwrap_or(&any);
    let mut item_count = 0_usize;
    loop {
        if validate_node(item_schema, b, pos)? == Status::Incomplete {
            return Ok(Status::Incomplete);
        }
        item_count += 1;
        skip_ws(b, pos);
        if *pos == b.len() {
            return Ok(Status::Incomplete);
        }
        match b[*pos] {
            b']' => {
                if node.min_items.is_some_and(|min_i| item_count < min_i) {
                    return Err(());
                }
                *pos += 1;
                return Ok(Status::Complete);
            }
            b',' => {
                if node.max_items.is_some_and(|max_i| item_count >= max_i) {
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

    #[test]
    fn supports_defs_ref_anyof_oneof_allof_const_and_bounds_while_failing_closed_on_unsupported() {
        let pydantic_schema = r##"{
            "$defs": {
                "Tag": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 6
                },
                "BaseMeta": {
                    "type": "object",
                    "properties": {
                        "version": { "const": 2 }
                    },
                    "required": ["version"]
                }
            },
            "type": "object",
            "additionalProperties": false,
            "required": ["kind", "score", "note", "tags", "meta", "choice"],
            "properties": {
                "kind": { "const": "audit" },
                "score": { "type": "integer", "minimum": 10, "maximum": 100 },
                "note": { "anyOf": [ { "type": "string", "minLength": 1 }, { "type": "null" } ] },
                "tags": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 2,
                    "items": { "$ref": "#/$defs/Tag" }
                },
                "meta": {
                    "allOf": [
                        { "$ref": "#/$defs/BaseMeta" },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": { "env": { "type": "string", "enum": ["prod", "dev"] } },
                            "required": ["env"]
                        }
                    ]
                },
                "choice": {
                    "oneOf": [
                        { "type": "boolean" },
                        { "type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 5 }
                    ]
                }
            }
        }"##;
        let fsm = JsonSchemaFsm::from_schema_json(pydantic_schema).unwrap();
        let valid_null_note = r#"{"kind": "audit", "score": 50, "note": null, "tags": ["rust", "gpu"], "meta": {"version": 2, "env": "prod"}, "choice": 4}"#;
        for i in 0..=valid_null_note.len() {
            assert!(
                fsm.is_prefix_valid(&valid_null_note[..i]),
                "prefix failed at {i}: {:?}",
                &valid_null_note[..i]
            );
        }
        assert!(fsm.is_complete_valid(valid_null_note));

        let valid_str_note = r#"{"kind": "audit", "score": 10, "note": "ok", "tags": ["tv"], "meta": {"version": 2, "env": "dev"}, "choice": true}"#;
        assert!(fsm.is_complete_valid(valid_str_note));

        // Prefix `"score": 5` must stay valid so `"score": 50` can be generated,
        // while delimited `"score": 5,` and out-of-range `"score": 101` or `"score": -` are rejected.
        assert!(fsm.is_prefix_valid(r#"{"kind": "audit", "score": 5"#));
        assert!(!fsm.is_prefix_valid(r#"{"kind": "audit", "score": 5,"#));
        assert!(!fsm.is_prefix_valid(r#"{"kind": "audit", "score": 101"#));
        assert!(!fsm.is_prefix_valid(r#"{"kind": "audit", "score": -"#));
        assert!(!fsm.is_prefix_valid(r#"{"kind": "other""#));
        assert!(!fsm.is_prefix_valid(r#"{"kind": "audit", "score": 10, "note": ""}"#));
        assert!(!fsm.is_prefix_valid(r#"{"kind": "audit", "score": 10, "note": null, "tags": []"#));
        assert!(
            !fsm.is_prefix_valid(r#"{"kind": "audit", "score": 10, "note": null, "tags": ["a"]"#)
        );
        assert!(
            !fsm.is_prefix_valid(
                r#"{"kind": "audit", "score": 10, "note": null, "tags": ["abcdefg""#
            )
        );
        assert!(!fsm.is_prefix_valid(
            r#"{"kind": "audit", "score": 10, "note": null, "tags": ["ab", "cd","#
        ));
        assert!(!fsm.is_complete_valid(r#"{"kind": "audit", "score": 10, "note": null, "tags": ["ab"], "meta": {"version": 2, "env": "prod"}, "choice": 5}"#));
        assert!(!fsm.is_complete_valid(r#"{"kind": "audit", "score": 10, "note": null, "tags": ["ab"], "meta": {"version": 2, "env": "prod"}, "choice": 0}"#));

        // Cyclic $ref, remote $ref, and unsupported regex/pattern keywords MUST fail closed!
        assert!(
            JsonSchemaFsm::from_schema_json(
                r##"{"$defs":{"A":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"}"##
            )
            .is_err()
        );
        assert!(
            JsonSchemaFsm::from_schema_json(r#"{"$ref":"https://example.com/schema.json"}"#)
                .is_err()
        );
        assert!(
            JsonSchemaFsm::from_schema_json(r#"{"type":"string","pattern":"^[a-z]+$"}"#).is_err()
        );
        assert!(
            JsonSchemaFsm::from_schema_json(
                r#"{"type":"object","patternProperties":{"^x":{"type":"string"}}}"#
            )
            .is_err()
        );
    }
}
