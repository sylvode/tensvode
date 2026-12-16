//! Multi-turn Coding Agent GPU prefix-state LRU cache with `<|im_end|>` boundary
//! snapshotting, strict `IsolationDomainId` isolation, and streaming JSON / `<tool_call>`
//! constrained decoding for `ResidentQwen4MetalDriver`.

#[allow(unused_imports)]
pub(crate) use crate::qwen4_prefix_cache::{
    BoundedPrefixLruCache, PrefixSnapshotHandle, collect_pinned_prefix_boundaries,
    prefix_cache_max_slots, resolve_shared_prefix_hint_boundary,
};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::TokenId;

#[path = "agent_cache_state_key.rs"]
mod agent_cache_state_key;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) use agent_cache_state_key::Qwen4PrefixLruCache;
#[cfg(test)]
use agent_cache_state_key::parse_think_budget;
#[allow(unused_imports)]
pub(crate) use agent_cache_state_key::{
    MAX_PREFIX_SNAPSHOTS, MIN_PREFIX_MATCH_LEN, PREFILL_CANCEL_CHUNK, REP_PENALTY_WINDOW,
    active_isolation_domain_id, apply_presence_frequency_penalties, apply_repetition_penalty,
    find_reusable_prefix_boundary, find_second_to_last_im_end_boundary, json_grammar_enabled,
    prefix_cache_enabled, sample_token_with_top_p_min_p, trim_at_stop_sequence,
};
#[allow(unused_imports)]
pub use agent_cache_state_key::{Qwen4GenerateOptions, prompt_expects_thinking};

#[allow(dead_code)]
const GRAMMAR_TOP_K: usize = 64;
const MAX_JSON_DEPTH: usize = 64;
const OPEN_TAG: &[u8] = b"<tool_call>";
const CLOSE_TAG: &[u8] = b"</tool_call>";
/// Chunk size (in tokens) between stop-sequence checks during speculative decoding.
#[allow(dead_code)]
const SPECULATIVE_STOP_CHUNK: usize = 16;

// ============================================================================
// Streaming JSON / <tool_call>...</tool_call> Constrained Decoding Validator
// ============================================================================

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Outer {
    Start,
    OpenTag(usize),
    AfterOpen,
    InJson,
    AfterJson,
    CloseTag(usize),
    Done,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Obj {
    KeyOrClose,
    Key,
    Colon,
    Value,
    CommaOrClose,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arr {
    ValueOrClose,
    Value,
    CommaOrClose,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctx {
    Obj(Obj),
    Arr(Arr),
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Esc {
    None,
    Slash,
    Uni(u8),
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Num {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDig,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Step,
    Value,
    Str { key: bool, esc: Esc },
    Lit(&'static [u8], usize),
    Num(Num),
}

/// Zero-dependency streaming validator enforcing valid RFC-8259 JSON object syntax
/// with optional `<tool_call>...</tool_call>` wrapper tags.
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct StreamingToolJsonValidator {
    phase: Outer,
    wrapped: bool,
    stack: Vec<Ctx>,
    mode: Mode,
    allowed_top_keys: Option<Vec<String>>,
    required_top_keys: Vec<String>,
    seen_top_keys: Vec<String>,
    cur_key_buf: Vec<u8>,
}

#[allow(dead_code)]
impl StreamingToolJsonValidator {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            phase: Outer::Start,
            wrapped: false,
            stack: Vec::with_capacity(8),
            mode: Mode::Step,
            allowed_top_keys: None,
            required_top_keys: Vec::new(),
            seen_top_keys: Vec::new(),
            cur_key_buf: Vec::new(),
        }
    }

    /// Creates a streaming JSON validator optionally constrained by top-level `"properties"` and
    /// `"required"` keys parsed from an OpenAI `response_format.json_schema.schema` JSON string.
    #[must_use]
    pub(crate) fn for_schema(schema_json: Option<&str>) -> Self {
        let mut v = Self::new();
        if let Some(raw) = schema_json {
            let (props, req) = extract_top_level_schema_keys(raw);
            if !props.is_empty() {
                v.allowed_top_keys = Some(props);
            }
            v.required_top_keys = req;
        }
        v
    }

    #[must_use]
    pub(crate) fn is_complete(&self) -> bool {
        self.phase == Outer::Done
    }

    #[must_use]
    pub(crate) fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        self.clone().push_bytes(bytes)
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.push_byte(b))
    }

    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    fn push_byte(&mut self, b: u8) -> bool {
        match self.phase {
            Outer::Start if Self::is_ws(b) => true,
            Outer::Start if b == b'{' => {
                self.wrapped = false;
                self.phase = Outer::InJson;
                self.stack.push(Ctx::Obj(Obj::KeyOrClose));
                self.mode = Mode::Step;
                true
            }
            Outer::Start if b == OPEN_TAG[0] => {
                self.phase = Outer::OpenTag(1);
                true
            }
            Outer::OpenTag(i) if b == OPEN_TAG[i] => {
                self.phase = if i + 1 == OPEN_TAG.len() {
                    Outer::AfterOpen
                } else {
                    Outer::OpenTag(i + 1)
                };
                true
            }
            Outer::AfterOpen if Self::is_ws(b) => true,
            Outer::AfterOpen if b == b'{' => {
                self.wrapped = true;
                self.phase = Outer::InJson;
                self.stack.push(Ctx::Obj(Obj::KeyOrClose));
                self.mode = Mode::Step;
                true
            }
            Outer::InJson => self.push_json(b),
            Outer::AfterJson if Self::is_ws(b) => true,
            Outer::AfterJson if b == CLOSE_TAG[0] => {
                self.phase = Outer::CloseTag(1);
                true
            }
            Outer::CloseTag(i) if b == CLOSE_TAG[i] => {
                self.phase = if i + 1 == CLOSE_TAG.len() {
                    Outer::Done
                } else {
                    Outer::CloseTag(i + 1)
                };
                true
            }
            Outer::Done => Self::is_ws(b),
            _ => false,
        }
    }

    fn finish_value(&mut self) {
        self.mode = Mode::Step;
        match self.stack.last_mut() {
            Some(Ctx::Obj(e)) => *e = Obj::CommaOrClose,
            Some(Ctx::Arr(e)) => *e = Arr::CommaOrClose,
            None => {
                self.phase = if self.wrapped {
                    Outer::AfterJson
                } else {
                    Outer::Done
                }
            }
        }
    }

    fn close_ctx(&mut self) -> bool {
        if self.stack.len() == 1
            && matches!(self.stack.first(), Some(Ctx::Obj(_)))
            && !self.required_top_keys.is_empty()
            && !self
                .required_top_keys
                .iter()
                .all(|req| self.seen_top_keys.iter().any(|seen| seen == req))
        {
            return false;
        }
        if self.stack.pop().is_none() {
            return false;
        }
        self.finish_value();
        true
    }

    fn start_value(&mut self, b: u8) -> bool {
        if Self::is_ws(b) {
            return true;
        }
        match b {
            b'{' if self.stack.len() < MAX_JSON_DEPTH => {
                self.stack.push(Ctx::Obj(Obj::KeyOrClose));
                self.mode = Mode::Step;
                true
            }
            b'[' if self.stack.len() < MAX_JSON_DEPTH => {
                self.stack.push(Ctx::Arr(Arr::ValueOrClose));
                self.mode = Mode::Step;
                true
            }
            b'"' => {
                self.mode = Mode::Str {
                    key: false,
                    esc: Esc::None,
                };
                true
            }
            b'-' => {
                self.mode = Mode::Num(Num::Minus);
                true
            }
            b'0' => {
                self.mode = Mode::Num(Num::Zero);
                true
            }
            b'1'..=b'9' => {
                self.mode = Mode::Num(Num::Int);
                true
            }
            b't' => {
                self.mode = Mode::Lit(b"true", 1);
                true
            }
            b'f' => {
                self.mode = Mode::Lit(b"false", 1);
                true
            }
            b'n' => {
                self.mode = Mode::Lit(b"null", 1);
                true
            }
            _ => false,
        }
    }

    fn push_json(&mut self, b: u8) -> bool {
        match self.mode {
            Mode::Step => {
                let Some(&top) = self.stack.last() else {
                    return false;
                };
                match top {
                    Ctx::Obj(Obj::KeyOrClose) if Self::is_ws(b) => true,
                    Ctx::Obj(Obj::KeyOrClose) if b == b'"' => {
                        self.cur_key_buf.clear();
                        self.mode = Mode::Str {
                            key: true,
                            esc: Esc::None,
                        };
                        true
                    }
                    Ctx::Obj(Obj::KeyOrClose) if b == b'}' => self.close_ctx(),
                    Ctx::Obj(Obj::Key) if Self::is_ws(b) => true,
                    Ctx::Obj(Obj::Key) if b == b'"' => {
                        self.cur_key_buf.clear();
                        self.mode = Mode::Str {
                            key: true,
                            esc: Esc::None,
                        };
                        true
                    }
                    Ctx::Obj(Obj::Colon) if Self::is_ws(b) => true,
                    Ctx::Obj(Obj::Colon) if b == b':' => {
                        if let Some(Ctx::Obj(e)) = self.stack.last_mut() {
                            *e = Obj::Value;
                        }
                        self.mode = Mode::Value;
                        true
                    }
                    Ctx::Obj(Obj::Value) | Ctx::Arr(Arr::Value) => self.start_value(b),
                    Ctx::Obj(Obj::CommaOrClose) if Self::is_ws(b) => true,
                    Ctx::Obj(Obj::CommaOrClose) if b == b',' => {
                        if let Some(Ctx::Obj(e)) = self.stack.last_mut() {
                            *e = Obj::Key;
                        }
                        true
                    }
                    Ctx::Obj(Obj::CommaOrClose) if b == b'}' => self.close_ctx(),
                    Ctx::Arr(Arr::ValueOrClose) if b == b']' => self.close_ctx(),
                    Ctx::Arr(Arr::ValueOrClose) => self.start_value(b),
                    Ctx::Arr(Arr::CommaOrClose) if Self::is_ws(b) => true,
                    Ctx::Arr(Arr::CommaOrClose) if b == b',' => {
                        if let Some(Ctx::Arr(e)) = self.stack.last_mut() {
                            *e = Arr::Value;
                        }
                        self.mode = Mode::Value;
                        true
                    }
                    Ctx::Arr(Arr::CommaOrClose) if b == b']' => self.close_ctx(),
                    _ => false,
                }
            }
            Mode::Value => self.start_value(b),
            Mode::Str { key, esc } => match esc {
                Esc::None if b == b'"' => {
                    if key {
                        if self.stack.len() == 1 {
                            if let Some(allowed) = &self.allowed_top_keys {
                                if !allowed
                                    .iter()
                                    .any(|k| k.as_bytes() == self.cur_key_buf.as_slice())
                                {
                                    return false;
                                }
                            }
                            if let Ok(key_str) = std::str::from_utf8(&self.cur_key_buf) {
                                if !self.seen_top_keys.iter().any(|s| s == key_str) {
                                    self.seen_top_keys.push(key_str.to_string());
                                }
                            }
                            self.cur_key_buf.clear();
                        }
                        if let Some(Ctx::Obj(e)) = self.stack.last_mut() {
                            *e = Obj::Colon;
                        }
                        self.mode = Mode::Step;
                    } else {
                        self.finish_value();
                    }
                    true
                }
                Esc::None if b == b'\\' => {
                    self.mode = Mode::Str {
                        key,
                        esc: Esc::Slash,
                    };
                    true
                }
                Esc::None if b < 0x20 => false,
                Esc::None => {
                    if key && self.stack.len() == 1 {
                        self.cur_key_buf.push(b);
                        if let Some(allowed) = &self.allowed_top_keys {
                            if !allowed
                                .iter()
                                .any(|k| k.as_bytes().starts_with(&self.cur_key_buf))
                            {
                                return false;
                            }
                        }
                    }
                    true
                }
                Esc::Slash
                    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') =>
                {
                    self.mode = Mode::Str {
                        key,
                        esc: Esc::None,
                    };
                    true
                }
                Esc::Slash if b == b'u' => {
                    self.mode = Mode::Str {
                        key,
                        esc: Esc::Uni(0),
                    };
                    true
                }
                Esc::Uni(n) if b.is_ascii_hexdigit() => {
                    self.mode = Mode::Str {
                        key,
                        esc: if n >= 3 { Esc::None } else { Esc::Uni(n + 1) },
                    };
                    true
                }
                _ => false,
            },
            Mode::Lit(lit, i) if b == lit[i] => {
                if i + 1 == lit.len() {
                    self.finish_value();
                } else {
                    self.mode = Mode::Lit(lit, i + 1);
                }
                true
            }
            Mode::Lit(_, _) => false,
            Mode::Num(n) => {
                let delim = Self::is_ws(b) || matches!(b, b',' | b'}' | b']');
                match n {
                    Num::Minus if b == b'0' => {
                        self.mode = Mode::Num(Num::Zero);
                        true
                    }
                    Num::Minus if (b'1'..=b'9').contains(&b) => {
                        self.mode = Mode::Num(Num::Int);
                        true
                    }
                    Num::Zero | Num::Int if b == b'.' => {
                        self.mode = Mode::Num(Num::Dot);
                        true
                    }
                    Num::Zero | Num::Int | Num::Frac if matches!(b, b'e' | b'E') => {
                        self.mode = Mode::Num(Num::Exp);
                        true
                    }
                    Num::Int | Num::Frac | Num::ExpDig if b.is_ascii_digit() => true,
                    Num::Dot if b.is_ascii_digit() => {
                        self.mode = Mode::Num(Num::Frac);
                        true
                    }
                    Num::Exp if matches!(b, b'+' | b'-') => {
                        self.mode = Mode::Num(Num::ExpSign);
                        true
                    }
                    Num::Exp | Num::ExpSign if b.is_ascii_digit() => {
                        self.mode = Mode::Num(Num::ExpDig);
                        true
                    }
                    Num::Zero | Num::Int | Num::Frac | Num::ExpDig if delim => {
                        self.finish_value();
                        self.push_byte(b)
                    }
                    _ => false,
                }
            }
        }
    }
}

/// Lightweight zero-dependency extractor pulling top-level `"properties"` keys and `"required"`
/// keys from an OpenAI `response_format.json_schema.schema` JSON object.
fn extract_top_level_schema_keys(raw: &str) -> (Vec<String>, Vec<String>) {
    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    }
    fn read_str(b: &[u8], i: &mut usize) -> Option<String> {
        skip_ws(b, i);
        if *i >= b.len() || b[*i] != b'"' {
            return None;
        }
        *i += 1;
        let mut out = String::new();
        while *i < b.len() {
            let c = b[*i];
            *i += 1;
            if c == b'"' {
                return Some(out);
            }
            if c == b'\\' && *i < b.len() {
                let esc = b[*i];
                *i += 1;
                out.push(esc as char);
            } else {
                out.push(c as char);
            }
        }
        None
    }
    fn skip_value(b: &[u8], i: &mut usize) {
        skip_ws(b, i);
        if *i >= b.len() {
            return;
        }
        match b[*i] {
            b'"' => {
                let _ = read_str(b, i);
            }
            b'{' | b'[' => {
                let mut depth = 0_usize;
                while *i < b.len() {
                    match b[*i] {
                        b'"' => {
                            let _ = read_str(b, i);
                        }
                        b'{' | b'[' => {
                            depth += 1;
                            *i += 1;
                        }
                        b'}' | b']' => {
                            depth = depth.saturating_sub(1);
                            *i += 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => *i += 1,
                    }
                }
            }
            _ => {
                while *i < b.len()
                    && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
                {
                    *i += 1;
                }
            }
        }
    }

    let b = raw.as_bytes();
    let mut i = 0_usize;
    let mut props = Vec::new();
    let mut required = Vec::new();
    skip_ws(b, &mut i);
    if i >= b.len() || b[i] != b'{' {
        return (props, required);
    }
    i += 1;
    while i < b.len() {
        skip_ws(b, &mut i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        let Some(k) = read_str(b, &mut i) else {
            break;
        };
        skip_ws(b, &mut i);
        if i >= b.len() || b[i] != b':' {
            break;
        }
        i += 1;
        skip_ws(b, &mut i);
        if k == "properties" && i < b.len() && b[i] == b'{' {
            i += 1;
            while i < b.len() {
                skip_ws(b, &mut i);
                if i >= b.len() || b[i] == b'}' {
                    i += 1;
                    break;
                }
                let Some(pk) = read_str(b, &mut i) else {
                    break;
                };
                props.push(pk);
                skip_ws(b, &mut i);
                if i < b.len() && b[i] == b':' {
                    i += 1;
                    skip_value(b, &mut i);
                }
                skip_ws(b, &mut i);
                if i < b.len() && b[i] == b',' {
                    i += 1;
                }
            }
        } else if k == "required" && i < b.len() && b[i] == b'[' {
            i += 1;
            while i < b.len() {
                skip_ws(b, &mut i);
                if i >= b.len() || b[i] == b']' {
                    i += 1;
                    break;
                }
                if let Some(rk) = read_str(b, &mut i) {
                    required.push(rk);
                } else {
                    skip_value(b, &mut i);
                }
                skip_ws(b, &mut i);
                if i < b.len() && b[i] == b',' {
                    i += 1;
                }
            }
        } else {
            skip_value(b, &mut i);
        }
        skip_ws(b, &mut i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    (props, required)
}

/// Selects the highest-logit token allowed by `validator`, checking top-64 candidates
/// first (`< 0.05 ms` over 250k vocab) with a full-vocab fallback.
#[allow(dead_code)]
pub(crate) fn select_constrained_token(
    logits: &[f32],
    tokenizer: &dyn Tokenizer,
    eos: TokenId,
    validator: &mut StreamingToolJsonValidator,
) -> u32 {
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(GRAMMAR_TOP_K);
    let (mut min_top, mut min_idx) = (f32::NEG_INFINITY, 0_usize);
    let find_min = |buf: &[(f32, u32)]| -> (f32, usize) {
        buf.iter()
            .enumerate()
            .fold((f32::INFINITY, 0_usize), |(mv, mi), (i, &(v, _))| {
                if v < mv { (v, i) } else { (mv, mi) }
            })
    };

    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < GRAMMAR_TOP_K {
            top.push((v, idx as u32));
            if top.len() == GRAMMAR_TOP_K {
                (min_top, min_idx) = find_min(&top);
            }
        } else if v > min_top {
            top[min_idx] = (v, idx as u32);
            (min_top, min_idx) = find_min(&top);
        }
    }

    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, tok_id) in &top {
        if TokenId(tok_id) == eos {
            if validator.is_complete() {
                return eos.0;
            }
            continue;
        }
        if let Ok(bytes) = tokenizer.token_bytes(TokenId(tok_id)) {
            if !bytes.is_empty() && validator.can_accept_bytes(bytes) {
                validator.push_bytes(bytes);
                return tok_id;
            }
        }
    }

    if validator.is_complete() {
        return eos.0;
    }

    let (mut best_id, mut best_logit) = (None, f32::NEG_INFINITY);
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() || v <= best_logit || TokenId(idx as u32) == eos {
            continue;
        }
        if let Ok(bytes) = tokenizer.token_bytes(TokenId(idx as u32)) {
            if !bytes.is_empty() && validator.can_accept_bytes(bytes) {
                best_logit = v;
                best_id = Some(idx as u32);
            }
        }
    }
    if let Some(tok_id) = best_id {
        if let Ok(bytes) = tokenizer.token_bytes(TokenId(tok_id)) {
            validator.push_bytes(bytes);
        }
        return tok_id;
    }
    eos.0
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) mod metal_hooks {
    use super::{
        MIN_PREFIX_MATCH_LEN, PREFILL_CANCEL_CHUNK, Qwen4GenerateOptions, SPECULATIVE_STOP_CHUNK,
        StreamingToolJsonValidator, apply_presence_frequency_penalties, apply_repetition_penalty,
        collect_pinned_prefix_boundaries, prefix_cache_enabled, sample_token_with_top_p_min_p,
        select_constrained_token, trim_at_stop_sequence,
    };
    use crate::qwen4_prefix_cache::{
        default_model_context_digest, is_substantial_lcp, prune_pinned_boundaries,
        resolve_prefix_cache_scope, resolve_shared_prefix_hint_boundary,
        strict_serve_isolation_enabled,
    };
    use crate::qwen4_resident_wire::{
        ResidentQwen4State, ResidentRunContext, prepare_step_inputs_into,
    };
    use std::time::Instant;
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::TokenId;

    fn argmax_f32(logits: &[f32]) -> u32 {
        let (mut best_id, mut best_val) = (0_u32, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        best_id
    }

    fn prefill_token_slice(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        tokens: &[TokenId],
        start_pos: usize,
        use_batch: bool,
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let mut offset = 0_usize;
        for chunk in tokens.chunks(PREFILL_CANCEL_CHUNK) {
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let chunk_pos = start_pos + offset;
            if st.session.is_qwen35_dense() {
                let mut emb_storage: Vec<Vec<f32>> = Vec::with_capacity(chunk.len());
                for &tok in chunk {
                    let _ = prepare_step_inputs_into(st, ctx, tok)?;
                    emb_storage.push(st.emb_scratch.clone());
                }
                let emb_refs: Vec<&[f32]> = emb_storage.iter().map(Vec::as_slice).collect();
                st.session
                    .prefill_tokens_qwen35_dense(&emb_refs, chunk_pos)
                    .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))?;
            } else if use_batch && chunk.len() >= 2 {
                let mut emb_storage: Vec<Vec<f32>> = Vec::with_capacity(chunk.len());
                let mut ple_storage: Vec<Option<Vec<f32>>> = Vec::with_capacity(chunk.len());
                for &tok in chunk {
                    let has_ple = prepare_step_inputs_into(st, ctx, tok)?;
                    emb_storage.push(st.emb_scratch.clone());
                    ple_storage.push(has_ple.then(|| st.ple_scratch.clone()));
                }
                let emb_refs: Vec<&[f32]> = emb_storage.iter().map(Vec::as_slice).collect();
                let ple_refs: Vec<Option<&[f32]>> =
                    ple_storage.iter().map(|p| p.as_deref()).collect();
                st.session
                    .prefill_tokens_batch(&emb_refs, &ple_refs, chunk_pos)
                    .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))?;
            } else {
                for (off, &tok) in chunk.iter().enumerate() {
                    let has_ple = prepare_step_inputs_into(st, ctx, tok)?;
                    let ResidentQwen4State {
                        session,
                        emb_scratch,
                        ple_scratch,
                        ..
                    } = &mut *st;
                    session
                        .step_token_prefill_only(
                            emb_scratch,
                            has_ple.then_some(ple_scratch.as_slice()),
                            chunk_pos + off,
                        )
                        .map_err(|e| {
                            CoreError::IoError(format!("MetalResidentQwen4Session: {e}"))
                        })?;
                }
            }
            offset += chunk.len();
        }
        Ok(())
    }

    /// Executes prefix cache lookup/restore, `<|im_end|>` boundary snapshotting, and
    /// incremental batched prefill for `prompt_ids[..prompt_ids.len() - 1]`.
    pub(crate) fn prefill_with_prefix_cache(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        prompt_ids: &[TokenId],
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<(usize, usize)> {
        prefill_with_prefix_cache_and_boundary(st, ctx, prompt_ids, None, opts)
    }

    /// Executes prefix cache lookup/restore with an optional explicit shared-batch boundary
    /// (`extra_boundary`, e.g., longest common prefix across concurrent multislot requests)
    /// so subsequent concurrent slots reuse both Paged KV and GDN recurrent state in one GPU blit.
    pub(crate) fn prefill_with_prefix_cache_and_boundary(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        prompt_ids: &[TokenId],
        extra_boundary: Option<usize>,
        opts: &Qwen4GenerateOptions,
    ) -> CoreResult<(usize, usize)> {
        if opts.is_cancelled() {
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        let prefix_len_total = prompt_ids.len().saturating_sub(1);
        let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
        let default_digest = default_model_context_digest(ctx.model_fingerprint);
        let scope = resolve_prefix_cache_scope(
            opts,
            &default_digest,
            prefix_cache_enabled(),
            strict_serve_isolation_enabled(),
        );
        let allow_l2_ssd = scope
            .as_ref()
            .is_some_and(|sc| sc.context_digest == default_digest);
        let mut restored_prefix = 0_usize;

        if let Some(ref sc) = scope {
            if prefix_len_total >= MIN_PREFIX_MATCH_LEN {
                let ResidentQwen4State {
                    session,
                    prev_tokens,
                    prefix_cache,
                    ..
                } = &mut *st;
                if let Some((snap, cached_prev, matched_len)) = prefix_cache
                    .find_best_prefix_tiered(
                        session,
                        sc.domain_id,
                        &sc.context_digest,
                        allow_l2_ssd,
                        &prompt_u32,
                    )
                {
                    if session.restore_prefix_snapshot(snap, sc.domain_id).is_ok() {
                        prev_tokens.clear();
                        prev_tokens.extend_from_slice(cached_prev);
                        restored_prefix = matched_len;
                    }
                }
            }
        }

        if restored_prefix == 0 {
            st.session.reset_state();
            st.prev_tokens.clear();
        }

        let use_batch = prompt_ids.len() >= 3;
        let mut cur_pos = restored_prefix;
        let mut captured_full_pinned = false;

        if let Some(ref sc) = scope {
            let substantial_lcp = st
                .prefix_cache
                .discover_lcp_boundary_with_ref_len(sc.domain_id, &sc.context_digest, &prompt_u32)
                .and_then(|(lcp, ref_len)| is_substantial_lcp(lcp, ref_len).then_some(lcp))
                .filter(|&b| b <= prefix_len_total);
            let shared_hint = resolve_shared_prefix_hint_boundary(
                &prompt_u32,
                ctx.tokenizer,
                opts.shared_prefix_hint.as_deref(),
            );
            let mut raw =
                collect_pinned_prefix_boundaries(&prompt_u32, ctx.tokenizer, opts, extra_boundary);
            if let Some(lcp) = substantial_lcp {
                raw.push(lcp);
            }
            let candidates = prune_pinned_boundaries(&raw, shared_hint, substantial_lcp);
            st.prefix_cache.record_prompt_history(
                sc.domain_id,
                sc.context_digest.clone(),
                &prompt_u32[..prefix_len_total],
            );
            for candidate in candidates {
                if candidate > cur_pos && candidate <= prefix_len_total {
                    prefill_token_slice(
                        st,
                        ctx,
                        &prompt_ids[cur_pos..candidate],
                        cur_pos,
                        use_batch,
                        opts,
                    )?;
                    cur_pos = candidate;
                    if let Ok(snap) = st.session.capture_prefix_snapshot(candidate, sc.domain_id) {
                        st.prefix_cache.insert_with_priority(
                            sc.domain_id,
                            sc.context_digest.clone(),
                            allow_l2_ssd,
                            prompt_u32[..candidate].to_vec(),
                            st.prev_tokens.clone(),
                            snap,
                            true,
                            substantial_lcp == Some(candidate),
                        );
                        if candidate == prefix_len_total {
                            captured_full_pinned = true;
                        }
                    }
                }
            }
        }

        if cur_pos < prefix_len_total {
            prefill_token_slice(
                st,
                ctx,
                &prompt_ids[cur_pos..prefix_len_total],
                cur_pos,
                use_batch,
                opts,
            )?;
        }

        if let Some(ref sc) = scope {
            if !captured_full_pinned
                && prefix_len_total >= 48
                && prefix_len_total >= restored_prefix.saturating_add(32)
            {
                if let Ok(snap) = st
                    .session
                    .capture_prefix_snapshot(prefix_len_total, sc.domain_id)
                {
                    st.prefix_cache.insert_with_priority(
                        sc.domain_id,
                        sc.context_digest.clone(),
                        allow_l2_ssd,
                        prompt_u32[..prefix_len_total].to_vec(),
                        st.prev_tokens.clone(),
                        snap,
                        false,
                        false,
                    );
                }
            }
        }

        Ok((prefix_len_total, restored_prefix))
    }

    /// Runs token-by-token `step_token_logits` with optional JSON grammar constraints,
    /// repetition/presence/frequency penalties, `top_p`/`min_p` sampling, and stop sequences.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_logits_decode(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        last_prompt: TokenId,
        start_pos: usize,
        max_tokens: usize,
        opts: &Qwen4GenerateOptions,
        rep_pen: f32,
        use_json: bool,
        eos: TokenId,
        t_start: Instant,
    ) -> CoreResult<(Vec<TokenId>, &'static str, f64)> {
        let mut validator =
            use_json.then(|| StreamingToolJsonValidator::for_schema(opts.json_schema.as_deref()));
        let mut rng_state = start_pos as u64;
        let mut generated_tokens = Vec::with_capacity(max_tokens);
        let mut finish_reason = "Length";
        let mut cur_tok = last_prompt;
        let mut ttft_ms = 0.0_f64;

        for step in 0..max_tokens {
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let pos = start_pos + step;
            let has_ple = prepare_step_inputs_into(st, ctx, cur_tok)?;
            let mut logits = {
                let ResidentQwen4State {
                    session,
                    emb_scratch,
                    ple_scratch,
                    ..
                } = &mut *st;
                session
                    .step_token_logits(emb_scratch, has_ple.then_some(ple_scratch.as_slice()), pos)
                    .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))?
            };
            if step > 0 {
                apply_repetition_penalty(&mut logits, &generated_tokens, rep_pen);
                apply_presence_frequency_penalties(
                    &mut logits,
                    &generated_tokens,
                    opts.presence_penalty,
                    opts.frequency_penalty,
                );
            }
            let next_id = if let Some(val) = validator.as_mut() {
                select_constrained_token(&logits, ctx.tokenizer, eos, val)
            } else if opts.temperature <= 0.0 {
                argmax_f32(&logits)
            } else {
                sample_token_with_top_p_min_p(
                    &logits,
                    opts.temperature,
                    opts.top_p,
                    opts.min_p,
                    &mut rng_state,
                )
                .0
            };
            if step == 0 {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            }
            let next_tok = TokenId(next_id);
            if next_tok == eos {
                finish_reason = "Eos";
                break;
            }
            generated_tokens.push(next_tok);
            if !opts.stop_sequences.is_empty()
                && trim_at_stop_sequence(
                    &ctx.tokenizer.decode_batch_lossy(&generated_tokens)?,
                    &opts.stop_sequences,
                )
                .is_some()
            {
                finish_reason = "Stop";
                break;
            }
            cur_tok = next_tok;
        }
        Ok((generated_tokens, finish_reason, ttft_ms))
    }

    /// Runs fused MTP + Suffix speculative greedy decoding in bounded chunks so stop
    /// sequences terminate promptly while keeping the fast GPU speculative path active.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_speculative_with_stops(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        prompt_u32: &[u32],
        first_tok: TokenId,
        start_pos: usize,
        max_tokens: usize,
        eos: TokenId,
        stop_sequences: &[String],
        generated_tokens: &mut Vec<TokenId>,
    ) -> CoreResult<&'static str> {
        let mut cur_tok = first_tok;
        let mut cur_pos = start_pos;
        while generated_tokens.len() < max_tokens {
            let prev_len = generated_tokens.len();
            let chunk_target = (prev_len + SPECULATIVE_STOP_CHUNK).min(max_tokens);
            let reason = crate::qwen4_mtp_wire::run_speculative_greedy_decode(
                st,
                ctx,
                prompt_u32,
                cur_tok,
                cur_pos,
                chunk_target,
                eos,
                generated_tokens,
            )?;
            cur_pos += generated_tokens.len().saturating_sub(prev_len);
            let decoded = ctx.tokenizer.decode_batch_lossy(generated_tokens)?;
            if trim_at_stop_sequence(&decoded, stop_sequences).is_some() {
                return Ok("Stop");
            }
            if reason == "Eos" || generated_tokens.len() == prev_len {
                return Ok(reason);
            }
            if let Some(&last) = generated_tokens.last() {
                cur_tok = last;
            }
        }
        Ok("Length")
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn boundary_detection_finds_first_and_second_to_last_im_end() {
        let eos = 248_046_u32;
        let mut turn1: Vec<u32> = (1..=20).collect();
        turn1.push(eos);
        turn1.extend(100..110);
        turn1.push(eos);
        turn1.push(500);
        assert_eq!(find_reusable_prefix_boundary(&turn1, eos), Some(21));
        assert_eq!(find_second_to_last_im_end_boundary(&turn1, eos), Some(21));

        let mut short: Vec<u32> = (1..=10).collect();
        short.push(eos);
        short.extend(20..30);
        assert_eq!(find_reusable_prefix_boundary(&short, eos), None);

        let mut turn2 = turn1.clone();
        turn2.extend(200..208);
        turn2.push(eos);
        turn2.push(501);
        assert_eq!(find_reusable_prefix_boundary(&turn2, eos), Some(21));
        assert_eq!(find_second_to_last_im_end_boundary(&turn2, eos), Some(32));
    }

    #[test]
    fn streaming_json_validator_accepts_raw_and_tool_call_and_rejects_malformed() {
        let mut v_raw = StreamingToolJsonValidator::new();
        let raw = br#"  {"tool": "read_file", "args": {"path": "src/lib.rs", "lines": [1, 2, true, null, -3.5e+2]}}  "#;
        for chunk in raw.chunks(3) {
            assert!(v_raw.can_accept_bytes(chunk));
            assert!(v_raw.push_bytes(chunk));
        }
        assert!(v_raw.is_complete());

        let mut v_tc = StreamingToolJsonValidator::new();
        let tc = br#"<tool_call>{"name":"grep","arguments":{"pattern":"fn\\s+main","limit":10}}</tool_call>"#;
        for chunk in tc.chunks(4) {
            assert!(v_tc.can_accept_bytes(chunk));
            assert!(v_tc.push_bytes(chunk));
        }
        assert!(v_tc.is_complete());

        let v_bad = StreamingToolJsonValidator::new();
        assert!(!v_bad.can_accept_bytes(b"Here is the JSON:"));
        assert!(!v_bad.can_accept_bytes(b"[1, 2, 3]"));

        let mut v_partial = StreamingToolJsonValidator::new();
        assert!(v_partial.push_bytes(br#"{"a": 1"#));
        assert!(!v_partial.is_complete());
        assert!(!v_partial.can_accept_bytes(b" invalid"));
        assert!(v_partial.push_bytes(b"}"));
        assert!(v_partial.is_complete());

        // Schema-constrained validation: allows only `"city"` & `"temp"`, requires `"city"`.
        let schema = r#"{"type":"object","properties":{"city":{"type":"string"},"temp":{"type":"number"}},"required":["city"]}"#;
        let mut v_schema = StreamingToolJsonValidator::for_schema(Some(schema));
        assert!(!v_schema.can_accept_bytes(br#"{"unknown": 1}"#));
        assert!(!v_schema.can_accept_bytes(br#"{"temp": 22}"#));
        assert!(v_schema.push_bytes(br#"{"city":"Tokyo","temp":22}"#));
        assert!(v_schema.is_complete());
    }

    #[test]
    fn turn2_restores_im_end_system_prefix_and_matches_cold_bit_exact() {
        use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode};

        let dir =
            crate::qwen4_resident_wire::tests::write_full_hc_ple_qwen4exp("agent_prefix_restore");
        let warm_engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
        let cold_engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();

        let sys_prefix = "Hello world! Hello world! Hello world! Hello!<|eos|>";
        let turn1 = format!("{sys_prefix}Hello world");
        let turn2 = format!("{sys_prefix}world! Hello!");

        let turn1_rep = warm_engine.generate_greedy(&turn1, 4).unwrap();
        assert_eq!(turn1_rep.restored_prefix, 0);

        let turn2_warm = warm_engine.generate_greedy(&turn2, 6).unwrap();
        let turn2_cold = cold_engine.generate_greedy(&turn2, 6).unwrap();

        if warm_engine.is_resident_gpu_active() {
            assert!(
                turn2_warm.restored_prefix >= MIN_PREFIX_MATCH_LEN,
                "expected Turn 2 to restore <|eos|> system prefix, got restored_prefix={}",
                turn2_warm.restored_prefix
            );
            assert_eq!(turn2_cold.restored_prefix, 0);
        }
        assert_eq!(turn2_warm.prompt_tokens, turn2_cold.prompt_tokens);
        assert_eq!(turn2_warm.generated_tokens, turn2_cold.generated_tokens);
        assert_eq!(turn2_warm.text, turn2_cold.text);
        assert_eq!(turn2_warm.finish_reason, turn2_cold.finish_reason);

        // TV-26: Explicit per-request isolation_domain_id and cache_context_digest scoping.
        let opts_a1 = Qwen4GenerateOptions::new(4, 0.0).with_cache_isolation(101, "ctx-snap-v1");
        let opts_a2 = Qwen4GenerateOptions::new(4, 0.0).with_cache_isolation(101, "ctx-snap-v1");
        let opts_other_dom =
            Qwen4GenerateOptions::new(4, 0.0).with_cache_isolation(202, "ctx-snap-v1");
        let opts_other_ctx =
            Qwen4GenerateOptions::new(4, 0.0).with_cache_isolation(101, "ctx-snap-v2");

        let r1 = warm_engine.generate_with_options(&turn1, &opts_a1).unwrap();
        assert_eq!(r1.restored_prefix, 0);
        let r_same = warm_engine.generate_with_options(&turn2, &opts_a2).unwrap();
        let r_dom = warm_engine
            .generate_with_options(&turn2, &opts_other_dom)
            .unwrap();
        let r_ctx = warm_engine
            .generate_with_options(&turn2, &opts_other_ctx)
            .unwrap();
        if warm_engine.is_resident_gpu_active() {
            assert!(
                r_same.restored_prefix >= MIN_PREFIX_MATCH_LEN,
                "same (domain, context_digest) must hit prefix cache"
            );
            assert_eq!(
                r_dom.restored_prefix, 0,
                "different isolation_domain_id must miss prefix cache"
            );
            assert_eq!(
                r_ctx.restored_prefix, 0,
                "different cache_context_digest must miss prefix cache"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repetition_penalty_applies_ctrl_scaling_over_last_64_unique_tokens() {
        let mut logits = vec![4.0_f32, -2.0, 3.0, 1.5];
        let mut recent = vec![TokenId(2)];
        recent.extend(std::iter::repeat_n(TokenId(99), REP_PENALTY_WINDOW));
        recent.push(TokenId(0));
        recent.push(TokenId(0));
        recent.push(TokenId(1));
        apply_repetition_penalty(&mut logits, &recent, 2.0);
        assert!((logits[0] - 2.0).abs() < 1e-6);
        assert!((logits[1] - -4.0).abs() < 1e-6);
        assert!((logits[2] - 3.0).abs() < 1e-6);
        assert!((logits[3] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn trim_at_stop_sequence_picks_earliest_non_empty_match() {
        let stops = vec![String::new(), "END".to_owned(), "```".to_owned()];
        assert_eq!(
            trim_at_stop_sequence("fn main() {}```trailing END", &stops),
            Some("fn main() {}")
        );
        assert_eq!(trim_at_stop_sequence("hello world", &stops), None);
        assert_eq!(
            trim_at_stop_sequence("alpha END beta ```", &stops),
            Some("alpha ")
        );
    }

    #[test]
    fn generate_with_options_stops_early_and_trims_stop_sequence() {
        use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode};

        let dir = crate::qwen4_resident_wire::tests::write_full_hc_ple_qwen4exp("gen_opts_stop");
        let engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
        let (prompt, temp, baseline) = [
            ("Hello world", 0.0_f32),
            ("Hello!", 0.0),
            ("Hello world", 0.8),
        ]
        .into_iter()
        .find_map(|(p, t)| {
            let rep = engine.generate_tokens(p, 12, t).unwrap();
            (!rep.text.is_empty()).then_some((p, t, rep))
        })
        .unwrap();

        let stop_str = baseline
            .text
            .chars()
            .nth(1)
            .unwrap_or_else(|| baseline.text.chars().next().unwrap())
            .to_string();
        let mut opts = Qwen4GenerateOptions::new(16, temp);
        opts.stop_sequences = vec![stop_str.clone()];
        let stopped = engine.generate_with_options(prompt, &opts).unwrap();
        assert_eq!(stopped.finish_reason, "Stop");
        assert!(!stopped.text.contains(&stop_str));
        assert!(stopped.generated_token_count < 16);

        let mut pen_opts = Qwen4GenerateOptions::new(6, temp);
        pen_opts.repetition_penalty = 1.25;
        let penalized = engine.generate_with_options(prompt, &pen_opts).unwrap();
        assert!(penalized.generated_token_count >= 1 || penalized.finish_reason == "Eos");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn think_budget_options_and_prompt_detection() {
        let mut opts = Qwen4GenerateOptions::new(128, 0.0);
        assert_eq!(opts.think_budget_tokens, None);
        opts.think_budget_tokens = Some(512);
        assert_eq!(opts.effective_think_budget(), Some(512));
        opts.think_budget_tokens = Some(0);
        assert_eq!(opts.effective_think_budget(), None);
        assert_eq!(parse_think_budget(" 256 "), Some(256));
        assert_eq!(parse_think_budget("0"), None);
        assert_eq!(parse_think_budget("abc"), None);

        assert!(prompt_expects_thinking("<|im_start|>assistant\n<think>\n"));
        assert!(prompt_expects_thinking("<|im_start|>assistant\n"));
        assert!(prompt_expects_thinking("<think>\nstep 1"));
        assert!(!prompt_expects_thinking(
            "<|im_start|>assistant\n<think>\n</think>\n"
        ));
        assert!(!prompt_expects_thinking("Hello world"));
    }

    #[test]
    fn presence_and_frequency_penalties_match_openai_formula() {
        let mut logits = vec![5.0_f32, 4.0, 3.0, 2.0];
        let generated = vec![TokenId(0), TokenId(0), TokenId(0), TokenId(2)];
        apply_presence_frequency_penalties(&mut logits, &generated, 0.6, 0.5);
        assert!((logits[0] - (5.0 - 3.0 * 0.5 - 0.6)).abs() < 1e-6);
        assert!((logits[1] - 4.0).abs() < 1e-6);
        assert!((logits[2] - (3.0 - 1.0 * 0.5 - 0.6)).abs() < 1e-6);
        assert!((logits[3] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn sample_token_with_top_p_and_min_p_truncates_tail_candidates() {
        let logits = vec![10.0_f32, 9.5, 1.0, -5.0];
        let mut rng = 42_u64;
        for _ in 0..64 {
            let tok = sample_token_with_top_p_min_p(&logits, 1.0, 0.9, 0.1, &mut rng);
            assert!(
                tok == TokenId(0) || tok == TokenId(1),
                "unexpected tail token {tok:?}"
            );
        }
        let mut rng_strict = 7_u64;
        for _ in 0..32 {
            let tok = sample_token_with_top_p_min_p(&logits, 1.0, 0.1, 0.0, &mut rng_strict);
            assert_eq!(tok, TokenId(0));
        }
        let mut rng_greedy = 9_u64;
        assert_eq!(
            sample_token_with_top_p_min_p(&logits, 0.0, 0.5, 0.2, &mut rng_greedy),
            TokenId(0)
        );
    }
}
