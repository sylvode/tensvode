//! `tensvode-decode-grammar` — Pre-truncation vocabulary bitmask state machines:
//! stack-pushdown JSON Object / Schema automaton, byte-class pattern DFA, and `AllowListGrammar`,
//! strictly reporting `CoreError::GrammarDeadlock` on empty legal sets.

use std::sync::Arc;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::VocabularyMask;
use tensvode_core_types::TokenId;

pub mod json_schema_fsm;
pub use json_schema_fsm::{JsonSchemaFsm, JsonType, SchemaNode};

pub trait GrammarConstraint: Send {
    fn current_mask(&self, vocab_size: usize) -> VocabularyMask;
    fn advance_token(&mut self, token: TokenId) -> CoreResult<()>;
}

/// Static or dynamic allow-list grammar constraint used for structured output & deadlock testing.
#[derive(Clone, Debug)]
pub struct AllowListGrammar {
    allowed: Vec<TokenId>,
}

impl AllowListGrammar {
    #[must_use]
    pub fn new(allowed: Vec<TokenId>) -> Self {
        Self { allowed }
    }
}

impl GrammarConstraint for AllowListGrammar {
    fn current_mask(&self, vocab_size: usize) -> VocabularyMask {
        let mut mask = VocabularyMask::deny_all(vocab_size);
        for &tok in &self.allowed {
            mask.set_allowed(tok, true);
        }
        mask
    }

    fn advance_token(&mut self, token: TokenId) -> CoreResult<()> {
        if !self.allowed.contains(&token) {
            return Err(CoreError::GrammarDeadlock(
                "advanced illegal token under AllowListGrammar",
            ));
        }
        Ok(())
    }
}

/// Stack-pushdown byte-level JSON grammar state machine validating balanced objects/arrays, strings,
/// escapes, numbers, booleans, and `null` (covering SARIF / STIX structured security JSON generation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JsonLexState {
    ExpectValue,
    ExpectObjectKeyOrEnd,
    InString,
    InStringEscape,
    AfterKeyExpectColon,
    InNumber,
    InLiteral { target: &'static [u8], idx: usize },
    AfterValue,
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

#[derive(Clone, Debug)]
struct JsonPushdownState {
    lex: JsonLexState,
    in_key_string: bool,
    stack: Vec<ContainerKind>,
}

impl Default for JsonPushdownState {
    fn default() -> Self {
        Self {
            lex: JsonLexState::ExpectValue,
            in_key_string: false,
            stack: Vec::new(),
        }
    }
}

impl JsonPushdownState {
    fn step_byte(&self, b: u8) -> Option<Self> {
        let mut next = self.clone();
        let is_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        match next.lex {
            JsonLexState::ExpectValue => {
                if is_ws {
                    return Some(next);
                }
                match b {
                    b'{' => {
                        next.stack.push(ContainerKind::Object);
                        next.lex = JsonLexState::ExpectObjectKeyOrEnd;
                        Some(next)
                    }
                    b'[' => {
                        next.stack.push(ContainerKind::Array);
                        next.lex = JsonLexState::ExpectValue;
                        Some(next)
                    }
                    b']' if next.stack.last() == Some(&ContainerKind::Array) => {
                        next.stack.pop();
                        next.lex = if next.stack.is_empty() {
                            JsonLexState::Complete
                        } else {
                            JsonLexState::AfterValue
                        };
                        Some(next)
                    }
                    b'"' => {
                        next.in_key_string = false;
                        next.lex = JsonLexState::InString;
                        Some(next)
                    }
                    b'-' | b'0'..=b'9' => {
                        next.lex = JsonLexState::InNumber;
                        Some(next)
                    }
                    b't' => {
                        next.lex = JsonLexState::InLiteral {
                            target: b"true",
                            idx: 1,
                        };
                        Some(next)
                    }
                    b'f' => {
                        next.lex = JsonLexState::InLiteral {
                            target: b"false",
                            idx: 1,
                        };
                        Some(next)
                    }
                    b'n' => {
                        next.lex = JsonLexState::InLiteral {
                            target: b"null",
                            idx: 1,
                        };
                        Some(next)
                    }
                    _ => None,
                }
            }
            JsonLexState::ExpectObjectKeyOrEnd => {
                if is_ws {
                    return Some(next);
                }
                match b {
                    b'"' => {
                        next.in_key_string = true;
                        next.lex = JsonLexState::InString;
                        Some(next)
                    }
                    b'}' if next.stack.last() == Some(&ContainerKind::Object) => {
                        next.stack.pop();
                        next.lex = if next.stack.is_empty() {
                            JsonLexState::Complete
                        } else {
                            JsonLexState::AfterValue
                        };
                        Some(next)
                    }
                    _ => None,
                }
            }
            JsonLexState::InString => match b {
                b'\\' => {
                    next.lex = JsonLexState::InStringEscape;
                    Some(next)
                }
                b'"' => {
                    if next.in_key_string {
                        next.in_key_string = false;
                        next.lex = JsonLexState::AfterKeyExpectColon;
                    } else {
                        next.lex = if next.stack.is_empty() {
                            JsonLexState::Complete
                        } else {
                            JsonLexState::AfterValue
                        };
                    }
                    Some(next)
                }
                0x20..=0x7e | 0x80..=0xff => Some(next),
                _ => None,
            },
            JsonLexState::InStringEscape => {
                if matches!(
                    b,
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
                ) {
                    next.lex = JsonLexState::InString;
                    Some(next)
                } else {
                    None
                }
            }
            JsonLexState::AfterKeyExpectColon => {
                if is_ws {
                    Some(next)
                } else if b == b':' {
                    next.lex = JsonLexState::ExpectValue;
                    Some(next)
                } else {
                    None
                }
            }
            JsonLexState::InNumber => {
                if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                    Some(next)
                } else {
                    next.lex = if next.stack.is_empty() {
                        JsonLexState::Complete
                    } else {
                        JsonLexState::AfterValue
                    };
                    next.step_byte(b)
                }
            }
            JsonLexState::InLiteral { target, idx } => {
                if b == target[idx] {
                    if idx + 1 == target.len() {
                        next.lex = if next.stack.is_empty() {
                            JsonLexState::Complete
                        } else {
                            JsonLexState::AfterValue
                        };
                    } else {
                        next.lex = JsonLexState::InLiteral {
                            target,
                            idx: idx + 1,
                        };
                    }
                    Some(next)
                } else {
                    None
                }
            }
            JsonLexState::AfterValue => {
                if is_ws {
                    return Some(next);
                }
                match (b, next.stack.last()) {
                    (b',', Some(ContainerKind::Object)) => {
                        next.lex = JsonLexState::ExpectObjectKeyOrEnd;
                        Some(next)
                    }
                    (b',', Some(ContainerKind::Array)) => {
                        next.lex = JsonLexState::ExpectValue;
                        Some(next)
                    }
                    (b'}', Some(ContainerKind::Object)) | (b']', Some(ContainerKind::Array)) => {
                        next.stack.pop();
                        next.lex = if next.stack.is_empty() {
                            JsonLexState::Complete
                        } else {
                            JsonLexState::AfterValue
                        };
                        Some(next)
                    }
                    _ => None,
                }
            }
            JsonLexState::Complete => {
                if is_ws {
                    Some(next)
                } else {
                    None
                }
            }
        }
    }

    fn step_slice(&self, bytes: &[u8]) -> Option<Self> {
        let mut cur = self.clone();
        for &b in bytes {
            cur = cur.step_byte(b)?;
        }
        Some(cur)
    }
}

/// Vocabulary-bound JSON pushdown grammar compiling exact `VocabularyMask` bitsets per decode step.
#[derive(Clone, Debug)]
pub struct JsonGrammarAutomaton {
    vocab_pieces: Arc<Vec<Vec<u8>>>,
    eos_token: Option<TokenId>,
    state: JsonPushdownState,
}

impl JsonGrammarAutomaton {
    #[must_use]
    pub fn new_root_object(vocab_pieces: Arc<Vec<Vec<u8>>>, eos_token: Option<TokenId>) -> Self {
        Self {
            vocab_pieces,
            eos_token,
            state: JsonPushdownState::default(),
        }
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.state.stack.is_empty()
            && matches!(
                self.state.lex,
                JsonLexState::Complete | JsonLexState::InNumber
            )
    }
}

impl GrammarConstraint for JsonGrammarAutomaton {
    fn current_mask(&self, vocab_size: usize) -> VocabularyMask {
        let mut mask = VocabularyMask::deny_all(vocab_size);
        let limit = vocab_size.min(self.vocab_pieces.len());
        for tid in 0..limit {
            let tok = TokenId(tid as u32);
            if Some(tok) == self.eos_token {
                if self.is_complete() {
                    mask.set_allowed(tok, true);
                }
                continue;
            }
            let piece = &self.vocab_pieces[tid];
            if !piece.is_empty() && self.state.step_slice(piece).is_some() {
                mask.set_allowed(tok, true);
            }
        }
        mask
    }

    fn advance_token(&mut self, token: TokenId) -> CoreResult<()> {
        if Some(token) == self.eos_token {
            if self.is_complete() {
                return Ok(());
            }
            return Err(CoreError::GrammarDeadlock(
                "premature EOS token before JSON root value closed",
            ));
        }
        let idx = token.0 as usize;
        let piece = self
            .vocab_pieces
            .get(idx)
            .ok_or(CoreError::GrammarDeadlock(
                "token ID out of grammar vocabulary",
            ))?;
        self.state = self
            .state
            .step_slice(piece)
            .ok_or(CoreError::GrammarDeadlock(
                "token violates JSON pushdown grammar",
            ))?;
        Ok(())
    }
}

/// Applies `mask` in-place to FP64 logits BEFORE temperature/Top-K/Top-P/Min-P.
/// Returns the count of finite legal tokens, or `Err(CoreError::GrammarDeadlock)` if zero remain!
pub fn apply_grammar_mask_in_place(logits: &mut [f64], mask: &VocabularyMask) -> CoreResult<usize> {
    let mut legal_finite = 0_usize;
    for (idx, val) in logits.iter_mut().enumerate() {
        if val.is_nan() {
            return Err(CoreError::NumericalFault(
                "NaN logit encountered in grammar mask",
            ));
        }
        let tok = TokenId(idx as u32);
        if !mask.is_allowed(tok) {
            *val = f64::NEG_INFINITY;
        } else if val.is_finite() {
            legal_finite += 1;
        }
    }
    if legal_finite == 0 {
        return Err(CoreError::GrammarDeadlock(
            "grammar mask intersected with finite logits left zero legal tokens",
        ));
    }
    Ok(legal_finite)
}

/// Expected JSON value type for a declared schema field in `JsonSchemaGrammar`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonFieldType {
    String,
    Number,
    Boolean,
    Object,
    Array,
}

#[derive(Clone, Debug)]
enum SchemaState {
    ExpectOpenBrace,
    ExpectCloseBrace,
    ExpectKeyQuote {
        field_idx: usize,
    },
    InKey {
        field_idx: usize,
        byte_idx: usize,
    },
    ExpectColon {
        field_idx: usize,
    },
    ExpectTypedValue {
        field_idx: usize,
    },
    InValue {
        field_idx: usize,
        value_state: JsonPushdownState,
        number_has_digit: bool,
    },
    AfterFieldValue {
        field_idx: usize,
    },
    Complete,
}

/// Ordered JSON Schema grammar automaton constraining object keys and value types
/// (e.g., SARIF / STIX structured security alert objects) via exact vocabulary bitmasks.
#[derive(Clone, Debug)]
pub struct JsonSchemaGrammar {
    fields: Vec<(String, JsonFieldType)>,
    vocab_pieces: Arc<Vec<Vec<u8>>>,
    eos_token: Option<TokenId>,
    state: SchemaState,
}

impl JsonSchemaGrammar {
    #[must_use]
    pub fn new(
        fields: Vec<(String, JsonFieldType)>,
        vocab_pieces: Arc<Vec<Vec<u8>>>,
        eos_token: Option<TokenId>,
    ) -> Self {
        Self {
            fields,
            vocab_pieces,
            eos_token,
            state: SchemaState::ExpectOpenBrace,
        }
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self.state, SchemaState::Complete)
    }

    /// Computes the current vocabulary mask, returning `CoreError::GrammarDeadlock`
    /// if no token in `0..vocab_size` can legally advance the schema automaton.
    pub fn checked_mask(&self, vocab_size: usize) -> CoreResult<VocabularyMask> {
        let mask = self.current_mask(vocab_size);
        let any_legal = (0..vocab_size).any(|tid| mask.is_allowed(TokenId(tid as u32)));
        if !any_legal {
            return Err(CoreError::GrammarDeadlock(
                "no legal token exists under JsonSchemaGrammar",
            ));
        }
        Ok(mask)
    }

    fn step_byte(&self, state: &SchemaState, b: u8) -> Option<SchemaState> {
        let is_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        match state {
            SchemaState::ExpectOpenBrace => {
                if is_ws {
                    Some(SchemaState::ExpectOpenBrace)
                } else if b == b'{' {
                    if self.fields.is_empty() {
                        Some(SchemaState::ExpectCloseBrace)
                    } else {
                        Some(SchemaState::ExpectKeyQuote { field_idx: 0 })
                    }
                } else {
                    None
                }
            }
            SchemaState::ExpectCloseBrace => {
                if is_ws {
                    Some(SchemaState::ExpectCloseBrace)
                } else if b == b'}' {
                    Some(SchemaState::Complete)
                } else {
                    None
                }
            }
            SchemaState::ExpectKeyQuote { field_idx } => {
                if is_ws {
                    Some(SchemaState::ExpectKeyQuote {
                        field_idx: *field_idx,
                    })
                } else if b == b'"' {
                    Some(SchemaState::InKey {
                        field_idx: *field_idx,
                        byte_idx: 0,
                    })
                } else {
                    None
                }
            }
            SchemaState::InKey {
                field_idx,
                byte_idx,
            } => {
                let expected_key = self.fields.get(*field_idx)?.0.as_bytes();
                if *byte_idx < expected_key.len() {
                    if b == expected_key[*byte_idx] {
                        Some(SchemaState::InKey {
                            field_idx: *field_idx,
                            byte_idx: *byte_idx + 1,
                        })
                    } else {
                        None
                    }
                } else if b == b'"' {
                    Some(SchemaState::ExpectColon {
                        field_idx: *field_idx,
                    })
                } else {
                    None
                }
            }
            SchemaState::ExpectColon { field_idx } => {
                if is_ws {
                    Some(SchemaState::ExpectColon {
                        field_idx: *field_idx,
                    })
                } else if b == b':' {
                    Some(SchemaState::ExpectTypedValue {
                        field_idx: *field_idx,
                    })
                } else {
                    None
                }
            }
            SchemaState::ExpectTypedValue { field_idx } => {
                if is_ws {
                    return Some(SchemaState::ExpectTypedValue {
                        field_idx: *field_idx,
                    });
                }
                let expected_type = self.fields.get(*field_idx)?.1;
                let allowed_starter = match expected_type {
                    JsonFieldType::String => b == b'"',
                    JsonFieldType::Number => matches!(b, b'-' | b'0'..=b'9'),
                    JsonFieldType::Boolean => matches!(b, b't' | b'f'),
                    JsonFieldType::Object => b == b'{',
                    JsonFieldType::Array => b == b'[',
                };
                if !allowed_starter {
                    return None;
                }
                let value_state = JsonPushdownState::default().step_byte(b)?;
                let number_has_digit = expected_type == JsonFieldType::Number && b.is_ascii_digit();
                if value_state.stack.is_empty() && value_state.lex == JsonLexState::Complete {
                    Some(SchemaState::AfterFieldValue {
                        field_idx: *field_idx,
                    })
                } else {
                    Some(SchemaState::InValue {
                        field_idx: *field_idx,
                        value_state,
                        number_has_digit,
                    })
                }
            }
            SchemaState::InValue {
                field_idx,
                value_state,
                number_has_digit,
            } => {
                if value_state.stack.is_empty() && value_state.lex == JsonLexState::InNumber {
                    if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                        let next_val = value_state.step_byte(b)?;
                        return Some(SchemaState::InValue {
                            field_idx: *field_idx,
                            value_state: next_val,
                            number_has_digit: *number_has_digit || b.is_ascii_digit(),
                        });
                    }
                    if !*number_has_digit {
                        return None;
                    }
                    let after = SchemaState::AfterFieldValue {
                        field_idx: *field_idx,
                    };
                    return self.step_byte(&after, b);
                }

                let next_val = value_state.step_byte(b)?;
                if next_val.stack.is_empty() && next_val.lex == JsonLexState::Complete {
                    Some(SchemaState::AfterFieldValue {
                        field_idx: *field_idx,
                    })
                } else {
                    Some(SchemaState::InValue {
                        field_idx: *field_idx,
                        value_state: next_val,
                        number_has_digit: *number_has_digit,
                    })
                }
            }
            SchemaState::AfterFieldValue { field_idx } => {
                if is_ws {
                    Some(SchemaState::AfterFieldValue {
                        field_idx: *field_idx,
                    })
                } else if *field_idx + 1 < self.fields.len() {
                    if b == b',' {
                        Some(SchemaState::ExpectKeyQuote {
                            field_idx: *field_idx + 1,
                        })
                    } else {
                        None
                    }
                } else if b == b'}' {
                    Some(SchemaState::Complete)
                } else {
                    None
                }
            }
            SchemaState::Complete => {
                if is_ws {
                    Some(SchemaState::Complete)
                } else {
                    None
                }
            }
        }
    }

    fn step_slice(&self, bytes: &[u8]) -> Option<SchemaState> {
        let mut cur = self.state.clone();
        for &b in bytes {
            cur = self.step_byte(&cur, b)?;
        }
        Some(cur)
    }
}

impl GrammarConstraint for JsonSchemaGrammar {
    fn current_mask(&self, vocab_size: usize) -> VocabularyMask {
        let mut mask = VocabularyMask::deny_all(vocab_size);
        let limit = vocab_size.min(self.vocab_pieces.len());
        for tid in 0..limit {
            let tok = TokenId(tid as u32);
            if Some(tok) == self.eos_token {
                if self.is_complete() {
                    mask.set_allowed(tok, true);
                }
                continue;
            }
            let piece = &self.vocab_pieces[tid];
            if !piece.is_empty() && self.step_slice(piece).is_some() {
                mask.set_allowed(tok, true);
            }
        }
        mask
    }

    fn advance_token(&mut self, token: TokenId) -> CoreResult<()> {
        if Some(token) == self.eos_token {
            if self.is_complete() {
                return Ok(());
            }
            return Err(CoreError::GrammarDeadlock(
                "premature EOS token before JSON schema object completed",
            ));
        }
        let idx = token.0 as usize;
        let piece = self
            .vocab_pieces
            .get(idx)
            .ok_or(CoreError::GrammarDeadlock(
                "token ID out of schema grammar vocabulary",
            ))?;
        if piece.is_empty() {
            return Err(CoreError::GrammarDeadlock(
                "empty token piece cannot advance JsonSchemaGrammar",
            ));
        }
        self.state = self.step_slice(piece).ok_or(CoreError::GrammarDeadlock(
            "token violates JsonSchemaGrammar field or type constraint",
        ))?;
        Ok(())
    }
}

const QWEN4_OPEN_TAG: &[u8] = b"<tool_call>";
const QWEN4_CLOSE_TAG: &[u8] = b"</tool_call>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolCallMode {
    StrictJson,
    Qwen4ToolCall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumberLexState {
    Sign,
    Zero,
    IntDigits,
    FracStart,
    FracDigits,
    ExpStart,
    ExpSign,
    ExpDigits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolJsonLexState {
    BeforeStart,
    InOpenTag { idx: usize },
    ExpectRootObjectAfterTag,
    ExpectObjectKeyOrEnd,
    ExpectObjectKey,
    InString,
    InStringEscape,
    InStringUnicodeEscape { remaining: u8 },
    AfterKeyExpectColon,
    ExpectValue,
    ExpectArrayValueOrEnd,
    InNumber(NumberLexState),
    InLiteral { target: &'static [u8], idx: usize },
    AfterValue,
    ExpectCloseTag,
    InCloseTag { idx: usize },
    Complete,
}

#[derive(Clone, Debug)]
struct ToolCallState {
    lex: ToolJsonLexState,
    stack: Vec<ContainerKind>,
    opened_wrapper_tag: bool,
    in_key_string: bool,
    capturing_root_key: bool,
    root_key_buf: Vec<u8>,
    expecting_tool_name_value: bool,
    in_tool_name_value: bool,
    tool_name_buf: Vec<u8>,
    saw_valid_tool_name: bool,
}

impl Default for ToolCallState {
    fn default() -> Self {
        Self {
            lex: ToolJsonLexState::BeforeStart,
            stack: Vec::new(),
            opened_wrapper_tag: false,
            in_key_string: false,
            capturing_root_key: false,
            root_key_buf: Vec::new(),
            expecting_tool_name_value: false,
            in_tool_name_value: false,
            tool_name_buf: Vec::new(),
            saw_valid_tool_name: false,
        }
    }
}

/// Incremental byte-level constrained decoding grammar for strict standalone JSON objects
/// and Qwen4 `<tool_call>...</tool_call>` tool-invocation payloads.
#[derive(Clone, Debug)]
pub struct ToolCallJsonGrammar {
    mode: ToolCallMode,
    allowed_tool_names: Vec<String>,
    state: ToolCallState,
}

impl ToolCallJsonGrammar {
    /// Creates a grammar enforcing a strict standalone JSON object.
    /// When `allowed_tool_names` is non-empty, the root object must include a `"name"` string
    /// matching one of the allowed tool names.
    #[must_use]
    pub fn new_strict_json(allowed_tool_names: Vec<String>) -> Self {
        Self {
            mode: ToolCallMode::StrictJson,
            allowed_tool_names,
            state: ToolCallState::default(),
        }
    }

    /// Creates a grammar enforcing an optional `<tool_call>` wrapper, a strict valid JSON object
    /// with balanced containers/strings/escapes/numbers/booleans/null, and a matching closing
    /// `</tool_call>` tag whenever `<tool_call>` was opened.
    /// When `allowed_tool_names` is non-empty, the root object must include a `"name"` string
    /// matching one of the allowed tool names.
    #[must_use]
    pub fn new_qwen4_tool_call(allowed_tool_names: Vec<String>) -> Self {
        Self {
            mode: ToolCallMode::Qwen4ToolCall,
            allowed_tool_names,
            state: ToolCallState::default(),
        }
    }

    /// Returns `true` if `candidate_bytes` is a valid incremental continuation from the current state.
    #[must_use]
    pub fn can_accept_bytes(&self, candidate_bytes: &[u8]) -> bool {
        self.step_slice(&self.state, candidate_bytes).is_some()
    }

    /// Atomically advances the grammar state by `committed_bytes`.
    /// Leaves the state unchanged and returns an error description if any byte violates the grammar.
    pub fn advance_bytes(&mut self, committed_bytes: &[u8]) -> Result<(), String> {
        let mut cur = self.state.clone();
        for (offset, &byte) in committed_bytes.iter().enumerate() {
            match self.step_byte(&cur, byte) {
                Some(next) => cur = next,
                None => {
                    return Err(format!(
                        "grammar violation at byte offset {offset} (byte 0x{byte:02x}) in state {:?}",
                        cur.lex
                    ));
                }
            }
        }
        self.state = cur;
        Ok(())
    }

    /// Returns `true` iff a complete valid JSON object (and matching `</tool_call>` if `<tool_call>`
    /// was opened) has been closed.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self.state.lex, ToolJsonLexState::Complete)
    }

    /// Evaluates every vocabulary token piece and returns a boolean mask where `true` indicates
    /// a non-empty token that legally advances the grammar.
    #[must_use]
    pub fn filter_allowed_vocab_ids(&self, vocab_bytes: &[&[u8]]) -> Vec<bool> {
        vocab_bytes
            .iter()
            .map(|piece| !piece.is_empty() && self.can_accept_bytes(piece))
            .collect()
    }

    /// Selects the highest-logit finite token whose byte piece legally advances the grammar.
    /// Returns `None` if no finite allowed token exists.
    #[must_use]
    pub fn select_best_allowed_token(&self, logits: &[f32], vocab_bytes: &[&[u8]]) -> Option<u32> {
        let limit = logits.len().min(vocab_bytes.len());
        let mut best: Option<(u32, f32)> = None;
        for idx in 0..limit {
            let logit = logits[idx];
            if !logit.is_finite() {
                continue;
            }
            if let Some((_, best_logit)) = best {
                if logit <= best_logit {
                    continue;
                }
            }
            let piece = vocab_bytes[idx];
            if !piece.is_empty() && self.can_accept_bytes(piece) {
                best = Some((idx as u32, logit));
            }
        }
        best.map(|(tid, _)| tid)
    }

    fn finish_object(&self, mut next: ToolCallState) -> Option<ToolCallState> {
        if next.stack.pop() != Some(ContainerKind::Object) {
            return None;
        }
        if next.stack.is_empty() {
            if !self.allowed_tool_names.is_empty() && !next.saw_valid_tool_name {
                return None;
            }
            next.lex = if next.opened_wrapper_tag {
                ToolJsonLexState::ExpectCloseTag
            } else {
                ToolJsonLexState::Complete
            };
        } else {
            next.lex = ToolJsonLexState::AfterValue;
        }
        Some(next)
    }

    fn step_byte(&self, state: &ToolCallState, b: u8) -> Option<ToolCallState> {
        let mut next = state.clone();
        let is_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');

        match next.lex {
            ToolJsonLexState::BeforeStart => {
                if is_ws {
                    return Some(next);
                }
                if b == b'{' {
                    next.opened_wrapper_tag = false;
                    next.stack.push(ContainerKind::Object);
                    next.lex = ToolJsonLexState::ExpectObjectKeyOrEnd;
                    Some(next)
                } else if self.mode == ToolCallMode::Qwen4ToolCall && b == QWEN4_OPEN_TAG[0] {
                    next.opened_wrapper_tag = true;
                    next.lex = ToolJsonLexState::InOpenTag { idx: 1 };
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::InOpenTag { idx } => {
                if b == QWEN4_OPEN_TAG[idx] {
                    if idx + 1 == QWEN4_OPEN_TAG.len() {
                        next.lex = ToolJsonLexState::ExpectRootObjectAfterTag;
                    } else {
                        next.lex = ToolJsonLexState::InOpenTag { idx: idx + 1 };
                    }
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::ExpectRootObjectAfterTag => {
                if is_ws {
                    Some(next)
                } else if b == b'{' {
                    next.stack.push(ContainerKind::Object);
                    next.lex = ToolJsonLexState::ExpectObjectKeyOrEnd;
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::ExpectObjectKeyOrEnd => {
                if is_ws {
                    return Some(next);
                }
                match b {
                    b'"' => {
                        next.in_key_string = true;
                        next.capturing_root_key =
                            next.stack.len() == 1 && !self.allowed_tool_names.is_empty();
                        next.root_key_buf.clear();
                        next.lex = ToolJsonLexState::InString;
                        Some(next)
                    }
                    b'}' if next.stack.last() == Some(&ContainerKind::Object) => {
                        self.finish_object(next)
                    }
                    _ => None,
                }
            }
            ToolJsonLexState::ExpectObjectKey => {
                if is_ws {
                    return Some(next);
                }
                if b == b'"' {
                    next.in_key_string = true;
                    next.capturing_root_key =
                        next.stack.len() == 1 && !self.allowed_tool_names.is_empty();
                    next.root_key_buf.clear();
                    next.lex = ToolJsonLexState::InString;
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::InString => match b {
                b'\\' => {
                    next.lex = ToolJsonLexState::InStringEscape;
                    Some(next)
                }
                b'"' => {
                    if next.in_key_string {
                        next.in_key_string = false;
                        if next.capturing_root_key {
                            next.capturing_root_key = false;
                            next.expecting_tool_name_value = next.root_key_buf == b"name";
                            next.root_key_buf.clear();
                        }
                        next.lex = ToolJsonLexState::AfterKeyExpectColon;
                        Some(next)
                    } else {
                        if next.in_tool_name_value {
                            let matched = self
                                .allowed_tool_names
                                .iter()
                                .any(|name| name.as_bytes() == next.tool_name_buf.as_slice());
                            if !matched {
                                return None;
                            }
                            next.in_tool_name_value = false;
                            next.tool_name_buf.clear();
                            next.saw_valid_tool_name = true;
                        }
                        next.lex = ToolJsonLexState::AfterValue;
                        Some(next)
                    }
                }
                0x20..=0x7e | 0x80..=0xff => {
                    if next.capturing_root_key && next.root_key_buf.len() < 5 {
                        next.root_key_buf.push(b);
                    }
                    if next.in_tool_name_value {
                        next.tool_name_buf.push(b);
                        let has_prefix = self
                            .allowed_tool_names
                            .iter()
                            .any(|name| name.as_bytes().starts_with(&next.tool_name_buf));
                        if !has_prefix {
                            return None;
                        }
                    }
                    Some(next)
                }
                _ => None,
            },
            ToolJsonLexState::InStringEscape => {
                if b == b'u' {
                    if next.in_tool_name_value {
                        return None;
                    }
                    if next.capturing_root_key && next.root_key_buf.len() < 5 {
                        next.root_key_buf.push(0);
                    }
                    next.lex = ToolJsonLexState::InStringUnicodeEscape { remaining: 4 };
                    return Some(next);
                }
                let unescaped = match b {
                    b'"' => b'"',
                    b'\\' => b'\\',
                    b'/' => b'/',
                    b'b' => 0x08,
                    b'f' => 0x0c,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    _ => return None,
                };
                if next.capturing_root_key && next.root_key_buf.len() < 5 {
                    next.root_key_buf.push(unescaped);
                }
                if next.in_tool_name_value {
                    next.tool_name_buf.push(unescaped);
                    let has_prefix = self
                        .allowed_tool_names
                        .iter()
                        .any(|name| name.as_bytes().starts_with(&next.tool_name_buf));
                    if !has_prefix {
                        return None;
                    }
                }
                next.lex = ToolJsonLexState::InString;
                Some(next)
            }
            ToolJsonLexState::InStringUnicodeEscape { remaining } => {
                if b.is_ascii_hexdigit() {
                    if remaining <= 1 {
                        next.lex = ToolJsonLexState::InString;
                    } else {
                        next.lex = ToolJsonLexState::InStringUnicodeEscape {
                            remaining: remaining - 1,
                        };
                    }
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::AfterKeyExpectColon => {
                if is_ws {
                    Some(next)
                } else if b == b':' {
                    next.lex = ToolJsonLexState::ExpectValue;
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::ExpectValue | ToolJsonLexState::ExpectArrayValueOrEnd => {
                if is_ws {
                    return Some(next);
                }
                if next.lex == ToolJsonLexState::ExpectArrayValueOrEnd
                    && b == b']'
                    && next.stack.last() == Some(&ContainerKind::Array)
                {
                    next.stack.pop();
                    next.lex = ToolJsonLexState::AfterValue;
                    return Some(next);
                }
                if next.expecting_tool_name_value {
                    if b != b'"' {
                        return None;
                    }
                    next.expecting_tool_name_value = false;
                    next.in_key_string = false;
                    next.in_tool_name_value = true;
                    next.tool_name_buf.clear();
                    next.lex = ToolJsonLexState::InString;
                    return Some(next);
                }
                match b {
                    b'{' => {
                        next.stack.push(ContainerKind::Object);
                        next.lex = ToolJsonLexState::ExpectObjectKeyOrEnd;
                        Some(next)
                    }
                    b'[' => {
                        next.stack.push(ContainerKind::Array);
                        next.lex = ToolJsonLexState::ExpectArrayValueOrEnd;
                        Some(next)
                    }
                    b'"' => {
                        next.in_key_string = false;
                        next.lex = ToolJsonLexState::InString;
                        Some(next)
                    }
                    b'-' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::Sign);
                        Some(next)
                    }
                    b'0' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::Zero);
                        Some(next)
                    }
                    b'1'..=b'9' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::IntDigits);
                        Some(next)
                    }
                    b't' => {
                        next.lex = ToolJsonLexState::InLiteral {
                            target: b"true",
                            idx: 1,
                        };
                        Some(next)
                    }
                    b'f' => {
                        next.lex = ToolJsonLexState::InLiteral {
                            target: b"false",
                            idx: 1,
                        };
                        Some(next)
                    }
                    b'n' => {
                        next.lex = ToolJsonLexState::InLiteral {
                            target: b"null",
                            idx: 1,
                        };
                        Some(next)
                    }
                    _ => None,
                }
            }
            ToolJsonLexState::InNumber(num_state) => match num_state {
                NumberLexState::Sign => match b {
                    b'0' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::Zero);
                        Some(next)
                    }
                    b'1'..=b'9' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::IntDigits);
                        Some(next)
                    }
                    _ => None,
                },
                NumberLexState::Zero => match b {
                    b'.' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::FracStart);
                        Some(next)
                    }
                    b'e' | b'E' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::ExpStart);
                        Some(next)
                    }
                    b'0'..=b'9' => None,
                    _ => {
                        next.lex = ToolJsonLexState::AfterValue;
                        self.step_byte(&next, b)
                    }
                },
                NumberLexState::IntDigits => match b {
                    b'0'..=b'9' => Some(next),
                    b'.' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::FracStart);
                        Some(next)
                    }
                    b'e' | b'E' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::ExpStart);
                        Some(next)
                    }
                    _ => {
                        next.lex = ToolJsonLexState::AfterValue;
                        self.step_byte(&next, b)
                    }
                },
                NumberLexState::FracStart => match b {
                    b'0'..=b'9' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::FracDigits);
                        Some(next)
                    }
                    _ => None,
                },
                NumberLexState::FracDigits => match b {
                    b'0'..=b'9' => Some(next),
                    b'e' | b'E' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::ExpStart);
                        Some(next)
                    }
                    _ => {
                        next.lex = ToolJsonLexState::AfterValue;
                        self.step_byte(&next, b)
                    }
                },
                NumberLexState::ExpStart => match b {
                    b'+' | b'-' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::ExpSign);
                        Some(next)
                    }
                    b'0'..=b'9' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::ExpDigits);
                        Some(next)
                    }
                    _ => None,
                },
                NumberLexState::ExpSign => match b {
                    b'0'..=b'9' => {
                        next.lex = ToolJsonLexState::InNumber(NumberLexState::ExpDigits);
                        Some(next)
                    }
                    _ => None,
                },
                NumberLexState::ExpDigits => match b {
                    b'0'..=b'9' => Some(next),
                    _ => {
                        next.lex = ToolJsonLexState::AfterValue;
                        self.step_byte(&next, b)
                    }
                },
            },
            ToolJsonLexState::InLiteral { target, idx } => {
                if b == target[idx] {
                    if idx + 1 == target.len() {
                        next.lex = ToolJsonLexState::AfterValue;
                    } else {
                        next.lex = ToolJsonLexState::InLiteral {
                            target,
                            idx: idx + 1,
                        };
                    }
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::AfterValue => {
                if is_ws {
                    return Some(next);
                }
                match (b, next.stack.last()) {
                    (b',', Some(ContainerKind::Object)) => {
                        next.lex = ToolJsonLexState::ExpectObjectKey;
                        Some(next)
                    }
                    (b',', Some(ContainerKind::Array)) => {
                        next.lex = ToolJsonLexState::ExpectValue;
                        Some(next)
                    }
                    (b'}', Some(ContainerKind::Object)) => self.finish_object(next),
                    (b']', Some(ContainerKind::Array)) => {
                        next.stack.pop();
                        next.lex = ToolJsonLexState::AfterValue;
                        Some(next)
                    }
                    _ => None,
                }
            }
            ToolJsonLexState::ExpectCloseTag => {
                if is_ws {
                    Some(next)
                } else if b == QWEN4_CLOSE_TAG[0] {
                    next.lex = ToolJsonLexState::InCloseTag { idx: 1 };
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::InCloseTag { idx } => {
                if b == QWEN4_CLOSE_TAG[idx] {
                    if idx + 1 == QWEN4_CLOSE_TAG.len() {
                        next.lex = ToolJsonLexState::Complete;
                    } else {
                        next.lex = ToolJsonLexState::InCloseTag { idx: idx + 1 };
                    }
                    Some(next)
                } else {
                    None
                }
            }
            ToolJsonLexState::Complete => {
                if is_ws {
                    Some(next)
                } else {
                    None
                }
            }
        }
    }

    fn step_slice(&self, state: &ToolCallState, bytes: &[u8]) -> Option<ToolCallState> {
        let mut cur = state.clone();
        for &b in bytes {
            cur = self.step_byte(&cur, b)?;
        }
        Some(cur)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn json_pushdown_automaton_masks_illegal_tokens_and_permits_eos_only_when_balanced() {
        let vocab = Arc::new(vec![
            b"{".to_vec(),            // 0
            b"\"severity\"".to_vec(), // 1
            b":".to_vec(),            // 2
            b"\"high\"".to_vec(),     // 3
            b"}".to_vec(),            // 4
            b"INVALID".to_vec(),      // 5
            Vec::new(),               // 6 = EOS
        ]);
        let mut g = JsonGrammarAutomaton::new_root_object(vocab, Some(TokenId(6)));

        // Step 0: `{` or string `"severity"`/"\"high\"" allowed as JSON root value, `}` and `:` and `EOS` forbidden!
        let m0 = g.current_mask(7);
        assert!(m0.is_allowed(TokenId(0)));
        assert!(!m0.is_allowed(TokenId(2)));
        assert!(!m0.is_allowed(TokenId(4)));
        assert!(!m0.is_allowed(TokenId(5)));
        assert!(!m0.is_allowed(TokenId(6)));

        g.advance_token(TokenId(0)).unwrap(); // `{`
        let m1 = g.current_mask(7);
        assert!(m1.is_allowed(TokenId(1))); // `"severity"`
        assert!(m1.is_allowed(TokenId(4))); // `{}` empty object valid!
        assert!(!m1.is_allowed(TokenId(2))); // `:` invalid before key!

        g.advance_token(TokenId(1)).unwrap(); // `"severity"`
        g.advance_token(TokenId(2)).unwrap(); // `:`
        g.advance_token(TokenId(3)).unwrap(); // `"high"`
        assert!(!g.current_mask(7).is_allowed(TokenId(6))); // EOS still forbidden before `}`!
        g.advance_token(TokenId(4)).unwrap(); // `}`
        assert!(g.is_complete());
        assert!(g.current_mask(7).is_allowed(TokenId(6))); // EOS now legal!
    }

    #[test]
    fn json_schema_grammar_enforces_sarif_fields_and_types() {
        let schema = vec![
            ("rule_id".to_string(), JsonFieldType::String),
            ("severity".to_string(), JsonFieldType::Number),
            ("blocked".to_string(), JsonFieldType::Boolean),
            ("meta".to_string(), JsonFieldType::Object),
            ("tags".to_string(), JsonFieldType::Array),
        ];
        let vocab = Arc::new(vec![
            b"{".to_vec(),                 // 0
            b"\"rule_id\"".to_vec(),       // 1
            b"\"unknown_key\"".to_vec(),   // 2
            b":".to_vec(),                 // 3
            b"\"SARIF-SQLI-01\"".to_vec(), // 4
            b",".to_vec(),                 // 5
            b"\"severity\"".to_vec(),      // 6
            b"9.5".to_vec(),               // 7
            b"\"blocked\"".to_vec(),       // 8
            b"true".to_vec(),              // 9
            b"\"meta\"".to_vec(),          // 10
            b"{\"src\":\"waf\"}".to_vec(), // 11
            b"\"tags\"".to_vec(),          // 12
            b"[\"sqli\"]".to_vec(),        // 13
            b"}".to_vec(),                 // 14
            Vec::new(),                    // 15 = EOS
        ]);
        let mut g = JsonSchemaGrammar::new(schema, vocab, Some(TokenId(15)));

        // Must start with `{`.
        let m0 = g.checked_mask(16).unwrap();
        assert!(m0.is_allowed(TokenId(0)));
        assert!(!m0.is_allowed(TokenId(1)));
        assert!(!m0.is_allowed(TokenId(14)));
        assert!(!m0.is_allowed(TokenId(15)));
        g.advance_token(TokenId(0)).unwrap();

        // Expects `"rule_id"`, rejects `"unknown_key"` and `"severity"`.
        let m1 = g.checked_mask(16).unwrap();
        assert!(m1.is_allowed(TokenId(1)));
        assert!(!m1.is_allowed(TokenId(2)));
        assert!(!m1.is_allowed(TokenId(6)));
        assert!(matches!(
            g.advance_token(TokenId(2)),
            Err(CoreError::GrammarDeadlock(_))
        ));
        g.advance_token(TokenId(1)).unwrap();
        g.advance_token(TokenId(3)).unwrap(); // `:`

        // Expects string value for `rule_id`; rejects number `9.5` and boolean `true`.
        let m_val0 = g.checked_mask(16).unwrap();
        assert!(m_val0.is_allowed(TokenId(4)));
        assert!(!m_val0.is_allowed(TokenId(7)));
        assert!(!m_val0.is_allowed(TokenId(9)));
        g.advance_token(TokenId(4)).unwrap();
        g.advance_token(TokenId(5)).unwrap(); // `,`

        // Expects `"severity"` -> number; rejects string `"SARIF-SQLI-01"`.
        g.advance_token(TokenId(6)).unwrap();
        g.advance_token(TokenId(3)).unwrap();
        let m_val1 = g.checked_mask(16).unwrap();
        assert!(m_val1.is_allowed(TokenId(7)));
        assert!(!m_val1.is_allowed(TokenId(4)));
        assert!(!m_val1.is_allowed(TokenId(9)));
        assert!(matches!(
            g.advance_token(TokenId(4)),
            Err(CoreError::GrammarDeadlock(_))
        ));
        g.advance_token(TokenId(7)).unwrap();
        g.advance_token(TokenId(5)).unwrap(); // `,`

        // Expects `"blocked"` -> boolean; rejects string and number.
        g.advance_token(TokenId(8)).unwrap();
        g.advance_token(TokenId(3)).unwrap();
        let m_val2 = g.checked_mask(16).unwrap();
        assert!(m_val2.is_allowed(TokenId(9)));
        assert!(!m_val2.is_allowed(TokenId(4)));
        assert!(!m_val2.is_allowed(TokenId(7)));
        g.advance_token(TokenId(9)).unwrap();
        g.advance_token(TokenId(5)).unwrap(); // `,`

        // Expects `"meta"` -> object.
        g.advance_token(TokenId(10)).unwrap();
        g.advance_token(TokenId(3)).unwrap();
        let m_val3 = g.checked_mask(16).unwrap();
        assert!(m_val3.is_allowed(TokenId(11)));
        assert!(!m_val3.is_allowed(TokenId(13)));
        g.advance_token(TokenId(11)).unwrap();
        g.advance_token(TokenId(5)).unwrap(); // `,`

        // Expects `"tags"` -> array.
        g.advance_token(TokenId(12)).unwrap();
        g.advance_token(TokenId(3)).unwrap();
        let m_val4 = g.checked_mask(16).unwrap();
        assert!(m_val4.is_allowed(TokenId(13)));
        assert!(!m_val4.is_allowed(TokenId(11)));
        g.advance_token(TokenId(13)).unwrap();

        // Only `}` is legal now; EOS still forbidden until closed.
        assert!(!g.current_mask(16).is_allowed(TokenId(15)));
        g.advance_token(TokenId(14)).unwrap();
        assert!(g.is_complete());
        assert!(g.current_mask(16).is_allowed(TokenId(15)));
        g.advance_token(TokenId(15)).unwrap();
    }

    #[test]
    fn json_schema_grammar_reports_deadlock_on_unmatched_vocabulary() {
        let schema = vec![("severity".to_string(), JsonFieldType::Number)];
        // Vocabulary contains `{`, `"severity"`, `:`, and ONLY a string value — no digits!
        let vocab = Arc::new(vec![
            b"{".to_vec(),
            b"\"severity\"".to_vec(),
            b":".to_vec(),
            b"\"not_a_number\"".to_vec(),
        ]);
        let mut g = JsonSchemaGrammar::new(schema, vocab, None);
        g.advance_token(TokenId(0)).unwrap();
        g.advance_token(TokenId(1)).unwrap();
        g.advance_token(TokenId(2)).unwrap();

        // No token in the vocabulary can legally start a number: deadlock!
        assert!(matches!(
            g.checked_mask(4),
            Err(CoreError::GrammarDeadlock(_))
        ));
        let mask = g.current_mask(4);
        let mut logits = [1.0, 2.0, 3.0, 4.0];
        assert!(matches!(
            apply_grammar_mask_in_place(&mut logits, &mask),
            Err(CoreError::GrammarDeadlock(_))
        ));
    }

    #[test]
    fn tool_call_grammar_accepts_nested_json_strings_arrays_numbers_and_literals() {
        let mut g = ToolCallJsonGrammar::new_strict_json(Vec::new());
        let payload = br#"{"nested":{"escaped":"line1\n\"quoted\"\\\u0041","nums":[-0,0,42,-3.14,1e5,2.5E-3],"flags":[true,false,null],"empty_arr":[],"empty_obj":{}}}"#;

        for chunk in payload.chunks(3) {
            assert!(!g.is_complete());
            assert!(g.can_accept_bytes(chunk));
            g.advance_bytes(chunk).unwrap();
        }
        assert!(g.is_complete());
        // Trailing whitespace is allowed, but trailing garbage is strictly rejected.
        assert!(g.can_accept_bytes(b" \n\t"));
        assert!(!g.can_accept_bytes(b" garbage"));
        assert!(g.advance_bytes(b" extra").is_err());
        assert!(g.is_complete());
    }

    #[test]
    fn tool_call_grammar_accepts_qwen4_wrapped_and_unwrapped_payloads() {
        let allowed = vec!["read_file".to_string(), "search_code".to_string()];

        // 1. Wrapped in <tool_call> ... </tool_call>
        let mut wrapped = ToolCallJsonGrammar::new_qwen4_tool_call(allowed.clone());
        let chunks: &[&[u8]] = &[
            b"<tool_",
            b"call>\n",
            b"{\"name\": \"read_",
            b"file\", \"arguments\": {\"path\": \"src/lib.rs\", \"lines\": [1, 50]}}",
        ];
        for chunk in chunks {
            assert!(wrapped.can_accept_bytes(chunk));
            wrapped.advance_bytes(chunk).unwrap();
            assert!(!wrapped.is_complete());
        }
        assert!(wrapped.can_accept_bytes(b"\n</tool_call>"));
        assert!(!wrapped.can_accept_bytes(b"\n</wrong_tag>"));
        wrapped.advance_bytes(b"\n</tool_call>").unwrap();
        assert!(wrapped.is_complete());
        assert!(!wrapped.can_accept_bytes(b"trailing"));

        // 2. Standalone JSON object in Qwen4 mode (optional wrapper omitted)
        let mut unwrapped = ToolCallJsonGrammar::new_qwen4_tool_call(allowed);
        let standalone = br#"{"name": "search_code", "arguments": {"query": "ToolCall"}}"#;
        unwrapped.advance_bytes(standalone).unwrap();
        assert!(unwrapped.is_complete());
        // Closing </tool_call> is rejected when <tool_call> was never opened.
        assert!(!unwrapped.can_accept_bytes(b"</tool_call>"));
    }

    #[test]
    fn tool_call_grammar_enforces_allowed_tool_names() {
        let allowed = vec!["get_weather".to_string(), "get_time".to_string()];
        let mut g = ToolCallJsonGrammar::new_qwen4_tool_call(allowed);
        g.advance_bytes(b"<tool_call>\n{\"name\": \"").unwrap();

        // Prefix "get_" matches both allowed names.
        assert!(g.can_accept_bytes(b"get_"));
        // Prefix "delete" matches none -> immediately rejected.
        assert!(!g.can_accept_bytes(b"delete"));
        // Incomplete tool name closed prematurely -> rejected.
        assert!(!g.can_accept_bytes(b"get_\""));

        g.advance_bytes(b"get_weather\", \"arguments\": {\"unit\": \"c\"}}")
            .unwrap();
        assert!(!g.is_complete());
        g.advance_bytes(b"\n</tool_call>").unwrap();
        assert!(g.is_complete());

        // Missing "name" key when allowed_tool_names is non-empty -> rejected at closing `}`.
        let mut missing_name =
            ToolCallJsonGrammar::new_strict_json(vec!["get_weather".to_string()]);
        missing_name.advance_bytes(b"{\"arguments\": {}").unwrap();
        assert!(!missing_name.can_accept_bytes(b"}"));
    }

    #[test]
    fn tool_call_grammar_rejects_malformed_json_unclosed_quotes_and_trailing_garbage() {
        let invalid_cases: &[&[u8]] = &[
            b"not_json",
            b"[1, 2, 3]",                  // root must be object, not array
            b"{\"a\": 1,}",                // trailing comma in object
            b"{\"a\": [1,]}",              // trailing comma in array
            b"{\"a\": 01}",                // leading zero in number
            b"{\"a\": -}",                 // bare minus sign
            b"{\"a\": 1.}",                // trailing dot without frac digits
            b"{\"a\": 1e+}",               // exponent without digits
            b"{\"a\": \"bad\\xescape\"}",  // invalid escape sequence
            b"{\"a\": \"bad\\u12GZ\"}",    // invalid unicode hex escape
            b"{\"a\": \"unclosed\n\"}",    // unescaped control char in string
            b"{\"a\": tru}",               // truncated literal
            b"{\"a\": 1} trailing",        // trailing garbage after object
            b"<tool_call>{\"a\":1}</tool", // truncated closing tag
        ];

        for &case in invalid_cases {
            let mut g = ToolCallJsonGrammar::new_strict_json(Vec::new());
            let accepted_and_complete = g.advance_bytes(case).is_ok() && g.is_complete();
            assert!(
                !accepted_and_complete,
                "expected strict JSON grammar to reject {:?}",
                String::from_utf8_lossy(case)
            );
        }

        // Unclosed quote is never complete even if `}` appears inside the string literal.
        let mut unclosed = ToolCallJsonGrammar::new_strict_json(Vec::new());
        unclosed.advance_bytes(b"{\"msg\": \"still open}").unwrap();
        assert!(!unclosed.is_complete());
        assert!(!unclosed.can_accept_bytes(b"\n"));
    }

    #[test]
    fn tool_call_grammar_filters_vocab_and_selects_best_allowed_token() {
        let mut g = ToolCallJsonGrammar::new_qwen4_tool_call(vec!["read_file".to_string()]);
        let vocab: Vec<&[u8]> = vec![
            b"INVALID",        // 0: illegal
            b"<tool_call>\n",  // 1: legal wrapper
            b"{",              // 2: legal direct object
            b"\"name\": ",     // 3: legal after `{`
            b"\"read_file\"",  // 4: legal after `"name": `
            b"\"rm_rf\"",      // 5: illegal tool name
            b"}",              // 6: legal after valid name
            b"\n</tool_call>", // 7: legal after `}` when wrapped
            b"",               // 8: empty piece never selected
        ];

        // Step 0: token 0 has highest logit (10.0) but is illegal; token 1 (5.0) beats token 2 (2.0).
        let mask0 = g.filter_allowed_vocab_ids(&vocab);
        assert_eq!(
            mask0,
            vec![false, true, true, false, false, false, false, false, false]
        );
        let logits0 = [10.0_f32, 5.0, 2.0, 9.0, 9.0, 9.0, 9.0, 9.0, 99.0];
        let tok0 = g.select_best_allowed_token(&logits0, &vocab).unwrap();
        assert_eq!(tok0, 1);
        g.advance_bytes(vocab[tok0 as usize]).unwrap();

        // Step 1: only `{` (token 2) is legal.
        let logits1 = [100.0_f32, 50.0, -1.5, 20.0, 20.0, 20.0, 20.0, 20.0, 99.0];
        let tok1 = g.select_best_allowed_token(&logits1, &vocab).unwrap();
        assert_eq!(tok1, 2);
        g.advance_bytes(vocab[tok1 as usize]).unwrap();

        // Step 2: `}` (token 6, logit 50.0) is illegal because tool name not seen; `"name": ` (token 3) wins.
        let logits2 = [10.0_f32, 10.0, 10.0, 12.0, 10.0, 10.0, 50.0, 10.0, 10.0];
        let tok2 = g.select_best_allowed_token(&logits2, &vocab).unwrap();
        assert_eq!(tok2, 3);
        g.advance_bytes(vocab[tok2 as usize]).unwrap();

        // Step 3: `"rm_rf"` (token 5) has higher logit (99.0) than `"read_file"` (token 4, 0.5),
        // but grammar masks out `"rm_rf"` and picks `"read_file"`.
        let logits3 = [10.0_f32, 10.0, 10.0, 10.0, 0.5, 99.0, 10.0, 10.0, 10.0];
        let tok3 = g.select_best_allowed_token(&logits3, &vocab).unwrap();
        assert_eq!(tok3, 4);
        g.advance_bytes(vocab[tok3 as usize]).unwrap();

        // Step 4: `}` (token 6) closes root object.
        let logits4 = [10.0_f32, 10.0, 10.0, 10.0, 10.0, 10.0, -0.25, 99.0, 10.0];
        let tok4 = g.select_best_allowed_token(&logits4, &vocab).unwrap();
        assert_eq!(tok4, 6);
        g.advance_bytes(vocab[tok4 as usize]).unwrap();
        assert!(!g.is_complete());

        // Step 5: `\n</tool_call>` (token 7) closes wrapper tag.
        let logits5 = [f32::NAN, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 3.0, 10.0];
        let tok5 = g.select_best_allowed_token(&logits5, &vocab).unwrap();
        assert_eq!(tok5, 7);
        g.advance_bytes(vocab[tok5 as usize]).unwrap();
        assert!(g.is_complete());

        // Step 6: no token in `vocab` can legally continue after completion.
        let logits6 = [1.0_f32; 9];
        assert_eq!(g.select_best_allowed_token(&logits6, &vocab), None);
    }
}
