//! DeepSeek-V4.1 span-isolated prompt encoder, leading-space DSML tool-call formatter,
//! and validated `ReasoningEffort` (`Q65`, `Q78`, `DS.3` #7).
//!
//! Guarantees strict separation between structural template control spans and untrusted user /
//! `<tool_result>` literal spans: literal bodies are encoded strictly via non-special encoding
//! so embedded strings such as `<think>`, `</think>`, `<｜System｜>`, or `<｜deepseek_image｜>`
//! NEVER inject control token IDs or flip `image_mask = true`.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// Exact canonical DeepSeek-V4.1 control token strings (Unicode U+FF5C `｜`, U+2581 `▁`).
pub const DS41_BOS_STR: &str = "<｜begin▁of▁sentence｜>";
pub const DS41_EOS_STR: &str = "<｜end▁of▁sentence｜>";
pub const DS41_SYSTEM_STR: &str = "<｜System｜>";
pub const DS41_USER_STR: &str = "<｜User｜>";
pub const DS41_ASSISTANT_STR: &str = "<｜Assistant｜>";
pub const DS41_THINK_OPEN_STR: &str = "<think>";
pub const DS41_THINK_CLOSE_STR: &str = "</think>";
pub const DS41_IMAGE_STR: &str = "<｜deepseek_image｜>";

/// Leading-space DSML tool-call structural delimiters (`DS.3` #7).
pub const DS41_DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
pub const DS41_DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
pub const DS41_DSML_INVOKE_OPEN_PREFIX: &str = "<｜DSML｜ invoke name=\"";
pub const DS41_DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
pub const DS41_DSML_PARAM_OPEN_PREFIX: &str = "<｜DSML｜ parameter name=\"";
pub const DS41_DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

/// Canonical DSpark masked/noise draft token ID (`DS.3` #6).
pub const DS41_DSPARK_NOISE_TOKEN_ID: u32 = 128_799;

/// Minimum allowed `ReasoningEffort` value (`1..=100`).
pub const DS41_REASONING_EFFORT_MIN: u8 = 1;
/// Default `ReasoningEffort` value (`75`).
pub const DS41_REASONING_EFFORT_DEFAULT: u8 = 75;
/// Maximum allowed `ReasoningEffort` value (`1..=100`).
pub const DS41_REASONING_EFFORT_MAX: u8 = 100;

/// Validated DeepSeek-V4.1 reasoning effort level strictly in `1..=100` (default `75`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReasoningEffort(u8);

impl ReasoningEffort {
    /// Default reasoning effort (`75`).
    pub const DEFAULT: Self = Self(DS41_REASONING_EFFORT_DEFAULT);

    /// Validates `level` in `1..=100` and rejects `0` or `> 100`.
    pub fn new(level: u8) -> CoreResult<Self> {
        if !(DS41_REASONING_EFFORT_MIN..=DS41_REASONING_EFFORT_MAX).contains(&level) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "ReasoningEffort::new",
                format!(
                    "reasoning effort {level} out of valid range {DS41_REASONING_EFFORT_MIN}..={DS41_REASONING_EFFORT_MAX}"
                ),
            ));
        }
        Ok(Self(level))
    }

    #[must_use]
    pub const fn value(self) -> u8 {
        self.0
    }

    /// Formats the canonical directive injected in thinking mode (`Reasoning Effort: {n}`).
    #[must_use]
    pub fn format_directive(self) -> String {
        format!("Reasoning Effort: {}", self.0)
    }
}

impl Default for ReasoningEffort {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// DeepSeek-V4.1 generation mode controlling prompt suffix and reasoning-effort injection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ds41PromptMode {
    /// Direct chat mode appending `<｜Assistant｜></think>` to skip extended chain-of-thought.
    Chat,
    /// Thinking mode injecting `Reasoning Effort: {n}` and opening `<｜Assistant｜><think>`.
    Thinking(ReasoningEffort),
}

/// Authoritative template control token variants encoded exclusively by structural spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ds41ControlToken {
    Bos,
    Eos,
    System,
    User,
    Assistant,
    ThinkOpen,
    ThinkClose,
    DeepSeekImage,
}

impl Ds41ControlToken {
    /// Canonical string representation of this special control token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bos => DS41_BOS_STR,
            Self::Eos => DS41_EOS_STR,
            Self::System => DS41_SYSTEM_STR,
            Self::User => DS41_USER_STR,
            Self::Assistant => DS41_ASSISTANT_STR,
            Self::ThinkOpen => DS41_THINK_OPEN_STR,
            Self::ThinkClose => DS41_THINK_CLOSE_STR,
            Self::DeepSeekImage => DS41_IMAGE_STR,
        }
    }
}

/// Special control token ID table for a DeepSeek-V4.1 vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ds41SpecialTokenIds {
    pub bos: u32,
    pub eos: u32,
    pub system: u32,
    pub user: u32,
    pub assistant: u32,
    pub think_open: u32,
    pub think_close: u32,
    pub deepseek_image: u32,
}

impl Default for Ds41SpecialTokenIds {
    fn default() -> Self {
        Self {
            bos: 0,
            eos: 1,
            system: 128_799,
            user: 128_803,
            assistant: 128_804,
            think_open: 128_821,
            think_close: 128_822,
            deepseek_image: 129_264,
        }
    }
}

impl Ds41SpecialTokenIds {
    /// Returns the numeric token ID for `tok`.
    #[must_use]
    pub const fn id_for(&self, tok: Ds41ControlToken) -> u32 {
        match tok {
            Ds41ControlToken::Bos => self.bos,
            Ds41ControlToken::Eos => self.eos,
            Ds41ControlToken::System => self.system,
            Ds41ControlToken::User => self.user,
            Ds41ControlToken::Assistant => self.assistant,
            Ds41ControlToken::ThinkOpen => self.think_open,
            Ds41ControlToken::ThinkClose => self.think_close,
            Ds41ControlToken::DeepSeekImage => self.deepseek_image,
        }
    }

    /// Returns all reserved control token IDs that literal non-special encoding MUST NEVER emit.
    #[must_use]
    pub const fn all_control_ids(&self) -> [u32; 8] {
        [
            self.bos,
            self.eos,
            self.system,
            self.user,
            self.assistant,
            self.think_open,
            self.think_close,
            self.deepseek_image,
        ]
    }

    /// Returns `true` if `token_id` belongs to the reserved template control ID set.
    #[must_use]
    pub fn is_control_id(&self, token_id: u32) -> bool {
        self.all_control_ids().contains(&token_id)
    }

    /// Validates that all 8 control token IDs are pairwise distinct.
    pub fn validate(&self) -> CoreResult<()> {
        let ids = self.all_control_ids();
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                if ids[i] == ids[j] {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "Ds41SpecialTokenIds::validate",
                        format!("duplicate special control token ID {}", ids[i]),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Span-aware tokenizer boundary enforcing strict separation between control spans and literal text.
pub trait Ds41SpanTokenizer {
    /// Returns the special control token ID mapping for this vocabulary.
    fn special_ids(&self) -> Ds41SpecialTokenIds;

    /// Encodes `text` strictly as literal non-special tokens (MUST NEVER emit any ID in
    /// [`Ds41SpecialTokenIds::all_control_ids`], even if `text` contains literal `<think>`,
    /// `<｜System｜>`, or `<｜deepseek_image｜>`).
    fn encode_literal_non_special(&self, text: &str) -> CoreResult<Vec<u32>>;
}

/// Deterministic byte-level fallback span tokenizer (maps UTF-8 bytes `0..256` to IDs `256..512`,
/// completely disjoint from `Ds41SpecialTokenIds::default()`).
#[derive(Clone, Debug, Default)]
pub struct Ds41ByteFallbackTokenizer {
    specials: Ds41SpecialTokenIds,
    byte_offset: u32,
}

impl Ds41ByteFallbackTokenizer {
    #[must_use]
    pub fn new(specials: Ds41SpecialTokenIds) -> Self {
        Self {
            specials,
            byte_offset: 256,
        }
    }
}

impl Ds41SpanTokenizer for Ds41ByteFallbackTokenizer {
    fn special_ids(&self) -> Ds41SpecialTokenIds {
        self.specials
    }

    fn encode_literal_non_special(&self, text: &str) -> CoreResult<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len());
        for &b in text.as_bytes() {
            let id = self.byte_offset + u32::from(b);
            if self.specials.is_control_id(id) {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "Ds41ByteFallbackTokenizer::encode_literal_non_special",
                    format!("literal token ID {id} collides with reserved control token ID"),
                ));
            }
            out.push(id);
        }
        Ok(out)
    }
}

/// Structured DSML tool invocation formatted with canonical leading-space markers (`DS.3` #7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ds41ToolCall {
    pub name: String,
    /// Ordered parameter map: `param_name -> (serialized_value, is_string_literal)`.
    pub parameters: BTreeMap<String, (String, bool)>,
}

/// Formats one or more tool calls using exact leading-space DSML delimiters:
/// `<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`, `<｜DSML｜ parameter name="..." string="...">`.
#[must_use]
pub fn format_dsml_tool_calls(calls: &[Ds41ToolCall]) -> String {
    let mut out = String::new();
    out.push_str(DS41_DSML_CALLS_OPEN);
    out.push('\n');
    for call in calls {
        out.push_str(DS41_DSML_INVOKE_OPEN_PREFIX);
        out.push_str(&escape_xml_attr(&call.name));
        out.push_str("\">\n");
        for (pname, (pval, is_str)) in &call.parameters {
            out.push_str(DS41_DSML_PARAM_OPEN_PREFIX);
            out.push_str(&escape_xml_attr(pname));
            out.push_str("\" string=\"");
            out.push_str(if *is_str { "true" } else { "false" });
            out.push_str("\">");
            out.push_str(pval);
            out.push_str(DS41_DSML_PARAM_CLOSE);
            out.push('\n');
        }
        out.push_str(DS41_DSML_INVOKE_CLOSE);
        out.push('\n');
    }
    out.push_str(DS41_DSML_CALLS_CLOSE);
    out
}

fn escape_xml_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("&quot;"),
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

/// Typed content part inside a user turn; only `ImagePlaceholderSpan` may set `image_mask = true`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ds41UserPart {
    Text(String),
    ImagePlaceholderSpan { num_image_tokens: usize },
}

/// Typed conversation message for DeepSeek-V4.1 span-isolated prompt encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ds41Message {
    System(String),
    User(Vec<Ds41UserPart>),
    Assistant {
        thinking: Option<String>,
        content: String,
        tool_calls: Vec<Ds41ToolCall>,
    },
    ToolResult {
        call_name: String,
        body: String,
    },
}

/// Provenance classification for an encoded prompt span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodedSpanKind {
    Control(Ds41ControlToken),
    TemplateText,
    UntrustedUserLiteral,
    UntrustedToolResultLiteral,
    StructuralImageSlot,
}

/// Audit record tracing each contiguous span emitted into [`Ds41EncodedPrompt`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedSpanTrace {
    pub kind: EncodedSpanKind,
    pub token_start: usize,
    pub token_len: usize,
}

/// Span-isolated encoded DeepSeek-V4.1 prompt with verified `image_mask` and `engram_mask`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ds41EncodedPrompt {
    pub token_ids: Vec<u32>,
    pub image_mask: Vec<bool>,
    pub engram_mask: Vec<bool>,
    pub spans: Vec<EncodedSpanTrace>,
    pub rendered_preview: String,
}

impl Ds41EncodedPrompt {
    /// Returns the number of tokens structurally marked as visual image tokens.
    #[must_use]
    pub fn image_token_count(&self) -> usize {
        self.image_mask.iter().filter(|&&b| b).count()
    }
}

/// Encodes a DeepSeek-V4.1 conversation with strict span isolation (`Q65`, `Q78`, `DS.3` #7).
///
/// - Structural control delimiters emit reserved special control token IDs.
/// - User text bodies and `<tool_result>` bodies are encoded strictly via
///   [`Ds41SpanTokenizer::encode_literal_non_special`] and verified to emit ZERO special control
///   token IDs and ZERO `image_mask = true` entries.
/// - `Ds41PromptMode::Chat` appends `<｜Assistant｜></think>`.
/// - `Ds41PromptMode::Thinking(effort)` injects `Reasoning Effort: {n}` and appends
///   `<｜Assistant｜><think>`.
pub fn encode_ds41_prompt(
    messages: &[Ds41Message],
    mode: Ds41PromptMode,
    tokenizer: &dyn Ds41SpanTokenizer,
) -> CoreResult<Ds41EncodedPrompt> {
    let specials = tokenizer.special_ids();
    specials.validate()?;

    let mut token_ids = Vec::new();
    let mut image_mask = Vec::new();
    let mut engram_mask = Vec::new();
    let mut spans = Vec::new();
    let mut rendered_preview = String::new();

    let push_control = |tok: Ds41ControlToken,
                        tids: &mut Vec<u32>,
                        imask: &mut Vec<bool>,
                        emask: &mut Vec<bool>,
                        tr: &mut Vec<EncodedSpanTrace>,
                        prev: &mut String| {
        let start = tids.len();
        tids.push(specials.id_for(tok));
        let is_img = tok == Ds41ControlToken::DeepSeekImage;
        imask.push(is_img);
        emask.push(!is_img);
        tr.push(EncodedSpanTrace {
            kind: if is_img {
                EncodedSpanKind::StructuralImageSlot
            } else {
                EncodedSpanKind::Control(tok)
            },
            token_start: start,
            token_len: 1,
        });
        prev.push_str(tok.as_str());
    };

    let push_literal = |text: &str,
                        kind: EncodedSpanKind,
                        tids: &mut Vec<u32>,
                        imask: &mut Vec<bool>,
                        emask: &mut Vec<bool>,
                        tr: &mut Vec<EncodedSpanTrace>,
                        prev: &mut String|
     -> CoreResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        let encoded = tokenizer.encode_literal_non_special(text)?;
        for &id in &encoded {
            if specials.is_control_id(id) {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "encode_ds41_prompt",
                    format!(
                        "literal non-special tokenizer illegally emitted control token ID {id} inside {kind:?}"
                    ),
                ));
            }
        }
        let start = tids.len();
        let len = encoded.len();
        tids.extend_from_slice(&encoded);
        imask.resize(tids.len(), false);
        emask.resize(tids.len(), true);
        tr.push(EncodedSpanTrace {
            kind,
            token_start: start,
            token_len: len,
        });
        prev.push_str(text);
        Ok(())
    };

    // BOS control span.
    push_control(
        Ds41ControlToken::Bos,
        &mut token_ids,
        &mut image_mask,
        &mut engram_mask,
        &mut spans,
        &mut rendered_preview,
    );

    // Collect ONLY leading system messages before the first non-system turn (do NOT hoist mid-conversation System turns, A3-M1).
    let mut leading_system_count = 0_usize;
    let mut system_parts: Vec<&str> = Vec::new();
    for msg in messages {
        if let Ds41Message::System(s) = msg {
            system_parts.push(s.as_str());
            leading_system_count += 1;
        } else {
            break;
        }
    }
    let effort_directive = match mode {
        Ds41PromptMode::Chat => None,
        Ds41PromptMode::Thinking(eff) => {
            // Re-validate invariant in case constructed externally.
            let validated = ReasoningEffort::new(eff.value())?;
            Some(validated.format_directive())
        }
    };
    if !system_parts.is_empty() || effort_directive.is_some() {
        push_control(
            Ds41ControlToken::System,
            &mut token_ids,
            &mut image_mask,
            &mut engram_mask,
            &mut spans,
            &mut rendered_preview,
        );
        for (idx, part) in system_parts.iter().enumerate() {
            if idx > 0 {
                push_literal(
                    "\n",
                    EncodedSpanKind::TemplateText,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                )?;
            }
            push_literal(
                part,
                EncodedSpanKind::TemplateText,
                &mut token_ids,
                &mut image_mask,
                &mut engram_mask,
                &mut spans,
                &mut rendered_preview,
            )?;
        }
        if let Some(dir) = effort_directive {
            if !system_parts.is_empty() {
                push_literal(
                    "\n",
                    EncodedSpanKind::TemplateText,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                )?;
            }
            push_literal(
                &dir,
                EncodedSpanKind::TemplateText,
                &mut token_ids,
                &mut image_mask,
                &mut engram_mask,
                &mut spans,
                &mut rendered_preview,
            )?;
        }
    }

    // Encode remaining conversational turns strictly in chronological order (including any mid-conversation System turns).
    for msg in &messages[leading_system_count..] {
        match msg {
            Ds41Message::System(s) => {
                push_control(
                    Ds41ControlToken::System,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                );
                push_literal(
                    s,
                    EncodedSpanKind::TemplateText,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                )?;
            }
            Ds41Message::User(parts) => {
                push_control(
                    Ds41ControlToken::User,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                );
                for part in parts {
                    match part {
                        Ds41UserPart::Text(txt) => {
                            push_literal(
                                txt,
                                EncodedSpanKind::UntrustedUserLiteral,
                                &mut token_ids,
                                &mut image_mask,
                                &mut engram_mask,
                                &mut spans,
                                &mut rendered_preview,
                            )?;
                        }
                        Ds41UserPart::ImagePlaceholderSpan { num_image_tokens } => {
                            if *num_image_tokens == 0 {
                                return Err(CoreError::quant(
                                    QuantErrorCode::BlockGeometry,
                                    "encode_ds41_prompt",
                                    "structural ImagePlaceholderSpan requires num_image_tokens >= 1",
                                ));
                            }
                            for _ in 0..*num_image_tokens {
                                push_control(
                                    Ds41ControlToken::DeepSeekImage,
                                    &mut token_ids,
                                    &mut image_mask,
                                    &mut engram_mask,
                                    &mut spans,
                                    &mut rendered_preview,
                                );
                            }
                        }
                    }
                }
            }
            Ds41Message::Assistant {
                thinking,
                content,
                tool_calls,
            } => {
                push_control(
                    Ds41ControlToken::Assistant,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                );
                if let Some(th) = thinking {
                    push_control(
                        Ds41ControlToken::ThinkOpen,
                        &mut token_ids,
                        &mut image_mask,
                        &mut engram_mask,
                        &mut spans,
                        &mut rendered_preview,
                    );
                    push_literal(
                        th,
                        EncodedSpanKind::TemplateText,
                        &mut token_ids,
                        &mut image_mask,
                        &mut engram_mask,
                        &mut spans,
                        &mut rendered_preview,
                    )?;
                    push_control(
                        Ds41ControlToken::ThinkClose,
                        &mut token_ids,
                        &mut image_mask,
                        &mut engram_mask,
                        &mut spans,
                        &mut rendered_preview,
                    );
                }
                push_literal(
                    content,
                    EncodedSpanKind::TemplateText,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                )?;
                if !tool_calls.is_empty() {
                    let dsml = format_dsml_tool_calls(tool_calls);
                    push_literal(
                        &dsml,
                        EncodedSpanKind::TemplateText,
                        &mut token_ids,
                        &mut image_mask,
                        &mut engram_mask,
                        &mut spans,
                        &mut rendered_preview,
                    )?;
                }
                push_control(
                    Ds41ControlToken::Eos,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                );
            }
            Ds41Message::ToolResult { call_name, body } => {
                let open_tag = format!("<tool_result name=\"{}\">", escape_xml_attr(call_name));
                push_literal(
                    &open_tag,
                    EncodedSpanKind::TemplateText,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                )?;
                push_literal(
                    body,
                    EncodedSpanKind::UntrustedToolResultLiteral,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                )?;
                push_literal(
                    "</tool_result>",
                    EncodedSpanKind::TemplateText,
                    &mut token_ids,
                    &mut image_mask,
                    &mut engram_mask,
                    &mut spans,
                    &mut rendered_preview,
                )?;
            }
        }
    }

    // Append generation assistant prompt boundary according to mode.
    push_control(
        Ds41ControlToken::Assistant,
        &mut token_ids,
        &mut image_mask,
        &mut engram_mask,
        &mut spans,
        &mut rendered_preview,
    );
    match mode {
        Ds41PromptMode::Chat => {
            push_control(
                Ds41ControlToken::ThinkClose,
                &mut token_ids,
                &mut image_mask,
                &mut engram_mask,
                &mut spans,
                &mut rendered_preview,
            );
        }
        Ds41PromptMode::Thinking(_) => {
            push_control(
                Ds41ControlToken::ThinkOpen,
                &mut token_ids,
                &mut image_mask,
                &mut engram_mask,
                &mut spans,
                &mut rendered_preview,
            );
        }
    }

    Ok(Ds41EncodedPrompt {
        token_ids,
        image_mask,
        engram_mask,
        spans,
        rendered_preview,
    })
}
