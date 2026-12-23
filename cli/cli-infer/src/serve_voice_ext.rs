//! Voice & Gemma 4 serving extensions for `tv serve`:
//! - Official Google Gemma 4 canonical chat template (`<|turn>system\n...<turn|>\n`)
//!   with `enable_thinking` defaulting to `false` (`<|think|>\n` only when `Some(true)`).
//! - Gemma 4 `<|channel>thought\n...<channel|>` + `<turn|>` assistant output parsing.
//! - Exact rendered system-prompt prefix extraction (`shared_prefix_hint`) for dual-prefix
//!   L1 cache pinning (e.g. concurrent Outgoing `zh->en` and Incoming `en->zh` prompts).
//! - Lightweight ~10ms TCP `peek` SSE client-disconnect watcher (`SseDisconnectWatcher`)
//!   and `CancellableSseWriter` flipping both `Arc<AtomicBool>` and `CancellationToken`
//!   for immediate (<50ms) barge-in cancellation and scheduler slot release.

use std::io::{self, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tensvode_engine_core::CancellationToken;
use tensvode_engine_sdk::{DenseGgufArch, Qwen4GenerateOptions};

use super::{
    ChatMessage, JsonValue, ParsedAssistantOutput, ServeBackend, ext, openai_serve_json,
    render_qwen4_chat_prompt,
};

pub(super) const GEMMA4_TURN_STOP: &str = "<turn|>";
pub(super) const GEMMA3_TURN_STOP: &str = "<end_of_turn>";
pub(super) const HUNYUAN_BOS: &str = "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>";
pub(super) const HUNYUAN_SYS_END: &str =
    "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}>";
pub(super) const HUNYUAN_USER: &str = "<\u{FF5C}hy_User\u{FF5C}>";
pub(super) const HUNYUAN_ASST: &str = "<\u{FF5C}hy_Assistant\u{FF5C}>";
pub(super) const HUNYUAN_EOS: &str = "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>";
pub(super) const HUNYUAN_EOS_ALT: &str = "<\u{FF5C}hy_end\u{2581}of\u{2581}sentence\u{FF5C}>";
pub(super) const HUNYUAN_EOT: &str = "<\u{FF5C}hy_EOT\u{FF5C}>";
pub(super) const HUNYUAN_EXTRA_BOS: &str = "<|startoftext|>";
pub(super) const HUNYUAN_EXTRA_SYS_END: &str = "<|extra_4|>";
pub(super) const HUNYUAN_EXTRA_USR_END: &str = "<|extra_0|>";
pub(super) const HUNYUAN_EXTRA_EOS: &str = "<|eos|>";
pub(super) const QWEN3_EMPTY_THINK_PREFIX: &str = "<think>\n\n</think>\n\n";
pub(super) const GEMMA4_THOUGHT_OPEN_NL: &str = "<|channel>thought\n";
pub(super) const GEMMA4_THOUGHT_OPEN: &str = "<|channel>thought";
pub(super) const GEMMA4_THOUGHT_CLOSE: &str = "<channel|>";

const SSE_WATCHER_POLL: Duration = Duration::from_millis(10);

/// Per-request execution hints plumbed from HTTP handlers into `ServeBackend`.
#[derive(Clone, Debug, Default)]
pub(super) struct ServeExecutionHints {
    /// Exact rendered system-prompt prefix (`<|turn>system\n...<turn|>\n` or
    /// `<|im_start|>system\n...<|im_end|>\n`) pinned in the L1 prefix cache.
    pub(super) shared_prefix_hint: Option<String>,
    /// Shared cooperative cancellation flag flipped immediately on SSE disconnect.
    pub(super) cancel: Option<Arc<AtomicBool>>,
    /// Matching `CancellationToken` for `TensvodeEngine` (`Tier0`) prefill/decode abort.
    pub(super) cancel_token: Option<CancellationToken>,
}

impl ServeExecutionHints {
    #[must_use]
    pub(super) fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
            || self
                .cancel_token
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
    }
}

/// Applies `ServeExecutionHints` (`shared_prefix_hint` and `cancel`) onto `Qwen4GenerateOptions`.
pub(super) fn apply_execution_hints_to_qwen4_opts(
    opts: &mut Qwen4GenerateOptions,
    hints: &ServeExecutionHints,
) {
    if let Some(ref prefix) = hints.shared_prefix_hint {
        if !prefix.is_empty() {
            opts.shared_prefix_hint = Some(prefix.clone());
        }
    }
    if let Some(ref cancel) = hints.cancel {
        opts.cancel = Some(Arc::clone(cancel));
    }
}

/// Returns `true` if `model_id` identifies or aliases a Google Gemma 4 model.
#[must_use]
pub fn is_gemma4_model_id_or_hint(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.contains("gemma-4")
        || lower.contains("gemma4")
        || lower.contains("gemma_4")
        || lower.contains("gemma 4")
}

/// Selects whether a request should use the Gemma 4 canonical chat template.
#[must_use]
pub(super) fn should_use_gemma4_template(
    backend: &ServeBackend,
    state_model_id: &str,
    request_model: Option<&str>,
) -> bool {
    match backend {
        ServeBackend::Gemma4(engine) => engine.arch() == DenseGgufArch::Gemma4,
        ServeBackend::Inkling2(_)
        | ServeBackend::Qwen4(_)
        | ServeBackend::Ds41(_)
        | ServeBackend::TvqPack(_) => false,
        _ => {
            is_gemma4_model_id_or_hint(state_model_id)
                || request_model.is_some_and(is_gemma4_model_id_or_hint)
        }
    }
}

/// Ensures Gemma 4's `<turn|>` end-of-turn delimiter is present in `stop_sequences`.
pub(super) fn ensure_gemma4_stop_sequences(stops: &mut Vec<String>) {
    if !stops.iter().any(|s| s == GEMMA4_TURN_STOP) {
        stops.push(GEMMA4_TURN_STOP.to_string());
    }
}

/// Ensures architecture-specific turn-end stop markers are present in `stop_sequences`.
pub(super) fn ensure_backend_stop_sequences(
    backend: &ServeBackend,
    state_model_id: &str,
    request_model: Option<&str>,
    stops: &mut Vec<String>,
) {
    match backend {
        ServeBackend::Gemma4(engine) => match engine.arch() {
            DenseGgufArch::Gemma4 => ensure_gemma4_stop_sequences(stops),
            DenseGgufArch::Gemma3 => {
                if !stops.iter().any(|s| s == GEMMA3_TURN_STOP) {
                    stops.push(GEMMA3_TURN_STOP.to_string());
                }
            }
            DenseGgufArch::HunyuanDense => {
                let markers: &[&str] = if engine.uses_hunyuan_extra_template() {
                    &[HUNYUAN_EXTRA_EOS, HUNYUAN_EXTRA_USR_END]
                } else {
                    &[HUNYUAN_EOS, HUNYUAN_EOS_ALT, HUNYUAN_EOT]
                };
                for marker in markers {
                    if !stops.iter().any(|s| s == marker) {
                        stops.push((*marker).to_string());
                    }
                }
            }
            DenseGgufArch::Qwen3 => {
                for marker in ["<|im_end|>", "<|endoftext|>"] {
                    if !stops.iter().any(|s| s == marker) {
                        stops.push(marker.to_string());
                    }
                }
            }
        },
        _ if should_use_gemma4_template(backend, state_model_id, request_model) => {
            ensure_gemma4_stop_sequences(stops);
        }
        _ => {}
    }
}

/// Extracts the exact rendered Gemma 3 / TranslateGemma shared system prefix
/// (`<start_of_turn>user\n{system}\n\n`) for dual-direction L1 prefix cache pinning.
#[must_use]
pub fn extract_gemma3_shared_prefix(messages: &[ChatMessage]) -> String {
    let Some(sys) = messages
        .first()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(|m| m.content.trim())
        .filter(|s| !s.is_empty())
    else {
        return String::new();
    };
    let mut prefix = String::with_capacity(sys.len() + 32);
    prefix.push_str("<start_of_turn>user\n");
    prefix.push_str(sys);
    prefix.push_str("\n\n");
    prefix
}

/// Renders an OpenAI chat conversation into the canonical Google Gemma 3 / TranslateGemma
/// chat template (`<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`).
///
/// Any leading `system`/`developer` message is folded into the first `user` turn separated
/// by `\n\n` (matching Gemma 3's two-role `user`/`model` turn grammar).
#[must_use]
pub fn render_gemma3_chat_prompt(messages: &[ChatMessage]) -> String {
    let first_is_system = messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer");
    let sys_text = if first_is_system {
        messages
            .first()
            .map(|m| m.content.trim())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let rest = if first_is_system {
        &messages[1..]
    } else {
        messages
    };
    let mut prompt = String::with_capacity(256);
    if rest.is_empty() {
        if let Some(sys) = sys_text {
            prompt.push_str("<start_of_turn>user\n");
            prompt.push_str(sys);
            prompt.push_str("<end_of_turn>\n");
        }
    } else {
        let mut pending_sys = sys_text;
        for msg in rest {
            let role = match msg.role.as_str() {
                "assistant" => "model",
                other => other,
            };
            prompt.push_str("<start_of_turn>");
            prompt.push_str(role);
            prompt.push('\n');
            if role == "user" {
                if let Some(sys) = pending_sys.take() {
                    prompt.push_str(sys);
                    prompt.push_str("\n\n");
                }
            }
            prompt.push_str(msg.content.trim());
            prompt.push_str("<end_of_turn>\n");
        }
    }
    prompt.push_str("<start_of_turn>model\n");
    prompt
}

/// Extracts the exact rendered HunYuanDenseV1 / HY-MT1.5 system prefix
/// (`<|hy_begin_of_sentence|>{system}<|hy_place_holder_no_3|>`) for L1 prefix cache pinning.
#[must_use]
pub fn extract_hunyuan_shared_prefix(messages: &[ChatMessage]) -> String {
    let Some(sys) = messages
        .first()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(|m| m.content.as_str())
    else {
        return String::new();
    };
    let mut prefix = String::with_capacity(sys.len() + 64);
    prefix.push_str(HUNYUAN_BOS);
    prefix.push_str(sys);
    prefix.push_str(HUNYUAN_SYS_END);
    prefix
}

/// Renders an OpenAI chat conversation into the official Tencent HY-MT1.5 / HunYuanDenseV1
/// chat template (`tokenizer.chat_template` in `HY-MT1.5-1.8B.Q4_K_M.gguf`).
#[must_use]
pub fn render_hunyuan_chat_prompt(messages: &[ChatMessage]) -> String {
    let first_is_system = messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer");
    let mut prompt = String::with_capacity(256);
    let rest = if first_is_system {
        prompt.push_str(&extract_hunyuan_shared_prefix(messages));
        &messages[1..]
    } else {
        prompt.push_str(HUNYUAN_BOS);
        messages
    };
    for msg in rest {
        if msg.role == "assistant" {
            prompt.push_str(HUNYUAN_ASST);
            prompt.push_str(&msg.content);
            prompt.push_str(HUNYUAN_EOS);
        } else {
            prompt.push_str(HUNYUAN_USER);
            prompt.push_str(&msg.content);
        }
    }
    prompt.push_str(HUNYUAN_ASST);
    prompt
}

/// Extracts the exact rendered HY-MT1.5-7B system prefix
/// (`<|startoftext|>{system}<|extra_4|>`) for L1 prefix cache pinning.
#[must_use]
pub fn extract_hunyuan_extra_shared_prefix(messages: &[ChatMessage]) -> String {
    let Some(sys) = messages
        .first()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(|m| m.content.as_str())
        .filter(|s| !s.is_empty())
    else {
        return String::new();
    };
    let mut prefix = String::with_capacity(sys.len() + 32);
    prefix.push_str(HUNYUAN_EXTRA_BOS);
    prefix.push_str(sys);
    prefix.push_str(HUNYUAN_EXTRA_SYS_END);
    prefix
}

/// Renders an OpenAI chat conversation into the official Tencent HY-MT1.5-7B chat template
/// (`<|startoftext|>{sys}<|extra_4|>{user}<|extra_0|>` / `<|startoftext|>{user}<|extra_0|>`).
#[must_use]
pub fn render_hunyuan_extra_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::with_capacity(256);
    let mut has_head = true;
    for (idx, msg) in messages.iter().enumerate() {
        let mut content = msg.content.clone();
        if idx == 0 {
            if content.is_empty() {
                has_head = false;
            } else if msg.role == "system" || msg.role == "developer" {
                content = format!("{HUNYUAN_EXTRA_BOS}{content}{HUNYUAN_EXTRA_SYS_END}");
            }
        }
        if msg.role == "user" {
            if idx == 1 && has_head {
                content.push_str(HUNYUAN_EXTRA_USR_END);
            } else {
                content = format!("{HUNYUAN_EXTRA_BOS}{content}{HUNYUAN_EXTRA_USR_END}");
            }
        } else if msg.role == "assistant" {
            content.push_str(HUNYUAN_EXTRA_EOS);
        }
        prompt.push_str(&content);
    }
    prompt
}

/// Extracts the exact rendered Qwen 3 `<|im_start|>system\n...<|im_end|>\n` prefix for L1
/// prefix cache pinning.
#[must_use]
pub fn extract_qwen3_shared_prefix(messages: &[ChatMessage], tools: &[JsonValue]) -> String {
    let normalized: Vec<ChatMessage> = messages
        .iter()
        .map(|m| {
            if m.role == "developer" {
                let mut cloned = m.clone();
                cloned.role = "system".to_string();
                cloned
            } else {
                m.clone()
            }
        })
        .collect();
    extract_qwen4_shared_prefix(&normalized, tools)
}

/// Renders an OpenAI chat conversation into the official Alibaba Qwen 3 chat template,
/// prefilling `<think>\n\n</think>\n\n` when `enable_thinking == Some(false)` for zero
/// thinking-token leakage and minimal TTFT.
#[must_use]
pub fn render_qwen3_chat_prompt(
    messages: &[ChatMessage],
    tools: &[JsonValue],
    enable_thinking: Option<bool>,
) -> String {
    let normalized: Vec<ChatMessage> = messages
        .iter()
        .map(|m| {
            if m.role == "developer" {
                let mut cloned = m.clone();
                cloned.role = "system".to_string();
                cloned
            } else {
                m.clone()
            }
        })
        .collect();
    let mut prompt = render_qwen4_chat_prompt(&normalized, tools);
    if enable_thinking == Some(false) {
        prompt.push_str(QWEN3_EMPTY_THINK_PREFIX);
    }
    prompt
}

/// Renders an OpenAI chat conversation into the official Qwen 3.5 dense chat template,
/// appending `<think>\n` when `enable_thinking == Some(true)` and `<think>\n\n</think>\n\n`
/// otherwise (matching `Qwen3.5-4B-Q4_K_M.gguf` `tokenizer.chat_template` byte-for-byte).
#[must_use]
pub fn render_qwen35_chat_prompt(
    messages: &[ChatMessage],
    tools: &[JsonValue],
    enable_thinking: Option<bool>,
) -> String {
    let normalized: Vec<ChatMessage> = messages
        .iter()
        .map(|m| {
            if m.role == "developer" {
                let mut cloned = m.clone();
                cloned.role = "system".to_string();
                cloned
            } else {
                m.clone()
            }
        })
        .collect();
    let mut prompt = render_qwen4_chat_prompt(&normalized, tools);
    if enable_thinking == Some(true) {
        prompt.push_str("<think>\n");
    } else {
        prompt.push_str(QWEN3_EMPTY_THINK_PREFIX);
    }
    prompt
}

/// Renders a chat prompt using the exact canonical template for `backend`.
#[must_use]
pub(super) fn render_chat_prompt_for_backend(
    backend: &ServeBackend,
    state_model_id: &str,
    request_model: Option<&str>,
    messages: &[ChatMessage],
    tools: &[JsonValue],
    enable_thinking: Option<bool>,
) -> String {
    match backend {
        ServeBackend::Inkling2(_) => ext::render_inkling2_chat_prompt_with_tools(messages, tools),
        ServeBackend::TvqPack(engine) if engine.real_inkling2_engine().is_some() => {
            ext::render_inkling2_chat_prompt_with_tools(messages, tools)
        }
        ServeBackend::Gemma4(engine) => match engine.arch() {
            DenseGgufArch::Gemma4 => render_gemma4_chat_prompt(messages, tools, enable_thinking),
            DenseGgufArch::Gemma3 => render_gemma3_chat_prompt(messages),
            DenseGgufArch::HunyuanDense if engine.uses_hunyuan_extra_template() => {
                render_hunyuan_extra_chat_prompt(messages)
            }
            DenseGgufArch::HunyuanDense => render_hunyuan_chat_prompt(messages),
            DenseGgufArch::Qwen3 => render_qwen3_chat_prompt(messages, tools, enable_thinking),
        },
        ServeBackend::Ds41(_) | ServeBackend::TvqPack(_)
            if matches!(backend, ServeBackend::Ds41(_))
                || matches!(backend, ServeBackend::TvqPack(e) if e.is_ds41()) =>
        {
            use tensvode_engine_sdk::quant_sdk::ds41_prompt::{
                Ds41ByteFallbackTokenizer, Ds41Message, Ds41PromptMode, Ds41UserPart,
                ReasoningEffort, encode_ds41_prompt,
            };
            let ds_msgs: Vec<Ds41Message> = messages
                .iter()
                .map(|m| match m.role.as_str() {
                    "system" => Ds41Message::System(m.content.clone()),
                    "assistant" => Ds41Message::Assistant {
                        thinking: None,
                        content: m.content.clone(),
                        tool_calls: Vec::new(),
                    },
                    "tool" => Ds41Message::ToolResult {
                        call_name: m.name.clone().unwrap_or_else(|| "tool".to_string()),
                        body: m.content.clone(),
                    },
                    _ => Ds41Message::User(vec![Ds41UserPart::Text(m.content.clone())]),
                })
                .collect();
            let mode = if enable_thinking == Some(true) {
                Ds41PromptMode::Thinking(ReasoningEffort::default())
            } else {
                Ds41PromptMode::Chat
            };
            let tok = Ds41ByteFallbackTokenizer::default();
            encode_ds41_prompt(&ds_msgs, mode, &tok)
                .map(|enc| enc.rendered_preview)
                .unwrap_or_else(|_| render_qwen4_chat_prompt(messages, tools))
        }
        ServeBackend::Qwen4(engine) if engine.is_qwen35_dense() => {
            render_qwen35_chat_prompt(messages, tools, enable_thinking)
        }
        _ if should_use_gemma4_template(backend, state_model_id, request_model) => {
            render_gemma4_chat_prompt(messages, tools, enable_thinking)
        }
        _ => ext::apply_enable_thinking(render_qwen4_chat_prompt(messages, tools), enable_thinking),
    }
}

fn render_gemma4_tool_declaration(out: &mut String, tool: &JsonValue) {
    let func = tool.get("function").unwrap_or(tool);
    if let Some(name) = func.get("name").and_then(JsonValue::as_str) {
        out.push_str("<|tool>declaration:");
        out.push_str(name);
        out.push('{');
        let mut first = true;
        if let Some(desc) = func.get("description").and_then(JsonValue::as_str) {
            out.push_str("description:<|\"|>");
            out.push_str(desc);
            out.push_str("<|\"|>");
            first = false;
        }
        if let Some(params) = func.get("parameters") {
            if !first {
                out.push(',');
            }
            out.push_str("parameters:");
            out.push_str(&params.to_json_string());
        }
        out.push_str("}<tool|>");
    } else {
        out.push_str("<|tool>");
        out.push_str(&tool.to_json_string());
        out.push_str("<tool|>");
    }
}

/// Extracts the exact rendered Gemma 4 `<|turn>system\n...<turn|>\n` prefix (up to and
/// including `<turn|>\n`) for L1 prefix cache pinning.
///
/// Matches `render_gemma4_chat_prompt` byte-for-byte on the system turn.
#[must_use]
pub fn extract_gemma4_shared_prefix(
    messages: &[ChatMessage],
    tools: &[JsonValue],
    enable_thinking: Option<bool>,
) -> String {
    let think_on = enable_thinking == Some(true);
    let first_is_system = messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer");
    if !think_on && tools.is_empty() && !first_is_system {
        return String::new();
    }
    let mut prefix = String::with_capacity(256);
    prefix.push_str("<|turn>system\n");
    if think_on {
        prefix.push_str("<|think|>\n");
    }
    if first_is_system {
        if let Some(sys) = messages.first() {
            prefix.push_str(sys.content.trim());
        }
    }
    if !tools.is_empty() {
        if first_is_system
            && messages
                .first()
                .is_some_and(|sys| !sys.content.trim().is_empty())
        {
            prefix.push('\n');
        }
        for tool in tools {
            render_gemma4_tool_declaration(&mut prefix, tool);
        }
    }
    prefix.push_str("<turn|>\n");
    prefix
}

/// Renders an OpenAI chat conversation + optional tools into the official Google Gemma 4
/// canonical chat template (`tokenizer.chat_template` in `gemma-4-E4B_q4_0-it.gguf`).
///
/// `enable_thinking` defaults to `false` (matching `enable_thinking | default(false)`).
#[must_use]
pub fn render_gemma4_chat_prompt(
    messages: &[ChatMessage],
    tools: &[JsonValue],
    enable_thinking: Option<bool>,
) -> String {
    let first_is_system = messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer");
    let mut prompt = extract_gemma4_shared_prefix(messages, tools, enable_thinking);
    let start_idx = usize::from(first_is_system);
    for msg in &messages[start_idx..] {
        let role = match msg.role.as_str() {
            "assistant" => "model",
            other => other,
        };
        prompt.push_str("<|turn>");
        prompt.push_str(role);
        prompt.push('\n');
        let trimmed = msg.content.trim();
        prompt.push_str(trimmed);
        if msg.role == "assistant" && !msg.tool_calls.is_empty() {
            for (idx, tc) in msg.tool_calls.iter().enumerate() {
                if idx > 0 || !trimmed.is_empty() {
                    prompt.push('\n');
                }
                prompt.push_str("<|call>call:");
                prompt.push_str(&tc.name);
                prompt.push_str(&tc.arguments);
                prompt.push_str("<call|>");
            }
        }
        prompt.push_str("<turn|>\n");
    }
    prompt.push_str("<|turn>model\n");
    prompt
}

/// Extracts the exact rendered `<|im_start|>system\n...<|im_end|>\n` prefix produced by
/// `render_qwen4_chat_prompt` for L1 prefix cache pinning.
#[must_use]
pub(super) fn extract_qwen4_shared_prefix(messages: &[ChatMessage], tools: &[JsonValue]) -> String {
    let has_system = messages
        .iter()
        .any(|m| m.role == "system" && !m.content.is_empty());
    if !has_system && tools.is_empty() {
        return String::new();
    }
    let sys_only: Vec<ChatMessage> = messages
        .iter()
        .filter(|m| m.role == "system")
        .cloned()
        .collect();
    let rendered = render_qwen4_chat_prompt(&sys_only, tools);
    if let Some(end) = rendered.find("<|im_end|>\n") {
        rendered[..end + "<|im_end|>\n".len()].to_string()
    } else {
        String::new()
    }
}

/// Extracts the exact rendered leading system prefix produced by Inkling 2's prompt renderer.
#[must_use]
pub(super) fn extract_inkling2_shared_prefix(
    messages: &[ChatMessage],
    tools: &[JsonValue],
) -> String {
    let leading_sys: Vec<ChatMessage> = messages
        .iter()
        .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
        .cloned()
        .collect();
    if leading_sys.is_empty() && tools.is_empty() {
        return String::new();
    }
    let rendered = ext::render_inkling2_chat_prompt_with_tools(&leading_sys, tools);
    if let Some(pos) = rendered.rfind("<|end_message|>") {
        rendered[..pos + "<|end_message|>".len()].to_string()
    } else {
        String::new()
    }
}

/// Extracts the exact rendered system-prompt prefix matching the active chat template so
/// both `ContinuousBatchScheduler` and engine L1 prefix cache pin identical system turns
/// (e.g. concurrent Outgoing `zh->en` and Incoming `en->zh` translation prompts).
#[must_use]
pub(super) fn extract_rendered_shared_prefix(
    backend: &ServeBackend,
    state_model_id: &str,
    request_model: Option<&str>,
    messages: &[ChatMessage],
    tools: &[JsonValue],
    enable_thinking: Option<bool>,
) -> String {
    if matches!(backend, ServeBackend::Inkling2(_))
        || matches!(backend, ServeBackend::TvqPack(engine) if engine.real_inkling2_engine().is_some())
    {
        return extract_inkling2_shared_prefix(messages, tools);
    }
    if let ServeBackend::Gemma4(engine) = backend {
        return match engine.arch() {
            DenseGgufArch::Gemma4 => extract_gemma4_shared_prefix(messages, tools, enable_thinking),
            DenseGgufArch::Gemma3 => extract_gemma3_shared_prefix(messages),
            DenseGgufArch::HunyuanDense if engine.uses_hunyuan_extra_template() => {
                extract_hunyuan_extra_shared_prefix(messages)
            }
            DenseGgufArch::HunyuanDense => extract_hunyuan_shared_prefix(messages),
            DenseGgufArch::Qwen3 => extract_qwen3_shared_prefix(messages, tools),
        };
    }
    if should_use_gemma4_template(backend, state_model_id, request_model) {
        return extract_gemma4_shared_prefix(messages, tools, enable_thinking);
    }
    extract_qwen4_shared_prefix(messages, tools)
}

/// Extends `openai_serve_json::parse_assistant_output` with Gemma 4 `<turn|>` stop truncation
/// and `<|channel>thought\n...<channel|>` reasoning extraction alongside `<think>...</think>`.
#[must_use]
pub(super) fn parse_assistant_output_with_gemma4(
    raw_text: &str,
    stop_sequences: &[String],
    has_tools: bool,
    raw_finish_reason: &str,
) -> ParsedAssistantOutput {
    let mut text = raw_text.to_string();
    let mut stopped_by_seq = false;

    let builtin_pos = [
        "<|im_end|>",
        "<|endoftext|>",
        GEMMA4_TURN_STOP,
        GEMMA3_TURN_STOP,
        HUNYUAN_EOS,
        HUNYUAN_EOS_ALT,
        HUNYUAN_EOT,
        HUNYUAN_EXTRA_EOS,
        HUNYUAN_EXTRA_USR_END,
    ]
    .iter()
    .filter_map(|marker| text.find(marker))
    .min();
    let custom_pos = stop_sequences
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min();
    if let Some(pos) = [builtin_pos, custom_pos].into_iter().flatten().min() {
        text.truncate(pos);
        stopped_by_seq = true;
    }

    let mut channel_reasoning = Vec::new();
    let mut cleaned = String::with_capacity(text.len());
    let mut cursor = text.as_str();
    while let Some(start) = cursor.find(GEMMA4_THOUGHT_OPEN) {
        cleaned.push_str(&cursor[..start]);
        let mut after = &cursor[start + GEMMA4_THOUGHT_OPEN.len()..];
        if let Some(rest) = after.strip_prefix("\r\n") {
            after = rest;
        } else if let Some(rest) = after.strip_prefix('\n') {
            after = rest;
        }
        let (chunk, next) = match after.find(GEMMA4_THOUGHT_CLOSE) {
            Some(end) => (
                after[..end].trim(),
                &after[end + GEMMA4_THOUGHT_CLOSE.len()..],
            ),
            None => (after.trim(), ""),
        };
        if !chunk.is_empty() {
            channel_reasoning.push(chunk.to_string());
        }
        cursor = next;
    }
    cleaned.push_str(cursor);

    let effective_finish = if stopped_by_seq {
        "stop"
    } else {
        raw_finish_reason
    };
    let mut parsed = openai_serve_json::parse_assistant_output(
        &cleaned,
        stop_sequences,
        has_tools,
        effective_finish,
    );
    if !channel_reasoning.is_empty() {
        let mut merged = channel_reasoning;
        if let Some(existing) = parsed.reasoning_content.take() {
            if !existing.is_empty() {
                merged.push(existing);
            }
        }
        parsed.reasoning_content = Some(merged.join("\n"));
    }
    parsed
}

/// Returns a monotonic-like nanosecond timestamp for `CancellationToken::cancel`.
#[must_use]
pub(super) fn monotonic_cancel_ts_ns() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| {
        (d.as_nanos().min(u128::from(u64::MAX)) as u64).max(1)
    })
}

/// Lightweight background SSE disconnect watcher using `TcpStream::peek` with a 10ms
/// receive timeout so peer TCP FIN/RST flips `cancel` and `CancellationToken` within
/// ~1-15ms without mutating the shared socket's `O_NONBLOCK` write semantics.
pub(super) struct SseDisconnectWatcher {
    cancel: Arc<AtomicBool>,
    cancel_token: CancellationToken,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SseDisconnectWatcher {
    /// Spawns a watcher thread on a cloned `TcpStream` polling via `peek` every 10ms.
    #[must_use]
    pub(super) fn watch(stream: &TcpStream) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_token = CancellationToken::new();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = stream.try_clone().ok().map(|cloned| {
            // Use SO_RCVTIMEO=10ms instead of set_nonblocking(true) because O_NONBLOCK is
            // shared across dup()'d fds on Unix and could cause spurious WouldBlock on
            // concurrent SSE write_all() calls. SO_RCVTIMEO only bounds recv/peek and
            // wakes up immediately (<1ms) when the peer sends TCP FIN or RST.
            let _ = cloned.set_read_timeout(Some(SSE_WATCHER_POLL));
            let cancel_c = Arc::clone(&cancel);
            let tok_c = cancel_token.clone();
            let stop_c = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut byte = [0_u8; 1];
                while !stop_c.load(Ordering::Acquire) && !cancel_c.load(Ordering::Acquire) {
                    let t0 = Instant::now();
                    match cloned.peek(&mut byte) {
                        Ok(0) => {
                            cancel_c.store(true, Ordering::Release);
                            tok_c.cancel(monotonic_cancel_ts_ns());
                            return;
                        }
                        Ok(_) => {
                            std::thread::sleep(SSE_WATCHER_POLL);
                        }
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                            ) =>
                        {
                            if t0.elapsed() < Duration::from_millis(2) {
                                std::thread::sleep(SSE_WATCHER_POLL);
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                        Err(_) => {
                            cancel_c.store(true, Ordering::Release);
                            tok_c.cancel(monotonic_cancel_ts_ns());
                            return;
                        }
                    }
                }
            })
        });
        Self {
            cancel,
            cancel_token,
            stop,
            handle,
        }
    }

    #[must_use]
    pub(super) fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    #[must_use]
    pub(super) fn cancel_token(&self) -> CancellationToken {
        self.cancel_token.clone()
    }

    #[must_use]
    pub(super) fn is_disconnected(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    pub(super) fn mark_disconnected(&self) {
        self.cancel.store(true, Ordering::Release);
        self.cancel_token.cancel(monotonic_cancel_ts_ns());
    }
}

impl Drop for SseDisconnectWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// `Write` adapter wrapping `&mut TcpStream` for `LiveSseEmitter` that immediately aborts
/// writes when `cancel` is set and marks `cancel` + `CancellationToken` on any write error.
pub(super) struct CancellableSseWriter<'a> {
    stream: &'a mut TcpStream,
    cancel: Arc<AtomicBool>,
    cancel_token: CancellationToken,
}

impl<'a> CancellableSseWriter<'a> {
    #[must_use]
    pub(super) fn new(
        stream: &'a mut TcpStream,
        cancel: Arc<AtomicBool>,
        cancel_token: CancellationToken,
    ) -> Self {
        Self {
            stream,
            cancel,
            cancel_token,
        }
    }
}

impl Write for CancellableSseWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "SSE client disconnected",
            ));
        }
        match self.stream.write(buf) {
            Ok(n) => Ok(n),
            Err(err) => {
                self.cancel.store(true, Ordering::Release);
                self.cancel_token.cancel(monotonic_cancel_ts_ns());
                Err(err)
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "SSE client disconnected",
            ));
        }
        match self.stream.flush() {
            Ok(()) => Ok(()),
            Err(err) => {
                self.cancel.store(true, Ordering::Release);
                self.cancel_token.cancel(monotonic_cancel_ts_ns());
                Err(err)
            }
        }
    }
}
