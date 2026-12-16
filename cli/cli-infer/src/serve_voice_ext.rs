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
use tensvode_engine_sdk::Qwen4GenerateOptions;

use super::{
    ChatMessage, JsonValue, ParsedAssistantOutput, ServeBackend, ext, openai_serve_json,
    render_qwen4_chat_prompt,
};

pub(super) const GEMMA4_TURN_STOP: &str = "<turn|>";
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
///
/// Coordinator hook: add `ServeBackend::Gemma4(_) => true,` in this match when
/// `ServeBackend::Gemma4` is wired into `openai_serve.rs`.
#[must_use]
pub(super) fn should_use_gemma4_template(
    backend: &ServeBackend,
    state_model_id: &str,
    request_model: Option<&str>,
) -> bool {
    match backend {
        ServeBackend::Gemma4(_) => true,
        ServeBackend::Inkling2(_) | ServeBackend::Qwen4(_) => false,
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
        .take_while(|m| m.role == "system")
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
    if matches!(backend, ServeBackend::Inkling2(_)) {
        return extract_inkling2_shared_prefix(messages, tools);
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

    let builtin_pos = ["<|im_end|>", "<|endoftext|>", GEMMA4_TURN_STOP]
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
