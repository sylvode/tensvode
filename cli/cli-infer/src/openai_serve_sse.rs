#[derive(Clone, Copy, PartialEq, Eq)]
enum SseStreamMode {
    Start,
    Thinking,
    ThinkingChannel,
    Visible,
    BufferingTool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ToolStreamPhase {
    SeekingName,
    SeekingArgs,
    StreamingArgs {
        depth: usize,
        in_string: bool,
        escaped: bool,
    },
    Done,
}

fn find_json_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let (mut i, mut esc) = (start + 1, false);
    while i < bytes.len() {
        let b = bytes[i];
        if esc {
            esc = false;
        } else if b == b'\\' {
            esc = true;
        } else if b == b'"' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn skip_ascii_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    pos
}

fn expect_lits(s: &str, mut p: usize, lits: &[&str]) -> Result<Option<usize>, ()> {
    for &lit in lits {
        p = skip_ascii_ws(s.as_bytes(), p);
        if p >= s.len() {
            return Ok(None);
        }
        let r = &s[p..];
        if r.starts_with(lit) {
            p += lit.len();
        } else if lit.starts_with(r) {
            return Ok(None);
        } else {
            return Err(());
        }
    }
    Ok(Some(skip_ascii_ws(s.as_bytes(), p)))
}

fn partial_tag_suffix(s: &str, tags: &[&str]) -> usize {
    let mut keep = 0;
    for tag in tags {
        let max_n = s.len().min(tag.len().saturating_sub(1));
        for n in (keep + 1..=max_n).rev() {
            if s.is_char_boundary(s.len() - n)
                && tag.as_bytes().starts_with(&s.as_bytes()[s.len() - n..])
            {
                keep = n;
                break;
            }
        }
    }
    keep
}

struct LiveSseEmitter<'a, W: Write = TcpStream> {
    stream: &'a mut W,
    completion_id: &'a str,
    created: u64,
    model_id: &'a str,
    has_tools: bool,
    role_sent: bool,
    mode: SseStreamMode,
    tool_phase: ToolStreamPhase,
    streamed_tool_calls: usize,
    pending: String,
    hb_stop: Arc<AtomicBool>,
    hb_handle: Option<std::thread::JoinHandle<()>>,
    last_keepalive: Instant,
    request_arrival: Instant,
    first_content_ms: Option<f64>,
    write_failed: bool,
}

impl<W: Write> LiveSseEmitter<'_, W> {
    fn stop_heartbeat(&mut self) {
        self.hb_stop.store(true, Ordering::Release);
        if let Some(h) = self.hb_handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }

    fn write_chunk(
        &mut self,
        delta_json: &str,
        finish_reason: Option<&str>,
        metrics: Option<&BackendGenerateOutput>,
    ) -> CoreResult<()> {
        if self.write_failed {
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        self.stop_heartbeat();
        let mut buf = String::with_capacity(256);
        push_sse_chunk(
            &mut buf,
            self.completion_id,
            self.created,
            self.model_id,
            delta_json,
            finish_reason,
            metrics,
        );
        if self.stream.write_all(buf.as_bytes()).is_err() || self.stream.flush().is_err() {
            self.write_failed = true;
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        self.last_keepalive = Instant::now();
        Ok(())
    }

    fn mark_first_content(&mut self) {
        if self.first_content_ms.is_none() {
            self.first_content_ms = Some(self.request_arrival.elapsed().as_secs_f64() * 1000.0);
        }
    }

    fn emit_field(&mut self, field: &str, text: &str) -> CoreResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        if !self.role_sent {
            self.write_chunk("{\"role\":\"assistant\"}", None, None)?;
            self.role_sent = true;
        }
        let mut delta = format!("{{\"{field}\":");
        write_json_string(&mut delta, text);
        delta.push('}');
        self.write_chunk(&delta, None, None)?;
        self.mark_first_content();
        Ok(())
    }

    fn emit_tool_header(&mut self, index: usize, fn_name: &str) -> CoreResult<()> {
        if !self.role_sent {
            self.write_chunk("{\"role\":\"assistant\"}", None, None)?;
            self.role_sent = true;
        }
        let call_id = match self.completion_id.strip_prefix("chatcmpl-tv-") {
            Some(req_seq) => format!("call_tv_{}_{}_{index}", self.created, req_seq),
            None => format!("call_tv_{index}"),
        };
        let mut delta = format!(
            "{{\"tool_calls\":[{{\"index\":{index},\"id\":\"{call_id}\",\"type\":\"function\",\"function\":{{\"name\":"
        );
        write_json_string(&mut delta, fn_name);
        delta.push_str(",\"arguments\":\"\"}}]}");
        self.write_chunk(&delta, None, None)?;
        self.mark_first_content();
        Ok(())
    }

    fn emit_tool_args_delta(&mut self, index: usize, args_delta: &str) -> CoreResult<()> {
        if args_delta.is_empty() {
            return Ok(());
        }
        let mut delta =
            format!("{{\"tool_calls\":[{{\"index\":{index},\"function\":{{\"arguments\":");
        write_json_string(&mut delta, args_delta);
        delta.push_str("}}]}");
        self.write_chunk(&delta, None, None)?;
        self.mark_first_content();
        Ok(())
    }

    fn pump_tool_call(&mut self) -> CoreResult<()> {
        loop {
            match self.tool_phase {
                ToolStreamPhase::SeekingName => {
                    let mut p = skip_ascii_ws(self.pending.as_bytes(), 0);
                    if self.pending.as_bytes().get(p) == Some(&b'<') {
                        match expect_lits(&self.pending, p, &["<tool_call>"]) {
                            Ok(Some(n)) => p = n,
                            Ok(None) => break,
                            Err(()) => {
                                self.tool_phase = ToolStreamPhase::Done;
                                break;
                            }
                        }
                    }
                    if self.pending.as_bytes().get(p) == Some(&b'`') {
                        match expect_lits(&self.pending, p, &["```"]) {
                            Ok(Some(n)) => {
                                let Some(nl) = self.pending[n..].find('\n') else {
                                    break;
                                };
                                p = n + nl + 1;
                            }
                            Ok(None) => break,
                            Err(()) => {
                                self.tool_phase = ToolStreamPhase::Done;
                                break;
                            }
                        }
                    }
                    if self.pending.as_bytes().get(p) == Some(&b'{')
                        && self.pending[p..].starts_with("{{{")
                    {
                        p += 2;
                    }
                    let p = match expect_lits(&self.pending, p, &["{", "\"name\"", ":"]) {
                        Ok(Some(n)) => n,
                        Ok(None) => break,
                        Err(()) => {
                            self.tool_phase = ToolStreamPhase::Done;
                            break;
                        }
                    };
                    let Some(&c) = self.pending.as_bytes().get(p) else {
                        break;
                    };
                    if c != b'"' {
                        self.tool_phase = ToolStreamPhase::Done;
                        break;
                    }
                    let Some(end_q) = find_json_string_end(self.pending.as_bytes(), p) else {
                        break;
                    };
                    let Ok(JsonValue::String(fn_name)) = parse_json(&self.pending[p..=end_q])
                    else {
                        self.tool_phase = ToolStreamPhase::Done;
                        break;
                    };
                    self.pending.drain(..=end_q);
                    self.emit_tool_header(0, &fn_name)?;
                    self.streamed_tool_calls = 1;
                    self.tool_phase = ToolStreamPhase::SeekingArgs;
                }
                ToolStreamPhase::SeekingArgs => {
                    let p = skip_ascii_ws(self.pending.as_bytes(), 0);
                    if self.pending.as_bytes().get(p) == Some(&b'}') {
                        self.emit_tool_args_delta(0, "{}")?;
                        self.pending.clear();
                        self.tool_phase = ToolStreamPhase::Done;
                        break;
                    }
                    let p = match expect_lits(&self.pending, p, &[",", "\"arguments\"", ":"]) {
                        Ok(Some(n)) => n,
                        Ok(None) => break,
                        Err(()) => match expect_lits(&self.pending, p, &[",", "\"args\"", ":"]) {
                            Ok(Some(n)) => n,
                            Ok(None) => break,
                            Err(()) => {
                                self.tool_phase = ToolStreamPhase::Done;
                                break;
                            }
                        },
                    };
                    let Some(&c) = self.pending.as_bytes().get(p) else {
                        break;
                    };
                    if c != b'{' {
                        self.tool_phase = ToolStreamPhase::Done;
                        break;
                    }
                    self.pending.drain(..p);
                    self.tool_phase = ToolStreamPhase::StreamingArgs {
                        depth: 0,
                        in_string: false,
                        escaped: false,
                    };
                }
                ToolStreamPhase::StreamingArgs {
                    mut depth,
                    mut in_string,
                    mut escaped,
                } => {
                    if self.pending.is_empty() {
                        break;
                    }
                    let mut close_at = None;
                    for (i, &ch) in self.pending.as_bytes().iter().enumerate() {
                        if in_string {
                            if escaped {
                                escaped = false;
                            } else if ch == b'\\' {
                                escaped = true;
                            } else if ch == b'"' {
                                in_string = false;
                            }
                        } else if ch == b'"' {
                            in_string = true;
                        } else if ch == b'{' {
                            depth += 1;
                        } else if ch == b'}' {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                close_at = Some(i);
                                break;
                            }
                        }
                    }
                    if let Some(end) = close_at {
                        let chunk: String = self.pending.drain(..=end).collect();
                        self.emit_tool_args_delta(0, &chunk)?;
                        self.pending.clear();
                        self.tool_phase = ToolStreamPhase::Done;
                    } else {
                        let chunk = std::mem::take(&mut self.pending);
                        self.emit_tool_args_delta(0, &chunk)?;
                        self.tool_phase = ToolStreamPhase::StreamingArgs {
                            depth,
                            in_string,
                            escaped,
                        };
                    }
                    break;
                }
                ToolStreamPhase::Done => {
                    self.pending.clear();
                    break;
                }
            }
        }
        Ok(())
    }

    fn push_delta_cancellable(&mut self, delta: &str, cancel: &AtomicBool) -> CoreResult<()> {
        if cancel.load(Ordering::Acquire) {
            self.write_failed = true;
            self.stop_heartbeat();
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        self.push_delta(delta)?;
        if cancel.load(Ordering::Acquire) {
            self.write_failed = true;
            self.stop_heartbeat();
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        Ok(())
    }

    fn push_delta(&mut self, delta: &str) -> CoreResult<()> {
        if self.write_failed {
            return Err(CoreError::Cancelled("SSE client disconnected"));
        }
        if delta.is_empty() {
            return Ok(());
        }
        static DELTA_LOG_PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        if let Some(path) = DELTA_LOG_PATH
            .get_or_init(|| {
                std::env::var("TV_SERVE_DELTA_LOG")
                    .ok()
                    .filter(|v| !v.is_empty())
            })
            .as_deref()
        {
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut f| f.write_all(delta.as_bytes()));
        }
        self.stop_heartbeat();
        self.pending.push_str(delta);
        loop {
            match self.mode {
                SseStreamMode::BufferingTool => {
                    self.pump_tool_call()?;
                    if self.last_keepalive.elapsed() >= Duration::from_secs(4) {
                        if self.stream.write_all(b": keep-alive\n\n").is_err()
                            || self.stream.flush().is_err()
                        {
                            self.write_failed = true;
                            return Err(CoreError::Cancelled("SSE client disconnected"));
                        }
                        self.last_keepalive = Instant::now();
                    }
                    break;
                }
                SseStreamMode::Start => {
                    let ws = self.pending.len() - self.pending.trim_start().len();
                    let rest = &self.pending[ws..];
                    if rest.is_empty() {
                        break;
                    }
                    if rest.starts_with("<think>") {
                        self.pending.drain(..ws + 7);
                        self.mode = SseStreamMode::Thinking;
                    } else if rest.starts_with(serve_voice_ext::GEMMA4_THOUGHT_OPEN_NL) {
                        self.pending
                            .drain(..ws + serve_voice_ext::GEMMA4_THOUGHT_OPEN_NL.len());
                        self.mode = SseStreamMode::ThinkingChannel;
                    } else if rest.starts_with(serve_voice_ext::GEMMA4_THOUGHT_OPEN) {
                        if rest.len() == serve_voice_ext::GEMMA4_THOUGHT_OPEN.len() {
                            break;
                        }
                        self.pending
                            .drain(..ws + serve_voice_ext::GEMMA4_THOUGHT_OPEN.len());
                        self.mode = SseStreamMode::ThinkingChannel;
                    } else if "<think>".starts_with(rest)
                        || serve_voice_ext::GEMMA4_THOUGHT_OPEN_NL.starts_with(rest)
                    {
                        break;
                    } else if rest.starts_with(serve_voice_ext::GEMMA4_TURN_STOP) {
                        self.pending
                            .drain(..ws + serve_voice_ext::GEMMA4_TURN_STOP.len());
                    } else if serve_voice_ext::GEMMA4_TURN_STOP.starts_with(rest) {
                        break;
                    } else if self.has_tools && (rest.starts_with('{') || rest.starts_with("```")) {
                        self.mode = SseStreamMode::BufferingTool;
                    } else if self.has_tools && "```".starts_with(rest) {
                        break;
                    } else {
                        self.mode = SseStreamMode::Visible;
                    }
                }
                SseStreamMode::Thinking => {
                    if let Some(end) = self.pending.find("</think>") {
                        let chunk: String = self.pending.drain(..end).collect();
                        self.pending.drain(..8);
                        self.emit_field("reasoning_content", &chunk)?;
                        self.mode = SseStreamMode::Start;
                    } else {
                        let safe =
                            self.pending.len() - partial_tag_suffix(&self.pending, &["</think>"]);
                        if safe > 0 {
                            let c: String = self.pending.drain(..safe).collect();
                            self.emit_field("reasoning_content", &c)?;
                        }
                        break;
                    }
                }
                SseStreamMode::ThinkingChannel => {
                    let close_tag = serve_voice_ext::GEMMA4_THOUGHT_CLOSE;
                    if let Some(end) = self.pending.find(close_tag) {
                        let chunk: String = self.pending.drain(..end).collect();
                        self.pending.drain(..close_tag.len());
                        self.emit_field("reasoning_content", &chunk)?;
                        self.mode = SseStreamMode::Start;
                    } else {
                        let safe =
                            self.pending.len() - partial_tag_suffix(&self.pending, &[close_tag]);
                        if safe > 0 {
                            let c: String = self.pending.drain(..safe).collect();
                            self.emit_field("reasoning_content", &c)?;
                        }
                        break;
                    }
                }
                SseStreamMode::Visible => {
                    let tc_pos = self.pending.find("<tool_call>");
                    let fn_pos = self
                        .has_tools
                        .then(|| self.pending.find("<function="))
                        .flatten();
                    let tri_pos = self.has_tools.then(|| self.pending.find("{{{")).flatten();
                    let json_pos = self
                        .has_tools
                        .then(|| self.pending.find("{\"name\":"))
                        .flatten();
                    let tool_pos = [tc_pos, fn_pos, tri_pos, json_pos]
                        .into_iter()
                        .flatten()
                        .min();
                    let think_pos = self.pending.find("<think>");
                    let channel_pos = self.pending.find(serve_voice_ext::GEMMA4_THOUGHT_OPEN);
                    let turn_pos = self.pending.find(serve_voice_ext::GEMMA4_TURN_STOP);
                    let earliest = [tool_pos, think_pos, channel_pos, turn_pos]
                        .into_iter()
                        .flatten()
                        .min();
                    if let Some(idx) = earliest {
                        if turn_pos == Some(idx) {
                            let chunk: String = self.pending.drain(..idx).collect();
                            self.pending
                                .drain(..serve_voice_ext::GEMMA4_TURN_STOP.len());
                            self.emit_field("content", &chunk)?;
                        } else if tool_pos == Some(idx) {
                            let chunk: String = self.pending.drain(..idx).collect();
                            self.emit_field("content", &chunk)?;
                            self.mode = SseStreamMode::BufferingTool;
                        } else if think_pos == Some(idx) {
                            let chunk: String = self.pending.drain(..idx).collect();
                            self.pending.drain(..7);
                            self.emit_field("content", &chunk)?;
                            self.mode = SseStreamMode::Thinking;
                        } else {
                            let chunk: String = self.pending.drain(..idx).collect();
                            self.emit_field("content", &chunk)?;
                            if self
                                .pending
                                .starts_with(serve_voice_ext::GEMMA4_THOUGHT_OPEN_NL)
                            {
                                self.pending
                                    .drain(..serve_voice_ext::GEMMA4_THOUGHT_OPEN_NL.len());
                                self.mode = SseStreamMode::ThinkingChannel;
                            } else if self.pending.len()
                                == serve_voice_ext::GEMMA4_THOUGHT_OPEN.len()
                            {
                                break;
                            } else {
                                self.pending
                                    .drain(..serve_voice_ext::GEMMA4_THOUGHT_OPEN.len());
                                self.mode = SseStreamMode::ThinkingChannel;
                            }
                        }
                    } else {
                        let tags: &[&str] = if self.has_tools {
                            &[
                                "<tool_call>",
                                "<function=",
                                "{{{",
                                "{\"name\":",
                                "<think>",
                                serve_voice_ext::GEMMA4_THOUGHT_OPEN_NL,
                                serve_voice_ext::GEMMA4_TURN_STOP,
                            ]
                        } else {
                            &[
                                "<tool_call>",
                                "<think>",
                                serve_voice_ext::GEMMA4_THOUGHT_OPEN_NL,
                                serve_voice_ext::GEMMA4_TURN_STOP,
                            ]
                        };
                        let safe = self.pending.len() - partial_tag_suffix(&self.pending, tags);
                        if safe > 0 {
                            let c: String = self.pending.drain(..safe).collect();
                            self.emit_field("content", &c)?;
                        }
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(&mut self, parsed: &ParsedAssistantOutput, metrics: &BackendGenerateOutput) {
        self.stop_heartbeat();
        if self.write_failed {
            return;
        }
        if !self.role_sent {
            if self
                .write_chunk("{\"role\":\"assistant\"}", None, None)
                .is_err()
            {
                return;
            }
            self.role_sent = true;
        }
        if matches!(
            self.mode,
            SseStreamMode::Thinking | SseStreamMode::ThinkingChannel
        ) && !self.pending.is_empty()
        {
            let rem = std::mem::take(&mut self.pending);
            let _ = self.emit_field("reasoning_content", &rem);
        } else if self.mode != SseStreamMode::BufferingTool
            && !self.pending.is_empty()
            && parsed.tool_calls.is_empty()
        {
            let rem = std::mem::take(&mut self.pending);
            let trimmed = rem.trim();
            if trimmed != serve_voice_ext::GEMMA4_THOUGHT_OPEN
                && trimmed != serve_voice_ext::GEMMA4_TURN_STOP
                && trimmed != "<think>"
            {
                let cleaned = rem.replace(serve_voice_ext::GEMMA4_TURN_STOP, "");
                if !cleaned.is_empty() {
                    let _ = self.emit_field("content", &cleaned);
                }
            }
        } else if self.mode == SseStreamMode::BufferingTool
            && parsed.tool_calls.is_empty()
            && !parsed.content.is_empty()
            && !self.role_sent
        {
            let _ = self.emit_field("content", &parsed.content);
        }
        for (idx, tc) in parsed
            .tool_calls
            .iter()
            .enumerate()
            .skip(self.streamed_tool_calls)
        {
            let mut delta = String::from("{\"tool_calls\":[");
            write_tool_call_object(&mut delta, Some(idx), tc);
            delta.push_str("]}");
            if self.write_chunk(&delta, None, None).is_err() {
                return;
            }
        }
        let _ = self.write_chunk("{}", Some(parsed.finish_reason), Some(metrics));
        let _ = self.stream.write_all(b"data: [DONE]\n\n");
        let _ = self.stream.flush();
    }
}
