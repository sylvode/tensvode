#![allow(clippy::unwrap_used)]
use super::*;
use std::thread;

#[test]
fn json_parser_handles_nested_structures_escapes_and_roundtrip() {
    let raw =
        r#"{"model":"qwen4","temp":0.25,"stream":true,"meta":null,"arr":[1,-2.5,"a\nb\"c\u0041"]}"#;
    let val = parse_json(raw).unwrap();
    assert_eq!(val.get("model").and_then(JsonValue::as_str), Some("qwen4"));
    assert_eq!(val.get("temp").and_then(JsonValue::as_f64), Some(0.25));
    assert_eq!(val.get("stream").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(val.get("meta"), Some(&JsonValue::Null));
    let arr = val.get("arr").and_then(JsonValue::as_array).unwrap();
    assert_eq!(arr[0].as_usize(), Some(1));
    assert_eq!(arr[2].as_str(), Some("a\nb\"cA"));
    assert_eq!(parse_json(&val.to_json_string()).unwrap(), val);
}

#[test]
fn qwen4_chat_prompt_renderer_is_deterministic_with_tools_and_multiturn() {
    let tool = parse_json(
        r#"{"type":"function","function":{"name":"read_file","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}"#,
    )
    .unwrap();
    let messages = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are a Rust coding agent.".into(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Inspect main.rs".into(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            name: None,
            tool_calls: vec![ToolCallSpec {
                id: "call_tv_0".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"src/main.rs"}"#.into(),
            }],
        },
        ChatMessage {
            role: "tool".into(),
            content: "fn main() {}".into(),
            name: Some("read_file".into()),
            tool_calls: Vec::new(),
        },
    ];
    let p1 = render_qwen4_chat_prompt(&messages, std::slice::from_ref(&tool));
    let p2 = render_qwen4_chat_prompt(&messages, std::slice::from_ref(&tool));
    assert_eq!(p1, p2);
    assert!(p1.starts_with("<|im_start|>system\nYou are a Rust coding agent.\n\n# Tools\n"));
    assert!(p1.contains("<tools>\n{\"type\":\"function\""));
    assert!(p1.contains("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\":\"src/main.rs\"}}\n</tool_call>"));
    assert!(
        p1.contains(
            "<|im_start|>user\n<tool_response>\nfn main() {}\n</tool_response><|im_end|>\n"
        )
    );
    assert!(p1.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn parses_think_and_multiple_tool_calls_and_stop_sequences() {
    let raw = concat!(
        "<think>Need to read Cargo.toml and lib.rs first.</think>\n",
        "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}\n</tool_call>\n",
        "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/lib.rs\"}}\n</tool_call>\n",
        "STOP_HERE trailing text"
    );
    let parsed = parse_assistant_output(raw, &["STOP_HERE".to_string()], true, "stop");
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Need to read Cargo.toml and lib.rs first.")
    );
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].id, "call_tv_0");
    assert_eq!(parsed.tool_calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
    assert_eq!(parsed.tool_calls[1].id, "call_tv_1");
    assert_eq!(parsed.tool_calls[1].arguments, r#"{"path":"src/lib.rs"}"#);
    assert_eq!(parsed.finish_reason, "tool_calls");
    assert!(parsed.content.is_empty());

    let fallback = parse_assistant_output(
        r#"{"name":"bash","arguments":{"cmd":"ls"}}"#,
        &[],
        true,
        "stop",
    );
    assert_eq!(fallback.tool_calls.len(), 1);
    assert_eq!(fallback.tool_calls[0].name, "bash");
    assert_eq!(fallback.finish_reason, "tool_calls");
}

#[test]
fn formats_sse_stream_chunks_with_reasoning_tool_calls_and_done() {
    let parsed = ParsedAssistantOutput {
        content: "Running check.".into(),
        reasoning_content: Some("Plan step 1".into()),
        tool_calls: vec![ToolCallSpec {
            id: "call_tv_0".into(),
            name: "read_file".into(),
            arguments: r#"{"path":"lib.rs"}"#.into(),
        }],
        finish_reason: "tool_calls",
    };
    let metrics = BackendGenerateOutput {
        text: String::new(),
        prompt_tokens: 120,
        completion_tokens: 24,
        restored_prefix: 96,
        finish_reason: "stop",
        ttft_ms: 8.5,
        itl_ms: 4.8,
        decode_tok_s: 208.3,
    };
    let sse =
        format_chat_completion_sse("chatcmpl-tv-7", 1_700_000_000, "qwen4", &parsed, &metrics);
    assert!(sse.contains("\"object\":\"chat.completion.chunk\""));
    assert!(sse.contains("\"reasoning_content\":\"Plan step 1\""));
    assert!(sse.contains("\"content\":\"Running check.\""));
    assert!(sse.contains("\"id\":\"call_tv_0\""));
    assert!(sse.contains("\"finish_reason\":\"tool_calls\""));
    assert!(sse.contains("\"cached_tokens\":96"));
    assert!(sse.ends_with("data: [DONE]\n\n"));
}

fn send_http(addr: std::net::SocketAddr, raw_req: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(raw_req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    resp
}

#[test]
fn loopback_http_server_serves_health_models_and_chat_completions() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(ServerState::new_state(
        "qwen4-35b-a3b".into(),
        None,
        ServeBackend::Mock(Box::new(|prompt, _max_tokens, _temp| {
            assert!(prompt.contains("<|im_start|>assistant\n"));
            Ok(BackendGenerateOutput {
                text: "<think>Check repo</think><tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}</tool_call>".into(),
                prompt_tokens: 80,
                completion_tokens: 18,
                restored_prefix: 64,
                finish_reason: "stop",
                ttft_ms: 6.2,
                itl_ms: 5.1,
                decode_tok_s: 196.0,
            })
        })),
        tensvode_engine_sdk::compute_model_identity_receipt(
            None,
            "qwen4-35b-a3b",
            "metal-qwen4",
            None,
            None,
        )
        .unwrap(),
        ext::PdRuntimeTracker::disabled(),
    ));
    let handle = thread::spawn(move || serve_on_listener(&listener, state, Some(5)).unwrap());

    let health = send_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(health.starts_with("HTTP/1.1 200 OK"));
    assert!(health.contains("\"status\":\"ok\""));
    assert!(health.contains("\"backend\":\"metal-qwen4\""));

    let models = send_http(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(models.starts_with("HTTP/1.1 200 OK"));
    assert!(models.contains("\"id\":\"qwen4-35b-a3b\""));

    let req_body = r#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"read README"}],"tools":[{"type":"function","function":{"name":"read_file","description":"read","parameters":{"type":"object"}}}],"max_tokens":64,"temperature":0.0,"stream":false}"#;
    let chat_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        req_body.len(),
        req_body
    );
    let chat_resp = send_http(addr, &chat_req);
    assert!(chat_resp.starts_with("HTTP/1.1 200 OK"));
    let (_, json_body) = chat_resp.split_once("\r\n\r\n").unwrap();
    let parsed_json = parse_json(json_body).unwrap();
    assert_eq!(
        parsed_json.get("object").and_then(JsonValue::as_str),
        Some("chat.completion")
    );
    assert_eq!(
        parsed_json
            .get("usage")
            .and_then(|u| u.get("prompt_tokens_details"))
            .and_then(|d| d.get("cached_tokens"))
            .and_then(JsonValue::as_usize),
        Some(64)
    );
    assert!(json_body.contains("\"finish_reason\":\"tool_calls\""));
    assert!(json_body.contains("\"reasoning_content\":\"Check repo\""));
    assert!(json_body.contains("\"decode_tok_s\":196.00"));

    let stream_body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let chunked_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        stream_body.len(),
        stream_body
    );
    let sse_resp = send_http(addr, &chunked_req);
    assert!(sse_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(sse_resp.contains("Content-Type: text/event-stream"));
    assert!(sse_resp.contains("data: [DONE]\n\n"));

    let not_found = send_http(addr, "GET /v1/unknown HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(not_found.starts_with("HTTP/1.1 404 Not Found"));
    assert_eq!(handle.join().unwrap(), 5);
}

#[test]
fn parses_openai_sampling_penalties_and_response_format_json_schema() {
    let body = r#"{
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "max_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.9,
        "min_p": 0.05,
        "presence_penalty": 0.4,
        "frequency_penalty": 0.3,
        "repetition_penalty": 1.15,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}}
        }
    }"#;
    let req = parse_chat_completion_request(body).unwrap();
    assert!((req.top_p - 0.9).abs() < 1e-6);
    assert!((req.min_p - 0.05).abs() < 1e-6);
    assert!((req.presence_penalty - 0.4).abs() < 1e-6);
    assert!((req.frequency_penalty - 0.3).abs() < 1e-6);
    assert!((req.repetition_penalty - 1.15).abs() < 1e-6);
    assert!(req.json_grammar);
    assert!(
        req.json_schema
            .as_deref()
            .is_some_and(|s| s.contains("\"object\""))
    );
    assert!(parse_chat_completion_request(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"bogus"}}}}"#).is_err());

    let opts = req.to_qwen4_options();
    assert_eq!(opts.max_tokens, 512);
    assert!((opts.temperature - 0.7).abs() < 1e-6);
    assert!((opts.top_p - 0.9).abs() < 1e-6);
    assert!((opts.min_p - 0.05).abs() < 1e-6);
    assert!((opts.presence_penalty - 0.4).abs() < 1e-6);
    assert!((opts.frequency_penalty - 0.3).abs() < 1e-6);
    assert!((opts.repetition_penalty - 1.15).abs() < 1e-6);
    assert!(opts.json_grammar);

    let json_obj = parse_chat_completion_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#,
    )
    .unwrap();
    assert!(json_obj.json_grammar);

    let plain = parse_chat_completion_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"text"}}"#,
    )
    .unwrap();
    assert!(!plain.json_grammar);
    assert!((plain.top_p - 1.0).abs() < 1e-6);
    assert!((plain.min_p - 0.0).abs() < 1e-6);
    assert!((plain.presence_penalty - 0.0).abs() < 1e-6);
    assert!((plain.frequency_penalty - 0.0).abs() < 1e-6);
    assert!((plain.repetition_penalty - 1.0).abs() < 1e-6);
}

#[test]
fn concurrent_health_responds_immediately_during_slow_generation() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let started = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let started_bg = Arc::clone(&started);
    let release_bg = Arc::clone(&release);

    let state = Arc::new(ServerState::new_state(
        "qwen4-35b-a3b".into(),
        None,
        ServeBackend::Mock(Box::new(move |_prompt, _max_tokens, _temp| {
            started_bg.store(true, Ordering::Release);
            let deadline = Instant::now() + Duration::from_secs(2);
            while !release_bg.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
            Ok(BackendGenerateOutput {
                text: "done".into(),
                prompt_tokens: 10,
                completion_tokens: 1,
                restored_prefix: 0,
                finish_reason: "stop",
                ttft_ms: 1.0,
                itl_ms: 0.0,
                decode_tok_s: 100.0,
            })
        })),
        tensvode_engine_sdk::compute_model_identity_receipt(
            None,
            "qwen4-35b-a3b",
            "metal-qwen4",
            None,
            None,
        )
        .unwrap(),
        ext::PdRuntimeTracker::disabled(),
    ));
    let server_handle =
        thread::spawn(move || serve_on_listener(&listener, state, Some(2)).unwrap());

    let slow_client = thread::spawn(move || {
        let body = r#"{"messages":[{"role":"user","content":"slow"}],"stream":false}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        send_http(addr, &req)
    });

    let wait_start = Instant::now();
    while !started.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        started.load(Ordering::Acquire),
        "slow request did not enter backend"
    );

    let t0 = Instant::now();
    let health = send_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let health_ms = t0.elapsed().as_millis();
    assert!(health.starts_with("HTTP/1.1 200 OK"));
    assert!(health.contains("\"status\":\"ok\""));
    assert!(
        health_ms < 200,
        "expected concurrent /health to respond immediately, took {health_ms}ms"
    );

    release.store(true, Ordering::Release);
    let chat_resp = slow_client.join().unwrap();
    assert!(chat_resp.starts_with("HTTP/1.1 200 OK"));
    assert_eq!(server_handle.join().unwrap(), 2);
}

#[test]
fn incremental_tool_call_streaming_emits_live_header_and_argument_deltas() {
    let mut out: Vec<u8> = Vec::new();
    let mut emitter = LiveSseEmitter {
        stream: &mut out,
        completion_id: "chatcmpl-tv-42",
        created: 1_700_000_000,
        model_id: "qwen4-35b-a3b",
        has_tools: true,
        role_sent: false,
        mode: SseStreamMode::Start,
        tool_phase: ToolStreamPhase::SeekingName,
        streamed_tool_calls: 0,
        pending: String::new(),
        hb_stop: Arc::new(AtomicBool::new(true)),
        hb_handle: None,
        last_keepalive: Instant::now(),
        request_arrival: Instant::now(),
        first_content_ms: None,
        write_failed: false,
    };
    let tokens = [
        "<tool_call>\n{\"na",
        "me\": \"write_file\", ",
        "\"arguments\": {\"pa",
        "th\": \"src/main.rs\", ",
        "\"content\": \"fn main() { let s = \\\"}\\\"; }\"",
        "}}\n</tool_call>",
    ];
    let full_text: String = tokens.iter().copied().collect();
    for tok in tokens {
        emitter.push_delta(tok).unwrap();
    }
    let live = String::from_utf8(emitter.stream.clone()).unwrap();
    assert!(live.contains("\"name\":\"write_file\",\"arguments\":\"\""));
    let parsed = parse_assistant_output(&full_text, &[], true, "stop");
    let metrics = BackendGenerateOutput {
        text: full_text,
        prompt_tokens: 64,
        completion_tokens: 24,
        restored_prefix: 32,
        finish_reason: "stop",
        ttft_ms: 5.0,
        itl_ms: 4.0,
        decode_tok_s: 200.0,
    };
    emitter.finish(&parsed, &metrics);
    let sse = String::from_utf8(out).unwrap();
    let (mut headers, mut arg_chunks, mut assembled) = (0_usize, 0_usize, String::new());
    for line in sse.lines() {
        let Some(p) = line.strip_prefix("data: ").filter(|&p| p != "[DONE]") else {
            continue;
        };
        let val = parse_json(p).unwrap();
        let delta = val.get("choices").and_then(JsonValue::as_array).unwrap()[0]
            .get("delta")
            .unwrap();
        if let Some(tcs) = delta.get("tool_calls").and_then(JsonValue::as_array) {
            let func = tcs[0].get("function").unwrap();
            if let Some(name) = func.get("name").and_then(JsonValue::as_str) {
                assert_eq!(name, "write_file");
                assert_eq!(
                    tcs[0].get("id").and_then(JsonValue::as_str),
                    Some("call_tv_1700000000_42_0")
                );
                headers += 1;
            } else if let Some(part) = func.get("arguments").and_then(JsonValue::as_str) {
                arg_chunks += 1;
                assembled.push_str(part);
            }
        }
    }
    assert_eq!(headers, 1);
    assert!(
        arg_chunks >= 3,
        "expected multiple argument delta chunks, got {arg_chunks}"
    );
    let args = parse_json(&assembled).unwrap();
    assert_eq!(
        args.get("path").and_then(JsonValue::as_str),
        Some("src/main.rs")
    );
    assert_eq!(
        args.get("content").and_then(JsonValue::as_str),
        Some("fn main() { let s = \"}\"; }")
    );
}

#[test]
fn t04_t10_sse_disconnect_aborts_immediately_and_first_content_excludes_role_and_heartbeat() {
    struct FailAfterNBytes {
        written: usize,
        limit: usize,
    }
    impl Write for FailAfterNBytes {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.written >= self.limit {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "client disconnected",
                ));
            }
            self.written += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            if self.written > self.limit {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "client disconnected",
                ));
            }
            Ok(())
        }
    }

    // 1. T04: Sending only role chunk does NOT set first_content_ms; real text content DOES.
    let mut buf = Vec::new();
    let mut emitter = LiveSseEmitter {
        stream: &mut buf,
        completion_id: "chatcmpl-t04",
        created: 1_700_000_000,
        model_id: "inkling2-mini",
        has_tools: false,
        role_sent: false,
        mode: SseStreamMode::Start,
        tool_phase: ToolStreamPhase::SeekingName,
        streamed_tool_calls: 0,
        pending: String::new(),
        hb_stop: Arc::new(AtomicBool::new(true)),
        hb_handle: None,
        last_keepalive: Instant::now(),
        request_arrival: Instant::now(),
        first_content_ms: None,
        write_failed: false,
    };
    emitter
        .write_chunk("{\"role\":\"assistant\"}", None, None)
        .unwrap();
    emitter.role_sent = true;
    assert!(emitter.first_content_ms.is_none());
    emitter.push_delta("Hello world!").unwrap();
    assert!(emitter.first_content_ms.is_some());

    // 2. T10: BrokenPipe immediately returns Err(CoreError::Cancelled) so GPU generation stops.
    let mut broken = FailAfterNBytes {
        written: 0,
        limit: 0,
    };
    let mut broken_emitter = LiveSseEmitter {
        stream: &mut broken,
        completion_id: "chatcmpl-t10",
        created: 1_700_000_000,
        model_id: "inkling2-mini",
        has_tools: false,
        role_sent: false,
        mode: SseStreamMode::Start,
        tool_phase: ToolStreamPhase::SeekingName,
        streamed_tool_calls: 0,
        pending: String::new(),
        hb_stop: Arc::new(AtomicBool::new(true)),
        hb_handle: None,
        last_keepalive: Instant::now(),
        request_arrival: Instant::now(),
        first_content_ms: None,
        write_failed: false,
    };
    let err = broken_emitter.push_delta("first token").unwrap_err();
    assert!(matches!(err, CoreError::Cancelled(_)));
    assert!(broken_emitter.write_failed);

    // 3. OpenAI multipart image_url parsing extracts URLs and text cleanly.
    let req = parse_chat_completion_request(
        r#"{"model":"inkling2-mini","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"Describe this."}]}]}"#,
    )
    .unwrap();
    assert_eq!(req.image_urls, vec!["data:image/png;base64,AA=="]);
    assert_eq!(req.messages[0].content, "Describe this.");
}

#[test]
fn models_endpoint_reports_actual_backend_context_length_not_hardcoded_500k() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(ServerState::new_state(
        "tier0-test".to_string(),
        None,
        ServeBackend::Tier0(Box::new(tensvode_engine_sdk::create_tier0_engine())),
        tensvode_engine_sdk::compute_model_identity_receipt(
            None,
            "tier0-test",
            "demo-tier0",
            None,
            None,
        )
        .unwrap(),
        ext::PdRuntimeTracker::disabled(),
    ));
    let srv = thread::spawn(move || serve_on_listener(&listener, state, Some(1)).unwrap());
    let resp = send_http(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    srv.join().unwrap();

    assert!(
        resp.starts_with("HTTP/1.1 200 OK"),
        "unexpected resp: {resp}"
    );
    assert!(
        resp.contains("\"context_length\":32768"),
        "expected real backend context_length 32768, got: {resp}"
    );
    assert!(
        !resp.contains("\"context_length\":500000"),
        "must not report hardcoded 500000 for 32K backend: {resp}"
    );
    assert!(resp.contains("\"is_demo\":true"));
    assert!(resp.contains("\"is_demo_model\":true"));
    assert!(resp.contains("\"base_sha256\""));
    assert!(resp.contains("\"tensvode_receipt\""));
}

#[test]
fn tv01_tv02_strict_mode_rejects_demo_invalid_path_errors_and_shard_swap_changes_sha256() {
    // 1. Strict mode refuses missing --model (demo tensvode-tier0).
    let strict_opts = ServeRuntimeOptions {
        require_real_model: true,
        ..ServeRuntimeOptions::default()
    };
    let err = identity::load_serve_backend_and_receipt(None, &strict_opts)
        .err()
        .unwrap();
    assert!(err.to_string().contains("demo"));

    // 2. Explicit nonexistent --model path must error (never silently fall back to demo).
    let missing = std::env::temp_dir().join("tv01_nonexistent_model_dir_9999");
    let err_missing =
        identity::load_serve_backend_and_receipt(Some(&missing), &ServeRuntimeOptions::default())
            .err()
            .unwrap();
    assert!(err_missing.to_string().contains("does not exist"));

    // 3. Default demo mode succeeds and explicitly marks `is_demo = true` with consistent backend.
    let (mid, be, demo_receipt) =
        identity::load_serve_backend_and_receipt(None, &ServeRuntimeOptions::default()).unwrap();
    assert_eq!(mid, "tensvode-tier0");
    assert!(demo_receipt.is_demo);
    assert_eq!(demo_receipt.model_source, "demo-builtin");
    assert_eq!(demo_receipt.backend, be.backend_label());

    // 4. Same-name model directory with swapped shard bytes produces different `base_sha256`.
    let dir = std::env::temp_dir().join(format!("tv02_shard_swap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), b"{\"torch_dtype\":\"float16\"}").unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();
    std::fs::write(dir.join("model-00001-of-00002.gguf"), b"SHARD_ONE_V1").unwrap();
    std::fs::write(dir.join("model-00002-of-00002.gguf"), b"SHARD_TWO_V1").unwrap();

    let r1 = tensvode_engine_sdk::compute_model_identity_receipt(
        Some(&dir),
        "same-model-name",
        "metal-qwen4",
        None,
        Some("run-j1-a"),
    )
    .unwrap();
    assert!(!r1.is_demo);
    assert_eq!(r1.shards.len(), 2);
    assert_eq!(r1.shards[0].name, "model-00001-of-00002.gguf");
    assert_eq!(r1.shards[1].name, "model-00002-of-00002.gguf");
    assert_eq!(r1.adapter_sha256, "");
    assert_eq!(r1.run_id, "run-j1-a");

    // Mutate shard 2 while keeping exact same directory & model name.
    std::fs::write(dir.join("model-00002-of-00002.gguf"), b"SHARD_TWO_V2").unwrap();
    let r2 = tensvode_engine_sdk::compute_model_identity_receipt(
        Some(&dir),
        "same-model-name",
        "metal-qwen4",
        None,
        Some("run-j1-a"),
    )
    .unwrap();
    assert_ne!(
        r1.base_sha256, r2.base_sha256,
        "swapping shard content under identical model name must change base_sha256"
    );
    assert_eq!(r1.tokenizer_sha256, r2.tokenizer_sha256);

    // 5. `/v1/tensvode/receipt` endpoint serves complete J1 receipt JSON.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(ServerState::new_state(
        "same-model-name".to_string(),
        None,
        ServeBackend::Tier0(Box::new(tensvode_engine_sdk::create_tier0_engine())),
        r2.clone(),
        ext::PdRuntimeTracker::disabled(),
    ));
    let srv = thread::spawn(move || serve_on_listener(&listener, state, Some(1)).unwrap());
    let resp = send_http(
        addr,
        "GET /v1/tensvode/receipt HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    srv.join().unwrap();
    assert!(resp.starts_with("HTTP/1.1 200 OK"));
    assert!(resp.contains(&r2.base_sha256));
    assert!(resp.contains("\"is_demo\":false"));
    assert!(resp.contains("\"run_id\":\"run-j1-a\""));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn enable_thinking_request_flag_and_chat_template_kwargs_control_think_tag() {
    let req_top = parse_chat_completion_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false}"#,
    )
    .unwrap();
    assert_eq!(req_top.enable_thinking, Some(false));
    let p_off = ext::apply_enable_thinking(
        render_qwen4_chat_prompt(&req_top.messages, &req_top.tools),
        req_top.enable_thinking,
    );
    assert!(p_off.ends_with("<think>\n</think>\n"));

    let req_kw = parse_chat_completion_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}"#,
    )
    .unwrap();
    assert_eq!(req_kw.enable_thinking, Some(false));

    let req_on = parse_chat_completion_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":true}"#,
    )
    .unwrap();
    let p_on = ext::apply_enable_thinking(p_off, req_on.enable_thinking);
    assert!(!p_on.ends_with("<think>\n</think>\n"));
}

#[test]
fn resident_tier0_defaults_to_1m_context_baseline() {
    if std::env::var("TV_MAX_SEQ_LEN").is_err() {
        assert_eq!(ext::resolve_tier0_context_length(true), 1_048_576);
        assert_eq!(ext::resolve_tier0_context_length(false), 32_768);
    }
}

#[test]
fn continuous_batch_concurrent_backpressure_raii_drop_and_panic_cleanup() {
    use continuous_batch::{
        BatchRequestSpec, CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig,
        ContinuousBatchScheduler,
    };
    let sched = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: 2,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: 1_000,
        max_queue_depth: 16,
        enable_preemption: false,
        supports_cooperative_preemption: false,
    }));
    let dom = IsolationDomainId::authorized_public();
    let peak_slots = Arc::new(AtomicU64::new(0));
    let peak_kv = Arc::new(AtomicU64::new(0));
    let bar = Arc::new(std::sync::Barrier::new(6));

    let handles: Vec<_> = (0..6_u64)
        .map(|i| {
            let (sc, ps, pk, b) = (
                Arc::clone(&sched),
                Arc::clone(&peak_slots),
                Arc::clone(&peak_kv),
                Arc::clone(&bar),
            );
            thread::spawn(move || {
                b.wait();
                let mut g = sc
                    .submit_request(BatchRequestSpec {
                        request_id: i,
                        isolation_domain: dom,
                        shared_prefix: "shared-sys".into(),
                        prompt_tokens: 300,
                        max_new_tokens: 150,
                        priority: 0,
                        wait_timeout: None,
                    })
                    .unwrap();
                let s = sc.snapshot();
                ps.fetch_max(s.active_slots as u64, Ordering::Relaxed);
                pk.fetch_max(s.active_kv_tokens as u64, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(12));
                g.reconcile_completion(300, 4);
                g.mark_completed();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert!(peak_slots.load(Ordering::Relaxed) <= 2);
    assert!(peak_kv.load(Ordering::Relaxed) <= 1_000);
    let snap = sched.snapshot();
    assert_eq!(snap.active_slots, 0);
    assert_eq!(snap.active_kv_tokens, 0);
    assert_eq!(snap.queued_requests, 0);
    assert_eq!(snap.completed_requests, 6);
    assert_eq!(snap.aborted_requests, 0);
    assert!(snap.mean_queue_wait_ms > 0.0);

    let sc_panic = Arc::clone(&sched);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _g = sc_panic
            .submit_request(BatchRequestSpec {
                request_id: 99,
                isolation_domain: dom,
                shared_prefix: "panic-test".into(),
                prompt_tokens: 400,
                max_new_tokens: 100,
                priority: 0,
                wait_timeout: None,
            })
            .unwrap();
        assert_eq!(sc_panic.snapshot().active_slots, 1);
        assert_eq!(sc_panic.snapshot().active_kv_tokens, 500);
        panic!("simulated handler panic");
    }));
    assert!(unwound.is_err());
    let after = sched.snapshot();
    assert_eq!(after.active_slots, 0);
    assert_eq!(after.active_kv_tokens, 0);
    assert_eq!(after.aborted_requests, 1);
}

#[test]
fn continuous_batch_isolation_prefix_scoping_and_priority_preemption() {
    use continuous_batch::{
        BatchAdmissionError, BatchRequestSpec, CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig,
        ContinuousBatchScheduler,
    };
    let sched = Arc::new(ContinuousBatchScheduler::new(
        ContinuousBatchConfig::default(),
    ));
    let dom_a = IsolationDomainId::try_private(101).unwrap();
    let dom_b = IsolationDomainId::try_private(202).unwrap();
    let make = |id, dom, pfx: &str, prompt, max_new, prio| BatchRequestSpec {
        request_id: id,
        isolation_domain: dom,
        shared_prefix: pfx.to_string(),
        prompt_tokens: prompt,
        max_new_tokens: max_new,
        priority: prio,
        wait_timeout: None,
    };

    let mut a1 = sched
        .submit_request(make(1, dom_a, "  Rust reviewer.\r\n", 128, 32, 0))
        .unwrap();
    let mut a2 = sched
        .submit_request(make(2, dom_a, "Rust reviewer.", 128, 32, 0))
        .unwrap();
    let mut b1 = sched
        .submit_request(make(3, dom_b, "Rust reviewer.", 128, 32, 0))
        .unwrap();
    assert!(!a1.prefix_cache_hit() && a1.shared_prefix_group_size() == 1);
    assert!(!a2.prefix_cache_hit() && a2.shared_prefix_group_size() == 2);
    assert_eq!(a1.prefix_hash(), a2.prefix_hash());
    assert!(!b1.prefix_cache_hit() && b1.shared_prefix_group_size() == 1);
    assert_ne!(a1.prefix_hash(), b1.prefix_hash());
    // Prefix cache hits are NEVER speculatively guessed before backend confirms restored_prefix > 0.
    assert_eq!(sched.snapshot().prefix_cache_hits, 0);
    a1.settle_completion(128, 8, 0);
    a2.settle_completion(128, 8, 96);
    b1.settle_completion(128, 8, 0);
    assert!(a2.prefix_cache_hit());
    assert_eq!(sched.snapshot().prefix_cache_hits, 1);
    drop((a1, a2, b1));

    let ps = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: 1,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: 1_024,
        max_queue_depth: 1,
        enable_preemption: true,
        supports_cooperative_preemption: true,
    }));
    let pub_dom = IsolationDomainId::authorized_public();
    let mut low = ps
        .submit_request(make(10, pub_dom, "bg", 600, 200, 0))
        .unwrap();
    let ps_hi = Arc::clone(&ps);
    let hi_handle = thread::spawn(move || {
        ps_hi
            .submit_request(make(11, pub_dom, "fg", 400, 200, 10))
            .unwrap()
    });
    let wait_sig = Instant::now();
    while !low.is_preemption_requested() && wait_sig.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(low.is_preemption_requested());
    assert!(low.confirm_cooperative_pause().unwrap());
    let mut high = hi_handle.join().unwrap();
    assert!(low.is_preempted());
    assert!(!high.is_preempted());
    let full = ps
        .submit_request(make(12, pub_dom, "q", 200, 100, 0))
        .err()
        .unwrap();
    assert!(matches!(full, BatchAdmissionError::QueueFull { .. }));
    assert_eq!(full.http_status(), 429);

    let mid = ps.snapshot();
    assert_eq!(mid.active_slots, 1);
    assert_eq!(mid.active_kv_tokens, 600);
    assert_eq!(mid.preempted_requests, 1);
    assert_eq!(mid.queued_requests, 1);
    assert_eq!(mid.rejected_requests, 1);

    let reacquire_thread = thread::spawn(move || {
        assert!(low.wait_reacquire().unwrap());
        assert!(!low.is_preempted());
        low.mark_completed();
    });
    thread::sleep(Duration::from_millis(10));
    high.mark_completed();
    drop(high);
    reacquire_thread.join().unwrap();

    let end = ps.snapshot();
    assert_eq!(end.active_slots, 0);
    assert_eq!(end.active_kv_tokens, 0);
    assert_eq!(end.queued_requests, 0);
    assert_eq!(end.completed_requests, 2);
}

#[test]
fn live_http_batch_status_metrics_concurrent_completions_and_429_kv_budget() {
    use continuous_batch::{
        CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig, ContinuousBatchScheduler,
    };
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let in_flight = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(AtomicBool::new(false));
    let in_flight_bg = Arc::clone(&in_flight);
    let release_bg = Arc::clone(&release);

    let scheduler = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: 2,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: 2_048,
        max_queue_depth: 16,
        enable_preemption: true,
        supports_cooperative_preemption: false,
    }));
    let state = Arc::new(
        ServerState::new_state(
            "qwen4-batch-test".into(),
            None,
            ServeBackend::Mock(Box::new(move |prompt, _max_tokens, _temp| {
                if prompt.contains("HOLD_SLOT") {
                    in_flight_bg.fetch_add(1, Ordering::AcqRel);
                    let dl = Instant::now() + Duration::from_secs(3);
                    while !release_bg.load(Ordering::Acquire) && Instant::now() < dl {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
                let restored_prefix = if prompt.contains("HOLD_SLOT 2") {
                    64
                } else {
                    0
                };
                Ok(BackendGenerateOutput {
                    text: "ok".into(),
                    prompt_tokens: 1_024,
                    completion_tokens: 4,
                    restored_prefix,
                    finish_reason: "stop",
                    ttft_ms: 4.0,
                    itl_ms: 2.0,
                    decode_tok_s: 250.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "qwen4-batch-test",
                "metal-qwen4",
                None,
                None,
            )
            .unwrap(),
            ext::PdRuntimeTracker::disabled(),
        )
        .with_batch_scheduler(scheduler),
    );
    // 2 concurrent holds + 1 /batch/status + 1 /metrics + 1 cross-domain + 1 over-budget + 1 final /batch/status + 1 final /metrics = 8
    let srv = thread::spawn(move || serve_on_listener(&listener, state, Some(8)).unwrap());

    let post_chat = |body: String| {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    };
    let req_a1 = post_chat(
        r#"{"messages":[{"role":"system","content":"Shared agent policy"},{"role":"user","content":"HOLD_SLOT 1"}],"max_tokens":64,"tensvode_isolation_domain":"tenant-a"}"#.into(),
    );
    let req_a2 = post_chat(
        r#"{"messages":[{"role":"system","content":"Shared agent policy"},{"role":"user","content":"HOLD_SLOT 2"}],"max_tokens":64,"tensvode_isolation_domain":"tenant-a"}"#.into(),
    );
    let c1 = thread::spawn(move || send_http(addr, &req_a1));
    let c2 = thread::spawn(move || send_http(addr, &req_a2));

    let t0 = Instant::now();
    while in_flight.load(Ordering::Acquire) < 2 && t0.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(in_flight.load(Ordering::Acquire), 2);

    // Inspect live /v1/tensvode/batch/status and /metrics while both slots are active.
    let status_live = send_http(
        addr,
        "GET /v1/tensvode/batch/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(status_live.starts_with("HTTP/1.1 200 OK"));
    let (_, status_json) = status_live.split_once("\r\n\r\n").unwrap();
    let parsed_live = parse_json(status_json).unwrap();
    assert_eq!(
        parsed_live
            .get("context_baseline_tokens")
            .and_then(JsonValue::as_usize),
        Some(1_048_576)
    );
    assert_eq!(
        parsed_live
            .get("active_slots")
            .and_then(JsonValue::as_usize),
        Some(2)
    );
    // Neither request has finished backend execution yet, so prefix_cache_hits MUST be 0 (no speculation).
    assert_eq!(
        parsed_live
            .get("prefix_cache_hits")
            .and_then(JsonValue::as_usize),
        Some(0)
    );
    assert_eq!(
        parsed_live
            .get("active_slot_summaries")
            .and_then(JsonValue::as_array)
            .map(<[JsonValue]>::len),
        Some(2)
    );

    let metrics_live = send_http(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(metrics_live.starts_with("HTTP/1.1 200 OK"));
    assert!(metrics_live.contains("Content-Type: text/plain; version=0.0.4"));
    assert!(metrics_live.contains("tensvode_batch_active_slots 2\n"));
    assert!(metrics_live.contains("tensvode_batch_context_baseline_tokens 1048576\n"));
    assert!(metrics_live.contains("tensvode_batch_prefix_hits_total 0\n"));

    release.store(true, Ordering::Release);
    assert!(c1.join().unwrap().starts_with("HTTP/1.1 200 OK"));
    assert!(c2.join().unwrap().starts_with("HTTP/1.1 200 OK"));

    // Cross-domain request with identical system prompt reports restored_prefix=0 -> no prefix cache hit.
    let cross = send_http(
        addr,
        &post_chat(
            r#"{"messages":[{"role":"system","content":"Shared agent policy"},{"role":"user","content":"hello"}],"max_tokens":64,"tensvode_isolation_domain":"tenant-b"}"#.into(),
        ),
    );
    assert!(cross.starts_with("HTTP/1.1 200 OK"));

    // Over-budget request fails closed with HTTP 429 and exact budget + 1M baseline details.
    let over = send_http(
        addr,
        &post_chat(
            r#"{"messages":[{"role":"user","content":"too big"}],"max_tokens":4096}"#.into(),
        ),
    );
    assert!(
        over.starts_with("HTTP/1.1 429 Too Many Requests"),
        "expected 429, got: {over}"
    );
    assert!(over.contains("kv_budget_exceeded"));
    assert!(over.contains("1048576"));

    // Final status & metrics confirm zero leaked slots/KV tokens and exact backend-settled counters.
    let status_end = send_http(
        addr,
        "GET /v1/tensvode/batch/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let (_, end_json) = status_end.split_once("\r\n\r\n").unwrap();
    let parsed_end = parse_json(end_json).unwrap();
    assert_eq!(
        parsed_end.get("active_slots").and_then(JsonValue::as_usize),
        Some(0)
    );
    assert_eq!(
        parsed_end
            .get("active_kv_tokens")
            .and_then(JsonValue::as_usize),
        Some(0)
    );
    assert_eq!(
        parsed_end
            .get("completed_requests")
            .and_then(JsonValue::as_usize),
        Some(3)
    );
    assert_eq!(
        parsed_end
            .get("rejected_requests")
            .and_then(JsonValue::as_usize),
        Some(1)
    );
    assert_eq!(
        parsed_end
            .get("prefix_cache_hits")
            .and_then(JsonValue::as_usize),
        Some(1)
    );
    assert_eq!(
        parsed_end
            .get("total_prefill_tokens")
            .and_then(JsonValue::as_usize),
        Some(3 * 1_024)
    );
    assert_eq!(
        parsed_end
            .get("total_decode_tokens")
            .and_then(JsonValue::as_usize),
        Some(12)
    );
    assert!(
        parsed_end
            .get("total_prefill_chunks")
            .and_then(JsonValue::as_usize)
            .unwrap()
            >= 6
    );
    assert_eq!(
        parsed_end
            .get("total_decode_steps")
            .and_then(JsonValue::as_usize),
        Some(12)
    );

    let metrics_end = send_http(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(metrics_end.contains("tensvode_batch_active_slots 0\n"));
    assert!(metrics_end.contains("tensvode_batch_kv_tokens_used 0\n"));
    assert!(metrics_end.contains("tensvode_batch_prefill_chunks_total "));
    assert!(metrics_end.contains("tensvode_batch_decode_steps_total 12\n"));
    assert!(metrics_end.contains("tensvode_batch_prefix_hits_total 1\n"));
    assert!(metrics_end.contains("tensvode_batch_preemptions_total 0\n"));

    assert_eq!(srv.join().unwrap(), 8);
}

#[test]
fn tv24_http_blocking_mock_concurrency_queue_usage_prefix_hits_and_cleanup() {
    use continuous_batch::{
        CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig, ContinuousBatchScheduler,
    };
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let active_in_backend = Arc::new(AtomicUsize::new(0));
    let peak_in_backend = Arc::new(AtomicUsize::new(0));
    let first_entered = Arc::new(AtomicBool::new(false));
    let release_hold = Arc::new(AtomicBool::new(false));

    let (ab, pb, fe, rh) = (
        Arc::clone(&active_in_backend),
        Arc::clone(&peak_in_backend),
        Arc::clone(&first_entered),
        Arc::clone(&release_hold),
    );
    let scheduler = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: 1,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: 4_096,
        max_queue_depth: 1,
        enable_preemption: true,
        supports_cooperative_preemption: false,
    }));
    let sched_obs = Arc::clone(&scheduler);
    let state = Arc::new(
        ServerState::new_state(
            "qwen4-tv24".into(),
            None,
            ServeBackend::Mock(Box::new(move |prompt, _max_tokens, _temp| {
                let cur = ab.fetch_add(1, Ordering::AcqRel) + 1;
                pb.fetch_max(cur, Ordering::AcqRel);
                if prompt.contains("BLOCK_FIRST") {
                    fe.store(true, Ordering::Release);
                    let dl = Instant::now() + Duration::from_secs(3);
                    while !rh.load(Ordering::Acquire) && Instant::now() < dl {
                        thread::sleep(Duration::from_millis(3));
                    }
                } else if prompt.contains("FAIL_STREAM") {
                    ab.fetch_sub(1, Ordering::AcqRel);
                    return Err(CoreError::Cancelled("simulated mid-stream abort"));
                } else if prompt.contains("HOLD_FOR_TIMEOUT") {
                    thread::sleep(Duration::from_millis(60));
                }
                ab.fetch_sub(1, Ordering::AcqRel);
                let restored_prefix = if prompt.contains("HIT_PREFIX") { 48 } else { 0 };
                Ok(BackendGenerateOutput {
                    text: "ok-reply".into(),
                    prompt_tokens: 64,
                    completion_tokens: 4,
                    restored_prefix,
                    finish_reason: "stop",
                    ttft_ms: 2.0,
                    itl_ms: 1.0,
                    decode_tok_s: 300.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "qwen4-tv24",
                "metal-qwen4",
                None,
                None,
            )
            .unwrap(),
            ext::PdRuntimeTracker::disabled(),
        )
        .with_batch_scheduler(scheduler),
    );
    // 3 concurrent + 1 stream(64+4) + 1 status + 2 prefix-hit tests + 1 status + 1 stream-abort + 2 timeout test + 1 final status = 12
    let srv = thread::spawn(move || serve_on_listener(&listener, state, Some(12)).unwrap());
    let post = |body: &str| {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    };

    // 1. Blocking mock replay: max_batch_slots=1, max_queue_depth=1, 3 concurrent requests (prio 0, 5, 10).
    let req1 = post(
        r#"{"messages":[{"role":"system","content":"same-sys"},{"role":"user","content":"BLOCK_FIRST"}],"max_tokens":4,"priority":0}"#,
    );
    let req2 = post(
        r#"{"messages":[{"role":"system","content":"same-sys"},{"role":"user","content":"QUEUED_SECOND"}],"max_tokens":4,"priority":5}"#,
    );
    let req3 = post(
        r#"{"messages":[{"role":"system","content":"same-sys"},{"role":"user","content":"REJECTED_THIRD"}],"max_tokens":4,"priority":10}"#,
    );
    let c1 = thread::spawn(move || send_http(addr, &req1));
    while !first_entered.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(2));
    }
    let c2 = thread::spawn(move || send_http(addr, &req2));
    let wq = Instant::now();
    while sched_obs.snapshot().queued_requests < 1 && wq.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(sched_obs.snapshot().active_slots, 1);
    assert_eq!(sched_obs.snapshot().queued_requests, 1);
    assert_eq!(active_in_backend.load(Ordering::Acquire), 1);

    // 3rd request MUST get controlled HTTP 429 (`queue_full`) — NEVER enter backend concurrently!
    let r3 = send_http(addr, &req3);
    assert!(
        r3.starts_with("HTTP/1.1 429 Too Many Requests"),
        "expected 429 for 3rd request, got: {r3}"
    );
    assert!(r3.contains("queue_full"));
    assert_eq!(peak_in_backend.load(Ordering::Acquire), 1);

    release_hold.store(true, Ordering::Release);
    assert!(c1.join().unwrap().starts_with("HTTP/1.1 200 OK"));
    assert!(c2.join().unwrap().starts_with("HTTP/1.1 200 OK"));

    // 2. 3rd completed request via SSE streaming (also 64+4, restored_prefix=0).
    let r_stream = send_http(
        addr,
        &post(
            r#"{"messages":[{"role":"system","content":"same-sys"},{"role":"user","content":"STREAM_3"}],"max_tokens":4,"stream":true}"#,
        ),
    );
    assert!(r_stream.starts_with("HTTP/1.1 200 OK"));
    assert!(r_stream.contains("data: [DONE]"));

    let st_after_3 = send_http(
        addr,
        "GET /v1/tensvode/batch/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let (_, j3) = st_after_3.split_once("\r\n\r\n").unwrap();
    let p3 = parse_json(j3).unwrap();
    assert_eq!(
        peak_in_backend.load(Ordering::Acquire),
        1,
        "peak concurrency must stay 1"
    );
    assert_eq!(
        p3.get("completed_requests").and_then(JsonValue::as_usize),
        Some(3)
    );
    assert_eq!(
        p3.get("total_prefill_tokens").and_then(JsonValue::as_usize),
        Some(3 * 64)
    );
    assert_eq!(
        p3.get("total_decode_tokens").and_then(JsonValue::as_usize),
        Some(3 * 4)
    );
    assert_eq!(
        p3.get("prefix_cache_hits").and_then(JsonValue::as_usize),
        Some(0)
    );

    // 3. Explicit restored_prefix > 0 increments prefix_cache_hits by exact count (1 of 2).
    let r_hit = send_http(
        addr,
        &post(
            r#"{"messages":[{"role":"system","content":"same-sys"},{"role":"user","content":"HIT_PREFIX"}],"max_tokens":4}"#,
        ),
    );
    assert!(r_hit.starts_with("HTTP/1.1 200 OK"));
    let r_miss = send_http(
        addr,
        &post(
            r#"{"messages":[{"role":"system","content":"same-sys"},{"role":"user","content":"MISS_PREFIX"}],"max_tokens":4}"#,
        ),
    );
    assert!(r_miss.starts_with("HTTP/1.1 200 OK"));
    let st_hits = send_http(
        addr,
        "GET /v1/tensvode/batch/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let (_, jh) = st_hits.split_once("\r\n\r\n").unwrap();
    let ph = parse_json(jh).unwrap();
    assert_eq!(
        ph.get("prefix_cache_hits").and_then(JsonValue::as_usize),
        Some(1)
    );
    assert_eq!(
        ph.get("total_prefill_tokens").and_then(JsonValue::as_usize),
        Some(5 * 64)
    );
    assert_eq!(
        ph.get("total_decode_tokens").and_then(JsonValue::as_usize),
        Some(5 * 4)
    );

    // 4. Streaming cancellation/error and queue timeout leave ZERO orphan slots or KV tokens!
    let r_fail = send_http(
        addr,
        &post(
            r#"{"messages":[{"role":"user","content":"FAIL_STREAM"}],"max_tokens":4,"stream":true}"#,
        ),
    );
    assert!(r_fail.contains("\"error\""));

    let hold_req =
        post(r#"{"messages":[{"role":"user","content":"HOLD_FOR_TIMEOUT"}],"max_tokens":4}"#);
    let ch = thread::spawn(move || send_http(addr, &hold_req));
    thread::sleep(Duration::from_millis(10));
    let r_to = send_http(
        addr,
        &post(
            r#"{"messages":[{"role":"user","content":"TIMED_OUT"}],"max_tokens":4,"queue_timeout_ms":10}"#,
        ),
    );
    assert!(
        r_to.starts_with("HTTP/1.1 429 Too Many Requests"),
        "expected timeout 429: {r_to}"
    );
    assert!(r_to.contains("queue_timeout"));
    assert!(ch.join().unwrap().starts_with("HTTP/1.1 200 OK"));

    let st_end = send_http(
        addr,
        "GET /v1/tensvode/batch/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let (_, je) = st_end.split_once("\r\n\r\n").unwrap();
    let pe = parse_json(je).unwrap();
    assert_eq!(
        pe.get("active_slots").and_then(JsonValue::as_usize),
        Some(0)
    );
    assert_eq!(
        pe.get("active_kv_tokens").and_then(JsonValue::as_usize),
        Some(0)
    );
    assert_eq!(
        pe.get("queued_requests").and_then(JsonValue::as_usize),
        Some(0)
    );
    assert_eq!(
        pe.get("aborted_requests").and_then(JsonValue::as_usize),
        Some(1)
    );
    assert_eq!(srv.join().unwrap(), 12);
}

#[test]
fn tv25_http_tier0_94_byte_counterexample_cjk_digits_tools_and_exact_boundary() {
    use continuous_batch::{
        CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig, ContinuousBatchScheduler,
    };
    let run_tier0_chat = |kv_budget: usize, body: &str| -> (String, String) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let scheduler = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
            max_batch_slots: 2,
            prefill_chunk_tokens: 512,
            context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
            kv_budget_tokens: kv_budget,
            max_queue_depth: 4,
            enable_preemption: false,
            supports_cooperative_preemption: false,
        }));
        let state = Arc::new(
            ServerState::new_state(
                "tensvode-tier0".into(),
                None,
                ServeBackend::Tier0(Box::new(tensvode_engine_sdk::create_tier0_engine())),
                tensvode_engine_sdk::compute_model_identity_receipt(
                    None,
                    "tensvode-tier0",
                    "tier0-cpu",
                    None,
                    None,
                )
                .unwrap(),
                ext::PdRuntimeTracker::disabled(),
            )
            .with_batch_scheduler(scheduler),
        );
        let srv = thread::spawn(move || serve_on_listener(&listener, state, Some(2)).unwrap());
        let raw_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let chat_resp = send_http(addr, &raw_req);
        let status_resp = send_http(
            addr,
            "GET /v1/tensvode/batch/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(srv.join().unwrap(), 2);
        (chat_resp, status_resp)
    };

    // Exact TV-25 counterexample: 94-byte formatted prompt + max_tokens=2 -> 96 tokens needed.
    // `<|im_start|>user\n` (17B) + 44B content + `<|im_end|>\n<|im_start|>assistant\n` (33B) = 94B.
    let body_94 = format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"max_tokens":2,"enable_thinking":true}}"#,
        "A".repeat(44)
    );
    let parsed_94 = parse_chat_completion_request(&body_94).unwrap();
    let rendered_94 = ext::apply_enable_thinking(
        render_qwen4_chat_prompt(&parsed_94.messages, &parsed_94.tools),
        parsed_94.enable_thinking,
    );
    assert_eq!(
        rendered_94.len(),
        94,
        "counterexample formatted prompt must be 94 bytes"
    );

    // 1. kv_budget_tokens = 48 MUST reject (HTTP 429) — NEVER admit via bytes/4 = 24!
    let (resp_48, st_48) = run_tier0_chat(48, &body_94);
    assert!(
        resp_48.starts_with("HTTP/1.1 429 Too Many Requests"),
        "got: {resp_48}"
    );
    assert!(resp_48.contains("kv_budget_exceeded"));
    assert!(st_48.contains("\"active_kv_tokens\":0"));

    // 2. Exact boundary - 1 (`kv_budget = 95 < 94 + 2`) MUST reject (HTTP 429)!
    let (resp_95, _) = run_tier0_chat(95, &body_94);
    assert!(
        resp_95.starts_with("HTTP/1.1 429 Too Many Requests"),
        "got: {resp_95}"
    );

    // 3. Exact boundary (`kv_budget = 96 == 94 + 2`) MUST admit, execute, and release KV to 0!
    let (resp_96, st_96) = run_tier0_chat(96, &body_94);
    assert!(resp_96.starts_with("HTTP/1.1 200 OK"), "got: {resp_96}");
    let (_, j96) = resp_96.split_once("\r\n\r\n").unwrap();
    let p96 = parse_json(j96).unwrap();
    assert_eq!(
        p96.get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(JsonValue::as_usize),
        Some(94)
    );
    assert!(st_96.contains("\"active_kv_tokens\":0"));
    assert!(st_96.contains("\"active_slots\":0"));

    // 4. CJK UTF-8 bytes, long digits, and tool arguments exact boundaries (`== budget` ok, `+1` 429).
    let cases = [
        "{\"messages\":[{\"role\":\"user\",\"content\":\"\u{4f60}\u{597d}\u{4e16}\u{754c}\u{4f60}\u{597d}\u{4e16}\u{754c}\u{6d4b}\u{8bd5}\"}],\"max_tokens\":2,\"enable_thinking\":true}",
        r#"{"messages":[{"role":"user","content":"0123456789012345678901234567890123456789"}],"max_tokens":2,"enable_thinking":true}"#,
        r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"src/lib.rs\",\"line\":999}"}}]},{"role":"user","content":"go"}],"max_tokens":2,"enable_thinking":true}"#,
    ];
    for case_body in cases {
        let req = parse_chat_completion_request(case_body).unwrap();
        let prompt = ext::apply_enable_thinking(
            render_qwen4_chat_prompt(&req.messages, &req.tools),
            req.enable_thinking,
        );
        let exact_budget = prompt.len() + req.max_tokens;
        let (rej, _) = run_tier0_chat(exact_budget - 1, case_body);
        assert!(
            rej.starts_with("HTTP/1.1 429 Too Many Requests"),
            "expected 429 at budget={} for len={}: {rej}",
            exact_budget - 1,
            prompt.len()
        );
        let (ok_resp, ok_st) = run_tier0_chat(exact_budget, case_body);
        assert!(
            ok_resp.starts_with("HTTP/1.1 200 OK"),
            "expected 200 at exact budget={exact_budget}: {ok_resp}"
        );
        assert!(ok_st.contains("\"active_kv_tokens\":0"));
    }
}

#[test]
fn tv26_http_qwen4_cache_isolation_domain_snapshot_plan_and_adapter_wiring() {
    use std::sync::Mutex;
    use tensvode_model_head::save_head_bundle_dir;
    use tensvode_model_ir::{HeadBundle, HeadTensorEntry, TV_COMPOSE_HEAD_SCHEMA_V1};

    // 1. Unit check on `to_qwen4_options()` / `to_qwen4_options_with_isolation()` & batcher eligibility.
    let req_a = parse_chat_completion_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"tensvode_isolation_domain":"tenant-alpha"}"#,
    )
    .unwrap();
    let req_b = parse_chat_completion_request(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"tensvode_isolation_domain":"tenant-beta"}"#,
    )
    .unwrap();
    let opt_a_basic = req_a.to_qwen4_options();
    let opt_b_basic = req_b.to_qwen4_options();
    assert!(opt_a_basic.isolation_domain_id.is_some());
    assert_ne!(
        opt_a_basic.isolation_domain_id,
        opt_b_basic.isolation_domain_id
    );

    let ctx_plan1 = compose_http::compute_qwen4_cache_context_digest(
        "qwen4", "base_sha", "t1", "snap_v1", "plan_v1", "",
    );
    let ctx_plan2 = compose_http::compute_qwen4_cache_context_digest(
        "qwen4", "base_sha", "t1", "snap_v1", "plan_v2", "",
    );
    let ctx_adp = compose_http::compute_qwen4_cache_context_digest(
        "qwen4",
        "base_sha",
        "t1",
        "snap_v1",
        "plan_v1",
        "adapter_sha_1",
    );
    let ctx_snap2 = compose_http::compute_qwen4_cache_context_digest(
        "qwen4", "base_sha", "t1", "snap_v2", "plan_v1", "",
    );
    assert_ne!(
        ctx_plan1, ctx_plan2,
        "different plans must yield distinct cache_context_digest"
    );
    assert_ne!(
        ctx_plan1, ctx_adp,
        "different adapters must yield distinct cache_context_digest"
    );
    assert_ne!(
        ctx_plan1, ctx_snap2,
        "different snapshots must yield distinct cache_context_digest"
    );

    let dom_a = IsolationDomainId::try_private(11).unwrap();
    let iso_opts = req_a.to_qwen4_options_with_isolation(dom_a, ctx_plan1.clone());
    assert_eq!(iso_opts.isolation_domain_id, Some(11));
    assert_eq!(
        iso_opts.cache_context_digest.as_deref(),
        Some(ctx_plan1.as_str())
    );
    assert!(
        !ext::Qwen4ServeBatcher::is_eligible(&iso_opts, &[]),
        "isolated options must not bypass Qwen4 per-request cache isolation via unisolated multislot batching"
    );

    // 2. End-to-end HTTP wiring on streaming, non-streaming, /v1/completions, /v1/responses, and compose hotswap!
    type ObservedTuple = (Option<u64>, Option<String>, u64);
    let observed: Arc<Mutex<Vec<ObservedTuple>>> = Arc::new(Mutex::new(Vec::new()));
    let obs_bg = Arc::clone(&observed);
    let state = Arc::new(ServerState::new_state(
        "qwen4-tv26".into(),
        None,
        ServeBackend::MockWithOpts(Box::new(move |_prompt, opts, domain| {
            obs_bg.lock().unwrap().push((
                opts.isolation_domain_id,
                opts.cache_context_digest.clone(),
                domain.raw(),
            ));
            Ok(BackendGenerateOutput {
                text: "isolated-ok".into(),
                prompt_tokens: 16,
                completion_tokens: 2,
                restored_prefix: 0,
                finish_reason: "stop",
                ttft_ms: 1.0,
                itl_ms: 0.5,
                decode_tok_s: 200.0,
            })
        })),
        tensvode_engine_sdk::compute_model_identity_receipt(
            None,
            "qwen4-tv26",
            "metal-qwen4",
            None,
            None,
        )
        .unwrap(),
        ext::PdRuntimeTracker::disabled(),
    ));

    let base_dir = std::env::temp_dir().join(format!("tv26_http_iso_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    let head_dir = base_dir.join("head_v2");
    let hb = HeadBundle {
        schema: TV_COMPOSE_HEAD_SCHEMA_V1.to_string(),
        bundle_id: "head_v2".to_string(),
        base_content_sha256: state.compose_hotswap.base_content_sha256.clone(),
        graph_semantic_digest: state.compose_hotswap.graph_semantic_digest.clone(),
        observer_spec_digest: "obs".to_string(),
        candidate_codec_version: 1,
        calibration_temp: 1.0,
        provenance: "trained".to_string(),
        tensors: vec![HeadTensorEntry {
            name: "weight".to_string(),
            shape: vec![2, 4],
            values: vec![0.5; 8],
        }],
        signature_hex: None,
    };
    let head_sha = save_head_bundle_dir(&hb, &head_dir).unwrap();
    let base_overlay_sha = state.compose_hotswap.base_overlay_sha256.clone();

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&state);
    // 4 chat/completions/responses + stage + activate + chat_after_swap + rollback + chat_after_rb = 9
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(9)).unwrap());
    let post_path = |path: &str, body: &str| {
        send_http(
            addr,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    };

    // Req 0: non-streaming tenant-alpha
    assert!(post_path("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"a"}],"max_tokens":4,"tensvode_isolation_domain":"tenant-alpha"}"#).starts_with("HTTP/1.1 200 OK"));
    // Req 1: streaming tenant-alpha -> MUST match Req 0's (domain_id, cache_context_digest)!
    assert!(post_path("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"a"}],"max_tokens":4,"stream":true,"tensvode_isolation_domain":"tenant-alpha"}"#).starts_with("HTTP/1.1 200 OK"));
    // Req 2: non-streaming tenant-beta -> MUST have distinct domain_id!
    assert!(post_path("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"a"}],"max_tokens":4,"tensvode_isolation_domain":"tenant-beta"}"#).starts_with("HTTP/1.1 200 OK"));
    // Req 3: /v1/completions default domain -> domain_id == Some(0), non-empty digest!
    assert!(
        post_path("/v1/completions", r#"{"prompt":"hello","max_tokens":4}"#)
            .starts_with("HTTP/1.1 200 OK")
    );

    // Hot-swap compose overlay to head_v2 (generation 0 -> 1).
    let stage_resp = post_path(
        "/v1/tensvode/compose/stage",
        &format!(
            r#"{{"bundle_dir":"{}","snapshot_id":"snap-v2"}}"#,
            head_dir.display()
        ),
    );
    assert!(
        stage_resp.starts_with("HTTP/1.1 200 OK"),
        "stage failed: {stage_resp}"
    );
    let (_, stage_json) = stage_resp.split_once("\r\n\r\n").unwrap();
    let tok = parse_json(stage_json)
        .unwrap()
        .get("stage_token")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    let act_resp = post_path(
        "/v1/tensvode/compose/activate",
        &format!(
            r#"{{"expected_generation":0,"stage_token":"{tok}","payload_digest":"{head_sha}"}}"#
        ),
    );
    assert!(
        act_resp.starts_with("HTTP/1.1 200 OK"),
        "activate failed: {act_resp}"
    );

    // Req 4: tenant-alpha AFTER hot-swap -> same domain_id, DISTINCT cache_context_digest!
    assert!(post_path("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"a"}],"max_tokens":4,"tensvode_isolation_domain":"tenant-alpha"}"#).starts_with("HTTP/1.1 200 OK"));

    // Rollback to base-g0.
    let rb_resp = post_path(
        "/v1/tensvode/compose/rollback",
        &format!(
            r#"{{"expected_generation":1,"target_digest":"{base_overlay_sha}","reason":"tv26_rb"}}"#
        ),
    );
    assert!(
        rb_resp.starts_with("HTTP/1.1 200 OK"),
        "rollback failed: {rb_resp}"
    );

    // Req 5: /v1/responses tenant-alpha AFTER rollback -> restores original cache_context_digest!
    assert!(
        post_path(
            "/v1/responses",
            r#"{"input":"a","max_output_tokens":4,"tensvode_isolation_domain":"tenant-alpha"}"#
        )
        .starts_with("HTTP/1.1 200 OK")
    );
    assert_eq!(srv.join().unwrap(), 9);

    let recs = observed.lock().unwrap();
    assert_eq!(recs.len(), 6);
    for (i, (opt_dom, opt_ctx, arg_dom)) in recs.iter().enumerate() {
        assert_eq!(
            *opt_dom,
            Some(*arg_dom),
            "req {i} must propagate exact domain_id into options"
        );
        assert!(
            opt_ctx.as_deref().is_some_and(|c| c.len() == 64),
            "req {i} must propagate 64-hex cache_context_digest"
        );
    }
    // Streaming & non-streaming in same domain/snapshot share identical isolation tuple.
    assert_eq!(recs[0], recs[1]);
    // Different domains pass distinct isolation_domain_id.
    assert_ne!(recs[0].0, recs[2].0);
    assert_eq!(recs[3].0, Some(0));
    assert_ne!(recs[0].0, recs[3].0);
    // Hot-swap snapshot changes cache_context_digest even for the same domain!
    assert_eq!(recs[0].0, recs[4].0);
    assert_ne!(recs[0].1, recs[4].1);
    // Rollback deterministically restores base cache_context_digest!
    assert_eq!(recs[0].0, recs[5].0);
    assert_eq!(recs[0].1, recs[5].1);

    let _ = std::fs::remove_dir_all(&base_dir);
}

#[test]
#[allow(clippy::expect_used)]
fn embeddings_fail_closed_501_for_non_embedding_backends_and_200_for_tier0() {
    use std::path::PathBuf;
    use std::process::Command;

    // 1. Real DS4.1 backend without an embedding pooling path MUST fail closed with HTTP 501
    //    and CoreError::Unsupported — never HTTP 200 synthetic hash vectors.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let gen_script = repo_root.join("cases/ds41/generate_synthetic_ds41.py");
    let ds_dir = std::env::temp_dir().join(format!("tv_emb_ds41_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ds_dir);
    let status = Command::new("python3")
        .arg(&gen_script)
        .arg("--out")
        .arg(&ds_dir)
        .arg("--seed")
        .arg("4107")
        .status()
        .expect("launch generate_synthetic_ds41.py");
    assert!(status.success(), "generate_synthetic_ds41.py failed");

    let ds_engine = tensvode_engine_sdk::Ds41RealEngine::open_hf_dir(&ds_dir).unwrap();
    let ds_backend = ServeBackend::Ds41(Arc::new(ds_engine));
    let err = ext::embed_text_for_backend(&ds_backend, "hello", 1).unwrap_err();
    assert!(
        matches!(err, tensvode_core_error::CoreError::Unsupported(_)),
        "DS41 /v1/embeddings must return CoreError::Unsupported, got {err:?}"
    );

    let ds_state = Arc::new(ServerState::new_state(
        "ds41-no-embed".into(),
        None,
        ds_backend,
        tensvode_engine_sdk::compute_model_identity_receipt(
            None,
            "ds41-no-embed",
            "cpu-ds41",
            None,
            None,
        )
        .unwrap(),
        ext::PdRuntimeTracker::disabled(),
    ));
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&ds_state);
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(1)).unwrap());
    let req_body = r#"{"model":"ds41-no-embed","input":"hello world"}"#;
    let resp = send_http(
        addr,
        &format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            req_body.len(),
            req_body
        ),
    );
    assert_eq!(srv.join().unwrap(), 1);
    assert!(
        resp.starts_with("HTTP/1.1 501 Not Implemented"),
        "POST /v1/embeddings on DS41 must fail closed with HTTP 501, got: {resp}"
    );
    assert!(
        resp.contains("unsupported_operation"),
        "HTTP 501 body must advertise unsupported_operation, got: {resp}"
    );
    let _ = std::fs::remove_dir_all(&ds_dir);

    // 2. Positive control: Tier0 engine with real embed() path still returns HTTP 200 OK.
    let tier0 = ServeBackend::Tier0(Box::new(tensvode_engine_sdk::create_tier0_engine()));
    let (vec, toks) = ext::embed_text_for_backend(&tier0, "hello", 2).unwrap();
    assert!(!vec.is_empty() && toks > 0);
}
