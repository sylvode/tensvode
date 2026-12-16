//! Unit and live loopback HTTP/SSE tests for `voice` serving requirements:
//! 1. `tv serve --alias <name>` identity across `/v1/models`, `/health`, and receipt.
//! 2. Official Google Gemma 4 canonical chat template (`enable_thinking` default `false`),
//!    `<|channel>thought\n...<channel|>` reasoning extraction, and `<turn|>` stop handling.
//! 3. Dual-prefix exact rendered system-prompt hint plumbing (`zh->en` + `en->zh`).
//! 4. Immediate (<50ms) SSE client-disconnect cancellation and `ContinuousBatchScheduler`
//!    slot/KV release across `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
//!    and `Tier0` `CancellationToken`.
#![allow(clippy::unwrap_used)]

use super::*;
use continuous_batch::{
    CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig, ContinuousBatchScheduler,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::thread;
use tensvode_engine_core::CancellationToken;

fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

fn post_http(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
    let raw = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    send_http(addr, &raw)
}

fn get_json(addr: std::net::SocketAddr, path: &str) -> JsonValue {
    let resp = send_http(
        addr,
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
    );
    assert!(
        resp.starts_with("HTTP/1.1 200 OK"),
        "GET {path} failed: {resp}"
    );
    let (_, body) = resp.split_once("\r\n\r\n").unwrap();
    parse_json(body).unwrap()
}

fn make_scheduler(max_slots: usize) -> Arc<ContinuousBatchScheduler> {
    Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: max_slots,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: CONTEXT_BASELINE_TOKENS_1M,
        max_queue_depth: 4,
        enable_preemption: false,
        supports_cooperative_preemption: false,
    }))
}

#[test]
fn voice_alias_overrides_models_health_and_identity_receipt() {
    let opts = ServeRuntimeOptions {
        alias: Some("  gemma-4-e4b-voice  ".to_string()),
        ..ServeRuntimeOptions::default()
    };
    let (model_id, backend, receipt) =
        identity::load_serve_backend_and_receipt(None, &opts).unwrap();
    assert_eq!(model_id, "gemma-4-e4b-voice");
    assert_eq!(receipt.model_id, "gemma-4-e4b-voice");

    // Whitespace-only alias falls back to default tier0 model ID.
    let blank_opts = ServeRuntimeOptions {
        alias: Some("   ".to_string()),
        ..ServeRuntimeOptions::default()
    };
    let (fallback_id, _, fallback_receipt) =
        identity::load_serve_backend_and_receipt(None, &blank_opts).unwrap();
    assert_eq!(fallback_id, "tensvode-tier0");
    assert_eq!(fallback_receipt.model_id, "tensvode-tier0");

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(ServerState::new_state(
        model_id,
        None,
        backend,
        receipt,
        ext::PdRuntimeTracker::disabled(),
    ));
    let srv_state = Arc::clone(&state);
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(2)).unwrap());

    let models = get_json(addr, "/v1/models");
    let data0 = &models.get("data").and_then(JsonValue::as_array).unwrap()[0];
    assert_eq!(
        data0.get("id").and_then(JsonValue::as_str),
        Some("gemma-4-e4b-voice")
    );
    assert_eq!(
        data0.get("model_id").and_then(JsonValue::as_str),
        Some("gemma-4-e4b-voice")
    );
    assert_eq!(
        data0
            .get("tensvode_receipt")
            .and_then(|r| r.get("model_id"))
            .and_then(JsonValue::as_str),
        Some("gemma-4-e4b-voice")
    );

    let health = get_json(addr, "/health");
    assert_eq!(
        health.get("model").and_then(JsonValue::as_str),
        Some("gemma-4-e4b-voice")
    );
    assert_eq!(
        health.get("model_id").and_then(JsonValue::as_str),
        Some("gemma-4-e4b-voice")
    );
    assert_eq!(
        health
            .get("receipt")
            .and_then(|r| r.get("model_id"))
            .and_then(JsonValue::as_str),
        Some("gemma-4-e4b-voice")
    );

    assert_eq!(srv.join().unwrap(), 2);
}

#[test]
fn voice_gemma4_canonical_chat_template_and_shared_prefix_match_spec() {
    assert!(is_gemma4_model_id_or_hint("gemma-4-E4B_q4_0-it.gguf"));
    assert!(is_gemma4_model_id_or_hint("google/gemma-4-e4b-it"));
    assert!(is_gemma4_model_id_or_hint("voice-gemma4"));
    assert!(is_gemma4_model_id_or_hint("gemma_4_e4b"));
    assert!(!is_gemma4_model_id_or_hint("gemma-3-4b"));
    assert!(!is_gemma4_model_id_or_hint("qwen4-35b-a3b"));
    assert!(!is_gemma4_model_id_or_hint("inkling2-mini"));

    let msgs = vec![
        ChatMessage {
            role: "system".into(),
            content: "  Translate Chinese to natural English.  ".into(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".into(),
            content: " \u{4f60}\u{597d} ".into(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "assistant".into(),
            content: " Hello ".into(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".into(),
            content: "\u{8c22}\u{8c22}".into(),
            name: None,
            tool_calls: Vec::new(),
        },
    ];

    // Default enable_thinking (None) equals Some(false) and omits <|think|>.
    let rendered_default = render_gemma4_chat_prompt(&msgs, &[], None);
    let rendered_false = render_gemma4_chat_prompt(&msgs, &[], Some(false));
    assert_eq!(rendered_default, rendered_false);
    let expected_false = concat!(
        "<|turn>system\nTranslate Chinese to natural English.<turn|>\n",
        "<|turn>user\n\u{4f60}\u{597d}<turn|>\n",
        "<|turn>model\nHello<turn|>\n",
        "<|turn>user\n\u{8c22}\u{8c22}<turn|>\n",
        "<|turn>model\n",
    );
    assert_eq!(rendered_false, expected_false);
    let prefix_false = extract_gemma4_shared_prefix(&msgs, &[], Some(false));
    assert_eq!(
        prefix_false,
        "<|turn>system\nTranslate Chinese to natural English.<turn|>\n"
    );
    assert!(rendered_false.starts_with(&prefix_false));

    // enable_thinking=true prepends <|think|>\n inside the system turn.
    let rendered_think = render_gemma4_chat_prompt(&msgs, &[], Some(true));
    let prefix_think = extract_gemma4_shared_prefix(&msgs, &[], Some(true));
    assert_eq!(
        prefix_think,
        "<|turn>system\n<|think|>\nTranslate Chinese to natural English.<turn|>\n"
    );
    assert!(rendered_think.starts_with(&prefix_think));
    assert!(rendered_think.ends_with("<|turn>model\n"));

    // developer role at index 0 also maps to the system turn.
    let dev_msgs = vec![
        ChatMessage {
            role: "developer".into(),
            content: "Be concise.".into(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
            name: None,
            tool_calls: Vec::new(),
        },
    ];
    assert_eq!(
        render_gemma4_chat_prompt(&dev_msgs, &[], None),
        "<|turn>system\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
    );

    // No system message + enable_thinking=None emits no system turn.
    let user_only = vec![ChatMessage {
        role: "user".into(),
        content: "Ping".into(),
        name: None,
        tool_calls: Vec::new(),
    }];
    assert_eq!(extract_gemma4_shared_prefix(&user_only, &[], None), "");
    assert_eq!(
        render_gemma4_chat_prompt(&user_only, &[], None),
        "<|turn>user\nPing<turn|>\n<|turn>model\n"
    );
    assert_eq!(
        render_gemma4_chat_prompt(&user_only, &[], Some(true)),
        "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nPing<turn|>\n<|turn>model\n"
    );

    // Tool declarations are included cleanly before <turn|>\n and shared prefix matches.
    let tool = parse_json(
        r#"{"type":"function","function":{"name":"lookup_term","description":"Lookup term","parameters":{"type":"object","properties":{"word":{"type":"string"}}}}}"#,
    )
    .unwrap();
    let with_tools = render_gemma4_chat_prompt(&dev_msgs, std::slice::from_ref(&tool), Some(false));
    let prefix_tools =
        extract_gemma4_shared_prefix(&dev_msgs, std::slice::from_ref(&tool), Some(false));
    assert!(with_tools.starts_with(&prefix_tools));
    assert!(prefix_tools.contains("<|tool>declaration:lookup_term{"));
    assert!(prefix_tools.ends_with("<turn|>\n"));
}

#[test]
fn voice_gemma4_channel_thought_and_turn_stop_parse_for_json_and_live_sse() {
    // 1. Non-streaming parse_assistant_output: thought + content + <turn|> stop.
    let raw = "<|channel>thought\nMap idiom directly.<channel|>Good morning!<turn|>trailing";
    let parsed = parse_assistant_output(raw, &[], false, "length");
    assert_eq!(parsed.content, "Good morning!");
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Map idiom directly.")
    );
    assert_eq!(parsed.finish_reason, "stop");

    // Empty thought block (typical when enable_thinking=false) is stripped completely.
    let empty_thought = "<|channel>thought\n<channel|>See you tomorrow.<turn|>";
    let parsed_empty = parse_assistant_output(empty_thought, &[], false, "stop");
    assert_eq!(parsed_empty.content, "See you tomorrow.");
    assert_eq!(parsed_empty.reasoning_content, None);
    assert_eq!(parsed_empty.finish_reason, "stop");

    // 2. Streaming LiveSseEmitter with tags split across token boundaries.
    let mut out: Vec<u8> = Vec::new();
    let mut emitter = LiveSseEmitter {
        stream: &mut out,
        completion_id: "chatcmpl-g4-1",
        created: 1_700_000_000,
        model_id: "gemma-4-e4b",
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
    let chunks = [
        "<|chan",
        "nel>thought",
        "\nCheck ",
        "tone.<chan",
        "nel|>Hello ",
        "there!<tu",
        "rn|>",
    ];
    let full: String = chunks.iter().copied().collect();
    for c in chunks {
        emitter.push_delta(c).unwrap();
    }
    let parsed_stream = parse_assistant_output(&full, &[], false, "stop");
    let metrics = BackendGenerateOutput {
        text: full,
        prompt_tokens: 24,
        completion_tokens: 10,
        restored_prefix: 18,
        finish_reason: "stop",
        ttft_ms: 4.0,
        itl_ms: 1.0,
        decode_tok_s: 200.0,
    };
    emitter.finish(&parsed_stream, &metrics);
    let sse = String::from_utf8(out).unwrap();

    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    for line in sse.lines() {
        let Some(payload) = line.strip_prefix("data: ").filter(|&p| p != "[DONE]") else {
            continue;
        };
        let val = parse_json(payload).unwrap();
        let delta = val.get("choices").and_then(JsonValue::as_array).unwrap()[0]
            .get("delta")
            .unwrap();
        if let Some(r) = delta.get("reasoning_content").and_then(JsonValue::as_str) {
            reasoning_acc.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(JsonValue::as_str) {
            content_acc.push_str(c);
        }
    }
    assert_eq!(reasoning_acc, "Check tone.");
    assert_eq!(content_acc, "Hello there!");
    assert!(!sse.contains("<|channel>thought"));
    assert!(!sse.contains("<channel|>"));
    assert!(!sse.contains("<turn|>"));

    // 3. Streaming empty thought emits zero reasoning_content chunks.
    let mut out_empty: Vec<u8> = Vec::new();
    let mut emitter_empty = LiveSseEmitter {
        stream: &mut out_empty,
        completion_id: "chatcmpl-g4-2",
        created: 1_700_000_000,
        model_id: "gemma-4-e4b",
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
    for c in ["<|channel>thought\n", "<channel|>", "Clean output.<turn|>"] {
        emitter_empty.push_delta(c).unwrap();
    }
    let parsed_e = parse_assistant_output(
        "<|channel>thought\n<channel|>Clean output.<turn|>",
        &[],
        false,
        "stop",
    );
    emitter_empty.finish(&parsed_e, &metrics);
    let sse_empty = String::from_utf8(out_empty).unwrap();
    assert!(!sse_empty.contains("\"reasoning_content\""));
    assert!(sse_empty.contains("\"content\":\"Clean output.\""));
}

#[test]
fn voice_dual_prefix_shared_system_prompt_hints_plumb_both_directions() {
    type CapturedHintRow = (String, Option<String>, Vec<String>);
    let seen: Arc<Mutex<Vec<CapturedHintRow>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen);

    let state = Arc::new(
        ServerState::new_state(
            "gemma-4-e4b".to_string(),
            None,
            ServeBackend::MockWithOpts(Box::new(move |prompt, opts, _domain| {
                seen_c.lock().unwrap().push((
                    prompt.to_string(),
                    opts.shared_prefix_hint.clone(),
                    opts.stop_sequences.clone(),
                ));
                Ok(BackendGenerateOutput {
                    text: "<|channel>thought\n<channel|>OK<turn|>".to_string(),
                    prompt_tokens: 32,
                    completion_tokens: 2,
                    restored_prefix: 24,
                    finish_reason: "stop",
                    ttft_ms: 2.0,
                    itl_ms: 0.5,
                    decode_tok_s: 200.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "gemma-4-e4b",
                "mock-gemma4",
                None,
                None,
            )
            .unwrap(),
            ext::PdRuntimeTracker::disabled(),
        )
        .with_batch_scheduler(make_scheduler(4)),
    );

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&state);
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(4)).unwrap());

    let outgoing_sys = "You are a real-time outgoing interpreter translating zh->en concisely.";
    let incoming_sys = "You are a real-time incoming interpreter translating en->zh concisely.";

    let req_out = format!(
        r#"{{"model":"gemma-4-e4b","messages":[{{"role":"system","content":"{outgoing_sys}"}},{{"role":"user","content":"Hello from zh"}}],"max_tokens":16,"enable_thinking":false}}"#
    );
    let req_in = format!(
        r#"{{"model":"gemma-4-e4b","messages":[{{"role":"system","content":"{incoming_sys}"}},{{"role":"user","content":"Hello from en"}}],"max_tokens":16,"enable_thinking":false}}"#
    );
    let req_out_stream = format!(
        r#"{{"model":"gemma-4-e4b","messages":[{{"role":"system","content":"{outgoing_sys}"}},{{"role":"user","content":"Second outgoing turn"}}],"max_tokens":16,"stream":true}}"#
    );
    let req_in_resp = format!(
        r#"{{"model":"gemma-4-e4b","instructions":"{incoming_sys}","input":"Second incoming turn","max_output_tokens":16}}"#
    );

    let r1 = post_http(addr, "/v1/chat/completions", &req_out);
    assert!(r1.starts_with("HTTP/1.1 200 OK"), "r1 failed: {r1}");
    assert!(r1.contains("\"content\":\"OK\""));
    assert!(!r1.contains("<turn|>"));

    let r2 = post_http(addr, "/v1/chat/completions", &req_in);
    assert!(r2.starts_with("HTTP/1.1 200 OK"), "r2 failed: {r2}");

    let r3 = post_http(addr, "/v1/chat/completions", &req_out_stream);
    assert!(r3.starts_with("HTTP/1.1 200 OK"), "r3 failed: {r3}");
    assert!(r3.contains("data: [DONE]"));

    let r4 = post_http(addr, "/v1/responses", &req_in_resp);
    assert!(r4.starts_with("HTTP/1.1 200 OK"), "r4 failed: {r4}");

    assert_eq!(srv.join().unwrap(), 4);

    let captured = seen.lock().unwrap();
    assert_eq!(captured.len(), 4);
    let expected_out_prefix = format!("<|turn>system\n{outgoing_sys}<turn|>\n");
    let expected_in_prefix = format!("<|turn>system\n{incoming_sys}<turn|>\n");

    assert_eq!(captured[0].1.as_deref(), Some(expected_out_prefix.as_str()));
    assert!(captured[0].0.starts_with(&expected_out_prefix));
    assert!(captured[0].2.iter().any(|s| s == "<turn|>"));

    assert_eq!(captured[1].1.as_deref(), Some(expected_in_prefix.as_str()));
    assert!(captured[1].0.starts_with(&expected_in_prefix));
    assert!(captured[1].2.iter().any(|s| s == "<turn|>"));

    assert_eq!(captured[2].1.as_deref(), Some(expected_out_prefix.as_str()));
    assert!(captured[2].0.starts_with(&expected_out_prefix));

    assert_eq!(captured[3].1.as_deref(), Some(expected_in_prefix.as_str()));
    assert!(captured[3].0.starts_with(&expected_in_prefix));
    assert!(captured[3].2.iter().any(|s| s == "<turn|>"));
}

#[test]
fn voice_sse_disconnect_watcher_detects_peer_close_under_50ms() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let client = TcpStream::connect(addr).unwrap();
    let (server, _) = listener.accept().unwrap();

    let watcher = serve_voice_ext::SseDisconnectWatcher::watch(&server);
    let cancel_flag = watcher.cancel_flag();
    let cancel_tok = watcher.cancel_token();
    thread::sleep(Duration::from_millis(15));
    assert!(!cancel_flag.load(Ordering::Acquire));
    assert!(!cancel_tok.is_cancelled());

    let t_drop = Instant::now();
    drop(client);
    while !cancel_flag.load(Ordering::Acquire) {
        assert!(
            t_drop.elapsed() < Duration::from_millis(50),
            "SseDisconnectWatcher took too long to detect peer FIN: {:?}",
            t_drop.elapsed()
        );
        thread::sleep(Duration::from_millis(1));
    }
    let detect_ms = t_drop.elapsed().as_secs_f64() * 1000.0;
    assert!(
        detect_ms < 50.0,
        "expected disconnect detection < 50ms, got {detect_ms:.2}ms"
    );
    assert!(cancel_tok.is_cancelled());
    drop(watcher);
}

#[test]
fn voice_live_sse_barge_in_aborts_chat_prefill_decode_and_releases_slot_under_50ms() {
    let scheduler = make_scheduler(1);
    let sched_obs = Arc::clone(&scheduler);
    let aborted_count = Arc::new(AtomicUsize::new(0));
    let aborted_c = Arc::clone(&aborted_count);
    let entered_prefill = Arc::new(AtomicBool::new(false));
    let entered_prefill_c = Arc::clone(&entered_prefill);

    let state = Arc::new(
        ServerState::new_state(
            "gemma-4-e4b".to_string(),
            None,
            ServeBackend::MockStreaming(Box::new(move |prompt, opts, _domain, mut on_delta| {
                if prompt.contains("BARGE_IN_PREFILL") {
                    entered_prefill_c.store(true, Ordering::Release);
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_secs(3) {
                        if opts.is_cancelled() {
                            aborted_c.fetch_add(1, Ordering::AcqRel);
                            return Err(CoreError::Cancelled("aborted during prefill"));
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                    return Err(CoreError::IoError("prefill cancel timeout".into()));
                }
                if prompt.contains("BARGE_IN_DECODE") {
                    if let Some(cb) = on_delta.as_deref_mut() {
                        if let Err(e) = cb("First ") {
                            if matches!(e, CoreError::Cancelled(_)) {
                                aborted_c.fetch_add(1, Ordering::AcqRel);
                            }
                            return Err(e);
                        }
                    }
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_secs(3) {
                        if opts.is_cancelled() {
                            aborted_c.fetch_add(1, Ordering::AcqRel);
                            return Err(CoreError::Cancelled("aborted during decode"));
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                    return Err(CoreError::IoError("decode cancel timeout".into()));
                }
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb("Recovered!<turn|>")?;
                }
                Ok(BackendGenerateOutput {
                    text: "Recovered!<turn|>".to_string(),
                    prompt_tokens: 16,
                    completion_tokens: 2,
                    restored_prefix: 8,
                    finish_reason: "stop",
                    ttft_ms: 1.0,
                    itl_ms: 0.5,
                    decode_tok_s: 200.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "gemma-4-e4b",
                "mock-gemma4",
                None,
                None,
            )
            .unwrap(),
            ext::PdRuntimeTracker::disabled(),
        )
        .with_batch_scheduler(scheduler),
    );

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&state);
    // 1 prefill barge-in + 1 decode barge-in + 1 /v1/completions barge-in + 1 /v1/responses barge-in + 1 recovery = 5
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(5)).unwrap());

    // 1. Barge-in during PREFILL on /v1/chat/completions (stream=true).
    {
        let body = r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"BARGE_IN_PREFILL"}],"max_tokens":64,"stream":true}"#;
        let mut client = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut buf = [0_u8; 256];
        let n = client.read(&mut buf).unwrap();
        assert!(n > 0);
        while !entered_prefill.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(1));
        }
        let t_drop = Instant::now();
        drop(client);
        while sched_obs.snapshot().active_slots > 0 || sched_obs.snapshot().aborted_requests < 1 {
            assert!(
                t_drop.elapsed() < Duration::from_millis(50),
                "prefill barge-in slot release exceeded 50ms: {:?} snap={:?}",
                t_drop.elapsed(),
                sched_obs.snapshot()
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    // 2. Barge-in mid-DECODE on /v1/chat/completions (stream=true).
    {
        let body = r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"BARGE_IN_DECODE"}],"max_tokens":64,"stream":true}"#;
        let mut client = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut acc = String::new();
        let mut buf = [0_u8; 512];
        while !acc.contains("First ") {
            let n = client.read(&mut buf).unwrap();
            assert!(n > 0, "unexpected EOF before first token: {acc}");
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let t_drop = Instant::now();
        drop(client);
        while sched_obs.snapshot().active_slots > 0 || sched_obs.snapshot().aborted_requests < 2 {
            assert!(
                t_drop.elapsed() < Duration::from_millis(50),
                "decode barge-in slot release exceeded 50ms: {:?}",
                t_drop.elapsed()
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    // 3. Barge-in mid-DECODE on /v1/completions (stream=true).
    {
        let body =
            r#"{"model":"gemma-4-e4b","prompt":"BARGE_IN_DECODE","max_tokens":64,"stream":true}"#;
        let mut client = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut acc = String::new();
        let mut buf = [0_u8; 512];
        while !acc.contains("First ") {
            let n = client.read(&mut buf).unwrap();
            assert!(n > 0);
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let t_drop = Instant::now();
        drop(client);
        while sched_obs.snapshot().active_slots > 0 || sched_obs.snapshot().aborted_requests < 3 {
            assert!(
                t_drop.elapsed() < Duration::from_millis(50),
                "completions barge-in slot release exceeded 50ms: {:?}",
                t_drop.elapsed()
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    // 4. Barge-in mid-DECODE on /v1/responses (stream=true).
    {
        let body = r#"{"model":"gemma-4-e4b","input":"BARGE_IN_DECODE","max_output_tokens":64,"stream":true}"#;
        let mut client = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut acc = String::new();
        let mut buf = [0_u8; 512];
        while !acc.contains("First ") {
            let n = client.read(&mut buf).unwrap();
            assert!(n > 0);
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let t_drop = Instant::now();
        drop(client);
        while sched_obs.snapshot().active_slots > 0 || sched_obs.snapshot().aborted_requests < 4 {
            assert!(
                t_drop.elapsed() < Duration::from_millis(50),
                "responses barge-in slot release exceeded 50ms: {:?}",
                t_drop.elapsed()
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    // 5. Immediately send a new request to the 1-slot server to prove the slot is free!
    let recovery = post_http(
        addr,
        "/v1/chat/completions",
        r#"{"model":"gemma-4-e4b","messages":[{"role":"user","content":"Follow up"}],"max_tokens":16}"#,
    );
    assert!(
        recovery.starts_with("HTTP/1.1 200 OK"),
        "recovery failed: {recovery}"
    );
    assert!(recovery.contains("\"content\":\"Recovered!\""));

    assert_eq!(srv.join().unwrap(), 5);
    assert_eq!(aborted_count.load(Ordering::Acquire), 4);
    let snap = sched_obs.snapshot();
    assert_eq!(snap.active_slots, 0);
    assert_eq!(snap.active_kv_tokens, 0);
    assert_eq!(snap.aborted_requests, 4);
    assert_eq!(snap.completed_requests, 1);
}

#[test]
fn voice_tier0_cancellation_token_bridge_aborts_immediately() {
    let backend = ServeBackend::Tier0(Box::new(tensvode_engine_sdk::create_tier0_engine()));
    let cancel_flag = Arc::new(AtomicBool::new(true));
    let cancel_tok = CancellationToken::new();
    let hints = serve_voice_ext::ServeExecutionHints {
        shared_prefix_hint: None,
        cancel: Some(Arc::clone(&cancel_flag)),
        cancel_token: Some(cancel_tok.clone()),
    };
    let mut opts = Qwen4GenerateOptions::new(16, 0.0);
    serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut opts, &hints);
    let err = backend
        .generate_with_callback_and_hints(
            "Hello world",
            &[],
            &opts,
            1,
            IsolationDomainId::authorized_public(),
            &hints,
            None,
        )
        .unwrap_err();
    assert!(matches!(err, CoreError::Cancelled(_)));

    // Mid-decode cancellation on first delta flips cancel_flag and cancels token.
    let mid_flag = Arc::new(AtomicBool::new(false));
    let mid_tok = CancellationToken::new();
    let mid_hints = serve_voice_ext::ServeExecutionHints {
        shared_prefix_hint: None,
        cancel: Some(Arc::clone(&mid_flag)),
        cancel_token: Some(mid_tok.clone()),
    };
    let mut mid_opts = Qwen4GenerateOptions::new(32, 0.0);
    serve_voice_ext::apply_execution_hints_to_qwen4_opts(&mut mid_opts, &mid_hints);
    let mut deltas_seen = 0_usize;
    let flag_in_cb = Arc::clone(&mid_flag);
    let mut on_delta = |_delta: &str| -> CoreResult<()> {
        deltas_seen += 1;
        flag_in_cb.store(true, Ordering::Release);
        Ok(())
    };
    let mid_err = backend
        .generate_with_callback_and_hints(
            "ALERT sshd root",
            &[],
            &mid_opts,
            2,
            IsolationDomainId::authorized_public(),
            &mid_hints,
            Some(&mut on_delta),
        )
        .unwrap_err();
    assert!(matches!(mid_err, CoreError::Cancelled(_)));
    assert_eq!(deltas_seen, 1);
    assert!(mid_tok.is_cancelled());
}

#[test]
fn voice_gemma3_and_hunyuan_templates_shared_prefix_and_stop_parsing() {
    let msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: "Translate Chinese to English.".to_string(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
            name: None,
            tool_calls: Vec::new(),
        },
    ];
    let g3_prompt = render_gemma3_chat_prompt(&msgs);
    let g3_prefix = extract_gemma3_shared_prefix(&msgs);
    assert_eq!(
        g3_prompt,
        "<start_of_turn>user\nTranslate Chinese to English.\n\nHello<end_of_turn>\n<start_of_turn>model\n"
    );
    assert_eq!(
        g3_prefix,
        "<start_of_turn>user\nTranslate Chinese to English.\n\n"
    );
    assert!(g3_prompt.starts_with(&g3_prefix));

    let hy_prompt = render_hunyuan_chat_prompt(&msgs);
    let hy_prefix = extract_hunyuan_shared_prefix(&msgs);
    let bos = "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>";
    let sys_end = "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}>";
    let usr = "<\u{FF5C}hy_User\u{FF5C}>";
    let asst = "<\u{FF5C}hy_Assistant\u{FF5C}>";
    let eos = "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>";
    assert_eq!(
        hy_prefix,
        format!("{bos}Translate Chinese to English.{sys_end}")
    );
    assert_eq!(hy_prompt, format!("{hy_prefix}{usr}Hello{asst}"));
    assert!(hy_prompt.starts_with(&hy_prefix));

    let p_g3 = parse_assistant_output("Good morning!<end_of_turn>extra", &[], false, "length");
    assert_eq!(p_g3.content, "Good morning!");
    assert_eq!(p_g3.finish_reason, "stop");

    let p_hy = parse_assistant_output(&format!("Good morning!{eos}extra"), &[], false, "length");
    assert_eq!(p_hy.content, "Good morning!");
    assert_eq!(p_hy.finish_reason, "stop");

    let hy7_prompt = render_hunyuan_extra_chat_prompt(&msgs);
    let hy7_prefix = extract_hunyuan_extra_shared_prefix(&msgs);
    assert_eq!(
        hy7_prefix,
        "<|startoftext|>Translate Chinese to English.<|extra_4|>"
    );
    assert_eq!(
        hy7_prompt,
        "<|startoftext|>Translate Chinese to English.<|extra_4|>Hello<|extra_0|>"
    );
    assert!(hy7_prompt.starts_with(&hy7_prefix));
    let hy7_user_only = render_hunyuan_extra_chat_prompt(&msgs[1..]);
    assert_eq!(hy7_user_only, "<|startoftext|>Hello<|extra_0|>");
    let p_hy7 = parse_assistant_output("Good morning!<|eos|>extra", &[], false, "length");
    assert_eq!(p_hy7.content, "Good morning!");
    assert_eq!(p_hy7.finish_reason, "stop");

    let q3_no_think = render_qwen3_chat_prompt(&msgs, &[], Some(false));
    let q3_think = render_qwen3_chat_prompt(&msgs, &[], Some(true));
    let q3_prefix = extract_qwen3_shared_prefix(&msgs, &[]);
    assert_eq!(
        q3_prefix,
        "<|im_start|>system\nTranslate Chinese to English.<|im_end|>\n"
    );
    assert!(q3_no_think.starts_with(&q3_prefix));
    assert!(q3_no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    assert!(q3_think.ends_with("<|im_start|>assistant\n"));

    let q35_default = serve_voice_ext::render_qwen35_chat_prompt(&msgs, &[], None);
    let q35_no_think = serve_voice_ext::render_qwen35_chat_prompt(&msgs, &[], Some(false));
    let q35_think = serve_voice_ext::render_qwen35_chat_prompt(&msgs, &[], Some(true));
    assert_eq!(q35_default, q35_no_think);
    assert!(q35_no_think.starts_with(&q3_prefix));
    assert!(q35_no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    assert!(q35_think.ends_with("<|im_start|>assistant\n<think>\n"));
}
