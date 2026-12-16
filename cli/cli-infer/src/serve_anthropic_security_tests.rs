//! Integration and unit tests for Anthropic Messages API (`/v1/messages`,
//! `/v1/messages/count_tokens`), HTTP security hardening (DNS-rebinding 403,
//! `--access lan` CSPRNG key generation, constant-time auth 401, strict opt-in CORS),
//! and Prometheus `/metrics` OpenMetrics exposition.
#![allow(clippy::unwrap_used)]

use super::*;
use continuous_batch::{
    CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig, ContinuousBatchScheduler,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::thread;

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

fn make_scheduler(max_slots: usize, kv_budget: usize) -> Arc<ContinuousBatchScheduler> {
    Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: max_slots,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: kv_budget,
        max_queue_depth: 4,
        enable_preemption: false,
        supports_cooperative_preemption: false,
    }))
}

#[test]
fn anthropic_messages_non_streaming_and_count_tokens_and_kv_budget_429() {
    let seen_prefixes: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_prefixes_c = Arc::clone(&seen_prefixes);
    let scheduler = make_scheduler(4, 1024);
    let sched_obs = Arc::clone(&scheduler);

    let state = Arc::new(
        ServerState::new_state(
            "qwen4-35b-a3b".to_string(),
            None,
            ServeBackend::MockWithOpts(Box::new(move |prompt, opts, _domain| {
                seen_prefixes_c
                    .lock()
                    .unwrap()
                    .push(opts.shared_prefix_hint.clone());
                let text = if prompt.contains("CHECK_TOOL") {
                    "<think>Check weather tool</think><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>".to_string()
                } else if prompt.contains("CHECK_STOP") {
                    "Alpha Beta END_MARKER trailing".to_string()
                } else {
                    "Hello from Tensvode Anthropic API!".to_string()
                };
                Ok(BackendGenerateOutput {
                    text,
                    prompt_tokens: prompt.len(),
                    completion_tokens: 9,
                    restored_prefix: 16,
                    finish_reason: "stop",
                    ttft_ms: 3.0,
                    itl_ms: 1.5,
                    decode_tok_s: 320.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "qwen4-35b-a3b",
                "mock-qwen4",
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
    // 1 basic /v1/messages + 1 tool/thinking /v1/messages + 1 stop_seq /v1/messages
    // + 1 /v1/messages/count_tokens + 1 over-budget 429 = 5 requests
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(5)).unwrap());

    // 1. Standard non-streaming Anthropic /v1/messages with system + messages.
    let msg_body = r#"{"model":"qwen4-35b-a3b","system":"Translate concise English.","messages":[{"role":"user","content":"Hi there"}],"max_tokens":32,"temperature":0.0,"top_p":0.95}"#;
    let resp = post_http(addr, "/v1/messages", msg_body);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "unexpected: {resp}");
    assert!(!resp.contains("Access-Control-Allow-Origin"));
    let (_, body_json) = resp.split_once("\r\n\r\n").unwrap();
    let parsed = parse_json(body_json).unwrap();
    assert!(
        parsed
            .get("id")
            .and_then(JsonValue::as_str)
            .is_some_and(|id| id.starts_with("msg_tv_"))
    );
    assert_eq!(
        parsed.get("type").and_then(JsonValue::as_str),
        Some("message")
    );
    assert_eq!(
        parsed.get("role").and_then(JsonValue::as_str),
        Some("assistant")
    );
    assert_eq!(
        parsed.get("model").and_then(JsonValue::as_str),
        Some("qwen4-35b-a3b")
    );
    assert_eq!(
        parsed.get("stop_reason").and_then(JsonValue::as_str),
        Some("end_turn")
    );
    let content = parsed.get("content").and_then(JsonValue::as_array).unwrap();
    assert_eq!(content.len(), 1);
    assert_eq!(
        content[0].get("type").and_then(JsonValue::as_str),
        Some("text")
    );
    assert_eq!(
        content[0].get("text").and_then(JsonValue::as_str),
        Some("Hello from Tensvode Anthropic API!")
    );
    let usage = parsed.get("usage").unwrap();
    assert!(
        usage
            .get("input_tokens")
            .and_then(JsonValue::as_usize)
            .unwrap()
            > 0
    );
    assert_eq!(
        usage.get("output_tokens").and_then(JsonValue::as_usize),
        Some(9)
    );
    assert_eq!(
        usage
            .get("cache_read_input_tokens")
            .and_then(JsonValue::as_usize),
        Some(16)
    );

    // 2. Thinking + tools with system content-block array + dual-prefix hint check.
    let tool_body = r#"{"system":[{"type":"text","text":"Use weather tools."}],"messages":[{"role":"user","content":[{"type":"text","text":"CHECK_TOOL"}]}],"tools":[{"name":"get_weather","description":"Get city weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],"thinking":{"type":"enabled","budget_tokens":64},"max_tokens":32}"#;
    let tool_resp = post_http(addr, "/v1/messages", tool_body);
    assert!(
        tool_resp.starts_with("HTTP/1.1 200 OK"),
        "tool call failed: {tool_resp}"
    );
    let (_, tool_json) = tool_resp.split_once("\r\n\r\n").unwrap();
    let tool_val = parse_json(tool_json).unwrap();
    assert_eq!(
        tool_val.get("stop_reason").and_then(JsonValue::as_str),
        Some("tool_use")
    );
    let tool_blocks = tool_val
        .get("content")
        .and_then(JsonValue::as_array)
        .unwrap();
    assert_eq!(
        tool_blocks[0].get("type").and_then(JsonValue::as_str),
        Some("thinking")
    );
    assert_eq!(
        tool_blocks[0].get("thinking").and_then(JsonValue::as_str),
        Some("Check weather tool")
    );
    assert_eq!(
        tool_blocks[1].get("type").and_then(JsonValue::as_str),
        Some("tool_use")
    );
    assert_eq!(
        tool_blocks[1].get("name").and_then(JsonValue::as_str),
        Some("get_weather")
    );
    assert_eq!(
        tool_blocks[1]
            .get("input")
            .and_then(|v| v.get("city"))
            .and_then(JsonValue::as_str),
        Some("Tokyo")
    );

    // 3. stop_sequences produces stop_reason == "stop_sequence" and exact stop_sequence.
    let stop_body = r#"{"messages":[{"role":"user","content":"CHECK_STOP"}],"stop_sequences":["END_MARKER"],"max_tokens":32}"#;
    let stop_resp = post_http(addr, "/v1/messages", stop_body);
    assert!(stop_resp.starts_with("HTTP/1.1 200 OK"));
    let (_, stop_json) = stop_resp.split_once("\r\n\r\n").unwrap();
    let stop_val = parse_json(stop_json).unwrap();
    assert_eq!(
        stop_val.get("stop_reason").and_then(JsonValue::as_str),
        Some("stop_sequence")
    );
    assert_eq!(
        stop_val.get("stop_sequence").and_then(JsonValue::as_str),
        Some("END_MARKER")
    );
    let stop_blocks = stop_val
        .get("content")
        .and_then(JsonValue::as_array)
        .unwrap();
    assert_eq!(
        stop_blocks[0].get("text").and_then(JsonValue::as_str),
        Some("Alpha Beta")
    );

    // 4. POST /v1/messages/count_tokens returns {"input_tokens": N} matching rendered prompt.
    let count_resp = post_http(addr, "/v1/messages/count_tokens", msg_body);
    assert!(
        count_resp.starts_with("HTTP/1.1 200 OK"),
        "count_tokens failed: {count_resp}"
    );
    let (_, count_json) = count_resp.split_once("\r\n\r\n").unwrap();
    let count_val = parse_json(count_json).unwrap();
    let counted = count_val
        .get("input_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap();
    assert_eq!(
        counted,
        usage
            .get("input_tokens")
            .and_then(JsonValue::as_usize)
            .unwrap()
    );

    // 5. Over-budget KV admission rejects with HTTP 429 + kv_budget_exceeded + 1M baseline.
    let over_body =
        r#"{"messages":[{"role":"user","content":"exceeds budget"}],"max_tokens":2048}"#;
    let over_resp = post_http(addr, "/v1/messages", over_body);
    assert!(
        over_resp.starts_with("HTTP/1.1 429 Too Many Requests"),
        "expected 429, got: {over_resp}"
    );
    assert!(over_resp.contains("kv_budget_exceeded"));
    assert!(over_resp.contains("1048576"));

    assert_eq!(srv.join().unwrap(), 5);

    // Verify dual-prefix shared_prefix_hint was propagated distinctly for the two system prompts.
    let prefixes = seen_prefixes.lock().unwrap();
    assert_eq!(prefixes.len(), 3);
    assert!(
        prefixes[0]
            .as_deref()
            .is_some_and(|p| p.contains("Translate concise English."))
    );
    assert!(
        prefixes[1]
            .as_deref()
            .is_some_and(|p| p.contains("Use weather tools."))
    );
    assert_ne!(prefixes[0], prefixes[1]);

    // Verify exact single settlement and zero leaked slots/KV tokens.
    let snap = sched_obs.snapshot();
    assert_eq!(snap.completed_requests, 3);
    assert_eq!(snap.rejected_requests, 1);
    assert_eq!(snap.aborted_requests, 0);
    assert_eq!(snap.active_slots, 0);
    assert_eq!(snap.active_kv_tokens, 0);
    assert_eq!(snap.total_decode_tokens, 27);
    assert_eq!(snap.prefix_cache_hits, 3);
}

#[test]
fn anthropic_messages_streaming_sse_events_and_disconnect_abort() {
    let scheduler = make_scheduler(1, CONTEXT_BASELINE_TOKENS_1M);
    let sched_obs = Arc::clone(&scheduler);
    let aborted_count = Arc::new(AtomicUsize::new(0));
    let aborted_c = Arc::clone(&aborted_count);

    let state = Arc::new(
        ServerState::new_state(
            "qwen4-35b-a3b".to_string(),
            None,
            ServeBackend::MockStreaming(Box::new(move |prompt, opts, _domain, mut on_delta| {
                if prompt.contains("STREAM_ABORT") {
                    if let Some(cb) = on_delta.as_deref_mut() {
                        cb("First chunk ")?;
                    }
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_secs(3) {
                        if opts.is_cancelled() {
                            aborted_c.fetch_add(1, Ordering::AcqRel);
                            return Err(CoreError::Cancelled("aborted mid-stream"));
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                    return Err(CoreError::IoError("cancel timeout".into()));
                }
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb("Hello ")?;
                    cb("Anthropic!")?;
                }
                Ok(BackendGenerateOutput {
                    text: "Hello Anthropic!".to_string(),
                    prompt_tokens: 40,
                    completion_tokens: 4,
                    restored_prefix: 12,
                    finish_reason: "stop",
                    ttft_ms: 2.0,
                    itl_ms: 1.0,
                    decode_tok_s: 400.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "qwen4-35b-a3b",
                "mock-qwen4",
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
    // 1 complete SSE stream + 1 mid-stream disconnect + 1 recovery stream = 3 requests
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(3)).unwrap());

    // 1. Complete Anthropic SSE streaming event sequence.
    let stream_body = r#"{"model":"qwen4-35b-a3b","system":"Be brief.","messages":[{"role":"user","content":"Greet me"}],"max_tokens":32,"stream":true}"#;
    let sse = post_http(addr, "/v1/messages", stream_body);
    assert!(sse.starts_with("HTTP/1.1 200 OK"), "sse failed: {sse}");
    assert!(sse.contains("Content-Type: text/event-stream"));
    let pos_msg_start = sse.find("event: message_start\n").unwrap();
    let pos_blk_start = sse.find("event: content_block_start\n").unwrap();
    let pos_blk_delta = sse.find("event: content_block_delta\n").unwrap();
    let pos_blk_stop = sse.find("event: content_block_stop\n").unwrap();
    let pos_msg_delta = sse.find("event: message_delta\n").unwrap();
    let pos_msg_stop = sse.find("event: message_stop\n").unwrap();
    assert!(pos_msg_start < pos_blk_start);
    assert!(pos_blk_start < pos_blk_delta);
    assert!(pos_blk_delta < pos_blk_stop);
    assert!(pos_blk_stop < pos_msg_delta);
    assert!(pos_msg_delta < pos_msg_stop);
    assert!(sse.contains("\"type\":\"text_delta\",\"text\":\"Hello \""));
    assert!(sse.contains("\"type\":\"text_delta\",\"text\":\"Anthropic!\""));
    assert!(sse.contains("\"stop_reason\":\"end_turn\""));
    assert!(sse.contains("\"output_tokens\":4"));

    // 2. Mid-stream client disconnect releases 1-slot batch slot in <100ms.
    {
        let abort_body = r#"{"messages":[{"role":"user","content":"STREAM_ABORT"}],"max_tokens":64,"stream":true}"#;
        let mut client = TcpStream::connect(addr).unwrap();
        let raw_req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{abort_body}",
            abort_body.len()
        );
        client.write_all(raw_req.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut acc = String::new();
        let mut buf = [0_u8; 512];
        while !acc.contains("First chunk ") {
            let n = client.read(&mut buf).unwrap();
            assert!(n > 0, "unexpected EOF before first chunk: {acc}");
            acc.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let t_drop = Instant::now();
        drop(client);
        while sched_obs.snapshot().active_slots > 0 || sched_obs.snapshot().aborted_requests < 1 {
            assert!(
                t_drop.elapsed() < Duration::from_millis(100),
                "Anthropic SSE disconnect slot release exceeded 100ms: {:?} snap={:?}",
                t_drop.elapsed(),
                sched_obs.snapshot()
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    // 3. Recovery request proves the single slot is immediately usable again.
    let recovery = post_http(addr, "/v1/messages", stream_body);
    assert!(recovery.starts_with("HTTP/1.1 200 OK"));
    assert!(recovery.contains("event: message_stop\n"));

    assert_eq!(srv.join().unwrap(), 3);
    assert_eq!(aborted_count.load(Ordering::Acquire), 1);
    let snap = sched_obs.snapshot();
    assert_eq!(snap.active_slots, 0);
    assert_eq!(snap.active_kv_tokens, 0);
    assert_eq!(snap.aborted_requests, 1);
    assert_eq!(snap.completed_requests, 2);
}

#[test]
fn security_dns_rebinding_403_constant_time_auth_401_opt_in_cors_and_metrics() {
    // 1. Constant-time comparison correctness.
    assert!(constant_time_eq(
        b"tvk_0123456789abcdef",
        b"tvk_0123456789abcdef"
    ));
    assert!(!constant_time_eq(
        b"tvk_0123456789abcdef",
        b"tvk_0123456789abcdee"
    ));
    assert!(!constant_time_eq(b"tvk_short", b"tvk_much_longer_secret"));

    // 2. `--access lan` defaults to 0.0.0.0 and auto-generates a 128-bit `tvk_<32 hex>` key.
    assert_eq!(ServeAccessMode::Local.default_bind_host(), "127.0.0.1");
    assert_eq!(ServeAccessMode::Lan.default_bind_host(), "0.0.0.0");
    let lan_cfg_a = ServeSecurityConfig::from_parts(
        ServeAccessMode::Lan,
        "0.0.0.0",
        Some(8080),
        None,
        None,
        None,
    )
    .unwrap();
    let lan_cfg_b = ServeSecurityConfig::from_parts(
        ServeAccessMode::Lan,
        "0.0.0.0",
        Some(8080),
        None,
        None,
        None,
    )
    .unwrap();
    assert!(lan_cfg_a.api_key_auto_generated);
    let key_a = lan_cfg_a.api_key.as_deref().unwrap();
    let key_b = lan_cfg_b.api_key.as_deref().unwrap();
    assert!(
        key_a.starts_with("tvk_"),
        "expected tvk_ prefix, got {key_a}"
    );
    assert_eq!(key_a.len(), 36);
    assert!(
        key_a[4..]
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    );
    assert_ne!(key_a, key_b);
    assert!(lan_cfg_a.cors_origin.is_none());

    // 3. Default server has NO wildcard CORS header and blocks spoofed Host with 403.
    let default_state = Arc::new(ServerState::new_state(
        "tensvode-tier0".to_string(),
        None,
        ServeBackend::Mock(Box::new(|_, _, _| {
            Ok(BackendGenerateOutput {
                text: "ok".to_string(),
                prompt_tokens: 10,
                completion_tokens: 2,
                restored_prefix: 5,
                finish_reason: "stop",
                ttft_ms: 1.0,
                itl_ms: 0.5,
                decode_tok_s: 200.0,
            })
        })),
        tensvode_engine_sdk::compute_model_identity_receipt(
            None,
            "tensvode-tier0",
            "mock-tier0",
            None,
            None,
        )
        .unwrap(),
        ext::PdRuntimeTracker::disabled(),
    ));
    let l1 = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr1 = l1.local_addr().unwrap();
    let st1 = Arc::clone(&default_state);
    let srv1 = thread::spawn(move || serve_on_listener(&l1, st1, Some(5)).unwrap());

    // Spoofed Host -> 403 dns_rebinding_blocked
    let rebind = send_http(
        addr1,
        "GET /health HTTP/1.1\r\nHost: evil.example.com\r\nOrigin: https://evil.example.com\r\n\r\n",
    );
    assert!(
        rebind.starts_with("HTTP/1.1 403 Forbidden"),
        "expected 403 for spoofed Host, got: {rebind}"
    );
    assert!(rebind.contains("dns_rebinding_blocked"));
    assert!(!rebind.contains("Access-Control-Allow-Origin"));

    // Duplicate Host header smuggling -> 403 dns_rebinding_blocked
    let dup_host = send_http(
        addr1,
        "GET /health HTTP/1.1\r\nHost: evil.example.com\r\nHost: localhost\r\n\r\n",
    );
    assert!(dup_host.starts_with("HTTP/1.1 403 Forbidden"));
    assert!(dup_host.contains("dns_rebinding_blocked"));

    // Standard loopback with port + Origin header -> 200 OK, NO CORS header by default
    let ok_default = send_http(
        addr1,
        &format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: https://app.example.com\r\n\r\n",
            addr1.port()
        ),
    );
    assert!(ok_default.starts_with("HTTP/1.1 200 OK"));
    assert!(!ok_default.contains("Access-Control-Allow-Origin"));

    // Raw HTTP/1.0 without Host header succeeds for backward compatibility.
    let http10 = send_http(addr1, "GET /health HTTP/1.0\r\n\r\n");
    assert!(http10.starts_with("HTTP/1.1 200 OK"));

    // OPTIONS preflight with default config emits NO Access-Control-Allow-Origin.
    let opt_default = send_http(
        addr1,
        "OPTIONS /v1/messages HTTP/1.1\r\nHost: [::1]:8080\r\nOrigin: https://app.example.com\r\n\r\n",
    );
    assert!(opt_default.starts_with("HTTP/1.1 204 No Content"));
    assert!(!opt_default.contains("Access-Control-Allow-Origin"));
    assert_eq!(srv1.join().unwrap(), 5);

    // 4. Hardened server with LAN auto-generated API key + strict opt-in `--cors-origin`.
    let l2 = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr2 = l2.local_addr().unwrap();
    let sec2 = Arc::new(
        ServeSecurityConfig::from_parts(
            ServeAccessMode::Lan,
            "0.0.0.0",
            Some(addr2.port()),
            None,
            None,
            Some("https://console.tensvode.local"),
        )
        .unwrap(),
    );
    let active_key = sec2.api_key.clone().unwrap();
    assert!(active_key.starts_with("tvk_"));
    let st2 = Arc::clone(&default_state);
    let srv2 =
        thread::spawn(move || serve_on_listener_with_security(&l2, st2, sec2, Some(10)).unwrap());

    // 4a. Spoofed Host still blocked in LAN mode with 403.
    let lan_rebind = send_http(
        addr2,
        &format!(
            "GET /v1/models HTTP/1.1\r\nHost: attacker.local\r\nAuthorization: Bearer {active_key}\r\n\r\n"
        ),
    );
    assert!(lan_rebind.starts_with("HTTP/1.1 403 Forbidden"));
    assert!(lan_rebind.contains("dns_rebinding_blocked"));

    // 4b. GET /health allowed unauthenticated; matching CORS origin emitted.
    let health_cors = send_http(
        addr2,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://console.tensvode.local\r\n\r\n",
    );
    assert!(health_cors.starts_with("HTTP/1.1 200 OK"));
    assert!(
        health_cors.contains("Access-Control-Allow-Origin: https://console.tensvode.local\r\n")
    );
    assert!(health_cors.contains("Vary: Origin\r\n"));

    // 4c. Non-matching Origin receives NO Access-Control-Allow-Origin header.
    let health_bad_origin = send_http(
        addr2,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://other.example.com\r\n\r\n",
    );
    assert!(health_bad_origin.starts_with("HTTP/1.1 200 OK"));
    assert!(!health_bad_origin.contains("Access-Control-Allow-Origin"));

    // 4d. OPTIONS preflight with matching Origin emits exact opt-in CORS header without auth.
    let opt_match = send_http(
        addr2,
        "OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: https://console.tensvode.local\r\n\r\n",
    );
    assert!(opt_match.starts_with("HTTP/1.1 204 No Content"));
    assert!(opt_match.contains("Access-Control-Allow-Origin: https://console.tensvode.local\r\n"));

    // 4e. Missing API key on /v1/models and /metrics -> 401 Unauthorized.
    let unauth_models = send_http(addr2, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(unauth_models.starts_with("HTTP/1.1 401 Unauthorized"));
    assert!(unauth_models.contains("authentication_error"));

    // 4f. Wrong Bearer token -> 401 Unauthorized.
    let bad_bearer = send_http(
        addr2,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tvk_wrong_key\r\n\r\n",
    );
    assert!(bad_bearer.starts_with("HTTP/1.1 401 Unauthorized"));

    // 4g. Wrong x-api-key on /v1/messages -> 401 Unauthorized with Anthropic error envelope.
    let bad_xkey_body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8}"#;
    let bad_xkey = send_http(
        addr2,
        &format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: wrong\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{bad_xkey_body}",
            bad_xkey_body.len()
        ),
    );
    assert!(bad_xkey.starts_with("HTTP/1.1 401 Unauthorized"));
    assert!(bad_xkey.contains("\"type\":\"error\""));
    assert!(bad_xkey.contains("authentication_error"));

    // 4h. Valid Authorization: Bearer <key> succeeds.
    let ok_bearer = send_http(
        addr2,
        &format!(
            "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.25:8080\r\nAuthorization: Bearer {active_key}\r\n\r\n"
        ),
    );
    assert!(
        ok_bearer.starts_with("HTTP/1.1 200 OK"),
        "expected LAN IP + valid Bearer to succeed, got: {ok_bearer}"
    );

    // 4i. Valid x-api-key on POST /v1/messages succeeds and settles tokens.
    let ok_xkey = send_http(
        addr2,
        &format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: {active_key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{bad_xkey_body}",
            bad_xkey_body.len()
        ),
    );
    assert!(
        ok_xkey.starts_with("HTTP/1.1 200 OK"),
        "expected valid x-api-key to succeed, got: {ok_xkey}"
    );
    assert!(ok_xkey.contains("\"type\":\"message\""));

    // 4j. GET /metrics with valid Bearer returns valid OpenMetrics 0.0.4 gauges & counters.
    let metrics = send_http(
        addr2,
        &format!(
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {active_key}\r\n\r\n"
        ),
    );
    assert!(
        metrics.starts_with("HTTP/1.1 200 OK"),
        "metrics failed: {metrics}"
    );
    assert!(metrics.contains("Content-Type: text/plain; version=0.0.4"));
    assert!(metrics.contains("tensvode_uptime_seconds "));
    assert!(metrics.contains("tensvode_requests_completed_total 1\n"));
    assert!(metrics.contains("tensvode_requests_rejected_total 0\n"));
    assert!(metrics.contains("tensvode_requests_aborted_total 0\n"));
    assert!(metrics.contains("tensvode_active_slots 0\n"));
    assert!(metrics.contains("tensvode_active_kv_tokens 0\n"));
    assert!(metrics.contains("tensvode_kv_budget_tokens 1048576\n"));
    assert!(metrics.contains("tensvode_context_baseline_tokens 1048576\n"));
    assert!(metrics.contains("tensvode_prefix_cache_hits_total 1\n"));
    assert!(metrics.contains("tensvode_prefill_tokens_total 10\n"));
    assert!(metrics.contains("tensvode_decode_tokens_total 2\n"));
    // Existing batch metrics remain intact for backward compatibility.
    assert!(metrics.contains("tensvode_batch_context_baseline_tokens 1048576\n"));

    assert_eq!(srv2.join().unwrap(), 10);
}
