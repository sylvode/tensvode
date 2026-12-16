//! Loopback HTTP regression tests for `TV-25` unified KV budget admission,
//! generation reservation, cancel/error refund, and exact single-settlement
//! accounting across `/v1/chat/completions`, `/v1/completions`, and `/v1/responses`
//! (both streaming and non-streaming).
#![allow(clippy::unwrap_used)]

use super::*;
use continuous_batch::{
    CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig, ContinuousBatchScheduler,
};
use std::sync::atomic::AtomicBool;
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

fn get_batch_status(addr: std::net::SocketAddr) -> JsonValue {
    let resp = send_http(
        addr,
        "GET /v1/tensvode/batch/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(
        resp.starts_with("HTTP/1.1 200 OK"),
        "batch status failed: {resp}"
    );
    let (_, body) = resp.split_once("\r\n\r\n").unwrap();
    parse_json(body).unwrap()
}

fn make_tier0_state_with_budget(kv_budget: usize) -> Arc<ServerState> {
    let scheduler = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: 4,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: kv_budget,
        max_queue_depth: 4,
        enable_preemption: false,
        supports_cooperative_preemption: false,
    }));
    Arc::new(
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
    )
}

fn json_usize(v: &JsonValue, key: &str) -> usize {
    v.get(key)
        .and_then(JsonValue::as_usize)
        .unwrap_or(usize::MAX)
}

#[test]
fn tv25_all_three_routes_kv_budget_48_reject_streaming_and_non_streaming() {
    let text = "An independent comparison across the available completion APIs using the same short sentence.";
    assert_eq!(text.len(), 93);

    let state = make_tier0_state_with_budget(48);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&state);
    // 6 POST inference requests (3 routes x {non-stream, stream}) + 1 GET batch/status = 7
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(7)).unwrap());

    let cases: [(&str, String); 6] = [
        (
            "/v1/chat/completions",
            format!(
                r#"{{"messages":[{{"role":"user","content":"{text}"}}],"max_tokens":2,"temperature":0,"enable_thinking":true,"stream":false}}"#
            ),
        ),
        (
            "/v1/chat/completions",
            format!(
                r#"{{"messages":[{{"role":"user","content":"{text}"}}],"max_tokens":2,"temperature":0,"enable_thinking":true,"stream":true}}"#
            ),
        ),
        (
            "/v1/completions",
            format!(r#"{{"prompt":"{text}","max_tokens":2,"temperature":0,"stream":false}}"#),
        ),
        (
            "/v1/completions",
            format!(r#"{{"prompt":"{text}","max_tokens":2,"temperature":0,"stream":true}}"#),
        ),
        (
            "/v1/responses",
            format!(
                r#"{{"input":"{text}","max_output_tokens":2,"temperature":0,"enable_thinking":true,"stream":false}}"#
            ),
        ),
        (
            "/v1/responses",
            format!(
                r#"{{"input":"{text}","max_output_tokens":2,"temperature":0,"enable_thinking":true,"stream":true}}"#
            ),
        ),
    ];

    for (path, body) in &cases {
        let resp = post_http(addr, path, body);
        assert!(
            resp.starts_with("HTTP/1.1 429 Too Many Requests"),
            "expected 429 on {path} under kv_budget=48, got: {resp}"
        );
        assert!(
            resp.contains("kv_budget_exceeded"),
            "expected kv_budget_exceeded on {path}, got: {resp}"
        );
    }

    let status = get_batch_status(addr);
    assert_eq!(srv.join().unwrap(), 7);
    assert_eq!(json_usize(&status, "rejected_requests"), 6);
    assert_eq!(json_usize(&status, "completed_requests"), 0);
    assert_eq!(json_usize(&status, "aborted_requests"), 0);
    assert_eq!(json_usize(&status, "active_slots"), 0);
    assert_eq!(json_usize(&status, "active_kv_tokens"), 0);
    assert_eq!(json_usize(&status, "total_prefill_tokens"), 0);
    assert_eq!(json_usize(&status, "total_decode_tokens"), 0);
}

#[test]
fn tv25_all_three_routes_exact_template_boundaries_and_single_settlement() {
    let text = "An independent comparison across the available completion APIs using the same short sentence.";
    let user_msg = vec![ChatMessage {
        role: "user".to_string(),
        content: text.to_string(),
        name: None,
        tool_calls: Vec::new(),
    }];
    let chat_rendered =
        ext::apply_enable_thinking(render_qwen4_chat_prompt(&user_msg, &[]), Some(true));
    assert_eq!(chat_rendered.len(), 143);
    assert_eq!(text.len(), 93);

    let run_single = |kv_budget: usize, path: &str, body: &str| -> (String, JsonValue) {
        let state = make_tier0_state_with_budget(kv_budget);
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || serve_on_listener(&listener, state, Some(2)).unwrap());
        let resp = post_http(addr, path, body);
        let st = get_batch_status(addr);
        assert_eq!(srv.join().unwrap(), 2);
        (resp, st)
    };

    let route_specs: [(&str, bool, String, usize, usize); 6] = [
        (
            "/v1/chat/completions",
            false,
            format!(
                r#"{{"messages":[{{"role":"user","content":"{text}"}}],"max_tokens":2,"temperature":0,"enable_thinking":true,"stream":false}}"#
            ),
            chat_rendered.len(),
            2,
        ),
        (
            "/v1/chat/completions",
            true,
            format!(
                r#"{{"messages":[{{"role":"user","content":"{text}"}}],"max_tokens":2,"temperature":0,"enable_thinking":true,"stream":true}}"#
            ),
            chat_rendered.len(),
            2,
        ),
        (
            "/v1/completions",
            false,
            format!(r#"{{"prompt":"{text}","max_tokens":2,"temperature":0,"stream":false}}"#),
            text.len(),
            2,
        ),
        (
            "/v1/completions",
            true,
            format!(r#"{{"prompt":"{text}","max_tokens":2,"temperature":0,"stream":true}}"#),
            text.len(),
            2,
        ),
        (
            "/v1/responses",
            false,
            format!(
                r#"{{"input":"{text}","max_output_tokens":2,"temperature":0,"enable_thinking":true,"stream":false}}"#
            ),
            chat_rendered.len(),
            2,
        ),
        (
            "/v1/responses",
            true,
            format!(
                r#"{{"input":"{text}","max_output_tokens":2,"temperature":0,"enable_thinking":true,"stream":true}}"#
            ),
            chat_rendered.len(),
            2,
        ),
    ];

    for (path, is_stream, body, expected_prompt_toks, max_new) in &route_specs {
        let exact_total = expected_prompt_toks + max_new;

        // 1. Exact boundary - 1 MUST reject (HTTP 429) with 0 completions and 0 KV leak.
        let (rej_resp, rej_st) = run_single(exact_total - 1, path, body);
        assert!(
            rej_resp.starts_with("HTTP/1.1 429 Too Many Requests"),
            "expected 429 at budget={} on {path} stream={is_stream}, got: {rej_resp}",
            exact_total - 1
        );
        assert!(rej_resp.contains("kv_budget_exceeded"));
        assert_eq!(json_usize(&rej_st, "rejected_requests"), 1);
        assert_eq!(json_usize(&rej_st, "completed_requests"), 0);
        assert_eq!(json_usize(&rej_st, "active_slots"), 0);
        assert_eq!(json_usize(&rej_st, "active_kv_tokens"), 0);
        assert_eq!(json_usize(&rej_st, "total_prefill_tokens"), 0);
        assert_eq!(json_usize(&rej_st, "total_decode_tokens"), 0);

        // 2. Exact boundary MUST succeed (HTTP 200), settle ONCE, and release KV to 0.
        let (ok_resp, ok_st) = run_single(exact_total, path, body);
        assert!(
            ok_resp.starts_with("HTTP/1.1 200 OK"),
            "expected 200 at exact budget={exact_total} on {path} stream={is_stream}, got: {ok_resp}"
        );
        if *is_stream {
            assert!(
                ok_resp.contains("Content-Type: text/event-stream"),
                "expected SSE content type on {path}: {ok_resp}"
            );
            assert!(
                ok_resp.contains("data: [DONE]"),
                "expected SSE [DONE] on {path}: {ok_resp}"
            );
            if *path == "/v1/responses" {
                assert!(ok_resp.contains("event: response.completed"));
            }
        }
        assert_eq!(json_usize(&ok_st, "rejected_requests"), 0);
        assert_eq!(json_usize(&ok_st, "completed_requests"), 1);
        assert_eq!(json_usize(&ok_st, "aborted_requests"), 0);
        assert_eq!(json_usize(&ok_st, "active_slots"), 0);
        assert_eq!(json_usize(&ok_st, "active_kv_tokens"), 0);
        assert_eq!(
            json_usize(&ok_st, "total_prefill_tokens"),
            *expected_prompt_toks,
            "prefill token mismatch on {path} stream={is_stream}"
        );
        assert_eq!(
            json_usize(&ok_st, "total_decode_tokens"),
            *max_new,
            "decode token mismatch on {path} stream={is_stream}"
        );
    }

    // 3. /v1/responses with system instructions counts AFTER full template render.
    let instr_msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: "Be terse.".to_string(),
            name: None,
            tool_calls: Vec::new(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: "ping".to_string(),
            name: None,
            tool_calls: Vec::new(),
        },
    ];
    let instr_rendered =
        ext::apply_enable_thinking(render_qwen4_chat_prompt(&instr_msgs, &[]), Some(true));
    let instr_body = r#"{"instructions":"Be terse.","input":"ping","max_output_tokens":2,"enable_thinking":true}"#;
    let instr_exact = instr_rendered.len() + 2;
    let (rej_instr, rej_instr_st) = run_single(instr_exact - 1, "/v1/responses", instr_body);
    assert!(rej_instr.starts_with("HTTP/1.1 429 Too Many Requests"));
    assert_eq!(json_usize(&rej_instr_st, "rejected_requests"), 1);
    let (ok_instr, ok_instr_st) = run_single(instr_exact, "/v1/responses", instr_body);
    assert!(ok_instr.starts_with("HTTP/1.1 200 OK"));
    assert_eq!(json_usize(&ok_instr_st, "completed_requests"), 1);
    assert_eq!(
        json_usize(&ok_instr_st, "total_prefill_tokens"),
        instr_rendered.len()
    );
    assert_eq!(json_usize(&ok_instr_st, "total_decode_tokens"), 2);
    assert_eq!(json_usize(&ok_instr_st, "active_kv_tokens"), 0);

    // 4. Multi-prompt /v1/completions reserves combined prompt + max_new budget and settles once.
    let multi_body = r#"{"prompt":["alpha","beta-1"],"max_tokens":2,"temperature":0}"#;
    // 5 + 6 = 11 prompt tokens, 2 * 2 = 4 decode reservation -> exact boundary = 15.
    let (rej_multi, rej_multi_st) = run_single(14, "/v1/completions", multi_body);
    assert!(rej_multi.starts_with("HTTP/1.1 429 Too Many Requests"));
    assert_eq!(json_usize(&rej_multi_st, "rejected_requests"), 1);
    assert_eq!(json_usize(&rej_multi_st, "active_kv_tokens"), 0);

    let (ok_multi, ok_multi_st) = run_single(15, "/v1/completions", multi_body);
    assert!(ok_multi.starts_with("HTTP/1.1 200 OK"));
    assert_eq!(json_usize(&ok_multi_st, "completed_requests"), 1);
    assert_eq!(json_usize(&ok_multi_st, "total_prefill_tokens"), 11);
    assert_eq!(json_usize(&ok_multi_st, "total_decode_tokens"), 4);
    assert_eq!(json_usize(&ok_multi_st, "active_kv_tokens"), 0);
}

#[test]
fn tv25_all_three_routes_error_cancel_queue_full_and_prefix_hit_accounting() {
    let first_entered = Arc::new(AtomicBool::new(false));
    let release_first = Arc::new(AtomicBool::new(false));
    let fe_bg = Arc::clone(&first_entered);
    let rf_bg = Arc::clone(&release_first);

    let scheduler = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: 1,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: 4_096,
        max_queue_depth: 1,
        enable_preemption: false,
        supports_cooperative_preemption: false,
    }));
    let sched_obs = Arc::clone(&scheduler);

    let state = Arc::new(
        ServerState::new_state(
            "mock-tv25".into(),
            None,
            ServeBackend::Mock(Box::new(move |prompt, max_t, _temp| {
                if prompt.contains("CANCEL_ME") {
                    return Err(CoreError::Cancelled("simulated stream/request cancel"));
                }
                if prompt.contains("HOLD_SLOT") {
                    fe_bg.store(true, Ordering::Release);
                    while !rf_bg.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(2));
                    }
                }
                let restored = if prompt.contains("PREFIX_HIT") { 12 } else { 0 };
                Ok(BackendGenerateOutput {
                    text: "ok-delta".to_string(),
                    prompt_tokens: 20,
                    completion_tokens: max_t.min(3),
                    restored_prefix: restored,
                    finish_reason: "Eos",
                    ttft_ms: 1.0,
                    itl_ms: 0.5,
                    decode_tok_s: 100.0,
                })
            })),
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                "mock-tv25",
                "mock",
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
    // 6 cancel + 1 status + 6 prefix hits + 1 status + 3 concurrency/queue_full + 1 status = 18
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(18)).unwrap());

    // 1. Cancel/error on ALL 3 routes (non-stream + stream) MUST abort and refund 100% KV.
    let cancel_reqs = [
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"CANCEL_ME"}],"max_tokens":3,"stream":false}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"CANCEL_ME"}],"max_tokens":3,"stream":true}"#,
        ),
        (
            "/v1/completions",
            r#"{"prompt":"CANCEL_ME","max_tokens":3,"stream":false}"#,
        ),
        (
            "/v1/completions",
            r#"{"prompt":"CANCEL_ME","max_tokens":3,"stream":true}"#,
        ),
        (
            "/v1/responses",
            r#"{"input":"CANCEL_ME","max_output_tokens":3,"stream":false}"#,
        ),
        (
            "/v1/responses",
            r#"{"input":"CANCEL_ME","max_output_tokens":3,"stream":true}"#,
        ),
    ];
    for (path, body) in cancel_reqs {
        let resp = post_http(addr, path, body);
        assert!(
            resp.contains("\"error\""),
            "expected error on {path}: {resp}"
        );
    }
    let st_cancel = get_batch_status(addr);
    assert_eq!(json_usize(&st_cancel, "aborted_requests"), 6);
    assert_eq!(json_usize(&st_cancel, "completed_requests"), 0);
    assert_eq!(json_usize(&st_cancel, "active_slots"), 0);
    assert_eq!(json_usize(&st_cancel, "active_kv_tokens"), 0);
    assert_eq!(json_usize(&st_cancel, "total_prefill_tokens"), 0);
    assert_eq!(json_usize(&st_cancel, "total_decode_tokens"), 0);

    // 2. Prefix-hit settlement on ALL 3 routes (non-stream + stream) settles uniquely once.
    let hit_reqs = [
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"PREFIX_HIT"}],"max_tokens":3,"stream":false}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"PREFIX_HIT"}],"max_tokens":3,"stream":true}"#,
        ),
        (
            "/v1/completions",
            r#"{"prompt":"PREFIX_HIT","max_tokens":3,"stream":false}"#,
        ),
        (
            "/v1/completions",
            r#"{"prompt":"PREFIX_HIT","max_tokens":3,"stream":true}"#,
        ),
        (
            "/v1/responses",
            r#"{"input":"PREFIX_HIT","max_output_tokens":3,"stream":false}"#,
        ),
        (
            "/v1/responses",
            r#"{"input":"PREFIX_HIT","max_output_tokens":3,"stream":true}"#,
        ),
    ];
    for (path, body) in hit_reqs {
        let resp = post_http(addr, path, body);
        assert!(
            resp.starts_with("HTTP/1.1 200 OK"),
            "expected 200 on {path}: {resp}"
        );
    }
    let st_hit = get_batch_status(addr);
    assert_eq!(json_usize(&st_hit, "completed_requests"), 6);
    assert_eq!(json_usize(&st_hit, "prefix_cache_hits"), 6);
    assert_eq!(json_usize(&st_hit, "total_prefill_tokens"), 6 * 20);
    assert_eq!(json_usize(&st_hit, "total_decode_tokens"), 6 * 3);
    assert_eq!(json_usize(&st_hit, "active_slots"), 0);
    assert_eq!(json_usize(&st_hit, "active_kv_tokens"), 0);

    // 3. Cross-route concurrency & queue_full 429: chat holds slot, completions queues, responses gets 429!
    let c1 = thread::spawn(move || {
        post_http(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"HOLD_SLOT"}],"max_tokens":3}"#,
        )
    });
    while !first_entered.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(2));
    }
    let c2 = thread::spawn(move || {
        post_http(
            addr,
            "/v1/completions",
            r#"{"prompt":"QUEUED_CMPL","max_tokens":3}"#,
        )
    });
    let wait_q = Instant::now();
    while sched_obs.snapshot().queued_requests < 1 && wait_q.elapsed() < Duration::from_secs(2) {
        thread::sleep(Duration::from_millis(2));
    }
    let r_overflow = post_http(
        addr,
        "/v1/responses",
        r#"{"input":"OVERFLOW_RESP","max_output_tokens":3}"#,
    );
    assert!(
        r_overflow.starts_with("HTTP/1.1 429 Too Many Requests"),
        "expected queue_full 429 on /v1/responses: {r_overflow}"
    );
    assert!(r_overflow.contains("queue_full"));

    release_first.store(true, Ordering::Release);
    assert!(c1.join().unwrap().starts_with("HTTP/1.1 200 OK"));
    assert!(c2.join().unwrap().starts_with("HTTP/1.1 200 OK"));

    let st_final = get_batch_status(addr);
    assert_eq!(srv.join().unwrap(), 18);
    assert_eq!(json_usize(&st_final, "completed_requests"), 8);
    assert_eq!(json_usize(&st_final, "aborted_requests"), 6);
    assert_eq!(json_usize(&st_final, "rejected_requests"), 1);
    assert_eq!(json_usize(&st_final, "active_slots"), 0);
    assert_eq!(json_usize(&st_final, "active_kv_tokens"), 0);
    assert_eq!(json_usize(&st_final, "total_prefill_tokens"), 8 * 20);
    assert_eq!(json_usize(&st_final, "total_decode_tokens"), 8 * 3);
}
