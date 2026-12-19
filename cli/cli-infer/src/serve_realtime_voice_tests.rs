//! Phase 0 voice-link integration tests for `serve_realtime_bridge.rs`:
//! 1. `Gemma4` concurrent bidirectional simultaneous translation (`zh->en` + `en->zh`) over
//!    raw 24-byte binary TCP (`tv-tcp/v1`) with `enable_thinking=false`, dual `shared_prefix_hint`
//!    L1 slot isolation, custom `stop_sequences`, multi-turn history, and mid-stream barge-in rollback.
//! 2. `Qwen3.5` WebSocket (`/v1/realtime`) `session.update` -> `session.updated`, explicit
//!    `enable_thinking=false` (`<think>` suppression), per-turn `response.create` overrides,
//!    prefix-cache hit accounting, and `conversation.item.truncate` exact rollback.
//! 3. `TV_SERVE_MAX_BATCH` scheduler slot alignment & 1M dynamic KV context baseline verification.
#![allow(clippy::unwrap_used)]

use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tensvode_core_error::CoreError;
use tensvode_server_core::RealtimeServeConfig;
use tensvode_server_stream::{
    FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameKind, TRACK_CONTROL, TRACK_TEXT_OUT, WireFrame,
};
use tensvode_server_ws::{BinaryTcpClient, WsClientStream, WsMessage};

use super::super::continuous_batch::{
    CONTEXT_BASELINE_TOKENS_1M, ContinuousBatchConfig, ContinuousBatchScheduler,
};
use super::super::{BackendGenerateOutput, ServeBackend, ServerState, ext, serve_on_listener};

#[derive(Clone, Debug)]
struct CapturedBackendCall {
    prompt: String,
    shared_prefix_hint: Option<String>,
    cache_context_digest: Option<String>,
    temperature: f32,
    max_tokens: usize,
    stop_sequences: Vec<String>,
}

fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}

fn make_realtime_server_state(
    model_id: &str,
    backend: ServeBackend,
    max_slots: usize,
) -> Arc<ServerState> {
    let scheduler = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
        max_batch_slots: max_slots,
        prefill_chunk_tokens: 512,
        context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
        kv_budget_tokens: CONTEXT_BASELINE_TOKENS_1M,
        max_queue_depth: 16,
        enable_preemption: false,
        supports_cooperative_preemption: false,
    }));
    let state = Arc::new(
        ServerState::new_state(
            model_id.to_string(),
            None,
            backend,
            tensvode_engine_sdk::compute_model_identity_receipt(
                None,
                model_id,
                "mock-phase0",
                None,
                None,
            )
            .unwrap(),
            ext::PdRuntimeTracker::disabled(),
        )
        .with_batch_scheduler(scheduler),
    );
    let rt_cfg = RealtimeServeConfig {
        enable_ws: true,
        ..RealtimeServeConfig::default()
    };
    state.realtime.configure(0, &rt_cfg).unwrap();
    state
}

#[test]
fn phase0_tv_serve_max_batch_env_config_aligns_scheduler_slots() {
    let cfg = ContinuousBatchConfig::from_lookup(|k| match k {
        "TV_SERVE_MAX_BATCH" => Some("8".to_string()),
        _ => None,
    });
    assert_eq!(cfg.max_batch_slots, 8);
    assert_eq!(cfg.context_baseline_tokens, CONTEXT_BASELINE_TOKENS_1M);
}

#[test]
fn phase0_gemma4_tv_tcp_bidirectional_dual_prefix_and_barge_in_rollback() {
    let captured: Arc<Mutex<Vec<CapturedBackendCall>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_c = Arc::clone(&captured);
    let cancelled_observed = Arc::new(AtomicBool::new(false));
    let cancel_obs_c = Arc::clone(&cancelled_observed);

    let backend =
        ServeBackend::MockStreaming(Box::new(move |prompt, opts, _domain, mut on_delta| {
            cap_c.lock().unwrap().push(CapturedBackendCall {
                prompt: prompt.to_string(),
                shared_prefix_hint: opts.shared_prefix_hint.clone(),
                cache_context_digest: opts.cache_context_digest.clone(),
                temperature: opts.temperature,
                max_tokens: opts.max_tokens,
                stop_sequences: opts.stop_sequences.clone(),
            });

            let is_barge_turn =
                prompt.contains("BARGE_TURN_LONG") && !prompt.contains("AFTER_BARGE");
            if is_barge_turn {
                let pieces = ["Alpha ", "Beta ", "Gamma ", "Delta ", "Epsilon "];
                let mut emitted = String::new();
                for piece in pieces {
                    if opts.is_cancelled() {
                        cancel_obs_c.store(true, Ordering::Release);
                        return Err(CoreError::Cancelled("mock gemma4 barge-in cancelled"));
                    }
                    if let Some(cb) = on_delta.as_deref_mut() {
                        cb(piece)?;
                    }
                    emitted.push_str(piece);
                    // Give client a deterministic window after delta #2/#3 to trigger barge-in.
                    let wait_until = Instant::now() + Duration::from_millis(35);
                    while Instant::now() < wait_until {
                        if opts.is_cancelled() {
                            cancel_obs_c.store(true, Ordering::Release);
                            return Err(CoreError::Cancelled("mock gemma4 barge-in cancelled"));
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                }
                return Ok(BackendGenerateOutput {
                    text: emitted,
                    prompt_tokens: 24,
                    completion_tokens: 5,
                    restored_prefix: 12,
                    finish_reason: "stop",
                    ttft_ms: 1.0,
                    itl_ms: 0.5,
                    decode_tok_s: 200.0,
                });
            }

            let reply = if prompt.contains("zh->en") {
                if prompt.contains("AFTER_BARGE") {
                    "Translated after exact rollback"
                } else {
                    "Hello world"
                }
            } else {
                "你好世界"
            };
            if let Some(cb) = on_delta.as_deref_mut() {
                cb(reply)?;
            }
            Ok(BackendGenerateOutput {
                text: reply.to_string(),
                prompt_tokens: 20,
                completion_tokens: 2,
                restored_prefix: 12,
                finish_reason: "stop",
                ttft_ms: 1.0,
                itl_ms: 0.5,
                decode_tok_s: 200.0,
            })
        }));

    let state = make_realtime_server_state("gemma-4-E4B-it", backend, 8);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&state);
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(2)).unwrap());

    // Open TWO concurrent raw binary TCP (`tv-tcp/v1`) connections for bidirectional translation!
    let mut cli_zh2en = BinaryTcpClient::connect(&addr.to_string()).unwrap();
    let mut cli_en2zh = BinaryTcpClient::connect(&addr.to_string()).unwrap();

    // Connection 1: Outgoing zh->en with enable_thinking=false & distinct shared_prefix_hint
    let init_zh2en = WireFrame::text(
        FrameKind::SessionInit,
        0,
        TRACK_CONTROL,
        1,
        now_us(),
        json!({
            "system_prompt": "Simultaneous interpreter zh->en. Output only English.",
            "enable_thinking": false,
            "temperature": 0.0,
            "max_tokens": 64,
            "shared_prefix_hint": "dir:zh->en",
            "stop_sequences": ["###"]
        })
        .to_string(),
    )
    .unwrap();
    cli_zh2en.send_frame(&init_zh2en).unwrap();
    let ready1 = cli_zh2en.recv_frame().unwrap();
    assert_eq!(ready1.header.kind, FrameKind::SessionReady);
    let r1_json: Value = serde_json::from_slice(&ready1.payload).unwrap();
    assert_eq!(r1_json["max_context_tokens"].as_u64(), Some(1_048_576));

    // Connection 2: Incoming en->zh with enable_thinking=false & distinct shared_prefix_hint
    let init_en2zh = WireFrame::text(
        FrameKind::SessionInit,
        0,
        TRACK_CONTROL,
        1,
        now_us(),
        json!({
            "system_prompt": "Simultaneous interpreter en->zh. Output only Chinese.",
            "enable_thinking": false,
            "temperature": 0.0,
            "max_tokens": 64,
            "shared_prefix_hint": "dir:en->zh",
            "stop_sequences": ["###"]
        })
        .to_string(),
    )
    .unwrap();
    cli_en2zh.send_frame(&init_en2zh).unwrap();
    let ready2 = cli_en2zh.recv_frame().unwrap();
    assert_eq!(ready2.header.kind, FrameKind::SessionReady);

    // Turn 1 on both directions concurrently:
    cli_zh2en
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                2,
                now_us(),
                "你好世界",
            )
            .unwrap(),
        )
        .unwrap();
    cli_en2zh
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                2,
                now_us(),
                "Hello world",
            )
            .unwrap(),
        )
        .unwrap();

    // Drain Turn 1 replies on both connections
    let mut out_zh2en = String::new();
    loop {
        let f = cli_zh2en.recv_frame().unwrap();
        assert_eq!(f.header.kind, FrameKind::TextOutputDelta);
        out_zh2en.push_str(f.payload_as_str().unwrap());
        if (f.header.flags & FLAG_END_OF_TURN) != 0 {
            break;
        }
    }
    assert_eq!(out_zh2en, "Hello world");

    let mut out_en2zh = String::new();
    loop {
        let f = cli_en2zh.recv_frame().unwrap();
        assert_eq!(f.header.kind, FrameKind::TextOutputDelta);
        out_en2zh.push_str(f.payload_as_str().unwrap());
        if (f.header.flags & FLAG_END_OF_TURN) != 0 {
            break;
        }
    }
    assert_eq!(out_en2zh, "你好世界");

    // Turn 2 on zh->en: long streaming reply interrupted after 2 deltas (`audio_end_ms = 80`)!
    cli_zh2en
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                3,
                now_us(),
                "BARGE_TURN_LONG",
            )
            .unwrap(),
        )
        .unwrap();
    let d1 = cli_zh2en.recv_frame().unwrap();
    let d2 = cli_zh2en.recv_frame().unwrap();
    assert_eq!(d1.payload_as_str().unwrap(), "Alpha ");
    assert_eq!(d2.payload_as_str().unwrap(), "Beta ");
    // Read 3rd delta so the server is actively generating beyond audio_end_ms=80!
    let _d3 = cli_zh2en.recv_frame().unwrap();

    // Send urgent barge-in truncate to audio_end_ms=80 (keeping ONLY "Alpha Beta ")
    cli_zh2en
        .send_frame(
            &WireFrame::text(
                FrameKind::ControlInterrupt,
                FLAG_URGENT_CTRL,
                TRACK_CONTROL,
                4,
                now_us(),
                r#"{"audio_end_ms":80}"#,
            )
            .unwrap(),
        )
        .unwrap();
    loop {
        let f = cli_zh2en.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta && (f.header.flags & FLAG_END_OF_TURN) != 0 {
            break;
        }
    }
    assert!(
        cancelled_observed.load(Ordering::Acquire),
        "native cancel flag must abort in-flight Gemma4 decode immediately"
    );

    // Turn 3 on zh->en: verify exact truncated history ("Alpha Beta ", NOT "Gamma ")!
    cli_zh2en
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                5,
                now_us(),
                "AFTER_BARGE",
            )
            .unwrap(),
        )
        .unwrap();
    let mut out_after = String::new();
    loop {
        let f = cli_zh2en.recv_frame().unwrap();
        assert_eq!(f.header.kind, FrameKind::TextOutputDelta);
        out_after.push_str(f.payload_as_str().unwrap());
        if (f.header.flags & FLAG_END_OF_TURN) != 0 {
            break;
        }
    }
    assert_eq!(out_after, "Translated after exact rollback");

    // Cleanly close both binary TCP sessions.
    let close_f =
        WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 6, now_us(), "").unwrap();
    cli_zh2en.send_frame(&close_f).unwrap();
    cli_en2zh.send_frame(&close_f).unwrap();
    let _ = cli_zh2en.recv_frame();
    let _ = cli_en2zh.recv_frame();
    srv.join().unwrap();

    let calls = captured.lock().unwrap();
    assert_eq!(
        calls.len(),
        4,
        "expected 4 backend invocations, got {}",
        calls.len()
    );

    // Verify Gemma 4 canonical chat template, enable_thinking=false (no <|think|>), and stop markers.
    let zh_call = calls
        .iter()
        .find(|c| c.prompt.contains("zh->en") && c.prompt.contains("你好世界"))
        .unwrap();
    let en_call = calls
        .iter()
        .find(|c| c.prompt.contains("en->zh") && c.prompt.contains("Hello world"))
        .unwrap();
    assert!(zh_call.prompt.starts_with(
        "<|turn>system\nSimultaneous interpreter zh->en. Output only English.<turn|>\n"
    ));
    assert!(!zh_call.prompt.contains("<|think|>"));
    assert!(zh_call.stop_sequences.iter().any(|s| s == "<turn|>"));
    assert!(zh_call.stop_sequences.iter().any(|s| s == "###"));
    assert_eq!(zh_call.max_tokens, 64);
    assert!((zh_call.temperature - 0.0).abs() < 1e-6);

    // Dual-prefix isolation: exact rendered prefixes & distinct cache_context_digest slots!
    assert_eq!(
        zh_call.shared_prefix_hint.as_deref(),
        Some("<|turn>system\nSimultaneous interpreter zh->en. Output only English.<turn|>\n")
    );
    assert_eq!(
        en_call.shared_prefix_hint.as_deref(),
        Some("<|turn>system\nSimultaneous interpreter en->zh. Output only Chinese.<turn|>\n")
    );
    assert_ne!(
        zh_call.cache_context_digest, en_call.cache_context_digest,
        "bidirectional zh->en and en->zh translation slots must have isolated L1 cache digests"
    );

    // Verify Turn 3 rendered prompt has exact multi-turn history + exact 2-delta truncated Turn 2!
    let after_barge_call = calls
        .iter()
        .find(|c| c.prompt.contains("AFTER_BARGE"))
        .unwrap();
    assert!(
        after_barge_call
            .prompt
            .contains("<|turn>model\nHello world<turn|>\n"),
        "Turn 1 history missing: {}",
        after_barge_call.prompt
    );
    assert!(
        after_barge_call
            .prompt
            .contains("<|turn>user\nBARGE_TURN_LONG<turn|>\n<|turn>model\nAlpha Beta<turn|>\n"),
        "Turn 2 must be truncated cleanly to exactly 2 deltas (`Alpha Beta`), got: {}",
        after_barge_call.prompt
    );
    assert!(
        !after_barge_call.prompt.contains("Gamma"),
        "Unheard token `Gamma` leaked past barge-in rollback!"
    );

    let (rollbacks, prefix_hits) = state.realtime.chat_metrics_snapshot();
    assert_eq!(rollbacks, 1);
    assert!(prefix_hits >= 3);
    assert_eq!(state.batch_scheduler().snapshot().active_slots, 0);
}

#[test]
fn phase0_qwen35_ws_realtime_enable_thinking_false_bidirectional_and_truncate() {
    let captured: Arc<Mutex<Vec<CapturedBackendCall>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_c = Arc::clone(&captured);

    let backend =
        ServeBackend::MockStreaming(Box::new(move |prompt, opts, _domain, mut on_delta| {
            cap_c.lock().unwrap().push(CapturedBackendCall {
                prompt: prompt.to_string(),
                shared_prefix_hint: opts.shared_prefix_hint.clone(),
                cache_context_digest: opts.cache_context_digest.clone(),
                temperature: opts.temperature,
                max_tokens: opts.max_tokens,
                stop_sequences: opts.stop_sequences.clone(),
            });

            if prompt.contains("STREAM_FOR_TRUNCATE") && !prompt.contains("POST_TRUNCATE") {
                for piece in ["One ", "Two ", "Three ", "Four "] {
                    if opts.is_cancelled() {
                        return Err(CoreError::Cancelled("ws truncate cancelled"));
                    }
                    if let Some(cb) = on_delta.as_deref_mut() {
                        cb(piece)?;
                    }
                    let wait_until = Instant::now() + Duration::from_millis(35);
                    while Instant::now() < wait_until {
                        if opts.is_cancelled() {
                            return Err(CoreError::Cancelled("ws truncate cancelled"));
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                }
            } else if let Some(cb) = on_delta.as_deref_mut() {
                cb("OK")?;
            }
            Ok(BackendGenerateOutput {
                text: "OK".to_string(),
                prompt_tokens: 18,
                completion_tokens: 1,
                restored_prefix: 10,
                finish_reason: "stop",
                ttft_ms: 1.0,
                itl_ms: 0.5,
                decode_tok_s: 200.0,
            })
        }));

    let state = make_realtime_server_state("Qwen3.5-4B-Q4_K_M", backend, 8);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&state);
    let srv = thread::spawn(move || serve_on_listener(&listener, srv_state, Some(1)).unwrap());

    let mut ws = WsClientStream::connect(&addr.to_string(), "/v1/realtime", None, None).unwrap();
    let created = ws.recv_message().unwrap();
    let WsMessage::Text(created_txt) = created else {
        panic!("expected text session.created");
    };
    let created_json: Value = serde_json::from_str(&created_txt).unwrap();
    assert_eq!(created_json["type"].as_str(), Some("session.created"));
    assert_eq!(
        created_json["session"]["details"]["max_context_tokens"].as_u64(),
        Some(1_048_576)
    );

    // 1. Send session.update with enable_thinking=false, system_prompt, temperature, max_tokens, shared_prefix_hint, stop_sequences
    ws.send_text(
        &json!({
            "type": "session.update",
            "session": {
                "system_prompt": "Translate English to Chinese concisely.",
                "enable_thinking": false,
                "temperature": 0.1,
                "max_tokens": 48,
                "shared_prefix_hint": "dir:en->zh",
                "stop_sequences": ["<END>"]
            }
        })
        .to_string(),
    )
    .unwrap();
    let updated_msg = ws.recv_message().unwrap();
    let WsMessage::Text(updated_txt) = updated_msg else {
        panic!("expected text session.updated");
    };
    let updated_json: Value = serde_json::from_str(&updated_txt).unwrap();
    assert_eq!(updated_json["type"].as_str(), Some("session.updated"));
    assert_eq!(
        updated_json["session"]["details"]["turn_params"]["enable_thinking"].as_bool(),
        Some(false)
    );

    // 2. Turn 1 using session defaults
    ws.send_text(&json!({"type": "conversation.item.create", "text": "Good morning"}).to_string())
        .unwrap();
    ws.send_text(r#"{"type":"response.create"}"#).unwrap();
    loop {
        if let WsMessage::Text(s) = ws.recv_message().unwrap()
            && s.contains("\"response.done\"")
        {
            break;
        }
    }

    // 3. Turn 2 with per-turn response.create override (`max_output_tokens: 16`, `temperature: 0.0`)
    ws.send_text(&json!({"type": "conversation.item.create", "text": "Thank you"}).to_string())
        .unwrap();
    ws.send_text(
        &json!({
            "type": "response.create",
            "response": {
                "max_output_tokens": 16,
                "temperature": 0.0
            }
        })
        .to_string(),
    )
    .unwrap();
    loop {
        if let WsMessage::Text(s) = ws.recv_message().unwrap()
            && s.contains("\"response.done\"")
        {
            break;
        }
    }

    // 4. Turn 3 interrupted mid-stream via `conversation.item.truncate { audio_end_ms: 40 }` (keeps only `"One "`)
    ws.send_text(
        &json!({"type": "conversation.item.create", "text": "STREAM_FOR_TRUNCATE"}).to_string(),
    )
    .unwrap();
    ws.send_text(r#"{"type":"response.create"}"#).unwrap();
    let mut got_deltas = 0_usize;
    while got_deltas < 2 {
        if let WsMessage::Text(s) = ws.recv_message().unwrap()
            && s.contains("\"response.text.delta\"")
        {
            got_deltas += 1;
        }
    }
    ws.send_text(
        r#"{"type":"conversation.item.truncate","item_id":"resp_3","content_index":0,"audio_end_ms":40}"#,
    )
    .unwrap();
    loop {
        if let WsMessage::Text(s) = ws.recv_message().unwrap()
            && s.contains("\"response.done\"")
        {
            break;
        }
    }

    // 5. Switch direction mid-session via `session.update` (`dir:zh->en`) and run Turn 4!
    ws.send_text(
        &json!({
            "type": "session.update",
            "session": {
                "system_prompt": "Translate Chinese to English concisely.",
                "enable_thinking": false,
                "shared_prefix_hint": "dir:zh->en"
            }
        })
        .to_string(),
    )
    .unwrap();
    let switched = ws.recv_message().unwrap();
    assert!(matches!(switched, WsMessage::Text(ref s) if s.contains("\"session.updated\"")));

    ws.send_text(&json!({"type": "conversation.item.create", "text": "POST_TRUNCATE"}).to_string())
        .unwrap();
    ws.send_text(r#"{"type":"response.create"}"#).unwrap();
    loop {
        if let WsMessage::Text(s) = ws.recv_message().unwrap()
            && s.contains("\"response.done\"")
        {
            break;
        }
    }

    let _ = ws.close();
    srv.join().unwrap();

    let calls = captured.lock().unwrap();
    assert_eq!(calls.len(), 4);

    // Turn 1: Qwen ChatML + explicit `<think>\n</think>\n` suppression + session defaults
    assert!(
        calls[0]
            .prompt
            .starts_with("<|im_start|>system\nTranslate English to Chinese concisely.<|im_end|>\n")
    );
    assert!(
        calls[0]
            .prompt
            .ends_with("<|im_start|>assistant\n<think>\n</think>\n")
    );
    assert!((calls[0].temperature - 0.1).abs() < 1e-5);
    assert_eq!(calls[0].max_tokens, 48);
    assert!(calls[0].stop_sequences.iter().any(|s| s == "<END>"));
    assert_eq!(
        calls[0].shared_prefix_hint.as_deref(),
        Some("<|im_start|>system\nTranslate English to Chinese concisely.<|im_end|>\n")
    );

    // Turn 2: per-turn override (`max_tokens=16`, `temperature=0.0`) + same en->zh cache digest
    assert_eq!(calls[1].max_tokens, 16);
    assert!((calls[1].temperature - 0.0).abs() < 1e-6);
    assert_eq!(calls[0].cache_context_digest, calls[1].cache_context_digest);
    assert!(
        calls[1]
            .prompt
            .contains("<|im_start|>assistant\nOK<|im_end|>\n")
    );

    // Turn 4: after truncate (`audio_end_ms=40` -> kept ONLY `"One "`, NOT `"Two "`) + new `zh->en` digest!
    assert_ne!(
        calls[0].cache_context_digest, calls[3].cache_context_digest,
        "switching shared_prefix_hint from dir:en->zh to dir:zh->en must isolate cache digest"
    );
    assert!(
        calls[3].prompt.contains("<|im_start|>user\nSTREAM_FOR_TRUNCATE<|im_end|>\n<|im_start|>assistant\nOne <|im_end|>\n"),
        "Truncated assistant turn must keep exactly `One `, got: {}",
        calls[3].prompt
    );
    assert!(!calls[3].prompt.contains("Two "));
    assert!(
        calls[3]
            .prompt
            .ends_with("<|im_start|>assistant\n<think>\n</think>\n")
    );
    // Session default max_tokens=48 & temperature=0.1 remained intact after Turn 2's per-turn override!
    assert_eq!(calls[3].max_tokens, 48);
    assert!((calls[3].temperature - 0.1).abs() < 1e-5);

    let (rollbacks, prefix_hits) = state.realtime.chat_metrics_snapshot();
    assert_eq!(rollbacks, 1);
    assert!(prefix_hits >= 3);
    assert_eq!(state.batch_scheduler().snapshot().active_slots, 0);
}

#[test]
fn phase0_inkling2_and_ds41_incremental_chat_template_and_bare_compat() {
    use super::{format_ds41_realtime_turn_chunk, format_inkling2_realtime_turn_chunk};

    // 1. Inkling2 bare continuation (no system_prompt / enable_thinking) preserves raw prompt verbatim (DIY13 compat)
    let (raw_ink, mode_ink, stops_ink) = format_inkling2_realtime_turn_chunk(
        "Count from one to ten:",
        None,
        None,
        false,
        false,
        None,
    );
    assert_eq!(raw_ink, "Count from one to ten:");
    assert!(!mode_ink);
    assert!(stops_ink.is_empty());

    // 2. Inkling2 Turn 1 with system_prompt + enable_thinking=false wraps official chat template
    let (t1_ink, mode1, stops1) = format_inkling2_realtime_turn_chunk(
        "你好，世界",
        Some("Translate Chinese to English concisely."),
        Some(false),
        false,
        false,
        None,
    );
    assert!(mode1);
    assert_eq!(
        t1_ink,
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
         <|message_system|><|content_text|>Translate Chinese to English concisely.<|end_message|>\
         <|message_user|><|content_text|>你好，世界<|end_message|><|message_model|><|content_text|>"
    );
    assert!(stops1.iter().any(|s| s == "<|end_message|>"));
    assert!(stops1.iter().any(|s| s == "<|content_model_end_sampling|>"));

    // 3. Inkling2 Turn 2+ appends ONLY close markers + new user + model opener (preserves live 1M KV)
    let (t2_ink, mode2, _) = format_inkling2_realtime_turn_chunk(
        "早上好",
        Some("Translate Chinese to English concisely."),
        Some(false),
        true,
        true,
        Some("Translate Chinese to English concisely."),
    );
    assert!(mode2);
    assert_eq!(
        t2_ink,
        "<|end_message|><|content_model_end_sampling|>\
         <|message_user|><|content_text|>早上好<|end_message|><|message_model|><|content_text|>"
    );
    assert!(!t2_ink.contains("Thinking effort level:"));

    // 4. Inkling2 mid-session system_prompt switch appends updated system turn incrementally
    let (t3_ink, mode3, _) = format_inkling2_realtime_turn_chunk(
        "Good evening",
        Some("Translate English to Chinese concisely."),
        Some(false),
        true,
        true,
        Some("Translate Chinese to English concisely."),
    );
    assert!(mode3);
    assert_eq!(
        t3_ink,
        "<|end_message|><|content_model_end_sampling|>\
         <|message_system|><|content_text|>Translate English to Chinese concisely.<|end_message|>\
         <|message_user|><|content_text|>Good evening<|end_message|><|message_model|><|content_text|>"
    );

    // 5. Inkling2 pre-formatted prompt is never double-wrapped
    let pre = "<|message_user|><|content_text|>raw<|end_message|><|message_model|><|content_text|>";
    let (pre_out, _, _) =
        format_inkling2_realtime_turn_chunk(pre, Some("sys"), Some(false), false, false, None);
    assert_eq!(pre_out, pre);

    // 6. DS4.1 bare continuation preserves raw prompt verbatim
    let (raw_ds, mode_ds, stops_ds) =
        format_ds41_realtime_turn_chunk("Continue raw:", None, None, false, false, None);
    assert_eq!(raw_ds, "Continue raw:");
    assert!(!mode_ds);
    assert!(stops_ds.is_empty());

    // 7. DS4.1 Turn 1 chat mode (enable_thinking=false) vs thinking mode (enable_thinking=true)
    let (ds_t1, ds_m1, ds_stops) = format_ds41_realtime_turn_chunk(
        "你好",
        Some("You are a translator."),
        Some(false),
        false,
        false,
        None,
    );
    assert!(ds_m1);
    assert_eq!(
        ds_t1,
        "<｜begin▁of▁sentence｜><｜System｜>You are a translator.<｜User｜>你好<｜Assistant｜></think>"
    );
    assert!(ds_stops.iter().any(|s| s == "<｜end▁of▁sentence｜>"));
    assert!(ds_stops.iter().any(|s| s == "<｜User｜>"));

    let (ds_think, _, _) = format_ds41_realtime_turn_chunk(
        "Solve 2+2",
        Some("Be precise."),
        Some(true),
        false,
        false,
        None,
    );
    assert_eq!(
        ds_think,
        "<｜begin▁of▁sentence｜><｜System｜>Be precise.\nReasoning Effort: 75<｜User｜>Solve 2+2<｜Assistant｜><think>"
    );

    // 8. DS4.1 Turn 2+ incremental append (no BOS/System duplication; preserves 1M KV + O(1) rollback)
    let (ds_t2, ds_m2, _) = format_ds41_realtime_turn_chunk(
        "谢谢",
        Some("You are a translator."),
        Some(false),
        true,
        true,
        Some("You are a translator."),
    );
    assert!(ds_m2);
    assert_eq!(
        ds_t2,
        "<｜end▁of▁sentence｜><｜User｜>谢谢<｜Assistant｜></think>"
    );
}

#[test]
fn phase0_inkling2_tv_tcp_multiturn_chat_and_translation_with_system_prompt() {
    let captured = Arc::new(Mutex::new(Vec::<CapturedBackendCall>::new()));
    let cap_cl = Arc::clone(&captured);

    let backend =
        ServeBackend::MockStreaming(Box::new(move |prompt, opts, _domain, mut on_delta| {
            cap_cl.lock().unwrap().push(CapturedBackendCall {
                prompt: prompt.to_string(),
                shared_prefix_hint: opts.shared_prefix_hint.clone(),
                cache_context_digest: opts.cache_context_digest.clone(),
                temperature: opts.temperature,
                max_tokens: opts.max_tokens,
                stop_sequences: opts.stop_sequences.clone(),
            });
            let reply = if prompt.contains("把它翻成更正式的英文") {
                "Greetings; the weather is quite pleasant today."
            } else if prompt.contains("你好，今天天气很好") {
                "Hello, the weather is nice today."
            } else {
                "OK"
            };
            if let Some(cb) = on_delta.as_deref_mut() {
                cb(reply)?;
            }
            Ok(BackendGenerateOutput {
                text: reply.to_string(),
                prompt_tokens: prompt.len() / 4 + 1,
                completion_tokens: 8,
                finish_reason: "stop",
                restored_prefix: if prompt.contains("Hello, the weather is nice today.") {
                    12
                } else {
                    0
                },
                ttft_ms: 1.0,
                itl_ms: 0.5,
                decode_tok_s: 200.0,
            })
        }));

    let state = make_realtime_server_state("inkling2-mini", backend, 4);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_srv = Arc::clone(&state);
    let srv = thread::spawn(move || {
        let _ = serve_on_listener(&listener, st_srv, Some(1));
    });

    let mut client = BinaryTcpClient::connect(&addr.to_string()).unwrap();
    let init_payload = json!({
        "system_prompt": "You are a bilingual translator. Translate Chinese to English.",
        "enable_thinking": false,
        "temperature": 0.15,
        "max_tokens": 64,
        "stop_sequences": ["</tr"]
    })
    .to_string();
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::SessionInit,
                0,
                TRACK_CONTROL,
                1,
                now_us(),
                init_payload,
            )
            .unwrap(),
        )
        .unwrap();
    let ready = client.recv_frame().unwrap();
    assert_eq!(ready.header.kind, FrameKind::SessionReady);

    // Turn 1: translate Chinese to English
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                2,
                now_us(),
                "你好，今天天气很好",
            )
            .unwrap(),
        )
        .unwrap();
    let mut out1 = String::new();
    loop {
        let f = client.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            out1.push_str(f.payload_as_str().unwrap());
            if (f.header.flags & FLAG_END_OF_TURN) != 0 {
                break;
            }
        }
    }
    assert_eq!(out1, "Hello, the weather is nice today.");

    // Turn 2: multi-turn contextual follow-up in the same tv-tcp/v1 session
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                3,
                now_us(),
                "把它翻成更正式的英文",
            )
            .unwrap(),
        )
        .unwrap();
    let mut out2 = String::new();
    loop {
        let f = client.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            out2.push_str(f.payload_as_str().unwrap());
            if (f.header.flags & FLAG_END_OF_TURN) != 0 {
                break;
            }
        }
    }
    assert_eq!(out2, "Greetings; the weather is quite pleasant today.");

    client
        .send_frame(
            &WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 4, now_us(), "{}").unwrap(),
        )
        .unwrap();
    drop(client);
    srv.join().unwrap();

    let calls = captured.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(
        calls[0]
            .prompt
            .contains("You are a bilingual translator. Translate Chinese to English.")
    );
    assert!((calls[0].temperature - 0.15).abs() < 1e-5);
    assert_eq!(calls[0].max_tokens, 64);
    assert!(calls[0].stop_sequences.iter().any(|s| s == "</tr"));
    // Turn 2 preserves Turn 1 history + system prompt cleanly
    assert!(
        calls[1]
            .prompt
            .contains("Hello, the weather is nice today.")
    );
    assert!(calls[1].prompt.contains("把它翻成更正式的英文"));
}

#[test]
fn ds41_realtime_stop_window_handles_russian_and_chinese_multibyte_without_panic() {
    use super::advance_ds41_stop_window;

    // Exact regression for prx-voice-client panic: byte 33 inside Cyrillic 'п' (bytes 32..34)
    // when `flushed_len.saturating_sub(max_stop_len)` lands mid-UTF-8 codepoint.
    let stops = vec![
        "<｜end▁of▁sentence｜>".to_string(),
        "<｜User｜>".to_string(),
        "<|im_end|>".to_string(),
        "###".to_string(),
    ];
    let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);

    for (full, expected) in [
        (
            "Перевод текста на русский: привет мир и проверка границ!<|im_end|>trailing",
            "Перевод текста на русский: привет мир и проверка границ!",
        ),
        (
            "中俄英混合流式输出：Привет, мир! 你好世界！<｜end▁of▁sentence｜>extra",
            "中俄英混合流式输出：Привет, мир! 你好世界！",
        ),
        (
            "Привет, проверка без стопа###после",
            "Привет, проверка без стопа",
        ),
    ] {
        let mut accumulated = String::new();
        let mut flushed_len = 0_usize;
        let mut emitted = String::new();
        let mut stopped = false;
        for ch in full.chars() {
            accumulated.push(ch);
            let (chunk, hit) =
                advance_ds41_stop_window(&accumulated, &mut flushed_len, &stops, max_stop_len);
            emitted.push_str(chunk);
            if hit {
                stopped = true;
                break;
            }
        }
        assert!(stopped, "expected stop match for `{expected}`");
        assert_eq!(emitted, expected);
    }
}

#[test]
fn inkling2_realtime_turn1_matches_http_chat_completions_byte_for_byte_for_l1_prefix_reuse() {
    use super::super::{ChatMessage, ext};
    use super::format_inkling2_realtime_turn_chunk;

    let sys_with_ws =
        "You are a simultaneous English-to-Chinese translator.\nRules:\n1. Output ONLY Chinese.\n";
    let user_msg = "Good morning, let's start the meeting.";

    let http_prompt = ext::render_inkling2_chat_prompt_with_tools(
        &[
            ChatMessage {
                role: "system".to_string(),
                content: sys_with_ws.to_string(),
                name: None,
                tool_calls: Vec::new(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: user_msg.to_string(),
                name: None,
                tool_calls: Vec::new(),
            },
        ],
        &[],
    );

    let (rt_prompt_false, chat_mode, stops) = format_inkling2_realtime_turn_chunk(
        user_msg,
        Some(sys_with_ws),
        Some(false),
        false,
        false,
        None,
    );
    assert!(chat_mode);
    assert_eq!(
        rt_prompt_false, http_prompt,
        "tv-tcp/v1 Turn 1 prompt MUST match HTTP /v1/chat/completions byte-for-byte to share L1 prefix cache"
    );
    assert!(stops.iter().any(|s| s == "<|end_message|>"));
    assert!(stops.iter().any(|s| s == "<|content_model_end_sampling|>"));

    let (rt_prompt_none, _, _) =
        format_inkling2_realtime_turn_chunk(user_msg, Some(sys_with_ws), None, false, false, None);
    assert_eq!(rt_prompt_none, http_prompt);

    // Prefix up to `<|message_user|>` must be identical across different user turns so
    // `compute_inkling2_prefix_anchors` hits the exact same GPU-Blit L1 prefix slot.
    let (rt_prompt_other_user, _, _) = format_inkling2_realtime_turn_chunk(
        "Thank you for joining today.",
        Some(sys_with_ws),
        Some(false),
        false,
        false,
        None,
    );
    let idx_a = http_prompt.find("<|message_user|>").unwrap();
    let idx_b = rt_prompt_other_user.find("<|message_user|>").unwrap();
    assert_eq!(idx_a, idx_b);
    assert_eq!(&http_prompt[..idx_a], &rt_prompt_other_user[..idx_b]);
}
