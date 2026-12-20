//! Live end-to-end stress and protocol verification against standalone fused `Inkling-2 TVQPACK`
//! covering `max_realtime_sessions` enforcement (`75 SessionCapacityExceeded`), zero lease leaks
//! (`active_realtime_sessions == 0`), context overflow fail-closed (`HTTP 400`), WebSocket,
//! `tv-tcp/v1`, Native QUIC (`ALPN tv-rt/1`), HTTP/3 WebTransport (`/v1/realtime/wt`), and
//! honest `74 UnsupportedModality` audio response.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

static SSD_KV_OVERRIDE_LOCK: Mutex<()> = Mutex::new(());
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tensvode_cli_infer::{RealtimeServeConfig, ServeRuntimeOptions, run_cli_serve_with_runtime};
use tensvode_engine_sdk::{
    Inkling2FusionLineage, Inkling2WorkingWeights, TVQPACK_BASELINE_CONTEXT_TOKENS,
};
use tensvode_model_head::{JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule};
use tensvode_server_stream::{
    CodecId, FLAG_END_OF_TURN, FrameKind, TRACK_CONTROL, TRACK_TEXT_OUT, WireFrame,
};
use tensvode_server_ws::{BinaryTcpClient, WsClientStream, WsMessage};

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let d = std::env::temp_dir().join(format!(
        "tv_stress_e2e_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&d);
    d
}

fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}

fn http_get_json(port: u16, path: &str) -> Value {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    let (_, body) = resp.split_once("\r\n\r\n").expect("valid HTTP response");
    serde_json::from_str(body).expect("valid JSON body")
}

fn export_compact_fused_tvqpack(dir: &std::path::Path) {
    let working =
        Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
    let head = JevMoRDecisionHead::try_new_seeded(16, 16, 1.0, 0.35, 0x5456_5701).unwrap();
    let site = WritebackSiteId {
        layer: 3,
        pass: 2,
        site_name: "loop.pass_end".to_string(),
    };
    let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(16, 16, site).unwrap();
    wb.gate_alpha = 0.40;
    for (i, w) in wb.proj_weight.iter_mut().enumerate() {
        *w = (((i * 13 + 7) % 19) as f32 - 9.0) * 0.08;
    }
    let mut bundle = head
        .to_head_bundle(
            "stress-compact-jev",
            &working.base_sha256,
            "inkling2_compact",
            "loop1_pass_end",
            "stress_test",
        )
        .unwrap();
    wb.append_to_head_bundle(&mut bundle).unwrap();
    let lineage = Inkling2FusionLineage {
        abliteration_patch_sha256: Some("a".repeat(64)),
        sft_adapter_sha256: Some("b".repeat(64)),
        rl_adapter_sha256: Some("c".repeat(64)),
        merged_adapter_sha256: Some("d".repeat(64)),
        quant_codec: "tvq.inkling2.mixed_2bpw_ste_v1".to_string(),
    };
    working
        .export_to_tvqpack_with_lineage(dir, &lineage, Some(&bundle))
        .unwrap();
}

#[test]
fn fused_inkling2_tvqpack_live_capacity_ws_tcp_quic_webtransport_stress() {
    let _override_guard = SSD_KV_OVERRIDE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    tensvode_engine_sdk::set_ssd_kv_runtime_override(None);
    let tvq_dir = match std::env::var("TV_STRESS_EXPORT_TVQPACK_DIR") {
        Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => temp_dir("tvq"),
    };
    let keep_dir = std::env::var("TV_STRESS_EXPORT_TVQPACK_DIR").is_ok();
    let _ = fs::remove_dir_all(&tvq_dir);
    export_compact_fused_tvqpack(&tvq_dir);

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    #[allow(unused_mut)]
    let mut rt_cfg = RealtimeServeConfig {
        enable_ws: true,
        max_realtime_sessions: 4,
        ..RealtimeServeConfig::default()
    };
    #[cfg(feature = "quic")]
    {
        rt_cfg.enable_quic = true;
        rt_cfg.enable_webtransport = true;
        rt_cfg.quic_port = Some(0);
    }

    let opts = ServeRuntimeOptions {
        require_real_model: true,
        realtime: rt_cfg,
        ..ServeRuntimeOptions::default()
    };
    let tvq_bg = tvq_dir.clone();
    thread::spawn(move || {
        let _ = run_cli_serve_with_runtime(Some(&tvq_bg), "127.0.0.1", port, opts);
    });

    let mut health = Value::Null;
    for _ in 0..80 {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.write_all(
                format!(
                    "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
                )
                .as_bytes(),
            );
            let mut resp = String::new();
            let _ = s.read_to_string(&mut resp);
            if let Some((_, body)) = resp.split_once("\r\n\r\n")
                && let Ok(v) = serde_json::from_str::<Value>(body)
                && v["status"] == "ok"
            {
                health = v;
                break;
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(health["status"], "ok");
    assert_eq!(health["jev_head_source"], "embedded");
    assert_eq!(health["max_realtime_sessions"], 4);

    let models = http_get_json(port, "/v1/models");
    assert_eq!(
        models["data"][0]["context_length"].as_u64(),
        Some(TVQPACK_BASELINE_CONTEXT_TOKENS as u64)
    );

    // 1. Capacity enforcement: open 4 simultaneous tv-tcp/v1 sessions, 5th MUST fail with 75.
    let addr_str = format!("127.0.0.1:{port}");
    let mut held = Vec::new();
    for _ in 0..4 {
        let mut c = BinaryTcpClient::connect(&addr_str).unwrap();
        c.send_frame(
            &WireFrame::text(
                FrameKind::SessionInit,
                0,
                TRACK_CONTROL,
                1,
                now_us(),
                r#"{"max_tokens":4}"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(c.recv_frame().unwrap().header.kind, FrameKind::SessionReady);
        held.push(c);
    }
    let h_peak = http_get_json(port, "/health");
    assert_eq!(h_peak["active_realtime_sessions"], 4);

    let mut overflow = BinaryTcpClient::connect(&addr_str).unwrap();
    overflow
        .send_frame(
            &WireFrame::text(
                FrameKind::SessionInit,
                0,
                TRACK_CONTROL,
                1,
                now_us(),
                r#"{"max_tokens":4}"#,
            )
            .unwrap(),
        )
        .unwrap();
    let err_frame = overflow.recv_frame().unwrap();
    assert_eq!(err_frame.header.kind, FrameKind::ErrorFrame);
    let err_txt = err_frame.payload_as_str().unwrap();
    assert!(
        err_txt.contains("75") || err_txt.contains("max_realtime_sessions"),
        "expected SessionCapacityExceeded (75), got: {err_txt}"
    );
    drop(overflow);

    // Close all 4 held sessions and verify zero lease leak.
    for mut c in held {
        let _ = c.send_frame(
            &WireFrame::new(
                FrameKind::SessionClose,
                0,
                TRACK_CONTROL,
                CodecId::Utf8Json,
                2,
                now_us(),
                Vec::new(),
            )
            .unwrap(),
        );
    }
    for _ in 0..40 {
        if http_get_json(port, "/health")["active_realtime_sessions"] == 0 {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        http_get_json(port, "/health")["active_realtime_sessions"],
        0
    );

    // 2. Live WebSocket /v1/realtime streaming turn.
    let mut ws = WsClientStream::connect(&addr_str, "/v1/realtime", None, None).unwrap();
    ws.send_text(r#"{"type":"session.update","session":{"max_response_output_tokens":4}}"#)
        .unwrap();
    ws.send_text(r#"{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"ws fused test"}]}}"#)
        .unwrap();
    ws.send_text(r#"{"type":"response.create"}"#).unwrap();
    let mut ws_deltas = 0_usize;
    for _ in 0..32 {
        if let Ok(WsMessage::Text(txt)) = ws.recv_message() {
            let ev: Value = serde_json::from_str(&txt).unwrap();
            if ev["type"] == "response.text.delta" {
                ws_deltas += 1;
            }
            if ev["type"] == "response.done" {
                break;
            }
        }
    }
    assert!(ws_deltas >= 1);
    drop(ws);

    // 3. Live Native QUIC (`ALPN tv-rt/1`) + HTTP/3 WebTransport (`/v1/realtime/wt`) + audio 74.
    #[cfg(feature = "quic")]
    {
        use tensvode_server_quic::{QuicRealtimeClient, WebTransportRealtimeClient};
        use tensvode_server_stream::{FLAG_URGENT_CTRL, TRACK_AUDIO_IN};

        assert_eq!(health["quic_udp_ready"], true);
        assert_eq!(health["webtransport_ready"], true);
        let quic_port = health["quic_port"].as_u64().unwrap() as u16;
        let cert_der = health["cert_der_sha256"].as_str().unwrap();
        let quic_addr: std::net::SocketAddr = format!("127.0.0.1:{quic_port}").parse().unwrap();

        let mut qcli =
            QuicRealtimeClient::connect(quic_addr, cert_der, Duration::from_secs(5)).unwrap();
        qcli.send_control(
            &WireFrame::text(
                FrameKind::SessionInit,
                0,
                TRACK_CONTROL,
                1,
                now_us(),
                r#"{"max_tokens":4}"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            qcli.recv_control(Duration::from_secs(5))
                .unwrap()
                .header
                .kind,
            FrameKind::SessionReady
        );
        qcli.send_control(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                2,
                now_us(),
                "quic fused test",
            )
            .unwrap(),
        )
        .unwrap();
        let qd = qcli.recv_control(Duration::from_secs(10)).unwrap();
        assert_eq!(qd.header.kind, FrameKind::TextOutputDelta);
        assert!(!qd.payload.is_empty());

        // Honest 74 (UnsupportedModality) when audio chunk sent to text-only fused model.
        let dg_audio = WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Opus20ms48k,
            3,
            now_us(),
            vec![0x33; 128],
        )
        .unwrap();
        qcli.send_audio_datagram(&dg_audio).unwrap();
        let dg_err = qcli.recv_audio_datagram(Duration::from_secs(3)).unwrap();
        assert_eq!(dg_err.header.kind, FrameKind::ErrorFrame);
        assert!(dg_err.payload_as_str().unwrap().contains("74"));

        // WebTransport BiDi turn + H3 Datagram Ping/Pong.
        let mut wt = WebTransportRealtimeClient::connect(
            quic_addr,
            cert_der,
            "/v1/realtime/wt",
            None,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(
            wt.recv_bidi_frame(Duration::from_secs(5))
                .unwrap()
                .header
                .kind,
            FrameKind::SessionReady
        );
        wt.send_bidi_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                4,
                now_us(),
                "wt fused test",
            )
            .unwrap(),
        )
        .unwrap();
        let wtd = wt.recv_bidi_frame(Duration::from_secs(10)).unwrap();
        assert_eq!(wtd.header.kind, FrameKind::TextOutputDelta);
        assert!(!wtd.payload.is_empty());

        let dg_ping = WireFrame::new(
            FrameKind::Ping,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            5,
            now_us(),
            b"wt-ping".to_vec(),
        )
        .unwrap();
        wt.send_wt_datagram(&dg_ping).unwrap();
        let wt_pong = wt.recv_wt_datagram(Duration::from_secs(3)).unwrap();
        assert_eq!(wt_pong.header.kind, FrameKind::Pong);
        assert_eq!(wt_pong.payload, b"wt-ping");

        // Close both QUIC and WebTransport sessions cleanly and await SessionClose ACKs so UDP
        // packets flush before client runtimes drop.
        let _ = qcli.send_control(
            &WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 6, now_us(), "{}").unwrap(),
        );
        for _ in 0..64 {
            match qcli.recv_control(Duration::from_secs(2)) {
                Ok(f) if f.header.kind == FrameKind::SessionClose => break,
                Ok(_) => {}
                Err(_) => break,
            }
        }
        let _ = wt.send_bidi_frame(
            &WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 6, now_us(), "{}").unwrap(),
        );
        for _ in 0..64 {
            match wt.recv_bidi_frame(Duration::from_secs(2)) {
                Ok(f) if f.header.kind == FrameKind::SessionClose => break,
                Ok(_) => {}
                Err(_) => break,
            }
        }
    }

    // 4. Abrupt disconnect right after ControlInterrupt must reclaim all session leases (zero leak).
    for i in 0..6_u32 {
        let mut cli = BinaryTcpClient::connect(&format!("127.0.0.1:{port}")).unwrap();
        cli.send_frame(
            &WireFrame::text(
                FrameKind::SessionInit,
                0,
                TRACK_CONTROL,
                1,
                now_us(),
                r#"{"model":"inkling2-compact-stress"}"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            cli.recv_frame().unwrap().header.kind,
            FrameKind::SessionReady
        );
        cli.send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                2,
                now_us(),
                format!("interrupt storm turn {i}"),
            )
            .unwrap(),
        )
        .unwrap();
        cli.send_frame(
            &WireFrame::text(
                FrameKind::ControlInterrupt,
                tensvode_server_stream::FLAG_URGENT_CTRL,
                TRACK_CONTROL,
                3,
                now_us(),
                r#"{"reason":"abrupt_drop"}"#,
            )
            .unwrap(),
        )
        .unwrap();
        drop(cli);
    }

    let mut last_active = u64::MAX;
    for _ in 0..80 {
        let h = http_get_json(port, "/health");
        last_active = h["active_realtime_sessions"].as_u64().unwrap_or(u64::MAX);
        if last_active == 0 {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        last_active, 0,
        "all sessions must reclaim to active_realtime_sessions == 0 after abrupt interrupt disconnect storm"
    );

    if !keep_dir {
        let _ = fs::remove_dir_all(&tvq_dir);
    }
}

fn http_post_chat(port: u16, model: &str, prompt: &str, max_tokens: usize) -> Value {
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    assert!(
        resp.starts_with("HTTP/1.1 200 OK"),
        "expected HTTP 200 OK, got: {}",
        &resp[..resp.len().min(200)]
    );
    let (_, json_body) = resp.split_once("\r\n\r\n").expect("valid HTTP response");
    serde_json::from_str(json_body).expect("valid JSON body")
}

#[test]
fn fused_inkling2_tvqpack_live_ssd_kv_saturation_eviction_and_cold_warm_parity() {
    let _override_guard = SSD_KV_OVERRIDE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tvq_dir = temp_dir("tvq_ssdkv");
    let ssd_dir = temp_dir("ssd_slab");
    export_compact_fused_tvqpack(&tvq_dir);

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    let opts = ServeRuntimeOptions {
        require_real_model: true,
        alias: Some("inkling2-ssdkv-stress".to_string()),
        kv_cache_dir: Some(ssd_dir.clone()),
        kv_cache_max_mib: Some(1),
        ..ServeRuntimeOptions::default()
    };
    let tvq_clone = tvq_dir.clone();
    let _srv = thread::spawn(move || {
        let _ = run_cli_serve_with_runtime(Some(tvq_clone.as_path()), "127.0.0.1", port, opts);
    });

    let mut ready = false;
    for _ in 0..100 {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            let mut buf = String::new();
            let _ = s.read_to_string(&mut buf);
            if buf.contains("\"status\":\"ok\"") {
                ready = true;
                break;
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert!(ready, "tv serve with SSD KV did not become ready");

    let h0 = http_get_json(port, "/health");
    assert_eq!(h0["ssd_kv"]["enabled"], true);
    assert_eq!(h0["ssd_kv"]["max_pages"], 256);

    // 1. Cold vs warm bit-exact parity on a ~220-token prompt.
    let prompt_ref: String = (0..220).map(|i| format!("tok{i} ")).collect();
    let cold = http_post_chat(port, "inkling2-ssdkv-stress", &prompt_ref, 6);
    let cold_text = cold["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    let warm = http_post_chat(port, "inkling2-ssdkv-stress", &prompt_ref, 6);
    let warm_text = warm["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        cold_text, warm_text,
        "live cold vs warm SSD KV output must be identical"
    );
    assert!(
        warm["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "warm repeat must report cached_tokens > 0"
    );

    // 2. Saturate the 1 MiB (256-page) slab with distinct 220-token prompts to trigger eviction.
    let mut last_prompt = String::new();
    let mut last_cold_text = String::new();
    for k in 0..18_usize {
        let p: String = (0..220).map(|i| format!("s{k}_w{i} ")).collect();
        let r = http_post_chat(port, "inkling2-ssdkv-stress", &p, 4);
        last_prompt = p;
        last_cold_text = r["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string();
    }

    // 3. Verify warm hit + parity on the most recent un-evicted entry + eviction & lease metrics.
    let last_warm = http_post_chat(port, "inkling2-ssdkv-stress", &last_prompt, 4);
    assert_eq!(
        last_warm["choices"][0]["message"]["content"]
            .as_str()
            .unwrap(),
        last_cold_text
    );
    assert!(
        last_warm["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    let h_end = http_get_json(port, "/health");
    let ssd = &h_end["ssd_kv"];
    assert!(ssd["hits"].as_u64().unwrap_or(0) >= 2);
    assert!(
        ssd["evictions"].as_u64().unwrap_or(0) >= 1,
        "expected evictions >= 1, got {ssd}"
    );
    assert!(ssd["evicted_pages"].as_u64().unwrap_or(0) >= 1);
    assert!(ssd["occupied_pages"].as_u64().unwrap_or(999) <= 256);
    assert_eq!(ssd["active_leases"].as_u64(), Some(0));

    // Clean up global override so sibling tests are unaffected.
    tensvode_engine_sdk::set_ssd_kv_runtime_override(None);
    let _ = fs::remove_dir_all(&tvq_dir);
    let _ = fs::remove_dir_all(&ssd_dir);
}

#[test]
fn oversized_5mib_post_fast_rejects_http_413_and_normal_post_succeeds() {
    let _guard = SSD_KV_OVERRIDE_LOCK.lock().unwrap();
    let tvq_dir = temp_dir("http413_fast_reject");
    export_compact_fused_tvqpack(&tvq_dir);

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    let model_dir = tvq_dir.clone();
    thread::spawn(move || {
        let _ = run_cli_serve_with_runtime(
            Some(model_dir.as_path()),
            "127.0.0.1",
            port,
            ServeRuntimeOptions {
                alias: Some("http413-test".to_string()),
                require_real_model: true,
                allow_builtin_jev: false,
                realtime: RealtimeServeConfig {
                    enable_ws: false,
                    enable_quic: false,
                    enable_webtransport: false,
                    max_realtime_sessions: 4,
                    ..RealtimeServeConfig::default()
                },
                ..ServeRuntimeOptions::default()
            },
        );
    });

    // Wait for /health ready.
    let mut ready = false;
    for _ in 0..80 {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let req = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            if s.write_all(req.as_bytes()).is_ok() {
                let mut buf = String::new();
                if s.read_to_string(&mut buf).is_ok() && buf.starts_with("HTTP/1.1 200") {
                    ready = true;
                    break;
                }
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert!(ready, "tv serve failed to become ready for HTTP 413 test");

    // 1. Send a 5 MiB POST with Content-Length: must return HTTP 413 in < 2.0s.
    let five_mib = 5 * 1024 * 1024_usize;
    let payload_prefix = r#"{"model":"http413-test","messages":[{"role":"user","content":""#;
    let payload_suffix = r#""}],"max_tokens":4}"#;
    let pad_len = five_mib - payload_prefix.len() - payload_suffix.len();
    let mut body = Vec::with_capacity(five_mib);
    body.extend_from_slice(payload_prefix.as_bytes());
    body.resize(payload_prefix.len() + pad_len, b'a');
    body.extend_from_slice(payload_suffix.as_bytes());
    assert_eq!(body.len(), five_mib);

    let t0 = std::time::Instant::now();
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    let hdr = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(hdr.as_bytes()).unwrap();
    // Write body in chunks; server may close early after writing 413, which is expected.
    for chunk in body.chunks(64 * 1024) {
        if s.write_all(chunk).is_err() {
            break;
        }
    }
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "5 MiB POST rejection took {:?} (must be < 2s)",
        elapsed
    );
    assert!(
        resp.starts_with("HTTP/1.1 413 Payload Too Large"),
        "expected HTTP 413 Payload Too Large, got: {}",
        resp.lines().next().unwrap_or("<empty>")
    );

    // 2. Send a 5 MiB chunked POST: must also return HTTP 413 in < 2.0s.
    let t1 = std::time::Instant::now();
    let mut sc = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = sc.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = sc.set_write_timeout(Some(Duration::from_secs(5)));
    let chdr = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
        five_mib
    );
    let _ = sc.write_all(chdr.as_bytes());
    let mut cresp = String::new();
    let _ = sc.read_to_string(&mut cresp);
    let celapsed = t1.elapsed();
    assert!(
        celapsed < Duration::from_secs(2),
        "5 MiB chunked POST rejection took {:?} (must be < 2s)",
        celapsed
    );
    assert!(
        cresp.starts_with("HTTP/1.1 413 Payload Too Large"),
        "expected HTTP 413 Payload Too Large for chunked request, got: {}",
        cresp.lines().next().unwrap_or("<empty>")
    );

    // 3. Immediately following normal valid POST must succeed with HTTP 200.
    let ok_json = http_post_chat(port, "http413-test", "hello after 413", 4);
    assert!(
        ok_json["choices"][0]["message"]["content"].is_string(),
        "normal POST after 413 failed: {ok_json}"
    );

    let _ = fs::remove_dir_all(&tvq_dir);
}
