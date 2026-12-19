//! Coordinated Full-Stack Real End-to-End Integration Test for DeepSeek-V4.1-Flash-1214 (DS41):
//!
//! Mounts a real multi-shard DS41 model (`layers.0..7` + 4-stream HC + dual Engram L1/L4 +
//! 3-stage `mtp.0..2` DSpark drafter + 1M context baseline) inside live `tv serve` with
//! `--enable-ws --enable-quic --enable-webtransport --trajectory-out`, and simultaneously verifies:
//! 1. `GET /health` (`backend`, `tcp_ws_ready`, `quic_udp_ready`, `webtransport_ready`,
//!    `cert_der_sha256`, `max_datagram_payload_bytes = 1126`)
//! 2. `POST /v1/chat/completions` (`stream: true`) live SSE streaming from DS41 DSpark + Verify
//! 3. Live WebSocket `/v1/realtime` Turn 1 DSpark+Verify -> live mid-turn barge-in
//!    `conversation.item.truncate` -> real `Ds41RealtimeSession` O(1) rollback (`ds41_rollbacks >= 1`)
//!    -> Turn 2 persistent 1M continuation!
//! 4. Live same-port Binary TCP (`tv-tcp/v1`) DS41 streaming turn
//! 5. Live Native QUIC (`ALPN tv-rt/1`): Control Stream 0 DS41 turn + RFC 9221 Datagram Ping/Pong
//!    + honest `74 (E_RT_UNSUPPORTED_MODALITY)` on audio + Per-Frame Video `0x1001` stale drop
//!    + NAT port migration + 0-RTT fast reconnect
//! 6. Live HTTP/3 WebTransport (`/v1/realtime/wt`): BiDi DS41 streaming turn + H3 Datagram
//! 7. Live PRX RSI `prx-trajectory-v1` JSONL recording verification on disk.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tensvode_cli_infer::{RealtimeServeConfig, ServeRuntimeOptions, run_cli_serve_with_runtime};
use tensvode_server_core::TrajectoryTapConfig;
use tensvode_server_stream::{
    CodecId, FLAG_END_OF_TURN, FrameKind, PRX_TRAJECTORY_SCHEMA_V1, TRACK_CONTROL, TRACK_TEXT_OUT,
    WireFrame,
};
use tensvode_server_ws::{BinaryTcpClient, WsClientStream, WsMessage};

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let d = std::env::temp_dir().join(format!(
        "tv_ds41_synergy_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&d);
    d
}

fn find_synthetic_generator() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../cases/ds41/generate_synthetic_ds41.py")
        .canonicalize()
        .expect("cases/ds41/generate_synthetic_ds41.py must exist")
}

fn find_python3() -> &'static str {
    if PathBuf::from("/opt/homebrew/bin/python3").is_file() {
        "/opt/homebrew/bin/python3"
    } else {
        "python3"
    }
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

fn http_post_sse(port: u16, path: &str, body_json: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_json}",
        body_json.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    resp
}

#[test]
fn ds41_full_stack_synergy_sse_ws_bargein_tcp_quic_webtransport_and_prx_trajectory() {
    let hf_dir = temp_dir("hf");
    let traj_dir = temp_dir("traj");
    fs::create_dir_all(&traj_dir).unwrap();
    let traj_file = traj_dir.join("ds41_live_trajectories.jsonl");

    let status = Command::new(find_python3())
        .arg(find_synthetic_generator())
        .arg("--out")
        .arg(&hf_dir)
        .arg("--seed")
        .arg("4188")
        .status()
        .expect("failed running generate_synthetic_ds41.py");
    assert!(status.success(), "synthetic DS41 generator failed");

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    #[allow(unused_mut)]
    let mut rt_cfg = RealtimeServeConfig {
        enable_ws: true,
        trajectory: TrajectoryTapConfig {
            output_path: Some(traj_file.clone()),
            ..TrajectoryTapConfig::default()
        },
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

    let hf_serve = hf_dir.clone();
    thread::spawn(move || {
        let _ = run_cli_serve_with_runtime(Some(&hf_serve), "127.0.0.1", port, opts);
    });

    // Wait for live DS41 server to finish loading & bind all sockets.
    let mut ready = false;
    for _ in 0..80 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert!(ready, "live DS41 tv serve failed to bind port {port}");

    // 1. Verify `/health` reports real DS41 backend + 1M context + realtime endpoints.
    let health0 = http_get_json(port, "/health");
    assert_eq!(health0["status"], "ok");
    assert_eq!(health0["is_demo"], false);
    assert!(
        health0["backend"].as_str().unwrap().contains("ds41-"),
        "expected real *ds41-* backend, got {health0}"
    );
    assert_eq!(health0["tcp_ws_ready"], true);
    assert_eq!(health0["max_datagram_payload_bytes"], 1126);

    let models = http_get_json(port, "/v1/models");
    assert_eq!(models["data"][0]["context_length"], 1_048_576);

    // 2. Live OpenAI SSE streaming `/v1/chat/completions` (`stream: true`) via DS41 DSpark+Verify!
    let sse_resp = http_post_sse(
        port,
        "/v1/chat/completions",
        r#"{"model":"ds41","stream":true,"max_tokens":10,"temperature":0.0,"messages":[{"role":"user","content":"Hello DeepSeek V4.1 SSE"}]}"#,
    );
    assert!(
        sse_resp.starts_with("HTTP/1.1 200 OK"),
        "SSE HTTP failed: {sse_resp}"
    );
    let delta_chunks = sse_resp
        .lines()
        .filter(|l| l.starts_with("data: {") && l.contains("\"delta\""))
        .count();
    assert!(
        delta_chunks >= 2,
        "expected incremental per-token SSE deltas from DS41, got {delta_chunks}: {sse_resp}"
    );
    assert!(sse_resp.contains("data: [DONE]"));

    // 3. Live WebSocket `/v1/realtime`: Turn 1 DS41 DSpark+Verify -> live mid-turn barge-in
    //    `conversation.item.truncate` -> real O(1) rollback -> Turn 2 persistent 1M continuation!
    let mut ws =
        WsClientStream::connect(&format!("127.0.0.1:{port}"), "/v1/realtime", None, None).unwrap();
    let created = ws.recv_message().unwrap();
    assert!(matches!(created, WsMessage::Text(ref s) if s.contains("session.created")));

    ws.send_text(r#"{"type":"conversation.item.create","text":"Turn one DS41 realtime test"}"#)
        .unwrap();
    ws.send_text(r#"{"type":"response.create"}"#).unwrap();

    // Receive at least 3 streamed DS41 deltas then barge-in truncate to audio_end_ms = 80 (2 tokens)!
    let mut ws_t1_deltas = 0_usize;
    while ws_t1_deltas < 3 {
        let msg = ws.recv_message().unwrap();
        match msg {
            WsMessage::Text(ref s) if s.contains("response.text.delta") => {
                ws_t1_deltas += 1;
            }
            WsMessage::Text(ref s) if s.contains("response.done") => {
                break;
            }
            WsMessage::Text(ref s) if s.contains("\"type\":\"error\"") => {
                panic!("unexpected WS error during Turn 1: {s}");
            }
            other => {
                eprintln!("[ws-t1] ignoring frame: {other:?}");
            }
        }
    }
    assert!(
        ws_t1_deltas >= 2,
        "expected >= 2 Turn 1 deltas, got {ws_t1_deltas}"
    );
    ws.send_text(
        r#"{"type":"conversation.item.truncate","item_id":"resp_1","content_index":0,"audio_end_ms":80}"#,
    )
    .unwrap();
    let mut got_barge_done = false;
    for _ in 0..200 {
        if let WsMessage::Text(s) = ws.recv_message().unwrap()
            && s.contains("response.done")
        {
            got_barge_done = true;
            break;
        }
    }
    assert!(
        got_barge_done,
        "expected response.done after DS41 barge-in truncate"
    );

    // Turn 2 continuation on the SAME persistent 1M `Ds41RealtimeSession` after O(1) rollback!
    ws.send_text(r#"{"type":"conversation.item.create","text":"Turn two after rollback"}"#)
        .unwrap();
    ws.send_text(r#"{"type":"response.create"}"#).unwrap();
    let mut ws_t2_deltas = 0_usize;
    for _ in 0..200 {
        if let WsMessage::Text(s) = ws.recv_message().unwrap() {
            if s.contains("response.text.delta") {
                ws_t2_deltas += 1;
                if ws_t2_deltas >= 3 {
                    break;
                }
            } else if s.contains("response.done") {
                break;
            }
        }
    }
    assert!(
        ws_t2_deltas >= 1,
        "expected Turn 2 DS41 continuation deltas after O(1) rollback"
    );
    ws.close().unwrap();

    // Verify `/health` counters prove real DS41 DSpark verify cycles AND O(1) rollback executed!
    let health1 = http_get_json(port, "/health");
    assert!(
        health1["ds41_verify_cycles"].as_u64().unwrap() >= 1,
        "expected ds41_verify_cycles >= 1, got {health1}"
    );
    assert!(
        health1["ds41_rollbacks"].as_u64().unwrap() >= 1,
        "expected ds41_rollbacks >= 1 after barge-in truncate, got {health1}"
    );

    // 4. Live same-port Binary TCP (`tv-tcp/v1`) running real DS41 streaming turn!
    let mut tcp = BinaryTcpClient::connect(&format!("127.0.0.1:{port}")).unwrap();
    tcp.send_frame(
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
        tcp.recv_frame().unwrap().header.kind,
        FrameKind::SessionReady
    );
    tcp.send_frame(
        &WireFrame::text(
            FrameKind::TextInputDelta,
            FLAG_END_OF_TURN,
            TRACK_TEXT_OUT,
            2,
            now_us(),
            "binary-tcp ds41",
        )
        .unwrap(),
    )
    .unwrap();
    let mut tcp_deltas = 0_usize;
    loop {
        let f = tcp.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            if !f.payload.is_empty() {
                tcp_deltas += 1;
            }
            if (f.header.flags & FLAG_END_OF_TURN) != 0 {
                break;
            }
        }
    }
    assert!(tcp_deltas >= 1);
    let _ = tcp.send_frame(
        &WireFrame::new(
            FrameKind::SessionClose,
            0,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            3,
            now_us(),
            Vec::new(),
        )
        .unwrap(),
    );

    // 5 & 6. Live Native QUIC (`ALPN tv-rt/1`) + HTTP/3 WebTransport (`/v1/realtime/wt`)!
    #[cfg(feature = "quic")]
    {
        use tensvode_server_quic::{QuicRealtimeClient, WebTransportRealtimeClient};
        use tensvode_server_stream::{FLAG_URGENT_CTRL, TRACK_AUDIO_IN, TRACK_VIDEO_IN};

        assert_eq!(health1["quic_udp_ready"], true);
        assert_eq!(health1["webtransport_ready"], true);
        let quic_port = health1["quic_port"].as_u64().unwrap() as u16;
        let cert_der = health1["cert_der_sha256"].as_str().unwrap();
        assert_eq!(cert_der.len(), 64);
        let quic_addr: std::net::SocketAddr = format!("127.0.0.1:{quic_port}").parse().unwrap();

        // 5a. Native QUIC Control Stream 0 real DS41 turn
        let mut qcli =
            QuicRealtimeClient::connect(quic_addr, cert_der, Duration::from_secs(5)).unwrap();
        qcli.send_control(
            &WireFrame::text(FrameKind::SessionInit, 0, TRACK_CONTROL, 1, now_us(), "{}").unwrap(),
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
                "quic ds41 live",
            )
            .unwrap(),
        )
        .unwrap();
        let q_delta = qcli.recv_control(Duration::from_secs(10)).unwrap();
        assert_eq!(q_delta.header.kind, FrameKind::TextOutputDelta);
        assert!(!q_delta.payload.is_empty());

        // 5b. RFC 9221 Datagram Ping/Pong + honest 74 (UnsupportedModality) for audio on DS41!
        let dg_ping = WireFrame::new(
            FrameKind::Ping,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            10,
            now_us(),
            b"ds41-dg".to_vec(),
        )
        .unwrap();
        qcli.send_audio_datagram(&dg_ping).unwrap();
        let dg_pong = qcli.recv_audio_datagram(Duration::from_secs(3)).unwrap();
        assert_eq!(dg_pong.header.kind, FrameKind::Pong);
        assert_eq!(dg_pong.payload, b"ds41-dg");

        let dg_audio = WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Opus20ms48k,
            11,
            now_us(),
            vec![0x42; 200],
        )
        .unwrap();
        qcli.send_audio_datagram(&dg_audio).unwrap();
        let dg_err = qcli.recv_audio_datagram(Duration::from_secs(3)).unwrap();
        assert_eq!(dg_err.header.kind, FrameKind::ErrorFrame);
        assert!(dg_err.payload_as_str().unwrap().contains("74"));

        // 5c. Per-Frame Video Uni Stream stale drop -> STOP_CODE_STALE_FRAME (0x1001)!
        let stale_vid = WireFrame::new(
            FrameKind::VideoFrameChunk,
            0,
            TRACK_VIDEO_IN,
            CodecId::Jpeg,
            12,
            now_us().saturating_sub(2_000_000),
            vec![0xAB; 2048],
        )
        .unwrap();
        assert!(
            qcli.send_video_uni_frame(&stale_vid, Duration::from_secs(1))
                .unwrap()
        );

        // 5d. NAT port migration + 0-RTT fast reconnect!
        let _ = qcli.rebind_udp_port().unwrap();
        qcli.send_audio_datagram(&dg_ping).unwrap();
        assert_eq!(
            qcli.recv_audio_datagram(Duration::from_secs(3))
                .unwrap()
                .header
                .kind,
            FrameKind::Pong
        );
        assert!(
            qcli.reconnect_0rtt(quic_addr, Duration::from_secs(5))
                .unwrap()
        );

        // 6. Live HTTP/3 WebTransport (`/v1/realtime/wt`) BiDi DS41 turn + H3 Datagram!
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
                20,
                now_us(),
                "webtransport ds41 live",
            )
            .unwrap(),
        )
        .unwrap();
        let wt_delta = wt.recv_bidi_frame(Duration::from_secs(30)).unwrap();
        assert_eq!(wt_delta.header.kind, FrameKind::TextOutputDelta);
        assert!(!wt_delta.payload.is_empty());

        wt.send_wt_datagram(&dg_ping).unwrap();
        let wt_pong = wt.recv_wt_datagram(Duration::from_secs(3)).unwrap();
        assert_eq!(wt_pong.header.kind, FrameKind::Pong);
        assert_eq!(wt_pong.payload, b"ds41-dg");
    }

    // 7. Live PRX RSI `prx-trajectory-v1` JSONL verification on disk!
    let mut traj_raw = String::new();
    for _ in 0..100 {
        if let Ok(raw) = fs::read_to_string(&traj_file) {
            let count = raw.lines().filter(|l| !l.trim().is_empty()).count();
            traj_raw = raw;
            if count >= 2 {
                break;
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    let lines: Vec<&str> = traj_raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        lines.len() >= 2,
        "expected >= 2 live PRX trajectory records, got {}",
        lines.len()
    );
    let mut saw_barge = false;
    for line in &lines {
        let rec: Value = serde_json::from_str(line).unwrap();
        assert_eq!(rec["schema"], PRX_TRAJECTORY_SCHEMA_V1);
        if rec["event_kind"] == "barge_in_truncated" {
            saw_barge = true;
        }
    }
    assert!(
        saw_barge,
        "expected live barge_in_truncated PRX trajectory record in {traj_raw}"
    );

    let health_final = http_get_json(port, "/health");
    eprintln!(
        "DS41_FULL_STACK_SYNERGY_PASS: backend={} sse_deltas={} ws_t1={} ws_t2={} verify_cycles={} rollbacks={} traj_records={}",
        health_final["backend"],
        delta_chunks,
        ws_t1_deltas,
        ws_t2_deltas,
        health_final["ds41_verify_cycles"],
        health_final["ds41_rollbacks"],
        lines.len()
    );

    let _ = fs::remove_dir_all(&hf_dir);
    let _ = fs::remove_dir_all(&traj_dir);
}
