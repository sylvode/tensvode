//! End-to-end live verification suite for Tensvode Real-Time Full-Duplex Streaming Architecture
//! (`tensvode_realtime_streaming_tcp_quic_spec_v1.1.md`, RT01–RT22).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use serde_json::Value;
use tensvode_cli_core::{execute_tv_cli, map_error_to_exit_code};
use tensvode_cli_infer::{RealtimeServeConfig, ServeRuntimeOptions, run_cli_serve_with_runtime};
use tensvode_core_error::{CoreError, RealtimeErrorCode};

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn rt01_exit_codes_70_to_84_and_cli_realtime_serve_flag_validation() {
    for (idx, code) in RealtimeErrorCode::ALL.iter().enumerate() {
        let err = CoreError::realtime(*code, "rt01-e2e", "check");
        assert_eq!(map_error_to_exit_code(&err), 70 + idx as u8);
        assert_eq!(err.cli_exit_code(), 70 + idx as u8);
    }

    // Invalid prefill chunk tokens (< 256) rejected cleanly
    let bad = execute_tv_cli(&args(&[
        "tv",
        "serve",
        "--prefill-chunk-tokens",
        "64",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
    ]))
    .unwrap_err();
    assert_eq!(map_error_to_exit_code(&bad), 2);
}

#[test]
fn rt04_rt08_cli_bench_realtime_truncate_parity_passes_bit_exact() {
    let raw = execute_tv_cli(&args(&[
        "tv",
        "bench",
        "realtime",
        "--mode",
        "truncate-parity",
        "--sessions",
        "3",
    ]))
    .unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["mode"], "truncate-parity");
    assert_eq!(v["sessions"], 3);
    assert_eq!(v["passed"], true);
    assert!(v["max_logit_diff"].as_f64().unwrap() < 1e-6);
    assert!(v["max_replayed_tokens"].as_u64().unwrap() < 16);
    assert_eq!(v["cuda_graph_invalidations"], 3);
}

#[cfg(feature = "quic")]
#[test]
fn rt11_rt12_cli_bench_realtime_hol_loss_5pct_and_webtransport_smoke_live() {
    // RT11: Real 5% UDP loss proxy comparing QUIC datagram P99 vs TCP HoL P99
    let hol_raw = execute_tv_cli(&args(&[
        "tv",
        "bench",
        "realtime",
        "--url",
        "quic://127.0.0.1",
        "--mode",
        "hol-loss-5pct",
        "--sessions",
        "2",
    ]))
    .unwrap();
    let hol: Value = serde_json::from_str(&hol_raw).unwrap();
    assert_eq!(hol["passed"], true, "hol-loss-5pct receipt: {hol}");
    assert!(hol["quic_p99_ms"].as_f64().unwrap() < hol["tcp_hol_p99_ms"].as_f64().unwrap());

    // RT12 & RT15: Real HTTP/3 WebTransport BiDi + H3 Datagram + STOP_CODE_STALE_FRAME 0x1001
    let wt_raw = execute_tv_cli(&args(&[
        "tv",
        "bench",
        "realtime",
        "--url",
        "https://127.0.0.1/v1/realtime/wt",
        "--mode",
        "webtransport-smoke",
    ]))
    .unwrap();
    let wt: Value = serde_json::from_str(&wt_raw).unwrap();
    assert_eq!(wt["passed"], true, "webtransport-smoke receipt: {wt}");
    assert_eq!(wt["bidi_ping_pong_ok"], true);
    assert_eq!(wt["h3_datagram_ok"], true);
    assert_eq!(wt["stale_video_stop_0x1001_ok"], true);
    assert_eq!(wt["cert_der_sha256"].as_str().unwrap().len(), 64);
}

#[cfg(not(feature = "quic"))]
#[test]
fn rt01_quic_disabled_build_returns_exit_82() {
    let err = execute_tv_cli(&args(&[
        "tv",
        "bench",
        "realtime",
        "--mode",
        "webtransport-smoke",
    ]))
    .unwrap_err();
    assert_eq!(map_error_to_exit_code(&err), 82);
}

#[test]
fn rt03_rt21_live_tv_serve_health_exposes_realtime_fields_and_lan_rejects_missing_tls() {
    // Pick an ephemeral free port for live tv serve loopback check
    let probe_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe_l.local_addr().unwrap().port();
    drop(probe_l);

    // Spawn live `tv serve` with realtime WebSocket enabled (and QUIC+WT if compiled with `quic`)
    #[allow(unused_mut)]
    let mut rt_cfg = RealtimeServeConfig {
        enable_ws: true,
        ..RealtimeServeConfig::default()
    };
    #[cfg(feature = "quic")]
    {
        rt_cfg.enable_quic = true;
        rt_cfg.enable_webtransport = true;
        rt_cfg.quic_port = Some(0);
    }
    let opts = ServeRuntimeOptions {
        realtime: rt_cfg,
        ..ServeRuntimeOptions::default()
    };

    thread::spawn(move || {
        let _ = run_cli_serve_with_runtime(None, "127.0.0.1", port, opts);
    });

    // Wait briefly until TCP server listens
    let mut stream = None;
    for _ in 0..40 {
        if let Ok(s) = TcpStream::connect(("127.0.0.1", port)) {
            stream = Some(s);
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    let mut s = stream.expect("live tv serve failed to start on loopback");
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let req =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    let (_, body) = resp.split_once("\r\n\r\n").unwrap();
    let health: Value = serde_json::from_str(body).unwrap();

    assert_eq!(health["status"], "ok");
    assert_eq!(health["tcp_ws_ready"], true);
    assert_eq!(health["tcp_port"], port);
    assert_eq!(health["max_datagram_payload_bytes"], 1126);
    assert_eq!(health["max_realtime_sessions"], 16);
    #[cfg(feature = "quic")]
    {
        assert_eq!(health["quic_udp_ready"], true);
        assert_eq!(health["webtransport_ready"], true);
        assert_eq!(health["cert_der_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(health["cert_spki_sha256"].as_str().unwrap().len(), 64);
    }

    // RT21: `--access lan --enable-quic` without `--tls-cert/--tls-key` MUST fail with exit 83 (or 82 without feature)
    let lan_err = execute_tv_cli(&args(&[
        "tv",
        "serve",
        "--access",
        "lan",
        "--enable-quic",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
    ]))
    .unwrap_err();
    #[cfg(feature = "quic")]
    assert_eq!(map_error_to_exit_code(&lan_err), 83);
    #[cfg(not(feature = "quic"))]
    assert_eq!(map_error_to_exit_code(&lan_err), 82);
}
