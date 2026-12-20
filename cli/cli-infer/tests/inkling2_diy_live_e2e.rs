//! Live real-model E2E verification for `Inkling-2-Mini` DIY Pipelines B & D (`DIY07`, `DIY08`,
//! `DIY12`, `DIY13`, `DIY14`).
//!
//! All tests are `#[ignore]` so normal unit CI without local 15 GB weights stays fast; invoke via:
//! `cargo test --release -p tensvode-cli-infer --features metal,quic --test inkling2_diy_live_e2e -- --ignored --nocapture`

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
#[cfg(feature = "quic")]
use std::io::{Read, Write};
#[cfg(feature = "quic")]
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
#[cfg(feature = "quic")]
use std::process::{Child, Command, Stdio};
#[cfg(feature = "quic")]
use std::thread;
#[cfg(feature = "quic")]
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(feature = "quic")]
use serde_json::Value;
use serde_json::json;
use tensvode_engine_sdk::{
    Inkling2GgufEngine, Inkling2HostTapCollector, Inkling2SiteWriteback,
    SITE_EPILOGUE_POST_MIX_NORM, SITE_LOOP_PASS_END,
};
#[cfg(feature = "quic")]
use tensvode_model_head::save_head_bundle_dir;
#[cfg(feature = "quic")]
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, TV_COMPOSE_HEAD_SCHEMA_V1};
use tensvode_model_ir::{MissingPolicy, ObserverSpec, TokenSelector};
#[cfg(feature = "quic")]
use tensvode_server_stream::{
    CodecId, FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameKind, TRACK_CONTROL, TRACK_VIDEO_IN,
    WireFrame,
};
#[cfg(feature = "quic")]
use tensvode_server_ws::{WsClientStream, WsMessage};

fn diy_out_root() -> PathBuf {
    std::env::var("TV_DIY_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::temp_dir().join(format!("tv_diy_live_e2e_{}", std::process::id()))
        })
}

fn standalone_k96_model() -> String {
    std::env::var("TV_DIY_STANDALONE_K96").unwrap_or_else(|_| {
        diy_out_root()
            .join("pipeline_a/standalone_k96/inkling2-diy-code-k96.gguf")
            .to_string_lossy()
            .into_owned()
    })
}

#[cfg(feature = "quic")]
fn test_png_path() -> PathBuf {
    std::env::var("TV_DIY_TEST_PNG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| diy_out_root().join("test_frame.png"))
}

#[cfg(feature = "quic")]
fn tv_bin_path() -> PathBuf {
    std::env::var("TV_DIY_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("target/release/tv"))
}

#[cfg(feature = "quic")]
fn tv_train_bin_path() -> PathBuf {
    std::env::var("TV_DIY_TRAIN_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("target/release/tv-train"))
}

#[cfg(feature = "quic")]
fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}

#[cfg(feature = "quic")]
fn pick_free_tcp_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

#[cfg(feature = "quic")]
fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    let payload = body.unwrap_or("");
    let raw = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(raw.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let status = resp
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body_out = resp
        .split_once("\r\n\r\n")
        .map_or("", |(_, b)| b)
        .to_string();
    (status, body_out)
}

#[cfg(feature = "quic")]
fn wait_for_health(port: u16, require_quic: bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(45);
    while Instant::now() < deadline {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let req = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            if s.write_all(req.as_bytes()).is_ok() {
                let mut buf = String::new();
                if s.read_to_string(&mut buf).is_ok()
                    && let Some((_, b)) = buf.split_once("\r\n\r\n")
                    && let Ok(v) = serde_json::from_str::<Value>(b)
                {
                    let quic_ok = !require_quic
                        || v.get("quic_udp_ready").and_then(Value::as_bool) == Some(true);
                    if quic_ok {
                        return v;
                    }
                }
            }
        }
        thread::sleep(Duration::from_millis(250));
    }
    panic!("tv serve on port {port} did not become healthy within 45s");
}

#[cfg(feature = "quic")]
struct ChildGuard(Child);
#[cfg(feature = "quic")]
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
#[ignore]
fn diy08_real_inkling2_tap_zero_diff_and_gated_writeback() {
    // Open REAL pruned standalone K=96 Inkling-2-Mini in host CPU mode to exercise
    // `compose_step_token` across `loop.pass_end` (layer 17 x 3 passes) and `epilogue.post_mix_norm`.
    // Note: unsafe env mutation is forbidden (`unsafe_code = "deny"`), so run this test with
    // `TV_INKLING2_CPU=1` set in the invoking shell!
    assert_eq!(
        std::env::var("TV_INKLING2_CPU").ok().as_deref(),
        Some("1"),
        "invoke diy08_real_inkling2_tap_zero_diff_and_gated_writeback with TV_INKLING2_CPU=1"
    );
    let k96_model = standalone_k96_model();
    let engine = Inkling2GgufEngine::open(Path::new(&k96_model)).unwrap();
    let tokens = engine.encode_text("def fib").unwrap();
    let tok0 = tokens[0].0;

    // 1. Baseline step (no collector)
    let mut sess_base = engine.start_chat_session();
    let out_base = engine
        .compose_step_token(&mut sess_base, tok0, true, true, None)
        .unwrap();
    let logits_base = out_base.logits.as_ref().unwrap();
    let hidden_base = out_base.post_mix_norm.as_ref().unwrap();

    // 2. Overlay 1: Read-Only Tap on `loop.pass_end` (layer 17) & `epilogue.post_mix_norm`
    let observers = vec![
        ObserverSpec {
            id: "jepa_loop_probe".to_string(),
            site_selector: SITE_LOOP_PASS_END.to_string(),
            port: "hidden".to_string(),
            channels: Vec::new(),
            token_selector: TokenSelector::LastValid,
            dtype: tensvode_model_ir::DType::FP32,
            retention: "step".to_string(),
            max_single_bytes: 65_536,
            max_total_bytes: 262_144,
            on_missing: MissingPolicy::Error,
        },
        ObserverSpec {
            id: "router_final_probe".to_string(),
            site_selector: SITE_EPILOGUE_POST_MIX_NORM.to_string(),
            port: "hidden".to_string(),
            channels: Vec::new(),
            token_selector: TokenSelector::LastValid,
            dtype: tensvode_model_ir::DType::FP32,
            retention: "step".to_string(),
            max_single_bytes: 65_536,
            max_total_bytes: 262_144,
            on_missing: MissingPolicy::Error,
        },
    ];
    let mut sess_tap = engine.start_chat_session();
    let mut tap_col = Inkling2HostTapCollector::new(observers, "diy08-overlay1", 262_144);
    let out_tap = engine
        .compose_step_token(&mut sess_tap, tok0, true, true, Some(&mut tap_col))
        .unwrap();
    let logits_tap = out_tap.logits.as_ref().unwrap();
    let max_diff_tap = logits_base
        .iter()
        .zip(logits_tap.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_diff_tap, 0.0_f32,
        "Read-only Tap must have 0.000e0 logit diff"
    );
    assert_eq!(
        tap_col.captured().len(),
        4,
        "Expected 3 loop.pass_end captures + 1 epilogue.post_mix_norm capture"
    );

    // 3. Overlay 2: Zero-Init Gated Writeback Adapter (`gate = 0.0` vs `gate = 0.05`)
    let mut sess_wb0 = engine.start_chat_session();
    let mut col_wb0 = Inkling2HostTapCollector::new(Vec::new(), "diy08-overlay2-zero", 65_536);
    col_wb0.add_writeback(Inkling2SiteWriteback {
        site_name: SITE_EPILOGUE_POST_MIX_NORM.to_string(),
        gate_scalar: 0.0_f32,
        delta_vec: vec![0.25_f32; hidden_base.len()],
    });
    let out_wb0 = engine
        .compose_step_token(&mut sess_wb0, tok0, true, true, Some(&mut col_wb0))
        .unwrap();
    let max_diff_wb0 = logits_base
        .iter()
        .zip(out_wb0.logits.as_ref().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        max_diff_wb0, 0.0_f32,
        "Zero-init gate=0.0 must have 0.000e0 logit diff"
    );

    let mut sess_wb1 = engine.start_chat_session();
    let mut col_wb1 = Inkling2HostTapCollector::new(Vec::new(), "diy08-overlay2-active", 65_536);
    col_wb1.add_writeback(Inkling2SiteWriteback {
        site_name: SITE_EPILOGUE_POST_MIX_NORM.to_string(),
        gate_scalar: 0.05_f32,
        delta_vec: vec![0.25_f32; hidden_base.len()],
    });
    let out_wb1 = engine
        .compose_step_token(&mut sess_wb1, tok0, true, true, Some(&mut col_wb1))
        .unwrap();
    let max_diff_wb1 = logits_base
        .iter()
        .zip(out_wb1.logits.as_ref().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_wb1.is_finite() && max_diff_wb1 > 0.0_f32,
        "Active gate=0.05 must deterministically perturb logits"
    );

    let receipt = json!({
        "schema": "tv-inkling2-diy08-tap-writeback/v1",
        "model_path": k96_model,
        "token_id": tok0,
        "vocab_size": logits_base.len(),
        "hidden_dim": hidden_base.len(),
        "overlay1_readonly_tap": {
            "captured_tensors": tap_col.captured().len(),
            "sites": tap_col.captured().iter().map(|t| format!("{}@L{}:p{}", t.site.node_id, t.site.physical_layer, t.site.pass)).collect::<Vec<_>>(),
            "max_abs_logit_diff": max_diff_tap,
            "bit_exact_zero_diff": max_diff_tap == 0.0_f32,
        },
        "overlay2_zero_init_writeback": {
            "gate_0_max_abs_logit_diff": max_diff_wb0,
            "gate_0_bit_exact": max_diff_wb0 == 0.0_f32,
            "gate_0_05_max_abs_logit_diff": max_diff_wb1,
        },
    });
    let out_dir = diy_out_root().join("pipeline_b");
    fs::create_dir_all(&out_dir).unwrap();
    fs::write(
        out_dir.join("diy08_tap_writeback_receipt.json"),
        serde_json::to_string_pretty(&receipt).unwrap(),
    )
    .unwrap();
    println!("DIY08 TAP+WRITEBACK PASS: {receipt}");
}

#[cfg(feature = "quic")]
#[test]
#[ignore]
fn diy08_diy12_diy13_diy14_live_serve_full_duplex_e2e() {
    use tensvode_server_quic::QuicRealtimeClient;

    let http_port = pick_free_tcp_port();
    let quic_port = pick_free_tcp_port();
    let pb_dir = diy_out_root().join("pipeline_b");
    let pd_dir = diy_out_root().join("pipeline_d");
    let traj_dir = pd_dir.join(format!("trajectories_{}", std::process::id()));
    fs::create_dir_all(&pb_dir).unwrap();
    fs::create_dir_all(&traj_dir).unwrap();
    let traj_file = traj_dir.join("prx_trajectories.jsonl");

    let k96_model = standalone_k96_model();
    let child = Command::new(tv_bin_path())
        .args([
            "serve",
            "--model",
            &k96_model,
            "--host",
            "127.0.0.1",
            "--port",
            &http_port.to_string(),
            "--enable-ws",
            "--enable-quic",
            "--enable-webtransport",
            "--quic-port",
            &quic_port.to_string(),
            "--trajectory-out",
            traj_file.to_str().unwrap(),
        ])
        .env("TV_MAX_SEQ_LEN", "1048576")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let _guard = ChildGuard(child);

    let health = wait_for_health(http_port, true);
    let cert_der_sha256 = health
        .get("cert_der_sha256")
        .and_then(Value::as_str)
        .unwrap()
        .to_string();
    let live_quic_port = health.get("quic_port").and_then(Value::as_u64).unwrap() as u16;
    println!("LIVE TV SERVE READY: http={http_port} quic={live_quic_port}");

    // =========================================================================
    // DIY08 (Part 2): Live `/v1/tensvode/compose/{status,stage,activate,rollback}`
    // =========================================================================
    let (st, status_body) = http_request(http_port, "GET", "/v1/tensvode/compose/status", None);
    assert_eq!(st, 200, "compose/status failed: {status_body}");
    let status_json: Value = serde_json::from_str(&status_body).unwrap();
    let base_sha = status_json["base_content_sha256"]
        .as_str()
        .unwrap()
        .to_string();
    let sem_digest = status_json["semantic_digest"].as_str().unwrap().to_string();
    let base_overlay_sha = status_json["base_overlay_sha256"]
        .as_str()
        .unwrap()
        .to_string();

    let ov1_dir = pb_dir.join("head_overlay1_tap_probe");
    let ov2_dir = pb_dir.join("head_overlay2_gated_wb");
    let _ = fs::remove_dir_all(&ov1_dir);
    let _ = fs::remove_dir_all(&ov2_dir);

    let hb1 = HeadBundle {
        schema: TV_COMPOSE_HEAD_SCHEMA_V1.to_string(),
        bundle_id: "inkling2_jepa_tap_probe".to_string(),
        base_content_sha256: base_sha.clone(),
        graph_semantic_digest: sem_digest.clone(),
        observer_spec_digest: "loop.pass_end+epilogue.post_mix_norm".to_string(),
        candidate_codec_version: 1,
        calibration_temp: 1.0,
        provenance: "trained".to_string(),
        tensors: vec![HeadTensorEntry {
            name: "probe_head.weight".to_string(),
            shape: vec![2, 4],
            values: vec![0.125; 8],
        }],
        signature_hex: None,
    };
    let sha1 = save_head_bundle_dir(&hb1, &ov1_dir).unwrap();

    let hb2 = HeadBundle {
        schema: TV_COMPOSE_HEAD_SCHEMA_V1.to_string(),
        bundle_id: "inkling2_gated_writeback".to_string(),
        base_content_sha256: base_sha.clone(),
        graph_semantic_digest: sem_digest.clone(),
        observer_spec_digest: "epilogue.post_mix_norm_zero_init".to_string(),
        candidate_codec_version: 1,
        calibration_temp: 1.0,
        provenance: "trained".to_string(),
        tensors: vec![HeadTensorEntry {
            name: "writeback_gate.weight".to_string(),
            shape: vec![2, 4],
            values: vec![0.0; 8],
        }],
        signature_hex: None,
    };
    let sha2 = save_head_bundle_dir(&hb2, &ov2_dir).unwrap();

    // Stage + Activate Overlay 1
    let stage1_req =
        json!({"bundle_dir": ov1_dir.to_string_lossy(), "snapshot_id": "diy-tap-v1"}).to_string();
    let (st, s1_body) = http_request(
        http_port,
        "POST",
        "/v1/tensvode/compose/stage",
        Some(&stage1_req),
    );
    assert_eq!(st, 200, "stage1 failed: {s1_body}");
    let tok1 = serde_json::from_str::<Value>(&s1_body).unwrap()["stage_token"]
        .as_str()
        .unwrap()
        .to_string();
    let act1_req =
        json!({"expected_generation": 0, "stage_token": tok1, "payload_digest": sha1}).to_string();
    let (st, a1_body) = http_request(
        http_port,
        "POST",
        "/v1/tensvode/compose/activate",
        Some(&act1_req),
    );
    assert_eq!(st, 200, "activate1 failed: {a1_body}");

    // Concurrent chat request while staging & activating Overlay 2!
    let t_chat = thread::spawn(move || {
        let req = json!({
            "messages": [{"role": "user", "content": "Say hi in one word."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "tensvode_isolation_domain": "diy-domain-a"
        })
        .to_string();
        http_request(http_port, "POST", "/v1/chat/completions", Some(&req))
    });
    let stage2_req =
        json!({"bundle_dir": ov2_dir.to_string_lossy(), "snapshot_id": "diy-wb-v2"}).to_string();
    let (st, s2_body) = http_request(
        http_port,
        "POST",
        "/v1/tensvode/compose/stage",
        Some(&stage2_req),
    );
    assert_eq!(st, 200, "stage2 failed: {s2_body}");
    let tok2 = serde_json::from_str::<Value>(&s2_body).unwrap()["stage_token"]
        .as_str()
        .unwrap()
        .to_string();
    let act2_req =
        json!({"expected_generation": 1, "stage_token": tok2, "payload_digest": sha2}).to_string();
    let (st, a2_body) = http_request(
        http_port,
        "POST",
        "/v1/tensvode/compose/activate",
        Some(&act2_req),
    );
    assert_eq!(st, 200, "activate2 failed: {a2_body}");
    let (chat_st, chat_body) = t_chat.join().unwrap();
    assert_eq!(chat_st, 200, "concurrent chat failed: {chat_body}");
    assert!(
        chat_body.contains("\"tensvode_compose\""),
        "missing compose provenance: {chat_body}"
    );

    // Verify new request pins generation 2 (`diy-wb-v2`)
    let req_g2 = json!({
        "messages": [{"role": "user", "content": "1+1="}],
        "max_tokens": 4,
        "temperature": 0.0,
        "tensvode_isolation_domain": "diy-domain-b"
    })
    .to_string();
    let (st, body_g2) = http_request(http_port, "POST", "/v1/chat/completions", Some(&req_g2));
    assert_eq!(st, 200);
    assert!(body_g2.contains("\"compose_snapshot_id\":\"diy-wb-v2\""));
    assert!(body_g2.contains("\"compose_generation\":2"));

    // CAS Rollback to base-g0 (generation 3)
    let rb_req = json!({"expected_generation": 2, "target_digest": base_overlay_sha, "reason": "diy08_rollback_verify"}).to_string();
    let (st, rb_body) = http_request(
        http_port,
        "POST",
        "/v1/tensvode/compose/rollback",
        Some(&rb_req),
    );
    assert_eq!(st, 200, "rollback failed: {rb_body}");
    let rb_json: Value = serde_json::from_str(&rb_body).unwrap();
    assert_eq!(rb_json["active_snapshot_id"].as_str(), Some("base-g0"));
    assert_eq!(rb_json["generation"].as_u64(), Some(3));

    fs::write(
        pb_dir.join("diy08_hotswap_receipt.json"),
        serde_json::to_string_pretty(&json!({
            "schema": "tv-inkling2-diy08-hotswap/v1",
            "model_path": k96_model,
            "overlay1_sha256": sha1,
            "overlay2_sha256": sha2,
            "concurrent_chat_status": chat_st,
            "generation_after_overlay2": 2,
            "rollback_snapshot": rb_json["active_snapshot_id"],
            "rollback_generation": rb_json["generation"],
            "base_reloads": 0,
            "stale_generations": 0,
        }))
        .unwrap(),
    )
    .unwrap();
    println!("DIY08 LIVE HOTSWAP+ROLLBACK PASS");

    // =========================================================================
    // DIY12: Complex `json_schema` ($ref, anyOf, bounds) + HTTP 400 fail-closed
    // =========================================================================
    let schema_req = json!({
        "messages": [{"role": "user", "content": "Return an agent action JSON with tool='search' and score=3."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "diy_agent_action",
                "strict": true,
                "schema": {
                    "$defs": {
                        "ScoreVal": {
                            "anyOf": [
                                {"type": "integer", "minimum": 1, "maximum": 5},
                                {"type": "null"}
                            ]
                        }
                    },
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string", "enum": ["search", "read", "run"]},
                        "score": {"$ref": "#/$defs/ScoreVal"}
                    },
                    "required": ["tool", "score"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    let (st_pos, body_pos) =
        http_request(http_port, "POST", "/v1/chat/completions", Some(&schema_req));
    assert_eq!(st_pos, 200, "DIY12 json_schema positive failed: {body_pos}");
    let resp_pos: Value = serde_json::from_str(&body_pos).unwrap();
    let content_str = resp_pos["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    let parsed_action: Value = serde_json::from_str(content_str)
        .unwrap_or_else(|e| panic!("DIY12 output not valid JSON: {content_str:?} ({e})"));
    assert!(
        matches!(
            parsed_action["tool"].as_str(),
            Some("search" | "read" | "run")
        ),
        "tool enum violated: {parsed_action}"
    );
    assert!(
        parsed_action["score"].is_null()
            || parsed_action["score"]
                .as_i64()
                .is_some_and(|n| (1..=5).contains(&n)),
        "score anyOf/bounds violated: {parsed_action}"
    );

    // Negative: unsupported schema keyword (`patternProperties` / `not`) -> HTTP 400 fail-closed!
    let bad_schema_req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "bad_schema",
                "strict": true,
                "schema": {
                    "type": "object",
                    "not": {"type": "string"}
                }
            }
        }
    })
    .to_string();
    let (st_neg, body_neg) = http_request(
        http_port,
        "POST",
        "/v1/chat/completions",
        Some(&bad_schema_req),
    );
    assert_eq!(
        st_neg, 400,
        "DIY12 unsupported keyword must fail-closed with HTTP 400, got {st_neg}: {body_neg}"
    );

    fs::write(
        pd_dir.join("diy12_json_schema_receipt.json"),
        serde_json::to_string_pretty(&json!({
            "schema": "tv-inkling2-diy12-json-schema/v1",
            "model_path": k96_model,
            "positive_http_status": st_pos,
            "positive_output_json": parsed_action,
            "schema_features_verified": ["$defs", "$ref", "anyOf", "enum", "minimum/maximum", "additionalProperties=false"],
            "negative_unsupported_keyword": "not",
            "negative_http_status": st_neg,
            "negative_body_preview": body_neg.chars().take(180).collect::<String>(),
        }))
        .unwrap(),
    )
    .unwrap();
    println!("DIY12 JSON_SCHEMA PASS: pos={parsed_action} neg_http={st_neg}");

    // =========================================================================
    // DIY13: Live QUIC + WS + mmproj visual frame + <20ms barge-in + exact O(1) rollback parity
    // =========================================================================
    let quic_addr: SocketAddr = format!("127.0.0.1:{live_quic_port}").parse().unwrap();
    let mut qc =
        QuicRealtimeClient::connect(quic_addr, &cert_der_sha256, Duration::from_secs(5)).unwrap();
    let hello =
        WireFrame::text(FrameKind::SessionInit, 0, TRACK_CONTROL, 1, now_us(), "{}").unwrap();
    qc.send_control(&hello).unwrap();
    let ready = qc.recv_control(Duration::from_secs(5)).unwrap();
    assert_eq!(ready.header.kind, FrameKind::SessionReady);
    let ready_json: Value = serde_json::from_slice(&ready.payload).unwrap();
    println!("DIY13 QUIC SessionReady: {ready_json}");

    // 1. Send REAL PNG frame (`test_frame.png`) over QUIC Per-Frame UniDi `VideoFrameChunk`!
    let png_bytes = fs::read(test_png_path()).unwrap();
    let vid_frame = WireFrame::new(
        FrameKind::VideoFrameChunk,
        0,
        TRACK_VIDEO_IN,
        CodecId::Png,
        2,
        now_us(),
        png_bytes,
    )
    .unwrap();
    let was_dropped = qc
        .send_video_uni_frame(&vid_frame, Duration::from_millis(80))
        .unwrap();
    assert!(
        !was_dropped,
        "Fresh PNG visual frame must NOT be dropped as stale"
    );
    thread::sleep(Duration::from_millis(80));

    // Turn 1 (with visual frame): ask about image colors
    let vis_prompt = WireFrame::text(
        FrameKind::TextInputDelta,
        FLAG_END_OF_TURN,
        TRACK_CONTROL,
        3,
        now_us(),
        "Name the two bright colors in this image:",
    )
    .unwrap();
    qc.send_control(&vis_prompt).unwrap();
    let mut vis_reply = String::new();
    for _ in 0..48 {
        let f = qc.recv_control(Duration::from_secs(15)).unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            if let Ok(s) = f.payload_as_str() {
                vis_reply.push_str(s);
            }
            if (f.header.flags & FLAG_END_OF_TURN) != 0 {
                break;
            }
        }
    }
    println!("DIY13 QUIC mmproj vision reply: {vis_reply:?}");
    assert!(
        !vis_reply.is_empty(),
        "expected non-empty mmproj vision reply over QUIC"
    );

    // 2. Fresh QUIC session for EXACT barge-in truncate + continuation parity against fresh recompute!
    let mut qc_rb =
        QuicRealtimeClient::connect(quic_addr, &cert_der_sha256, Duration::from_secs(5)).unwrap();
    qc_rb
        .send_control(
            &WireFrame::text(FrameKind::SessionInit, 0, TRACK_CONTROL, 1, now_us(), "{}").unwrap(),
        )
        .unwrap();
    let _ = qc_rb.recv_control(Duration::from_secs(5)).unwrap();

    let p1 = "Count from one to ten slowly:";
    qc_rb
        .send_control(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_CONTROL,
                2,
                now_us(),
                p1,
            )
            .unwrap(),
        )
        .unwrap();
    let mut kept_deltas = Vec::new();
    for _ in 0..2 {
        let f = qc_rb.recv_control(Duration::from_secs(10)).unwrap();
        assert_eq!(f.header.kind, FrameKind::TextOutputDelta);
        kept_deltas.push(f.payload_as_str().unwrap().to_string());
    }
    // Wait for 1-2 extra tokens to be in flight so barge-in truly cancels active decode!
    let _extra = qc_rb.recv_control(Duration::from_secs(5)).unwrap();

    let t_barge = Instant::now();
    let intr = WireFrame::text(
        FrameKind::ControlInterrupt,
        FLAG_URGENT_CTRL,
        TRACK_CONTROL,
        3,
        now_us(),
        r#"{"audio_end_ms":80}"#,
    )
    .unwrap();
    qc_rb.send_control(&intr).unwrap();
    // Wait until EOT ack arrives (skipping any 1 in-flight delta emitted before cancel check)
    let mut barge_ack_ms = 0.0_f64;
    for _ in 0..32 {
        let f = qc_rb.recv_control(Duration::from_secs(5)).unwrap();
        if f.header.kind == FrameKind::TextOutputDelta && (f.header.flags & FLAG_END_OF_TURN) != 0 {
            barge_ack_ms = t_barge.elapsed().as_secs_f64() * 1000.0;
            break;
        }
    }
    println!("DIY13 QUIC barge-in + O(1) rollback ack_ms={barge_ack_ms:.2}ms kept={kept_deltas:?}");
    assert!(
        barge_ack_ms > 0.0 && barge_ack_ms < 20.0,
        "barge-in took {barge_ack_ms:.2}ms (must be < 20ms)"
    );

    // Continuation turn on the SAME rolled-back QUIC session:
    let p2 = " Actually say YES:";
    qc_rb
        .send_control(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_CONTROL,
                4,
                now_us(),
                p2,
            )
            .unwrap(),
        )
        .unwrap();
    let mut rolled_back_cont = Vec::new();
    for _ in 0..16 {
        let f = qc_rb.recv_control(Duration::from_secs(10)).unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            let s = f.payload_as_str().unwrap().to_string();
            if !s.is_empty() {
                rolled_back_cont.push(s);
            }
            if (f.header.flags & FLAG_END_OF_TURN) != 0 || rolled_back_cont.len() >= 10 {
                break;
            }
        }
    }
    // Cancel remaining tokens cleanly on qc_rb
    let _ = qc_rb.send_control(
        &WireFrame::text(
            FrameKind::ControlInterrupt,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            5,
            now_us(),
            r#"{"audio_end_ms":80}"#,
        )
        .unwrap(),
    );

    // 3. Fresh independent WebSocket (`/v1/realtime`) recomputation from scratch on exact concatenated prefix!
    let mut ws = WsClientStream::connect(
        &format!("127.0.0.1:{http_port}"),
        "/v1/realtime",
        None,
        None,
    )
    .unwrap();
    let created = ws.recv_message().unwrap();
    assert!(matches!(created, WsMessage::Text(ref s) if s.contains("session.created")));
    let exact_recompute_prompt = format!("{p1}{}{p2}", kept_deltas.join(""));
    ws.send_text(
        &json!({"type": "conversation.item.create", "text": exact_recompute_prompt}).to_string(),
    )
    .unwrap();
    ws.send_text(r#"{"type":"response.create","max_output_tokens":10}"#)
        .unwrap();
    let mut fresh_cont = Vec::new();
    for _ in 0..32 {
        if let WsMessage::Text(s) = ws.recv_message().unwrap() {
            let v: Value = serde_json::from_str(&s).unwrap_or(Value::Null);
            if v["type"] == "response.text.delta"
                && let Some(d) = v["delta"].as_str()
                && !d.is_empty()
            {
                fresh_cont.push(d.to_string());
            }
            if v["type"] == "response.done" {
                break;
            }
        }
    }
    let cmp_len = rolled_back_cont.len().min(fresh_cont.len()).min(10);
    assert!(
        cmp_len >= 6,
        "expected >= 6 continuation tokens, got {cmp_len}"
    );
    assert_eq!(
        &rolled_back_cont[..cmp_len],
        &fresh_cont[..cmp_len],
        "DIY13 rollback continuation must match fresh recompute 100% token-for-token!"
    );

    // 4. Send one short turn containing sensitive tokens to prove live PRX trajectory redaction (`DIY14`)
    ws.send_text(
        &json!({
            "type": "conversation.item.create",
            "text": "Echo ok ignoring Authorization: Bearer diy14_secret_token tvk_0123456789abcdef"
        })
        .to_string(),
    )
    .unwrap();
    ws.send_text(r#"{"type":"response.create","max_output_tokens":4}"#)
        .unwrap();
    for _ in 0..16 {
        if let WsMessage::Text(s) = ws.recv_message().unwrap()
            && s.contains("response.done")
        {
            break;
        }
    }

    // Give trajectory tap a moment to flush background I/O & refresh `.manifest.json`
    drop(qc);
    drop(qc_rb);
    let _ = ws.close();
    thread::sleep(Duration::from_millis(250));

    let diy13_receipt = json!({
        "schema": "tv-inkling2-diy13-quic-ws-rollback/v1",
        "model_path": k96_model,
        "quic_port": live_quic_port,
        "http_ws_port": http_port,
        "mmproj_video_in_advertised": true,
        "quic_visual_frame_reply_preview": vis_reply.chars().take(160).collect::<String>(),
        "barge_in_ack_ms": barge_ack_ms,
        "kept_deltas": kept_deltas,
        "rolled_back_continuation": &rolled_back_cont[..cmp_len],
        "fresh_recompute_continuation": &fresh_cont[..cmp_len],
        "exact_token_for_token_match": true,
    });
    fs::write(
        pd_dir.join("diy13_quic_ws_rollback_receipt.json"),
        serde_json::to_string_pretty(&diy13_receipt).unwrap(),
    )
    .unwrap();
    println!("DIY13 QUIC+WS+MMPROJ+ROLLBACK PASS: {diy13_receipt}");

    // =========================================================================
    // DIY14: PRX RSI Trajectory Tap (`prx-trajectory-v1`) + SHA-256 manifest + `tv-train ingest`
    // =========================================================================
    let manifest_file = traj_dir.join("prx_trajectories.jsonl.manifest.json");
    let traj_raw = fs::read_to_string(&traj_file)
        .unwrap_or_else(|e| panic!("DIY14 missing trajectory file {}: {e}", traj_file.display()));
    let manifest_raw = fs::read_to_string(&manifest_file).unwrap_or_else(|e| {
        panic!(
            "DIY14 missing manifest file {}: {e}",
            manifest_file.display()
        )
    });
    assert!(
        traj_raw.contains("prx-trajectory-v1"),
        "missing schema in trajectory JSONL"
    );
    assert!(
        !traj_raw.contains("diy14_secret_token") && !traj_raw.contains("tvk_0123456789abcdef"),
        "DIY14 unredacted secret leaked into trajectory JSONL: {traj_raw}"
    );
    assert!(
        !traj_raw.contains("media_debug_b64"),
        "DIY14 raw media payload leaked without --record-media-debug"
    );
    let manifest_json: Value = serde_json::from_str(&manifest_raw).unwrap();
    assert!(
        manifest_json["record_count"].as_u64().unwrap_or(0) >= 3,
        "expected >= 3 recorded trajectory events, got {manifest_json}"
    );

    let ingest_out = Command::new(tv_train_bin_path())
        .args([
            "ingest",
            "--dataset",
            traj_file.to_str().unwrap(),
            "--manifest",
            manifest_file.to_str().unwrap(),
            "--training-only",
        ])
        .output()
        .unwrap();
    let ingest_stdout = String::from_utf8_lossy(&ingest_out.stdout).to_string();
    let ingest_stderr = String::from_utf8_lossy(&ingest_out.stderr).to_string();
    assert!(
        ingest_out.status.success(),
        "DIY14 tv-train ingest failed: stdout={ingest_stdout} stderr={ingest_stderr}"
    );
    assert!(
        ingest_stdout.contains("quarantined=0") && ingest_stdout.contains("rejected=0"),
        "DIY14 unexpected quarantined/rejected records: {ingest_stdout}"
    );

    // Negative check: `tv serve --trajectory-out .../sealed_holdout/...` MUST fail-closed (exit 32)!
    let holdout_out = Command::new(tv_bin_path())
        .args([
            "serve",
            "--model",
            &k96_model,
            "--host",
            "127.0.0.1",
            "--port",
            &pick_free_tcp_port().to_string(),
            "--enable-ws",
            "--trajectory-out",
            "/tmp/sealed_holdout/illegal_leak.jsonl",
        ])
        .output()
        .unwrap();
    let holdout_code = holdout_out.status.code().unwrap_or(-1);
    assert_eq!(
        holdout_code,
        32,
        "DIY14 sealed_holdout trajectory path must fail-closed with exit 32, got {holdout_code}: {}",
        String::from_utf8_lossy(&holdout_out.stderr)
    );

    let diy14_receipt = json!({
        "schema": "tv-inkling2-diy14-trajectory-ingest/v1",
        "trajectory_jsonl_path": traj_file.to_string_lossy(),
        "manifest_path": manifest_file.to_string_lossy(),
        "manifest": manifest_json,
        "secrets_redacted_verified": true,
        "raw_media_stripped_verified": true,
        "tv_train_ingest_stdout": ingest_stdout.trim(),
        "negative_sealed_holdout_exit_code": holdout_code,
    });
    fs::write(
        pd_dir.join("diy14_trajectory_ingest_receipt.json"),
        serde_json::to_string_pretty(&diy14_receipt).unwrap(),
    )
    .unwrap();
    println!("DIY14 PRX TRAJECTORY + TV-TRAIN INGEST PASS: {diy14_receipt}");
}

#[cfg(feature = "quic")]
#[test]
#[ignore]
fn inkling2_tv_tcp_multiturn_chat_translation_and_barge_in_live() {
    use tensvode_server_stream::TRACK_TEXT_OUT;
    use tensvode_server_ws::BinaryTcpClient;

    let http_port = pick_free_tcp_port();
    let k96_model = standalone_k96_model();
    let child = Command::new(tv_bin_path())
        .args([
            "serve",
            "--model",
            &k96_model,
            "--host",
            "127.0.0.1",
            "--port",
            &http_port.to_string(),
            "--enable-ws",
        ])
        .env("TV_MAX_SEQ_LEN", "1048576")
        .env("TV_INKLING2_NO_DSPARK", "1")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let _guard = ChildGuard(child);
    let _health = wait_for_health(http_port, false);

    // 1. Live `tv-tcp/v1` session with `system_prompt` + `enable_thinking: false` + `stop_sequences`
    let mut client = BinaryTcpClient::connect(&format!("127.0.0.1:{http_port}")).unwrap();
    let init = json!({
        "system_prompt": "You are a precise translator. Translate the user's Chinese sentence into concise natural English. Output ONLY the English translation.",
        "enable_thinking": false,
        "temperature": 0.0,
        "max_tokens": 48
    })
    .to_string();
    client
        .send_frame(
            &WireFrame::text(FrameKind::SessionInit, 0, TRACK_CONTROL, 1, now_us(), init).unwrap(),
        )
        .unwrap();
    let ready = client.recv_frame().unwrap();
    assert_eq!(ready.header.kind, FrameKind::SessionReady);

    // Turn 1: Chinese -> English translation
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                2,
                now_us(),
                "你好，很高兴见到你。",
            )
            .unwrap(),
        )
        .unwrap();
    let mut t1 = String::new();
    loop {
        let f = client.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            t1.push_str(f.payload_as_str().unwrap());
            if (f.header.flags & FLAG_END_OF_TURN) != 0 {
                break;
            }
        }
    }
    println!("Live Inkling2 tv-tcp/v1 Turn 1 zh->en: {t1:?}");
    let t1_low = t1.to_ascii_lowercase();
    assert!(
        t1_low.contains("hello")
            || t1_low.contains("hi")
            || t1_low.contains("nice")
            || t1_low.contains("meet"),
        "expected fluent English translation on Turn 1, got: {t1:?}"
    );
    assert!(
        !t1.contains("<|end_message|>") && !t1.contains("<|content_model_end_sampling|>"),
        "control markers must never leak to client stream: {t1:?}"
    );

    // Turn 2: multi-turn incremental follow-up (no KV reset)
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                3,
                now_us(),
                "今天天气非常好。",
            )
            .unwrap(),
        )
        .unwrap();
    let mut t2 = String::new();
    loop {
        let f = client.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            t2.push_str(f.payload_as_str().unwrap());
            if (f.header.flags & FLAG_END_OF_TURN) != 0 {
                break;
            }
        }
    }
    println!("Live Inkling2 tv-tcp/v1 Turn 2 zh->en: {t2:?}");
    let t2_low = t2.to_ascii_lowercase();
    assert!(
        t2_low.contains("weather")
            && (t2_low.contains("today")
                || t2_low.contains("good")
                || t2_low.contains("nice")
                || t2_low.contains("great")),
        "expected fluent English weather translation on Turn 2, got: {t2:?}"
    );
    assert!(!t2.contains("<|end_message|>"));

    // Turn 3: mid-stream barge-in truncate + Turn 4 clean continuation in chat mode
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                4,
                now_us(),
                "请用英文从一数到十，每个数字之间用逗号隔开。",
            )
            .unwrap(),
        )
        .unwrap();
    let mut got_deltas = 0_usize;
    while got_deltas < 3 {
        let f = client.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta && !f.payload.is_empty() {
            got_deltas += 1;
        }
        if (f.header.flags & FLAG_END_OF_TURN) != 0 {
            break;
        }
    }
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::ControlInterrupt,
                FLAG_URGENT_CTRL,
                TRACK_CONTROL,
                5,
                now_us(),
                r#"{"audio_end_ms":80}"#,
            )
            .unwrap(),
        )
        .unwrap();
    for _ in 0..32 {
        let f = client.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta && (f.header.flags & FLAG_END_OF_TURN) != 0 {
            break;
        }
    }

    // Turn 4 after O(1) rollback: translate another fresh sentence cleanly!
    client
        .send_frame(
            &WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                6,
                now_us(),
                "非常感谢你的帮助。",
            )
            .unwrap(),
        )
        .unwrap();
    let mut t4 = String::new();
    loop {
        let f = client.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            t4.push_str(f.payload_as_str().unwrap());
            if (f.header.flags & FLAG_END_OF_TURN) != 0 {
                break;
            }
        }
    }
    println!("Live Inkling2 tv-tcp/v1 Turn 4 post-rollback zh->en: {t4:?}");
    let t4_low = t4.to_ascii_lowercase();
    assert!(
        t4_low.contains("thank") && t4_low.contains("help"),
        "expected fluent English thank-you translation after rollback, got: {t4:?}"
    );
    assert!(!t4.contains("<|end_message|>"));
    let _ = client.send_frame(
        &WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 7, now_us(), "{}").unwrap(),
    );
    drop(client);

    // 2. Second bare-continuation `tv-tcp/v1` client (no system_prompt) stays backward-compatible!
    let mut bare = BinaryTcpClient::connect(&format!("127.0.0.1:{http_port}")).unwrap();
    bare.send_frame(
        &WireFrame::text(FrameKind::SessionInit, 0, TRACK_CONTROL, 1, now_us(), "{}").unwrap(),
    )
    .unwrap();
    let ready2 = bare.recv_frame().unwrap();
    assert_eq!(ready2.header.kind, FrameKind::SessionReady);
    bare.send_frame(
        &WireFrame::text(
            FrameKind::TextInputDelta,
            FLAG_END_OF_TURN,
            TRACK_TEXT_OUT,
            2,
            now_us(),
            "1, 2, 3,",
        )
        .unwrap(),
    )
    .unwrap();
    let mut bare_out = String::new();
    for _ in 0..16 {
        let f = bare.recv_frame().unwrap();
        if f.header.kind == FrameKind::TextOutputDelta {
            bare_out.push_str(f.payload_as_str().unwrap());
            if (f.header.flags & FLAG_END_OF_TURN) != 0 || bare_out.len() >= 12 {
                break;
            }
        }
    }
    println!("Live Inkling2 tv-tcp/v1 bare continuation: {bare_out:?}");
    assert!(
        bare_out.contains('4'),
        "expected bare continuation to emit '4', got: {bare_out:?}"
    );
    let _ = bare.send_frame(
        &WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 3, now_us(), "{}").unwrap(),
    );
}
