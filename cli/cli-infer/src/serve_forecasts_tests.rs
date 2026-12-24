//! Live HTTP and unit regression tests for `/v1/forecasts`, `StateTick` atomic CAS /
//! frame-0 idempotency / mutually-exclusive escalation, atomic generation lease A->B->A swap,
//! strict hidden-dim validation (zero implicit folding), and fused TVQPACK UTF-8 / sampling.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

use serde_json::{Value, json};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_sdk::{
    Inkling2FusionLineage, Inkling2WorkingWeights, TvqPackGenerateOptions, TvqPackRuntimeEngine,
    Utf8StreamByteBuffer,
};
use tensvode_model_head::{
    JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule, save_head_bundle_dir,
};

use super::super::{ServeBackend, ServerState, ext, identity, serve_on_listener};

fn send_http(addr: SocketAddr, req: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let status = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body)
}

fn export_compact_fused_tvqpack(dir: &std::path::Path, seed: u64) -> String {
    let weights =
        Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
    let head = JevMoRDecisionHead::try_new_seeded(16, 8, 1.0, 0.35, seed).unwrap();
    let site = WritebackSiteId {
        layer: 3,
        pass: 2,
        site_name: "loop.pass_end".to_string(),
    };
    let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(16, 16, site).unwrap();
    wb.gate_alpha = 0.25;
    for (i, w) in wb.proj_weight.iter_mut().enumerate() {
        *w = (((i * 11 + 3) % 17) as f32 - 8.0) * 0.05;
    }
    let mut bundle = head
        .to_head_bundle(
            format!("fused-head-{seed:x}"),
            &weights.base_sha256,
            "inkling2_compact",
            "loop1_pass_end",
            "test",
        )
        .unwrap();
    wb.append_to_head_bundle(&mut bundle).unwrap();
    let head_sha = bundle.content_sha256();
    let lineage = Inkling2FusionLineage {
        abliteration_patch_sha256: Some("a".repeat(64)),
        sft_adapter_sha256: Some("b".repeat(64)),
        rl_adapter_sha256: Some("c".repeat(64)),
        merged_adapter_sha256: Some("c".repeat(64)),
        quant_codec: "tvq.inkling2.mixed_q4g32_ste_v1".to_string(),
    };
    weights
        .export_to_tvqpack_with_lineage(dir, &lineage, Some(&bundle))
        .unwrap();
    head_sha
}

#[test]
fn forecasts_http_modes_17_candidates_needs_candidates_and_bad_input_fail_closed() {
    let tmp = std::env::temp_dir().join(format!("tv_forecasts_http_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pkg_dir = tmp.join("pkg_a");
    let head_sha = export_compact_fused_tvqpack(&pkg_dir, 0x1111_AAAA);

    let engine = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    let receipt = engine.identity_receipt("inkling2-fused-a", Some("run-f1"));
    let state = Arc::new(
        ServerState::try_new_state_with_jev(
            "inkling2-fused-a".to_string(),
            Some(pkg_dir.clone()),
            ServeBackend::TvqPack(Box::new(engine)),
            receipt,
            ext::PdRuntimeTracker::disabled(),
            None,
            false,
        )
        .unwrap(),
    );

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let st_srv = Arc::clone(&state);
    let srv = thread::spawn(move || serve_on_listener(&listener, st_srv, Some(4)).unwrap());

    // 1. 17 arbitrary bound candidates with mode=adaptive_writeback -> 200, lm_head_calls==0, legacy_3class_used==false.
    let cands: Vec<Value> = (0..17)
        .map(|i| {
            let emb: Vec<f32> = (0..8)
                .map(|j| (((i * 7 + j * 3) % 11) as f32 - 5.0) * 0.1)
                .collect();
            json!({ "id": format!("tool_action_{i:02}"), "embedding": emb })
        })
        .collect();
    let body1 = json!({
        "prompt": "inspect workspace status and pick next command",
        "mode": "adaptive_writeback",
        "output_kind": "structured_forecast",
        "candidates": cands,
    })
    .to_string();
    let (st1, resp1) = send_http(
        addr,
        &format!(
            "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body1}",
            body1.len()
        ),
    );
    assert_eq!(st1, 200, "{resp1}");
    let j1: Value = serde_json::from_str(&resp1).unwrap();
    assert_eq!(j1["schema"], "tv-jev-forecast/v3");
    assert_eq!(j1["mode"], "adaptive_writeback");
    assert_eq!(j1["output_kind"], "structured_forecast");
    assert_eq!(j1["needs_candidates"], false);
    assert_eq!(j1["lm_head_calls"], 0);
    assert_eq!(j1["legacy_3class_used"], false);
    assert_eq!(j1["jev_head_sha256"].as_str(), Some(head_sha.as_str()));
    assert_eq!(j1["ranked_candidates"].as_array().unwrap().len(), 17);
    assert!(j1["feature_mode"].as_str().is_some());
    assert!(j1["layers_executed"].as_u64().unwrap_or(0) >= 1);

    // 2. Omitting candidates -> needs_candidates == true (zero hardcoded allow/clarify/refuse).
    let body2 = json!({ "prompt": "open ended task without candidates" }).to_string();
    let (st2, resp2) = send_http(
        addr,
        &format!(
            "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body2}",
            body2.len()
        ),
    );
    assert_eq!(st2, 200, "{resp2}");
    let j2: Value = serde_json::from_str(&resp2).unwrap();
    assert_eq!(j2["needs_candidates"], true);
    assert!(j2["ranked_candidates"].as_array().unwrap().is_empty());

    // 3. Unknown mode -> HTTP 400 fail-closed.
    let body3 = json!({ "prompt": "hello", "mode": "bogus_mode" }).to_string();
    let (st3, _) = send_http(
        addr,
        &format!(
            "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body3}",
            body3.len()
        ),
    );
    assert_eq!(st3, 400);

    // 4. Malformed candidate row -> HTTP 400 fail-closed.
    let body4 = json!({
        "prompt": "hello",
        "candidates": [{"id": "ok", "embedding": [1.0, 2.0]}]
    })
    .to_string();
    let (st4, _) = send_http(
        addr,
        &format!(
            "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body4}",
            body4.len()
        ),
    );
    assert_eq!(st4, 400);

    srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn state_tick_atomic_pre_validation_never_pollutes_frame_rev_or_zone_c_rewrites_and_same_rev_retry_succeeds()
 {
    let tmp = std::env::temp_dir().join(format!("tv_statetick_atomic_opts_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pkg_dir = tmp.join("pkg");
    let _ = export_compact_fused_tvqpack(&pkg_dir, 0x7777_4444);

    let engine = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    let receipt = engine.identity_receipt("inkling2-aura-tick", Some("run-aura-0"));
    let state = Arc::new(
        ServerState::try_new_state_with_jev(
            "inkling2-aura-tick".to_string(),
            Some(pkg_dir.clone()),
            ServeBackend::TvqPack(Box::new(engine)),
            receipt,
            ext::PdRuntimeTracker::disabled(),
            None,
            false,
        )
        .unwrap(),
    );
    let snap = state.active_payload();

    // 1. Fresh session (`sess-fresh`): invalid options at `frame_rev = 1` MUST NOT create/mutate
    //    session state, and immediate retry with the SAME `frame_rev = 1` MUST succeed with rewrites=1.
    let fresh_sid = "sess-fresh-atomic";
    for bad in [
        r#"{"frame_rev":1,"partial_text":"hello","options":[]}"#,
        r#"{"frame_rev":1,"partial_text":"hello","options":[123]}"#,
        r#"{"frame_rev":1,"partial_text":"hello","options":["act",null]}"#,
        r#"{"frame_rev":1,"partial_text":"hello","options":["act","   "]}"#,
        r#"{"frame_rev":1,"partial_text":"hello","candidates":null,"options":[123]}"#,
        r#"{"frame_rev":1,"partial_text":"hello","candidates":["act"],"options":["wait"]}"#,
        r#"{"frame_rev":1,"partial_text":[42],"options":["act","wait"]}"#,
        r#"{"frame_rev":1,"partial_text":"hello","act_min_confidence":"bad","options":["act","wait"]}"#,
        r#"{"frame_rev":1,"partial_text":"hello","escalate_threshold":1.5,"options":["act","wait"]}"#,
    ] {
        let err = state
            .decisions
            .evaluate_state_tick_with_lease(
                fresh_sid,
                &snap.backend,
                &snap.decision_lease,
                bad.as_bytes(),
            )
            .expect_err(&format!("invalid StateTick must fail closed: {bad}"));
        assert!(
            err.realtime_code().is_some(),
            "StateTick validation failure must emit RealtimeErrorCode, got: {err}"
        );
        assert_eq!(
            state.decisions.inspect_tick_session(fresh_sid),
            None,
            "failed validation on fresh session must not insert EphemeralTickState: {bad}"
        );
    }

    let ok1 = state
        .decisions
        .evaluate_state_tick_with_lease(
            fresh_sid,
            &snap.backend,
            &snap.decision_lease,
            br#"{"frame_rev":1,"partial_text":"hello","candidates":null,"options":["act","wait"]}"#,
        )
        .expect("same frame_rev=1 retry after invalid options must succeed");
    let pj1: Value = serde_json::from_str(&ok1.prejudge_json).unwrap();
    assert_eq!(pj1["frame_rev"], 1);
    assert_eq!(pj1["zone_c_rewrites"], 1);
    assert_eq!(
        state.decisions.inspect_tick_session(fresh_sid),
        Some((Some(1), 1))
    );

    // 2. Active session with Zone-A pinned and committed `frame_rev = 14` (`zone_c_rewrites = 1`):
    //    invalid options at `frame_rev = 15` MUST keep `(Some(14), 1)` intact, and same-`frame_rev = 15`
    //    valid retry MUST observe `rewrites_delta == 1` (`zone_c_rewrites: 1 -> 2`).
    let active_sid = "sess-aura-active";
    state.decisions.pin_session_zone_a(
        active_sid,
        &snap.backend,
        Some("System: Aura perception reflex."),
        None,
    );
    let out14 = state
        .decisions
        .evaluate_state_tick_with_lease(
            active_sid,
            &snap.backend,
            &snap.decision_lease,
            br#"{"frame_rev":14,"partial_text":"open compose","options":["act","wait"]}"#,
        )
        .unwrap();
    let pj14: Value = serde_json::from_str(&out14.prejudge_json).unwrap();
    let rewrites_before = pj14["zone_c_rewrites"].as_u64().unwrap();
    assert_eq!(pj14["frame_rev"], 14);
    assert_eq!(rewrites_before, 1);
    assert_eq!(
        state.decisions.inspect_tick_session(active_sid),
        Some((Some(14), 1))
    );

    for bad15 in [
        r#"{"frame_rev":15,"partial_text":"send draft","options":[]}"#,
        r#"{"frame_rev":15,"partial_text":"send draft","options":[999]}"#,
        r#"{"frame_rev":15,"partial_text":"send draft","candidates":null,"options":[null]}"#,
        r#"{"frame_rev":15,"partial_text":"send draft","candidates":["act"],"options":["abort"]}"#,
        r#"{"frame_rev":15,"partial_text":"send draft","act_min_confidence":-0.1,"options":["act","wait"]}"#,
    ] {
        assert!(
            state
                .decisions
                .evaluate_state_tick_with_lease(
                    active_sid,
                    &snap.backend,
                    &snap.decision_lease,
                    bad15.as_bytes(),
                )
                .is_err(),
            "bad frame_rev=15 payload must fail closed: {bad15}"
        );
        assert_eq!(
            state.decisions.inspect_tick_session(active_sid),
            Some((Some(14), 1)),
            "rejected frame_rev=15 must preserve committed rev=14 and zone_c_rewrites=1: {bad15}"
        );
    }

    let out15 = state
        .decisions
        .evaluate_state_tick_with_lease(
            active_sid,
            &snap.backend,
            &snap.decision_lease,
            br#"{"frame_rev":15,"partial_text":"send draft","options":["act","wait"]}"#,
        )
        .expect("legal retry with same frame_rev=15 must succeed");
    let pj15: Value = serde_json::from_str(&out15.prejudge_json).unwrap();
    let rewrites_after = pj15["zone_c_rewrites"].as_u64().unwrap();
    assert_eq!(pj15["frame_rev"], 15);
    assert_eq!(
        rewrites_after - rewrites_before,
        1,
        "rewrites_delta after rejected attempt + valid retry must equal 1"
    );
    assert_eq!(
        state.decisions.inspect_tick_session(active_sid),
        Some((Some(15), 2))
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn state_tick_frame0_idempotent_failed_retry_and_mutually_exclusive_escalate() {
    let tmp = std::env::temp_dir().join(format!("tv_statetick_j17_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pkg_dir = tmp.join("pkg");
    let _ = export_compact_fused_tvqpack(&pkg_dir, 0x2222_BBBB);
    let engine = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    let receipt = engine.identity_receipt("inkling2-j17", Some("run-j17"));
    let state = ServerState::try_new_state_with_jev(
        "inkling2-j17".to_string(),
        Some(pkg_dir.clone()),
        ServeBackend::TvqPack(Box::new(engine)),
        receipt,
        ext::PdRuntimeTracker::disabled(),
        None,
        false,
    )
    .unwrap();
    let snap = state.active_payload();

    // 1. frame_rev == 0 succeeds, identical replay is idempotent, conflicting payload fails closed.
    let f0 = json!({
        "frame_rev": 0,
        "partial_text": "hello frame zero",
        "candidates": ["a", "b"],
        "act_min_confidence": 0.0,
        "escalate_threshold": 1.0,
    })
    .to_string();
    let out0 = state
        .decisions
        .evaluate_state_tick_with_lease("sid-1", &snap.backend, &snap.decision_lease, f0.as_bytes())
        .unwrap();
    let out0_replay = state
        .decisions
        .evaluate_state_tick_with_lease("sid-1", &snap.backend, &snap.decision_lease, f0.as_bytes())
        .unwrap();
    assert_eq!(out0.prejudge_json, out0_replay.prejudge_json);
    let v0: Value = serde_json::from_str(&out0.prejudge_json).unwrap();
    assert_eq!(v0["zone_c_rewrites"], 1);

    let f0_conflict = json!({
        "frame_rev": 0,
        "partial_text": "DIFFERENT payload on committed frame 0",
        "candidates": ["a", "b"],
    })
    .to_string();
    assert!(
        state
            .decisions
            .evaluate_state_tick_with_lease(
                "sid-1",
                &snap.backend,
                &snap.decision_lease,
                f0_conflict.as_bytes(),
            )
            .is_err()
    );

    // 2. Malformed frame_rev == 1 fails without advancing state -> valid retry of frame_rev == 1 succeeds.
    let f1_bad = json!({
        "frame_rev": 1,
        "partial_text": "bad opts",
        "candidates": [123, "ok"],
    })
    .to_string();
    assert!(
        state
            .decisions
            .evaluate_state_tick_with_lease(
                "sid-1",
                &snap.backend,
                &snap.decision_lease,
                f1_bad.as_bytes(),
            )
            .is_err()
    );

    // 3. Escalate mutually exclusive with final ACT: escalate_threshold=0.0 forces escalate_loops=true -> action_line_json == None!
    let f1_escalate = json!({
        "frame_rev": 1,
        "partial_text": "needs deeper loop verification",
        "candidates": ["act_now", "wait"],
        "act_min_confidence": 0.0,
        "escalate_threshold": 0.0,
    })
    .to_string();
    let out1 = state
        .decisions
        .evaluate_state_tick_with_lease(
            "sid-1",
            &snap.backend,
            &snap.decision_lease,
            f1_escalate.as_bytes(),
        )
        .unwrap();
    let v1: Value = serde_json::from_str(&out1.prejudge_json).unwrap();
    assert_eq!(v1["escalate_loops"], true);
    assert_eq!(v1["tick_status"], "escalate");
    assert_eq!(v1["zone_c_rewrites"], 2);
    assert!(
        out1.action_line_json.is_none(),
        "must NOT emit final ACT when escalate_loops is true"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn atomic_generation_lease_a_b_a_swap_and_dim_mismatch_rejection() {
    let tmp = std::env::temp_dir().join(format!("tv_gen_lease_j18_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pkg_a = tmp.join("pkg_a");
    let pkg_b = tmp.join("pkg_b");
    let sha_a = export_compact_fused_tvqpack(&pkg_a, 0xAAAA_0001);
    let sha_b = export_compact_fused_tvqpack(&pkg_b, 0xBBBB_0002);
    assert_ne!(sha_a, sha_b);

    let eng_a = TvqPackRuntimeEngine::open(&pkg_a).unwrap();
    let rcpt_a = eng_a.identity_receipt("inkling2-ab", Some("run-ab"));
    let state = ServerState::try_new_state_with_jev(
        "inkling2-ab".to_string(),
        Some(pkg_a.clone()),
        ServeBackend::TvqPack(Box::new(eng_a)),
        rcpt_a,
        ext::PdRuntimeTracker::disabled(),
        None,
        false,
    )
    .unwrap();

    // Hold in-flight lease on generation 0 (A).
    let inflight_a = state.active_payload();
    assert_eq!(inflight_a.decision_lease.generation_id, 0);
    assert_eq!(
        inflight_a.decision_lease.jev_head_sha256.as_deref(),
        Some(sha_a.as_str())
    );

    // Swap A -> B atomically.
    state
        .sync_quant_activated_snapshot(
            "snap_b_000000000001",
            "bind_b_000001",
            "plan_b_000001",
            1,
            Some(&pkg_b),
        )
        .unwrap();
    let active_b = state.active_payload();
    assert_eq!(active_b.decision_lease.generation_id, 1);
    assert_eq!(
        active_b.decision_lease.jev_head_sha256.as_deref(),
        Some(sha_b.as_str())
    );
    let health_b: Value = serde_json::from_str(&identity::format_health_json(&state)).unwrap();
    assert_eq!(health_b["jev_head_sha256"].as_str(), Some(sha_b.as_str()));
    assert_eq!(health_b["generation_id"], 1);
    // In-flight A lease STILL holds A's exact head & generation!
    assert_eq!(
        inflight_a.decision_lease.jev_head_sha256.as_deref(),
        Some(sha_a.as_str())
    );

    // Rollback B -> A atomically.
    state
        .sync_quant_rolled_back_snapshot("snap_a_000000000000", "bind_a_000000", "plan_a_000000", 0)
        .unwrap();
    let restored_a = state.active_payload();
    assert_eq!(restored_a.decision_lease.generation_id, 0);
    assert_eq!(
        restored_a.decision_lease.jev_head_sha256.as_deref(),
        Some(sha_a.as_str())
    );

    // Negative control: sidecar head with mismatched hidden_dim (8 != 16) MUST be rejected fail-closed.
    let bad_sidecar_dir = tmp.join("bad_sidecar");
    let bad_head = JevMoRDecisionHead::try_new_seeded(8, 8, 1.0, 0.35, 0xCAFE).unwrap();
    let bad_bundle = bad_head
        .to_head_bundle("bad-dim", "base", "graph", "site", "test")
        .unwrap();
    save_head_bundle_dir(&bad_bundle, &bad_sidecar_dir).unwrap();
    let eng_a2 = TvqPackRuntimeEngine::open(&pkg_a).unwrap();
    let rcpt_a2 = eng_a2.identity_receipt("inkling2-ab", Some("run-bad"));
    let err = ServerState::try_new_state_with_jev(
        "inkling2-ab".to_string(),
        Some(pkg_a.clone()),
        ServeBackend::TvqPack(Box::new(eng_a2)),
        rcpt_a2,
        ext::PdRuntimeTracker::disabled(),
        Some(&bad_sidecar_dir),
        false,
    );
    assert!(
        err.is_err(),
        "sidecar head with mismatched hidden_dim must be rejected fail-closed (no implicit folding)"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn fused_tvqpack_utf8_streaming_sampling_seed_and_unsupported_schema() {
    // 1. Byte-buffered UTF-8 streaming across Georgian + CJK + emoji split 1 byte at a time.
    let multi = "გამარჯობა 世界 🚀🔥 ok";
    let mut buf = Utf8StreamByteBuffer::default();
    let mut streamed = String::new();
    for &b in multi.as_bytes() {
        streamed.push_str(&buf.push_and_drain(&[b]));
    }
    streamed.push_str(&buf.flush_remaining());
    assert_eq!(streamed, multi);
    assert!(!streamed.contains('\u{FFFD}'));

    // 2. Seeded sampling & unsupported json_schema fail-closed on compact fused TVQPACK.
    let tmp = std::env::temp_dir().join(format!("tv_fused_j24_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pkg_dir = tmp.join("pkg");
    let _ = export_compact_fused_tvqpack(&pkg_dir, 0x3333_CCCC);
    let eng = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();

    let opts_a = TvqPackGenerateOptions {
        max_tokens: 6,
        temperature: 1.4,
        top_p: 1.0,
        seed: Some(42),
        ..TvqPackGenerateOptions::default()
    };
    let mut deltas = String::new();
    let r1 = eng
        .generate_tokens_streaming_with_options(
            IsolationDomainId::authorized_public(),
            "hello world",
            &opts_a,
            None,
            Some(&mut |d| {
                deltas.push_str(d);
                Ok(())
            }),
        )
        .unwrap();
    let r2 = eng
        .generate_tokens_streaming_with_options(
            IsolationDomainId::authorized_public(),
            "hello world",
            &opts_a,
            None,
            None,
        )
        .unwrap();
    assert_eq!(
        r1.text, deltas,
        "SSE delta concatenation must equal non-streaming text"
    );
    assert_eq!(r1.text, r2.text, "fixed seed must reproduce bit-exact");

    // Different seed at high temperature must diverge from seed=42 (proving sampling is active, not silent argmax).
    let mut saw_diff = false;
    for alt_seed in [7_u64, 99, 1337, 99999] {
        let mut opts_b = opts_a.clone();
        opts_b.seed = Some(alt_seed);
        let rb = eng
            .generate_tokens_streaming_with_options(
                IsolationDomainId::authorized_public(),
                "hello world",
                &opts_b,
                None,
                None,
            )
            .unwrap();
        if rb.text != r1.text {
            saw_diff = true;
            break;
        }
    }
    assert!(
        saw_diff,
        "temperature > 0 with different seeds must not stay pinned to argmax"
    );

    // Unsupported json_schema fails closed with CoreError::Unsupported.
    let bad_schema = TvqPackGenerateOptions {
        json_schema: Some(r#"{"type":"object"}"#.to_string()),
        ..TvqPackGenerateOptions::default()
    };
    let err = eng.generate_tokens_streaming_with_options(
        IsolationDomainId::authorized_public(),
        "hello",
        &bad_schema,
        None,
        None,
    );
    assert!(err.is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn http_chat_completions_on_fused_tvqpack_reuses_prx_system_and_tools_prefix_and_misses_on_edit() {
    let tmp = std::env::temp_dir().join(format!("tv_prx_http_prefix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pkg_dir = tmp.join("pkg");
    let _ = export_compact_fused_tvqpack(&pkg_dir, 0x0660_ABCD);
    let engine = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    let ink2_arc = engine.real_inkling2_engine_arc().unwrap();
    let receipt = engine.identity_receipt("inkling2-prx-066", Some("run-066"));

    let state = Arc::new(
        ServerState::try_new_state_with_jev(
            "inkling2-prx-066".to_string(),
            Some(pkg_dir.clone()),
            ServeBackend::TvqPack(Box::new(engine)),
            receipt,
            ext::PdRuntimeTracker::disabled(),
            None,
            false,
        )
        .unwrap(),
    );

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let st_srv = Arc::clone(&state);
    let srv = thread::spawn(move || serve_on_listener(&listener, st_srv, Some(3)).unwrap());

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace source file",
                "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command in workspace",
                "parameters": { "type": "object", "properties": { "cmd": { "type": "string" } } }
            }
        }
    ]);

    // Turn 1: cold static prefix (`developer` role + `tools`) + user query 1
    let req1 = json!({
        "model": "inkling2-prx-066",
        "max_tokens": 3,
        "temperature": 0.0,
        "tools": tools,
        "messages": [
            { "role": "developer", "content": "You are PRX coding agent policy_alpha." },
            { "role": "user", "content": "Check git status in workspace" }
        ]
    })
    .to_string();
    let (code1, body1) = send_http(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req1}",
            req1.len()
        ),
    );
    assert_eq!(code1, 200, "{body1}");
    let s1 = ink2_arc.prefix_cache_stats();
    assert_eq!(s1.hits, 0);
    assert_eq!(s1.misses, 1);
    assert!(s1.inserts >= 1);

    // Turn 2: identical `developer` + `tools` static prefix, different user query -> MUST HIT!
    let req2 = json!({
        "model": "inkling2-prx-066",
        "max_tokens": 3,
        "temperature": 0.0,
        "tools": tools,
        "messages": [
            { "role": "developer", "content": "You are PRX coding agent policy_alpha." },
            { "role": "user", "content": "Run unit tests on metal kernels" }
        ]
    })
    .to_string();
    let (code2, body2) = send_http(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req2}",
            req2.len()
        ),
    );
    assert_eq!(code2, 200, "{body2}");
    let s2 = ink2_arc.prefix_cache_stats();
    assert_eq!(s2.hits, 1, "Turn 2 must hit cached PRX static prefix");
    assert!(s2.last_restored_tokens > 20);

    // Turn 3 (Negative Control): 1-token perturbation in developer prompt -> MUST MISS!
    let req3 = json!({
        "model": "inkling2-prx-066",
        "max_tokens": 3,
        "temperature": 0.0,
        "tools": tools,
        "messages": [
            { "role": "developer", "content": "You are PRX coding agent policy_beta." },
            { "role": "user", "content": "Run unit tests on metal kernels" }
        ]
    })
    .to_string();
    let (code3, body3) = send_http(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req3}",
            req3.len()
        ),
    );
    assert_eq!(code3, 200, "{body3}");
    let s3 = ink2_arc.prefix_cache_stats();
    assert_eq!(
        s3.hits, 1,
        "perturbed static prefix must not increment hits"
    );
    assert_eq!(s3.misses, 2, "perturbed static prefix must record a miss");
    assert_eq!(s3.last_restored_tokens, 0);

    srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn state_tick_live_tcp_wire_invalid_options_never_pollutes_frame_rev_and_same_rev_retry_has_rewrites_delta_1()
 {
    use tensvode_server_stream::{FrameKind, TRACK_CONTROL, WireFrame};
    use tensvode_server_ws::{read_wire_frame, write_wire_frame};

    let tmp = std::env::temp_dir().join(format!("tv_statetick_wire_atomic_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pkg_dir = tmp.join("pkg");
    let _ = export_compact_fused_tvqpack(&pkg_dir, 0x8888_5555);

    let engine = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
    let receipt = engine.identity_receipt("inkling2-aura-wire", Some("run-aura-wire"));
    let state = Arc::new(
        ServerState::try_new_state_with_jev(
            "inkling2-aura-wire".to_string(),
            Some(pkg_dir.clone()),
            ServeBackend::TvqPack(Box::new(engine)),
            receipt,
            ext::PdRuntimeTracker::disabled(),
            None,
            false,
        )
        .unwrap(),
    );

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_cl = Arc::clone(&state);
    let srv = thread::spawn(move || {
        let _ = serve_on_listener(&listener, st_cl, Some(1));
    });

    let mut tcp = TcpStream::connect(addr).unwrap();
    let init = WireFrame::text(
        FrameKind::SessionInit,
        0,
        TRACK_CONTROL,
        1,
        100,
        r#"{"max_tokens":4}"#,
    )
    .unwrap();
    write_wire_frame(&mut tcp, &init).unwrap();
    let ready = read_wire_frame(&mut tcp).unwrap();
    assert_eq!(ready.header.kind, FrameKind::SessionReady);

    // 1. Valid `frame_rev = 7` commits `zone_c_rewrites = 1`.
    let tick7 = WireFrame::text(
        FrameKind::StateTick,
        0,
        TRACK_CONTROL,
        2,
        200,
        r#"{"frame_rev":7,"partial_text":"open compose","options":["act","wait"],"act_min_confidence":0.99,"escalate_threshold":0.99}"#,
    )
    .unwrap();
    write_wire_frame(&mut tcp, &tick7).unwrap();
    let pj7 = read_wire_frame(&mut tcp).unwrap();
    assert_eq!(pj7.header.kind, FrameKind::JevPreJudge);
    let v7: Value = serde_json::from_slice(&pj7.payload).unwrap();
    assert_eq!(v7["frame_rev"], 7);
    assert_eq!(v7["zone_c_rewrites"], 1);

    // 2. Invalid `options` (`[123]`) at `frame_rev = 8` MUST emit `ErrorFrame` without mutating state.
    let tick8_bad = WireFrame::text(
        FrameKind::StateTick,
        0,
        TRACK_CONTROL,
        3,
        300,
        r#"{"frame_rev":8,"partial_text":"send draft","candidates":null,"options":[123]}"#,
    )
    .unwrap();
    write_wire_frame(&mut tcp, &tick8_bad).unwrap();
    let err_frame = read_wire_frame(&mut tcp).unwrap();
    assert_eq!(err_frame.header.kind, FrameKind::ErrorFrame);

    // 3. Valid retry at the EXACT SAME `frame_rev = 8` MUST succeed with `rewrites_delta == 1`.
    let tick8_ok = WireFrame::text(
        FrameKind::StateTick,
        0,
        TRACK_CONTROL,
        4,
        400,
        r#"{"frame_rev":8,"partial_text":"send draft","options":["act","wait"],"act_min_confidence":0.99,"escalate_threshold":0.99}"#,
    )
    .unwrap();
    write_wire_frame(&mut tcp, &tick8_ok).unwrap();
    let pj8 = read_wire_frame(&mut tcp).unwrap();
    assert_eq!(pj8.header.kind, FrameKind::JevPreJudge);
    let v8: Value = serde_json::from_slice(&pj8.payload).unwrap();
    assert_eq!(v8["frame_rev"], 8);
    assert_eq!(v8["zone_c_rewrites"], 2);

    let close = WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 5, 500, "").unwrap();
    write_wire_frame(&mut tcp, &close).unwrap();
    let _ = read_wire_frame(&mut tcp);
    drop(tcp);
    srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}
