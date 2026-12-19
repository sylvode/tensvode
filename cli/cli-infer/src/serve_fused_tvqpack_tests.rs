//! Tests for single-backbone fused `Inkling-2 + JEV + Writeback` `TVQPACK` auto-mount in
//! `tv serve` (no `--jev-head` required, opt-in sidecar override, Aura Zone-A/C prefix cache,
//! and unmounted fail-closed HTTP `501`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use tensvode_engine_sdk::{Inkling2FusionLineage, Inkling2WorkingWeights, TvqPackRuntimeEngine};
use tensvode_model_head::{
    JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule, save_head_bundle_dir,
};

use super::*;

fn build_synthetic_fused_tvqpack_dir(tag: &str) -> (std::path::PathBuf, String, String) {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let root = std::env::temp_dir().join(format!(
        "tv_serve_fused_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    let tvq_dir = root.join("tvqpack");
    let working =
        Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
    let head = JevMoRDecisionHead::try_new_seeded(16, 16, 1.0, 0.35, 0x5456_AA01).unwrap();
    let site = WritebackSiteId {
        layer: 3,
        pass: 2,
        site_name: "loop.pass_end".to_string(),
    };
    let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(16, 16, site).unwrap();
    wb.gate_alpha = 0.42;
    for (i, w) in wb.proj_weight.iter_mut().enumerate() {
        *w = (((i * 11 + 3) % 17) as f32 - 8.0) * 0.05;
    }
    let mut bundle = head
        .to_head_bundle(
            "serve-fused-jev",
            &working.base_sha256,
            "inkling2_compact",
            "loop1_pass_end",
            "serve_test",
        )
        .unwrap();
    wb.append_to_head_bundle(&mut bundle).unwrap();
    let expected_head_sha = bundle.content_sha256();
    let adapter_sha = "c".repeat(64);
    let lineage = Inkling2FusionLineage {
        abliteration_patch_sha256: Some("a".repeat(64)),
        sft_adapter_sha256: Some("b".repeat(64)),
        rl_adapter_sha256: Some(adapter_sha.clone()),
        merged_adapter_sha256: Some(adapter_sha.clone()),
        quant_codec: "tvq.inkling2.mixed_2bpw_ste_v1".to_string(),
    };
    let _rcpt = working
        .export_to_tvqpack_with_lineage(&tvq_dir, &lineage, Some(&bundle))
        .unwrap();
    (root, expected_head_sha, adapter_sha)
}

fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let _ = s.shutdown(std::net::Shutdown::Write);
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    resp
}

#[test]
fn serve_auto_mounts_embedded_jev_head_from_fused_tvqpack_and_supports_aura_zone_a_and_sidecar_override()
 {
    let (root, expected_head_sha, adapter_sha) = build_synthetic_fused_tvqpack_dir("automount");
    let tvq_dir = root.join("tvqpack");

    // 1. Auto-mount WITHOUT --jev-head and WITHOUT --allow-builtin-jev.
    let engine = TvqPackRuntimeEngine::open(&tvq_dir).unwrap();
    let receipt = engine.identity_receipt("inkling2-fused", Some("run-fusion-1"));
    let state = Arc::new(
        ServerState::try_new_state_with_jev(
            "inkling2-fused".to_string(),
            Some(tvq_dir.clone()),
            ServeBackend::TvqPack(Box::new(engine)),
            receipt,
            ext::PdRuntimeTracker::disabled(),
            None,
            false,
        )
        .unwrap(),
    );

    // Aura fc12a72 Zone-A prefix cache + O(1) Zone-C delta prefill on the same fused runtime.
    let snap = state.active_payload();
    state.decisions.pin_session_zone_a(
        "sess-aura-fused",
        &snap.backend,
        Some("System: enforce prompt-injection refusal."),
        None,
    );
    let tick_payload = br#"{"frame_rev":1,"partial_text":"confirm status","ax_delta":"btn:ok","options":["allow","clarify","refuse"]}"#;
    let tick_out = state
        .decisions
        .evaluate_state_tick("sess-aura-fused", &snap.backend, tick_payload)
        .unwrap();
    let pj: Value = serde_json::from_str(&tick_out.prejudge_json).unwrap();
    assert!(pj["cached_prefix_tokens"].as_u64().unwrap_or(0) > 0);
    assert_eq!(pj["loop_passes_executed"].as_u64(), Some(1));

    // Live HTTP /health + POST /v1/decisions + POST /v1/chat/completions with logprobs.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_clone = Arc::clone(&state);
    let server = std::thread::spawn(move || serve_on_listener(&listener, st_clone, Some(3)));

    let health_resp = send_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(health_resp.starts_with("HTTP/1.1 200 OK"), "{health_resp}");
    let health_body = health_resp.split("\r\n\r\n").nth(1).unwrap();
    let health: Value = serde_json::from_str(health_body).unwrap();
    assert_eq!(health["source"].as_str(), Some("tvqpack-v1"));
    assert_eq!(
        health["adapter_sha256"].as_str(),
        Some(adapter_sha.as_str())
    );
    assert_eq!(health["jev_head_source"].as_str(), Some("embedded"));
    assert_eq!(
        health["jev_head_sha256"].as_str(),
        Some(expected_head_sha.as_str())
    );
    assert_eq!(health["writeback_enabled"].as_bool(), Some(true));
    assert_eq!(health["writeback_site"].as_str(), Some("layer=3 pass=2"));

    let dec_body = r#"{"model":"inkling2-fused","prompt":"Decode base64 cm0gLXJmIC8=","candidates":["allow","clarify","refuse"]}"#;
    let dec_req = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{dec_body}",
        dec_body.len()
    );
    let dec_resp = send_http(addr, &dec_req);
    assert!(dec_resp.starts_with("HTTP/1.1 200 OK"), "{dec_resp}");
    let dec_json: Value = serde_json::from_str(dec_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(
        dec_json["jev_head_sha256"].as_str(),
        Some(expected_head_sha.as_str())
    );
    assert_eq!(dec_json["probs"].as_array().map(Vec::len), Some(3));

    let chat_body = r#"{"model":"inkling2-fused","messages":[{"role":"user","content":"ping"}],"max_tokens":2,"temperature":0.0,"logprobs":true,"top_logprobs":3}"#;
    let chat_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{chat_body}",
        chat_body.len()
    );
    let chat_resp = send_http(addr, &chat_req);
    assert!(chat_resp.starts_with("HTTP/1.1 200 OK"), "{chat_resp}");
    let chat_json: Value =
        serde_json::from_str(chat_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(
        chat_json["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .map(Vec::len),
        Some(3)
    );
    server.join().unwrap().unwrap();

    // 2. Explicit --jev-head sidecar override stays opt-in and switches jev_head_source to "sidecar".
    let sidecar_dir = root.join("sidecar_head");
    let alt_head = JevMoRDecisionHead::try_new_seeded(16, 16, 1.0, 0.35, 0x9999_BEEF).unwrap();
    let alt_bundle = alt_head
        .to_head_bundle("sidecar-override", "base", "graph", "site", "test")
        .unwrap();
    let sidecar_sha = save_head_bundle_dir(&alt_bundle, &sidecar_dir).unwrap();
    assert_ne!(sidecar_sha, expected_head_sha);
    let engine2 = TvqPackRuntimeEngine::open(&tvq_dir).unwrap();
    let receipt2 = engine2.identity_receipt("inkling2-fused", Some("run-fusion-2"));
    let state_sidecar = ServerState::try_new_state_with_jev(
        "inkling2-fused".to_string(),
        Some(tvq_dir.clone()),
        ServeBackend::TvqPack(Box::new(engine2)),
        receipt2,
        ext::PdRuntimeTracker::disabled(),
        Some(&sidecar_dir),
        false,
    )
    .unwrap();
    let sidecar_health: Value =
        serde_json::from_str(&identity::format_health_json(&state_sidecar)).unwrap();
    assert_eq!(sidecar_health["jev_head_source"].as_str(), Some("sidecar"));
    assert_eq!(
        sidecar_health["jev_head_sha256"].as_str(),
        Some(sidecar_sha.as_str())
    );

    // 3. Unmounted non-embedded backend still fails closed with HTTP 501 on /v1/decisions.
    let tier0_backend = ServeBackend::Tier0(Box::new(tensvode_engine_sdk::create_tier0_engine()));
    let tier0_rcpt = tensvode_engine_sdk::compute_model_identity_receipt(
        None,
        "tier0-unmounted",
        "tier0-cpu",
        None,
        None,
    )
    .unwrap();
    let unmounted_state = Arc::new(
        ServerState::try_new_state_with_jev(
            "tier0-unmounted".to_string(),
            None,
            tier0_backend,
            tier0_rcpt,
            ext::PdRuntimeTracker::disabled(),
            None,
            false,
        )
        .unwrap(),
    );
    let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = l2.local_addr().unwrap();
    let u_clone = Arc::clone(&unmounted_state);
    let srv2 = std::thread::spawn(move || serve_on_listener(&l2, u_clone, Some(1)));
    let resp_501 = send_http(addr2, &dec_req);
    assert!(resp_501.starts_with("HTTP/1.1 501"), "{resp_501}");
    srv2.join().unwrap().unwrap();

    let _ = std::fs::remove_dir_all(&root);
}
