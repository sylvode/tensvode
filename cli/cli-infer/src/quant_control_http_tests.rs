#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use ed25519_dalek::SigningKey;
use tensvode_core_error::{CoreError, QuantErrorCode};
use tensvode_engine_sdk::{compute_model_identity_receipt, create_tier0_engine};
use tensvode_quant_ir::Digest;
use tensvode_runtime_lifecycle::BadPageCircuitBreakerConfig;

use super::*;
use crate::openai_serve::{
    BackendGenerateOutput, ServeBackend, ServerState, ext, parse_json, serve_on_listener,
};

fn signing_key(seed: u8) -> SigningKey {
    SigningKey::from_bytes(&[seed; 32])
}

fn make_test_state_with_backend(backend: ServeBackend) -> Arc<ServerState> {
    let receipt = compute_model_identity_receipt(
        None,
        "ds41-quant-model",
        "metal-qwen4",
        None,
        Some("q43-q78-test"),
    )
    .unwrap();
    Arc::new(ServerState::new_state(
        "ds41-quant-model".to_string(),
        None,
        backend,
        receipt,
        ext::PdRuntimeTracker::disabled(),
    ))
}

fn make_tier0_test_state() -> Arc<ServerState> {
    make_test_state_with_backend(ServeBackend::Tier0(Box::new(create_tier0_engine())))
}

fn http_call(
    state: &Arc<ServerState>,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = Arc::clone(state);
    let srv = thread::spawn(move || {
        let _ = serve_on_listener(&listener, st, Some(1));
    });
    let resp = send_raw_http(addr, method, path, headers, body);
    srv.join().unwrap();
    resp
}

fn send_raw_http(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, String) {
    let mut client = TcpStream::connect(addr).unwrap();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str(&format!(
        "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ));
    client.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    client.read_to_string(&mut resp).unwrap();
    let status = resp
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body_part = resp
        .split_once("\r\n\r\n")
        .map_or("", |(_, b)| b)
        .to_string();
    (status, body_part)
}

fn setup_two_tenants_and_keys(
    state: &ServerState,
) -> (SigningKey, SigningKey, SigningKey, Digest, Digest) {
    let sk_stage = signing_key(0x11);
    let sk_activate = signing_key(0x22);
    let sk_rollback = signing_key(0x33);

    state
        .quant_control
        .verifier
        .register_trusted_pubkey(
            QuantTicketDomain::Stage,
            "ops-stage-k1",
            "ed25519",
            sk_stage.verifying_key().to_bytes(),
        )
        .unwrap();
    state
        .quant_control
        .verifier
        .register_trusted_pubkey(
            QuantTicketDomain::Activate,
            "ops-activate-k1",
            "ed25519",
            sk_activate.verifying_key().to_bytes(),
        )
        .unwrap();
    state
        .quant_control
        .verifier
        .register_trusted_pubkey(
            QuantTicketDomain::Rollback,
            "ops-rollback-k1",
            "ed25519",
            sk_rollback.verifying_key().to_bytes(),
        )
        .unwrap();
    state
        .quant_control
        .verifier
        .set_clock_override_unix(Some(1_800_000_000));

    let graph_red = Digest::hash_domain("test_graph", b"tenant-red-ds41");
    let bind_red_v0 = Digest::hash_domain("test_bind", b"tenant-red-v0");
    let bind_red_v1 = Digest::hash_domain("test_bind", b"tenant-red-v1");
    let plan_red_v0 = Digest::hash_domain("test_plan", b"tenant-red-plan-v0");

    state
        .quant_control
        .register_tenant_domain(
            "tenant-red",
            QuantTenantArtifact {
                artifact_id: "tvq-red-v0".to_string(),
                model_id: "ds41-red".to_string(),
                variant_id: "ih4-v0".to_string(),
                format_label: "tv.ds_ih4_swar_v1".to_string(),
                backend_label: "metal-ds41".to_string(),
                graph_id: graph_red,
                binding_id: bind_red_v0,
                receipt_digest: Digest::hash_domain("rcpt", b"red-v0"),
                weights_bytes: 512 * 1024 * 1024,
                kv_bytes_per_token: 64,
            },
            plan_red_v0,
            BadPageCircuitBreakerConfig {
                max_bad_pages_before_trip: 1,
            },
        )
        .unwrap();

    state
        .quant_control
        .register_tenant_artifact(
            "tenant-red",
            QuantTenantArtifact {
                artifact_id: "tvq-red-v1".to_string(),
                model_id: "ds41-red".to_string(),
                variant_id: "ih4-v1".to_string(),
                format_label: "tv.ds_ih4_swar_v1".to_string(),
                backend_label: "metal-ds41".to_string(),
                graph_id: graph_red,
                binding_id: bind_red_v1,
                receipt_digest: Digest::hash_domain("rcpt", b"red-v1"),
                weights_bytes: 512 * 1024 * 1024,
                kv_bytes_per_token: 64,
            },
        )
        .unwrap();

    let graph_blue = Digest::hash_domain("test_graph", b"tenant-blue-qwen4");
    let bind_blue_v0 = Digest::hash_domain("test_bind", b"tenant-blue-v0");
    let plan_blue_v0 = Digest::hash_domain("test_plan", b"tenant-blue-plan-v0");
    state
        .quant_control
        .register_tenant_domain(
            "tenant-blue",
            QuantTenantArtifact {
                artifact_id: "tvq-blue-v0".to_string(),
                model_id: "qwen4-blue".to_string(),
                variant_id: "nvfp4-v0".to_string(),
                format_label: "tv.nvfp4.g16_e4m3_global_v1".to_string(),
                backend_label: "cuda-qwen4".to_string(),
                graph_id: graph_blue,
                binding_id: bind_blue_v0,
                receipt_digest: Digest::hash_domain("rcpt", b"blue-v0"),
                weights_bytes: 256 * 1024 * 1024,
                kv_bytes_per_token: 64,
            },
            plan_blue_v0,
            BadPageCircuitBreakerConfig::default(),
        )
        .unwrap();

    (sk_stage, sk_activate, sk_rollback, bind_red_v0, bind_red_v1)
}

#[test]
fn t_q43_pos() {
    let state = make_tier0_test_state();
    let (sk_stage, sk_activate, sk_rollback, bind_v0, bind_v1) = setup_two_tenants_and_keys(&state);
    let now = 1_800_000_000_u64;

    // 1. GET /v1/quant/capabilities filtered strictly by caller tenant IsolationDomainId.
    let (st, red_caps) = http_call(
        &state,
        "GET",
        "/v1/quant/capabilities",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        "",
    );
    assert_eq!(st, 200, "red capabilities failed: {red_caps}");
    assert!(red_caps.contains("tvq-red-v0"));
    assert!(red_caps.contains("tvq-red-v1"));
    assert!(red_caps.contains("metal-ds41"));
    assert!(!red_caps.contains("tvq-blue-v0"));
    assert!(!red_caps.contains("cuda-qwen4"));

    let (st, blue_caps) = http_call(
        &state,
        "GET",
        "/v1/quant/capabilities",
        &[("X-Tensvode-Isolation-Domain", "tenant-blue")],
        "",
    );
    assert_eq!(st, 200, "blue capabilities failed: {blue_caps}");
    assert!(blue_caps.contains("tvq-blue-v0"));
    assert!(blue_caps.contains("cuda-qwen4"));
    assert!(!blue_caps.contains("tvq-red-v0"));

    // 2. POST /v1/quant/plans with server-registered artifact_id + 1M context baseline simulation.
    let plan_req =
        r#"{"artifact_id":"tvq-red-v1","ceiling_bytes":2147483648,"context_tokens":1048576}"#;
    let (st, plan_resp) = http_call(
        &state,
        "POST",
        "/v1/quant/plans",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        plan_req,
    );
    assert_eq!(st, 200, "plan failed: {plan_resp}");
    let plan_json = parse_json(&plan_resp).unwrap();
    let plan_id = plan_json
        .get("plan_id")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    let plan_job_id = plan_json
        .get("job_id")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        plan_json.get("context_tokens").unwrap().as_usize(),
        Some(1_048_576)
    );

    // 3. POST /v1/quant/stages with ops role + stage-domain Ed25519 ticket -> returns StageToken.
    let stage_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "nonce-stage-1",
        now - 10,
        now + 600,
    );
    let stage_body = format!(
        r#"{{"artifact_id":"tvq-red-v1","plan_id":"{plan_id}","active_bytes":536870912,"staged_bytes":536870912,"shared_bytes":134217728,"scratch_bytes":67108864,"reserve_bytes":67108864,"ceiling_bytes":2147483648,"warmup_probe_ok":true,"ticket":{}}}"#,
        stage_ticket.to_json_string().unwrap()
    );
    let (st, stage_resp) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[
            ("X-Tensvode-Isolation-Domain", "tenant-red"),
            ("X-Tensvode-Role", "ops"),
        ],
        &stage_body,
    );
    assert_eq!(st, 200, "stage failed: {stage_resp}");
    let stage_json = parse_json(&stage_resp).unwrap();
    let stage_token = stage_json
        .get("stage_token")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        stage_json.get("candidate_binding_id").unwrap().as_str(),
        Some(bind_v1.to_hex().as_str())
    );

    // 4. POST /v1/quant/activate with activate-domain Ed25519 ticket + expected_generation=0 + idempotency_key.
    let act_ticket = sign_quant_control_ticket(
        &sk_activate,
        QuantTicketDomain::Activate,
        "ops-activate-k1",
        "ops",
        "tenant-red",
        &stage_token,
        "nonce-act-1",
        now - 10,
        now + 600,
    );
    let act_body = format!(
        r#"{{"expected_generation":0,"stage_token":"{stage_token}","idempotency_key":"idem-act-1","ticket":{}}}"#,
        act_ticket.to_json_string().unwrap()
    );
    let (st1, act_resp1) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[
            ("X-Tensvode-Isolation-Domain", "tenant-red"),
            ("X-Tensvode-Role", "ops"),
        ],
        &act_body,
    );
    assert_eq!(st1, 200, "activate failed: {act_resp1}");
    let act_json = parse_json(&act_resp1).unwrap();
    assert_eq!(act_json.get("generation").unwrap().as_usize(), Some(1));
    assert_eq!(
        act_json.get("active_binding_id").unwrap().as_str(),
        Some(bind_v1.to_hex().as_str())
    );

    // Same tenant-scoped idempotency_key + same payload returns exact idempotent cached response!
    let (st2, act_resp2) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[
            ("X-Tensvode-Isolation-Domain", "tenant-red"),
            ("X-Tensvode-Role", "ops"),
        ],
        &act_body,
    );
    assert_eq!(st2, 200);
    assert_eq!(act_resp1, act_resp2);

    // 5. POST /v1/quant/rollback with rollback-domain Ed25519 ticket + expected_generation=1.
    let rb_ticket = sign_quant_control_ticket(
        &sk_rollback,
        QuantTicketDomain::Rollback,
        "ops-rollback-k1",
        "ops",
        "tenant-red",
        "gen:1",
        "nonce-rb-1",
        now - 10,
        now + 600,
    );
    let rb_body = format!(
        r#"{{"expected_generation":1,"idempotency_key":"idem-rb-1","reason":"operator_verified_rollback","ticket":{}}}"#,
        rb_ticket.to_json_string().unwrap()
    );
    let (st, rb_resp) = http_call(
        &state,
        "POST",
        "/v1/quant/rollback",
        &[
            ("X-Tensvode-Isolation-Domain", "tenant-red"),
            ("X-Tensvode-Role", "ops"),
        ],
        &rb_body,
    );
    assert_eq!(st, 200, "rollback failed: {rb_resp}");
    let rb_json = parse_json(&rb_resp).unwrap();
    assert_eq!(rb_json.get("generation").unwrap().as_usize(), Some(2));
    assert_eq!(
        rb_json.get("active_binding_id").unwrap().as_str(),
        Some(bind_v0.to_hex().as_str())
    );
    assert_ne!(
        state.active_receipt_and_schema().0,
        bind_v1.to_hex(),
        "A5-C4: /v1/quant/rollback must atomically restore previous live serving snapshot"
    );

    // 6. GET /v1/quant/jobs/{id} returns 200 to owner tenant and strict 404 to cross-tenant!
    let (st_own, own_job) = http_call(
        &state,
        "GET",
        &format!("/v1/quant/jobs/{plan_job_id}"),
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        "",
    );
    assert_eq!(st_own, 200, "owner job failed: {own_job}");
    assert!(own_job.contains(&plan_job_id));
    assert!(own_job.contains("\"isolation_domain\":\"tenant-red\""));

    let (st_cross, cross_job) = http_call(
        &state,
        "GET",
        &format!("/v1/quant/jobs/{plan_job_id}"),
        &[("X-Tensvode-Isolation-Domain", "tenant-blue")],
        "",
    );
    assert_eq!(st_cross, 404, "cross-tenant job MUST be 404: {cross_job}");
}

#[test]
fn t_q43_neg() {
    let state = make_tier0_test_state();
    let (sk_stage, sk_activate, _sk_rollback, _, _) = setup_two_tenants_and_keys(&state);
    let now = 1_800_000_000_u64;

    // 1. Verifier rejects HMAC algorithm & TV_RELEASE_APPROVAL_SECRET key masquerading as Ed25519!
    let hmac_reg_err = state
        .quant_control
        .verifier
        .register_trusted_pubkey(
            QuantTicketDomain::Stage,
            "hmac-key",
            "hmac-sha256",
            sk_stage.verifying_key().to_bytes(),
        )
        .unwrap_err();
    assert!(matches!(
        hmac_reg_err,
        CoreError::Quant(ref d) if d.code == QuantErrorCode::MerkleVerifyFailed
    ));
    let secret_name_err = state
        .quant_control
        .verifier
        .register_trusted_pubkey(
            QuantTicketDomain::Stage,
            "TV_RELEASE_APPROVAL_SECRET",
            "ed25519",
            sk_stage.verifying_key().to_bytes(),
        )
        .unwrap_err();
    assert!(matches!(
        secret_name_err,
        CoreError::Quant(ref d) if d.code == QuantErrorCode::MerkleVerifyFailed
    ));

    // 2. Host-path rejection on POST /v1/quant/plans -> HTTP 422 (ClosureIncomplete, exit 58)!
    for bad_payload in [
        r#"{"artifact_id":"tvq-red-v1","path":"/etc/passwd"}"#,
        r#"{"artifact_id":"../secret"}"#,
        r#"{"artifact_id":"C:\\models\\ds41.gguf"}"#,
        r#"{"artifact_id":"file:///Users/alice/ds41"}"#,
        r#"{"artifact_id":"models/ds41/weights"}"#,
    ] {
        let (st, resp) = http_call(
            &state,
            "POST",
            "/v1/quant/plans",
            &[("X-Tensvode-Isolation-Domain", "tenant-red")],
            bad_payload,
        );
        assert_eq!(
            st, 422,
            "host path payload `{bad_payload}` must be 422: {resp}"
        );
        assert!(resp.contains("E_QUANT_CLOSURE_INCOMPLETE"));
        assert!(resp.contains("\"exit_code\":58"));
    }

    // 3. HMAC ticket presented to POST /v1/quant/stages -> HTTP 403 (MerkleVerifyFailed, exit 62)!
    let mut hmac_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "nonce-hmac-1",
        now - 10,
        now + 600,
    );
    hmac_ticket.algorithm = "hmac-sha256".to_string();
    let (st, resp) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","ticket":{}}}"#,
            hmac_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 403, "HMAC ticket must be 403: {resp}");
    assert!(resp.contains("E_QUANT_MERKLE_VERIFY"));
    assert!(resp.contains("\"exit_code\":62"));

    // 4. Non-ops role rejected (HTTP 403)!
    let viewer_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "viewer",
        "tenant-red",
        "tvq-red-v1",
        "nonce-viewer-1",
        now - 10,
        now + 600,
    );
    let (st, _) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","ticket":{}}}"#,
            viewer_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 403);

    // 5. Expired ticket rejected (HTTP 403)!
    let exp_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "nonce-exp-1",
        now - 500,
        now - 1,
    );
    let (st, _) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","ticket":{}}}"#,
            exp_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 403);

    // 6. Dual-residency watermark breach -> HTTP 507 (BudgetInfeasible, exit 61)!
    let over_budget_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "nonce-budget-1",
        now - 10,
        now + 600,
    );
    let (st, resp) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","active_bytes":1000,"staged_bytes":1000,"shared_bytes":0,"scratch_bytes":500,"reserve_bytes":500,"ceiling_bytes":2000,"warmup_probe_ok":true,"ticket":{}}}"#,
            over_budget_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 507, "budget breach must be 507: {resp}");
    assert!(resp.contains("E_QUANT_BUDGET_INFEASIBLE"));
    assert!(resp.contains("\"exit_code\":61"));

    // 7. Replaying that exact spent nonce is strictly rejected (HTTP 403)!
    let (st_replay, resp_replay) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","active_bytes":100,"staged_bytes":100,"shared_bytes":0,"scratch_bytes":10,"reserve_bytes":10,"ceiling_bytes":4000000000,"warmup_probe_ok":true,"ticket":{}}}"#,
            over_budget_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(
        st_replay, 403,
        "replayed ticket nonce must be 403: {resp_replay}"
    );
    assert!(resp_replay.contains("E_QUANT_MERKLE_VERIFY"));

    // 8. Warmup probe failure -> HTTP 501 (KernelUnsupported, exit 60)!
    let probe_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "nonce-probe-1",
        now - 10,
        now + 600,
    );
    let (st_probe, _) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","active_bytes":100,"staged_bytes":100,"shared_bytes":0,"scratch_bytes":10,"reserve_bytes":10,"ceiling_bytes":4000000000,"warmup_probe_ok":false,"ticket":{}}}"#,
            probe_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st_probe, 501);

    // 9. Stage cleanly, then test cross-domain ticket reuse (stage ticket presented to activate -> 403)
    //    AND wrong expected_generation CAS conflict (HTTP 409)!
    let good_stage_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "nonce-stage-good",
        now - 10,
        now + 600,
    );
    let (st_ok, stage_resp) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","active_bytes":100,"staged_bytes":100,"shared_bytes":0,"scratch_bytes":10,"reserve_bytes":10,"ceiling_bytes":4000000000,"warmup_probe_ok":true,"ticket":{}}}"#,
            good_stage_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st_ok, 200);
    let stage_token = parse_json(&stage_resp)
        .unwrap()
        .get("stage_token")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    // Cross-domain: stage-domain ticket presented to /v1/quant/activate -> HTTP 403!
    let cross_dom_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        &stage_token,
        "nonce-cross-dom",
        now - 10,
        now + 600,
    );
    let (st_xdom, resp_xdom) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":0,"stage_token":"{stage_token}","idempotency_key":"idem-xdom","ticket":{}}}"#,
            cross_dom_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(
        st_xdom, 403,
        "stage ticket on activate must be 403: {resp_xdom}"
    );

    // Cross-domain key reuse: activate-domain ticket signed with stage key -> HTTP 403!
    let wrong_key_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Activate,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        &stage_token,
        "nonce-wrong-dom-key",
        now - 10,
        now + 600,
    );
    let (st_wkey, _) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":0,"stage_token":"{stage_token}","idempotency_key":"idem-wkey","ticket":{}}}"#,
            wrong_key_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st_wkey, 403);

    // Wrong expected_generation CAS -> HTTP 409!
    let bad_cas_ticket = sign_quant_control_ticket(
        &sk_activate,
        QuantTicketDomain::Activate,
        "ops-activate-k1",
        "ops",
        "tenant-red",
        &stage_token,
        "nonce-bad-cas",
        now - 10,
        now + 600,
    );
    let (st_cas, resp_cas) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":99,"stage_token":"{stage_token}","idempotency_key":"idem-bad-cas","ticket":{}}}"#,
            bad_cas_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(
        st_cas, 409,
        "wrong expected_generation must be 409: {resp_cas}"
    );
    assert!(resp_cas.contains("E_QUANT_LEASE_CONFLICT"));
}

#[test]
fn t_q78_serve_pos() {
    // Pause an in-flight OpenAI request on gen=0 using Barriers while staging & activating gen=1
    // over live HTTP, then verify BOTH OpenAI /v1/chat/completions AND Anthropic /v1/messages
    // switch ONLY new arrivals to gen=1 while the in-flight request completes on gen=0, followed
    // by online bad-page emergency circuit-breaker rollback to gen=2 (restoring gen-0 binding)!
    let entered_inflight = Arc::new(Barrier::new(2));
    let release_inflight = Arc::new(Barrier::new(2));
    let pause_once = Arc::new(AtomicBool::new(true));

    let entered_cb = Arc::clone(&entered_inflight);
    let release_cb = Arc::clone(&release_inflight);
    let pause_cb = Arc::clone(&pause_once);

    let backend = ServeBackend::MockWithOpts(Box::new(move |prompt, opts, _dom| {
        if prompt.contains("HOLD_INFLIGHT") && pause_cb.swap(false, Ordering::AcqRel) {
            entered_cb.wait();
            release_cb.wait();
        }
        let ctx_tag = opts.cache_context_digest.as_deref().unwrap_or("none");
        Ok(BackendGenerateOutput {
            text: format!("ok:{ctx_tag}"),
            prompt_tokens: 4,
            completion_tokens: 4,
            restored_prefix: 0,
            finish_reason: "stop",
            ttft_ms: 1.0,
            itl_ms: 1.0,
            decode_tok_s: 100.0,
        })
    }));

    let state = make_test_state_with_backend(backend);
    let (sk_stage, sk_activate, sk_rollback, bind_v0, bind_v1) = setup_two_tenants_and_keys(&state);
    let now = 1_800_000_000_u64;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_state = Arc::clone(&state);
    // 1 in-flight OpenAI + 1 stage + 1 activate + 1 new OpenAI + 1 new Anthropic
    // + 1 emergency bad-page rollback + 1 job inspect + 1 post-rb OpenAI + 1 post-rb Anthropic = 9
    let srv = thread::spawn(move || {
        let _ = serve_on_listener(&listener, srv_state, Some(9));
    });

    // 1. Launch in-flight OpenAI /v1/chat/completions on tenant-red (pins generation 0!).
    let inflight_handle = thread::spawn(move || {
        send_raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            r#"{"model":"ds41-red","messages":[{"role":"user","content":"HOLD_INFLIGHT"}],"max_tokens":8,"temperature":0,"tensvode_isolation_domain":"tenant-red"}"#,
        )
    });
    entered_inflight.wait();

    // Verify gen=0 holds 1 active lease while in-flight!
    let mgr = state
        .quant_control
        .manager_for_domain("tenant-red")
        .unwrap();
    assert_eq!(mgr.status().unwrap().active_leases, 1);

    // 2. While Request 1 is STILL IN-FLIGHT, stage & activate tvq-red-v1 (gen 0 -> 1)!
    let stg_ticket = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "nonce-live-stg-1",
        now - 10,
        now + 600,
    );
    let (st, stg_resp) = send_raw_http(
        addr,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","active_bytes":1000,"staged_bytes":1000,"shared_bytes":200,"scratch_bytes":100,"reserve_bytes":100,"ceiling_bytes":4000000000,"warmup_probe_ok":true,"ticket":{}}}"#,
            stg_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 200, "live stage failed: {stg_resp}");
    let stage_token = parse_json(&stg_resp)
        .unwrap()
        .get("stage_token")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    let act_ticket = sign_quant_control_ticket(
        &sk_activate,
        QuantTicketDomain::Activate,
        "ops-activate-k1",
        "ops",
        "tenant-red",
        &stage_token,
        "nonce-live-act-1",
        now - 10,
        now + 600,
    );
    let (st, act_resp) = send_raw_http(
        addr,
        "POST",
        "/v1/quant/activate",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":0,"stage_token":"{stage_token}","idempotency_key":"idem-live-act-1","ticket":{}}}"#,
            act_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 200, "live activate failed: {act_resp}");
    assert_eq!(
        state.active_receipt_and_schema().0,
        bind_v1.to_hex(),
        "A5-C4: /v1/quant/activate must atomically publish new live serving snapshot"
    );
    assert_eq!(state.active_receipt_and_schema().1, "quant-gen-1");

    // Gen 0 is STILL pinned by Request 1 -> forced reclamation MUST fail!
    assert!(mgr.force_reclaim_generation(0).is_err());

    // 3. New arrivals on BOTH OpenAI /v1/chat/completions AND Anthropic /v1/messages observe gen=1!
    let (st_oai, oai_v1) = send_raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        r#"{"model":"ds41-red","messages":[{"role":"user","content":"new arrival oai"}],"max_tokens":8,"temperature":0,"tensvode_isolation_domain":"tenant-red"}"#,
    );
    assert_eq!(st_oai, 200, "new OAI failed: {oai_v1}");
    assert!(oai_v1.contains("\"tensvode_quant\":{\"generation\":1"));
    assert!(oai_v1.contains(&bind_v1.to_hex()));

    let (st_anth, anth_v1) = send_raw_http(
        addr,
        "POST",
        "/v1/messages",
        &[],
        r#"{"model":"ds41-red","messages":[{"role":"user","content":"new arrival anthropic"}],"max_tokens":8,"temperature":0,"tensvode_isolation_domain":"tenant-red"}"#,
    );
    assert_eq!(st_anth, 200, "new Anthropic failed: {anth_v1}");
    assert!(anth_v1.contains("\"tensvode_quant\":{\"generation\":1"));
    assert!(anth_v1.contains(&bind_v1.to_hex()));

    // 4. Release in-flight Request 1 -> completes cleanly on pinned gen=0, then gen 0 is reclaimable!
    release_inflight.wait();
    let (st_inf, inf_resp) = inflight_handle.join().unwrap();
    assert_eq!(st_inf, 200, "in-flight OAI failed: {inf_resp}");
    assert!(inf_resp.contains("\"tensvode_quant\":{\"generation\":0"));
    assert!(inf_resp.contains(&bind_v0.to_hex()));
    assert_eq!(mgr.reclaim_unreferenced_retired(), vec![0]);

    // 5. Online bad-page emergency circuit-breaker rollback via POST /v1/quant/rollback!
    let rb_ticket = sign_quant_control_ticket(
        &sk_rollback,
        QuantTicketDomain::Rollback,
        "ops-rollback-k1",
        "ops",
        "tenant-red",
        "gen:1",
        "nonce-live-emg-rb",
        now - 10,
        now + 600,
    );
    let (st_rb, rb_resp) = send_raw_http(
        addr,
        "POST",
        "/v1/quant/rollback",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":1,"idempotency_key":"idem-emg-rb","emergency_bad_page":true,"bad_page_id":42,"reason":"bad_page token_ids=[1,2,3] weights=[0.1,0.2]","ticket":{}}}"#,
            rb_ticket.to_json_string().unwrap()
        ),
    );
    assert_eq!(st_rb, 200, "emergency rollback failed: {rb_resp}");
    let rb_json = parse_json(&rb_resp).unwrap();
    assert_eq!(rb_json.get("generation").unwrap().as_usize(), Some(2));
    assert_eq!(
        rb_json.get("circuit_breaker_tripped").unwrap().as_bool(),
        Some(true)
    );
    assert_eq!(
        rb_json.get("quarantined_binding_id").unwrap().as_str(),
        Some(bind_v1.to_hex().as_str())
    );
    assert_eq!(
        rb_json.get("active_binding_id").unwrap().as_str(),
        Some(bind_v0.to_hex().as_str())
    );
    assert_ne!(
        state.active_receipt_and_schema().0,
        bind_v1.to_hex(),
        "A5-C4: /v1/quant/rollback must atomically restore previous live serving snapshot"
    );
    let rb_job_id = rb_json.get("job_id").unwrap().as_str().unwrap().to_string();

    // 6. Verify GET /v1/quant/jobs/{id} scrubs raw tokens & weights!
    let (st_job, job_resp) = send_raw_http(
        addr,
        "GET",
        &format!("/v1/quant/jobs/{rb_job_id}"),
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        "",
    );
    assert_eq!(st_job, 200, "job inspect failed: {job_resp}");
    assert!(!job_resp.contains("token_ids=[1,2,3]"));
    assert!(!job_resp.contains("weights=[0.1,0.2]"));
    assert!(job_resp.contains("[REDACTED_DATA]"));

    // 7. New arrivals on BOTH OpenAI AND Anthropic immediately observe rolled-back gen=2 (bind_v0)!
    let (st_oai2, oai_v2) = send_raw_http(
        addr,
        "POST",
        "/v1/chat/completions",
        &[],
        r#"{"model":"ds41-red","messages":[{"role":"user","content":"post rollback oai"}],"max_tokens":8,"temperature":0,"tensvode_isolation_domain":"tenant-red"}"#,
    );
    assert_eq!(st_oai2, 200);
    assert!(oai_v2.contains("\"tensvode_quant\":{\"generation\":2"));
    assert!(oai_v2.contains(&bind_v0.to_hex()));

    let (st_anth2, anth_v2) = send_raw_http(
        addr,
        "POST",
        "/v1/messages",
        &[],
        r#"{"model":"ds41-red","messages":[{"role":"user","content":"post rollback anth"}],"max_tokens":8,"temperature":0,"tensvode_isolation_domain":"tenant-red"}"#,
    );
    assert_eq!(st_anth2, 200);
    assert!(anth_v2.contains("\"tensvode_quant\":{\"generation\":2"));
    assert!(anth_v2.contains(&bind_v0.to_hex()));

    srv.join().unwrap();
}

#[test]
fn t_q78_serve_neg() {
    let state = make_tier0_test_state();
    let (sk_stage, sk_activate, sk_rollback, _, _) = setup_two_tenants_and_keys(&state);
    let now = 1_800_000_000_u64;

    // 1. Cross-tenant artifact on POST /v1/quant/plans returns strict 404 (anti-enumeration).
    let (st, _) = http_call(
        &state,
        "POST",
        "/v1/quant/plans",
        &[("X-Tensvode-Isolation-Domain", "tenant-blue")],
        r#"{"artifact_id":"tvq-red-v1"}"#,
    );
    assert_eq!(st, 404);

    // 2. Header vs body isolation_domain spoofing mismatch -> HTTP 403.
    let (st, _) = http_call(
        &state,
        "POST",
        "/v1/quant/plans",
        &[("X-Tensvode-Isolation-Domain", "tenant-blue")],
        r#"{"isolation_domain":"tenant-red","artifact_id":"tvq-red-v1"}"#,
    );
    assert_eq!(st, 403);

    // 3. Budget-infeasible POST /v1/quant/plans at 1M context baseline -> HTTP 507 (exit 61)!
    let (st, resp) = http_call(
        &state,
        "POST",
        "/v1/quant/plans",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        r#"{"artifact_id":"tvq-red-v1","ceiling_bytes":1048576}"#,
    );
    assert_eq!(st, 507, "infeasible 1M plan must be 507: {resp}");
    assert!(resp.contains("E_QUANT_BUDGET_INFEASIBLE"));
    assert!(resp.contains("\"exit_code\":61"));

    // 4. Stage, activate, and emergency-quarantine tvq-red-v1; then re-staging quarantined binding fails (409)!
    let t_stg = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "neg-stg-1",
        now - 10,
        now + 600,
    );
    let (st, stg_resp) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","active_bytes":100,"staged_bytes":100,"shared_bytes":0,"scratch_bytes":10,"reserve_bytes":10,"ceiling_bytes":4000000000,"warmup_probe_ok":true,"ticket":{}}}"#,
            t_stg.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 200);
    let tok = parse_json(&stg_resp)
        .unwrap()
        .get("stage_token")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    let t_act = sign_quant_control_ticket(
        &sk_activate,
        QuantTicketDomain::Activate,
        "ops-activate-k1",
        "ops",
        "tenant-red",
        &tok,
        "neg-act-1",
        now - 10,
        now + 600,
    );
    let (st, _) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":0,"stage_token":"{tok}","idempotency_key":"neg-idem-act","ticket":{}}}"#,
            t_act.to_json_string().unwrap()
        ),
    );
    assert_eq!(st, 200);

    // Reusing the same idempotency_key with a DIFFERENT payload -> HTTP 409!
    let t_act_conflict = sign_quant_control_ticket(
        &sk_activate,
        QuantTicketDomain::Activate,
        "ops-activate-k1",
        "ops",
        "tenant-red",
        &tok,
        "neg-act-2",
        now - 10,
        now + 600,
    );
    let (st_idem_conf, _) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":1,"stage_token":"{tok}","idempotency_key":"neg-idem-act","ticket":{}}}"#,
            t_act_conflict.to_json_string().unwrap()
        ),
    );
    assert_eq!(st_idem_conf, 409);

    // Replaying spent activate ticket nonce on a NEW idempotency_key -> HTTP 403!
    let (st_act_replay, _) = http_call(
        &state,
        "POST",
        "/v1/quant/activate",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":0,"stage_token":"{tok}","idempotency_key":"neg-idem-act-new","ticket":{}}}"#,
            t_act.to_json_string().unwrap()
        ),
    );
    assert_eq!(st_act_replay, 403);

    // Trip bad-page circuit breaker on gen=1 (quarantines tvq-red-v1 binding!).
    let t_rb = sign_quant_control_ticket(
        &sk_rollback,
        QuantTicketDomain::Rollback,
        "ops-rollback-k1",
        "ops",
        "tenant-red",
        "gen:1",
        "neg-rb-1",
        now - 10,
        now + 600,
    );
    let (st_rb, _) = http_call(
        &state,
        "POST",
        "/v1/quant/rollback",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"expected_generation":1,"idempotency_key":"neg-idem-rb","emergency_bad_page":true,"bad_page_id":9,"ticket":{}}}"#,
            t_rb.to_json_string().unwrap()
        ),
    );
    assert_eq!(st_rb, 200);

    // Re-staging the quarantined tvq-red-v1 binding MUST fail (HTTP 409, SnapshotLeaseConflict)!
    let t_stg_q = sign_quant_control_ticket(
        &sk_stage,
        QuantTicketDomain::Stage,
        "ops-stage-k1",
        "ops",
        "tenant-red",
        "tvq-red-v1",
        "neg-stg-quarantined",
        now - 10,
        now + 600,
    );
    let (st_q, resp_q) = http_call(
        &state,
        "POST",
        "/v1/quant/stages",
        &[("X-Tensvode-Isolation-Domain", "tenant-red")],
        &format!(
            r#"{{"artifact_id":"tvq-red-v1","active_bytes":100,"staged_bytes":100,"shared_bytes":0,"scratch_bytes":10,"reserve_bytes":10,"ceiling_bytes":4000000000,"warmup_probe_ok":true,"ticket":{}}}"#,
            t_stg_q.to_json_string().unwrap()
        ),
    );
    assert_eq!(
        st_q, 409,
        "quarantined binding re-stage must fail 409: {resp_q}"
    );
    assert!(resp_q.contains("E_QUANT_LEASE_CONFLICT"));

    // Confirm scrub_sensitive_text removes host paths, raw tokens, and weights cleanly.
    let scrubbed = scrub_sensitive_text(
        "failed /Users/alice/model.tvqpack C:\\secret\\file.bin token_ids=[1,2] raw_weights=[9.9]",
    );
    assert!(!scrubbed.contains("/Users/alice"));
    assert!(!scrubbed.contains("C:\\secret"));
    assert!(!scrubbed.contains("token_ids="));
    assert!(!scrubbed.contains("raw_weights="));
}
