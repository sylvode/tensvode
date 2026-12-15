//! Zero-downtime `/v1/tensvode/compose/{status,stage,activate,rollback}` HTTP routes (`C15`, `F32`).
//!
//! Shares the base engine `Arc` across all snapshots and swaps only lightweight
//! [`ComposeOverlayBundle`] instances, guarding staging with optional `tv-compose-approval-v1`
//! (RFC 2104 HMAC-SHA256 / RFC 8032 Ed25519) and NEVER exposing raw arbitrary-layer activations.

use std::collections::BTreeMap;
use std::fs;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tensvode_core_config::DocValue;
use tensvode_engine_plan::verify_runtime_bundle;
use tensvode_model_head::load_head_bundle_dir;
use tensvode_model_ir::{ComposeApprovalManifest, ComposeOverlayBundle};
use tensvode_runtime_lifecycle::HotSwapOverlayManager;

use super::{ServerState, parse_json, write_http_response, write_json_error};

/// Live composition overlay hot-swap runtime owned by `ServerState`.
pub(super) struct LiveComposeHotSwap {
    manager: HotSwapOverlayManager<ComposeOverlayBundle>,
    base_content_sha256: String,
    graph_semantic_digest: String,
}

impl LiveComposeHotSwap {
    pub(super) fn new(base_content_sha256: String, graph_semantic_digest: String) -> Self {
        let base_overlay = ComposeOverlayBundle::base_g0(
            base_content_sha256.clone(),
            graph_semantic_digest.clone(),
        );
        let sha = base_overlay.overlay_sha256.clone();
        Self {
            manager: HotSwapOverlayManager::new("base-g0", sha, Arc::new(base_overlay)),
            base_content_sha256,
            graph_semantic_digest,
        }
    }
}

/// Handles `/v1/tensvode/compose/{status,stage,activate,rollback}` routes; returns `true` if handled.
pub(super) fn try_handle_compose_route(
    method: &str,
    path: &str,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) -> bool {
    let clean_path = path.split('?').next().unwrap_or(path);
    match (method, clean_path) {
        ("GET", "/v1/tensvode/compose/status") => {
            handle_status(stream, state);
            true
        }
        ("POST", "/v1/tensvode/compose/stage") => {
            handle_stage(body, stream, state);
            true
        }
        ("POST", "/v1/tensvode/compose/activate") => {
            handle_activate(body, stream, state);
            true
        }
        ("POST", "/v1/tensvode/compose/rollback") => {
            handle_rollback(body, stream, state);
            true
        }
        _ => false,
    }
}

fn handle_status(stream: &mut TcpStream, state: &ServerState) {
    let status = match state.compose_hotswap.manager.status() {
        Ok(s) => s,
        Err(e) => {
            write_json_error(stream, 500, "Internal Server Error", &e.to_string(), "server_error");
            return;
        }
    };
    let active = state.compose_hotswap.manager.active_payload().ok();
    let whitelisted: Vec<DocValue> = active
        .as_ref()
        .map(|a| {
            a.whitelisted_outputs
                .iter()
                .cloned()
                .map(DocValue::Str)
                .collect()
        })
        .unwrap_or_default();
    let plan_digest = active
        .as_ref()
        .map(|a| a.plan_digest.clone())
        .unwrap_or_else(|| state.compose_hotswap.graph_semantic_digest.clone());

    let mut m = BTreeMap::new();
    m.insert(
        "active_overlay_sha256".to_string(),
        DocValue::Str(status.active_overlay_sha256),
    );
    m.insert(
        "active_snapshot_id".to_string(),
        DocValue::Str(status.active_snapshot_id),
    );
    m.insert(
        "effective_backend".to_string(),
        DocValue::Str(state.active_payload().backend.backend_label().to_string()),
    );
    m.insert("generation".to_string(), DocValue::Int(status.generation as i64));
    m.insert(
        "history_ids".to_string(),
        DocValue::Array(status.history_ids.into_iter().map(DocValue::Str).collect()),
    );
    m.insert("plan_digest".to_string(), DocValue::Str(plan_digest));
    m.insert(
        "semantic_digest".to_string(),
        DocValue::Str(state.compose_hotswap.graph_semantic_digest.clone()),
    );
    m.insert(
        "staged_snapshot_id".to_string(),
        match status.staged_snapshot_id {
            Some(s) => DocValue::Str(s),
            None => DocValue::Null,
        },
    );
    m.insert(
        "total_history_memory_bytes".to_string(),
        DocValue::Int(status.total_history_memory_bytes as i64),
    );
    m.insert(
        "whitelisted_outputs".to_string(),
        DocValue::Array(whitelisted),
    );
    let json = DocValue::Table(m).to_canonical_json();
    write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
}

fn handle_stage(body: &[u8], stream: &mut TcpStream, state: &ServerState) {
    let text = match std::str::from_utf8(body) {
        Ok(t) => t,
        Err(_) => {
            write_json_error(stream, 400, "Bad Request", "UTF-8 body required", "invalid_request_error");
            return;
        }
    };
    let parsed = match parse_json(text) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let Some(bundle_dir) = parsed.get("bundle_dir").and_then(|v| v.as_str()) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required `bundle_dir` field",
            "invalid_request_error",
        );
        return;
    };
    let snapshot_id = parsed
        .get("snapshot_id")
        .and_then(|v| v.as_str())
        .unwrap_or("compose-overlay")
        .to_string();
    let dir = Path::new(bundle_dir);
    let head = match load_head_bundle_dir(dir) {
        Ok(h) => h,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e.to_string(), "compose_verify_error");
            return;
        }
    };
    let overlay_sha = head.content_sha256();
    let est_bytes: usize = head
        .tensors
        .iter()
        .map(|t| t.values.len().saturating_mul(4))
        .sum();
    let overlay = ComposeOverlayBundle {
        overlay_id: snapshot_id.clone(),
        overlay_sha256: overlay_sha.clone(),
        base_content_sha256: head.base_content_sha256.clone(),
        graph_semantic_digest: head.graph_semantic_digest.clone(),
        plan_digest: head.graph_semantic_digest.clone(),
        whitelisted_outputs: vec![head.bundle_id.clone()],
        heads: vec![head],
        estimated_memory_bytes: est_bytes,
    };

    let require_approval = std::env::var("TV_REQUIRE_RELEASE_APPROVAL").as_deref() == Ok("1");
    let approval_path = dir.join("approval.json");
    let approval = if approval_path.is_file() {
        match fs::read_to_string(&approval_path)
            .ok()
            .and_then(|s| ComposeApprovalManifest::from_json_str(&s).ok())
        {
            Some(a) => Some(a),
            None => {
                write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    "corrupted tv-compose-approval-v1 approval.json",
                    "approval_error",
                );
                return;
            }
        }
    } else if require_approval {
        write_json_error(
            stream,
            403,
            "Forbidden",
            "TV_REQUIRE_RELEASE_APPROVAL=1 requires signed approval.json",
            "approval_required",
        );
        return;
    } else {
        None
    };

    let hmac_secret = std::env::var("TV_RELEASE_APPROVAL_SECRET").ok();
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let verify_res = verify_runtime_bundle(
        &overlay,
        &state.compose_hotswap.base_content_sha256,
        &state.compose_hotswap.graph_semantic_digest,
        if require_approval {
            approval.as_ref()
        } else {
            None
        },
        now_unix,
        hmac_secret.as_deref().map(str::as_bytes),
        None,
    );
    if let Err(e) = verify_res {
        write_json_error(stream, 409, "Conflict", &e.to_string(), "compose_verify_error");
        return;
    }

    match state
        .compose_hotswap
        .manager
        .stage(snapshot_id, overlay_sha, est_bytes, Arc::new(overlay))
    {
        Ok(_) => handle_status(stream, state),
        Err(e) => write_json_error(stream, 500, "Internal Server Error", &e.to_string(), "server_error"),
    }
}

fn handle_activate(body: &[u8], stream: &mut TcpStream, state: &ServerState) {
    let text = match std::str::from_utf8(body) {
        Ok(t) => t,
        Err(_) => {
            write_json_error(stream, 400, "Bad Request", "UTF-8 body required", "invalid_request_error");
            return;
        }
    };
    let parsed = match parse_json(text) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let Some(expected_gen) = parsed.get("expected_generation").and_then(|v| v.as_usize()) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required integer `expected_generation`",
            "invalid_request_error",
        );
        return;
    };
    let idem = parsed.get("idempotency_key").and_then(|v| v.as_str());
    match state
        .compose_hotswap
        .manager
        .activate(expected_gen as u64, idem)
    {
        Ok(_) => handle_status(stream, state),
        Err(e) => write_json_error(stream, 409, "Conflict", &e.to_string(), "stale_snapshot"),
    }
}

fn handle_rollback(body: &[u8], stream: &mut TcpStream, state: &ServerState) {
    let target = std::str::from_utf8(body)
        .ok()
        .and_then(|t| parse_json(t).ok())
        .and_then(|v| {
            v.get("target_snapshot_id")
                .and_then(|s| s.as_str())
                .map(ToOwned::to_owned)
        });
    match state.compose_hotswap.manager.rollback(target.as_deref()) {
        Ok(_) => handle_status(stream, state),
        Err(e) => write_json_error(stream, 409, "Conflict", &e.to_string(), "rollback_error"),
    }
}
