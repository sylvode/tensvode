//! Zero-downtime `/v1/tensvode/compose/{status,stage,activate,rollback,revoke}` HTTP routes (`C15`, `F32`, `B2.09`).
//!
//! Uses `HotSwapOverlayManager::{stage_authorized, activate_with_token, pin_active_snapshot,
//! rollback_cas, revoke_artifact}` with per-request snapshot pinning and 6-tuple
//! `tv-kv-isolation/v1` KV isolation domain binding so:
//! - In-flight requests pin snapshot A ONCE at request start and complete on A while new requests read B.
//! - Staging A then staging B and activating with A's token is strictly rejected (`409 Conflict`).
//! - Cross-domain / wrong-tenant / expired / revoked activations or rollbacks are rejected.
//! - Cross-domain KV prefix sharing is strictly prevented.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::net::TcpStream;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use tensvode_core_config::DocValue;
use tensvode_core_error::CoreResult;
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_plan::verify_runtime_bundle;
use tensvode_model_head::load_head_bundle_dir;
use tensvode_model_ir::{
    ComposeApprovalManifest, ComposeCacheNamespace, ComposeOverlayBundle, digest_hex_to_128,
    digest_hex_to_u64, sha256_hex,
};
use tensvode_runtime_lifecycle::{
    AuthorizedStageRequest, HotSwapOverlayManager, PinnedComposeSnapshot, StageToken,
};

use super::{
    ServerState, continuous_batch::ContinuousBatchScheduler, parse_json, write_http_response,
    write_json_error, write_json_string,
};

/// Active compose provenance pinned once per inference request (`B2.09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RequestComposeProvenance {
    pub(super) snapshot_id: String,
    pub(super) generation: u64,
    pub(super) overlay_sha256: String,
    pub(super) plan_digest: String,
    pub(super) tenant: String,
    pub(super) isolation_domain_label: String,
    pub(super) isolation_domain_id: IsolationDomainId,
    pub(super) kv_namespace: ComposeCacheNamespace,
    pub(super) kv_isolation_fingerprint: String,
    pub(super) whitelisted_outputs: Vec<String>,
}

impl RequestComposeProvenance {
    /// Deterministic immutable cache context digest binding model identity, active compose
    /// snapshot digest, active plan digest, tenant, and active adapter digest (`TV-26`).
    pub(super) fn qwen4_cache_context_digest(
        &self,
        model_id: &str,
        base_sha256: &str,
        active_adapter_digest: &str,
    ) -> String {
        compute_qwen4_cache_context_digest(
            model_id,
            base_sha256,
            &self.tenant,
            &self.overlay_sha256,
            &self.plan_digest,
            active_adapter_digest,
        )
    }

    pub(super) fn append_json_field(&self, out: &mut String) {
        out.push_str(",\"tensvode_compose\":{\"compose_snapshot_id\":");
        write_json_string(out, &self.snapshot_id);
        let _ = write!(out, ",\"compose_generation\":{}", self.generation);
        out.push_str(",\"compose_overlay_sha256\":");
        write_json_string(out, &self.overlay_sha256);
        out.push_str(",\"compose_plan_digest\":");
        write_json_string(out, &self.plan_digest);
        out.push_str(",\"isolation_domain\":");
        write_json_string(out, &self.isolation_domain_label);
        out.push_str(",\"kv_isolation_fingerprint\":");
        write_json_string(out, &self.kv_isolation_fingerprint);
        out.push_str(",\"whitelisted_outputs\":[");
        for (i, w) in self.whitelisted_outputs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_json_string(out, w);
        }
        out.push_str("]}");
    }
}

/// Live composition overlay hot-swap runtime owned by `ServerState` (`B2.09`).
pub(super) struct LiveComposeHotSwap {
    pub(super) manager: HotSwapOverlayManager<ComposeOverlayBundle>,
    pub(super) base_content_sha256: String,
    pub(super) graph_semantic_digest: String,
    pub(super) base_overlay_sha256: String,
    pub(super) tenant: String,
    pub(super) isolation_domain: String,
    stage_tokens: RwLock<BTreeMap<String, StageToken>>,
    last_staged_token_id: RwLock<Option<String>>,
    snapshot_digests: RwLock<BTreeMap<String, String>>,
    isolated_prefix_hits: RwLock<BTreeMap<(String, String), usize>>,
    pub(super) batch_scheduler: Arc<ContinuousBatchScheduler>,
}

impl LiveComposeHotSwap {
    pub(super) fn new(base_content_sha256: String, graph_semantic_digest: String) -> Self {
        let tenant = std::env::var("TV_TENANT_ID").unwrap_or_else(|_| "default".to_string());
        let isolation_domain =
            std::env::var("TV_ISOLATION_DOMAIN").unwrap_or_else(|_| "default".to_string());
        Self::new_scoped(
            base_content_sha256,
            graph_semantic_digest,
            tenant,
            isolation_domain,
        )
    }

    pub(super) fn new_scoped(
        base_content_sha256: String,
        graph_semantic_digest: String,
        tenant: String,
        isolation_domain: String,
    ) -> Self {
        let base_overlay = ComposeOverlayBundle::base_g0(
            base_content_sha256.clone(),
            graph_semantic_digest.clone(),
        );
        let sha = base_overlay.overlay_sha256.clone();
        let mut snap_map = BTreeMap::new();
        snap_map.insert("base-g0".to_string(), sha.clone());
        Self {
            manager: HotSwapOverlayManager::new_scoped(
                "base-g0",
                sha.clone(),
                graph_semantic_digest.clone(),
                tenant.clone(),
                isolation_domain.clone(),
                Arc::new(base_overlay),
            ),
            base_content_sha256,
            graph_semantic_digest,
            base_overlay_sha256: sha,
            tenant,
            isolation_domain,
            stage_tokens: RwLock::new(BTreeMap::new()),
            last_staged_token_id: RwLock::new(None),
            snapshot_digests: RwLock::new(snap_map),
            isolated_prefix_hits: RwLock::new(BTreeMap::new()),
            batch_scheduler: Arc::new(ContinuousBatchScheduler::from_env()),
        }
    }

    /// Pins the active compose snapshot ONCE at request start and derives the exact 6-tuple
    /// `tv-kv-isolation/v1` KV cache isolation fingerprint & `IsolationDomainId` (`B2.09`).
    pub(super) fn pin_for_request(
        &self,
        requested_domain: Option<&str>,
    ) -> CoreResult<(
        PinnedComposeSnapshot<ComposeOverlayBundle>,
        RequestComposeProvenance,
    )> {
        let pinned = self
            .manager
            .pin_active_snapshot(&self.tenant, &self.isolation_domain)?;
        let dom_label = requested_domain
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.isolation_domain)
            .to_string();
        let domain_id = derive_isolation_domain_id(&self.tenant, &dom_label);
        let depth_cfg = 1_u16;
        let state_protocol = "kv-prefix/v1";
        let fp = compute_compose_kv_isolation_fingerprint(
            &self.tenant,
            domain_id,
            &pinned.payload_digest,
            &pinned.plan_digest,
            depth_cfg,
            state_protocol,
        );
        let tenant_dom = format!("{}|{}|{state_protocol}", self.tenant, domain_id.raw());
        let kv_namespace = ComposeCacheNamespace {
            semantic_digest_128: hash_str_to_128(&pinned.payload_digest),
            plan_digest_128: hash_str_to_128(&pinned.plan_digest),
            overlay_digest_128: hash_str_to_128(&fp),
            loop_passes: depth_cfg,
            tenant_domain_hash: hash_str_to_u64(&tenant_dom),
        };
        let prov = RequestComposeProvenance {
            snapshot_id: pinned.snapshot_id.clone(),
            generation: pinned.generation,
            overlay_sha256: pinned.payload_digest.clone(),
            plan_digest: pinned.plan_digest.clone(),
            tenant: pinned.tenant.clone(),
            isolation_domain_label: dom_label,
            isolation_domain_id: domain_id,
            kv_namespace,
            kv_isolation_fingerprint: fp,
            whitelisted_outputs: pinned.payload().whitelisted_outputs.clone(),
        };
        Ok((pinned, prov))
    }

    /// Records and checks isolated KV prefix cache reuse strictly within `prov.kv_isolation_fingerprint`.
    /// Returns prior hit count for this exact `(kv_isolation_fingerprint, prompt_digest)` pair (`0`
    /// across distinct isolation domains, snapshots, or plans).
    pub(super) fn observe_isolated_prefix(
        &self,
        prov: &RequestComposeProvenance,
        prompt: &str,
    ) -> usize {
        let key = (
            prov.kv_isolation_fingerprint.clone(),
            sha256_hex(prompt.as_bytes()),
        );
        if let Ok(mut guard) = self.isolated_prefix_hits.write() {
            let entry = guard.entry(key).or_insert(0);
            let prior = *entry;
            *entry = entry.saturating_add(1);
            prior
        } else {
            0
        }
    }
}

pub(super) fn derive_isolation_domain_id(tenant: &str, domain_label: &str) -> IsolationDomainId {
    if domain_label.eq_ignore_ascii_case("default") || domain_label.eq_ignore_ascii_case("public") {
        return IsolationDomainId::authorized_public();
    }
    let h = hash_str_to_u64(&format!("tv-dom/v1|{tenant}|{domain_label}"));
    IsolationDomainId::try_private(h).unwrap_or_else(|| {
        // Fallback guaranteed non-zero if hash happened to be 0.
        IsolationDomainId::try_private(1).unwrap_or_else(IsolationDomainId::authorized_public)
    })
}

/// Computes the deterministic immutable Qwen4 prefix-cache context digest binding
/// `(model_id, base_sha256, tenant, active_compose_snapshot_digest, active_plan_digest, active_adapter_digest)`.
pub(super) fn compute_qwen4_cache_context_digest(
    model_id: &str,
    base_sha256: &str,
    tenant: &str,
    active_compose_snapshot_digest: &str,
    active_plan_digest: &str,
    active_adapter_digest: &str,
) -> String {
    let mut buf = Vec::with_capacity(256);
    let push_str = |dst: &mut Vec<u8>, s: &str| {
        dst.extend_from_slice(&(s.len() as u64).to_le_bytes());
        dst.extend_from_slice(s.as_bytes());
    };
    push_str(&mut buf, "tv-qwen4-cache-ctx/v1");
    push_str(&mut buf, model_id);
    push_str(&mut buf, base_sha256);
    push_str(&mut buf, tenant);
    push_str(&mut buf, active_compose_snapshot_digest);
    push_str(&mut buf, active_plan_digest);
    push_str(&mut buf, active_adapter_digest);
    sha256_hex(&buf)
}

fn compute_compose_kv_isolation_fingerprint(
    tenant: &str,
    isolation_domain: IsolationDomainId,
    snapshot_digest: &str,
    plan_digest: &str,
    depth_cfg: u16,
    state_protocol: &str,
) -> String {
    let mut buf = Vec::with_capacity(192);
    let push_str = |dst: &mut Vec<u8>, s: &str| {
        dst.extend_from_slice(&(s.len() as u64).to_le_bytes());
        dst.extend_from_slice(s.as_bytes());
    };
    push_str(&mut buf, "tv-kv-isolation/v1");
    push_str(&mut buf, tenant);
    buf.extend_from_slice(&isolation_domain.raw().to_le_bytes());
    push_str(&mut buf, snapshot_digest);
    push_str(&mut buf, plan_digest);
    buf.extend_from_slice(&depth_cfg.to_le_bytes());
    push_str(&mut buf, state_protocol);
    sha256_hex(&buf)
}

fn hash_str_to_128(s: &str) -> [u8; 16] {
    let hex = sha256_hex(s.as_bytes());
    digest_hex_to_128(&hex).unwrap_or([0_u8; 16])
}

fn hash_str_to_u64(s: &str) -> u64 {
    let hex = sha256_hex(s.as_bytes());
    digest_hex_to_u64(&hex).unwrap_or(0)
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Handles `/v1/tensvode/compose/{status,stage,activate,rollback,revoke}` routes; returns `true` if handled.
pub(super) fn try_handle_compose_route(
    method: &str,
    path: &str,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) -> bool {
    let clean_path = path.split('?').next().unwrap_or(path);
    match (method, clean_path) {
        ("GET", "/v1/tensvode/batch/status") => {
            let json = state.batch_scheduler().snapshot().to_json();
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
            true
        }
        ("GET", "/metrics") => {
            let prom = state.batch_scheduler().snapshot().to_prometheus_text();
            write_http_response(
                stream,
                200,
                "OK",
                "text/plain; version=0.0.4",
                prom.as_bytes(),
            );
            true
        }
        ("GET", "/v1/tensvode/compose/status") => {
            handle_status(stream, state, None);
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
        ("POST", "/v1/tensvode/compose/revoke") => {
            handle_revoke(body, stream, state);
            true
        }
        _ => false,
    }
}

fn handle_status(stream: &mut TcpStream, state: &ServerState, staged_token: Option<&StageToken>) {
    let status = match state.compose_hotswap.manager.status() {
        Ok(s) => s,
        Err(e) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                &e.to_string(),
                "server_error",
            );
            return;
        }
    };
    let active = state.compose_hotswap.manager.active_payload().ok();
    let active_readers = state
        .compose_hotswap
        .manager
        .active_reader_count_for_digest(&status.active_overlay_sha256)
        .unwrap_or(0);
    let audit_len = state
        .compose_hotswap
        .manager
        .rollback_audit_log()
        .map(|l| l.len())
        .unwrap_or(0);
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
    let last_token_id = state
        .compose_hotswap
        .last_staged_token_id
        .read()
        .ok()
        .and_then(|g| g.clone());

    let mut m = BTreeMap::new();
    m.insert(
        "active_overlay_sha256".to_string(),
        DocValue::Str(status.active_overlay_sha256),
    );
    m.insert(
        "active_readers".to_string(),
        DocValue::Int(active_readers as i64),
    );
    m.insert(
        "active_snapshot_id".to_string(),
        DocValue::Str(status.active_snapshot_id),
    );
    m.insert(
        "base_content_sha256".to_string(),
        DocValue::Str(state.compose_hotswap.base_content_sha256.clone()),
    );
    m.insert(
        "base_overlay_sha256".to_string(),
        DocValue::Str(state.compose_hotswap.base_overlay_sha256.clone()),
    );
    m.insert(
        "effective_backend".to_string(),
        DocValue::Str(state.active_payload().backend.backend_label().to_string()),
    );
    m.insert(
        "generation".to_string(),
        DocValue::Int(status.generation as i64),
    );
    m.insert(
        "history_ids".to_string(),
        DocValue::Array(status.history_ids.into_iter().map(DocValue::Str).collect()),
    );
    m.insert(
        "isolation_domain".to_string(),
        DocValue::Str(state.compose_hotswap.isolation_domain.clone()),
    );
    m.insert("plan_digest".to_string(), DocValue::Str(plan_digest));
    m.insert(
        "rollback_audit_count".to_string(),
        DocValue::Int(audit_len as i64),
    );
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
        "staged_token_id".to_string(),
        match last_token_id {
            Some(s) => DocValue::Str(s),
            None => DocValue::Null,
        },
    );
    if let Some(tok) = staged_token {
        m.insert(
            "expires_at_unix".to_string(),
            DocValue::Int(tok.expires_at_unix as i64),
        );
        m.insert(
            "generation_base".to_string(),
            DocValue::Int(tok.generation_base as i64),
        );
        m.insert(
            "payload_digest".to_string(),
            DocValue::Str(tok.payload_digest.clone()),
        );
        m.insert(
            "stage_token".to_string(),
            DocValue::Str(tok.token_id.clone()),
        );
    }
    m.insert(
        "tenant".to_string(),
        DocValue::Str(state.compose_hotswap.tenant.clone()),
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
            write_json_error(
                stream,
                400,
                "Bad Request",
                "UTF-8 body required",
                "invalid_request_error",
            );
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
    let tenant = parsed
        .get("tenant")
        .and_then(|v| v.as_str())
        .unwrap_or(&state.compose_hotswap.tenant)
        .to_string();
    let isolation_domain = parsed
        .get("isolation_domain")
        .and_then(|v| v.as_str())
        .unwrap_or(&state.compose_hotswap.isolation_domain)
        .to_string();
    let idempotency_key = parsed
        .get("idempotency_key")
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);

    let dir = Path::new(bundle_dir);
    let head = match load_head_bundle_dir(dir) {
        Ok(h) => h,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &e.to_string(),
                "compose_verify_error",
            );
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
    let now_unix = now_unix_secs();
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
        write_json_error(
            stream,
            409,
            "Conflict",
            &e.to_string(),
            "compose_verify_error",
        );
        return;
    }

    let expires_at_unix = parsed
        .get("expires_at_unix")
        .and_then(|v| v.as_usize())
        .map(|v| v as u64)
        .or_else(|| approval.as_ref().map(|a| a.expires_at_unix))
        .unwrap_or_else(|| now_unix.saturating_add(3600));
    let approval_key_id = approval
        .as_ref()
        .map(|a| a.key_id.clone())
        .unwrap_or_else(|| "local-stage-key".to_string());
    let signature_verified = parsed
        .get("signature_verified")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let req = AuthorizedStageRequest {
        snapshot_id: snapshot_id.clone(),
        tenant,
        isolation_domain,
        payload_digest: overlay_sha.clone(),
        plan_digest: overlay.plan_digest.clone(),
        estimated_memory_bytes: est_bytes,
        expires_at_unix,
        now_unix,
        signature_verified,
        approval_key_id,
        idempotency_key,
        payload: Arc::new(overlay),
    };

    match state.compose_hotswap.manager.stage_authorized(req) {
        Ok(token) => {
            if let Ok(mut map) = state.compose_hotswap.stage_tokens.write() {
                map.insert(token.token_id.clone(), token.clone());
            }
            if let Ok(mut last) = state.compose_hotswap.last_staged_token_id.write() {
                *last = Some(token.token_id.clone());
            }
            if let Ok(mut snaps) = state.compose_hotswap.snapshot_digests.write() {
                snaps.insert(snapshot_id, overlay_sha);
            }
            handle_status(stream, state, Some(&token));
        }
        Err(e) => write_json_error(stream, 409, "Conflict", &e.to_string(), "stage_rejected"),
    }
}

fn handle_activate(body: &[u8], stream: &mut TcpStream, state: &ServerState) {
    let text = match std::str::from_utf8(body) {
        Ok(t) => t,
        Err(_) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "UTF-8 body required",
                "invalid_request_error",
            );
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
    let Some(stage_token_id) = parsed
        .get("stage_token")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required `stage_token` (B2.09 authorized activation required)",
            "invalid_request_error",
        );
        return;
    };
    let Some(payload_digest) = parsed
        .get("payload_digest")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required `payload_digest`",
            "invalid_request_error",
        );
        return;
    };
    let tenant = parsed
        .get("tenant")
        .and_then(|v| v.as_str())
        .unwrap_or(&state.compose_hotswap.tenant);
    let isolation_domain = parsed
        .get("isolation_domain")
        .and_then(|v| v.as_str())
        .unwrap_or(&state.compose_hotswap.isolation_domain);

    let token_opt = state
        .compose_hotswap
        .stage_tokens
        .read()
        .ok()
        .and_then(|m| m.get(stage_token_id).cloned());
    let Some(stage_token) = token_opt else {
        write_json_error(
            stream,
            409,
            "Conflict",
            "unknown or superseded `stage_token`",
            "stale_snapshot",
        );
        return;
    };

    let now_unix = parsed
        .get("now_unix")
        .and_then(|v| v.as_usize())
        .map(|v| v as u64)
        .unwrap_or_else(now_unix_secs);

    match state.compose_hotswap.manager.activate_with_token(
        expected_gen as u64,
        &stage_token,
        payload_digest,
        tenant,
        isolation_domain,
        now_unix,
    ) {
        Ok(_) => {
            if let Ok(mut last) = state.compose_hotswap.last_staged_token_id.write() {
                *last = None;
            }
            handle_status(stream, state, None);
        }
        Err(e) => write_json_error(stream, 409, "Conflict", &e.to_string(), "stale_snapshot"),
    }
}

fn handle_rollback(body: &[u8], stream: &mut TcpStream, state: &ServerState) {
    let parsed = std::str::from_utf8(body)
        .ok()
        .and_then(|t| parse_json(t).ok());
    let cur_gen = state
        .compose_hotswap
        .manager
        .status()
        .map(|s| s.generation)
        .unwrap_or(0);
    let expected_gen = parsed
        .as_ref()
        .and_then(|v| v.get("expected_generation"))
        .and_then(|v| v.as_usize())
        .map_or(cur_gen, |g| g as u64);
    let tenant = parsed
        .as_ref()
        .and_then(|v| v.get("tenant"))
        .and_then(|v| v.as_str())
        .unwrap_or(&state.compose_hotswap.tenant);
    let isolation_domain = parsed
        .as_ref()
        .and_then(|v| v.get("isolation_domain"))
        .and_then(|v| v.as_str())
        .unwrap_or(&state.compose_hotswap.isolation_domain);
    let reason = parsed
        .as_ref()
        .and_then(|v| v.get("reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("operator_controlled_rollback");

    let target_digest = parsed
        .as_ref()
        .and_then(|v| v.get("target_digest"))
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
        .or_else(|| {
            let sid = parsed
                .as_ref()
                .and_then(|v| v.get("target_snapshot_id"))
                .and_then(|v| v.as_str())
                .unwrap_or("base-g0");
            state
                .compose_hotswap
                .snapshot_digests
                .read()
                .ok()
                .and_then(|m| m.get(sid).cloned())
        })
        .unwrap_or_else(|| state.compose_hotswap.base_overlay_sha256.clone());

    match state.compose_hotswap.manager.rollback_cas(
        expected_gen,
        &target_digest,
        tenant,
        isolation_domain,
        reason,
    ) {
        Ok(_) => handle_status(stream, state, None),
        Err(e) => write_json_error(stream, 409, "Conflict", &e.to_string(), "rollback_error"),
    }
}

fn handle_revoke(body: &[u8], stream: &mut TcpStream, state: &ServerState) {
    let Ok(text) = std::str::from_utf8(body) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "UTF-8 body required",
            "invalid_request_error",
        );
        return;
    };
    let parsed = match parse_json(text) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let Some(payload_digest) = parsed.get("payload_digest").and_then(|v| v.as_str()) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required `payload_digest`",
            "invalid_request_error",
        );
        return;
    };
    let reason = parsed
        .get("reason")
        .and_then(|v| v.as_str())
        .unwrap_or("evidence_revoked");
    match state
        .compose_hotswap
        .manager
        .revoke_artifact(payload_digest, reason)
    {
        Ok(()) => {
            let mut m = BTreeMap::new();
            m.insert(
                "revoked_digest".to_string(),
                DocValue::Str(payload_digest.to_string()),
            );
            m.insert("status".to_string(), DocValue::Str("revoked".to_string()));
            let json = DocValue::Table(m).to_canonical_json();
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
        }
        Err(e) => write_json_error(stream, 400, "Bad Request", &e.to_string(), "revoke_error"),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod b2_09_http_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use tensvode_engine_sdk::{compute_model_identity_receipt, create_tier0_engine};
    use tensvode_model_head::save_head_bundle_dir;
    use tensvode_model_ir::{HeadBundle, HeadTensorEntry, TV_COMPOSE_HEAD_SCHEMA_V1};

    use crate::openai_serve::{ServeBackend, ext, serve_on_listener};

    fn make_test_server_state() -> Arc<ServerState> {
        let engine = create_tier0_engine();
        let receipt = compute_model_identity_receipt(
            None,
            "tier0-model",
            "tier0-cpu",
            None,
            Some("b209-test"),
        )
        .unwrap();
        Arc::new(ServerState::new_state(
            "tier0-model".to_string(),
            None,
            ServeBackend::Tier0(Box::new(engine)),
            receipt,
            ext::PdRuntimeTracker::disabled(),
        ))
    }

    fn write_test_head_bundle(
        dir: &Path,
        bundle_id: &str,
        base_sha: &str,
        sem_digest: &str,
        val: f32,
    ) -> String {
        let hb = HeadBundle {
            schema: TV_COMPOSE_HEAD_SCHEMA_V1.to_string(),
            bundle_id: bundle_id.to_string(),
            base_content_sha256: base_sha.to_string(),
            graph_semantic_digest: sem_digest.to_string(),
            observer_spec_digest: "obs-digest".to_string(),
            candidate_codec_version: 1,
            calibration_temp: 1.0,
            provenance: "trained".to_string(),
            tensors: vec![HeadTensorEntry {
                name: "weight".to_string(),
                shape: vec![2, 4],
                values: vec![val; 8],
            }],
            signature_hex: None,
        };
        save_head_bundle_dir(&hb, dir).unwrap()
    }

    fn http_roundtrip(
        state: &Arc<ServerState>,
        method: &str,
        path: &str,
        body: &str,
    ) -> (u16, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = Arc::clone(state);
        let srv = std::thread::spawn(move || {
            let _ = serve_on_listener(&listener, st, Some(1));
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let raw_req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        client.write_all(raw_req.as_bytes()).unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        srv.join().unwrap();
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

    #[test]
    fn t_b2_09_http_pos() {
        let base = std::env::temp_dir().join(format!("tv_b209_pos_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let state = make_test_server_state();
        let base_sha = state.compose_hotswap.base_content_sha256.clone();
        let sem = state.compose_hotswap.graph_semantic_digest.clone();
        let base_overlay_sha = state.compose_hotswap.base_overlay_sha256.clone();

        let dir_a = base.join("bundle_a");
        let dir_b = base.join("bundle_b");
        let sha_a = write_test_head_bundle(&dir_a, "head_a", &base_sha, &sem, 0.25);
        let sha_b = write_test_head_bundle(&dir_b, "head_b", &base_sha, &sem, 0.75);

        // 1. Stage A -> returns stage_token + payload_digest.
        let stage_body_a = format!(
            r#"{{"bundle_dir":"{}","snapshot_id":"snap-a","tenant":"{}","isolation_domain":"{}"}}"#,
            dir_a.display(),
            state.compose_hotswap.tenant,
            state.compose_hotswap.isolation_domain
        );
        let (st, resp_a) =
            http_roundtrip(&state, "POST", "/v1/tensvode/compose/stage", &stage_body_a);
        assert_eq!(st, 200, "stage A failed: {resp_a}");
        let parsed_a = parse_json(&resp_a).unwrap();
        let tok_a = parsed_a
            .get("stage_token")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(
            parsed_a.get("payload_digest").unwrap().as_str().unwrap(),
            sha_a
        );

        // 2. Activate A with exact stage_token + payload_digest + expected_generation=0.
        let act_a = format!(
            r#"{{"expected_generation":0,"stage_token":"{tok_a}","payload_digest":"{sha_a}","tenant":"{}","isolation_domain":"{}"}}"#,
            state.compose_hotswap.tenant, state.compose_hotswap.isolation_domain
        );
        let (st, act_resp) =
            http_roundtrip(&state, "POST", "/v1/tensvode/compose/activate", &act_a);
        assert_eq!(st, 200, "activate A failed: {act_resp}");
        let act_json = parse_json(&act_resp).unwrap();
        assert_eq!(
            act_json.get("active_snapshot_id").unwrap().as_str(),
            Some("snap-a")
        );
        assert_eq!(act_json.get("generation").unwrap().as_usize(), Some(1));

        // 3. Pin an in-flight request on snapshot A, then stage & activate B concurrently!
        let (pinned_a, prov_a_dom1) = state
            .compose_hotswap
            .pin_for_request(Some("domain-red"))
            .unwrap();
        assert_eq!(pinned_a.snapshot_id, "snap-a");
        assert_eq!(pinned_a.generation, 1);
        assert_eq!(pinned_a.active_readers(), 1);
        assert_eq!(
            state
                .compose_hotswap
                .observe_isolated_prefix(&prov_a_dom1, "hello"),
            0
        );
        assert_eq!(
            state
                .compose_hotswap
                .observe_isolated_prefix(&prov_a_dom1, "hello"),
            1
        );

        // Distinct isolation domain gets a distinct KV fingerprint and zero prefix leak!
        let (_pinned_a2, prov_a_dom2) = state
            .compose_hotswap
            .pin_for_request(Some("domain-blue"))
            .unwrap();
        assert_ne!(
            prov_a_dom1.kv_isolation_fingerprint,
            prov_a_dom2.kv_isolation_fingerprint
        );
        assert_ne!(
            prov_a_dom1.isolation_domain_id,
            prov_a_dom2.isolation_domain_id
        );
        assert_eq!(
            state
                .compose_hotswap
                .observe_isolated_prefix(&prov_a_dom2, "hello"),
            0
        );

        // Stage & activate B while pinned_a is STILL in-flight!
        let stage_body_b = format!(
            r#"{{"bundle_dir":"{}","snapshot_id":"snap-b"}}"#,
            dir_b.display()
        );
        let (st, resp_b) =
            http_roundtrip(&state, "POST", "/v1/tensvode/compose/stage", &stage_body_b);
        assert_eq!(st, 200);
        let tok_b = parse_json(&resp_b)
            .unwrap()
            .get("stage_token")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        let act_b = format!(
            r#"{{"expected_generation":1,"stage_token":"{tok_b}","payload_digest":"{sha_b}"}}"#
        );
        let (st, _) = http_roundtrip(&state, "POST", "/v1/tensvode/compose/activate", &act_b);
        assert_eq!(st, 200);

        // New HTTP /v1/chat/completions observes active snap-b while pinned_a still holds snap-a!
        assert_eq!(pinned_a.snapshot_id, "snap-a");
        assert_eq!(
            state
                .compose_hotswap
                .manager
                .active_reader_count_for_digest(&sha_a)
                .unwrap(),
            2
        );
        let chat_body = r#"{"messages":[{"role":"user","content":"ALERT sshd"}],"max_tokens":2,"temperature":0,"tensvode_isolation_domain":"domain-green"}"#;
        let (st, chat_resp) = http_roundtrip(&state, "POST", "/v1/chat/completions", chat_body);
        assert_eq!(st, 200, "chat failed: {chat_resp}");
        assert!(chat_resp.contains("\"compose_snapshot_id\":\"snap-b\""));
        assert!(chat_resp.contains("\"compose_generation\":2"));
        assert!(chat_resp.contains("\"isolation_domain\":\"domain-green\""));
        assert!(chat_resp.contains("\"head_b\""));
        drop(pinned_a);

        // 4. CAS rollback restores base-g0 cleanly at higher generation (3).
        let rb_body = format!(
            r#"{{"expected_generation":2,"target_digest":"{base_overlay_sha}","reason":"post_verify_rollback"}}"#
        );
        let (st, rb_resp) =
            http_roundtrip(&state, "POST", "/v1/tensvode/compose/rollback", &rb_body);
        assert_eq!(st, 200, "rollback failed: {rb_resp}");
        let rb_json = parse_json(&rb_resp).unwrap();
        assert_eq!(
            rb_json.get("active_snapshot_id").unwrap().as_str(),
            Some("base-g0")
        );
        assert_eq!(rb_json.get("generation").unwrap().as_usize(), Some(3));

        // 5. /v1/components/plans & idempotent /v1/jobs work identically to SDK!
        let plan_req = r#"{"tenant":"t1","parent_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","readiness":"Executable","data_domain":"calibration","action":{"kind":"component.select","e_original":8,"target_experts":4,"top_k":2,"protected_ids":[0,2],"seed":42}}"#;
        let (st, plan_resp) = http_roundtrip(&state, "POST", "/v1/components/plans", plan_req);
        assert_eq!(st, 200);
        assert!(plan_resp.contains("\"can_execute\":true"));

        let job_req = format!(r#"{{"idempotency_key":"idem-1","plan":{plan_req}}}"#);
        let (st1, j1) = http_roundtrip(&state, "POST", "/v1/jobs", &job_req);
        let (st2, j2) = http_roundtrip(&state, "POST", "/v1/jobs", &job_req);
        assert_eq!(st1, 202);
        assert_eq!(st2, 202);
        assert_eq!(j1, j2);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn t_b2_09_http_neg() {
        let base = std::env::temp_dir().join(format!("tv_b209_neg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let state = make_test_server_state();
        let base_sha = state.compose_hotswap.base_content_sha256.clone();
        let sem = state.compose_hotswap.graph_semantic_digest.clone();

        let dir_a = base.join("bundle_a");
        let dir_b = base.join("bundle_b");
        let sha_a = write_test_head_bundle(&dir_a, "head_a", &base_sha, &sem, 0.1);
        let sha_b = write_test_head_bundle(&dir_b, "head_b", &base_sha, &sem, 0.9);

        // 1. Stage A, then stage B, then try activating with A's superseded token -> REJECTED (409)!
        let (st_a, resp_a) = http_roundtrip(
            &state,
            "POST",
            "/v1/tensvode/compose/stage",
            &format!(
                r#"{{"bundle_dir":"{}","snapshot_id":"snap-a"}}"#,
                dir_a.display()
            ),
        );
        assert_eq!(st_a, 200);
        let tok_a = parse_json(&resp_a)
            .unwrap()
            .get("stage_token")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();

        let (st_b, resp_b) = http_roundtrip(
            &state,
            "POST",
            "/v1/tensvode/compose/stage",
            &format!(
                r#"{{"bundle_dir":"{}","snapshot_id":"snap-b"}}"#,
                dir_b.display()
            ),
        );
        assert_eq!(st_b, 200);
        let tok_b = parse_json(&resp_b)
            .unwrap()
            .get("stage_token")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();

        let (st_stale, _) = http_roundtrip(
            &state,
            "POST",
            "/v1/tensvode/compose/activate",
            &format!(
                r#"{{"expected_generation":0,"stage_token":"{tok_a}","payload_digest":"{sha_a}"}}"#
            ),
        );
        assert_eq!(st_stale, 409);

        // 2. Wrong isolation_domain rejected (409)!
        let (st_dom, _) = http_roundtrip(
            &state,
            "POST",
            "/v1/tensvode/compose/activate",
            &format!(
                r#"{{"expected_generation":0,"stage_token":"{tok_b}","payload_digest":"{sha_b}","isolation_domain":"wrong-domain"}}"#
            ),
        );
        assert_eq!(st_dom, 409);

        // 3. Expired stage rejected (409)!
        let (st_exp, _) = http_roundtrip(
            &state,
            "POST",
            "/v1/tensvode/compose/stage",
            &format!(
                r#"{{"bundle_dir":"{}","snapshot_id":"snap-exp","expires_at_unix":1}}"#,
                dir_a.display()
            ),
        );
        assert_eq!(st_exp, 409);

        // 4. Revoke artifact B then attempt activation -> REJECTED (409)!
        let (st_rev, _) = http_roundtrip(
            &state,
            "POST",
            "/v1/tensvode/compose/revoke",
            &format!(r#"{{"payload_digest":"{sha_b}","reason":"evidence_retracted"}}"#),
        );
        assert_eq!(st_rev, 200);
        let (st_act_rev, _) = http_roundtrip(
            &state,
            "POST",
            "/v1/tensvode/compose/activate",
            &format!(
                r#"{{"expected_generation":0,"stage_token":"{tok_b}","payload_digest":"{sha_b}"}}"#
            ),
        );
        assert_eq!(st_act_rev, 409);

        // 5. /v1/components/plans on MetadataOnly returns can_execute=false and /v1/jobs rejects (422)!
        let meta_req = r#"{"tenant":"t1","parent_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","readiness":"MetadataOnly","missing_artifacts":["missing gguf shards"],"data_domain":"calibration","action":{"kind":"component.materialize","output_format":"gguf_v3","include_inverse":true}}"#;
        let (st_p, plan_body) = http_roundtrip(&state, "POST", "/v1/components/plans", meta_req);
        assert_eq!(st_p, 200);
        assert!(plan_body.contains("\"can_execute\":false"));
        let (st_j, _) = http_roundtrip(
            &state,
            "POST",
            "/v1/jobs",
            &format!(r#"{{"idempotency_key":"idem-meta","plan":{meta_req}}}"#),
        );
        assert_eq!(st_j, 422);

        let _ = fs::remove_dir_all(&base);
    }
}
