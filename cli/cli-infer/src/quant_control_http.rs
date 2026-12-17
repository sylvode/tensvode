//! Controlled `/v1/quant/*` 5-group / 6-route HTTP control plane, domain-isolated Ed25519
//! ticket enforcement, and OpenAI/Anthropic CAS hot-swap pinning (`Q43`, `Q78`, §11).
//!
//! Endpoints:
//! 1. `GET  /v1/quant/capabilities` — tenant-filtered receipt-backed models/variants/backends.
//! 2. `POST /v1/quant/plans`        — server-registered `artifact_id` budget simulation; strictly
//!    rejects any client-supplied host file path (`/` / `..` / `C:\` / `file://` / `path`) with
//!    HTTP 422 (`ClosureIncomplete`, exit 58).
//! 3. `POST /v1/quant/stages`       — ops role + `stage`-domain Ed25519 ticket + dual-residency
//!    watermark check (HTTP 507 on breach) + warmup probe (HTTP 501) -> short-lived `StageToken`.
//! 4. `POST /v1/quant/activate`     — ops role + `activate`-domain Ed25519 ticket +
//!    `expected_generation` CAS (HTTP 409) + tenant-scoped `idempotency_key`; switches ONLY new
//!    arrivals on OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` while pinning
//!    in-flight streams via [`ActiveSnapshotLease`].
//! 5. `POST /v1/quant/rollback`     — ops role + `rollback`-domain Ed25519 ticket +
//!    `expected_generation` CAS + tenant-scoped `idempotency_key`, plus online bad-page emergency
//!    circuit-breaker rollback (`Q63`).
//! 6. `GET  /v1/quant/jobs/{id}`    — strictly returns HTTP 404 for cross-tenant job IDs
//!    (anti-enumeration) and scrubs raw tokens, weights, and host paths.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::IsolationDomainId;
use tensvode_quant_ir::{CanonicalEncoder, Digest, PinnedQuantSnapshot, validate_no_host_path};
use tensvode_runtime_lifecycle::{
    ActiveSnapshotLease, BadPageCircuitBreakerConfig, QuantHotSwapManager, QuantStageToken,
};

use crate::openai_serve::{
    JsonValue, ServerState, parse_json, write_http_response, write_json_error, write_json_string,
};
use crate::quant_control_verifier::reject_host_paths_in_json;
pub use crate::quant_control_verifier::{
    QUANT_TICKET_ALGORITHM_ED25519, QUANT_TICKET_DOMAIN_ACTIVATE, QUANT_TICKET_DOMAIN_ROLLBACK,
    QUANT_TICKET_DOMAIN_STAGE, QuantControlTicket, QuantEd25519Verifier, QuantTicketDomain,
    is_ops_role, scrub_sensitive_text, sign_quant_control_ticket,
};

#[path = "quant_control_mutations.rs"]
mod mutations;

/// Default 1M context baseline (`1,048,576` tokens) for `/v1/quant/plans` budget simulation.
pub const DEFAULT_QUANT_PLAN_CONTEXT_TOKENS: u64 = 1_048_576;

/// Receipt-backed model/variant/backend entry registered for a single tenant `IsolationDomainId`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantTenantArtifact {
    pub artifact_id: String,
    pub model_id: String,
    pub variant_id: String,
    pub format_label: String,
    pub backend_label: String,
    pub graph_id: Digest,
    pub binding_id: Digest,
    pub receipt_digest: Digest,
    pub weights_bytes: u64,
    pub kv_bytes_per_token: u64,
}

#[derive(Clone, Debug)]
struct QuantSimulatedPlan {
    plan_id: Digest,
    artifact_id: String,
    graph_id: Digest,
    binding_id: Digest,
}

#[derive(Clone, Debug)]
struct IdempotentResponse {
    request_digest: Digest,
    status: u16,
    reason: &'static str,
    body: String,
}

struct QuantTenantState {
    isolation_domain_id: IsolationDomainId,
    manager: Arc<QuantHotSwapManager>,
    artifacts: BTreeMap<String, QuantTenantArtifact>,
    plans: BTreeMap<String, QuantSimulatedPlan>,
    stage_tokens: BTreeMap<String, QuantStageToken>,
    idempotency: BTreeMap<(String, String), IdempotentResponse>,
}

#[derive(Clone, Debug)]
struct QuantJobRecord {
    job_id: String,
    isolation_domain: String,
    operation: String,
    status: String,
    generation: Option<u64>,
    artifact_id: Option<String>,
    snapshot_id: Option<String>,
    binding_id: Option<String>,
    plan_id: Option<String>,
    message: String,
    created_at_unix: u64,
}

impl QuantJobRecord {
    fn to_scrubbed_json(&self) -> String {
        let mut out = String::with_capacity(384);
        out.push('{');
        out.push_str("\"job_id\":");
        write_json_string(&mut out, &self.job_id);
        out.push_str(",\"isolation_domain\":");
        write_json_string(&mut out, &self.isolation_domain);
        out.push_str(",\"operation\":");
        write_json_string(&mut out, &self.operation);
        out.push_str(",\"status\":");
        write_json_string(&mut out, &self.status);
        out.push_str(",\"generation\":");
        match self.generation {
            Some(g) => {
                let _ = write!(out, "{g}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"artifact_id\":");
        write_opt_str(&mut out, self.artifact_id.as_deref());
        out.push_str(",\"snapshot_id\":");
        write_opt_str(&mut out, self.snapshot_id.as_deref());
        out.push_str(",\"binding_id\":");
        write_opt_str(&mut out, self.binding_id.as_deref());
        out.push_str(",\"plan_id\":");
        write_opt_str(&mut out, self.plan_id.as_deref());
        out.push_str(",\"message\":");
        let clean_msg = scrub_sensitive_text(&self.message);
        write_json_string(&mut out, &clean_msg);
        let _ = write!(out, ",\"created_at_unix\":{}}}", self.created_at_unix);
        out
    }
}

/// Thread-safe `/v1/quant/*` control-plane state owned by `ServerState`.
///
/// Holds ONLY domain-isolated Ed25519 public keys (via [`QuantEd25519Verifier`]), per-tenant
/// [`QuantHotSwapManager`] instances, server-registered receipt-backed artifacts, and scrubbed
/// tenant-scoped jobs. Signing private keys are NEVER stored here.
pub struct LiveQuantControlPlane {
    pub verifier: QuantEd25519Verifier,
    tenants: RwLock<BTreeMap<String, QuantTenantState>>,
    jobs: RwLock<BTreeMap<String, QuantJobRecord>>,
    job_seq: AtomicU64,
}

impl LiveQuantControlPlane {
    pub(crate) fn new(
        default_model_id: &str,
        default_backend_label: &str,
        base_sha256: &str,
        semantic_digest: &str,
    ) -> Self {
        let plane = Self {
            verifier: QuantEd25519Verifier::new(),
            tenants: RwLock::new(BTreeMap::new()),
            jobs: RwLock::new(BTreeMap::new()),
            job_seq: AtomicU64::new(1),
        };
        if let Ok(spec) = std::env::var("TV_QUANT_TRUSTED_PUBKEYS")
            && !spec.trim().is_empty()
        {
            let _ = plane.verifier.register_pubkeys_from_spec(&spec);
        }
        let graph_id = Digest::hash_domain("quant_serve_graph", semantic_digest.as_bytes());
        let binding_id = Digest::hash_domain("quant_serve_binding", base_sha256.as_bytes());
        let plan_id = Digest::hash_domain("quant_serve_plan", default_backend_label.as_bytes());
        let receipt_digest = Digest::hash_domain(
            "quant_serve_receipt",
            format!("{default_model_id}|{base_sha256}|{default_backend_label}").as_bytes(),
        );
        let baseline_artifact = QuantTenantArtifact {
            artifact_id: format!("tvq-base-{}", &binding_id.to_hex()[..16]),
            model_id: default_model_id.to_string(),
            variant_id: "base-g0".to_string(),
            format_label: "tv.sym_int4_v1".to_string(),
            backend_label: default_backend_label.to_string(),
            graph_id,
            binding_id,
            receipt_digest,
            weights_bytes: 512 * 1024 * 1024,
            kv_bytes_per_token: 128,
        };
        let _ = plane.register_tenant_domain(
            "default",
            baseline_artifact,
            plan_id,
            BadPageCircuitBreakerConfig::default(),
        );
        plane
    }

    /// Registers a tenant isolation domain with an initial receipt-backed artifact & hot-swap manager.
    pub fn register_tenant_domain(
        &self,
        isolation_domain: &str,
        initial_artifact: QuantTenantArtifact,
        initial_plan_id: Digest,
        cb_cfg: BadPageCircuitBreakerConfig,
    ) -> CoreResult<Arc<QuantHotSwapManager>> {
        validate_no_host_path("isolation_domain", isolation_domain)?;
        validate_no_host_path("artifact_id", &initial_artifact.artifact_id)?;
        let init_snap = PinnedQuantSnapshot::new(
            0,
            isolation_domain,
            initial_artifact.graph_id,
            initial_artifact.binding_id,
            initial_plan_id,
        )?;
        let manager = Arc::new(QuantHotSwapManager::with_circuit_breaker(
            init_snap, cb_cfg,
        )?);
        let domain_id = derive_quant_isolation_domain_id(isolation_domain);
        let mut artifacts = BTreeMap::new();
        artifacts.insert(initial_artifact.artifact_id.clone(), initial_artifact);
        let mut guard = self.tenants.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "LiveQuantControlPlane::register_tenant_domain",
                "tenants lock poisoned",
            )
        })?;
        guard.insert(
            isolation_domain.to_string(),
            QuantTenantState {
                isolation_domain_id: domain_id,
                manager: Arc::clone(&manager),
                artifacts,
                plans: BTreeMap::new(),
                stage_tokens: BTreeMap::new(),
                idempotency: BTreeMap::new(),
            },
        );
        Ok(manager)
    }

    /// Registers an additional server-verified receipt-backed artifact strictly inside `isolation_domain`.
    pub fn register_tenant_artifact(
        &self,
        isolation_domain: &str,
        artifact: QuantTenantArtifact,
    ) -> CoreResult<()> {
        validate_no_host_path("isolation_domain", isolation_domain)?;
        validate_no_host_path("artifact_id", &artifact.artifact_id)?;
        let mut guard = self.tenants.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "LiveQuantControlPlane::register_tenant_artifact",
                "tenants lock poisoned",
            )
        })?;
        let tenant = guard.get_mut(isolation_domain).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "LiveQuantControlPlane::register_tenant_artifact",
                format!("unregistered tenant `{isolation_domain}`"),
            )
        })?;
        tenant
            .artifacts
            .insert(artifact.artifact_id.clone(), artifact);
        Ok(())
    }

    /// Acquires a per-request [`ActiveSnapshotLease`] pinning the tenant's active quant generation
    /// for the entire duration of an OpenAI `/v1/chat/completions` or Anthropic `/v1/messages` request.
    ///
    /// Returns `Ok(None)` ONLY when the tenant has no registered quant control-plane entry;
    /// propagates errors (`Err`) fail-closed if the tenant's active binding is quarantined or lock
    /// acquisition fails (never swallowing lease faults via `.ok()`, `A5-C4`).
    pub(crate) fn acquire_request_lease_checked(
        &self,
        isolation_domain: &str,
    ) -> CoreResult<Option<ActiveSnapshotLease>> {
        let mgr = {
            let guard = self.tenants.read().map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "LiveQuantControlPlane::acquire_request_lease_checked",
                    "tenants lock poisoned",
                )
            })?;
            guard.get(isolation_domain).map(|t| Arc::clone(&t.manager))
        };
        match mgr {
            Some(m) => m.acquire_request_lease(isolation_domain).map(Some),
            None => Ok(None),
        }
    }

    /// Returns the [`QuantHotSwapManager`] for `isolation_domain` if registered.
    #[cfg(test)]
    pub(crate) fn manager_for_domain(
        &self,
        isolation_domain: &str,
    ) -> Option<Arc<QuantHotSwapManager>> {
        self.tenants
            .read()
            .ok()
            .and_then(|g| g.get(isolation_domain).map(|t| Arc::clone(&t.manager)))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_job(
        &self,
        isolation_domain: &str,
        operation: &str,
        status: &str,
        generation: Option<u64>,
        artifact_id: Option<String>,
        snapshot_id: Option<String>,
        binding_id: Option<String>,
        plan_id: Option<String>,
        message: &str,
    ) -> String {
        let seq = self.job_seq.fetch_add(1, Ordering::Relaxed);
        let job_id = format!("qjob-{seq}");
        let rec = QuantJobRecord {
            job_id: job_id.clone(),
            isolation_domain: isolation_domain.to_string(),
            operation: operation.to_string(),
            status: status.to_string(),
            generation,
            artifact_id,
            snapshot_id,
            binding_id,
            plan_id,
            message: scrub_sensitive_text(message),
            created_at_unix: self.verifier.now_unix(),
        };
        if let Ok(mut guard) = self.jobs.write() {
            guard.insert(job_id.clone(), rec);
        }
        job_id
    }
}

/// Appends the active pinned quant snapshot metadata onto a JSON response object (OpenAI & Anthropic).
pub(crate) fn append_quant_provenance_json(out: &mut String, lease: &ActiveSnapshotLease) {
    let snap = lease.snapshot();
    let _ = write!(
        out,
        ",\"tensvode_quant\":{{\"generation\":{}",
        snap.generation
    );
    out.push_str(",\"isolation_domain\":");
    write_json_string(out, &snap.isolation_domain);
    out.push_str(",\"snapshot_id\":");
    write_json_string(out, &snap.snapshot_id.to_hex());
    out.push_str(",\"binding_id\":");
    write_json_string(out, &snap.binding_id.to_hex());
    out.push_str(",\"plan_id\":");
    write_json_string(out, &snap.plan_id.to_hex());
    out.push('}');
}

/// Derives a deterministic `IsolationDomainId` for a tenant label.
#[must_use]
pub fn derive_quant_isolation_domain_id(isolation_domain: &str) -> IsolationDomainId {
    if isolation_domain.eq_ignore_ascii_case("default")
        || isolation_domain.eq_ignore_ascii_case("public")
    {
        return IsolationDomainId::authorized_public();
    }
    let d = Digest::hash_domain("quant_isolation_domain", isolation_domain.as_bytes());
    let mut raw = [0_u8; 8];
    raw.copy_from_slice(&d.as_bytes()[..8]);
    let v = u64::from_le_bytes(raw);
    IsolationDomainId::try_private(v).unwrap_or_else(|| {
        IsolationDomainId::try_private(1).unwrap_or_else(IsolationDomainId::authorized_public)
    })
}

/// Dispatches all 5 groups / 6 routes under `/v1/quant/*`; returns `true` if handled.
pub(crate) fn try_handle_quant_route(
    method: &str,
    path: &str,
    query: Option<&str>,
    headers: &HashMap<String, String>,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) -> bool {
    let clean_path = path.split('?').next().unwrap_or(path);
    match (method, clean_path) {
        ("GET", "/v1/quant/capabilities") => {
            handle_capabilities(query, headers, stream, state);
            true
        }
        ("POST", "/v1/quant/plans") => {
            handle_plans(headers, body, stream, state);
            true
        }
        ("POST", "/v1/quant/stages") => {
            mutations::handle_stages(headers, body, stream, state);
            true
        }
        ("POST", "/v1/quant/activate") => {
            mutations::handle_activate(headers, body, stream, state);
            true
        }
        ("POST", "/v1/quant/rollback") => {
            mutations::handle_rollback(headers, body, stream, state);
            true
        }
        ("GET", p) if p.starts_with("/v1/quant/jobs/") => {
            let job_id = &p["/v1/quant/jobs/".len()..];
            if !job_id.is_empty() && !job_id.contains('/') {
                mutations::handle_get_job(job_id, query, headers, stream, state);
                true
            } else {
                false
            }
        }
        _ => false,
    }
}

fn write_opt_str(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => write_json_string(out, s),
        None => out.push_str("null"),
    }
}

fn http_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        422 => "Unprocessable Entity",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        507 => "Insufficient Storage",
        _ => "Internal Server Error",
    }
}

fn write_quant_error(
    stream: &mut TcpStream,
    status: u16,
    code: QuantErrorCode,
    err_type: &str,
    msg: &str,
) {
    let clean = scrub_sensitive_text(msg);
    let mut out = String::from("{\"error\":{\"code\":");
    write_json_string(&mut out, code.code_str());
    let _ = write!(out, ",\"exit_code\":{}", code.exit_code());
    out.push_str(",\"message\":");
    write_json_string(&mut out, &clean);
    out.push_str(",\"type\":");
    write_json_string(&mut out, err_type);
    out.push_str("}}");
    write_http_response(
        stream,
        status,
        http_reason(status),
        "application/json",
        out.as_bytes(),
    );
}

fn write_core_quant_error(stream: &mut TcpStream, err: &CoreError, force_auth_403: bool) {
    match err {
        CoreError::Quant(diag) => {
            let status = if force_auth_403 && diag.code == QuantErrorCode::MerkleVerifyFailed {
                403
            } else {
                diag.code.http_status()
            };
            let err_type = if status == 403 {
                "quant_auth_error"
            } else if status == 409 {
                "quant_conflict_error"
            } else if status == 507 {
                "quant_budget_error"
            } else {
                "quant_error"
            };
            write_quant_error(stream, status, diag.code, err_type, &diag.detail);
        }
        other => write_json_error(
            stream,
            500,
            "Internal Server Error",
            &scrub_sensitive_text(&other.to_string()),
            "server_error",
        ),
    }
}

fn extract_query_param<'a>(query: Option<&'a str>, name: &str) -> Option<&'a str> {
    let q = query?;
    for part in q.split('&') {
        if let Some((k, v)) = part.split_once('=')
            && k == name
            && !v.trim().is_empty()
        {
            return Some(v.trim());
        }
    }
    None
}

fn resolve_caller_domain(
    headers: &HashMap<String, String>,
    query: Option<&str>,
    body_domain: Option<&str>,
) -> Result<String, (u16, QuantErrorCode, &'static str, String)> {
    let hdr_domain = headers
        .get("x-tensvode-isolation-domain")
        .or_else(|| headers.get("x-isolation-domain"))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let qry_domain = extract_query_param(query, "isolation_domain");
    let b_domain = body_domain.map(str::trim).filter(|s| !s.is_empty());

    if let (Some(h), Some(b)) = (hdr_domain, b_domain)
        && h != b
    {
        return Err((
            403,
            QuantErrorCode::DomainMismatch,
            "quant_auth_error",
            "header isolation_domain disagrees with request body isolation_domain".to_string(),
        ));
    }
    let resolved = hdr_domain
        .or(b_domain)
        .or(qry_domain)
        .unwrap_or("default")
        .to_string();
    if let Err(e) = validate_no_host_path("isolation_domain", &resolved) {
        return Err((
            422,
            QuantErrorCode::ClosureIncomplete,
            "quant_error",
            e.to_string(),
        ));
    }
    if resolved.contains('/') {
        return Err((
            422,
            QuantErrorCode::ClosureIncomplete,
            "quant_error",
            "isolation_domain may not contain path separator `/`".to_string(),
        ));
    }
    Ok(resolved)
}

fn check_header_ops_role(headers: &HashMap<String, String>) -> Result<(), (u16, String)> {
    if let Some(role) = headers.get("x-tensvode-role").map(|s| s.trim())
        && !role.is_empty()
        && !is_ops_role(role)
    {
        return Err((
            403,
            format!("caller role `{role}` is not authorized for ops mutation"),
        ));
    }
    Ok(())
}

fn parse_json_body(body: &[u8], stream: &mut TcpStream) -> Option<JsonValue> {
    let Ok(text) = std::str::from_utf8(body) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "request body must be UTF-8 JSON",
            "invalid_request_error",
        );
        return None;
    };
    match parse_json(text) {
        Ok(v) => Some(v),
        Err(msg) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &scrub_sensitive_text(&msg),
                "invalid_request_error",
            );
            None
        }
    }
}

/// Group 1 / Route 1: `GET /v1/quant/capabilities`
fn handle_capabilities(
    query: Option<&str>,
    headers: &HashMap<String, String>,
    stream: &mut TcpStream,
    state: &ServerState,
) {
    let domain = match resolve_caller_domain(headers, query, None) {
        Ok(d) => d,
        Err((st, code, etype, msg)) => {
            write_quant_error(stream, st, code, etype, &msg);
            return;
        }
    };
    let domain_id = derive_quant_isolation_domain_id(&domain);
    let guard = match state.quant_control.tenants.read() {
        Ok(g) => g,
        Err(_) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                "quant control lock poisoned",
                "server_error",
            );
            return;
        }
    };

    let mut out = String::with_capacity(512);
    out.push('{');
    out.push_str("\"isolation_domain\":");
    write_json_string(&mut out, &domain);

    let Some(tenant) = guard.get(&domain) else {
        let _ = write!(out, ",\"isolation_domain_id\":{}", domain_id.raw());
        out.push_str(
            ",\"active_generation\":null,\"active_snapshot_id\":null,\"active_binding_id\":null,\"active_plan_id\":null,\"models\":[],\"backends\":[]}",
        );
        write_http_response(stream, 200, "OK", "application/json", out.as_bytes());
        return;
    };
    let _ = write!(
        out,
        ",\"isolation_domain_id\":{}",
        tenant.isolation_domain_id.raw()
    );

    let status = tenant.manager.status().ok();
    out.push_str(",\"active_generation\":");
    match &status {
        Some(s) => {
            let _ = write!(out, "{}", s.generation);
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"active_snapshot_id\":");
    write_opt_str(
        &mut out,
        status
            .as_ref()
            .map(|s| s.active_snapshot_id.to_hex())
            .as_deref(),
    );
    out.push_str(",\"active_binding_id\":");
    write_opt_str(
        &mut out,
        status
            .as_ref()
            .map(|s| s.active_binding_id.to_hex())
            .as_deref(),
    );
    out.push_str(",\"active_plan_id\":");
    write_opt_str(
        &mut out,
        status
            .as_ref()
            .map(|s| s.active_plan_id.to_hex())
            .as_deref(),
    );

    let mut backends = std::collections::BTreeSet::new();
    out.push_str(",\"models\":[");
    for (idx, art) in tenant.artifacts.values().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        backends.insert(art.backend_label.as_str());
        out.push_str("{\"artifact_id\":");
        write_json_string(&mut out, &art.artifact_id);
        out.push_str(",\"model_id\":");
        write_json_string(&mut out, &art.model_id);
        out.push_str(",\"variant_id\":");
        write_json_string(&mut out, &art.variant_id);
        out.push_str(",\"format\":");
        write_json_string(&mut out, &art.format_label);
        out.push_str(",\"backend\":");
        write_json_string(&mut out, &art.backend_label);
        out.push_str(",\"binding_id\":");
        write_json_string(&mut out, &art.binding_id.to_hex());
        out.push_str(",\"receipt_digest\":");
        write_json_string(&mut out, &art.receipt_digest.to_hex());
        out.push('}');
    }
    out.push_str("],\"backends\":[");
    for (idx, b) in backends.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_string(&mut out, b);
    }
    out.push_str("]}");
    write_http_response(stream, 200, "OK", "application/json", out.as_bytes());
}

/// Group 2 / Route 2: `POST /v1/quant/plans`
fn handle_plans(
    headers: &HashMap<String, String>,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) {
    let Some(root) = parse_json_body(body, stream) else {
        return;
    };
    // STRICTLY REJECT any client-supplied host path field or path separator -> HTTP 422 (exit 58)!
    if let Err(err) = reject_host_paths_in_json(&root, false, None) {
        write_core_quant_error(stream, &err, false);
        return;
    }
    let body_domain = root.get("isolation_domain").and_then(JsonValue::as_str);
    let domain = match resolve_caller_domain(headers, None, body_domain) {
        Ok(d) => d,
        Err((st, code, etype, msg)) => {
            write_quant_error(stream, st, code, etype, &msg);
            return;
        }
    };
    let Some(artifact_id) = root
        .get("artifact_id")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_quant_error(
            stream,
            422,
            QuantErrorCode::ClosureIncomplete,
            "quant_error",
            "missing required server-registered `artifact_id`",
        );
        return;
    };
    let ceiling_bytes = root
        .get("ceiling_bytes")
        .or_else(|| root.get("max_memory_bytes"))
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(16 * 1024 * 1024 * 1024);
    let context_tokens = root
        .get("context_tokens")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(DEFAULT_QUANT_PLAN_CONTEXT_TOKENS);
    let scratch_bytes = root
        .get("scratch_bytes")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(64 * 1024 * 1024);
    let target_backend = root
        .get("target_backend")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut guard = match state.quant_control.tenants.write() {
        Ok(g) => g,
        Err(_) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                "quant control lock poisoned",
                "server_error",
            );
            return;
        }
    };
    // Cross-tenant or missing artifact strictly returns 404 (anti-enumeration).
    let Some(tenant) = guard.get_mut(&domain) else {
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    };
    let Some(art) = tenant.artifacts.get(artifact_id).cloned() else {
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    };
    if let Some(req_backend) = target_backend
        && req_backend != art.backend_label
    {
        write_quant_error(
            stream,
            501,
            QuantErrorCode::KernelUnsupported,
            "quant_error",
            format!(
                "requested backend `{req_backend}` unsupported for registered artifact `{artifact_id}`"
            )
            .as_str(),
        );
        return;
    }

    let kv_bytes = u128::from(context_tokens).saturating_mul(u128::from(art.kv_bytes_per_token));
    let est_peak_u128 = u128::from(art.weights_bytes)
        .saturating_add(kv_bytes)
        .saturating_add(u128::from(scratch_bytes));
    if est_peak_u128 > u128::from(ceiling_bytes) {
        let deficit = est_peak_u128 - u128::from(ceiling_bytes);
        write_quant_error(
            stream,
            507,
            QuantErrorCode::BudgetInfeasible,
            "quant_budget_error",
            &format!(
                "plan budget infeasible: estimated {est_peak_u128} bytes > ceiling {ceiling_bytes} bytes (deficit {deficit} bytes)"
            ),
        );
        return;
    }

    let estimated_peak_bytes = u64::try_from(est_peak_u128).unwrap_or(u64::MAX);
    let mut enc = CanonicalEncoder::new();
    enc.write_str(&domain);
    enc.write_str(&art.artifact_id);
    enc.write_digest(&art.graph_id);
    enc.write_digest(&art.binding_id);
    enc.write_str(&art.backend_label);
    enc.write_u64(context_tokens);
    enc.write_u64(ceiling_bytes);
    let plan_id = enc.finish_domain("quant_http_plan");
    let plan_hex = plan_id.to_hex();

    tenant.plans.insert(
        plan_hex.clone(),
        QuantSimulatedPlan {
            plan_id,
            artifact_id: art.artifact_id.clone(),
            graph_id: art.graph_id,
            binding_id: art.binding_id,
        },
    );
    drop(guard);

    let job_id = state.quant_control.record_job(
        &domain,
        "plan",
        "completed",
        None,
        Some(art.artifact_id.clone()),
        None,
        Some(art.binding_id.to_hex()),
        Some(plan_hex.clone()),
        "budget simulation succeeded",
    );

    let mut out = String::with_capacity(384);
    out.push_str("{\"feasible\":true,\"isolation_domain\":");
    write_json_string(&mut out, &domain);
    out.push_str(",\"artifact_id\":");
    write_json_string(&mut out, &art.artifact_id);
    out.push_str(",\"binding_id\":");
    write_json_string(&mut out, &art.binding_id.to_hex());
    out.push_str(",\"plan_id\":");
    write_json_string(&mut out, &plan_hex);
    let _ = write!(
        out,
        ",\"estimated_peak_bytes\":{estimated_peak_bytes},\"ceiling_bytes\":{ceiling_bytes},\"context_tokens\":{context_tokens}"
    );
    out.push_str(",\"job_id\":");
    write_json_string(&mut out, &job_id);
    out.push('}');
    write_http_response(stream, 200, "OK", "application/json", out.as_bytes());
}

#[cfg(test)]
#[path = "quant_control_http_tests.rs"]
mod tests;
