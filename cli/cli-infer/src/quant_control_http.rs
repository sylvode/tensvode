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
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_sdk::{ModelIdentityReceipt, SdModelLoadPlan};
use tensvode_quant_ir::{CanonicalEncoder, Digest, PinnedQuantSnapshot, validate_no_host_path};
use tensvode_runtime_lifecycle::{
    ActiveSnapshotLease, BadPageCircuitBreakerConfig, QuantHotSwapManager, QuantStageToken,
};

use crate::openai_serve::{
    JsonValue, LiveSnapshotPayload, ServeBackend, ServerState, parse_json, write_http_response,
    write_json_error, write_json_string,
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

#[derive(Clone, Debug, Default)]
pub(crate) struct RegisteredArtifactSource {
    pub(crate) package_dir: Option<PathBuf>,
}

#[derive(Clone)]
pub(crate) struct StagedQuantCandidate {
    pub(crate) artifact_id: String,
    pub(crate) package_dir: Option<PathBuf>,
    pub(crate) pre_staged: Option<(
        Arc<ServeBackend>,
        ModelIdentityReceipt,
        Option<SdModelLoadPlan>,
    )>,
}

struct QuantTenantState {
    isolation_domain_id: IsolationDomainId,
    manager: Arc<QuantHotSwapManager>,
    artifacts: BTreeMap<String, QuantTenantArtifact>,
    artifact_sources: BTreeMap<String, RegisteredArtifactSource>,
    plans: BTreeMap<String, QuantSimulatedPlan>,
    stage_tokens: BTreeMap<String, QuantStageToken>,
    staged_candidates: BTreeMap<String, StagedQuantCandidate>,
    committed_payloads: BTreeMap<Digest, Arc<LiveSnapshotPayload>>,
    previous_active_binding: Option<Digest>,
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
        self.register_tenant_domain_with_package_dir(
            isolation_domain,
            initial_artifact,
            initial_plan_id,
            cb_cfg,
            None,
        )
    }

    /// Registers a tenant isolation domain with an optional server-verified local `package_dir`
    /// for real candidate/rollback backend binding (`D15` / `F12-2`).
    pub fn register_tenant_domain_with_package_dir(
        &self,
        isolation_domain: &str,
        initial_artifact: QuantTenantArtifact,
        initial_plan_id: Digest,
        cb_cfg: BadPageCircuitBreakerConfig,
        package_dir: Option<PathBuf>,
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
        let mut artifact_sources = BTreeMap::new();
        artifact_sources.insert(
            initial_artifact.artifact_id.clone(),
            RegisteredArtifactSource { package_dir },
        );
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
                artifact_sources,
                plans: BTreeMap::new(),
                stage_tokens: BTreeMap::new(),
                staged_candidates: BTreeMap::new(),
                committed_payloads: BTreeMap::new(),
                previous_active_binding: None,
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
        self.register_tenant_artifact_internal(isolation_domain, artifact, None)
    }

    /// Registers an additional server-verified receipt-backed artifact bound to a verified local
    /// `package_dir` on disk (`D15` / `F12-2`).
    pub fn register_tenant_artifact_with_package_dir(
        &self,
        isolation_domain: &str,
        artifact: QuantTenantArtifact,
        package_dir: PathBuf,
    ) -> CoreResult<()> {
        self.register_tenant_artifact_internal(isolation_domain, artifact, Some(package_dir))
    }

    /// Binds or updates the server-verified local `package_dir` for an existing registered artifact.
    pub fn bind_tenant_artifact_package_dir(
        &self,
        isolation_domain: &str,
        artifact_id: &str,
        package_dir: PathBuf,
    ) -> CoreResult<()> {
        validate_no_host_path("isolation_domain", isolation_domain)?;
        validate_no_host_path("artifact_id", artifact_id)?;
        let mut guard = self.tenants.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "LiveQuantControlPlane::bind_tenant_artifact_package_dir",
                "tenants lock poisoned",
            )
        })?;
        let tenant = guard.get_mut(isolation_domain).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "LiveQuantControlPlane::bind_tenant_artifact_package_dir",
                format!("unregistered tenant `{isolation_domain}`"),
            )
        })?;
        if !tenant.artifacts.contains_key(artifact_id) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "LiveQuantControlPlane::bind_tenant_artifact_package_dir",
                format!("unregistered artifact `{artifact_id}` in tenant `{isolation_domain}`"),
            ));
        }
        tenant.artifact_sources.insert(
            artifact_id.to_string(),
            RegisteredArtifactSource {
                package_dir: Some(package_dir),
            },
        );
        Ok(())
    }

    fn register_tenant_artifact_internal(
        &self,
        isolation_domain: &str,
        artifact: QuantTenantArtifact,
        package_dir: Option<PathBuf>,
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
        tenant.artifact_sources.insert(
            artifact.artifact_id.clone(),
            RegisteredArtifactSource { package_dir },
        );
        tenant
            .artifacts
            .insert(artifact.artifact_id.clone(), artifact);
        Ok(())
    }

    pub(crate) fn seed_default_active_payload(
        &self,
        model_path: Option<PathBuf>,
        payload: Arc<LiveSnapshotPayload>,
    ) {
        if let Ok(mut guard) = self.tenants.write()
            && let Some(default_tenant) = guard.get_mut("default")
            && let Ok(snap) = default_tenant.manager.active_snapshot()
        {
            default_tenant
                .committed_payloads
                .insert(snap.binding_id, payload);
            if let Some(mp) = model_path {
                for src in default_tenant.artifact_sources.values_mut() {
                    if src.package_dir.is_none() {
                        src.package_dir = Some(mp.clone());
                    }
                }
            }
        }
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod d15_f12_2_real_binding_tests {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::Path;
    use std::sync::Arc;
    use std::thread;

    use ed25519_dalek::SigningKey;
    use tensvode_engine_sdk::{
        Qwen4GenerateOptions, compute_model_identity_receipt, load_local_model_engine,
    };
    use tensvode_quant_ir::Digest;
    use tensvode_runtime_lifecycle::BadPageCircuitBreakerConfig;

    use super::*;
    use crate::openai_serve::{ServeBackend, ServerState, ext, parse_json, serve_on_listener};

    fn build_min_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut hdr = Vec::with_capacity(tensors.len());
        let mut body = Vec::new();
        for (name, shape, data) in tensors {
            let start = body.len();
            for &v in *data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            let end = body.len();
            let dims = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            hdr.push(format!(
                r#""{name}":{{"dtype":"F32","shape":[{dims}],"data_offsets":[{start},{end}]}}"#
            ));
        }
        let h = format!("{{{}}}", hdr.join(","));
        let mut out = Vec::with_capacity(8 + h.len() + body.len());
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(h.as_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn write_tiny_hf_1m_variant(dir: &Path, favored_token: usize) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen2","num_hidden_layers":1,"hidden_size":8,"num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":12,"vocab_size":16,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"max_position_embeddings":1048576}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"version":"1.0","added_tokens":[{"id":14,"content":"<|im_start|>","special":true},{"id":15,"content":"<|im_end|>","special":true}],"model":{"type":"BPE","vocab":{"S":0,"E":1,"C":2,"\u0120":3,"k":4,"e":5,"y":6,"SE":7,"SEC":8,"\u0120k":9,"\u0120ke":10,"\u0120key":11,"A":12,"B":13},"merges":["S E","SE C","\u0120 k","\u0120k e","\u0120ke y"]}}"#,
        )
        .unwrap();
        let fill = |n: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * s)
                .collect()
        };
        let ones = vec![1.0_f32; 8];
        let mut embed = vec![0.1_f32; 16 * 8];
        for r in 0..16 {
            embed[r * 8] = 1.0;
        }
        let mut lm_head = vec![-2.0_f32; 16 * 8];
        for d in 0..8 {
            lm_head[favored_token * 8 + d] = 12.0;
        }
        let zeros64 = vec![0.0_f32; 64];
        let zeros32 = vec![0.0_f32; 32];
        let zeros96 = vec![0.0_f32; 96];
        let st = build_min_safetensors(&[
            ("model.embed_tokens.weight", &[16, 8], &embed),
            ("model.layers.0.input_layernorm.weight", &[8], &ones),
            (
                "model.layers.0.self_attn.q_proj.weight",
                &[8, 8],
                &fill(64, 0.01),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                &[4, 8],
                &fill(32, 0.01),
            ),
            ("model.layers.0.self_attn.v_proj.weight", &[4, 8], &zeros32),
            ("model.layers.0.self_attn.q_proj.bias", &[8], &[0.0_f32; 8]),
            ("model.layers.0.self_attn.k_proj.bias", &[4], &[0.0_f32; 4]),
            ("model.layers.0.self_attn.v_proj.bias", &[4], &[0.0_f32; 4]),
            ("model.layers.0.self_attn.o_proj.weight", &[8, 8], &zeros64),
            (
                "model.layers.0.post_attention_layernorm.weight",
                &[8],
                &ones,
            ),
            ("model.layers.0.mlp.gate_proj.weight", &[12, 8], &zeros96),
            ("model.layers.0.mlp.up_proj.weight", &[12, 8], &zeros96),
            ("model.layers.0.mlp.down_proj.weight", &[8, 12], &zeros96),
            ("model.norm.weight", &[8], &ones),
            ("lm_head.weight", &[16, 8], &lm_head),
        ]);
        std::fs::write(dir.join("model.safetensors"), st).unwrap();
    }

    fn call_once(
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
        srv.join().unwrap();
        let code = resp
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let b = resp
            .split_once("\r\n\r\n")
            .map_or("", |(_, x)| x)
            .to_string();
        (code, b)
    }

    #[test]
    fn f12_2_quant_activate_and_rollback_bind_real_candidate_weights_and_propagate_tamper_errors() {
        let root = std::env::temp_dir().join(format!("tv_d15_f12_2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let pkg_a = root.join("pkg_a");
        let pkg_b = root.join("pkg_b");
        write_tiny_hf_1m_variant(&pkg_a, 12); // token 12 -> "A"
        write_tiny_hf_1m_variant(&pkg_b, 13); // token 13 -> "B"

        let eng_a = load_local_model_engine(&pkg_a).unwrap();
        let rcpt_a =
            compute_model_identity_receipt(Some(&pkg_a), "tiny-ab", "tier0-cpu", None, None)
                .unwrap();
        let state = Arc::new(ServerState::new_state(
            "tiny-ab".to_string(),
            Some(pkg_a.clone()),
            ServeBackend::Tier0(Box::new(eng_a)),
            rcpt_a,
            ext::PdRuntimeTracker::disabled(),
        ));

        let out_a = state
            .generate_batched_or_single("SEC", &[], &Qwen4GenerateOptions::new(3, 0.0), 1)
            .unwrap()
            .text;
        assert!(
            out_a.contains('A'),
            "expected pkg_a to emit A, got {out_a:?}"
        );
        let plan_a_id = state.active_sd_load_plan().unwrap().plan_id;

        let sk_stage = SigningKey::from_bytes(&[0x41; 32]);
        let sk_act = SigningKey::from_bytes(&[0x42; 32]);
        let sk_rb = SigningKey::from_bytes(&[0x43; 32]);
        let now = 1_800_000_000_u64;
        state
            .quant_control
            .verifier
            .register_trusted_pubkey(
                QuantTicketDomain::Stage,
                "k-stg",
                "ed25519",
                sk_stage.verifying_key().to_bytes(),
            )
            .unwrap();
        state
            .quant_control
            .verifier
            .register_trusted_pubkey(
                QuantTicketDomain::Activate,
                "k-act",
                "ed25519",
                sk_act.verifying_key().to_bytes(),
            )
            .unwrap();
        state
            .quant_control
            .verifier
            .register_trusted_pubkey(
                QuantTicketDomain::Rollback,
                "k-rb",
                "ed25519",
                sk_rb.verifying_key().to_bytes(),
            )
            .unwrap();
        state
            .quant_control
            .verifier
            .set_clock_override_unix(Some(now));

        let graph = Digest::hash_domain("f12_2_graph", b"tiny-ab");
        let bind_a = Digest::hash_domain("f12_2_bind", b"pkg-a");
        let bind_b = Digest::hash_domain("f12_2_bind", b"pkg-b");
        let init_plan = Digest::hash_domain("f12_2_plan", b"plan-a");

        let mgr = state
            .quant_control
            .register_tenant_domain_with_package_dir(
                "tenant-real",
                QuantTenantArtifact {
                    artifact_id: "art-a".to_string(),
                    model_id: "tiny-ab".to_string(),
                    variant_id: "v0".to_string(),
                    format_label: "tv.sym_int4_v1".to_string(),
                    backend_label: "tier0-cpu".to_string(),
                    graph_id: graph,
                    binding_id: bind_a,
                    receipt_digest: Digest::hash_domain("rcpt", b"a"),
                    weights_bytes: 16 * 1024,
                    kv_bytes_per_token: 64,
                },
                init_plan,
                BadPageCircuitBreakerConfig::default(),
                Some(pkg_a.clone()),
            )
            .unwrap();
        state
            .quant_control
            .register_tenant_artifact_with_package_dir(
                "tenant-real",
                QuantTenantArtifact {
                    artifact_id: "art-b".to_string(),
                    model_id: "tiny-ab".to_string(),
                    variant_id: "v1".to_string(),
                    format_label: "tv.sym_int4_v1".to_string(),
                    backend_label: "tier0-cpu".to_string(),
                    graph_id: graph,
                    binding_id: bind_b,
                    receipt_digest: Digest::hash_domain("rcpt", b"b"),
                    weights_bytes: 16 * 1024,
                    kv_bytes_per_token: 64,
                },
                pkg_b.clone(),
            )
            .unwrap();

        let hdrs = &[
            ("X-Tensvode-Isolation-Domain", "tenant-real"),
            ("X-Tensvode-Role", "ops"),
        ];

        // 1. Stage `art-b` -> pre-opens pkg_b and sets staged_load_plan WITHOUT altering active_load_plan or active output!
        let stg_t = sign_quant_control_ticket(
            &sk_stage,
            QuantTicketDomain::Stage,
            "k-stg",
            "ops",
            "tenant-real",
            "art-b",
            "n-stg-1",
            now - 5,
            now + 300,
        );
        let (c_stg, b_stg) = call_once(
            &state,
            "POST",
            "/v1/quant/stages",
            hdrs,
            &format!(
                r#"{{"artifact_id":"art-b","active_bytes":16384,"staged_bytes":16384,"shared_bytes":0,"scratch_bytes":4096,"reserve_bytes":4096,"ceiling_bytes":1048576,"warmup_probe_ok":true,"ticket":{}}}"#,
                stg_t.to_json_string().unwrap()
            ),
        );
        assert_eq!(c_stg, 200, "{b_stg}");
        let tok = parse_json(&b_stg)
            .unwrap()
            .get("stage_token")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(state.active_sd_load_plan().unwrap().plan_id, plan_a_id);
        assert!(state.staged_sd_load_plan().is_some());
        assert_eq!(
            state
                .generate_batched_or_single("SEC", &[], &Qwen4GenerateOptions::new(3, 0.0), 2)
                .unwrap()
                .text,
            out_a
        );

        // 2. Negative control: tamper `pkg_b` on disk BEFORE activate -> activate MUST fail closed (422)
        //    AND leave BOTH control-plane `mgr.current_generation()` (0) and data-plane active weights untouched!
        let b_st_path = pkg_b.join("model.safetensors");
        let clean_b = std::fs::read(&b_st_path).unwrap();
        let mut bad_b = clean_b.clone();
        let b_last = bad_b.len() - 1;
        bad_b[b_last] ^= 0x3F;
        std::fs::write(&b_st_path, &bad_b).unwrap();

        let act_t_bad = sign_quant_control_ticket(
            &sk_act,
            QuantTicketDomain::Activate,
            "k-act",
            "ops",
            "tenant-real",
            &tok,
            "n-act-tampered",
            now - 5,
            now + 300,
        );
        let (c_act_bad, resp_act_bad) = call_once(
            &state,
            "POST",
            "/v1/quant/activate",
            hdrs,
            &format!(
                r#"{{"expected_generation":0,"stage_token":"{tok}","idempotency_key":"idem-bad-b","ticket":{}}}"#,
                act_t_bad.to_json_string().unwrap()
            ),
        );
        assert_eq!(c_act_bad, 422, "{resp_act_bad}");
        assert_eq!(
            mgr.current_generation(),
            0,
            "control-plane generation MUST NOT advance when data-plane candidate verification fails"
        );
        assert_eq!(state.active_sd_load_plan().unwrap().plan_id, plan_a_id);
        assert_eq!(
            state
                .generate_batched_or_single("SEC", &[], &Qwen4GenerateOptions::new(3, 0.0), 3)
                .unwrap()
                .text,
            out_a
        );
        std::fs::write(&b_st_path, &clean_b).unwrap();

        // 3. Clean activate -> control plane advances to gen 1 AND data plane switches to real `pkg_b` weights!
        let act_t_ok = sign_quant_control_ticket(
            &sk_act,
            QuantTicketDomain::Activate,
            "k-act",
            "ops",
            "tenant-real",
            &tok,
            "n-act-ok",
            now - 5,
            now + 300,
        );
        let (c_act_ok, resp_act_ok) = call_once(
            &state,
            "POST",
            "/v1/quant/activate",
            hdrs,
            &format!(
                r#"{{"expected_generation":0,"stage_token":"{tok}","idempotency_key":"idem-ok-b","ticket":{}}}"#,
                act_t_ok.to_json_string().unwrap()
            ),
        );
        assert_eq!(c_act_ok, 200, "{resp_act_ok}");
        assert_eq!(mgr.current_generation(), 1);
        let out_b = state
            .generate_batched_or_single("SEC", &[], &Qwen4GenerateOptions::new(3, 0.0), 4)
            .unwrap()
            .text;
        assert_ne!(out_b, out_a, "activated pkg_b MUST run real pkg_b weights");
        assert!(
            out_b.contains('B'),
            "expected pkg_b to emit B, got {out_b:?}"
        );
        assert_eq!(state.active_sd_load_plan().unwrap().source, "tv.hot_swap");
        assert!(state.staged_sd_load_plan().is_none());

        // 4. Negative control: tamper `pkg_a` on disk BEFORE rollback -> rollback MUST propagate error (422)
        //    instead of silently discarding it, keeping control plane at gen 1 and data plane on `pkg_b`!
        let a_st_path = pkg_a.join("model.safetensors");
        let clean_a = std::fs::read(&a_st_path).unwrap();
        let mut bad_a = clean_a.clone();
        let a_last = bad_a.len() - 1;
        bad_a[a_last] ^= 0x7A;
        std::fs::write(&a_st_path, &bad_a).unwrap();

        let rb_t_bad = sign_quant_control_ticket(
            &sk_rb,
            QuantTicketDomain::Rollback,
            "k-rb",
            "ops",
            "tenant-real",
            "gen:1",
            "n-rb-tampered",
            now - 5,
            now + 300,
        );
        let (c_rb_bad, resp_rb_bad) = call_once(
            &state,
            "POST",
            "/v1/quant/rollback",
            hdrs,
            &format!(
                r#"{{"expected_generation":1,"idempotency_key":"idem-rb-bad","ticket":{}}}"#,
                rb_t_bad.to_json_string().unwrap()
            ),
        );
        assert_eq!(c_rb_bad, 422, "{resp_rb_bad}");
        assert_eq!(mgr.current_generation(), 1);
        assert_eq!(
            state
                .generate_batched_or_single("SEC", &[], &Qwen4GenerateOptions::new(3, 0.0), 5)
                .unwrap()
                .text,
            out_b
        );
        std::fs::write(&a_st_path, &clean_a).unwrap();

        // 5. Clean rollback -> HTTP 200, control plane at gen 2, data plane restored to `pkg_a` + `tv.rollback`!
        let rb_t_ok = sign_quant_control_ticket(
            &sk_rb,
            QuantTicketDomain::Rollback,
            "k-rb",
            "ops",
            "tenant-real",
            "gen:1",
            "n-rb-ok",
            now - 5,
            now + 300,
        );
        let (c_rb_ok, resp_rb_ok) = call_once(
            &state,
            "POST",
            "/v1/quant/rollback",
            hdrs,
            &format!(
                r#"{{"expected_generation":1,"idempotency_key":"idem-rb-ok","ticket":{}}}"#,
                rb_t_ok.to_json_string().unwrap()
            ),
        );
        assert_eq!(c_rb_ok, 200, "{resp_rb_ok}");
        assert_eq!(mgr.current_generation(), 2);
        assert_eq!(
            state
                .generate_batched_or_single("SEC", &[], &Qwen4GenerateOptions::new(3, 0.0), 6)
                .unwrap()
                .text,
            out_a
        );
        assert_eq!(state.active_sd_load_plan().unwrap().source, "tv.rollback");

        let _ = std::fs::remove_dir_all(&root);
    }
}
