//! Read-only `/v1/components/plans` preview and idempotent `/v1/jobs` HTTP routes (`A3.10`, Spec Section 11.2).
//!
//! Delegates directly to `tensvode_engine_sdk::DiyActionEngine` so HTTP, CLI, and SDK share
//! byte-identical `semantic_digest`, readiness gating (`MetadataOnly` / unbound ops blocked),
//! and structured error locators.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use tensvode_core_error::CoreResult;
use tensvode_engine_sdk::{
    ArtifactReadiness, BackendTarget, DiyActionEngine, DiyActionKind, DiyActionPlan,
    DiyActionReceipt, DiyActionRequest,
};

use super::{
    JsonValue, ServerState, parse_json, write_http_response, write_json_error, write_json_string,
};

/// Bound concrete job executor callback producing a verified on-disk output artifact path
/// and optional rollback digest.
pub(super) type ComponentJobExecutor =
    Arc<dyn Fn(&DiyActionPlan) -> CoreResult<(PathBuf, Option<String>)> + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobStatus {
    Planned,
    Completed,
    Failed,
    Cancelled,
}

impl JobStatus {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    const fn submit_http_status(self) -> (u16, &'static str) {
        match self {
            Self::Planned | Self::Completed | Self::Cancelled => (202, "Accepted"),
            Self::Failed => (422, "Unprocessable Entity"),
        }
    }
}

#[derive(Clone, Debug)]
struct JobRecord {
    job_id: String,
    tenant: String,
    idempotency_key: String,
    execution_mode: &'static str,
    plan_id: String,
    semantic_digest: String,
    status: JobStatus,
    receipt: DiyActionReceipt,
}

impl JobRecord {
    fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push('{');
        out.push_str("\"idempotency_key\":");
        write_json_string(&mut out, &self.idempotency_key);
        out.push_str(",\"job_id\":");
        write_json_string(&mut out, &self.job_id);
        out.push_str(",\"mode\":");
        write_json_string(&mut out, self.execution_mode);
        out.push_str(",\"persistence\":\"in_memory_ephemeral\"");
        out.push_str(",\"plan_id\":");
        write_json_string(&mut out, &self.plan_id);
        out.push_str(",\"poll_url\":");
        write_json_string(&mut out, &format!("/v1/jobs/{}", self.job_id));
        out.push_str(",\"receipt\":");
        out.push_str(&self.receipt.to_canonical_json());
        out.push_str(",\"semantic_digest\":");
        write_json_string(&mut out, &self.semantic_digest);
        out.push_str(",\"status\":");
        write_json_string(&mut out, self.status.as_str());
        out.push_str(",\"tenant\":");
        write_json_string(&mut out, &self.tenant);
        out.push('}');
        out
    }
}

/// Thread-safe ephemeral in-memory idempotent job store owned by `ServerState`.
///
/// Job records and idempotency bindings live only in process memory for the lifetime of the
/// server process and are NOT persisted across restarts (`"persistence": "in_memory_ephemeral"`).
pub(super) struct ComponentJobStore {
    next_seq: AtomicU64,
    jobs: RwLock<BTreeMap<String, JobRecord>>,
    // (tenant, idempotency_key) -> (job_id, "<semantic_digest>|mode=<plan|execute>")
    idempotency_index: RwLock<BTreeMap<(String, String), (String, String)>>,
    executor: RwLock<Option<ComponentJobExecutor>>,
}

impl ComponentJobStore {
    pub(super) fn new() -> Self {
        Self {
            next_seq: AtomicU64::new(1),
            jobs: RwLock::new(BTreeMap::new()),
            idempotency_index: RwLock::new(BTreeMap::new()),
            executor: RwLock::new(None),
        }
    }

    #[cfg(test)]
    pub(super) fn set_executor(&self, exec: ComponentJobExecutor) {
        if let Ok(mut guard) = self.executor.write() {
            *guard = Some(exec);
        }
    }
}

/// Handles `/v1/components/plans` and `/v1/jobs[/{id}[/cancel]]`; returns `true` if handled.
pub(super) fn try_handle_component_route(
    method: &str,
    path: &str,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) -> bool {
    let clean_path = path.split('?').next().unwrap_or(path);
    match (method, clean_path) {
        ("POST", "/v1/components/plans") => {
            handle_component_plan_preview(body, stream);
            true
        }
        ("POST", "/v1/jobs") => {
            handle_submit_job(body, stream, state);
            true
        }
        ("GET", p) if p.starts_with("/v1/jobs/") => {
            let job_id = &p["/v1/jobs/".len()..];
            if !job_id.is_empty() && !job_id.contains('/') {
                handle_get_job(job_id, stream, state);
                return true;
            }
            false
        }
        ("POST", p) if p.starts_with("/v1/jobs/") && p.ends_with("/cancel") => {
            let inner = &p["/v1/jobs/".len()..p.len() - "/cancel".len()];
            if !inner.is_empty() && !inner.contains('/') {
                handle_cancel_job(inner, stream, state);
                return true;
            }
            false
        }
        _ => false,
    }
}

fn parse_diy_request_from_json(root: &JsonValue) -> Result<DiyActionRequest, String> {
    let request_id = root
        .get("request_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("http-plan-req")
        .to_string();
    let actor = root
        .get("actor")
        .and_then(JsonValue::as_str)
        .unwrap_or("http-client")
        .to_string();
    let tenant = root
        .get("tenant")
        .and_then(JsonValue::as_str)
        .unwrap_or("default")
        .to_string();
    let parent_path = root
        .get("parent_path")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let parent_digest = root
        .get("parent_digest")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let readiness = match root
        .get("readiness")
        .and_then(JsonValue::as_str)
        .unwrap_or("Executable")
    {
        "MetadataOnly" | "metadata_only" => ArtifactReadiness::MetadataOnly,
        "TensorsBound" | "tensors_bound" => ArtifactReadiness::TensorsBound,
        "Executable" | "executable" => ArtifactReadiness::Executable,
        "Validated" | "validated" => ArtifactReadiness::Validated,
        other => return Err(format!("unknown readiness value `{other}`")),
    };
    let unbound_ops = extract_str_vec(root.get("unbound_ops"));
    let missing_artifacts = extract_str_vec(root.get("missing_artifacts"));
    let parent_bytes = root
        .get("parent_bytes")
        .and_then(JsonValue::as_usize)
        .unwrap_or(0) as u64;
    let device_target = match root
        .get("device_target")
        .and_then(JsonValue::as_str)
        .unwrap_or("cpu")
    {
        "auto" => BackendTarget::Auto,
        "cpu" => BackendTarget::Cpu,
        "metal" => BackendTarget::Metal,
        "cuda" | "cuda-tp1" => BackendTarget::Cuda { tp: 1 },
        other => return Err(format!("unsupported device_target `{other}`")),
    };
    let data_domain = root
        .get("data_domain")
        .and_then(JsonValue::as_str)
        .unwrap_or("calibration")
        .to_string();
    let cost_cap_millis = root
        .get("cost_cap_millis")
        .and_then(JsonValue::as_usize)
        .unwrap_or(0) as u64;
    let expected_generation = root
        .get("expected_generation")
        .and_then(JsonValue::as_usize)
        .map(|g| g as u64);

    let act = root.get("action").unwrap_or(root);
    let kind_str = act
        .get("kind")
        .and_then(JsonValue::as_str)
        .unwrap_or("inspect");
    let kind = match kind_str {
        "inspect" => DiyActionKind::Inspect,
        "component.profile" => DiyActionKind::Profile {
            split_path: act
                .get("split_path")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            domains: extract_str_vec(act.get("domains")),
        },
        "component.select" => DiyActionKind::Select {
            e_original: act
                .get("e_original")
                .and_then(JsonValue::as_usize)
                .unwrap_or(0),
            target_experts: act
                .get("target_experts")
                .and_then(JsonValue::as_usize)
                .unwrap_or(0),
            top_k: act.get("top_k").and_then(JsonValue::as_usize).unwrap_or(0),
            protected_ids: extract_usize_vec(act.get("protected_ids")),
            seed: act.get("seed").and_then(JsonValue::as_usize).unwrap_or(42) as u64,
        },
        "component.extract" => DiyActionKind::Extract {
            cut_id: act
                .get("cut_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            target_layers: extract_usize_vec(act.get("target_layers")),
            standalone: act
                .get("standalone")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true),
        },
        "component.materialize" => DiyActionKind::Materialize {
            output_format: act
                .get("output_format")
                .and_then(JsonValue::as_str)
                .unwrap_or("gguf_v3")
                .to_string(),
            include_inverse: act
                .get("include_inverse")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true),
        },
        "compose.apply" => DiyActionKind::ApplyEdits {
            edit_ops: extract_str_vec(act.get("edit_ops")),
        },
        "compose.undo" => DiyActionKind::UndoEdits {
            inverse_digest: act
                .get("inverse_digest")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
        },
        "compose.verify" => DiyActionKind::VerifyBundle {
            isolate_parent: act
                .get("isolate_parent")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true),
        },
        "compose.compare" => DiyActionKind::Compare {
            reference_path: act
                .get("reference_path")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            candidate_path: act
                .get("candidate_path")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            fixture_mode: act
                .get("fixture_mode")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
        },
        other => return Err(format!("unsupported action kind `{other}`")),
    };

    Ok(DiyActionRequest {
        request_id,
        actor,
        tenant,
        parent_path,
        parent_digest,
        readiness,
        unbound_ops,
        missing_artifacts,
        parent_bytes,
        device_target,
        data_domain,
        cost_cap_millis,
        expected_generation,
        kind,
    })
}

fn extract_str_vec(val: Option<&JsonValue>) -> Vec<String> {
    val.and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn extract_usize_vec(val: Option<&JsonValue>) -> Vec<usize> {
    val.and_then(JsonValue::as_array)
        .map(|arr| arr.iter().filter_map(JsonValue::as_usize).collect())
        .unwrap_or_default()
}

fn handle_component_plan_preview(body: &[u8], stream: &mut TcpStream) {
    let Ok(text) = std::str::from_utf8(body) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "UTF-8 JSON body required",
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
    let req = match parse_diy_request_from_json(&parsed) {
        Ok(r) => r,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let plan: DiyActionPlan = DiyActionEngine::plan(req);
    let json = plan.to_canonical_json();
    write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
}

fn handle_submit_job(body: &[u8], stream: &mut TcpStream, state: &ServerState) {
    let Ok(text) = std::str::from_utf8(body) else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "UTF-8 JSON body required",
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
    let Some(idem_key) = parsed
        .get("idempotency_key")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "missing required non-empty `idempotency_key`",
            "invalid_request_error",
        );
        return;
    };

    let plan_src = parsed.get("plan").unwrap_or(&parsed);
    let is_plan_only = match parse_job_execution_mode(&parsed, plan_src) {
        Ok(flag) => flag,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let execution_mode = if is_plan_only { "plan" } else { "execute" };
    let req = match parse_diy_request_from_json(plan_src) {
        Ok(r) => r,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let plan = DiyActionEngine::plan(req);
    if let Err(err) = DiyActionEngine::validate(&plan) {
        write_diy_error_response(stream, &err);
        return;
    }

    let tenant = plan.request.tenant.clone();
    let idx_key = (tenant.clone(), idem_key.to_string());
    let idempotency_digest = format!("{}|mode={execution_mode}", plan.semantic_digest);
    let mut idem_guard = match state.component_jobs.idempotency_index.write() {
        Ok(g) => g,
        Err(_) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                "job idempotency store poisoned",
                "server_error",
            );
            return;
        }
    };
    if let Some((existing_id, existing_digest)) = idem_guard.get(&idx_key) {
        if existing_digest != &idempotency_digest {
            let mut err_msg = String::new();
            let _ = write!(
                err_msg,
                "idempotency_key `{idem_key}` already bound to `{existing_digest}`, got `{idempotency_digest}` (plan/execute mode and semantic_digest must match)"
            );
            write_json_error(stream, 409, "Conflict", &err_msg, "idempotency_conflict");
            return;
        }
        let jobs_guard = match state.component_jobs.jobs.read() {
            Ok(g) => g,
            Err(_) => {
                write_json_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "job store poisoned",
                    "server_error",
                );
                return;
            }
        };
        if let Some(rec) = jobs_guard.get(existing_id) {
            let (code, reason) = rec.status.submit_http_status();
            let json = rec.to_canonical_json();
            write_http_response(stream, code, reason, "application/json", json.as_bytes());
            return;
        }
    }

    let bound_executor = state
        .component_jobs
        .executor
        .read()
        .ok()
        .and_then(|g| g.clone());

    if !is_plan_only {
        // Validate parent_path exists and is readable BEFORE accepting/running any job.
        if let Err(err) = DiyActionEngine::validate_parent_path_readable(&plan) {
            write_diy_error_response(stream, &err);
            return;
        }
        // Reject executable artifact actions when no concrete executor is bound (never fake `completed`).
        if bound_executor.is_none() && plan.request.kind.requires_executable_artifact() {
            let msg = format!(
                "no concrete job executor bound for action `{}`; pass mode=\"plan\" for a read-only planned preview",
                plan.request.kind.name()
            );
            write_json_error(stream, 501, "Not Implemented", &msg, "executor_unbound");
            return;
        }
    }

    let seq = state
        .component_jobs
        .next_seq
        .fetch_add(1, Ordering::Relaxed);
    let job_id = format!("job-{seq}-{}", &plan.semantic_digest[..8]);

    let (status, receipt) = if is_plan_only {
        match DiyActionEngine::planned_receipt(&plan) {
            Ok(r) => (JobStatus::Planned, r),
            Err(err) => {
                write_diy_error_response(stream, &err);
                return;
            }
        }
    } else if let Some(exec) = bound_executor {
        match DiyActionEngine::execute_with_verified_artifact(&plan, |p| exec(p)) {
            Ok(r) => (JobStatus::Completed, r),
            Err(err) => {
                let failed = DiyActionEngine::failed_receipt(&plan, *err);
                (JobStatus::Failed, failed)
            }
        }
    } else {
        // Non-artifact metadata/planning action (`inspect`, `component.select`) with no bound
        // executor: persist as `"planned"` (never `"completed"`, never synthetic output_digest).
        match DiyActionEngine::planned_receipt(&plan) {
            Ok(r) => (JobStatus::Planned, r),
            Err(err) => {
                write_diy_error_response(stream, &err);
                return;
            }
        }
    };

    let (http_code, http_reason) = status.submit_http_status();
    let rec = JobRecord {
        job_id: job_id.clone(),
        tenant,
        idempotency_key: idem_key.to_string(),
        execution_mode,
        plan_id: plan.plan_id,
        semantic_digest: plan.semantic_digest,
        status,
        receipt,
    };
    let json = rec.to_canonical_json();
    if let Ok(mut jobs_guard) = state.component_jobs.jobs.write() {
        jobs_guard.insert(job_id.clone(), rec);
        idem_guard.insert(idx_key, (job_id, idempotency_digest));
    }
    write_http_response(
        stream,
        http_code,
        http_reason,
        "application/json",
        json.as_bytes(),
    );
}

fn parse_job_execution_mode(outer: &JsonValue, inner: &JsonValue) -> Result<bool, String> {
    for obj in [outer, inner] {
        if let Some(mode_val) = obj.get("mode") {
            let Some(m) = mode_val.as_str() else {
                return Err("`mode` must be a string (`plan`, `preview`, or `execute`)".to_string());
            };
            if !(m.eq_ignore_ascii_case("plan")
                || m.eq_ignore_ascii_case("preview")
                || m.eq_ignore_ascii_case("execute"))
            {
                return Err(format!(
                    "unsupported `mode` value `{m}` (expected `plan`, `preview`, or `execute`)"
                ));
            }
        }
    }
    Ok(is_plan_only_request(outer) || is_plan_only_request(inner))
}

fn is_plan_only_request(obj: &JsonValue) -> bool {
    obj.get("mode")
        .and_then(JsonValue::as_str)
        .is_some_and(|m| m.eq_ignore_ascii_case("plan") || m.eq_ignore_ascii_case("preview"))
        || obj
            .get("plan_only")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false)
        || obj
            .get("dry_run")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false)
}

fn write_diy_error_response(stream: &mut TcpStream, err: &tensvode_engine_sdk::DiyActionError) {
    let status = err.http_status();
    let reason = match status {
        403 => "Forbidden",
        409 => "Conflict",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        503 => "Service Unavailable",
        _ => "Bad Request",
    };
    let err_json = err.to_canonical_json();
    write_http_response(
        stream,
        status,
        reason,
        "application/json",
        err_json.as_bytes(),
    );
}

fn handle_get_job(job_id: &str, stream: &mut TcpStream, state: &ServerState) {
    let Ok(guard) = state.component_jobs.jobs.read() else {
        write_json_error(
            stream,
            500,
            "Internal Server Error",
            "job store poisoned",
            "server_error",
        );
        return;
    };
    match guard.get(job_id) {
        Some(rec) => {
            let json = rec.to_canonical_json();
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
        }
        None => write_json_error(
            stream,
            404,
            "Not Found",
            "job_id not found in ephemeral in-memory job store (jobs do not persist across server restarts)",
            "not_found",
        ),
    }
}

fn handle_cancel_job(job_id: &str, stream: &mut TcpStream, state: &ServerState) {
    let Ok(mut guard) = state.component_jobs.jobs.write() else {
        write_json_error(
            stream,
            500,
            "Internal Server Error",
            "job store poisoned",
            "server_error",
        );
        return;
    };
    match guard.get_mut(job_id) {
        Some(rec) => {
            if rec.status.is_terminal() || rec.receipt.is_terminal() {
                let msg = format!(
                    "cannot cancel job `{job_id}` in terminal state `{}`",
                    rec.status.as_str()
                );
                write_json_error(stream, 409, "Conflict", &msg, "job_state_conflict");
                return;
            }
            if let Err(err) = rec.receipt.try_cancel(job_id) {
                write_json_error(stream, 409, "Conflict", &err.reason, "job_state_conflict");
                return;
            }
            rec.status = JobStatus::Cancelled;
            let json = rec.to_canonical_json();
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
        }
        None => write_json_error(
            stream,
            404,
            "Not Found",
            "job_id not found in ephemeral in-memory job store (jobs do not persist across server restarts)",
            "not_found",
        ),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tv12_http_tests {
    use super::*;
    use std::fs;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use tensvode_engine_sdk::{compute_model_identity_receipt, create_tier0_engine};
    use tensvode_model_ir::sha256_hex;

    use crate::openai_serve::{ServeBackend, ext, serve_on_listener};

    fn make_state() -> Arc<ServerState> {
        let receipt = compute_model_identity_receipt(
            None,
            "tier0-tv12",
            "tier0-cpu",
            None,
            Some("tv12-test"),
        )
        .unwrap();
        Arc::new(ServerState::new_state(
            "tier0-tv12".to_string(),
            None,
            ServeBackend::Tier0(Box::new(create_tier0_engine())),
            receipt,
            ext::PdRuntimeTracker::disabled(),
        ))
    }

    fn http_call(state: &Arc<ServerState>, method: &str, path: &str, body: &str) -> (u16, String) {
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
    fn tv12_nonexistent_parent_unbound_executor_real_artifact_and_immutable_terminal_states() {
        let base = std::env::temp_dir().join(format!("tv12_http_jobs_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let work_dir = base.join("work");
        fs::create_dir_all(&work_dir).unwrap();
        let parent_file = base.join("parent_model.gguf");
        fs::write(&parent_file, b"PARENT_GGUF_BYTES_V1").unwrap();
        let missing_parent = base.join("nonexistent_parent.gguf");

        let state = make_state();

        // 1. Nonexistent parent_path -> rejected (HTTP 422), work dir remains empty, never `completed`.
        let missing_job = format!(
            r#"{{"idempotency_key":"tv12-missing","plan":{{"tenant":"t1","parent_path":"{}","parent_digest":"{}","readiness":"Executable","data_domain":"calibration","action":{{"kind":"component.materialize","output_format":"gguf_v3","include_inverse":true}}}}}}"#,
            missing_parent.display(),
            "a".repeat(64)
        );
        let (st_missing, body_missing) = http_call(&state, "POST", "/v1/jobs", &missing_job);
        assert_eq!(
            st_missing, 422,
            "expected 422 for missing parent: {body_missing}"
        );
        assert!(!body_missing.contains("\"completed\""));
        assert_eq!(fs::read_dir(&work_dir).unwrap().count(), 0);

        // 2. Existing parent_path with NO bound executor -> rejected (HTTP 501), never `completed`.
        let unbound_job = format!(
            r#"{{"idempotency_key":"tv12-unbound","plan":{{"tenant":"t1","parent_path":"{}","parent_digest":"{}","readiness":"Executable","data_domain":"calibration","action":{{"kind":"component.materialize","output_format":"gguf_v3","include_inverse":true}}}}}}"#,
            parent_file.display(),
            "a".repeat(64)
        );
        let (st_unbound, body_unbound) = http_call(&state, "POST", "/v1/jobs", &unbound_job);
        assert_eq!(
            st_unbound, 501,
            "expected 501 for unbound executor: {body_unbound}"
        );
        assert!(!body_unbound.contains("\"completed\""));

        // 3. Explicit plan-only preview request -> HTTP 202 with status `"planned"` and null digest;
        //    non-terminal `"planned"` CAN transition to `"cancelled"`, and second cancel returns 409!
        let preview_job = format!(
            r#"{{"idempotency_key":"tv12-plan-only","mode":"plan","plan":{{"tenant":"t1","parent_path":"{}","parent_digest":"{}","readiness":"Executable","data_domain":"calibration","action":{{"kind":"component.materialize","output_format":"gguf_v3","include_inverse":true}}}}}}"#,
            missing_parent.display(),
            "a".repeat(64)
        );
        let (st_prev, body_prev) = http_call(&state, "POST", "/v1/jobs", &preview_job);
        assert_eq!(st_prev, 202, "expected 202 for plan preview: {body_prev}");
        let prev_json = parse_json(&body_prev).unwrap();
        assert_eq!(
            prev_json.get("status").and_then(JsonValue::as_str),
            Some("planned")
        );
        assert_eq!(
            prev_json
                .get("receipt")
                .and_then(|r| r.get("output_digest")),
            Some(&JsonValue::Null)
        );
        let prev_id = prev_json
            .get("job_id")
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string();
        let (st_c1, body_c1) = http_call(&state, "POST", &format!("/v1/jobs/{prev_id}/cancel"), "");
        assert_eq!(
            st_c1, 200,
            "cancelling planned job should succeed: {body_c1}"
        );
        assert!(body_c1.contains("\"status\":\"cancelled\""));
        let (st_c2, _) = http_call(&state, "POST", &format!("/v1/jobs/{prev_id}/cancel"), "");
        assert_eq!(
            st_c2, 409,
            "cancelling already-cancelled job must return 409"
        );

        // 4. Bind a real executor writing concrete bytes to disk -> `completed` with REAL SHA-256!
        let out_artifact = work_dir.join("child_materialized.gguf");
        let artifact_bytes = b"TV12_CONCRETE_ON_DISK_ARTIFACT_CONTENT_9876543210";
        let expected_sha = sha256_hex(artifact_bytes);
        let out_for_exec = out_artifact.clone();
        state.component_jobs.set_executor(Arc::new(move |plan| {
            fs::write(&out_for_exec, artifact_bytes)
                .map_err(|e| tensvode_core_error::CoreError::IoError(e.to_string()))?;
            Ok((
                out_for_exec.clone(),
                Some(plan.request.parent_digest.clone()),
            ))
        }));

        let real_job = format!(
            r#"{{"idempotency_key":"tv12-real-exec","plan":{{"tenant":"t1","parent_path":"{}","parent_digest":"{}","readiness":"Executable","data_domain":"calibration","action":{{"kind":"component.materialize","output_format":"gguf_v3","include_inverse":true}}}}}}"#,
            parent_file.display(),
            "b".repeat(64)
        );
        let (st_real, body_real) = http_call(&state, "POST", "/v1/jobs", &real_job);
        assert_eq!(st_real, 202, "real executor job failed: {body_real}");
        let real_json = parse_json(&body_real).unwrap();
        let real_id = real_json
            .get("job_id")
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string();
        assert_eq!(
            real_json.get("status").and_then(JsonValue::as_str),
            Some("completed")
        );
        assert_eq!(
            real_json
                .get("receipt")
                .and_then(|r| r.get("output_digest"))
                .and_then(JsonValue::as_str),
            Some(expected_sha.as_str()),
            "output_digest must match REAL on-disk file SHA-256"
        );
        assert!(out_artifact.is_file());

        // 5. Cancelling a `completed` job MUST return HTTP 409 and state MUST remain `completed`!
        let (st_cancel_done, body_cancel_done) =
            http_call(&state, "POST", &format!("/v1/jobs/{real_id}/cancel"), "");
        assert_eq!(
            st_cancel_done, 409,
            "cancelling completed job must return 409: {body_cancel_done}"
        );
        let (st_poll, body_poll) = http_call(&state, "GET", &format!("/v1/jobs/{real_id}"), "");
        assert_eq!(st_poll, 200);
        let poll_json = parse_json(&body_poll).unwrap();
        assert_eq!(
            poll_json.get("status").and_then(JsonValue::as_str),
            Some("completed")
        );
        assert_eq!(
            poll_json
                .get("receipt")
                .and_then(|r| r.get("status"))
                .and_then(JsonValue::as_str),
            Some("completed")
        );
        assert_eq!(
            poll_json
                .get("receipt")
                .and_then(|r| r.get("output_digest"))
                .and_then(JsonValue::as_str),
            Some(expected_sha.as_str())
        );

        // 6. Bound executor returning a nonexistent output path -> transitions to terminal `failed`
        //    (never `completed`), and cancelling `failed` returns HTTP 409!
        let missing_out = work_dir.join("never_written.gguf");
        state
            .component_jobs
            .set_executor(Arc::new(move |_plan| Ok((missing_out.clone(), None))));
        let fail_job = format!(
            r#"{{"idempotency_key":"tv12-empty-out","plan":{{"tenant":"t1","parent_path":"{}","parent_digest":"{}","readiness":"Executable","data_domain":"calibration","action":{{"kind":"component.materialize","output_format":"gguf_v3","include_inverse":false}}}}}}"#,
            parent_file.display(),
            "c".repeat(64)
        );
        let (st_fail, body_fail) = http_call(&state, "POST", "/v1/jobs", &fail_job);
        assert_eq!(
            st_fail, 422,
            "missing artifact output must fail: {body_fail}"
        );
        let fail_json = parse_json(&body_fail).unwrap();
        assert_eq!(
            fail_json.get("status").and_then(JsonValue::as_str),
            Some("failed")
        );
        let fail_id = fail_json
            .get("job_id")
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string();
        let (st_cancel_fail, _) =
            http_call(&state, "POST", &format!("/v1/jobs/{fail_id}/cancel"), "");
        assert_eq!(st_cancel_fail, 409);
        let (st_poll_fail, body_poll_fail) =
            http_call(&state, "GET", &format!("/v1/jobs/{fail_id}"), "");
        assert_eq!(st_poll_fail, 200);
        assert!(body_poll_fail.contains("\"status\":\"failed\""));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn tv12_idempotency_binds_plan_vs_execute_mode_and_ephemeral_persistence_scope() {
        let base = std::env::temp_dir().join(format!("tv12_mode_idem_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let parent_file = base.join("readable.gguf");
        let raw_parent = b"TV12_MODE_IDEM_PARENT_V1";
        fs::write(&parent_file, raw_parent).unwrap();
        let parent_sha = sha256_hex(raw_parent);
        let plan_json = format!(
            r#"{{"tenant":"default","parent_path":"{}","parent_digest":"{parent_sha}","parent_bytes":{},"readiness":"Executable","data_domain":"calibration","action":{{"kind":"component.materialize","output_format":"gguf_v3","include_inverse":true}}}}"#,
            parent_file.display(),
            raw_parent.len()
        );

        let state = make_state();

        // 1. Submit mode="plan" with idempotency_key="k1" -> 202 planned + explicit ephemeral persistence.
        let plan_body = format!(r#"{{"idempotency_key":"k1","mode":"plan","plan":{plan_json}}}"#);
        let (st_p1, body_p1) = http_call(&state, "POST", "/v1/jobs", &plan_body);
        assert_eq!(st_p1, 202, "expected 202 for plan: {body_p1}");
        let j_p1 = parse_json(&body_p1).unwrap();
        assert_eq!(
            j_p1.get("status").and_then(JsonValue::as_str),
            Some("planned")
        );
        assert_eq!(j_p1.get("mode").and_then(JsonValue::as_str), Some("plan"));
        assert_eq!(
            j_p1.get("persistence").and_then(JsonValue::as_str),
            Some("in_memory_ephemeral")
        );
        let plan_job_id = j_p1
            .get("job_id")
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string();

        // 2. Repeating mode="plan" with idempotency_key="k1" MUST replay idempotently.
        let (st_p2, body_p2) = http_call(&state, "POST", "/v1/jobs", &plan_body);
        assert_eq!(st_p2, 202, "expected idempotent 202 replay: {body_p2}");
        assert_eq!(
            body_p1, body_p2,
            "identical plan replay must return exact same record"
        );

        // 3. Switching from mode="plan" to explicit mode="execute" with idempotency_key="k1"
        //    MUST return 409 Conflict (`idempotency_conflict`) instead of replaying `planned`.
        let exec_explicit =
            format!(r#"{{"idempotency_key":"k1","mode":"execute","plan":{plan_json}}}"#);
        let (st_c1, body_c1) = http_call(&state, "POST", "/v1/jobs", &exec_explicit);
        assert_eq!(
            st_c1, 409,
            "switching plan -> explicit execute with same key must return 409: {body_c1}"
        );
        assert!(
            body_c1.contains("\"idempotency_conflict\""),
            "got: {body_c1}"
        );
        assert!(!body_c1.contains(&plan_job_id));

        // 4. Switching from mode="plan" to default execute (omitted mode) with idempotency_key="k1"
        //    MUST also return 409 Conflict (`idempotency_conflict`).
        let exec_default = format!(r#"{{"idempotency_key":"k1","plan":{plan_json}}}"#);
        let (st_c2, body_c2) = http_call(&state, "POST", "/v1/jobs", &exec_default);
        assert_eq!(
            st_c2, 409,
            "switching plan -> default execute with same key must return 409: {body_c2}"
        );
        assert!(
            body_c2.contains("\"idempotency_conflict\""),
            "got: {body_c2}"
        );

        // 5. Reverse direction: mode="execute" (bound executor) with idempotency_key="k2"
        //    completes, replays idempotently on execute, and conflicts (409) when switched to plan.
        let out_file = base.join("materialized_k2.gguf");
        let out_bytes = b"TV12_K2_MATERIALIZED_BYTES";
        let out_for_exec = out_file.clone();
        state.component_jobs.set_executor(Arc::new(move |plan| {
            fs::write(&out_for_exec, out_bytes)
                .map_err(|e| tensvode_core_error::CoreError::IoError(e.to_string()))?;
            Ok((
                out_for_exec.clone(),
                Some(plan.request.parent_digest.clone()),
            ))
        }));
        let k2_exec = format!(r#"{{"idempotency_key":"k2","mode":"execute","plan":{plan_json}}}"#);
        let (st_e1, body_e1) = http_call(&state, "POST", "/v1/jobs", &k2_exec);
        assert_eq!(st_e1, 202, "execute k2 failed: {body_e1}");
        let j_e1 = parse_json(&body_e1).unwrap();
        assert_eq!(
            j_e1.get("status").and_then(JsonValue::as_str),
            Some("completed")
        );
        assert_eq!(
            j_e1.get("mode").and_then(JsonValue::as_str),
            Some("execute")
        );
        assert_eq!(
            j_e1.get("persistence").and_then(JsonValue::as_str),
            Some("in_memory_ephemeral")
        );
        let (st_e2, body_e2) = http_call(&state, "POST", "/v1/jobs", &k2_exec);
        assert_eq!(st_e2, 202);
        assert_eq!(body_e1, body_e2);

        let k2_plan = format!(r#"{{"idempotency_key":"k2","mode":"plan","plan":{plan_json}}}"#);
        let (st_c3, body_c3) = http_call(&state, "POST", "/v1/jobs", &k2_plan);
        assert_eq!(
            st_c3, 409,
            "switching execute -> plan with same key must return 409: {body_c3}"
        );
        assert!(
            body_c3.contains("\"idempotency_conflict\""),
            "got: {body_c3}"
        );

        // 6. Simulated restart (fresh in-memory ServerState) -> 404 explicitly states ephemeral scope.
        let restarted = make_state();
        let (st_404_get, body_404_get) =
            http_call(&restarted, "GET", &format!("/v1/jobs/{plan_job_id}"), "");
        assert_eq!(st_404_get, 404);
        assert!(
            body_404_get.contains("ephemeral in-memory"),
            "404 GET must explain ephemeral in-memory store scope: {body_404_get}"
        );
        let (st_404_cancel, body_404_cancel) = http_call(
            &restarted,
            "POST",
            &format!("/v1/jobs/{plan_job_id}/cancel"),
            "",
        );
        assert_eq!(st_404_cancel, 404);
        assert!(
            body_404_cancel.contains("ephemeral in-memory"),
            "404 cancel must explain ephemeral in-memory store scope: {body_404_cancel}"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
