//! Read-only `/v1/components/plans` preview and idempotent `/v1/jobs` HTTP routes (`A3.10`, Spec §11.2).
//!
//! Delegates directly to `tensvode_engine_sdk::DiyActionEngine` so HTTP, CLI, and SDK share
//! byte-identical `semantic_digest`, readiness gating (`MetadataOnly` / unbound ops blocked),
//! and structured error locators.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_engine_sdk::{
    ArtifactReadiness, BackendTarget, DiyActionEngine, DiyActionKind, DiyActionPlan,
    DiyActionReceipt, DiyActionRequest, DiyErrorCode,
};
use tensvode_model_ir::sha256_hex;

use super::{
    JsonValue, ServerState, parse_json, write_http_response, write_json_error, write_json_string,
};

#[derive(Clone, Debug)]
struct JobRecord {
    job_id: String,
    tenant: String,
    idempotency_key: String,
    plan_id: String,
    semantic_digest: String,
    status: String,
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
        out.push_str(",\"plan_id\":");
        write_json_string(&mut out, &self.plan_id);
        out.push_str(",\"poll_url\":");
        write_json_string(&mut out, &format!("/v1/jobs/{}", self.job_id));
        out.push_str(",\"receipt\":");
        out.push_str(&self.receipt.to_canonical_json());
        out.push_str(",\"semantic_digest\":");
        write_json_string(&mut out, &self.semantic_digest);
        out.push_str(",\"status\":");
        write_json_string(&mut out, &self.status);
        out.push_str(",\"tenant\":");
        write_json_string(&mut out, &self.tenant);
        out.push('}');
        out
    }
}

/// Thread-safe idempotent job store owned by `ServerState`.
pub(super) struct ComponentJobStore {
    next_seq: AtomicU64,
    jobs: RwLock<BTreeMap<String, JobRecord>>,
    idempotency_index: RwLock<BTreeMap<(String, String), (String, String)>>, // (tenant, key) -> (job_id, digest)
}

impl ComponentJobStore {
    pub(super) fn new() -> Self {
        Self {
            next_seq: AtomicU64::new(1),
            jobs: RwLock::new(BTreeMap::new()),
            idempotency_index: RwLock::new(BTreeMap::new()),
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
    let req = match parse_diy_request_from_json(plan_src) {
        Ok(r) => r,
        Err(e) => {
            write_json_error(stream, 400, "Bad Request", &e, "invalid_request_error");
            return;
        }
    };
    let plan = DiyActionEngine::plan(req);
    if let Err(err) = DiyActionEngine::validate(&plan) {
        let status = err.http_status();
        let reason = match status {
            403 => "Forbidden",
            409 => "Conflict",
            422 => "Unprocessable Entity",
            429 => "Too Many Requests",
            _ => "Bad Request",
        };
        let err_json = err.to_canonical_json();
        write_http_response(stream, status, reason, "application/json", err_json.as_bytes());
        return;
    }

    let tenant = plan.request.tenant.clone();
    let idx_key = (tenant.clone(), idem_key.to_string());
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
        if existing_digest != &plan.semantic_digest {
            let mut err_msg = String::new();
            let _ = write!(
                err_msg,
                "idempotency_key `{idem_key}` already bound to digest `{existing_digest}`, got `{}`",
                plan.semantic_digest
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
            let json = rec.to_canonical_json();
            write_http_response(stream, 202, "Accepted", "application/json", json.as_bytes());
            return;
        }
    }

    let seq = state.component_jobs.next_seq.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("job-{seq}-{}", &plan.semantic_digest[..8]);
    let receipt = match DiyActionEngine::execute_with(&plan, |p| {
        let out_digest = sha256_hex(format!("job:{job_id}:{}", p.semantic_digest).as_bytes());
        Ok((out_digest, Some(p.request.parent_digest.clone())))
    }) {
        Ok(r) => r,
        Err(e) => {
            let status = if e.code == DiyErrorCode::ReadinessBlocked {
                422
            } else {
                e.http_status()
            };
            let err_json = e.to_canonical_json();
            write_http_response(
                stream,
                status,
                "Unprocessable Entity",
                "application/json",
                err_json.as_bytes(),
            );
            return;
        }
    };

    let rec = JobRecord {
        job_id: job_id.clone(),
        tenant,
        idempotency_key: idem_key.to_string(),
        plan_id: plan.plan_id,
        semantic_digest: plan.semantic_digest.clone(),
        status: "completed".to_string(),
        receipt,
    };
    let json = rec.to_canonical_json();
    if let Ok(mut jobs_guard) = state.component_jobs.jobs.write() {
        jobs_guard.insert(job_id.clone(), rec);
        idem_guard.insert(idx_key, (job_id, plan.semantic_digest));
    }
    write_http_response(stream, 202, "Accepted", "application/json", json.as_bytes());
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
        None => write_json_error(stream, 404, "Not Found", "job_id not found", "not_found"),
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
            rec.status = "cancelled".to_string();
            rec.receipt.status = "cancelled".to_string();
            let json = rec.to_canonical_json();
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
        }
        None => write_json_error(stream, 404, "Not Found", "job_id not found", "not_found"),
    }
}
