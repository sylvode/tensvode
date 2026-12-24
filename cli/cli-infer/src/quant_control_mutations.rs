//! Ticketed `/v1/quant/{stages,activate,rollback}` mutation handlers and cross-tenant
//! anti-enumeration `GET /v1/quant/jobs/{id}` handler extracted from `quant_control_http.rs`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::Arc;

use tensvode_core_error::QuantErrorCode;
use tensvode_quant_ir::{CanonicalEncoder, Digest, PinnedQuantSnapshot, validate_no_host_path};

use crate::openai_serve::{
    JsonValue, ServerState, write_http_response, write_json_error, write_json_string,
};
use crate::quant_control_verifier::{
    QuantControlTicket, QuantTicketDomain, reject_host_paths_in_json, scrub_sensitive_text,
};

use super::{
    IdempotentResponse, StagedQuantCandidate, check_header_ops_role, parse_json_body,
    resolve_caller_domain, write_core_quant_error, write_opt_str, write_quant_error,
};

/// Group 3 / Route 3: `POST /v1/quant/stages`
pub(super) fn handle_stages(
    headers: &HashMap<String, String>,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) {
    if let Err((st, msg)) = check_header_ops_role(headers) {
        write_quant_error(
            stream,
            st,
            QuantErrorCode::MerkleVerifyFailed,
            "quant_auth_error",
            &msg,
        );
        return;
    }
    let Some(root) = parse_json_body(body, stream) else {
        return;
    };
    if let Err(err) = reject_host_paths_in_json(&root, true, None) {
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
    let Some(ticket_val) = root.get("ticket") else {
        write_quant_error(
            stream,
            403,
            QuantErrorCode::MerkleVerifyFailed,
            "quant_auth_error",
            "missing required stage-domain Ed25519 `ticket`",
        );
        return;
    };
    let ticket = match QuantControlTicket::from_json_value(ticket_val) {
        Ok(t) => t,
        Err(err) => {
            write_core_quant_error(stream, &err, true);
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
            "missing required `artifact_id`",
        );
        return;
    };
    let plan_id_str = root
        .get("plan_id")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // Enforce stage-domain Ed25519 ticket + ops role + expiration + single-use nonce replay guard.
    if let Err(err) = state.quant_control.verifier.verify_and_consume_ticket(
        &ticket,
        QuantTicketDomain::Stage,
        &domain,
        Some(artifact_id),
    ) {
        write_core_quant_error(stream, &err, true);
        return;
    }

    let active_bytes = root
        .get("active_bytes")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(512 * 1024 * 1024);
    let staged_bytes = root
        .get("staged_bytes")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(512 * 1024 * 1024);
    let shared_bytes = root
        .get("shared_bytes")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(0);
    let scratch_bytes = root
        .get("scratch_bytes")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(64 * 1024 * 1024);
    let reserve_bytes = root
        .get("reserve_bytes")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(64 * 1024 * 1024);
    let ceiling_bytes = root
        .get("ceiling_bytes")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(4 * 1024 * 1024 * 1024);
    let warmup_probe_ok = root
        .get("warmup_probe_ok")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    let (
        art,
        resolved_plan_id,
        cand_pkg_dir,
        effective_active_bytes,
        effective_staged_bytes,
        effective_shared_bytes,
        effective_warmup_ok,
        binding_differs_from_active,
    ) = {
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
        let Some(tenant) = guard.get(&domain) else {
            write_json_error(stream, 404, "Not Found", "not found", "not_found");
            return;
        };
        let Some(art) = tenant.artifacts.get(artifact_id).cloned() else {
            write_json_error(stream, 404, "Not Found", "not found", "not_found");
            return;
        };
        let resolved_plan_id = if let Some(pid) = plan_id_str {
            match tenant.plans.get(pid) {
                Some(p)
                    if p.artifact_id == artifact_id
                        && p.graph_id == art.graph_id
                        && p.binding_id == art.binding_id =>
                {
                    p.plan_id
                }
                _ => {
                    write_quant_error(
                        stream,
                        422,
                        QuantErrorCode::ClosureIncomplete,
                        "quant_error",
                        "unknown plan_id for this tenant/artifact",
                    );
                    return;
                }
            }
        } else {
            Digest::hash_domain(
                "quant_stage_default_plan",
                format!("{domain}|{}|{}", art.artifact_id, art.backend_label).as_bytes(),
            )
        };
        let cand_pkg_dir = tenant
            .artifact_sources
            .get(artifact_id)
            .and_then(|s| s.package_dir.clone());
        let active_snap = tenant.manager.active_snapshot().ok();
        let binding_differs = active_snap
            .as_ref()
            .is_none_or(|s| s.binding_id != art.binding_id);
        let server_active_bytes = active_snap
            .as_ref()
            .and_then(|s| {
                tenant
                    .artifacts
                    .values()
                    .find(|a| a.binding_id == s.binding_id)
                    .map(|a| a.weights_bytes)
            })
            .unwrap_or(512 * 1024 * 1024);
        // Server-authoritative floor: client cannot under-report active/staged weights or forge
        // warmup_probe_ok on an artifact with missing cryptographic digests (A5-H2).
        let effective_active_bytes = server_active_bytes.max(active_bytes);
        let effective_staged_bytes = art.weights_bytes.max(staged_bytes);
        let effective_shared_bytes =
            shared_bytes.min(effective_active_bytes.min(effective_staged_bytes));
        let server_warmup_ok = art.graph_id != Digest::zero()
            && art.binding_id != Digest::zero()
            && art.receipt_digest != Digest::zero()
            && art.weights_bytes > 0;
        let effective_warmup_ok = warmup_probe_ok && server_warmup_ok;
        (
            art,
            resolved_plan_id,
            cand_pkg_dir,
            effective_active_bytes,
            effective_staged_bytes,
            effective_shared_bytes,
            effective_warmup_ok,
            binding_differs,
        )
    };

    // Enforce dual-generation peak budget (`effective_active + effective_staged - effective_shared
    // + scratch + reserve <= ceiling`) BEFORE allocating/opening any candidate backend on disk (`D15`).
    let required_peak_u128 = u128::from(effective_active_bytes)
        .saturating_add(u128::from(effective_staged_bytes))
        .saturating_sub(u128::from(effective_shared_bytes))
        .saturating_add(u128::from(scratch_bytes))
        .saturating_add(u128::from(reserve_bytes));
    if required_peak_u128 > u128::from(ceiling_bytes) {
        let deficit = required_peak_u128 - u128::from(ceiling_bytes);
        write_quant_error(
            stream,
            507,
            QuantErrorCode::BudgetInfeasible,
            "quant_budget_error",
            &format!(
                "dual-generation hot-swap budget infeasible: required {required_peak_u128} bytes > ceiling {ceiling_bytes} bytes (deficit {deficit} bytes)"
            ),
        );
        return;
    }

    // Pre-open and verify real candidate ServeBackend + SdModelLoadPlan outside the tenant lock
    // when a package directory is bound (or fail closed if strict real TVQPACK serving lacks one).
    let pre_staged = if !effective_warmup_ok {
        None
    } else if let Some(ref pkg_dir) = cand_pkg_dir {
        match state.open_candidate_package_for_quant_stage(&art.model_id, pkg_dir) {
            Ok(opened) => Some(opened),
            Err(err) => {
                write_core_quant_error(stream, &err, false);
                return;
            }
        }
    } else if state.is_strict_tvqpack_serving() && binding_differs_from_active {
        write_quant_error(
            stream,
            422,
            QuantErrorCode::ClosureIncomplete,
            "quant_error",
            "candidate artifact lacks a verified local package directory in strict TVQPACK serving",
        );
        return;
    } else {
        None
    };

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
    let Some(tenant) = guard.get_mut(&domain) else {
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    };
    let next_gen = tenant.manager.current_generation().saturating_add(1);
    let candidate = match PinnedQuantSnapshot::new(
        next_gen,
        domain.clone(),
        art.graph_id,
        art.binding_id,
        resolved_plan_id,
    ) {
        Ok(s) => s,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };
    let token = match tenant.manager.stage_authorized(
        candidate,
        effective_active_bytes,
        effective_staged_bytes,
        effective_shared_bytes,
        scratch_bytes,
        reserve_bytes,
        ceiling_bytes,
        effective_warmup_ok,
    ) {
        Ok(tok) => tok,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };
    let staged_plan = pre_staged.as_ref().and_then(|(_, _, lp)| lp.clone());
    tenant
        .stage_tokens
        .insert(token.token_id.clone(), token.clone());
    tenant.staged_candidates.insert(
        token.token_id.clone(),
        StagedQuantCandidate {
            artifact_id: art.artifact_id.clone(),
            package_dir: cand_pkg_dir,
            pre_staged,
        },
    );
    drop(guard);

    if let Some(lp) = staged_plan {
        state.set_staged_load_plan(Some(lp.clone()));
        state.record_emitted_load_plan(lp);
    }

    let job_id = state.quant_control.record_job(
        &domain,
        "stage",
        "staged",
        Some(token.generation_base),
        Some(art.artifact_id.clone()),
        Some(token.candidate_snapshot_id.to_hex()),
        Some(token.candidate_binding_id.to_hex()),
        Some(token.candidate_plan_id.to_hex()),
        "staged candidate after dual-residency watermark and warmup probe checks",
    );

    let mut out = String::with_capacity(512);
    out.push_str("{\"isolation_domain\":");
    write_json_string(&mut out, &domain);
    out.push_str(",\"stage_token\":");
    write_json_string(&mut out, &token.token_id);
    let _ = write!(
        out,
        ",\"generation_base\":{},\"issued_at_tick\":{},\"expires_at_tick\":{},\"required_peak_bytes\":{},\"ceiling_bytes\":{},\"warmup_probe_ok\":{}",
        token.generation_base,
        token.issued_at_tick,
        token.expires_at_tick,
        token.required_peak_bytes,
        token.ceiling_bytes,
        token.warmup_probe_ok
    );
    out.push_str(",\"candidate_snapshot_id\":");
    write_json_string(&mut out, &token.candidate_snapshot_id.to_hex());
    out.push_str(",\"candidate_binding_id\":");
    write_json_string(&mut out, &token.candidate_binding_id.to_hex());
    out.push_str(",\"candidate_plan_id\":");
    write_json_string(&mut out, &token.candidate_plan_id.to_hex());
    out.push_str(",\"job_id\":");
    write_json_string(&mut out, &job_id);
    out.push('}');
    write_http_response(stream, 200, "OK", "application/json", out.as_bytes());
}

/// Group 4 / Route 4: `POST /v1/quant/activate`
pub(super) fn handle_activate(
    headers: &HashMap<String, String>,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) {
    if let Err((st, msg)) = check_header_ops_role(headers) {
        write_quant_error(
            stream,
            st,
            QuantErrorCode::MerkleVerifyFailed,
            "quant_auth_error",
            &msg,
        );
        return;
    }
    let Some(root) = parse_json_body(body, stream) else {
        return;
    };
    if let Err(err) = reject_host_paths_in_json(&root, true, None) {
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
    let Some(expected_gen) = root
        .get("expected_generation")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
    else {
        write_quant_error(
            stream,
            409,
            QuantErrorCode::SnapshotLeaseConflict,
            "quant_conflict_error",
            "missing required integer `expected_generation` for CAS activation",
        );
        return;
    };
    let Some(stage_token_id) = root
        .get("stage_token")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_quant_error(
            stream,
            409,
            QuantErrorCode::SnapshotLeaseConflict,
            "quant_conflict_error",
            "missing required `stage_token`",
        );
        return;
    };
    let Some(idempotency_key) = root
        .get("idempotency_key")
        .and_then(JsonValue::as_str)
        .or_else(|| headers.get("idempotency-key").map(String::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_quant_error(
            stream,
            422,
            QuantErrorCode::BlockGeometry,
            "quant_error",
            "missing required tenant-scoped `idempotency_key`",
        );
        return;
    };
    let Some(ticket_val) = root.get("ticket") else {
        write_quant_error(
            stream,
            403,
            QuantErrorCode::MerkleVerifyFailed,
            "quant_auth_error",
            "missing required activate-domain Ed25519 `ticket`",
        );
        return;
    };
    let ticket = match QuantControlTicket::from_json_value(ticket_val) {
        Ok(t) => t,
        Err(err) => {
            write_core_quant_error(stream, &err, true);
            return;
        }
    };

    if let Err(err) = state
        .quant_control
        .verifier
        .validate_ticket_signature_and_claims(
            &ticket,
            QuantTicketDomain::Activate,
            &domain,
            Some(stage_token_id),
        )
    {
        write_core_quant_error(stream, &err, true);
        return;
    }

    let mut req_enc = CanonicalEncoder::new();
    req_enc.write_str("activate");
    req_enc.write_str(&domain);
    req_enc.write_u64(expected_gen);
    req_enc.write_str(stage_token_id);
    let req_digest = req_enc.finish_domain("quant_activate_idem");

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
    let Some(tenant) = guard.get_mut(&domain) else {
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    };

    let idem_key = ("activate".to_string(), idempotency_key.to_string());
    if let Some(prev) = tenant.idempotency.get(&idem_key) {
        if prev.request_digest == req_digest {
            write_http_response(
                stream,
                prev.status,
                prev.reason,
                "application/json",
                prev.body.as_bytes(),
            );
        } else {
            write_quant_error(
                stream,
                409,
                QuantErrorCode::SnapshotLeaseConflict,
                "quant_conflict_error",
                "idempotency_key reused with conflicting activation payload",
            );
        }
        return;
    }

    if let Err(err) = state.quant_control.verifier.consume_nonce(
        QuantTicketDomain::Activate,
        &domain,
        &ticket.nonce,
    ) {
        write_core_quant_error(stream, &err, true);
        return;
    }

    let Some(stage_tok) = tenant.stage_tokens.get(stage_token_id).cloned() else {
        write_quant_error(
            stream,
            409,
            QuantErrorCode::SnapshotLeaseConflict,
            "quant_conflict_error",
            "unknown or superseded stage_token",
        );
        return;
    };
    let cur_status = match tenant.manager.status() {
        Ok(s) => s,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };
    if cur_status.generation != expected_gen || stage_tok.generation_base != expected_gen {
        write_quant_error(
            stream,
            409,
            QuantErrorCode::SnapshotLeaseConflict,
            "quant_conflict_error",
            &format!(
                "CAS generation mismatch: expected {expected_gen}, active {}, stage_base {}",
                cur_status.generation, stage_tok.generation_base
            ),
        );
        return;
    }

    // Preserve the active generation's actual LiveSnapshotPayload for bit-exact rollback BEFORE switching.
    let prev_binding_id = cur_status.active_binding_id;
    tenant
        .committed_payloads
        .entry(prev_binding_id)
        .or_insert_with(|| state.active_payload());

    let staged_cand = tenant.staged_candidates.get(stage_token_id).cloned();
    let candidate_pkg_dir = staged_cand
        .as_ref()
        .and_then(|c| c.package_dir.clone())
        .or_else(|| {
            tenant
                .artifacts
                .values()
                .find(|a| a.binding_id == stage_tok.candidate_binding_id)
                .and_then(|a| {
                    tenant
                        .artifact_sources
                        .get(&a.artifact_id)
                        .and_then(|s| s.package_dir.clone())
                })
        });
    let binding_differs = prev_binding_id != stage_tok.candidate_binding_id;
    let target_gen = expected_gen.saturating_add(1);

    // Prepare & verify the real candidate LiveSnapshotPayload BEFORE advancing `tenant.manager`
    // so control-plane generation and data-plane `hotswap.manager` NEVER diverge on failure (`F12-2`).
    let prepared_payload = match state.prepare_quant_activated_payload(
        &stage_tok.candidate_snapshot_id.to_hex(),
        &stage_tok.candidate_binding_id.to_hex(),
        &stage_tok.candidate_plan_id.to_hex(),
        target_gen,
        candidate_pkg_dir.as_deref(),
        staged_cand.as_ref().and_then(|c| c.pre_staged.clone()),
        binding_differs,
    ) {
        Ok(p) => p,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };

    let new_gen = match tenant.manager.activate_with_token(&stage_tok, expected_gen) {
        Ok(g) => g,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };
    let status = match tenant.manager.status() {
        Ok(s) => s,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };
    if let Err(err) = state.commit_quant_activated_payload(
        &status.active_snapshot_id.to_hex(),
        &status.active_binding_id.to_hex(),
        new_gen,
        Arc::clone(&prepared_payload),
    ) {
        write_core_quant_error(stream, &err, false);
        return;
    }
    tenant.previous_active_binding = Some(prev_binding_id);
    tenant
        .committed_payloads
        .insert(status.active_binding_id, prepared_payload);
    tenant.staged_candidates.remove(stage_token_id);

    let activated_artifact_id = staged_cand.map(|c| c.artifact_id);
    let job_id = state.quant_control.record_job(
        &domain,
        "activate",
        "completed",
        Some(new_gen),
        activated_artifact_id,
        Some(status.active_snapshot_id.to_hex()),
        Some(status.active_binding_id.to_hex()),
        Some(status.active_plan_id.to_hex()),
        "atomic CAS activation completed; new arrivals switched while in-flight leases remain pinned",
    );

    let mut out = String::with_capacity(384);
    out.push_str("{\"isolation_domain\":");
    write_json_string(&mut out, &domain);
    let _ = write!(
        out,
        ",\"generation\":{},\"active_leases\":{}",
        status.generation, status.active_leases
    );
    out.push_str(",\"active_snapshot_id\":");
    write_json_string(&mut out, &status.active_snapshot_id.to_hex());
    out.push_str(",\"active_binding_id\":");
    write_json_string(&mut out, &status.active_binding_id.to_hex());
    out.push_str(",\"active_plan_id\":");
    write_json_string(&mut out, &status.active_plan_id.to_hex());
    out.push_str(",\"idempotency_key\":");
    write_json_string(&mut out, idempotency_key);
    out.push_str(",\"job_id\":");
    write_json_string(&mut out, &job_id);
    out.push('}');

    tenant.idempotency.insert(
        idem_key,
        IdempotentResponse {
            request_digest: req_digest,
            status: 200,
            reason: "OK",
            body: out.clone(),
        },
    );
    drop(guard);

    write_http_response(stream, 200, "OK", "application/json", out.as_bytes());
}

/// Group 5 / Route 5: `POST /v1/quant/rollback`
pub(super) fn handle_rollback(
    headers: &HashMap<String, String>,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) {
    if let Err((st, msg)) = check_header_ops_role(headers) {
        write_quant_error(
            stream,
            st,
            QuantErrorCode::MerkleVerifyFailed,
            "quant_auth_error",
            &msg,
        );
        return;
    }
    let Some(root) = parse_json_body(body, stream) else {
        return;
    };
    if let Err(err) = reject_host_paths_in_json(&root, true, None) {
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
    let Some(expected_gen) = root
        .get("expected_generation")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
    else {
        write_quant_error(
            stream,
            409,
            QuantErrorCode::SnapshotLeaseConflict,
            "quant_conflict_error",
            "missing required integer `expected_generation` for CAS rollback",
        );
        return;
    };
    let Some(idempotency_key) = root
        .get("idempotency_key")
        .and_then(JsonValue::as_str)
        .or_else(|| headers.get("idempotency-key").map(String::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_quant_error(
            stream,
            422,
            QuantErrorCode::BlockGeometry,
            "quant_error",
            "missing required tenant-scoped `idempotency_key`",
        );
        return;
    };
    let Some(ticket_val) = root.get("ticket") else {
        write_quant_error(
            stream,
            403,
            QuantErrorCode::MerkleVerifyFailed,
            "quant_auth_error",
            "missing required rollback-domain Ed25519 `ticket`",
        );
        return;
    };
    let ticket = match QuantControlTicket::from_json_value(ticket_val) {
        Ok(t) => t,
        Err(err) => {
            write_core_quant_error(stream, &err, true);
            return;
        }
    };

    let emergency_bad_page = root
        .get("emergency_bad_page")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false)
        || root.get("bad_page_id").is_some();
    let bad_page_id = root
        .get("bad_page_id")
        .and_then(JsonValue::as_usize)
        .map(|n| n as u64)
        .unwrap_or(0);
    let reason = scrub_sensitive_text(
        root.get("reason")
            .and_then(JsonValue::as_str)
            .unwrap_or("operator_quant_rollback"),
    );

    let expected_subject = format!("gen:{expected_gen}");
    if let Err(err) = state
        .quant_control
        .verifier
        .validate_ticket_signature_and_claims(
            &ticket,
            QuantTicketDomain::Rollback,
            &domain,
            Some(&expected_subject),
        )
    {
        write_core_quant_error(stream, &err, true);
        return;
    }

    let mut req_enc = CanonicalEncoder::new();
    req_enc.write_str("rollback");
    req_enc.write_str(&domain);
    req_enc.write_u64(expected_gen);
    req_enc.write_bool(emergency_bad_page);
    req_enc.write_u64(bad_page_id);
    req_enc.write_str(&reason);
    let req_digest = req_enc.finish_domain("quant_rollback_idem");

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
    let Some(tenant) = guard.get_mut(&domain) else {
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    };

    let idem_key = ("rollback".to_string(), idempotency_key.to_string());
    if let Some(prev) = tenant.idempotency.get(&idem_key) {
        if prev.request_digest == req_digest {
            write_http_response(
                stream,
                prev.status,
                prev.reason,
                "application/json",
                prev.body.as_bytes(),
            );
        } else {
            write_quant_error(
                stream,
                409,
                QuantErrorCode::SnapshotLeaseConflict,
                "quant_conflict_error",
                "idempotency_key reused with conflicting rollback payload",
            );
        }
        return;
    }

    if let Err(err) = state.quant_control.verifier.consume_nonce(
        QuantTicketDomain::Rollback,
        &domain,
        &ticket.nonce,
    ) {
        write_core_quant_error(stream, &err, true);
        return;
    }

    // Pre-verify CAS generation & on-disk rollback target BEFORE mutating `tenant.manager` so
    // disk drift or missing rollback targets abort cleanly without control/data-plane divergence (`F12-2`).
    let pre_status = match tenant.manager.status() {
        Ok(s) => s,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };
    if pre_status.generation != expected_gen {
        write_quant_error(
            stream,
            409,
            QuantErrorCode::SnapshotLeaseConflict,
            "quant_conflict_error",
            &format!(
                "CAS rollback mismatch: expected {expected_gen}, active {}",
                pre_status.generation
            ),
        );
        return;
    }
    if let Some(prev_bind) = tenant.previous_active_binding {
        let prev_payload = tenant.committed_payloads.get(&prev_bind);
        let prev_pkg_dir = tenant
            .artifacts
            .values()
            .find(|a| a.binding_id == prev_bind)
            .and_then(|a| {
                tenant
                    .artifact_sources
                    .get(&a.artifact_id)
                    .and_then(|s| s.package_dir.clone())
            });
        if let Err(err) =
            state.preverify_quant_rollback_target(prev_payload, prev_pkg_dir.as_deref())
        {
            write_core_quant_error(stream, &err, false);
            return;
        }
    }

    let (tripped, bad_page_count, quarantined_hex) = if emergency_bad_page {
        match tenant
            .manager
            .report_bad_page(expected_gen, bad_page_id, reason.clone())
        {
            Ok(rep) => (
                rep.tripped,
                rep.bad_page_count,
                rep.quarantined_binding_id.map(|d| d.to_hex()),
            ),
            Err(err) => {
                write_core_quant_error(stream, &err, false);
                return;
            }
        }
    } else {
        if let Err(err) = tenant.manager.rollback_to_previous(expected_gen) {
            write_core_quant_error(stream, &err, false);
            return;
        }
        (false, 0, None)
    };

    let status = match tenant.manager.status() {
        Ok(s) => s,
        Err(err) => {
            write_core_quant_error(stream, &err, false);
            return;
        }
    };
    if !emergency_bad_page || tripped {
        let target_payload = tenant
            .committed_payloads
            .get(&status.active_binding_id)
            .cloned();
        let target_pkg_dir = tenant
            .artifacts
            .values()
            .find(|a| a.binding_id == status.active_binding_id)
            .and_then(|a| {
                tenant
                    .artifact_sources
                    .get(&a.artifact_id)
                    .and_then(|s| s.package_dir.clone())
            });
        let synced = match state.prepare_and_sync_quant_rollback(
            &status.active_snapshot_id.to_hex(),
            &status.active_binding_id.to_hex(),
            &status.active_plan_id.to_hex(),
            status.generation,
            target_payload,
            target_pkg_dir.as_deref(),
        ) {
            Ok(p) => p,
            Err(err) => {
                write_core_quant_error(stream, &err, false);
                return;
            }
        };
        tenant
            .committed_payloads
            .insert(status.active_binding_id, synced);
        tenant.previous_active_binding = None;
        tenant.staged_candidates.clear();
    }
    let job_id = state.quant_control.record_job(
        &domain,
        if emergency_bad_page {
            "emergency_rollback"
        } else {
            "rollback"
        },
        "completed",
        Some(status.generation),
        None,
        Some(status.active_snapshot_id.to_hex()),
        Some(status.active_binding_id.to_hex()),
        Some(status.active_plan_id.to_hex()),
        &reason,
    );

    let mut out = String::with_capacity(448);
    out.push_str("{\"isolation_domain\":");
    write_json_string(&mut out, &domain);
    let _ = write!(
        out,
        ",\"generation\":{},\"emergency_circuit_breaker\":{},\"circuit_breaker_tripped\":{},\"bad_page_count\":{}",
        status.generation, emergency_bad_page, tripped, bad_page_count
    );
    out.push_str(",\"quarantined_binding_id\":");
    write_opt_str(&mut out, quarantined_hex.as_deref());
    out.push_str(",\"active_snapshot_id\":");
    write_json_string(&mut out, &status.active_snapshot_id.to_hex());
    out.push_str(",\"active_binding_id\":");
    write_json_string(&mut out, &status.active_binding_id.to_hex());
    out.push_str(",\"active_plan_id\":");
    write_json_string(&mut out, &status.active_plan_id.to_hex());
    out.push_str(",\"idempotency_key\":");
    write_json_string(&mut out, idempotency_key);
    out.push_str(",\"job_id\":");
    write_json_string(&mut out, &job_id);
    out.push('}');

    tenant.idempotency.insert(
        idem_key,
        IdempotentResponse {
            request_digest: req_digest,
            status: 200,
            reason: "OK",
            body: out.clone(),
        },
    );
    drop(guard);

    write_http_response(stream, 200, "OK", "application/json", out.as_bytes());
}

/// Group 5 / Route 6: `GET /v1/quant/jobs/{id}`
///
/// Strictly returns HTTP 404 for unknown OR cross-tenant job IDs (anti-enumeration), and scrubs
/// raw tokens, weights, and host paths from all returned fields.
pub(super) fn handle_get_job(
    job_id: &str,
    query: Option<&str>,
    headers: &HashMap<String, String>,
    stream: &mut TcpStream,
    state: &ServerState,
) {
    if validate_no_host_path("job_id", job_id).is_err() || job_id.contains('/') {
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    }
    let caller_domain = match resolve_caller_domain(headers, query, None) {
        Ok(d) => d,
        Err((st, code, etype, msg)) => {
            write_quant_error(stream, st, code, etype, &msg);
            return;
        }
    };
    let guard = match state.quant_control.jobs.read() {
        Ok(g) => g,
        Err(_) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                "quant jobs lock poisoned",
                "server_error",
            );
            return;
        }
    };
    let Some(job) = guard.get(job_id) else {
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    };
    if job.isolation_domain != caller_domain {
        // Strict anti-enumeration: identical 404 response as non-existent job ID.
        write_json_error(stream, 404, "Not Found", "not found", "not_found");
        return;
    }
    let json = job.to_scrubbed_json();
    write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
}
