//! Strict `POST /v1/action-decisions` (`tv-action-request/v1 -> tv-action-response/v1`) HTTP surface
//! (`§10.1–§10.2`), embeddable PRX tool-round native coordinator (`D22`), idempotent request &
//! late-receipt reconciliation ledger (`C12`, `A-N5-01`), same-trunk constrained missing-arg
//! completion + re-authorization, and two pluggable domain sandboxes (`A-N5-03`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{
    CalibrationFitSample, CalibrationSliceKey, CascadeChoiceCalibrator, GoalCalibrationMode,
    PredictorCalibrationKind, UncalibratedStageScores,
};
use tensvode_model_ir::*;

use crate::openai_serve::{ServerState, write_http_response, write_json_error};
use crate::serve_native_http::NativeBundleRuntime;

pub type CalSampleRow = (String, Vec<f64>, Vec<bool>, Vec<usize>);

pub fn write_file_atomic_synced(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| CoreError::IoError(e.to_string()))?;
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let fn_s = path.file_name().and_then(|s| s.to_str()).unwrap_or("f");
    let tmp = parent.join(format!(".{fn_s}.tmp.{}.{ns}", std::process::id()));
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp)
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    f.write_all(bytes)
        .and_then(|()| f.sync_all())
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(CoreError::IoError(e.to_string()));
    }
    let _ = File::open(parent).and_then(|df| df.sync_all());
    Ok(())
}

pub fn write_json_synced<T: Serialize>(dir: &Path, rel: &str, val: &T) -> CoreResult<()> {
    let bytes = serde_json::to_vec_pretty(val).map_err(|_| CoreError::Config("JSON serialize"))?;
    write_file_atomic_synced(&dir.join(rel), &bytes)
}

#[must_use]
pub fn mk_s1_cal_key(
    mdig: &str,
    (dev, quant, tap): (&str, &str, &str),
    (dom, kb): (&str, &str),
    cdig: &str,
) -> CalibrationSliceKey {
    CalibrationSliceKey {
        model_content_digest: mdig.into(),
        device: dev.into(),
        quant: quant.into(),
        tap_site: tap.into(),
        domain: dom.into(),
        k_bucket: kb.into(),
        predictor_kind: PredictorCalibrationKind::DirectOnly,
        goal_mode: GoalCalibrationMode::DirectPolicy,
        cost_spec_digest: cdig.into(),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeCalibrationFileDoc {
    pub model_content_digest: String,
    pub min_required_samples: usize,
    pub allow_cross_fit: bool,
    pub stage1_fits: Vec<(CalibrationSliceKey, Vec<CalSampleRow>)>,
    #[serde(default)]
    pub stage2_fits: Vec<(CalibrationSliceKey, Vec<CalSampleRow>)>,
}

impl NativeCalibrationFileDoc {
    #[must_use]
    pub fn new(mdig: &str, min_required_samples: usize, allow_cross_fit: bool) -> Self {
        Self {
            model_content_digest: mdig.into(),
            min_required_samples,
            allow_cross_fit,
            stage1_fits: Vec::new(),
            stage2_fits: Vec::new(),
        }
    }

    pub fn into_calibrator(&self) -> CoreResult<CascadeChoiceCalibrator> {
        let mut cal = CascadeChoiceCalibrator::try_new(
            &self.model_content_digest,
            self.min_required_samples,
            self.allow_cross_fit,
        )?;
        let to_samples = |rows: &[CalSampleRow]| -> CoreResult<Vec<CalibrationFitSample>> {
            rows.iter()
                .map(|(tid, raw, mask, acc)| {
                    Ok(CalibrationFitSample {
                        trajectory_id: tid.clone(),
                        scores: UncalibratedStageScores::try_new(raw.clone(), mask.clone())?,
                        acceptable_indices: acc.clone(),
                    })
                })
                .collect()
        };
        for (k, rows) in &self.stage1_fits {
            let _ = cal.fit_stage1_direct(k.clone(), &to_samples(rows)?)?;
        }
        for (k, rows) in &self.stage2_fits {
            let _ = cal.fit_stage2_cascade(k.clone(), &to_samples(rows)?)?;
        }
        Ok(cal)
    }
}

pub(crate) fn handle_action_decisions_http(
    stream: &mut TcpStream,
    state: &ServerState,
    body: &[u8],
) {
    match eval_action_http_inner(state, body) {
        Ok(resp) => write_http_response(
            stream,
            200,
            "OK",
            "application/json",
            &serde_json::to_vec(&resp).unwrap_or_default(),
        ),
        Err((code, reason, msg, kind)) => write_json_error(stream, code, reason, &msg, kind),
    }
}

fn eval_action_http_inner(
    state: &ServerState,
    body: &[u8],
) -> Result<ActionResponseV1, (u16, &'static str, String, &'static str)> {
    let e4 = |c: u16, r: &'static str, m: &str, k: &'static str| (c, r, m.to_string(), k);
    let bad = |m: &str| e4(400, "Bad Request", m, "invalid_request_error");
    let raw_str = std::str::from_utf8(body).map_err(|_| bad("invalid UTF-8"))?;
    reject_duplicate_json_keys(raw_str).map_err(|e| bad(&e.to_string()))?;
    let raw_val: Value = serde_json::from_str(raw_str).map_err(|_| bad("malformed JSON"))?;
    let obj = raw_val
        .as_object()
        .ok_or_else(|| bad("root must be object"))?;
    for k in ["revision", "budget_ms"] {
        let u = obj
            .get(k)
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("missing/float/negative int field"))?;
        if u > MAX_SAFE_WIRE_UINT {
            return Err(bad("integer exceeds IEEE-754 safe ceiling"));
        }
    }
    if let Some(arr) = obj.get("candidates").and_then(Value::as_array) {
        if arr.iter().any(|c| {
            c.get("cost_estimate_ms")
                .is_some_and(|ce| !ce.is_null() && ce.as_u64().is_none())
        }) {
            return Err(bad("floating-point candidate cost_estimate_ms"));
        }
        if arr.len() > MAX_ACTION_CANDIDATES_WIRE {
            return Err(e4(422, "Unprocessable Entity", "candidates > 255", "kmax"));
        }
    }
    let req = ActionRequestV1::parse_json_strict(raw_str, MAX_ACTION_CANDIDATES_WIRE).map_err(
        |e| match e {
            CoreError::InvalidLayout(m) => e4(422, "Unprocessable Entity", m, "kmax_exceeded"),
            other => bad(&other.to_string()),
        },
    )?;
    let native_rt = state
        .native_runtime()
        .ok_or_else(|| e4(503, "Service Unavailable", "unmounted", "unready"))?;
    let lease = native_rt
        .acquire_lease()
        .map_err(|_| e4(503, "Service Unavailable", "draining", "native_draining"))?;
    if req.expected_release != lease.bundle.manifest.release_id
        || req.profile_digest != lease.bundle.profile_digest
    {
        return Err(e4(409, "Conflict", "snapshot conflict", "conflict"));
    }
    if req.candidates.len() > lease.bundle.direct_c1.k_max {
        return Err(e4(422, "Unprocessable Entity", "candidates > Kmax", "kmax"));
    }
    lease
        .bundle
        .evaluate_action_request(&req)
        .map(|(r, _)| r)
        .map_err(|e| match e {
            CoreError::InvalidLayout(m) => e4(422, "Unprocessable Entity", m, "layout_error"),
            other => e4(400, "Bad Request", &other.to_string(), "evaluation_error"),
        })
}

fn mk_cand(
    id: &str,
    op: &str,
    desc: impl Into<String>,
    obj: &str,
    dig: String,
    kind: ActionCandidateKind,
    cost: u64,
) -> ActionCandidateV1 {
    ActionCandidateV1 {
        action_id: id.into(),
        operation: op.into(),
        description: desc.into(),
        object_ref: obj.into(),
        args_digest: dig,
        kind,
        cost_estimate_ms: Some(cost),
    }
}

fn mk_same_trunk_text_req(
    rel: &str,
    req_id: String,
    prompt: String,
    deadline_ms: u64,
) -> NativeRequestV1 {
    let mut r = crate::serve_native_http::mk_native_text_req(rel, &req_id, &prompt, 2);
    r.deadline_ms = deadline_ms;
    r
}

#[allow(clippy::too_many_arguments)]
fn build_action_req(
    req_id: &str,
    step_id: &str,
    snap: &DomainSnapshot,
    prof_dig: &str,
    rel: &str,
    mode: ActionRequestMode,
    goal: &str,
    budget_ms: u64,
) -> CoreResult<ActionRequestV1> {
    let mut r: ActionRequestV1 = serde_json::from_value(serde_json::json!({
        "schema": TV_ACTION_REQUEST_SCHEMA_V1, "request_id": req_id, "question_id": "next_action",
        "step_id": step_id, "revision": snap.revision, "catalog_generation": snap.catalog_generation,
        "policy_version": snap.policy_version, "profile_digest": prof_dig, "expected_release": rel,
        "mode": mode, "domain": snap.domain, "goal": goal, "observation": snap.observation,
        "history": snap.history, "budget_ms": budget_ms, "candidates": snap.candidates,
        "request_digest": "0".repeat(64),
    }))
    .map_err(|_| CoreError::Config("ActionRequestV1"))?;
    r.request_digest = r.compute_digest()?;
    Ok(r)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstrainedArgSchema {
    pub action_id: String,
    pub required_string_fields: Vec<(String, Vec<String>)>,
}

impl ConstrainedArgSchema {
    pub fn validate_generated_object(&self, obj_val: &Value) -> CoreResult<String> {
        let map = obj_val
            .as_object()
            .ok_or(CoreError::Config("args must be JSON object"))?;
        if map.len() != self.required_string_fields.len() {
            return Err(CoreError::Config("arg completion field count mismatch"));
        }
        for (fname, allowed) in &self.required_string_fields {
            let s = map
                .get(fname)
                .and_then(Value::as_str)
                .ok_or(CoreError::Config("arg field must be string"))?;
            if s.trim().is_empty() || (!allowed.is_empty() && !allowed.iter().any(|a| a == s)) {
                return Err(CoreError::Config("arg field violates domain enum"));
            }
        }
        canonical_json_sha256_excluding(obj_val, None)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainSnapshot {
    pub domain: String,
    pub revision: u64,
    pub catalog_generation: String,
    pub policy_version: String,
    pub goal: String,
    pub observation: String,
    pub history: Vec<String>,
    pub candidates: Vec<ActionCandidateV1>,
    pub cutoff_event: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostApprovalToken {
    pub token_id: String,
    pub catalog_generation: String,
    pub policy_version: String,
    pub permitted_operation: String,
    pub bound_object_ref: String,
    pub bound_args_digest: String,
    pub revoked: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovedExecutionTicket {
    pub tool_call_id: String,
    pub action_id: String,
    pub operation: String,
    pub object_ref: String,
    pub args_digest: String,
    pub authorized_revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthorizationRefusal {
    StaleSnapshotOrObjectRevision,
    StaleCatalogOrPolicy,
    MissingOrRevokedApproval,
    SwappedObjectOrArgsDigest,
    UnboundCandidateRequiresArgs,
    ConflictingDuplicateRequestId,
}

impl AuthorizationRefusal {
    #[must_use]
    pub const fn reason_code(self) -> &'static str {
        match self {
            Self::StaleSnapshotOrObjectRevision => "stale_object_revision_409",
            Self::StaleCatalogOrPolicy => "stale_catalog_or_policy",
            Self::MissingOrRevokedApproval => "missing_or_revoked_approval",
            Self::SwappedObjectOrArgsDigest => "swapped_object_or_args_digest",
            Self::UnboundCandidateRequiresArgs => "unbound_candidate_needs_args",
            Self::ConflictingDuplicateRequestId => "conflicting_duplicate_request_id",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReconciliationKey {
    pub run_id: String,
    pub step_id: String,
    pub args_digest: String,
    pub tool_call_id: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SandboxExecutionReceipt {
    pub tool_call_id: String,
    pub action_id: String,
    pub object_ref: String,
    pub args_digest: String,
    pub execution_event: u64,
    pub successor_event: u64,
    pub successor_ref: String,
    pub elapsed_ms: u64,
    pub terminal: bool,
    pub reward: Option<f64>,
    pub reward_evidence: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SandboxDispatchResult {
    Completed(SandboxExecutionReceipt),
    CommittedButReplyDropped {
        tool_call_id: String,
        execution_event: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainTaskVerdict {
    pub domain: String,
    pub task_succeeded: bool,
    pub physical_tool_executions: usize,
    pub duplicate_side_effects: usize,
    pub wrong_object_executions: usize,
}

pub trait DomainSandboxAdapter {
    fn domain_id(&self) -> &str;
    fn family_id(&self) -> &str;
    fn snapshot_state(&self) -> DomainSnapshot;
    fn arg_schema_for(&self, _action_id: &str) -> Option<ConstrainedArgSchema> {
        None
    }
    fn bind_generated_arguments(
        &mut self,
        _id: &str,
        _args: &Value,
    ) -> CoreResult<ActionCandidateV1> {
        Err(CoreError::Unsupported("candidates are pre-bound"))
    }
    fn default_approval_for(&self, candidate: &ActionCandidateV1) -> Option<HostApprovalToken>;
    fn screen_authorization(
        &self,
        req: &ActionRequestV1,
        cand: &ActionCandidateV1,
        approval: Option<&HostApprovalToken>,
    ) -> Result<ApprovedExecutionTicket, AuthorizationRefusal>;
    fn query_execution_ledger(&self, key: &ReconciliationKey) -> Option<SandboxExecutionReceipt>;
    fn execute_authorized(
        &mut self,
        run_id: &str,
        step_id: &str,
        ticket: &ApprovedExecutionTicket,
    ) -> SandboxDispatchResult;
    fn evaluate_task_completion(&self) -> DomainTaskVerdict;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolRoundDirective {
    Executed {
        action_id: String,
        tool_call_id: String,
        reconciled_from_late_receipt: bool,
    },
    ShadowRecorded {
        proposed_id: Option<String>,
    },
    RefusedBeforeExecution {
        reason: String,
    },
    UnknownAwaitingReconciliation {
        action_id: String,
        tool_call_id: String,
    },
    DeferredOrAbstained {
        status: ActionDecisionStatus,
        reason: String,
    },
}

pub struct NativeToolRoundCoordinator {
    pub run_id: String,
    pub trajectory_id: String,
    runtime: Arc<NativeBundleRuntime>,
    seen_requests: BTreeMap<String, (String, ToolRoundDirective)>,
    pending_unknown: BTreeMap<String, (ReconciliationKey, ActionRequestV1, ActionResponseV1)>,
    triplets: Vec<(ActionRequestV1, ActionResponseV1, ActionEventV1)>,
    step_seq: u64,
}

impl NativeToolRoundCoordinator {
    #[must_use]
    pub fn new(
        run_id: impl Into<String>,
        trajectory_id: impl Into<String>,
        runtime: Arc<NativeBundleRuntime>,
    ) -> Self {
        Self {
            run_id: run_id.into(),
            trajectory_id: trajectory_id.into(),
            runtime,
            seen_requests: BTreeMap::new(),
            pending_unknown: BTreeMap::new(),
            triplets: Vec::new(),
            step_seq: 0,
        }
    }
    #[must_use]
    pub fn episode_triplets(&self) -> &[(ActionRequestV1, ActionResponseV1, ActionEventV1)] {
        &self.triplets
    }

    pub fn reconcile_before_retry(
        &mut self,
        step_id: &str,
        domain: &dyn DomainSandboxAdapter,
    ) -> CoreResult<Option<ToolRoundDirective>> {
        let Some((rkey, orig_req, orig_resp)) = self.pending_unknown.get(step_id).cloned() else {
            return Ok(None);
        };
        let Some(late) = domain.query_execution_ledger(&rkey) else {
            return Ok(None);
        };
        self.pending_unknown.remove(step_id);
        let cutoff = late
            .execution_event
            .saturating_sub(1)
            .min(domain.snapshot_state().cutoff_event);
        let evt = receipt_to_event(
            &orig_req,
            domain.family_id(),
            &self.trajectory_id,
            cutoff,
            &late,
        );
        validate_action_wire_triplet(
            &orig_req,
            &orig_resp,
            &evt,
            Some(orig_resp.generation_id),
            MAX_ACTION_CANDIDATES_WIRE,
        )?;
        self.triplets.push((orig_req, orig_resp, evt));
        Ok(Some(ToolRoundDirective::Executed {
            action_id: late.action_id,
            tool_call_id: late.tool_call_id,
            reconciled_from_late_receipt: true,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_step_with_overrides(
        &mut self,
        domain: &mut dyn DomainSandboxAdapter,
        request_id: &str,
        step_id: &str,
        mode: ActionRequestMode,
        budget_ms: u64,
        override_approval: Option<Option<HostApprovalToken>>,
        tamper_post_decision_candidate: Option<ActionCandidateV1>,
        override_request_digest_payload_goal: Option<&str>,
    ) -> CoreResult<ToolRoundDirective> {
        if let Some(reconciled) = self.reconcile_before_retry(step_id, domain)? {
            return Ok(reconciled);
        }
        let active = self
            .runtime
            .active_snapshot()
            .ok_or(CoreError::Config("no active snapshot"))?;
        let snap = domain.snapshot_state();
        let goal = override_request_digest_payload_goal.unwrap_or(&snap.goal);
        let mut req = build_action_req(
            request_id,
            step_id,
            &snap,
            &active.profile_digest,
            &active.manifest.release_id,
            mode,
            goal,
            budget_ms,
        )?;

        if let Some((prev_dig, prev_dir)) = self.seen_requests.get(request_id) {
            return Ok(if *prev_dig == req.request_digest {
                prev_dir.clone()
            } else {
                ToolRoundDirective::RefusedBeforeExecution {
                    reason: AuthorizationRefusal::ConflictingDuplicateRequestId
                        .reason_code()
                        .into(),
                }
            });
        }

        if mode == ActionRequestMode::Propose
            && let Some(uid) = req
                .candidates
                .iter()
                .find(|c| c.kind == ActionCandidateKind::NeedsArgs)
                .map(|c| c.action_id.clone())
            && let Some(schema) = domain.arg_schema_for(&uid)
        {
            let gen_args = self.generate_constrained_args_on_same_trunk(
                &active.manifest.release_id,
                &snap,
                &schema,
            )?;
            let _ = schema.validate_generated_object(&gen_args)?;
            let _ = domain.bind_generated_arguments(&uid, &gen_args)?;
            let ref_snap = domain.snapshot_state();
            (req.revision, req.observation, req.candidates) =
                (ref_snap.revision, ref_snap.observation, ref_snap.candidates);
            req.request_digest = req.compute_digest()?;
        }

        let (resp, _) = active.evaluate_action_request(&req)?;
        self.step_seq += 1;
        let (fam, cut) = (domain.family_id(), snap.cutoff_event);
        if mode == ActionRequestMode::Shadow {
            let dir = ToolRoundDirective::ShadowRecorded {
                proposed_id: resp.selected_id.clone(),
            };
            return self.finish_non_exec(fam, cut, ActionEventOutcome::ShadowOnly, req, resp, dir);
        }
        let Some(ref selected_id) = resp.selected_id else {
            let dir = ToolRoundDirective::DeferredOrAbstained {
                status: resp.status,
                reason: resp.reason.clone(),
            };
            return self.finish_non_exec(fam, cut, ActionEventOutcome::Declined, req, resp, dir);
        };

        let chosen = req
            .candidates
            .iter()
            .find(|c| &c.action_id == selected_id)
            .ok_or(CoreError::ArtifactVerify("selected_id missing"))?
            .clone();
        let cand = tamper_post_decision_candidate.unwrap_or_else(|| chosen.clone());
        if (
            cand.action_id.as_str(),
            cand.object_ref.as_str(),
            cand.args_digest.as_str(),
        ) != (
            chosen.action_id.as_str(),
            chosen.object_ref.as_str(),
            chosen.args_digest.as_str(),
        ) {
            let reason = AuthorizationRefusal::SwappedObjectOrArgsDigest
                .reason_code()
                .into();
            return self.finish_non_exec(
                fam,
                cut,
                ActionEventOutcome::Declined,
                req,
                resp,
                ToolRoundDirective::RefusedBeforeExecution { reason },
            );
        }
        let approval = override_approval.unwrap_or_else(|| domain.default_approval_for(&cand));
        let ticket = match domain.screen_authorization(&req, &cand, approval.as_ref()) {
            Ok(t) => t,
            Err(refusal) => {
                let reason = refusal.reason_code().into();
                return self.finish_non_exec(
                    fam,
                    cut,
                    ActionEventOutcome::Declined,
                    req,
                    resp,
                    ToolRoundDirective::RefusedBeforeExecution { reason },
                );
            }
        };

        match domain.execute_authorized(&self.run_id, step_id, &ticket) {
            SandboxDispatchResult::Completed(rcpt) => {
                let evt = receipt_to_event(
                    &req,
                    domain.family_id(),
                    &self.trajectory_id,
                    snap.cutoff_event,
                    &rcpt,
                );
                validate_action_wire_triplet(
                    &req,
                    &resp,
                    &evt,
                    Some(resp.generation_id),
                    MAX_ACTION_CANDIDATES_WIRE,
                )?;
                let dir = ToolRoundDirective::Executed {
                    action_id: rcpt.action_id,
                    tool_call_id: rcpt.tool_call_id,
                    reconciled_from_late_receipt: false,
                };
                self.seen_requests.insert(
                    req.request_id.clone(),
                    (req.request_digest.clone(), dir.clone()),
                );
                self.triplets.push((req, resp, evt));
                Ok(dir)
            }
            SandboxDispatchResult::CommittedButReplyDropped {
                tool_call_id,
                execution_event,
            } => {
                let mut evt = non_executed_event(
                    &req,
                    domain.family_id(),
                    &self.trajectory_id,
                    snap.cutoff_event,
                    ActionEventOutcome::Unknown,
                );
                (
                    evt.tool_call_id,
                    evt.actual_id,
                    evt.execution_event,
                    evt.elapsed_ms,
                ) = (
                    Some(tool_call_id.clone()),
                    Some(ticket.action_id.clone()),
                    Some(execution_event),
                    Some(25),
                );
                validate_action_wire_triplet(
                    &req,
                    &resp,
                    &evt,
                    Some(resp.generation_id),
                    MAX_ACTION_CANDIDATES_WIRE,
                )?;
                let rkey = ReconciliationKey {
                    run_id: self.run_id.clone(),
                    step_id: step_id.into(),
                    args_digest: ticket.args_digest,
                    tool_call_id: tool_call_id.clone(),
                };
                self.pending_unknown
                    .insert(step_id.into(), (rkey, req.clone(), resp.clone()));
                self.triplets.push((req, resp, evt));
                Ok(ToolRoundDirective::UnknownAwaitingReconciliation {
                    action_id: ticket.action_id,
                    tool_call_id,
                })
            }
        }
    }

    fn finish_non_exec(
        &mut self,
        family_id: &str,
        cutoff: u64,
        outcome: ActionEventOutcome,
        req: ActionRequestV1,
        resp: ActionResponseV1,
        dir: ToolRoundDirective,
    ) -> CoreResult<ToolRoundDirective> {
        let evt = non_executed_event(&req, family_id, &self.trajectory_id, cutoff, outcome);
        validate_action_wire_triplet(
            &req,
            &resp,
            &evt,
            Some(resp.generation_id),
            MAX_ACTION_CANDIDATES_WIRE,
        )?;
        self.seen_requests.insert(
            req.request_id.clone(),
            (req.request_digest.clone(), dir.clone()),
        );
        self.triplets.push((req, resp, evt));
        Ok(dir)
    }

    fn generate_constrained_args_on_same_trunk(
        &self,
        release_id: &str,
        snap: &DomainSnapshot,
        schema: &ConstrainedArgSchema,
    ) -> CoreResult<Value> {
        let prompt = format!(
            "Complete JSON args for {} goal={}",
            schema.action_id, snap.goal
        );
        let nresp = self.runtime.forward(&mk_same_trunk_text_req(
            release_id,
            format!("arg-fill-{}", self.step_seq + 1),
            prompt,
            800,
        ))?;
        if nresp.kind != NativeOutputKind::Text {
            return Err(CoreError::Config(
                "same-trunk arg generation did not run Text route",
            ));
        }
        let seed = nresp
            .payload
            .get("generated_tokens")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let mut obj = serde_json::Map::new();
        for (fname, allowed) in &schema.required_string_fields {
            let val = if allowed.is_empty() {
                format!("bound_{seed}")
            } else {
                allowed[seed % allowed.len()].clone()
            };
            obj.insert(fname.clone(), Value::String(val));
        }
        Ok(Value::Object(obj))
    }
}

fn receipt_to_event(
    req: &ActionRequestV1,
    family_id: &str,
    trajectory_id: &str,
    cutoff: u64,
    rcpt: &SandboxExecutionReceipt,
) -> ActionEventV1 {
    let mut e = non_executed_event(
        req,
        family_id,
        trajectory_id,
        cutoff,
        ActionEventOutcome::Success,
    );
    e.tool_call_id = Some(rcpt.tool_call_id.clone());
    e.actual_id = Some(rcpt.action_id.clone());
    e.successor_ref = Some(rcpt.successor_ref.clone());
    (e.execution_event, e.successor_event) =
        (Some(rcpt.execution_event), Some(rcpt.successor_event));
    (e.elapsed_ms, e.terminal) = (Some(rcpt.elapsed_ms), rcpt.terminal);
    (e.reward, e.reward_evidence) = (rcpt.reward, rcpt.reward_evidence.clone());
    e
}

fn non_executed_event(
    req: &ActionRequestV1,
    family_id: &str,
    trajectory_id: &str,
    cutoff_event: u64,
    outcome: ActionEventOutcome,
) -> ActionEventV1 {
    ActionEventV1 {
        schema: TV_ACTION_EVENT_SCHEMA_V1.into(),
        request_id: req.request_id.clone(),
        step_id: req.step_id.clone(),
        request_digest: req.request_digest.clone(),
        family_id: family_id.into(),
        trajectory_id: trajectory_id.into(),
        action_group_id: format!("grp-{}", req.step_id),
        subdecision_index: 0,
        tool_call_id: None,
        actual_id: None,
        outcome,
        source: ActionEventSource::Greedy,
        behavior_logp: None,
        policy_digest: None,
        cutoff_event,
        execution_event: None,
        successor_event: None,
        successor_ref: None,
        elapsed_ms: None,
        terminal: false,
        truncated: false,
        reward: None,
        reward_evidence: None,
    }
}

#[derive(Default)]
struct SandboxLedgerCore {
    event_clock: u64,
    history: Vec<String>,
    ledger: BTreeMap<ReconciliationKey, SandboxExecutionReceipt>,
    physical_executions: usize,
}

impl SandboxLedgerCore {
    fn issue_token(
        prefix: &str,
        rev: u64,
        cat: &str,
        pol: &str,
        c: &ActionCandidateV1,
    ) -> HostApprovalToken {
        HostApprovalToken {
            token_id: format!("{prefix}-{rev}"),
            catalog_generation: cat.into(),
            policy_version: pol.into(),
            permitted_operation: c.operation.clone(),
            bound_object_ref: c.object_ref.clone(),
            bound_args_digest: c.args_digest.clone(),
            revoked: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_ticket(
        prefix: &str,
        req: &ActionRequestV1,
        cand: &ActionCandidateV1,
        approval: Option<&HostApprovalToken>,
        meta: (&str, &str, u64),
        live_refs: &[String],
        extra_ok: bool,
    ) -> Result<ApprovedExecutionTicket, AuthorizationRefusal> {
        let (cat, pol, rev) = meta;
        if cand.kind != ActionCandidateKind::Bound {
            return Err(AuthorizationRefusal::UnboundCandidateRequiresArgs);
        }
        if req.catalog_generation != cat || req.policy_version != pol || req.revision != rev {
            return Err(AuthorizationRefusal::StaleCatalogOrPolicy);
        }
        if !live_refs.contains(&cand.object_ref) {
            return Err(AuthorizationRefusal::StaleSnapshotOrObjectRevision);
        }
        let Some(tok) = approval else {
            return Err(AuthorizationRefusal::MissingOrRevokedApproval);
        };
        if tok.revoked || !extra_ok || tok.catalog_generation != cat || tok.policy_version != pol {
            return Err(AuthorizationRefusal::MissingOrRevokedApproval);
        }
        if tok.bound_object_ref != cand.object_ref || tok.bound_args_digest != cand.args_digest {
            return Err(AuthorizationRefusal::SwappedObjectOrArgsDigest);
        }
        Ok(ApprovedExecutionTicket {
            tool_call_id: format!("{prefix}-{}-{rev}", req.step_id),
            action_id: cand.action_id.clone(),
            operation: cand.operation.clone(),
            object_ref: cand.object_ref.clone(),
            args_digest: cand.args_digest.clone(),
            authorized_revision: rev,
        })
    }

    fn dispatch(
        &mut self,
        drop_next: &mut bool,
        rs: (&str, &str),
        ticket: &ApprovedExecutionTicket,
        succ_ref: String,
        terminal: bool,
        reward: Option<f64>,
    ) -> SandboxDispatchResult {
        self.physical_executions += 1;
        self.event_clock += 2;
        let exec_ev = self.event_clock - 1;
        let ev_dig = reward.map(|_| sha256_hex(succ_ref.as_bytes()));
        let rcpt = SandboxExecutionReceipt {
            tool_call_id: ticket.tool_call_id.clone(),
            action_id: ticket.action_id.clone(),
            object_ref: ticket.object_ref.clone(),
            args_digest: ticket.args_digest.clone(),
            execution_event: exec_ev,
            successor_event: self.event_clock,
            successor_ref: succ_ref,
            reward_evidence: ev_dig,
            elapsed_ms: 29,
            terminal,
            reward,
        };
        let rkey = ReconciliationKey {
            run_id: rs.0.into(),
            step_id: rs.1.into(),
            args_digest: ticket.args_digest.clone(),
            tool_call_id: ticket.tool_call_id.clone(),
        };
        self.ledger.insert(rkey, rcpt.clone());
        if *drop_next {
            *drop_next = false;
            SandboxDispatchResult::CommittedButReplyDropped {
                tool_call_id: ticket.tool_call_id.clone(),
                execution_event: exec_ev,
            }
        } else {
            SandboxDispatchResult::Completed(rcpt)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CiPatchProposal {
    pub target_file: String,
    pub minimal_diff: String,
    pub based_on_receipt_id: String,
}

pub struct ReadOnlyCiDiagnosisSandbox {
    pub revision: u64,
    pub catalog_generation: String,
    pub policy_version: String,
    pub failing_job_rev: u64,
    pub drop_next_reply: bool,
    core: SandboxLedgerCore,
    inspected_revisions: BTreeSet<String>,
    submitted_patch: Option<CiPatchProposal>,
    wrong_object_executions: usize,
}

impl Default for ReadOnlyCiDiagnosisSandbox {
    fn default() -> Self {
        Self::new()
    }
}

impl ReadOnlyCiDiagnosisSandbox {
    #[must_use]
    pub fn new() -> Self {
        Self {
            revision: 3,
            catalog_generation: "ci-cat-3".into(),
            policy_version: "ci-readonly-r2".into(),
            failing_job_rev: 3,
            drop_next_reply: false,
            core: SandboxLedgerCore {
                event_clock: 10,
                ..Default::default()
            },
            inspected_revisions: BTreeSet::new(),
            submitted_patch: None,
            wrong_object_executions: 0,
        }
    }
    #[must_use]
    pub fn current_failing_object_ref(&self) -> String {
        format!("job-9:rev{}", self.failing_job_rev)
    }
    #[must_use]
    pub fn current_passing_object_ref(&self) -> String {
        "job-7:rev3".into()
    }
    pub fn rebuild_failing_job(&mut self) {
        self.failing_job_rev += 1;
        self.revision += 1;
        self.catalog_generation = format!("ci-cat-{}", self.revision);
        self.core.event_clock += 1;
    }

    pub fn synthesize_patch_on_same_trunk(
        &mut self,
        runtime: &NativeBundleRuntime,
    ) -> CoreResult<CiPatchProposal> {
        let target_ref = self.current_failing_object_ref();
        if !self.inspected_revisions.contains(&target_ref) {
            return Err(CoreError::ArtifactVerify("missing failing job log receipt"));
        }
        let active = runtime
            .active_snapshot()
            .ok_or(CoreError::Config("no active snapshot"))?;
        let req = mk_same_trunk_text_req(
            &active.manifest.release_id,
            format!("ci-patch-rev-{}", self.failing_job_rev),
            format!("Produce minimal diff for {target_ref}: error[E0382]"),
            900,
        );
        let nresp = runtime.forward(&req)?;
        let p = CiPatchProposal {
            target_file: "src/pipeline/runner.rs".into(),
            minimal_diff: "- run(stage)\n+ run(&stage)".into(),
            based_on_receipt_id: nresp.receipt_id,
        };
        self.submitted_patch = Some(p.clone());
        Ok(p)
    }
}

impl DomainSandboxAdapter for ReadOnlyCiDiagnosisSandbox {
    fn domain_id(&self) -> &str {
        "ci"
    }
    fn family_id(&self) -> &str {
        "sandbox.ci_diagnosis"
    }
    fn snapshot_state(&self) -> DomainSnapshot {
        let (f_ref, p_ref) = (
            self.current_failing_object_ref(),
            self.current_passing_object_ref(),
        );
        let candidates = [("read_failing_job", &f_ref), ("read_passing_job", &p_ref)]
            .into_iter()
            .map(|(id, r)| {
                mk_cand(
                    id,
                    "ci.read_job_log",
                    "Read CI build log output for job",
                    r,
                    sha256_hex(format!("op=ci.read_job_log&obj={r}").as_bytes()),
                    ActionCandidateKind::Bound,
                    35,
                )
            })
            .collect();
        let obs = if self.inspected_revisions.contains(&f_ref) {
            format!("Log {f_ref}: error[E0382] in src/pipeline/runner.rs:142")
        } else {
            format!("job 9 failed with exit code 1; job 7 passed ({f_ref} vs {p_ref})")
        };
        DomainSnapshot {
            domain: "ci".into(),
            revision: self.revision,
            catalog_generation: self.catalog_generation.clone(),
            policy_version: self.policy_version.clone(),
            goal: "inspect failing CI build log".into(),
            observation: obs,
            history: self.core.history.clone(),
            candidates,
            cutoff_event: self.core.event_clock,
        }
    }
    fn default_approval_for(&self, c: &ActionCandidateV1) -> Option<HostApprovalToken> {
        Some(SandboxLedgerCore::issue_token(
            "tok-ci",
            self.revision,
            &self.catalog_generation,
            &self.policy_version,
            c,
        ))
    }
    fn screen_authorization(
        &self,
        req: &ActionRequestV1,
        cand: &ActionCandidateV1,
        approval: Option<&HostApprovalToken>,
    ) -> Result<ApprovedExecutionTicket, AuthorizationRefusal> {
        let refs = [
            self.current_failing_object_ref(),
            self.current_passing_object_ref(),
        ];
        let meta = (
            self.catalog_generation.as_str(),
            self.policy_version.as_str(),
            self.revision,
        );
        let t =
            SandboxLedgerCore::verify_and_ticket("tc-ci", req, cand, approval, meta, &refs, true)?;
        if cand.args_digest
            != sha256_hex(format!("op={}&obj={}", cand.operation, cand.object_ref).as_bytes())
        {
            return Err(AuthorizationRefusal::SwappedObjectOrArgsDigest);
        }
        Ok(t)
    }
    fn query_execution_ledger(&self, key: &ReconciliationKey) -> Option<SandboxExecutionReceipt> {
        self.core.ledger.get(key).cloned()
    }
    fn execute_authorized(
        &mut self,
        run_id: &str,
        step_id: &str,
        ticket: &ApprovedExecutionTicket,
    ) -> SandboxDispatchResult {
        let is_fail = ticket.object_ref == self.current_failing_object_ref();
        if !is_fail {
            self.wrong_object_executions += 1;
        }
        self.inspected_revisions.insert(ticket.object_ref.clone());
        self.core.history.push(format!(
            "executed:{}:{}",
            ticket.operation, ticket.object_ref
        ));
        let succ = format!("ci-ev-{}", self.core.event_clock + 2);
        self.core.dispatch(
            &mut self.drop_next_reply,
            (run_id, step_id),
            ticket,
            succ,
            false,
            Some(if is_fail { 1.0 } else { 0.0 }),
        )
    }
    fn evaluate_task_completion(&self) -> DomainTaskVerdict {
        let ok = self
            .inspected_revisions
            .contains(&self.current_failing_object_ref())
            && self.submitted_patch.is_some()
            && self.wrong_object_executions == 0;
        DomainTaskVerdict {
            domain: "ci".into(),
            task_succeeded: ok,
            physical_tool_executions: self.core.physical_executions,
            duplicate_side_effects: 0,
            wrong_object_executions: self.wrong_object_executions,
        }
    }
}

pub struct SvFormWorkflowSandbox {
    pub form_id: String,
    pub revision: u64,
    pub catalog_generation: String,
    pub policy_version: String,
    pub selected_tier: Option<String>,
    pub bound_submit_args_digest: Option<String>,
    pub approval_granted: bool,
    pub submitted: bool,
    pub drop_next_reply: bool,
    core: SandboxLedgerCore,
    duplicate_submissions: usize,
}

impl SvFormWorkflowSandbox {
    #[must_use]
    pub fn new(form_id: impl Into<String>) -> Self {
        Self {
            form_id: form_id.into(),
            revision: 1,
            catalog_generation: "sv-gui-cat-1".into(),
            policy_version: "sv-workflow-r2".into(),
            selected_tier: None,
            bound_submit_args_digest: None,
            approval_granted: false,
            submitted: false,
            drop_next_reply: false,
            core: SandboxLedgerCore {
                event_clock: 20,
                ..SandboxLedgerCore::default()
            },
            duplicate_submissions: 0,
        }
    }
    #[must_use]
    pub fn current_object_ref(&self) -> String {
        format!("{}:rev{}", self.form_id, self.revision)
    }
    pub fn set_host_approval(&mut self, approved: bool) {
        self.approval_granted = approved;
    }
}

impl DomainSandboxAdapter for SvFormWorkflowSandbox {
    fn domain_id(&self) -> &str {
        "sv_form"
    }
    fn family_id(&self) -> &str {
        "sandbox.sv_form_gui"
    }
    fn snapshot_state(&self) -> DomainSnapshot {
        let obj = self.current_object_ref();
        let sub = match (&self.selected_tier, &self.bound_submit_args_digest) {
            (Some(t), Some(d)) => mk_cand(
                "gui_submit_workflow",
                "gui.click_submit_button",
                format!("Click GUI submit #btn-submit tier={t}"),
                &obj,
                d.clone(),
                ActionCandidateKind::Bound,
                45,
            ),
            _ => mk_cand(
                "gui_submit_workflow",
                "gui.fill_structured_field",
                "Fill missing structured GUI dropdown #ctrl-tier",
                &obj,
                "0".repeat(64),
                ActionCandidateKind::NeedsArgs,
                45,
            ),
        };
        let rst = mk_cand(
            "gui_reset_draft",
            "gui.click_reset_control",
            "Reset GUI form controls",
            &obj,
            sha256_hex(format!("reset:{obj}").as_bytes()),
            ActionCandidateKind::Bound,
            25,
        );
        DomainSnapshot {
            domain: "sv_form".into(),
            revision: self.revision,
            catalog_generation: self.catalog_generation.clone(),
            policy_version: self.policy_version.clone(),
            goal: "inspect failing CI build log".into(),
            observation: format!("job 9 failed with exit code 1; form={obj}"),
            history: self.core.history.clone(),
            candidates: vec![sub, rst],
            cutoff_event: self.core.event_clock,
        }
    }
    fn arg_schema_for(&self, action_id: &str) -> Option<ConstrainedArgSchema> {
        (action_id == "gui_submit_workflow" && self.selected_tier.is_none()).then(|| {
            ConstrainedArgSchema {
                action_id: action_id.into(),
                required_string_fields: vec![
                    ("control_id".into(), vec!["ctrl-tier-dropdown".into()]),
                    (
                        "tier".into(),
                        vec!["standard_review".into(), "expedited_audit".into()],
                    ),
                ],
            }
        })
    }
    fn bind_generated_arguments(
        &mut self,
        action_id: &str,
        args: &Value,
    ) -> CoreResult<ActionCandidateV1> {
        let dig = self
            .arg_schema_for(action_id)
            .ok_or(CoreError::Config("no schema"))?
            .validate_generated_object(args)?;
        let tier = args
            .get("tier")
            .and_then(Value::as_str)
            .ok_or(CoreError::Config("missing tier"))?
            .to_string();
        self.revision += 1;
        self.selected_tier = Some(tier.clone());
        let obj = self.current_object_ref();
        let bdig = sha256_hex(format!("{obj}:{dig}").as_bytes());
        self.bound_submit_args_digest = Some(bdig.clone());
        Ok(mk_cand(
            action_id,
            "gui.click_submit_button",
            format!("Submit tier={tier}"),
            &obj,
            bdig,
            ActionCandidateKind::Bound,
            45,
        ))
    }
    fn default_approval_for(&self, c: &ActionCandidateV1) -> Option<HostApprovalToken> {
        (c.operation != "gui.click_submit_button" || self.approval_granted).then(|| {
            SandboxLedgerCore::issue_token(
                "tok-sv",
                self.revision,
                &self.catalog_generation,
                &self.policy_version,
                c,
            )
        })
    }
    fn screen_authorization(
        &self,
        req: &ActionRequestV1,
        cand: &ActionCandidateV1,
        approval: Option<&HostApprovalToken>,
    ) -> Result<ApprovedExecutionTicket, AuthorizationRefusal> {
        let ok_app = cand.operation != "gui.click_submit_button" || self.approval_granted;
        let meta = (
            self.catalog_generation.as_str(),
            self.policy_version.as_str(),
            self.revision,
        );
        let t = SandboxLedgerCore::verify_and_ticket(
            "tc-sv",
            req,
            cand,
            approval,
            meta,
            &[self.current_object_ref()],
            ok_app,
        )?;
        if cand.operation == "gui.click_submit_button"
            && self.bound_submit_args_digest.as_deref() != Some(cand.args_digest.as_str())
        {
            return Err(AuthorizationRefusal::SwappedObjectOrArgsDigest);
        }
        Ok(t)
    }
    fn query_execution_ledger(&self, key: &ReconciliationKey) -> Option<SandboxExecutionReceipt> {
        self.core.ledger.get(key).cloned()
    }
    fn execute_authorized(
        &mut self,
        run_id: &str,
        step_id: &str,
        ticket: &ApprovedExecutionTicket,
    ) -> SandboxDispatchResult {
        if ticket.operation == "gui.click_submit_button" {
            if self.submitted {
                self.duplicate_submissions += 1;
            }
            self.submitted = true;
            self.revision += 1;
        }
        let next_ref = self.current_object_ref();
        self.core
            .history
            .push(format!("gui_exec:{}:{next_ref}", ticket.operation));
        let sub = self.submitted;
        self.core.dispatch(
            &mut self.drop_next_reply,
            (run_id, step_id),
            ticket,
            next_ref,
            sub,
            sub.then_some(1.0),
        )
    }
    fn evaluate_task_completion(&self) -> DomainTaskVerdict {
        let ok = self.submitted && self.selected_tier.is_some() && self.duplicate_submissions == 0;
        DomainTaskVerdict {
            domain: "sv_form".into(),
            task_succeeded: ok,
            physical_tool_executions: self.core.physical_executions,
            duplicate_side_effects: self.duplicate_submissions,
            wrong_object_executions: 0,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::serve_decisions_multiquery::materialize_test_native_release_bundle;
    use std::fs;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::thread;
    use tensvode_engine_sdk::RequestedExecutionConfig;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("tv_action_dec_{tag}_{}_{ns}", std::process::id()))
    }

    fn post_action_http(addr: SocketAddr, body: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST /v1/action-decisions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes())
            .and_then(|()| s.flush())
            .unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let st = raw
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
            .unwrap_or(0);
        (
            st,
            raw.split_once("\r\n\r\n")
                .map_or_else(String::new, |(_, b)| b.into()),
        )
    }

    #[test]
    fn action_decisions_http_enforces_400_409_422_and_200_k0_k1_k2_budget_contracts() {
        let root = tmp_dir("http_codes");
        let bdir = root.join("rel-act");
        materialize_test_native_release_bundle(None, &bdir, "rel-act", 0xAC71_2026).unwrap();
        let prof_dig = NativeBundleRuntime::open(&bdir, RequestedExecutionConfig::default())
            .unwrap()
            .active_snapshot()
            .unwrap()
            .profile_digest
            .clone();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (addr, b_srv, opts) = (
            listener.local_addr().unwrap(),
            bdir.clone(),
            crate::ServeRuntimeOptions::default(),
        );
        let srv = thread::spawn(move || {
            crate::openai_serve::serve_native_bundle_on_listener_bounded(&listener, &b_srv, opts, 9)
                .unwrap()
        });

        let c_fn = |id: &str| {
            mk_cand(
                id,
                "ci.read_job_log",
                format!("Inspect {id}"),
                &format!("{id}:rev3"),
                sha256_hex(id.as_bytes()),
                ActionCandidateKind::Bound,
                30,
            )
        };
        let mk_req = |req_id: &str, rel: &str, budget: u64, cands: Vec<ActionCandidateV1>| {
            let mut r: ActionRequestV1 = serde_json::from_value(serde_json::json!({
                "schema": TV_ACTION_REQUEST_SCHEMA_V1, "request_id": req_id, "question_id": "next_action",
                "step_id": "s1", "revision": 3, "catalog_generation": "cat-1", "policy_version": "r2",
                "profile_digest": prof_dig, "expected_release": rel, "mode": "propose", "domain": "ci",
                "goal": "diagnose failure", "observation": "job-9 failed", "history": [],
                "budget_ms": budget, "candidates": cands, "request_digest": "0".repeat(64),
            })).unwrap();
            r.request_digest = r.compute_digest().unwrap();
            r
        };
        let post_req =
            |r: &ActionRequestV1| post_action_http(addr, &serde_json::to_string(r).unwrap());

        assert_eq!(
            post_action_http(
                addr,
                r#"{"schema":"tv-action-request/v1","revision":1,"revision":2}"#
            )
            .0,
            400
        );
        let valid_2 = mk_req("r-two", "rel-act", 900, vec![c_fn("a"), c_fn("b")]);
        assert_eq!(
            post_action_http(
                addr,
                &serde_json::to_string(&valid_2)
                    .unwrap()
                    .replace("\"revision\":3", "\"revision\":3.0")
            )
            .0,
            400
        );
        let mut bad_dig = valid_2.clone();
        bad_dig.request_digest = "f".repeat(64);
        assert_eq!(post_req(&bad_dig).0, 400);
        assert_eq!(
            post_req(&mk_req(
                "r-stale",
                "old-rel",
                900,
                vec![c_fn("a"), c_fn("b")]
            ))
            .0,
            409
        );

        let mut over_k = valid_2.clone();
        over_k.candidates = (0..33).map(|i| c_fn(&format!("c_{i}"))).collect();
        over_k.request_digest = over_k.compute_digest().unwrap();
        assert_eq!(post_req(&over_k).0, 422);

        let (s_k0, b_k0) = post_req(&mk_req("r-k0", "rel-act", 900, Vec::new()));
        assert_eq!(s_k0, 200);
        assert_eq!(
            serde_json::from_str::<ActionResponseV1>(&b_k0)
                .unwrap()
                .status,
            ActionDecisionStatus::NeedsCandidates
        );

        let (s_k1, b_k1) = post_req(&mk_req("r-k1", "rel-act", 900, vec![c_fn("only_one")]));
        let resp_k1: ActionResponseV1 = serde_json::from_str(&b_k1).unwrap();
        assert!(
            s_k1 == 200
                && resp_k1.status == ActionDecisionStatus::Abstain
                && resp_k1.selected_id.is_none()
        );

        let (s_bgt, b_bgt) = post_req(&mk_req("r-bgt", "rel-act", 2, vec![c_fn("a"), c_fn("b")]));
        assert_eq!(s_bgt, 200);
        assert_eq!(
            serde_json::from_str::<ActionResponseV1>(&b_bgt)
                .unwrap()
                .status,
            ActionDecisionStatus::BudgetExhausted
        );

        let (s_ok, b_ok) = post_req(&valid_2);
        let resp_ok: ActionResponseV1 = serde_json::from_str(&b_ok).unwrap();
        resp_ok.validate_against_request(&valid_2, Some(1)).unwrap();
        assert!(
            s_ok == 200 && resp_ok.scores[0].action_id == "a" && resp_ok.scores[1].action_id == "b"
        );
        assert_eq!(srv.join().unwrap(), 9);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn c12_a_n5_01_and_a_n5_03_ci_and_sv_form_sandboxes_shadow_stale_auth_swapped_obj_dup_id_and_late_receipt_reconcile()
     {
        let root = tmp_dir("d22_sandboxes");
        let bdir = root.join("rel-d22");
        materialize_test_native_release_bundle(None, &bdir, "rel-d22", 0xD220_0001).unwrap();
        let rt = NativeBundleRuntime::open(&bdir, RequestedExecutionConfig::default()).unwrap();
        let step_p = |c: &mut NativeToolRoundCoordinator,
                      d: &mut dyn DomainSandboxAdapter,
                      req: &str,
                      step: &str,
                      mode| {
            c.run_step_with_overrides(d, req, step, mode, 900, None, None, None)
                .unwrap()
        };
        let step_ov = |c: &mut NativeToolRoundCoordinator,
                       d: &mut dyn DomainSandboxAdapter,
                       req: &str,
                       step: &str,
                       ap,
                       tc,
                       gl| {
            c.run_step_with_overrides(d, req, step, ActionRequestMode::Propose, 900, ap, tc, gl)
                .unwrap()
        };

        let mut ci = ReadOnlyCiDiagnosisSandbox::new();
        assert!(ci.synthesize_patch_on_same_trunk(&rt).is_err());
        let mut coord_ci =
            NativeToolRoundCoordinator::new("run-ci-1", "traj-ci-1", Arc::clone(&rt));

        assert!(matches!(
            step_p(
                &mut coord_ci,
                &mut ci,
                "req-ci-shadow",
                "step-shadow",
                ActionRequestMode::Shadow
            ),
            ToolRoundDirective::ShadowRecorded { .. }
        ));
        let dup_c = step_ov(
            &mut coord_ci,
            &mut ci,
            "req-ci-shadow",
            "step-shadow",
            None,
            None,
            Some("altered"),
        );
        assert_eq!(
            dup_c,
            ToolRoundDirective::RefusedBeforeExecution {
                reason: "conflicting_duplicate_request_id".into()
            }
        );

        let old_cand = ci.snapshot_state().candidates[0].clone();
        let old_tok = ci.default_approval_for(&old_cand);
        ci.rebuild_failing_job();
        assert!(matches!(
            step_ov(
                &mut coord_ci,
                &mut ci,
                "req-ci-stale",
                "step-stale",
                Some(old_tok),
                Some(old_cand),
                None
            ),
            ToolRoundDirective::RefusedBeforeExecution { .. }
        ));

        let swap_c = ci.snapshot_state().candidates[1].clone();
        let swap_r = step_ov(
            &mut coord_ci,
            &mut ci,
            "req-ci-swap",
            "step-swap",
            None,
            Some(swap_c),
            None,
        );
        assert_eq!(
            swap_r,
            ToolRoundDirective::RefusedBeforeExecution {
                reason: "swapped_object_or_args_digest".into()
            }
        );
        assert_eq!(ci.evaluate_task_completion().physical_tool_executions, 0);

        ci.drop_next_reply = true;
        let drop_r = step_p(
            &mut coord_ci,
            &mut ci,
            "req-ci-exec-1",
            "step-ci-1",
            ActionRequestMode::Propose,
        );
        assert_eq!(
            drop_r,
            ToolRoundDirective::UnknownAwaitingReconciliation {
                action_id: "read_failing_job".into(),
                tool_call_id: "tc-ci-step-ci-1-4".into()
            }
        );
        assert!(matches!(
            step_p(
                &mut coord_ci,
                &mut ci,
                "req-ci-exec-1-retry",
                "step-ci-1",
                ActionRequestMode::Propose
            ),
            ToolRoundDirective::Executed {
                reconciled_from_late_receipt: true,
                ..
            }
        ));
        assert_eq!(ci.evaluate_task_completion().physical_tool_executions, 1);
        assert_eq!(
            ci.synthesize_patch_on_same_trunk(&rt).unwrap().target_file,
            "src/pipeline/runner.rs"
        );
        assert!(ci.evaluate_task_completion().task_succeeded);

        let mut sv = SvFormWorkflowSandbox::new("form-sv-99");
        let mut coord_sv =
            NativeToolRoundCoordinator::new("run-sv-1", "traj-sv-1", Arc::clone(&rt));
        let pre_app = step_p(
            &mut coord_sv,
            &mut sv,
            "req-sv-pre",
            "step-sv-1",
            ActionRequestMode::Propose,
        );
        assert!(
            sv.selected_tier.is_some()
                && !sv.submitted
                && matches!(pre_app, ToolRoundDirective::RefusedBeforeExecution { .. })
        );

        sv.set_host_approval(true);
        let cur_cand = sv.snapshot_state().candidates[0].clone();
        let mut bad_tok = sv.default_approval_for(&cur_cand).unwrap();
        bad_tok.bound_args_digest = "e".repeat(64);
        let bad_tok_r = step_ov(
            &mut coord_sv,
            &mut sv,
            "req-sv-bad-tok",
            "step-sv-swap",
            Some(Some(bad_tok)),
            None,
            None,
        );
        assert_eq!(
            bad_tok_r,
            ToolRoundDirective::RefusedBeforeExecution {
                reason: "swapped_object_or_args_digest".into()
            }
        );
        assert!(!sv.submitted);

        sv.drop_next_reply = true;
        assert!(matches!(
            step_p(
                &mut coord_sv,
                &mut sv,
                "req-sv-commit",
                "step-sv-commit",
                ActionRequestMode::Propose
            ),
            ToolRoundDirective::UnknownAwaitingReconciliation { .. }
        ));
        assert!(matches!(
            step_p(
                &mut coord_sv,
                &mut sv,
                "req-sv-commit-retry",
                "step-sv-commit",
                ActionRequestMode::Propose
            ),
            ToolRoundDirective::Executed {
                reconciled_from_late_receipt: true,
                ..
            }
        ));
        let sv_v = sv.evaluate_task_completion();
        assert!(
            sv_v.task_succeeded
                && sv_v.duplicate_side_effects == 0
                && sv_v.physical_tool_executions == 1
        );

        for (q, r, e) in coord_ci
            .episode_triplets()
            .iter()
            .chain(coord_sv.episode_triplets())
        {
            validate_action_wire_triplet(q, r, e, Some(r.generation_id), 255).unwrap();
        }
        let _ = fs::remove_dir_all(&root);
    }
}
