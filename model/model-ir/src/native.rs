//! Core contracts for Tensvode native single-trunk composite models (`D01`, R2 `§1–§5`, `§9–§10`).
//!
//! Defines versioned schemas, 8-tuple capability keys, strict `tv-action-request/v1` /
//! `tv-action-response/v1` / `action-event/v1` wire contracts (with exact canonical JSON digest
//! and all 21 negative-control invariants), `tv-native-request/v1`, `tv-native-recipe/v1`,
//! `tv-native-composite/v1` release root manifests, `ComputeRoute`, and per-request `RouteReceipt`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tensvode_core_error::{CoreError, CoreResult};

use crate::handoff::reject_duplicate_json_keys;

pub const TV_NATIVE_COMPOSITE_SCHEMA_V1: &str = "tv-native-composite/v1";
pub const TV_NATIVE_RECIPE_SCHEMA_V1: &str = "tv-native-recipe/v1";
pub const TV_NATIVE_REQUEST_SCHEMA_V1: &str = "tv-native-request/v1";
pub const TV_NATIVE_RESPONSE_SCHEMA_V1: &str = "tv-native-response/v1";
pub const TV_NATIVE_DIRECT_HEAD_SCHEMA_V1: &str = "tv-native-direct-head/v1";
pub const TV_NATIVE_ROUTER_HEAD_SCHEMA_V1: &str = "tv-native-router-head/v1";
pub const TV_ACTION_REQUEST_SCHEMA_V1: &str = "tv-action-request/v1";
pub const TV_ACTION_RESPONSE_SCHEMA_V1: &str = "tv-action-response/v1";
pub const TV_ACTION_EVENT_SCHEMA_V1: &str = "action-event/v1";

/// IEEE-754 / JSON exact integer ceiling (`2^53 - 1`) required by `contracts/*.schema.json`.
pub const MAX_SAFE_WIRE_UINT: u64 = 9_007_199_254_740_991;
/// Hard ceiling on candidate count in `tv-action-request/v1` (`§3.2`, `A-N1-03`).
pub const MAX_ACTION_CANDIDATES_WIRE: usize = 255;
/// Default native recipe packed choice head capacity (`§3.2`).
pub const DEFAULT_NATIVE_KMAX: usize = 32;

/// Validates `^[A-Za-z0-9_.:/-]{1,160}$`.
#[must_use]
pub fn is_valid_wire_id_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 160
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'/' | b'-'))
}

/// Validates `^[0-9a-f]{64}$` (strictly lowercase hex per `contracts/*.schema.json`).
#[must_use]
pub fn is_valid_lower_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_text_len(s: &str, max_chars: usize) -> bool {
    let n = s.chars().count();
    (1..=max_chars).contains(&n)
}

/// Writes canonical compact UTF-8 JSON (ASCII-sorted object keys, preserved array order,
/// raw UTF-8 characters except JSON mandatory escapes, zero trailing newline/BOM) matching
/// Python `json.dumps(..., sort_keys=True, separators=(',', ':'), ensure_ascii=False)`.
pub fn write_canonical_compact_json(val: &Value, out: &mut String) -> CoreResult<()> {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite floating-point value in canonical JSON",
                    ));
                }
                let s = serde_json::to_string(&Value::Number(n.clone())).map_err(|_| {
                    CoreError::NumericalFault("failed to format canonical JSON number")
                })?;
                out.push_str(&s);
            } else {
                return Err(CoreError::NumericalFault("unsupported JSON number"));
            }
        }
        Value::String(s) => write_raw_utf8_json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_compact_json(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_raw_utf8_json_string(k, out);
                out.push(':');
                write_canonical_compact_json(&map[k], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_raw_utf8_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Computes SHA-256 hex of a canonical JSON object (optionally stripping one top-level field
/// such as `"request_digest"`).
pub fn canonical_json_sha256_excluding(
    val: &Value,
    exclude_top_key: Option<&str>,
) -> CoreResult<String> {
    let target = match (val, exclude_top_key) {
        (Value::Object(m), Some(ex)) => {
            let mut filtered = Map::new();
            for (k, v) in m {
                if k != ex {
                    filtered.insert(k.clone(), v.clone());
                }
            }
            Value::Object(filtered)
        }
        _ => val.clone(),
    };
    let mut buf = String::new();
    write_canonical_compact_json(&target, &mut buf)?;
    let mut hasher = Sha256::new();
    hasher.update(buf.as_bytes());
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

// ============================================================================
// 8-Tuple Capability Matrix Key (`D01`, `§8.1`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilitySupportState {
    Implemented,
    Verified,
    Unsupported,
}

/// Canonical 8-dimensional capability key:
/// `family × source_layout × dtype × backend × scope × op × direction × mode` (`§8.1`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CapabilityKey {
    pub family: String,
    pub source_layout: String,
    pub dtype: String,
    pub backend: String,
    pub scope: String,
    pub op: String,
    pub direction: String,
    pub mode: String,
}

impl CapabilityKey {
    #[must_use]
    pub fn canonical_id(&self) -> String {
        format!(
            "{}::{}::{}::{}::{}::{}::{}::{}",
            self.family,
            self.source_layout,
            self.dtype,
            self.backend,
            self.scope,
            self.op,
            self.direction,
            self.mode
        )
    }
}

// ============================================================================
// In-Graph Compute Routing (`D01`, `§5.1–§5.3`)
// ============================================================================

/// Internal compute route decision, strictly separated from business `ActionKind` (`§5.1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeRoute {
    Direct,
    Linear,
    Jam,
    ContinueTrunk,
    Text,
    Clarify,
    Abstain,
}

impl ComputeRoute {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Linear => "linear",
            Self::Jam => "jam",
            Self::ContinueTrunk => "continue_trunk",
            Self::Text => "text",
            Self::Clarify => "clarify",
            Self::Abstain => "abstain",
        }
    }
}

/// Verified writeback execution vs downstream consumption state (`§2.2` row 4, `§4.3`, `C07`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WritebackConsumptionStatus {
    Disabled,
    ComputedOnly,
    ExecutedAndConsumed,
}

/// Device, budget, and policy capabilities intersecting legal routes for one request (`§4.2`, `§5.2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteCaps {
    pub allowed_routes: Vec<ComputeRoute>,
    pub allowed_depths: Vec<usize>,
    pub budget_ms: u64,
    pub reserve_ms: u64,
    pub allow_text: bool,
    pub allow_writeback: bool,
    pub allow_remote: bool,
    pub max_predictions: u8,
    pub strict_mode: bool,
}

/// Scheduled route & depth plan separating `recommended` from `scheduled` (`§2.2` row 4, `§5.2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutePlan {
    pub selected_route: ComputeRoute,
    pub baseline_passes: usize,
    pub recommended_passes: usize,
    pub scheduled_passes: usize,
    pub need_final_hidden: bool,
    pub need_logits: bool,
    pub schedule_writeback: bool,
    pub expected_net_gain: f32,
    pub p95_incremental_ms: u64,
}

/// Per-request isolated compute & execution ledger (`§5.3`).
/// Never computed from process-wide global counter diffs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteReceipt {
    pub receipt_id: String,
    pub request_id: String,
    pub release_id: String,
    pub generation_id: u64,
    pub activation_epoch: u64,
    pub legal_routes: Vec<ComputeRoute>,
    pub rejected_routes: BTreeMap<String, String>,
    pub executed_route: ComputeRoute,
    pub budget_ms: u64,
    pub reserve_ms: u64,
    pub elapsed_ms: f64,
    pub baseline_passes: usize,
    pub recommended_passes: usize,
    pub scheduled_passes: usize,
    pub executed_passes: usize,
    pub visit_histogram: BTreeMap<usize, usize>,
    pub state_boundary_pos: Option<usize>,
    pub choice_boundary_pos: Option<usize>,
    pub prefill_tokens: usize,
    pub replay_tokens: usize,
    pub replay_reason: Option<String>,
    pub decode_tokens: usize,
    pub lm_head_calls: usize,
    pub predictor_batches: usize,
    pub predicted_candidates: usize,
    pub writeback_status: WritebackConsumptionStatus,
    pub writeback_gate_alpha: Option<f32>,
    pub writeback_pre_digest: Option<String>,
    pub writeback_post_digest: Option<String>,
    pub peak_device_bytes: Option<u64>,
    pub device: String,
    pub fallback_reason: Option<String>,
    pub shadow_overhead_ms: Option<f64>,
}

// ============================================================================
// `tv-action-request/v1`, `tv-action-response/v1`, `action-event/v1` (`D01`, `D04`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionCandidateKind {
    Bound,
    NeedsArgs,
    Control,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionRequestMode {
    Shadow,
    Propose,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionCandidateV1 {
    pub action_id: String,
    pub operation: String,
    pub description: String,
    pub object_ref: String,
    pub args_digest: String,
    pub kind: ActionCandidateKind,
    pub cost_estimate_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionRequestV1 {
    pub schema: String,
    pub request_id: String,
    pub question_id: String,
    pub step_id: String,
    pub revision: u64,
    pub catalog_generation: String,
    pub policy_version: String,
    pub profile_digest: String,
    pub expected_release: String,
    pub mode: ActionRequestMode,
    pub domain: String,
    pub goal: String,
    pub observation: String,
    pub history: Vec<String>,
    pub budget_ms: u64,
    pub candidates: Vec<ActionCandidateV1>,
    pub request_digest: String,
}

impl ActionRequestV1 {
    /// Computes canonical `request_digest` over all fields except `request_digest` (`§10.2`).
    pub fn compute_digest(&self) -> CoreResult<String> {
        let val = serde_json::to_value(self)
            .map_err(|_| CoreError::Config("failed to serialize ActionRequestV1"))?;
        canonical_json_sha256_excluding(&val, Some("request_digest"))
    }

    /// Strictly parses raw JSON bytes, rejecting duplicate keys, floating-point integers,
    /// unknown fields, invalid identifier tokens, and mismatched `request_digest`.
    pub fn parse_json_strict(raw: &str, max_candidates_cap: usize) -> CoreResult<Self> {
        reject_duplicate_json_keys(raw)?;
        let raw_val: Value = serde_json::from_str(raw)
            .map_err(|_| CoreError::Config("malformed JSON in tv-action-request/v1"))?;
        reject_float_in_action_request_json(&raw_val)?;
        let req: Self = serde_json::from_value(raw_val.clone())
            .map_err(|_| CoreError::Config("schema violation in tv-action-request/v1"))?;
        req.validate_strict(max_candidates_cap)?;
        let computed = canonical_json_sha256_excluding(&raw_val, Some("request_digest"))?;
        if computed != req.request_digest {
            return Err(CoreError::ArtifactVerify(
                "tv-action-request/v1 request_digest mismatch",
            ));
        }
        Ok(req)
    }

    pub fn validate_strict(&self, max_candidates_cap: usize) -> CoreResult<()> {
        if self.schema != TV_ACTION_REQUEST_SCHEMA_V1 {
            return Err(CoreError::Config("unexpected schema in ActionRequestV1"));
        }
        for tok in [
            &self.request_id,
            &self.question_id,
            &self.step_id,
            &self.catalog_generation,
            &self.policy_version,
            &self.expected_release,
            &self.domain,
        ] {
            if !is_valid_wire_id_token(tok) {
                return Err(CoreError::Config(
                    "invalid identifier token in ActionRequestV1",
                ));
            }
        }
        if !is_valid_lower_sha256(&self.profile_digest)
            || !is_valid_lower_sha256(&self.request_digest)
        {
            return Err(CoreError::Config(
                "invalid lowercase SHA-256 digest in ActionRequestV1",
            ));
        }
        if self.revision > MAX_SAFE_WIRE_UINT
            || !(1..=3_600_000).contains(&self.budget_ms)
            || !validate_text_len(&self.goal, 4096)
            || !validate_text_len(&self.observation, 4096)
            || self.history.len() > 128
            || self.history.iter().any(|h| !validate_text_len(h, 4096))
        {
            return Err(CoreError::Config("field out of range in ActionRequestV1"));
        }
        let cap = max_candidates_cap.min(MAX_ACTION_CANDIDATES_WIRE);
        if self.candidates.len() > cap {
            return Err(CoreError::InvalidLayout(
                "ActionRequestV1 candidates exceed permitted cap (silent truncation refused)",
            ));
        }
        let mut seen_ids = BTreeSet::new();
        for c in &self.candidates {
            if !is_valid_wire_id_token(&c.action_id)
                || !is_valid_wire_id_token(&c.operation)
                || !is_valid_wire_id_token(&c.object_ref)
                || !is_valid_lower_sha256(&c.args_digest)
                || !validate_text_len(&c.description, 4096)
            {
                return Err(CoreError::Config(
                    "invalid candidate field in ActionRequestV1",
                ));
            }
            if let Some(ms) = c.cost_estimate_ms
                && ms > MAX_SAFE_WIRE_UINT
            {
                return Err(CoreError::Config(
                    "candidate cost_estimate_ms exceeds safe uint",
                ));
            }
            if !seen_ids.insert(c.action_id.as_str()) {
                return Err(CoreError::Config(
                    "duplicate candidate action_id in ActionRequestV1",
                ));
            }
        }
        let expected_digest = self.compute_digest()?;
        if expected_digest != self.request_digest {
            return Err(CoreError::ArtifactVerify(
                "ActionRequestV1 request_digest does not match canonical fields",
            ));
        }
        Ok(())
    }
}

fn reject_float_in_action_request_json(v: &Value) -> CoreResult<()> {
    let check_int = |opt: Option<&Value>| -> CoreResult<()> {
        if let Some(val) = opt
            && !val.is_null()
            && val.as_u64().is_none()
        {
            return Err(CoreError::Config(
                "floating-point or negative number rejected in integer wire field",
            ));
        }
        Ok(())
    };
    check_int(v.get("revision"))?;
    check_int(v.get("budget_ms"))?;
    if let Some(arr) = v.get("candidates").and_then(Value::as_array) {
        for c in arr {
            check_int(c.get("cost_estimate_ms"))?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionBackendUsed {
    Direct,
    Linear,
    Jam,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionDecisionStatus {
    Selected,
    Abstain,
    NeedsCandidates,
    Unsupported,
    BudgetExhausted,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionScoreRowV1 {
    pub action_id: String,
    pub rank_score: f64,
    pub choice_prob: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionResponseV1 {
    pub schema: String,
    pub request_id: String,
    pub question_id: String,
    pub step_id: String,
    pub revision: u64,
    pub catalog_generation: String,
    pub policy_version: String,
    pub profile_digest: String,
    pub expected_release: String,
    pub request_digest: String,
    pub generation_id: u64,
    pub executed_release: String,
    pub backend: ActionBackendUsed,
    pub status: ActionDecisionStatus,
    pub reason: String,
    pub selected_id: Option<String>,
    pub scores: Vec<ActionScoreRowV1>,
    pub p_correct: Option<f64>,
    pub calibrator_digest: Option<String>,
    pub fallback_reason: Option<String>,
}

impl ActionResponseV1 {
    pub fn validate_against_request(
        &self,
        req: &ActionRequestV1,
        expected_generation: Option<u64>,
    ) -> CoreResult<()> {
        if self.schema != TV_ACTION_RESPONSE_SCHEMA_V1 {
            return Err(CoreError::Config("unexpected schema in ActionResponseV1"));
        }
        if self.request_id != req.request_id
            || self.question_id != req.question_id
            || self.step_id != req.step_id
            || self.revision != req.revision
            || self.catalog_generation != req.catalog_generation
            || self.policy_version != req.policy_version
            || self.profile_digest != req.profile_digest
            || self.expected_release != req.expected_release
            || self.request_digest != req.request_digest
        {
            return Err(CoreError::ArtifactVerify(
                "ActionResponseV1 lineage or snapshot metadata mismatch against request",
            ));
        }
        if self.generation_id > MAX_SAFE_WIRE_UINT {
            return Err(CoreError::Config("generation_id exceeds safe uint"));
        }
        if let Some(exp_gen) = expected_generation
            && self.generation_id != exp_gen
        {
            return Err(CoreError::ArtifactVerify(
                "ActionResponseV1 generation_id mismatch",
            ));
        }
        if self.executed_release != req.expected_release {
            return Err(CoreError::ArtifactVerify(
                "ActionResponseV1 executed_release does not match expected_release",
            ));
        }
        if !is_valid_wire_id_token(&self.reason) {
            return Err(CoreError::Config(
                "invalid reason token in ActionResponseV1",
            ));
        }
        if let Some(ref fb) = self.fallback_reason
            && !is_valid_wire_id_token(fb)
        {
            return Err(CoreError::Config("invalid fallback_reason token"));
        }
        if (self.status == ActionDecisionStatus::Selected) != self.selected_id.is_some() {
            return Err(CoreError::Config(
                "ActionResponseV1 selected status must iff selected_id is present",
            ));
        }
        if (self.status == ActionDecisionStatus::NeedsCandidates) != req.candidates.is_empty() {
            return Err(CoreError::Config(
                "ActionResponseV1 needs_candidates status mismatch with empty candidates",
            ));
        }
        if self.p_correct.is_none() != self.calibrator_digest.is_none() {
            return Err(CoreError::ArtifactVerify(
                "ActionResponseV1 p_correct and calibrator_digest must both be set or both null",
            ));
        }
        if let Some(p) = self.p_correct
            && (!p.is_finite() || !(0.0..=1.0).contains(&p))
        {
            return Err(CoreError::NumericalFault("p_correct out of [0, 1]"));
        }
        if let Some(ref cd) = self.calibrator_digest
            && !is_valid_lower_sha256(cd)
        {
            return Err(CoreError::Config("invalid calibrator_digest SHA-256"));
        }

        if !self.scores.is_empty() {
            if self.scores.len() != req.candidates.len()
                || self
                    .scores
                    .iter()
                    .zip(req.candidates.iter())
                    .any(|(s, c)| s.action_id != c.action_id)
            {
                return Err(CoreError::InvalidLayout(
                    "ActionResponseV1 scores must preserve exact request candidate order and IDs",
                ));
            }
            if self.backend == ActionBackendUsed::None {
                return Err(CoreError::Config(
                    "ActionResponseV1 backend cannot be `none` when scores are present",
                ));
            }
            if self.scores.iter().any(|s| !s.rank_score.is_finite()) {
                return Err(CoreError::NumericalFault("non-finite rank_score"));
            }
            let any_prob = self.scores.iter().any(|s| s.choice_prob.is_some());
            if any_prob {
                let mut mass = 0.0_f64;
                for s in &self.scores {
                    let Some(p) = s.choice_prob else {
                        return Err(CoreError::Config("partial choice_prob vector"));
                    };
                    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                        return Err(CoreError::NumericalFault("choice_prob out of [0, 1]"));
                    }
                    mass += p;
                }
                if (mass - 1.0).abs() >= 1e-6 {
                    return Err(CoreError::NumericalFault(
                        "ActionResponseV1 choice_prob mass does not sum to 1 within 1e-6",
                    ));
                }
            }
            if self.status == ActionDecisionStatus::Selected {
                if self.scores.len() <= 1 {
                    return Err(CoreError::Config(
                        "single-candidate set cannot return `selected` status (must abstain)",
                    ));
                }
                let best_score = self
                    .scores
                    .iter()
                    .map(|s| s.rank_score)
                    .fold(f64::NEG_INFINITY, f64::max);
                let tie_count = self
                    .scores
                    .iter()
                    .filter(|s| (s.rank_score - best_score).abs() <= 1e-12)
                    .count();
                if tie_count != 1 {
                    return Err(CoreError::Config(
                        "tied top rank_score must abstain rather than select arbitrarily",
                    ));
                }
                let best_row = self
                    .scores
                    .iter()
                    .find(|s| (s.rank_score - best_score).abs() <= 1e-12)
                    .ok_or(CoreError::NumericalFault("missing modal score row"))?;
                if self.selected_id.as_deref() != Some(best_row.action_id.as_str()) {
                    return Err(CoreError::Config(
                        "selected_id does not match unique argmax rank_score",
                    ));
                }
                if any_prob {
                    let max_p = self
                        .scores
                        .iter()
                        .filter_map(|s| s.choice_prob)
                        .fold(f64::NEG_INFINITY, f64::max);
                    if best_row
                        .choice_prob
                        .is_none_or(|bp| (bp - max_p).abs() > 1e-12)
                    {
                        return Err(CoreError::Config(
                            "choice_prob maximum disagrees with rank_score maximum",
                        ));
                    }
                }
            }
        } else if self.status == ActionDecisionStatus::Selected || self.p_correct.is_some() {
            return Err(CoreError::Config(
                "empty scores cannot claim `selected` status or non-null p_correct",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionEventOutcome {
    ShadowOnly,
    Declined,
    Pending,
    Success,
    Failure,
    Unknown,
    Cancelled,
    ComponentSelected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionEventSource {
    Teacher,
    PolicySample,
    Greedy,
    External,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionEventV1 {
    pub schema: String,
    pub request_id: String,
    pub step_id: String,
    pub request_digest: String,
    pub family_id: String,
    pub trajectory_id: String,
    pub action_group_id: String,
    pub subdecision_index: u64,
    pub tool_call_id: Option<String>,
    pub actual_id: Option<String>,
    pub outcome: ActionEventOutcome,
    pub source: ActionEventSource,
    pub behavior_logp: Option<f64>,
    pub policy_digest: Option<String>,
    pub cutoff_event: u64,
    pub execution_event: Option<u64>,
    pub successor_event: Option<u64>,
    pub successor_ref: Option<String>,
    pub elapsed_ms: Option<u64>,
    pub terminal: bool,
    pub truncated: bool,
    pub reward: Option<f64>,
    pub reward_evidence: Option<String>,
}

/// Validates a complete `(ActionRequestV1, ActionResponseV1, ActionEventV1)` triplet against
/// every causal, lineage, calibration, shadow, and RL behavior-policy rule (`D01`, `D04`, `D05`).
pub fn validate_action_wire_triplet(
    req: &ActionRequestV1,
    resp: &ActionResponseV1,
    evt: &ActionEventV1,
    expected_generation: Option<u64>,
    max_candidates_cap: usize,
) -> CoreResult<()> {
    req.validate_strict(max_candidates_cap)?;
    resp.validate_against_request(req, expected_generation)?;

    if evt.schema != TV_ACTION_EVENT_SCHEMA_V1 {
        return Err(CoreError::Config("unexpected schema in ActionEventV1"));
    }
    if evt.request_id != req.request_id
        || evt.step_id != req.step_id
        || evt.request_digest != req.request_digest
    {
        return Err(CoreError::ArtifactVerify(
            "ActionEventV1 lineage mismatch against request",
        ));
    }
    for tok in [&evt.family_id, &evt.trajectory_id, &evt.action_group_id] {
        if !is_valid_wire_id_token(tok) {
            return Err(CoreError::Config(
                "invalid family/trajectory/group ID in ActionEventV1",
            ));
        }
    }
    if evt.subdecision_index > MAX_SAFE_WIRE_UINT || evt.cutoff_event > MAX_SAFE_WIRE_UINT {
        return Err(CoreError::Config("event index exceeds safe uint"));
    }
    if evt.terminal && evt.truncated {
        return Err(CoreError::Config(
            "ActionEventV1 cannot be simultaneously terminal and truncated",
        ));
    }
    if evt.reward.is_none() != evt.reward_evidence.is_none() {
        return Err(CoreError::Config(
            "ActionEventV1 reward requires matching reward_evidence SHA-256",
        ));
    }
    if let Some(r) = evt.reward
        && !r.is_finite()
    {
        return Err(CoreError::NumericalFault(
            "non-finite reward in ActionEventV1",
        ));
    }
    if let Some(ref re) = evt.reward_evidence
        && !is_valid_lower_sha256(re)
    {
        return Err(CoreError::Config("invalid reward_evidence SHA-256"));
    }
    if req.mode == ActionRequestMode::Shadow && evt.outcome != ActionEventOutcome::ShadowOnly {
        return Err(CoreError::Config(
            "shadow mode request cannot produce non-shadow_only execution outcome",
        ));
    }
    if evt.outcome == ActionEventOutcome::ComponentSelected
        && resp.status != ActionDecisionStatus::Selected
    {
        return Err(CoreError::Config(
            "component_selected outcome requires selected response status",
        ));
    }
    if matches!(
        evt.outcome,
        ActionEventOutcome::Success | ActionEventOutcome::Failure | ActionEventOutcome::Unknown
    ) {
        if resp.status != ActionDecisionStatus::Selected || evt.actual_id != resp.selected_id {
            return Err(CoreError::ArtifactVerify(
                "executed ActionEventV1 actual_id must match selected_id",
            ));
        }
        let act_id = evt
            .actual_id
            .as_deref()
            .ok_or(CoreError::Config("missing actual_id"))?;
        let cand = req
            .candidates
            .iter()
            .find(|c| c.action_id == act_id)
            .ok_or(CoreError::Config("actual_id not in request candidates"))?;
        if cand.kind != ActionCandidateKind::Bound
            || resp.p_correct.is_none()
            || evt.tool_call_id.is_none()
        {
            return Err(CoreError::Config(
                "executed candidate must be `bound` with calibrated p_correct and tool_call_id",
            ));
        }
        let exec_ev = evt.execution_event.ok_or(CoreError::Config(
            "executed event missing execution_event timestamp",
        ))?;
        if exec_ev <= evt.cutoff_event {
            return Err(CoreError::Config(
                "causal violation: execution_event must be strictly > cutoff_event",
            ));
        }
        if evt.successor_event.is_none() != evt.successor_ref.is_none() {
            return Err(CoreError::Config(
                "successor_event and successor_ref must both be present or both null",
            ));
        }
        if let Some(se) = evt.successor_event
            && se < exec_ev
        {
            return Err(CoreError::Config(
                "causal violation: successor_event cannot precede execution_event",
            ));
        }
        if evt.outcome == ActionEventOutcome::Unknown && (evt.reward.is_some() || evt.terminal) {
            return Err(CoreError::Config(
                "unknown execution outcome cannot assign final reward or terminal=true before reconciliation",
            ));
        }
    } else if evt.actual_id.is_some()
        || evt.execution_event.is_some()
        || evt.successor_event.is_some()
        || evt.successor_ref.is_some()
        || evt.reward.is_some()
        || evt.elapsed_ms.is_some()
    {
        return Err(CoreError::Config(
            "non-executed ActionEventV1 must have null actual_id, execution/successor events, reward, and elapsed_ms",
        ));
    }

    if evt.source == ActionEventSource::PolicySample {
        let Some(lp) = evt.behavior_logp else {
            return Err(CoreError::Config(
                "policy_sample event requires non-null behavior_logp",
            ));
        };
        if !lp.is_finite() || lp > 0.0 {
            return Err(CoreError::NumericalFault(
                "behavior_logp must be finite and <= 0",
            ));
        }
        let Some(ref pd) = evt.policy_digest else {
            return Err(CoreError::Config(
                "policy_sample event requires policy_digest",
            ));
        };
        if !is_valid_lower_sha256(pd) {
            return Err(CoreError::Config("invalid policy_digest SHA-256"));
        }
    } else if evt.behavior_logp.is_some() {
        return Err(CoreError::Config(
            "greedy/teacher/external event must not fabricate behavior_logp",
        ));
    }
    Ok(())
}

// ============================================================================
// Unified `tv-native-request/v1`, `tv-native-recipe/v1` & `tv-native-composite/v1` (`§9–§10`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeRequestMode {
    Auto,
    Text,
    Choose,
    Forecast,
    Shadow,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NativeRequestInput {
    Messages { messages: Vec<NativeChatMessage> },
    Action { action: Box<ActionRequestV1> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeRequestV1 {
    pub schema: String,
    pub model: String,
    pub request_id: String,
    pub expected_release: String,
    pub mode: NativeRequestMode,
    pub input: NativeRequestInput,
    pub deadline_ms: u64,
    pub max_new_tokens: usize,
    pub allow_text: bool,
}

impl NativeRequestV1 {
    pub fn validate_strict(&self, max_candidates_cap: usize) -> CoreResult<u64> {
        if self.schema != TV_NATIVE_REQUEST_SCHEMA_V1 {
            return Err(CoreError::Config("unexpected schema in NativeRequestV1"));
        }
        if !is_valid_wire_id_token(&self.model)
            || !is_valid_wire_id_token(&self.request_id)
            || !is_valid_wire_id_token(&self.expected_release)
        {
            return Err(CoreError::Config("invalid ID token in NativeRequestV1"));
        }
        if self.deadline_ms == 0 || self.deadline_ms > 3_600_000 {
            return Err(CoreError::Config("deadline_ms out of [1, 3600000]"));
        }
        match &self.input {
            NativeRequestInput::Messages { messages } => {
                if messages.is_empty() || messages.iter().any(|m| m.content.trim().is_empty()) {
                    return Err(CoreError::Config(
                        "messages input requires at least one non-empty message",
                    ));
                }
                if !self.allow_text && self.mode == NativeRequestMode::Text {
                    return Err(CoreError::Config(
                        "mode `text` is illegal when allow_text == false",
                    ));
                }
                Ok(self.deadline_ms)
            }
            NativeRequestInput::Action { action } => {
                action.validate_strict(max_candidates_cap)?;
                if action.request_id != self.request_id
                    || action.expected_release != self.expected_release
                {
                    return Err(CoreError::Config(
                        "outer request_id / expected_release mismatch with inner ActionRequestV1",
                    ));
                }
                Ok(self.deadline_ms.min(action.budget_ms))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOutputKind {
    Choice,
    Text,
    Clarify,
    Abstain,
    Forecast,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeResponseV1 {
    pub schema: String,
    pub request_id: String,
    pub executed_release: String,
    pub generation_id: u64,
    pub activation_epoch: u64,
    pub kind: NativeOutputKind,
    pub payload: Value,
    pub receipt_id: String,
    pub route_receipt: RouteReceipt,
}

/// Authoritative native recipe (`tv-native-recipe/v1`, `§10.4`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeRecipeTaps {
    pub state: String,
    pub choice: String,
    pub language: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRecipeTrunk {
    pub physical_layers: usize,
    pub core_start: usize,
    pub core_end_exclusive: usize,
    pub generation_passes: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRecipeDirect {
    pub kind: String,
    pub max_choices: usize,
    pub action_dim: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRecipeForecast {
    pub kind: String,
    pub profile: String,
    pub dim: usize,
    pub latent_dim: usize,
    pub history_steps: usize,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRecipeRouting {
    pub allow: Vec<ComputeRoute>,
    pub max_predictions: u8,
    pub allow_remote: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRecipeWriteback {
    pub enabled: bool,
    pub layer: usize,
    pub from_pass: usize,
    pub to_pass: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeRecipeV1 {
    pub schema: String,
    #[serde(default)]
    pub example_only: bool,
    pub family: String,
    pub source: String,
    pub topology: String,
    pub backbone_owner: String,
    pub grammar: String,
    pub taps: NativeRecipeTaps,
    pub trunk: NativeRecipeTrunk,
    pub direct: NativeRecipeDirect,
    pub forecast: NativeRecipeForecast,
    pub routing: NativeRecipeRouting,
    pub writeback: NativeRecipeWriteback,
}

impl NativeRecipeV1 {
    pub fn validate_for_build(&self, allow_example: bool) -> CoreResult<()> {
        if self.schema != TV_NATIVE_RECIPE_SCHEMA_V1 {
            return Err(CoreError::Config("unexpected schema in NativeRecipeV1"));
        }
        if self.example_only && !allow_example {
            return Err(CoreError::Config(
                "recipe has `example_only: true`; bind real paths and clear example_only before production build",
            ));
        }
        if self.backbone_owner.trim().is_empty()
            || self.source.trim().is_empty()
            || self.routing.allow_remote
        {
            return Err(CoreError::Config(
                "NativeRecipeV1 requires non-empty backbone_owner/source and allow_remote=false",
            ));
        }
        let expected_jam_dim = match self.forecast.profile.as_str() {
            "jam-libero-small" => Some(384_usize),
            "jam-robotwin-base" => Some(768_usize),
            "linear-only" => Some(0_usize),
            _ => None,
        };
        if expected_jam_dim != Some(self.forecast.dim) {
            return Err(CoreError::InvalidLayout(
                "NativeRecipeV1 forecast.dim does not match forecast.profile",
            ));
        }
        if self.direct.max_choices == 0 || self.direct.max_choices > MAX_ACTION_CANDIDATES_WIRE {
            return Err(CoreError::InvalidLayout(
                "NativeRecipeV1 direct.max_choices must lie in 1..=255",
            ));
        }
        if self.trunk.generation_passes.is_empty() {
            return Err(CoreError::Config(
                "NativeRecipeV1 trunk.generation_passes must be non-empty",
            ));
        }
        Ok(())
    }
}

/// Member file record inside `native.json` (`§9.2`: `native.json` MUST NOT list itself).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeMemberFileRecord {
    pub relative_path: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub role: String,
}

/// Immutable `tv-native-composite/v1` release root manifest (`native.json`, `§9.2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeCompositeManifestV1 {
    pub schema: String,
    pub release_id: String,
    pub entry: String,
    pub family: String,
    pub backbone_owner: String,
    pub components: BTreeMap<String, String>,
    pub readouts: BTreeMap<String, String>,
    pub generation_passes: Vec<usize>,
    pub predictor: String,
    pub external_model_reads: bool,
    pub context_baseline_tokens: usize,
    pub model_content_digest: String,
    pub calibrator_for_model_digest: Option<String>,
    pub bundle_digest: String,
    pub capabilities: Vec<CapabilityKey>,
    pub files: Vec<NativeMemberFileRecord>,
}

impl NativeCompositeManifestV1 {
    pub fn validate_strict(&self) -> CoreResult<()> {
        if self.schema != TV_NATIVE_COMPOSITE_SCHEMA_V1 {
            return Err(CoreError::ArtifactVerify(
                "unexpected schema in native.json (expected tv-native-composite/v1)",
            ));
        }
        if !is_valid_wire_id_token(&self.release_id)
            || self.entry != "native.forward"
            || self.backbone_owner.trim().is_empty()
            || self.external_model_reads
        {
            return Err(CoreError::ArtifactVerify(
                "native.json violates single-owner offline entry contract",
            ));
        }
        if self.context_baseline_tokens < crate::plan::DEFAULT_CONTEXT_BASELINE_1M {
            return Err(CoreError::Config(
                "native.json context_baseline_tokens must be >= 1,048,576 (1M baseline rule)",
            ));
        }
        for req_comp in ["direct", "forecast", "router", "language"] {
            if !self.components.contains_key(req_comp) {
                return Err(CoreError::ArtifactVerify(
                    "native.json missing required head/component binding",
                ));
            }
        }
        if !self.components.contains_key(&self.backbone_owner) {
            return Err(CoreError::ArtifactVerify(
                "native.json missing declared backbone_owner component",
            ));
        }
        let lang_ref = &self.components["language"];
        if !lang_ref.starts_with(&format!("{}#", self.backbone_owner)) {
            return Err(CoreError::ArtifactVerify(
                "language head must belong to the single declared backbone_owner",
            ));
        }
        if !is_valid_lower_sha256(&self.model_content_digest)
            || !is_valid_lower_sha256(&self.bundle_digest)
        {
            return Err(CoreError::ArtifactVerify(
                "native.json missing valid model_content_digest or bundle_digest",
            ));
        }
        if let Some(ref cal_for) = self.calibrator_for_model_digest
            && cal_for != &self.model_content_digest
        {
            return Err(CoreError::ArtifactVerify(
                "stale calibration in native.json: calibrator_for_model_digest != model_content_digest",
            ));
        }
        let mut seen = BTreeSet::new();
        for f in &self.files {
            if f.relative_path == "native.json"
                || f.relative_path.starts_with('/')
                || f.relative_path.contains("..")
            {
                return Err(CoreError::ArtifactVerify(
                    "native.json member file list contains self, absolute path, or `..` traversal",
                ));
            }
            if !is_valid_lower_sha256(&f.sha256) || !seen.insert(f.relative_path.as_str()) {
                return Err(CoreError::ArtifactVerify(
                    "native.json member file has invalid sha256 or duplicate path",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn action_wire_digest_and_triplet_validator_match_kit_positive_and_negative_rules() {
        let tool_req_raw = r#"{
  "schema": "tv-action-request/v1",
  "request_id": "tool-001",
  "question_id": "next_action",
  "step_id": "s3",
  "revision": 7,
  "catalog_generation": "catalog-9",
  "policy_version": "r2",
  "profile_digest": "4cc41743be8b3ad2a47e23f44e62a05ba8c6d077bf11590b9409c00fe387b80a",
  "expected_release": "local-test-1",
  "mode": "propose",
  "domain": "tools",
  "goal": "定位失败的构建步骤",
  "observation": "任务 9 失败，7 成功",
  "history": [],
  "budget_ms": 900,
  "candidates": [
    {
      "action_id": "a",
      "operation": "read_log",
      "description": "读取失败的构建日志",
      "object_ref": "job-9",
      "args_digest": "ef689f8efd04d5fa9a8489fa15c40a858f32916eb3955a07a2362316cb2edbb0",
      "kind": "bound",
      "cost_estimate_ms": 40
    },
    {
      "action_id": "b",
      "operation": "read_log",
      "description": "读取成功的构建日志",
      "object_ref": "job-7",
      "args_digest": "e5f742a76569edfa473aff93e7166b0acde26f30d111a2d2e0913ac371518469",
      "kind": "bound",
      "cost_estimate_ms": 40
    }
  ],
  "request_digest": "bb6becb073981f4b69e89f10aa45d652a5847e194ce507b6c4c8a56d19dbadfa"
}"#;
        let req = ActionRequestV1::parse_json_strict(tool_req_raw, 255).unwrap();
        assert_eq!(
            req.compute_digest().unwrap(),
            "bb6becb073981f4b69e89f10aa45d652a5847e194ce507b6c4c8a56d19dbadfa"
        );

        let resp = ActionResponseV1 {
            schema: TV_ACTION_RESPONSE_SCHEMA_V1.into(),
            request_id: "tool-001".into(),
            question_id: "next_action".into(),
            step_id: "s3".into(),
            revision: 7,
            catalog_generation: "catalog-9".into(),
            policy_version: "r2".into(),
            profile_digest: "4cc41743be8b3ad2a47e23f44e62a05ba8c6d077bf11590b9409c00fe387b80a"
                .into(),
            expected_release: "local-test-1".into(),
            request_digest: req.request_digest.clone(),
            generation_id: 21,
            executed_release: "local-test-1".into(),
            backend: ActionBackendUsed::Direct,
            status: ActionDecisionStatus::Selected,
            reason: "ok".into(),
            selected_id: Some("a".into()),
            scores: vec![
                ActionScoreRowV1 {
                    action_id: "a".into(),
                    rank_score: 2.0,
                    choice_prob: Some(0.8),
                },
                ActionScoreRowV1 {
                    action_id: "b".into(),
                    rank_score: 1.0,
                    choice_prob: Some(0.2),
                },
            ],
            p_correct: Some(0.82),
            calibrator_digest: Some(
                "aaf59c5fb42a5ca48515654d082679b7d171cd5d6e6ab88c96925addf4d6da88".into(),
            ),
            fallback_reason: None,
        };
        let evt = ActionEventV1 {
            schema: TV_ACTION_EVENT_SCHEMA_V1.into(),
            request_id: "tool-001".into(),
            step_id: "s3".into(),
            request_digest: req.request_digest.clone(),
            family_id: "sandbox.tools".into(),
            trajectory_id: "ep.tool".into(),
            action_group_id: "g3".into(),
            subdecision_index: 0,
            tool_call_id: Some("t3".into()),
            actual_id: Some("a".into()),
            outcome: ActionEventOutcome::Success,
            source: ActionEventSource::Greedy,
            behavior_logp: None,
            policy_digest: None,
            cutoff_event: 8,
            execution_event: Some(9),
            successor_event: Some(10),
            successor_ref: Some("s4".into()),
            elapsed_ms: Some(41),
            terminal: false,
            truncated: false,
            reward: None,
            reward_evidence: None,
        };
        validate_action_wire_triplet(&req, &resp, &evt, Some(21), 255).unwrap();

        // Negative controls: tie, permutation, greedy fake logp, shadow execution, causal inversion, float revision
        let mut tied_resp = resp.clone();
        tied_resp.scores[1].rank_score = 2.0;
        assert!(validate_action_wire_triplet(&req, &tied_resp, &evt, Some(21), 255).is_err());

        let mut perm_resp = resp.clone();
        perm_resp.scores.reverse();
        assert!(validate_action_wire_triplet(&req, &perm_resp, &evt, Some(21), 255).is_err());

        let mut fake_logp_evt = evt.clone();
        fake_logp_evt.behavior_logp = Some(-0.2);
        assert!(validate_action_wire_triplet(&req, &resp, &fake_logp_evt, Some(21), 255).is_err());

        let mut causal_evt = evt.clone();
        causal_evt.execution_event = Some(8);
        assert!(validate_action_wire_triplet(&req, &resp, &causal_evt, Some(21), 255).is_err());

        let float_rev = tool_req_raw.replace("\"revision\": 7", "\"revision\": 7.0");
        assert!(ActionRequestV1::parse_json_strict(&float_rev, 255).is_err());
    }
}
