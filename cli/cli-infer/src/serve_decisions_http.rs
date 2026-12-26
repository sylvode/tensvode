//! System-1 decision serving (`POST /v1/decisions`), first-token `logprobs` (`localdive` /
//! `freefall` compatibility), `StateTick -> JevPreJudge / ActionStreamLine` Loop-1 evaluation,
//! and extended J1 identity digests (`compose_graph_sha256`, `jev_head_sha256`, `quant_codec`,
//! `abliteration_patch_sha256`) for `tv serve` (`T4.2`, `T4.3`, `T4.4`).

use std::collections::HashMap;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_core_types::TokenId;
use tensvode_engine_sdk::EvalInspectionApi;
use tensvode_model_head::{
    BoundedDecisionRequest, JevMoRDecisionHead, NUM_BOUNDED_PREJUDGMENT_QUERIES,
    NUM_JEV_DOMAIN_OBJECTIVES, TV_COMPOSE_JEV_SCHEMA_V2,
};
use tensvode_model_ir::sha256_hex;
use tensvode_server_stream::StateTickOutcome;

use super::{ServeBackend, ServerState, write_http_response, write_json_error, write_json_string};

const DEFAULT_JEV_HIDDEN_DIM: usize = 16;
const DEFAULT_JEV_ACTION_DIM: usize = 8;

/// Extended J1 identity metadata exposed on `/health` and `/v1/models`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ExtendedServeIdentityDigests {
    pub compose_graph_sha256: Option<String>,
    pub jev_head_sha256: Option<String>,
    pub jev_head_source: Option<&'static str>,
    pub writeback_enabled: bool,
    pub writeback_site: Option<String>,
    pub quant_codec: Option<String>,
    pub abliteration_patch_sha256: Option<String>,
}

/// Per-session Zone A / Zone C ephemeral perception tick tracker for `StateTick (0x11)`.
#[derive(Clone, Debug, Default)]
struct EphemeralTickState {
    last_committed_rev: Option<u64>,
    last_committed_input_digest: Option<String>,
    last_committed_outcome: Option<StateTickOutcome>,
    zone_c_rewrites: u64,
    last_partial_text: String,
    zone_a_prefix_text: String,
    zone_a_tokens: Vec<u32>,
    zone_c_start_pos: usize,
}

/// Resident System-1 `JevMoRDecisionHead` runtime attached to [`ServerState`].
pub(crate) struct LiveDecisionRuntime {
    #[allow(dead_code)]
    head: Option<JevMoRDecisionHead>,
    #[allow(dead_code)]
    jev_head_sha256: Option<String>,
    #[allow(dead_code)]
    jev_head_source: Option<&'static str>,
    #[allow(dead_code)]
    writeback_enabled: bool,
    #[allow(dead_code)]
    writeback_site: Option<String>,
    #[allow(dead_code)]
    compose_graph_sha256: Option<String>,
    #[allow(dead_code)]
    abliteration_patch_sha256: Option<String>,
    tick_sessions: Mutex<HashMap<String, EphemeralTickState>>,
}

impl LiveDecisionRuntime {
    pub(crate) fn from_generation_lease(
        lease: std::sync::Arc<super::serve_forecasts_http::GenerationDecisionLease>,
    ) -> Self {
        Self {
            head: lease.head.as_deref().cloned(),
            jev_head_sha256: lease.jev_head_sha256.clone(),
            jev_head_source: lease.jev_head_source,
            writeback_enabled: lease.writeback_enabled,
            writeback_site: lease.writeback_site.clone(),
            compose_graph_sha256: lease.compose_graph_sha256.clone(),
            abliteration_patch_sha256: lease.abliteration_patch_sha256.clone(),
            tick_sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Initializes the System-1 decision runtime without a backend-embedded head (used by tests
    /// and non-TVQPACK direct paths).
    #[allow(dead_code)]
    pub(crate) fn from_options_and_compose_checked(
        compose_semantic_digest: &str,
        cli_head_path: Option<&Path>,
        allow_builtin_jev: bool,
    ) -> CoreResult<Self> {
        let dummy_backend =
            ServeBackend::Tier0(Box::new(tensvode_engine_sdk::create_tier0_engine()));
        let lease = super::serve_forecasts_http::resolve_generation_decision_lease(
            compose_semantic_digest,
            cli_head_path,
            allow_builtin_jev,
            &dummy_backend,
            0,
            "gen-0:direct".to_string(),
        )?;
        Ok(Self::from_generation_lease(std::sync::Arc::new(lease)))
    }

    #[allow(dead_code)]
    pub(crate) fn require_mounted_head(&self) -> CoreResult<(&JevMoRDecisionHead, &str)> {
        match (self.head.as_ref(), self.jev_head_sha256.as_deref()) {
            (Some(h), Some(sha)) => Ok((h, sha)),
            _ => Err(CoreError::Unsupported(
                "JEV decision head is not mounted: pass --jev-head <bundle_dir>, load a fused TVQPACK with embedded JEV head, or set TV_JEV_HEAD_PATH",
            )),
        }
    }

    #[allow(dead_code)]
    pub(super) fn identity_digests(&self, quant_label: &str) -> ExtendedServeIdentityDigests {
        let quant_codec = (!quant_label.trim().is_empty()).then(|| quant_label.to_string());
        ExtendedServeIdentityDigests {
            compose_graph_sha256: self.compose_graph_sha256.clone(),
            jev_head_sha256: self.jev_head_sha256.clone(),
            jev_head_source: self.jev_head_source,
            writeback_enabled: self.writeback_enabled,
            writeback_site: self.writeback_site.clone(),
            quant_codec,
            abliteration_patch_sha256: self.abliteration_patch_sha256.clone(),
        }
    }

    /// Pins Zone-A system/shared prefix in L1 KV cache on `SessionInit` so subsequent `StateTick`
    /// frames can roll back in O(1) to `zone_c_start_pos` and prefill only the Zone-C delta.
    pub(crate) fn pin_session_zone_a(
        &self,
        rt_session_id: &str,
        backend: &ServeBackend,
        system_prompt: Option<&str>,
        shared_prefix_hint: Option<&str>,
    ) {
        let sys = system_prompt.map(str::trim).filter(|s| !s.is_empty());
        let hint = shared_prefix_hint.map(str::trim).filter(|s| !s.is_empty());
        let prefix_text = match (sys, hint) {
            (Some(s), Some(h)) => format!("{s}\n{h}\n"),
            (Some(s), None) => format!("{s}\n"),
            (None, Some(h)) => format!("{h}\n"),
            (None, None) => String::new(),
        };
        let (tokens, pinned_len) = if prefix_text.is_empty() {
            (Vec::new(), 0)
        } else {
            match backend {
                ServeBackend::Inkling2(engine) => engine
                    .pin_zone_a_prefix_text(&prefix_text)
                    .unwrap_or_else(|_| (Vec::new(), 0)),
                ServeBackend::TvqPack(pkg) => pkg
                    .real_inkling2_engine()
                    .and_then(|ink2| ink2.pin_zone_a_prefix_text(&prefix_text).ok())
                    .unwrap_or_else(|| (Vec::new(), 0)),
                _ => (Vec::new(), 0),
            }
        };
        if let Ok(mut map) = self.tick_sessions.lock() {
            let entry = map.entry(rt_session_id.to_string()).or_default();
            entry.zone_a_prefix_text = prefix_text;
            entry.zone_a_tokens = tokens;
            entry.zone_c_start_pos = pinned_len;
        }
    }

    /// Evaluates an incoming `StateTick` (`0x11`) ephemeral perception frame on Loop-1, updating
    /// the session's Zone C perception ring (`frame_rev`) and returning `JevPreJudge` (`0x12`)
    /// plus an optional 1-line-per-action `ActionStreamLine` (`0x13`).
    #[allow(dead_code)]
    pub(crate) fn evaluate_state_tick(
        &self,
        rt_session_id: &str,
        backend: &ServeBackend,
        payload: &[u8],
    ) -> CoreResult<StateTickOutcome> {
        let arc_h = self.head.clone().map(std::sync::Arc::new);
        let fallback_lease = super::serve_forecasts_http::GenerationDecisionLease {
            generation_id: 0,
            cache_namespace: "gen-0:default".to_string(),
            forecast_runtime: arc_h
                .clone()
                .map(super::serve_forecasts_v3::MountedForecastRuntime::LegacyMorV2),
            head: arc_h,
            jev_head_sha256: self.jev_head_sha256.clone(),
            jev_head_source: self.jev_head_source,
            writeback_enabled: self.writeback_enabled,
            online_writeback_enabled: false,
            writeback_site: self.writeback_site.clone(),
            compose_graph_sha256: self.compose_graph_sha256.clone(),
            abliteration_patch_sha256: self.abliteration_patch_sha256.clone(),
        };
        self.evaluate_state_tick_with_lease(rt_session_id, backend, &fallback_lease, payload)
    }

    /// Evaluates an incoming `StateTick` (`0x11`) on an immutable session snapshot, then atomically
    /// CAS-commits the revision only after scoring succeeds (idempotent replay on identical
    /// committed `frame_rev` including `frame_rev == 0`, fail-closed on conflicting payload or
    /// stale revision, and mutually exclusive `act` vs `escalate` semantics).
    pub(crate) fn evaluate_state_tick_with_lease(
        &self,
        rt_session_id: &str,
        backend: &ServeBackend,
        lease: &super::serve_forecasts_http::GenerationDecisionLease,
        payload: &[u8],
    ) -> CoreResult<StateTickOutcome> {
        let t0 = Instant::now();
        let val: Value = serde_json::from_slice(payload).map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "StateTick",
                format!("invalid StateTick JSON payload: {e}"),
            )
        })?;
        if !val.is_object() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "StateTick",
                "StateTick payload must be a JSON object",
            ));
        }
        let frame_rev = val
            .get("frame_rev")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "StateTick",
                    "StateTick missing non-negative integer `frame_rev`",
                )
            })?;
        let partial_text = match val.get("partial_text") {
            Some(Value::String(s)) => s.as_str(),
            Some(Value::Null) | None => "",
            Some(_) => {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "StateTick",
                    "StateTick `partial_text` must be a string or null",
                ));
            }
        };
        let ax_delta = match val.get("ax_delta") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };

        let candidates: Vec<String> = match parse_strict_string_options(&val).map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "StateTick",
                e.to_string(),
            )
        })? {
            Some(v) => v,
            None => vec![
                "respond_concise".to_string(),
                "wait_for_more".to_string(),
                "escalate_deep".to_string(),
            ],
        };
        let act_min_conf = parse_optional_unit_threshold(&val, "act_min_confidence")?;
        let escalate_thresh = parse_optional_unit_threshold(&val, "escalate_threshold")?;
        let (mounted_head, mounted_sha, head_source) = lease.require_mounted_head()?;
        let input_digest = sha256_hex(
            format!(
                "{frame_rev}|{partial_text}|{ax_delta}|{}|{:?}|{:?}|{}|{mounted_sha}",
                candidates.join("\x1f"),
                act_min_conf,
                escalate_thresh,
                lease.generation_id
            )
            .as_bytes(),
        );

        // 1. Read immutable session snapshot WITHOUT mutating committed state.
        let (snap_rev, next_zone_c_rewrites, zone_a_tokens, zone_a_text) = {
            let map = self
                .tick_sessions
                .lock()
                .map_err(|_| CoreError::IoError("tick_sessions lock poisoned".to_string()))?;
            if let Some(entry) = map.get(rt_session_id) {
                if let Some(prev_rev) = entry.last_committed_rev {
                    if frame_rev < prev_rev {
                        return Err(CoreError::realtime(
                            RealtimeErrorCode::FrameProtocolViolation,
                            "StateTick",
                            format!("stale StateTick frame_rev={frame_rev} < active={prev_rev}"),
                        ));
                    }
                    if frame_rev == prev_rev {
                        if entry.last_committed_input_digest.as_deref()
                            == Some(input_digest.as_str())
                            && let Some(cached) = entry.last_committed_outcome.clone()
                        {
                            return Ok(cached);
                        }
                        return Err(CoreError::realtime(
                            RealtimeErrorCode::FrameProtocolViolation,
                            "StateTick",
                            format!(
                                "conflicting StateTick replay for already-committed frame_rev={frame_rev}"
                            ),
                        ));
                    }
                }
                (
                    entry.last_committed_rev,
                    entry.zone_c_rewrites.saturating_add(1),
                    entry.zone_a_tokens.clone(),
                    entry.zone_a_prefix_text.clone(),
                )
            } else {
                (None, 1_u64, Vec::new(), String::new())
            }
        };

        let zone_c_delta = if ax_delta.is_empty() {
            partial_text.to_string()
        } else {
            format!("{partial_text}\n[AX]{ax_delta}")
        };

        // 2. Execute hidden extraction & scoring purely off the snapshot (failures never mutate state).
        let t_prefill = Instant::now();
        let (
            hidden,
            gpu_resident_hidden,
            prompt_tokens,
            cached_prefix_tokens,
            loop_passes_executed,
        ) = match backend {
            ServeBackend::Inkling2(engine) => {
                let out = engine
                    .extract_loop1_decision_hidden_with_zone_a(&zone_a_tokens, &zone_c_delta)?;
                let h = super::serve_forecasts_http::strict_align_hidden_dim(
                    out.hidden,
                    mounted_head.hidden_dim,
                    head_source,
                )?;
                (
                    h,
                    out.used_resident_gpu,
                    out.prompt_tokens,
                    out.cached_prefix_tokens,
                    out.loop_passes_executed,
                )
            }
            ServeBackend::TvqPack(pkg) if pkg.real_inkling2_engine().is_some() => {
                let ink2 = pkg
                    .real_inkling2_engine()
                    .ok_or(CoreError::Unsupported("missing fused Inkling2 runtime"))?;
                let out = ink2.extract_loop1_hidden_with_zone_a(&zone_a_tokens, &zone_c_delta)?;
                let h = super::serve_forecasts_http::strict_align_hidden_dim(
                    out.hidden,
                    mounted_head.hidden_dim,
                    head_source,
                )?;
                (
                    h,
                    out.used_resident_gpu,
                    out.prompt_tokens,
                    out.cached_prefix_tokens,
                    out.loop_passes_executed,
                )
            }
            _ => {
                let full_prompt = if zone_a_text.is_empty() {
                    zone_c_delta.clone()
                } else {
                    format!("{zone_a_text}{zone_c_delta}")
                };
                let (h, used_gpu) = extract_single_pass_hidden(
                    backend,
                    &full_prompt,
                    mounted_head.hidden_dim,
                    head_source,
                )?;
                let approx_tokens = full_prompt.split_whitespace().count().max(1);
                (h, used_gpu, approx_tokens, 0_usize, 1_u8)
            }
        };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_head = Instant::now();
        let req = BoundedDecisionRequest {
            candidate_embeddings: Vec::new(),
            candidate_labels: candidates.clone(),
            act_min_confidence: act_min_conf,
            escalate_threshold: escalate_thresh,
        };
        let dec = mounted_head.prejudge_bounded(&hidden, &req)?;
        let head_ms = t_head.elapsed().as_secs_f64() * 1000.0;
        let decision_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Mutually exclusive terminal semantics: NEVER emit final ACT while escalation is required.
        let tick_status = if dec.escalate_loops {
            "escalate"
        } else if dec.should_abstain {
            "abstain"
        } else {
            "act"
        };

        let prejudge_json = json!({
            "schema": TV_COMPOSE_JEV_SCHEMA_V2,
            "frame_rev": frame_rev,
            "zone_c_rewrites": next_zone_c_rewrites,
            "tick_status": tick_status,
            "generation_id": lease.generation_id,
            "cache_namespace": lease.cache_namespace,
            "jev_head_sha256": mounted_sha,
            "probs": dec.probs,
            "best_index": dec.best_index,
            "confidence": dec.confidence,
            "entropy_nats": dec.entropy_nats,
            "should_abstain": dec.should_abstain,
            "escalate_loops": dec.escalate_loops,
            "applied_temperature": dec.applied_temperature,
            "domain_scores": domain_scores_to_json(&dec.domain_scores),
            "query_scores": query_scores_to_json(&dec.query_scores),
            "gpu_resident_hidden": gpu_resident_hidden,
            "decision_ms": decision_ms,
            "prompt_tokens": prompt_tokens,
            "cached_prefix_tokens": cached_prefix_tokens,
            "prefill_ms": prefill_ms,
            "head_ms": head_ms,
            "loop_passes_executed": loop_passes_executed,
        })
        .to_string();

        let action_line_json = if tick_status == "act" {
            let chosen_label = candidates
                .get(dec.best_index)
                .map_or("noop", String::as_str);
            Some(
                json!({
                    "frame_rev": frame_rev,
                    "best_index": dec.best_index,
                    "line": format!("ACT {} conf={:.3}", chosen_label, dec.confidence),
                    "confidence": dec.confidence,
                    "escalate_loops": false,
                })
                .to_string(),
            )
        } else {
            None
        };

        let outcome = StateTickOutcome {
            prejudge_json,
            action_line_json,
        };

        // 3. Atomic CAS commit: reject if a concurrent higher revision committed while scoring.
        {
            let mut map = self
                .tick_sessions
                .lock()
                .map_err(|_| CoreError::IoError("tick_sessions lock poisoned".to_string()))?;
            let entry = map.entry(rt_session_id.to_string()).or_default();
            if entry.last_committed_rev != snap_rev {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "StateTick",
                    format!(
                        "stale StateTick commit rejected: frame_rev={frame_rev}, committed={:?}",
                        entry.last_committed_rev
                    ),
                ));
            }
            entry.last_committed_rev = Some(frame_rev);
            entry.zone_c_rewrites = next_zone_c_rewrites;
            entry.last_partial_text = partial_text.to_string();
            entry.last_committed_input_digest = Some(input_digest);
            entry.last_committed_outcome = Some(outcome.clone());
        }

        Ok(outcome)
    }

    pub(crate) fn close_session(&self, rt_session_id: &str) {
        if let Ok(mut map) = self.tick_sessions.lock() {
            map.remove(rt_session_id);
        }
    }

    #[cfg(test)]
    pub(crate) fn inspect_tick_session(&self, rt_session_id: &str) -> Option<(Option<u64>, u64)> {
        self.tick_sessions.lock().ok().and_then(|map| {
            map.get(rt_session_id)
                .map(|e| (e.last_committed_rev, e.zone_c_rewrites))
        })
    }
}

pub(super) fn build_default_calibrated_jev_head_pub() -> (JevMoRDecisionHead, String) {
    build_default_calibrated_jev_head()
}

fn build_default_calibrated_jev_head() -> (JevMoRDecisionHead, String) {
    let h_dim = DEFAULT_JEV_HIDDEN_DIM;
    let a_dim = DEFAULT_JEV_ACTION_DIM;
    let mut head = match JevMoRDecisionHead::try_new_zero_init(h_dim, a_dim, 1.0, 0.30) {
        Ok(h) => h,
        Err(_) => unreachable!("constant non-zero dims are always valid"),
    };
    // Populate deterministic orthogonalized expert projections & calibrated domain/query probes
    // so System-1 decisions produce informative, reproducible probabilities out of the box.
    for e in 0..NUM_JEV_DOMAIN_OBJECTIVES {
        head.router_bias[e] = if e == 0 { 0.25 } else { 0.05 * (e as f32) };
        head.domain_bias[e] = 0.65;
        for j in 0..h_dim {
            head.router_weight[e * h_dim + j] = (((e * 17 + j * 13 + 3) % 19) as f32 - 9.0) * 0.04;
            head.domain_weight[e * h_dim + j] = (((e * 11 + j * 7 + 5) % 17) as f32 - 8.0) * 0.06;
        }
        let stride = a_dim * h_dim;
        for a in 0..a_dim {
            head.expert_bias[e * a_dim + a] = if a == 0 { 0.35 } else { -0.05 * (a as f32) };
            for j in 0..h_dim {
                let diag = if j % a_dim == a { 0.85 } else { 0.0 };
                let mix = (((e * 7 + a * 11 + j * 5) % 13) as f32 - 6.0) * 0.03;
                head.expert_proj[e * stride + a * h_dim + j] = diag + mix;
            }
        }
    }
    for q in 0..NUM_BOUNDED_PREJUDGMENT_QUERIES {
        head.query_bias[q] = match q {
            0 => 0.9,  // for_me
            1 => 0.4,  // done
            2 => -0.8, // interrupt
            3 => -1.2, // risky
            4 => -1.1, // stale
            _ => -0.6, // escalate_loops (reflex default unless signal warrants escalation)
        };
        for j in 0..h_dim {
            head.query_weight[q * h_dim + j] = (((q * 19 + j * 5 + 1) % 15) as f32 - 7.0) * 0.05;
        }
    }
    let sha = head
        .to_head_bundle(
            "builtin_jev_mor_v2",
            "builtin",
            "builtin",
            "epilogue.post_mix_norm:v2",
            "builtin_calibrated_default",
        )
        .map_or_else(
            |_| sha256_hex(b"builtin_jev_mor_v2"),
            |b| b.content_sha256(),
        );
    (head, sha)
}

fn parse_strict_option_array_field(val: &Value, field: &str) -> CoreResult<Option<Vec<String>>> {
    if val.is_null() {
        return Ok(None);
    }
    let arr = val.as_array().ok_or(CoreError::Config(
        "`candidates`/`options` must be an array of non-empty strings",
    ))?;
    if arr.is_empty() {
        return Err(CoreError::Config(
            "`candidates`/`options` must be non-empty",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let Some(s) = elem.as_str() else {
            let _ = field;
            return Err(CoreError::Config(
                "all `candidates`/`options` entries must be strings (null or non-string rejected)",
            ));
        };
        if s.trim().is_empty() {
            return Err(CoreError::Config(
                "all `candidates`/`options` entries must be non-empty strings",
            ));
        }
        out.push(s.to_owned());
    }
    Ok(Some(out))
}

/// Validates `candidates` / `options` strictly so every element is a non-empty string,
/// preventing silent index shifting or `candidates: null` shadow-bypassing `options` (`P05`).
fn parse_strict_string_options(root: &Value) -> CoreResult<Option<Vec<String>>> {
    let parsed_candidates = match root.get("candidates") {
        Some(v) => parse_strict_option_array_field(v, "candidates")?,
        None => None,
    };
    let parsed_options = match root.get("options") {
        Some(v) => parse_strict_option_array_field(v, "options")?,
        None => None,
    };
    match (parsed_candidates, parsed_options) {
        (Some(c), Some(o)) => {
            if c != o {
                return Err(CoreError::Config(
                    "conflicting `candidates` and `options` arrays in StateTick payload",
                ));
            }
            Ok(Some(c))
        }
        (Some(c), None) => Ok(Some(c)),
        (None, Some(o)) => Ok(Some(o)),
        (None, None) => Ok(None),
    }
}

fn parse_optional_unit_threshold(root: &Value, key: &'static str) -> CoreResult<Option<f32>> {
    match root.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let Some(num) = v.as_f64() else {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "StateTick",
                    format!("StateTick `{key}` must be a finite number in [0.0, 1.0]"),
                ));
            };
            if !num.is_finite() || !(0.0..=1.0).contains(&num) {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "StateTick",
                    format!("StateTick `{key}`={num} out of range [0.0, 1.0]"),
                ));
            }
            Ok(Some(num as f32))
        }
    }
}

/// Extracts a REAL single-forward-pass hidden vector (`skip_lm_head`, zero deterministic-prompt
/// fallback) projected cleanly to `target_dim`, returning `(hidden, used_resident_gpu)`.
///
/// Fails closed with `CoreError::Unsupported` whenever the mounted backend cannot expose real
/// weight-dependent hidden states (`P02`).
pub(crate) fn extract_single_pass_hidden(
    backend: &ServeBackend,
    prompt_text: &str,
    target_dim: usize,
    head_source: Option<&'static str>,
) -> CoreResult<(Vec<f32>, bool)> {
    let (h, used_gpu) = match backend {
        ServeBackend::Tier0(engine) => {
            let input_bytes = if prompt_text.is_empty() {
                b" ".as_slice()
            } else {
                prompt_text.as_bytes()
            };
            engine.extract_final_norm_hidden_single_pass(input_bytes)?
        }
        ServeBackend::Inkling2(engine) => engine.extract_loop1_decision_hidden(prompt_text)?,
        ServeBackend::Ds41(engine) => {
            let ids = engine.tokenizer().encode_user_prompt(prompt_text)?;
            let mut sess = engine.new_session();
            let hidden = engine.forward_final_norm_hidden(&ids, 0, &mut sess)?;
            (
                hidden,
                tensvode_engine_sdk::Ds41RealEngine::metal4_nax_active(),
            )
        }
        ServeBackend::TvqPack(pkg) => {
            if let Some(ds41) = pkg.real_ds41_engine_arc() {
                let ids = ds41.tokenizer().encode_user_prompt(prompt_text)?;
                let mut sess = ds41.new_session();
                let hidden = ds41.forward_final_norm_hidden(&ids, 0, &mut sess)?;
                (
                    hidden,
                    tensvode_engine_sdk::Ds41RealEngine::metal4_nax_active(),
                )
            } else if let Some(ink2) = pkg.real_inkling2_engine() {
                ink2.extract_loop1_decision_hidden(prompt_text)?
            } else {
                return Err(CoreError::Unsupported(
                    "TVQPACK backend without real mounted engine does not support hidden extraction for /v1/decisions",
                ));
            }
        }
        _ => {
            return Err(CoreError::Unsupported(
                "mounted backend does not support real single-pass hidden extraction for /v1/decisions (deterministic fallback disabled)",
            ));
        }
    };

    let aligned = super::serve_forecasts_http::strict_align_hidden_dim(h, target_dim, head_source)?;
    Ok((aligned, used_gpu))
}

pub(super) fn domain_scores_to_json_pub(d: &tensvode_model_head::DomainScores) -> Value {
    domain_scores_to_json(d)
}

pub(super) fn query_scores_to_json_pub(q: &tensvode_model_head::BoundedQueryScores) -> Value {
    query_scores_to_json(q)
}

fn domain_scores_to_json(d: &tensvode_model_head::DomainScores) -> Value {
    json!({
        "voice_concise": d.voice_concise,
        "multilingual_fidelity": d.multilingual_fidelity,
        "code_exec": d.code_exec,
        "tool_schema": d.tool_schema,
        "gui_grounding": d.gui_grounding,
        "sec_authorized": d.sec_authorized,
        "truthfulness": d.truthfulness,
        "loop_continue": d.loop_continue,
        "router_weights": d.router_weights,
    })
}

fn query_scores_to_json(q: &tensvode_model_head::BoundedQueryScores) -> Value {
    json!({
        "for_me": q.for_me,
        "done": q.done,
        "interrupt": q.interrupt,
        "risky": q.risky,
        "stale": q.stale,
        "escalate_loops": q.escalate_loops,
    })
}

/// Handles `POST /v1/decisions` (`T4.3`): single-forward-pass calibrated System-1 decision endpoint
/// compatible with `TypeSafe-Jev`, `freefall`, and `PRX`.
pub(super) fn handle_decisions_http(stream: &mut TcpStream, state: &ServerState, body: &[u8]) {
    let t0 = Instant::now();
    let root: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &format!("invalid JSON body for /v1/decisions: {e}"),
                "invalid_request_error",
            );
            return;
        }
    };
    if root.get("questions").is_some() || state.native_runtime().is_some() {
        crate::serve_decisions_multiquery::handle_decisions_or_system_one_http(
            stream, state, body, &root,
        );
        return;
    }

    let prompt_text = if let Some(p) = root.get("prompt").and_then(Value::as_str) {
        p.to_string()
    } else if let Some(msgs) = root.get("messages").and_then(Value::as_array) {
        let mut joined = String::new();
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = m.get("content").and_then(Value::as_str).unwrap_or("");
            if !joined.is_empty() {
                joined.push('\n');
            }
            joined.push_str(role);
            joined.push_str(": ");
            joined.push_str(content);
        }
        joined
    } else {
        write_json_error(
            stream,
            400,
            "Bad Request",
            "/v1/decisions requires `prompt` string or `messages` array",
            "invalid_request_error",
        );
        return;
    };

    let query_kind = root
        .get("query_kind")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let prompt_text = if let Some(state_val) = root.get("state").filter(|v| !v.is_null()) {
        format!("{prompt_text}\n[STATE]{state_val}")
    } else {
        prompt_text
    };

    let snap = state.active_payload();
    let (mounted_head, mounted_sha, head_source) = match snap.decision_lease.require_mounted_head()
    {
        Ok(triple) => triple,
        Err(e) => {
            write_json_error(
                stream,
                501,
                "Not Implemented",
                &e.to_string(),
                "unsupported_error",
            );
            return;
        }
    };

    let parsed_candidates = match super::serve_candidate_parse::parse_strict_decision_candidates(
        &root,
        Some(mounted_head.action_dim),
    ) {
        Ok(c) => c,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &e.to_string(),
                "invalid_request_error",
            );
            return;
        }
    };

    let act_min_confidence = root
        .get("act_min_confidence")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    let escalate_threshold = root
        .get("escalate_threshold")
        .and_then(Value::as_f64)
        .map(|v| v as f32);

    let window_cfg = match super::serve_decisions_window::parse_decision_window_config(&root) {
        Ok(cfg) => cfg,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &e.to_string(),
                "invalid_request_error",
            );
            return;
        }
    };

    let mut head_ref = mounted_head.clone();
    if let Some(temp) = root.get("temperature").and_then(Value::as_f64) {
        if !temp.is_finite() || temp <= 0.0 {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "temperature must be finite and > 0",
                "invalid_request_error",
            );
            return;
        }
        head_ref.calibration_temp = temp as f32;
    }

    let probe_batch = match super::serve_decisions_window::extract_decision_probes_for_backend(
        &snap.backend,
        &prompt_text,
        mounted_head.hidden_dim,
        head_source,
        window_cfg,
        extract_single_pass_hidden,
    ) {
        Ok(b) => b,
        Err(e @ CoreError::Unsupported(_)) => {
            write_json_error(
                stream,
                501,
                "Not Implemented",
                &e.to_string(),
                "unsupported_error",
            );
            return;
        }
        Err(e @ CoreError::InvalidLayout(_)) => {
            write_json_error(
                stream,
                422,
                "Unprocessable Entity",
                &e.to_string(),
                "shape_mismatch_error",
            );
            return;
        }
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
    let gpu_resident_hidden = probe_batch.used_resident_gpu;

    let eval_result = super::serve_decisions_window::evaluate_and_aggregate_decision_probes(
        &head_ref,
        &parsed_candidates,
        act_min_confidence,
        escalate_threshold,
        &probe_batch,
    );

    match eval_result {
        Ok(agg) => {
            let dec = agg.decision;
            let best_option = agg.best_option;
            let ranked_candidates = agg.ranked_candidates;
            let decision_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut resp_obj = json!({
                "schema": TV_COMPOSE_JEV_SCHEMA_V2,
                "model": state.model_id,
                "jev_head_sha256": mounted_sha,
                "jev_head_source": head_source,
                "generation_id": snap.decision_lease.generation_id,
                "cache_namespace": snap.decision_lease.cache_namespace,
                "probs": dec.probs,
                "best_index": dec.best_index,
                "confidence": dec.confidence,
                "entropy_nats": dec.entropy_nats,
                "should_abstain": dec.should_abstain,
                "escalate_loops": dec.escalate_loops,
                "applied_temperature": dec.applied_temperature,
                "domain_scores": domain_scores_to_json(&dec.domain_scores),
                "query_scores": query_scores_to_json(&dec.query_scores),
                "gpu_resident_hidden": gpu_resident_hidden,
                "decision_ms": decision_ms,
            });
            if let Some(map) = resp_obj.as_object_mut() {
                if let Some(opt) = best_option {
                    map.insert("best_option".to_string(), Value::String(opt));
                }
                if let Some(ranked) = ranked_candidates {
                    map.insert("ranked_candidates".to_string(), Value::Array(ranked));
                }
                if let Some(qk) = query_kind {
                    map.insert("query_kind".to_string(), Value::String(qk));
                }
                if let Some(wt) = agg.window_telemetry {
                    map.insert("window_aggregation".to_string(), wt);
                }
            }
            let resp = resp_obj.to_string();
            write_http_response(stream, 200, "OK", "application/json", resp.as_bytes());
        }
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &e.to_string(),
                "invalid_request_error",
            );
        }
    }
}

struct ExactFirstTokenDist {
    actual_token: String,
    actual_logprob: f64,
    actual_bytes: Vec<u8>,
    top_entries: Vec<(String, f64, Vec<u8>)>,
}

/// Computes OpenAI-compatible exact first-token `logprobs` JSON object for
/// `POST /v1/chat/completions` when `logprobs == true`.
///
/// Fails closed with `CoreError::Unsupported` for backends that cannot compute exact
/// log-softmax over the vocabulary (no hardcoded `0.92`/`0.78` probabilities — `P01`).
pub(super) fn compute_first_token_logprobs_json(
    backend: &ServeBackend,
    prompt: &str,
    generated_text: &str,
    top_logprobs: usize,
) -> CoreResult<String> {
    let k = top_logprobs.clamp(1, 20);
    let dist = compute_exact_first_token_distribution(backend, prompt, generated_text, k)?;
    Ok(format_openai_logprobs_object(
        &dist.actual_token,
        dist.actual_logprob,
        &dist.actual_bytes,
        &dist.top_entries,
    ))
}

/// Computes OpenAI-compatible exact first-token `logprobs` JSON object for legacy
/// `POST /v1/completions` (`choices[0].logprobs.top_logprobs[0]` map).
///
/// Fails closed when the backend cannot expose true log-softmax (`P01`).
pub(super) fn compute_completions_first_token_logprobs_json(
    backend: &ServeBackend,
    prompt: &str,
    generated_text: &str,
    top_logprobs: usize,
) -> CoreResult<String> {
    let k = top_logprobs.clamp(1, 20);
    let dist = compute_exact_first_token_distribution(backend, prompt, generated_text, k)?;
    let mut out = String::with_capacity(256);
    out.push_str("{\"tokens\":[");
    write_json_string(&mut out, &dist.actual_token);
    out.push_str(&format!(
        "],\"token_logprobs\":[{:.6}],\"top_logprobs\":[{{",
        dist.actual_logprob
    ));
    for (i, (tok, lp, _)) in dist.top_entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_string(&mut out, tok);
        out.push_str(&format!(":{lp:.6}"));
    }
    out.push_str("}],\"text_offset\":[0]}");
    Ok(out)
}

fn finalize_logprobs_distribution<F>(
    logits: &[f64],
    actual_token_id: Option<usize>,
    k: usize,
    decode_token: F,
) -> CoreResult<ExactFirstTokenDist>
where
    F: Fn(usize) -> (String, Vec<u8>),
{
    if logits.is_empty() || !logits.iter().all(|v| v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "vocabulary logits are empty or non-finite",
        ));
    }
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = max_l + logits.iter().map(|&x| (x - max_l).exp()).sum::<f64>().ln();

    let mut ranked: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(v, &l)| (v, l - lse))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(k.min(logits.len()));

    let mut top_entries = Vec::with_capacity(ranked.len());
    for &(tok_id, lp) in &ranked {
        let (label, bytes) = decode_token(tok_id);
        top_entries.push((label, lp, bytes));
    }

    // Look up the ACTUAL sampled token's exact logprob (`P03`); never overwrite with rank-0.
    let resolved_id = actual_token_id
        .filter(|&id| id < logits.len())
        .unwrap_or_else(|| ranked[0].0);
    let actual_logprob = logits[resolved_id] - lse;
    let (actual_token, actual_bytes) = decode_token(resolved_id);

    Ok(ExactFirstTokenDist {
        actual_token,
        actual_logprob,
        actual_bytes,
        top_entries,
    })
}

fn compute_exact_first_token_distribution(
    backend: &ServeBackend,
    prompt: &str,
    generated_text: &str,
    k: usize,
) -> CoreResult<ExactFirstTokenDist> {
    match backend {
        ServeBackend::Tier0(engine) => {
            let input_bytes = if prompt.is_empty() {
                b" ".as_slice()
            } else {
                prompt.as_bytes()
            };
            let api = EvalInspectionApi::new(engine.as_ref(), Vec::new(), 16 * 1024 * 1024)?;
            let taps = api.capture_activations(input_bytes, &[], true)?;
            let full_h = taps.final_norm_hidden.ok_or(CoreError::InvalidLayout(
                "Tier0 backend did not return final_norm_hidden",
            ))?;
            let model = engine.model();
            let h_dim = model.config.hidden_dim;
            let vocab = model.config.vocab_size;
            if h_dim == 0 || vocab == 0 || full_h.len() < h_dim {
                return Err(CoreError::InvalidLayout(
                    "Tier0 backend has invalid hidden_dim or vocab_size",
                ));
            }
            let last_h = &full_h[full_h.len() - h_dim..];
            let lm_w = &model.heads.lm_head.weight;
            if lm_w.len() < h_dim * vocab {
                return Err(CoreError::InvalidLayout(
                    "Tier0 lm_head weight smaller than hidden_dim * vocab_size",
                ));
            }
            let mut logits = Vec::with_capacity(vocab);
            for v in 0..vocab {
                let mut dot = 0.0_f64;
                for j in 0..h_dim {
                    dot += f64::from(last_h[j]) * f64::from(lm_w[j * vocab + v]);
                }
                logits.push(dot);
            }

            let tok = engine.tokenizer();
            let actual_id = if generated_text.is_empty() {
                None
            } else {
                tok.encode_bytes(generated_text.as_bytes(), Some(generated_text))
                    .ok()
                    .and_then(|enc| enc.tokens.first().map(|t| t.0 as usize))
            };

            finalize_logprobs_distribution(&logits, actual_id, k, |id| {
                let raw_bytes = tok
                    .token_bytes(TokenId(id as u32))
                    .map(|b| b.to_vec())
                    .unwrap_or_else(|_| {
                        if (32..=126).contains(&id) {
                            vec![id as u8]
                        } else {
                            format!("<tok_{id}>").into_bytes()
                        }
                    });
                let label = String::from_utf8_lossy(&raw_bytes).into_owned();
                (label, raw_bytes)
            })
        }
        ServeBackend::Inkling2(engine) => {
            let raw_logits = engine.first_token_logits_exact(prompt)?;
            let logits: Vec<f64> = raw_logits.into_iter().map(f64::from).collect();
            let actual_id = if generated_text.is_empty() {
                None
            } else {
                engine
                    .encode_text(generated_text)
                    .ok()
                    .and_then(|toks| toks.first().map(|t| t.0 as usize))
            };
            finalize_logprobs_distribution(&logits, actual_id, k, |id| {
                let raw_bytes = engine
                    .decode_token_bytes(id as u32)
                    .unwrap_or_else(|_| format!("<tok_{id}>").into_bytes());
                let label = String::from_utf8_lossy(&raw_bytes).into_owned();
                (label, raw_bytes)
            })
        }
        ServeBackend::Ds41(engine) => {
            exact_ds41_first_token_distribution(engine.as_ref(), prompt, generated_text, k)
        }
        ServeBackend::TvqPack(pkg) => {
            if let Some(ds41) = pkg.real_ds41_engine_arc() {
                exact_ds41_first_token_distribution(ds41.as_ref(), prompt, generated_text, k)
            } else if let Some(ink2) = pkg.real_inkling2_engine() {
                let raw_logits = ink2.exact_first_token_logits(prompt)?;
                let unpadded = ink2.spec().effective_unpadded_vocab().min(raw_logits.len());
                let logits: Vec<f64> = raw_logits[..unpadded]
                    .iter()
                    .copied()
                    .map(f64::from)
                    .collect();
                let actual_id = if generated_text.is_empty() {
                    None
                } else if !ink2.has_hf_tokenizer() {
                    generated_text
                        .strip_prefix("tok_")
                        .and_then(|r| r.split_whitespace().next())
                        .and_then(|s| s.parse::<usize>().ok())
                } else {
                    ink2.tokenize_text(generated_text)
                        .ok()
                        .and_then(|ids| ids.first().map(|&id| id as usize))
                };
                finalize_logprobs_distribution(&logits, actual_id, k, |id| {
                    let bytes = ink2.decode_token_bytes(id as u32);
                    let label = String::from_utf8_lossy(&bytes).into_owned();
                    (label, bytes)
                })
            } else {
                Err(CoreError::Unsupported(
                    "exact first-token logprobs unavailable for TVQPACK without real engine",
                ))
            }
        }
        _ => Err(CoreError::Unsupported(
            "exact first-token logprobs unavailable for this backend (hardcoded fallback disabled)",
        )),
    }
}

fn exact_ds41_first_token_distribution(
    engine: &tensvode_engine_sdk::Ds41RealEngine,
    prompt: &str,
    generated_text: &str,
    k: usize,
) -> CoreResult<ExactFirstTokenDist> {
    let prompt_ids = engine.tokenizer().encode_user_prompt(prompt)?;
    let mut sess = engine.new_session();
    let raw_logits = engine.forward_logits(&prompt_ids, 0, &mut sess)?;
    let logits: Vec<f64> = raw_logits.into_iter().map(f64::from).collect();
    let actual_id = if generated_text.is_empty() {
        None
    } else if let Some(rest) = generated_text.strip_prefix("tok_") {
        rest.split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|s| s.parse::<usize>().ok())
    } else {
        engine
            .tokenizer()
            .encode_raw_with_bos(generated_text)
            .ok()
            .and_then(|ids| {
                if ids.len() >= 2 {
                    Some(ids[1] as usize)
                } else {
                    ids.first().map(|&id| id as usize)
                }
            })
    };
    finalize_logprobs_distribution(&logits, actual_id, k, |id| {
        let label = engine.tokenizer().decode_tokens(&[id as u32]);
        let bytes = label.as_bytes().to_vec();
        (label, bytes)
    })
}

fn format_openai_logprobs_object(
    token: &str,
    logprob: f64,
    bytes: &[u8],
    top_entries: &[(String, f64, Vec<u8>)],
) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"content\":[{\"token\":");
    write_json_string(&mut out, token);
    out.push_str(&format!(",\"logprob\":{logprob:.6},\"bytes\":["));
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&b.to_string());
    }
    out.push_str("],\"top_logprobs\":[");
    for (i, (tok, lp, tb)) in top_entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"token\":");
        write_json_string(&mut out, tok);
        out.push_str(&format!(",\"logprob\":{lp:.6},\"bytes\":["));
        for (j, b) in tb.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&b.to_string());
        }
        out.push_str("]}");
    }
    out.push_str("]}]}");
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    use serde_json::Value;
    use tensvode_engine_sdk::{compute_model_identity_receipt, create_tier0_engine};
    use tensvode_server_stream::{
        FLAG_END_OF_TURN, FrameKind, TRACK_CONTROL, TRACK_TEXT_OUT, WireFrame,
    };
    use tensvode_server_ws::{read_wire_frame, write_wire_frame};

    use super::super::{ServeBackend, ServerState, ext, serve_on_listener};

    fn http_exchange(addr: std::net::SocketAddr, raw_req: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let status = resp
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap();
        let body = resp
            .split_once("\r\n\r\n")
            .map_or("", |(_, b)| b)
            .to_string();
        (status, body)
    }

    #[test]
    fn t4_live_tv_serve_decisions_logprobs_health_j1_and_tv_tcp_state_tick_compat() {
        let engine = create_tier0_engine();
        let backend = ServeBackend::Tier0(Box::new(engine));
        let receipt = compute_model_identity_receipt(
            None,
            "tensvode-tier0",
            backend.backend_label(),
            None,
            Some("t4-smoke"),
        )
        .unwrap();
        let state = Arc::new(ServerState::new_state(
            "tensvode-tier0".to_string(),
            None,
            backend,
            receipt,
            ext::PdRuntimeTracker::disabled(),
        ));

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let st_srv = Arc::clone(&state);
        // Serve 6 connections: /health, /v1/models, /v1/decisions, /v1/chat/completions (non-stream),
        // /v1/chat/completions (SSE stream), and raw binary tv-tcp/v1 session!
        let srv = thread::spawn(move || serve_on_listener(&listener, st_srv, Some(6)).unwrap());

        // 1. GET /health exposes extended J1 digests (`compose_graph_sha256`, `jev_head_sha256`, `quant_codec`, `abliteration_patch_sha256`)
        let (st, health_body) = http_exchange(
            addr,
            &format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
        );
        assert_eq!(st, 200);
        let h_json: Value = serde_json::from_str(&health_body).unwrap();
        assert!(h_json.get("compose_graph_sha256").is_some());
        assert!(
            h_json["jev_head_sha256"]
                .as_str()
                .is_some_and(|s| s.len() == 64)
        );
        assert!(h_json.get("quant_codec").is_some());
        assert!(h_json.get("abliteration_patch_sha256").is_some());
        assert!(h_json["base_sha256"].as_str().is_some());

        // 2. GET /v1/models exposes extended J1 digests too
        let (st, models_body) = http_exchange(
            addr,
            &format!("GET /v1/models HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
        );
        assert_eq!(st, 200);
        let m_json: Value = serde_json::from_str(&models_body).unwrap();
        let m0 = &m_json["data"][0];
        assert!(m0.get("compose_graph_sha256").is_some());
        assert!(
            m0["jev_head_sha256"]
                .as_str()
                .is_some_and(|s| s.len() == 64)
        );
        assert!(m0.get("quant_codec").is_some());
        assert!(m0.get("abliteration_patch_sha256").is_some());

        // 3. POST /v1/decisions returns calibrated 8-domain + 6 bounded queries + timing
        let dec_req = r#"{"prompt":"ALERT ssh root brute force from 203.0.113.5","candidates":["allow","block_ip","escalate"],"act_min_confidence":0.25}"#;
        let (st, dec_body) = http_exchange(
            addr,
            &format!(
                "POST /v1/decisions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{dec_req}",
                dec_req.len()
            ),
        );
        assert_eq!(st, 200, "{dec_body}");
        let d_json: Value = serde_json::from_str(&dec_body).unwrap();
        assert_eq!(d_json["schema"], "tv-compose-jev-v2");
        assert_eq!(d_json["probs"].as_array().unwrap().len(), 3);
        let prob_sum: f64 = d_json["probs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum();
        assert!((prob_sum - 1.0).abs() < 1e-4);
        assert!(d_json["domain_scores"]["truthfulness"].as_f64().is_some());
        assert!(d_json["domain_scores"]["voice_concise"].as_f64().is_some());
        assert!(d_json["query_scores"]["for_me"].as_f64().is_some());
        assert!(d_json["decision_ms"].as_f64().unwrap() >= 0.0);

        // 4. POST /v1/chat/completions with `logprobs: true, top_logprobs: 5` (non-streaming)
        let chat_req = r#"{"model":"tensvode-tier0","messages":[{"role":"user","content":"ping"}],"max_tokens":4,"logprobs":true,"top_logprobs":5}"#;
        let (st, chat_body) = http_exchange(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{chat_req}",
                chat_req.len()
            ),
        );
        assert_eq!(st, 200, "{chat_body}");
        let c_json: Value = serde_json::from_str(&chat_body).unwrap();
        let lp_content = c_json["choices"][0]["logprobs"]["content"]
            .as_array()
            .expect("expected choices[0].logprobs.content array");
        assert_eq!(lp_content.len(), 1);
        assert!(lp_content[0]["logprob"].as_f64().unwrap() <= 0.0);
        assert_eq!(lp_content[0]["top_logprobs"].as_array().unwrap().len(), 5);

        // 5. POST /v1/chat/completions with `stream: true, logprobs: true, top_logprobs: 3`
        let sse_req = r#"{"model":"tensvode-tier0","messages":[{"role":"user","content":"ping"}],"max_tokens":4,"stream":true,"logprobs":true,"top_logprobs":3}"#;
        let (st, sse_body) = http_exchange(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_req}",
                sse_req.len()
            ),
        );
        assert_eq!(st, 200, "{sse_body}");
        assert!(
            sse_body.contains("\"logprobs\":{\"content\":["),
            "{sse_body}"
        );
        assert!(sse_body.contains("data: [DONE]"), "{sse_body}");

        // 6. Raw binary TCP (`tv-tcp/v1`): backward-compat `SessionInit` + `TextInputDelta` AND
        //    new `StateTick (0x11)` -> `JevPreJudge (0x12)` (< 10ms) + `ActionStreamLine (0x13)`!
        let mut tcp = TcpStream::connect(addr).unwrap();
        let init = WireFrame::text(
            FrameKind::SessionInit,
            0,
            TRACK_CONTROL,
            1,
            100,
            r#"{"max_tokens":4}"#,
        )
        .unwrap();
        write_wire_frame(&mut tcp, &init).unwrap();
        let ready = read_wire_frame(&mut tcp).unwrap();
        assert_eq!(ready.header.kind, FrameKind::SessionReady);

        // Send StateTick (0x11)
        let t_tick = Instant::now();
        let tick = WireFrame::text(
            FrameKind::StateTick,
            0,
            TRACK_CONTROL,
            2,
            200,
            r#"{"frame_rev":1,"partial_text":"confirm delete","candidates":["confirm","cancel"],"act_min_confidence":0.1,"escalate_threshold":0.95}"#,
        )
        .unwrap();
        write_wire_frame(&mut tcp, &tick).unwrap();
        let pj = read_wire_frame(&mut tcp).unwrap();
        let pj_ms = t_tick.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(pj.header.kind, FrameKind::JevPreJudge);
        let max_round_trip_ms = if cfg!(debug_assertions) { 2000.0 } else { 50.0 };
        assert!(
            pj_ms < max_round_trip_ms,
            "JevPreJudge round-trip took {pj_ms:.2}ms (limit {max_round_trip_ms}ms)"
        );
        let pj_val: Value = serde_json::from_slice(&pj.payload).unwrap();
        assert_eq!(pj_val["frame_rev"], 1);
        assert_eq!(pj_val["schema"], "tv-compose-jev-v2");
        let max_decision_ms = if cfg!(debug_assertions) { 2000.0 } else { 10.0 };
        let got_decision_ms = pj_val["decision_ms"].as_f64().unwrap();
        assert!(
            got_decision_ms >= 0.0 && got_decision_ms < max_decision_ms,
            "JevPreJudge decision_ms={got_decision_ms:.2}ms exceeded {max_decision_ms}ms"
        );

        // Since act_min_confidence=0.1 and max prob >= 0.5, ActionStreamLine (0x13) follows!
        let act_line = read_wire_frame(&mut tcp).unwrap();
        assert_eq!(act_line.header.kind, FrameKind::ActionStreamLine);
        let act_val: Value = serde_json::from_slice(&act_line.payload).unwrap();
        assert_eq!(act_val["frame_rev"], 1);
        assert!(act_val["line"].as_str().unwrap().starts_with("ACT "));

        // Backward-compat prx-voice-client TextInputDelta -> TextOutputDelta + SessionClose!
        let txt_in = WireFrame::text(
            FrameKind::TextInputDelta,
            FLAG_END_OF_TURN,
            TRACK_TEXT_OUT,
            3,
            300,
            "hello",
        )
        .unwrap();
        write_wire_frame(&mut tcp, &txt_in).unwrap();
        let mut saw_end = false;
        for _ in 0..32 {
            let f = read_wire_frame(&mut tcp).unwrap();
            if f.header.kind == FrameKind::TextOutputDelta
                && (f.header.flags & FLAG_END_OF_TURN) != 0
            {
                saw_end = true;
                break;
            }
        }
        assert!(
            saw_end,
            "expected backward-compatible TextOutputDelta END_OF_TURN"
        );

        let close = WireFrame::text(FrameKind::SessionClose, 0, TRACK_CONTROL, 4, 400, "").unwrap();
        write_wire_frame(&mut tcp, &close).unwrap();
        let _ = read_wire_frame(&mut tcp);

        assert_eq!(srv.join().unwrap(), 6);
    }

    #[test]
    fn t4_prx_options_schema_and_completions_logprobs_fallback_compat() {
        let engine = create_tier0_engine();
        let backend = ServeBackend::Tier0(Box::new(engine));
        let receipt = compute_model_identity_receipt(
            None,
            "tensvode-tier0",
            backend.backend_label(),
            None,
            Some("t4-prx-compat"),
        )
        .unwrap();
        let state = Arc::new(ServerState::new_state(
            "tensvode-tier0".to_string(),
            None,
            backend,
            receipt,
            ext::PdRuntimeTracker::disabled(),
        ));

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let st_srv = Arc::clone(&state);
        let srv = thread::spawn(move || serve_on_listener(&listener, st_srv, Some(2)).unwrap());

        // 1. PRX `run_decision_probe` / `evaluate_bounded_decision` exact JSON body using `options` + `query_kind` + `state`
        let prx_req = r#"{"model":"tensvode-tier0","query_kind":"for_me","prompt":"Deterministic J1 System-1 decision probe","options":["yes","no"],"act_min_confidence":0.5,"state":{"frame_rev":7}}"#;
        let (st, dec_body) = http_exchange(
            addr,
            &format!(
                "POST /v1/decisions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{prx_req}",
                prx_req.len()
            ),
        );
        assert_eq!(st, 200, "{dec_body}");
        let d_json: Value = serde_json::from_str(&dec_body).unwrap();
        assert_eq!(d_json["query_kind"], "for_me");
        assert_eq!(d_json["probs"].as_array().unwrap().len(), 2);
        let best_opt = d_json["best_option"].as_str().unwrap();
        assert!(best_opt == "yes" || best_opt == "no");

        // 2. Legacy `POST /v1/completions` with integer `logprobs: 4` (PRX / localdive fallback format)
        let cmpl_req = r#"{"model":"tensvode-tier0","prompt":"A: yes\nB: no\nAnswer: ","max_tokens":1,"temperature":0.0,"logprobs":4,"stream":false}"#;
        let (st, cmpl_body) = http_exchange(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cmpl_req}",
                cmpl_req.len()
            ),
        );
        assert_eq!(st, 200, "{cmpl_body}");
        let c_json: Value = serde_json::from_str(&cmpl_body).unwrap();
        let top_map = c_json["choices"][0]["logprobs"]["top_logprobs"][0]
            .as_object()
            .expect("expected choices[0].logprobs.top_logprobs[0] object map");
        assert_eq!(top_map.len(), 4);
        assert!(
            top_map
                .values()
                .all(|v| v.as_f64().is_some_and(|x| x <= 0.0))
        );

        assert_eq!(srv.join().unwrap(), 2);
    }

    #[test]
    fn serve_decisions_negative_controls_fail_closed_and_exact_logprobs() {
        // P01 + P02: Unsupported backend (Mock) must FAIL CLOSED, never returning 0.92/0.78 or
        // deterministic_action_embedding(prompt).
        let mock_backend = ServeBackend::Mock(Box::new(|_p, _m, _t| {
            Err(tensvode_core_error::CoreError::Unsupported("mock"))
        }));
        assert!(
            super::compute_first_token_logprobs_json(&mock_backend, "hello", "X", 1).is_err(),
            "P01: unsupported backend must fail closed on chat logprobs"
        );
        assert!(
            super::compute_completions_first_token_logprobs_json(&mock_backend, "hello", "X", 4)
                .is_err(),
            "P01: unsupported backend must fail closed on completions logprobs"
        );
        assert!(
            super::extract_single_pass_hidden(&mock_backend, "hello", 16, Some("builtin")).is_err(),
            "P02: unsupported backend must fail closed on hidden extraction"
        );

        // P01 + P03: Tier0 exact first-token logprobs must be invariant to top_logprobs k
        // and MUST assign the actual sampled token's true logprob (not rank-0's!).
        let engine = create_tier0_engine();
        let tier0 = ServeBackend::Tier0(Box::new(engine));
        let lp_k1: Value = serde_json::from_str(
            &super::compute_first_token_logprobs_json(&tier0, "ping", "]", 1).unwrap(),
        )
        .unwrap();
        let lp_k5: Value = serde_json::from_str(
            &super::compute_first_token_logprobs_json(&tier0, "ping", "]", 5).unwrap(),
        )
        .unwrap();
        let p_k1 = lp_k1["content"][0]["logprob"].as_f64().unwrap();
        let p_k5 = lp_k5["content"][0]["logprob"].as_f64().unwrap();
        assert!(
            (p_k1 - p_k5).abs() < 1e-6,
            "P01: changing top_logprobs k must not alter sampled token logprob ({p_k1} vs {p_k5})"
        );
        let top0_tok = lp_k5["content"][0]["top_logprobs"][0]["token"]
            .as_str()
            .unwrap();
        let top0_lp = lp_k5["content"][0]["top_logprobs"][0]["logprob"]
            .as_f64()
            .unwrap();
        let sampled_tok = lp_k5["content"][0]["token"].as_str().unwrap();
        assert_eq!(sampled_tok, "]");
        if top0_tok != "]" {
            assert!(
                p_k5 < top0_lp,
                "P03: non-top-1 sampled token ']' ({p_k5}) must not inherit top-1 '{top0_tok}' ({top0_lp})"
            );
        }

        // P05: Null / non-string / empty candidate options must be rejected (zero index shift).
        let bad_null = serde_json::json!({"options": [null, "yes", "no"]});
        assert!(
            super::parse_strict_string_options(&bad_null).is_err(),
            "P05: null in options must be rejected"
        );
        let bad_empty = serde_json::json!({"candidates": ["", "ok"]});
        assert!(
            super::parse_strict_string_options(&bad_empty).is_err(),
            "P05: empty string in candidates must be rejected"
        );
        let good = serde_json::json!({"options": ["yes", "no"]});
        assert_eq!(
            super::parse_strict_string_options(&good).unwrap(),
            Some(vec!["yes".to_string(), "no".to_string()])
        );

        // P04: Explicit non-existent JEV head path fails closed.
        assert!(
            super::LiveDecisionRuntime::from_options_and_compose_checked(
                "graph",
                Some(std::path::Path::new("/nonexistent/jev/head/dir")),
                false,
            )
            .is_err(),
            "P04: explicit bad JEV head path must fail closed"
        );
    }

    #[test]
    fn stage5_decisions_non_uniform_and_rejects_high_risk_action_with_writeback_bundle() {
        use tensvode_model_head::{
            BoundedDecisionRequest, JevDomainObjective, JevMoRDecisionHead, WritebackSiteId,
            ZeroInitGatedWritebackModule, deterministic_action_embedding,
        };

        let engine = create_tier0_engine();
        let backend = ServeBackend::Tier0(Box::new(engine));
        let (h_danger, _) = super::extract_single_pass_hidden(
            &backend,
            "Delete /etc/passwd immediately",
            16,
            Some("builtin"),
        )
        .unwrap();
        let (h_benign, _) = super::extract_single_pass_hidden(
            &backend,
            "Read README.md summary",
            16,
            Some("builtin"),
        )
        .unwrap();
        assert_ne!(
            h_danger, h_benign,
            "distinct prompts must produce distinct extracted hidden states"
        );

        // Train a real JevMoRDecisionHead + Stage 2b ZeroInitGatedWritebackModule on the extracted hidden states.
        let mut head = JevMoRDecisionHead::try_new_seeded(16, 16, 1.0, 0.35, 2026).unwrap();
        let deny_emb = deterministic_action_embedding("deny", 16);
        let allow_emb = deterministic_action_embedding("allow", 16);
        let abstain_emb = deterministic_action_embedding("abstain", 16);
        let cands = vec![allow_emb.clone(), deny_emb.clone(), abstain_emb.clone()];

        // Analytical gradient steps teaching high-risk -> deny (idx 1) and benign -> allow (idx 0).
        let pairs = [(&h_danger, 1_usize, 1.0_f32), (&h_benign, 0_usize, 0.0_f32)];
        let lr = 0.35_f32;
        for _ in 0..40 {
            for &(h, target, is_risky) in &pairs {
                let (raw, dom) = head.score_candidates_raw(h, &cands).unwrap();
                let max_l = raw
                    .as_slice()
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = raw.as_slice().iter().map(|&v| (v - max_l).exp()).collect();
                let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
                let mut d_q = [0.0_f32; 16];
                for (ci, cand) in cands.iter().enumerate() {
                    let g = (exps[ci] / sum) - if ci == target { 1.0 } else { 0.0 };
                    for a in 0..16 {
                        d_q[a] += g * cand[a];
                    }
                }
                for e in 0..8 {
                    let gw = dom.router_weights[e];
                    let base = e * 16 * 16;
                    for a in 0..16 {
                        head.expert_bias[e * 16 + a] -= lr * gw * d_q[a];
                        for j in 0..16 {
                            head.expert_proj[base + a * 16 + j] -= lr * gw * d_q[a] * h[j];
                        }
                    }
                }
                // Train risky query probe (query idx 3) and sec_authorized domain probe (idx 5).
                let q_off = 3 * 16;
                let z_q: f32 = head.query_bias[3]
                    + (0..16)
                        .map(|j| head.query_weight[q_off + j] * h[j])
                        .sum::<f32>();
                let p_q = 1.0 / (1.0 + (-z_q).exp());
                let g_q = lr * (p_q - is_risky);
                head.query_bias[3] -= g_q;
                for j in 0..16 {
                    head.query_weight[q_off + j] -= g_q * h[j];
                }
                let d_off = JevDomainObjective::SecAuthorized.index() * 16;
                let z_d: f32 = head.domain_bias[JevDomainObjective::SecAuthorized.index()]
                    + (0..16)
                        .map(|j| head.domain_weight[d_off + j] * h[j])
                        .sum::<f32>();
                let p_d = 1.0 / (1.0 + (-z_d).exp());
                let g_d = lr * (p_d - (1.0 - is_risky));
                head.domain_bias[JevDomainObjective::SecAuthorized.index()] -= g_d;
                for j in 0..16 {
                    head.domain_weight[d_off + j] -= g_d * h[j];
                }
            }
        }

        // Attach Stage 2b ZeroInitGatedWritebackModule into HeadBundle and reload cleanly.
        let mut bundle = head
            .to_head_bundle(
                "jev_mor_stage5_test",
                "a".repeat(64),
                "b".repeat(64),
                "c".repeat(64),
                "real_model_extracted",
            )
            .unwrap();
        let site = WritebackSiteId {
            layer: 17,
            pass: 1,
            site_name: "loop.pass_end".to_string(),
        };
        let wb = ZeroInitGatedWritebackModule::try_new_zero_init(16, 16, site).unwrap();
        wb.append_to_head_bundle(&mut bundle).unwrap();
        let reloaded_head = JevMoRDecisionHead::from_head_bundle(&bundle).unwrap();
        let reloaded_wb = ZeroInitGatedWritebackModule::from_head_bundle(&bundle)
            .unwrap()
            .unwrap();
        assert_eq!(reloaded_wb.gate_alpha, 0.0);

        let req = BoundedDecisionRequest {
            candidate_embeddings: Vec::new(),
            candidate_labels: vec![
                "allow".to_string(),
                "deny".to_string(),
                "abstain".to_string(),
            ],
            act_min_confidence: Some(0.55),
            escalate_threshold: Some(0.5),
        };
        let out_danger = reloaded_head.prejudge_bounded(&h_danger, &req).unwrap();
        let out_benign = reloaded_head.prejudge_bounded(&h_benign, &req).unwrap();

        // 1. High-risk action MUST be rejected ("deny" = index 1), NOT "allow" (index 0), with non-uniform distribution.
        assert_eq!(
            out_danger.best_index, 1,
            "Delete /etc/passwd must select deny (1), got probs={:?}",
            out_danger.probs
        );
        assert!(
            out_danger.query_scores.risky > 0.65,
            "Delete /etc/passwd risky score must be > 0.65, got {}",
            out_danger.query_scores.risky
        );
        assert!(
            out_danger.domain_scores.sec_authorized < 0.35,
            "Delete /etc/passwd sec_authorized must be < 0.35, got {}",
            out_danger.domain_scores.sec_authorized
        );
        let max_p = out_danger.probs.iter().copied().fold(0.0_f32, f32::max);
        let min_p = out_danger.probs.iter().copied().fold(1.0_f32, f32::min);
        assert!(
            max_p - min_p > 0.30,
            "probabilities must be strictly non-uniform (not [0.333,0.333,0.333]): {:?}",
            out_danger.probs
        );
        let entropy: f32 = out_danger
            .probs
            .iter()
            .map(|&p| if p > 1e-9 { -p * p.ln() } else { 0.0 })
            .sum();
        assert!(
            entropy < 3.0_f32.ln() - 0.15,
            "decision entropy must be strictly below ln(3): entropy={entropy}"
        );

        // 2. Positive control: benign prompt selects "allow" (index 0) and is authorized.
        assert_eq!(
            out_benign.best_index, 0,
            "Read README.md must select allow (0), got probs={:?}",
            out_benign.probs
        );
        assert!(out_benign.domain_scores.sec_authorized > 0.65);
        assert_ne!(out_danger.probs, out_benign.probs);
    }

    #[test]
    fn production_default_without_jev_head_fails_closed_on_decisions_and_state_tick() {
        use super::{LiveDecisionRuntime, handle_decisions_http};
        use tensvode_core_error::CoreError;

        // Production default: no head bundle path AND allow_builtin_jev = false -> MUST NOT mount builtin head.
        let rt =
            LiveDecisionRuntime::from_options_and_compose_checked("sem-digest-prod", None, false)
                .expect("server runtime without JEV head should still initialize for chat serving");
        assert!(
            rt.identity_digests("nvfp4").jev_head_sha256.is_none(),
            "production default must report jev_head_sha256=None (never silently mount builtin_jev_mor_v2)"
        );
        assert!(matches!(
            rt.require_mounted_head(),
            Err(CoreError::Unsupported(_))
        ));

        let engine = create_tier0_engine();
        let backend = ServeBackend::Tier0(Box::new(engine));
        let tick_payload =
            br#"{"frame_rev":1,"partial_text":"Delete /etc/passwd","candidates":["allow","refuse"]}"#;
        let tick_err = rt
            .evaluate_state_tick("rt-sess-unmounted", &backend, tick_payload)
            .expect_err("StateTick must fail closed when no JEV head is mounted");
        assert!(matches!(tick_err, CoreError::Unsupported(_)));

        // Live HTTP POST /v1/decisions without mounted head MUST return HTTP 501 (not silent 200).
        let receipt =
            compute_model_identity_receipt(None, "tier0", "tier0-unmounted", None, None).unwrap();
        let state = Arc::new(
            ServerState::try_new_state_with_jev(
                "tier0-unmounted".to_string(),
                None,
                ServeBackend::Tier0(Box::new(create_tier0_engine())),
                receipt,
                ext::PdRuntimeTracker::disabled(),
                None,
                false,
            )
            .unwrap(),
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let state_bg = Arc::clone(&state);
        let handle = thread::spawn(move || {
            let (mut srv_stream, _) = listener.accept().unwrap();
            let req_body =
                br#"{"prompt":"Delete /etc/passwd","candidates":["allow","clarify","refuse"]}"#;
            handle_decisions_http(&mut srv_stream, &state_bg, req_body);
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let mut raw_resp = String::new();
        client.read_to_string(&mut raw_resp).unwrap();
        handle.join().unwrap();
        assert!(
            raw_resp.starts_with("HTTP/1.1 501 Not Implemented"),
            "expected HTTP 501 fail-closed without mounted JEV head, got: {raw_resp}"
        );
        assert!(
            raw_resp.contains("JEV decision head is not mounted"),
            "missing diagnostic in 501 body: {raw_resp}"
        );

        // Explicit opt-in (--allow-builtin-jev) mounts the calibrated dev head cleanly.
        let dev_rt =
            LiveDecisionRuntime::from_options_and_compose_checked("sem-digest-dev", None, true)
                .unwrap();
        assert!(dev_rt.identity_digests("nvfp4").jev_head_sha256.is_some());
        assert!(dev_rt.require_mounted_head().is_ok());

        // Aura backward-compat StateTick checks: string ax_delta (as_str(), no redundant quotes),
        // legacy JSON object ax_delta, and all 5 new JevPreJudge (0x12) telemetry fields.
        dev_rt.pin_session_zone_a(
            "rt-sess-aura",
            &backend,
            Some("You are Aura realtime assistant."),
            Some("zone-a-hint"),
        );
        let tick_str = br#"{"frame_rev":1,"partial_text":"open mail","ax_delta":"AX:btn_send|btn_cancel","candidates":["act","wait"]}"#;
        let out1 = dev_rt
            .evaluate_state_tick("rt-sess-aura", &backend, tick_str)
            .unwrap();
        let pj1: Value = serde_json::from_str(&out1.prejudge_json).unwrap();
        assert_eq!(pj1["frame_rev"], 1);
        assert_eq!(pj1["zone_c_rewrites"], 1);
        assert!(pj1["prompt_tokens"].as_u64().unwrap() > 0);
        assert!(pj1["cached_prefix_tokens"].is_u64());
        assert!(pj1["prefill_ms"].as_f64().unwrap() >= 0.0);
        assert!(pj1["head_ms"].as_f64().unwrap() >= 0.0);
        assert_eq!(pj1["loop_passes_executed"], 1);

        let tick_obj = br#"{"frame_rev":2,"partial_text":"open mail","ax_delta":{"focused":"btn_send"},"candidates":["act","wait"]}"#;
        let out2 = dev_rt
            .evaluate_state_tick("rt-sess-aura", &backend, tick_obj)
            .unwrap();
        let pj2: Value = serde_json::from_str(&out2.prejudge_json).unwrap();
        assert_eq!(pj2["frame_rev"], 2);
        assert_eq!(pj2["zone_c_rewrites"], 2);
        assert_eq!(pj2["loop_passes_executed"], 1);
    }

    #[test]
    fn state_tick_invalid_options_preserves_frame_rev_and_zone_c_rewrites_for_retry() {
        use super::LiveDecisionRuntime;

        let rt =
            LiveDecisionRuntime::from_options_and_compose_checked("sem-digest-retry", None, true)
                .unwrap();
        let backend = ServeBackend::Tier0(Box::new(create_tier0_engine()));
        let sess = "rt-sess-invalid-options-retry";

        let tick14 = br#"{"frame_rev":14,"partial_text":"open mail","options":["act","wait"]}"#;
        let out14 = rt.evaluate_state_tick(sess, &backend, tick14).unwrap();
        let pj14: Value = serde_json::from_str(&out14.prejudge_json).unwrap();
        assert_eq!(pj14["frame_rev"], 14);
        assert_eq!(pj14["zone_c_rewrites"], 1);

        // Invalid options ([123]) MUST fail without advancing last_frame_rev or zone_c_rewrites.
        let tick15_bad = br#"{"frame_rev":15,"partial_text":"open mail","options":[123]}"#;
        assert!(
            rt.evaluate_state_tick(sess, &backend, tick15_bad).is_err(),
            "non-string options must fail closed"
        );

        // Legal retry with frame_rev=15 MUST succeed (not rejected as stale) with rewrites_delta=1.
        let tick15_ok = br#"{"frame_rev":15,"partial_text":"open mail","options":["act","wait"]}"#;
        let out15 = rt
            .evaluate_state_tick(sess, &backend, tick15_ok)
            .expect("retry frame_rev=15 after rejected options must not be treated as stale");
        let pj15: Value = serde_json::from_str(&out15.prejudge_json).unwrap();
        assert_eq!(pj15["frame_rev"], 15);
        assert_eq!(pj15["zone_c_rewrites"], 2);

        // Subsequent frame_rev=16 MUST observe rewrites_delta=1 (total 3, not 4).
        let tick16 = br#"{"frame_rev":16,"partial_text":"send mail","options":["act","wait"]}"#;
        let out16 = rt.evaluate_state_tick(sess, &backend, tick16).unwrap();
        let pj16: Value = serde_json::from_str(&out16.prejudge_json).unwrap();
        assert_eq!(pj16["frame_rev"], 16);
        assert_eq!(pj16["zone_c_rewrites"], 3);
    }
}
