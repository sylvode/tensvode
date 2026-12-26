//! Explicit v3 (`ForecastHeadV3`) and JAM composite (`tv-jev-jam-composite/v1`) runtime routing,
//! writeback receipt verification, read-only shadow execution, fail-closed vs explicit degrade,
//! and atomic release rollback for `POST /v1/forecasts` (`D09`, `F05`, `F09`).

use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{
    CandidateBinding, CausalHistory, ComputeBudget, ForecastHeadV3, ForecastMode, ForecastSet,
    JevMoRDecisionHead, PastExecutedAction, TV_COMPOSE_JEV_SCHEMA_V2, TV_JEV_FORECAST_SCHEMA_V3,
    ZeroInitGatedWritebackModule, apply_validated_gated_writeback,
    import_readout_dir_to_head_bundle, load_head_bundle_dir,
};
use tensvode_model_ir::{ObservationSiteContract, TV_JEV_JAM_COMPOSITE_SCHEMA_V1, sha256_hex};
use tensvode_model_jam::{
    CompositeReleaseManifest, JamResidualPredictor, load_composite_release_strict,
    resolve_composite_release_dir, rollback_composite_release_atomic,
};

use super::serve_candidate_parse::ParsedDecisionCandidates;
use super::serve_forecasts_http::GenerationDecisionLease;
use super::{ServeBackend, ServerState, write_http_response, write_json_error};

static FORECAST_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_forecast_request_id(generation_id: u64) -> String {
    let seq = FORECAST_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("fcast-g{generation_id}-{seq:08x}")
}

/// Mounted `tv-jev-jam-composite/v1` runtime bundle with explicit degrade & rollback metadata.
#[derive(Clone, Debug)]
pub(crate) struct MountedJamComposite {
    pub predictor: Arc<JamResidualPredictor>,
    pub manifest: CompositeReleaseManifest,
    pub release_root: Option<PathBuf>,
    #[allow(dead_code)]
    pub release_digest: String,
    pub injected_fault: Option<String>,
}

/// Explicit startup/generation runtime enum for `/v1/forecasts` (`D09` §8).
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub(crate) enum MountedForecastRuntime {
    LegacyMorV2(Arc<JevMoRDecisionHead>),
    ForecastV3Linear {
        head: Arc<ForecastHeadV3>,
        contract: Option<ObservationSiteContract>,
    },
    ForecastV3JamComposite(Arc<MountedJamComposite>),
}

impl MountedForecastRuntime {
    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        match self {
            Self::LegacyMorV2(h) => h.hidden_dim,
            Self::ForecastV3Linear { head, .. } => head.hidden_dim,
            Self::ForecastV3JamComposite(c) => c.predictor.jev_head.hidden_dim,
        }
    }

    #[must_use]
    pub fn action_dim(&self) -> usize {
        match self {
            Self::LegacyMorV2(h) => h.action_dim,
            Self::ForecastV3Linear { head, .. } => head.action_dim,
            Self::ForecastV3JamComposite(c) => c.predictor.jev_head.action_dim,
        }
    }

    #[must_use]
    pub fn checkpoint_schema(&self) -> &'static str {
        match self {
            Self::LegacyMorV2(_) => TV_COMPOSE_JEV_SCHEMA_V2,
            Self::ForecastV3Linear { .. } => TV_JEV_FORECAST_SCHEMA_V3,
            Self::ForecastV3JamComposite(_) => TV_JEV_JAM_COMPOSITE_SCHEMA_V1,
        }
    }

    #[must_use]
    pub fn legacy_mor(&self) -> Option<&Arc<JevMoRDecisionHead>> {
        match self {
            Self::LegacyMorV2(h) => Some(h),
            _ => None,
        }
    }
}

/// Verified in-request online writeback execution receipt (`D09` §8).
/// `writeback_applied` MUST ONLY be `true` when bound to a non-empty `receipt_id` here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WritebackExecutionReceipt {
    pub receipt_id: String,
    pub site: String,
    pub pass_applied: u8,
    pub gate_alpha: f32,
    pub residual_l2_norm: f32,
    pub post_writeback_digest: String,
}

/// Loads any supported JEV / composite directory (`tv-jev-jam-composite/v1`, `tv-jev-forecast/v3`,
/// or `tv-compose-jev-v2`) into an explicit [`MountedForecastRuntime`].
pub(crate) fn load_forecast_runtime_from_path(
    path: &Path,
) -> CoreResult<(MountedForecastRuntime, String, Option<String>)> {
    if resolve_composite_release_dir(path).is_ok() {
        let (pred, manifest, digest) = load_composite_release_strict(path)?;
        let wb_site = pred
            .jev_head
            .writeback
            .as_ref()
            .map(|w| format!("layer={} pass={}", w.site_id.layer, w.site_id.pass));
        let release_root = if path.join("current").exists() || path.join("release").is_dir() {
            Some(path.to_path_buf())
        } else {
            path.parent()
                .and_then(Path::parent)
                .filter(|r| r.join("release").is_dir())
                .map(Path::to_path_buf)
        };
        let mounted = MountedJamComposite {
            predictor: Arc::new(pred),
            manifest,
            release_root,
            release_digest: digest.clone(),
            injected_fault: None,
        };
        return Ok((
            MountedForecastRuntime::ForecastV3JamComposite(Arc::new(mounted)),
            digest,
            wb_site,
        ));
    }

    let bundle = if path.join("readout.safetensors").is_file() {
        import_readout_dir_to_head_bundle(path)?.0
    } else {
        load_head_bundle_dir(path)?
    };
    let sha = bundle.content_sha256();
    let wb_site = ZeroInitGatedWritebackModule::from_head_bundle(&bundle)?
        .map(|w| format!("layer={} pass={}", w.site_id.layer, w.site_id.pass));

    if bundle.schema == TV_JEV_FORECAST_SCHEMA_V3 {
        let v3 = ForecastHeadV3::from_head_bundle(&bundle)?;
        let contract_path = path.join("observation_contract.json");
        let contract = if contract_path.is_file() {
            let raw = std::fs::read_to_string(&contract_path).map_err(|e| {
                CoreError::IoError(format!("read {}: {e}", contract_path.display()))
            })?;
            Some(ObservationSiteContract::from_json_strict(&raw)?)
        } else {
            None
        };
        return Ok((
            MountedForecastRuntime::ForecastV3Linear {
                head: Arc::new(v3),
                contract,
            },
            sha,
            wb_site,
        ));
    }

    let mor = JevMoRDecisionHead::from_head_bundle(&bundle)?;
    Ok((
        MountedForecastRuntime::LegacyMorV2(Arc::new(mor)),
        sha,
        wb_site,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestedForecastBackend {
    Auto,
    JevMorV2,
    JevV3Linear,
    JevV3JamResidual,
}

impl RequestedForecastBackend {
    pub fn parse(root: &Value) -> CoreResult<Self> {
        match root.get("requested_backend").and_then(Value::as_str) {
            None | Some("auto") => Ok(Self::Auto),
            Some("jev_mor_v2") | Some("v2") => Ok(Self::JevMorV2),
            Some("jev_v3_linear") | Some("v3") | Some("linear") => Ok(Self::JevV3Linear),
            Some("jev_v3_jam_residual") | Some("jam-residual") | Some("jam") => {
                Ok(Self::JevV3JamResidual)
            }
            Some(_) => Err(CoreError::Config(
                "requested_backend must be one of auto, jev_mor_v2, jev_v3_linear, jev_v3_jam_residual",
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::JevMorV2 => "jev_mor_v2",
            Self::JevV3Linear => "jev_v3_linear",
            Self::JevV3JamResidual => "jev_v3_jam_residual",
        }
    }
}

fn parse_optional_goal_latent(root: &Value, expected_dim: usize) -> CoreResult<Option<Vec<f32>>> {
    let Some(g_val) = root.get("goal_latent") else {
        return Ok(None);
    };
    if g_val.is_null() {
        return Ok(None);
    }
    let arr = g_val.as_array().ok_or(CoreError::InvalidLayout(
        "`goal_latent` must be a numeric array",
    ))?;
    if arr.len() != expected_dim {
        return Err(CoreError::InvalidLayout(
            "`goal_latent` dimension does not match JEV latent_dim",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = v.as_f64().ok_or(CoreError::InvalidLayout(
            "`goal_latent` element not numeric",
        ))? as f32;
        if !f.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite `goal_latent` element",
            ));
        }
        out.push(f);
    }
    Ok(Some(out))
}

fn parse_optional_causal_history(
    root: &Value,
    z_t: Vec<f32>,
    action_dim: usize,
) -> CoreResult<Option<CausalHistory>> {
    let Some(h_val) = root.get("causal_history") else {
        return Ok(None);
    };
    if h_val.is_null() {
        return Ok(None);
    }
    // Reject any attempt to pass post-execution outcomes/future texts in causal_history (`D06` §6.3)!
    if h_val.get("execution_result").is_some()
        || h_val.get("future_actions").is_some()
        || h_val.get("observed_next").is_some()
        || h_val.get("return_text").is_some()
    {
        return Err(CoreError::Config(
            "`causal_history` must contain strictly pre-decision states and past executed actions (future/outcome fields forbidden)",
        ));
    }
    let d = z_t.len();
    let states_arr = h_val
        .get("prior_z_states")
        .and_then(Value::as_array)
        .ok_or(CoreError::InvalidLayout(
            "`causal_history.prior_z_states` must be an array",
        ))?;
    let acts_arr = h_val
        .get("past_executed_actions")
        .and_then(Value::as_array)
        .ok_or(CoreError::InvalidLayout(
            "`causal_history.past_executed_actions` must be an array",
        ))?;
    if states_arr.len() != acts_arr.len() {
        return Err(CoreError::InvalidLayout(
            "`prior_z_states` and `past_executed_actions` lengths must match",
        ));
    }
    let mut prior_z_states = Vec::with_capacity(states_arr.len());
    for s in states_arr {
        let sa = s
            .as_array()
            .ok_or(CoreError::InvalidLayout("prior_z_state must be array"))?;
        if sa.len() != d {
            return Err(CoreError::InvalidLayout(
                "prior_z_state latent_dim mismatch",
            ));
        }
        let mut row = Vec::with_capacity(d);
        for x in sa {
            let f = x
                .as_f64()
                .ok_or(CoreError::InvalidLayout("non-numeric prior_z_state"))?
                as f32;
            row.push(f);
        }
        prior_z_states.push(row);
    }
    let mut past_executed_actions = Vec::with_capacity(acts_arr.len());
    for a in acts_arr {
        let id = a
            .get("id")
            .and_then(Value::as_str)
            .ok_or(CoreError::InvalidLayout("past action missing `id`"))?
            .to_string();
        let emb_a = a
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or(CoreError::InvalidLayout("past action missing `embedding`"))?;
        if emb_a.len() != action_dim {
            return Err(CoreError::InvalidLayout(
                "past action embedding dim mismatch",
            ));
        }
        let mut sv = Vec::with_capacity(action_dim);
        for x in emb_a {
            sv.push(
                x.as_f64()
                    .ok_or(CoreError::InvalidLayout("non-numeric past action"))?
                    as f32,
            );
        }
        let dur = a
            .get("planned_duration_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.05) as f32;
        past_executed_actions.push(PastExecutedAction {
            action_id: id,
            semantic_vector: sv,
            planned_duration_s: dur,
        });
    }
    let total_t = prior_z_states.len() + 1;
    let state_times_s: Vec<f32> =
        if let Some(ta) = h_val.get("state_times_s").and_then(Value::as_array) {
            if ta.len() != total_t {
                return Err(CoreError::InvalidLayout("state_times_s length mismatch"));
            }
            ta.iter()
                .map(|v| {
                    v.as_f64()
                        .map(|f| f as f32)
                        .ok_or(CoreError::InvalidLayout("non-numeric state_times_s"))
                })
                .collect::<CoreResult<Vec<_>>>()?
        } else {
            (0..total_t).map(|i| (i as f32) * 0.05).collect()
        };
    let hist = CausalHistory {
        current_z_t: z_t,
        prior_z_states,
        past_executed_actions,
        state_times_s,
        state_valid: vec![true; total_t],
        episode_ids: vec![0_i64; total_t],
        clock_profile: Default::default(),
    };
    hist.validate()?;
    Ok(Some(hist))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn handle_v3_or_jam_forecast(
    stream: &mut TcpStream,
    state: &ServerState,
    root: &Value,
    t0: Instant,
    request_id: &str,
    req_backend: RequestedForecastBackend,
    mode: ForecastMode,
    mode_label: &'static str,
    output_kind: &'static str,
    lease: &GenerationDecisionLease,
    mounted_sha: &str,
    head_source: Option<&'static str>,
    actual_contract: &ObservationSiteContract,
    trace_hidden: &[f32],
    trace_device: &'static str,
    trace_gpu_resident: bool,
    trace_feature_mode: &'static str,
    trace_layers: usize,
    trace_passes: u8,
    parsed_opt: Option<ParsedDecisionCandidates>,
    budget: &ComputeBudget,
    receipt_artifact_id: &str,
    runtime: &MountedForecastRuntime,
) {
    if req_backend == RequestedForecastBackend::JevMorV2 {
        write_json_error(
            stream,
            422,
            "Unprocessable Entity",
            "requested_backend `jev_mor_v2` incompatible with mounted v3/JAM forecast runtime",
            "backend_mismatch_error",
        );
        return;
    }

    let bindings: Vec<CandidateBinding> = match parsed_opt {
        None => Vec::new(),
        Some(ParsedDecisionCandidates::Bound(b)) => b,
        Some(ParsedDecisionCandidates::LabelsOnly(_)) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "ForecastHeadV3 requires bound semantic_vector candidates (`{id, embedding}`) rather than label-only strings",
                "invalid_request_error",
            );
            return;
        }
    };

    let cost_weight = root
        .get("cost_weight")
        .and_then(Value::as_f64)
        .unwrap_or(0.05) as f32;

    let (head_ref, expected_contract, composite_opt): (
        &ForecastHeadV3,
        Option<&ObservationSiteContract>,
        Option<&MountedJamComposite>,
    ) = match runtime {
        MountedForecastRuntime::ForecastV3Linear { head, contract } => {
            if req_backend == RequestedForecastBackend::JevV3JamResidual {
                write_json_error(
                    stream,
                    501,
                    "Not Implemented",
                    "requested_backend `jev_v3_jam_residual` requested, but only linear `tv-jev-forecast/v3` head is mounted",
                    "unsupported_error",
                );
                return;
            }
            (head.as_ref(), contract.as_ref(), None)
        }
        MountedForecastRuntime::ForecastV3JamComposite(comp) => (
            &comp.predictor.jev_head,
            Some(&comp.predictor.feature_contract),
            Some(comp.as_ref()),
        ),
        MountedForecastRuntime::LegacyMorV2(_) => unreachable!(),
    };

    if let Some(exp_c) = expected_contract
        && let Err(e) = exp_c.verify_compatible(actual_contract)
    {
        write_json_error(
            stream,
            422,
            "Unprocessable Entity",
            &e.to_string(),
            "feature_contract_mismatch",
        );
        return;
    }

    let goal_latent = match parse_optional_goal_latent(root, head_ref.latent_dim) {
        Ok(g) => g,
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
    let z_t = match head_ref.encode_online_state(trace_hidden) {
        Ok(z) => z,
        Err(e) => {
            write_json_error(
                stream,
                422,
                "Unprocessable Entity",
                &e.to_string(),
                "shape_mismatch_error",
            );
            return;
        }
    };
    let causal_history = match parse_optional_causal_history(root, z_t.clone(), head_ref.action_dim)
    {
        Ok(h) => h,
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

    let mut fallback_reason: Option<String> = None;
    let mut shadow_telemetry: Value = Value::Null;
    let executed_backend: &'static str;
    let predictor_invocations: usize;

    let run_jam_once = |comp: &MountedJamComposite| -> CoreResult<(ForecastSet, usize)> {
        if comp.injected_fault.is_some() {
            return Err(CoreError::ArtifactVerify("injected JAM runtime fault"));
        }
        let before = comp.predictor.total_jam_invocations();
        let fset = head_ref.forecast_open_with_predictor(
            trace_hidden,
            causal_history.as_ref(),
            goal_latent.as_deref(),
            &bindings,
            cost_weight,
            None,
            comp.predictor.as_ref(),
        )?;
        let after = comp.predictor.total_jam_invocations();
        let inv = if fset.needs_candidates {
            0
        } else {
            (after.saturating_sub(before)).max(fset.candidates.len())
        };
        Ok((fset, inv))
    };

    let fset: ForecastSet = match composite_opt {
        None => {
            let fs = match head_ref.forecast_open(
                trace_hidden,
                goal_latent.as_deref(),
                &bindings,
                cost_weight,
                None,
            ) {
                Ok(r) => r,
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
            executed_backend = "jev_v3_linear";
            predictor_invocations = if fs.needs_candidates {
                0
            } else {
                fs.candidates.len()
            };
            fs
        }
        Some(comp) => {
            if matches!(mode, ForecastMode::Shadow)
                && req_backend != RequestedForecastBackend::JevV3JamResidual
            {
                // Read-only shadow mode: primary uses bound linear baseline; shadow runs JAM and discards on fault!
                let primary = match head_ref.forecast_open(
                    trace_hidden,
                    goal_latent.as_deref(),
                    &bindings,
                    cost_weight,
                    None,
                ) {
                    Ok(r) => r,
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
                match run_jam_once(comp) {
                    Ok((shadow_fs, shadow_inv)) => {
                        shadow_telemetry = json!({
                            "status": "ok",
                            "shadow_backend": "jev_v3_jam_residual",
                            "shadow_best_action_id": shadow_fs.best_action_id,
                            "top1_agreement": shadow_fs.best_action_id == primary.best_action_id,
                            "shadow_predictor_invocations": shadow_inv,
                        });
                    }
                    Err(err) => {
                        let reason = comp
                            .injected_fault
                            .clone()
                            .unwrap_or_else(|| err.to_string());
                        shadow_telemetry = json!({
                            "status": "discarded",
                            "shadow_backend": "jev_v3_jam_residual",
                            "reason": reason,
                        });
                    }
                }
                executed_backend = "jev_v3_linear";
                predictor_invocations = if primary.needs_candidates {
                    0
                } else {
                    primary.candidates.len()
                };
                primary
            } else if req_backend == RequestedForecastBackend::JevV3Linear
                || (req_backend == RequestedForecastBackend::Auto
                    && !comp.predictor.jam_branch_enabled)
            {
                let fs = match head_ref.forecast_open(
                    trace_hidden,
                    goal_latent.as_deref(),
                    &bindings,
                    cost_weight,
                    None,
                ) {
                    Ok(r) => r,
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
                executed_backend = "jev_v3_linear";
                predictor_invocations = if fs.needs_candidates {
                    0
                } else {
                    fs.candidates.len()
                };
                fs
            } else {
                // JAM residual active path: fail closed unless `allow_degrade_to_linear` is explicitly enabled
                // AND caller did not explicitly pin `requested_backend == "jev_v3_jam_residual"`.
                let strict_explicit_jam = req_backend == RequestedForecastBackend::JevV3JamResidual
                    && !root
                        .get("allow_degrade")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                match run_jam_once(comp) {
                    Ok((fs, inv)) => {
                        executed_backend = "jev_v3_jam_residual";
                        predictor_invocations = inv;
                        fs
                    }
                    Err(err) => {
                        let reason = comp
                            .injected_fault
                            .clone()
                            .unwrap_or_else(|| err.to_string());
                        if !strict_explicit_jam && comp.manifest.allow_degrade_to_linear {
                            let degraded = match head_ref.forecast_open(
                                trace_hidden,
                                goal_latent.as_deref(),
                                &bindings,
                                cost_weight,
                                None,
                            ) {
                                Ok(r) => r,
                                Err(e2) => {
                                    write_json_error(
                                        stream,
                                        500,
                                        "Internal Server Error",
                                        &e2.to_string(),
                                        "server_error",
                                    );
                                    return;
                                }
                            };
                            executed_backend = "jev_v3_linear";
                            predictor_invocations = if degraded.needs_candidates {
                                0
                            } else {
                                degraded.candidates.len()
                            };
                            fallback_reason = Some(reason);
                            degraded
                        } else {
                            write_json_error(
                                stream,
                                500,
                                "Internal Server Error",
                                &format!(
                                    "JAM predictor execution failed (strict fail-closed): {reason}"
                                ),
                                "predictor_execution_error",
                            );
                            return;
                        }
                    }
                }
            }
        }
    };

    let _ = ServeBackend::backend_label;
    let best_prob = fset.candidates.first().and_then(|c| c.calibrated_prob);

    let cplan = match head_ref.compute_value.plan_compute(
        &fset.compute_value,
        best_prob,
        budget,
        mode,
        true,
    ) {
        Ok(cp) => cp,
        Err(e) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                &e.to_string(),
                "compute_plan_error",
            );
            return;
        }
    };
    let recommended_passes = cplan.recommended_passes;
    let early_stop = recommended_passes <= budget.min_passes;
    let escalate_loops = recommended_passes > budget.min_passes;

    // Online writeback is governed by its own independent switch (`lease.online_writeback_enabled`,
    // default OFF in v1) and ONLY marks `writeback_applied = true` when a real non-zero-gate
    // writeback execution receipt is generated inside this request (`D09` §8).
    let mut writeback_receipt: Option<WritebackExecutionReceipt> = None;
    if lease.online_writeback_enabled
        && matches!(mode, ForecastMode::AdaptiveWriteback)
        && !fset.needs_candidates
        && recommended_passes >= 2
        && let Some(ref wb) = head_ref.writeback
        && wb.gate_alpha != 0.0
    {
        if let Ok(sig_16d) = head_ref
            .wb_encoder
            .encode_t_observable(&z_t, &bindings, &fset)
            && let Ok(delta) = wb.compute_delta(&sig_16d)
        {
            let mut post_h = trace_hidden.to_vec();
            let eff_gate = wb.gate_alpha.tanh();
            if apply_validated_gated_writeback(
                &mut post_h,
                &delta,
                eff_gate,
                &wb.site_id,
                &wb.site_id,
            )
            .is_ok()
            {
                let res_sq: f64 = post_h
                    .iter()
                    .zip(trace_hidden.iter())
                    .map(|(&a, &b)| {
                        let d = f64::from(a) - f64::from(b);
                        d * d
                    })
                    .sum();
                let res_norm = res_sq.sqrt() as f32;
                if res_norm > 0.0 && res_norm.is_finite() {
                    let mut post_bytes = Vec::with_capacity(post_h.len() * 4);
                    for &v in &post_h {
                        post_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    writeback_receipt = Some(WritebackExecutionReceipt {
                        receipt_id: format!("wb-rcpt-{request_id}"),
                        site: format!(
                            "layer={} pass={} site={}",
                            wb.site_id.layer, wb.site_id.pass, wb.site_id.site_name
                        ),
                        pass_applied: (wb.site_id.pass as u8).max(2),
                        gate_alpha: wb.gate_alpha,
                        residual_l2_norm: res_norm,
                        post_writeback_digest: sha256_hex(&post_bytes),
                    });
                }
            }
        }
    }
    let writeback_applied = writeback_receipt
        .as_ref()
        .is_some_and(|r| !r.receipt_id.is_empty());

    // Candidate scores MUST NOT be formatted as `"prob"` when uncalibrated (`D09` §8).
    let ranked_candidates: Vec<Value> = fset
        .candidates
        .iter()
        .map(|c| {
            json!({
                "id": c.action_id,
                "rank_score": c.rank_score,
                "calibrated_prob": c.calibrated_prob,
                "predicted_successor": c.predicted_successor,
                "estimated_value": c.estimated_value,
                "estimated_cost": c.estimated_cost,
                "uncertainty": c.uncertainty,
            })
        })
        .collect();

    let entropy_nats: Option<f32> = if fset.candidates.iter().all(|c| c.calibrated_prob.is_some())
        && !fset.candidates.is_empty()
    {
        let e: f64 = fset
            .candidates
            .iter()
            .filter_map(|c| c.calibrated_prob)
            .map(|p| {
                let pf = f64::from(p);
                if pf > 1e-12 { -pf * pf.ln() } else { 0.0 }
            })
            .sum();
        Some(e as f32)
    } else {
        None
    };

    let feature_contract_digest = actual_contract.feature_contract_digest();
    let candidate_count = ranked_candidates.len();
    let decision_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let payload = json!({
        "schema": TV_JEV_FORECAST_SCHEMA_V3,
        "request_id": request_id,
        "model": state.model_id,
        "mode": mode_label,
        "output_kind": output_kind,
        "requested_backend": req_backend.as_str(),
        "executed_backend": executed_backend,
        "checkpoint_schema": runtime.checkpoint_schema(),
        "artifact_digest": mounted_sha,
        "feature_contract_digest": feature_contract_digest,
        "predictor_invocations": predictor_invocations,
        "candidate_count": candidate_count,
        "fallback_reason": fallback_reason,
        "writeback_receipt": writeback_receipt,
        "shadow_telemetry": shadow_telemetry,
        "needs_candidates": fset.needs_candidates,
        "best_action_id": fset.best_action_id,
        "ranked_candidates": ranked_candidates,
        "calibrated_confidence": best_prob,
        "entropy_nats": entropy_nats,
        "compute_value": {
            "task_value": fset.compute_value.task_value,
            "completion_prob": fset.compute_value.completion_prob,
            "compute_gain": fset.compute_value.compute_gain,
            "uncertainty": fset.compute_value.uncertainty,
        },
        "compute_plan": {
            "recommended_passes": recommended_passes,
            "early_stop": early_stop,
            "escalate_loops": escalate_loops,
            "writeback_applied": writeback_applied,
            "writeback_site": lease.writeback_site,
        },
        "device": trace_device,
        "gpu_resident_hidden": trace_gpu_resident,
        "feature_mode": trace_feature_mode,
        "layers_executed": trace_layers,
        "loop_passes_executed": trace_passes,
        "lm_head_calls": 0_usize,
        "re_prefill_count": 0_usize,
        "decision_ms": decision_ms,
        "legacy_3class_used": false,
        "generation_id": lease.generation_id,
        "cache_namespace": lease.cache_namespace,
        "artifact_id": receipt_artifact_id,
        "jev_head_sha256": mounted_sha,
        "jev_head_source": head_source,
    });
    let resp = payload.to_string();
    write_http_response(stream, 200, "OK", "application/json", resp.as_bytes());
}

/// Handles `POST /v1/forecasts/rollback`: atomically switches the entire immutable
/// `tv-jev-jam-composite/v1` release + calibration, bumps generation/cache_namespace to clear
/// associated caches while draining in-flight request leases, and verifies fixed candidate replay (`D09` §8).
pub(crate) fn handle_forecasts_rollback_http(
    stream: &mut TcpStream,
    state: &ServerState,
    body: &[u8],
) {
    if state.native_runtime().is_some() {
        write_json_error(
            stream,
            409,
            "Conflict",
            "partial forecast/ sub-package rollback is forbidden when a tv-native-composite/v1 bundle is mounted; use whole-bundle POST /v1/native/rollback or `tv compose native rollback`",
            "whole_bundle_rollback_required",
        );
        return;
    }
    let root: Value = if body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => {
                write_json_error(
                    stream,
                    400,
                    "Bad Request",
                    &format!("invalid JSON body for /v1/forecasts/rollback: {e}"),
                    "invalid_request_error",
                );
                return;
            }
        }
    };
    let target_opt = root.get("target_release_id").and_then(Value::as_str);
    match state.rollback_forecast_composite_release(target_opt) {
        Ok((new_gen, rel_id, digest, cache_ns)) => {
            let resp = json!({
                "status": "rolled_back",
                "generation_id": new_gen,
                "active_release_id": rel_id,
                "artifact_digest": digest,
                "cache_namespace": cache_ns,
                "candidate_probe_verified": true,
            })
            .to_string();
            write_http_response(stream, 200, "OK", "application/json", resp.as_bytes());
        }
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &e.to_string(),
                "rollback_failed",
            );
        }
    }
}

pub(crate) fn handle_native_forecasts_compat(
    stream: &mut TcpStream,
    native_rt: &crate::serve_native_http::NativeBundleRuntime,
    body: &[u8],
) {
    let Ok(raw) = std::str::from_utf8(body) else {
        return write_json_error(stream, 400, "Bad Request", "invalid UTF-8", "invalid_req");
    };
    if tensvode_model_ir::reject_duplicate_json_keys(raw).is_err() {
        return write_json_error(stream, 400, "Bad Request", "duplicate key", "invalid_req");
    }
    let Ok(root) = serde_json::from_str::<Value>(raw) else {
        return write_json_error(stream, 400, "Bad Request", "bad JSON", "invalid_req");
    };
    let goal = root
        .get("prompt")
        .or_else(|| root.get("goal"))
        .and_then(Value::as_str)
        .unwrap_or("forecast");
    let cands: Vec<String> = root
        .get("candidates")
        .or_else(|| root.get("options"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or("cand").to_string())
                .collect()
        })
        .unwrap_or_default();
    match native_rt.evaluate_forecasts_compat(goal, &cands) {
        Ok(val) => write_http_response(
            stream,
            200,
            "OK",
            "application/json",
            val.to_string().as_bytes(),
        ),
        Err(CoreError::ResourceExhausted(m)) => {
            write_json_error(stream, 503, "Service Unavailable", m, "draining")
        }
        Err(e) => write_json_error(
            stream,
            422,
            "Unprocessable Entity",
            &e.to_string(),
            "forecast_error",
        ),
    }
}

pub(crate) fn resolve_previous_release_id(
    release_root: &Path,
    current_id: &str,
) -> CoreResult<String> {
    let rel_dir = release_root.join("release");
    let mut ids = Vec::new();
    for ent in std::fs::read_dir(&rel_dir)
        .map_err(|e| CoreError::IoError(format!("readdir {}: {e}", rel_dir.display())))?
    {
        let ent = ent.map_err(|e| CoreError::IoError(format!("dirent: {e}")))?;
        let name = ent.file_name().to_string_lossy().into_owned();
        if !name.starts_with('.')
            && name != current_id
            && ent.path().join("composite.json").is_file()
        {
            ids.push(name);
        }
    }
    ids.sort();
    ids.pop().ok_or(CoreError::Config(
        "no previous verified composite release available under release/",
    ))
}

pub(crate) fn execute_atomic_composite_rollback_dir(
    release_root: &Path,
    current_id: &str,
    explicit_target: Option<&str>,
) -> CoreResult<(MountedJamComposite, String, String)> {
    let target_id = match explicit_target {
        Some(t) => t.to_string(),
        None => resolve_previous_release_id(release_root, current_id)?,
    };
    let (pred, manifest, digest) = rollback_composite_release_atomic(release_root, &target_id)?;
    let mounted = MountedJamComposite {
        predictor: Arc::new(pred),
        manifest,
        release_root: Some(release_root.to_path_buf()),
        release_digest: digest.clone(),
        injected_fault: None,
    };
    Ok((mounted, target_id, digest))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::Arc;
    use std::thread;

    use serde_json::{Value, json};
    use tensvode_engine_sdk::{
        Inkling2FusionLineage, Inkling2WorkingWeights, TvqPackRuntimeEngine,
    };
    use tensvode_model_head::{
        ForecastHeadV3, JevMoRDecisionHead, TargetEncoderMode, WritebackSiteId,
        ZeroInitGatedWritebackModule,
    };
    use tensvode_model_ir::{HeadTensorEntry, ObservationSiteContract};
    use tensvode_model_jam::{
        CompositeCalibrationDoc, CompositeProvenanceDoc, JamCompositeAdapterWeights,
        JamPredictorConfig, JamPredictorManifest, JamResidualPredictor, JamSharedCausalPredictor,
        JamStandaloneBundle, encode_canonical_predictor_safetensors,
        expected_predictor_tensor_specs, publish_composite_release_atomic,
    };

    use crate::openai_serve::{ServeBackend, ServerState, ext, serve_on_listener};

    fn send_http(addr: SocketAddr, req: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let status = raw
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        let body = raw
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (status, body)
    }

    fn export_compact_pkg(dir: &std::path::Path, seed: u64) {
        let weights =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
        let head = JevMoRDecisionHead::try_new_seeded(16, 8, 1.0, 0.35, seed).unwrap();
        let bundle = head
            .to_head_bundle("fused", &weights.base_sha256, "ink", "l1", "test")
            .unwrap();
        let lineage = Inkling2FusionLineage {
            abliteration_patch_sha256: None,
            sft_adapter_sha256: None,
            rl_adapter_sha256: None,
            merged_adapter_sha256: None,
            quant_codec: "tvq.inkling2.mixed_q4g32_ste_v1".into(),
        };
        weights
            .export_to_tvqpack_with_lineage(dir, &lineage, Some(&bundle))
            .unwrap();
    }

    #[test]
    fn d09_v3_and_jam_forecasts_writeback_receipt_shadow_degrade_and_atomic_rollback() {
        let tmp = std::env::temp_dir().join(format!("tv_d09_v3_jam_http_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let pkg_dir = tmp.join("pkg");
        export_compact_pkg(&pkg_dir, 0x55AA_33CC);

        let engine = TvqPackRuntimeEngine::open(&pkg_dir).unwrap();
        let receipt = engine.identity_receipt("inkling2-d09", Some("run-d09"));
        let base_sha = receipt.base_sha256.clone();

        let jam_src = tmp.join("jam_src");
        std::fs::create_dir_all(&jam_src).unwrap();
        let cfg384 = JamPredictorConfig {
            depth: 1,
            heads: 4,
            dim_head: 16,
            mlp_dim: 64,
            delta_hidden_dim: 64,
            ..JamPredictorConfig::jam_libero_small()
        };
        let specs = expected_predictor_tensor_specs(&cfg384);
        let tensors: Vec<HeadTensorEntry> = specs
            .into_iter()
            .enumerate()
            .map(|(idx, (name, shape))| {
                let n: usize = shape.iter().product();
                let values = (0..n)
                    .map(|k| (((idx * 13 + k * 7) % 29) as f32 - 14.0) * 0.01)
                    .collect();
                HeadTensorEntry {
                    name,
                    shape,
                    values,
                }
            })
            .collect();
        let (st_bytes, idx_entries) = encode_canonical_predictor_safetensors(&tensors).unwrap();
        let idx_json = serde_json::to_string_pretty(&idx_entries).unwrap();
        let jam_manifest = JamPredictorManifest {
            schema: "tv-jam-predictor/v1".into(),
            profile: "jam-384-http".into(),
            upstream_code_repo: "Mengmouxu/JAM".into(),
            upstream_code_revision: "ac0b960".into(),
            upstream_weights_repo: "unit".into(),
            upstream_weights_revision: "unit".into(),
            source_format_version: 2,
            source_ckpt_bytes: 1024,
            source_ckpt_sha256: "b".repeat(64),
            safetensors_file: "predictor.safetensors".into(),
            safetensors_bytes: st_bytes.len() as u64,
            container_sha256: tensvode_model_ir::sha256_hex(&st_bytes),
            tensor_index_file: "tensor_index.json".into(),
            tensor_index_sha256: tensvode_model_ir::sha256_hex(idx_json.as_bytes()),
            tensor_count: idx_entries.len(),
            total_elements: idx_entries.iter().map(|e| e.elements).sum(),
            raw_tensor_bytes: idx_entries.iter().map(|e| e.elements * 4).sum(),
            input_contract: "pre_encoded_state".into(),
            action_norm_bounds: None,
            model_card_url: "https://huggingface.co/Mengmouxu/JAM-LIBERO-Small".into(),
            license_attribution: "unit".into(),
            config: cfg384,
        };
        std::fs::write(jam_src.join("predictor.safetensors"), &st_bytes).unwrap();
        std::fs::write(jam_src.join("tensor_index.json"), idx_json.as_bytes()).unwrap();
        std::fs::write(
            jam_src.join("predictor.json"),
            serde_json::to_string_pretty(&jam_manifest)
                .unwrap()
                .as_bytes(),
        )
        .unwrap();
        let jam_bundle = JamStandaloneBundle::load_verified(&jam_src).unwrap();
        let jam_pred = Arc::new(JamSharedCausalPredictor::from_bundle(&jam_bundle).unwrap());

        let contract = ObservationSiteContract::from_runtime_feature_mode(
            &base_sha,
            "causal_h1",
            16,
            4,
            1,
            "cpu",
        )
        .unwrap();
        let mut jev_v3 = ForecastHeadV3::try_new(16, 6, 4, TargetEncoderMode::Frozen, 701).unwrap();
        jev_v3.compute_value.b_gain = 1.5;
        jev_v3.compute_value.b_uncertainty = 1.2;
        let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(
            16,
            16,
            WritebackSiteId {
                layer: 3,
                pass: 2,
                site_name: "loop.pass_end".into(),
            },
        )
        .unwrap();
        wb.gate_alpha = 0.4;
        jev_v3.writeback = Some(wb);

        let mut adapters_r1 = JamCompositeAdapterWeights::try_new_seeded(6, 4, 4, 701).unwrap();
        adapters_r1.bridge.gate = 0.0;
        let pred_r1 = JamResidualPredictor::try_new(
            jev_v3.clone(),
            Arc::clone(&jam_pred),
            adapters_r1,
            None,
            "r1",
            contract.clone(),
        )
        .unwrap();

        let mut adapters_r2 = JamCompositeAdapterWeights::try_new_seeded(6, 4, 4, 702).unwrap();
        adapters_r2.bridge.gate = 0.85;
        let pred_r2 = JamResidualPredictor::try_new(
            jev_v3,
            Arc::clone(&jam_pred),
            adapters_r2,
            None,
            "r2",
            contract.clone(),
        )
        .unwrap();

        let prov = CompositeProvenanceDoc {
            schema: "tv-jev-jam-provenance/v1".into(),
            base_model_sha256: base_sha,
            jam_source_ckpt_sha256: "b".repeat(64),
            jam_predictor_container_sha256: jam_pred.container_sha256.clone(),
            feature_contract_json: contract.to_json_string(),
            feature_contract_digest: contract.feature_contract_digest(),
            clock_profile: contract.clock_profile.profile_id.clone(),
            normalization_version: contract.clock_profile.normalization_version.clone(),
            train_group_digest: "1".repeat(64),
            val_group_digest: "2".repeat(64),
            blind_test_group_digest: None,
        };
        let cal_uncal = CompositeCalibrationDoc {
            schema: "tv-jev-jam-calibration/v1".into(),
            calibration_temp: None,
            calibration_split: "none".into(),
            sample_count: 0,
            ece: None,
        };
        let cal_fitted = CompositeCalibrationDoc {
            schema: "tv-jev-jam-calibration/v1".into(),
            calibration_temp: Some(0.9),
            calibration_split: "calibrate".into(),
            sample_count: 12,
            ece: Some(0.02),
        };

        let rel_root = tmp.join("composite_serving");
        let (_, dig_r1) = publish_composite_release_atomic(
            &rel_root, "rel-001", "S1", &pred_r1, &jam_src, &cal_uncal, &prov, true,
        )
        .unwrap();
        let (_, dig_r2) = publish_composite_release_atomic(
            &rel_root,
            "rel-002",
            "S1",
            &pred_r2,
            &jam_src,
            &cal_fitted,
            &prov,
            false,
        )
        .unwrap();

        let state = Arc::new(
            ServerState::try_new_state_with_jev(
                "inkling2-d09".into(),
                Some(pkg_dir.clone()),
                ServeBackend::TvqPack(Box::new(engine)),
                receipt,
                ext::PdRuntimeTracker::disabled(),
                Some(&rel_root),
                false,
            )
            .unwrap(),
        );

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let st_srv = Arc::clone(&state);
        let srv = thread::spawn(move || serve_on_listener(&listener, st_srv, Some(7)).unwrap());

        let cands19: Vec<Value> = (0..19)
            .map(|i| {
                let f = i as f32;
                json!({
                    "id": format!("prx_tool_{i:02}"),
                    "embedding": [(f * 0.2).sin(), (f * 0.4).cos(), (f - 9.0) * 0.05, 0.25],
                    "expected_cost": 0.02 * f
                })
            })
            .collect();

        let b1 = json!({
            "prompt": "diagnose failing CI job and choose next PRX tool",
            "mode": "adaptive_writeback",
            "requested_backend": "jev_v3_jam_residual",
            "candidates": cands19,
        })
        .to_string();
        let (s1, r1) = send_http(
            addr,
            &format!(
                "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b1}",
                b1.len()
            ),
        );
        assert_eq!(s1, 200, "{r1}");
        let j1: Value = serde_json::from_str(&r1).unwrap();
        assert_eq!(j1["executed_backend"], "jev_v3_jam_residual");
        assert_eq!(j1["checkpoint_schema"], "tv-jev-jam-composite/v1");
        assert_eq!(j1["artifact_digest"], dig_r2);
        assert_eq!(j1["candidate_count"], 19);
        assert_eq!(j1["predictor_invocations"], 19);
        assert!(j1["writeback_receipt"].is_null());
        assert_eq!(j1["compute_plan"]["writeback_applied"], false);
        assert!(j1["ranked_candidates"][0].get("prob").is_none());
        let succ_jam = j1["ranked_candidates"][0]["predicted_successor"].clone();

        let b2 = json!({
            "prompt": "diagnose failing CI job and choose next PRX tool",
            "mode": "predict_only",
            "requested_backend": "jev_v3_linear",
            "candidates": cands19,
        })
        .to_string();
        let (s2, r2) = send_http(
            addr,
            &format!(
                "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b2}",
                b2.len()
            ),
        );
        assert_eq!(s2, 200, "{r2}");
        let j2: Value = serde_json::from_str(&r2).unwrap();
        assert_eq!(j2["executed_backend"], "jev_v3_linear");
        assert_ne!(j2["ranked_candidates"][0]["predicted_successor"], succ_jam);

        // Enable independent online writeback switch -> real writeback_receipt + writeback_applied == true!
        {
            let mut lease = (*state.active_payload().decision_lease).clone();
            lease.generation_id += 1;
            lease.online_writeback_enabled = true;
            state.swap_decision_lease_for_test(lease);
        }
        let (s3, r3) = send_http(
            addr,
            &format!(
                "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b1}",
                b1.len()
            ),
        );
        assert_eq!(s3, 200, "{r3}");
        let j3: Value = serde_json::from_str(&r3).unwrap();
        assert_eq!(j3["compute_plan"]["writeback_applied"], true);
        assert!(
            !j3["writeback_receipt"]["receipt_id"]
                .as_str()
                .unwrap_or("")
                .is_empty()
        );

        // Inject JAM fault on strict rel-002 -> HTTP 500 fail-closed, AND shadow mode discards fault!
        {
            let mut lease = (*state.active_payload().decision_lease).clone();
            lease.generation_id += 1;
            if let Some(super::MountedForecastRuntime::ForecastV3JamComposite(ref c)) =
                lease.forecast_runtime
            {
                let mut c2 = (**c).clone();
                c2.injected_fault = Some("simulated JAM timeout/NaN".into());
                lease.forecast_runtime = Some(
                    super::MountedForecastRuntime::ForecastV3JamComposite(Arc::new(c2)),
                );
            }
            state.swap_decision_lease_for_test(lease);
        }
        let (s4, _) = send_http(
            addr,
            &format!(
                "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b1}",
                b1.len()
            ),
        );
        assert_eq!(s4, 500);

        let b_shadow = json!({
            "prompt": "diagnose failing CI job and choose next PRX tool",
            "mode": "shadow",
            "candidates": cands19,
        })
        .to_string();
        let (s5, r5) = send_http(
            addr,
            &format!(
                "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b_shadow}",
                b_shadow.len()
            ),
        );
        assert_eq!(s5, 200, "{r5}");
        let j5: Value = serde_json::from_str(&r5).unwrap();
        assert_eq!(j5["executed_backend"], "jev_v3_linear");
        assert_eq!(j5["shadow_telemetry"]["status"], "discarded");
        assert_eq!(j5["compute_plan"]["writeback_applied"], false);

        // Atomic rollback to rel-001 (uncalibrated -> calibrated_prob == null, allow_degrade_to_linear == true)!
        let (s6, r6) = send_http(
            addr,
            &format!(
                "POST /v1/forecasts/rollback HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            ),
        );
        assert_eq!(s6, 200, "{r6}");
        let j6: Value = serde_json::from_str(&r6).unwrap();
        assert_eq!(j6["active_release_id"], "rel-001");
        assert_eq!(j6["artifact_digest"], dig_r1);

        let b_uncal = json!({
            "prompt": "diagnose failing CI job and choose next PRX tool",
            "mode": "predict_only",
            "candidates": cands19,
        })
        .to_string();
        let (s7, r7) = send_http(
            addr,
            &format!(
                "POST /v1/forecasts HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b_uncal}",
                b_uncal.len()
            ),
        );
        assert_eq!(s7, 200, "{r7}");
        let j7: Value = serde_json::from_str(&r7).unwrap();
        assert_eq!(j7["artifact_digest"], dig_r1);
        assert!(j7["ranked_candidates"][0]["calibrated_prob"].is_null());

        srv.join().unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
