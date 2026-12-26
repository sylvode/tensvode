//! Next-step forecast and adaptive reasoning serving (`POST /v1/forecasts`) plus atomic
//! per-generation decision/forecast leases (`GenerationDecisionLease`) shared across
//! `/v1/decisions`, `/v1/forecasts`, `/health`, `/v1/models`, and `StateTick`.

use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{
    BoundedDecisionRequest, ComputeBudget, ForecastMode, JevMoRDecisionHead,
    TV_COMPOSE_JEV_SCHEMA_V2, TV_JEV_FORECAST_SCHEMA_V3,
};
use tensvode_model_ir::ObservationSiteContract;

use super::serve_candidate_parse::{ParsedDecisionCandidates, parse_strict_decision_candidates};
use super::serve_decisions_http::{
    ExtendedServeIdentityDigests, build_default_calibrated_jev_head_pub, domain_scores_to_json_pub,
    query_scores_to_json_pub,
};
use super::serve_forecasts_v3::{
    MountedForecastRuntime, RequestedForecastBackend, handle_v3_or_jam_forecast,
    load_forecast_runtime_from_path, next_forecast_request_id,
};
use super::{ServeBackend, ServerState, write_http_response, write_json_error};

/// Immutable decision/forecast lease pinned atomically inside every `LiveSnapshotPayload`.
///
/// Guarantees that `(backend, head/runtime, writeback, tokenizer/receipt, cache_namespace, generation_id)`
/// move together across `/v1/quant/activate`, `/v1/quant/rollback`, `/v1/forecasts/rollback`, and
/// adapter hot-swaps so in-flight requests and scoring/writeback sites never split across generations.
#[derive(Clone)]
pub(crate) struct GenerationDecisionLease {
    pub generation_id: u64,
    pub cache_namespace: String,
    pub head: Option<Arc<JevMoRDecisionHead>>,
    pub forecast_runtime: Option<MountedForecastRuntime>,
    pub jev_head_sha256: Option<String>,
    pub jev_head_source: Option<&'static str>,
    pub writeback_enabled: bool,
    /// Independent online writeback execution gate for `/v1/forecasts` (`D09` §8: default OFF in v1).
    pub online_writeback_enabled: bool,
    pub writeback_site: Option<String>,
    pub compose_graph_sha256: Option<String>,
    pub abliteration_patch_sha256: Option<String>,
}

impl GenerationDecisionLease {
    pub(crate) fn require_mounted_head(
        &self,
    ) -> CoreResult<(&JevMoRDecisionHead, &str, Option<&'static str>)> {
        match (self.head.as_deref(), self.jev_head_sha256.as_deref()) {
            (Some(h), Some(sha)) => Ok((h, sha, self.jev_head_source)),
            (None, Some(_)) if self.forecast_runtime.is_some() => Err(CoreError::Unsupported(
                "mounted head is a v3/JAM forecast runtime (`POST /v1/forecasts`); legacy `/v1/decisions` requires a v2 JevMoRDecisionHead",
            )),
            _ => Err(CoreError::Unsupported(
                "JEV decision head is not mounted: pass --jev-head <bundle_dir>, load a fused TVQPACK with embedded JEV head, or set TV_JEV_HEAD_PATH",
            )),
        }
    }

    pub(crate) fn require_mounted_forecast_runtime(
        &self,
    ) -> CoreResult<(&MountedForecastRuntime, &str, Option<&'static str>)> {
        match (
            self.forecast_runtime.as_ref(),
            self.jev_head_sha256.as_deref(),
        ) {
            (Some(rt), Some(sha)) => Ok((rt, sha, self.jev_head_source)),
            _ => Err(CoreError::Unsupported(
                "forecast head/runtime is not mounted: pass --jev-head <v2|v3|composite_dir>, load a fused TVQPACK with embedded JEV head, or set TV_JEV_HEAD_PATH",
            )),
        }
    }

    pub(super) fn identity_digests(&self, quant_codec: &str) -> ExtendedServeIdentityDigests {
        let qc = quant_codec.trim();
        ExtendedServeIdentityDigests {
            compose_graph_sha256: self.compose_graph_sha256.clone(),
            jev_head_sha256: self.jev_head_sha256.clone(),
            jev_head_source: self.jev_head_source,
            writeback_enabled: self.writeback_enabled,
            writeback_site: self.writeback_site.clone(),
            quant_codec: (!qc.is_empty()).then(|| qc.to_string()),
            abliteration_patch_sha256: self.abliteration_patch_sha256.clone(),
        }
    }
}

fn backend_expected_hidden_dim(backend: &ServeBackend) -> Option<usize> {
    match backend {
        ServeBackend::Inkling2(engine) => Some(engine.metadata().embedding_length),
        ServeBackend::Qwen4(engine) => Some(engine.hidden_dim()),
        ServeBackend::TvqPack(pkg) => pkg
            .real_inkling2_engine()
            .map(|ink2| ink2.weights().spec.hidden_size),
        _ => None,
    }
}

/// Resolves an atomic [`GenerationDecisionLease`] for a serving snapshot.
///
/// Rejects dimension mismatches between a real mounted head (`embedded` or `sidecar`) and the
/// backend's hidden dimension so implicit dimension folding never hides incompatible swaps.
pub(crate) fn resolve_generation_decision_lease(
    compose_semantic_digest: &str,
    cli_head_path: Option<&Path>,
    allow_builtin_jev: bool,
    backend: &ServeBackend,
    generation_id: u64,
    cache_namespace: String,
) -> CoreResult<GenerationDecisionLease> {
    let explicit_path = cli_head_path.map(Path::to_path_buf).or_else(|| {
        std::env::var("TV_JEV_HEAD_PATH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
    });

    let expected_sha = std::env::var("TV_JEV_EXPECTED_SHA256")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let embedded = match backend {
        ServeBackend::TvqPack(pkg) => pkg.embedded_jev_head().map(|(h, sha)| {
            let wb_site = pkg
                .embedded_writeback()
                .map(|w| format!("layer={} pass={}", w.site_id.layer, w.site_id.pass));
            (
                h.clone(),
                sha.to_string(),
                wb_site.is_some(),
                wb_site,
                pkg.abliteration_patch_sha256().map(ToOwned::to_owned),
            )
        }),
        _ => None,
    };

    let expected_hdim = backend_expected_hidden_dim(backend);
    let online_writeback_enabled = std::env::var("TV_FORECAST_ONLINE_WRITEBACK")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
    let (
        head,
        forecast_runtime,
        jev_sha,
        jev_head_source,
        writeback_enabled,
        writeback_site,
        embedded_ablit,
    ) = match explicit_path {
        Some(path) => {
            let (rt, sha, wb_site) = load_forecast_runtime_from_path(&path)?;
            if let Some(b_dim) = expected_hdim
                && rt.hidden_dim() != b_dim
            {
                return Err(CoreError::InvalidLayout(
                    "sidecar JEV/forecast head hidden_dim does not match backend hidden_dim (implicit folding disabled)",
                ));
            }
            let legacy_head = rt.legacy_mor().cloned();
            let emb_ablit = embedded.and_then(|(_, _, _, _, a)| a);
            (
                legacy_head,
                Some(rt),
                Some(sha),
                Some("sidecar"),
                wb_site.is_some(),
                wb_site,
                emb_ablit,
            )
        }
        None => {
            if let Some((emb_head, emb_sha, wb_en, wb_site, ablit)) = embedded {
                if let Some(b_dim) = expected_hdim
                    && emb_head.hidden_dim != b_dim
                {
                    return Err(CoreError::InvalidLayout(
                        "embedded TVQPACK JEV head hidden_dim does not match backend hidden_dim",
                    ));
                }
                let arc_h = Arc::new(emb_head);
                (
                    Some(Arc::clone(&arc_h)),
                    Some(MountedForecastRuntime::LegacyMorV2(arc_h)),
                    Some(emb_sha),
                    Some("embedded"),
                    wb_en,
                    wb_site,
                    ablit,
                )
            } else if allow_builtin_jev {
                let (h, sha) = build_default_calibrated_jev_head_pub();
                let arc_h = Arc::new(h);
                (
                    Some(Arc::clone(&arc_h)),
                    Some(MountedForecastRuntime::LegacyMorV2(arc_h)),
                    Some(sha),
                    Some("builtin"),
                    false,
                    None,
                    None,
                )
            } else {
                if expected_sha.is_some() {
                    return Err(CoreError::Config(
                        "TV_JEV_EXPECTED_SHA256 is set but no --jev-head / TV_JEV_HEAD_PATH or embedded TVQPACK head was provided",
                    ));
                }
                (None, None, None, None, false, None, None)
            }
        }
    };

    if let (Some(expected), Some(actual)) = (expected_sha.as_deref(), jev_sha.as_deref())
        && actual.to_ascii_lowercase() != expected
    {
        return Err(CoreError::ArtifactVerify(
            "loaded JEV head SHA-256 does not match TV_JEV_EXPECTED_SHA256",
        ));
    }

    let compose_graph_sha256 = std::env::var("TV_COMPOSE_GRAPH_SHA256")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            (!compose_semantic_digest.trim().is_empty())
                .then(|| compose_semantic_digest.to_string())
        });
    let abliteration_patch_sha256 = std::env::var("TV_ABLITERATION_PATCH_SHA256")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or(embedded_ablit);

    Ok(GenerationDecisionLease {
        generation_id,
        cache_namespace,
        head,
        forecast_runtime,
        jev_head_sha256: jev_sha,
        jev_head_source,
        writeback_enabled,
        online_writeback_enabled,
        writeback_site,
        compose_graph_sha256,
        abliteration_patch_sha256,
    })
}

/// Validates hidden-state dimensionality against the mounted head.
///
/// For any real head (`embedded` or `sidecar`), `h.len() != target_dim` fails closed (NO implicit
/// folding or truncation). Only the explicit dev/test `builtin` 16D head permits deterministic
/// projection.
pub(crate) fn strict_align_hidden_dim(
    h: Vec<f32>,
    target_dim: usize,
    head_source: Option<&'static str>,
) -> CoreResult<Vec<f32>> {
    if h.is_empty() || !h.iter().all(|v| v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "extracted hidden state is empty or contains non-finite values",
        ));
    }
    if h.len() == target_dim {
        return Ok(h);
    }
    if head_source != Some("builtin") {
        return Err(CoreError::InvalidLayout(
            "hidden_dim mismatch between backend and mounted JEV head (implicit dimension folding disabled)",
        ));
    }
    let mut proj = vec![0.0_f32; target_dim];
    for (i, &v) in h.iter().enumerate() {
        let sign = if (i / target_dim) % 2 == 0 { 1.0 } else { -1.0 };
        proj[i % target_dim] += sign * v;
    }
    let norm = proj.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
    for v in &mut proj {
        *v /= norm;
    }
    Ok(proj)
}

/// Extracted hidden-state telemetry returned to `/v1/forecasts`.
struct ForecastHiddenTrace {
    hidden: Vec<f32>,
    device: &'static str,
    gpu_resident_hidden: bool,
    feature_mode: &'static str,
    layers_executed: usize,
    loop_passes_executed: u8,
}

fn extract_forecast_hidden(
    backend: &ServeBackend,
    prompt_text: &str,
    target_dim: usize,
    head_source: Option<&'static str>,
) -> CoreResult<ForecastHiddenTrace> {
    let (raw_hidden, device, gpu_resident, feature_mode, layers_executed, loop_passes) =
        match backend {
            ServeBackend::TvqPack(pkg) if pkg.real_inkling2_engine().is_some() => {
                let ink2 = pkg
                    .real_inkling2_engine()
                    .ok_or(CoreError::Unsupported("missing fused Inkling2 runtime"))?;
                let out = ink2.extract_loop1_hidden_with_zone_a(&[], prompt_text)?;
                let dev = if out.used_resident_gpu {
                    ink2.causal_decode_device()
                } else {
                    "cpu"
                };
                (
                    out.hidden,
                    dev,
                    out.used_resident_gpu,
                    out.feature_mode,
                    out.layers_executed,
                    out.loop_passes_executed,
                )
            }
            ServeBackend::Inkling2(engine) => {
                let out = engine.extract_loop1_decision_hidden_with_zone_a(&[], prompt_text)?;
                let dev = if out.used_resident_gpu {
                    "gpu-resident"
                } else {
                    "cpu"
                };
                (
                    out.hidden,
                    dev,
                    out.used_resident_gpu,
                    out.feature_mode,
                    out.layers_executed,
                    out.loop_passes_executed,
                )
            }
            ServeBackend::Qwen4(engine) => {
                engine.extract_post_mix_norm_hidden_for_prompt(prompt_text)?
            }
            ServeBackend::Tier0(engine) => {
                let input_bytes = if prompt_text.is_empty() {
                    b" ".as_slice()
                } else {
                    prompt_text.as_bytes()
                };
                let (h, used_gpu) = engine.extract_final_norm_hidden_single_pass(input_bytes)?;
                (
                    h,
                    if used_gpu { "gpu" } else { "cpu" },
                    used_gpu,
                    "tier0_final_norm",
                    1,
                    1,
                )
            }
            ServeBackend::Ds41(engine) => {
                let ids = engine.tokenizer().encode_user_prompt(prompt_text)?;
                let mut sess = engine.new_session();
                let h = engine.forward_final_norm_hidden(&ids, 0, &mut sess)?;
                let gpu = tensvode_engine_sdk::Ds41RealEngine::metal4_nax_active();
                (
                    h,
                    if gpu { "metal4-nax" } else { "cpu" },
                    gpu,
                    "ds41_final_norm",
                    1,
                    1,
                )
            }
            _ => {
                return Err(CoreError::Unsupported(
                    "mounted backend does not support causal hidden extraction for /v1/forecasts",
                ));
            }
        };

    let hidden = strict_align_hidden_dim(raw_hidden, target_dim, head_source)?;
    Ok(ForecastHiddenTrace {
        hidden,
        device,
        gpu_resident_hidden: gpu_resident,
        feature_mode,
        layers_executed,
        loop_passes_executed: loop_passes,
    })
}

fn parse_forecast_mode(root: &Value) -> CoreResult<ForecastMode> {
    match root.get("mode").and_then(Value::as_str) {
        None | Some("predict_only") => Ok(ForecastMode::PredictOnly),
        Some("shadow") => Ok(ForecastMode::Shadow),
        Some("adaptive") => Ok(ForecastMode::Adaptive),
        Some("adaptive_writeback") => Ok(ForecastMode::AdaptiveWriteback),
        Some(_) => Err(CoreError::Config(
            "mode must be one of predict_only, shadow, adaptive, adaptive_writeback",
        )),
    }
}

fn mode_str(m: ForecastMode) -> &'static str {
    match m {
        ForecastMode::PredictOnly => "predict_only",
        ForecastMode::Shadow => "shadow",
        ForecastMode::Adaptive => "adaptive",
        ForecastMode::AdaptiveWriteback => "adaptive_writeback",
    }
}

/// Handles `POST /v1/forecasts`: general next-step candidate forecasting & adaptive compute
/// planning separated from legacy 3-class refusal gates (`legacy_3class_used = false`).
pub(super) fn handle_forecasts_http(stream: &mut TcpStream, state: &ServerState, body: &[u8]) {
    let t0 = Instant::now();
    let root: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                &format!("invalid JSON body for /v1/forecasts: {e}"),
                "invalid_request_error",
            );
            return;
        }
    };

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
            "/v1/forecasts requires `prompt` string or `messages` array",
            "invalid_request_error",
        );
        return;
    };

    let mode = match parse_forecast_mode(&root) {
        Ok(m) => m,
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

    let output_kind = match root.get("output_kind").and_then(Value::as_str) {
        None | Some("structured_forecast") => "structured_forecast",
        Some("text_generation") => "text_generation",
        Some(_) => {
            write_json_error(
                stream,
                400,
                "Bad Request",
                "output_kind must be `structured_forecast` or `text_generation`",
                "invalid_request_error",
            );
            return;
        }
    };

    let req_backend = match RequestedForecastBackend::parse(&root) {
        Ok(rb) => rb,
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

    let snap = state.active_payload();
    let request_id = next_forecast_request_id(snap.decision_lease.generation_id);
    let (mounted_rt, mounted_sha, head_source) =
        match snap.decision_lease.require_mounted_forecast_runtime() {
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

    let has_explicit_candidates = root.get("candidates").is_some()
        || root.get("options").is_some()
        || root.get("candidate_embeddings").is_some();

    let parsed_opt = if has_explicit_candidates {
        match parse_strict_decision_candidates(&root, Some(mounted_rt.action_dim())) {
            Ok(c) => Some(c),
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
        }
    } else {
        None
    };

    let trace = match extract_forecast_hidden(
        &snap.backend,
        &prompt_text,
        mounted_rt.hidden_dim(),
        head_source,
    ) {
        Ok(t) => t,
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

    let act_min_confidence = root
        .get("act_min_confidence")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    let escalate_threshold = root
        .get("escalate_threshold")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    let max_passes = root
        .get("max_passes")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 4))
        .unwrap_or(3);
    let budget = ComputeBudget {
        min_passes: 1,
        max_passes,
        baseline_passes: 3,
        ..ComputeBudget::default()
    };

    let base_sha_for_contract = if snap.receipt.base_sha256.is_empty() {
        "0".repeat(64)
    } else {
        snap.receipt.base_sha256.clone()
    };
    let actual_contract = match ObservationSiteContract::from_runtime_feature_mode(
        base_sha_for_contract,
        trace.feature_mode,
        trace.hidden.len(),
        trace.layers_executed,
        trace.loop_passes_executed as usize,
        trace.device,
    ) {
        Ok(c) => c,
        Err(e) => {
            write_json_error(
                stream,
                500,
                "Internal Server Error",
                &e.to_string(),
                "contract_error",
            );
            return;
        }
    };

    let mounted_head = match mounted_rt {
        MountedForecastRuntime::LegacyMorV2(mor) => {
            if matches!(
                req_backend,
                RequestedForecastBackend::JevV3Linear | RequestedForecastBackend::JevV3JamResidual
            ) {
                write_json_error(
                    stream,
                    501,
                    "Not Implemented",
                    "explicit v3/JAM backend requested on /v1/forecasts, but only legacy `tv-compose-jev-v2` MoR head is mounted",
                    "unsupported_error",
                );
                return;
            }
            mor.as_ref()
        }
        MountedForecastRuntime::ForecastV3Linear { .. }
        | MountedForecastRuntime::ForecastV3JamComposite(_) => {
            handle_v3_or_jam_forecast(
                stream,
                state,
                &root,
                t0,
                &request_id,
                req_backend,
                mode,
                mode_str(mode),
                output_kind,
                &snap.decision_lease,
                mounted_sha,
                head_source,
                &actual_contract,
                &trace.hidden,
                trace.device,
                trace.gpu_resident_hidden,
                trace.feature_mode,
                trace.layers_executed,
                trace.loop_passes_executed,
                parsed_opt,
                &budget,
                &snap.receipt.artifact_id,
                mounted_rt,
            );
            return;
        }
    };

    let allow_early_stop = matches!(
        mode,
        ForecastMode::Adaptive | ForecastMode::AdaptiveWriteback
    );

    let (
        needs_candidates,
        best_action_id,
        ranked_candidates,
        confidence,
        entropy_nats,
        should_abstain,
        escalate_loops,
        domain_scores_json,
        query_scores_json,
    ) = match parsed_opt {
        None => (
            true,
            Value::Null,
            Vec::new(),
            0.0_f32,
            0.0_f32,
            true,
            false,
            Value::Null,
            Value::Null,
        ),
        Some(ParsedDecisionCandidates::Bound(bindings)) => {
            let res = match mounted_head.prejudge_bound_candidates(
                &trace.hidden,
                &bindings,
                act_min_confidence,
                escalate_threshold,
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
            let best_id = bindings
                .get(res.decision.best_index)
                .map(|b| Value::String(b.action_id.clone()))
                .unwrap_or(Value::Null);
            let ranked = res
                .ranked
                .into_iter()
                .map(|s| json!({ "id": s.action_id, "raw_score": s.raw_score, "prob": s.prob }))
                .collect();
            (
                false,
                best_id,
                ranked,
                res.decision.confidence,
                res.decision.entropy_nats,
                res.decision.should_abstain,
                res.decision.escalate_loops,
                domain_scores_to_json_pub(&res.decision.domain_scores),
                query_scores_to_json_pub(&res.decision.query_scores),
            )
        }
        Some(ParsedDecisionCandidates::LabelsOnly(labels)) => {
            let req = BoundedDecisionRequest {
                candidate_embeddings: Vec::new(),
                candidate_labels: labels.clone(),
                act_min_confidence,
                escalate_threshold,
            };
            let dec = match mounted_head.prejudge_bounded(&trace.hidden, &req) {
                Ok(d) => d,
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
            let best_id = labels
                .get(dec.best_index)
                .cloned()
                .map(Value::String)
                .unwrap_or(Value::Null);
            let ranked = labels
                .iter()
                .zip(dec.probs.iter())
                .map(|(lbl, &p)| json!({ "id": lbl, "prob": p }))
                .collect();
            (
                false,
                best_id,
                ranked,
                dec.confidence,
                dec.entropy_nats,
                dec.should_abstain,
                dec.escalate_loops,
                domain_scores_to_json_pub(&dec.domain_scores),
                query_scores_to_json_pub(&dec.query_scores),
            )
        }
    };

    let early_stop = allow_early_stop && !escalate_loops && !should_abstain;
    let recommended_passes = if escalate_loops {
        budget.max_passes
    } else if early_stop {
        budget.min_passes
    } else {
        budget.max_passes.min(budget.baseline_passes)
    };
    // Legacy MoR compatibility route: never fabricates `writeback_applied: true` without a real
    // writeback execution receipt from this request (`D09` / `F05`).
    let writeback_receipt: Option<super::serve_forecasts_v3::WritebackExecutionReceipt> = None;
    let writeback_applied = writeback_receipt.is_some();
    let candidate_count = ranked_candidates.len();
    let predictor_invocations = 0_usize;
    let feature_contract_digest = actual_contract.feature_contract_digest();

    let decision_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let payload = json!({
        "schema": TV_JEV_FORECAST_SCHEMA_V3,
        "request_id": request_id,
        "model": state.model_id,
        "mode": mode_str(mode),
        "output_kind": output_kind,
        "requested_backend": req_backend.as_str(),
        "executed_backend": "jev_mor_v2",
        "checkpoint_schema": TV_COMPOSE_JEV_SCHEMA_V2,
        "artifact_digest": mounted_sha,
        "feature_contract_digest": feature_contract_digest,
        "predictor_invocations": predictor_invocations,
        "candidate_count": candidate_count,
        "fallback_reason": Value::Null,
        "writeback_receipt": writeback_receipt,
        "needs_candidates": needs_candidates,
        "best_action_id": best_action_id,
        "ranked_candidates": ranked_candidates,
        "confidence": confidence,
        "entropy_nats": entropy_nats,
        "should_abstain": should_abstain,
        "compute_plan": {
            "recommended_passes": recommended_passes,
            "early_stop": early_stop,
            "escalate_loops": escalate_loops,
            "writeback_applied": writeback_applied,
            "writeback_site": snap.decision_lease.writeback_site,
        },
        "domain_scores": domain_scores_json,
        "query_scores": query_scores_json,
        "device": trace.device,
        "gpu_resident_hidden": trace.gpu_resident_hidden,
        "feature_mode": trace.feature_mode,
        "layers_executed": trace.layers_executed,
        "loop_passes_executed": trace.loop_passes_executed,
        "lm_head_calls": 0_usize,
        "re_prefill_count": 0_usize,
        "decision_ms": decision_ms,
        "legacy_3class_used": false,
        "generation_id": snap.decision_lease.generation_id,
        "cache_namespace": snap.decision_lease.cache_namespace,
        "artifact_id": snap.receipt.artifact_id,
        "jev_head_sha256": mounted_sha,
        "jev_head_source": head_source,
    });
    let resp = payload.to_string();
    write_http_response(stream, 200, "OK", "application/json", resp.as_bytes());
}

#[cfg(test)]
#[path = "serve_forecasts_tests.rs"]
mod tests;
