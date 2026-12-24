//! Live HTTP hot-swap & bit-exact rollback endpoints for `tv serve` (`PT-06`, `R03`):
//!   - `GET  /v1/tensvode/adapter/status`
//!   - `POST /v1/tensvode/adapter/stage`
//!   - `POST /v1/tensvode/adapter/activate`
//!   - `POST /v1/tensvode/adapter/rollback`
//!
//! Supports both `tv-lora-v1` (`tv-adapter-manifest.json`) and `tv-lora-v2`
//! (`tv-lora-v2-manifest.json`) bundles against a frozen HF Safetensors base directory.
//! Uses `HotSwapSnapshotManager<Arc<LiveSnapshotPayload>>` so in-flight requests retain their
//! snapshot `Arc` through completion and rollback to `base-g0` is instantaneous & bit-exact.

use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    LoadedLoraAdapter, ModelIdentityReceipt, Qwen4GenerateOptions, ReleaseApprovalManifest,
    SdLoadPlanLifecycle, SdModelLoadPlan, build_sd_model_load_plan,
    compare_sd_report_json_with_load_plan, compute_model_identity_receipt,
    compute_model_identity_receipt_with_any_lora, compute_receipt_from_base_with_any_lora,
    detect_initial_load_plan_lifecycle, load_hf_engine_from_base_with_any_lora,
    load_hf_engine_with_any_lora, load_local_model_engine,
    verify_regenerated_against_approved_plan,
};

use crate::hotswap_manager::{HotSwapSnapshotManager, SnapshotExecutionIdentity};

use super::{
    BackendGenerateOutput, ServeBackend, ServerState, ext, write_http_response, write_json_error,
    write_json_string,
};

pub(super) struct LiveSnapshotPayload {
    pub(super) backend: Arc<ServeBackend>,
    pub(super) receipt: ModelIdentityReceipt,
    pub(super) schema_version: String,
    pub(super) target_count: usize,
    pub(super) decision_lease: Arc<super::serve_forecasts_http::GenerationDecisionLease>,
    pub(super) adapter_dir: Option<PathBuf>,
    pub(super) load_plan: Option<SdModelLoadPlan>,
}

pub(super) struct LiveHotSwapRuntime {
    pub(super) manager: HotSwapSnapshotManager<Arc<LiveSnapshotPayload>>,
    pub(super) fallback_base: Arc<LiveSnapshotPayload>,
    pub(super) hotswap_supported: bool,
    pub(super) cli_head_path: Option<PathBuf>,
    pub(super) allow_builtin_jev: bool,
    pub(super) compose_semantic_digest: String,
    pub(super) last_emitted_load_plan: RwLock<Option<SdModelLoadPlan>>,
    key_seq: AtomicU64,
}

fn identity_from_receipt(receipt: &ModelIdentityReceipt) -> SnapshotExecutionIdentity {
    let adapter_stack = if receipt.adapter_sha256.is_empty() {
        Vec::new()
    } else {
        vec![receipt.adapter_sha256.clone()]
    };
    let tenant = std::env::var("TV_TENANT_ID").unwrap_or_else(|_| "default".to_string());
    let loop_cfg = std::env::var("TV_LOOP_CONFIG").unwrap_or_else(|_| "default".to_string());
    SnapshotExecutionIdentity {
        base_sha256: receipt.base_sha256.clone(),
        adapter_stack,
        tokenizer_sha256: receipt.tokenizer_sha256.clone(),
        quant_layout: receipt.quantization.clone(),
        template_sha256: receipt.template_sha256.clone(),
        loop_config: loop_cfg,
        isolation_domain: format!("{tenant}:{}", receipt.backend),
    }
}

impl ServerState {
    #[cfg(test)]
    pub(crate) fn new_state(
        model_id: String,
        model_path: Option<PathBuf>,
        backend: ServeBackend,
        receipt: ModelIdentityReceipt,
        pd: ext::PdRuntimeTracker,
    ) -> Self {
        match Self::try_new_state(model_id, model_path, backend, receipt, pd) {
            Ok(st) => st,
            Err(e) => panic!("ServerState::new_state failed: {e}"),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn try_new_state(
        model_id: String,
        model_path: Option<PathBuf>,
        backend: ServeBackend,
        receipt: ModelIdentityReceipt,
        pd: ext::PdRuntimeTracker,
    ) -> CoreResult<Self> {
        Self::try_new_state_with_jev(model_id, model_path, backend, receipt, pd, None, cfg!(test))
    }

    pub(crate) fn try_new_state_with_jev(
        model_id: String,
        model_path: Option<PathBuf>,
        backend: ServeBackend,
        receipt: ModelIdentityReceipt,
        pd: ext::PdRuntimeTracker,
        jev_head_path: Option<&std::path::Path>,
        allow_builtin_jev: bool,
    ) -> CoreResult<Self> {
        let hotswap_supported = model_path
            .as_ref()
            .is_some_and(|p| p.is_dir() && p.join("config.json").is_file());
        let init_snap_id = if receipt.adapter_sha256.is_empty() {
            "base-g0".to_string()
        } else if !receipt.artifact_id.is_empty() {
            receipt.artifact_id.clone()
        } else {
            "startup-adapter".to_string()
        };
        let init_schema = if receipt.adapter_sha256.is_empty() {
            "base".to_string()
        } else {
            "startup-lora".to_string()
        };
        let init_targets = usize::from(!receipt.adapter_sha256.is_empty());
        let id = identity_from_receipt(&receipt);
        let art_id = if receipt.artifact_id.is_empty() {
            "base-g0".to_string()
        } else {
            receipt.artifact_id.clone()
        };
        let env_for_compose = tensvode_model_ir::EnvSnapshot::capture_from_process();
        let inspect_target = model_path
            .as_ref()
            .map(|mp| mp.to_string_lossy().into_owned())
            .unwrap_or_else(|| "tier0".to_string());
        let (base_sha_for_compose, sem_for_compose) =
            tensvode_engine_sdk::inspect_model_path(&inspect_target, &env_for_compose)
                .map(|(idx, g)| (idx.content_sha256, g.semantic_digest()))
                .unwrap_or_else(|_| (receipt.base_sha256.clone(), receipt.base_sha256.clone()));
        let default_backend_label = backend.backend_label();
        let quant_control = crate::quant_control_http::LiveQuantControlPlane::new(
            &model_id,
            default_backend_label,
            &base_sha_for_compose,
            &sem_for_compose,
        );
        let init_cache_ns = format!("gen-0:{art_id}");
        let init_lease = Arc::new(
            super::serve_forecasts_http::resolve_generation_decision_lease(
                &sem_for_compose,
                jev_head_path,
                allow_builtin_jev,
                &backend,
                0,
                init_cache_ns,
            )?,
        );
        let env_approved_plan = std::env::var("TV_SD_APPROVED_LOAD_PLAN")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let env_sd_report = std::env::var("TV_SD_REPORT_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let init_load_plan = if let Some(ref mp) = model_path
            && mp.exists()
        {
            let stage = detect_initial_load_plan_lifecycle(mp);
            if env_approved_plan.is_some() || env_sd_report.is_some() {
                let plan = build_sd_model_load_plan(mp, None, stage, None)?;
                if let Some(ref app_p) = env_approved_plan {
                    let raw = std::fs::read_to_string(app_p)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    let approved: SdModelLoadPlan = serde_json::from_str(&raw).map_err(|_| {
                        CoreError::Config(
                            "invalid sd.model-load-plan/1 in TV_SD_APPROVED_LOAD_PLAN",
                        )
                    })?;
                    let cmp = verify_regenerated_against_approved_plan(&approved, &plan);
                    if !cmp.is_eligible() {
                        return Err(CoreError::ArtifactVerify(
                            "startup model load plan rejected against TV_SD_APPROVED_LOAD_PLAN",
                        ));
                    }
                }
                if let Some(ref rep_p) = env_sd_report {
                    let raw = std::fs::read_to_string(rep_p)
                        .map_err(|e| CoreError::IoError(e.to_string()))?;
                    let cmp = compare_sd_report_json_with_load_plan(&raw, &plan)?;
                    if !cmp.is_eligible() {
                        return Err(CoreError::ArtifactVerify(
                            "startup model load plan rejected against TV_SD_REPORT_PATH",
                        ));
                    }
                }
                Some(plan)
            } else {
                build_sd_model_load_plan(mp, None, stage, None).ok()
            }
        } else if env_approved_plan.is_some() || env_sd_report.is_some() {
            return Err(CoreError::Config(
                "TV_SD_APPROVED_LOAD_PLAN / TV_SD_REPORT_PATH requires a real on-disk --model path",
            ));
        } else {
            None
        };
        let payload = Arc::new(LiveSnapshotPayload {
            backend: Arc::new(backend),
            receipt,
            schema_version: init_schema,
            target_count: init_targets,
            decision_lease: Arc::clone(&init_lease),
            adapter_dir: None,
            load_plan: init_load_plan.clone(),
        });
        let manager =
            HotSwapSnapshotManager::new_base(&init_snap_id, &art_id, id, Arc::clone(&payload));
        let decisions =
            super::serve_decisions_http::LiveDecisionRuntime::from_generation_lease(init_lease);
        let compose_hotswap = super::compose_http::LiveComposeHotSwap::new(
            base_sha_for_compose,
            sem_for_compose.clone(),
        );
        let realtime = Arc::new(super::serve_realtime_bridge::ServeRealtimeRuntime::new(
            &art_id,
        ));
        Ok(Self {
            model_id,
            model_path,
            hotswap: LiveHotSwapRuntime {
                manager,
                fallback_base: payload,
                hotswap_supported,
                cli_head_path: jev_head_path.map(Path::to_path_buf),
                allow_builtin_jev,
                compose_semantic_digest: sem_for_compose,
                last_emitted_load_plan: RwLock::new(init_load_plan),
                key_seq: AtomicU64::new(1),
            },
            compose_hotswap,
            component_jobs: super::component_http::ComponentJobStore::new(),
            quant_control,
            request_counter: AtomicU64::new(0),
            batcher: ext::Qwen4ServeBatcher::from_env(),
            pd,
            realtime,
            decisions,
        })
    }

    pub(super) fn active_payload(&self) -> Arc<LiveSnapshotPayload> {
        match self.hotswap.manager.acquire_request_snapshot() {
            Ok(snap) => snap.payload.clone(),
            Err(_) => Arc::clone(&self.hotswap.fallback_base),
        }
    }

    pub(super) fn active_sd_load_plan(&self) -> Option<SdModelLoadPlan> {
        if let Ok(guard) = self.hotswap.last_emitted_load_plan.read()
            && let Some(ref p) = *guard
        {
            return Some(p.clone());
        }
        self.active_payload().load_plan.clone()
    }

    pub(super) fn record_emitted_load_plan(&self, plan: SdModelLoadPlan) {
        if let Ok(mut guard) = self.hotswap.last_emitted_load_plan.write() {
            *guard = Some(plan);
        }
    }

    #[cfg(test)]
    pub(crate) fn active_receipt_and_schema(&self) -> (String, String) {
        let p = self.active_payload();
        (p.receipt.artifact_id.clone(), p.schema_version.clone())
    }

    /// Atomically publishes an activated `/v1/quant/activate` snapshot onto `self.hotswap.manager`,
    /// switching all new inference arrivals while preserving in-flight request leases (`A5-C4`).
    pub(crate) fn sync_quant_activated_snapshot(
        &self,
        snapshot_id_hex: &str,
        binding_id_hex: &str,
        plan_id_hex: &str,
        generation: u64,
        tvqpack_path: Option<&Path>,
    ) -> CoreResult<()> {
        let cur = self.active_payload();
        let (backend, mut receipt) = if let Some(pkg_dir) = tvqpack_path
            && tensvode_engine_sdk::is_tvqpack_dir(pkg_dir)
        {
            let rt = tensvode_engine_sdk::TvqPackRuntimeEngine::open(pkg_dir)?;
            let rcpt = rt.identity_receipt(&self.model_id, Some(&cur.receipt.run_id));
            (Arc::new(ServeBackend::TvqPack(Box::new(rt))), rcpt)
        } else {
            (Arc::clone(&cur.backend), cur.receipt.clone())
        };
        receipt.artifact_id = binding_id_hex.to_string();
        receipt.base_sha256 = snapshot_id_hex.to_string();
        receipt.quantization = format!(
            "tvqpack-gen-{generation}:plan={}",
            &plan_id_hex[..plan_id_hex.len().min(12)]
        );
        let identity = identity_from_receipt(&receipt);
        let snap_label = format!(
            "quant-gen-{generation}-{}",
            &snapshot_id_hex[..snapshot_id_hex.len().min(12)]
        );
        let cache_ns = format!(
            "quant-gen-{generation}:{}",
            &binding_id_hex[..binding_id_hex.len().min(12)]
        );
        let next_lease = Arc::new(
            super::serve_forecasts_http::resolve_generation_decision_lease(
                &self.hotswap.compose_semantic_digest,
                self.hotswap.cli_head_path.as_deref(),
                self.hotswap.allow_builtin_jev,
                backend.as_ref(),
                generation,
                cache_ns,
            )?,
        );
        let next_plan = tvqpack_path.or(self.model_path.as_deref()).and_then(|p| {
            build_sd_model_load_plan(p, None, SdLoadPlanLifecycle::HotSwap, None).ok()
        });
        if let Some(ref lp) = next_plan {
            self.record_emitted_load_plan(lp.clone());
        }
        let payload = Arc::new(LiveSnapshotPayload {
            backend,
            receipt,
            schema_version: format!("quant-gen-{generation}"),
            target_count: cur.target_count,
            decision_lease: next_lease,
            adapter_dir: None,
            load_plan: next_plan,
        });
        let _ = self.hotswap.manager.publish_quant_generation(
            &snap_label,
            binding_id_hex,
            identity,
            payload,
        )?;
        self.realtime
            .publish_hotswap_generation(binding_id_hex, generation);
        Ok(())
    }

    /// Atomically restores the previous live serving backend snapshot after `/v1/quant/rollback` (`A5-C4`).
    pub(crate) fn sync_quant_rolled_back_snapshot(
        &self,
        snapshot_id_hex: &str,
        binding_id_hex: &str,
        plan_id_hex: &str,
        generation: u64,
    ) -> CoreResult<()> {
        if self
            .hotswap
            .manager
            .rollback_previous_quant_generation()
            .is_ok()
        {
            if let Some(ref mp) = self.model_path
                && let Ok(rb_plan) =
                    build_sd_model_load_plan(mp, None, SdLoadPlanLifecycle::Rollback, None)
            {
                self.record_emitted_load_plan(rb_plan);
            }
            return Ok(());
        }
        self.sync_quant_activated_snapshot(
            snapshot_id_hex,
            binding_id_hex,
            plan_id_hex,
            generation,
            None,
        )
    }

    pub(super) fn qwen4_cache_context_digest(
        &self,
        snap: &LiveSnapshotPayload,
        compose_prov: &super::compose_http::RequestComposeProvenance,
    ) -> String {
        let base_sha = if snap.receipt.base_sha256.is_empty() {
            self.compose_hotswap.base_content_sha256.as_str()
        } else {
            snap.receipt.base_sha256.as_str()
        };
        compose_prov.qwen4_cache_context_digest(
            &self.model_id,
            base_sha,
            &snap.receipt.adapter_sha256,
        )
    }

    #[allow(dead_code)]
    pub(super) fn generate_batched_or_single(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
    ) -> CoreResult<BackendGenerateOutput> {
        self.generate_batched_or_single_in_domain(
            prompt,
            images,
            opts,
            req_seq,
            tensvode_core_types::IsolationDomainId::authorized_public(),
        )
    }

    pub(super) fn generate_batched_or_single_in_domain(
        &self,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
        domain: tensvode_core_types::IsolationDomainId,
    ) -> CoreResult<BackendGenerateOutput> {
        let snap = self.active_payload();
        self.generate_batched_or_single_on_snap(&snap, prompt, images, opts, req_seq, domain)
    }

    pub(super) fn generate_batched_or_single_on_snap(
        &self,
        snap: &Arc<LiveSnapshotPayload>,
        prompt: &str,
        images: &[String],
        opts: &Qwen4GenerateOptions,
        req_seq: u64,
        domain: tensvode_core_types::IsolationDomainId,
    ) -> CoreResult<BackendGenerateOutput> {
        if let ServeBackend::Qwen4(engine) = snap.backend.as_ref() {
            if engine.is_metal_multislot_ready()
                && ext::Qwen4ServeBatcher::is_eligible(opts, images)
            {
                return self.batcher.submit_qwen4(engine, prompt, opts);
            }
        }
        snap.backend
            .generate_with_domain(prompt, images, opts, req_seq, domain)
    }
}

/// Handles `/v1/tensvode/adapter/*` live hot-swap HTTP routes; returns `true` if handled.
pub(super) fn try_handle_hotswap_route(
    method: &str,
    path: &str,
    body: &[u8],
    stream: &mut TcpStream,
    state: &ServerState,
) -> bool {
    match (method, path) {
        ("GET", "/v1/tensvode/adapter/status") => {
            let json = format_status_json(state);
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
            true
        }
        ("GET", "/v1/tensvode/scheduler") => {
            let json = state.batcher.scheduler_telemetry_json();
            write_http_response(stream, 200, "OK", "application/json", json.as_bytes());
            true
        }
        ("POST", "/v1/tensvode/adapter/stage") => {
            respond_hotswap(stream, handle_stage(body, state));
            true
        }
        ("POST", "/v1/tensvode/adapter/activate") => {
            respond_hotswap(stream, handle_activate(body, state));
            true
        }
        ("POST", "/v1/tensvode/adapter/rollback") => {
            respond_hotswap(stream, handle_rollback(body, state));
            true
        }
        _ => false,
    }
}

fn respond_hotswap(stream: &mut TcpStream, res: Result<String, (u16, String)>) {
    match res {
        Ok(json) => write_http_response(stream, 200, "OK", "application/json", json.as_bytes()),
        Err((code, msg)) => {
            let reason = match code {
                403 => "Forbidden",
                404 => "Not Found",
                409 => "Conflict",
                422 => "Unprocessable Entity",
                500 => "Internal Server Error",
                _ => "Bad Request",
            };
            write_json_error(stream, code, reason, &msg, "adapter_hotswap_error");
        }
    }
}

fn verify_optional_external_load_plan_gates(
    raw_body: &str,
    model_path: &Path,
    adapter_dir: Option<&Path>,
    stage: SdLoadPlanLifecycle,
    regenerated_full: &SdModelLoadPlan,
) -> Result<(), (u16, String)> {
    if let Some(app_path) = extract_json_str_field(raw_body, "approved_load_plan_path")
        .or_else(|| std::env::var("TV_SD_APPROVED_LOAD_PLAN").ok())
        .filter(|s| !s.trim().is_empty())
    {
        let app_raw = std::fs::read_to_string(&app_path).map_err(|e| {
            (
                422,
                format!("failed to read approved_load_plan_path `{app_path}`: {e}"),
            )
        })?;
        let approved: SdModelLoadPlan = serde_json::from_str(&app_raw).map_err(|e| {
            (
                422,
                format!("invalid sd.model-load-plan/1 JSON in `{app_path}`: {e}"),
            )
        })?;
        let approved_has_adapter = approved
            .objects
            .iter()
            .any(|o| o.role.as_deref() == Some("adapter"));
        let candidate = if approved_has_adapter || adapter_dir.is_none() {
            regenerated_full.clone()
        } else {
            build_sd_model_load_plan(model_path, None, stage, None)
                .map_err(|e| (422, e.to_string()))?
        };
        let cmp = verify_regenerated_against_approved_plan(&approved, &candidate);
        if !cmp.is_eligible() {
            let cmp_json = cmp.to_json_string().unwrap_or_default();
            return Err((
                409,
                format!(
                    "load-plan verification failed ({}/{}) — switch stopped and active instance preserved: {cmp_json}",
                    cmp.decision, cmp.reason
                ),
            ));
        }
    }

    if let Some(rep_path) = extract_json_str_field(raw_body, "sd_report_path")
        .or_else(|| std::env::var("TV_SD_REPORT_PATH").ok())
        .filter(|s| !s.trim().is_empty())
    {
        let rep_raw = std::fs::read_to_string(&rep_path).map_err(|e| {
            (
                422,
                format!("failed to read sd_report_path `{rep_path}`: {e}"),
            )
        })?;
        let base_plan = build_sd_model_load_plan(model_path, None, stage, None)
            .map_err(|e| (422, e.to_string()))?;
        let cmp = compare_sd_report_json_with_load_plan(&rep_raw, &base_plan)
            .map_err(|e| (422, e.to_string()))?;
        if !cmp.is_eligible() {
            let cmp_json = cmp.to_json_string().unwrap_or_default();
            return Err((
                409,
                format!(
                    "SD model report comparison rejected load plan ({}/{}) — switch stopped and active instance preserved: {cmp_json}",
                    cmp.decision, cmp.reason
                ),
            ));
        }
    }
    Ok(())
}

fn format_status_json(state: &ServerState) -> String {
    let payload = state.active_payload();
    let r = &payload.receipt;
    let Ok(st) = state.hotswap.manager.status() else {
        return "{\"status\":\"error\",\"reason\":\"hotswap lock poisoned\"}".to_string();
    };
    let mut out = String::from("{\"status\":\"ok\",\"hotswap_supported\":");
    out.push_str(if state.hotswap.hotswap_supported {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"active_snapshot_id\":");
    write_json_string(&mut out, &st.active_snapshot_id);
    out.push_str(",\"active_schema\":");
    write_json_string(&mut out, &payload.schema_version);
    out.push_str(&format!(
        ",\"active_target_count\":{},\"generation\":{},\"history_len\":{}",
        payload.target_count, st.active_generation, st.history_len
    ));
    out.push_str(",\"staged_snapshot_id\":");
    match &st.staged_snapshot_id {
        Some(s) => write_json_string(&mut out, s),
        None => out.push_str("null"),
    }
    out.push_str(",\"execution_identity_digest\":");
    write_json_string(&mut out, &st.active_identity_digest);
    out.push_str(",\"base_sha256\":");
    write_json_string(&mut out, &r.base_sha256);
    out.push_str(",\"adapter_sha256\":");
    write_json_string(&mut out, &r.adapter_sha256);
    out.push_str(",\"run_id\":");
    write_json_string(&mut out, &r.run_id);
    if let Some(plan) = state.active_sd_load_plan()
        && let Ok(plan_json) = plan.to_json_string()
    {
        out.push_str(",\"load_plan_id\":");
        write_json_string(&mut out, &plan.plan_id);
        out.push_str(",\"load_plan\":");
        out.push_str(&plan_json);
    }
    out.push('}');
    out
}

fn require_hf_model_dir(state: &ServerState) -> Result<&Path, (u16, String)> {
    let Some(model_path) = state.model_path.as_deref() else {
        return Err((
            400,
            "hot-swap requires an HF Safetensors base model directory (demo/tier0 unsupported)"
                .to_string(),
        ));
    };
    if !(model_path.is_dir() && model_path.join("config.json").is_file()) {
        return Err((
            400,
            "hot-swap requires an HF Safetensors base model directory; quantized .gguf base models are unsupported"
                .to_string(),
        ));
    }
    Ok(model_path)
}

fn stage_adapter_internal(
    adapter_dir: &Path,
    run_id: Option<&str>,
    idem_key: Option<&str>,
    state: &ServerState,
) -> Result<(String, u64), (u16, String)> {
    let model_path = require_hf_model_dir(state)?;
    let cur = state
        .hotswap
        .manager
        .status()
        .map_err(|e| (500, e.to_string()))?;

    // Fast path 1 (Warm cache hit): verify adapter manifest/digests AND regenerate fresh
    // `sd.model-load-plan/1` (`tv.cache_hit`) from disk before reusing the cached snapshot.
    let pre_adapter =
        LoadedLoraAdapter::load_from_dir(adapter_dir).map_err(|e| (422, e.to_string()))?;
    let snap_id = format!(
        "{}-{}",
        pre_adapter.schema_version(),
        &pre_adapter.adapter_sha256()[..pre_adapter.adapter_sha256().len().min(12)]
    );
    if let Some(existing) = state.hotswap.manager.inspect_snapshot(&snap_id) {
        if existing.receipt.adapter_sha256 == pre_adapter.adapter_sha256()
            && existing.receipt.base_sha256 == pre_adapter.base_sha256()
        {
            let warm_plan = build_sd_model_load_plan(
                model_path,
                Some(adapter_dir),
                SdLoadPlanLifecycle::CacheHit,
                None,
            )
            .map_err(|e| (422, e.to_string()))?;
            if let Some(ref prev_plan) = existing.load_plan {
                let cmp = verify_regenerated_against_approved_plan(prev_plan, &warm_plan);
                if !cmp.is_eligible() {
                    let cmp_json = cmp.to_json_string().unwrap_or_default();
                    return Err((
                        409,
                        format!(
                            "warm snapshot cache hit rejected due to on-disk drift ({}/{}): {cmp_json}",
                            cmp.decision, cmp.reason
                        ),
                    ));
                }
            }
            let art_id = existing.receipt.artifact_id.clone();
            let identity = identity_from_receipt(&existing.receipt);
            let key = idem_key.map(ToString::to_string).unwrap_or_else(|| {
                let n = state.hotswap.key_seq.fetch_add(1, Ordering::Relaxed);
                format!("stage-warm-{n}-{snap_id}")
            });
            let gen_id = state
                .hotswap
                .manager
                .stage(
                    &snap_id,
                    &art_id,
                    &cur.active_snapshot_id,
                    &key,
                    identity,
                    || Ok(Arc::clone(&existing)),
                )
                .map_err(|e| (422, e.to_string()))?;
            state.record_emitted_load_plan(warm_plan);
            return Ok((snap_id, gen_id));
        }
    }

    // Fast path 2 (Cold shared-base in-memory fork): clone already-loaded base weights in RAM and
    // apply ONLY the adapter delta (zero base-shard disk I/O, zero base SHA-256 re-hash, zero
    // tokenizer re-parse); fall back to full disk load only when server started with `--adapter`.
    let (backend, loaded_adapter, receipt) = match state.hotswap.fallback_base.backend.as_ref() {
        ServeBackend::Tier0(base_eng)
            if state
                .hotswap
                .fallback_base
                .receipt
                .adapter_sha256
                .is_empty() =>
        {
            let (engine, loaded_adapter) = load_hf_engine_from_base_with_any_lora(
                base_eng,
                &state.hotswap.fallback_base.receipt.base_sha256,
                adapter_dir,
            )
            .map_err(|e| (422, e.to_string()))?;
            let backend = ServeBackend::Tier0(Box::new(engine));
            let receipt = compute_receipt_from_base_with_any_lora(
                &state.hotswap.fallback_base.receipt,
                backend.backend_label(),
                &loaded_adapter,
                run_id,
            )
            .map_err(|e| (422, e.to_string()))?;
            (backend, loaded_adapter, receipt)
        }
        _ => {
            let (engine, loaded_adapter) = load_hf_engine_with_any_lora(model_path, adapter_dir)
                .map_err(|e| (422, e.to_string()))?;
            let backend = ServeBackend::Tier0(Box::new(engine));
            let receipt = compute_model_identity_receipt_with_any_lora(
                Some(model_path),
                &state.model_id,
                backend.backend_label(),
                Some(&loaded_adapter),
                run_id,
            )
            .map_err(|e| (422, e.to_string()))?;
            (backend, loaded_adapter, receipt)
        }
    };
    let art_id = loaded_adapter.artifact_id().to_string();
    let schema_ver = loaded_adapter.schema_version().to_string();
    let target_cnt = loaded_adapter.target_count();
    let identity = identity_from_receipt(&receipt);
    let key = idem_key.map(ToString::to_string).unwrap_or_else(|| {
        let n = state.hotswap.key_seq.fetch_add(1, Ordering::Relaxed);
        format!("stage-{n}-{snap_id}")
    });

    let next_gen = cur.active_generation.saturating_add(1);
    let next_lease = Arc::new(
        super::serve_forecasts_http::resolve_generation_decision_lease(
            &state.hotswap.compose_semantic_digest,
            state.hotswap.cli_head_path.as_deref(),
            state.hotswap.allow_builtin_jev,
            &backend,
            next_gen,
            format!("adapter-gen-{next_gen}:{art_id}"),
        )
        .map_err(|e| (422, e.to_string()))?,
    );
    let stage_plan = build_sd_model_load_plan(
        model_path,
        Some(adapter_dir),
        SdLoadPlanLifecycle::HotSwap,
        None,
    )
    .map_err(|e| (422, e.to_string()))?;
    let payload = Arc::new(LiveSnapshotPayload {
        backend: Arc::new(backend),
        receipt,
        schema_version: schema_ver,
        target_count: target_cnt,
        decision_lease: next_lease,
        adapter_dir: Some(adapter_dir.to_path_buf()),
        load_plan: Some(stage_plan.clone()),
    });
    let gen_id = state
        .hotswap
        .manager
        .stage(
            &snap_id,
            &art_id,
            &cur.active_snapshot_id,
            &key,
            identity,
            || Ok(payload),
        )
        .map_err(|e| (422, e.to_string()))?;
    state.record_emitted_load_plan(stage_plan);
    Ok((snap_id, gen_id))
}

fn handle_stage(body: &[u8], state: &ServerState) -> Result<String, (u16, String)> {
    let raw = std::str::from_utf8(body)
        .map_err(|_| (400, "stage body must be UTF-8 JSON".to_string()))?;
    let adapter_dir = extract_json_str_field(raw, "adapter_dir").ok_or_else(|| {
        (
            400,
            "missing required string field `adapter_dir`".to_string(),
        )
    })?;
    let run_id = extract_json_str_field(raw, "run_id");
    let idem_key = extract_json_str_field(raw, "idempotency_key");
    let (snap_id, gen_id) = stage_adapter_internal(
        Path::new(&adapter_dir),
        run_id.as_deref(),
        idem_key.as_deref(),
        state,
    )?;
    let mut out = String::from("{\"status\":\"staged\",\"snapshot_id\":");
    write_json_string(&mut out, &snap_id);
    out.push_str(&format!(",\"generation\":{gen_id}"));
    if let Some(plan) = state.active_sd_load_plan()
        && let Ok(plan_json) = plan.to_json_string()
    {
        out.push_str(",\"load_plan_id\":");
        write_json_string(&mut out, &plan.plan_id);
        out.push_str(",\"load_plan\":");
        out.push_str(&plan_json);
    }
    out.push('}');
    Ok(out)
}

fn handle_activate(body: &[u8], state: &ServerState) -> Result<String, (u16, String)> {
    let raw = std::str::from_utf8(body)
        .map_err(|_| (400, "activate body must be UTF-8 JSON".to_string()))?;
    let cur = state
        .hotswap
        .manager
        .status()
        .map_err(|e| (500, e.to_string()))?;
    let require_approval = std::env::var("TV_REQUIRE_RELEASE_APPROVAL")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let approval_path = extract_json_str_field(raw, "approval_manifest_path");
    let evidence_dir = extract_json_str_field(raw, "evidence_dir");

    let snap_id = if let Some(sid) = extract_json_str_field(raw, "snapshot_id") {
        sid
    } else if let Some(adp_dir) = extract_json_str_field(raw, "adapter_dir") {
        let run_id = extract_json_str_field(raw, "run_id");
        let idem_key = extract_json_str_field(raw, "idempotency_key");
        stage_adapter_internal(
            Path::new(&adp_dir),
            run_id.as_deref(),
            idem_key.as_deref(),
            state,
        )?
        .0
    } else {
        return Err((
            400,
            "activate requires either `snapshot_id` or `adapter_dir`".to_string(),
        ));
    };

    // TV-08: Production activation authorization gate. When `TV_REQUIRE_RELEASE_APPROVAL=1` (or
    // when an approval manifest is supplied), verify trusted signature, issuer, domain, base/cand
    // digests, expiry, expected generation, and optional evidence dir BEFORE mutating active ptr!
    let mut activation_mode = "dev_manual_unverified";
    if require_approval || approval_path.is_some() {
        let ap_str = approval_path.ok_or_else(|| {
            (
                403,
                "production activation rejected: missing required `approval_manifest_path`"
                    .to_string(),
            )
        })?;
        let secret = std::env::var("TV_APPROVAL_SECRET").unwrap_or_default();
        let expected_domain =
            std::env::var("TV_DEPLOY_DOMAIN").unwrap_or_else(|_| "prod-default".to_string());
        let expected_issuer = std::env::var("TV_TRUSTED_ISSUER").ok();
        let manifest = ReleaseApprovalManifest::load_from_path(Path::new(&ap_str))
            .map_err(|e| (403, format!("invalid release approval manifest: {e}")))?;
        let staged_payload = state
            .hotswap
            .manager
            .inspect_snapshot(&snap_id)
            .ok_or_else(|| (404, format!("staged snapshot `{snap_id}` not found")))?;
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        manifest
            .verify_for_activation(
                &secret,
                expected_issuer.as_deref(),
                &expected_domain,
                &state.hotswap.fallback_base.receipt.base_sha256,
                &staged_payload.receipt.adapter_sha256,
                cur.active_generation,
                now_unix,
                evidence_dir.as_deref().map(Path::new),
            )
            .map_err(|e| (403, format!("production activation denied: {e}")))?;
        activation_mode = "prod_authorized";
    }

    // UX03 / M5-01..M5-05: Regenerate fresh `sd.model-load-plan/1` (`tv.hot_swap`) from disk
    // right BEFORE switching the active snapshot pointer; stop the switch and preserve the old
    // running instance if disk objects or digests diverged from the staged/approved plan or SD report.
    let model_path = require_hf_model_dir(state)?;
    let staged_for_plan = state
        .hotswap
        .manager
        .inspect_snapshot(&snap_id)
        .ok_or_else(|| (404, format!("staged snapshot `{snap_id}` not found")))?;
    let regenerated_hot_plan = build_sd_model_load_plan(
        model_path,
        staged_for_plan.adapter_dir.as_deref(),
        SdLoadPlanLifecycle::HotSwap,
        None,
    )
    .map_err(|e| (422, e.to_string()))?;
    if let Some(ref staged_plan) = staged_for_plan.load_plan {
        let cmp = verify_regenerated_against_approved_plan(staged_plan, &regenerated_hot_plan);
        if !cmp.is_eligible() {
            let cmp_json = cmp.to_json_string().unwrap_or_default();
            return Err((
                409,
                format!(
                    "hot-swap aborted before switch ({}/{}) — active instance preserved: {cmp_json}",
                    cmp.decision, cmp.reason
                ),
            ));
        }
    }
    verify_optional_external_load_plan_gates(
        raw,
        model_path,
        staged_for_plan.adapter_dir.as_deref(),
        SdLoadPlanLifecycle::HotSwap,
        &regenerated_hot_plan,
    )?;

    state
        .hotswap
        .manager
        .activate(&snap_id, &cur.active_snapshot_id)
        .map_err(|e| (422, e.to_string()))?;
    state.record_emitted_load_plan(regenerated_hot_plan);
    let mut status_json = format_status_json(state);
    if status_json.ends_with('}') {
        status_json.pop();
        status_json.push_str(&format!(",\"activation_mode\":\"{activation_mode}\"}}"));
    }
    Ok(status_json)
}

fn handle_rollback(body: &[u8], state: &ServerState) -> Result<String, (u16, String)> {
    let model_path = require_hf_model_dir(state)?;
    let raw = std::str::from_utf8(body).unwrap_or("");
    let target =
        extract_json_str_field(raw, "snapshot_id").unwrap_or_else(|| "base-g0".to_string());

    let target_snap = if target == "base-g0" {
        Some(Arc::clone(&state.hotswap.fallback_base))
    } else {
        state.hotswap.manager.inspect_snapshot(&target)
    };
    let target_adp_dir = target_snap.as_ref().and_then(|s| s.adapter_dir.as_deref());
    let regenerated_rb_plan = build_sd_model_load_plan(
        model_path,
        target_adp_dir,
        SdLoadPlanLifecycle::Rollback,
        None,
    )
    .map_err(|e| (422, e.to_string()))?;
    if let Some(ref snap) = target_snap
        && let Some(ref expected_plan) = snap.load_plan
    {
        let cmp = verify_regenerated_against_approved_plan(expected_plan, &regenerated_rb_plan);
        if !cmp.is_eligible() {
            let cmp_json = cmp.to_json_string().unwrap_or_default();
            return Err((
                409,
                format!(
                    "rollback aborted before switch ({}/{}) — active instance preserved: {cmp_json}",
                    cmp.decision, cmp.reason
                ),
            ));
        }
    }
    verify_optional_external_load_plan_gates(
        raw,
        model_path,
        target_adp_dir,
        SdLoadPlanLifecycle::Rollback,
        &regenerated_rb_plan,
    )?;

    if state.hotswap.manager.rollback(&target).is_err() {
        if target != "base-g0" {
            return Err((
                422,
                format!("rollback target snapshot `{target}` not found in verified history"),
            ));
        }
        // Server started directly with `--adapter`: load clean frozen base-g0 on demand!
        let cur = state
            .hotswap
            .manager
            .status()
            .map_err(|e| (500, e.to_string()))?;
        let engine = load_local_model_engine(model_path).map_err(|e| (500, e.to_string()))?;
        let backend = ServeBackend::Tier0(Box::new(engine));
        let receipt = compute_model_identity_receipt(
            Some(model_path),
            &state.model_id,
            backend.backend_label(),
            None,
            None,
        )
        .map_err(|e| (500, e.to_string()))?;
        let identity = identity_from_receipt(&receipt);
        let n = state.hotswap.key_seq.fetch_add(1, Ordering::Relaxed);
        let base_lease = Arc::new(
            super::serve_forecasts_http::resolve_generation_decision_lease(
                &state.hotswap.compose_semantic_digest,
                state.hotswap.cli_head_path.as_deref(),
                state.hotswap.allow_builtin_jev,
                &backend,
                0,
                "gen-0:base-g0".to_string(),
            )
            .map_err(|e| (500, e.to_string()))?,
        );
        let payload = Arc::new(LiveSnapshotPayload {
            backend: Arc::new(backend),
            receipt,
            schema_version: "base".to_string(),
            target_count: 0,
            decision_lease: base_lease,
            adapter_dir: None,
            load_plan: Some(regenerated_rb_plan.clone()),
        });
        state
            .hotswap
            .manager
            .stage(
                "base-g0",
                "base-g0",
                &cur.active_snapshot_id,
                &format!("rollback-base-{n}"),
                identity,
                || Ok(payload),
            )
            .map_err(|e| (500, e.to_string()))?;
        state
            .hotswap
            .manager
            .activate("base-g0", &cur.active_snapshot_id)
            .map_err(|e| (500, e.to_string()))?;
    }
    state.record_emitted_load_plan(regenerated_rb_plan);
    Ok(format_status_json(state))
}

fn extract_json_str_field(raw: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let idx = raw.find(&pat)?;
    let rest = &raw[idx + pat.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let bytes = after_colon.as_bytes();
    let mut i = 1_usize;
    let mut out = String::new();
    while i < bytes.len() {
        let c = bytes[i];
        i += 1;
        if c == b'"' {
            return if out.is_empty() { None } else { Some(out) };
        }
        if c == b'\\' && i < bytes.len() {
            let esc = bytes[i];
            i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                _ => return None,
            }
        } else {
            out.push(c as char);
        }
    }
    None
}
