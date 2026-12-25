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

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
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

pub(crate) struct LiveSnapshotPayload {
    pub(crate) backend: Arc<ServeBackend>,
    pub(crate) receipt: ModelIdentityReceipt,
    pub(crate) schema_version: String,
    pub(crate) target_count: usize,
    pub(super) decision_lease: Arc<super::serve_forecasts_http::GenerationDecisionLease>,
    pub(crate) adapter_dir: Option<PathBuf>,
    load_plan: RwLock<Option<SdModelLoadPlan>>,
}

impl LiveSnapshotPayload {
    pub(crate) fn current_load_plan(&self) -> Option<SdModelLoadPlan> {
        self.load_plan.read().ok().and_then(|g| g.clone())
    }

    pub(super) fn set_load_plan(&self, plan: Option<SdModelLoadPlan>) {
        if let Ok(mut guard) = self.load_plan.write() {
            *guard = plan;
        }
    }
}

pub(super) struct LiveHotSwapRuntime {
    pub(super) manager: HotSwapSnapshotManager<Arc<LiveSnapshotPayload>>,
    pub(super) fallback_base: Arc<LiveSnapshotPayload>,
    pub(super) hotswap_supported: bool,
    pub(super) cli_head_path: Option<PathBuf>,
    pub(super) allow_builtin_jev: bool,
    pub(super) compose_semantic_digest: String,
    pub(super) staged_load_plan: RwLock<Option<SdModelLoadPlan>>,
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
            load_plan: RwLock::new(init_load_plan.clone()),
        });
        quant_control.seed_default_active_payload(model_path.clone(), Arc::clone(&payload));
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
            execution_config: super::current_scoped_execution_config(),
            hotswap: LiveHotSwapRuntime {
                manager,
                fallback_base: payload,
                hotswap_supported,
                cli_head_path: jev_head_path.map(Path::to_path_buf),
                allow_builtin_jev,
                compose_semantic_digest: sem_for_compose,
                staged_load_plan: RwLock::new(None),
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

    pub(crate) fn active_payload(&self) -> Arc<LiveSnapshotPayload> {
        match self.hotswap.manager.acquire_request_snapshot() {
            Ok(snap) => snap.payload.clone(),
            Err(_) => Arc::clone(&self.hotswap.fallback_base),
        }
    }

    /// Returns ONLY the genuinely active generation's [`SdModelLoadPlan`] (`F12-1`).
    /// Never returns an unactivated staged candidate plan or `last_emitted_load_plan`.
    pub(crate) fn active_sd_load_plan(&self) -> Option<SdModelLoadPlan> {
        self.active_payload().current_load_plan()
    }

    /// Returns the currently staged (unactivated) candidate [`SdModelLoadPlan`], if any (`F12-1`).
    pub(crate) fn staged_sd_load_plan(&self) -> Option<SdModelLoadPlan> {
        self.hotswap
            .staged_load_plan
            .read()
            .ok()
            .and_then(|g| g.clone())
    }

    /// Returns the most recently emitted lifecycle [`SdModelLoadPlan`] (`tv.import`, `tv.cache_hit`,
    /// `tv.hot_swap`, or `tv.rollback`), falling back to [`Self::active_sd_load_plan`].
    pub(crate) fn last_emitted_sd_load_plan(&self) -> Option<SdModelLoadPlan> {
        if let Ok(guard) = self.hotswap.last_emitted_load_plan.read()
            && let Some(ref p) = *guard
        {
            return Some(p.clone());
        }
        self.active_sd_load_plan()
    }

    pub(crate) fn set_staged_load_plan(&self, plan: Option<SdModelLoadPlan>) {
        if let Ok(mut guard) = self.hotswap.staged_load_plan.write() {
            *guard = plan;
        }
    }

    pub(crate) fn clear_staged_load_plan(&self) {
        self.set_staged_load_plan(None);
    }

    pub(crate) fn record_emitted_load_plan(&self, plan: SdModelLoadPlan) {
        if let Ok(mut guard) = self.hotswap.last_emitted_load_plan.write() {
            *guard = Some(plan);
        }
    }

    pub(crate) fn is_strict_tvqpack_serving(&self) -> bool {
        self.model_path
            .as_deref()
            .is_some_and(tensvode_engine_sdk::is_tvqpack_dir)
    }

    #[cfg(test)]
    pub(crate) fn active_receipt_and_schema(&self) -> (String, String) {
        let p = self.active_payload();
        (p.receipt.artifact_id.clone(), p.schema_version.clone())
    }

    fn map_quant_pkg_err(where_ctx: &'static str, err: CoreError) -> CoreError {
        match err {
            q @ CoreError::Quant(_) => q,
            CoreError::ArtifactVerify(m) | CoreError::ArtifactCorrupted(m) => {
                CoreError::quant(QuantErrorCode::MerkleVerifyFailed, where_ctx, m)
            }
            other => CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                where_ctx,
                other.to_string(),
            ),
        }
    }

    /// Pre-opens and cryptographically verifies a registered candidate package directory during
    /// `POST /v1/quant/stages` (`D15` / `F12-2`) before issuing a `StageToken`.
    pub(crate) fn open_candidate_package_for_quant_stage(
        &self,
        model_id: &str,
        pkg_dir: &Path,
    ) -> CoreResult<(
        Arc<ServeBackend>,
        ModelIdentityReceipt,
        Option<SdModelLoadPlan>,
    )> {
        if !pkg_dir.exists() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "open_candidate_package_for_quant_stage",
                format!(
                    "registered candidate package directory does not exist: {}",
                    pkg_dir.display()
                ),
            ));
        }
        let cur = self.active_payload();
        if tensvode_engine_sdk::is_tvqpack_dir(pkg_dir) {
            let rt = tensvode_engine_sdk::TvqPackRuntimeEngine::open(pkg_dir).map_err(|e| {
                Self::map_quant_pkg_err("open_candidate_package_for_quant_stage", e)
            })?;
            crate::verify_loaded_backend_matches_policy(rt.backend_label(), &self.execution_config)
                .map_err(|e| {
                    Self::map_quant_pkg_err("open_candidate_package_for_quant_stage", e)
                })?;
            let rcpt = rt.identity_receipt(model_id, Some(&cur.receipt.run_id));
            let plan = build_sd_model_load_plan(pkg_dir, None, SdLoadPlanLifecycle::HotSwap, None)
                .map_err(|e| {
                    Self::map_quant_pkg_err("open_candidate_package_for_quant_stage", e)
                })?;
            return Ok((
                Arc::new(ServeBackend::TvqPack(Box::new(rt))),
                rcpt,
                Some(plan),
            ));
        }
        if pkg_dir.is_dir() && pkg_dir.join("config.json").is_file() {
            let eng = load_local_model_engine(pkg_dir).map_err(|e| {
                Self::map_quant_pkg_err("open_candidate_package_for_quant_stage", e)
            })?;
            let backend = ServeBackend::Tier0(Box::new(eng));
            crate::verify_loaded_backend_matches_policy(
                backend.backend_label(),
                &self.execution_config,
            )
            .map_err(|e| Self::map_quant_pkg_err("open_candidate_package_for_quant_stage", e))?;
            let rcpt = compute_model_identity_receipt(
                Some(pkg_dir),
                model_id,
                backend.backend_label(),
                None,
                Some(&cur.receipt.run_id),
            )
            .map_err(|e| Self::map_quant_pkg_err("open_candidate_package_for_quant_stage", e))?;
            let plan = build_sd_model_load_plan(pkg_dir, None, SdLoadPlanLifecycle::HotSwap, None)
                .map_err(|e| {
                    Self::map_quant_pkg_err("open_candidate_package_for_quant_stage", e)
                })?;
            return Ok((Arc::new(backend), rcpt, Some(plan)));
        }
        Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "open_candidate_package_for_quant_stage",
            "candidate package directory must be a sealed TVQPACK v1.0 or HF SafeTensors directory",
        ))
    }

    /// Validates on-disk load-plan integrity, binds the real candidate [`ServeBackend`], and builds
    /// the complete [`LiveSnapshotPayload`] BEFORE committing `activate_with_token` so control-plane
    /// generation and data-plane `hotswap.manager` never diverge (`D15` / `F12-2`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_quant_activated_payload(
        &self,
        snapshot_id_hex: &str,
        binding_id_hex: &str,
        plan_id_hex: &str,
        generation: u64,
        candidate_pkg_path: Option<&Path>,
        pre_staged: Option<(
            Arc<ServeBackend>,
            ModelIdentityReceipt,
            Option<SdModelLoadPlan>,
        )>,
        binding_differs_from_active: bool,
    ) -> CoreResult<Arc<LiveSnapshotPayload>> {
        let cur = self.active_payload();
        let (backend, mut receipt, next_plan) = if let Some((staged_be, staged_rcpt, staged_plan)) =
            pre_staged
        {
            let verified_plan = if let Some(pkg_dir) = candidate_pkg_path {
                let fresh =
                    build_sd_model_load_plan(pkg_dir, None, SdLoadPlanLifecycle::HotSwap, None)
                        .map_err(|e| {
                            Self::map_quant_pkg_err("prepare_quant_activated_payload", e)
                        })?;
                if let Some(ref sp) = staged_plan {
                    let cmp = verify_regenerated_against_approved_plan(sp, &fresh);
                    if !cmp.is_eligible() {
                        return Err(CoreError::quant(
                            QuantErrorCode::MerkleVerifyFailed,
                            "prepare_quant_activated_payload",
                            format!(
                                "candidate package drifted on disk before activate ({}/{})",
                                cmp.decision, cmp.reason
                            ),
                        ));
                    }
                }
                Some(fresh)
            } else {
                staged_plan
            };
            (staged_be, staged_rcpt, verified_plan)
        } else if let Some(pkg_dir) = candidate_pkg_path {
            self.open_candidate_package_for_quant_stage(&self.model_id, pkg_dir)?
        } else if self.is_strict_tvqpack_serving() && binding_differs_from_active {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "prepare_quant_activated_payload",
                "cannot activate a distinct candidate binding_id in strict TVQPACK serving without a verified candidate package directory",
            ));
        } else {
            let plan = self.model_path.as_deref().and_then(|p| {
                build_sd_model_load_plan(p, None, SdLoadPlanLifecycle::HotSwap, None).ok()
            });
            (Arc::clone(&cur.backend), cur.receipt.clone(), plan)
        };

        receipt.artifact_id = binding_id_hex.to_string();
        receipt.base_sha256 = snapshot_id_hex.to_string();
        receipt.quantization = format!(
            "tvqpack-gen-{generation}:plan={}",
            &plan_id_hex[..plan_id_hex.len().min(12)]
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
            )
            .map_err(|e| Self::map_quant_pkg_err("prepare_quant_activated_payload", e))?,
        );
        Ok(Arc::new(LiveSnapshotPayload {
            backend,
            receipt,
            schema_version: format!("quant-gen-{generation}"),
            target_count: cur.target_count,
            decision_lease: next_lease,
            adapter_dir: None,
            load_plan: RwLock::new(next_plan),
        }))
    }

    /// Commits a pre-verified [`LiveSnapshotPayload`] onto `self.hotswap.manager` after
    /// `activate_with_token` succeeds (`D15`).
    pub(crate) fn commit_quant_activated_payload(
        &self,
        snapshot_id_hex: &str,
        binding_id_hex: &str,
        generation: u64,
        payload: Arc<LiveSnapshotPayload>,
    ) -> CoreResult<()> {
        let identity = identity_from_receipt(&payload.receipt);
        let snap_label = format!(
            "quant-gen-{generation}-{}",
            &snapshot_id_hex[..snapshot_id_hex.len().min(12)]
        );
        let committed_plan = payload.current_load_plan();
        let _ = self.hotswap.manager.publish_quant_generation(
            &snap_label,
            binding_id_hex,
            identity,
            payload,
        )?;
        self.clear_staged_load_plan();
        if let Some(lp) = committed_plan {
            self.record_emitted_load_plan(lp);
        }
        self.realtime
            .publish_hotswap_generation(binding_id_hex, generation);
        Ok(())
    }

    /// Atomically rolls back a mounted `tv-jev-jam-composite/v1` forecast release to the target
    /// (or previous) immutable release + calibration, bumping generation & cache_namespace to
    /// clear associated caches while preserving in-flight `Arc<LiveSnapshotPayload>` leases (`D09`).
    pub(crate) fn rollback_forecast_composite_release(
        &self,
        explicit_target_id: Option<&str>,
    ) -> CoreResult<(u64, String, String, String)> {
        let cur = self.active_payload();
        let Some(super::serve_forecasts_v3::MountedForecastRuntime::ForecastV3JamComposite(
            ref comp,
        )) = cur.decision_lease.forecast_runtime
        else {
            return Err(CoreError::Config(
                "/v1/forecasts/rollback requires an active tv-jev-jam-composite/v1 release runtime",
            ));
        };
        let release_root = comp.release_root.as_deref().ok_or(CoreError::Config(
            "mounted composite release has no release_root directory for rollback",
        ))?;
        let (next_mounted, target_id, next_digest) =
            super::serve_forecasts_v3::execute_atomic_composite_rollback_dir(
                release_root,
                &comp.manifest.release_id,
                explicit_target_id,
            )?;
        let next_gen = cur.decision_lease.generation_id.saturating_add(1);
        let cache_ns = format!(
            "forecast-rollback-g{next_gen}:{target_id}:{}",
            &next_digest[..next_digest.len().min(12)]
        );
        let wb_site = next_mounted
            .predictor
            .jev_head
            .writeback
            .as_ref()
            .map(|w| format!("layer={} pass={}", w.site_id.layer, w.site_id.pass));
        let next_lease = Arc::new(super::serve_forecasts_http::GenerationDecisionLease {
            generation_id: next_gen,
            cache_namespace: cache_ns.clone(),
            head: None,
            forecast_runtime: Some(
                super::serve_forecasts_v3::MountedForecastRuntime::ForecastV3JamComposite(
                    Arc::new(next_mounted),
                ),
            ),
            jev_head_sha256: Some(next_digest.clone()),
            jev_head_source: cur.decision_lease.jev_head_source,
            writeback_enabled: wb_site.is_some(),
            online_writeback_enabled: cur.decision_lease.online_writeback_enabled,
            writeback_site: wb_site,
            compose_graph_sha256: cur.decision_lease.compose_graph_sha256.clone(),
            abliteration_patch_sha256: cur.decision_lease.abliteration_patch_sha256.clone(),
        });
        let next_payload = Arc::new(LiveSnapshotPayload {
            backend: Arc::clone(&cur.backend),
            receipt: cur.receipt.clone(),
            schema_version: format!("forecast-rollback-g{next_gen}"),
            target_count: cur.target_count,
            decision_lease: next_lease,
            adapter_dir: cur.adapter_dir.clone(),
            load_plan: RwLock::new(cur.current_load_plan()),
        });
        let identity = identity_from_receipt(&next_payload.receipt);
        let snap_label = format!("forecast-rb-g{next_gen}-{target_id}");
        let _ = self.hotswap.manager.publish_quant_generation(
            &snap_label,
            &next_digest,
            identity,
            next_payload,
        )?;
        self.realtime
            .publish_hotswap_generation(&next_digest, next_gen);
        Ok((next_gen, target_id, next_digest, cache_ns))
    }

    /// Replaces the active `GenerationDecisionLease` inside a test/admin generation update (e.g.
    /// toggling online writeback or fault injection for verification).
    #[cfg(test)]
    #[allow(clippy::unwrap_used)]
    pub(crate) fn swap_decision_lease_for_test(
        &self,
        next_lease: super::serve_forecasts_http::GenerationDecisionLease,
    ) {
        let cur = self.active_payload();
        let next_gen = next_lease.generation_id;
        let next_sha = next_lease
            .jev_head_sha256
            .clone()
            .unwrap_or_else(|| "test".to_string());
        let next_payload = Arc::new(LiveSnapshotPayload {
            backend: Arc::clone(&cur.backend),
            receipt: cur.receipt.clone(),
            schema_version: format!("test-lease-g{next_gen}"),
            target_count: cur.target_count,
            decision_lease: Arc::new(next_lease),
            adapter_dir: cur.adapter_dir.clone(),
            load_plan: RwLock::new(cur.current_load_plan()),
        });
        let identity = identity_from_receipt(&next_payload.receipt);
        let _ = self
            .hotswap
            .manager
            .publish_quant_generation(
                &format!("test-lease-g{next_gen}"),
                &next_sha,
                identity,
                next_payload,
            )
            .unwrap();
    }

    /// Atomically publishes an activated `/v1/quant/activate` snapshot onto `self.hotswap.manager`,
    /// switching all new inference arrivals while preserving in-flight request leases (`A5-C4`).
    #[allow(dead_code)]
    pub(crate) fn sync_quant_activated_snapshot(
        &self,
        snapshot_id_hex: &str,
        binding_id_hex: &str,
        plan_id_hex: &str,
        generation: u64,
        tvqpack_path: Option<&Path>,
    ) -> CoreResult<()> {
        let binding_differs = self.active_payload().receipt.artifact_id != binding_id_hex;
        let effective_path = if tvqpack_path.is_some() {
            tvqpack_path
        } else if !binding_differs {
            self.model_path.as_deref()
        } else {
            None
        };
        let payload = self.prepare_quant_activated_payload(
            snapshot_id_hex,
            binding_id_hex,
            plan_id_hex,
            generation,
            effective_path,
            None,
            binding_differs && tvqpack_path.is_some(),
        )?;
        self.commit_quant_activated_payload(snapshot_id_hex, binding_id_hex, generation, payload)
    }

    /// Pre-verifies that a rollback target's on-disk package files have not drifted from its
    /// recorded [`SdModelLoadPlan`] BEFORE mutating `tenant.manager` (`D15` / `F12-2`).
    pub(crate) fn preverify_quant_rollback_target(
        &self,
        target_payload: Option<&Arc<LiveSnapshotPayload>>,
        target_pkg_dir: Option<&Path>,
    ) -> CoreResult<Option<SdModelLoadPlan>> {
        let Some(pkg_dir) = target_pkg_dir else {
            return Ok(None);
        };
        if !pkg_dir.exists() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "preverify_quant_rollback_target",
                format!(
                    "rollback target package directory is missing on disk: {}",
                    pkg_dir.display()
                ),
            ));
        }
        let adp_dir = target_payload.and_then(|p| p.adapter_dir.as_deref());
        let rb_plan =
            build_sd_model_load_plan(pkg_dir, adp_dir, SdLoadPlanLifecycle::Rollback, None)
                .map_err(|e| Self::map_quant_pkg_err("preverify_quant_rollback_target", e))?;
        if let Some(tp) = target_payload
            && let Some(ref expected_plan) = tp.current_load_plan()
        {
            let cmp = verify_regenerated_against_approved_plan(expected_plan, &rb_plan);
            if !cmp.is_eligible() {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "preverify_quant_rollback_target",
                    format!(
                        "rollback target drifted on disk ({}/{}) — aborting rollback to preserve state integrity",
                        cmp.decision, cmp.reason
                    ),
                ));
            }
        }
        Ok(Some(rb_plan))
    }

    /// Restores the target generation's actual [`LiveSnapshotPayload`] (including its real
    /// `Arc<ServeBackend>`, `receipt`, `decision_lease`, and verified `Rollback` `SdModelLoadPlan`)
    /// onto `self.hotswap.manager` (`D15` / `F12-2`).
    pub(crate) fn prepare_and_sync_quant_rollback(
        &self,
        snapshot_id_hex: &str,
        binding_id_hex: &str,
        _plan_id_hex: &str,
        generation: u64,
        target_payload: Option<Arc<LiveSnapshotPayload>>,
        target_pkg_dir: Option<&Path>,
    ) -> CoreResult<Arc<LiveSnapshotPayload>> {
        let effective_dir = target_pkg_dir.or(self.model_path.as_deref());
        let rb_plan =
            self.preverify_quant_rollback_target(target_payload.as_ref(), effective_dir)?;

        if let Some(base_target) = target_payload {
            let final_plan = rb_plan.clone().or_else(|| base_target.current_load_plan());
            let restored = Arc::new(LiveSnapshotPayload {
                backend: Arc::clone(&base_target.backend),
                receipt: base_target.receipt.clone(),
                schema_version: base_target.schema_version.clone(),
                target_count: base_target.target_count,
                decision_lease: Arc::clone(&base_target.decision_lease),
                adapter_dir: base_target.adapter_dir.clone(),
                load_plan: RwLock::new(final_plan),
            });
            let identity = identity_from_receipt(&restored.receipt);
            let snap_label = format!(
                "quant-rollback-{generation}-{}",
                &snapshot_id_hex[..snapshot_id_hex.len().min(12)]
            );
            let _ = self.hotswap.manager.publish_quant_generation(
                &snap_label,
                binding_id_hex,
                identity,
                Arc::clone(&restored),
            )?;
            self.clear_staged_load_plan();
            if let Some(lp) = rb_plan {
                self.record_emitted_load_plan(lp);
            }
            self.realtime
                .publish_hotswap_generation(binding_id_hex, generation);
            return Ok(restored);
        }

        let _ = self
            .hotswap
            .manager
            .rollback_previous_quant_generation()
            .map_err(|e| Self::map_quant_pkg_err("prepare_and_sync_quant_rollback", e))?;
        let restored = self.active_payload();
        self.clear_staged_load_plan();
        if let Some(lp) = rb_plan {
            restored.set_load_plan(Some(lp.clone()));
            self.record_emitted_load_plan(lp);
        }
        self.realtime
            .publish_hotswap_generation(binding_id_hex, generation);
        Ok(restored)
    }

    /// Atomically restores the previous live serving backend snapshot after `/v1/quant/rollback` (`A5-C4`).
    #[allow(dead_code)]
    pub(crate) fn sync_quant_rolled_back_snapshot(
        &self,
        snapshot_id_hex: &str,
        binding_id_hex: &str,
        plan_id_hex: &str,
        generation: u64,
    ) -> CoreResult<()> {
        let _ = self.prepare_and_sync_quant_rollback(
            snapshot_id_hex,
            binding_id_hex,
            plan_id_hex,
            generation,
            None,
            None,
        )?;
        Ok(())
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
    pub(crate) fn generate_batched_or_single(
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
    let active_plan = state.active_sd_load_plan();
    if let Some(ref plan) = active_plan
        && let Ok(plan_json) = plan.to_json_string()
    {
        out.push_str(",\"load_plan_id\":");
        write_json_string(&mut out, &plan.plan_id);
        out.push_str(",\"load_plan\":");
        out.push_str(&plan_json);
        out.push_str(",\"active_load_plan_id\":");
        write_json_string(&mut out, &plan.plan_id);
        out.push_str(",\"active_load_plan\":");
        out.push_str(&plan_json);
    } else {
        out.push_str(",\"active_load_plan_id\":null,\"active_load_plan\":null");
    }
    let staged_plan = if st.staged_snapshot_id.is_some() {
        state.staged_sd_load_plan()
    } else {
        None
    };
    if let Some(ref splan) = staged_plan
        && let Ok(splan_json) = splan.to_json_string()
    {
        out.push_str(",\"staged_load_plan_id\":");
        write_json_string(&mut out, &splan.plan_id);
        out.push_str(",\"staged_load_plan\":");
        out.push_str(&splan_json);
    } else {
        out.push_str(",\"staged_load_plan_id\":null,\"staged_load_plan\":null");
    }
    if let Some(ref eplan) = state.last_emitted_sd_load_plan()
        && let Ok(eplan_json) = eplan.to_json_string()
    {
        out.push_str(",\"last_emitted_load_plan_id\":");
        write_json_string(&mut out, &eplan.plan_id);
        out.push_str(",\"last_emitted_load_plan\":");
        out.push_str(&eplan_json);
    } else {
        out.push_str(",\"last_emitted_load_plan_id\":null,\"last_emitted_load_plan\":null");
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
) -> Result<(String, u64, SdModelLoadPlan), (u16, String)> {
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
            if let Some(ref prev_plan) = existing.current_load_plan() {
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
            let warm_payload = Arc::new(LiveSnapshotPayload {
                backend: Arc::clone(&existing.backend),
                receipt: existing.receipt.clone(),
                schema_version: existing.schema_version.clone(),
                target_count: existing.target_count,
                decision_lease: Arc::clone(&existing.decision_lease),
                adapter_dir: existing.adapter_dir.clone(),
                load_plan: RwLock::new(Some(warm_plan.clone())),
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
                    || Ok(warm_payload),
                )
                .map_err(|e| (422, e.to_string()))?;
            state.set_staged_load_plan(Some(warm_plan.clone()));
            state.record_emitted_load_plan(warm_plan.clone());
            return Ok((snap_id, gen_id, warm_plan));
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
        load_plan: RwLock::new(Some(stage_plan.clone())),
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
    state.set_staged_load_plan(Some(stage_plan.clone()));
    state.record_emitted_load_plan(stage_plan.clone());
    Ok((snap_id, gen_id, stage_plan))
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
    let (snap_id, gen_id, staged_plan) = stage_adapter_internal(
        Path::new(&adapter_dir),
        run_id.as_deref(),
        idem_key.as_deref(),
        state,
    )?;
    let mut out = String::from("{\"status\":\"staged\",\"snapshot_id\":");
    write_json_string(&mut out, &snap_id);
    out.push_str(&format!(",\"generation\":{gen_id}"));
    if let Ok(plan_json) = staged_plan.to_json_string() {
        out.push_str(",\"load_plan_id\":");
        write_json_string(&mut out, &staged_plan.plan_id);
        out.push_str(",\"load_plan\":");
        out.push_str(&plan_json);
        out.push_str(",\"staged_load_plan_id\":");
        write_json_string(&mut out, &staged_plan.plan_id);
        out.push_str(",\"staged_load_plan\":");
        out.push_str(&plan_json);
    }
    if let Some(active_plan) = state.active_sd_load_plan()
        && let Ok(active_json) = active_plan.to_json_string()
    {
        out.push_str(",\"active_load_plan_id\":");
        write_json_string(&mut out, &active_plan.plan_id);
        out.push_str(",\"active_load_plan\":");
        out.push_str(&active_json);
    } else {
        out.push_str(",\"active_load_plan_id\":null,\"active_load_plan\":null");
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
    if let Some(ref staged_plan) = staged_for_plan.current_load_plan() {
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
    state
        .active_payload()
        .set_load_plan(Some(regenerated_hot_plan.clone()));
    state.clear_staged_load_plan();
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
        && let Some(ref expected_plan) = snap.current_load_plan()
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
            load_plan: RwLock::new(Some(regenerated_rb_plan.clone())),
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
    state
        .active_payload()
        .set_load_plan(Some(regenerated_rb_plan.clone()));
    state.clear_staged_load_plan();
    state.record_emitted_load_plan(regenerated_rb_plan);
    Ok(format_status_json(state))
}

fn extract_json_str_field(raw: &str, key: &str) -> Option<String> {
    super::parse_json(raw)
        .ok()?
        .get(key)?
        .as_str()
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod d15_f12_1_tests {
    use super::*;
    use tensvode_engine_sdk::{
        MultiLoraAdapterBundle, MultiLoraTargetEntry, TV_LORA_V2_SCHEMA_VERSION,
    };

    fn write_tiny_hf_1m_and_lora(base_dir: &Path, adapter_dir: &Path) {
        std::fs::create_dir_all(base_dir).unwrap();
        std::fs::write(
            base_dir.join("config.json"),
            r#"{"model_type":"qwen2","num_hidden_layers":1,"hidden_size":8,"num_attention_heads":2,"num_key_value_heads":1,"intermediate_size":12,"vocab_size":16,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"max_position_embeddings":1048576}"#,
        ).unwrap();
        std::fs::write(
            base_dir.join("tokenizer.json"),
            r#"{"version":"1.0","added_tokens":[{"id":14,"content":"<|im_start|>","special":true},{"id":15,"content":"<|im_end|>","special":true}],"model":{"type":"BPE","vocab":{"S":0,"E":1,"C":2,"\u0120":3,"k":4,"e":5,"y":6,"SE":7,"SEC":8,"\u0120k":9,"\u0120ke":10,"\u0120key":11,"A":12,"B":13},"merges":["S E","SE C","\u0120 k","\u0120k e","\u0120ke y"]}}"#,
        ).unwrap();
        let fill = |n: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * s)
                .collect()
        };
        let ones = vec![1.0_f32; 8];
        let specs: [(&str, &[usize], Vec<f32>); 15] = [
            ("model.embed_tokens.weight", &[16, 8], fill(128, 0.05)),
            ("model.layers.0.input_layernorm.weight", &[8], ones.clone()),
            (
                "model.layers.0.self_attn.q_proj.weight",
                &[8, 8],
                fill(64, 0.03),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                &[4, 8],
                fill(32, 0.03),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                &[4, 8],
                fill(32, 0.03),
            ),
            ("model.layers.0.self_attn.q_proj.bias", &[8], fill(8, 0.01)),
            ("model.layers.0.self_attn.k_proj.bias", &[4], fill(4, 0.01)),
            ("model.layers.0.self_attn.v_proj.bias", &[4], fill(4, 0.01)),
            (
                "model.layers.0.self_attn.o_proj.weight",
                &[8, 8],
                fill(64, 0.03),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                &[8],
                ones.clone(),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                &[12, 8],
                fill(96, 0.03),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                &[12, 8],
                fill(96, 0.03),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                &[8, 12],
                fill(96, 0.03),
            ),
            ("model.norm.weight", &[8], ones),
            ("lm_head.weight", &[16, 8], fill(128, 0.04)),
        ];
        let (mut hdr, mut body) = (Vec::with_capacity(15), Vec::new());
        for (name, shape, data) in &specs {
            let start = body.len();
            for &v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            let dims = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            hdr.push(format!(
                r#""{name}":{{"dtype":"F32","shape":[{dims}],"data_offsets":[{start},{}]}}"#,
                body.len()
            ));
        }
        let h = format!("{{{}}}", hdr.join(","));
        let mut st = Vec::with_capacity(8 + h.len() + body.len());
        st.extend_from_slice(&(h.len() as u64).to_le_bytes());
        st.extend_from_slice(h.as_bytes());
        st.extend_from_slice(&body);
        std::fs::write(base_dir.join("model.safetensors"), st).unwrap();

        let rcpt =
            compute_model_identity_receipt(Some(base_dir), "tiny-f12-1", "tier0-cpu", None, None)
                .unwrap();
        let mut lora = MultiLoraAdapterBundle {
            schema_version: TV_LORA_V2_SCHEMA_VERSION.to_string(),
            artifact_id: "lora-f12-1".to_string(),
            run_id: "run-f12-1".to_string(),
            magnitude_mode: "plain_lora".to_string(),
            base_model_id: "tiny-f12-1".to_string(),
            base_sha256: rcpt.base_sha256,
            tokenizer_sha256: rcpt.tokenizer_sha256,
            registry_sha256: "c".repeat(64),
            weights_sha256: String::new(),
            bundle_sha256: String::new(),
            targets: vec![MultiLoraTargetEntry {
                canonical_key: "gqa_blocks.0.o_proj".to_string(),
                layer_idx: 0,
                in_features: 8,
                out_features: 8,
                rank: 2,
                alpha: 8.0,
                scaling: 4.0,
                lora_a_sha256: String::new(),
                lora_b_sha256: String::new(),
                lora_a: vec![0.45_f32; 16],
                lora_b: vec![0.65_f32; 16],
            }],
        };
        lora.save_to_dir(adapter_dir).unwrap();
    }

    #[test]
    fn f12_1_stage_never_pollutes_active_load_plan_and_failed_activate_preserves_gen0() {
        let root = std::env::temp_dir().join(format!("tv_d15_f12_1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (base_dir, adapter_dir) = (root.join("base_1m"), root.join("lora_v2"));
        write_tiny_hf_1m_and_lora(&base_dir, &adapter_dir);

        let eng = load_local_model_engine(&base_dir).unwrap();
        let rcpt =
            compute_model_identity_receipt(Some(&base_dir), "tiny-f12-1", "tier0-cpu", None, None)
                .unwrap();
        let state = ServerState::new_state(
            "tiny-f12-1".to_string(),
            Some(base_dir.clone()),
            ServeBackend::Tier0(Box::new(eng)),
            rcpt,
            ext::PdRuntimeTracker::disabled(),
        );

        let gen0_plan = state.active_sd_load_plan().unwrap();
        assert_eq!(gen0_plan.source, "tv.import");
        assert!(state.staged_sd_load_plan().is_none());
        let opts = Qwen4GenerateOptions::new(4, 0.0);
        let gen0_out = state
            .generate_batched_or_single("SEC key", &[], &opts, 1)
            .unwrap()
            .text;

        let stage_req = format!(r#"{{"adapter_dir":"{}"}}"#, adapter_dir.to_string_lossy());
        let stage_resp: serde_json::Value =
            serde_json::from_str(&handle_stage(stage_req.as_bytes(), &state).unwrap()).unwrap();
        let snap_id = stage_resp["snapshot_id"].as_str().unwrap().to_string();
        let staged_plan_id = stage_resp["staged_load_plan_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_ne!(staged_plan_id, gen0_plan.plan_id);
        assert_eq!(
            stage_resp["active_load_plan_id"].as_str(),
            Some(gen0_plan.plan_id.as_str())
        );
        assert_eq!(
            state.active_sd_load_plan().unwrap().plan_id,
            gen0_plan.plan_id
        );
        assert_eq!(state.staged_sd_load_plan().unwrap().plan_id, staged_plan_id);
        assert_eq!(
            state.last_emitted_sd_load_plan().unwrap().plan_id,
            staged_plan_id
        );

        let st_staged: serde_json::Value =
            serde_json::from_str(&format_status_json(&state)).unwrap();
        assert_eq!(
            st_staged["load_plan_id"].as_str(),
            Some(gen0_plan.plan_id.as_str())
        );
        assert_eq!(
            st_staged["active_load_plan_id"].as_str(),
            Some(gen0_plan.plan_id.as_str())
        );
        assert_eq!(
            st_staged["staged_load_plan_id"].as_str(),
            Some(staged_plan_id.as_str())
        );

        // Negative control: tamper shard byte before activate -> activate fails (409), preserving gen 0!
        let st_path = base_dir.join("model.safetensors");
        let clean_bytes = std::fs::read(&st_path).unwrap();
        let mut tampered = clean_bytes.clone();
        if let Some(last_b) = tampered.last_mut() {
            *last_b ^= 0x55;
        }
        std::fs::write(&st_path, &tampered).unwrap();
        let act_req = format!(r#"{{"snapshot_id":"{snap_id}"}}"#);
        assert_eq!(
            handle_activate(act_req.as_bytes(), &state).unwrap_err().0,
            409
        );
        assert_eq!(
            state.active_sd_load_plan().unwrap().plan_id,
            gen0_plan.plan_id
        );
        assert_eq!(
            state
                .generate_batched_or_single("SEC key", &[], &opts, 2)
                .unwrap()
                .text,
            gen0_out
        );
        std::fs::write(&st_path, &clean_bytes).unwrap();

        let act_ok: serde_json::Value =
            serde_json::from_str(&handle_activate(act_req.as_bytes(), &state).unwrap()).unwrap();
        assert_eq!(act_ok["load_plan"]["source"].as_str(), Some("tv.hot_swap"));
        assert!(act_ok["staged_load_plan"].is_null() && state.staged_sd_load_plan().is_none());
        assert_eq!(state.active_sd_load_plan().unwrap().source, "tv.hot_swap");

        let rb_ok: serde_json::Value =
            serde_json::from_str(&handle_rollback(b"{}", &state).unwrap()).unwrap();
        assert_eq!(rb_ok["load_plan"]["source"].as_str(), Some("tv.rollback"));
        assert_eq!(state.active_sd_load_plan().unwrap().source, "tv.rollback");
        assert_eq!(
            state
                .generate_batched_or_single("SEC key", &[], &opts, 3)
                .unwrap()
                .text,
            gen0_out
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
