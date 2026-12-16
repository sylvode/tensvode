//! Hot-swap lifecycle (`stage_artifact`, `activate_artifact`, `rollback_artifact`),
//! OpenPRX alias routing (`publish_prx_alias`, `resolve_prx_route`), and DeepSeek-V4.1
//! workspace/prompt helpers for [`crate::quant_sdk::QuantSdkService`] (`Q42`, `Q78`).

use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_builder::{Ds41EditWorkspace, ds41_prompt};
use tensvode_quant_ir::{
    Digest, PinnedQuantSnapshot, validate_no_host_path, validate_non_empty_id,
};
use tensvode_runtime_lifecycle::{BadPageCircuitBreakerConfig, QuantHotSwapManager};

use crate::quant_sdk::{Ds41EditorWorkspace, QuantSdkService};
use crate::quant_sdk_types::{
    ActivateArtifactOutcome, ActivateArtifactRequest, PrxQuantRouteDecision, PrxQuantRouteRequest,
    PublishedPrxRoute, QUANT_SDK_SCHEMA_V1, RollbackArtifactOutcome, RollbackArtifactRequest,
    StageArtifactOutcome, StageArtifactRequest, canonical_cli_parity_digest,
};

impl QuantSdkService {
    /// Registers an existing [`QuantHotSwapManager`] for an isolation domain.
    pub fn register_hotswap_manager(
        &self,
        isolation_domain: &str,
        manager: Arc<QuantHotSwapManager>,
    ) -> CoreResult<()> {
        validate_non_empty_id("isolation_domain", isolation_domain)?;
        validate_no_host_path("isolation_domain", isolation_domain)?;
        let mut guard = self.hotswap_managers.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::register_hotswap_manager",
                "hotswap_managers lock poisoned",
            )
        })?;
        guard.insert(isolation_domain.to_string(), manager);
        Ok(())
    }

    /// Initializes and registers a [`QuantHotSwapManager`] anchored to a registered artifact & plan.
    pub fn init_hotswap_domain(
        &self,
        isolation_domain: &str,
        artifact_id: &str,
        plan_id: Digest,
        circuit_breaker: BadPageCircuitBreakerConfig,
    ) -> CoreResult<Arc<QuantHotSwapManager>> {
        let inspected = self.verify_registered_artifact(artifact_id)?;
        let init_snap = PinnedQuantSnapshot::new(
            0,
            isolation_domain,
            inspected.graph_ref,
            inspected.binding_id,
            plan_id,
        )?;
        let mgr = Arc::new(QuantHotSwapManager::with_circuit_breaker(
            init_snap,
            circuit_breaker,
        )?);
        self.register_hotswap_manager(isolation_domain, Arc::clone(&mgr))?;
        Ok(mgr)
    }

    /// Stages a registered artifact & hardware-verified plan onto the domain's [`QuantHotSwapManager`].
    ///
    /// When `req.flags.dry_run == true`, simulates budget/warmup/device checks with zero state
    /// mutation and returns `activatable: false, stage_token: None`.
    pub fn stage_artifact(&self, req: &StageArtifactRequest) -> CoreResult<StageArtifactOutcome> {
        validate_non_empty_id("isolation_domain", &req.isolation_domain)?;
        validate_no_host_path("isolation_domain", &req.isolation_domain)?;
        req.flags
            .check_lossy_gates(req.requires_requantize, req.requires_lossy_export)?;

        let inspected = self.verify_registered_artifact(&req.artifact_id)?;
        if req.compiled_plan.artifact_id != req.artifact_id
            || req.compiled_plan.root_digest != inspected.root_digest
            || req.compiled_plan.binding_id != inspected.binding_id
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantSdkService::stage_artifact",
                "compiled plan does not match registered artifact digest/binding",
            ));
        }
        self.verify_plan_for_device(&req.compiled_plan, &req.current_device)?;

        let mgr = self.lookup_hotswap_manager(&req.isolation_domain)?;
        let combined = u128::from(req.active_bytes) + u128::from(req.staged_bytes);
        if u128::from(req.shared_bytes) > combined {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "QuantSdkService::stage_artifact",
                "shared_bytes exceeds active_bytes + staged_bytes",
            ));
        }
        let peak_u128 = (combined - u128::from(req.shared_bytes))
            + u128::from(req.scratch_bytes)
            + u128::from(req.reserve_bytes);
        if peak_u128 > u128::from(req.ceiling_bytes) {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "QuantSdkService::stage_artifact",
                format!(
                    "dual-residency peak {peak_u128} bytes exceeds ceiling {} bytes",
                    req.ceiling_bytes
                ),
            ));
        }
        if !req.warmup_probe_ok {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantSdkService::stage_artifact",
                "warmup kernel probe failed",
            ));
        }

        let required_peak_bytes = u64::try_from(peak_u128).unwrap_or(u64::MAX);
        if req.flags.dry_run {
            let digest = canonical_cli_parity_digest(
                "quant_stage_dry_run",
                &[
                    ("artifact_id", &req.artifact_id),
                    ("isolation_domain", &req.isolation_domain),
                    ("plan_id", &req.compiled_plan.plan_id.to_hex()),
                    ("required_peak_bytes", &required_peak_bytes.to_string()),
                ],
            );
            return Ok(StageArtifactOutcome {
                isolation_domain: req.isolation_domain.clone(),
                artifact_id: req.artifact_id.clone(),
                plan_id: req.compiled_plan.plan_id,
                dry_run: true,
                activatable: false,
                required_peak_bytes,
                ceiling_bytes: req.ceiling_bytes,
                stage_token: None,
                canonical_digest: digest,
            });
        }

        let next_gen = mgr.current_generation().saturating_add(1);
        let candidate = PinnedQuantSnapshot::new(
            next_gen,
            req.isolation_domain.clone(),
            inspected.graph_ref,
            inspected.binding_id,
            req.compiled_plan.plan_id,
        )?;
        let token = mgr.stage_authorized(
            candidate,
            req.active_bytes,
            req.staged_bytes,
            req.shared_bytes,
            req.scratch_bytes,
            req.reserve_bytes,
            req.ceiling_bytes,
            req.warmup_probe_ok,
        )?;
        let digest = canonical_cli_parity_digest(
            "quant_stage",
            &[
                ("artifact_id", &req.artifact_id),
                ("isolation_domain", &req.isolation_domain),
                ("plan_id", &req.compiled_plan.plan_id.to_hex()),
                ("snapshot_id", &token.candidate_snapshot_id.to_hex()),
            ],
        );
        Ok(StageArtifactOutcome {
            isolation_domain: req.isolation_domain.clone(),
            artifact_id: req.artifact_id.clone(),
            plan_id: req.compiled_plan.plan_id,
            dry_run: false,
            activatable: true,
            required_peak_bytes: token.required_peak_bytes,
            ceiling_bytes: token.ceiling_bytes,
            stage_token: Some(token),
            canonical_digest: digest,
        })
    }

    /// Atomically activates a staged artifact via generation CAS on [`QuantHotSwapManager`].
    pub fn activate_artifact(
        &self,
        req: &ActivateArtifactRequest,
    ) -> CoreResult<ActivateArtifactOutcome> {
        validate_non_empty_id("isolation_domain", &req.isolation_domain)?;
        validate_no_host_path("isolation_domain", &req.isolation_domain)?;
        let mgr = self.lookup_hotswap_manager(&req.isolation_domain)?;
        let prev_gen = mgr.current_generation();
        if req.flags.dry_run {
            if prev_gen != req.expected_generation {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantSdkService::activate_artifact",
                    format!(
                        "dry-run CAS mismatch: expected {}, current {prev_gen}",
                        req.expected_generation
                    ),
                ));
            }
            let digest = canonical_cli_parity_digest(
                "quant_activate_dry_run",
                &[
                    ("expected_generation", &req.expected_generation.to_string()),
                    ("isolation_domain", &req.isolation_domain),
                ],
            );
            return Ok(ActivateArtifactOutcome {
                isolation_domain: req.isolation_domain.clone(),
                previous_generation: prev_gen,
                active_generation: prev_gen,
                committed: false,
                dry_run: true,
                canonical_digest: digest,
            });
        }
        let Some(ref token) = req.stage_token else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::activate_artifact",
                "missing activatable StageToken (dry-run stages cannot be activated)",
            ));
        };
        let next_gen = mgr.activate_with_token(token, req.expected_generation)?;
        let digest = canonical_cli_parity_digest(
            "quant_activate",
            &[
                ("active_generation", &next_gen.to_string()),
                ("isolation_domain", &req.isolation_domain),
                ("snapshot_id", &token.candidate_snapshot_id.to_hex()),
            ],
        );
        Ok(ActivateArtifactOutcome {
            isolation_domain: req.isolation_domain.clone(),
            previous_generation: prev_gen,
            active_generation: next_gen,
            committed: true,
            dry_run: false,
            canonical_digest: digest,
        })
    }

    /// Atomically rolls back the domain's [`QuantHotSwapManager`] (manual CAS or emergency bad-page).
    pub fn rollback_artifact(
        &self,
        req: &RollbackArtifactRequest,
    ) -> CoreResult<RollbackArtifactOutcome> {
        validate_non_empty_id("isolation_domain", &req.isolation_domain)?;
        validate_no_host_path("isolation_domain", &req.isolation_domain)?;
        let mgr = self.lookup_hotswap_manager(&req.isolation_domain)?;
        let prev_gen = mgr.current_generation();
        if req.flags.dry_run {
            if prev_gen != req.expected_generation {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantSdkService::rollback_artifact",
                    format!(
                        "dry-run rollback CAS mismatch: expected {}, current {prev_gen}",
                        req.expected_generation
                    ),
                ));
            }
            let digest = canonical_cli_parity_digest(
                "quant_rollback_dry_run",
                &[
                    ("expected_generation", &req.expected_generation.to_string()),
                    ("isolation_domain", &req.isolation_domain),
                ],
            );
            return Ok(RollbackArtifactOutcome {
                isolation_domain: req.isolation_domain.clone(),
                previous_generation: prev_gen,
                active_generation: prev_gen,
                committed: false,
                dry_run: true,
                circuit_breaker: None,
                canonical_digest: digest,
            });
        }
        let (active_gen, cb_report) = match &req.emergency_bad_page {
            Some((page_id, reason)) => {
                let rep = mgr.report_bad_page(req.expected_generation, *page_id, reason.clone())?;
                let next_gen = rep
                    .rolled_back_to_generation
                    .unwrap_or_else(|| mgr.current_generation());
                (next_gen, Some(rep))
            }
            None => (mgr.rollback_to_previous(req.expected_generation)?, None),
        };
        let digest = canonical_cli_parity_digest(
            "quant_rollback",
            &[
                ("active_generation", &active_gen.to_string()),
                ("isolation_domain", &req.isolation_domain),
                ("previous_generation", &prev_gen.to_string()),
            ],
        );
        Ok(RollbackArtifactOutcome {
            isolation_domain: req.isolation_domain.clone(),
            previous_generation: prev_gen,
            active_generation: active_gen,
            committed: true,
            dry_run: false,
            circuit_breaker: cb_report,
            canonical_digest: digest,
        })
    }

    /// Publishes an OpenPRX alias binding a registered `artifact_id` & `plan_id` inside `isolation_domain`.
    pub fn publish_prx_alias(
        &self,
        isolation_domain: &str,
        published_alias: &str,
        artifact_id: &str,
        plan_id: Digest,
    ) -> CoreResult<PublishedPrxRoute> {
        validate_non_empty_id("isolation_domain", isolation_domain)?;
        validate_no_host_path("isolation_domain", isolation_domain)?;
        validate_non_empty_id("published_alias", published_alias)?;
        validate_no_host_path("published_alias", published_alias)?;
        let inspected = self.verify_registered_artifact(artifact_id)?;
        let canonical_digest = canonical_cli_parity_digest(
            "prx_quant_route",
            &[
                ("artifact_id", artifact_id),
                ("binding_id", &inspected.binding_id.to_hex()),
                ("isolation_domain", isolation_domain),
                ("plan_id", &plan_id.to_hex()),
                ("published_alias", published_alias),
            ],
        );
        let route = PublishedPrxRoute {
            isolation_domain: isolation_domain.to_string(),
            published_alias: published_alias.to_string(),
            artifact_id: artifact_id.to_string(),
            binding_id: inspected.binding_id,
            plan_id,
            canonical_digest,
        };
        let mut guard = self.prx_routes.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::publish_prx_alias",
                "prx_routes lock poisoned",
            )
        })?;
        guard.insert(
            (isolation_domain.to_string(), published_alias.to_string()),
            route.clone(),
        );
        Ok(route)
    }

    /// Resolves an OpenPRX cross-repo routing request strictly by published alias & `binding_id`.
    ///
    /// - Rejects any client-supplied `raw_kernel_override` (`QuantErrorCode::DomainMismatch`, exit 54).
    /// - Rejects any `bypass_budget_gate` or `force_lossy_bypass` (`QuantErrorCode::LossyNotAuthorized`, exit 59).
    pub fn resolve_prx_route(
        &self,
        req: &PrxQuantRouteRequest,
    ) -> CoreResult<PrxQuantRouteDecision> {
        validate_non_empty_id(
            "PrxQuantRouteRequest.isolation_domain",
            &req.isolation_domain,
        )?;
        validate_no_host_path(
            "PrxQuantRouteRequest.isolation_domain",
            &req.isolation_domain,
        )?;
        validate_non_empty_id("PrxQuantRouteRequest.published_alias", &req.published_alias)?;
        validate_no_host_path("PrxQuantRouteRequest.published_alias", &req.published_alias)?;

        if req.raw_kernel_override.is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantSdkService::resolve_prx_route",
                "OpenPRX clients may not supply raw kernel names; route only by published alias and binding_id",
            ));
        }
        if req.bypass_budget_gate || req.force_lossy_bypass {
            return Err(CoreError::quant(
                QuantErrorCode::LossyNotAuthorized,
                "QuantSdkService::resolve_prx_route",
                "OpenPRX budget-gate and lossy-bypass flags are strictly forbidden",
            ));
        }

        let guard = self.prx_routes.read().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::resolve_prx_route",
                "prx_routes lock poisoned",
            )
        })?;
        let Some(published) =
            guard.get(&(req.isolation_domain.clone(), req.published_alias.clone()))
        else {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantSdkService::resolve_prx_route",
                format!(
                    "unpublished alias `{}` in isolation domain `{}`",
                    req.published_alias, req.isolation_domain
                ),
            ));
        };
        if published.binding_id != req.binding_id {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantSdkService::resolve_prx_route",
                format!(
                    "binding_id mismatch for alias `{}`: requested {}, published {}",
                    req.published_alias, req.binding_id, published.binding_id
                ),
            ));
        }

        Ok(PrxQuantRouteDecision {
            schema: QUANT_SDK_SCHEMA_V1.to_string(),
            isolation_domain: published.isolation_domain.clone(),
            published_alias: published.published_alias.clone(),
            artifact_id: published.artifact_id.clone(),
            binding_id: published.binding_id,
            plan_id: published.plan_id,
            canonical_digest: published.canonical_digest,
        })
    }

    /// Creates a DeepSeek-V4.1 transactional editor workspace backed by `engine-builder`.
    #[must_use]
    pub fn open_ds41_fixture_workspace(
        num_backbone_layers: usize,
        origin_ids_per_layer: &[u32],
        intermediate_dim: usize,
        hidden_dim: usize,
        group_size: usize,
    ) -> Ds41EditorWorkspace {
        Ds41EditWorkspace::new_ds41_fixture(
            num_backbone_layers,
            origin_ids_per_layer,
            intermediate_dim,
            hidden_dim,
            group_size,
        )
    }

    /// Encodes a DeepSeek-V4.1 prompt using `engine-builder::ds41_prompt`.
    pub fn encode_ds41_prompt(
        messages: &[ds41_prompt::Ds41Message],
        mode: ds41_prompt::Ds41PromptMode,
        tokenizer: &dyn ds41_prompt::Ds41SpanTokenizer,
    ) -> CoreResult<ds41_prompt::Ds41EncodedPrompt> {
        ds41_prompt::encode_ds41_prompt(messages, mode, tokenizer)
    }

    fn lookup_hotswap_manager(
        &self,
        isolation_domain: &str,
    ) -> CoreResult<Arc<QuantHotSwapManager>> {
        let guard = self.hotswap_managers.read().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::lookup_hotswap_manager",
                "hotswap_managers lock poisoned",
            )
        })?;
        guard.get(isolation_domain).cloned().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantSdkService::lookup_hotswap_manager",
                format!("no QuantHotSwapManager registered for domain `{isolation_domain}`"),
            )
        })
    }
}
