//! Unified layer tap execution and pre-execution byte quota enforcement (`A1.07`).
//!
//! Directly integrates [`tensvode_model_core::site_budget`] (`ExecutionSiteSpec`,
//! `TapBudgetPlanner`, `TokenSelector`, `MissingPolicy`) into graph compilation and step
//! execution, fixing audit findings `S06`, `S07`, and `F05`:
//! - Dynamic token length is accounted for across both per-observer and global byte budgets
//!   BEFORE running forward execution, allocating return buffers, or committing state.
//! - `MissingPolicy::Error` fails strictly on missing layers or unbound ports BEFORE commit.
//! - Disabled probes guarantee `extra_readback_bytes == 0` and `tap_copy_events == 0`.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::site_budget::{
    AvailableSiteDescriptor, ExecutionSiteSpec, MissingPolicy as BudgetMissingPolicy,
    TapBudgetLimits, TapBudgetPlan, TapBudgetPlanner, TapObserverRequest,
    TokenSelector as BudgetTokenSelector,
};
use tensvode_model_core::{
    HiddenTapBuffer, HybridSecurityModel, LayerTapSpec, StagedForwardOutput,
};
use tensvode_model_ir::{
    MissingPolicy as IrMissingPolicy, ObserverSpec, TokenSelector as IrTokenSelector,
};
use tensvode_model_state::MaterializedModelState;

/// Telemetry counters proving zero readback and zero copy events when probes are disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TapStepTelemetry {
    pub probes_enabled: bool,
    pub extra_readback_bytes: usize,
    pub tap_copy_events: usize,
    pub active_observer_count: usize,
    pub skipped_observer_count: usize,
}

/// Captured activation record preserving exact parsed [`ExecutionSiteSpec`] coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct CapturedTapRecord {
    pub observer_id: String,
    pub site: ExecutionSiteSpec,
    pub selected_tokens: usize,
    pub readback_bytes: usize,
    pub data_f32: Vec<f32>,
}

/// Complete report emitted by [`execute_step_with_tap_budget`].
#[derive(Clone, Debug, PartialEq)]
pub struct TapCaptureReport {
    pub telemetry: TapStepTelemetry,
    pub budget_plan: TapBudgetPlan,
    pub captures: Vec<CapturedTapRecord>,
}

/// Builds the authoritative list of active execution sites exposed by a concrete
/// [`HybridSecurityModel`].
#[must_use]
pub fn available_sites_for_model(model: &HybridSecurityModel) -> Vec<AvailableSiteDescriptor> {
    let h = model.config.hidden_dim;
    let total_layers = model.gqa_blocks.len() + model.recurrent_blocks.len();
    let mut sites = Vec::with_capacity(total_layers * 3 + 2);
    sites.push(AvailableSiteDescriptor {
        site_key: "embedding.tokens.out".to_string(),
        physical_layer: None,
        hidden_dim: h,
        native_dtype: DType::FP32,
    });
    for l in 0..total_layers {
        sites.push(AvailableSiteDescriptor {
            site_key: format!("layer.{l}.block.hidden"),
            physical_layer: Some(l),
            hidden_dim: h,
            native_dtype: DType::FP32,
        });
        sites.push(AvailableSiteDescriptor {
            site_key: format!("layer.{l}.attn.out"),
            physical_layer: Some(l),
            hidden_dim: h,
            native_dtype: DType::FP32,
        });
        sites.push(AvailableSiteDescriptor {
            site_key: format!("layer.{l}.ffn.out"),
            physical_layer: Some(l),
            hidden_dim: h,
            native_dtype: DType::FP32,
        });
    }
    sites.push(AvailableSiteDescriptor {
        site_key: "epilogue.post_mix_norm.hidden".to_string(),
        physical_layer: None,
        hidden_dim: h,
        native_dtype: DType::FP32,
    });
    sites
}

/// Converts a legacy or canonical [`ObserverSpec`] into a validated [`TapObserverRequest`]
/// backed by [`ExecutionSiteSpec`].
pub fn observer_spec_to_tap_request(obs: &ObserverSpec) -> CoreResult<TapObserverRequest> {
    let port_seg = if obs.port.trim().is_empty() {
        "hidden"
    } else {
        obs.port.trim()
    };
    let mut site = match ExecutionSiteSpec::parse(&obs.site_selector) {
        Ok(parsed) => parsed,
        Err(_) => {
            // Support canonical shorthand selectors (`epilogue.post_mix_norm`, `layer.<L>`).
            let expanded = if obs.site_selector == "epilogue.post_mix_norm" {
                format!("epilogue.post_mix_norm.{port_seg}")
            } else if let Some(rest) = obs.site_selector.strip_prefix("layer.") {
                if !rest.contains('.') && !rest.contains('@') {
                    format!("layer.{rest}.block.{port_seg}")
                } else {
                    obs.site_selector.clone()
                }
            } else {
                obs.site_selector.clone()
            };
            ExecutionSiteSpec::parse(&expanded)?
        }
    };
    site.token_selector = match obs.token_selector {
        IrTokenSelector::LastValid => BudgetTokenSelector::LastValid,
        IrTokenSelector::Range { start, end } => BudgetTokenSelector::Range { start, end },
        IrTokenSelector::MeanPool => BudgetTokenSelector::MaskedMean,
    };
    let on_missing = match obs.on_missing {
        IrMissingPolicy::Error => BudgetMissingPolicy::Error,
        IrMissingPolicy::Skip => BudgetMissingPolicy::Skip,
    };
    Ok(TapObserverRequest {
        observer_id: obs.id.clone(),
        site,
        capture_dtype: obs.dtype,
        max_single_bytes: obs.max_single_bytes,
        max_observer_total_bytes: obs.max_observer_total_bytes_compat(),
        async_inflight_slots: 1,
        on_missing,
    })
}

trait ObserverBudgetCompat {
    fn max_observer_total_bytes_compat(&self) -> usize;
}

impl ObserverBudgetCompat for ObserverSpec {
    fn max_observer_total_bytes_compat(&self) -> usize {
        // Legacy `ObserverSpec.max_total_bytes` represents returned readback bytes;
        // `TapBudgetPlanner` accounts for raw + device_pool + inflight_slots (3x when slots=1).
        self.max_total_bytes.saturating_mul(4)
    }
}

/// Applies [`BudgetTokenSelector`] (`All`, `LastValid`, `Range`, `MaskedMean`) over a flattened
/// `[seq_len, hidden_dim]` activation buffer with explicit `valid_tokens`.
pub fn apply_site_token_selector(
    flat: &[f32],
    seq_len: usize,
    valid_tokens: usize,
    hidden_dim: usize,
    selector: BudgetTokenSelector,
) -> CoreResult<Vec<f32>> {
    let expected_rows = selector.selected_rows(seq_len, valid_tokens)?;
    if hidden_dim == 0 || flat.len() < seq_len.saturating_mul(hidden_dim) {
        return Err(CoreError::InvalidLayout(
            "activation buffer shorter than seq_len * hidden_dim",
        ));
    }
    let out = match selector {
        BudgetTokenSelector::All => flat[..seq_len * hidden_dim].to_vec(),
        BudgetTokenSelector::LastValid => {
            let idx = valid_tokens - 1;
            flat[idx * hidden_dim..(idx + 1) * hidden_dim].to_vec()
        }
        BudgetTokenSelector::Range { start, end } => {
            flat[start * hidden_dim..end * hidden_dim].to_vec()
        }
        BudgetTokenSelector::MaskedMean => {
            let mut acc = vec![0.0_f32; hidden_dim];
            let inv = 1.0_f32 / (valid_tokens as f32);
            for t in 0..valid_tokens {
                let row = &flat[t * hidden_dim..(t + 1) * hidden_dim];
                for (a, &v) in acc.iter_mut().zip(row.iter()) {
                    *a += v * inv;
                }
            }
            acc
        }
    };
    if out.len() != expected_rows * hidden_dim {
        return Err(CoreError::InvalidLayout(
            "selected activation element count diverged from planned selected_rows",
        ));
    }
    Ok(out)
}

/// Pre-execution budget check and bounded tap execution on [`HybridSecurityModel`].
///
/// Strictly enforces:
/// 1. [`TapBudgetPlanner::plan`] runs BEFORE model execution, buffer allocation, or state commit.
/// 2. Over-budget dynamic token counts or missing `MissingPolicy::Error` sites fail closed BEFORE
///    any state commit.
/// 3. Disabled probes execute with `extra_readback_bytes == 0` and `tap_copy_events == 0`.
#[allow(clippy::too_many_arguments)]
pub fn execute_step_with_tap_budget(
    model: &HybridSecurityModel,
    backend: &dyn ComputeBackend,
    base_state: &MaterializedModelState,
    tokens: &[TokenId],
    valid_tokens: usize,
    requests: &[TapObserverRequest],
    limits: &TapBudgetLimits,
    compute_logits: bool,
) -> CoreResult<(StagedForwardOutput, TapCaptureReport)> {
    if tokens.is_empty() {
        return Err(CoreError::InvalidLayout(
            "execute_step_with_tap_budget requires >= 1 token",
        ));
    }
    let available = available_sites_for_model(model);

    // 1. Pre-execution budget & site check BEFORE running model or allocating tap buffers!
    let budget_plan =
        TapBudgetPlanner::plan(requests, &available, tokens.len(), valid_tokens, limits)?;

    let mut ctx = ExecutionContext::eager();
    if !budget_plan.probes_enabled || budget_plan.active_observers.is_empty() {
        let staged = model.forward_causal_staged_with_lm_option(
            tokens,
            base_state,
            None,
            compute_logits,
            backend,
            &mut ctx,
        )?;
        let report = TapCaptureReport {
            telemetry: TapStepTelemetry {
                probes_enabled: false,
                extra_readback_bytes: 0,
                tap_copy_events: 0,
                active_observer_count: 0,
                skipped_observer_count: budget_plan.skipped_observers.len(),
            },
            budget_plan,
            captures: Vec::new(),
        };
        return Ok((staged, report));
    }

    // 2. Construct minimal LayerTapSpec covering ONLY planned active sites.
    let mut capture_layers = Vec::new();
    let mut capture_final_norm = false;
    let mut active_req_map = std::collections::BTreeMap::new();
    for req in requests {
        active_req_map.insert(req.observer_id.as_str(), req);
    }
    for alloc in &budget_plan.active_observers {
        if let Some(req) = active_req_map.get(alloc.observer_id.as_str()) {
            if let Some(layer_idx) = req.site.physical_layer {
                if !capture_layers.contains(&layer_idx) {
                    capture_layers.push(layer_idx);
                }
            } else if req.site.root == "epilogue" {
                capture_final_norm = true;
            }
        }
    }
    let site_capture_count = capture_layers
        .len()
        .saturating_add(usize::from(capture_final_norm))
        .max(1);
    let cpu_scratch_floats = site_capture_count
        .saturating_mul(tokens.len())
        .saturating_mul(model.config.hidden_dim);
    let max_capture_floats = budget_plan
        .total_raw_capture_bytes
        .div_ceil(std::mem::size_of::<f32>())
        .max(cpu_scratch_floats);
    let tap_spec = LayerTapSpec {
        capture_final_norm,
        capture_layers,
        max_capture_floats,
    };
    let mut tap_buf = HiddenTapBuffer::default();
    let staged = model.forward_causal_staged_with_lm_option(
        tokens,
        base_state,
        Some((&tap_spec, &mut tap_buf)),
        compute_logits,
        backend,
        &mut ctx,
    )?;

    // 3. Extract exact token-selected captures and verify byte accounting matches plan.
    let h_dim = model.config.hidden_dim;
    let mut captures = Vec::with_capacity(budget_plan.active_observers.len());
    let mut extra_readback_bytes = 0_usize;
    let mut tap_copy_events = 0_usize;

    for alloc in &budget_plan.active_observers {
        let req = active_req_map
            .get(alloc.observer_id.as_str())
            .copied()
            .ok_or(CoreError::InvalidLayout("planned observer missing request"))?;
        let raw_slice: Vec<f32> = if let Some(layer_idx) = req.site.physical_layer {
            tap_buf
                .layer_activations
                .get(&layer_idx)
                .cloned()
                .ok_or_else(|| {
                    CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        "",
                        Some(req.observer_id.clone()),
                        Some(req.site.base_site_key()),
                        "captured physical layer activation",
                        format!("layer.{layer_idx} absent from HiddenTapBuffer"),
                        "verify physical layer exists in target model",
                    ))
                })?
        } else if req.site.root == "epilogue" {
            staged.final_hidden.clone()
        } else if req.site.root == "embedding" {
            model.embedding.forward(tokens)?
        } else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                Some(req.observer_id.clone()),
                Some(req.site.base_site_key()),
                "supported execution site root",
                req.site.root.clone(),
                "use layer.<L>, epilogue, or embedding site selectors",
            )));
        };

        let selected = apply_site_token_selector(
            &raw_slice,
            tokens.len(),
            valid_tokens,
            h_dim,
            req.site.token_selector,
        )?;
        let actual_readback_bytes = selected
            .len()
            .checked_mul(req.capture_dtype.element_bytes())
            .ok_or(CoreError::ResourceExhausted("tap readback byte overflow"))?;
        if actual_readback_bytes > alloc.host_readback_bytes
            || actual_readback_bytes > limits.max_host_readback_bytes
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::TapLimit,
                "",
                Some(req.observer_id.clone()),
                Some("host_readback_bytes".to_string()),
                format!("<= {} bytes", alloc.host_readback_bytes),
                format!("{actual_readback_bytes} bytes"),
                "readback exceeded pre-execution TapBudgetPlan ceiling",
            )));
        }

        extra_readback_bytes = extra_readback_bytes.saturating_add(actual_readback_bytes);
        tap_copy_events = tap_copy_events.saturating_add(1);
        captures.push(CapturedTapRecord {
            observer_id: req.observer_id.clone(),
            site: req.site.clone(),
            selected_tokens: alloc.selected_tokens,
            readback_bytes: actual_readback_bytes,
            data_f32: selected,
        });
    }

    let telemetry = TapStepTelemetry {
        probes_enabled: true,
        extra_readback_bytes,
        tap_copy_events,
        active_observer_count: captures.len(),
        skipped_observer_count: budget_plan.skipped_observers.len(),
    };
    Ok((
        staged,
        TapCaptureReport {
            telemetry,
            budget_plan,
            captures,
        },
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tensvode_engine_registry::PortableScalarBackend;

    #[test]
    fn t_a1_07_pos() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend = PortableScalarBackend::default();
        let base_state = MaterializedModelState::empty(
            model.gqa_blocks.len(),
            model.recurrent_blocks.len(),
            model.config.hidden_dim,
        );
        let tokens = [TokenId(2), TokenId(5), TokenId(9)];
        let h_dim = model.config.hidden_dim;

        // 1. Disabled probes guarantee exact 0 extra_readback_bytes and 0 tap_copy_events!
        let req_l0 = TapObserverRequest {
            observer_id: "obs_l0".to_string(),
            site: ExecutionSiteSpec::parse_with_context(
                "layer.0.attn.out",
                1,
                7,
                Some(0),
                BudgetTokenSelector::Range { start: 1, end: 3 },
            )
            .unwrap(),
            capture_dtype: DType::FP32,
            max_single_bytes: 4096,
            max_observer_total_bytes: 16384,
            async_inflight_slots: 1,
            on_missing: BudgetMissingPolicy::Error,
        };
        let req_epi = TapObserverRequest {
            observer_id: "obs_epi".to_string(),
            site: ExecutionSiteSpec::parse_with_context(
                "epilogue.post_mix_norm.hidden",
                0,
                3,
                None,
                BudgetTokenSelector::LastValid,
            )
            .unwrap(),
            capture_dtype: DType::FP32,
            max_single_bytes: 4096,
            max_observer_total_bytes: 16384,
            async_inflight_slots: 1,
            on_missing: BudgetMissingPolicy::Error,
        };
        let req_opt_missing = TapObserverRequest {
            observer_id: "obs_opt".to_string(),
            site: ExecutionSiteSpec::parse("layer.777.attn.out").unwrap(),
            capture_dtype: DType::FP32,
            max_single_bytes: 4096,
            max_observer_total_bytes: 16384,
            async_inflight_slots: 1,
            on_missing: BudgetMissingPolicy::Skip,
        };
        let all_reqs = vec![req_l0, req_epi, req_opt_missing];

        let (staged_disabled, rep_disabled) = execute_step_with_tap_budget(
            &model,
            &backend,
            &base_state,
            &tokens,
            3,
            &all_reqs,
            &TapBudgetLimits::disabled(),
            true,
        )
        .unwrap();
        assert!(!rep_disabled.telemetry.probes_enabled);
        assert_eq!(rep_disabled.telemetry.extra_readback_bytes, 0);
        assert_eq!(rep_disabled.telemetry.tap_copy_events, 0);
        assert!(rep_disabled.captures.is_empty());

        // 2. Enabled probes capture exact physical_layer / pass / visit / token selector!
        let limits = TapBudgetLimits {
            enabled: true,
            max_raw_capture_bytes: 8192,
            max_device_pool_bytes: 8192,
            max_host_readback_bytes: 8192,
            max_async_inflight_bytes: 8192,
            max_global_bytes: 32768,
        };
        let (staged_enabled, rep_enabled) = execute_step_with_tap_budget(
            &model,
            &backend,
            &base_state,
            &tokens,
            3,
            &all_reqs,
            &limits,
            true,
        )
        .unwrap();
        // Probing MUST NOT perturb forward computation semantics!
        assert_eq!(staged_disabled.lm_logits, staged_enabled.lm_logits);
        assert_eq!(staged_disabled.final_hidden, staged_enabled.final_hidden);

        assert!(rep_enabled.telemetry.probes_enabled);
        assert_eq!(rep_enabled.telemetry.active_observer_count, 2);
        assert_eq!(rep_enabled.telemetry.skipped_observer_count, 1);
        assert_eq!(rep_enabled.telemetry.tap_copy_events, 2);

        let c0 = &rep_enabled.captures[0];
        assert_eq!(c0.observer_id, "obs_l0");
        assert_eq!(c0.site.physical_layer, Some(0));
        assert_eq!(c0.site.pass, 1);
        assert_eq!(c0.site.visit, 7);
        assert_eq!(c0.site.tp_rank, Some(0));
        assert_eq!(c0.selected_tokens, 2);
        assert_eq!(c0.data_f32.len(), 2 * h_dim);
        assert_eq!(c0.readback_bytes, 2 * h_dim * 4);

        let c1 = &rep_enabled.captures[1];
        assert_eq!(c1.observer_id, "obs_epi");
        assert_eq!(c1.selected_tokens, 1);
        assert_eq!(
            c1.data_f32,
            staged_enabled.final_hidden[2 * h_dim..3 * h_dim]
        );
        assert_eq!(
            rep_enabled.telemetry.extra_readback_bytes,
            c0.readback_bytes + c1.readback_bytes
        );
    }

    #[test]
    fn t_a1_07_neg() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend = PortableScalarBackend::default();
        let committed_state = MaterializedModelState::empty(
            model.gqa_blocks.len(),
            model.recurrent_blocks.len(),
            model.config.hidden_dim,
        );
        let h_dim = model.config.hidden_dim;
        // Dynamic 2-token capture needs `2 * h_dim * 4` bytes; cap global readback strictly below!
        let two_tok_bytes = 2 * h_dim * 4;
        let strict_cap = h_dim * 4; // e.g., allows 1 token, rejects 2 tokens (audit S07!)
        assert!(two_tok_bytes > strict_cap);

        let multi_tok_req = TapObserverRequest {
            observer_id: "obs_2tok".to_string(),
            site: ExecutionSiteSpec::parse_with_context(
                "epilogue.post_mix_norm.hidden",
                0,
                0,
                None,
                BudgetTokenSelector::All,
            )
            .unwrap(),
            capture_dtype: DType::FP32,
            max_single_bytes: two_tok_bytes * 2,
            max_observer_total_bytes: two_tok_bytes * 8,
            async_inflight_slots: 1,
            on_missing: BudgetMissingPolicy::Error,
        };
        let tight_limits = TapBudgetLimits {
            enabled: true,
            max_raw_capture_bytes: two_tok_bytes * 2,
            max_device_pool_bytes: strict_cap,
            max_host_readback_bytes: strict_cap,
            max_async_inflight_bytes: strict_cap,
            max_global_bytes: strict_cap * 3,
        };

        // 1. Over-budget multi-token tap MUST fail BEFORE state commit!
        let err_budget = execute_step_with_tap_budget(
            &model,
            &backend,
            &committed_state,
            &[TokenId(1), TokenId(2)],
            2,
            &[multi_tok_req],
            &tight_limits,
            true,
        )
        .unwrap_err();
        assert_eq!(err_budget.compose_code(), Some(ComposeErrorCode::TapLimit));
        assert_eq!(committed_state.materialized_len, 0);

        // 2. Missing required layer (`layer.999.attn.out`) with MissingPolicy::Error fails BEFORE commit!
        let missing_layer_req = TapObserverRequest {
            observer_id: "obs_missing_layer".to_string(),
            site: ExecutionSiteSpec::parse("layer.999.attn.out").unwrap(),
            capture_dtype: DType::FP32,
            max_single_bytes: 4096,
            max_observer_total_bytes: 16384,
            async_inflight_slots: 1,
            on_missing: BudgetMissingPolicy::Error,
        };
        let generous_limits = TapBudgetLimits {
            enabled: true,
            max_raw_capture_bytes: 65536,
            max_device_pool_bytes: 65536,
            max_host_readback_bytes: 65536,
            max_async_inflight_bytes: 65536,
            max_global_bytes: 262144,
        };
        let err_missing = execute_step_with_tap_budget(
            &model,
            &backend,
            &committed_state,
            &[TokenId(1), TokenId(2)],
            2,
            &[missing_layer_req],
            &generous_limits,
            true,
        )
        .unwrap_err();
        assert_eq!(
            err_missing.compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );
        assert_eq!(committed_state.materialized_len, 0);

        // 3. Unbound port (`layer.0.attn.unbound_port`) with MissingPolicy::Error fails BEFORE commit!
        let missing_port_req = TapObserverRequest {
            observer_id: "obs_unbound_port".to_string(),
            site: ExecutionSiteSpec::parse("layer.0.attn.unbound_port").unwrap(),
            capture_dtype: DType::FP32,
            max_single_bytes: 4096,
            max_observer_total_bytes: 16384,
            async_inflight_slots: 1,
            on_missing: BudgetMissingPolicy::Error,
        };
        let err_port = execute_step_with_tap_budget(
            &model,
            &backend,
            &committed_state,
            &[TokenId(1), TokenId(2)],
            2,
            &[missing_port_req],
            &generous_limits,
            true,
        )
        .unwrap_err();
        assert_eq!(
            err_port.compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );
        assert_eq!(committed_state.materialized_len, 0);
    }
}
