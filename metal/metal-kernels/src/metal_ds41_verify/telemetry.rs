//! Observed Metal execution telemetry (`U11`, `metal-observed.json`).
//!
//! Records completed command-buffer durations, active pipeline type, executed layers vs full model
//! layers, and any host MoE fallback layers so disabling any pipeline is immediately pinpointed
//! and partial executions can NEVER masquerade as full-model measurements.

use std::collections::BTreeSet;
use tensvode_core_error::{CoreError, CoreResult};

/// Active Metal execution path observed for a layer (`U11`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalPipeKind {
    VerifyPipe,
    LegacyPipe,
    HostMoEFallback,
    CpuReference,
    Unknown,
}

/// Per-layer observed Metal execution telemetry from completed command buffers (`U11`).
#[derive(Clone, Debug, PartialEq)]
pub struct MetalLayerExecutionRecord {
    pub layer_idx: usize,
    pub pipe_kind: MetalPipeKind,
    pub command_buffers_completed: u64,
    pub gpu_duration_ms: Option<f64>,
    pub host_moe_fallback_count: u64,
    pub metal4_nax_active: bool,
}

/// Aggregated Metal execution summary (`U11`).
#[derive(Clone, Debug, PartialEq)]
pub struct MetalObservedExecutionReport {
    pub model_total_layers: usize,
    pub executed_layers: usize,
    pub is_full_model: bool,
    pub total_cmd_buffers_completed: u64,
    pub total_gpu_duration_ms: f64,
    pub host_moe_fallback_total: u64,
    pub fallback_layers: Vec<(usize, MetalPipeKind)>,
    pub records: Vec<MetalLayerExecutionRecord>,
}

/// Summarizes observed per-layer Metal execution records, strictly separating full-model runs
/// from partial executions and surfacing any disabled/fallback layer (`U11`).
pub fn summarize_metal_observed(
    model_total_layers: usize,
    records: Vec<MetalLayerExecutionRecord>,
) -> CoreResult<MetalObservedExecutionReport> {
    if model_total_layers == 0 {
        return Err(CoreError::Config("model_total_layers must be > 0"));
    }
    let mut seen_layers = BTreeSet::new();
    let mut total_cmd_buffers_completed = 0_u64;
    let mut total_gpu_duration_ms = 0.0_f64;
    let mut host_moe_fallback_total = 0_u64;
    let mut fallback_layers = Vec::new();

    for rec in &records {
        if rec.layer_idx >= model_total_layers {
            return Err(CoreError::InvalidLayout(
                "MetalLayerExecutionRecord layer_idx >= model_total_layers",
            ));
        }
        seen_layers.insert(rec.layer_idx);
        total_cmd_buffers_completed =
            total_cmd_buffers_completed.saturating_add(rec.command_buffers_completed);
        host_moe_fallback_total =
            host_moe_fallback_total.saturating_add(rec.host_moe_fallback_count);
        if let Some(ms) = rec.gpu_duration_ms {
            if !ms.is_finite() || ms < 0.0 {
                return Err(CoreError::NumericalFault(
                    "Metal completed command buffer duration must be finite and >= 0",
                ));
            }
            total_gpu_duration_ms += ms;
        }
        if matches!(
            rec.pipe_kind,
            MetalPipeKind::HostMoEFallback | MetalPipeKind::CpuReference | MetalPipeKind::Unknown
        ) || rec.host_moe_fallback_count > 0
            || rec.command_buffers_completed == 0
        {
            fallback_layers.push((rec.layer_idx, rec.pipe_kind));
        }
    }

    let executed_layers = seen_layers.len();
    let is_full_model = executed_layers == model_total_layers
        && fallback_layers.is_empty()
        && total_cmd_buffers_completed > 0;

    Ok(MetalObservedExecutionReport {
        model_total_layers,
        executed_layers,
        is_full_model,
        total_cmd_buffers_completed,
        total_gpu_duration_ms,
        host_moe_fallback_total,
        fallback_layers,
        records,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u11_pinpoints_disabled_pipeline_layer_and_never_labels_partial_run_full_model() {
        // 1. Full 4-layer VerifyPipe run -> is_full_model = true.
        let full: Vec<_> = (0..4)
            .map(|l| MetalLayerExecutionRecord {
                layer_idx: l,
                pipe_kind: MetalPipeKind::VerifyPipe,
                command_buffers_completed: 2,
                gpu_duration_ms: Some(0.35),
                host_moe_fallback_count: 0,
                metal4_nax_active: true,
            })
            .collect();
        let rep_full = summarize_metal_observed(4, full).unwrap();
        assert!(rep_full.is_full_model);
        assert!(rep_full.fallback_layers.is_empty());
        assert_eq!(rep_full.total_cmd_buffers_completed, 8);

        // 2. Deliberately disable GPU MoE pipe on layer 2 -> pinpoints (2, HostMoEFallback).
        let mut with_fb = rep_full.records.clone();
        with_fb[2].pipe_kind = MetalPipeKind::HostMoEFallback;
        with_fb[2].host_moe_fallback_count = 1;
        let rep_fb = summarize_metal_observed(4, with_fb).unwrap();
        assert!(!rep_fb.is_full_model);
        assert_eq!(
            rep_fb.fallback_layers,
            vec![(2, MetalPipeKind::HostMoEFallback)]
        );

        // 3. Partial 8-of-61 execution NEVER claims is_full_model.
        let partial: Vec<_> = (0..8)
            .map(|l| MetalLayerExecutionRecord {
                layer_idx: l,
                pipe_kind: MetalPipeKind::VerifyPipe,
                command_buffers_completed: 1,
                gpu_duration_ms: Some(0.4),
                host_moe_fallback_count: 0,
                metal4_nax_active: false,
            })
            .collect();
        let rep_partial = summarize_metal_observed(61, partial).unwrap();
        assert!(!rep_partial.is_full_model);
        assert_eq!(rep_partial.executed_layers, 8);
        assert_eq!(rep_partial.model_total_layers, 61);
    }
}
