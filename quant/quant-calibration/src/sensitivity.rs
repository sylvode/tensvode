//! End-to-end cross-layer perturbation sensitivity collection (`DS.6` item 4, `Q76`).
//!
//! Computes true end-to-end FP64 KL sensitivity per layer/rate candidate and demonstrates
//! natural emergence of higher edge-layer (`L00/01` and final two layers e.g. `L38/39`)
//! bitrate allocation strictly from measured end-to-end KL without hardcoding external byte ratios.

use crate::stats::stats_score_layer_perturbation;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

/// Canonical `TVQ1:` domain tag for end-to-end sensitivity reports.
pub const SENSITIVITY_REPORT_DOMAIN: &str = "end_to_end_layer_sensitivity";

/// Measured candidate rate point for a single layer (`0.5..=4.5 bpw`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RateCandidateEval {
    /// Nominal rate scaled by 100 (`50, 100, 150, ..., 450`).
    pub rate_bpw_x100: u32,
    /// Exact storage footprint in bytes for this layer at this rate.
    pub payload_bytes: u64,
    /// Local Hessian-weighted reconstruction distortion (`tr((W-Q) H (W-Q)^T)` or local MSE).
    pub local_mse: f64,
    /// End-to-end model logits `[num_positions, vocab_size]` when only this layer uses this rate.
    pub end_to_end_logits: Vec<f32>,
}

/// All candidate rate evaluations for one transformer layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerSensitivityInput {
    pub layer_idx: u32,
    pub candidates: Vec<RateCandidateEval>,
}

/// Selected rate and measured end-to-end vs local sensitivity for one layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerRateAllocation {
    pub layer_idx: u32,
    pub selected_rate_bpw_x100: u32,
    pub selected_bytes: u64,
    pub end_to_end_kl: f64,
    pub local_mse: f64,
    /// Measured amplification factor `end_to_end_kl / max(local_mse, 1e-12)`.
    pub sensitivity_amplification: f64,
}

/// Report contrasting end-to-end KL sensitivity allocation against local-MSE-only ablation (`E02`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EndToEndSensitivityReport {
    pub total_byte_budget: u64,
    pub end_to_end_used_bytes: u64,
    pub local_only_used_bytes: u64,
    pub end_to_end_allocations: Vec<LayerRateAllocation>,
    pub local_only_allocations: Vec<LayerRateAllocation>,
    /// Mean allocated `bpw_x100` across edge layers (first 2 and last 2 layers) under end-to-end KL.
    pub edge_mean_bpw_x100: f64,
    /// Mean allocated `bpw_x100` across interior layers under end-to-end KL.
    pub middle_mean_bpw_x100: f64,
    pub report_digest: Digest,
}

#[derive(Clone, Debug)]
struct ScoredCandidate {
    rate_bpw_x100: u32,
    payload_bytes: u64,
    local_mse: f64,
    end_to_end_kl: f64,
}

/// Evaluates every layer's candidates against `baseline_logits` using exact FP64 KL
/// (`stats_score_layer_perturbation`) and solves deterministic greedy marginal-slope allocation
/// under `total_byte_budget` — with ZERO hardcoded layer-index multipliers or external byte ratios.
pub fn collect_end_to_end_layer_sensitivity(
    baseline_logits: &[f32],
    vocab_size: usize,
    layers: &[LayerSensitivityInput],
    total_byte_budget: u64,
    cancel: &CancelToken,
) -> CoreResult<EndToEndSensitivityReport> {
    cancel.check("collect_end_to_end_layer_sensitivity")?;
    if layers.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "collect_end_to_end_layer_sensitivity",
            "layers must be non-empty",
        ));
    }

    let mut seen_layers = BTreeSet::new();
    let mut scored_layers: Vec<(u32, Vec<ScoredCandidate>)> = Vec::with_capacity(layers.len());

    for layer in layers {
        cancel.check("collect_end_to_end_layer_sensitivity")?;
        if !seen_layers.insert(layer.layer_idx) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "collect_end_to_end_layer_sensitivity",
                format!(
                    "duplicate layer_idx {} in sensitivity inputs",
                    layer.layer_idx
                ),
            ));
        }
        if layer.candidates.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "collect_end_to_end_layer_sensitivity",
                format!("layer {} has empty candidate list", layer.layer_idx),
            ));
        }
        let mut cands = Vec::with_capacity(layer.candidates.len());
        for cand in &layer.candidates {
            if !cand.local_mse.is_finite() || cand.local_mse < 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "collect_end_to_end_layer_sensitivity",
                    format!(
                        "layer {} candidate rate {} has invalid local_mse {}",
                        layer.layer_idx, cand.rate_bpw_x100, cand.local_mse
                    ),
                ));
            }
            let score = stats_score_layer_perturbation(
                baseline_logits,
                &cand.end_to_end_logits,
                vocab_size,
            )?;
            cands.push(ScoredCandidate {
                rate_bpw_x100: cand.rate_bpw_x100,
                payload_bytes: cand.payload_bytes,
                local_mse: cand.local_mse,
                end_to_end_kl: score.kl_div,
            });
        }
        cands.sort_by_key(|c| (c.payload_bytes, c.rate_bpw_x100));
        scored_layers.push((layer.layer_idx, cands));
    }
    scored_layers.sort_by_key(|(layer_idx, _)| *layer_idx);

    let (end_to_end_allocations, end_to_end_used_bytes) =
        allocate_by_marginal_slope(&scored_layers, total_byte_budget, true)?;
    let (local_only_allocations, local_only_used_bytes) =
        allocate_by_marginal_slope(&scored_layers, total_byte_budget, false)?;

    let (edge_mean_bpw_x100, middle_mean_bpw_x100) =
        summarize_edge_vs_middle_bpw(&end_to_end_allocations);

    let mut enc = CanonicalEncoder::new();
    enc.write_u64(total_byte_budget);
    enc.write_u64(end_to_end_used_bytes);
    enc.write_u64(local_only_used_bytes);
    enc.write_u64(end_to_end_allocations.len() as u64);
    for a in &end_to_end_allocations {
        enc.write_u32(a.layer_idx);
        enc.write_u32(a.selected_rate_bpw_x100);
        enc.write_u64(a.selected_bytes);
        enc.write_finite_f64(a.end_to_end_kl)?;
        enc.write_finite_f64(a.local_mse)?;
    }
    let report_digest = enc.finish_domain(SENSITIVITY_REPORT_DOMAIN);

    Ok(EndToEndSensitivityReport {
        total_byte_budget,
        end_to_end_used_bytes,
        local_only_used_bytes,
        end_to_end_allocations,
        local_only_allocations,
        edge_mean_bpw_x100,
        middle_mean_bpw_x100,
        report_digest,
    })
}

fn allocate_by_marginal_slope(
    layers: &[(u32, Vec<ScoredCandidate>)],
    total_byte_budget: u64,
    use_end_to_end_kl: bool,
) -> CoreResult<(Vec<LayerRateAllocation>, u64)> {
    let mut chosen: Vec<usize> = vec![0; layers.len()];
    let mut used_bytes = 0_u64;
    for (_, cands) in layers {
        used_bytes = used_bytes
            .checked_add(cands[0].payload_bytes)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "collect_end_to_end_layer_sensitivity",
                    "byte budget sum overflow",
                )
            })?;
    }
    if used_bytes > total_byte_budget {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "collect_end_to_end_layer_sensitivity",
            format!("minimum layer byte footprint {used_bytes} exceeds budget {total_byte_budget}"),
        ));
    }

    let metric = |c: &ScoredCandidate| -> f64 {
        if use_end_to_end_kl {
            c.end_to_end_kl
        } else {
            c.local_mse
        }
    };

    // Deterministic greedy marginal-reduction-per-byte upgrades across all layers symmetrically.
    loop {
        let mut best_upgrade: Option<(usize, usize, f64, u64)> = None;
        for (l_pos, (_, cands)) in layers.iter().enumerate() {
            let cur_idx = chosen[l_pos];
            let cur = &cands[cur_idx];
            let cur_loss = metric(cur);
            for (next_idx, cand) in cands.iter().enumerate().skip(cur_idx + 1) {
                let delta_bytes = cand.payload_bytes.saturating_sub(cur.payload_bytes);
                let Some(next_total) = used_bytes.checked_add(delta_bytes) else {
                    continue;
                };
                if next_total > total_byte_budget {
                    continue;
                }
                let delta_loss = cur_loss - metric(cand);
                if delta_loss <= 0.0 {
                    continue;
                }
                let slope = if delta_bytes == 0 {
                    f64::INFINITY
                } else {
                    delta_loss / (delta_bytes as f64)
                };
                let replace = match best_upgrade {
                    None => true,
                    Some((b_l, b_n, b_slope, _)) => {
                        slope > b_slope || (slope == b_slope && (l_pos, next_idx) < (b_l, b_n))
                    }
                };
                if replace {
                    best_upgrade = Some((l_pos, next_idx, slope, delta_bytes));
                }
            }
        }
        let Some((l_pos, next_idx, _, delta_bytes)) = best_upgrade else {
            break;
        };
        chosen[l_pos] = next_idx;
        used_bytes += delta_bytes;
    }

    let mut out = Vec::with_capacity(layers.len());
    for (l_pos, (layer_idx, cands)) in layers.iter().enumerate() {
        let c = &cands[chosen[l_pos]];
        let amp = c.end_to_end_kl / c.local_mse.max(1e-12);
        out.push(LayerRateAllocation {
            layer_idx: *layer_idx,
            selected_rate_bpw_x100: c.rate_bpw_x100,
            selected_bytes: c.payload_bytes,
            end_to_end_kl: c.end_to_end_kl,
            local_mse: c.local_mse,
            sensitivity_amplification: amp,
        });
    }
    Ok((out, used_bytes))
}

fn summarize_edge_vs_middle_bpw(allocs: &[LayerRateAllocation]) -> (f64, f64) {
    let n = allocs.len();
    if n <= 4 {
        let mean = allocs
            .iter()
            .map(|a| f64::from(a.selected_rate_bpw_x100))
            .sum::<f64>()
            / (n.max(1) as f64);
        return (mean, mean);
    }
    let mut edge_sum = 0.0_f64;
    let mut edge_cnt = 0_usize;
    let mut mid_sum = 0.0_f64;
    let mut mid_cnt = 0_usize;
    for (idx, a) in allocs.iter().enumerate() {
        if idx < 2 || idx >= n - 2 {
            edge_sum += f64::from(a.selected_rate_bpw_x100);
            edge_cnt += 1;
        } else {
            mid_sum += f64::from(a.selected_rate_bpw_x100);
            mid_cnt += 1;
        }
    }
    (edge_sum / (edge_cnt as f64), mid_sum / (mid_cnt as f64))
}
