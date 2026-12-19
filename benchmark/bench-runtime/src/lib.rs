//! `tensvode-bench-runtime` — Dual-denominator SLO Goodput (`Achieved SLO Goodput req/s` &
//! `Max SLO-Compliant Offered Load req/s`), end-to-end speculative wall-clock speedup ratio,
//! and cancel-to-page-reclaim latency percentile evaluator.

use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_runtime_cancel::CancellationToken;
use tensvode_runtime_metrics::{DualGoodputSnapshot, RuntimeMetrics};

pub mod metal_ds41_ab;
pub mod paired;
pub mod service_regression;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SloCapacityEvaluation {
    pub window_seconds: f64,
    pub offered_req_per_sec: f64,
    pub admitted_req_per_sec: f64,
    pub completed_req_per_sec: f64,
    pub achieved_slo_goodput_rps: f64,
    pub offered_slo_compliance_ratio: f64,
    pub meets_capacity_slo_target: bool,
}

#[must_use]
pub fn simulate_overload_dual_goodput(
    submitted: u64,
    admitted: u64,
    met_slo: u64,
) -> DualGoodputSnapshot {
    let m = RuntimeMetrics::new();
    for _ in 0..submitted {
        m.record_submitted();
    }
    for _ in 0..admitted {
        m.record_admitted();
    }
    for _ in 0..submitted.saturating_sub(admitted) {
        m.record_rejected_overload();
    }
    for i in 0..admitted {
        m.record_completion(1000, 200, i < met_slo);
    }
    m.snapshot_goodput()
}

/// Computes `Achieved SLO Goodput (req/s)` and verifies whether the full `offered` load (counting
/// admission rejections, timeouts, and cancellations in the denominator) meets `min_offered_slo_ratio`.
#[must_use]
pub fn evaluate_slo_goodput_window(
    window_seconds: f64,
    offered: u64,
    admitted: u64,
    completed_ok: u64,
    slo_compliant_completed: u64,
    min_offered_slo_ratio: f64,
) -> SloCapacityEvaluation {
    let sec = window_seconds.max(1e-6);
    let compliant = slo_compliant_completed
        .min(completed_ok)
        .min(admitted)
        .min(offered);
    let ratio = if offered == 0 {
        1.0
    } else {
        (compliant as f64) / (offered as f64)
    };
    SloCapacityEvaluation {
        window_seconds: sec,
        offered_req_per_sec: (offered as f64) / sec,
        admitted_req_per_sec: (admitted as f64) / sec,
        completed_req_per_sec: (completed_ok as f64) / sec,
        achieved_slo_goodput_rps: (compliant as f64) / sec,
        offered_slo_compliance_ratio: ratio,
        meets_capacity_slo_target: ratio >= min_offered_slo_ratio,
    }
}

/// Finds the maximum offered load (req/s) across a stepped load sweep where full-offered SLO compliance holds.
#[must_use]
pub fn find_max_slo_compliant_offered_load(sweep: &[SloCapacityEvaluation]) -> f64 {
    sweep
        .iter()
        .filter(|e| e.meets_capacity_slo_target)
        .map(|e| e.offered_req_per_sec)
        .fold(0.0_f64, f64::max)
}

/// Computes true end-to-end speculative wall-clock speedup (`baseline_ar_wall_us / speculative_full_wall_us`).
#[must_use]
pub fn compute_end_to_end_speculative_speedup(
    baseline_ar_wall_us: u64,
    speculative_full_wall_us: u64,
) -> f64 {
    if speculative_full_wall_us == 0 {
        return 0.0;
    }
    (baseline_ar_wall_us as f64) / (speculative_full_wall_us as f64)
}

/// Summarizes cancel/TCP-disconnect to zeroized-page-reclaim latency percentiles in microseconds.
#[must_use]
pub fn summarize_cancel_reclaim_latencies(tokens: &[CancellationToken]) -> LatencySummaryUs {
    let us_samples: Vec<u64> = tokens
        .iter()
        .filter_map(CancellationToken::cancel_to_reclaim_latency_ns)
        .map(|ns| (ns / 1_000).max(1))
        .collect();
    summarize_latencies_us(&us_samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_denominator_goodput_exposes_overload_rejections_instead_of_hiding_them() {
        let snap = simulate_overload_dual_goodput(100, 20, 20);
        assert!((snap.admitted_slo_ratio - 1.0).abs() < 1e-12);
        assert!((snap.system_goodput_ratio - 0.20).abs() < 1e-12);
        assert_eq!(snap.rejected_overload, 80);

        let w_ok = evaluate_slo_goodput_window(10.0, 500, 500, 500, 496, 0.99);
        let w_over = evaluate_slo_goodput_window(10.0, 1000, 550, 550, 550, 0.99);
        assert!(w_ok.meets_capacity_slo_target);
        assert!(!w_over.meets_capacity_slo_target);
        assert!((find_max_slo_compliant_offered_load(&[w_ok, w_over]) - 50.0).abs() < 1e-6);

        let t = CancellationToken::new();
        t.cancel(10_000);
        t.mark_resources_reclaimed(95_000);
        let lat = summarize_cancel_reclaim_latencies(&[t]);
        assert_eq!(lat.samples, 1);
        assert!((lat.p50_us - 85.0).abs() < 1e-6);
    }
}
