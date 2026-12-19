//! Real HTTP/SSE service & concurrency regression evaluator (`U25`, `service.json`).
//!
//! Separately reports first-chunk TTFT, final-chunk latency, `stream_tps` (`None` whenever output
//! contains `< 2` streamed token chunks!), success rate, dual-denominator goodput, cancelled and
//! missing stress requests, and per-request `plan_generation` continuity across hot-swap rollbacks.

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

/// One observed client-side HTTP/SSE serving request (`U25`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ServiceRequestObservation {
    pub request_id: String,
    pub plan_generation: u64,
    pub succeeded: bool,
    pub cancelled: bool,
    pub met_slo: bool,
    pub streamed_chunks: usize,
    pub visible_tokens: usize,
    pub ttft_ms: Option<f64>,
    pub total_latency_ms: Option<f64>,
}

/// Aggregated HTTP/SSE service regression summary (`U25`, `service.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ServiceRegressionSummary {
    pub expected_requests: usize,
    pub observed_requests: usize,
    pub missing_requests: usize,
    pub succeeded_requests: usize,
    pub cancelled_requests: usize,
    pub failed_requests: usize,
    pub success_rate: f64,
    pub achieved_slo_goodput_rps: f64,
    pub offered_slo_compliance_ratio: f64,
    pub p50_ttft_ms: Option<f64>,
    pub p95_total_ms: Option<f64>,
    pub mean_stream_tps: Option<f64>,
    pub short_output_empty_stream_tps_count: usize,
    pub observed_plan_generations: Vec<u64>,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    Some(sorted[idx])
}

/// Evaluates client-side HTTP/SSE observations strictly preserving short-output `stream_tps = None`
/// and missing-request accounting (`U25`).
pub fn evaluate_service_regression(
    expected_requests: usize,
    window_seconds: f64,
    observations: &[ServiceRequestObservation],
) -> CoreResult<ServiceRegressionSummary> {
    if expected_requests == 0 || !window_seconds.is_finite() || window_seconds <= 0.0 {
        return Err(CoreError::Config(
            "expected_requests must be > 0 and window_seconds finite > 0",
        ));
    }
    let observed_requests = observations.len();
    let missing_requests = expected_requests.saturating_sub(observed_requests);
    let mut succeeded_requests = 0_usize;
    let mut cancelled_requests = 0_usize;
    let mut failed_requests = 0_usize;
    let mut met_slo_count = 0_usize;
    let mut ttfts = Vec::new();
    let mut totals = Vec::new();
    let mut stream_tps_vals = Vec::new();
    let mut short_empty = 0_usize;
    let mut gens = Vec::new();

    for obs in observations {
        gens.push(obs.plan_generation);
        if obs.cancelled {
            cancelled_requests += 1;
        } else if obs.succeeded {
            succeeded_requests += 1;
            if obs.met_slo {
                met_slo_count += 1;
            }
            if let Some(t) = obs.ttft_ms
                && t.is_finite()
                && t >= 0.0
            {
                ttfts.push(t);
            }
            if let Some(tot) = obs.total_latency_ms
                && tot.is_finite()
                && tot >= 0.0
            {
                totals.push(tot);
            }
            // Spec U25: outputs with < 2 streamed chunks record `None` for `stream_tps`.
            if obs.streamed_chunks < 2 {
                short_empty += 1;
            } else if let (Some(ttft), Some(tot)) = (obs.ttft_ms, obs.total_latency_ms) {
                let tail_s = (tot - ttft) / 1000.0;
                if tail_s > 0.0 && obs.visible_tokens >= 2 {
                    stream_tps_vals.push((obs.visible_tokens - 1) as f64 / tail_s);
                } else {
                    short_empty += 1;
                }
            }
        } else {
            failed_requests += 1;
        }
    }

    ttfts.sort_by(f64::total_cmp);
    totals.sort_by(f64::total_cmp);
    gens.sort_unstable();
    gens.dedup();

    let mean_stream_tps = if stream_tps_vals.is_empty() {
        None
    } else {
        Some(stream_tps_vals.iter().sum::<f64>() / (stream_tps_vals.len() as f64))
    };

    Ok(ServiceRegressionSummary {
        expected_requests,
        observed_requests,
        missing_requests,
        succeeded_requests,
        cancelled_requests,
        failed_requests,
        success_rate: succeeded_requests as f64 / expected_requests as f64,
        achieved_slo_goodput_rps: met_slo_count as f64 / window_seconds,
        offered_slo_compliance_ratio: met_slo_count as f64 / expected_requests as f64,
        p50_ttft_ms: percentile_sorted(&ttfts, 0.50),
        p95_total_ms: percentile_sorted(&totals, 0.95),
        mean_stream_tps,
        short_output_empty_stream_tps_count: short_empty,
        observed_plan_generations: gens,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u25_tracks_short_output_none_missing_requests_cancel_and_plan_generation_rollback() {
        let obs = vec![
            // Short 1-chunk output -> counted as empty stream_tps, NOT invented!
            ServiceRequestObservation {
                request_id: "r1".into(),
                plan_generation: 2,
                succeeded: true,
                cancelled: false,
                met_slo: true,
                streamed_chunks: 1,
                visible_tokens: 1,
                ttft_ms: Some(12.0),
                total_latency_ms: Some(12.0),
            },
            // Cancelled request
            ServiceRequestObservation {
                request_id: "r2".into(),
                plan_generation: 2,
                succeeded: false,
                cancelled: true,
                met_slo: false,
                streamed_chunks: 0,
                visible_tokens: 0,
                ttft_ms: None,
                total_latency_ms: None,
            },
            // Post-rollback request pinned to monotonic generation 3
            ServiceRequestObservation {
                request_id: "r3".into(),
                plan_generation: 3,
                succeeded: true,
                cancelled: false,
                met_slo: true,
                streamed_chunks: 10,
                visible_tokens: 10,
                ttft_ms: Some(15.0),
                total_latency_ms: Some(105.0),
            },
        ];

        // Expected 5 stress requests, only 3 observed -> 2 missing requests explicitly reported!
        let rep = evaluate_service_regression(5, 2.0, &obs).unwrap();
        assert_eq!(rep.missing_requests, 2);
        assert_eq!(rep.cancelled_requests, 1);
        assert_eq!(rep.short_output_empty_stream_tps_count, 1);
        assert_eq!(rep.observed_plan_generations, vec![2, 3]);
        assert!((rep.mean_stream_tps.unwrap() - 100.0).abs() < 1e-6);

        // If ALL outputs have < 2 chunks, mean_stream_tps MUST be None.
        let short_only = evaluate_service_regression(1, 1.0, &obs[..1]).unwrap();
        assert!(short_only.mean_stream_tps.is_none());
    }
}
