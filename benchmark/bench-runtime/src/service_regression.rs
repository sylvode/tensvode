//! Real HTTP/SSE service & concurrency regression evaluator (`U25` / `D22A`, `service.json`).
//!
//! Enforces preregistered logical request manifests, unique terminal settlement per logical
//! `request_id` (rejecting unknown IDs and duplicate terminal observations instead of clamping
//! ratios), retains missing requests in the denominator, and delegates visible stream throughput
//! strictly to `tensvode_bench_core::trial::compute_stream_tps` (`None` on single-batch outputs).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use tensvode_bench_core::trial::compute_stream_tps;
use tensvode_core_error::{CoreError, CoreResult};

/// Preregistered logical request manifest required for authoritative `D22` settlement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreregisteredRequestManifest {
    pub manifest_id: String,
    pub expected_request_ids: Vec<String>,
}

impl PreregisteredRequestManifest {
    /// Validates that the manifest ID is non-empty and all expected logical request IDs are unique.
    pub fn validate(&self) -> CoreResult<BTreeSet<String>> {
        if self.manifest_id.trim().is_empty() || self.expected_request_ids.is_empty() {
            return Err(CoreError::Config(
                "PreregisteredRequestManifest requires non-empty manifest_id and expected_request_ids",
            ));
        }
        let mut set = BTreeSet::new();
        for id in &self.expected_request_ids {
            if id.trim().is_empty() || !set.insert(id.clone()) {
                return Err(CoreError::Config(
                    "PreregisteredRequestManifest contains empty or duplicate request_id",
                ));
            }
        }
        Ok(set)
    }
}

/// One observed client-side HTTP/SSE serving request (`U25` / `D22A`).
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
    /// Retry attempt index (`0` = initial attempt).
    #[serde(default)]
    pub retry_attempt: u32,
    /// Client timestamp (ms) of the first visible token batch (`D22A`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_visible_ms: Option<f64>,
    /// Cumulative visible token count at `first_visible_ms` (`D22A`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_visible_cum_tokens: Option<u64>,
    /// Client timestamp (ms) of the final visible token batch (`D22A`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_visible_ms: Option<f64>,
    /// Cumulative visible token count at `last_visible_ms` (`D22A`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_visible_cum_tokens: Option<u64>,
}

/// Aggregated HTTP/SSE service regression summary (`U25` / `D22A`, `service.json`).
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
    /// Number of legacy observations lacking v2 first/last cumulative event counts (historical display only).
    #[serde(default)]
    pub legacy_event_fallback_count: usize,
    /// Explicit rule version tagging whether settlement used a preregistered manifest.
    #[serde(default)]
    pub settlement_rule_version: String,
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

/// Evaluates client-side HTTP/SSE observations strictly against a [`PreregisteredRequestManifest`] (`D22A`).
///
/// Rejects unknown `request_id`s and duplicate terminal observations, keeps missing manifest IDs
/// in the denominator, and computes visible throughput via `bench-core::trial::compute_stream_tps`.
pub fn evaluate_service_regression_with_manifest(
    manifest: &PreregisteredRequestManifest,
    window_seconds: f64,
    observations: &[ServiceRequestObservation],
) -> CoreResult<ServiceRegressionSummary> {
    let expected_ids = manifest.validate()?;
    evaluate_inner(
        expected_ids.len(),
        Some(&expected_ids),
        window_seconds,
        observations,
        "d22.manifest_unique.v1",
    )
}

/// Evaluates client-side HTTP/SSE observations strictly rejecting duplicate logical `request_id`s
/// and preserving short-output `stream_tps = None` and missing-request accounting (`U25` / `D22A`).
pub fn evaluate_service_regression(
    expected_requests: usize,
    window_seconds: f64,
    observations: &[ServiceRequestObservation],
) -> CoreResult<ServiceRegressionSummary> {
    evaluate_inner(
        expected_requests,
        None,
        window_seconds,
        observations,
        "d22.legacy_count_unique_id.v1",
    )
}

fn evaluate_inner(
    expected_requests: usize,
    expected_id_set: Option<&BTreeSet<String>>,
    window_seconds: f64,
    observations: &[ServiceRequestObservation],
    rule_version: &str,
) -> CoreResult<ServiceRegressionSummary> {
    if expected_requests == 0 || !window_seconds.is_finite() || window_seconds <= 0.0 {
        return Err(CoreError::Config(
            "expected_requests must be > 0 and window_seconds finite > 0",
        ));
    }

    let mut seen_ids: BTreeSet<String> = BTreeSet::new();
    let mut succeeded_requests = 0_usize;
    let mut cancelled_requests = 0_usize;
    let mut failed_requests = 0_usize;
    let mut met_slo_count = 0_usize;
    let mut ttfts = Vec::new();
    let mut totals = Vec::new();
    let mut stream_tps_vals = Vec::new();
    let mut short_empty = 0_usize;
    let mut legacy_fallback_count = 0_usize;
    let mut gens = Vec::new();

    for obs in observations {
        if obs.request_id.trim().is_empty() {
            return Err(CoreError::Config(
                "ServiceRequestObservation requires non-empty request_id",
            ));
        }
        if let Some(expected_set) = expected_id_set {
            if !expected_set.contains(&obs.request_id) {
                return Err(CoreError::Config(
                    "unknown request_id not present in preregistered manifest",
                ));
            }
        }
        if !seen_ids.insert(obs.request_id.clone()) {
            return Err(CoreError::Config(
                "duplicate terminal observation for logical request_id",
            ));
        }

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
            if obs.streamed_chunks < 2 {
                short_empty += 1;
            } else if let (Some(f_ms), Some(l_ms), Some(f_tok), Some(l_tok)) = (
                obs.first_visible_ms,
                obs.last_visible_ms,
                obs.first_visible_cum_tokens,
                obs.last_visible_cum_tokens,
            ) {
                // Authoritative D22A event-difference throughput via bench-core::compute_stream_tps.
                match compute_stream_tps(f_ms, l_ms, f_tok, l_tok)? {
                    Some(tps) => stream_tps_vals.push(tps),
                    None => short_empty += 1,
                }
            } else if let (Some(ttft), Some(tot)) = (obs.ttft_ms, obs.total_latency_ms) {
                // Historical compatibility path for legacy records lacking first_visible_cum_tokens.
                legacy_fallback_count += 1;
                if obs.visible_tokens >= 2 {
                    match compute_stream_tps(ttft, tot, 1, obs.visible_tokens as u64)? {
                        Some(tps) => stream_tps_vals.push(tps),
                        None => short_empty += 1,
                    }
                } else {
                    short_empty += 1;
                }
            } else {
                short_empty += 1;
            }
        } else {
            failed_requests += 1;
        }
    }

    let observed_requests = seen_ids.len();
    if observed_requests > expected_requests {
        return Err(CoreError::Config(
            "observed unique requests exceeded expected_requests denominator",
        ));
    }
    let missing_requests = expected_requests - observed_requests;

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
        legacy_event_fallback_count: legacy_fallback_count,
        settlement_rule_version: rule_version.to_string(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_obs(id: &str) -> ServiceRequestObservation {
        ServiceRequestObservation {
            request_id: id.into(),
            plan_generation: 2,
            succeeded: true,
            cancelled: false,
            met_slo: true,
            streamed_chunks: 1,
            visible_tokens: 1,
            ttft_ms: Some(12.0),
            total_latency_ms: Some(12.0),
            retry_attempt: 0,
            first_visible_ms: None,
            first_visible_cum_tokens: None,
            last_visible_ms: None,
            last_visible_cum_tokens: None,
        }
    }

    #[test]
    fn u25_tracks_short_output_none_missing_requests_cancel_and_plan_generation_rollback() {
        let mut r1 = mk_obs("r1");
        r1.streamed_chunks = 1;
        r1.visible_tokens = 1;

        let mut r2 = mk_obs("r2");
        r2.succeeded = false;
        r2.cancelled = true;
        r2.met_slo = false;
        r2.streamed_chunks = 0;
        r2.visible_tokens = 0;
        r2.ttft_ms = None;
        r2.total_latency_ms = None;

        let mut r3 = mk_obs("r3");
        r3.plan_generation = 3;
        r3.streamed_chunks = 10;
        r3.visible_tokens = 10;
        r3.ttft_ms = Some(15.0);
        r3.total_latency_ms = Some(105.0);

        let obs = vec![r1, r2, r3];
        let rep = evaluate_service_regression(5, 2.0, &obs).unwrap();
        assert_eq!(rep.missing_requests, 2);
        assert_eq!(rep.cancelled_requests, 1);
        assert_eq!(rep.short_output_empty_stream_tps_count, 1);
        assert_eq!(rep.observed_plan_generations, vec![2, 3]);
        assert!((rep.mean_stream_tps.unwrap() - 100.0).abs() < 1e-6);

        let short_only = evaluate_service_regression(1, 1.0, &obs[..1]).unwrap();
        assert!(short_only.mean_stream_tps.is_none());
    }

    #[test]
    fn d22_manifest_rejects_duplicate_and_unknown_ids_and_computes_exact_6_tps_event_diff() {
        let manifest = PreregisteredRequestManifest {
            manifest_id: "m-d22-001".into(),
            expected_request_ids: vec!["req-a".into(), "req-b".into(), "req-c".into()],
        };

        // First visible batch has 4 tokens at 100ms; final batch has cumulative 10 tokens 1s later (1100ms)
        // -> exact event-difference throughput = (10 - 4) / 1.0s = 6.0 tok/s!
        let mut req_a = mk_obs("req-a");
        req_a.streamed_chunks = 2;
        req_a.visible_tokens = 10;
        req_a.ttft_ms = Some(100.0);
        req_a.total_latency_ms = Some(1100.0);
        req_a.first_visible_ms = Some(100.0);
        req_a.first_visible_cum_tokens = Some(4);
        req_a.last_visible_ms = Some(1100.0);
        req_a.last_visible_cum_tokens = Some(10);

        // Single batch only -> stream_tps MUST be None (counted in short_output_empty_stream_tps_count).
        let mut req_b = mk_obs("req-b");
        req_b.streamed_chunks = 1;
        req_b.visible_tokens = 4;
        req_b.first_visible_ms = Some(50.0);
        req_b.first_visible_cum_tokens = Some(4);
        req_b.last_visible_ms = Some(50.0);
        req_b.last_visible_cum_tokens = Some(4);

        // req-c is missing -> kept in denominator (expected=3, observed=2, missing=1).
        let rep =
            evaluate_service_regression_with_manifest(&manifest, 2.0, &[req_a.clone(), req_b])
                .unwrap();
        assert_eq!(rep.expected_requests, 3);
        assert_eq!(rep.observed_requests, 2);
        assert_eq!(rep.missing_requests, 1);
        assert!((0.0..=1.0).contains(&rep.success_rate));
        assert!((0.0..=1.0).contains(&rep.offered_slo_compliance_ratio));
        assert!((rep.mean_stream_tps.unwrap() - 6.0).abs() < 1e-12);
        assert_eq!(rep.short_output_empty_stream_tps_count, 1);
        assert_eq!(rep.legacy_event_fallback_count, 0);

        // Negative control 1: duplicate terminal ID MUST be rejected (never clamped!).
        let dup = evaluate_service_regression_with_manifest(
            &manifest,
            2.0,
            &[req_a.clone(), req_a.clone()],
        );
        assert!(dup.is_err());

        // Negative control 2: unknown request ID MUST be rejected.
        let unknown = mk_obs("req-unregistered");
        assert!(evaluate_service_regression_with_manifest(&manifest, 2.0, &[unknown]).is_err());
    }
}
