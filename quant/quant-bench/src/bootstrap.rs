//! Paired cluster bootstrap 95% confidence intervals and §12.2 quantitative production gates (`Q40`).
//!
//! - Uses deterministic `ChaCha8Rng` resampling over deduplicated source clusters (`>= 4` clusters).
//! - Rejects insufficient sample sizes claiming lossless (`BlockGeometry`, exit 52).
//! - Rejects subset cherry-picking whenever `total_registered_clusters != observed_clusters`
//!   (`ClosureIncomplete`, exit 58).
//! - Enforces the §12.2 production compression gate:
//!   `ci95_upper_delta_nll <= 0.03 && acc_drop_ci95_upper_pp <= 1.0 && code_exec_drop_pp <= 2.0`.

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

/// Canonical `TVQ1:` domain tag for [`BootstrapSummary`] digests.
pub const BOOTSTRAP_SUMMARY_DOMAIN: &str = "bootstrap_summary_v1";

/// Default paired cluster bootstrap resample count required by §12.2 (`2,000`).
pub const DEFAULT_BOOTSTRAP_RESAMPLES: usize = 2_000;

/// Minimum resample count allowed by the `quant/v1` receipt schema (`100`).
pub const MIN_BOOTSTRAP_RESAMPLES: usize = 100;

/// Minimum independent cluster count required for valid 95% CI estimation (`4`).
pub const MIN_BOOTSTRAP_CLUSTERS: usize = 4;

/// Maximum permitted 95% upper confidence bound on per-token `delta_nll` for production (§12.2).
pub const PROD_GATE_MAX_DELTA_NLL_CI95_UB: f64 = 0.03;

/// Maximum permitted 95% upper confidence bound on main-task accuracy drop in percentage points (§12.2).
pub const PROD_GATE_MAX_ACC_DROP_CI95_UB_PP: f64 = 1.0;

/// Maximum permitted drop in code compilation/execution pass rate in percentage points (§12.2, `DS10`).
pub const PROD_GATE_MAX_CODE_EXEC_DROP_PP: f64 = 2.0;

/// Minimum absolute tolerance floor (`16 MiB`) for memory peak prediction reconciliation (§12.2).
pub const MEMORY_PREDICTION_MIN_TOLERANCE_BYTES: u64 = 16 * 1024 * 1024;

/// Paired baseline vs candidate evaluation sample belonging to a deduplicated source cluster (`Q40`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterPairSample {
    pub cluster_id: String,
    pub domain: String,
    pub baseline_nll: f64,
    pub candidate_nll: f64,
    pub baseline_correct: bool,
    pub candidate_correct: bool,
    pub token_count: usize,
}

impl ClusterPairSample {
    /// Validates identifier hygiene, non-empty token count, and finite NLL measurements.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("ClusterPairSample.cluster_id", &self.cluster_id)?;
        validate_no_host_path("ClusterPairSample.cluster_id", &self.cluster_id)?;
        validate_non_empty_id("ClusterPairSample.domain", &self.domain)?;
        validate_no_host_path("ClusterPairSample.domain", &self.domain)?;
        if self.token_count == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ClusterPairSample::validate",
                format!(
                    "cluster `{}` sample must have token_count >= 1",
                    self.cluster_id
                ),
            ));
        }
        if !self.baseline_nll.is_finite() || !self.candidate_nll.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ClusterPairSample::validate",
                format!(
                    "cluster `{}` contains non-finite baseline_nll or candidate_nll",
                    self.cluster_id
                ),
            ));
        }
        Ok(())
    }
}

/// Deterministic paired cluster bootstrap summary and §12.2 production gate verdict (`Q40`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BootstrapSummary {
    pub resamples: usize,
    pub seed: u64,
    pub cluster_count: usize,
    pub sample_count: usize,
    pub total_tokens: u64,
    pub mean_delta_nll: f64,
    pub ci95_lower_delta_nll: f64,
    pub ci95_upper_delta_nll: f64,
    pub acc_drop_pp: f64,
    pub acc_drop_ci95_upper_pp: f64,
    pub code_exec_drop_pp: f64,
    pub passes_production_gate: bool,
    pub summary_digest: Digest,
}

#[derive(Clone, Copy, Debug)]
struct ClusterAggregate {
    weighted_delta_nll: f64,
    tokens: u64,
    baseline_correct: u64,
    candidate_correct: u64,
    items: u64,
}

/// Architecture-independent unbiased uniform integer draw in `0..bound` from `ChaCha8Rng`.
pub(crate) fn next_bounded_u64(rng: &mut ChaCha8Rng, bound: u64) -> u64 {
    if bound <= 1 {
        return 0;
    }
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let draw = rng.next_u64();
        if draw >= threshold {
            return draw % bound;
        }
    }
}

/// Computes deterministic paired cluster bootstrap 95% confidence intervals (`Q40`, §12.2).
///
/// Rejects `< 4` clusters (`BlockGeometry`, exit 52) and non-finite inputs (`ScaleUnderflowOrNan`, exit 53).
pub fn paired_cluster_bootstrap_ci95(
    samples: &[ClusterPairSample],
    code_exec_drop_pp: f64,
    resamples: usize,
    seed: u64,
) -> CoreResult<BootstrapSummary> {
    let cancel = CancelToken::new();
    paired_cluster_bootstrap_ci95_internal(
        samples,
        None,
        None,
        code_exec_drop_pp,
        resamples,
        seed,
        &cancel,
    )
}

/// Computes paired cluster bootstrap 95% CI while enforcing complete registered cluster coverage
/// (`total_registered_clusters`), rejecting subset cherry-picking with
/// [`QuantErrorCode::ClosureIncomplete`] (exit 58).
pub fn paired_cluster_bootstrap_ci95_registered(
    samples: &[ClusterPairSample],
    total_registered_clusters: usize,
    code_exec_drop_pp: f64,
    resamples: usize,
    seed: u64,
) -> CoreResult<BootstrapSummary> {
    let cancel = CancelToken::new();
    paired_cluster_bootstrap_ci95_internal(
        samples,
        Some(total_registered_clusters),
        None,
        code_exec_drop_pp,
        resamples,
        seed,
        &cancel,
    )
}

/// Computes paired cluster bootstrap 95% CI against an explicit frozen registry of cluster IDs
/// with cooperative cancellation support (`Q40`).
pub fn paired_cluster_bootstrap_ci95_with_registry(
    samples: &[ClusterPairSample],
    registered_cluster_ids: &BTreeSet<String>,
    code_exec_drop_pp: f64,
    resamples: usize,
    seed: u64,
    cancel: &CancelToken,
) -> CoreResult<BootstrapSummary> {
    paired_cluster_bootstrap_ci95_internal(
        samples,
        Some(registered_cluster_ids.len()),
        Some(registered_cluster_ids),
        code_exec_drop_pp,
        resamples,
        seed,
        cancel,
    )
}

fn paired_cluster_bootstrap_ci95_internal(
    samples: &[ClusterPairSample],
    total_registered_clusters: Option<usize>,
    registered_ids: Option<&BTreeSet<String>>,
    code_exec_drop_pp: f64,
    resamples: usize,
    seed: u64,
    cancel: &CancelToken,
) -> CoreResult<BootstrapSummary> {
    cancel.check("paired_cluster_bootstrap_ci95")?;
    if !code_exec_drop_pp.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "paired_cluster_bootstrap_ci95",
            "code_exec_drop_pp must be finite",
        ));
    }
    if resamples < MIN_BOOTSTRAP_RESAMPLES {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "paired_cluster_bootstrap_ci95",
            format!("resamples ({resamples}) must be >= {MIN_BOOTSTRAP_RESAMPLES}"),
        ));
    }

    let mut by_cluster: BTreeMap<&str, ClusterAggregate> = BTreeMap::new();
    for sample in samples {
        sample.validate()?;
        let tok_u64 = sample.token_count as u64;
        let delta = sample.candidate_nll - sample.baseline_nll;
        let entry = by_cluster
            .entry(sample.cluster_id.as_str())
            .or_insert(ClusterAggregate {
                weighted_delta_nll: 0.0,
                tokens: 0,
                baseline_correct: 0,
                candidate_correct: 0,
                items: 0,
            });
        entry.weighted_delta_nll += delta * (tok_u64 as f64);
        entry.tokens = entry.tokens.checked_add(tok_u64).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "paired_cluster_bootstrap_ci95",
                "cluster token count overflow",
            )
        })?;
        entry.baseline_correct += u64::from(sample.baseline_correct);
        entry.candidate_correct += u64::from(sample.candidate_correct);
        entry.items += 1;
    }

    if let Some(expected_total) = total_registered_clusters
        && (expected_total == 0
            || expected_total != by_cluster.len()
            || (registered_ids.is_none() && expected_total != samples.len()))
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "paired_cluster_bootstrap_ci95",
            format!(
                "subset cherry-picking rejected: registered_clusters={expected_total}, observed_clusters={}, samples={}",
                by_cluster.len(),
                samples.len()
            ),
        ));
    }

    if let Some(expected_set) = registered_ids {
        for req_id in expected_set {
            if !by_cluster.contains_key(req_id.as_str()) {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "paired_cluster_bootstrap_ci95",
                    format!(
                        "subset cherry-picking rejected: registered cluster `{req_id}` omitted from evaluation"
                    ),
                ));
            }
        }
        for obs_id in by_cluster.keys() {
            if !expected_set.contains(*obs_id) {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "paired_cluster_bootstrap_ci95",
                    format!("unregistered cluster `{obs_id}` injected into bootstrap sample set"),
                ));
            }
        }
    }

    let clusters: Vec<ClusterAggregate> = by_cluster.values().copied().collect();
    if clusters.len() < MIN_BOOTSTRAP_CLUSTERS {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "paired_cluster_bootstrap_ci95",
            format!(
                "insufficient cluster count {} < {MIN_BOOTSTRAP_CLUSTERS}; cannot estimate 95% CI or claim lossless",
                clusters.len()
            ),
        ));
    }

    let mut total_weighted_delta = 0.0_f64;
    let mut total_tokens = 0_u64;
    let mut total_base_correct = 0_u64;
    let mut total_cand_correct = 0_u64;
    let mut total_items = 0_u64;

    for c in &clusters {
        total_weighted_delta += c.weighted_delta_nll;
        total_tokens = total_tokens.checked_add(c.tokens).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "paired_cluster_bootstrap_ci95",
                "total token count overflow",
            )
        })?;
        total_base_correct += c.baseline_correct;
        total_cand_correct += c.candidate_correct;
        total_items += c.items;
    }

    let mean_delta_nll = total_weighted_delta / (total_tokens as f64);
    let acc_drop_pp =
        ((total_base_correct as f64 - total_cand_correct as f64) / (total_items as f64)) * 100.0;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_clusters = clusters.len();
    let n_clusters_u64 = n_clusters as u64;
    let mut boot_delta_nll = Vec::with_capacity(resamples);
    let mut boot_acc_drop_pp = Vec::with_capacity(resamples);

    for r in 0..resamples {
        if r % 256 == 0 {
            cancel.check("paired_cluster_bootstrap_ci95")?;
        }
        let mut sum_w_delta = 0.0_f64;
        let mut sum_tok = 0_u64;
        let mut sum_base_ok = 0_u64;
        let mut sum_cand_ok = 0_u64;
        let mut sum_items = 0_u64;

        for _ in 0..n_clusters {
            let idx = next_bounded_u64(&mut rng, n_clusters_u64) as usize;
            let unit = clusters[idx];
            sum_w_delta += unit.weighted_delta_nll;
            sum_tok += unit.tokens;
            sum_base_ok += unit.baseline_correct;
            sum_cand_ok += unit.candidate_correct;
            sum_items += unit.items;
        }
        boot_delta_nll.push(sum_w_delta / (sum_tok as f64));
        boot_acc_drop_pp
            .push(((sum_base_ok as f64 - sum_cand_ok as f64) / (sum_items as f64)) * 100.0);
    }

    boot_delta_nll.sort_by(f64::total_cmp);
    boot_acc_drop_pp.sort_by(f64::total_cmp);

    let ci95_lower_delta_nll = percentile_sorted(&boot_delta_nll, 0.025);
    let ci95_upper_delta_nll = percentile_sorted(&boot_delta_nll, 0.975);
    let acc_drop_ci95_upper_pp = percentile_sorted(&boot_acc_drop_pp, 0.975);

    let passes_production_gate = ci95_upper_delta_nll <= PROD_GATE_MAX_DELTA_NLL_CI95_UB
        && acc_drop_ci95_upper_pp <= PROD_GATE_MAX_ACC_DROP_CI95_UB_PP
        && code_exec_drop_pp <= PROD_GATE_MAX_CODE_EXEC_DROP_PP;

    let mut enc = CanonicalEncoder::new();
    enc.write_u64(resamples as u64);
    enc.write_u64(seed);
    enc.write_u64(n_clusters as u64);
    enc.write_u64(samples.len() as u64);
    enc.write_u64(total_tokens);
    enc.write_finite_f64(mean_delta_nll)?;
    enc.write_finite_f64(ci95_lower_delta_nll)?;
    enc.write_finite_f64(ci95_upper_delta_nll)?;
    enc.write_finite_f64(acc_drop_pp)?;
    enc.write_finite_f64(acc_drop_ci95_upper_pp)?;
    enc.write_finite_f64(code_exec_drop_pp)?;
    enc.write_bool(passes_production_gate);
    let summary_digest = enc.finish_domain(BOOTSTRAP_SUMMARY_DOMAIN);

    Ok(BootstrapSummary {
        resamples,
        seed,
        cluster_count: n_clusters,
        sample_count: samples.len(),
        total_tokens,
        mean_delta_nll,
        ci95_lower_delta_nll,
        ci95_upper_delta_nll,
        acc_drop_pp,
        acc_drop_ci95_upper_pp,
        code_exec_drop_pp,
        passes_production_gate,
        summary_digest,
    })
}

/// Validates a claimed lossless equivalence statement against cluster sample support (`Q40`).
///
/// Rejects insufficient clusters (`< 4`, `BlockGeometry` exit 52) or positive CI95 degradation
/// (`DomainMismatch` exit 54).
pub fn validate_lossless_claim(
    samples: &[ClusterPairSample],
    code_exec_drop_pp: f64,
    resamples: usize,
    seed: u64,
) -> CoreResult<BootstrapSummary> {
    let summary = paired_cluster_bootstrap_ci95(samples, code_exec_drop_pp, resamples, seed)?;
    if summary.ci95_upper_delta_nll > 1e-12
        || summary.acc_drop_ci95_upper_pp > 0.0
        || summary.code_exec_drop_pp > 0.0
    {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "validate_lossless_claim",
            format!(
                "lossless claim rejected: ci95_upper_delta_nll={:.6}, acc_drop_ci95_upper_pp={:.4}, code_exec_drop_pp={:.4}",
                summary.ci95_upper_delta_nll,
                summary.acc_drop_ci95_upper_pp,
                summary.code_exec_drop_pp
            ),
        ));
    }
    Ok(summary)
}

/// Checks §12.2 item 4 planner-vs-measured memory peak reconciliation:
/// `|predicted - measured| <= max(0.10 * measured, 16 MiB)` AND `measured + reserve <= ceiling`.
pub fn check_memory_prediction_gate(
    predicted_peak_bytes: u64,
    measured_peak_bytes: u64,
    reserve_bytes: u64,
    ceiling_bytes: u64,
) -> CoreResult<bool> {
    if ceiling_bytes == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "check_memory_prediction_gate",
            "ceiling_bytes must be >= 1",
        ));
    }
    let abs_diff = predicted_peak_bytes.abs_diff(measured_peak_bytes);
    let pct_tol = ((u128::from(measured_peak_bytes) * 10) / 100) as u64;
    let tolerance = pct_tol.max(MEMORY_PREDICTION_MIN_TOLERANCE_BYTES);
    let total_needed = measured_peak_bytes
        .checked_add(reserve_bytes)
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "check_memory_prediction_gate",
                "measured_peak_bytes + reserve_bytes overflow",
            )
        })?;
    Ok(abs_diff <= tolerance && total_needed <= ceiling_bytes)
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}
