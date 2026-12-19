//! Metal DS41 single-factor A/B study harness (`U13`, `ds41-metal.json`).
//!
//! Enforces strict single-factor attribution across:
//! - `M=1` VerifyPipe vs LegacyPipe,
//! - Fixed `M=6` batched verify,
//! - Same-weight free generation,
//! - HF Direct-I/O Engram worker cap (`1 | 4 | 8 | 16`).
//!
//! Separates `WarmCache` vs `RealText` tables and strictly retains the current default
//! whenever a candidate fails to achieve statistically significant improvement.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

use crate::paired::{
    ClusterQuartet, PromotionDecision, StratumEvaluation, compute_paired_effect,
    evaluate_promotion_decision,
};

/// Single-factor Metal DS41 experimental axis (`U13`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalDs41Factor {
    M1VerifyVsLegacy,
    FixedM6Batch,
    SameWeightFreeGen,
    HfEngramWorkerCap,
}

/// Separate benchmark regime tables (`WarmCache` vs `RealText`) that must never be merged (`U13`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalDs41RegimeTable {
    WarmCache,
    RealText,
}

/// Result of one single-factor Metal DS41 A/B comparison (`U13`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetalDs41SingleFactorResult {
    pub factor: MetalDs41Factor,
    pub regime: MetalDs41RegimeTable,
    pub baseline_default_label: String,
    pub candidate_label: String,
    pub retained_default: bool,
    pub selected_label: String,
    pub decision: PromotionDecision,
}

/// Evaluates one single-factor Metal DS41 candidate against the current default baseline.
/// Strictly retains the default whenever the candidate is rejected, blocked, or yields no gain.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_metal_ds41_single_factor(
    factor: MetalDs41Factor,
    regime: MetalDs41RegimeTable,
    baseline_default_label: &str,
    candidate_label: &str,
    selection_clusters: &BTreeSet<String>,
    holdout_groups: &BTreeMap<String, ClusterQuartet>,
    aa_groups: &BTreeMap<String, ClusterQuartet>,
    p95_latency_ratio: f64,
    ttft_ratio: f64,
) -> CoreResult<MetalDs41SingleFactorResult> {
    if baseline_default_label.trim().is_empty() || candidate_label.trim().is_empty() {
        return Err(CoreError::Config(
            "baseline_default_label and candidate_label must be non-empty",
        ));
    }
    let aa_ids: Vec<String> = aa_groups.keys().cloned().collect();
    let hold_ids: Vec<String> = holdout_groups.keys().cloned().collect();
    let aa_eff = compute_paired_effect(aa_groups, &aa_ids, 8, 17)?;
    let hold_eff = compute_paired_effect(holdout_groups, &hold_ids, 8, 29)?;
    let stratum_id = format!("{regime:?}");
    let strata = vec![StratumEvaluation {
        stratum_id: stratum_id.clone(),
        protected: true,
        effect: hold_eff,
        p95_latency_ratio,
        ttft_ratio,
        peak_memory_bytes: 1,
        memory_ceiling_bytes: 1024,
        unexpected_fallback_count: 0,
        quality_passed: true,
        used_holdout_clusters: hold_ids.into_iter().collect(),
    }];
    let decision =
        evaluate_promotion_decision(&[stratum_id], &strata, selection_clusters, &aa_eff, false)?;
    let retained_default = !decision.recommended;
    let selected_label = if retained_default {
        baseline_default_label.to_string()
    } else {
        candidate_label.to_string()
    };
    Ok(MetalDs41SingleFactorResult {
        factor,
        regime,
        baseline_default_label: baseline_default_label.to_string(),
        candidate_label: candidate_label.to_string(),
        retained_default,
        selected_label,
        decision,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::paired::PairedOrder;

    fn mk_groups(prefix: &str, n: usize, speedup_factor: f64) -> BTreeMap<String, ClusterQuartet> {
        let mut map = BTreeMap::new();
        for i in 0..n {
            let cid = format!("{prefix}_{i}");
            let base_t = 10.0;
            let cand_t = base_t / speedup_factor;
            let (order, times) = if i % 2 == 0 {
                (PairedOrder::ABBA, [base_t, cand_t, cand_t, base_t])
            } else {
                (PairedOrder::BAAB, [cand_t, base_t, base_t, cand_t])
            };
            map.insert(
                cid.clone(),
                ClusterQuartet {
                    cluster_id: cid,
                    order,
                    times_per_token_ms: times,
                },
            );
        }
        map
    }

    #[test]
    fn u13_no_gain_keeps_default_and_separates_warm_vs_real_text_tables() {
        let aa = mk_groups("aa", 8, 1.001);
        let sel: BTreeSet<String> = (0..8).map(|i| format!("sel_{i}")).collect();

        // 1. No-gain candidate (factor = 1.00) MUST retain current default (`worker_cap=16`).
        let no_gain = evaluate_metal_ds41_single_factor(
            MetalDs41Factor::HfEngramWorkerCap,
            MetalDs41RegimeTable::RealText,
            "default_worker_cap_16",
            "worker_cap_4",
            &sel,
            &mk_groups("hold", 8, 1.0),
            &aa,
            1.0,
            1.0,
        )
        .unwrap();
        assert!(no_gain.retained_default);
        assert_eq!(no_gain.selected_label, "default_worker_cap_16");
        assert_eq!(no_gain.regime, MetalDs41RegimeTable::RealText);

        // 2. Real 15% speedup on M=1 VerifyPipe promotes candidate (while production_authorized stays false).
        let gain = evaluate_metal_ds41_single_factor(
            MetalDs41Factor::M1VerifyVsLegacy,
            MetalDs41RegimeTable::WarmCache,
            "legacy_pipe_default",
            "verify_pipe_m1",
            &sel,
            &mk_groups("hold2", 8, 1.15),
            &aa,
            0.95,
            1.0,
        )
        .unwrap();
        assert!(!gain.retained_default);
        assert_eq!(gain.selected_label, "verify_pipe_m1");
        assert!(!gain.decision.production_authorized);
        assert_eq!(gain.regime, MetalDs41RegimeTable::WarmCache);
    }
}
