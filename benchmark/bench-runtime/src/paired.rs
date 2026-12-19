//! Paired ABBA/BAAB cluster bootstrap and promotion decision rules (`U19`, §7.3).
//!
//! Mirrors `kit/reference.py::paired_effect` and adds multi-stratum geometric aggregation,
//! A/A noise stability checks, protected-stratum guardrails, and selection/holdout isolation.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

/// Permitted symmetric paired orderings within one prompt cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PairedOrder {
    ABBA,
    BAAB,
}

impl PairedOrder {
    #[must_use]
    pub const fn labels(self) -> [char; 4] {
        match self {
            Self::ABBA => ['A', 'B', 'B', 'A'],
            Self::BAAB => ['B', 'A', 'A', 'B'],
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw {
            "ABBA" => Ok(Self::ABBA),
            "BAAB" => Ok(Self::BAAB),
            _ => Err(CoreError::Config(
                "paired order must be strictly ABBA or BAAB",
            )),
        }
    }
}

/// One independent prompt cluster quartet (`time_per_committed_token` for 4 slots in `order`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterQuartet {
    pub cluster_id: String,
    pub order: PairedOrder,
    pub times_per_token_ms: [f64; 4],
}

/// Paired bootstrap summary for one `(backend, shape, cache)` stratum (`U19`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedEffectResult {
    pub factor: f64,
    pub lo95: f64,
    pub hi95: f64,
    pub clusters: usize,
    pub seed: u64,
    pub resamples: usize,
    pub paired_log_diffs: Vec<f64>,
    pub release_authorized: bool,
}

/// Deterministic xorshift64* PRNG for reproducible cluster resampling.
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_index(&mut self, len: usize) -> usize {
        (self.next_u64() as usize) % len
    }
}

fn median_f64(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Computes exact paired log speedup (`exp(median(d))`) and seeded 2,000-resample 95% CI (`U19`).
///
/// Matches `kit/reference.py::paired_effect`:
/// - `expected_clusters` must have no duplicates and at least `min_clusters` (default `8` for screen,
///   `30` for formal confirm)
/// - `groups` must match `expected_clusters` identically (rejects missing or extra clusters)
/// - All 4 timings per cluster must be positive finite numbers
/// - Always sets `release_authorized = false` (promotion != production release authorization)
pub fn compute_paired_effect(
    groups: &BTreeMap<String, ClusterQuartet>,
    expected_clusters: &[String],
    min_clusters: usize,
    seed: u64,
) -> CoreResult<PairedEffectResult> {
    let min_req = min_clusters.max(8);
    let expected_set: BTreeSet<&str> = expected_clusters.iter().map(String::as_str).collect();
    if expected_set.len() != expected_clusters.len() || expected_set.len() < min_req {
        return Err(CoreError::Config(
            "expected_clusters must have unique IDs and >= min_clusters (>= 8)",
        ));
    }
    let got_set: BTreeSet<&str> = groups.keys().map(String::as_str).collect();
    if got_set != expected_set {
        return Err(CoreError::Config(
            "observed cluster set does not match pre-registered expected_clusters",
        ));
    }

    let mut diffs = Vec::with_capacity(expected_set.len());
    for key in &expected_set {
        let q = &groups[*key];
        if q.cluster_id != *key {
            return Err(CoreError::Config("ClusterQuartet cluster_id key mismatch"));
        }
        let mut d = 0.0_f64;
        for (lbl, &t) in q.order.labels().iter().zip(q.times_per_token_ms.iter()) {
            if !t.is_finite() || t <= 0.0 {
                return Err(CoreError::Config(
                    "ClusterQuartet timings must be positive finite numbers",
                ));
            }
            let sign = if *lbl == 'A' { 1.0 } else { -1.0 };
            d += sign * t.ln();
        }
        diffs.push(d * 0.5);
    }

    let factor = median_f64(&diffs).exp();
    let resamples = 2000_usize;
    let mut rng = DetRng::new(seed);
    let mut boot = Vec::with_capacity(resamples);
    let mut drawn = vec![0.0_f64; diffs.len()];
    for _ in 0..resamples {
        for slot in &mut drawn {
            *slot = diffs[rng.next_index(diffs.len())];
        }
        boot.push(median_f64(&drawn).exp());
    }
    boot.sort_by(f64::total_cmp);

    Ok(PairedEffectResult {
        factor,
        lo95: boot[49],
        hi95: boot[1949],
        clusters: diffs.len(),
        seed,
        resamples,
        paired_log_diffs: diffs,
        release_authorized: false,
    })
}

/// Checks A/A stability (`|factor - 1.0| <= max_bias`, default `0.02` = 2%, §7.3).
#[must_use]
pub fn check_aa_stability(aa_result: &PairedEffectResult, max_bias: f64) -> bool {
    (aa_result.factor - 1.0).abs() <= max_bias
}

/// Per-stratum input evaluated by the U19 promotion gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StratumEvaluation {
    pub stratum_id: String,
    pub protected: bool,
    pub effect: PairedEffectResult,
    pub p95_latency_ratio: f64,
    pub ttft_ratio: f64,
    pub peak_memory_bytes: u64,
    pub memory_ceiling_bytes: u64,
    pub unexpected_fallback_count: u64,
    pub quality_passed: bool,
    pub used_holdout_clusters: BTreeSet<String>,
}

/// Complete multi-stratum promotion decision (`U19`, §7.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromotionDecision {
    pub recommended: bool,
    pub unstable_aa: bool,
    pub geometric_mean_factor: f64,
    pub rejection_reasons: Vec<String>,
    pub production_authorized: bool,
}

/// Evaluates whether a candidate passes the U19 promotion decision rule across all pre-registered
/// strata without violating protected floors, tail latency, memory caps, or holdout isolation.
pub fn evaluate_promotion_decision(
    pre_registered_strata: &[String],
    strata: &[StratumEvaluation],
    selection_clusters: &BTreeSet<String>,
    aa_stability: &PairedEffectResult,
    best_of_k_cherry_pick_detected: bool,
) -> CoreResult<PromotionDecision> {
    if pre_registered_strata.is_empty() {
        return Err(CoreError::Config("pre_registered_strata must be non-empty"));
    }
    let mut reasons = Vec::new();
    let unstable_aa = !check_aa_stability(aa_stability, 0.02);
    if unstable_aa {
        reasons.push(format!(
            "UNSTABLE A/A baseline bias {:.4} exceeds 2% threshold",
            (aa_stability.factor - 1.0).abs()
        ));
    }
    if best_of_k_cherry_pick_detected {
        reasons.push("cherry-picking best-of-K trial is forbidden".to_string());
    }

    let expected_strata: BTreeSet<&str> =
        pre_registered_strata.iter().map(String::as_str).collect();
    let observed_strata: BTreeSet<&str> = strata.iter().map(|s| s.stratum_id.as_str()).collect();
    if expected_strata != observed_strata {
        reasons.push(
            "incomplete or mismatched stratum coverage against pre-registered set".to_string(),
        );
    }
    if strata.len() != observed_strata.len() {
        reasons.push("duplicate stratum entries detected".to_string());
    }

    let mut log_sum = 0.0_f64;
    let mut any_primary_gain = false;
    for s in strata {
        if !s.quality_passed {
            reasons.push(format!("stratum `{}` failed quality gate", s.stratum_id));
        }
        if s.unexpected_fallback_count > 0 {
            reasons.push(format!(
                "stratum `{}` had {} unexpected fallback(s)",
                s.stratum_id, s.unexpected_fallback_count
            ));
        }
        if s.peak_memory_bytes > s.memory_ceiling_bytes {
            reasons.push(format!(
                "stratum `{}` exceeded memory ceiling ({} > {})",
                s.stratum_id, s.peak_memory_bytes, s.memory_ceiling_bytes
            ));
        }
        if s.p95_latency_ratio > 1.05 {
            reasons.push(format!(
                "stratum `{}` P95 latency regressed ({:.3} > 1.05)",
                s.stratum_id, s.p95_latency_ratio
            ));
        }
        if s.ttft_ratio > 1.05 {
            reasons.push(format!(
                "stratum `{}` TTFT regressed ({:.3} > 1.05)",
                s.stratum_id, s.ttft_ratio
            ));
        }
        if s.protected && s.effect.factor < 0.98 {
            reasons.push(format!(
                "protected stratum `{}` regressed ({:.4} < 0.98)",
                s.stratum_id, s.effect.factor
            ));
        }
        if s.effect.factor >= 1.05 && s.effect.lo95 > 1.02 {
            any_primary_gain = true;
        }
        if s.used_holdout_clusters.is_empty() {
            reasons.push(format!(
                "stratum `{}` missing independent holdout clusters",
                s.stratum_id
            ));
        }
        if !selection_clusters.is_disjoint(&s.used_holdout_clusters) {
            reasons.push(format!(
                "stratum `{}` reused selection clusters inside holdout set",
                s.stratum_id
            ));
        }
        log_sum += s.effect.factor.max(1e-12).ln();
    }

    if !any_primary_gain {
        reasons.push("no stratum achieved factor >= 1.05 with 95% lower bound > 1.02".to_string());
    }
    let geom = if strata.is_empty() {
        0.0
    } else {
        (log_sum / (strata.len() as f64)).exp()
    };

    Ok(PromotionDecision {
        recommended: reasons.is_empty(),
        unstable_aa,
        geometric_mean_factor: geom,
        rejection_reasons: reasons,
        production_authorized: false,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_clusters(
        n: usize,
        a_ms: f64,
        b_ms: f64,
    ) -> (BTreeMap<String, ClusterQuartet>, Vec<String>) {
        let mut map = BTreeMap::new();
        let mut keys = Vec::new();
        for i in 0..n {
            let id = format!("c{i:02}");
            let (order, times) = if i % 2 == 0 {
                (PairedOrder::ABBA, [a_ms, b_ms, b_ms, a_ms])
            } else {
                (PairedOrder::BAAB, [b_ms, a_ms, a_ms, b_ms])
            };
            map.insert(
                id.clone(),
                ClusterQuartet {
                    cluster_id: id.clone(),
                    order,
                    times_per_token_ms: times,
                },
            );
            keys.push(id);
        }
        (map, keys)
    }

    #[test]
    fn u19_paired_effect_matches_reference_and_rejects_bad_clusters_and_regressions() {
        let (rows, expected) = mk_clusters(8, 10.0, 8.0);
        let eff = compute_paired_effect(&rows, &expected, 8, 43).unwrap();
        assert!((eff.factor - 1.25).abs() < 1e-12);
        assert!((eff.lo95 - 1.25).abs() < 1e-12);
        assert!((eff.hi95 - 1.25).abs() < 1e-12);
        assert!(!eff.release_authorized);

        // Missing cluster, < 8 clusters, duplicate cluster, invalid order all fail closed.
        let mut extra_expected = expected.clone();
        extra_expected.push("c99".to_string());
        assert!(compute_paired_effect(&rows, &extra_expected, 8, 43).is_err());

        let (small, small_exp) = mk_clusters(7, 10.0, 8.0);
        assert!(compute_paired_effect(&small, &small_exp, 8, 43).is_err());
        assert!(PairedOrder::parse("AABB").is_err());

        // Promotion decision: positive case passes, protected regression / holdout leakage / cherry-pick fail!
        let (aa_rows, aa_exp) = mk_clusters(8, 10.0, 10.0);
        let aa = compute_paired_effect(&aa_rows, &aa_exp, 8, 43).unwrap();
        let sel: BTreeSet<String> = ["sel_0".to_string()].into_iter().collect();
        let holdout: BTreeSet<String> = expected.iter().cloned().collect();

        let s_fast = StratumEvaluation {
            stratum_id: "ctx_8192".to_string(),
            protected: true,
            effect: eff.clone(),
            p95_latency_ratio: 0.90,
            ttft_ratio: 0.95,
            peak_memory_bytes: 1000,
            memory_ceiling_bytes: 2000,
            unexpected_fallback_count: 0,
            quality_passed: true,
            used_holdout_clusters: holdout.clone(),
        };
        let dec = evaluate_promotion_decision(
            &["ctx_8192".to_string()],
            std::slice::from_ref(&s_fast),
            &sel,
            &aa,
            false,
        )
        .unwrap();
        assert!(dec.recommended);
        assert!(!dec.production_authorized);

        // Negative control 1: single protected stratum regresses (< 0.98) -> rejected!
        let (reg_rows, reg_exp) = mk_clusters(8, 10.0, 10.5);
        let reg_eff = compute_paired_effect(&reg_rows, &reg_exp, 8, 43).unwrap();
        let s_reg = StratumEvaluation {
            stratum_id: "ctx_1242".to_string(),
            protected: true,
            effect: reg_eff,
            p95_latency_ratio: 1.01,
            ttft_ratio: 1.01,
            peak_memory_bytes: 1000,
            memory_ceiling_bytes: 2000,
            unexpected_fallback_count: 0,
            quality_passed: true,
            used_holdout_clusters: holdout.clone(),
        };
        let dec_reg = evaluate_promotion_decision(
            &["ctx_8192".to_string(), "ctx_1242".to_string()],
            &[s_fast.clone(), s_reg],
            &sel,
            &aa,
            false,
        )
        .unwrap();
        assert!(!dec_reg.recommended);

        // Negative control 2: selection/holdout overlap -> rejected!
        let dec_leak = evaluate_promotion_decision(
            &["ctx_8192".to_string()],
            std::slice::from_ref(&s_fast),
            &holdout,
            &aa,
            false,
        )
        .unwrap();
        assert!(!dec_leak.recommended);

        // Negative control 3: best-of-K cherry pick -> rejected!
        let dec_pick =
            evaluate_promotion_decision(&["ctx_8192".to_string()], &[s_fast], &sel, &aa, true)
                .unwrap();
        assert!(!dec_pick.recommended);
    }
}
