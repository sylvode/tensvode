//! `tensvode-trainer-eval` — Security evaluation metrics including exact Clopper-Pearson
//! upper confidence bound (`n >= 2,995` statistical sample-size gate for `FPR <= 0.1%` at 95% CI)
//! and native modular ablation suite comparison (`B1.09`).

pub mod modular_ablation;
pub use modular_ablation::{
    AblationArm, AblationArmRecord, BudgetComparisonView, CausalAblationVerdict,
    DataExposureSpec, InitProvenance, ModularAblationEvaluator, ModularAblationSuiteReport,
};

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FprConfidenceGate {
    pub benign_total: usize,
    pub false_positives: usize,
    pub point_fpr: f64,
    /// Exact Clopper-Pearson `(1 - alpha)` one-sided / two-sided upper bound on binomial parameter `p`.
    pub clopper_pearson_upper_95: f64,
    pub meets_thousandth_gate: bool,
}

/// Computes the exact one-sided 95% Clopper-Pearson upper confidence bound `p_upper` satisfying
/// `sum_{j=0}^{k} C(n, j) p_upper^j (1 - p_upper)^{n - j} = alpha` (`alpha = 0.05`) via 64-step
/// log-space bisection (and closed-form `1 - alpha^(1/n)` for `k == 0`).
pub fn evaluate_fpr_clopper_pearson_95(
    false_positives: usize,
    benign_total: usize,
    target_upper_fpr: f64,
) -> CoreResult<FprConfidenceGate> {
    if benign_total == 0 || false_positives > benign_total {
        return Err(CoreError::InvalidLayout(
            "invalid false_positives / benign_total counts",
        ));
    }
    let alpha = 0.05_f64;
    let upper = if false_positives == benign_total {
        1.0
    } else if false_positives == 0 {
        // Exact analytical Clopper-Pearson formula for k = 0: (1 - p)^n = alpha => p = 1 - alpha^(1/n)
        1.0 - alpha.powf(1.0 / (benign_total as f64))
    } else {
        let mut lo = (false_positives as f64) / (benign_total as f64);
        let mut hi = 1.0_f64;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let cdf = binomial_cdf_le(false_positives, benign_total, mid);
            if cdf > alpha {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    };

    let point = (false_positives as f64) / (benign_total as f64);
    Ok(FprConfidenceGate {
        benign_total,
        false_positives,
        point_fpr: point,
        clopper_pearson_upper_95: upper,
        meets_thousandth_gate: upper <= target_upper_fpr,
    })
}

fn binomial_cdf_le(k: usize, n: usize, p: f64) -> f64 {
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return if k >= n { 1.0 } else { 0.0 };
    }
    // Recurrence in log/scaled space starting from j = 0: P(X=0) = (1-p)^n
    let mut log_term = (n as f64) * (1.0 - p).ln();
    let log_ratio_p = (p / (1.0 - p)).ln();
    let mut sum = log_term.exp();
    for j in 0..k {
        log_term += ((n - j) as f64).ln() - ((j + 1) as f64).ln() + log_ratio_p;
        sum += log_term.exp();
    }
    sum
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn clopper_pearson_95_rejects_undersampled_n100_and_passes_n2995_at_zero_fp() {
        // Under-sampled n = 100 with k = 0 FP has 95% upper bound ~2.95% >> 0.1% -> MUST FAIL gate!
        let small = evaluate_fpr_clopper_pearson_95(0, 100, 0.001).unwrap();
        assert!(!small.meets_thousandth_gate);
        assert!(small.clopper_pearson_upper_95 > 0.029);

        // Minimum statistical sample size n = 2,995 with k = 0 FP -> upper bound <= 0.001 -> PASSES!
        let valid = evaluate_fpr_clopper_pearson_95(0, 2995, 0.001).unwrap();
        assert!(valid.meets_thousandth_gate);
        assert!(valid.clopper_pearson_upper_95 <= 0.001);
    }
}
