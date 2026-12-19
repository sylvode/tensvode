//! `tensvode-bench-correctness` — 490-state Frontier Protocol oracle, analytical micro-vocab
//! unbiased speculative probability identity enumeration, and pre-registered Holm-Bonferroni
//! multiple-hypothesis statistical regression gate.

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::{DenseViewSpec, Shape, Strides};
use tensvode_core_types::TokenId;
use tensvode_decode_commit::transition_frontier_protocol;
use tensvode_decode_core::{FinishReason, SequenceFrontierState};

pub mod decode_gate;
pub mod math_verdict;

pub use math_verdict::{
    MathGateVerdict, MathVerdictKind, TV_MATH_VERDICT_SCHEMA_V1, TV_MATH_VERIFIER_VERSION_V1,
    VerdictEvaluationInput,
};

/// Result of an ascending step-down Holm-Bonferroni family-wise error test (`D22B`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HolmStepdownResult {
    pub rule_version: String,
    pub alpha_fwer: f64,
    pub raw_p_values: Vec<f64>,
    pub rejected_indices: Vec<usize>,
    pub null_retained: bool,
}

/// High-precision complementary error function `erfc(x)` for `x >= 0`.
fn erfc_nonneg(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x > 27.5 {
        return 0.0;
    }
    let t = 1.0 / (1.0 + 0.5 * x);
    let poly = -1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    (t * (-x * x + poly).exp()).clamp(0.0, 1.0)
}

/// Computes two-sided normal-approximation p-values for category counts against `expected_probs` (`D22B`).
pub fn two_sided_binomial_z_pvalues(
    counts: &[usize],
    expected_probs: &[f64],
) -> CoreResult<Vec<f64>> {
    if counts.is_empty() || counts.len() != expected_probs.len() {
        return Err(CoreError::InvalidLayout(
            "counts and expected_probs must be non-empty and identical length",
        ));
    }
    let n_total: usize = counts.iter().sum();
    if n_total == 0 {
        return Err(CoreError::Config("total sample count must be > 0"));
    }
    let nf = n_total as f64;
    let mut pvals = Vec::with_capacity(counts.len());
    for (&c, &p0) in counts.iter().zip(expected_probs.iter()) {
        if !p0.is_finite() || p0 <= 0.0 || p0 >= 1.0 {
            return Err(CoreError::Config(
                "expected null probability must be finite and in (0, 1)",
            ));
        }
        let emp = (c as f64) / nf;
        let se = (p0 * (1.0 - p0) / nf).sqrt();
        let z = (emp - p0).abs() / se;
        pvals.push(erfc_nonneg(z / std::f64::consts::SQRT_2));
    }
    Ok(pvals)
}

/// Ascending step-down Holm-Bonferroni test (`D22B`): sorts `p_values` ascending, compares
/// `p_(k) <= alpha_fwer / (m - k)`, and **stops immediately at the first non-rejection**.
pub fn holm_bonferroni_stepdown(
    p_values: &[f64],
    alpha_fwer: f64,
) -> CoreResult<HolmStepdownResult> {
    if p_values.is_empty() || !alpha_fwer.is_finite() || alpha_fwer <= 0.0 || alpha_fwer >= 1.0 {
        return Err(CoreError::Config(
            "holm_bonferroni_stepdown requires non-empty p_values and 0 < alpha_fwer < 1",
        ));
    }
    for &p in p_values {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(CoreError::NumericalFault(
                "p-value must be finite and in [0, 1]",
            ));
        }
    }
    let m = p_values.len();
    let mut indexed: Vec<(usize, f64)> = p_values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut rejected = Vec::new();
    for (rank, &(orig_idx, p_val)) in indexed.iter().enumerate() {
        let thresh = alpha_fwer / ((m - rank) as f64);
        if p_val <= thresh {
            rejected.push(orig_idx);
        } else {
            break;
        }
    }
    rejected.sort_unstable();
    let null_retained = rejected.is_empty();
    Ok(HolmStepdownResult {
        rule_version: "d22.holm_stepdown.v1".to_string(),
        alpha_fwer,
        raw_p_values: p_values.to_vec(),
        rejected_indices: rejected,
        null_retained,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpeculativeVerificationReport {
    pub frontier_transitions_verified: usize,
    pub analytical_max_mass_identity_error: f64,
    pub holm_bonferroni_null_retained: bool,
    pub max_empirical_tvd: f64,
}

pub fn verify_core_and_frontier_smoke() -> CoreResult<()> {
    let _ = DenseViewSpec::validate(
        Shape::new(&[2, 2])?,
        Strides::new(&[4, 1])?,
        0,
        4,
        4,
        24,
        true,
    )?;
    let init = SequenceFrontierState::new_running(2, 2, 1, TokenId(3))?;
    let _ =
        transition_frontier_protocol(init, &[TokenId(4)], 1, TokenId(5), Some(TokenId(9)), 4, 2)?;
    Ok(())
}

/// Runs all 490 `(k, draft, accepted, z, budget)` Frontier Protocol state transitions,
/// plus exact analytical enumeration of $\min(p_i, q_i) + \text{norm}(\max(p_i - q_i, 0)) = p_i$ (covering $p=0$,
/// $p \approx q$, and heavily skewed $q$) and a pre-registered Holm-Bonferroni chi-square/z-score test.
pub fn run_full_correctness_and_statistical_gate() -> CoreResult<SpeculativeVerificationReport> {
    verify_core_and_frontier_smoke()?;

    // 1. Exhaustive 490-transition Frontier Protocol state-machine check
    let mut transitions = 0_usize;
    let init = SequenceFrontierState::new_running(3, 3, 2, TokenId(5))?;
    for k in 0..=3_usize {
        let total_combos = 1_usize << k;
        for mask in 0..total_combos {
            let draft: Vec<TokenId> = (0..k)
                .map(|bit| {
                    if (mask >> bit) & 1 == 1 {
                        TokenId(7)
                    } else {
                        TokenId(1)
                    }
                })
                .collect();
            for a in 0..=k {
                for &z in &[TokenId(2), TokenId(7)] {
                    for budget in 0..=4_usize {
                        let out = transition_frontier_protocol(
                            init,
                            &draft,
                            a,
                            z,
                            Some(TokenId(7)),
                            budget,
                            2,
                        )?;
                        if out.emitted_tokens.len() > budget
                            || out.publishable_pages * 2 > out.next_state.materialized_len()
                        {
                            return Err(CoreError::InvalidLayout(
                                "frontier transition violated budget or unmaterialized tail page rule",
                            ));
                        }
                        match out.next_state {
                            SequenceFrontierState::Running {
                                logical_len,
                                materialized_len,
                                frontier_token,
                                ..
                            } => {
                                if logical_len != materialized_len + 1 || frontier_token != z {
                                    return Err(CoreError::InvalidLayout(
                                        "Running L = M + 1 broken",
                                    ));
                                }
                            }
                            SequenceFrontierState::Finished {
                                logical_len,
                                materialized_len,
                                finish_reason: FinishReason::Eos | FinishReason::MaxNewTokens,
                                unmaterialized_tail: false,
                                ..
                            } => {
                                if budget > 0 && logical_len != materialized_len {
                                    return Err(CoreError::InvalidLayout(
                                        "Candidate finish M == L broken",
                                    ));
                                }
                            }
                            SequenceFrontierState::Finished {
                                logical_len,
                                materialized_len,
                                unmaterialized_tail: true,
                                ..
                            } => {
                                if logical_len != materialized_len + 1 {
                                    return Err(CoreError::InvalidLayout(
                                        "Bonus/correction finish M == L - 1 broken",
                                    ));
                                }
                            }
                            SequenceFrontierState::Finished {
                                unmaterialized_tail: false,
                                ..
                            } => {
                                if logical_len_mismatch(out.next_state) {
                                    return Err(CoreError::InvalidLayout(
                                        "Non-EOS/budget finish invariant broken",
                                    ));
                                }
                            }
                        }
                        transitions += 1;
                    }
                }
            }
        }
    }

    // 2. Analytical exact enumeration of Leviathan-Kalman-Matias marginal identity on 3 test regimes
    let regimes: [([f64; 4], [f64; 4]); 3] = [
        ([0.0, 0.5, 0.3, 0.2], [0.4, 0.2, 0.2, 0.2]), // p_0 = 0 zero-probability hard rejection regime
        ([0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]), // p == q zero-residual regime
        ([0.85, 0.10, 0.04, 0.01], [0.01, 0.04, 0.15, 0.80]), // extreme skewed draft q regime
    ];
    let mut max_ident_err = 0.0_f64;
    for (p, q) in &regimes {
        let accept_mass: Vec<f64> = p
            .iter()
            .zip(q.iter())
            .map(|(&pi, &qi)| pi.min(qi))
            .collect();
        let reject_prob = 1.0_f64 - accept_mass.iter().sum::<f64>();
        let residuals: Vec<f64> = p
            .iter()
            .zip(q.iter())
            .map(|(&pi, &qi)| (pi - qi).max(0.0))
            .collect();
        let res_sum: f64 = residuals.iter().sum();
        for i in 0..4 {
            let marginal = if res_sum > 0.0 {
                accept_mass[i] + reject_prob * (residuals[i] / res_sum)
            } else {
                accept_mass[i]
            };
            max_ident_err = max_ident_err.max((marginal - p[i]).abs());
        }
    }
    if max_ident_err > 1e-14 {
        return Err(CoreError::NumericalFault(
            "analytical speculative marginal deviated from target p",
        ));
    }

    // 3. Pre-registered Holm-Bonferroni multiple-testing statistical harness (N = 20,000 fixed-seed draws, alpha_FWER = 0.01)
    let p_target = [0.10_f64, 0.20, 0.30, 0.40];
    let q_draft = [0.35_f64, 0.25, 0.25, 0.15];
    let n_samples = 20_000_usize;
    let mut counts = [0_usize; 4];
    let mut state = 0x2026_1210_d1ce_cafe_u64;
    let mut next_u = || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    };

    let res: Vec<f64> = p_target
        .iter()
        .zip(q_draft.iter())
        .map(|(&pi, &qi)| (pi - qi).max(0.0))
        .collect();
    let res_norm: f64 = res.iter().sum();

    for _ in 0..n_samples {
        let u_draft = next_u();
        let mut cdf = 0.0;
        let mut x = 3_usize;
        for (i, &qi) in q_draft.iter().enumerate() {
            cdf += qi;
            if u_draft < cdf {
                x = i;
                break;
            }
        }
        let u_coin = next_u();
        let ratio = p_target[x] / q_draft[x];
        if u_coin < ratio {
            counts[x] += 1;
        } else {
            let u_res = next_u();
            let mut rcdf = 0.0;
            let mut z_tok = 3_usize;
            for (i, &ri) in res.iter().enumerate() {
                rcdf += ri / res_norm;
                if u_res < rcdf {
                    z_tok = i;
                    break;
                }
            }
            counts[z_tok] += 1;
        }
    }

    // True ascending step-down Holm-Bonferroni at FWER alpha = 0.01 (`D22B`)
    let mut tvd = 0.0_f64;
    let nf = n_samples as f64;
    for i in 0..4 {
        let emp = (counts[i] as f64) / nf;
        tvd += 0.5 * (emp - p_target[i]).abs();
    }
    let pvals = two_sided_binomial_z_pvalues(&counts, &p_target)?;
    let holm = holm_bonferroni_stepdown(&pvals, 0.01)?;
    let holm_bonferroni_null_retained = holm.null_retained;

    Ok(SpeculativeVerificationReport {
        frontier_transitions_verified: transitions,
        analytical_max_mass_identity_error: max_ident_err,
        holm_bonferroni_null_retained,
        max_empirical_tvd: tvd,
    })
}

const fn logical_len_mismatch(st: SequenceFrontierState) -> bool {
    st.logical_len() != st.materialized_len()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn verifies_all_490_frontier_transitions_exact_identity_and_holm_bonferroni_gate() {
        let rep = run_full_correctness_and_statistical_gate().unwrap();
        assert_eq!(rep.frontier_transitions_verified, 490);
        assert!(rep.analytical_max_mass_identity_error < 1e-15);
        assert!(rep.holm_bonferroni_null_retained);
        assert!(rep.max_empirical_tvd < 0.015);
    }

    #[test]
    fn d22_holm_stepdown_stops_at_first_non_rejection_for_2126_3832_6042_8000_and_rejects_shifted()
    {
        let null_p = [0.10_f64, 0.20, 0.30, 0.40];
        let pvals = two_sided_binomial_z_pvalues(&[2126, 3832, 6042, 8000], &null_p).unwrap();
        let holm = holm_bonferroni_stepdown(&pvals, 0.01).unwrap();
        assert!(holm.null_retained);
        assert!(holm.rejected_indices.is_empty());

        let bad_pvals = two_sided_binomial_z_pvalues(&[2300, 3700, 6000, 8000], &null_p).unwrap();
        let bad_holm = holm_bonferroni_stepdown(&bad_pvals, 0.01).unwrap();
        assert!(!bad_holm.null_retained);
        assert!(!bad_holm.rejected_indices.is_empty());
    }
}
