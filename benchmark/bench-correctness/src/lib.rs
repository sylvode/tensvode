//! `tensvode-bench-correctness` — 490-state Frontier Protocol oracle, analytical micro-vocab
//! unbiased speculative probability identity enumeration, and pre-registered Holm-Bonferroni
//! multiple-hypothesis statistical regression gate.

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

    // Two-sided z-statistics sorted descending for step-down Holm-Bonferroni at FWER alpha = 0.01
    let mut z_scores = Vec::with_capacity(4);
    let mut tvd = 0.0_f64;
    let nf = n_samples as f64;
    for i in 0..4 {
        let emp = (counts[i] as f64) / nf;
        tvd += 0.5 * (emp - p_target[i]).abs();
        let se = (p_target[i] * (1.0 - p_target[i]) / nf).sqrt();
        z_scores.push((emp - p_target[i]).abs() / se);
    }
    z_scores.sort_by(|a, b| b.total_cmp(a));
    // Critical two-sided normal z values for alpha / (4 - rank): alpha=0.01 -> 0.0025 (z=3.023), 0.0033 (z=2.935), 0.005 (z=2.807), 0.01 (z=2.576)
    let holm_z_thresholds = [3.023_f64, 2.935, 2.807, 2.576];
    let holm_bonferroni_null_retained = z_scores
        .iter()
        .zip(holm_z_thresholds.iter())
        .all(|(&z, &crit)| z <= crit);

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
}
