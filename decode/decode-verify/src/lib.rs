//! `tensvode-decode-verify` — Lossless speculative rejection verification with strict `u < r`
//! (`p = 0` hard reject) and IEEE-754 FP64 zero-residual (`S_res <= V * 16 * eps_fp64`) fallback
//! to target distribution `p^(64)` without false numerical error.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingRng;
use tensvode_decode_sampling::sample_from_probs_with_u;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerificationOutcome {
    /// Number of accepted draft tokens `a in 0..=k`.
    pub accepted_count: usize,
    /// Sampled correction token (when `a < k`) or bonus token (when `a == k`).
    pub final_token: TokenId,
    /// True if IEEE-754 FP64 `all(p_i <= q_i)` zero-residual safeguard triggered fallback to `p`.
    pub zero_residual_fallback: bool,
}

/// Verifies `k` draft tokens `draft_tokens[0..k]` with draft distributions `draft_probs[0..k]`
/// against target distributions `target_probs[0..k+1]` using explicit uniform draws `u_accept[0..k]`
/// and `u_sample` in `[0.0, 1.0)`.
pub fn verify_speculative_chain_with_draws(
    draft_tokens: &[TokenId],
    draft_probs: &[Vec<f64>],
    target_probs: &[Vec<f64>],
    u_accept: &[f64],
    u_sample: f64,
) -> CoreResult<VerificationOutcome> {
    let k = draft_tokens.len();
    if draft_probs.len() != k || target_probs.len() != k + 1 || u_accept.len() != k {
        return Err(CoreError::InvalidLayout(
            "speculative verify requires k draft distributions and k+1 target distributions",
        ));
    }
    let validate_dist = |dist: &[f64]| -> CoreResult<()> {
        if dist.is_empty() {
            return Err(CoreError::InvalidLayout("empty probability distribution"));
        }
        let mut sum = 0.0_f64;
        for &v in dist {
            if !v.is_finite() || v < 0.0 {
                return Err(CoreError::NumericalFault(
                    "negative or non-finite probability in speculative verify distribution",
                ));
            }
            sum += v;
        }
        if !sum.is_finite() || (sum - 1.0).abs() > 1e-4 {
            return Err(CoreError::NumericalFault(
                "unnormalized probability distribution in speculative verify",
            ));
        }
        Ok(())
    };
    for p in target_probs {
        validate_dist(p)?;
    }
    for q in draft_probs {
        validate_dist(q)?;
    }

    for step in 0..k {
        let c = draft_tokens[step].0 as usize;
        let q_dist = &draft_probs[step];
        let p_dist = &target_probs[step];
        if q_dist.len() != p_dist.len() || c >= p_dist.len() {
            return Err(CoreError::InvalidLayout("draft/target vocab size mismatch"));
        }
        let p_c = p_dist[c];
        let q_c = q_dist[c];
        if !p_c.is_finite() || !q_c.is_finite() || p_c < 0.0 || q_c <= 0.0 {
            return Err(CoreError::NumericalFault(
                "invalid draft or target probability at drafted token",
            ));
        }
        let u = u_accept[step];
        if !u.is_finite() || !(0.0..1.0).contains(&u) {
            return Err(CoreError::NumericalFault("u_accept outside [0.0, 1.0)"));
        }

        let ratio = (p_c / q_c).min(1.0);
        // REDLINE: STRICT `u < ratio`! When p_c == 0.0, ratio == 0.0, and even u == 0.0 gives 0.0 < 0.0 == false!
        if u < ratio {
            continue;
        }

        // Rejected at `step` -> accepted_count = step. Construct FP64 residual max(p - q, 0).
        let vocab = p_dist.len();
        let mut residual = Vec::with_capacity(vocab);
        let mut s_res = 0.0_f64;
        let mut tvd_twice = 0.0_f64;
        for (&pv, &qv) in p_dist.iter().zip(q_dist.iter()) {
            if !pv.is_finite() || !qv.is_finite() || pv < 0.0 || qv < 0.0 {
                return Err(CoreError::NumericalFault(
                    "non-finite probability in residual",
                ));
            }
            let diff = pv - qv;
            if diff > 0.0 {
                residual.push(diff);
                s_res += diff;
            } else {
                residual.push(0.0);
            }
            tvd_twice += diff.abs();
        }
        let tvd = 0.5 * tvd_twice;
        let zero_res_thresh = (vocab as f64) * 16.0 * f64::EPSILON;
        let tvd_identical_thresh = (vocab as f64) * 64.0 * f64::EPSILON;

        if s_res > zero_res_thresh {
            let inv_s = 1.0 / s_res;
            for r in &mut residual {
                *r *= inv_s;
            }
            let z = sample_from_probs_with_u(&residual, u_sample)?;
            return Ok(VerificationOutcome {
                accepted_count: step,
                final_token: z,
                zero_residual_fallback: false,
            });
        } else if tvd <= tvd_identical_thresh {
            // IEEE-754 FP64 Zero-Residual Safeguard:
            // p^(64) and q^(64) are numerically identical up to rounding (`all(p_i <= q_i)`),
            // so fallback directly to target distribution `p_dist` without false numerical error!
            let z = sample_from_probs_with_u(p_dist, u_sample)?;
            return Ok(VerificationOutcome {
                accepted_count: step,
                final_token: z,
                zero_residual_fallback: true,
            });
        } else {
            return Err(CoreError::NumericalFault(
                "degenerate residual distribution with non-vanishing TVD",
            ));
        }
    }

    // All k draft tokens accepted -> sample bonus token from target_probs[k]!
    let bonus = sample_from_probs_with_u(&target_probs[k], u_sample)?;
    Ok(VerificationOutcome {
        accepted_count: k,
        final_token: bonus,
        zero_residual_fallback: false,
    })
}

/// Convenience wrapper drawing uniform variates from `SamplingRng`.
pub fn verify_speculative_chain(
    draft_tokens: &[TokenId],
    draft_probs: &[Vec<f64>],
    target_probs: &[Vec<f64>],
    rng: &mut SamplingRng,
) -> CoreResult<VerificationOutcome> {
    let k = draft_tokens.len();
    let mut u_acc = Vec::with_capacity(k);
    for _ in 0..k {
        u_acc.push(rng.next_f64_unit());
    }
    let u_samp = rng.next_f64_unit();
    verify_speculative_chain_with_draws(draft_tokens, draft_probs, target_probs, &u_acc, u_samp)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn softmax64(logits: &[f64]) -> Vec<f64> {
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = logits.iter().map(|&x| (x - m).exp()).sum();
        let lse = m + s.ln();
        logits.iter().map(|&x| (x - lse).exp()).collect()
    }

    #[test]
    fn strict_u_lt_r_rejects_p_zero_even_when_u_is_zero() {
        // p = [0.0, 1.0], q = [0.5, 0.5], draft proposes token 0, and u_accept = 0.0!
        // Under buggy `u <= r`, 0.0 <= 0.0 would accept illegal token 0!
        // Under strict `u < r`, 0.0 < 0.0 is FALSE -> hard reject, residual = [0.0, 1.0] -> z = TokenId(1)!
        let out = verify_speculative_chain_with_draws(
            &[TokenId(0)],
            &[vec![0.5, 0.5]],
            &[vec![0.0, 1.0], vec![0.2, 0.8]],
            &[0.0],
            0.0,
        )
        .unwrap();
        assert_eq!(out.accepted_count, 0);
        assert_eq!(out.final_token, TokenId(1));
        assert!(!out.zero_residual_fallback);
    }

    #[test]
    fn ieee754_fp64_all_zero_residual_falls_back_to_target_p_without_error() {
        // Deterministically construct `all(p_i < q_i)` in IEEE-754 FP64 where sum(p) < 1.0 < sum(q) by 1 ULP!
        let mut found = false;
        let mut rng = SamplingRng::new(2026_1211);
        for _ in 0..50_000 {
            let base: Vec<f64> = (0..5).map(|_| rng.next_f64_unit() * 4.0 - 2.0).collect();
            let lp: Vec<f64> = base
                .iter()
                .enumerate()
                .map(|(i, &x)| x - 1e-16 * ((i % 2) as f64))
                .collect();
            let lq: Vec<f64> = base
                .iter()
                .enumerate()
                .map(|(i, &x)| x + 1e-16 * (((i + 1) % 2) as f64))
                .collect();
            let pv = softmax64(&lp);
            let qv = softmax64(&lq);
            if pv.iter().zip(qv.iter()).all(|(&pi, &qi)| pi < qi) {
                // Force rejection with u_accept = 0.9999999999999999 >= pv[0]/qv[0]
                let ratio0 = pv[0] / qv[0];
                assert!(ratio0 < 1.0);
                let u_force_reject = 0.5 * (ratio0 + 1.0);
                let out = verify_speculative_chain_with_draws(
                    &[TokenId(0)],
                    &[qv],
                    &[pv.clone(), pv],
                    &[u_force_reject],
                    0.37,
                )
                .unwrap();
                assert_eq!(out.accepted_count, 0);
                assert!(out.zero_residual_fallback);
                found = true;
                break;
            }
        }
        assert!(
            found,
            "expected to hit IEEE-754 FP64 all(p_i < q_i) rounding case"
        );
    }

    #[test]
    fn speculative_rejection_sampling_matches_exact_target_distribution() {
        let p = vec![0.10, 0.55, 0.05, 0.30];
        let q = vec![0.40, 0.20, 0.25, 0.15];
        let mut rng = SamplingRng::new(0xDEC0_DE16);
        let trials = 40_000_usize;
        let mut counts = [0_usize; 4];
        for _ in 0..trials {
            let c = sample_from_probs_with_u(&q, rng.next_f64_unit()).unwrap();
            let res = verify_speculative_chain(
                &[c],
                std::slice::from_ref(&q),
                &[p.clone(), p.clone()],
                &mut rng,
            )
            .unwrap();
            let first_emitted = if res.accepted_count == 1 {
                c
            } else {
                res.final_token
            };
            counts[first_emitted.0 as usize] += 1;
        }
        for (i, &target_p) in p.iter().enumerate() {
            let emp = (counts[i] as f64) / (trials as f64);
            assert!(
                (emp - target_p).abs() < 0.012,
                "token {i}: empirical {emp} deviated from target {target_p}"
            );
        }
    }
}
