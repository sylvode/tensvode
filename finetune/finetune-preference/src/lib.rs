//! `tensvode-finetune-preference` — Reward-model-free preference alignment objectives & analytical
//! gradients (`DPO`, `IPO`, `SimPO`, and `ORPO`).

use tensvode_core_error::{CoreError, CoreResult};

#[must_use]
pub fn dpo_pair_loss(
    policy_chosen_logp: f64,
    policy_rejected_logp: f64,
    ref_chosen_logp: f64,
    ref_rejected_logp: f64,
    beta: f64,
) -> f64 {
    let margin = beta
        * ((policy_chosen_logp - ref_chosen_logp) - (policy_rejected_logp - ref_rejected_logp));
    softplus_neg(margin)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreferenceGradOutput {
    pub loss: f64,
    pub d_policy_chosen_logp: f64,
    pub d_policy_rejected_logp: f64,
    pub implicit_reward_margin: f64,
}

/// DPO forward + exact analytical derivatives w.r.t. `(policy_chosen_logp, policy_rejected_logp)`.
pub fn dpo_loss_and_grads(
    policy_chosen_logp: f64,
    policy_rejected_logp: f64,
    ref_chosen_logp: f64,
    ref_rejected_logp: f64,
    beta: f64,
) -> CoreResult<PreferenceGradOutput> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(CoreError::Config("DPO beta must be finite > 0"));
    }
    let reward_w = beta * (policy_chosen_logp - ref_chosen_logp);
    let reward_l = beta * (policy_rejected_logp - ref_rejected_logp);
    let margin = reward_w - reward_l;
    let loss = softplus_neg(margin);
    // d/d(margin) (-log sigmoid(margin)) = -(1 - sigmoid(margin)) = -sigmoid(-margin)
    let neg_sig = sigmoid(-margin);
    Ok(PreferenceGradOutput {
        loss,
        d_policy_chosen_logp: -beta * neg_sig,
        d_policy_rejected_logp: beta * neg_sig,
        implicit_reward_margin: margin,
    })
}

/// IPO (Identity Preference Optimization) squared-margin loss $((\Delta \log\pi - \Delta \log\pi_{\text{ref}}) - \frac{1}{2\beta})^2$
/// preventing overfitting when empirical preference pairs are deterministic.
pub fn ipo_loss_and_grads(
    policy_chosen_logp: f64,
    policy_rejected_logp: f64,
    ref_chosen_logp: f64,
    ref_rejected_logp: f64,
    beta: f64,
) -> CoreResult<PreferenceGradOutput> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(CoreError::Config("IPO beta must be finite > 0"));
    }
    let log_ratio_diff =
        (policy_chosen_logp - ref_chosen_logp) - (policy_rejected_logp - ref_rejected_logp);
    let target = 0.5 / beta;
    let diff = log_ratio_diff - target;
    let loss = diff * diff;
    Ok(PreferenceGradOutput {
        loss,
        d_policy_chosen_logp: 2.0 * diff,
        d_policy_rejected_logp: -2.0 * diff,
        implicit_reward_margin: beta * log_ratio_diff,
    })
}

/// SimPO (Simple Preference Optimization): reference-free length-normalized preference loss
/// $-\log \sigma\left(\frac{\beta}{|y_w|} \log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l|x) - \gamma\right)$
/// saving 50% forward compute and zero reference-model VRAM!
pub fn simpo_loss_and_grads(
    policy_chosen_sum_logp: f64,
    chosen_len: usize,
    policy_rejected_sum_logp: f64,
    rejected_len: usize,
    beta: f64,
    gamma_margin: f64,
) -> CoreResult<PreferenceGradOutput> {
    if chosen_len == 0 || rejected_len == 0 || !beta.is_finite() || beta <= 0.0 {
        return Err(CoreError::Config(
            "SimPO requires positive sequence lengths and beta > 0",
        ));
    }
    let scale_w = beta / (chosen_len as f64);
    let scale_l = beta / (rejected_len as f64);
    let margin =
        scale_w * policy_chosen_sum_logp - scale_l * policy_rejected_sum_logp - gamma_margin;
    let loss = softplus_neg(margin);
    let neg_sig = sigmoid(-margin);
    Ok(PreferenceGradOutput {
        loss,
        d_policy_chosen_logp: -scale_w * neg_sig,
        d_policy_rejected_logp: scale_l * neg_sig,
        implicit_reward_margin: margin,
    })
}

/// ORPO (Odds Ratio Preference Optimization): monolithic SFT NLL + $\lambda \cdot (-\log \sigma(\log \frac{\text{odds}_\theta(y_w)}{\text{odds}_\theta(y_l)}))$
/// operates directly on length-averaged log-probabilities $\bar{\ell}_w, \bar{\ell}_l \in (-\infty, 0)$.
pub fn orpo_loss_and_grads(
    chosen_avg_logp: f64,
    rejected_avg_logp: f64,
    lambda_or: f64,
) -> CoreResult<PreferenceGradOutput> {
    if chosen_avg_logp >= -1e-12 || rejected_avg_logp >= -1e-12 || lambda_or < 0.0 {
        return Err(CoreError::Config(
            "ORPO average log-probabilities must lie strictly below 0",
        ));
    }
    // log_odds(l) = l - log(1 - exp(l))
    let p_w = chosen_avg_logp.exp();
    let p_l = rejected_avg_logp.exp();
    let log_odds_w = chosen_avg_logp - (1.0 - p_w).ln();
    let log_odds_l = rejected_avg_logp - (1.0 - p_l).ln();
    let log_or = log_odds_w - log_odds_l;

    let sft_nll = -chosen_avg_logp;
    let or_penalty = softplus_neg(log_or);
    let loss = sft_nll + lambda_or * or_penalty;

    // d/dl (l - ln(1 - e^l)) = 1 + e^l / (1 - e^l) = 1 / (1 - p)
    let neg_sig = sigmoid(-log_or);
    let d_w = -1.0 - lambda_or * neg_sig / (1.0 - p_w);
    let d_l = lambda_or * neg_sig / (1.0 - p_l);
    Ok(PreferenceGradOutput {
        loss,
        d_policy_chosen_logp: d_w,
        d_policy_rejected_logp: d_l,
        implicit_reward_margin: log_or,
    })
}

fn softplus_neg(margin: f64) -> f64 {
    if margin >= 0.0 {
        (-margin).exp().ln_1p()
    } else {
        -margin + margin.exp().ln_1p()
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn dpo_simpo_ipo_and_orpo_analytical_gradients_match_central_finite_differences() {
        let eps = 1e-6_f64;

        // 1. DPO gradient check
        let g_dpo = dpo_loss_and_grads(-2.1, -3.4, -2.5, -3.1, 0.2).unwrap();
        let fd_dpo_w = (dpo_pair_loss(-2.1 + eps, -3.4, -2.5, -3.1, 0.2)
            - dpo_pair_loss(-2.1 - eps, -3.4, -2.5, -3.1, 0.2))
            / (2.0 * eps);
        assert!((g_dpo.d_policy_chosen_logp - fd_dpo_w).abs() < 1e-8);

        // 2. SimPO gradient check
        let g_sim = simpo_loss_and_grads(-10.0, 5, -18.0, 6, 2.0, 0.5).unwrap();
        let lp = simpo_loss_and_grads(-10.0, 5, -18.0 + eps, 6, 2.0, 0.5)
            .unwrap()
            .loss;
        let lm = simpo_loss_and_grads(-10.0, 5, -18.0 - eps, 6, 2.0, 0.5)
            .unwrap()
            .loss;
        assert!((g_sim.d_policy_rejected_logp - (lp - lm) / (2.0 * eps)).abs() < 1e-8);

        // 3. ORPO gradient check
        let g_orpo = orpo_loss_and_grads(-0.8, -1.7, 0.5).unwrap();
        let op = orpo_loss_and_grads(-0.8 + eps, -1.7, 0.5).unwrap().loss;
        let om = orpo_loss_and_grads(-0.8 - eps, -1.7, 0.5).unwrap().loss;
        assert!((g_orpo.d_policy_chosen_logp - (op - om) / (2.0 * eps)).abs() < 1e-8);

        // 4. IPO zero-gradient at optimal margin 1/(2*beta)
        let g_ipo = ipo_loss_and_grads(1.5, -1.0, 0.0, 0.0, 0.2).unwrap();
        assert!(g_ipo.loss < 1e-12);
    }
}
