// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! `tensvode-distillation-feature` — Intermediate `LayerTapSpec` hidden-layer linear projection,
//! cosine alignment, and MiniLM-style token-relation Gram matrix transfer.

pub mod compose_bridge;
pub mod cross_bridge;
pub mod repr_health;
pub use compose_bridge::{
    ActionConditionedJepaPredictor, JepaMetrics, LowRankFeatureBridge, checked_effective_rank,
    compute_effective_rank,
};
pub use cross_bridge::{
    BridgeControlReport, BridgeEvalVariant, BridgeVariantScore, GatedBridgeFwdBwd,
    GatedLowRankBridge, SpanAlignmentRecord, evaluate_bridge_controls,
};
pub use repr_health::{
    DEFAULT_MAX_GRAM_DIM, DEFAULT_MAX_GRAM_WORK, ReprHealthConfig, ReprHealthStatus, ReprSiteKind,
    SiteCaptureInput, SiteReprHealthReport, evaluate_paired_repr_health,
    exact_centered_covariance_spectrum,
};

use tensvode_core_error::{CoreError, CoreResult};

#[must_use]
pub fn hidden_mse_loss(teacher_h: &[f32], student_proj_h: &[f32]) -> f64 {
    if teacher_h.is_empty() || teacher_h.len() != student_proj_h.len() {
        return 0.0;
    }
    let sq: f64 = teacher_h
        .iter()
        .zip(student_proj_h.iter())
        .map(|(&t, &s)| {
            let d = f64::from(t) - f64::from(s);
            d * d
        })
        .sum();
    sq / (teacher_h.len() as f64)
}

#[derive(Clone, Debug, PartialEq)]
pub struct FeatureProjectionBackward {
    pub loss: f64,
    pub d_student_h: Vec<f32>, // [tokens, student_dim]
    pub d_proj_w: Vec<f32>,    // [student_dim, teacher_dim]
}

/// Projects student hidden states $H_S \in \mathbb{R}^{T \times D_S}$ via $W_P \in \mathbb{R}^{D_S \times D_T}$
/// into teacher dimension $D_T$ and computes exact MSE loss + `(d_student_h, d_proj_w)` gradients!
pub fn projected_hidden_mse_and_grad(
    student_h: &[f32],
    proj_w: &[f32],
    teacher_h: &[f32],
    tokens: usize,
    student_dim: usize,
    teacher_dim: usize,
) -> CoreResult<FeatureProjectionBackward> {
    if tokens == 0
        || student_dim == 0
        || teacher_dim == 0
        || student_h.len() != tokens * student_dim
        || proj_w.len() != student_dim * teacher_dim
        || teacher_h.len() != tokens * teacher_dim
    {
        return Err(CoreError::InvalidLayout(
            "projected_hidden_mse_and_grad shape mismatch",
        ));
    }

    let inv_n = 1.0 / ((tokens * teacher_dim) as f64);
    let mut diff = vec![0.0_f64; tokens * teacher_dim];
    let mut sq_sum = 0.0_f64;

    for t in 0..tokens {
        for dt in 0..teacher_dim {
            let mut pred = 0.0_f64;
            for ds in 0..student_dim {
                pred += f64::from(student_h[t * student_dim + ds])
                    * f64::from(proj_w[ds * teacher_dim + dt]);
            }
            let err = pred - f64::from(teacher_h[t * teacher_dim + dt]);
            diff[t * teacher_dim + dt] = err;
            sq_sum += err * err;
        }
    }

    let scale = 2.0 * inv_n;
    let mut d_student_h = vec![0.0_f32; tokens * student_dim];
    for t in 0..tokens {
        for ds in 0..student_dim {
            let mut acc = 0.0_f64;
            for dt in 0..teacher_dim {
                acc += diff[t * teacher_dim + dt] * f64::from(proj_w[ds * teacher_dim + dt]);
            }
            d_student_h[t * student_dim + ds] = (scale * acc) as f32;
        }
    }

    let mut d_proj_w = vec![0.0_f32; student_dim * teacher_dim];
    for ds in 0..student_dim {
        for dt in 0..teacher_dim {
            let mut acc = 0.0_f64;
            for t in 0..tokens {
                acc += f64::from(student_h[t * student_dim + ds]) * diff[t * teacher_dim + dt];
            }
            d_proj_w[ds * teacher_dim + dt] = (scale * acc) as f32;
        }
    }

    Ok(FeatureProjectionBackward {
        loss: sq_sum * inv_n,
        d_student_h,
        d_proj_w,
    })
}

/// Dimension-agnostic token-to-token normalized self-relation Gram transfer loss:
/// compares $R_S = \hat{H}_S \hat{H}_S^T \in \mathbb{R}^{T \times T}$ directly against $R_T = \hat{H}_T \hat{H}_T^T$
/// requiring ZERO projection matrix even when `student_dim!= teacher_dim`!
pub fn token_relation_gram_loss(
    teacher_h: &[f32],
    teacher_dim: usize,
    student_h: &[f32],
    student_dim: usize,
    tokens: usize,
) -> CoreResult<f64> {
    if tokens == 0
        || teacher_dim == 0
        || student_dim == 0
        || teacher_h.len() != tokens * teacher_dim
        || student_h.len() != tokens * student_dim
    {
        return Err(CoreError::InvalidLayout(
            "token_relation_gram_loss shape mismatch",
        ));
    }
    let norm_rows = |h: &[f32], dim: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; tokens * dim];
        for t in 0..tokens {
            let row = &h[t * dim..(t + 1) * dim];
            let l2 = row
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            for c in 0..dim {
                out[t * dim + c] = f64::from(row[c]) / l2;
            }
        }
        out
    };
    let ht = norm_rows(teacher_h, teacher_dim);
    let hs = norm_rows(student_h, student_dim);

    let mut mse = 0.0_f64;
    for i in 0..tokens {
        for j in 0..tokens {
            let mut rt = 0.0_f64;
            for c in 0..teacher_dim {
                rt += ht[i * teacher_dim + c] * ht[j * teacher_dim + c];
            }
            let mut rs = 0.0_f64;
            for c in 0..student_dim {
                rs += hs[i * student_dim + c] * hs[j * student_dim + c];
            }
            let d = rs - rt;
            mse += d * d;
        }
    }
    Ok(mse / ((tokens * tokens) as f64))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn projected_hidden_mse_grads_match_fd_and_gram_relation_bridges_unequal_hidden_dims() {
        let s_h = vec![0.5_f32, -0.4, 0.8, 0.2]; // T=2, Ds=2
        let w_p = vec![0.6_f32, -0.1, 0.3, 0.2, 0.7, -0.5]; // Ds=2 -> Dt=3
        let t_h = vec![0.4_f32, 0.2, -0.1, 0.7, -0.3, 0.5]; // T=2, Dt=3

        let bwd = projected_hidden_mse_and_grad(&s_h, &w_p, &t_h, 2, 2, 3).unwrap();
        let eps = 1e-3_f32;
        let mut wp_plus = w_p.clone();
        wp_plus[0] += eps;
        let lp = projected_hidden_mse_and_grad(&s_h, &wp_plus, &t_h, 2, 2, 3)
            .unwrap()
            .loss;
        let mut wp_minus = w_p;
        wp_minus[0] -= eps;
        let lm = projected_hidden_mse_and_grad(&s_h, &wp_minus, &t_h, 2, 2, 3)
            .unwrap()
            .loss;
        let fd = (lp - lm) / (2.0 * f64::from(eps));
        assert!((f64::from(bwd.d_proj_w[0]) - fd).abs() < 1e-3);

        // Identical geometry across Ds=2 and Dt=3 (zero-padded 3rd coord) yields zero Gram relation loss!
        let t_iso = vec![0.5_f32, -0.4, 0.0, 0.8, 0.2, 0.0];
        let rel_loss = token_relation_gram_loss(&t_iso, 3, &s_h, 2, 2).unwrap();
        assert!(rel_loss < 1e-12);
    }
}
