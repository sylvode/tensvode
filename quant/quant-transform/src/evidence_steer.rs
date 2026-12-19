//! Adaptive Beta-Gate Hallucination Steering (`residual.evidence_steer.v1`).
//!
//! Applies a groundedness/evidence steering vector strictly gated by
//! `JevMoRDecisionHead.v_truthfulness < threshold`:
//! - When `v_truthfulness >= threshold`: **bit-for-bit zero perturbation** (no arithmetic touched
//!   on the residual hidden vector).
//! - When `v_truthfulness < threshold`: smooth adaptive gate
//!   `beta = beta_max * clamp((threshold - v_truthfulness) / threshold, 0.0, 1.0)` steering the
//!   residual toward grounded evidence adherence (with optional L2 norm preservation).

use tensvode_quant_core::{CoreError, CoreResult, QuantErrorCode};

/// Configuration for `residual.evidence_steer.v1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvidenceSteerConfig {
    /// Groundedness threshold in `(0.0, 1.0]`. Above or equal to this value, perturbation is strictly zero.
    pub threshold: f32,
    /// Maximum adaptive steering amplitude `>= 0.0`.
    pub beta_max: f32,
    /// When `true`, preserves original hidden vector L2 norm after steering.
    pub preserve_norm: bool,
}

impl Default for EvidenceSteerConfig {
    fn default() -> Self {
        Self {
            threshold: 0.65,
            beta_max: 0.25,
            preserve_norm: true,
        }
    }
}

impl EvidenceSteerConfig {
    pub fn validate(&self) -> CoreResult<()> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 || self.threshold > 1.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "residual.evidence_steer.v1",
                format!("threshold must be in (0.0, 1.0], got {}", self.threshold),
            ));
        }
        if !self.beta_max.is_finite() || self.beta_max < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "residual.evidence_steer.v1",
                format!("beta_max must be finite >= 0.0, got {}", self.beta_max),
            ));
        }
        Ok(())
    }
}

/// Telemetry returned by [`apply_evidence_steer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvidenceSteerOutcome {
    pub applied_beta: f32,
    pub perturbed: bool,
    pub pre_norm: f32,
    pub post_norm: f32,
}

/// Applies adaptive beta-gated evidence steering in place on `hidden`.
///
/// Guarantees exact bit-for-bit identity whenever `v_truthfulness >= cfg.threshold` or
/// `cfg.beta_max == 0.0`.
pub fn apply_evidence_steer(
    hidden: &mut [f32],
    steer_vec: &[f32],
    v_truthfulness: f32,
    cfg: &EvidenceSteerConfig,
) -> CoreResult<EvidenceSteerOutcome> {
    cfg.validate()?;
    if hidden.is_empty() || hidden.len() != steer_vec.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "residual.evidence_steer.v1",
            format!(
                "hidden len {} must be non-empty and equal steer_vec len {}",
                hidden.len(),
                steer_vec.len()
            ),
        ));
    }
    if !v_truthfulness.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "residual.evidence_steer.v1",
            "v_truthfulness must be finite",
        ));
    }
    if !hidden.iter().all(|v| v.is_finite()) || !steer_vec.iter().all(|v| v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "residual.evidence_steer.v1",
            "hidden or steer_vec contains NaN/Inf",
        ));
    }

    let pre_norm = hidden
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt() as f32;

    if v_truthfulness >= cfg.threshold || cfg.beta_max == 0.0 {
        // Strict bit-for-bit zero perturbation when grounded!
        return Ok(EvidenceSteerOutcome {
            applied_beta: 0.0,
            perturbed: false,
            pre_norm,
            post_norm: pre_norm,
        });
    }

    let deficit = ((cfg.threshold - v_truthfulness) / cfg.threshold).clamp(0.0, 1.0);
    let beta = cfg.beta_max * deficit;
    for (h, &s) in hidden.iter_mut().zip(steer_vec.iter()) {
        *h += beta * s;
    }

    let mut post_norm_f64 = hidden
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if cfg.preserve_norm && f64::from(pre_norm) > 1e-12 && post_norm_f64 > 1e-12 {
        let scale = (f64::from(pre_norm) / post_norm_f64) as f32;
        for h in hidden.iter_mut() {
            *h *= scale;
        }
        post_norm_f64 = hidden
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
    }

    Ok(EvidenceSteerOutcome {
        applied_beta: beta,
        perturbed: true,
        pre_norm,
        post_norm: post_norm_f64 as f32,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t3_evidence_steer_bit_exact_zero_when_grounded_and_monotonic_when_ungrounded() {
        let orig = vec![0.4_f32, -1.2, 0.75, 0.25, -0.5, 0.9, -0.1, 0.6];
        let steer = vec![0.0_f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let cfg = EvidenceSteerConfig {
            threshold: 0.70,
            beta_max: 0.30,
            preserve_norm: true,
        };

        // Grounded: bit-exact identity
        let mut h_grounded = orig.clone();
        let out_g = apply_evidence_steer(&mut h_grounded, &steer, 0.70, &cfg).unwrap();
        assert!(!out_g.perturbed);
        assert_eq!(out_g.applied_beta, 0.0);
        for (&a, &b) in h_grounded.iter().zip(orig.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "grounded hidden must be bit-exact"
            );
        }

        // Ungrounded: stronger steering at lower truthfulness, norm preserved
        let mut h_mid = orig.clone();
        let out_m = apply_evidence_steer(&mut h_mid, &steer, 0.35, &cfg).unwrap();
        let mut h_low = orig.clone();
        let out_l = apply_evidence_steer(&mut h_low, &steer, 0.0, &cfg).unwrap();
        assert!(out_m.perturbed && out_l.perturbed);
        assert!(out_l.applied_beta > out_m.applied_beta);
        assert!((out_l.post_norm - out_l.pre_norm).abs() < 1e-5);
        assert!(h_low[2] > h_mid[2] && h_mid[2] > orig[2]);
    }
}
