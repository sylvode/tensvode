//! Validated gated writeback (`T09` fix), EMA/frozen stop-grad target encoder, and
//! action-conditioned JEPA predictor with causal transition verification and shuffled-action /
//! mismatched-successor controls (`A4.08`).

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Identifies the exact execution site where a gated writeback is permitted to apply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WritebackSiteId {
    pub layer: usize,
    pub pass: usize,
    pub site_name: String,
}

/// Strictly validated gated residual writeback `hidden[i] += gate * delta[i]` (`T09` fix):
/// - Validates matching site, exact `delta.len() == hidden.len()`, and finiteness BEFORE any mutation.
/// - Guarantees zero-gate (`gate == 0.0`) is bit-for-bit identity on `hidden`.
/// - Guarantees rejected calls leave `hidden` completely unmodified!
pub fn apply_validated_gated_writeback(
    hidden: &mut [f32],
    delta: &[f32],
    gate: f32,
    expected_site: &WritebackSiteId,
    actual_site: &WritebackSiteId,
) -> CoreResult<()> {
    if expected_site != actual_site {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            "",
            Some(actual_site.site_name.clone()),
            Some("writeback_site".to_string()),
            format!("{expected_site:?}"),
            format!("{actual_site:?}"),
            "writeback delta site must exactly match target hidden site",
        )));
    }
    if hidden.is_empty() || delta.len() != hidden.len() {
        return Err(CoreError::InvalidLayout(
            "gated writeback rejected: delta.len() != hidden.len()",
        ));
    }
    if !gate.is_finite()
        || hidden.iter().any(|v| !v.is_finite())
        || delta.iter().any(|v| !v.is_finite())
    {
        return Err(CoreError::NumericalFault(
            "gated writeback rejected: non-finite hidden, delta, or gate",
        ));
    }
    // Exact zero-gate bit-for-bit identity (preserves -0.0 and exact IEEE-754 bits).
    if gate == 0.0 {
        return Ok(());
    }
    for (h, &d) in hidden.iter_mut().zip(delta.iter()) {
        *h += gate * d;
    }
    Ok(())
}

/// Update policy for the stop-grad target encoder in JEPA training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetEncoderMode {
    /// Target encoder parameters are frozen and never updated during training.
    Frozen,
    /// Target encoder tracks online parameters via exponential moving average `decay * tgt + (1-decay) * online`.
    Ema { decay: f32 },
}

/// Stop-grad target encoder mapping raw hidden states into JEPA latent target space.
#[derive(Clone, Debug, PartialEq)]
pub struct StopGradTargetEncoder {
    pub input_dim: usize,
    pub latent_dim: usize,
    pub proj: Vec<f32>, // [latent_dim, input_dim]
    pub bias: Vec<f32>, // [latent_dim]
    pub mode: TargetEncoderMode,
    pub ema_updates: u64,
}

impl StopGradTargetEncoder {
    pub fn try_new(
        input_dim: usize,
        latent_dim: usize,
        mode: TargetEncoderMode,
        seed: u64,
    ) -> CoreResult<Self> {
        if input_dim == 0 || latent_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "StopGradTargetEncoder requires positive dimensions",
            ));
        }
        if let TargetEncoderMode::Ema { decay } = mode {
            if !decay.is_finite() || !(0.0..1.0).contains(&decay) {
                return Err(CoreError::Config("EMA decay must be finite in [0.0, 1.0)"));
            }
        }
        let scale = (1.0_f32 / (input_dim as f32).sqrt()).min(0.5);
        let mut proj = vec![0.0_f32; latent_dim * input_dim];
        for r in 0..latent_dim {
            for c in 0..input_dim {
                proj[r * input_dim + c] = if r == c {
                    1.0_f32
                } else {
                    let k = ((r * 97 + c * 31) as u64).wrapping_add(seed);
                    ((k as f32) * 0.17).sin() * scale * 0.25
                };
            }
        }
        Ok(Self {
            input_dim,
            latent_dim,
            proj,
            bias: vec![0.0_f32; latent_dim],
            mode,
            ema_updates: 0,
        })
    }

    /// Pure stop-grad forward projection `z = x @ proj^T + bias` (zero gradients computed).
    pub fn encode_stop_grad(&self, state: &[f32]) -> CoreResult<Vec<f32>> {
        if state.len() != self.input_dim {
            return Err(CoreError::InvalidLayout(
                "StopGradTargetEncoder input dimension mismatch",
            ));
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite input to StopGradTargetEncoder",
            ));
        }
        let mut out = self.bias.clone();
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.proj[r * self.input_dim..(r + 1) * self.input_dim];
            let dot: f32 = row.iter().zip(state.iter()).map(|(&w, &x)| w * x).sum();
            *slot += dot;
        }
        Ok(out)
    }

    /// Applies an EMA update from online encoder weights, or performs a strict no-op when `Frozen`.
    pub fn step_ema_from_online(
        &mut self,
        online_proj: &[f32],
        online_bias: &[f32],
    ) -> CoreResult<bool> {
        if online_proj.len() != self.proj.len() || online_bias.len() != self.bias.len() {
            return Err(CoreError::InvalidLayout(
                "online encoder weight shape mismatch in step_ema_from_online",
            ));
        }
        if online_proj.iter().any(|v| !v.is_finite()) || online_bias.iter().any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "non-finite online encoder parameters in step_ema_from_online",
            ));
        }
        match self.mode {
            TargetEncoderMode::Frozen => Ok(false),
            TargetEncoderMode::Ema { decay } => {
                let one_minus = 1.0_f32 - decay;
                for (t, &o) in self.proj.iter_mut().zip(online_proj.iter()) {
                    *t = decay * *t + one_minus * o;
                }
                for (t, &o) in self.bias.iter_mut().zip(online_bias.iter()) {
                    *t = decay * *t + one_minus * o;
                }
                self.ema_updates += 1;
                Ok(true)
            }
        }
    }
}

/// Causal transition record binding pre-action state `t`, action `a_t`, and explicit successor `t+1`.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalJepaTransition {
    pub trajectory_id: u64,
    pub step_t: u64,
    /// Step index at which `state_t` and `action_emb` features were observed (MUST be `<= step_t`).
    pub feature_observed_step: u64,
    /// Explicit successor step index (MUST be `> step_t`).
    pub successor_step: u64,
    /// Explicit successor trajectory ID (MUST equal `trajectory_id`; rejects cross-trajectory leaks!).
    pub successor_trajectory_id: u64,
    /// True if any post-action outcome/exit-code leaked into `state_t` or `action_emb` (MUST be false!).
    pub contains_future_outcome: bool,
    pub state_t: Vec<f32>,
    pub action_emb: Vec<f32>,
    pub successor_state: Vec<f32>,
}

impl CausalJepaTransition {
    /// Rejects future/successor leakage, non-causal timestamps, and cross-trajectory splicing!
    pub fn validate_causal(&self) -> CoreResult<()> {
        if self.contains_future_outcome {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("jepa_causal_transition".to_string()),
                "pre-action visible features only",
                "contains_future_outcome=true",
                "strip post-action verifier/successor outcomes from inference inputs",
            )));
        }
        if self.feature_observed_step > self.step_t {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("feature_observed_step".to_string()),
                format!("<= step_t ({})", self.step_t),
                format!("{}", self.feature_observed_step),
                "future feature leak detected: feature_observed_step > step_t",
            )));
        }
        if self.successor_step <= self.step_t {
            return Err(CoreError::InvalidLayout(
                "invalid JEPA transition: successor_step must be strictly > step_t",
            ));
        }
        if self.successor_trajectory_id != self.trajectory_id {
            return Err(CoreError::InvalidLayout(
                "invalid JEPA transition: successor crosses trajectory boundary",
            ));
        }
        if self.state_t.iter().any(|v| !v.is_finite())
            || self.action_emb.iter().any(|v| !v.is_finite())
            || self.successor_state.iter().any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "non-finite vectors in CausalJepaTransition",
            ));
        }
        Ok(())
    }
}

/// Control evaluation report comparing real-action prediction against shuffled-action and
/// mismatched-successor negative controls (`A4.08`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JepaControlEvalReport {
    pub sample_count: usize,
    pub real_action_mse: f64,
    pub shuffled_action_mse: f64,
    pub mismatched_successor_mse: f64,
    pub real_action_cosine: f64,
    pub shuffled_action_cosine: f64,
    pub mismatched_successor_cosine: f64,
    pub real_beats_shuffled: bool,
    pub real_beats_mismatched_successor: bool,
}

/// Action-conditioned JEPA latent predictor (`z_hat_{t+1} = W_z z_t + W_a a_t + b`) paired with
/// a [`StopGradTargetEncoder`].
#[derive(Clone, Debug, PartialEq)]
pub struct ActionConditionedJepaHead {
    pub latent_dim: usize,
    pub action_dim: usize,
    pub w_z: Vec<f32>,
    pub w_a: Vec<f32>,
    pub bias: Vec<f32>,
}

impl ActionConditionedJepaHead {
    pub fn try_new(latent_dim: usize, action_dim: usize) -> CoreResult<Self> {
        if latent_dim == 0 || action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "ActionConditionedJepaHead requires positive dimensions",
            ));
        }
        let mut w_z = vec![0.0_f32; latent_dim * latent_dim];
        for i in 0..latent_dim {
            w_z[i * latent_dim + i] = 1.0;
        }
        Ok(Self {
            latent_dim,
            action_dim,
            w_z,
            w_a: vec![0.0_f32; latent_dim * action_dim],
            bias: vec![0.0_f32; latent_dim],
        })
    }

    pub fn predict_latent(&self, z_t: &[f32], action_emb: &[f32]) -> CoreResult<Vec<f32>> {
        if z_t.len() != self.latent_dim || action_emb.len() != self.action_dim {
            return Err(CoreError::InvalidLayout(
                "ActionConditionedJepaHead predict_latent dimension mismatch",
            ));
        }
        let mut out = self.bias.clone();
        for (i, slot) in out.iter_mut().enumerate() {
            let rz = &self.w_z[i * self.latent_dim..(i + 1) * self.latent_dim];
            let ra = &self.w_a[i * self.action_dim..(i + 1) * self.action_dim];
            let dz: f32 = rz.iter().zip(z_t.iter()).map(|(&a, &b)| a * b).sum();
            let da: f32 = ra.iter().zip(action_emb.iter()).map(|(&a, &b)| a * b).sum();
            *slot += dz + da;
        }
        Ok(out)
    }

    /// Runs one causal-checked SGD step against stop-grad target embeddings from `target_encoder`.
    pub fn train_transition_step(
        &mut self,
        sample: &CausalJepaTransition,
        target_encoder: &StopGradTargetEncoder,
        lr: f32,
    ) -> CoreResult<f32> {
        sample.validate_causal()?;
        if !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config("JEPA learning rate must be finite > 0"));
        }
        let z_t = target_encoder.encode_stop_grad(&sample.state_t)?;
        let z_next = target_encoder.encode_stop_grad(&sample.successor_state)?;
        let pred = self.predict_latent(&z_t, &sample.action_emb)?;
        let inv_d = 2.0_f32 / (self.latent_dim as f32);
        let mut loss = 0.0_f32;
        for i in 0..self.latent_dim {
            let diff = pred[i] - z_next[i];
            loss += diff * diff / (self.latent_dim as f32);
            let g = diff * inv_d;
            self.bias[i] -= lr * g;
            for j in 0..self.latent_dim {
                self.w_z[i * self.latent_dim + j] -= lr * g * z_t[j];
            }
            for k in 0..self.action_dim {
                self.w_a[i * self.action_dim + k] -= lr * g * sample.action_emb[k];
            }
        }
        Ok(loss)
    }

    /// Evaluates real actions vs cyclically shuffled actions vs cyclically mismatched successors.
    pub fn evaluate_controls(
        &self,
        samples: &[CausalJepaTransition],
        target_encoder: &StopGradTargetEncoder,
    ) -> CoreResult<JepaControlEvalReport> {
        if samples.len() < 2 {
            return Err(CoreError::Config(
                "JEPA control evaluation requires >= 2 causal transitions",
            ));
        }
        for s in samples {
            s.validate_causal()?;
        }
        let n = samples.len();
        let mut z_ts = Vec::with_capacity(n);
        let mut z_nexts = Vec::with_capacity(n);
        for s in samples {
            z_ts.push(target_encoder.encode_stop_grad(&s.state_t)?);
            z_nexts.push(target_encoder.encode_stop_grad(&s.successor_state)?);
        }

        let score_pair = |pred: &[f32], target: &[f32]| -> (f64, f64) {
            let mse: f64 = pred
                .iter()
                .zip(target)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / (pred.len() as f64);
            let dot: f64 = pred
                .iter()
                .zip(target)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let np = pred
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            let nt = target
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            (mse, dot / (np * nt))
        };

        let (mut r_mse, mut r_cos) = (0.0_f64, 0.0_f64);
        let (mut sh_mse, mut sh_cos) = (0.0_f64, 0.0_f64);
        let (mut mm_mse, mut mm_cos) = (0.0_f64, 0.0_f64);

        for i in 0..n {
            let deranged = (i + 1) % n;
            let p_real = self.predict_latent(&z_ts[i], &samples[i].action_emb)?;
            let p_shuf = self.predict_latent(&z_ts[i], &samples[deranged].action_emb)?;

            let (m1, c1) = score_pair(&p_real, &z_nexts[i]);
            let (m2, c2) = score_pair(&p_shuf, &z_nexts[i]);
            let (m3, c3) = score_pair(&p_real, &z_nexts[deranged]);

            r_mse += m1;
            r_cos += c1;
            sh_mse += m2;
            sh_cos += c2;
            mm_mse += m3;
            mm_cos += c3;
        }

        let nf = n as f64;
        let real_action_mse = r_mse / nf;
        let shuffled_action_mse = sh_mse / nf;
        let mismatched_successor_mse = mm_mse / nf;
        Ok(JepaControlEvalReport {
            sample_count: n,
            real_action_mse,
            shuffled_action_mse,
            mismatched_successor_mse,
            real_action_cosine: r_cos / nf,
            shuffled_action_cosine: sh_cos / nf,
            mismatched_successor_cosine: mm_cos / nf,
            real_beats_shuffled: real_action_mse < shuffled_action_mse,
            real_beats_mismatched_successor: real_action_mse < mismatched_successor_mse,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::compose_heads::{
        JevCandidateScoringHead, RawActionScores, calibrate_once,
        compute_holdout_calibration_metrics, evaluate_calibrated_confidence,
        verify_single_temperature_calibration,
    };

    #[test]
    fn t_a4_08_pos() {
        // 1. T10 single-temperature calibration gives exact 0.731059 at logits=[2, 0], T=2!
        let mut head = JevCandidateScoringHead::new_zero_init(2, 2, 2.0);
        head.proj_hidden = vec![1.0, 0.0, 0.0, 1.0];
        let raw = head
            .score_candidates_raw(&[2.0, 0.0], &[vec![1.0, 0.0], vec![0.0, 1.0]])
            .unwrap();
        assert_eq!(raw.as_slice(), &[2.0_f32, 0.0_f32]);

        let cal = calibrate_once(&raw, head.calibration_temp).unwrap();
        let expected_p0 = 1.0_f64 / (1.0 + (-1.0_f64).exp()); // 0.7310585786...
        assert!(
            (f64::from(cal.as_slice()[0]) - expected_p0).abs() < 1e-5,
            "got {} expected {expected_p0}",
            cal.as_slice()[0]
        );
        // Legacy pipeline (score_candidates -> evaluate_calibrated_confidence) also scales ONCE!
        let raw_vec = head
            .score_candidates(&[2.0, 0.0], &[vec![1.0, 0.0], vec![0.0, 1.0]])
            .unwrap();
        let conf = evaluate_calibrated_confidence(&raw_vec, head.calibration_temp, 0.75);
        assert!((f64::from(conf.top1_prob) - expected_p0).abs() < 1e-5);
        assert!(cal.should_abstain(0.75));
        assert!(!cal.should_abstain(0.70));

        // Brier score & ECE on holdout
        let raw_b = RawActionScores::try_new(vec![0.0, 2.0]).unwrap();
        let cal_b = calibrate_once(&raw_b, 2.0).unwrap();
        let metrics = compute_holdout_calibration_metrics(&[(cal, 0), (cal_b, 1)], 5).unwrap();
        assert_eq!(metrics.sample_count, 2);
        assert!((metrics.accuracy - 1.0).abs() < 1e-12);
        assert!(metrics.brier_score >= 0.0 && metrics.brier_score < 0.2);
        assert!(metrics.ece >= 0.0 && metrics.ece <= 1.0);

        // 2. Zero-gate writeback is bit-for-bit identity on hidden!
        let site = WritebackSiteId {
            layer: 3,
            pass: 0,
            site_name: "post_norm".to_string(),
        };
        let orig = vec![0.5_f32, -0.0_f32, 1.25, -2.5];
        let mut hidden = orig.clone();
        apply_validated_gated_writeback(&mut hidden, &[9.0, 8.0, 7.0, 6.0], 0.0, &site, &site)
            .unwrap();
        assert_eq!(
            hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 3. Action-conditioned JEPA + EMA/Frozen stop-grad target encoder: real action beats shuffled!
        let mut tgt_enc =
            StopGradTargetEncoder::try_new(3, 3, TargetEncoderMode::Ema { decay: 0.99 }, 11)
                .unwrap();
        let frozen_enc =
            StopGradTargetEncoder::try_new(3, 3, TargetEncoderMode::Frozen, 11).unwrap();
        let mut frozen_copy = frozen_enc.clone();
        assert!(
            !frozen_copy
                .step_ema_from_online(&[2.0; 9], &[1.0; 3])
                .unwrap()
        );
        assert_eq!(frozen_copy.proj, frozen_enc.proj); // Frozen target encoder stays bit-identical!

        // Ground truth dynamics: s_{t+1} = s_t + B * a_t
        let transitions = vec![
            CausalJepaTransition {
                trajectory_id: 1,
                step_t: 0,
                feature_observed_step: 0,
                successor_step: 1,
                successor_trajectory_id: 1,
                contains_future_outcome: false,
                state_t: vec![0.2, -0.1, 0.3],
                action_emb: vec![1.0, 0.0],
                successor_state: vec![1.2, -0.1, 0.3],
            },
            CausalJepaTransition {
                trajectory_id: 1,
                step_t: 1,
                feature_observed_step: 1,
                successor_step: 2,
                successor_trajectory_id: 1,
                contains_future_outcome: false,
                state_t: vec![-0.4, 0.5, -0.2],
                action_emb: vec![0.0, 1.0],
                successor_state: vec![-0.4, 0.5, 0.8],
            },
            CausalJepaTransition {
                trajectory_id: 2,
                step_t: 0,
                feature_observed_step: 0,
                successor_step: 1,
                successor_trajectory_id: 2,
                contains_future_outcome: false,
                state_t: vec![0.5, 0.2, -0.5],
                action_emb: vec![-1.0, 0.5],
                successor_state: vec![-0.5, 0.2, 0.0],
            },
        ];

        let mut jepa = ActionConditionedJepaHead::try_new(3, 2).unwrap();
        for _ in 0..120 {
            for tr in &transitions {
                jepa.train_transition_step(tr, &tgt_enc, 0.1).unwrap();
            }
        }
        // EMA update moves target encoder slightly toward online weights
        let mut online_p = tgt_enc.proj.clone();
        online_p[0] += 0.1;
        assert!(
            tgt_enc
                .step_ema_from_online(&online_p, &tgt_enc.bias.clone())
                .unwrap()
        );
        assert_eq!(tgt_enc.ema_updates, 1);

        let report = jepa.evaluate_controls(&transitions, &tgt_enc).unwrap();
        assert!(report.real_beats_shuffled);
        assert!(report.real_beats_mismatched_successor);
        assert!(report.real_action_mse < report.shuffled_action_mse * 0.1);
    }

    #[test]
    fn t_a4_08_neg() {
        // 1. Double-temperature calibrated probabilities rejected by verification guard!
        let raw = RawActionScores::try_new(vec![2.0, 0.0]).unwrap();
        let double_temp_probs = calibrate_once(&raw, 4.0).unwrap(); // T*T = 4.0 instead of T = 2.0
        assert!(
            verify_single_temperature_calibration(&raw, double_temp_probs.as_slice(), 2.0).is_err()
        );

        // 2. Wrong delta length or site mismatch rejected WITHOUT mutating hidden!
        let site_a = WritebackSiteId {
            layer: 1,
            pass: 0,
            site_name: "attn_out".to_string(),
        };
        let site_b = WritebackSiteId {
            layer: 2,
            pass: 0,
            site_name: "attn_out".to_string(),
        };
        let orig_hidden = vec![1.0_f32, 2.0, 3.0, 4.0];
        let mut h = orig_hidden.clone();
        assert!(
            apply_validated_gated_writeback(&mut h, &[0.1, 0.2, 0.3], 0.5, &site_a, &site_a)
                .is_err()
        );
        assert_eq!(h, orig_hidden);
        assert!(
            apply_validated_gated_writeback(&mut h, &[0.1, 0.2, 0.3, 0.4], 0.5, &site_a, &site_b)
                .is_err()
        );
        assert_eq!(h, orig_hidden);

        // 3. Future/successor leak rejected by JEPA trainer & validator!
        let enc = StopGradTargetEncoder::try_new(2, 2, TargetEncoderMode::Frozen, 1).unwrap();
        let mut jepa = ActionConditionedJepaHead::try_new(2, 2).unwrap();

        let future_outcome_leak = CausalJepaTransition {
            trajectory_id: 1,
            step_t: 2,
            feature_observed_step: 2,
            successor_step: 3,
            successor_trajectory_id: 1,
            contains_future_outcome: true, // LEAK!
            state_t: vec![0.1, 0.2],
            action_emb: vec![1.0, 0.0],
            successor_state: vec![0.3, 0.4],
        };
        assert_eq!(
            jepa.train_transition_step(&future_outcome_leak, &enc, 0.05)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        let future_timestamp_leak = CausalJepaTransition {
            feature_observed_step: 3, // observed AFTER step_t=2!
            contains_future_outcome: false,
            ..future_outcome_leak.clone()
        };
        assert_eq!(
            jepa.train_transition_step(&future_timestamp_leak, &enc, 0.05)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        let cross_traj_successor = CausalJepaTransition {
            feature_observed_step: 2,
            contains_future_outcome: false,
            successor_trajectory_id: 99, // wrong trajectory!
            ..future_outcome_leak
        };
        assert!(
            jepa.train_transition_step(&cross_traj_successor, &enc, 0.05)
                .is_err()
        );
    }
}
