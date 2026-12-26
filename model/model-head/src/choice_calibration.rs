//! Two-stage cascade choice calibration (`D09`, `§6.5`, `§9.1`, `A-N4-03`, `C11`).
//!
//! Binds Stage-1 direct temperature and Stage-2 post-forecast conditional calibration to the exact
//! 9-tuple [`CalibrationSliceKey`]:
//! `(model_content_digest, device, quant, tap_site, domain, k_bucket, predictor_kind, goal_mode, cost_spec_digest)`
//! - Applies temperature scaling **EXACTLY ONCE** via [`UncalibratedStageScores`].
//! - Invalidates automatically on any digest, quant, tap, predictor, goal-mode, or cost-spec drift.
//! - Forces `Shadow` / `Abstain` fallback whenever slice coverage is missing, under-sampled, or
//!   out-of-range (`A-N4-03`, `C11`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{
    CostNormalizationSpec, MAX_ACTION_CANDIDATES_WIRE, is_valid_lower_sha256,
    is_valid_wire_id_token, sha256_hex,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CascadeCalibrationStage {
    Stage1Direct,
    Stage2PostForecast,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictorCalibrationKind {
    DirectOnly,
    LinearV3,
    JamLiberoSmall,
    JamRoboTwinBase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalCalibrationMode {
    DirectPolicy,
    GoalConditioned,
    GoalFreeValue,
}

/// Maps candidate count `K in 2..=255` into canonical `K` calibration buckets (`§6.5`).
pub fn canonical_k_bucket(k: usize) -> CoreResult<String> {
    match k {
        2..=4 => Ok("k2_4".to_string()),
        5..=8 => Ok("k5_8".to_string()),
        9..=16 => Ok("k9_16".to_string()),
        17..=32 => Ok("k17_32".to_string()),
        33..=64 => Ok("k33_64".to_string()),
        65..=MAX_ACTION_CANDIDATES_WIRE => Ok("k65_255".to_string()),
        _ => Err(CoreError::InvalidLayout(
            "canonical_k_bucket requires candidate count K in 2..=255",
        )),
    }
}

/// Computes canonical SHA-256 digest of [`CostNormalizationSpec`] + whether the cost-free fallback
/// policy is active (`§3.3`, `C11`: cost-weighted and cost-free modes NEVER share a calibrator).
pub fn compute_cost_spec_digest(
    cost_spec: &CostNormalizationSpec,
    cost_free_mode_active: bool,
) -> CoreResult<String> {
    cost_spec.validate()?;
    let payload = if cost_free_mode_active {
        "cost_policy=cost_free_v1".to_string()
    } else {
        format!(
            "cost_policy=weighted_v1:ref={:.8}:cap={:.8}:lambda={:.8}",
            cost_spec.reference_ms, cost_spec.cap, cost_spec.lambda_action
        )
    };
    Ok(sha256_hex(payload.as_bytes()))
}

/// Exact 9-tuple calibration binding key (`§6.5`, `A-N4-03`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CalibrationSliceKey {
    pub model_content_digest: String,
    pub device: String,
    pub quant: String,
    pub tap_site: String,
    pub domain: String,
    pub k_bucket: String,
    pub predictor_kind: PredictorCalibrationKind,
    pub goal_mode: GoalCalibrationMode,
    pub cost_spec_digest: String,
}

impl CalibrationSliceKey {
    pub fn validate(&self) -> CoreResult<()> {
        if !is_valid_lower_sha256(&self.model_content_digest)
            || !is_valid_lower_sha256(&self.cost_spec_digest)
        {
            return Err(CoreError::ArtifactVerify(
                "CalibrationSliceKey requires lowercase 64-hex model_content_digest and cost_spec_digest",
            ));
        }
        for tok in [
            &self.device,
            &self.quant,
            &self.tap_site,
            &self.domain,
            &self.k_bucket,
        ] {
            if !is_valid_wire_id_token(tok) {
                return Err(CoreError::Config(
                    "invalid token field in CalibrationSliceKey",
                ));
            }
        }
        if self.predictor_kind == PredictorCalibrationKind::DirectOnly
            && self.goal_mode != GoalCalibrationMode::DirectPolicy
        {
            return Err(CoreError::Config(
                "DirectOnly calibrator key must use DirectPolicy goal_mode",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn slice_id(&self) -> String {
        format!(
            "{}::{}::{}::{}::{}::{}::{:?}::{:?}::{}",
            self.model_content_digest,
            self.device,
            self.quant,
            self.tap_site,
            self.domain,
            self.k_bucket,
            self.predictor_kind,
            self.goal_mode,
            self.cost_spec_digest
        )
    }
}

/// Type-level guard wrapping raw unscaled scores so temperature can NEVER be applied twice (`A-N4-03`).
#[derive(Clone, Debug, PartialEq)]
pub struct UncalibratedStageScores {
    raw_scores: Vec<f64>,
    legal_mask: Vec<bool>,
}

impl UncalibratedStageScores {
    pub fn try_new(raw_scores: Vec<f64>, legal_mask: Vec<bool>) -> CoreResult<Self> {
        if raw_scores.len() < 2
            || raw_scores.len() > MAX_ACTION_CANDIDATES_WIRE
            || raw_scores.len() != legal_mask.len()
        {
            return Err(CoreError::InvalidLayout(
                "UncalibratedStageScores requires 2..=255 candidates matching legal_mask",
            ));
        }
        if raw_scores.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite raw score in UncalibratedStageScores",
            ));
        }
        if legal_mask.iter().filter(|&&ok| ok).count() < 2 {
            return Err(CoreError::InvalidLayout(
                "UncalibratedStageScores requires at least 2 legal candidates",
            ));
        }
        Ok(Self {
            raw_scores,
            legal_mask,
        })
    }

    #[must_use]
    pub fn raw_scores(&self) -> &[f64] {
        &self.raw_scores
    }

    #[must_use]
    pub fn legal_mask(&self) -> &[bool] {
        &self.legal_mask
    }
}

/// Single calibration training observation bound to a `trajectory_id` for split isolation (`§6.1`).
#[derive(Clone, Debug)]
pub struct CalibrationFitSample {
    pub trajectory_id: String,
    pub scores: UncalibratedStageScores,
    pub acceptable_indices: Vec<usize>,
}

/// Fitted slice calibrator entry with empirical reliability bins and OOD spread envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibratedSliceEntry {
    pub stage: CascadeCalibrationStage,
    pub key: CalibrationSliceKey,
    pub temperature: f64,
    pub sample_count: usize,
    pub ece: f64,
    pub brier_score: f64,
    /// Empirical reliability `p_correct` per top-1 probability quintile `[0..5]`.
    pub reliability_bins: [f64; 5],
    /// Observed `(min_spread, max_spread)` of `(top1_raw - mean_legal_raw)` during calibration fit.
    pub min_observed_spread: f64,
    pub max_observed_spread: f64,
    pub calibrator_digest: String,
}

/// Outcome of applying [`CascadeChoiceCalibrator`]: either a verified single-temperature calibrated
/// distribution + `p_correct` + `calibrator_digest`, or a fail-closed `Shadow`/`Abstain` gate (`A-N4-03`, `C11`).
#[derive(Clone, Debug, PartialEq)]
pub enum CalibrationApplyOutcome {
    Calibrated {
        choice_probs: Vec<f64>,
        top1_index: usize,
        top2_margin: f64,
        entropy_nats: f64,
        p_correct: f64,
        applied_temperature: f64,
        calibrator_digest: String,
    },
    ForceAbstainOrShadow {
        reason: String,
    },
}

/// Two-stage cascade calibrator keeping Stage-1 (`calibrate_base`) and Stage-2 (`calibrate_cascade`)
/// trajectory sets strictly isolated (`§6.1`, `§6.5`, `A-N4-03`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CascadeChoiceCalibrator {
    pub model_content_digest: String,
    pub min_required_samples: usize,
    pub ood_spread_tolerance_factor: f64,
    pub allow_cross_fit: bool,
    stage1_trajectories: BTreeSet<String>,
    stage2_trajectories: BTreeSet<String>,
    stage1_slices: BTreeMap<CalibrationSliceKey, CalibratedSliceEntry>,
    stage2_slices: BTreeMap<CalibrationSliceKey, CalibratedSliceEntry>,
}

impl CascadeChoiceCalibrator {
    pub fn try_new(
        model_content_digest: impl Into<String>,
        min_required_samples: usize,
        allow_cross_fit: bool,
    ) -> CoreResult<Self> {
        let digest = model_content_digest.into();
        if !is_valid_lower_sha256(&digest) || min_required_samples == 0 {
            return Err(CoreError::Config(
                "CascadeChoiceCalibrator requires valid 64-hex model_content_digest and min_required_samples >= 1",
            ));
        }
        Ok(Self {
            model_content_digest: digest,
            min_required_samples,
            ood_spread_tolerance_factor: 3.0,
            allow_cross_fit,
            stage1_trajectories: BTreeSet::new(),
            stage2_trajectories: BTreeSet::new(),
            stage1_slices: BTreeMap::new(),
            stage2_slices: BTreeMap::new(),
        })
    }

    /// Verifies this calibrator still matches `active_model_content_digest`; any weight, quant, or
    /// routing mutation invalidates all slices (`§6.4`, `§9.1`).
    pub fn verify_model_digest(&self, active_model_content_digest: &str) -> CoreResult<()> {
        if self.model_content_digest != active_model_content_digest {
            return Err(CoreError::ArtifactVerify(
                "stale CascadeChoiceCalibrator rejected: model_content_digest mismatch",
            ));
        }
        Ok(())
    }

    pub fn fit_stage1_direct(
        &mut self,
        key: CalibrationSliceKey,
        samples: &[CalibrationFitSample],
    ) -> CoreResult<CalibratedSliceEntry> {
        key.validate()?;
        if key.model_content_digest != self.model_content_digest
            || key.predictor_kind != PredictorCalibrationKind::DirectOnly
        {
            return Err(CoreError::ArtifactVerify(
                "Stage-1 calibration key mismatch against model_content_digest or DirectOnly predictor",
            ));
        }
        if !self.allow_cross_fit
            && samples
                .iter()
                .any(|s| self.stage2_trajectories.contains(&s.trajectory_id))
        {
            return Err(CoreError::ArtifactVerify(
                "trajectory leakage between calibrate_base (Stage 1) and calibrate_cascade (Stage 2)",
            ));
        }
        let entry = fit_slice_entry(CascadeCalibrationStage::Stage1Direct, &key, samples)?;
        for s in samples {
            self.stage1_trajectories.insert(s.trajectory_id.clone());
        }
        self.stage1_slices.insert(key, entry.clone());
        Ok(entry)
    }

    pub fn fit_stage2_cascade(
        &mut self,
        key: CalibrationSliceKey,
        samples: &[CalibrationFitSample],
    ) -> CoreResult<CalibratedSliceEntry> {
        key.validate()?;
        if key.model_content_digest != self.model_content_digest
            || key.predictor_kind == PredictorCalibrationKind::DirectOnly
        {
            return Err(CoreError::ArtifactVerify(
                "Stage-2 cascade calibration requires non-Direct predictor_kind and matching model_content_digest",
            ));
        }
        if !self.allow_cross_fit
            && samples
                .iter()
                .any(|s| self.stage1_trajectories.contains(&s.trajectory_id))
        {
            return Err(CoreError::ArtifactVerify(
                "trajectory leakage between calibrate_base (Stage 1) and calibrate_cascade (Stage 2)",
            ));
        }
        let entry = fit_slice_entry(CascadeCalibrationStage::Stage2PostForecast, &key, samples)?;
        for s in samples {
            self.stage2_trajectories.insert(s.trajectory_id.clone());
        }
        self.stage2_slices.insert(key, entry.clone());
        Ok(entry)
    }

    pub fn apply_stage1_direct(
        &self,
        active_model_digest: &str,
        key: &CalibrationSliceKey,
        uncalibrated: &UncalibratedStageScores,
    ) -> CalibrationApplyOutcome {
        self.apply_internal(
            active_model_digest,
            key,
            uncalibrated,
            &self.stage1_slices,
            "stage1_direct",
        )
    }

    pub fn apply_stage2_cascade(
        &self,
        active_model_digest: &str,
        key: &CalibrationSliceKey,
        uncalibrated: &UncalibratedStageScores,
    ) -> CalibrationApplyOutcome {
        self.apply_internal(
            active_model_digest,
            key,
            uncalibrated,
            &self.stage2_slices,
            "stage2_cascade",
        )
    }

    fn apply_internal(
        &self,
        active_model_digest: &str,
        key: &CalibrationSliceKey,
        uncalibrated: &UncalibratedStageScores,
        table: &BTreeMap<CalibrationSliceKey, CalibratedSliceEntry>,
        label: &str,
    ) -> CalibrationApplyOutcome {
        if active_model_digest != self.model_content_digest
            || key.model_content_digest != self.model_content_digest
        {
            return CalibrationApplyOutcome::ForceAbstainOrShadow {
                reason: format!("{label}_stale_model_content_digest"),
            };
        }
        let Some(entry) = table.get(key) else {
            return CalibrationApplyOutcome::ForceAbstainOrShadow {
                reason: format!("{label}_missing_calibration_slice"),
            };
        };
        if entry.sample_count < self.min_required_samples {
            return CalibrationApplyOutcome::ForceAbstainOrShadow {
                reason: format!("{label}_insufficient_calibration_coverage"),
            };
        }

        let spread = compute_legal_spread(&uncalibrated.raw_scores, &uncalibrated.legal_mask);
        let width = (entry.max_observed_spread - entry.min_observed_spread).max(0.25);
        let margin = width * self.ood_spread_tolerance_factor;
        if spread < entry.min_observed_spread - margin
            || spread > entry.max_observed_spread + margin
        {
            return CalibrationApplyOutcome::ForceAbstainOrShadow {
                reason: format!("{label}_score_distribution_out_of_range"),
            };
        }

        // Apply temperature `entry.temperature` EXACTLY ONCE via stable FP64 softmax!
        let Ok(probs) = masked_temperature_softmax(
            &uncalibrated.raw_scores,
            &uncalibrated.legal_mask,
            entry.temperature,
        ) else {
            return CalibrationApplyOutcome::ForceAbstainOrShadow {
                reason: format!("{label}_numerical_fault"),
            };
        };

        let mut top1_idx = 0_usize;
        let mut top1_p = -1.0_f64;
        let mut top2_p = 0.0_f64;
        let mut tie_at_top = false;
        let mut entropy = 0.0_f64;
        for (i, (&p, &ok)) in probs.iter().zip(uncalibrated.legal_mask.iter()).enumerate() {
            if !ok {
                continue;
            }
            if p > 1e-15 {
                entropy -= p * p.ln();
            }
            if (p - top1_p).abs() <= 1e-12 {
                tie_at_top = true;
            } else if p > top1_p {
                if top1_p >= 0.0 {
                    top2_p = top1_p;
                }
                top1_p = p;
                top1_idx = i;
                tie_at_top = false;
            } else if p > top2_p {
                top2_p = p;
            }
        }
        if tie_at_top {
            return CalibrationApplyOutcome::ForceAbstainOrShadow {
                reason: format!("{label}_tied_top_probability"),
            };
        }

        let bin = ((top1_p * 5.0).floor() as usize).min(4);
        let p_correct = (0.5 * top1_p + 0.5 * entry.reliability_bins[bin]).clamp(0.0, 1.0);

        CalibrationApplyOutcome::Calibrated {
            choice_probs: probs,
            top1_index: top1_idx,
            top2_margin: (top1_p - top2_p).max(0.0),
            entropy_nats: entropy,
            p_correct,
            applied_temperature: entry.temperature,
            calibrator_digest: entry.calibrator_digest.clone(),
        }
    }
}

/// Verifies externally emitted probabilities match **single** temperature scaling `T` on raw scores
/// and were NOT scaled a second time (`T^2`) (`A-N4-03`).
pub fn verify_single_cascade_temperature(
    uncalibrated: &UncalibratedStageScores,
    observed_probs: &[f64],
    expected_temperature: f64,
) -> CoreResult<()> {
    let single = masked_temperature_softmax(
        &uncalibrated.raw_scores,
        &uncalibrated.legal_mask,
        expected_temperature,
    )?;
    if observed_probs.len() != single.len() {
        return Err(CoreError::InvalidLayout(
            "calibrated probability length mismatch",
        ));
    }
    for (&obs, &exp) in observed_probs.iter().zip(single.iter()) {
        if !obs.is_finite() || (obs - exp).abs() > 1e-6 {
            return Err(CoreError::ArtifactVerify(
                "observed choice_prob disagrees with single-temperature scaling (double scaling rejected)",
            ));
        }
    }
    Ok(())
}

fn masked_temperature_softmax(
    raw_scores: &[f64],
    legal_mask: &[bool],
    temperature: f64,
) -> CoreResult<Vec<f64>> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(CoreError::NumericalFault(
            "calibration temperature must be > 0",
        ));
    }
    let mut max_scaled = f64::NEG_INFINITY;
    for (&s, &ok) in raw_scores.iter().zip(legal_mask.iter()) {
        if ok {
            max_scaled = max_scaled.max(s / temperature);
        }
    }
    let mut exps = vec![0.0_f64; raw_scores.len()];
    let mut sum = 0.0_f64;
    for i in 0..raw_scores.len() {
        if legal_mask[i] {
            let e = ((raw_scores[i] / temperature) - max_scaled).exp();
            exps[i] = e;
            sum += e;
        }
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(CoreError::NumericalFault("degenerate softmax sum"));
    }
    Ok(exps.into_iter().map(|e| e / sum).collect())
}

fn compute_legal_spread(raw_scores: &[f64], legal_mask: &[bool]) -> f64 {
    let mut max_s = f64::NEG_INFINITY;
    let mut sum_s = 0.0_f64;
    let mut cnt = 0_usize;
    for (&s, &ok) in raw_scores.iter().zip(legal_mask.iter()) {
        if ok {
            max_s = max_s.max(s);
            sum_s += s;
            cnt += 1;
        }
    }
    if cnt == 0 {
        0.0
    } else {
        max_s - (sum_s / (cnt as f64))
    }
}

fn fit_slice_entry(
    stage: CascadeCalibrationStage,
    key: &CalibrationSliceKey,
    samples: &[CalibrationFitSample],
) -> CoreResult<CalibratedSliceEntry> {
    if samples.is_empty() {
        return Err(CoreError::Config(
            "cannot fit calibration slice on empty samples",
        ));
    }
    for s in samples {
        if s.trajectory_id.trim().is_empty() || s.acceptable_indices.is_empty() {
            return Err(CoreError::Config(
                "CalibrationFitSample requires non-empty trajectory_id and acceptable_indices",
            ));
        }
        for &idx in &s.acceptable_indices {
            if idx >= s.scores.raw_scores.len() || !s.scores.legal_mask[idx] {
                return Err(CoreError::InvalidLayout(
                    "CalibrationFitSample acceptable index out of bounds or masked",
                ));
            }
        }
    }

    // Deterministic log-spaced temperature grid minimizing acceptable-set NLL `-log sum_{i in A} p_i(T)`.
    const TEMP_GRID: [f64; 25] = [
        0.20, 0.25, 0.32, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.25, 1.40, 1.60, 1.85,
        2.15, 2.50, 3.00, 3.60, 4.30, 5.20, 6.30, 7.60, 9.00, 10.5,
    ];
    let mut best_temp = 1.0_f64;
    let mut best_nll = f64::INFINITY;
    for &t in &TEMP_GRID {
        let mut nll = 0.0_f64;
        for s in samples {
            let probs = masked_temperature_softmax(&s.scores.raw_scores, &s.scores.legal_mask, t)?;
            let mass: f64 = s
                .acceptable_indices
                .iter()
                .map(|&i| probs[i])
                .sum::<f64>()
                .clamp(1e-15, 1.0);
            nll -= mass.ln();
        }
        if nll < best_nll {
            best_nll = nll;
            best_temp = t;
        }
    }

    let mut min_spread = f64::INFINITY;
    let mut max_spread = f64::NEG_INFINITY;
    let mut bin_cnt = [0_usize; 5];
    let mut bin_hit = [0.0_f64; 5];
    let mut bin_conf = [0.0_f64; 5];
    let mut brier_sum = 0.0_f64;

    for s in samples {
        let sp = compute_legal_spread(&s.scores.raw_scores, &s.scores.legal_mask);
        min_spread = min_spread.min(sp);
        max_spread = max_spread.max(sp);
        let probs =
            masked_temperature_softmax(&s.scores.raw_scores, &s.scores.legal_mask, best_temp)?;
        let mut top1_i = 0_usize;
        let mut top1_p = -1.0_f64;
        for (i, (&p, &ok)) in probs.iter().zip(s.scores.legal_mask.iter()).enumerate() {
            if ok && p > top1_p {
                top1_p = p;
                top1_i = i;
            }
        }
        let hit = if s.acceptable_indices.contains(&top1_i) {
            1.0_f64
        } else {
            0.0_f64
        };
        brier_sum += (top1_p - hit).powi(2);
        let b = ((top1_p * 5.0).floor() as usize).min(4);
        bin_cnt[b] += 1;
        bin_hit[b] += hit;
        bin_conf[b] += top1_p;
    }

    let n = samples.len() as f64;
    let mut ece = 0.0_f64;
    let mut reliability_bins = [0.0_f64; 5];
    for b in 0..5 {
        if bin_cnt[b] > 0 {
            let acc = bin_hit[b] / (bin_cnt[b] as f64);
            let conf = bin_conf[b] / (bin_cnt[b] as f64);
            reliability_bins[b] = acc;
            ece += ((bin_cnt[b] as f64) / n) * (acc - conf).abs();
        } else {
            reliability_bins[b] = (b as f64 + 0.5) / 5.0;
        }
    }

    let meta = format!(
        "stage={stage:?}:slice={}:T={best_temp:.6}:n={}:ece={ece:.6}",
        key.slice_id(),
        samples.len()
    );
    let calibrator_digest = sha256_hex(meta.as_bytes());

    Ok(CalibratedSliceEntry {
        stage,
        key: key.clone(),
        temperature: best_temp,
        sample_count: samples.len(),
        ece,
        brier_score: brier_sum / n,
        reliability_bins,
        min_observed_spread: min_spread,
        max_observed_spread: max_spread,
        calibrator_digest,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_n4_03_and_c11_cascade_calibrator_single_temp_digest_invalidation_and_ood_abstain() {
        let model_sha = "a".repeat(64);
        let cost_spec = CostNormalizationSpec::default();
        let cost_dig = compute_cost_spec_digest(&cost_spec, false).unwrap();
        let cost_free_dig = compute_cost_spec_digest(&cost_spec, true).unwrap();
        assert_ne!(cost_dig, cost_free_dig);

        let k1 = CalibrationSliceKey {
            model_content_digest: model_sha.clone(),
            device: "cuda".into(),
            quant: "tvqpack_v5".into(),
            tap_site: "loop1.raw_h1".into(),
            domain: "ci".into(),
            k_bucket: canonical_k_bucket(3).unwrap(),
            predictor_kind: PredictorCalibrationKind::DirectOnly,
            goal_mode: GoalCalibrationMode::DirectPolicy,
            cost_spec_digest: cost_dig.clone(),
        };
        let k2 = CalibrationSliceKey {
            predictor_kind: PredictorCalibrationKind::JamLiberoSmall,
            goal_mode: GoalCalibrationMode::GoalFreeValue,
            ..k1.clone()
        };

        let mut cal = CascadeChoiceCalibrator::try_new(&model_sha, 4, false).unwrap();
        let s1_samples: Vec<CalibrationFitSample> = (0..6)
            .map(|i| CalibrationFitSample {
                trajectory_id: format!("cal_base_{i}"),
                scores: UncalibratedStageScores::try_new(
                    vec![2.4 + (i as f64) * 0.05, 0.8, 0.2],
                    vec![true, true, true],
                )
                .unwrap(),
                acceptable_indices: vec![0],
            })
            .collect();
        let e1 = cal.fit_stage1_direct(k1.clone(), &s1_samples).unwrap();
        assert!(e1.temperature > 0.0);

        // Reusing a Stage-1 trajectory in Stage-2 MUST fail closed (`§6.1` calibration split isolation)!
        assert!(
            cal.fit_stage2_cascade(k2.clone(), &s1_samples[..4])
                .is_err()
        );

        let s2_samples: Vec<CalibrationFitSample> = (0..6)
            .map(|i| CalibrationFitSample {
                trajectory_id: format!("cal_cascade_{i}"),
                scores: UncalibratedStageScores::try_new(
                    vec![0.4, 1.9 + (i as f64) * 0.04, 0.1],
                    vec![true, true, true],
                )
                .unwrap(),
                acceptable_indices: vec![1],
            })
            .collect();
        let e2 = cal.fit_stage2_cascade(k2.clone(), &s2_samples).unwrap();
        assert_ne!(e1.calibrator_digest, e2.calibrator_digest);

        // Apply Stage 1 & verify temperature was applied EXACTLY ONCE (double scaling fails verification!)
        let test_scores =
            UncalibratedStageScores::try_new(vec![2.5, 0.9, 0.2], vec![true, true, true]).unwrap();
        let out1 = cal.apply_stage1_direct(&model_sha, &k1, &test_scores);
        let CalibrationApplyOutcome::Calibrated {
            choice_probs,
            applied_temperature,
            p_correct,
            calibrator_digest,
            ..
        } = out1
        else {
            panic!("expected calibrated outcome");
        };
        assert!((0.0..=1.0).contains(&p_correct));
        assert_eq!(calibrator_digest, e1.calibrator_digest);
        verify_single_cascade_temperature(&test_scores, &choice_probs, applied_temperature)
            .unwrap();
        if (applied_temperature - 1.0).abs() > 1e-3 {
            assert!(
                verify_single_cascade_temperature(
                    &test_scores,
                    &choice_probs,
                    applied_temperature * applied_temperature
                )
                .is_err()
            );
        }

        // Negative controls (`A-N4-03`, `C11`):
        // 1. Model digest drift invalidates calibration -> ForceAbstainOrShadow
        assert!(matches!(
            cal.apply_stage1_direct(&"b".repeat(64), &k1, &test_scores),
            CalibrationApplyOutcome::ForceAbstainOrShadow { .. }
        ));
        // 2. Uncalibrated K bucket (`k17_32`) or switched cost_spec_digest -> ForceAbstainOrShadow
        let mut uncal_k = k1.clone();
        uncal_k.k_bucket = canonical_k_bucket(19).unwrap();
        assert!(matches!(
            cal.apply_stage1_direct(&model_sha, &uncal_k, &test_scores),
            CalibrationApplyOutcome::ForceAbstainOrShadow { .. }
        ));
        let mut cost_switched = k2.clone();
        cost_switched.cost_spec_digest = cost_free_dig;
        assert!(matches!(
            cal.apply_stage2_cascade(&model_sha, &cost_switched, &test_scores),
            CalibrationApplyOutcome::ForceAbstainOrShadow { .. }
        ));
        // 3. Out-of-range extreme score spread -> ForceAbstainOrShadow
        let ood_scores =
            UncalibratedStageScores::try_new(vec![250.0, -250.0, -250.0], vec![true, true, true])
                .unwrap();
        assert!(matches!(
            cal.apply_stage1_direct(&model_sha, &k1, &ood_scores),
            CalibrationApplyOutcome::ForceAbstainOrShadow { .. }
        ));
    }
}
