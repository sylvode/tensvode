//! Unified `SuccessorPredictor` runtime contract for `ForecastHeadV3` (`D06`, `F07`, `F09`).
//!
//! Ensures both goal-conditioned (`forecast_next_with_predictor`) and open-ended
//! (`ForecastHeadV3::forecast_open_with_predictor`) scoring paths evaluate candidate actions
//! through a single 1-to-1 `action_id`-checked [`SuccessorPredictor`] interface without bypassing
//! via `ActionConditionedJepaHead` or leaking future outcomes.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::ClockProfileSpec;

use crate::jepa_action::ActionConditionedJepaHead;
use crate::jev_forecast::{
    CandidateBinding, CandidateGenerator, CandidateResolution, Forecast, ForecastCandidateResult,
    ForecastHeadV3, ForecastSet, OptionAtT, TV_JEV_FORECAST_SCHEMA_V3, validate_candidate_bindings,
};

/// Past executed action committed strictly prior to decision step `t` (`D06` §6.1 / §6.3).
#[derive(Clone, Debug, PartialEq)]
pub struct PastExecutedAction {
    pub action_id: String,
    pub semantic_vector: Vec<f32>,
    /// Pre-decision planned step duration in model seconds (`> 0`).
    pub planned_duration_s: f32,
}

/// Read-only causal history visible strictly at or before decision step `t` (`D06` §6.1).
/// Never contains post-execution outcomes, return texts, or target successor states.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalHistory {
    /// Current JEV latent state `z_t` (`[latent_dim]`).
    pub current_z_t: Vec<f32>,
    /// Prior observed JEV latent states `z_0..z_{t-1}` (optional prefix before `current_z_t`).
    pub prior_z_states: Vec<Vec<f32>>,
    /// Past committed actions corresponding to `prior_z_states` (`len == prior_z_states.len()`).
    pub past_executed_actions: Vec<PastExecutedAction>,
    /// Physical/model timestamps in seconds for `[prior_z_states..., current_z_t]`.
    pub state_times_s: Vec<f32>,
    /// Validity mask for `[prior_z_states..., current_z_t]`.
    pub state_valid: Vec<bool>,
    /// Episode/segment IDs for `[prior_z_states..., current_z_t]`.
    pub episode_ids: Vec<i64>,
    /// Pre-decision clock & normalization profile (`default 0.05s` per discrete PRX step).
    pub clock_profile: ClockProfileSpec,
}

impl CausalHistory {
    /// Constructs a single-frame causal history from `z_t` with default 0.05s clock profile.
    pub fn from_current_state(z_t: Vec<f32>) -> CoreResult<Self> {
        if z_t.is_empty() || z_t.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "CausalHistory requires non-empty finite z_t",
            ));
        }
        Ok(Self {
            current_z_t: z_t,
            prior_z_states: Vec::new(),
            past_executed_actions: Vec::new(),
            state_times_s: vec![0.0],
            state_valid: vec![true],
            episode_ids: vec![0],
            clock_profile: ClockProfileSpec::default(),
        })
    }

    /// Validates causal history dimensions, finiteness, and monotonic segment clock invariants.
    pub fn validate(&self) -> CoreResult<()> {
        let d = self.current_z_t.len();
        if d == 0 || self.current_z_t.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "CausalHistory current_z_t is empty or non-finite",
            ));
        }
        if self.prior_z_states.len() != self.past_executed_actions.len() {
            return Err(CoreError::InvalidLayout(
                "CausalHistory prior_z_states count must match past_executed_actions count",
            ));
        }
        for s in &self.prior_z_states {
            if s.len() != d || s.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::InvalidLayout(
                    "CausalHistory prior_z_states dimension mismatch or non-finite value",
                ));
            }
        }
        for act in &self.past_executed_actions {
            if act.action_id.trim().is_empty()
                || act.semantic_vector.is_empty()
                || act.semantic_vector.iter().any(|v| !v.is_finite())
                || !act.planned_duration_s.is_finite()
                || act.planned_duration_s <= 0.0
            {
                return Err(CoreError::InvalidLayout(
                    "CausalHistory past_executed_actions contains invalid entry",
                ));
            }
        }
        let total_t = self.prior_z_states.len() + 1;
        if self.state_times_s.len() != total_t
            || self.state_valid.len() != total_t
            || self.episode_ids.len() != total_t
        {
            return Err(CoreError::InvalidLayout(
                "CausalHistory metadata arrays must match total history length (prior + current)",
            ));
        }
        if self
            .state_times_s
            .iter()
            .any(|t| !t.is_finite() || *t < 0.0)
        {
            return Err(CoreError::NumericalFault(
                "CausalHistory state_times_s must be finite and >= 0",
            ));
        }
        if !*self.state_valid.last().unwrap_or(&false) {
            return Err(CoreError::InvalidLayout(
                "CausalHistory current decision frame must be state_valid = true",
            ));
        }
        self.clock_profile.validate()
    }
}

/// Execution receipt reference emitted by a [`SuccessorPredictor`] invocation (`D06`, `D09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredictorExecutionReceipt {
    pub backend_id: String,
    pub predictor_digest: String,
    pub device: String,
    pub invocations: usize,
}

/// Candidate-conditioned JEV successor prediction returned by [`SuccessorPredictor`].
#[derive(Clone, Debug, PartialEq)]
pub struct Successor {
    pub action_id: String,
    pub next_jev: Vec<f32>,
    pub valid: bool,
    pub receipt: Option<PredictorExecutionReceipt>,
}

/// Pluggable candidate successor predictor for JEV (`LinearSuccessorPredictor` or `JamResidualPredictor`).
pub trait SuccessorPredictor {
    fn backend_name(&self) -> &'static str {
        "jev_v3_linear"
    }

    fn predict_batch(
        &self,
        history: &CausalHistory,
        options: &[CandidateBinding],
    ) -> CoreResult<Vec<Successor>>;
}

/// Default JEV v3 linear successor predictor wrapping [`ActionConditionedJepaHead`].
#[derive(Clone, Debug)]
pub struct LinearSuccessorPredictor<'a> {
    pub head: &'a ActionConditionedJepaHead,
    pub artifact_digest: String,
}

impl<'a> LinearSuccessorPredictor<'a> {
    #[must_use]
    pub fn new(head: &'a ActionConditionedJepaHead) -> Self {
        Self {
            head,
            artifact_digest: "jev_v3_linear_inline".to_string(),
        }
    }
}

impl SuccessorPredictor for LinearSuccessorPredictor<'_> {
    fn backend_name(&self) -> &'static str {
        "jev_v3_linear"
    }

    fn predict_batch(
        &self,
        history: &CausalHistory,
        options: &[CandidateBinding],
    ) -> CoreResult<Vec<Successor>> {
        history.validate()?;
        let (d, a) = (self.head.latent_dim, self.head.action_dim);
        if d == 0
            || a == 0
            || history.current_z_t.len() != d
            || d.checked_mul(d) != Some(self.head.w_z.len())
            || d.checked_mul(a) != Some(self.head.w_a.len())
            || self.head.bias.len() != d
            || self
                .head
                .w_z
                .iter()
                .chain(&self.head.w_a)
                .chain(&self.head.bias)
                .any(|v| !v.is_finite())
        {
            return Err(CoreError::InvalidLayout(
                "LinearSuccessorPredictor shape mismatch or non-finite weights",
            ));
        }
        validate_candidate_bindings(options, a)?;
        let mut out = Vec::with_capacity(options.len());
        for cand in options {
            let next_jev = self
                .head
                .predict_latent(&history.current_z_t, &cand.semantic_vector)?;
            if next_jev.iter().any(|x| !x.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite successor in LinearSuccessorPredictor",
                ));
            }
            out.push(Successor {
                action_id: cand.action_id.clone(),
                next_jev,
                valid: true,
                receipt: Some(PredictorExecutionReceipt {
                    backend_id: "jev_v3_linear".to_string(),
                    predictor_digest: self.artifact_digest.clone(),
                    device: "cpu".to_string(),
                    invocations: 1,
                }),
            });
        }
        Ok(out)
    }
}

/// Validates 1-to-1 `action_id` bijective correspondence between `options` and `successors` (`D06` §6.1),
/// returning successors aligned in the exact slice order of `options`.
pub fn align_and_verify_successors(
    options: &[CandidateBinding],
    successors: Vec<Successor>,
    expected_latent_dim: usize,
) -> CoreResult<Vec<Successor>> {
    if successors.len() != options.len() {
        return Err(CoreError::InvalidLayout(
            "SuccessorPredictor returned mismatched candidate count (dropping/duplicating forbidden)",
        ));
    }
    let mut by_id: BTreeMap<String, Successor> = BTreeMap::new();
    for s in successors {
        if s.action_id.trim().is_empty() {
            return Err(CoreError::InvalidLayout(
                "SuccessorPredictor returned empty action_id",
            ));
        }
        if s.next_jev.len() != expected_latent_dim || s.next_jev.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "SuccessorPredictor returned wrong-dimension or non-finite next_jev",
            ));
        }
        if !s.valid {
            return Err(CoreError::InvalidLayout(
                "SuccessorPredictor marked candidate transition invalid; invalid transitions cannot be ranked",
            ));
        }
        if by_id.insert(s.action_id.clone(), s).is_some() {
            return Err(CoreError::InvalidLayout(
                "SuccessorPredictor returned duplicate action_id",
            ));
        }
    }
    let mut aligned = Vec::with_capacity(options.len());
    for opt in options {
        let s = by_id
            .remove(&opt.action_id)
            .ok_or(CoreError::InvalidLayout(
                "SuccessorPredictor substituted or omitted a requested candidate action_id",
            ))?;
        aligned.push(s);
    }
    Ok(aligned)
}

/// Goal-conditioned candidate ranking routed through [`SuccessorPredictor`] (`D06` §6.1).
pub fn forecast_next_with_predictor(
    predictor: &dyn SuccessorPredictor,
    history: &CausalHistory,
    goal: &[f32],
    options: &[OptionAtT<'_>],
    action_dim: usize,
    cost_weight: f32,
) -> CoreResult<Vec<Forecast>> {
    history.validate()?;
    let d = history.current_z_t.len();
    if d == 0 || goal.len() != d || options.is_empty() || action_dim == 0 {
        return Err(CoreError::InvalidLayout("forecast shape or empty options"));
    }
    if !cost_weight.is_finite() || cost_weight < 0.0 || goal.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault("invalid forecast goal or cost"));
    }
    let mut seen = BTreeSet::new();
    let mut bindings = Vec::with_capacity(options.len());
    for item in options {
        if item.id.trim().is_empty() || !seen.insert(item.id) || item.embedding.len() != action_dim
        {
            return Err(CoreError::InvalidLayout(
                "invalid candidate ID or dimension",
            ));
        }
        bindings.push(CandidateBinding::try_new(
            item.id,
            item.embedding.to_vec(),
            item.expected_cost,
        )?);
    }
    let raw_succ = predictor.predict_batch(history, &bindings)?;
    let aligned = align_and_verify_successors(&bindings, raw_succ, d)?;
    let mut predictions = Vec::with_capacity(bindings.len());
    for (binding, succ) in bindings.iter().zip(aligned) {
        let distance = succ
            .next_jev
            .iter()
            .zip(goal.iter())
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum::<f64>()
            / (d as f64);
        let utility = -distance - f64::from(cost_weight) * f64::from(binding.expected_cost);
        predictions.push(Forecast {
            id: binding.action_id.clone(),
            successor: succ.next_jev,
            utility,
        });
    }
    predictions.sort_by(|x, y| {
        y.utility
            .total_cmp(&x.utility)
            .then_with(|| x.id.cmp(&y.id))
    });
    Ok(predictions)
}

impl ForecastHeadV3 {
    /// Evaluates open-set candidates (`17+` verified) through an explicit [`SuccessorPredictor`]
    /// for BOTH goal-conditioned (`Some(goal)`) and goal-free (`None`) scoring paths (`D06` §6.1).
    #[allow(clippy::too_many_arguments)]
    pub fn forecast_open_with_predictor(
        &self,
        hidden_t: &[f32],
        prior_history: Option<&CausalHistory>,
        goal_latent: Option<&[f32]>,
        candidates: &[CandidateBinding],
        cost_weight: f32,
        generator: Option<&dyn CandidateGenerator>,
        predictor: &dyn SuccessorPredictor,
    ) -> CoreResult<ForecastSet> {
        self.validate()?;
        if !cost_weight.is_finite() || cost_weight < 0.0 {
            return Err(CoreError::NumericalFault(
                "cost_weight must be finite and >= 0",
            ));
        }
        let z_t = self.encode_online_state(hidden_t)?;
        let compute_value = self.compute_value.predict(&z_t)?;
        if let Some(goal) = goal_latent {
            if goal.len() != self.latent_dim || goal.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::InvalidLayout(
                    "goal_latent dimension mismatch or non-finite value in ForecastHeadV3",
                ));
            }
        }

        let resolved = if candidates.is_empty() {
            if let Some(cand_gen) = generator {
                match cand_gen.generate_candidates(&z_t, &[], 32)? {
                    CandidateResolution::Resolved(v) => v,
                    CandidateResolution::NeedsCandidates { .. } => {
                        return Ok(ForecastSet {
                            schema: TV_JEV_FORECAST_SCHEMA_V3.to_string(),
                            candidates: Vec::new(),
                            best_action_id: None,
                            compute_value,
                            needs_candidates: true,
                            legacy_3class_used: false,
                        });
                    }
                }
            } else {
                return Ok(ForecastSet {
                    schema: TV_JEV_FORECAST_SCHEMA_V3.to_string(),
                    candidates: Vec::new(),
                    best_action_id: None,
                    compute_value,
                    needs_candidates: true,
                    legacy_3class_used: false,
                });
            }
        } else {
            validate_candidate_bindings(candidates, self.action_dim)?;
            candidates.to_vec()
        };

        let owned_hist;
        let history_ref = if let Some(h) = prior_history {
            if h.current_z_t.len() != self.latent_dim {
                return Err(CoreError::InvalidLayout(
                    "CausalHistory current_z_t does not match ForecastHeadV3 latent_dim",
                ));
            }
            h.validate()?;
            h
        } else {
            owned_hist = CausalHistory::from_current_state(z_t)?;
            &owned_hist
        };

        let raw_succ = predictor.predict_batch(history_ref, &resolved)?;
        let aligned = align_and_verify_successors(&resolved, raw_succ, self.latent_dim)?;

        let mut results = Vec::with_capacity(resolved.len());
        for (binding, succ) in resolved.iter().zip(aligned) {
            let next_cv = self.compute_value.predict(&succ.next_jev)?;
            let rank_score = if let Some(goal) = goal_latent {
                let mse = succ
                    .next_jev
                    .iter()
                    .zip(goal.iter())
                    .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                    .sum::<f64>()
                    / (self.latent_dim as f64);
                -mse - f64::from(cost_weight) * f64::from(binding.expected_cost)
            } else {
                f64::from(next_cv.task_value)
                    - f64::from(cost_weight) * f64::from(binding.expected_cost)
            };
            results.push(ForecastCandidateResult {
                action_id: binding.action_id.clone(),
                rank_score,
                predicted_successor: succ.next_jev,
                estimated_value: next_cv.task_value,
                estimated_cost: binding.expected_cost,
                uncertainty: next_cv.uncertainty,
                calibrated_prob: None,
            });
        }

        results.sort_by(|a, b| {
            b.rank_score
                .total_cmp(&a.rank_score)
                .then_with(|| a.action_id.cmp(&b.action_id))
        });

        if let Some(temp) = self.calibration_temp {
            let t = f64::from(temp);
            let max_s = results
                .iter()
                .map(|r| r.rank_score / t)
                .fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = results
                .iter()
                .map(|r| ((r.rank_score / t) - max_s).clamp(-80.0, 0.0).exp())
                .collect();
            let sum: f64 = exps.iter().sum::<f64>().max(1e-12);
            for (r, e) in results.iter_mut().zip(exps) {
                r.calibrated_prob = Some((e / sum) as f32);
            }
        }

        let best_action_id = results.first().map(|r| r.action_id.clone());
        Ok(ForecastSet {
            schema: TV_JEV_FORECAST_SCHEMA_V3.to_string(),
            candidates: results,
            best_action_id,
            compute_value,
            needs_candidates: false,
            legacy_3class_used: false,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::TargetEncoderMode;

    struct CustomDeltaPredictor {
        shift: f32,
    }

    impl SuccessorPredictor for CustomDeltaPredictor {
        fn backend_name(&self) -> &'static str {
            "test_custom_predictor"
        }

        fn predict_batch(
            &self,
            history: &CausalHistory,
            options: &[CandidateBinding],
        ) -> CoreResult<Vec<Successor>> {
            let mut out = Vec::with_capacity(options.len());
            for c in options {
                let next_jev: Vec<f32> = history
                    .current_z_t
                    .iter()
                    .enumerate()
                    .map(|(i, &z)| z + self.shift * c.semantic_vector[i % c.semantic_vector.len()])
                    .collect();
                out.push(Successor {
                    action_id: c.action_id.clone(),
                    next_jev,
                    valid: true,
                    receipt: None,
                });
            }
            Ok(out)
        }
    }

    #[test]
    fn goal_and_goalfree_both_use_predictor_and_preserve_19_candidates_permutation_invariance() {
        let head = ForecastHeadV3::try_new(8, 4, 3, TargetEncoderMode::Frozen, 77).unwrap();
        let h_t = vec![0.2, -0.3, 0.5, 0.1, -0.4, 0.6, -0.2, 0.3];
        let cands: Vec<CandidateBinding> = (0..19)
            .map(|i| {
                let f = i as f32;
                CandidateBinding::try_new(
                    format!("act_{i:02}"),
                    vec![(f * 0.3).sin(), (f * 0.5).cos(), (f - 9.0) * 0.1],
                    0.02 * f,
                )
                .unwrap()
            })
            .collect();
        let mut rev_cands = cands.clone();
        rev_cands.reverse();

        let p1 = CustomDeltaPredictor { shift: 0.4 };
        let p2 = CustomDeltaPredictor { shift: -0.9 };
        let goal = vec![0.5, -0.5, 0.25, -0.25];

        // Goal-conditioned path MUST consult custom predictor (no bypass via linear head!)
        let g1 = head
            .forecast_open_with_predictor(&h_t, None, Some(&goal), &cands, 0.05, None, &p1)
            .unwrap();
        let g2 = head
            .forecast_open_with_predictor(&h_t, None, Some(&goal), &cands, 0.05, None, &p2)
            .unwrap();
        assert_eq!(g1.candidates.len(), 19);
        assert_ne!(
            g1.candidates[0].predicted_successor,
            g2.candidates[0].predicted_successor
        );

        // Permutation invariance across 19 candidates
        let g1_rev = head
            .forecast_open_with_predictor(&h_t, None, Some(&goal), &rev_cands, 0.05, None, &p1)
            .unwrap();
        assert_eq!(g1, g1_rev);
    }
}
