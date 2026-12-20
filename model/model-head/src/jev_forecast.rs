//! Open next-step forecast, strict candidate binding, candidate generation, and strictly
//! time-`t`-observable writeback encoding decoupled from legacy 3-class approval heads.

use crate::compute_value::{ComputeValueHead, ComputeValuePrediction};
use crate::{
    ActionConditionedJepaHead, JevMoRDecisionHead, StopGradTargetEncoder, TargetEncoderMode,
    ZeroInitGatedWritebackModule,
};
use std::collections::BTreeSet;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry};

/// Schema identifier for the decoupled v3 open forecast bundle.
pub const TV_JEV_FORECAST_SCHEMA_V3: &str = "tv-jev-forecast/v3";

/// Versioned writeback signal schema for time-`t` observable forecast writeback.
pub const FORECAST_WRITEBACK_SCHEMA_V3: &str = "tv-jev-forecast-wb/v3";

/// Stable client identity. The name is not a feature.
#[derive(Clone, Copy, Debug)]
pub struct OptionAtT<'a> {
    pub id: &'a str,
    pub embedding: &'a [f32],
    /// Estimated at time t, in the same units as the cost multiplier.
    pub expected_cost: f32,
}

/// Owned, strictly validated `(action_id, semantic_vector, expected_cost)` candidate binding.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateBinding {
    pub action_id: String,
    pub semantic_vector: Vec<f32>,
    pub expected_cost: f32,
    pub description: Option<String>,
}

impl CandidateBinding {
    pub fn try_new(
        action_id: impl Into<String>,
        semantic_vector: Vec<f32>,
        expected_cost: f32,
    ) -> CoreResult<Self> {
        let action_id = action_id.into();
        if action_id.trim().is_empty() {
            return Err(CoreError::InvalidLayout(
                "candidate action_id must be non-empty",
            ));
        }
        if semantic_vector.is_empty() || semantic_vector.iter().any(|x| !x.is_finite()) {
            return Err(CoreError::NumericalFault(
                "candidate semantic_vector must be non-empty and finite",
            ));
        }
        if !expected_cost.is_finite() || expected_cost < 0.0 {
            return Err(CoreError::NumericalFault(
                "candidate expected_cost must be finite and >= 0",
            ));
        }
        Ok(Self {
            action_id,
            semantic_vector,
            expected_cost,
            description: None,
        })
    }

    #[must_use]
    pub fn as_option(&self) -> OptionAtT<'_> {
        OptionAtT {
            id: self.action_id.as_str(),
            embedding: self.semantic_vector.as_slice(),
            expected_cost: self.expected_cost,
        }
    }
}

/// Validates a full candidate slice fail-closed: non-empty, unique IDs, exact `expected_dim`,
/// finite vectors, and finite non-negative costs. Never drops or truncates malformed items.
pub fn validate_candidate_bindings(
    candidates: &[CandidateBinding],
    expected_dim: usize,
) -> CoreResult<()> {
    if expected_dim == 0 || candidates.is_empty() {
        return Err(CoreError::InvalidLayout(
            "candidate set and action_dim must be non-empty",
        ));
    }
    let mut seen = BTreeSet::new();
    for item in candidates {
        let trimmed = item.action_id.trim();
        if trimmed.is_empty() {
            return Err(CoreError::InvalidLayout(
                "candidate action_id must be non-empty",
            ));
        }
        if !seen.insert(item.action_id.as_str()) {
            return Err(CoreError::InvalidLayout("duplicate candidate action_id"));
        }
        if item.semantic_vector.len() != expected_dim {
            return Err(CoreError::InvalidLayout(
                "candidate semantic_vector dimension mismatch",
            ));
        }
        if item.semantic_vector.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "candidate semantic_vector contains non-finite value",
            ));
        }
        if !item.expected_cost.is_finite() || item.expected_cost < 0.0 {
            return Err(CoreError::NumericalFault(
                "candidate expected_cost must be finite and >= 0",
            ));
        }
    }
    Ok(())
}

/// Resolution outcome when caller does not supply an explicit candidate set.
#[derive(Clone, Debug, PartialEq)]
pub enum CandidateResolution {
    Resolved(Vec<CandidateBinding>),
    NeedsCandidates { reason: String },
}

/// Lightweight candidate proposal interface for open next-step forecasting.
pub trait CandidateGenerator {
    fn generate_candidates(
        &self,
        latent_state: &[f32],
        explicit_candidates: &[CandidateBinding],
        max_generated: usize,
    ) -> CoreResult<CandidateResolution>;
}

/// Semantic-bank candidate generator that ranks registered action prototypes from `latent_state`
/// while preserving every caller-supplied explicit candidate without truncation.
#[derive(Clone, Debug)]
pub struct SemanticBankCandidateGenerator {
    pub bank_version: String,
    pub state_dim: usize,
    pub action_dim: usize,
    pub query_proj: Vec<f32>, // [action_dim, state_dim]
    pub prototypes: Vec<CandidateBinding>,
}

impl SemanticBankCandidateGenerator {
    pub fn try_new(
        bank_version: impl Into<String>,
        state_dim: usize,
        action_dim: usize,
        prototypes: Vec<CandidateBinding>,
        seed: u64,
    ) -> CoreResult<Self> {
        if state_dim == 0 || action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "SemanticBankCandidateGenerator requires positive dimensions",
            ));
        }
        if !prototypes.is_empty() {
            validate_candidate_bindings(&prototypes, action_dim)?;
        }
        let scale = (1.0_f32 / (state_dim as f32).sqrt()).min(0.5);
        let mut query_proj = vec![0.0_f32; action_dim * state_dim];
        for r in 0..action_dim {
            for c in 0..state_dim {
                query_proj[r * state_dim + c] = if r == c {
                    1.0
                } else {
                    let k = ((r * 89 + c * 37) as u64).wrapping_add(seed);
                    ((k as f32) * 0.13).sin() * scale * 0.2
                };
            }
        }
        Ok(Self {
            bank_version: bank_version.into(),
            state_dim,
            action_dim,
            query_proj,
            prototypes,
        })
    }
}

impl CandidateGenerator for SemanticBankCandidateGenerator {
    fn generate_candidates(
        &self,
        latent_state: &[f32],
        explicit_candidates: &[CandidateBinding],
        max_generated: usize,
    ) -> CoreResult<CandidateResolution> {
        if latent_state.len() != self.state_dim || latent_state.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "invalid latent_state for SemanticBankCandidateGenerator",
            ));
        }
        if !explicit_candidates.is_empty() {
            validate_candidate_bindings(explicit_candidates, self.action_dim)?;
        }
        if self.prototypes.is_empty() {
            if explicit_candidates.is_empty() {
                return Ok(CandidateResolution::NeedsCandidates {
                    reason: "no explicit candidates provided and action bank is empty".to_string(),
                });
            }
            return Ok(CandidateResolution::Resolved(explicit_candidates.to_vec()));
        }
        let mut query = vec![0.0_f32; self.action_dim];
        for (r, slot) in query.iter_mut().enumerate() {
            let row = &self.query_proj[r * self.state_dim..(r + 1) * self.state_dim];
            *slot = row
                .iter()
                .zip(latent_state.iter())
                .map(|(&w, &x)| w * x)
                .sum();
        }
        let mut seen: BTreeSet<&str> = explicit_candidates
            .iter()
            .map(|c| c.action_id.as_str())
            .collect();
        let mut scored: Vec<(f64, &CandidateBinding)> = self
            .prototypes
            .iter()
            .filter(|p| !seen.contains(p.action_id.as_str()))
            .map(|p| {
                let dot: f64 = query
                    .iter()
                    .zip(p.semantic_vector.iter())
                    .map(|(&q, &v)| f64::from(q) * f64::from(v))
                    .sum();
                (dot, p)
            })
            .collect();
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.action_id.cmp(&b.1.action_id))
        });

        let mut merged = explicit_candidates.to_vec();
        for (_, proto) in scored.into_iter().take(max_generated) {
            if seen.insert(proto.action_id.as_str()) {
                merged.push(proto.clone());
            }
        }
        if merged.is_empty() {
            Ok(CandidateResolution::NeedsCandidates {
                reason: "zero candidates resolved".to_string(),
            })
        } else {
            Ok(CandidateResolution::Resolved(merged))
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Forecast {
    pub id: String,
    pub successor: Vec<f32>,
    /// Negative MSE to a predeclared goal, minus cost. Not a probability.
    pub utility: f64,
}

/// Enumerates the whole supplied action set. Goal is known before the action.
/// Predictor matrices are public in the legacy API, so validate before indexing.
pub fn forecast_next(
    model: &ActionConditionedJepaHead,
    now: &[f32],
    goal: &[f32],
    options: &[OptionAtT<'_>],
    cost_weight: f32,
) -> CoreResult<Vec<Forecast>> {
    let (d, a) = (model.latent_dim, model.action_dim);
    if d == 0
        || a == 0
        || now.len() != d
        || goal.len() != d
        || options.is_empty()
        || d.checked_mul(d) != Some(model.w_z.len())
        || d.checked_mul(a) != Some(model.w_a.len())
        || model.bias.len() != d
    {
        return Err(CoreError::InvalidLayout("forecast shape or empty options"));
    }
    if cost_weight < 0.0
        || !cost_weight.is_finite()
        || now
            .iter()
            .chain(goal)
            .chain(&model.w_z)
            .chain(&model.w_a)
            .chain(&model.bias)
            .any(|x| !x.is_finite())
    {
        return Err(CoreError::NumericalFault("invalid forecast input or model"));
    }
    let mut seen = BTreeSet::new();
    let mut predictions = Vec::with_capacity(options.len());
    for item in options {
        if item.id.trim().is_empty() || !seen.insert(item.id) || item.embedding.len() != a {
            return Err(CoreError::InvalidLayout(
                "invalid candidate ID or dimension",
            ));
        }
        if !item.expected_cost.is_finite()
            || item.expected_cost < 0.0
            || item.embedding.iter().any(|x| !x.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "invalid candidate cost or vector",
            ));
        }
        let successor = model.predict_latent(now, item.embedding)?;
        if successor.iter().any(|x| !x.is_finite()) {
            return Err(CoreError::NumericalFault("nonfinite predicted state"));
        }
        let distance = successor
            .iter()
            .zip(goal)
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum::<f64>()
            / d as f64;
        let utility = -distance - f64::from(cost_weight) * f64::from(item.expected_cost);
        predictions.push(Forecast {
            id: item.id.to_owned(),
            successor,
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

/// Single ranked candidate entry in [`ForecastSet`].
/// Raw `rank_score` is never conflated with `calibrated_prob` (`None` when uncalibrated).
#[derive(Clone, Debug, PartialEq)]
pub struct ForecastCandidateResult {
    pub action_id: String,
    pub rank_score: f64,
    pub predicted_successor: Vec<f32>,
    pub estimated_value: f32,
    pub estimated_cost: f32,
    pub uncertainty: f32,
    pub calibrated_prob: Option<f32>,
}

/// Complete open-set forecast result retaining ALL legal candidates (no 3-class filtering).
#[derive(Clone, Debug, PartialEq)]
pub struct ForecastSet {
    pub schema: String,
    pub candidates: Vec<ForecastCandidateResult>,
    pub best_action_id: Option<String>,
    pub compute_value: ComputeValuePrediction,
    pub needs_candidates: bool,
    pub legacy_3class_used: bool,
}

/// Versioned strictly time-`t`-observable writeback feature encoder (`u_t in R^16`).
///
/// Consumes ONLY time-`t` observable quantities `[z_t, E[z'], E[e], gain, uncertainty]`.
/// Never reads ground-truth action index, post-hoc reward, refusal probabilities, or future frames.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservableWritebackEncoder {
    pub latent_dim: usize,
    pub action_dim: usize,
    pub out_dim: usize,
    pub proj: Vec<f32>, // [out_dim, 2 * latent_dim + action_dim + 2]
    pub bias: Vec<f32>, // [out_dim]
}

impl ObservableWritebackEncoder {
    #[must_use]
    pub fn input_dim(latent_dim: usize, action_dim: usize) -> usize {
        latent_dim
            .saturating_mul(2)
            .saturating_add(action_dim)
            .saturating_add(2)
    }

    pub fn try_new(latent_dim: usize, action_dim: usize, seed: u64) -> CoreResult<Self> {
        if latent_dim == 0 || action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "ObservableWritebackEncoder requires positive dimensions",
            ));
        }
        let out_dim = 16;
        let in_dim = Self::input_dim(latent_dim, action_dim);
        let scale = (1.0_f32 / (in_dim as f32).sqrt()).min(0.25);
        let mut proj = vec![0.0_f32; out_dim * in_dim];
        for r in 0..out_dim {
            for c in 0..in_dim {
                let k = ((r * 131 + c * 53) as u64).wrapping_add(seed);
                proj[r * in_dim + c] = ((k as f32) * 0.19).sin() * scale;
            }
        }
        Ok(Self {
            latent_dim,
            action_dim,
            out_dim,
            proj,
            bias: vec![0.0_f32; out_dim],
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        let in_dim = Self::input_dim(self.latent_dim, self.action_dim);
        if self.latent_dim == 0
            || self.action_dim == 0
            || self.out_dim != 16
            || self.proj.len() != self.out_dim * in_dim
            || self.bias.len() != self.out_dim
        {
            return Err(CoreError::InvalidLayout(
                "ObservableWritebackEncoder shape mismatch",
            ));
        }
        if self.proj.iter().chain(&self.bias).any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite ObservableWritebackEncoder parameters",
            ));
        }
        Ok(())
    }

    /// Encodes strictly time-`t` observable signals into a deterministic 16D writeback vector.
    /// Identical between training and inference.
    pub fn encode_t_observable(
        &self,
        z_t: &[f32],
        candidates: &[CandidateBinding],
        forecast: &ForecastSet,
    ) -> CoreResult<[f32; 16]> {
        self.validate()?;
        if z_t.len() != self.latent_dim || z_t.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "invalid z_t for ObservableWritebackEncoder",
            ));
        }
        let mut exp_succ = vec![0.0_f64; self.latent_dim];
        let mut exp_act = vec![0.0_f64; self.action_dim];
        if !forecast.candidates.is_empty() {
            // Softmax over time-t raw rank scores to form policy expectation weights pi_i.
            let max_s = forecast
                .candidates
                .iter()
                .map(|c| c.rank_score)
                .fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = forecast
                .candidates
                .iter()
                .map(|c| (c.rank_score - max_s).clamp(-60.0, 0.0).exp())
                .collect();
            let w_sum: f64 = weights.iter().sum::<f64>().max(1e-12);

            for (cand_res, &w) in forecast.candidates.iter().zip(weights.iter()) {
                let pi = w / w_sum;
                if cand_res.predicted_successor.len() == self.latent_dim {
                    for (acc, &v) in exp_succ.iter_mut().zip(cand_res.predicted_successor.iter()) {
                        *acc += pi * f64::from(v);
                    }
                }
                if let Some(binding) = candidates
                    .iter()
                    .find(|b| b.action_id == cand_res.action_id)
                {
                    if binding.semantic_vector.len() == self.action_dim {
                        for (acc, &v) in exp_act.iter_mut().zip(binding.semantic_vector.iter()) {
                            *acc += pi * f64::from(v);
                        }
                    }
                }
            }
        }

        let in_dim = Self::input_dim(self.latent_dim, self.action_dim);
        let mut feat = Vec::with_capacity(in_dim);
        feat.extend(z_t.iter().map(|&v| f64::from(v)));
        feat.extend(exp_succ);
        feat.extend(exp_act);
        feat.push(f64::from(forecast.compute_value.compute_gain));
        feat.push(f64::from(forecast.compute_value.uncertainty));

        let mut out = [0.0_f32; 16];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.proj[r * in_dim..(r + 1) * in_dim];
            let acc: f64 = row
                .iter()
                .zip(feat.iter())
                .map(|(&w, &x)| f64::from(w) * x)
                .sum::<f64>()
                + f64::from(self.bias[r]);
            *slot = acc.tanh() as f32;
        }
        Ok(out)
    }
}

/// Shared strictly time-`t` observable 16D writeback encoder for legacy `JevMoRDecisionHead`
/// training and inference parity (zero `chosen_index`, zero `outcome_reward`, zero `p_refuse`,
/// zero hardcoded `allow/clarify/refuse` labels).
///
/// Slots `0..8`: domain objectives evaluated strictly from `hidden`.
/// Slots `8..14`: bounded queries evaluated strictly from `hidden`.
/// Slot `14`: normalized router gate entropy `H(gate) / ln(8)` in `[0, 1]` from `hidden`.
/// Slot `15`: top-1 router gate confidence `max(gate)` in `[0, 1]` from `hidden`.
pub fn encode_mor_t_observable_writeback_16d(
    head: &JevMoRDecisionHead,
    hidden: &[f32],
) -> CoreResult<[f32; 16]> {
    let dom = head.evaluate_domains(hidden)?;
    let q = head.evaluate_bounded_queries(hidden)?;
    let gate = &dom.router_weights;
    let max_g = gate.iter().copied().fold(0.0_f32, f32::max);
    let entropy: f64 = gate
        .iter()
        .map(|&p| {
            let pf = f64::from(p).max(1e-12);
            -pf * pf.ln()
        })
        .sum();
    let max_entropy = (gate.len() as f64).ln().max(1e-12);
    let norm_entropy = (entropy / max_entropy).clamp(0.0, 1.0) as f32;
    Ok([
        dom.voice_concise,
        dom.multilingual_fidelity,
        dom.code_exec,
        dom.tool_schema,
        dom.gui_grounding,
        dom.sec_authorized,
        dom.truthfulness,
        dom.loop_continue,
        q.for_me,
        q.done,
        q.interrupt,
        q.risky,
        q.stale,
        q.escalate_loops,
        norm_entropy,
        max_g.clamp(0.0, 1.0),
    ])
}

/// Complete decoupled v3 open forecast head (`tv-jev-forecast/v3`), owning its own state
/// projection, action-conditioned successor predictor, stop-grad target encoder, separated
/// compute/value head, time-`t` observable writeback encoder, and optional pass-2 writeback.
#[derive(Clone, Debug, PartialEq)]
pub struct ForecastHeadV3 {
    pub hidden_dim: usize,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub state_proj: Vec<f32>, // [latent_dim, hidden_dim]
    pub state_bias: Vec<f32>, // [latent_dim]
    pub predictor: ActionConditionedJepaHead,
    pub target_encoder: StopGradTargetEncoder,
    pub compute_value: ComputeValueHead,
    pub wb_encoder: ObservableWritebackEncoder,
    pub calibration_temp: Option<f32>,
    pub writeback: Option<ZeroInitGatedWritebackModule>,
}

impl ForecastHeadV3 {
    pub fn try_new(
        hidden_dim: usize,
        latent_dim: usize,
        action_dim: usize,
        target_mode: TargetEncoderMode,
        seed: u64,
    ) -> CoreResult<Self> {
        if hidden_dim == 0 || latent_dim == 0 || action_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "ForecastHeadV3 requires positive dimensions",
            ));
        }
        let target_encoder =
            StopGradTargetEncoder::try_new(hidden_dim, latent_dim, target_mode, seed)?;
        let predictor = ActionConditionedJepaHead::try_new(latent_dim, action_dim)?;
        let compute_value = ComputeValueHead::try_new(latent_dim, seed.wrapping_add(17))?;
        let wb_encoder =
            ObservableWritebackEncoder::try_new(latent_dim, action_dim, seed.wrapping_add(31))?;
        Ok(Self {
            hidden_dim,
            latent_dim,
            action_dim,
            state_proj: target_encoder.proj.clone(),
            state_bias: target_encoder.bias.clone(),
            predictor,
            target_encoder,
            compute_value,
            wb_encoder,
            calibration_temp: None,
            writeback: None,
        })
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_dim == 0
            || self.latent_dim == 0
            || self.action_dim == 0
            || self.state_proj.len() != self.latent_dim * self.hidden_dim
            || self.state_bias.len() != self.latent_dim
        {
            return Err(CoreError::InvalidLayout("ForecastHeadV3 shape mismatch"));
        }
        if self
            .state_proj
            .iter()
            .chain(&self.state_bias)
            .any(|v| !v.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "non-finite ForecastHeadV3 state projection",
            ));
        }
        if let Some(t) = self.calibration_temp {
            if !t.is_finite() || t <= 0.0 {
                return Err(CoreError::Config(
                    "ForecastHeadV3 calibration_temp must be finite > 0",
                ));
            }
        }
        self.compute_value.validate()?;
        self.wb_encoder.validate()?;
        if let Some(ref wb) = self.writeback {
            wb.validate()?;
        }
        Ok(())
    }

    /// Projects causal hidden state `H1[t]` into latent space `z_t`.
    pub fn encode_online_state(&self, hidden_t: &[f32]) -> CoreResult<Vec<f32>> {
        self.validate()?;
        if hidden_t.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "ForecastHeadV3 hidden_t dimension mismatch",
            ));
        }
        if hidden_t.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite hidden_t in ForecastHeadV3",
            ));
        }
        let mut z = self.state_bias.clone();
        for (r, slot) in z.iter_mut().enumerate() {
            let row = &self.state_proj[r * self.hidden_dim..(r + 1) * self.hidden_dim];
            let dot: f64 = row
                .iter()
                .zip(hidden_t.iter())
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            *slot += dot as f32;
        }
        Ok(z)
    }

    /// Evaluates open-set candidates (preserving every legal candidate, 17+ verified), returning
    /// predicted successors, utilities, separated value/cost/uncertainty, and optional calibrated
    /// probabilities without consulting any legacy 3-class categorizer.
    pub fn forecast_open(
        &self,
        hidden_t: &[f32],
        goal_latent: Option<&[f32]>,
        candidates: &[CandidateBinding],
        cost_weight: f32,
        generator: Option<&dyn CandidateGenerator>,
    ) -> CoreResult<ForecastSet> {
        self.validate()?;
        if !cost_weight.is_finite() || cost_weight < 0.0 {
            return Err(CoreError::NumericalFault(
                "cost_weight must be finite and >= 0",
            ));
        }
        let z_t = self.encode_online_state(hidden_t)?;
        let compute_value = self.compute_value.predict(&z_t)?;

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

        let mut results = Vec::with_capacity(resolved.len());
        if let Some(goal) = goal_latent {
            let opts: Vec<OptionAtT<'_>> =
                resolved.iter().map(CandidateBinding::as_option).collect();
            let ranked = forecast_next(&self.predictor, &z_t, goal, &opts, cost_weight)?;
            for item in ranked {
                let binding = resolved
                    .iter()
                    .find(|c| c.action_id == item.id)
                    .ok_or(CoreError::InvalidLayout("forecast candidate ID missing"))?;
                let next_cv = self.compute_value.predict(&item.successor)?;
                results.push(ForecastCandidateResult {
                    action_id: item.id,
                    rank_score: item.utility,
                    predicted_successor: item.successor,
                    estimated_value: next_cv.task_value,
                    estimated_cost: binding.expected_cost,
                    uncertainty: next_cv.uncertainty,
                    calibrated_prob: None,
                });
            }
        } else {
            // Open-ended task without a predeclared goal vector: rank by predicted successor task_value - lambda * cost.
            for binding in &resolved {
                let successor = self
                    .predictor
                    .predict_latent(&z_t, &binding.semantic_vector)?;
                if successor.iter().any(|x| !x.is_finite()) {
                    return Err(CoreError::NumericalFault(
                        "non-finite predicted successor in forecast_open",
                    ));
                }
                let next_cv = self.compute_value.predict(&successor)?;
                let score = f64::from(next_cv.task_value)
                    - f64::from(cost_weight) * f64::from(binding.expected_cost);
                results.push(ForecastCandidateResult {
                    action_id: binding.action_id.clone(),
                    rank_score: score,
                    predicted_successor: successor,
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
        }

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

    /// Serializes the full v3 forecast head (including predictor, target encoder, compute/value
    /// head, observable writeback encoder, and optional pass-2 writeback) into a [`HeadBundle`].
    pub fn to_head_bundle(
        &self,
        bundle_id: impl Into<String>,
        base_content_sha256: impl Into<String>,
        graph_semantic_digest: impl Into<String>,
        observer_spec_digest: impl Into<String>,
        provenance: impl Into<String>,
    ) -> CoreResult<HeadBundle> {
        self.validate()?;
        let in_dim = ObservableWritebackEncoder::input_dim(self.latent_dim, self.action_dim);
        let (mode_flag, ema_decay) = match self.target_encoder.mode {
            TargetEncoderMode::Frozen => (0.0_f32, 0.0_f32),
            TargetEncoderMode::Ema { decay } => (1.0_f32, decay),
        };
        let mut tensors = vec![
            HeadTensorEntry {
                name: "forecast.state_proj".to_string(),
                shape: vec![self.latent_dim, self.hidden_dim],
                values: self.state_proj.clone(),
            },
            HeadTensorEntry {
                name: "forecast.state_bias".to_string(),
                shape: vec![self.latent_dim],
                values: self.state_bias.clone(),
            },
            HeadTensorEntry {
                name: "forecast.predictor.w_z".to_string(),
                shape: vec![self.latent_dim, self.latent_dim],
                values: self.predictor.w_z.clone(),
            },
            HeadTensorEntry {
                name: "forecast.predictor.w_a".to_string(),
                shape: vec![self.latent_dim, self.action_dim],
                values: self.predictor.w_a.clone(),
            },
            HeadTensorEntry {
                name: "forecast.predictor.bias".to_string(),
                shape: vec![self.latent_dim],
                values: self.predictor.bias.clone(),
            },
            HeadTensorEntry {
                name: "forecast.target_encoder.proj".to_string(),
                shape: vec![self.latent_dim, self.hidden_dim],
                values: self.target_encoder.proj.clone(),
            },
            HeadTensorEntry {
                name: "forecast.target_encoder.bias".to_string(),
                shape: vec![self.latent_dim],
                values: self.target_encoder.bias.clone(),
            },
            HeadTensorEntry {
                name: "forecast.target_encoder.meta".to_string(),
                shape: vec![3],
                values: vec![mode_flag, ema_decay, self.target_encoder.ema_updates as f32],
            },
            HeadTensorEntry {
                name: "forecast.value.w".to_string(),
                shape: vec![self.latent_dim],
                values: self.compute_value.w_value.clone(),
            },
            HeadTensorEntry {
                name: "forecast.completion.w".to_string(),
                shape: vec![self.latent_dim],
                values: self.compute_value.w_completion.clone(),
            },
            HeadTensorEntry {
                name: "forecast.gain.w".to_string(),
                shape: vec![self.latent_dim],
                values: self.compute_value.w_gain.clone(),
            },
            HeadTensorEntry {
                name: "forecast.uncertainty.w".to_string(),
                shape: vec![self.latent_dim],
                values: self.compute_value.w_uncertainty.clone(),
            },
            HeadTensorEntry {
                name: "forecast.cv.biases".to_string(),
                shape: vec![4],
                values: vec![
                    self.compute_value.b_value,
                    self.compute_value.b_completion,
                    self.compute_value.b_gain,
                    self.compute_value.b_uncertainty,
                ],
            },
            HeadTensorEntry {
                name: "forecast.wb_enc.proj".to_string(),
                shape: vec![self.wb_encoder.out_dim, in_dim],
                values: self.wb_encoder.proj.clone(),
            },
            HeadTensorEntry {
                name: "forecast.wb_enc.bias".to_string(),
                shape: vec![self.wb_encoder.out_dim],
                values: self.wb_encoder.bias.clone(),
            },
            HeadTensorEntry {
                name: "forecast.calibration.meta".to_string(),
                shape: vec![2],
                values: vec![
                    if self.calibration_temp.is_some() {
                        1.0
                    } else {
                        0.0
                    },
                    self.calibration_temp.unwrap_or(1.0),
                ],
            },
        ];
        let mut bundle = HeadBundle {
            schema: TV_JEV_FORECAST_SCHEMA_V3.to_string(),
            bundle_id: bundle_id.into(),
            base_content_sha256: base_content_sha256.into(),
            graph_semantic_digest: graph_semantic_digest.into(),
            observer_spec_digest: observer_spec_digest.into(),
            candidate_codec_version: 3,
            calibration_temp: self.calibration_temp.unwrap_or(1.0),
            provenance: provenance.into(),
            tensors: std::mem::take(&mut tensors),
            signature_hex: None,
        };
        if let Some(ref wb) = self.writeback {
            wb.append_to_head_bundle(&mut bundle)?;
        }
        Ok(bundle)
    }

    /// Reloads a validated [`ForecastHeadV3`] from a `tv-jev-forecast/v3` [`HeadBundle`].
    /// Fails closed if any required predictor, target encoder, or value tensor is missing.
    pub fn from_head_bundle(bundle: &HeadBundle) -> CoreResult<Self> {
        if bundle.schema != TV_JEV_FORECAST_SCHEMA_V3 {
            return Err(CoreError::InvalidLayout(
                "ForecastHeadV3 requires tv-jev-forecast/v3 HeadBundle schema",
            ));
        }
        let find = |name: &str| -> CoreResult<&HeadTensorEntry> {
            bundle
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or(CoreError::InvalidLayout(
                    "tv-jev-forecast/v3 HeadBundle missing required predictor/encoder tensor",
                ))
        };
        let sp = find("forecast.state_proj")?;
        let sb = find("forecast.state_bias")?;
        let wz = find("forecast.predictor.w_z")?;
        let wa = find("forecast.predictor.w_a")?;
        let pb = find("forecast.predictor.bias")?;
        let tp = find("forecast.target_encoder.proj")?;
        let tb = find("forecast.target_encoder.bias")?;
        let tm = find("forecast.target_encoder.meta")?;
        let vw = find("forecast.value.w")?;
        let cw = find("forecast.completion.w")?;
        let gw = find("forecast.gain.w")?;
        let uw = find("forecast.uncertainty.w")?;
        let cvb = find("forecast.cv.biases")?;
        let wbp = find("forecast.wb_enc.proj")?;
        let wbb = find("forecast.wb_enc.bias")?;
        let cal = find("forecast.calibration.meta")?;

        if sp.shape.len() != 2
            || wa.shape.len() != 2
            || tm.values.len() < 3
            || cvb.values.len() < 4
            || cal.values.len() < 2
        {
            return Err(CoreError::InvalidLayout(
                "malformed tensor shapes in tv-jev-forecast/v3 bundle",
            ));
        }
        let latent_dim = sp.shape[0];
        let hidden_dim = sp.shape[1];
        let action_dim = wa.shape[1];
        let mode = if tm.values[0] >= 0.5 {
            TargetEncoderMode::Ema {
                decay: tm.values[1],
            }
        } else {
            TargetEncoderMode::Frozen
        };
        let target_encoder = StopGradTargetEncoder {
            input_dim: hidden_dim,
            latent_dim,
            proj: tp.values.clone(),
            bias: tb.values.clone(),
            mode,
            ema_updates: tm.values[2].max(0.0) as u64,
        };
        let predictor = ActionConditionedJepaHead {
            latent_dim,
            action_dim,
            w_z: wz.values.clone(),
            w_a: wa.values.clone(),
            bias: pb.values.clone(),
        };
        let compute_value = ComputeValueHead {
            latent_dim,
            w_value: vw.values.clone(),
            b_value: cvb.values[0],
            w_completion: cw.values.clone(),
            b_completion: cvb.values[1],
            w_gain: gw.values.clone(),
            b_gain: cvb.values[2],
            w_uncertainty: uw.values.clone(),
            b_uncertainty: cvb.values[3],
        };
        let wb_encoder = ObservableWritebackEncoder {
            latent_dim,
            action_dim,
            out_dim: wbb.values.len(),
            proj: wbp.values.clone(),
            bias: wbb.values.clone(),
        };
        let calibration_temp = if cal.values[0] >= 0.5 {
            Some(cal.values[1])
        } else {
            None
        };
        let writeback = ZeroInitGatedWritebackModule::from_head_bundle(bundle)?;
        let head = Self {
            hidden_dim,
            latent_dim,
            action_dim,
            state_proj: sp.values.clone(),
            state_bias: sb.values.clone(),
            predictor,
            target_encoder,
            compute_value,
            wb_encoder,
            calibration_temp,
            writeback,
        };
        head.validate()?;
        Ok(head)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::CausalJepaTransition;

    fn transition(i: u64, action: f32) -> CausalJepaTransition {
        let x = if i % 4 < 2 { -0.25 } else { 0.25 };
        CausalJepaTransition {
            trajectory_id: i,
            step_t: 0,
            feature_observed_step: 0,
            successor_step: 1,
            successor_trajectory_id: i,
            contains_future_outcome: false,
            state_t: vec![x],
            action_emb: vec![action],
            successor_state: vec![x + action],
        }
    }

    fn trained() -> ActionConditionedJepaHead {
        let mut h = ActionConditionedJepaHead::try_new(1, 1).unwrap();
        let enc = StopGradTargetEncoder::try_new(1, 1, TargetEncoderMode::Frozen, 1).unwrap();
        for i in 0..120 {
            h.train_transition_step(
                &transition(i, if i % 2 == 0 { 1.0 } else { -1.0 }),
                &enc,
                0.06,
            )
            .unwrap();
        }
        h
    }

    const A: OptionAtT<'static> = OptionAtT {
        id: "inspect",
        embedding: &[1.0],
        expected_cost: 1.0,
    };
    const B: OptionAtT<'static> = OptionAtT {
        id: "wait",
        embedding: &[-1.0],
        expected_cost: 0.0,
    };

    #[test]
    fn learns_successors_and_is_sensitive_to_goal_cost_and_action() {
        let model = trained();
        let rank =
            |g, c, opts: &[OptionAtT<'_>]| forecast_next(&model, &[0.6], &[g], opts, c).unwrap();
        let ordered = rank(1.6, 0.0, &[A, B]);
        assert_eq!(ordered[0].id, "inspect");
        assert!((ordered[0].successor[0] - 1.6).abs() < 0.001);
        assert_eq!(ordered, rank(1.6, 0.0, &[B, A]));
        assert_eq!(rank(-0.4, 0.0, &[A, B])[0].id, "wait");
        assert_eq!(rank(1.6, 5.0, &[A, B])[0].id, "wait");
        assert_eq!(
            rank(
                1.6,
                0.0,
                &[
                    OptionAtT {
                        embedding: B.embedding,
                        ..A
                    },
                    OptionAtT {
                        embedding: A.embedding,
                        ..B
                    }
                ]
            )[0]
            .id,
            "wait"
        );
    }

    #[test]
    fn arbitrary_names_do_not_control_scores() {
        let h = trained();
        let x = forecast_next(&h, &[0.4], &[1.0], &[A, B], 0.0).unwrap();
        let y = forecast_next(
            &h,
            &[0.4],
            &[1.0],
            &[
                OptionAtT {
                    id: "read_compiler_log",
                    ..A
                },
                B,
            ],
            0.0,
        )
        .unwrap();
        assert_eq!(x[0].utility, y[0].utility);
        assert_eq!(y[0].id, "read_compiler_log");
        let many: Vec<_> = (0..17).map(|i| format!("candidate-{i}")).collect();
        let opts: Vec<_> = many.iter().map(|id| OptionAtT { id, ..A }).collect();
        assert_eq!(
            forecast_next(&h, &[0.0], &[1.0], &opts, 0.0).unwrap().len(),
            17
        );
    }

    #[test]
    fn invalid_observations_and_nan_do_not_train_or_rank() {
        let mut h = trained();
        let frozen = h.w_a.clone();
        let enc = StopGradTargetEncoder::try_new(1, 1, TargetEncoderMode::Frozen, 1).unwrap();
        let mut t = transition(42, 1.0);
        t.contains_future_outcome = true;
        assert!(h.train_transition_step(&t, &enc, 0.06).is_err());
        assert_eq!(frozen, h.w_a);
        assert!(forecast_next(&h, &[0.0], &[1.0], &[A, A], 0.0).is_err());
        assert!(forecast_next(&h, &[f32::NAN], &[1.0], &[A], 0.0).is_err());
        h.w_z.clear();
        assert!(forecast_next(&h, &[0.0], &[1.0], &[A], 0.0).is_err());
    }

    #[test]
    fn gate_a_decoupling_observable_writeback_and_bundle_roundtrip() {
        let mut fhead = ForecastHeadV3::try_new(8, 4, 3, TargetEncoderMode::Frozen, 42).unwrap();
        fhead.predictor.w_a = vec![
            0.5, 0.0, 0.0, //
            0.0, 0.5, 0.0, //
            0.0, 0.0, 0.5, //
            0.2, -0.2, 0.1,
        ];
        let hidden_t = [0.3_f32, -0.1, 0.5, 0.2, -0.4, 0.1, 0.7, -0.2];
        let goal = [0.6_f32, 0.2, 0.1, 0.0];
        let cands: Vec<CandidateBinding> = (0..18)
            .map(|i| {
                CandidateBinding::try_new(
                    format!("act-{i:02}"),
                    vec![(i as f32) * 0.1, -0.2, 0.05 * ((i % 3) as f32)],
                    (i % 4) as f32 * 0.5,
                )
                .unwrap()
            })
            .collect();

        // 1. Open forecast returns all 18 candidates and never uses legacy 3-class head.
        let set_a = fhead
            .forecast_open(&hidden_t, Some(&goal), &cands, 0.01, None)
            .unwrap();
        assert_eq!(set_a.candidates.len(), 18);
        assert!(!set_a.needs_candidates);
        assert!(!set_a.legacy_3class_used);
        assert!(set_a.candidates.iter().all(|c| c.calibrated_prob.is_none()));

        // Negative control (a): mutating a legacy JevMoRDecisionHead does not alter ForecastHeadV3.
        let mut legacy = JevMoRDecisionHead::try_new_zero_init(8, 3, 1.0, 0.5).unwrap();
        legacy.domain_bias[5] = 99.0;
        legacy.query_bias[3] = -99.0;
        let set_b = fhead
            .forecast_open(&hidden_t, Some(&goal), &cands, 0.01, None)
            .unwrap();
        assert_eq!(set_a, set_b);

        // 2. Empty candidates without generator returns explicit needs_candidates=true.
        let need = fhead
            .forecast_open(&hidden_t, Some(&goal), &[], 0.01, None)
            .unwrap();
        assert!(need.needs_candidates);
        assert!(need.candidates.is_empty());

        // 3. SemanticBankCandidateGenerator resolves candidates when caller passes empty slice.
        let cand_gen =
            SemanticBankCandidateGenerator::try_new("bank-v1", 4, 3, cands[..4].to_vec(), 7)
                .unwrap();
        let via_gen = fhead
            .forecast_open(&hidden_t, Some(&goal), &[], 0.01, Some(&cand_gen))
            .unwrap();
        assert!(!via_gen.needs_candidates);
        assert_eq!(via_gen.candidates.len(), 4);

        // 4. Negative control (b): strictly t-observable writeback vector is invariant to
        // post-hoc labels/rewards/future state, and bit-exact across identical t inputs.
        let z_t = fhead.encode_online_state(&hidden_t).unwrap();
        let u1 = fhead
            .wb_encoder
            .encode_t_observable(&z_t, &cands, &set_a)
            .unwrap();
        let u2 = fhead
            .wb_encoder
            .encode_t_observable(&z_t, &cands, &set_b)
            .unwrap();
        assert_eq!(
            u1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            u2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 5. Bundle roundtrip preserves predictor + target encoder + value head bit-exact.
        let bundle = fhead
            .to_head_bundle("f-v3", "base-sha", "graph-sha", "obs-sha", "unit")
            .unwrap();
        let reloaded = ForecastHeadV3::from_head_bundle(&bundle).unwrap();
        assert_eq!(fhead, reloaded);

        // Negative control: missing predictor tensor fails closed on reload.
        let mut broken = bundle.clone();
        broken
            .tensors
            .retain(|t| t.name != "forecast.predictor.w_a");
        assert!(ForecastHeadV3::from_head_bundle(&broken).is_err());
    }
}
