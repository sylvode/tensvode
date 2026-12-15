//! Causal intervention, pairwise interaction analysis, bootstrap uncertainty,
//! and epistemic attribution gating for MoE expert profiling (`A2.03`).

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};

/// Explicit importance classification ensuring unsampled domains are never conflated
/// with zero importance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ImportanceEstimate {
    /// Domain was not sampled or had zero valid tokens; importance is unknown.
    Unknown,
    /// Domain was sampled with positive valid token count.
    Observed {
        weighted_contribution: f64,
        hit_rate: f64,
    },
}

/// Per-domain, per-expert routing and contribution profile aggregated by original expert ID.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainExpertProfile {
    pub domain: String,
    pub layer: usize,
    pub expert_id: usize,
    pub hits: u64,
    pub valid_tokens: u64,
    /// Mean routing weight over tokens where this expert was selected (`0.0` if `hits == 0`).
    pub mean_weight: f64,
    /// Mean L2 output norm `||F_e(x_t)||_2` over tokens where this expert was selected.
    pub mean_output_norm: f64,
    /// Residual contribution baseline `mean_t 1[e in route(t)] * |w_{t,e}| * ||F_e(x_t)||_2`,
    /// where unselected valid tokens contribute `0.0` to the mean over `valid_tokens`.
    pub weighted_contribution: f64,
    /// Co-selection counts keyed by partner original expert ID.
    pub co_selection: BTreeMap<usize, u64>,
    /// Mean routing margin gap between selected experts and highest unselected logit.
    pub margin_gap: f64,
    pub bytes_read: u64,
    pub latency_us: u64,
    /// Explicit sampling flag: when `false`, importance MUST remain `Unknown`.
    pub sampled: bool,
}

impl DomainExpertProfile {
    /// Creates an explicitly unsampled profile for a domain with no calibration observations.
    #[must_use]
    pub fn unsampled(domain: impl Into<String>, layer: usize, expert_id: usize) -> Self {
        Self {
            domain: domain.into(),
            layer,
            expert_id,
            hits: 0,
            valid_tokens: 0,
            mean_weight: 0.0,
            mean_output_norm: 0.0,
            weighted_contribution: 0.0,
            co_selection: BTreeMap::new(),
            margin_gap: 0.0,
            bytes_read: 0,
            latency_us: 0,
            sampled: false,
        }
    }

    /// Validates numeric finiteness and internal count invariants.
    pub fn validate(&self) -> CoreResult<()> {
        if self.domain.trim().is_empty() {
            return Err(CoreError::Config(
                "DomainExpertProfile requires non-empty domain",
            ));
        }
        if !self.mean_weight.is_finite()
            || !self.mean_output_norm.is_finite()
            || !self.weighted_contribution.is_finite()
            || !self.margin_gap.is_finite()
        {
            return Err(CoreError::NumericalFault(
                "DomainExpertProfile contains non-finite statistic",
            ));
        }
        if self.weighted_contribution < 0.0 || self.mean_output_norm < 0.0 {
            return Err(CoreError::Config(
                "DomainExpertProfile contribution and output norm must be non-negative",
            ));
        }
        if self.hits > self.valid_tokens {
            return Err(CoreError::Config(
                "DomainExpertProfile hits cannot exceed valid_tokens",
            ));
        }
        if !self.sampled && (self.valid_tokens > 0 || self.hits > 0) {
            return Err(CoreError::Config(
                "unsampled DomainExpertProfile cannot carry positive token counts",
            ));
        }
        Ok(())
    }

    /// Returns `ImportanceEstimate::Unknown` when unsampled or zero valid tokens;
    /// never returns `0.0` importance for an unsampled domain.
    #[must_use]
    pub fn importance(&self) -> ImportanceEstimate {
        if !self.sampled || self.valid_tokens == 0 {
            ImportanceEstimate::Unknown
        } else {
            ImportanceEstimate::Observed {
                weighted_contribution: self.weighted_contribution,
                hit_rate: (self.hits as f64) / (self.valid_tokens as f64),
            }
        }
    }

    /// Merges two shard profiles for the same `(domain, layer, expert_id)` identically
    /// to streaming over their combined token stream.
    pub fn merge(&self, other: &Self) -> CoreResult<Self> {
        self.validate()?;
        other.validate()?;
        if self.domain != other.domain
            || self.layer != other.layer
            || self.expert_id != other.expert_id
        {
            return Err(CoreError::Config(
                "cannot merge DomainExpertProfile across different domain/layer/expert",
            ));
        }
        if !self.sampled && !other.sampled {
            return Ok(self.clone());
        }
        let valid_tokens =
            self.valid_tokens
                .checked_add(other.valid_tokens)
                .ok_or(CoreError::NumericalFault(
                    "valid_tokens overflow in profile merge",
                ))?;
        let hits = self
            .hits
            .checked_add(other.hits)
            .ok_or(CoreError::NumericalFault("hits overflow in profile merge"))?;
        let bytes_read =
            self.bytes_read
                .checked_add(other.bytes_read)
                .ok_or(CoreError::NumericalFault(
                    "bytes_read overflow in profile merge",
                ))?;
        let latency_us =
            self.latency_us
                .checked_add(other.latency_us)
                .ok_or(CoreError::NumericalFault(
                    "latency_us overflow in profile merge",
                ))?;

        let mean_weight = if hits == 0 {
            0.0
        } else {
            (self.mean_weight * (self.hits as f64) + other.mean_weight * (other.hits as f64))
                / (hits as f64)
        };
        let mean_output_norm = if hits == 0 {
            0.0
        } else {
            (self.mean_output_norm * (self.hits as f64)
                + other.mean_output_norm * (other.hits as f64))
                / (hits as f64)
        };
        let weighted_contribution = if valid_tokens == 0 {
            0.0
        } else {
            (self.weighted_contribution * (self.valid_tokens as f64)
                + other.weighted_contribution * (other.valid_tokens as f64))
                / (valid_tokens as f64)
        };
        let margin_gap = if valid_tokens == 0 {
            0.0
        } else {
            (self.margin_gap * (self.valid_tokens as f64)
                + other.margin_gap * (other.valid_tokens as f64))
                / (valid_tokens as f64)
        };

        let mut co_selection = self.co_selection.clone();
        for (&partner, &count) in &other.co_selection {
            let entry = co_selection.entry(partner).or_insert(0);
            *entry = entry
                .checked_add(count)
                .ok_or(CoreError::NumericalFault("co_selection overflow"))?;
        }

        Ok(Self {
            domain: self.domain.clone(),
            layer: self.layer,
            expert_id: self.expert_id,
            hits,
            valid_tokens,
            mean_weight,
            mean_output_norm,
            weighted_contribution,
            co_selection,
            margin_gap,
            bytes_read,
            latency_us,
            sampled: valid_tokens > 0,
        })
    }
}

/// Streaming token-level accumulator producing an exact [`DomainExpertProfile`].
#[derive(Clone, Debug)]
pub struct DomainProfileAccumulator {
    domain: String,
    layer: usize,
    expert_id: usize,
    hits: u64,
    valid_tokens: u64,
    sum_weight_hits: f64,
    sum_output_norm_hits: f64,
    sum_weighted_contribution: f64,
    sum_margin_gap: f64,
    co_selection: BTreeMap<usize, u64>,
    bytes_read: u64,
    latency_us: u64,
}

impl DomainProfileAccumulator {
    #[must_use]
    pub fn new(domain: impl Into<String>, layer: usize, expert_id: usize) -> Self {
        Self {
            domain: domain.into(),
            layer,
            expert_id,
            hits: 0,
            valid_tokens: 0,
            sum_weight_hits: 0.0,
            sum_output_norm_hits: 0.0,
            sum_weighted_contribution: 0.0,
            sum_margin_gap: 0.0,
            co_selection: BTreeMap::new(),
            bytes_read: 0,
            latency_us: 0,
        }
    }

    /// Records one valid token observation for this expert. Unselected tokens still advance
    /// `valid_tokens` and contribute `0.0` to `weighted_contribution`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_token(
        &mut self,
        selected: bool,
        routing_weight: f64,
        output_l2_norm: f64,
        co_selected_partners: &[usize],
        margin_gap: f64,
        bytes_read: u64,
        latency_us: u64,
    ) -> CoreResult<()> {
        if !routing_weight.is_finite() || !output_l2_norm.is_finite() || !margin_gap.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite observation in DomainProfileAccumulator",
            ));
        }
        if output_l2_norm < 0.0 {
            return Err(CoreError::Config("output_l2_norm must be non-negative"));
        }
        self.valid_tokens = self
            .valid_tokens
            .checked_add(1)
            .ok_or(CoreError::NumericalFault("valid_tokens overflow"))?;
        self.sum_margin_gap += margin_gap;
        self.bytes_read = self
            .bytes_read
            .checked_add(bytes_read)
            .ok_or(CoreError::NumericalFault("bytes_read overflow"))?;
        self.latency_us = self
            .latency_us
            .checked_add(latency_us)
            .ok_or(CoreError::NumericalFault("latency_us overflow"))?;

        if selected {
            self.hits = self
                .hits
                .checked_add(1)
                .ok_or(CoreError::NumericalFault("hits overflow"))?;
            self.sum_weight_hits += routing_weight;
            self.sum_output_norm_hits += output_l2_norm;
            self.sum_weighted_contribution += routing_weight.abs() * output_l2_norm;
            for &partner in co_selected_partners {
                if partner != self.expert_id {
                    let entry = self.co_selection.entry(partner).or_insert(0);
                    *entry = entry
                        .checked_add(1)
                        .ok_or(CoreError::NumericalFault("co_selection overflow"))?;
                }
            }
        }
        Ok(())
    }

    /// Finalizes accumulated token statistics into a validated [`DomainExpertProfile`].
    pub fn finalize(self) -> CoreResult<DomainExpertProfile> {
        let sampled = self.valid_tokens > 0;
        let profile = DomainExpertProfile {
            domain: self.domain,
            layer: self.layer,
            expert_id: self.expert_id,
            hits: self.hits,
            valid_tokens: self.valid_tokens,
            mean_weight: if self.hits > 0 {
                self.sum_weight_hits / (self.hits as f64)
            } else {
                0.0
            },
            mean_output_norm: if self.hits > 0 {
                self.sum_output_norm_hits / (self.hits as f64)
            } else {
                0.0
            },
            weighted_contribution: if sampled {
                self.sum_weighted_contribution / (self.valid_tokens as f64)
            } else {
                0.0
            },
            co_selection: self.co_selection,
            margin_gap: if sampled {
                self.sum_margin_gap / (self.valid_tokens as f64)
            } else {
                0.0
            },
            bytes_read: self.bytes_read,
            latency_us: self.latency_us,
            sampled,
        };
        profile.validate()?;
        Ok(profile)
    }
}

/// Causal intervention definitions locked across all ablation and interaction comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CausalInterventionKind {
    /// Hold token routing fixed to baseline selections and zero target expert outputs.
    FixedRouteZero,
    /// Mask target experts prior to top-k so surviving experts are rerouted and renormalized.
    RerouteAblation,
    /// Keep only the target subset (plus declared shared dependencies).
    KeepOnly,
    /// Re-insert removed expert(s) or apply inverse/recovery patch to measure restorability.
    ReinsertRecovery,
    /// Matched random control removing/keeping the exact same expert budget.
    RandomMatchedControl,
}

/// Paired task-metric measurement (`S(full)` vs `S(intervened)`) for a causal intervention.
#[derive(Clone, Debug, PartialEq)]
pub struct InterventionMeasurement {
    pub domain: String,
    pub target_experts: Vec<usize>,
    pub kind: CausalInterventionKind,
    /// Higher-is-better baseline score `S(full)`.
    pub baseline_score: f64,
    /// Higher-is-better intervened score `S(intervened)`.
    pub intervened_score: f64,
    /// Per-sample paired degradation `S_i(full) - S_i(intervened)` for bootstrap uncertainty.
    pub per_sample_deltas: Vec<f64>,
}

impl InterventionMeasurement {
    /// Validates target set uniqueness, finiteness, and non-empty paired samples.
    pub fn validate(&self) -> CoreResult<()> {
        if self.domain.trim().is_empty() {
            return Err(CoreError::Config(
                "InterventionMeasurement requires non-empty domain",
            ));
        }
        if self.target_experts.is_empty() {
            return Err(CoreError::Config(
                "InterventionMeasurement requires at least one target expert",
            ));
        }
        let mut sorted = self.target_experts.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(CoreError::Config(
                "InterventionMeasurement contains duplicate target expert IDs",
            ));
        }
        if !self.baseline_score.is_finite() || !self.intervened_score.is_finite() {
            return Err(CoreError::NumericalFault(
                "InterventionMeasurement score must be finite",
            ));
        }
        if self.per_sample_deltas.is_empty()
            || self.per_sample_deltas.iter().any(|v| !v.is_finite())
        {
            return Err(CoreError::Config(
                "InterventionMeasurement requires non-empty finite per_sample_deltas",
            ));
        }
        Ok(())
    }

    /// Returns degradation `delta = S(full) - S(intervened)`.
    pub fn delta(&self) -> CoreResult<f64> {
        self.validate()?;
        Ok(self.baseline_score - self.intervened_score)
    }
}

/// Deterministic percentile bootstrap confidence interval.
#[derive(Clone, Debug, PartialEq)]
pub struct BootstrapConfidenceInterval {
    pub point_estimate: f64,
    pub lower: f64,
    pub upper: f64,
    pub confidence_level: f64,
    pub resamples: usize,
    pub sample_count: usize,
    pub seed: u64,
}

/// Computes a deterministic seeded percentile bootstrap CI for the sample mean.
pub fn bootstrap_mean_ci(
    samples: &[f64],
    resamples: usize,
    confidence_level: f64,
    seed: u64,
) -> CoreResult<BootstrapConfidenceInterval> {
    if samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::Config(
            "bootstrap_mean_ci requires non-empty finite samples",
        ));
    }
    if resamples == 0 {
        return Err(CoreError::Config(
            "bootstrap_mean_ci requires resamples >= 1",
        ));
    }
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(CoreError::Config(
            "confidence_level must lie strictly in (0, 1)",
        ));
    }

    let n = samples.len();
    let point_estimate = samples.iter().sum::<f64>() / (n as f64);
    let mut rng = SplitMix64::new(seed);
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut acc = 0.0_f64;
        for _ in 0..n {
            let idx = (rng.next_u64() as usize) % n;
            acc += samples[idx];
        }
        means.push(acc / (n as f64));
    }
    means.sort_by(f64::total_cmp);

    let alpha = 1.0 - confidence_level;
    let lo_idx = ((alpha / 2.0) * ((resamples - 1) as f64)).floor() as usize;
    let hi_idx = ((1.0 - alpha / 2.0) * ((resamples - 1) as f64)).ceil() as usize;
    let lower = means[lo_idx.min(resamples - 1)];
    let upper = means[hi_idx.min(resamples - 1)];

    Ok(BootstrapConfidenceInterval {
        point_estimate,
        lower,
        upper,
        confidence_level,
        resamples,
        sample_count: n,
        seed,
    })
}

/// Pairwise interaction report `delta_pair = delta(e, f) - delta(e) - delta(f)` with CI.
#[derive(Clone, Debug, PartialEq)]
pub struct PairwiseInteractionReport {
    pub domain: String,
    pub expert_a: usize,
    pub expert_b: usize,
    pub mode: CausalInterventionKind,
    pub delta_a: f64,
    pub delta_b: f64,
    pub delta_ab: f64,
    /// Synergy (`> 0`) or redundancy (`< 0`): `delta(e, f) - delta(e) - delta(f)`.
    pub delta_pair: f64,
    pub ci: BootstrapConfidenceInterval,
}

/// Computes `delta_pair = delta(e, f) - delta(e) - delta(f)` strictly locking identical
/// causal intervention mode (`FixedRouteZero` or `RerouteAblation`) across all three terms.
pub fn compute_pairwise_interaction(
    single_a: &InterventionMeasurement,
    single_b: &InterventionMeasurement,
    joint_ab: &InterventionMeasurement,
    bootstrap_resamples: usize,
    confidence_level: f64,
    seed: u64,
) -> CoreResult<PairwiseInteractionReport> {
    single_a.validate()?;
    single_b.validate()?;
    joint_ab.validate()?;

    if single_a.kind != single_b.kind || single_a.kind != joint_ab.kind {
        return Err(CoreError::Config(
            "pairwise interaction forbids mixing different CausalInterventionKind modes",
        ));
    }
    if !matches!(
        single_a.kind,
        CausalInterventionKind::FixedRouteZero | CausalInterventionKind::RerouteAblation
    ) {
        return Err(CoreError::Config(
            "pairwise interaction requires FixedRouteZero or RerouteAblation mode",
        ));
    }
    if single_a.domain != single_b.domain || single_a.domain != joint_ab.domain {
        return Err(CoreError::Config(
            "pairwise interaction measurements must belong to the same domain",
        ));
    }
    if single_a.target_experts.len() != 1
        || single_b.target_experts.len() != 1
        || joint_ab.target_experts.len() != 2
    {
        return Err(CoreError::Config(
            "pairwise interaction requires singleton (e), singleton (f), and joint (e, f)",
        ));
    }
    let expert_a = single_a.target_experts[0];
    let expert_b = single_b.target_experts[0];
    if expert_a == expert_b {
        return Err(CoreError::Config(
            "pairwise interaction requires two distinct experts",
        ));
    }
    let mut expected_pair = [expert_a, expert_b];
    expected_pair.sort_unstable();
    let mut actual_pair = joint_ab.target_experts.clone();
    actual_pair.sort_unstable();
    if actual_pair.as_slice() != expected_pair.as_slice() {
        return Err(CoreError::Config(
            "joint_ab target experts do not match single_a and single_b",
        ));
    }

    let n = single_a.per_sample_deltas.len();
    if single_b.per_sample_deltas.len() != n || joint_ab.per_sample_deltas.len() != n {
        return Err(CoreError::Config(
            "pairwise interaction requires identical paired sample counts",
        ));
    }

    let delta_a = single_a.delta()?;
    let delta_b = single_b.delta()?;
    let delta_ab = joint_ab.delta()?;
    let delta_pair = delta_ab - delta_a - delta_b;

    let sample_interactions: Vec<f64> = (0..n)
        .map(|i| {
            joint_ab.per_sample_deltas[i]
                - single_a.per_sample_deltas[i]
                - single_b.per_sample_deltas[i]
        })
        .collect();
    let ci = bootstrap_mean_ci(
        &sample_interactions,
        bootstrap_resamples,
        confidence_level,
        seed,
    )?;

    Ok(PairwiseInteractionReport {
        domain: single_a.domain.clone(),
        expert_a,
        expert_b,
        mode: single_a.kind,
        delta_a,
        delta_b,
        delta_ab,
        delta_pair,
        ci,
    })
}

/// Epistemic capability attribution labels governed by required experimental evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttributionLabel {
    /// Observational correlation only (stratified hits, contribution, coverage, CI).
    Correlated,
    /// Proven necessary in context via fixed-route zero, reroute ablation, and random control.
    NecessaryInContext,
    /// Proven sufficient subset via keep-only evaluation against equal-budget random control.
    SufficientSubset,
    /// Proven recoverable via reinsertion/inverse or recovery experiment.
    Recoverable,
    /// Proven transferable across target context with all bridge/baseline/protected controls.
    Transferable,
}

/// Required controls for granting [`AttributionLabel::Transferable`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransferControlEvidence {
    pub same_source_reinsert_score: f64,
    pub random_bridge_score: f64,
    pub trained_bridge_score: f64,
    pub target_baseline_score: f64,
    pub protected_domain_preserved: bool,
}

impl TransferControlEvidence {
    pub fn validate(&self) -> CoreResult<()> {
        if !self.same_source_reinsert_score.is_finite()
            || !self.random_bridge_score.is_finite()
            || !self.trained_bridge_score.is_finite()
            || !self.target_baseline_score.is_finite()
        {
            return Err(CoreError::NumericalFault(
                "TransferControlEvidence contains non-finite score",
            ));
        }
        Ok(())
    }
}

/// Complete evidence bundle submitted when requesting an [`AttributionLabel`].
#[derive(Clone, Debug)]
pub struct AttributionEvidence {
    pub profile: DomainExpertProfile,
    pub profile_ci: Option<BootstrapConfidenceInterval>,
    pub fixed_route_zero: Option<InterventionMeasurement>,
    pub reroute_ablation: Option<InterventionMeasurement>,
    pub keep_only: Option<InterventionMeasurement>,
    pub reinsert_recovery: Option<InterventionMeasurement>,
    pub random_matched_control: Option<InterventionMeasurement>,
    pub transfer_controls: Option<TransferControlEvidence>,
    /// Minimum lower-bound degradation margin above random control required for necessity.
    pub significance_threshold: f64,
}

/// Audited verdict returned by [`assign_attribution_label`].
#[derive(Clone, Debug, PartialEq)]
pub struct AttributionVerdict {
    pub label: AttributionLabel,
    pub domain: String,
    pub expert_id: usize,
    pub excess_over_control: Option<f64>,
    pub ci: Option<BootstrapConfidenceInterval>,
    pub summary: String,
}

/// Validates and grants an [`AttributionLabel`] ONLY when the required causal interventions
/// and matched random controls are present and statistically supported.
///
/// Frequency-only statistics CANNOT emit `NecessaryInContext`, `SufficientSubset`,
/// `Recoverable`, or `Transferable` capability labels.
pub fn assign_attribution_label(
    requested: AttributionLabel,
    evidence: &AttributionEvidence,
    bootstrap_resamples: usize,
    confidence_level: f64,
    seed: u64,
) -> CoreResult<AttributionVerdict> {
    evidence.profile.validate()?;
    if !evidence.significance_threshold.is_finite() || evidence.significance_threshold < 0.0 {
        return Err(CoreError::Config(
            "significance_threshold must be finite and non-negative",
        ));
    }
    if matches!(evidence.profile.importance(), ImportanceEstimate::Unknown) {
        return Err(CoreError::Config(
            "cannot assign attribution label for unsampled domain (importance is Unknown)",
        ));
    }

    match requested {
        AttributionLabel::Correlated => {
            let ci = evidence.profile_ci.clone().ok_or(CoreError::Config(
                "Correlated attribution requires observational confidence interval",
            ))?;
            Ok(AttributionVerdict {
                label: AttributionLabel::Correlated,
                domain: evidence.profile.domain.clone(),
                expert_id: evidence.profile.expert_id,
                excess_over_control: None,
                ci: Some(ci),
                summary: "observational_correlation_only".to_string(),
            })
        }
        AttributionLabel::NecessaryInContext => {
            let fixed = evidence.fixed_route_zero.as_ref().ok_or(CoreError::Config(
                "NecessaryInContext forbids frequency-only stats: missing FixedRouteZero ablation",
            ))?;
            let reroute = evidence.reroute_ablation.as_ref().ok_or(CoreError::Config(
                "NecessaryInContext forbids frequency-only stats: missing RerouteAblation",
            ))?;
            let control = evidence
                .random_matched_control
                .as_ref()
                .ok_or(CoreError::Config(
                    "NecessaryInContext requires RandomMatchedControl",
                ))?;
            if fixed.kind != CausalInterventionKind::FixedRouteZero
                || reroute.kind != CausalInterventionKind::RerouteAblation
                || control.kind != CausalInterventionKind::RandomMatchedControl
            {
                return Err(CoreError::Config(
                    "mismatched CausalInterventionKind in NecessaryInContext evidence",
                ));
            }
            let d_fixed = fixed.delta()?;
            let d_reroute = reroute.delta()?;
            let d_ctrl = control.delta()?;
            if fixed.per_sample_deltas.len() != control.per_sample_deltas.len()
                || reroute.per_sample_deltas.len() != control.per_sample_deltas.len()
            {
                return Err(CoreError::Config(
                    "paired ablation and random control sample lengths must match",
                ));
            }
            let excess_samples: Vec<f64> = reroute
                .per_sample_deltas
                .iter()
                .zip(control.per_sample_deltas.iter())
                .map(|(r, c)| r - c)
                .collect();
            let ci =
                bootstrap_mean_ci(&excess_samples, bootstrap_resamples, confidence_level, seed)?;
            let excess_fixed = d_fixed - d_ctrl;
            let excess_reroute = d_reroute - d_ctrl;
            if excess_fixed <= evidence.significance_threshold
                || excess_reroute <= evidence.significance_threshold
                || ci.lower <= evidence.significance_threshold
            {
                return Err(CoreError::Config(
                    "causal ablation degradation does not significantly exceed random control",
                ));
            }
            Ok(AttributionVerdict {
                label: AttributionLabel::NecessaryInContext,
                domain: evidence.profile.domain.clone(),
                expert_id: evidence.profile.expert_id,
                excess_over_control: Some(excess_reroute),
                ci: Some(ci),
                summary: "causal_necessity_verified_over_random_control".to_string(),
            })
        }
        AttributionLabel::SufficientSubset => {
            let keep = evidence.keep_only.as_ref().ok_or(CoreError::Config(
                "SufficientSubset forbids frequency-only stats: missing KeepOnly intervention",
            ))?;
            let control = evidence
                .random_matched_control
                .as_ref()
                .ok_or(CoreError::Config(
                    "SufficientSubset requires equal-budget RandomMatchedControl",
                ))?;
            if keep.kind != CausalInterventionKind::KeepOnly
                || control.kind != CausalInterventionKind::RandomMatchedControl
            {
                return Err(CoreError::Config(
                    "mismatched CausalInterventionKind in SufficientSubset evidence",
                ));
            }
            keep.validate()?;
            control.validate()?;
            if keep.per_sample_deltas.len() != control.per_sample_deltas.len() {
                return Err(CoreError::Config(
                    "KeepOnly and RandomMatchedControl paired sample lengths must match",
                ));
            }
            // Lower degradation (higher intervened_score) than random matched subset = better sufficiency.
            let advantage_samples: Vec<f64> = control
                .per_sample_deltas
                .iter()
                .zip(keep.per_sample_deltas.iter())
                .map(|(c, k)| c - k)
                .collect();
            let ci = bootstrap_mean_ci(
                &advantage_samples,
                bootstrap_resamples,
                confidence_level,
                seed,
            )?;
            let advantage = keep.intervened_score - control.intervened_score;
            if advantage <= evidence.significance_threshold
                || ci.lower <= evidence.significance_threshold
            {
                return Err(CoreError::Config(
                    "KeepOnly subset does not significantly outperform random matched subset",
                ));
            }
            Ok(AttributionVerdict {
                label: AttributionLabel::SufficientSubset,
                domain: evidence.profile.domain.clone(),
                expert_id: evidence.profile.expert_id,
                excess_over_control: Some(advantage),
                ci: Some(ci),
                summary: "sufficient_subset_verified_over_random_control".to_string(),
            })
        }
        AttributionLabel::Recoverable => {
            let reinsert = evidence
                .reinsert_recovery
                .as_ref()
                .ok_or(CoreError::Config(
                    "Recoverable forbids frequency-only stats: missing ReinsertRecovery evidence",
                ))?;
            let ablation = evidence
                .reroute_ablation
                .as_ref()
                .or(evidence.fixed_route_zero.as_ref())
                .ok_or(CoreError::Config(
                    "Recoverable requires a causal ablation baseline alongside ReinsertRecovery",
                ))?;
            if reinsert.kind != CausalInterventionKind::ReinsertRecovery {
                return Err(CoreError::Config(
                    "mismatched CausalInterventionKind for ReinsertRecovery",
                ));
            }
            reinsert.validate()?;
            ablation.validate()?;
            let recovered_gain = reinsert.intervened_score - ablation.intervened_score;
            if recovered_gain <= evidence.significance_threshold {
                return Err(CoreError::Config(
                    "reinsertion/recovery gain did not exceed significance threshold",
                ));
            }
            let ci = bootstrap_mean_ci(
                &reinsert.per_sample_deltas,
                bootstrap_resamples,
                confidence_level,
                seed,
            )?;
            Ok(AttributionVerdict {
                label: AttributionLabel::Recoverable,
                domain: evidence.profile.domain.clone(),
                expert_id: evidence.profile.expert_id,
                excess_over_control: Some(recovered_gain),
                ci: Some(ci),
                summary: "reinsertion_recovery_verified".to_string(),
            })
        }
        AttributionLabel::Transferable => {
            let controls = evidence
                .transfer_controls
                .as_ref()
                .ok_or(CoreError::Config(
                    "Transferable forbids frequency-only stats: missing TransferControlEvidence",
                ))?;
            let random_ctrl = evidence
                .random_matched_control
                .as_ref()
                .ok_or(CoreError::Config(
                    "Transferable requires RandomMatchedControl",
                ))?;
            if random_ctrl.kind != CausalInterventionKind::RandomMatchedControl {
                return Err(CoreError::Config(
                    "mismatched CausalInterventionKind for RandomMatchedControl",
                ));
            }
            controls.validate()?;
            random_ctrl.validate()?;
            if !controls.protected_domain_preserved {
                return Err(CoreError::Config(
                    "Transferable rejected: protected domain degraded",
                ));
            }
            let bridge_gain_over_random =
                controls.trained_bridge_score - controls.random_bridge_score;
            let bridge_gain_over_baseline =
                controls.trained_bridge_score - controls.target_baseline_score;
            if bridge_gain_over_random <= evidence.significance_threshold
                || bridge_gain_over_baseline <= evidence.significance_threshold
            {
                return Err(CoreError::Config(
                    "Transferable rejected: trained bridge failed to beat random bridge and target baseline",
                ));
            }
            let ci = bootstrap_mean_ci(
                &random_ctrl.per_sample_deltas,
                bootstrap_resamples,
                confidence_level,
                seed,
            )?;
            Ok(AttributionVerdict {
                label: AttributionLabel::Transferable,
                domain: evidence.profile.domain.clone(),
                expert_id: evidence.profile.expert_id,
                excess_over_control: Some(bridge_gain_over_random),
                ci: Some(ci),
                summary: "transferability_verified_with_bridge_and_protected_controls".to_string(),
            })
        }
    }
}

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_profile(domain: &str, expert_id: usize) -> DomainExpertProfile {
        let mut acc = DomainProfileAccumulator::new(domain, 0, expert_id);
        // Token 0: selected, w=0.6, norm=2.0 -> contrib=1.2
        acc.observe_token(true, 0.6, 2.0, &[expert_id, 4], 0.35, 1024, 40)
            .unwrap();
        // Token 1: unselected -> contrib=0.0
        acc.observe_token(false, 0.0, 0.0, &[], 0.15, 0, 5).unwrap();
        // Token 2: selected, w=-0.4, norm=3.0 -> contrib=1.2
        acc.observe_token(true, -0.4, 3.0, &[expert_id, 7], 0.40, 1024, 45)
            .unwrap();
        // Token 3: unselected -> contrib=0.0
        acc.observe_token(false, 0.0, 0.0, &[], 0.10, 0, 5).unwrap();
        acc.finalize().unwrap()
    }

    #[test]
    fn t_a2_03_pos() {
        let profile = sample_profile("code_rust", 2);
        assert_eq!(profile.hits, 2);
        assert_eq!(profile.valid_tokens, 4);
        assert!(profile.sampled);
        // mean_t 1[e in route(t)] * |w| * ||F|| = (1.2 + 0 + 1.2 + 0) / 4 = 0.6
        assert!((profile.weighted_contribution - 0.6).abs() < 1e-12);
        assert_eq!(profile.co_selection.get(&4), Some(&1));
        assert_eq!(profile.co_selection.get(&7), Some(&1));
        assert!(matches!(
            profile.importance(),
            ImportanceEstimate::Observed { .. }
        ));

        // Unsampled domain MUST remain Unknown, never 0 importance.
        let unsampled = DomainExpertProfile::unsampled("rare_math", 0, 2);
        assert_eq!(unsampled.importance(), ImportanceEstimate::Unknown);

        // Pairwise interaction: delta(2,7) = 0.30, delta(2) = 0.10, delta(7) = 0.08 => delta_pair = +0.12.
        let m_a = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![2],
            kind: CausalInterventionKind::RerouteAblation,
            baseline_score: 0.90,
            intervened_score: 0.80,
            per_sample_deltas: vec![0.09, 0.10, 0.11, 0.10, 0.10, 0.10],
        };
        let m_b = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![7],
            kind: CausalInterventionKind::RerouteAblation,
            baseline_score: 0.90,
            intervened_score: 0.82,
            per_sample_deltas: vec![0.07, 0.08, 0.09, 0.08, 0.08, 0.08],
        };
        let m_ab = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![2, 7],
            kind: CausalInterventionKind::RerouteAblation,
            baseline_score: 0.90,
            intervened_score: 0.60,
            per_sample_deltas: vec![0.28, 0.30, 0.32, 0.30, 0.30, 0.30],
        };
        let pair = compute_pairwise_interaction(&m_a, &m_b, &m_ab, 200, 0.95, 42).unwrap();
        assert!((pair.delta_pair - 0.12).abs() < 1e-12);
        assert!(pair.ci.lower > 0.10 && pair.ci.upper < 0.14);
        // Deterministic seed yields bit-identical CI.
        let pair_repeat = compute_pairwise_interaction(&m_a, &m_b, &m_ab, 200, 0.95, 42).unwrap();
        assert_eq!(pair, pair_repeat);

        // Full causal + random control evidence grants NecessaryInContext, SufficientSubset,
        // Recoverable, and Transferable.
        let fixed = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![2],
            kind: CausalInterventionKind::FixedRouteZero,
            baseline_score: 0.90,
            intervened_score: 0.72,
            per_sample_deltas: vec![0.17, 0.18, 0.19, 0.18, 0.18, 0.18],
        };
        let random_ctrl = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![5],
            kind: CausalInterventionKind::RandomMatchedControl,
            baseline_score: 0.90,
            intervened_score: 0.89,
            per_sample_deltas: vec![0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        };
        let keep_only = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![2, 7],
            kind: CausalInterventionKind::KeepOnly,
            baseline_score: 0.90,
            intervened_score: 0.87,
            per_sample_deltas: vec![0.03, 0.03, 0.03, 0.03, 0.03, 0.03],
        };
        let keep_random_ctrl = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![1, 5],
            kind: CausalInterventionKind::RandomMatchedControl,
            baseline_score: 0.90,
            intervened_score: 0.55,
            per_sample_deltas: vec![0.35, 0.35, 0.35, 0.35, 0.35, 0.35],
        };
        let reinsert = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![2],
            kind: CausalInterventionKind::ReinsertRecovery,
            baseline_score: 0.90,
            intervened_score: 0.895,
            per_sample_deltas: vec![0.005, 0.005, 0.005, 0.005, 0.005, 0.005],
        };

        let ev_necessary = AttributionEvidence {
            profile: profile.clone(),
            profile_ci: Some(bootstrap_mean_ci(&[0.55, 0.60, 0.65], 100, 0.95, 7).unwrap()),
            fixed_route_zero: Some(fixed),
            reroute_ablation: Some(m_a),
            keep_only: None,
            reinsert_recovery: Some(reinsert),
            random_matched_control: Some(random_ctrl),
            transfer_controls: Some(TransferControlEvidence {
                same_source_reinsert_score: 0.895,
                random_bridge_score: 0.52,
                trained_bridge_score: 0.78,
                target_baseline_score: 0.60,
                protected_domain_preserved: true,
            }),
            significance_threshold: 0.02,
        };
        let v_nec = assign_attribution_label(
            AttributionLabel::NecessaryInContext,
            &ev_necessary,
            200,
            0.95,
            99,
        )
        .unwrap();
        assert_eq!(v_nec.label, AttributionLabel::NecessaryInContext);
        assert!(v_nec.excess_over_control.unwrap() > 0.05);

        let v_rec =
            assign_attribution_label(AttributionLabel::Recoverable, &ev_necessary, 200, 0.95, 99)
                .unwrap();
        assert_eq!(v_rec.label, AttributionLabel::Recoverable);

        let v_tr =
            assign_attribution_label(AttributionLabel::Transferable, &ev_necessary, 200, 0.95, 99)
                .unwrap();
        assert_eq!(v_tr.label, AttributionLabel::Transferable);

        let ev_suff = AttributionEvidence {
            profile,
            profile_ci: None,
            fixed_route_zero: None,
            reroute_ablation: None,
            keep_only: Some(keep_only),
            reinsert_recovery: None,
            random_matched_control: Some(keep_random_ctrl),
            transfer_controls: None,
            significance_threshold: 0.05,
        };
        let v_suff =
            assign_attribution_label(AttributionLabel::SufficientSubset, &ev_suff, 200, 0.95, 99)
                .unwrap();
        assert_eq!(v_suff.label, AttributionLabel::SufficientSubset);
    }

    #[test]
    fn t_a2_03_neg() {
        let profile = sample_profile("code_rust", 2);
        let freq_only = AttributionEvidence {
            profile: profile.clone(),
            profile_ci: Some(bootstrap_mean_ci(&[0.5, 0.6, 0.7], 50, 0.95, 1).unwrap()),
            fixed_route_zero: None,
            reroute_ablation: None,
            keep_only: None,
            reinsert_recovery: None,
            random_matched_control: None,
            transfer_controls: None,
            significance_threshold: 0.01,
        };

        // Frequency-only stats MUST NOT emit capability labels.
        assert!(
            assign_attribution_label(
                AttributionLabel::NecessaryInContext,
                &freq_only,
                100,
                0.95,
                1
            )
            .is_err()
        );
        assert!(
            assign_attribution_label(AttributionLabel::SufficientSubset, &freq_only, 100, 0.95, 1)
                .is_err()
        );
        assert!(
            assign_attribution_label(AttributionLabel::Recoverable, &freq_only, 100, 0.95, 1)
                .is_err()
        );
        assert!(
            assign_attribution_label(AttributionLabel::Transferable, &freq_only, 100, 0.95, 1)
                .is_err()
        );

        // Unsampled domain cannot receive any attribution label.
        let unsampled_ev = AttributionEvidence {
            profile: DomainExpertProfile::unsampled("unseen_domain", 0, 2),
            ..freq_only
        };
        assert!(
            assign_attribution_label(AttributionLabel::Correlated, &unsampled_ev, 100, 0.95, 1)
                .is_err()
        );

        // Mixing FixedRouteZero and RerouteAblation in pairwise subtraction MUST be rejected.
        let m_fixed = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![2],
            kind: CausalInterventionKind::FixedRouteZero,
            baseline_score: 0.9,
            intervened_score: 0.8,
            per_sample_deltas: vec![0.1, 0.1, 0.1],
        };
        let m_reroute = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![7],
            kind: CausalInterventionKind::RerouteAblation,
            baseline_score: 0.9,
            intervened_score: 0.8,
            per_sample_deltas: vec![0.1, 0.1, 0.1],
        };
        let m_joint = InterventionMeasurement {
            domain: "code_rust".to_string(),
            target_experts: vec![2, 7],
            kind: CausalInterventionKind::RerouteAblation,
            baseline_score: 0.9,
            intervened_score: 0.65,
            per_sample_deltas: vec![0.25, 0.25, 0.25],
        };
        assert!(
            compute_pairwise_interaction(&m_fixed, &m_reroute, &m_joint, 100, 0.95, 7).is_err()
        );

        // NecessaryInContext without random matched control MUST be rejected.
        let no_control = AttributionEvidence {
            profile,
            profile_ci: None,
            fixed_route_zero: Some(m_fixed),
            reroute_ablation: Some(InterventionMeasurement {
                domain: "code_rust".to_string(),
                target_experts: vec![2],
                kind: CausalInterventionKind::RerouteAblation,
                baseline_score: 0.9,
                intervened_score: 0.75,
                per_sample_deltas: vec![0.15, 0.15, 0.15],
            }),
            keep_only: None,
            reinsert_recovery: None,
            random_matched_control: None,
            transfer_controls: None,
            significance_threshold: 0.01,
        };
        assert!(
            assign_attribution_label(
                AttributionLabel::NecessaryInContext,
                &no_control,
                100,
                0.95,
                7
            )
            .is_err()
        );
    }
}
