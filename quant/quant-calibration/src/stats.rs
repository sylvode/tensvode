//! Bounded streaming activation statistics (`stats.observe.v1`, `Q20`), MoE cold-expert
//! conservative `p90` prior, and re-exports of FP64 full-vocabulary perturbation scoring
//! (`stats.score.v1`, `Q21`).

use crate::exact_acc::{DeterministicAbsHist, ExactSum384, ExactSumSq640};
use crate::splits::{SplitRole, guard_calibration_split};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

pub use crate::stats_score::{
    CHANNEL_FOLD_DOMAIN, ChannelFoldGuard, LayerAttributionReport, PerturbationScore,
    WeightOrientation, attribute_first_exceeded_layer, score_layer_trace_attribution,
    stats_score_layer_perturbation, stats_score_layer_perturbation_with_targets,
    validate_canonical_nk_shape,
};

/// Canonical `TVQ1:` domain tag for [`StreamingChannelMoments`] digests.
pub const CHANNEL_MOMENTS_DOMAIN: &str = "streaming_channel_moments";

/// Canonical `TVQ1:` domain tag for [`ChannelObserveStats`] (`stats.observe.v1`).
pub const STATS_OBSERVE_DOMAIN: &str = "stats_observe";

/// Bounded, parallel-mergeable Welford second-order moments with a deterministic magnitude
/// quantile histogram (`stats.observe.v1`, `Q20`).
///
/// Backed by exact fixed-point superaccumulators (`ExactSum384` and `ExactSumSq640`) and
/// exact `u64` histogram bin counters so [`Self::merge`] is strictly associative and
/// commutative bit-for-bit regardless of thread schedule or chunk partition boundaries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamingChannelMoments {
    pub count: u64,
    pub mean: f64,
    pub m2: f64,
    pub abs_max: f64,
    sum_acc: ExactSum384,
    sum_sq_acc: ExactSumSq640,
    abs_hist: DeterministicAbsHist,
}

impl Default for StreamingChannelMoments {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingChannelMoments {
    /// Creates an empty channel moment accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            abs_max: 0.0,
            sum_acc: ExactSum384::zero(),
            sum_sq_acc: ExactSumSq640::zero(),
            abs_hist: DeterministicAbsHist::new(),
        }
    }

    fn observe_no_refresh(&mut self, value: f32) -> CoreResult<()> {
        if !value.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "stats.observe.v1",
                "non-finite activation rejected by StreamingChannelMoments::observe",
            ));
        }
        self.count = self.count.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "stats.observe.v1",
                "StreamingChannelMoments sample count overflow",
            )
        })?;
        self.sum_acc.add_f32(value);
        self.sum_sq_acc.add_f32_sq(value);
        let abs_v = value.abs();
        self.abs_max = self.abs_max.max(f64::from(abs_v));
        self.abs_hist.observe_abs(abs_v);
        Ok(())
    }

    /// Observes a single finite activation value, rejecting `NaN`/`±Inf`.
    pub fn observe(&mut self, value: f32) -> CoreResult<()> {
        self.observe_no_refresh(value)?;
        self.refresh_derived();
        Ok(())
    }

    /// Observes a slice of finite activation values.
    pub fn observe_slice(&mut self, values: &[f32]) -> CoreResult<()> {
        for &v in values {
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "stats.observe.v1",
                    "non-finite activation rejected by StreamingChannelMoments::observe_slice",
                ));
            }
            self.count = self.count.checked_add(1).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "stats.observe.v1",
                    "StreamingChannelMoments sample count overflow",
                )
            })?;
            self.sum_acc.add_f32(v);
            self.sum_sq_acc.add_f32_sq(v);
            let abs_v = v.abs();
            self.abs_max = self.abs_max.max(f64::from(abs_v));
            self.abs_hist.observe_abs(abs_v);
        }
        self.refresh_derived();
        Ok(())
    }

    /// Associative and commutative merge of two channel moment accumulators.
    ///
    /// Guarantees `(a.merge(&b)).merge(&c).digest() == a.merge(&b.merge(&c)).digest()`
    /// and bit-for-bit identity with single-threaded sequential observation.
    #[must_use]
    pub fn merge(&self, other: &Self) -> Self {
        if self.count == 0 {
            return other.clone();
        }
        if other.count == 0 {
            return self.clone();
        }
        let count = self.count.saturating_add(other.count);
        let sum_acc = self.sum_acc.merge(&other.sum_acc);
        let sum_sq_acc = self.sum_sq_acc.merge(&other.sum_sq_acc);
        let abs_max = self.abs_max.max(other.abs_max);
        let abs_hist = self.abs_hist.merge(&other.abs_hist);
        let mut merged = Self {
            count,
            mean: 0.0,
            m2: 0.0,
            abs_max,
            sum_acc,
            sum_sq_acc,
            abs_hist,
        };
        merged.refresh_derived();
        merged
    }

    fn refresh_derived(&mut self) {
        self.mean = self.sum_acc.mean_f64(self.count);
        self.m2 = self.sum_sq_acc.m2_f64(&self.sum_acc, self.count);
    }

    /// Population variance `m2 / count` (`0.0` when `count == 0`).
    #[must_use]
    pub fn variance(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.m2 / (self.count as f64)
        }
    }

    /// Deterministic `q`-th quantile estimate (`q in [0.0, 1.0]`) of observed `|x|`.
    pub fn quantile_abs(&self, q: f64) -> CoreResult<f64> {
        self.abs_hist.quantile(q, self.count, self.abs_max)
    }

    /// Canonical `TVQ1:streaming_channel_moments` digest over all sufficient statistics.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(CHANNEL_MOMENTS_DOMAIN)
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.count);
        let mean_norm = if self.mean == 0.0 { 0.0_f64 } else { self.mean };
        let m2_norm = if self.m2 == 0.0 { 0.0_f64 } else { self.m2 };
        let max_norm = if self.abs_max == 0.0 {
            0.0_f64
        } else {
            self.abs_max
        };
        enc.write_u64(mean_norm.to_bits());
        enc.write_u64(m2_norm.to_bits());
        enc.write_u64(max_norm.to_bits());
        self.sum_acc.canonical_encode(enc);
        self.sum_sq_acc.canonical_encode(enc);
        self.abs_hist.canonical_encode(enc);
    }
}

/// Multi-channel activation statistics produced by `stats.observe.v1` (`Q20`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelObserveStats {
    pub split_name: String,
    pub split_role: SplitRole,
    pub channels: Vec<StreamingChannelMoments>,
    pub digest: Digest,
}

impl ChannelObserveStats {
    /// Merges two per-chunk `ChannelObserveStats` produced on the same split and channel width.
    pub fn merge(&self, other: &Self) -> CoreResult<Self> {
        guard_calibration_split(&self.split_name, self.split_role)?;
        guard_calibration_split(&other.split_name, other.split_role)?;
        if self.split_name != other.split_name || self.split_role != other.split_role {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "stats.observe.v1",
                "cannot merge ChannelObserveStats from different calibration splits",
            ));
        }
        if self.channels.len() != other.channels.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "stats.observe.v1",
                format!(
                    "channel count mismatch during merge: {} != {}",
                    self.channels.len(),
                    other.channels.len()
                ),
            ));
        }
        let channels: Vec<StreamingChannelMoments> = self
            .channels
            .iter()
            .zip(other.channels.iter())
            .map(|(a, b)| a.merge(b))
            .collect();
        let digest = compute_observe_digest(&self.split_name, self.split_role, &channels);
        Ok(Self {
            split_name: self.split_name.clone(),
            split_role: self.split_role,
            channels,
            digest,
        })
    }
}

fn compute_observe_digest(
    split_name: &str,
    split_role: SplitRole,
    channels: &[StreamingChannelMoments],
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(split_name);
    enc.write_u8(split_role.tag());
    enc.write_u64(channels.len() as u64);
    for ch in channels {
        ch.canonical_encode(&mut enc);
    }
    enc.finish_domain(STATS_OBSERVE_DOMAIN)
}

/// Observes a `[num_tokens, num_channels]` activation batch into bounded streaming per-channel
/// moments after enforcing the 4-split leakage guard (`stats.observe.v1`, `Q20`).
pub fn stats_observe_activations(
    split_name: &str,
    split_role: SplitRole,
    activations: &[f32],
    num_tokens: usize,
    num_channels: usize,
    cancel: &CancelToken,
) -> CoreResult<ChannelObserveStats> {
    cancel.check("stats.observe.v1")?;
    guard_calibration_split(split_name, split_role)?;
    if num_tokens == 0 || num_channels == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "stats.observe.v1",
            "num_tokens and num_channels must be >= 1",
        ));
    }
    let expected = num_tokens.checked_mul(num_channels).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "stats.observe.v1",
            "activation element count overflow",
        )
    })?;
    if activations.len() != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "stats.observe.v1",
            format!(
                "activations len {} != expected {expected}",
                activations.len()
            ),
        ));
    }
    let mut channels = vec![StreamingChannelMoments::new(); num_channels];
    for tok in 0..num_tokens {
        if tok.is_multiple_of(64) {
            cancel.check("stats.observe.v1")?;
        }
        let row = &activations[tok * num_channels..(tok + 1) * num_channels];
        for (c, &val) in row.iter().enumerate() {
            channels[c].observe_no_refresh(val)?;
        }
    }
    for ch in &mut channels {
        ch.refresh_derived();
    }
    let digest = compute_observe_digest(split_name, split_role, &channels);
    Ok(ChannelObserveStats {
        split_name: split_name.to_string(),
        split_role,
        channels,
        digest,
    })
}

/// Observation sufficiency classification for routed MoE experts (`Q20`, §8.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExpertStatStatus {
    Sufficient,
    Insufficient,
}

/// Per-expert routing hit count and sufficiency classification (`Q20`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExpertRouteStats {
    pub layer_idx: u32,
    pub origin_id: u32,
    pub hit_count: u64,
    pub status: ExpertStatStatus,
}

/// Per-expert distortion sensitivity record used for conservative cold-expert `p90` assignment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertSensitivityRecord {
    pub layer_idx: u32,
    pub origin_id: u32,
    pub hit_count: u64,
    pub status: ExpertStatStatus,
    pub sensitivity: f64,
}

impl ExpertSensitivityRecord {
    /// Extracts the lightweight [`ExpertRouteStats`] summary.
    #[must_use]
    pub const fn route_stats(&self) -> ExpertRouteStats {
        ExpertRouteStats {
            layer_idx: self.layer_idx,
            origin_id: self.origin_id,
            hit_count: self.hit_count,
            status: self.status,
        }
    }
}

/// Marks every expert with `hit_count < min_hits` (including `0`) as
/// [`ExpertStatStatus::Insufficient`] and assigns the layer's `p90` distortion sensitivity of
/// sufficiently observed experts (`Q20`, `Q76`, §8.1).
///
/// Never assigns `0.0` loss to cold experts so unobserved experts are never squashed to `0.5 bpw`.
pub fn apply_cold_expert_p90_prior(
    layer_sensitivities: &mut [ExpertSensitivityRecord],
    min_hits: u64,
) -> CoreResult<()> {
    if layer_sensitivities.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_cold_expert_p90_prior",
            "layer_sensitivities must be non-empty",
        ));
    }
    if min_hits == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_cold_expert_p90_prior",
            "min_hits must be >= 1 so 0-hit experts cannot bypass cold-expert protection",
        ));
    }
    let layer_idx = layer_sensitivities[0].layer_idx;
    let mut seen_origins = BTreeSet::new();
    let mut sufficient_vals = Vec::new();

    for rec in layer_sensitivities.iter() {
        if rec.layer_idx != layer_idx {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "apply_cold_expert_p90_prior",
                format!(
                    "mixed layer_idx in slice: expected {layer_idx}, found {}",
                    rec.layer_idx
                ),
            ));
        }
        if !seen_origins.insert(rec.origin_id) {
            return Err(CoreError::quant(
                QuantErrorCode::ProjectionDesync,
                "apply_cold_expert_p90_prior",
                format!(
                    "duplicate expert origin_id {} in layer {layer_idx}",
                    rec.origin_id
                ),
            ));
        }
        if !rec.sensitivity.is_finite() || rec.sensitivity < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "apply_cold_expert_p90_prior",
                format!(
                    "expert ({layer_idx}, {}) has invalid sensitivity {}",
                    rec.origin_id, rec.sensitivity
                ),
            ));
        }
        if rec.hit_count >= min_hits {
            sufficient_vals.push(rec.sensitivity);
        }
    }

    if sufficient_vals.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "apply_cold_expert_p90_prior",
            format!("layer {layer_idx} has zero experts meeting min_hits={min_hits}"),
        ));
    }

    sufficient_vals.sort_by(f64::total_cmp);
    let m = sufficient_vals.len();
    let p90_idx = (90 * m).div_ceil(100).saturating_sub(1).min(m - 1);
    let p90 = sufficient_vals[p90_idx];
    if !p90.is_finite() || p90 <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "apply_cold_expert_p90_prior",
            format!(
                "layer {layer_idx} derived non-positive p90={p90}; refusing to assign 0.0 loss to cold experts"
            ),
        ));
    }

    for rec in layer_sensitivities.iter_mut() {
        if rec.hit_count < min_hits {
            rec.status = ExpertStatStatus::Insufficient;
            rec.sensitivity = p90;
        } else {
            rec.status = ExpertStatStatus::Sufficient;
        }
    }
    Ok(())
}

/// Validates that no cold expert (`hit_count < min_hits` or `Insufficient`) carries zero or
/// non-positive sensitivity (`Q20` / `Q76` anti-zero-loss guard).
pub fn validate_no_zero_loss_cold_experts(
    layer_sensitivities: &[ExpertSensitivityRecord],
    min_hits: u64,
) -> CoreResult<()> {
    if min_hits == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_no_zero_loss_cold_experts",
            "min_hits must be >= 1",
        ));
    }
    for rec in layer_sensitivities {
        if !rec.sensitivity.is_finite() || rec.sensitivity < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "validate_no_zero_loss_cold_experts",
                format!(
                    "expert ({}, {}) has invalid sensitivity {}",
                    rec.layer_idx, rec.origin_id, rec.sensitivity
                ),
            ));
        }
        let is_cold = rec.hit_count < min_hits || rec.status == ExpertStatStatus::Insufficient;
        if is_cold {
            if rec.status != ExpertStatStatus::Insufficient {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "validate_no_zero_loss_cold_experts",
                    format!(
                        "cold expert ({}, {}) with hit_count={} must be marked Insufficient",
                        rec.layer_idx, rec.origin_id, rec.hit_count
                    ),
                ));
            }
            if rec.sensitivity <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "validate_no_zero_loss_cold_experts",
                    format!(
                        "cold expert ({}, {}) has forbidden zero/non-positive loss {}",
                        rec.layer_idx, rec.origin_id, rec.sensitivity
                    ),
                ));
            }
        }
    }
    Ok(())
}
