//! Streaming per-domain MoE profiler (`A2.02`) with exact commutative/associative
//! fixed-point shard merging, route-conservation verification, and explicit `Unknown`
//! status for unsampled domains.

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult};

use crate::qwen4_gguf::Qwen4MoeLayerTrace;

/// Exact power-of-two fixed-point scale (`2^40`) for bit-for-bit commutative and associative
/// floating-point sufficient statistics across arbitrary shard splits and merge orders.
const Q40_SCALE: f64 = 1_099_511_627_776.0;

#[inline]
fn f64_to_q40(val: f64) -> CoreResult<i128> {
    if !val.is_finite() {
        return Err(CoreError::InvalidLayout(
            "non-finite floating-point value in MoE domain profiler",
        ));
    }
    let scaled = val * Q40_SCALE;
    if !scaled.is_finite() || scaled.abs() > 1e35 {
        return Err(CoreError::InvalidLayout(
            "MoE domain profiler fixed-point accumulator out of range",
        ));
    }
    Ok(scaled.round() as i128)
}

#[inline]
fn q40_to_f64(q: i128) -> f64 {
    (q as f64) / Q40_SCALE
}

/// Observation status for a `(layer, domain)` slice (`A2.02`).
///
/// Unsampled domains MUST remain `Unknown` — NEVER zero importance!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainStatus {
    Observed,
    Unknown,
}

/// Exact sufficient statistics tracked per `(layer, domain, source_expert_id)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpertDomainStats {
    pub source_expert_id: usize,
    pub hit_count: u64,
    pub sum_routing_weight_q40: i128,
    pub sum_output_l2_norm_q40: i128,
    pub sum_weighted_residual_contrib_q40: i128,
    pub sum_margin_gap_q40: i128,
    pub bytes_read: u64,
    pub latency_us: u64,
}

impl ExpertDomainStats {
    #[must_use]
    pub const fn new(source_expert_id: usize) -> Self {
        Self {
            source_expert_id,
            hit_count: 0,
            sum_routing_weight_q40: 0,
            sum_output_l2_norm_q40: 0,
            sum_weighted_residual_contrib_q40: 0,
            sum_margin_gap_q40: 0,
            bytes_read: 0,
            latency_us: 0,
        }
    }

    /// Mean routing weight over all hits of this expert (`0.0` if `hit_count == 0`).
    #[must_use]
    pub fn mean_routing_weight(&self) -> f64 {
        if self.hit_count == 0 {
            0.0
        } else {
            q40_to_f64(self.sum_routing_weight_q40) / (self.hit_count as f64)
        }
    }

    /// Mean unweighted output L2 norm `||F_e(x_t)||_2` over all hits of this expert.
    #[must_use]
    pub fn mean_output_l2_norm(&self) -> f64 {
        if self.hit_count == 0 {
            0.0
        } else {
            q40_to_f64(self.sum_output_l2_norm_q40) / (self.hit_count as f64)
        }
    }

    /// Exact weighted residual contribution `mean_t 1[e in route(t)] * |w_{t,e}| * ||F_e(x_t)||_2`.
    #[must_use]
    pub fn weighted_residual_contrib(&self, valid_tokens: u64) -> f64 {
        if valid_tokens == 0 {
            0.0
        } else {
            q40_to_f64(self.sum_weighted_residual_contrib_q40) / (valid_tokens as f64)
        }
    }

    /// Mean router margin gap `top_k - top_{k+1}` on tokens where this expert was selected.
    #[must_use]
    pub fn mean_margin_gap(&self) -> f64 {
        if self.hit_count == 0 {
            0.0
        } else {
            q40_to_f64(self.sum_margin_gap_q40) / (self.hit_count as f64)
        }
    }

    fn merge_checked(&mut self, other: &Self) -> CoreResult<()> {
        if self.source_expert_id != other.source_expert_id {
            return Err(CoreError::InvalidLayout(
                "cannot merge ExpertDomainStats for different source_expert_id",
            ));
        }
        self.hit_count = self
            .hit_count
            .checked_add(other.hit_count)
            .ok_or(CoreError::InvalidLayout("expert hit_count overflow"))?;
        self.sum_routing_weight_q40 = self
            .sum_routing_weight_q40
            .checked_add(other.sum_routing_weight_q40)
            .ok_or(CoreError::InvalidLayout("routing weight sum overflow"))?;
        self.sum_output_l2_norm_q40 = self
            .sum_output_l2_norm_q40
            .checked_add(other.sum_output_l2_norm_q40)
            .ok_or(CoreError::InvalidLayout("output L2 norm sum overflow"))?;
        self.sum_weighted_residual_contrib_q40 = self
            .sum_weighted_residual_contrib_q40
            .checked_add(other.sum_weighted_residual_contrib_q40)
            .ok_or(CoreError::InvalidLayout(
                "weighted residual contribution sum overflow",
            ))?;
        self.sum_margin_gap_q40 = self
            .sum_margin_gap_q40
            .checked_add(other.sum_margin_gap_q40)
            .ok_or(CoreError::InvalidLayout("margin gap sum overflow"))?;
        self.bytes_read = self
            .bytes_read
            .checked_add(other.bytes_read)
            .ok_or(CoreError::InvalidLayout("bytes_read overflow"))?;
        self.latency_us = self
            .latency_us
            .checked_add(other.latency_us)
            .ok_or(CoreError::InvalidLayout("latency_us overflow"))?;
        Ok(())
    }
}

/// Per `(layer, domain)` streaming MoE profile with pairwise co-selection tracking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerDomainProfile {
    pub layer: usize,
    pub domain: String,
    pub status: DomainStatus,
    pub top_k: usize,
    pub valid_tokens: u64,
    pub sum_margin_gap_q40: i128,
    pub total_bytes_read: u64,
    pub total_latency_us: u64,
    pub experts: BTreeMap<usize, ExpertDomainStats>,
    pub co_selection_counts: BTreeMap<(usize, usize), u64>,
}

impl LayerDomainProfile {
    /// Total expert hits summed across all experts in this `(layer, domain)` profile.
    #[must_use]
    pub fn total_expert_hits(&self) -> u64 {
        self.experts.values().map(|e| e.hit_count).sum()
    }

    /// Mean router margin gap `top_k - top_{k+1}` across all `valid_tokens`.
    #[must_use]
    pub fn mean_margin_gap(&self) -> f64 {
        if self.valid_tokens == 0 {
            0.0
        } else {
            q40_to_f64(self.sum_margin_gap_q40) / (self.valid_tokens as f64)
        }
    }

    /// Verifies strict route conservation: `sum_e(hits(l, e)) == valid_tokens * top_k`.
    pub fn verify_route_conservation(&self) -> CoreResult<()> {
        match self.status {
            DomainStatus::Unknown => {
                if self.valid_tokens != 0 || !self.experts.is_empty() {
                    return Err(CoreError::ArtifactCorrupted(
                        "Unknown domain profile cannot contain observed tokens or expert hits",
                    ));
                }
                Ok(())
            }
            DomainStatus::Observed => {
                if self.top_k == 0 || self.valid_tokens == 0 {
                    return Err(CoreError::ArtifactCorrupted(
                        "Observed domain profile must have top_k > 0 and valid_tokens > 0",
                    ));
                }
                let expected_hits = self
                    .valid_tokens
                    .checked_mul(self.top_k as u64)
                    .ok_or(CoreError::InvalidLayout("expected hits overflow"))?;
                let mut observed_hits = 0_u64;
                for (&eid, stats) in &self.experts {
                    if stats.source_expert_id != eid {
                        return Err(CoreError::ArtifactCorrupted(
                            "ExpertDomainStats key mismatch with source_expert_id",
                        ));
                    }
                    observed_hits = observed_hits
                        .checked_add(stats.hit_count)
                        .ok_or(CoreError::InvalidLayout("observed hits overflow"))?;
                }
                if observed_hits != expected_hits {
                    return Err(CoreError::ArtifactCorrupted(
                        "MoE route conservation violation: sum(hits) != valid_tokens * top_k",
                    ));
                }
                // Verify pairwise co-selection conservation: each token contributes C(k, 2) pairs.
                let pairs_per_tok = (self.top_k as u64)
                    .checked_mul((self.top_k.saturating_sub(1)) as u64)
                    .map(|p| p / 2)
                    .ok_or(CoreError::InvalidLayout("co-selection pair count overflow"))?;
                let expected_pairs = self
                    .valid_tokens
                    .checked_mul(pairs_per_tok)
                    .ok_or(CoreError::InvalidLayout("expected pairs overflow"))?;
                let mut observed_pairs = 0_u64;
                for (&(a, b), &count) in &self.co_selection_counts {
                    if a >= b {
                        return Err(CoreError::ArtifactCorrupted(
                            "co_selection_counts pair must satisfy a < b",
                        ));
                    }
                    observed_pairs = observed_pairs
                        .checked_add(count)
                        .ok_or(CoreError::InvalidLayout("observed pairs overflow"))?;
                }
                if observed_pairs != expected_pairs {
                    return Err(CoreError::ArtifactCorrupted(
                        "MoE co-selection pair conservation violation",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Mergeable shard snapshot produced by a worker running [`StreamingDomainProfiler`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DomainProfileShard {
    pub declared_domains: BTreeSet<String>,
    pub profiles: BTreeMap<(usize, String), LayerDomainProfile>,
}

impl DomainProfileShard {
    /// Verifies route conservation across every `(layer, domain)` slice in this shard.
    pub fn verify_route_conservation(&self) -> CoreResult<()> {
        for ((layer, domain), prof) in &self.profiles {
            if prof.layer != *layer || prof.domain != *domain {
                return Err(CoreError::ArtifactCorrupted(
                    "DomainProfileShard key mismatch with LayerDomainProfile metadata",
                ));
            }
            prof.verify_route_conservation()?;
        }
        Ok(())
    }
}

/// Streaming per-domain MoE profiler (`A2.02`) supporting exact commutative/associative
/// distributed shard merging and strict `Unknown` accounting for unsampled domains.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamingDomainProfiler {
    declared_domains: BTreeSet<String>,
    profiles: BTreeMap<(usize, String), LayerDomainProfile>,
}

impl StreamingDomainProfiler {
    #[must_use]
    pub fn new<I, S>(declared_domains: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut set = BTreeSet::new();
        for d in declared_domains {
            let s = d.into();
            if !s.is_empty() {
                set.insert(s);
            }
        }
        Self {
            declared_domains: set,
            profiles: BTreeMap::new(),
        }
    }

    /// Registers a domain in the profiler's domain universe (starts as `DomainStatus::Unknown`).
    pub fn declare_domain(&mut self, domain: impl Into<String>) {
        let s = domain.into();
        if !s.is_empty() {
            self.declared_domains.insert(s);
        }
    }

    /// Returns all declared/observed domain names.
    #[must_use]
    pub fn declared_domains(&self) -> &BTreeSet<String> {
        &self.declared_domains
    }

    /// Records one valid routed token observation for `(layer, domain)`.
    ///
    /// Strictly enforces exact route completeness (`selected_source_ids.len() == top_k`,
    /// unique source IDs, finite weights/norms/margin) so dropped routes are rejected immediately.
    #[allow(clippy::too_many_arguments)]
    pub fn record_token_route(
        &mut self,
        layer: usize,
        domain: &str,
        top_k: usize,
        selected_source_ids: &[usize],
        selected_weights: &[f32],
        expert_output_l2_norms: &[f32],
        router_margin_gap: f32,
        per_expert_bytes_read: &[u64],
        per_expert_latency_us: &[u64],
    ) -> CoreResult<()> {
        if domain.is_empty() {
            return Err(CoreError::Config("domain name must be non-empty"));
        }
        if top_k == 0 {
            return Err(CoreError::Config("top_k must be > 0"));
        }
        if selected_source_ids.len() != top_k
            || selected_weights.len() != top_k
            || expert_output_l2_norms.len() != top_k
            || per_expert_bytes_read.len() != top_k
            || per_expert_latency_us.len() != top_k
        {
            return Err(CoreError::ArtifactCorrupted(
                "MoE route loss or length mismatch: selected experts must equal top_k",
            ));
        }

        // Reject duplicate source expert IDs in a single token route.
        let mut sorted_ids: Vec<usize> = selected_source_ids.to_vec();
        sorted_ids.sort_unstable();
        for pair in sorted_ids.windows(2) {
            if pair[0] == pair[1] {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate source_expert_id inside a single token route",
                ));
            }
        }

        let margin_q40 = f64_to_q40(f64::from(router_margin_gap))?;
        let mut prepared = Vec::with_capacity(top_k);
        let mut step_bytes = 0_u64;
        let mut step_latency = 0_u64;
        for idx in 0..top_k {
            let w = f64::from(selected_weights[idx]);
            let norm = f64::from(expert_output_l2_norms[idx]);
            if !w.is_finite() || !norm.is_finite() || norm < 0.0 {
                return Err(CoreError::InvalidLayout(
                    "invalid non-finite or negative weight/norm in MoE domain profile",
                ));
            }
            let w_q40 = f64_to_q40(w)?;
            let norm_q40 = f64_to_q40(norm)?;
            let contrib_q40 = f64_to_q40(w.abs() * norm)?;
            step_bytes = step_bytes
                .checked_add(per_expert_bytes_read[idx])
                .ok_or(CoreError::InvalidLayout("step bytes_read overflow"))?;
            step_latency = step_latency
                .checked_add(per_expert_latency_us[idx])
                .ok_or(CoreError::InvalidLayout("step latency_us overflow"))?;
            prepared.push((
                selected_source_ids[idx],
                w_q40,
                norm_q40,
                contrib_q40,
                per_expert_bytes_read[idx],
                per_expert_latency_us[idx],
            ));
        }

        let key = (layer, domain.to_string());
        if let Some(existing) = self.profiles.get(&key) {
            if existing.top_k != top_k {
                return Err(CoreError::InvalidLayout(
                    "inconsistent top_k for existing (layer, domain) profile",
                ));
            }
        }

        self.declared_domains.insert(domain.to_string());
        let prof = self
            .profiles
            .entry(key)
            .or_insert_with(|| LayerDomainProfile {
                layer,
                domain: domain.to_string(),
                status: DomainStatus::Observed,
                top_k,
                valid_tokens: 0,
                sum_margin_gap_q40: 0,
                total_bytes_read: 0,
                total_latency_us: 0,
                experts: BTreeMap::new(),
                co_selection_counts: BTreeMap::new(),
            });

        prof.status = DomainStatus::Observed;
        prof.valid_tokens = prof
            .valid_tokens
            .checked_add(1)
            .ok_or(CoreError::InvalidLayout("valid_tokens overflow"))?;
        prof.sum_margin_gap_q40 = prof
            .sum_margin_gap_q40
            .checked_add(margin_q40)
            .ok_or(CoreError::InvalidLayout("layer margin gap sum overflow"))?;
        prof.total_bytes_read = prof
            .total_bytes_read
            .checked_add(step_bytes)
            .ok_or(CoreError::InvalidLayout("layer total_bytes_read overflow"))?;
        prof.total_latency_us = prof
            .total_latency_us
            .checked_add(step_latency)
            .ok_or(CoreError::InvalidLayout("layer total_latency_us overflow"))?;

        for (eid, w_q40, norm_q40, contrib_q40, bytes_r, lat_u) in prepared {
            let entry = prof
                .experts
                .entry(eid)
                .or_insert_with(|| ExpertDomainStats::new(eid));
            entry.hit_count = entry
                .hit_count
                .checked_add(1)
                .ok_or(CoreError::InvalidLayout("expert hit_count overflow"))?;
            entry.sum_routing_weight_q40 = entry
                .sum_routing_weight_q40
                .checked_add(w_q40)
                .ok_or(CoreError::InvalidLayout("routing weight sum overflow"))?;
            entry.sum_output_l2_norm_q40 = entry
                .sum_output_l2_norm_q40
                .checked_add(norm_q40)
                .ok_or(CoreError::InvalidLayout("output L2 norm sum overflow"))?;
            entry.sum_weighted_residual_contrib_q40 = entry
                .sum_weighted_residual_contrib_q40
                .checked_add(contrib_q40)
                .ok_or(CoreError::InvalidLayout(
                    "weighted residual contribution sum overflow",
                ))?;
            entry.sum_margin_gap_q40 = entry
                .sum_margin_gap_q40
                .checked_add(margin_q40)
                .ok_or(CoreError::InvalidLayout("expert margin gap sum overflow"))?;
            entry.bytes_read = entry
                .bytes_read
                .checked_add(bytes_r)
                .ok_or(CoreError::InvalidLayout("expert bytes_read overflow"))?;
            entry.latency_us = entry
                .latency_us
                .checked_add(lat_u)
                .ok_or(CoreError::InvalidLayout("expert latency_us overflow"))?;
        }

        // Canonical pairwise co-selection pairs (a < b).
        for i in 0..sorted_ids.len() {
            for j in (i + 1)..sorted_ids.len() {
                let pair = (sorted_ids[i], sorted_ids[j]);
                let slot = prof.co_selection_counts.entry(pair).or_insert(0);
                *slot = slot
                    .checked_add(1)
                    .ok_or(CoreError::InvalidLayout("co-selection count overflow"))?;
            }
        }
        Ok(())
    }

    /// Records a real Qwen4 layer execution trace produced by `Qwen4ExpGgufEngine`.
    pub fn record_from_layer_trace(
        &mut self,
        domain: &str,
        top_k: usize,
        trace: &Qwen4MoeLayerTrace,
        bytes_per_expert: u64,
        latency_us_per_expert: u64,
    ) -> CoreResult<()> {
        let ids: Vec<usize> = trace
            .selected_expert_ids
            .iter()
            .map(|&id| id as usize)
            .collect();
        let bytes = vec![bytes_per_expert; ids.len()];
        let lats = vec![latency_us_per_expert; ids.len()];
        self.record_token_route(
            trace.layer_idx,
            domain,
            top_k,
            &ids,
            &trace.selected_expert_weights,
            &trace.expert_output_l2_norms,
            trace.router_margin_gap,
            &bytes,
            &lats,
        )
    }

    /// Verifies `sum_e(hits(l, e)) == valid_tokens * k` across every observed `(layer, domain)`.
    pub fn verify_route_conservation(&self) -> CoreResult<()> {
        for prof in self.profiles.values() {
            prof.verify_route_conservation()?;
        }
        Ok(())
    }

    /// Exports an immutable, verified [`DomainProfileShard`] snapshot for distributed merging.
    pub fn snapshot_shard(&self) -> CoreResult<DomainProfileShard> {
        self.verify_route_conservation()?;
        Ok(DomainProfileShard {
            declared_domains: self.declared_domains.clone(),
            profiles: self.profiles.clone(),
        })
    }

    /// Exact commutative and associative merge of a worker shard profile (`A2.02`).
    ///
    /// Fails closed (without mutating `self`) if `shard_profile` violates route conservation,
    /// has mismatched `top_k`, or overflows any counter.
    pub fn merge(&mut self, shard_profile: &DomainProfileShard) -> CoreResult<()> {
        shard_profile.verify_route_conservation()?;

        // Stage merge on a clone so any error leaves `self` untouched.
        let mut staged = self.clone();
        for d in &shard_profile.declared_domains {
            staged.declared_domains.insert(d.clone());
        }
        for (key, incoming) in &shard_profile.profiles {
            if incoming.status == DomainStatus::Unknown {
                continue;
            }
            match staged.profiles.get_mut(key) {
                None => {
                    staged.profiles.insert(key.clone(), incoming.clone());
                }
                Some(dst) => {
                    if dst.top_k != incoming.top_k {
                        return Err(CoreError::InvalidLayout(
                            "cannot merge DomainProfileShard with mismatched top_k",
                        ));
                    }
                    dst.status = DomainStatus::Observed;
                    dst.valid_tokens = dst
                        .valid_tokens
                        .checked_add(incoming.valid_tokens)
                        .ok_or(CoreError::InvalidLayout("merged valid_tokens overflow"))?;
                    dst.sum_margin_gap_q40 = dst
                        .sum_margin_gap_q40
                        .checked_add(incoming.sum_margin_gap_q40)
                        .ok_or(CoreError::InvalidLayout("merged margin gap overflow"))?;
                    dst.total_bytes_read = dst
                        .total_bytes_read
                        .checked_add(incoming.total_bytes_read)
                        .ok_or(CoreError::InvalidLayout("merged total_bytes_read overflow"))?;
                    dst.total_latency_us = dst
                        .total_latency_us
                        .checked_add(incoming.total_latency_us)
                        .ok_or(CoreError::InvalidLayout("merged total_latency_us overflow"))?;
                    for (&eid, inc_stats) in &incoming.experts {
                        match dst.experts.get_mut(&eid) {
                            Some(cur) => cur.merge_checked(inc_stats)?,
                            None => {
                                dst.experts.insert(eid, inc_stats.clone());
                            }
                        }
                    }
                    for (&pair, &cnt) in &incoming.co_selection_counts {
                        let slot = dst.co_selection_counts.entry(pair).or_insert(0);
                        *slot = slot.checked_add(cnt).ok_or(CoreError::InvalidLayout(
                            "merged co-selection count overflow",
                        ))?;
                    }
                }
            }
        }
        staged.verify_route_conservation()?;
        *self = staged;
        Ok(())
    }

    /// Returns whether `(layer, domain)` has observed samples or remains `DomainStatus::Unknown`.
    #[must_use]
    pub fn domain_status(&self, layer: usize, domain: &str) -> DomainStatus {
        match self.profiles.get(&(layer, domain.to_string())) {
            Some(p) if p.status == DomainStatus::Observed && p.valid_tokens > 0 => {
                DomainStatus::Observed
            }
            _ => DomainStatus::Unknown,
        }
    }

    /// Returns the observed weighted residual importance for `(layer, domain, source_expert_id)`,
    /// or `None` when the domain is `DomainStatus::Unknown` (NEVER returns `0.0` for unsampled domains!).
    #[must_use]
    pub fn expert_importance_checked(
        &self,
        layer: usize,
        domain: &str,
        source_expert_id: usize,
    ) -> Option<f64> {
        let prof = self.profiles.get(&(layer, domain.to_string()))?;
        if prof.status != DomainStatus::Observed || prof.valid_tokens == 0 {
            return None;
        }
        let val = prof
            .experts
            .get(&source_expert_id)
            .map_or(0.0, |e| e.weighted_residual_contrib(prof.valid_tokens));
        Some(val)
    }

    /// Returns the full profile for `(layer, domain)` if observed.
    #[must_use]
    pub fn profile(&self, layer: usize, domain: &str) -> Option<&LayerDomainProfile> {
        self.profiles
            .get(&(layer, domain.to_string()))
            .filter(|p| p.status == DomainStatus::Observed && p.valid_tokens > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SampleToken {
        layer: usize,
        domain: &'static str,
        ids: [usize; 2],
        weights: [f32; 2],
        norms: [f32; 2],
        margin: f32,
        bytes: [u64; 2],
        latency: [u64; 2],
    }

    fn synthetic_corpus() -> Vec<SampleToken> {
        vec![
            SampleToken {
                layer: 0,
                domain: "code",
                ids: [1, 4],
                weights: [0.62, 0.38],
                norms: [2.5, 1.75],
                margin: 0.14,
                bytes: [4096, 4096],
                latency: [12, 15],
            },
            SampleToken {
                layer: 0,
                domain: "code",
                ids: [4, 7],
                weights: [0.71, 0.29],
                norms: [3.25, 1.125],
                margin: 0.22,
                bytes: [4096, 4096],
                latency: [11, 18],
            },
            SampleToken {
                layer: 0,
                domain: "code",
                ids: [1, 7],
                weights: [0.55, 0.45],
                norms: [2.0, 2.25],
                margin: 0.08,
                bytes: [4096, 4096],
                latency: [14, 16],
            },
            SampleToken {
                layer: 0,
                domain: "math",
                ids: [2, 5],
                weights: [0.80, 0.20],
                norms: [4.5, 0.75],
                margin: 0.31,
                bytes: [4096, 4096],
                latency: [9, 13],
            },
            SampleToken {
                layer: 1,
                domain: "code",
                ids: [0, 3],
                weights: [0.65, 0.35],
                norms: [1.5, 2.75],
                margin: 0.19,
                bytes: [4096, 4096],
                latency: [10, 14],
            },
            SampleToken {
                layer: 1,
                domain: "code",
                ids: [3, 6],
                weights: [0.52, 0.48],
                norms: [2.25, 1.875],
                margin: 0.05,
                bytes: [4096, 4096],
                latency: [13, 17],
            },
        ]
    }

    fn feed(profiler: &mut StreamingDomainProfiler, items: &[SampleToken]) {
        for s in items {
            profiler
                .record_token_route(
                    s.layer,
                    s.domain,
                    2,
                    &s.ids,
                    &s.weights,
                    &s.norms,
                    s.margin,
                    &s.bytes,
                    &s.latency,
                )
                .expect("record valid route");
        }
    }

    #[test]
    fn t_a2_02_pos() {
        let corpus = synthetic_corpus();
        let domains = ["code", "math", "biomedical"];

        // 1. Single-process reference profiler.
        let mut single = StreamingDomainProfiler::new(domains);
        feed(&mut single, &corpus);
        single
            .verify_route_conservation()
            .expect("single route conservation");

        // 2. Three distributed shards split across arbitrary slices and merged in BOTH orders.
        let mut w1 = StreamingDomainProfiler::new(domains);
        let mut w2 = StreamingDomainProfiler::new(domains);
        let mut w3 = StreamingDomainProfiler::new(domains);
        feed(&mut w1, &corpus[0..2]);
        feed(&mut w2, &corpus[2..4]);
        feed(&mut w3, &corpus[4..6]);

        let s1 = w1.snapshot_shard().expect("s1");
        let s2 = w2.snapshot_shard().expect("s2");
        let s3 = w3.snapshot_shard().expect("s3");

        let mut merged_fwd = StreamingDomainProfiler::new(domains);
        merged_fwd.merge(&s1).expect("merge s1");
        merged_fwd.merge(&s2).expect("merge s2");
        merged_fwd.merge(&s3).expect("merge s3");

        let mut merged_rev = StreamingDomainProfiler::new(domains);
        merged_rev.merge(&s3).expect("merge s3");
        merged_rev.merge(&s2).expect("merge s2");
        merged_rev.merge(&s1).expect("merge s1");

        // Exact bit-for-bit equality across single-process, forward merge, and reversed merge!
        assert_eq!(merged_fwd, single);
        assert_eq!(merged_rev, single);

        // Verify exact route conservation: sum_e(hits(l, e)) == valid_tokens * k.
        let p0_code = merged_fwd.profile(0, "code").expect("layer 0 code profile");
        assert_eq!(p0_code.valid_tokens, 3);
        assert_eq!(p0_code.total_expert_hits(), 3 * 2);
        assert_eq!(p0_code.co_selection_counts.get(&(1, 4)), Some(&1));
        assert_eq!(p0_code.co_selection_counts.get(&(4, 7)), Some(&1));
        assert_eq!(p0_code.co_selection_counts.get(&(1, 7)), Some(&1));

        // Verify weighted residual contribution exact formula:
        // Expert 4 selected on token 0 (0.38 * 1.75 = 0.665) and token 1 (0.71 * 3.25 = 2.3075)
        // across valid_tokens = 3 => (0.665 + 2.3075) / 3.
        let e4 = p0_code.experts.get(&4).expect("expert 4 stats");
        let expected_wrc = (0.38_f64 * 1.75_f64 + 0.71_f64 * 3.25_f64) / 3.0_f64;
        assert!((e4.weighted_residual_contrib(p0_code.valid_tokens) - expected_wrc).abs() < 1e-6);
        assert_eq!(
            merged_fwd
                .expert_importance_checked(0, "code", 4)
                .map(f64::to_bits),
            single
                .expert_importance_checked(0, "code", 4)
                .map(f64::to_bits)
        );
        assert_eq!(p0_code.total_bytes_read, 6 * 4096);
        assert_eq!(p0_code.total_latency_us, 12 + 15 + 11 + 18 + 14 + 16);
    }

    #[test]
    fn t_a2_02_neg() {
        let mut profiler = StreamingDomainProfiler::new(["code", "math", "unsampled_legal"]);

        // 1. Dropped route (only 1 expert passed when top_k=2) MUST be rejected.
        assert!(
            profiler
                .record_token_route(0, "code", 2, &[1], &[0.9], &[1.0], 0.1, &[1024], &[5])
                .is_err()
        );

        // 2. Duplicate expert inside single token route MUST be rejected.
        assert!(
            profiler
                .record_token_route(
                    0,
                    "code",
                    2,
                    &[3, 3],
                    &[0.5, 0.5],
                    &[1.0, 1.0],
                    0.0,
                    &[1024, 1024],
                    &[5, 5],
                )
                .is_err()
        );

        // Record one valid observation on ("code", layer 0).
        profiler
            .record_token_route(
                0,
                "code",
                2,
                &[1, 4],
                &[0.6, 0.4],
                &[2.0, 1.5],
                0.15,
                &[4096, 4096],
                &[10, 12],
            )
            .expect("valid route");

        // 3. Corrupted shard with route loss (sum(hits) != valid_tokens * k) MUST be rejected on merge
        //    and MUST NOT mutate target profiler!
        let mut bad_shard = profiler.snapshot_shard().expect("valid shard");
        if let Some(p) = bad_shard.profiles.get_mut(&(0, "code".to_string())) {
            p.experts.get_mut(&4).expect("expert 4").hit_count = 0; // Drop 1 hit!
        }
        let before = profiler.clone();
        assert!(profiler.merge(&bad_shard).is_err());
        assert_eq!(
            profiler, before,
            "failed shard merge must leave profiler state untouched"
        );

        // 4. Unsampled domains MUST remain DomainStatus::Unknown — NEVER zero importance!
        assert_eq!(profiler.domain_status(0, "unsampled_legal"), DomainStatus::Unknown);
        assert_eq!(profiler.domain_status(0, "math"), DomainStatus::Unknown);
        assert_eq!(profiler.domain_status(1, "code"), DomainStatus::Unknown);
        assert_eq!(
            profiler.expert_importance_checked(0, "unsampled_legal", 1),
            None,
            "unsampled domain must return None (Unknown), never Some(0.0)"
        );
        assert!(profiler.profile(0, "unsampled_legal").is_none());
    }
}
