//! Sanitized logical route trace replay (`expert.replay_trace.v1`, `Q58`).
//!
//! - Captures strictly sanitized `(step_idx, layer_idx, origin_ids, bytes_per_expert)` route steps
//!   with zero raw prompt text and zero host filesystem paths.
//! - Replays all six comparison paths deterministically:
//!   `AllResident`, `SlotSwapIndex`, `Materialized`, `RealSsd`, `IdealHit`, `FutureOracleUpperBound`.
//! - Enforces closed prefetch accounting (`prefetched == consumed + wasted + outstanding`) and
//!   closed demand accounting (`total_demands == hits + misses`).
//! - Blocks submitting `IdealHit` or `FutureOracleUpperBound` as an online measured receipt
//!   (`QuantErrorCode::DomainMismatch`, exit 54).

use crate::trace_engine::{ExpertKey, replay_causal_lru, replay_future_oracle};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

/// Canonical `TVQ1:` domain tag for [`SanitizedRouteTrace`] digests.
pub const ROUTE_TRACE_DOMAIN: &str = "expert_replay_trace_v1";

/// Canonical `TVQ1:` domain tag for [`TraceReplayLedger`] digests.
pub const TRACE_REPLAY_LEDGER_DOMAIN: &str = "expert_replay_ledger_v1";

/// Default Direct-I/O page alignment granularity (`4 KiB`) for `RealSsd` mode.
pub const DEFAULT_SSD_PAGE_ALIGN_BYTES: u64 = 4_096;

/// Six deterministic comparison paths mandated by `Q58` (`expert.replay_trace.v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TraceReplayMode {
    /// All unique experts loaded once into RAM at startup; zero runtime eviction misses.
    AllResident,
    /// Fixed slot pool swapping logical expert indices with exact expert payload bytes on miss.
    SlotSwapIndex,
    /// Fixed slot pool materializing contiguous 4 KiB-aligned repacked buffers on miss.
    Materialized,
    /// True NVMe SSD Direct-I/O replay with page alignment and Merkle leaf verification overhead.
    RealSsd,
    /// Warm-cache zero-miss idealized bound; NEVER eligible as an online measured receipt.
    IdealHit,
    /// Clairvoyant Belady MIN + exact future-peeking prefetch bound; NEVER eligible as an online receipt.
    FutureOracleUpperBound,
}

impl TraceReplayMode {
    /// All six replay modes in canonical comparison order.
    pub const ALL: [Self; 6] = [
        Self::AllResident,
        Self::SlotSwapIndex,
        Self::Materialized,
        Self::RealSsd,
        Self::IdealHit,
        Self::FutureOracleUpperBound,
    ];

    /// Canonical wire string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AllResident => "all_resident",
            Self::SlotSwapIndex => "slot_swap_index",
            Self::Materialized => "materialized",
            Self::RealSsd => "real_ssd",
            Self::IdealHit => "ideal_hit",
            Self::FutureOracleUpperBound => "future_oracle_upper_bound",
        }
    }

    /// Canonical 1-byte discriminant for `TVQ1:` digest computation.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::AllResident => 0,
            Self::SlotSwapIndex => 1,
            Self::Materialized => 2,
            Self::RealSsd => 3,
            Self::IdealHit => 4,
            Self::FutureOracleUpperBound => 5,
        }
    }

    /// Returns `true` only for causal online modes eligible to back online measured speedup claims.
    #[must_use]
    pub const fn is_online_claim_allowed(self) -> bool {
        match self {
            Self::AllResident | Self::SlotSwapIndex | Self::Materialized | Self::RealSsd => true,
            Self::IdealHit | Self::FutureOracleUpperBound => false,
        }
    }
}

/// Strictly sanitized per-layer routing step containing NO raw prompt text or host paths (`Q58`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SanitizedRouteStep {
    pub step_idx: u64,
    pub layer_idx: u32,
    pub origin_ids: Vec<u32>,
    pub bytes_per_expert: Vec<u64>,
}

impl SanitizedRouteStep {
    /// Validates structural alignment between `origin_ids` and `bytes_per_expert`.
    pub fn validate(&self) -> CoreResult<()> {
        if self.origin_ids.is_empty() || self.origin_ids.len() != self.bytes_per_expert.len() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SanitizedRouteStep::validate",
                format!(
                    "step {} layer {}: origin_ids len ({}) must be non-empty and match bytes_per_expert len ({})",
                    self.step_idx,
                    self.layer_idx,
                    self.origin_ids.len(),
                    self.bytes_per_expert.len()
                ),
            ));
        }
        for (idx, &bytes) in self.bytes_per_expert.iter().enumerate() {
            if bytes == 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "SanitizedRouteStep::validate",
                    format!(
                        "step {} layer {} entry {idx}: bytes_per_expert must be >= 1",
                        self.step_idx, self.layer_idx
                    ),
                ));
            }
        }
        Ok(())
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.step_idx);
        enc.write_u32(self.layer_idx);
        enc.write_u64(self.origin_ids.len() as u64);
        for (&origin, &bytes) in self.origin_ids.iter().zip(self.bytes_per_expert.iter()) {
            enc.write_u32(origin);
            enc.write_u64(bytes);
        }
    }
}

/// Sealed, privacy-sanitized logical route trace ready for deterministic six-mode replay (`Q58`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SanitizedRouteTrace {
    pub trace_id: String,
    pub model_rev: String,
    pub steps: Vec<SanitizedRouteStep>,
    pub trace_digest: Digest,
}

impl SanitizedRouteTrace {
    /// Builds and seals a sanitized logical route trace, rejecting host paths or inconsistent bytes.
    pub fn build(
        trace_id: impl Into<String>,
        model_rev: impl Into<String>,
        steps: Vec<SanitizedRouteStep>,
    ) -> CoreResult<Self> {
        let trace_id = trace_id.into();
        let model_rev = model_rev.into();
        validate_non_empty_id("SanitizedRouteTrace.trace_id", &trace_id)?;
        validate_no_host_path("SanitizedRouteTrace.trace_id", &trace_id)?;
        validate_non_empty_id("SanitizedRouteTrace.model_rev", &model_rev)?;
        validate_no_host_path("SanitizedRouteTrace.model_rev", &model_rev)?;
        let _ = validate_route_steps(&steps)?;

        let mut enc = CanonicalEncoder::new();
        enc.write_str(&trace_id);
        enc.write_str(&model_rev);
        enc.write_u64(steps.len() as u64);
        for step in &steps {
            step.canonical_encode(&mut enc);
        }
        let trace_digest = enc.finish_domain(ROUTE_TRACE_DOMAIN);

        Ok(Self {
            trace_id,
            model_rev,
            steps,
            trace_digest,
        })
    }
}

/// Pool & I/O policy controlling deterministic `expert.replay_trace.v1` execution (`Q58`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceReplayPolicy {
    pub slot_capacity: usize,
    pub ssd_page_align_bytes: u64,
    pub prefetch_lookahead: usize,
    pub demand_reserved_slots: usize,
}

impl TraceReplayPolicy {
    /// Creates a standard Direct-I/O 4 KiB replay policy reserving at least one demand slot.
    #[must_use]
    pub const fn new(slot_capacity: usize, prefetch_lookahead: usize) -> Self {
        Self {
            slot_capacity,
            ssd_page_align_bytes: DEFAULT_SSD_PAGE_ALIGN_BYTES,
            prefetch_lookahead,
            demand_reserved_slots: 1,
        }
    }

    /// Validates positive slot capacity, power-of-two SSD alignment, and non-starving demand reservation.
    pub fn validate(&self) -> CoreResult<()> {
        if self.slot_capacity == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "TraceReplayPolicy::validate",
                "slot_capacity must be >= 1",
            ));
        }
        if !self.ssd_page_align_bytes.is_power_of_two() || self.ssd_page_align_bytes < 512 {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "TraceReplayPolicy::validate",
                format!(
                    "ssd_page_align_bytes ({}) must be a power of two >= 512",
                    self.ssd_page_align_bytes
                ),
            ));
        }
        if self.demand_reserved_slots > self.slot_capacity {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "TraceReplayPolicy::validate",
                format!(
                    "demand_reserved_slots ({}) exceeds slot_capacity ({})",
                    self.demand_reserved_slots, self.slot_capacity
                ),
            ));
        }
        Ok(())
    }
}

/// Closed deterministic hit/miss/prefetch/read-amplification ledger (`expert.replay_trace.v1`, `Q58`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceReplayLedger {
    pub mode: TraceReplayMode,
    pub slot_capacity: usize,
    pub total_demands: u64,
    pub hits: u64,
    pub misses: u64,
    pub prefetched: u64,
    pub consumed: u64,
    pub wasted: u64,
    pub outstanding: u64,
    pub logical_bytes: u64,
    pub physical_read_bytes: u64,
    pub read_amplification: f64,
    pub is_online_claim_allowed: bool,
    pub ledger_digest: Digest,
}

impl TraceReplayLedger {
    /// Verifies closed demand and prefetch accounting invariants.
    pub fn verify_closed_accounting(&self) -> CoreResult<()> {
        let demand_sum = self.hits.checked_add(self.misses).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "TraceReplayLedger::verify_closed_accounting",
                "hits + misses overflow",
            )
        })?;
        if self.total_demands != demand_sum {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "TraceReplayLedger::verify_closed_accounting",
                format!(
                    "open demand ledger: total_demands ({}) != hits ({}) + misses ({})",
                    self.total_demands, self.hits, self.misses
                ),
            ));
        }
        let prefetch_sum = self
            .consumed
            .checked_add(self.wasted)
            .and_then(|v| v.checked_add(self.outstanding))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "TraceReplayLedger::verify_closed_accounting",
                    "consumed + wasted + outstanding overflow",
                )
            })?;
        if self.prefetched != prefetch_sum {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "TraceReplayLedger::verify_closed_accounting",
                format!(
                    "open prefetch ledger: prefetched ({}) != consumed ({}) + wasted ({}) + outstanding ({})",
                    self.prefetched, self.consumed, self.wasted, self.outstanding
                ),
            ));
        }
        if !self.read_amplification.is_finite() || self.read_amplification < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "TraceReplayLedger::verify_closed_accounting",
                "read_amplification must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// Complete six-mode comparison output on a single frozen trace (`Q58`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SixModeReplayComparison {
    pub slot_capacity: usize,
    pub ledgers: BTreeMap<TraceReplayMode, TraceReplayLedger>,
}

fn validate_route_steps(steps: &[SanitizedRouteStep]) -> CoreResult<BTreeMap<ExpertKey, u64>> {
    if steps.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "expert.replay_trace.v1",
            "route trace steps must be non-empty",
        ));
    }
    let mut known_bytes: BTreeMap<ExpertKey, u64> = BTreeMap::new();
    let mut prev_step_idx = 0_u64;
    for (idx, step) in steps.iter().enumerate() {
        step.validate()?;
        if idx > 0 && step.step_idx < prev_step_idx {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "expert.replay_trace.v1",
                format!(
                    "route step_idx regressed from {prev_step_idx} to {}",
                    step.step_idx
                ),
            ));
        }
        prev_step_idx = step.step_idx;
        for (&origin, &bytes) in step.origin_ids.iter().zip(step.bytes_per_expert.iter()) {
            let key = (step.layer_idx, origin);
            if let Some(&prev) = known_bytes.get(&key) {
                if prev != bytes {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "expert.replay_trace.v1",
                        format!("inconsistent byte size for expert {key:?}: {prev} vs {bytes}"),
                    ));
                }
            } else {
                known_bytes.insert(key, bytes);
            }
        }
    }
    Ok(known_bytes)
}

/// Executes `expert.replay_trace.v1` deterministically for a single [`TraceReplayMode`] (`Q58`).
pub fn replay_expert_trace(
    steps: &[SanitizedRouteStep],
    mode: TraceReplayMode,
    policy: TraceReplayPolicy,
    cancel: &CancelToken,
) -> CoreResult<TraceReplayLedger> {
    cancel.check("expert.replay_trace.v1")?;
    policy.validate()?;
    let known_bytes = validate_route_steps(steps)?;

    let mut total_demands = 0_u64;
    let mut logical_bytes = 0_u64;
    for step in steps {
        for &bytes in &step.bytes_per_expert {
            total_demands += 1;
            logical_bytes = logical_bytes.checked_add(bytes).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "expert.replay_trace.v1",
                    "logical_bytes u64 overflow",
                )
            })?;
        }
    }

    let (hits, misses, prefetched, consumed, wasted, outstanding, physical_read_bytes) = match mode
    {
        TraceReplayMode::AllResident => {
            let mut unique_load = 0_u64;
            for &b in known_bytes.values() {
                unique_load = unique_load.checked_add(b).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "expert.replay_trace.v1",
                        "all-resident byte sum overflow",
                    )
                })?;
            }
            (total_demands, 0, 0, 0, 0, 0, unique_load)
        }
        TraceReplayMode::IdealHit => (total_demands, 0, 0, 0, 0, 0, 0),
        TraceReplayMode::SlotSwapIndex
        | TraceReplayMode::Materialized
        | TraceReplayMode::RealSsd => replay_causal_lru(steps, &known_bytes, mode, policy, cancel)?,
        TraceReplayMode::FutureOracleUpperBound => {
            replay_future_oracle(steps, &known_bytes, policy, cancel)?
        }
    };

    let read_amplification = if logical_bytes == 0 {
        0.0
    } else {
        (physical_read_bytes as f64) / (logical_bytes as f64)
    };
    let is_online_claim_allowed = mode.is_online_claim_allowed();

    let mut enc = CanonicalEncoder::new();
    enc.write_u8(mode.tag());
    enc.write_u64(policy.slot_capacity as u64);
    enc.write_u64(total_demands);
    enc.write_u64(hits);
    enc.write_u64(misses);
    enc.write_u64(prefetched);
    enc.write_u64(consumed);
    enc.write_u64(wasted);
    enc.write_u64(outstanding);
    enc.write_u64(logical_bytes);
    enc.write_u64(physical_read_bytes);
    enc.write_finite_f64(read_amplification)?;
    enc.write_bool(is_online_claim_allowed);
    let ledger_digest = enc.finish_domain(TRACE_REPLAY_LEDGER_DOMAIN);

    let ledger = TraceReplayLedger {
        mode,
        slot_capacity: policy.slot_capacity,
        total_demands,
        hits,
        misses,
        prefetched,
        consumed,
        wasted,
        outstanding,
        logical_bytes,
        physical_read_bytes,
        read_amplification,
        is_online_claim_allowed,
        ledger_digest,
    };
    ledger.verify_closed_accounting()?;
    Ok(ledger)
}

/// Runs all six `Q58` comparison paths deterministically on the exact same sanitized trace.
pub fn replay_all_six_modes(
    steps: &[SanitizedRouteStep],
    policy: TraceReplayPolicy,
    cancel: &CancelToken,
) -> CoreResult<SixModeReplayComparison> {
    let mut ledgers = BTreeMap::new();
    for mode in TraceReplayMode::ALL {
        let ledger = replay_expert_trace(steps, mode, policy, cancel)?;
        ledgers.insert(mode, ledger);
    }
    Ok(SixModeReplayComparison {
        slot_capacity: policy.slot_capacity,
        ledgers,
    })
}

/// Enforces `Q58` anti-oracle rule: rejects submitting `IdealHit` or `FutureOracleUpperBound`
/// (or any ledger with `is_online_claim_allowed == false`) as an online measured receipt with
/// [`QuantErrorCode::DomainMismatch`] (exit 54).
pub fn validate_online_measured_replay_receipt(ledger: &TraceReplayLedger) -> CoreResult<()> {
    ledger.verify_closed_accounting()?;
    if !ledger.is_online_claim_allowed || !ledger.mode.is_online_claim_allowed() {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "expert.replay_trace.v1",
            format!(
                "replay mode `{}` is an offline/idealized bound and cannot be submitted as an online measured receipt",
                ledger.mode.as_str()
            ),
        ));
    }
    Ok(())
}
