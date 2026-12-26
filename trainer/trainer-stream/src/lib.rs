//! `tensvode-trainer-stream` — Unified `Resident / StreamSync / StreamAsync` schedule driver,
//! generation-fenced weight leases, fixed-offset sparse gradient buckets, deterministic replay,
//! and compute/transfer interval-union overlap receipts (`D12`).

pub mod bucket;
pub mod lease;
pub mod receipt;
pub mod replay;
pub mod schedule;

pub use bucket::{
    FixedOffsetGradSlab, GradSlabState, HostUnpackedGradSlab, SlabParamLayout,
    UnpackedParamGradEntry,
};
pub use lease::{
    LeaseReleaseOutcome, PassActivationGuard, PassActivationKey, SlotState, WeightLease,
    WeightSlotManager,
};
pub use receipt::{
    StreamStepReceipt, TimeIntervalNs, compute_interval_union_overlap, disjoint_union_duration_ns,
    merge_intervals_union,
};
pub use replay::{
    ReplayDivergenceKind, ReplayRecord, VisitReplayEntry, compute_causal_mask_digest,
    compute_dropout_mask_digest, diagnose_replay_divergence, select_deterministic_topk_experts,
    verify_deterministic_replay, verify_visit_replay_pair,
};
pub use schedule::{
    HostGradConsumer, StreamStepExecutionOutcome, StreamStepExecutor, StreamTransferQueue,
    StreamVisitCompute, VisitComputeOutcome, checked_slot_element_bytes,
    merge_hit_bitmap_across_ranks_or, plan_stream_activation_checkpoints,
};
pub use tensvode_backend_event::{
    CompletionSet, CompletionStatus, ControllableEventTracker, EventTracker, SubmissionTicket,
    TicketIssuer, TimelineId,
};

use tensvode_core_error::CoreResult;

/// Crate version marker.
#[must_use]
pub const fn stream_crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Validates slot count for streamed execution (`>= 1` for sync, `>= 2` for dual-slot async).
pub fn validate_slot_count(slots: usize, require_dual: bool) -> CoreResult<usize> {
    let min_slots = if require_dual { 2 } else { 1 };
    if slots < min_slots {
        return Err(tensvode_core_error::CoreError::Config(
            "insufficient weight_slots for requested stream execution mode",
        ));
    }
    Ok(slots)
}
