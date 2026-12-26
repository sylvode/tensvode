//! `tensvode-trainer-store` — Stage-aware memory admission (`D10`), versioned host parameter
//! catalog, bounded positional range I/O, completion-fenced pinned page pool, and RAM/SSD
//! candidate staging store (`D11`).

pub mod admission;
pub mod candidate;
pub mod catalog;
pub mod host;
pub mod range_io;

pub use admission::{
    AdmissionActivationPlan, AdmissionStage, BYTES_PER_MIB, ScalingFootprintMetrics,
    ScalingWorkloadSpec, SlotSlicePlan, StageMemoryAdmissionInput, StageMemoryAdmissionReport,
    StagePeakRecord, TensorStoragePrecheckSpec, TrainableHostByteBreakdown, V11ScalingAuditReceipt,
    backend_uses_unified_memory_pool, checked_add_u64, checked_mul_u64, compute_scaling_footprint,
    compute_trainable_host_state_bytes, evaluate_stage_memory_admission, mib_to_bytes_checked,
    plan_checked_activation_checkpoints, plan_weight_slot_slicing,
    validate_shard_with_header_ceiling, validate_tensor_shape_and_offset,
    verify_v11_scaling_invariants,
};
pub use candidate::{
    CandidateBackendPolicy, CandidateChunkMeta, CandidateStagingStore, CommittedCandidateBatch,
};
pub use catalog::{
    AliasLayoutTransform, LogicalAliasDescriptor, LogicalParamRegistration, ParamCatalog,
    ParamCatalogEntry, ParamSourceSlice, compute_f32_slice_sha256,
};
pub use host::{PinnedPageHandle, PinnedSlabPool, VersionedHostStore};
pub use range_io::{
    SafeTensorsRangeReader, SourceShardRecord, WeightRangeReader, decode_wire_bytes_to_f32_checked,
};

use tensvode_core_error::CoreResult;

/// Crate version marker.
#[must_use]
pub const fn store_crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Validates non-zero host memory capacity.
pub fn validate_host_capacity_non_zero(bytes: u64) -> CoreResult<u64> {
    if bytes == 0 {
        return Err(tensvode_core_error::CoreError::Config(
            "host store capacity bytes must be > 0",
        ));
    }
    Ok(bytes)
}
