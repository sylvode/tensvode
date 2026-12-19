//! `tensvode-quant-lowering` — Hardware capability snapshots, execution tier selection,
//! Apple ANE attribution guards, region partitioning, explicit bridge insertion (`plan.lower.v1`,
//! `Q25`), and heterogeneous MoE dual-event parallel branch barriers (`Q60`).

pub mod barrier;
pub mod capability;
pub mod closed_loop;
mod lower;
mod moe_pair;
pub mod plan;
mod plan_helpers;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_q25_neg;
#[cfg(test)]
mod tests_q25_pos;
#[cfg(test)]
mod tests_q60;

pub use barrier::{
    BarrierCommitOutcome, BranchCompletion, BranchRole, ZeroCopyTransferClaim,
    execute_parallel_branch_barrier,
};
pub use capability::{
    AneAttributionKind, ExecutionTier, FallbackPolicy, KERNEL_KEY_DOMAIN, KernelKey, KernelPhase,
    ProviderKind, QuantCapabilitySnapshot, is_simulated_adapter_string, select_best_kernel,
};
pub use closed_loop::{CandidateLoweringInput, ClosedLoopPlanOutcome, plan_and_lower_with_retry};
pub use plan::{
    BARRIER_PROTOCOL_V1, BridgeStep, LoweredQuantRegion, PLAN_LOWER_OP, ParallelBranchBarrier,
    QUANT_EXEC_PLAN_DOMAIN, QuantExecutionPlan, REPACK_CACHE_KEY_DOMAIN, RegionOpNode,
    lower_heterogeneous_moe_pair, lower_heterogeneous_moe_pair_with_ledger, lower_quant_plan,
    lower_quant_plan_with_ledger, resolve_memory_domain,
};
pub use tensvode_backend_device::{BackendKind, DeviceDescriptor};
pub use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, DType, Digest, OpId, QuantDomain, QuantErrorCode,
};
pub use tensvode_quant_ir::{
    ActivationQuantProtocol, Binding, Conversion, ExpertOrigin, ParamKey, ParamRole,
    QuantBindingTable, QuantPortSpec, QuantSpec, ResidencyKind, SliceRange,
    classify_port_transition,
};
pub use tensvode_quant_planner::{
    BitCeilingConstraint, CandidateOption, DecisionItem, ExecutionPhase, LayerBitrateSummary,
    LayerRoleKind, MemoryAllocation, MemoryDomainCeiling, MemoryDomainId, MemoryTimelineLedger,
    ModelFamilyPlanProfile, PlanConstraints, ProtectedDecisionItem, ProtectedLayerPolicy,
    SelectedChoice, SelectedPlan, SolverAlgorithm, SolverOutcome,
    build_family_mixed_precision_plan, select_mixed_precision,
};
