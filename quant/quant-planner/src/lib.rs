//! `tensvode-quant-planner` — Multi-domain execution-phase memory timeline ledger (`Q23`),
//! five-metric DeepSeek-V4.1 capacity accounting (`DS.5`, `DS.6`, §8.3), and two-tier
//! deterministic mixed-precision budget solver (`plan.select.v1`, `Q24`, `Q76` MCKP).

pub mod capacity;
pub mod counterexample;
mod exact_bnb;
mod exact_dp;
mod mckp;
mod mckp_refine;
pub mod memory_ledger;
pub mod plan_types;
pub mod protected_policy;
pub mod solver;

#[cfg(test)]
mod ledger_test_suite;
#[cfg(test)]
mod solver_test_suite;
#[cfg(test)]
mod tests;

pub use capacity::{
    BASELINE_CONTEXT_TOKENS_1M, CapacityInput, CapacityReport, DS41_ENGRAM_4K_L1_PAGES,
    DS41_ENGRAM_4K_L14_PAGES, DS41_ENGRAM_4K_LEAF_HASH_BYTES, DS41_ENGRAM_4K_PAGE_BYTES,
    DS41_ENGRAM_4K_ROWS_PER_PAGE, DS41_ENGRAM_4K_SSD_BYTES, DS41_ENGRAM_4K_TOTAL_PAGES,
    DS41_ENGRAM_16K_L1_PAGES, DS41_ENGRAM_16K_L14_PAGES, DS41_ENGRAM_16K_LEAF_HASH_BYTES,
    DS41_ENGRAM_16K_PAGE_BYTES, DS41_ENGRAM_16K_ROWS_PER_PAGE, DS41_ENGRAM_16K_SSD_BYTES,
    DS41_ENGRAM_16K_TOTAL_PAGES, DS41_ENGRAM_L1_ROWS, DS41_ENGRAM_L14_ROWS,
    DS41_ENGRAM_RESIDENT_PROJ_BYTES, DS41_ENGRAM_ROW_BYTES, DS41_ENGRAM_TOTAL_ROWS,
    DS41_FIXED_FULL_MULTIMODAL_BYTES, DS41_FIXED_TEXT_ONLY_BYTES, DS41_FIXED_TEXT_PLUS_MTP_BYTES,
    DS41_PROJECTION_COLS, DS41_PROJECTION_ROWS, DS41_PROJECTIONS_PER_EXPERT,
    DS41_ROUTED_EXPERTS_PER_LAYER, DS41_ROUTED_LAYERS, DS41_ROUTED_PROJECTIONS,
    DS41_ROUTED_SCALARS, DS41_SCALARS_PER_PROJECTION, Ds41EngramPageAccounting, Ds41EngramPageTier,
    Ds41FixedProfile, GIB, MIB, SHA256_BYTES, ds41_ideal_routed_bitstream_bytes,
    ds41_reference_capacity,
};
pub use counterexample::{
    COUNTEREXAMPLE_96GIB_BASE_BYTES, COUNTEREXAMPLE_96GIB_BITMAP_BYTES,
    COUNTEREXAMPLE_96GIB_CEILING_BYTES, COUNTEREXAMPLE_96GIB_DEFICIT_BYTES,
    COUNTEREXAMPLE_96GIB_FIXED_BYTES, COUNTEREXAMPLE_96GIB_GROUP_SIZE,
    COUNTEREXAMPLE_96GIB_RANK_BLOCKS, COUNTEREXAMPLE_96GIB_RANK_INDEX_BYTES,
    COUNTEREXAMPLE_96GIB_SPARSE_RESIDUAL_BYTES, COUNTEREXAMPLE_96GIB_TOTAL_BYTES,
    COUNTEREXAMPLE_96GIB_TOTAL_GROUPS, build_96gib_infeasible_counterexample,
    ceilings_from_devices, ledger_from_binding_table,
};
pub use memory_ledger::{
    DomainPeakSummary, DomainPhaseUsage, ExecutionPhase, MEMORY_LEDGER_DOMAIN, MemoryAllocation,
    MemoryDomainCeiling, MemoryDomainId, MemoryLedgerReport, MemoryTimelineLedger,
    ROLE_RESIDUAL_BITMAP, ROLE_RESIDUAL_POPCNT, ROLE_SPARSE_RESIDUAL,
};
pub use plan_types::{
    BitCeilingConstraint, CandidateOption, DecisionItem, EXACT_SOLVER_MAX_ITEMS,
    LayerBitrateSummary, PLAN_SELECT_DOMAIN, PlanConstraints, SelectedChoice, SelectedPlan,
    SolverAlgorithm, SolverOutcome,
};
pub use protected_policy::{
    LayerRoleKind, ModelFamilyPlanProfile, ProtectedDecisionItem, ProtectedFamilyPlan,
    ProtectedLayerPolicy, build_family_mixed_precision_plan,
};
pub use solver::select_mixed_precision;
pub use tensvode_backend_device::{BackendKind, DeviceDescriptor};
pub use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, OpId, QuantErrorCode};
pub use tensvode_quant_ir::QuantBindingTable;
