//! `tensvode-quant-bench` — Quantization evaluation, single-factor ablations (`E01`–`E07`),
//! paired cluster bootstrap 95% confidence intervals (`Q40`), `Q45` ultra-low-bit full-overhead
//! stress pipeline, six-mode sanitized expert route trace replay (`expert.replay_trace.v1`, `Q58`),
//! DeepSeek-V4.1 four-domain FP64 KL + code execution sandbox evaluation (`Q79`, `DS10`),
//! `quant/v1` receipt & evidence bundle auditing (`Q64`), and out-of-tree `f12_index.json`
//! release indexing (`Q80`).

pub mod ablation;
pub mod bootstrap;
pub mod code_sandbox;
pub mod ds41_eval;
pub mod receipt_audit;
pub mod release_index;
pub mod stress_q45;
mod trace_engine;
pub mod trace_replay;

#[cfg(test)]
mod audit_test_suite;
#[cfg(test)]
mod bench_test_suite;
#[cfg(test)]
mod ds41_test_suite;
#[cfg(test)]
mod tests;

/// Canonical `.v1` operator IDs owned by `tensvode-quant-bench` (§5.1 rows 48 & 54).
pub const BENCH_OP_IDS: [OpId; 2] = [OpId::BenchReplayV1, OpId::ExpertReplayTraceV1];

/// Global mandatory 1M context baseline (`1,048,576` tokens).
pub use tensvode_quant_calibration::BASELINE_CONTEXT_TOKENS_1M;

pub use ablation::{
    AblationId, ArchivedParetoEntry, BENCH_REPLAY_DOMAIN, BenchReplayReport, BenchReplayRequest,
    ParetoPoint, bench_replay_v1, compute_pareto_frontier, dominates,
};
pub use bootstrap::{
    BOOTSTRAP_SUMMARY_DOMAIN, BootstrapSummary, ClusterPairSample, DEFAULT_BOOTSTRAP_RESAMPLES,
    MEMORY_PREDICTION_MIN_TOLERANCE_BYTES, MIN_BOOTSTRAP_CLUSTERS, MIN_BOOTSTRAP_RESAMPLES,
    PROD_GATE_MAX_ACC_DROP_CI95_UB_PP, PROD_GATE_MAX_CODE_EXEC_DROP_PP,
    PROD_GATE_MAX_DELTA_NLL_CI95_UB, check_memory_prediction_gate, paired_cluster_bootstrap_ci95,
    paired_cluster_bootstrap_ci95_registered, paired_cluster_bootstrap_ci95_with_registry,
    validate_lossless_claim,
};
pub use code_sandbox::{
    CodeExecCheckKind, CodeExecOutcome, CodeExecSummary, CodeExecTask, evaluate_code_exec_tasks,
};
pub use ds41_eval::{
    DS41_FOUR_DOMAIN_EVAL_DOMAIN, DomainEvalMetrics, DomainSliceLogits, EvalDomain,
    FourDomainEvalInput, FourDomainEvalReport, LayerLogitTrace, evaluate_four_domain_ds41,
};
pub use receipt_audit::{
    CaseOutcome, DomainReceiptMetric, EvidenceLevel, QUANT_VERIFY_RECEIPT_SCHEMA,
    QuantVerifyReceipt, ReceiptDiscovery, ReceiptHardware, ReceiptIoLedger, ReceiptMemoryLedger,
    ReceiptQualityMetrics, ReceiptStatus, ReleaseScope, ResidencyMode, VerifyNode,
};
pub use release_index::{
    EVIDENCE_AUDIT_BUNDLE_DOMAIN, EvidenceAuditBundle, EvidenceOrigin, F12_RELEASE_INDEX_DOMAIN,
    F12_RELEASE_INDEX_SCHEMA, F12IndexEntry, F12MatrixKey, F12ReleaseIndex, LicenseAttribution,
    RollbackAnchor,
};
pub use stress_q45::{
    LayerStressDistortion, StressLayerInput, ULTRA_LOW_BIT_STRESS_DOMAIN, UltraLowBitOverheadBytes,
    UltraLowBitStressConfig, UltraLowBitStressReport, audit_bpw_claim_against_overhead,
    run_ultra_low_bit_stress_q45,
};
pub use tensvode_quant_calibration::{SplitRole, stats_observe_activations};
pub use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, OpId, QuantErrorCode};
pub use trace_replay::{
    DEFAULT_SSD_PAGE_ALIGN_BYTES, ROUTE_TRACE_DOMAIN, SanitizedRouteStep, SanitizedRouteTrace,
    SixModeReplayComparison, TRACE_REPLAY_LEDGER_DOMAIN, TraceReplayLedger, TraceReplayMode,
    TraceReplayPolicy, replay_all_six_modes, replay_expert_trace,
    validate_online_measured_replay_receipt,
};
