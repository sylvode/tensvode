//! `tensvode-model-ir` — Authoritative `tv-compose/v1` structural IR, typed ports,
//! execution sites, state transactions, plan/receipt contracts, and canonical digests.

pub mod canonical;
pub mod component_cut;
pub mod ds41_ir;
pub mod graph;
pub mod graph_verify;
pub mod handoff;
mod handoff_codec;
pub mod math_bindings;
pub mod native;
pub mod observation_contract;
pub mod op_registry;
pub mod plan;
pub mod port_quant;
pub mod splice;
pub mod supernet;
mod supernet_codec;
pub mod train_stream;

pub use canonical::{
    ComposeApprovalManifest, aggregate_artifact_content_sha256, canonical_doc_sha256,
    content_sha256_with_sidecar, ct_eq, digest_hex_to_128, digest_hex_to_u64,
    full_tokenizer_sha256, hmac_sha256_hex, sha256_hex,
};
pub use component_cut::{
    BoundaryPort, ComponentCutValidator, ComponentManifest, ComponentMode, CutSpec, InverseMode,
    RightsChain, StateProtocolBoundary, TV_COMPONENT_MANIFEST_SCHEMA_V1,
};
pub use ds41_ir::{
    CandidateMaskEdge, CompressedKvEdge, DS41_CANDIDATE_TOP_K, DS41_DSPARK_TAP_LAYERS,
    DS41_ENGRAM_LAYERS, DS41_HC_STREAMS, DS41_NUM_LAYERS, DS41_SECONDARY_INDEX_LAYERS,
    DS41_SOURCE_LAYERS, DS41_SWA_ROPE_THETA, DS41_YARN_ROPE_THETA, Ds41AttentionClass,
    Ds41LayerSpec, Ds41SpliceOperation, Ds41TopologySpec, HcCollapseSite, HcStreamPort,
    IndexerKeyEdge, RouteWeightSite, check_splice_layer_impact, validate_ds41_topology,
};
pub use graph::{
    ComposeFamilyId, DimExpr, ExecutionSite, GraphSpec, MissingPolicy, NodeSpec, NormStage,
    ObserverSpec, PatchOp, PatchSet, PortSpec, PosEncodingSpec, RegionKind, RegionSpec,
    RollbackStrategy, SemanticTag, SiteStage, StateKind, StateSpec, TokenSelector, VerifiedGraph,
    WeightProvenance, WeightRef,
};
pub use handoff::{
    AHandoffManifest, DataRole, EntryMode, EvidenceKind, HandoffComponentRef, HandoffConstraints,
    HandoffEvidence, HandoffIdentity, HandoffQualityGate, HandoffStatus, HandoffSurgeryMapRef,
    HandoffTrainingSpec, HandoffValidationReport, ResolvedHandoffTargets,
    TV_HANDOFF_FIXTURE_SCHEMA_V1, TV_HANDOFF_SCHEMA_V1, is_valid_sha256_hex,
    reject_duplicate_json_keys, resolve_handoff_targets, validate_handoff,
    validate_surgery_map_ref,
};
pub use native::{
    ActionBackendUsed, ActionCandidateKind, ActionCandidateV1, ActionDecisionStatus,
    ActionEventOutcome, ActionEventSource, ActionEventV1, ActionRequestMode, ActionRequestV1,
    ActionResponseV1, ActionScoreRowV1, CapabilityKey, CapabilitySupportState, ComputeRoute,
    DEFAULT_NATIVE_KMAX, MAX_ACTION_CANDIDATES_WIRE, MAX_SAFE_WIRE_UINT, NativeChatMessage,
    NativeCompositeManifestV1, NativeMemberFileRecord, NativeOutputKind, NativeRecipeDirect,
    NativeRecipeForecast, NativeRecipeRouting, NativeRecipeTaps, NativeRecipeTrunk, NativeRecipeV1,
    NativeRecipeWriteback, NativeRequestInput, NativeRequestMode, NativeRequestV1,
    NativeResponseV1, RouteCaps, RoutePlan, RouteReceipt, TV_ACTION_EVENT_SCHEMA_V1,
    TV_ACTION_REQUEST_SCHEMA_V1, TV_ACTION_RESPONSE_SCHEMA_V1, TV_NATIVE_COMPOSITE_SCHEMA_V1,
    TV_NATIVE_DIRECT_HEAD_SCHEMA_V1, TV_NATIVE_RECIPE_SCHEMA_V1, TV_NATIVE_REQUEST_SCHEMA_V1,
    TV_NATIVE_RESPONSE_SCHEMA_V1, TV_NATIVE_ROUTER_HEAD_SCHEMA_V1, WritebackConsumptionStatus,
    canonical_json_sha256_excluding, is_valid_lower_sha256, is_valid_wire_id_token,
    validate_action_wire_triplet, write_canonical_compact_json,
};
pub use observation_contract::{
    ClockProfileSpec, OBS_SITE_CAUSAL_LOOP1_GPU, OBS_SITE_EPILOGUE_POST_MIX_NORM,
    OBS_SITE_FUSED_CAUSAL_H1, OBS_TOKEN_CHOICE_BOUNDARY, OBS_TOKEN_STATE_BOUNDARY,
    ObservationSiteContract, TV_OBSERVATION_CONTRACT_SCHEMA_V1,
};
pub use op_registry::{
    GraphDigestBinding, OpBindingDiff, OpBindingSidecar, OpMathBinding, OpRegistry,
    RegisteredOpSpec, SurgeryMapDigestRef, TV_GRAPH_DIGEST_V2_DOMAIN, WeightByteBinding,
    canonical_semantic_digest_v2, validate_topological_order, verify_graph_spec,
};
pub use plan::{
    ActionKind, BackendCaps, BackendSelection, BackendTarget, ComposeCacheNamespace,
    ComposeOverlayBundle, ControlVector, DEFAULT_CONTEXT_BASELINE_1M, DecisionStepRecord,
    EnvCategory, EnvSnapshot, ExecutionPlan, HaltPolicySpec, HeadBundle, HeadTensorEntry,
    LegalActionLattice, NativeRegionPlan, PlanReceipt, ResidentGpuBackend, TrainingPlan,
    TrainingTier,
};
pub use port_quant::{PORT_QUANT_SEMANTICS_PREFIX, PortQuantSemantics};
pub use splice::{
    SpliceCompatibilityReport, SpliceMismatch, SplicePortContract, SpliceVerdict,
    evaluate_splice_compatibility, verify_homologous_reinsertion, verify_same_family_replacement,
};
pub use supernet::{
    CanonicalSubnetKey, ConflictSet, ExpertSlotSpec, LayerExpertPool, LegalSubnetIndex,
    SampledSubnet, SharedEdgeSpec, SubnetConfig, SubnetConstraintSet, SupernetSpec,
    TV_SUPERNET_SCHEMA_V1, VerifiedCapabilityLabel,
};
pub use train_stream::{
    CostNormalizationSpec, MemoryBudgetLimitsMib, NativeTrainPlan, StreamDataSpec,
    StreamExecDeviceSpec, StreamExecutionMode, StreamObjectiveSpec, StreamPlan, StreamQueueSpec,
    StreamRunConfigV1, StreamScopeSpec, TV_NATIVE_TRAIN_PLAN_SCHEMA_V1, TV_STREAM_PLAN_SCHEMA_V1,
    TV_STREAM_RUN_SCHEMA_V1, TaskObjectiveKind, TaskObjectiveWeights, TrainableScopeKind,
    TrainingStageId, UnifiedOptimizerSpec, VisitPhase, VisitPlanSpec,
};

use std::collections::BTreeMap;
use std::path::PathBuf;

pub use tensvode_core_dtype::DType;
use tensvode_core_error::CoreResult;

/// Schema identifier for Tensvode composition manifests and structural IR.
pub const TV_COMPOSE_SCHEMA_V1: &str = "tv-compose/v1";

/// Schema identifier for multi-tensor composition head bundles.
pub const TV_COMPOSE_HEAD_SCHEMA_V1: &str = "tv-compose-head-v1";
pub const TV_COMPOSE_JEV_SCHEMA_V2: &str = "tv-compose-jev-v2";
pub const TV_JEV_FORECAST_SCHEMA_V3: &str = "tv-jev-forecast/v3";
pub const TV_JAM_PREDICTOR_SCHEMA_V1: &str = "tv-jam-predictor/v1";
pub const TV_JEV_JAM_COMPOSITE_SCHEMA_V1: &str = "tv-jev-jam-composite/v1";

/// Schema identifier for composition release approval manifests.
pub const TV_COMPOSE_APPROVAL_SCHEMA_V1: &str = "tv-compose-approval-v1";

/// Schema identifier for canonical decision step records.
pub const TV_DECISION_STEP_SCHEMA_V1: &str = "tv-decision-step-v1";

/// Tensor metadata entry exposed by [`ArtifactIndex`] to family importers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactTensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype_label: String,
    pub byte_len: u64,
}

/// Model artifact index consumed by [`FamilyImporter::inspect`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactIndex {
    pub root_path: PathBuf,
    pub format: String,
    pub family_hint: ComposeFamilyId,
    pub model_name: String,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub max_context_len: usize,
    pub content_sha256: String,
    pub tokenizer_sha256: String,
    pub metadata: BTreeMap<String, String>,
    pub tensors: Vec<ArtifactTensorInfo>,
}

/// Captured activation tensor returned by an active [`ObserverSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct ObservedTensor {
    pub observer_id: String,
    pub site: ExecutionSite,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_f32: Vec<f32>,
}

/// Per-step inputs delivered to [`PlanExecutor::stage_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepInputs {
    pub token_ids: Vec<u32>,
    pub position_offset: usize,
    pub control: Option<ControlVector>,
    pub isolation_domain: Option<String>,
}

/// Outputs produced by a staged/committed execution step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutputs {
    pub logits: Option<Vec<f32>>,
    pub final_hidden: Option<Vec<f32>>,
    pub named_outputs: BTreeMap<String, Vec<f32>>,
    pub observed: Vec<ObservedTensor>,
    pub lm_head_gemv_calls: u64,
}

/// Staged two-phase step token awaiting explicit [`StateTxn::commit`] or [`StateTxn::rollback`].
#[derive(Clone, Debug, PartialEq)]
pub struct PendingStep {
    pub step_id: u64,
    pub staged_pos: usize,
    pub outputs: StepOutputs,
}

/// Two-phase state transaction contract guaranteeing zero partial mutation on failure or rejection.
pub trait StateTxn: Send + Sync {
    fn current_position(&self) -> usize;
    fn commit(&mut self, pending: PendingStep) -> CoreResult<StepOutputs>;
    fn rollback(&mut self, pending: PendingStep) -> CoreResult<()>;
}

/// Family-specific structural graph importer implemented in `engine-builder` (`C06`).
pub trait FamilyImporter: Send + Sync {
    fn family(&self) -> ComposeFamilyId;
    fn inspect(&self, source: &ArtifactIndex, env: &EnvSnapshot) -> CoreResult<GraphSpec>;
}

/// Unified compiled-plan execution trait visible to `runtime-*`, `engine-*`, and `trainer-cli`
/// with zero DAG violations (`F23`).
pub trait PlanExecutor: Send + Sync {
    fn plan(&self) -> &ExecutionPlan;
    fn receipt(&self) -> PlanReceipt;
    fn stage_step(&mut self, inputs: &StepInputs) -> CoreResult<PendingStep>;
    fn commit_step(&mut self, pending: PendingStep) -> CoreResult<StepOutputs>;
    fn rollback_step(&mut self, pending: PendingStep) -> CoreResult<()>;
    fn reset_session(&mut self, loop_passes: Option<usize>) -> CoreResult<()>;
}

/// Structural diff report produced by `tv compose diff`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphDiffReport {
    pub base_digest: String,
    pub candidate_digest: String,
    pub added_nodes: Vec<String>,
    pub removed_nodes: Vec<String>,
    pub modified_nodes: Vec<String>,
    pub added_observers: Vec<String>,
    pub removed_observers: Vec<String>,
    pub region_changes: Vec<String>,
}

impl GraphDiffReport {
    /// Computes deterministic structural diff between two [`GraphSpec`] instances.
    #[must_use]
    pub fn diff(base: &GraphSpec, candidate: &GraphSpec) -> Self {
        let base_nodes: BTreeMap<&str, &NodeSpec> = base
            .nodes
            .iter()
            .map(|n| (n.stable_id.as_str(), n))
            .collect();
        let cand_nodes: BTreeMap<&str, &NodeSpec> = candidate
            .nodes
            .iter()
            .map(|n| (n.stable_id.as_str(), n))
            .collect();

        let mut added_nodes = Vec::new();
        let mut removed_nodes = Vec::new();
        let mut modified_nodes = Vec::new();

        for (id, cn) in &cand_nodes {
            match base_nodes.get(id) {
                None => added_nodes.push((*id).to_string()),
                Some(bn) if bn != cn => modified_nodes.push((*id).to_string()),
                Some(_) => {}
            }
        }
        for id in base_nodes.keys() {
            if !cand_nodes.contains_key(id) {
                removed_nodes.push((*id).to_string());
            }
        }

        let base_obs: BTreeMap<&str, &ObserverSpec> =
            base.observers.iter().map(|o| (o.id.as_str(), o)).collect();
        let cand_obs: BTreeMap<&str, &ObserverSpec> = candidate
            .observers
            .iter()
            .map(|o| (o.id.as_str(), o))
            .collect();
        let added_observers = cand_obs
            .keys()
            .filter(|k| !base_obs.contains_key(*k))
            .map(|k| (*k).to_string())
            .collect();
        let removed_observers = base_obs
            .keys()
            .filter(|k| !cand_obs.contains_key(*k))
            .map(|k| (*k).to_string())
            .collect();

        let mut region_changes = Vec::new();
        let base_reg: BTreeMap<&str, &RegionSpec> = base
            .regions
            .iter()
            .map(|r| (r.region_id.as_str(), r))
            .collect();
        for cr in &candidate.regions {
            match base_reg.get(cr.region_id.as_str()) {
                None => region_changes.push(format!("added:{}", cr.region_id)),
                Some(br) if br != &cr => region_changes.push(format!("modified:{}", cr.region_id)),
                Some(_) => {}
            }
        }

        Self {
            base_digest: base.semantic_digest(),
            candidate_digest: candidate.semantic_digest(),
            added_nodes,
            removed_nodes,
            modified_nodes,
            added_observers,
            removed_observers,
            region_changes,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_error::ComposeErrorCode;

    #[test]
    fn execution_site_visit_formula_matches_inkling_48_layers() {
        // Prelude 0..6, loop [6, 18) x 3 passes, coda 18..24 -> 48 effective visits
        assert_eq!(ExecutionSite::compute_visit(0, 0, 6, 18, 3).unwrap(), 0);
        assert_eq!(ExecutionSite::compute_visit(5, 0, 6, 18, 3).unwrap(), 5);
        assert_eq!(ExecutionSite::compute_visit(6, 0, 6, 18, 3).unwrap(), 6);
        assert_eq!(ExecutionSite::compute_visit(17, 0, 6, 18, 3).unwrap(), 17);
        assert_eq!(ExecutionSite::compute_visit(6, 1, 6, 18, 3).unwrap(), 18);
        assert_eq!(ExecutionSite::compute_visit(11, 1, 6, 18, 3).unwrap(), 23);
        assert_eq!(ExecutionSite::compute_visit(17, 2, 6, 18, 3).unwrap(), 41);
        assert_eq!(ExecutionSite::compute_visit(18, 0, 6, 18, 3).unwrap(), 42);
        assert_eq!(ExecutionSite::compute_visit(23, 0, 6, 18, 3).unwrap(), 47);
    }

    #[test]
    fn env_snapshot_detects_semantic_drift_and_ignores_diagnostic() {
        let snap1 = EnvSnapshot::from_iter([
            ("TV_ROPE_YARN", "1"),
            ("TV_MAX_SEQ_LEN", "1048576"),
            ("TV_DEBUG_LOG", "0"),
        ]);
        let snap2 = EnvSnapshot::from_iter([
            ("TV_ROPE_YARN", "1"),
            ("TV_MAX_SEQ_LEN", "1048576"),
            ("TV_DEBUG_LOG", "1"),
        ]);
        assert!(snap1.verify_pinned_against(&snap2, "g1").is_ok());
        assert_eq!(snap1.digest, snap2.digest);

        let snap3 = EnvSnapshot::from_iter([("TV_ROPE_YARN", "0"), ("TV_MAX_SEQ_LEN", "1048576")]);
        let err = snap1.verify_pinned_against(&snap3, "g1").unwrap_err();
        assert_eq!(err.compose_code(), Some(ComposeErrorCode::EnvUnpinned));
    }

    #[test]
    fn head_bundle_rejects_seeded_provenance_and_mismatched_base() {
        let mut hb = HeadBundle {
            schema: TV_COMPOSE_HEAD_SCHEMA_V1.to_string(),
            bundle_id: "h1".to_string(),
            base_content_sha256: "aaa".to_string(),
            graph_semantic_digest: "ggg".to_string(),
            observer_spec_digest: "ooo".to_string(),
            candidate_codec_version: 1,
            calibration_temp: 1.0,
            provenance: "Seeded".to_string(),
            tensors: vec![HeadTensorEntry {
                name: "w".to_string(),
                shape: vec![2, 2],
                values: vec![0.1, 0.2, 0.3, 0.4],
            }],
            signature_hex: None,
        };
        assert_eq!(
            hb.validate_strict("aaa").unwrap_err().compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );
        hb.provenance = "trained".to_string();
        assert!(hb.validate_strict("aaa").is_ok());
        assert_eq!(
            hb.validate_strict("bbb").unwrap_err().compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );
    }
}
