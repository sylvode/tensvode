//! `tensvode-model-head` — All 5 security model output heads: LM generation, calibrated classification
//! & anomaly scoring, token sequence labeling, L2-normalized embedding (`embedding_space_id`), and reranking.

pub mod choice_calibration;
pub mod compose_heads;
pub mod compute_value;
pub mod direct_policy;
pub mod gated_bridge;
pub mod jepa_action;
pub mod jev_forecast;
pub mod jev_mor;
pub mod readout_io;
pub mod route_policy;
pub mod successor_predictor;
pub use choice_calibration::{
    CalibratedSliceEntry, CalibrationApplyOutcome, CalibrationFitSample, CalibrationSliceKey,
    CascadeCalibrationStage, CascadeChoiceCalibrator, GoalCalibrationMode,
    PredictorCalibrationKind, UncalibratedStageScores, canonical_k_bucket,
    compute_cost_spec_digest, verify_single_cascade_temperature,
};
pub use compose_heads::{
    BOUNDED_QUERY_NAMES, BoundedDecisionRequest, BoundedQueryScores, CalibratedActionProbs,
    CalibratedConfidenceOutput, CalibratedDecisionOutput, DECISION_CONFIG_FILE, DecisionConfig,
    DomainScores, HoldoutCalibrationMetrics, JEV_DOMAIN_OBJECTIVE_NAMES, JevCandidateScoringHead,
    JevDomainObjective, JevMoRDecisionHead, LoopPassAwareWriteback,
    NUM_BOUNDED_PREJUDGMENT_QUERIES, NUM_JEV_DOMAIN_OBJECTIVES, READOUT_SAFETENSORS_FILE,
    RawActionScores, ReadoutExportReceipt, TV_COMPOSE_JEV_SCHEMA_V2, WritebackPassTracker,
    calibrate_once, compute_holdout_calibration_metrics, decode_safetensors_to_f32,
    deterministic_action_embedding, encode_f32_safetensors, evaluate_calibrated_confidence,
    export_head_bundle_to_readout_dir, import_readout_dir_to_head_bundle, load_head_bundle_dir,
    save_head_bundle_dir, verify_single_temperature_calibration,
};
pub use compute_value::{
    ComputeBudget, ComputePlan, ComputeValueHead, ComputeValuePrediction, ComputeValuePureBackward,
    ForecastMode, ForecastSupervisionTargets, SeparatedLossBreakdown, TaskLossTerm,
};
pub use direct_policy::{
    ActionEmbeddingCacheKey, CandidateTokenSpans, ChoiceHeadBackward, DEFAULT_CHOICE_TIE_EPS,
    DirectChoiceEvaluation, JevAgentImportProvenance, JevAgentPaddingSide, JevAgentReferenceConfig,
    JevAgentReferenceImporter, JevAgentReferenceReceipt, JointChoiceHeadC1,
    PermutationOrderStabilityReport, SingleTokenChoiceBaseline, SpanPooledSemanticHeadC0,
    VersionedActionEmbeddingCache, remap_acceptable_indices_under_permutation,
};
pub use gated_bridge::{GatedBridgeBackward, GatedLowRankBridgeKernel, SpanAlignmentSpec};
pub use jepa_action::{
    ActionConditionedJepaHead, CausalJepaTransition, JepaControlEvalReport, StopGradTargetEncoder,
    TargetEncoderMode, WritebackSiteId, apply_validated_gated_writeback,
};
pub use jev_forecast::{
    CandidateBinding, CandidateGenerator, CandidateResolution, FORECAST_WRITEBACK_SCHEMA_V3,
    Forecast, ForecastCandidateResult, ForecastHeadV3, ForecastSet, ObservableWritebackEncoder,
    OptionAtT, SemanticBankCandidateGenerator, TV_JEV_FORECAST_SCHEMA_V3,
    encode_mor_t_observable_writeback_16d, forecast_next, validate_candidate_bindings,
};
pub use jev_mor::ZeroInitGatedWritebackModule;
pub use route_policy::{
    ALL_COMPUTE_ROUTES, BatchRowSlot, BranchExecutionOutput, BranchedRouteSubBatch,
    FrozenRouteCostTable, InitialRouteDecision, NUM_COMPUTE_ROUTES, NUM_ROUTE_SCALAR_FEATURES,
    PairedRouteSupervision, PostForecastGateDecision, PostForecastGateInput, RejoinedBatchRow,
    RouteBatchBucketKey, RouteBucketBatcher, RouteCostEntry, RouteObservationFeatures,
    RoutePolicyGradients, RoutePolicyHead, RoutePolicyPureBackward, RouteUtilityAccounting,
    route_to_index,
};
pub use successor_predictor::{
    CausalHistory, CostAwareCandidateRow, CostAwareForecastEvaluation, LinearSuccessorPredictor,
    PastExecutedAction, PredictorExecutionReceipt, Successor, SuccessorPredictor,
    align_and_verify_successors, align_successors_with_valid_mask,
    evaluate_candidates_with_cost_spec, forecast_next_with_predictor,
};

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_linear::LinearLayer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolingStrategy {
    FirstCls,
    Mean,
    LastToken,
}

#[derive(Clone, Debug)]
pub struct SecurityTaskHeads {
    pub lm_head: LinearLayer,
    pub classify_head: LinearLayer,
    pub sequence_tag_head: LinearLayer,
    pub rerank_head: LinearLayer,
    pub classify_temperature: f32,
    pub anomaly_threshold: f32,
    pub embedding_space_id: String,
}

impl SecurityTaskHeads {
    pub fn lm_logits(
        &self,
        hidden: &[f32],
        seq_len: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.lm_head.forward(hidden, seq_len, None, backend, ctx)
    }

    /// Returns `(raw_uncalibrated_logits, temperature_calibrated_probs, scalar_anomaly_risk)`.
    pub fn classify_and_score(
        &self,
        hidden: &[f32],
        seq_len: usize,
        dim: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<(Vec<f32>, Vec<f32>, f32)> {
        if seq_len == 0 || hidden.len() != seq_len * dim {
            return Err(CoreError::InvalidLayout(
                "empty or mismatched hidden in classify_and_score",
            ));
        }
        let pooled = pool_hidden(hidden, seq_len, dim, PoolingStrategy::Mean);
        let raw_logits = self.classify_head.forward(&pooled, 1, None, backend, ctx)?;
        let temp = self.classify_temperature.max(1e-3);
        let max_l = raw_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = raw_logits
            .iter()
            .map(|&v| ((v - max_l) / temp).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.into_iter().map(|e| e / sum).collect();
        // Class 0 = benign, Classes 1.. = threat categories; anomaly score = 1.0 - P(benign)
        let anomaly_risk = (1.0 - probs[0]).clamp(0.0, 1.0);
        Ok((raw_logits, probs, anomaly_risk))
    }

    pub fn sequence_tag_logits(
        &self,
        hidden: &[f32],
        seq_len: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.sequence_tag_head
            .forward(hidden, seq_len, None, backend, ctx)
    }

    pub fn embed_normalized(
        &self,
        hidden: &[f32],
        seq_len: usize,
        dim: usize,
        pooling: PoolingStrategy,
    ) -> CoreResult<Vec<f32>> {
        if seq_len == 0 || hidden.len() != seq_len * dim {
            return Err(CoreError::InvalidLayout(
                "empty or mismatched hidden in embed_normalized",
            ));
        }
        let mut vec = pool_hidden(hidden, seq_len, dim, pooling);
        let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt().max(1e-12);
        for v in &mut vec {
            *v = (f64::from(*v) / norm) as f32;
        }
        Ok(vec)
    }

    pub fn rerank_score(
        &self,
        hidden: &[f32],
        seq_len: usize,
        dim: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<f32> {
        let pooled = pool_hidden(hidden, seq_len, dim, PoolingStrategy::LastToken);
        let out = self.rerank_head.forward(&pooled, 1, None, backend, ctx)?;
        Ok(out[0])
    }
}

#[must_use]
pub fn pool_hidden(
    hidden: &[f32],
    seq_len: usize,
    dim: usize,
    strategy: PoolingStrategy,
) -> Vec<f32> {
    match strategy {
        PoolingStrategy::FirstCls => hidden[..dim].to_vec(),
        PoolingStrategy::LastToken => hidden[(seq_len - 1) * dim..seq_len * dim].to_vec(),
        PoolingStrategy::Mean => {
            let mut out = vec![0.0_f32; dim];
            for t in 0..seq_len {
                for d in 0..dim {
                    out[d] += hidden[t * dim + d] / (seq_len as f32);
                }
            }
            out
        }
    }
}
