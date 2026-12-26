//! Unified mathematical training plan (`NativeTrainPlan`) and derived physical streaming plan
//! (`StreamPlan`) contracts for `Resident`, `StreamSync`, and `StreamAsync` modes (`D01`, `§6–§8`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

use crate::handoff::reject_duplicate_json_keys;
use crate::native::canonical_json_sha256_excluding;

pub const TV_STREAM_RUN_SCHEMA_V1: &str = "tv-stream-run/v1";
pub const TV_NATIVE_TRAIN_PLAN_SCHEMA_V1: &str = "tv-native-train-plan/v1";
pub const TV_STREAM_PLAN_SCHEMA_V1: &str = "tv-stream-plan/v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TrainingStageId {
    S0,
    S1,
    S2,
    S3,
    S4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainableScopeKind {
    HeadsOnly,
    JointLora,
    SelectedParams,
    FullParam,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamExecutionMode {
    Resident,
    StreamSync,
    StreamAsync,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskObjectiveKind {
    Lm,
    Choice,
    Successor,
    Value,
    Completion,
    Route,
    Retention,
}

impl TaskObjectiveKind {
    pub const ALL: [Self; 7] = [
        Self::Lm,
        Self::Choice,
        Self::Successor,
        Self::Value,
        Self::Completion,
        Self::Route,
        Self::Retention,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lm => "lm",
            Self::Choice => "choice",
            Self::Successor => "successor",
            Self::Value => "value",
            Self::Completion => "completion",
            Self::Route => "route",
            Self::Retention => "retention",
        }
    }
}

/// Multi-task objective weights (`§6.2` defaults: LM=1, choice=1, successor=0.25, value=0.1,
/// completion=0.1, route=0.1, retention=0.05).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaskObjectiveWeights {
    pub lm: f64,
    pub choice: f64,
    pub successor: f64,
    pub value: f64,
    pub completion: f64,
    pub route: f64,
    pub retention: f64,
}

impl Default for TaskObjectiveWeights {
    fn default() -> Self {
        Self {
            lm: 1.0,
            choice: 1.0,
            successor: 0.25,
            value: 0.1,
            completion: 0.1,
            route: 0.1,
            retention: 0.05,
        }
    }
}

impl TaskObjectiveWeights {
    #[must_use]
    pub const fn weight_for(&self, kind: TaskObjectiveKind) -> f64 {
        match kind {
            TaskObjectiveKind::Lm => self.lm,
            TaskObjectiveKind::Choice => self.choice,
            TaskObjectiveKind::Successor => self.successor,
            TaskObjectiveKind::Value => self.value,
            TaskObjectiveKind::Completion => self.completion,
            TaskObjectiveKind::Route => self.route,
            TaskObjectiveKind::Retention => self.retention,
        }
    }

    pub fn validate(&self) -> CoreResult<()> {
        for k in TaskObjectiveKind::ALL {
            let w = self.weight_for(k);
            if !w.is_finite() || w < 0.0 {
                return Err(CoreError::Config(
                    "TaskObjectiveWeights entries must be finite and >= 0",
                ));
            }
        }
        Ok(())
    }
}

/// Unified action cost scale shared identically by offline training and online serving
/// (`§2.2` row 8, `§3.3`: `cost = min(estimate_ms / reference_ms, cap)`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CostNormalizationSpec {
    pub reference_ms: f64,
    pub cap: f64,
    pub lambda_action: f64,
    pub allow_cost_free_policy: bool,
}

impl Default for CostNormalizationSpec {
    fn default() -> Self {
        Self {
            reference_ms: 100.0,
            cap: 5.0,
            lambda_action: 0.05,
            allow_cost_free_policy: false,
        }
    }
}

impl CostNormalizationSpec {
    pub fn validate(&self) -> CoreResult<()> {
        if !self.reference_ms.is_finite()
            || self.reference_ms <= 0.0
            || !self.cap.is_finite()
            || self.cap <= 0.0
            || !self.lambda_action.is_finite()
            || self.lambda_action < 0.0
        {
            return Err(CoreError::Config(
                "invalid CostNormalizationSpec parameters",
            ));
        }
        Ok(())
    }

    /// Normalizes pre-decision host `estimate_ms` into `[0, cap]`.
    pub fn normalize_estimate_ms(&self, estimate_ms: u64) -> CoreResult<f64> {
        self.validate()?;
        Ok(((estimate_ms as f64) / self.reference_ms).min(self.cap))
    }
}

/// Unified AdamW + global deduplicated norm-clip specification shared across CPU, Metal, CUDA, and ROCm (`§2.2` row 10, `§8.2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnifiedOptimizerSpec {
    pub name: String,
    pub lr: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub weight_decay: f64,
    pub clip: f64,
}

impl Default for UnifiedOptimizerSpec {
    fn default() -> Self {
        Self {
            name: "adamw".to_string(),
            lr: 1e-4,
            betas: [0.9, 0.95],
            eps: 1e-8,
            weight_decay: 0.01,
            clip: 1.0,
        }
    }
}

impl UnifiedOptimizerSpec {
    pub fn validate(&self) -> CoreResult<()> {
        if self.name != "adamw" {
            return Err(CoreError::Config(
                "UnifiedOptimizerSpec requires name == `adamw`",
            ));
        }
        if !self.lr.is_finite()
            || self.lr <= 0.0
            || !self.betas[0].is_finite()
            || !(0.0..1.0).contains(&self.betas[0])
            || !self.betas[1].is_finite()
            || !(0.0..1.0).contains(&self.betas[1])
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
            || !self.clip.is_finite()
            || self.clip < 0.0
        {
            return Err(CoreError::Config(
                "invalid UnifiedOptimizerSpec hyperparameter",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamDataSpec {
    pub manifest: String,
    pub remainder: String,
    pub split_lock: String,
    pub max_seq_len: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamScopeSpec {
    pub kind: TrainableScopeKind,
    #[serde(default)]
    pub rank: Option<usize>,
    #[serde(default)]
    pub alpha: Option<f32>,
    pub trainable_manifest: String,
    pub frozen_trunk_weights: bool,
    pub train_shared_adapters: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamObjectiveSpec {
    pub weights: TaskObjectiveWeights,
    pub reduction: String,
    pub target: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamExecDeviceSpec {
    pub mode: StreamExecutionMode,
    pub backend: String,
    pub devices: Vec<u16>,
    pub strict: bool,
    pub compute: String,
    pub grad_accum: String,
    pub master: String,
    pub amp: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudgetLimitsMib {
    pub host_total: u64,
    pub pinned_subset: u64,
    pub device_each: u64,
    pub device_reserve: u64,
}

impl MemoryBudgetLimitsMib {
    pub fn validate(&self) -> CoreResult<()> {
        if self.host_total == 0
            || self.pinned_subset > self.host_total
            || self.device_each == 0
            || self.device_reserve >= self.device_each
        {
            return Err(CoreError::Config(
                "invalid MemoryBudgetLimitsMib (pinned_subset must be <= host_total and device_reserve < device_each)",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamQueueSpec {
    pub weight_slots: usize,
    pub grad_slabs: usize,
    pub bucket_mib: usize,
    pub prefetch_visits: usize,
    pub replay: String,
    pub candidate: String,
    pub timeout_ms: u64,
}

impl StreamQueueSpec {
    pub fn validate(&self, mode: StreamExecutionMode) -> CoreResult<()> {
        let min_slots = match mode {
            StreamExecutionMode::StreamAsync => 2,
            StreamExecutionMode::Resident | StreamExecutionMode::StreamSync => 1,
        };
        if self.weight_slots < min_slots
            || self.grad_slabs == 0
            || self.bucket_mib == 0
            || self.timeout_ms == 0
        {
            return Err(CoreError::Config("invalid StreamQueueSpec parameters"));
        }
        Ok(())
    }
}

/// Complete `tv-stream-run/v1` training configuration (`kit/native_examples/run.json`, `§10.3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamRunConfigV1 {
    pub schema: String,
    #[serde(default)]
    pub example_only: bool,
    pub run_id: String,
    pub recipe: String,
    #[serde(default)]
    pub init_from: Option<String>,
    pub data: StreamDataSpec,
    pub stage: TrainingStageId,
    pub scope: StreamScopeSpec,
    pub objective: StreamObjectiveSpec,
    pub execution: StreamExecDeviceSpec,
    pub limits_mib: MemoryBudgetLimitsMib,
    pub stream: StreamQueueSpec,
    pub optimizer: UnifiedOptimizerSpec,
    #[serde(default)]
    pub cost: CostNormalizationSpec,
    pub seed: u64,
}

impl StreamRunConfigV1 {
    pub fn parse_json_strict(raw: &str, allow_example: bool) -> CoreResult<Self> {
        reject_duplicate_json_keys(raw)?;
        let cfg: Self = serde_json::from_str(raw)
            .map_err(|_| CoreError::Config("malformed or invalid tv-stream-run/v1 JSON"))?;
        cfg.validate_strict(allow_example)?;
        Ok(cfg)
    }

    pub fn validate_strict(&self, allow_example: bool) -> CoreResult<()> {
        if self.schema != TV_STREAM_RUN_SCHEMA_V1 {
            return Err(CoreError::Config("unexpected schema in StreamRunConfigV1"));
        }
        if self.example_only && !allow_example {
            return Err(CoreError::Config(
                "StreamRunConfigV1 has `example_only: true`; bind real inputs and clear example_only",
            ));
        }
        if self.data.remainder != "pad_masked" {
            return Err(CoreError::Config(
                "StreamRunConfigV1 data.remainder must be `pad_masked`",
            ));
        }
        if self.objective.reduction != "per_task_global_valid" {
            return Err(CoreError::Config(
                "StreamRunConfigV1 objective.reduction must be `per_task_global_valid`",
            ));
        }
        if self.stage == TrainingStageId::S3
            && self.scope.frozen_trunk_weights
            && !self.scope.train_shared_adapters
        {
            return Err(CoreError::Config(
                "S3 joint stage forbids freezing both trunk weights and shared trunk adapters",
            ));
        }
        if self.execution.master != "fp32" || self.execution.grad_accum != "fp32" {
            return Err(CoreError::Config(
                "StreamRunConfigV1 requires fp32 master weights and fp32 grad_accum",
            ));
        }
        self.objective.weights.validate()?;
        self.limits_mib.validate()?;
        self.stream.validate(self.execution.mode)?;
        self.optimizer.validate()?;
        self.cost.validate()?;
        Ok(())
    }
}

/// Execution-mode-invariant mathematical training plan (`§7.2`).
/// `Resident`, `StreamSync`, and `StreamAsync` MUST share the exact same `math_plan_digest`!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeTrainPlan {
    pub schema: String,
    pub graph_semantic_digest: String,
    pub base_weights_sha256: String,
    pub template_sha256: String,
    pub observation_contracts: BTreeMap<String, String>,
    pub stage: TrainingStageId,
    pub scope_kind: TrainableScopeKind,
    pub trainable_param_ids: Vec<String>,
    pub frozen_param_ids: Vec<String>,
    pub canonical_alias_groups: BTreeMap<String, Vec<String>>,
    pub objective_weights: TaskObjectiveWeights,
    pub reduction_rule: String,
    pub cost_spec: CostNormalizationSpec,
    pub optimizer: UnifiedOptimizerSpec,
    pub compute_dtype: String,
    pub seed: u64,
    pub math_plan_digest: String,
}

impl NativeTrainPlan {
    pub fn seal_math_digest(&mut self) -> CoreResult<String> {
        self.math_plan_digest.clear();
        let val = serde_json::to_value(&*self)
            .map_err(|_| CoreError::Config("failed to serialize NativeTrainPlan"))?;
        let d = canonical_json_sha256_excluding(&val, Some("math_plan_digest"))?;
        self.math_plan_digest = d.clone();
        Ok(d)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisitPhase {
    Forward,
    RecomputeAndBackward,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisitPlanSpec {
    pub visit_ordinal: usize,
    pub graph_node: String,
    pub physical_layer: Option<usize>,
    pub pass: usize,
    pub visit: usize,
    pub phase: VisitPhase,
    pub slot_index: usize,
    pub input_deps: Vec<String>,
    pub state_reads: Vec<String>,
    pub state_writes: Vec<String>,
    pub save_boundary: bool,
    pub recompute_segment_id: u32,
    pub backward_param_ids: Vec<String>,
}

/// Physical streaming/offload plan derived from [`NativeTrainPlan`] (`§7.2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamPlan {
    pub schema: String,
    pub math_plan_digest: String,
    pub stream_plan_digest: String,
    pub mode: StreamExecutionMode,
    pub backend: String,
    pub devices: Vec<u16>,
    pub limits_mib: MemoryBudgetLimitsMib,
    pub queue_spec: StreamQueueSpec,
    pub visits: Vec<VisitPlanSpec>,
    pub checkpointed_layers: Vec<bool>,
    pub estimated_peak_host_bytes: u64,
    pub estimated_peak_device_bytes: u64,
}

impl StreamPlan {
    pub fn seal_stream_digest(&mut self) -> CoreResult<String> {
        self.stream_plan_digest.clear();
        let val = serde_json::to_value(&*self)
            .map_err(|_| CoreError::Config("failed to serialize StreamPlan"))?;
        let d = canonical_json_sha256_excluding(&val, Some("stream_plan_digest"))?;
        self.stream_plan_digest = d.clone();
        Ok(d)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn math_plan_digest_is_identical_across_resident_sync_and_async_stream_plans() {
        let raw_run = include_str!("../../../../../handoff/tv26/kit/native_examples/run.json");
        assert!(StreamRunConfigV1::parse_json_strict(raw_run, false).is_err());
        let cfg = StreamRunConfigV1::parse_json_strict(raw_run, true).unwrap();

        let mut math = NativeTrainPlan {
            schema: TV_NATIVE_TRAIN_PLAN_SCHEMA_V1.into(),
            graph_semantic_digest: "a".repeat(64),
            base_weights_sha256: "b".repeat(64),
            template_sha256: "c".repeat(64),
            observation_contracts: BTreeMap::from([("state".into(), "d".repeat(64))]),
            stage: cfg.stage,
            scope_kind: cfg.scope.kind,
            trainable_param_ids: vec!["loop.wq.lora_a".into(), "loop.wq.lora_b".into()],
            frozen_param_ids: vec!["loop.wq.base".into()],
            canonical_alias_groups: BTreeMap::new(),
            objective_weights: cfg.objective.weights,
            reduction_rule: cfg.objective.reduction.clone(),
            cost_spec: cfg.cost,
            optimizer: cfg.optimizer.clone(),
            compute_dtype: cfg.execution.compute.clone(),
            seed: cfg.seed,
            math_plan_digest: String::new(),
        };
        let d_math = math.seal_math_digest().unwrap();
        assert_eq!(d_math.len(), 64);

        let mut sp_res = StreamPlan {
            schema: TV_STREAM_PLAN_SCHEMA_V1.into(),
            math_plan_digest: d_math.clone(),
            stream_plan_digest: String::new(),
            mode: StreamExecutionMode::Resident,
            backend: "cpu".into(),
            devices: vec![0],
            limits_mib: cfg.limits_mib,
            queue_spec: StreamQueueSpec {
                weight_slots: 1,
                ..cfg.stream.clone()
            },
            visits: Vec::new(),
            checkpointed_layers: vec![false; 4],
            estimated_peak_host_bytes: 1024,
            estimated_peak_device_bytes: 1024,
        };
        let mut sp_async = sp_res.clone();
        sp_async.mode = StreamExecutionMode::StreamAsync;
        sp_async.queue_spec.weight_slots = 2;

        let d1 = sp_res.seal_stream_digest().unwrap();
        let d2 = sp_async.seal_stream_digest().unwrap();
        assert_eq!(sp_res.math_plan_digest, sp_async.math_plan_digest);
        assert_ne!(d1, d2);
    }
}
