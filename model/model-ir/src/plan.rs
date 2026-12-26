//! Execution & training plans, compile-time `EnvSnapshot`, explicit `BackendSelection`,
//! `ResidentGpuBackend` (`F25`), `ControlVector` / `LegalActionLattice`, `HeadBundle`
//! (`tv-compose-head-v1`), `ComposeOverlayBundle`, `DecisionStepRecord`, and `PlanReceipt`.

use std::collections::BTreeMap;

use tensvode_core_config::DocValue;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

use crate::canonical::{canonical_doc_sha256, sha256_hex};
use crate::{
    TV_COMPOSE_HEAD_SCHEMA_V1, TV_COMPOSE_JEV_SCHEMA_V2, TV_DECISION_STEP_SCHEMA_V1,
    TV_JEV_FORECAST_SCHEMA_V3,
};

/// Default logical context window baseline (`1M` = `1,048,576` tokens per owner iron rule).
pub const DEFAULT_CONTEXT_BASELINE_1M: usize = 1_048_576;

/// Classification of `TV_*` environment variables captured once at compile time (`F15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EnvCategory {
    Semantic,
    Template,
    Plan,
    Isolation,
    Diagnostic,
}

/// Immutable compile-time snapshot of `TV_*` environment variables (`F15`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvSnapshot {
    pub entries: BTreeMap<String, (EnvCategory, String)>,
    pub digest: String,
}

impl EnvSnapshot {
    /// Captures all current `TV_*` process environment variables into a fingerprinted snapshot.
    #[must_use]
    pub fn capture_from_process() -> Self {
        Self::from_iter(std::env::vars())
    }

    /// Builds an [`EnvSnapshot`] from an explicit iterator (deterministic for tests & CLI).
    #[allow(clippy::should_implement_trait)]
    #[must_use]
    pub fn from_iter<I, K, V>(vars: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let mut entries = BTreeMap::new();
        for (k, v) in vars {
            let key = k.into();
            if !key.starts_with("TV_") || is_secret_env_key(&key) {
                continue;
            }
            let cat = classify_tv_env(&key);
            entries.insert(key, (cat, v.into()));
        }
        let digest = compute_env_digest(&entries);
        Self { entries, digest }
    }

    /// Verifies that semantic, template, plan, and isolation variables have not drifted since compile.
    pub fn verify_pinned_against(
        &self,
        current: &EnvSnapshot,
        graph_digest: &str,
    ) -> CoreResult<()> {
        for (k, (cat, expected_v)) in &self.entries {
            if *cat == EnvCategory::Diagnostic {
                continue;
            }
            let actual_v = current.entries.get(k).map(|(_, v)| v.as_str());
            if actual_v != Some(expected_v.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::EnvUnpinned,
                    graph_digest,
                    None,
                    Some(k.clone()),
                    expected_v.clone(),
                    actual_v.unwrap_or("<unset>").to_string(),
                    "recompile plan after modifying semantic/plan/isolation TV_* environment variables",
                )));
            }
        }
        for (k, (cat, actual_v)) in &current.entries {
            if *cat == EnvCategory::Diagnostic {
                continue;
            }
            if !self.entries.contains_key(k) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::EnvUnpinned,
                    graph_digest,
                    None,
                    Some(k.clone()),
                    "<unset>",
                    actual_v.clone(),
                    "recompile plan after setting new semantic/plan/isolation TV_* environment variables",
                )));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(|(_, v)| v.as_str())
    }
}

fn is_secret_env_key(key: &str) -> bool {
    key.contains("SECRET")
        || key.contains("TOKEN")
        || key.contains("PASSWORD")
        || key.contains("PRIVATE_KEY")
        || key.contains("API_KEY")
}

fn classify_tv_env(key: &str) -> EnvCategory {
    if key.contains("TENANT") || key.contains("ISOLATION") || key.contains("APPROVAL") {
        EnvCategory::Isolation
    } else if key.contains("EFFORT") || key.contains("THINK") || key.contains("TEMPLATE") {
        EnvCategory::Template
    } else if key.contains("ROPE")
        || key.contains("QUANT")
        || key.contains("KV_INT8")
        || key.contains("Q4_FAST")
        || key.contains("MAX_SEQ_LEN")
    {
        EnvCategory::Semantic
    } else if key.contains("TRACE")
        || key.contains("LOG")
        || key.contains("PROFILE")
        || key.contains("DEBUG")
    {
        EnvCategory::Diagnostic
    } else {
        EnvCategory::Plan
    }
}

fn compute_env_digest(entries: &BTreeMap<String, (EnvCategory, String)>) -> String {
    let mut map = BTreeMap::new();
    for (k, (cat, v)) in entries {
        if *cat == EnvCategory::Diagnostic {
            continue;
        }
        map.insert(k.clone(), DocValue::Str(format!("{cat:?}:{v}")));
    }
    canonical_doc_sha256(&DocValue::Table(map))
}

/// Requested execution backend target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendTarget {
    Auto,
    Cpu,
    Metal,
    Cuda { tp: u16 },
}

impl BackendTarget {
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::Cpu => "cpu".to_string(),
            Self::Metal => "metal".to_string(),
            Self::Cuda { tp } => format!("cuda-tp{tp}"),
        }
    }
}

/// Explicit backend selection contract forbidding silent fallback when `allow_fallback == false`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackendSelection {
    pub target: BackendTarget,
    pub allow_fallback: bool,
}

impl Default for BackendSelection {
    fn default() -> Self {
        Self {
            target: BackendTarget::Auto,
            allow_fallback: false,
        }
    }
}

/// Truthful resident GPU backend identifier resolving the CUDA-aliased-as-Metal bug (`F25`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidentGpuBackend {
    Metal,
    Cuda { sm: u16, tp: u16 },
}

impl ResidentGpuBackend {
    #[must_use]
    pub fn effective_label(self) -> String {
        match self {
            Self::Metal => "metal".to_string(),
            Self::Cuda { sm, tp } => format!("cuda-sm{sm}-tp{tp}"),
        }
    }

    #[must_use]
    pub fn inkling2_serve_label(self) -> &'static str {
        match self {
            Self::Metal => "metal-inkling2",
            Self::Cuda { .. } => "cuda-inkling2",
        }
    }

    #[must_use]
    pub fn qwen4_serve_label(self) -> &'static str {
        match self {
            Self::Metal => "metal-qwen4",
            Self::Cuda { .. } => "cuda-qwen4",
        }
    }
}

/// Declared backend execution & observation capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendCaps {
    pub effective_backend: String,
    pub supports_internal_taps: bool,
    pub supports_writeback: bool,
    pub supports_varloop_depth: bool,
    pub supports_skip_lm_head: bool,
    pub supports_t2_lora_7proj: bool,
    pub supports_t2_custom_tape: bool,
    pub max_tp_world_size: u16,
}

/// Compiled native region descriptor inside an [`ExecutionPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeRegionPlan {
    pub region_id: String,
    pub backend: String,
    pub fused_node_ids: Vec<String>,
    pub active_tap_sites: Vec<String>,
    pub loop_passes: Option<usize>,
    pub skip_lm_head: bool,
}

/// Compiled, immutable inference plan binding graph, env snapshot, backend, memory, and taps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub semantic_digest: String,
    pub plan_digest: String,
    pub env_snapshot: EnvSnapshot,
    pub backend_selection: BackendSelection,
    pub effective_backend: String,
    pub fallback_occurred: bool,
    pub active_outputs: Vec<String>,
    pub need_final_hidden: bool,
    pub need_logits: bool,
    pub skipped_lm_head: bool,
    pub native_regions: Vec<NativeRegionPlan>,
    pub total_tap_budget_bytes: usize,
    pub peak_workspace_bytes: usize,
    pub max_context_len: usize,
    pub session_loop_passes: Option<usize>,
    pub overlay_sha256: Option<String>,
}

/// Stratified training tier determined at compile time (`C19` / `F31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrainingTier {
    /// Frozen backbone, offline feature extraction + lightweight head training.
    T0OfflineHead,
    /// Frozen backbone, online/offline action-conditioned JEPA or ranking head training.
    T1LatentHead,
    /// End-to-end differentiable training on supported HF/micro models (7-proj GPU or custom CPU tape).
    T2Differentiable,
    /// Fail-closed rejection (e.g., direct GGUF backprop or unsupported GPU custom tape).
    T2Rejected,
}

/// Compiled training plan locking frozen/trainable `ParamId` sets and checkpoint lineage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingPlan {
    pub semantic_digest: String,
    pub plan_digest: String,
    pub tier: TrainingTier,
    pub backend: String,
    pub use_cpu_reference_tape: bool,
    pub frozen_params: Vec<String>,
    pub trainable_params: Vec<String>,
    pub shared_alias_groups: BTreeMap<String, Vec<String>>,
    pub checkpoint_signature: String,
}

/// Machine-auditable execution/compile/verify receipt persisted by every CLI and batch command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanReceipt {
    pub semantic_digest: String,
    pub plan_digest: String,
    pub env_snapshot_digest: String,
    pub base_content_sha256: String,
    pub overlay_sha256: Option<String>,
    pub effective_backend: String,
    pub fallback_occurred: bool,
    pub active_outputs: Vec<String>,
    pub skipped_lm_head: bool,
    pub lm_head_gemv_calls: u64,
    pub peak_budget_bytes: usize,
    pub toolchain_version: String,
}

impl PlanReceipt {
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert(
            "active_outputs".to_string(),
            DocValue::Array(
                self.active_outputs
                    .iter()
                    .cloned()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        m.insert(
            "base_content_sha256".to_string(),
            DocValue::Str(self.base_content_sha256.clone()),
        );
        m.insert(
            "effective_backend".to_string(),
            DocValue::Str(self.effective_backend.clone()),
        );
        m.insert(
            "env_snapshot_digest".to_string(),
            DocValue::Str(self.env_snapshot_digest.clone()),
        );
        m.insert(
            "fallback_occurred".to_string(),
            DocValue::Bool(self.fallback_occurred),
        );
        m.insert(
            "lm_head_gemv_calls".to_string(),
            DocValue::Int(self.lm_head_gemv_calls as i64),
        );
        m.insert(
            "overlay_sha256".to_string(),
            match &self.overlay_sha256 {
                Some(s) => DocValue::Str(s.clone()),
                None => DocValue::Null,
            },
        );
        m.insert(
            "peak_budget_bytes".to_string(),
            DocValue::Int(self.peak_budget_bytes as i64),
        );
        m.insert(
            "plan_digest".to_string(),
            DocValue::Str(self.plan_digest.clone()),
        );
        m.insert(
            "semantic_digest".to_string(),
            DocValue::Str(self.semantic_digest.clone()),
        );
        m.insert(
            "skipped_lm_head".to_string(),
            DocValue::Bool(self.skipped_lm_head),
        );
        m.insert(
            "toolchain_version".to_string(),
            DocValue::Str(self.toolchain_version.clone()),
        );
        DocValue::Table(m).to_canonical_json()
    }
}

/// Halt policy specification for adaptive loop controllers (`C03`/`C13`).
#[derive(Clone, Debug, PartialEq)]
pub struct HaltPolicySpec {
    pub min_passes: usize,
    pub max_passes: usize,
    pub confidence_threshold: f32,
    pub max_budget_ms: Option<u64>,
}

/// Legal action lattice restricting candidate action selection (`C13`/`C16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActionKind {
    EmitToken,
    ContinueLoop,
    HaltLoop,
    InvokeTool,
    RequestClarification,
    Abstain,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LegalActionLattice {
    pub allowed_actions: Vec<ActionKind>,
    pub allowed_depths: Vec<usize>,
}

impl LegalActionLattice {
    /// Checks whether a candidate control vector lies strictly within legal actions & depths.
    pub fn validate(&self, control: &ControlVector, graph_digest: &str) -> CoreResult<()> {
        if !self.allowed_actions.contains(&control.action) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                None,
                Some("control.action".to_string()),
                format!("one of {:?}", self.allowed_actions),
                format!("{:?}", control.action),
                "restrict control vector action to the declared LegalActionLattice",
            )));
        }
        if let Some(depth) = control.target_loop_passes
            && !self.allowed_depths.contains(&depth)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                None,
                Some("control.target_loop_passes".to_string()),
                format!("one of {:?}", self.allowed_depths),
                depth.to_string(),
                "select a loop depth from the model's permitted depth set",
            )));
        }
        Ok(())
    }

    /// Validates an internal `ComputeRoute` against an explicit permitted route set (`§5.1`).
    pub fn validate_compute_route(
        &self,
        route: crate::native::ComputeRoute,
        allowed_routes: &[crate::native::ComputeRoute],
        target_depth: Option<usize>,
        graph_digest: &str,
    ) -> CoreResult<()> {
        if !allowed_routes.contains(&route) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                None,
                Some("compute_route".to_string()),
                format!("one of {allowed_routes:?}"),
                format!("{route:?}"),
                "restrict compute route to the model's permitted route lattice",
            )));
        }
        if let Some(depth) = target_depth
            && !self.allowed_depths.contains(&depth)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                graph_digest,
                None,
                Some("compute_route.depth".to_string()),
                format!("one of {:?}", self.allowed_depths),
                depth.to_string(),
                "select a loop depth from the model's permitted depth set",
            )));
        }
        Ok(())
    }
}

/// Per-step control decision broadcast from Rank 0 across all TP workers (`C13`/`C20`/`F29`).
#[derive(Clone, Debug, PartialEq)]
pub struct ControlVector {
    pub step_index: u64,
    pub action: ActionKind,
    pub target_loop_passes: Option<usize>,
    pub writeback_gate_scale: f32,
    pub confidence: f32,
}

/// Single named tensor inside a multi-tensor [`HeadBundle`] (`tv-compose-head-v1`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeadTensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// Multi-tensor lightweight head / JEPA predictor / zero-gate writeback package (`tv-compose-head-v1`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeadBundle {
    pub schema: String,
    pub bundle_id: String,
    pub base_content_sha256: String,
    pub graph_semantic_digest: String,
    pub observer_spec_digest: String,
    pub candidate_codec_version: u32,
    pub calibration_temp: f32,
    pub provenance: String,
    pub tensors: Vec<HeadTensorEntry>,
    pub signature_hex: Option<String>,
}

impl HeadBundle {
    /// Computes deterministic content SHA-256 across metadata and exact IEEE-754 tensor bytes.
    #[must_use]
    pub fn content_sha256(&self) -> String {
        let mut bytes = Vec::with_capacity(256);
        bytes.extend_from_slice(self.schema.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(self.bundle_id.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(self.base_content_sha256.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(self.graph_semantic_digest.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(self.observer_spec_digest.as_bytes());
        bytes.extend_from_slice(&self.candidate_codec_version.to_le_bytes());
        bytes.extend_from_slice(&self.calibration_temp.to_bits().to_le_bytes());
        bytes.extend_from_slice(self.provenance.as_bytes());
        let mut sorted: Vec<&HeadTensorEntry> = self.tensors.iter().collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        for t in sorted {
            bytes.push(0xff);
            bytes.extend_from_slice(t.name.as_bytes());
            bytes.extend_from_slice(&(t.shape.len() as u64).to_le_bytes());
            for &d in &t.shape {
                bytes.extend_from_slice(&(d as u64).to_le_bytes());
            }
            for &v in &t.values {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        sha256_hex(&bytes)
    }

    /// Rejects `Seeded` provenance, duplicate/unknown/missing keys, invalid shapes, or non-finite
    /// weights before strict export/activation across `v1`, `v2`, `v3`, and native direct/router heads.
    pub fn validate_strict(&self, expected_base_sha256: &str) -> CoreResult<()> {
        if self.schema != TV_COMPOSE_HEAD_SCHEMA_V1
            && self.schema != TV_COMPOSE_JEV_SCHEMA_V2
            && self.schema != TV_JEV_FORECAST_SCHEMA_V3
            && self.schema != crate::native::TV_NATIVE_DIRECT_HEAD_SCHEMA_V1
            && self.schema != crate::native::TV_NATIVE_ROUTER_HEAD_SCHEMA_V1
        {
            return Err(CoreError::ArtifactVerify("unexpected HeadBundle schema"));
        }
        if self.provenance.eq_ignore_ascii_case("seeded") {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &self.graph_semantic_digest,
                Some(self.bundle_id.clone()),
                Some("provenance".to_string()),
                "trained or explicit release artifact",
                "Seeded",
                "seeded weights cannot be exported or activated in strict release bundles",
            )));
        }
        if self.base_content_sha256 != expected_base_sha256 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &self.graph_semantic_digest,
                Some(self.bundle_id.clone()),
                Some("base_content_sha256".to_string()),
                expected_base_sha256,
                &self.base_content_sha256,
                "rebuild or re-export head bundle against the active base model content SHA-256",
            )));
        }
        if !self.calibration_temp.is_finite() || self.calibration_temp <= 0.0 {
            return Err(CoreError::NumericalFault(
                "head bundle calibration_temp must be finite and > 0",
            ));
        }
        let mut seen_names = std::collections::BTreeSet::new();
        for t in &self.tensors {
            if !seen_names.insert(t.name.as_str()) {
                return Err(CoreError::InvalidLayout(
                    "duplicate tensor key in HeadBundle",
                ));
            }
            if t.shape.is_empty() || t.shape.iter().any(|&d| d == 0 || d > 65_536) {
                return Err(CoreError::InvalidLayout(
                    "head tensor shape dimension out of bounds (1..=65536)",
                ));
            }
            let expected_elems: usize = t
                .shape
                .iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or(CoreError::InvalidLayout("head tensor shape overflow"))?;
            if expected_elems != t.values.len() {
                return Err(CoreError::InvalidLayout(
                    "head tensor shape does not match value count",
                ));
            }
            if t.values.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "head bundle contains NaN or Inf weight",
                ));
            }
        }
        if self.schema == TV_JEV_FORECAST_SCHEMA_V3 {
            const REQUIRED_V3: [&str; 16] = [
                "forecast.state_proj",
                "forecast.state_bias",
                "forecast.predictor.w_z",
                "forecast.predictor.w_a",
                "forecast.predictor.bias",
                "forecast.target_encoder.proj",
                "forecast.target_encoder.bias",
                "forecast.target_encoder.meta",
                "forecast.value.w",
                "forecast.completion.w",
                "forecast.gain.w",
                "forecast.uncertainty.w",
                "forecast.cv.biases",
                "forecast.wb_enc.proj",
                "forecast.wb_enc.bias",
                "forecast.calibration.meta",
            ];
            const OPTIONAL_WB_V3: [&str; 3] = [
                "writeback.proj",
                "writeback.gate_alpha",
                "writeback.site_meta",
            ];
            for req in REQUIRED_V3 {
                if !seen_names.contains(req) {
                    return Err(CoreError::InvalidLayout(
                        "tv-jev-forecast/v3 HeadBundle missing required tensor key",
                    ));
                }
            }
            for &present in &seen_names {
                if !REQUIRED_V3.contains(&present) && !OPTIONAL_WB_V3.contains(&present) {
                    return Err(CoreError::InvalidLayout(
                        "tv-jev-forecast/v3 HeadBundle contains unknown tensor key",
                    ));
                }
            }
            let wb_count = OPTIONAL_WB_V3
                .iter()
                .filter(|&&k| seen_names.contains(k))
                .count();
            if wb_count != 0 && wb_count != 3 {
                return Err(CoreError::InvalidLayout(
                    "tv-jev-forecast/v3 HeadBundle has incomplete optional writeback tensor triple",
                ));
            }
        }
        Ok(())
    }
}

/// Lightweight overlay bundle swapped atomically atop a shared `Arc<BaseEngine>` (`F32`).
#[derive(Clone, Debug, PartialEq)]
pub struct ComposeOverlayBundle {
    pub overlay_id: String,
    pub overlay_sha256: String,
    pub base_content_sha256: String,
    pub graph_semantic_digest: String,
    pub plan_digest: String,
    pub whitelisted_outputs: Vec<String>,
    pub heads: Vec<HeadBundle>,
    pub estimated_memory_bytes: usize,
}

impl ComposeOverlayBundle {
    /// Returns an empty zero-overhead `base-g0` overlay identity.
    #[must_use]
    pub fn base_g0(
        base_content_sha256: impl Into<String>,
        semantic_digest: impl Into<String>,
    ) -> Self {
        let base = base_content_sha256.into();
        let sem = semantic_digest.into();
        let overlay_sha256 = sha256_hex(format!("base-g0:{base}:{sem}").as_bytes());
        Self {
            overlay_id: "base-g0".to_string(),
            overlay_sha256,
            base_content_sha256: base,
            graph_semantic_digest: sem.clone(),
            plan_digest: sem,
            whitelisted_outputs: Vec::new(),
            heads: Vec::new(),
            estimated_memory_bytes: 0,
        }
    }
}

/// Canonical offline decision step record (`tv-decision-step-v1`, `C17`).
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionStepRecord {
    pub schema: String,
    pub step_id: String,
    pub episode_id: String,
    pub split: String,
    pub prompt_text: String,
    pub candidate_actions: Vec<String>,
    pub chosen_index: usize,
    pub outcome_reward: f32,
    pub next_state_id: Option<String>,
}

impl DecisionStepRecord {
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != TV_DECISION_STEP_SCHEMA_V1 {
            return Err(CoreError::Config("invalid tv-decision-step-v1 schema"));
        }
        if self.step_id.is_empty() || self.episode_id.is_empty() || self.split.is_empty() {
            return Err(CoreError::Config(
                "decision step requires non-empty step_id, episode_id, and split",
            ));
        }
        if self.candidate_actions.is_empty() || self.chosen_index >= self.candidate_actions.len() {
            return Err(CoreError::Config(
                "decision step chosen_index out of candidate_actions bounds",
            ));
        }
        if !self.outcome_reward.is_finite() {
            return Err(CoreError::NumericalFault(
                "decision step outcome_reward must be finite",
            ));
        }
        Ok(())
    }
}

/// Composition namespace folded into `CacheIsolationKey` (`C25`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ComposeCacheNamespace {
    pub semantic_digest_128: [u8; 16],
    pub plan_digest_128: [u8; 16],
    pub overlay_digest_128: [u8; 16],
    pub loop_passes: u16,
    pub tenant_domain_hash: u64,
}
