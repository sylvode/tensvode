// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! Authoritative structural IR (`tv-compose/v1`): `ComposeFamilyId`, `GraphSpec`, `NodeSpec`,
//! `PortSpec`, `WeightRef`, `ExecutionSite`, `StateSpec`, `ObserverSpec`, `PatchSet`, and
//! `VerifiedGraph`.

use std::collections::BTreeMap;

use tensvode_core_config::DocValue;
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_config::loop_models::GenericModelFamily;

use crate::TV_COMPOSE_SCHEMA_V1;
use crate::canonical::canonical_doc_sha256;
use crate::port_quant::{PortQuantSemantics, check_port_d08_compose, check_port_d08_quant};

/// Superset model family identifier covering every Tensvode production and reference family (`F27`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ComposeFamilyId {
    Generic(GenericModelFamily),
    MicroSecHybrid,
    DeepSeekMla,
    DeepSeekV41Flash,
    ModernBert,
    Qwen4Reference,
    Qwen4Production,
    Inkling2Fixed,
    Inkling2VarLoop,
    DenseHf,
    DenseGgufDirect,
    JamWorldPredictor,
    ExternalOpaque(String),
}

impl ComposeFamilyId {
    #[must_use]
    pub fn as_str(&self) -> String {
        match self {
            Self::Generic(g) => format!("generic:{g:?}"),
            Self::MicroSecHybrid => "micro_sec_hybrid".to_string(),
            Self::DeepSeekMla => "deepseek_mla".to_string(),
            Self::DeepSeekV41Flash => "deepseek_v41_flash".to_string(),
            Self::ModernBert => "modernbert".to_string(),
            Self::Qwen4Reference => "qwen4_reference".to_string(),
            Self::Qwen4Production => "qwen4_production".to_string(),
            Self::Inkling2Fixed => "inkling2_fixed".to_string(),
            Self::Inkling2VarLoop => "inkling2_varloop".to_string(),
            Self::DenseHf => "dense_hf".to_string(),
            Self::DenseGgufDirect => "dense_gguf_direct".to_string(),
            Self::JamWorldPredictor => "jam_world_predictor".to_string(),
            Self::ExternalOpaque(s) => format!("external:{s}"),
        }
    }

    #[must_use]
    pub fn parse_label(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "micro_sec_hybrid" | "tv-micro-sec-hybrid" => Self::MicroSecHybrid,
            "deepseek_mla" | "deepseek_v3" => Self::DeepSeekMla,
            "deepseek_v41_flash" | "deepseek_v4_1_flash" | "deepseek-v4.1-flash" | "ds41_flash" => {
                Self::DeepSeekV41Flash
            }
            "modernbert" => Self::ModernBert,
            "qwen4_reference" | "qwen4_hybrid" => Self::Qwen4Reference,
            "qwen4_production" | "qwen4exp" => Self::Qwen4Production,
            "inkling2_fixed" | "inkling2_loop" => Self::Inkling2Fixed,
            "inkling2_varloop" => Self::Inkling2VarLoop,
            "dense_hf" | "qwen2" | "qwen2.5" | "qwen3" | "llama" | "smollm2" => Self::DenseHf,
            "dense_gguf_direct" => Self::DenseGgufDirect,
            "jam"
            | "jam_world_predictor"
            | "jam-libero-small"
            | "jam_libero_small"
            | "jam-robotwin-base"
            | "jam_robotwin_base" => Self::JamWorldPredictor,
            "sensenova_loop" => Self::Generic(GenericModelFamily::SenseNovaLoop),
            "gemma3" => Self::Generic(GenericModelFamily::Gemma3),
            "mistral" => Self::Generic(GenericModelFamily::Mistral),
            "qwen3_moe" => Self::Generic(GenericModelFamily::Qwen3MoE),
            other => Self::ExternalOpaque(other.to_string()),
        }
    }
}

/// Symbolic or concrete tensor dimension used in `PortSpec`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DimExpr {
    Static(usize),
    Symbolic {
        symbol: String,
        min: usize,
        max: Option<usize>,
    },
}

impl DimExpr {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        match self {
            Self::Static(n) => DocValue::Int(*n as i64),
            Self::Symbolic { symbol, min, max } => {
                let mut m = BTreeMap::new();
                m.insert("min".to_string(), DocValue::Int(*min as i64));
                if let Some(mx) = max {
                    m.insert("max".to_string(), DocValue::Int(*mx as i64));
                }
                m.insert("symbol".to_string(), DocValue::Str(symbol.clone()));
                DocValue::Table(m)
            }
        }
    }
}

/// Semantic tag preventing implicit direct connection of same-shape, different-meaning tensors.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SemanticTag {
    Hidden,
    Logits,
    KvState,
    ResidualStream,
    LoopMessage { channel: String },
    ActionScores,
    Confidence,
    HcStreamsRaw,
    TokenIds,
    Embedding,
}

impl SemanticTag {
    #[must_use]
    pub fn as_str(&self) -> String {
        match self {
            Self::Hidden => "Hidden".to_string(),
            Self::Logits => "Logits".to_string(),
            Self::KvState => "KvState".to_string(),
            Self::ResidualStream => "ResidualStream".to_string(),
            Self::LoopMessage { channel } => format!("LoopMessage:{channel}"),
            Self::ActionScores => "ActionScores".to_string(),
            Self::Confidence => "Confidence".to_string(),
            Self::HcStreamsRaw => "HcStreamsRaw".to_string(),
            Self::TokenIds => "TokenIds".to_string(),
            Self::Embedding => "Embedding".to_string(),
        }
    }
}

/// Positional encoding semantics bound to a tensor port.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PosEncodingSpec {
    None,
    Rope {
        theta_bits: u64,
        scale_bits: u64,
        orig_ctx: usize,
        target_ctx: usize,
    },
    RelBias {
        extent: usize,
        d_rel: usize,
        log_scale: bool,
    },
}

/// Normalization stage of a hidden activation port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NormStage {
    Unnormalized,
    PreNorm,
    PostNorm,
    PostMixNorm,
}

/// Typed port specification checked strictly on every graph edge.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PortSpec {
    pub dtype: DType,
    pub shape: Vec<DimExpr>,
    pub layout: String,
    pub device: String,
    pub semantic_tag: SemanticTag,
    pub pos_encoding: PosEncodingSpec,
    pub norm_stage: NormStage,
    pub quant_scale: Option<String>,
}

impl PortSpec {
    /// Parses structured D08 quantization semantics carried by [`Self::quant_scale`].
    pub fn quant_semantics(&self) -> CoreResult<PortQuantSemantics> {
        PortQuantSemantics::parse(self.quant_scale.as_deref())
    }

    /// Returns a copy of this port with structured D08 quantization semantics encoded canonically.
    pub fn with_quant_semantics(mut self, sem: &PortQuantSemantics) -> CoreResult<Self> {
        self.quant_scale = sem.encode()?;
        Ok(self)
    }

    /// Attaches or updates the D08 activation quantization protocol on this port.
    pub fn with_activation_protocol(self, protocol: impl Into<String>) -> CoreResult<Self> {
        let mut sem = self.quant_semantics()?;
        sem.activation_protocol = Some(protocol.into());
        self.with_quant_semantics(&sem)
    }

    /// Attaches or updates the D08 unfolded paired channel-scale identifier on this port.
    pub fn with_unfolded_paired_scale(self, scale_id: impl Into<String>) -> CoreResult<Self> {
        let mut sem = self.quant_semantics()?;
        sem.unfolded_paired_scale = Some(scale_id.into());
        self.with_quant_semantics(&sem)
    }

    /// Attaches or updates the D08 orthogonal Hadamard rotation domain identifier on this port.
    pub fn with_hadamard_domain(self, domain_id: impl Into<String>) -> CoreResult<Self> {
        let mut sem = self.quant_semantics()?;
        sem.hadamard_domain = Some(domain_id.into());
        self.with_quant_semantics(&sem)
    }

    /// Enforces all 5 D08 quantized port dimensions (`device`, `layout`, `activation_protocol`,
    /// `unfolded_paired_scale`, `hadamard_domain`) alongside base dtype/shape/tag/norm/pos checks,
    /// returning `QuantErrorCode::DomainMismatch` (exit 54) on mismatch.
    pub fn check_quant_port_compatible(
        &self,
        expected: &PortSpec,
        context: &str,
    ) -> CoreResult<()> {
        check_port_d08_quant(self, expected, context)
    }

    /// Checks semantic compatibility between a producer output port and consumer input port,
    /// including all 5 D08 dimensions (`device`, `layout`, `activation_protocol`,
    /// `unfolded_paired_scale`, `hadamard_domain`).
    pub fn check_compatible(
        &self,
        expected: &PortSpec,
        graph_digest: &str,
        node_or_region: &str,
        port_name: &str,
    ) -> CoreResult<()> {
        if self.dtype != expected.dtype
            || self.semantic_tag != expected.semantic_tag
            || self.norm_stage != expected.norm_stage
            || self.pos_encoding != expected.pos_encoding
            || self.shape.len() != expected.shape.len()
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                Some(node_or_region.to_string()),
                Some(port_name.to_string()),
                format!(
                    "dtype={:?} tag={} norm={:?} pos={:?} rank={}",
                    expected.dtype,
                    expected.semantic_tag.as_str(),
                    expected.norm_stage,
                    expected.pos_encoding,
                    expected.shape.len()
                ),
                format!(
                    "dtype={:?} tag={} norm={:?} pos={:?} rank={}",
                    self.dtype,
                    self.semantic_tag.as_str(),
                    self.norm_stage,
                    self.pos_encoding,
                    self.shape.len()
                ),
                "insert an explicit norm, cast, or linear projection bridge between incompatible ports",
            )));
        }
        for (a, b) in self.shape.iter().zip(expected.shape.iter()) {
            if let (DimExpr::Static(sa), DimExpr::Static(sb)) = (a, b)
                && sa != sb
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    graph_digest,
                    Some(node_or_region.to_string()),
                    Some(port_name.to_string()),
                    format!("static dim {sb}"),
                    format!("static dim {sa}"),
                    "insert an explicit projection bridge matching hidden dimensions",
                )));
            }
        }
        check_port_d08_compose(self, expected, graph_digest, node_or_region, port_name)
    }

    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert("device".to_string(), DocValue::Str(self.device.clone()));
        m.insert(
            "dtype".to_string(),
            DocValue::Str(format!("{:?}", self.dtype)),
        );
        m.insert("layout".to_string(), DocValue::Str(self.layout.clone()));
        m.insert(
            "norm_stage".to_string(),
            DocValue::Str(format!("{:?}", self.norm_stage)),
        );
        m.insert(
            "pos_encoding".to_string(),
            DocValue::Str(format!("{:?}", self.pos_encoding)),
        );
        if let Some(ref qs) = self.quant_scale {
            m.insert("quant_scale".to_string(), DocValue::Str(qs.clone()));
        }
        m.insert(
            "semantic_tag".to_string(),
            DocValue::Str(self.semantic_tag.as_str()),
        );
        m.insert(
            "shape".to_string(),
            DocValue::Array(self.shape.iter().map(DimExpr::to_doc).collect()),
        );
        DocValue::Table(m)
    }
}

/// Origin of a tensor parameter. `Seeded` parameters are forbidden from strict release bundles.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum WeightProvenance {
    Artifact,
    TiedAlias,
    FusedSplit,
    Seeded,
    ExplicitInit { seed: u64 },
}

/// Checked reference to a base artifact tensor or overlay parameter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WeightRef {
    pub param_id: String,
    pub artifact_sha256: String,
    pub tensor_key: String,
    pub slice_bounds: Option<(usize, usize)>,
    pub shard_axis: Option<usize>,
    pub transpose: bool,
    pub ggml_or_nf4_layout: String,
    pub block_elems: usize,
    pub alias_group: Option<String>,
    pub provenance: WeightProvenance,
    pub trainable: bool,
}

impl WeightRef {
    /// Validates checked slice bounds and quantization superblock alignment.
    pub fn validate_slice_alignment(&self, graph_digest: &str) -> CoreResult<()> {
        if let Some((start, end)) = self.slice_bounds {
            if start >= end {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightAlias,
                    graph_digest,
                    Some(self.param_id.clone()),
                    Some(self.tensor_key.clone()),
                    "start < end",
                    format!("{start}..{end}"),
                    "fix weight slice bounds so start < end",
                )));
            }
            if self.block_elems > 1
                && (start % self.block_elems != 0 || end % self.block_elems != 0)
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightAlias,
                    graph_digest,
                    Some(self.param_id.clone()),
                    Some(self.tensor_key.clone()),
                    format!(
                        "aligned to quantization superblock of {} elems",
                        self.block_elems
                    ),
                    format!("{start}..{end}"),
                    "align slice bounds to quantization superblock or insert explicit dequantize-repack",
                )));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        if let Some((lo, hi)) = self.slice_bounds {
            m.insert(
                "slice_bounds".into(),
                DocValue::Array(vec![
                    DocValue::Str(lo.to_string()),
                    DocValue::Str(hi.to_string()),
                ]),
            );
        }
        if let Some(axis) = self.shard_axis {
            m.insert("shard_axis".into(), DocValue::Str(axis.to_string()));
        }
        if let Some(ref ag) = self.alias_group {
            m.insert("alias_group".to_string(), DocValue::Str(ag.clone()));
        }
        m.insert(
            "artifact_sha256".to_string(),
            DocValue::Str(self.artifact_sha256.clone()),
        );
        m.insert(
            "block_elems".to_string(),
            DocValue::Int(self.block_elems as i64),
        );
        m.insert(
            "layout".to_string(),
            DocValue::Str(self.ggml_or_nf4_layout.clone()),
        );
        m.insert("param_id".to_string(), DocValue::Str(self.param_id.clone()));
        m.insert(
            "provenance".to_string(),
            DocValue::Str(format!("{:?}", self.provenance)),
        );
        m.insert(
            "tensor_key".to_string(),
            DocValue::Str(self.tensor_key.clone()),
        );
        m.insert("trainable".to_string(), DocValue::Bool(self.trainable));
        m.insert("transpose".to_string(), DocValue::Bool(self.transpose));
        DocValue::Table(m)
    }
}

/// Execution stage within an execution site (`F06` / `F18` disambiguation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiteStage {
    BeforeVisit,
    PassEndBeforeReset,
    PostFinalNorm,
}

/// Unambiguous runtime execution site distinguishing shared physical layers across loop passes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExecutionSite {
    pub node_id: String,
    pub region_id: String,
    pub physical_layer: usize,
    pub pass: usize,
    pub visit: usize,
    pub stage: SiteStage,
    pub tp_rank: Option<u16>,
}

impl ExecutionSite {
    /// Unified `visit` formula for a looped model with loop core `[loop_start, loop_end)`
    /// executed `loop_passes` times (`F06` & `F18` contract):
    /// - Prelude (`i < loop_start`): `visit = i`
    /// - Loop (`loop_start <= i < loop_end`, pass `p`): `visit = s + p * (e - s) + (i - s)`
    /// - Coda (`i >= loop_end`): `visit = s + P * (e - s) + (i - e)`
    pub fn compute_visit(
        physical_layer: usize,
        pass: usize,
        loop_start: usize,
        loop_end: usize,
        loop_passes: usize,
    ) -> CoreResult<usize> {
        if loop_end < loop_start || loop_passes == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                "",
                None,
                None,
                "loop_end >= loop_start and loop_passes >= 1",
                format!("loop=[{loop_start},{loop_end}) passes={loop_passes}"),
                "provide a valid non-empty loop range and positive pass count",
            )));
        }
        let core_len = loop_end - loop_start;
        if physical_layer < loop_start {
            Ok(physical_layer)
        } else if physical_layer < loop_end {
            let offset = pass
                .checked_mul(core_len)
                .and_then(|v| v.checked_add(loop_start))
                .and_then(|v| v.checked_add(physical_layer - loop_start))
                .ok_or(CoreError::InvalidLayout("execution site visit overflow"))?;
            Ok(offset)
        } else {
            let total_loop = loop_passes
                .checked_mul(core_len)
                .and_then(|v| v.checked_add(loop_start))
                .and_then(|v| v.checked_add(physical_layer - loop_end))
                .ok_or(CoreError::InvalidLayout(
                    "execution site coda visit overflow",
                ))?;
            Ok(total_loop)
        }
    }
}

/// Six canonical stateful slot types tracked by `StateSpec`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StateKind {
    FullKv,
    SlidingRingKv { window: usize },
    PosTable,
    ShortConv { taps: usize },
    DeltaNetRecurrent,
    PleNgram,
}

/// Rollback policy for stateful slots during speculative / two-phase execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RollbackStrategy {
    TwoPhaseShadowBuffer,
    SnapshotRestore,
    ColdReplay,
}

/// Explicit state slot specification — parameter sharing NEVER implies state sharing.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StateSpec {
    pub state_id: String,
    pub kind: StateKind,
    pub slot_index: usize,
    pub readers: Vec<String>,
    pub writers: Vec<String>,
    pub rollback_strategy: RollbackStrategy,
}

impl StateSpec {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "kind".to_string(),
            DocValue::Str(format!("{:?}", self.kind)),
        );
        m.insert(
            "readers".to_string(),
            DocValue::Array(self.readers.iter().cloned().map(DocValue::Str).collect()),
        );
        m.insert(
            "rollback_strategy".to_string(),
            DocValue::Str(format!("{:?}", self.rollback_strategy)),
        );
        m.insert(
            "slot_index".to_string(),
            DocValue::Int(self.slot_index as i64),
        );
        m.insert("state_id".to_string(), DocValue::Str(self.state_id.clone()));
        m.insert(
            "writers".to_string(),
            DocValue::Array(self.writers.iter().cloned().map(DocValue::Str).collect()),
        );
        DocValue::Table(m)
    }
}

/// Token slice selector executed device-side before any host readback.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TokenSelector {
    LastValid,
    Range { start: usize, end: usize },
    MeanPool,
}

/// Action when an observer selector does not match any active site in a graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MissingPolicy {
    Error,
    Skip,
}

/// Bounded read-only observation tap specification (disabled by default: zero alloc/copy).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ObserverSpec {
    pub id: String,
    pub site_selector: String,
    pub port: String,
    pub channels: Vec<String>,
    pub token_selector: TokenSelector,
    pub dtype: DType,
    pub retention: String,
    pub max_single_bytes: usize,
    pub max_total_bytes: usize,
    pub on_missing: MissingPolicy,
}

impl ObserverSpec {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "channels".to_string(),
            DocValue::Array(self.channels.iter().cloned().map(DocValue::Str).collect()),
        );
        m.insert(
            "dtype".to_string(),
            DocValue::Str(format!("{:?}", self.dtype)),
        );
        m.insert("id".to_string(), DocValue::Str(self.id.clone()));
        m.insert(
            "max_single_bytes".to_string(),
            DocValue::Int(self.max_single_bytes as i64),
        );
        m.insert(
            "max_total_bytes".to_string(),
            DocValue::Int(self.max_total_bytes as i64),
        );
        m.insert(
            "on_missing".to_string(),
            DocValue::Str(format!("{:?}", self.on_missing)),
        );
        m.insert("port".to_string(), DocValue::Str(self.port.clone()));
        m.insert(
            "retention".to_string(),
            DocValue::Str(self.retention.clone()),
        );
        m.insert(
            "site_selector".to_string(),
            DocValue::Str(self.site_selector.clone()),
        );
        m.insert(
            "token_selector".to_string(),
            DocValue::Str(format!("{:?}", self.token_selector)),
        );
        DocValue::Table(m)
    }
}

/// Structured execution region inside a [`GraphSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionKind {
    Sequence,
    Repeat {
        min_passes: usize,
        max_passes: usize,
        default_passes: usize,
        allowed_passes: Vec<usize>,
        varying: bool,
    },
    Route {
        branches: Vec<String>,
    },
    OpaqueNativeRegion {
        backend_hint: String,
        supported_sites: Vec<String>,
        unsupported_reason: Option<String>,
    },
}

/// Named structural region grouping nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionSpec {
    pub region_id: String,
    pub kind: RegionKind,
    pub node_ids: Vec<String>,
    pub state_ids: Vec<String>,
}

/// Logical graph node separated from runtime loop unroll count (`F06`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeSpec {
    pub stable_id: String,
    pub op: String,
    pub op_version: u32,
    pub region_id: String,
    pub physical_layer: Option<usize>,
    pub attrs: BTreeMap<String, String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub output_ports: BTreeMap<String, PortSpec>,
    pub input_ports: BTreeMap<String, PortSpec>,
    pub params: Vec<String>,
    pub effects: Vec<String>,
}

/// Complete declarative structural graph (`tv-compose/v1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphSpec {
    pub schema: String,
    pub opset: u32,
    pub family: ComposeFamilyId,
    pub model_name: String,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub max_context_len: usize,
    pub inputs: BTreeMap<String, PortSpec>,
    pub outputs: BTreeMap<String, PortSpec>,
    pub nodes: Vec<NodeSpec>,
    pub regions: Vec<RegionSpec>,
    pub states: Vec<StateSpec>,
    pub weights: Vec<WeightRef>,
    pub observers: Vec<ObserverSpec>,
    pub source_digests: BTreeMap<String, String>,
}

impl GraphSpec {
    /// Produces a deterministic canonical [`DocValue`] representation with sorted keys.
    #[must_use]
    pub fn to_canonical_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "digest_codec".to_string(),
            DocValue::Str("tv-graph-digest/v2".into()),
        );
        m.insert("family".to_string(), DocValue::Str(self.family.as_str()));
        m.insert(
            "hidden_dim".to_string(),
            DocValue::Int(self.hidden_dim as i64),
        );
        let mut ins = BTreeMap::new();
        for (k, v) in &self.inputs {
            ins.insert(k.clone(), v.to_doc());
        }
        m.insert("inputs".to_string(), DocValue::Table(ins));
        m.insert(
            "max_context_len".to_string(),
            DocValue::Int(self.max_context_len as i64),
        );
        m.insert(
            "model_name".to_string(),
            DocValue::Str(self.model_name.clone()),
        );
        let nodes = self
            .nodes
            .iter()
            .map(|n| {
                let mut nm = BTreeMap::new();
                if let Some(layer) = n.physical_layer {
                    nm.insert("physical_layer".into(), DocValue::Str(layer.to_string()));
                }
                for (key, ports) in [
                    ("input_ports", &n.input_ports),
                    ("output_ports", &n.output_ports),
                ] {
                    nm.insert(
                        key.to_string(),
                        DocValue::Table(
                            ports.iter().map(|(k, v)| (k.clone(), v.to_doc())).collect(),
                        ),
                    );
                }
                let mut attrs = BTreeMap::new();
                for (ak, av) in &n.attrs {
                    attrs.insert(ak.clone(), DocValue::Str(av.clone()));
                }
                nm.insert("attrs".to_string(), DocValue::Table(attrs));
                nm.insert(
                    "effects".to_string(),
                    DocValue::Array(n.effects.iter().cloned().map(DocValue::Str).collect()),
                );
                nm.insert(
                    "inputs".to_string(),
                    DocValue::Array(n.inputs.iter().cloned().map(DocValue::Str).collect()),
                );
                nm.insert("op".to_string(), DocValue::Str(n.op.clone()));
                nm.insert(
                    "op_version".to_string(),
                    DocValue::Int(i64::from(n.op_version)),
                );
                nm.insert(
                    "outputs".to_string(),
                    DocValue::Array(n.outputs.iter().cloned().map(DocValue::Str).collect()),
                );
                nm.insert(
                    "params".to_string(),
                    DocValue::Array(n.params.iter().cloned().map(DocValue::Str).collect()),
                );
                nm.insert("region_id".to_string(), DocValue::Str(n.region_id.clone()));
                nm.insert("stable_id".to_string(), DocValue::Str(n.stable_id.clone()));
                DocValue::Table(nm)
            })
            .collect();
        m.insert("nodes".to_string(), DocValue::Array(nodes));
        m.insert(
            "observers".to_string(),
            DocValue::Array(self.observers.iter().map(ObserverSpec::to_doc).collect()),
        );
        m.insert("opset".to_string(), DocValue::Int(i64::from(self.opset)));
        let mut outs = BTreeMap::new();
        for (k, v) in &self.outputs {
            outs.insert(k.clone(), v.to_doc());
        }
        m.insert("outputs".to_string(), DocValue::Table(outs));
        let regions = self
            .regions
            .iter()
            .map(|r| {
                let mut rm = BTreeMap::new();
                rm.insert("kind".to_string(), DocValue::Str(format!("{:?}", r.kind)));
                rm.insert(
                    "node_ids".to_string(),
                    DocValue::Array(r.node_ids.iter().cloned().map(DocValue::Str).collect()),
                );
                rm.insert("region_id".to_string(), DocValue::Str(r.region_id.clone()));
                rm.insert(
                    "state_ids".to_string(),
                    DocValue::Array(r.state_ids.iter().cloned().map(DocValue::Str).collect()),
                );
                DocValue::Table(rm)
            })
            .collect();
        m.insert("regions".to_string(), DocValue::Array(regions));
        m.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        let mut digs = BTreeMap::new();
        for (k, v) in &self.source_digests {
            digs.insert(k.clone(), DocValue::Str(v.clone()));
        }
        m.insert("source_digests".to_string(), DocValue::Table(digs));
        m.insert(
            "states".to_string(),
            DocValue::Array(self.states.iter().map(StateSpec::to_doc).collect()),
        );
        m.insert(
            "vocab_size".to_string(),
            DocValue::Int(self.vocab_size as i64),
        );
        m.insert(
            "weights".to_string(),
            DocValue::Array(self.weights.iter().map(WeightRef::to_doc).collect()),
        );
        DocValue::Table(m)
    }

    /// Computes canonical semantic SHA-256 digest of this graph specification (`tv-graph-digest/v2`).
    #[must_use]
    pub fn semantic_digest(&self) -> String {
        self.canonical_semantic_digest()
    }

    /// Computes canonical `tv-graph-digest/v2` semantic SHA-256 digest of this graph specification.
    #[must_use]
    pub fn canonical_semantic_digest(&self) -> String {
        canonical_doc_sha256(&self.to_canonical_doc())
    }

    /// Computes canonical `tv-graph-digest/v2` semantic SHA-256 digest folded with explicit
    /// external weight byte bindings, tokenizer/template digests, node state refs, and surgery maps.
    #[must_use]
    pub fn canonical_semantic_digest_v2(
        &self,
        binding: &crate::op_registry::GraphDigestBinding,
    ) -> String {
        crate::op_registry::canonical_semantic_digest_v2(self, binding)
    }

    /// Serializes this unverified graph specification to deterministic canonical JSON.
    ///
    /// Deserializing a `GraphSpec` NEVER produces a [`VerifiedGraph`]; callers must pass
    /// the resulting unverified [`GraphSpec`] to [`VerifiedGraph::verify_and_seal`].
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_canonical_doc().to_canonical_json()
    }

    /// Parses a JSON document into an **unverified** [`GraphSpec`].
    ///
    /// Callers MUST invoke [`VerifiedGraph::verify_and_seal`] before execution or planning;
    /// deserialization never mints a verified witness.
    pub fn from_json_str(raw: &str) -> CoreResult<Self> {
        let doc = tensvode_core_config::parse_json_doc(raw)?;
        let req_str = |obj: &DocValue, k: &str| -> CoreResult<String> {
            obj.get(k)
                .and_then(DocValue::as_str)
                .map(ToOwned::to_owned)
                .ok_or(CoreError::Config(
                    "missing required string field in GraphSpec JSON",
                ))
        };
        let req_usize = |obj: &DocValue, k: &str| -> CoreResult<usize> {
            obj.get(k)
                .and_then(DocValue::as_usize)
                .ok_or(CoreError::Config(
                    "missing required unsigned integer in GraphSpec JSON",
                ))
        };
        let str_list = |obj: &DocValue, k: &str| -> Vec<String> {
            obj.get(k)
                .and_then(DocValue::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        };
        let parse_port = |v: &DocValue| -> CoreResult<PortSpec> {
            let dtype = match v.get("dtype").and_then(DocValue::as_str).unwrap_or("FP32") {
                "FP32" => DType::FP32,
                "FP16" => DType::FP16,
                "BF16" => DType::BF16,
                "FP8E4M3" => DType::FP8E4M3,
                "FP8E5M2" => DType::FP8E5M2,
                "FP8E8M0" | "F8_E8M0" | "UE8M0" => DType::FP8E8M0,
                "INT8" => DType::INT8,
                "INT32" => DType::INT32,
                _ => return Err(CoreError::Config("unknown dtype in GraphSpec port JSON")),
            };
            let shape = v
                .get("shape")
                .and_then(DocValue::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|d| {
                            if let Some(n) = d.as_usize() {
                                Some(DimExpr::Static(n))
                            } else {
                                Some(DimExpr::Symbolic {
                                    symbol: d.get("symbol")?.as_str()?.to_string(),
                                    min: d.get("min")?.as_usize()?,
                                    max: d.get("max").and_then(DocValue::as_usize),
                                })
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            let semantic_tag = match v
                .get("semantic_tag")
                .and_then(DocValue::as_str)
                .unwrap_or("Hidden")
            {
                "Hidden" => SemanticTag::Hidden,
                "Logits" => SemanticTag::Logits,
                "KvState" => SemanticTag::KvState,
                "ResidualStream" => SemanticTag::ResidualStream,
                "ActionScores" => SemanticTag::ActionScores,
                "Confidence" => SemanticTag::Confidence,
                "HcStreamsRaw" => SemanticTag::HcStreamsRaw,
                "TokenIds" => SemanticTag::TokenIds,
                "Embedding" => SemanticTag::Embedding,
                other => SemanticTag::LoopMessage {
                    channel: other
                        .strip_prefix("LoopMessage:")
                        .unwrap_or(other)
                        .to_string(),
                },
            };
            let norm_stage = match v
                .get("norm_stage")
                .and_then(DocValue::as_str)
                .unwrap_or("Unnormalized")
            {
                "PreNorm" => NormStage::PreNorm,
                "PostNorm" => NormStage::PostNorm,
                "PostMixNorm" => NormStage::PostMixNorm,
                _ => NormStage::Unnormalized,
            };
            let mut quant_sem =
                PortQuantSemantics::parse(v.get("quant_scale").and_then(DocValue::as_str))?;
            if let Some(act) = v.get("activation_protocol").and_then(DocValue::as_str) {
                quant_sem.activation_protocol = Some(act.to_string());
            }
            if let Some(ups) = v.get("unfolded_paired_scale").and_then(DocValue::as_str) {
                quant_sem.unfolded_paired_scale = Some(ups.to_string());
            }
            if let Some(had) = v.get("hadamard_domain").and_then(DocValue::as_str) {
                quant_sem.hadamard_domain = Some(had.to_string());
            }
            Ok(PortSpec {
                dtype,
                shape,
                layout: v
                    .get("layout")
                    .and_then(DocValue::as_str)
                    .unwrap_or("row_major")
                    .to_string(),
                device: v
                    .get("device")
                    .and_then(DocValue::as_str)
                    .unwrap_or("cpu")
                    .to_string(),
                semantic_tag,
                pos_encoding: PosEncodingSpec::None,
                norm_stage,
                quant_scale: quant_sem.encode()?,
            })
        };
        let parse_port_map =
            |obj: &DocValue, key: &str| -> CoreResult<BTreeMap<String, PortSpec>> {
                let mut out = BTreeMap::new();
                if let Some(tbl) = obj.get(key).and_then(DocValue::as_table) {
                    for (k, v) in tbl {
                        out.insert(k.clone(), parse_port(v)?);
                    }
                }
                Ok(out)
            };
        let mut nodes = Vec::new();
        if let Some(arr) = doc.get("nodes").and_then(DocValue::as_array) {
            for nv in arr {
                let mut attrs = BTreeMap::new();
                if let Some(at) = nv.get("attrs").and_then(DocValue::as_table) {
                    for (ak, av) in at {
                        if let Some(s) = av.as_str() {
                            attrs.insert(ak.clone(), s.to_string());
                        }
                    }
                }
                let physical_layer = nv
                    .get("physical_layer")
                    .and_then(|v| v.as_usize().or_else(|| v.as_str()?.parse::<usize>().ok()));
                nodes.push(NodeSpec {
                    stable_id: req_str(nv, "stable_id")?,
                    op: req_str(nv, "op")?,
                    op_version: req_usize(nv, "op_version")? as u32,
                    region_id: nv
                        .get("region_id")
                        .and_then(DocValue::as_str)
                        .unwrap_or("main")
                        .to_string(),
                    physical_layer,
                    attrs,
                    inputs: str_list(nv, "inputs"),
                    outputs: str_list(nv, "outputs"),
                    input_ports: parse_port_map(nv, "input_ports")?,
                    output_ports: parse_port_map(nv, "output_ports")?,
                    params: str_list(nv, "params"),
                    effects: str_list(nv, "effects"),
                });
            }
        }
        let mut weights = Vec::new();
        if let Some(arr) = doc.get("weights").and_then(DocValue::as_array) {
            for wv in arr {
                let slice_bounds = wv
                    .get("slice_bounds")
                    .and_then(DocValue::as_array)
                    .and_then(|a| {
                        if a.len() == 2 {
                            let lo = a[0].as_usize().or_else(|| a[0].as_str()?.parse().ok())?;
                            let hi = a[1].as_usize().or_else(|| a[1].as_str()?.parse().ok())?;
                            Some((lo, hi))
                        } else {
                            None
                        }
                    });
                let shard_axis = wv
                    .get("shard_axis")
                    .and_then(|v| v.as_usize().or_else(|| v.as_str()?.parse().ok()));
                weights.push(WeightRef {
                    param_id: req_str(wv, "param_id")?,
                    artifact_sha256: req_str(wv, "artifact_sha256")?,
                    tensor_key: req_str(wv, "tensor_key")?,
                    slice_bounds,
                    shard_axis,
                    transpose: wv
                        .get("transpose")
                        .and_then(DocValue::as_bool)
                        .unwrap_or(false),
                    ggml_or_nf4_layout: wv
                        .get("layout")
                        .and_then(DocValue::as_str)
                        .unwrap_or("F32")
                        .to_string(),
                    block_elems: wv
                        .get("block_elems")
                        .and_then(DocValue::as_usize)
                        .unwrap_or(1),
                    alias_group: wv
                        .get("alias_group")
                        .and_then(DocValue::as_str)
                        .map(ToOwned::to_owned),
                    provenance: WeightProvenance::Artifact,
                    trainable: wv
                        .get("trainable")
                        .and_then(DocValue::as_bool)
                        .unwrap_or(false),
                });
            }
        }
        let mut source_digests = BTreeMap::new();
        if let Some(tbl) = doc.get("source_digests").and_then(DocValue::as_table) {
            for (k, v) in tbl {
                if let Some(s) = v.as_str() {
                    source_digests.insert(k.clone(), s.to_string());
                }
            }
        }
        Ok(Self {
            schema: req_str(&doc, "schema")?,
            opset: req_usize(&doc, "opset")? as u32,
            family: ComposeFamilyId::parse_label(&req_str(&doc, "family")?),
            model_name: req_str(&doc, "model_name")?,
            hidden_dim: req_usize(&doc, "hidden_dim")?,
            vocab_size: req_usize(&doc, "vocab_size")?,
            max_context_len: req_usize(&doc, "max_context_len")?,
            inputs: parse_port_map(&doc, "inputs")?,
            outputs: parse_port_map(&doc, "outputs")?,
            nodes,
            regions: Vec::new(),
            states: Vec::new(),
            weights,
            observers: Vec::new(),
            source_digests,
        })
    }
}

/// Declarative edit operation applied atomically via `PatchSet`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchOp {
    AttachObserver(ObserverSpec),
    AttachReadOnlyHead {
        head_id: String,
        source_value: String,
        output_name: String,
        output_port: PortSpec,
        head_bundle_sha256: String,
    },
    ReplaceNode {
        target_node_id: String,
        replacement: NodeSpec,
    },
    InsertStatelessBypass {
        after_node_id: String,
        bypass_node: NodeSpec,
    },
    InsertZeroInitGatedWriteback {
        writeback_id: String,
        target_site: String,
        source_value: String,
        gate_param_id: String,
        initial_gate_zero: bool,
    },
    SetLoopPasses {
        region_id: String,
        passes: usize,
    },
    SetActiveOutputs {
        outputs: Vec<String>,
        need_final_hidden: bool,
        need_logits: bool,
    },
    AttachCrossBridge {
        bridge_id: String,
        source_model_sha256: String,
        source_site: String,
        target_site: String,
        rank: usize,
        trainable: bool,
    },
}

/// Atomic set of declarative graph edits pre-checked on a private clone (`F09`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchSet {
    pub schema: String,
    pub patch_id: String,
    pub ops: Vec<PatchOp>,
}

impl Default for PatchSet {
    fn default() -> Self {
        Self {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            patch_id: "identity".to_string(),
            ops: Vec::new(),
        }
    }
}

/// Immutable, cryptographically fingerprinted verified structural graph.
///
/// The private `_witness` field ensures a `VerifiedGraph` can ONLY be constructed via
/// [`VerifiedGraph::verify_and_seal`], [`VerifiedGraph::verify_and_seal_with_registry`],
/// or [`VerifiedGraph::from_verified_parts`], ALL of which execute complete graph verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedGraph {
    spec: GraphSpec,
    semantic_digest: String,
    topological_order: Vec<String>,
    _witness: (),
}

impl VerifiedGraph {
    /// Verifies `spec` against the default Tensvode [`crate::op_registry::OpRegistry`] and seals
    /// it into an immutable [`VerifiedGraph`] witness.
    pub fn verify_and_seal(spec: GraphSpec) -> CoreResult<Self> {
        let registry = crate::op_registry::OpRegistry::default_catalog();
        Self::verify_and_seal_with_registry(spec, &registry)
    }

    /// Verifies `spec` against an explicit [`crate::op_registry::OpRegistry`] and seals it
    /// into an immutable [`VerifiedGraph`] witness.
    pub fn verify_and_seal_with_registry(
        spec: GraphSpec,
        registry: &crate::op_registry::OpRegistry,
    ) -> CoreResult<Self> {
        let topological_order = crate::op_registry::verify_graph_spec(&spec, registry)?;
        let semantic_digest = spec.canonical_semantic_digest();
        Ok(Self {
            spec,
            semantic_digest,
            topological_order,
            _witness: (),
        })
    }

    /// Verified witness constructor that ALWAYS enforces full graph invariants AND verifies
    /// that `topological_order` is a valid topological ordering of `spec.nodes`.
    pub fn from_verified_parts(
        spec: GraphSpec,
        topological_order: Vec<String>,
    ) -> CoreResult<Self> {
        let registry = crate::op_registry::OpRegistry::default_catalog();
        let verified_topo = crate::op_registry::verify_graph_spec(&spec, &registry)?;
        let chosen_topo = if topological_order.is_empty() && !spec.nodes.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::GraphCycle,
                spec.canonical_semantic_digest(),
                None,
                Some("topological_order".to_string()),
                format!("{} node IDs", spec.nodes.len()),
                "0 node IDs",
                "supply a complete verified topological order or call VerifiedGraph::verify_and_seal",
            )));
        } else {
            crate::op_registry::validate_topological_order(&spec, &topological_order)?;
            if topological_order.is_empty() {
                verified_topo
            } else {
                topological_order
            }
        };
        let semantic_digest = spec.canonical_semantic_digest();
        Ok(Self {
            spec,
            semantic_digest,
            topological_order: chosen_topo,
            _witness: (),
        })
    }

    #[must_use]
    pub fn spec(&self) -> &GraphSpec {
        &self.spec
    }

    #[must_use]
    pub fn semantic_digest(&self) -> &str {
        &self.semantic_digest
    }

    #[must_use]
    pub fn topological_order(&self) -> &[String] {
        &self.topological_order
    }
}
