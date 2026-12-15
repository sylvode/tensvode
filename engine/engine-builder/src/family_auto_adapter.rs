//! Multi-Family Model Auto-Adapter Registry (`Qwen4Exp`, `Qwen3MoE`, `Qwen2/2.5`, `Llama3/4`,
//! `DeepSeek-V2/V3/R1`, `Mixtral`, `Gemma2/3`, `Mistral`, `Inkling2`, `Nemotron-H`) for inspect,
//! 1M context KV/RoPE-YaRN sizing, and surgery preflight readiness.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{GgufValue, ShardedGgufReader};
use tensvode_model_ir::DEFAULT_CONTEXT_BASELINE_1M;

use crate::artifact_binder::{ArtifactReadiness, inspect_artifact_strict};
use crate::family_preflight::{PreflightContext, PreflightTensorInfo, validate_family_preflight};
use crate::qwen4_surgery::resolve_sharded_gguf_path;

/// Authoritative 1M token context baseline (`1,048,576` tokens).
pub const FAMILY_ADAPTER_BASELINE_CONTEXT_1M: usize = DEFAULT_CONTEXT_BASELINE_1M;

/// Supported model families registered in the Tensvode auto-adapter registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SupportedModelFamily {
    Qwen4Exp,
    Qwen3MoE,
    Qwen2,
    Llama3,
    DeepSeekV3,
    Mixtral,
    Gemma3,
    Mistral,
    Inkling2,
    NemotronH,
    Unknown,
}

impl SupportedModelFamily {
    #[must_use]
    pub const fn all_supported() -> &'static [Self] {
        &[
            Self::Qwen4Exp,
            Self::Qwen3MoE,
            Self::Qwen2,
            Self::Llama3,
            Self::DeepSeekV3,
            Self::Mixtral,
            Self::Gemma3,
            Self::Mistral,
            Self::Inkling2,
            Self::NemotronH,
        ]
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4Exp => "qwen4exp",
            Self::Qwen3MoE => "qwen3_moe",
            Self::Qwen2 => "qwen2",
            Self::Llama3 => "llama3",
            Self::DeepSeekV3 => "deepseek_v3",
            Self::Mixtral => "mixtral",
            Self::Gemma3 => "gemma3",
            Self::Mistral => "mistral",
            Self::Inkling2 => "inkling2",
            Self::NemotronH => "nemotron_h",
            Self::Unknown => "unknown",
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Qwen4Exp => "Qwen4Exp (DeltaNet + GQA + Shared/Routed MoE)",
            Self::Qwen3MoE => "Qwen3-MoE (GQA + QK-Norm Sparse MoE)",
            Self::Qwen2 => "Qwen2 / Qwen2.5 (Dense GQA)",
            Self::Llama3 => "Llama 3 / Llama 4 (GQA / iRoPE)",
            Self::DeepSeekV3 => "DeepSeek-V2 / V3 / R1 (MLA + Sparse/Shared MoE)",
            Self::Mixtral => "Mixtral (Sliding-Window GQA Sparse MoE)",
            Self::Gemma3 => "Gemma 2 / Gemma 3 (Interleaved Local/Global GQA)",
            Self::Mistral => "Mistral (Sliding-Window Dense GQA)",
            Self::Inkling2 => "Inkling2 (Looped SWA + ShortConv MoE)",
            Self::NemotronH => "Nemotron-H (Mamba2 + GQA + Latent ReLU^2 MoE)",
            Self::Unknown => "Unknown",
        }
    }

    #[must_use]
    pub const fn is_moe(self) -> bool {
        matches!(
            self,
            Self::Qwen4Exp
                | Self::Qwen3MoE
                | Self::DeepSeekV3
                | Self::Mixtral
                | Self::Inkling2
                | Self::NemotronH
        )
    }

    #[must_use]
    pub const fn spec(self) -> FamilyTensorSpec {
        spec_for_family(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMechanism {
    Gqa,
    Mla,
    DeltaNetGqaHybrid,
    SwaShortConvLoop,
    Mamba2GqaHybrid,
    SlidingWindowGqa,
    InterleavedLocalGlobalGqa,
    Unknown,
}

impl AttentionMechanism {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gqa => "gqa",
            Self::Mla => "mla",
            Self::DeltaNetGqaHybrid => "deltanet_gqa_hybrid",
            Self::SwaShortConvLoop => "swa_shortconv_loop",
            Self::Mamba2GqaHybrid => "mamba2_gqa_hybrid",
            Self::SlidingWindowGqa => "sliding_window_gqa",
            Self::InterleavedLocalGlobalGqa => "interleaved_local_global_gqa",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertLayoutKind {
    Dense,
    Stacked3DOrPerExpert,
    LatentRelu2PerExpert,
    Unknown,
}

impl ExpertLayoutKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Stacked3DOrPerExpert => "stacked_3d_or_per_expert",
            Self::LatentRelu2PerExpert => "latent_relu2_per_expert",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecommendedMemoryMode {
    FullResident,
    KvQuantizedQ8,
    KvQuantizedQ4,
    SsdKvStreaming,
}

impl RecommendedMemoryMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullResident => "FullResident",
            Self::KvQuantizedQ8 => "KvQuantizedQ8",
            Self::KvQuantizedQ4 => "KvQuantizedQ4",
            Self::SsdKvStreaming => "SsdKvStreaming",
        }
    }
}

/// Canonical GGUF + SafeTensors tensor pattern specification and surgery capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyTensorSpec {
    pub family: SupportedModelFamily,
    pub attention_kind: AttentionMechanism,
    pub expert_layout: ExpertLayoutKind,
    pub gguf_embedding: &'static str,
    pub safetensors_embedding: &'static str,
    pub gguf_final_norm: &'static str,
    pub safetensors_final_norm: &'static str,
    pub gguf_attention_patterns: &'static [&'static str],
    pub safetensors_attention_patterns: &'static [&'static str],
    pub gguf_router_pattern: Option<&'static str>,
    pub safetensors_router_pattern: Option<&'static str>,
    pub gguf_routed_expert_patterns: &'static [&'static str],
    pub safetensors_routed_expert_patterns: &'static [&'static str],
    pub gguf_shared_expert_patterns: &'static [&'static str],
    pub safetensors_shared_expert_patterns: &'static [&'static str],
    pub gguf_lm_head: &'static str,
    pub safetensors_lm_head: &'static str,
    pub supports_expert_surgery: bool,
    pub supports_width_surgery: bool,
    pub supports_1m_rope_yarn: bool,
    pub default_native_context: usize,
}

impl FamilyTensorSpec {
    #[must_use]
    pub fn to_doc_value(&self) -> DocValue {
        DocValue::Table(BTreeMap::from([
            ("attention_kind".into(), ds(self.attention_kind.as_str())),
            (
                "default_native_context".into(),
                di(self.default_native_context),
            ),
            ("expert_layout".into(), ds(self.expert_layout.as_str())),
            (
                "gguf_attention_patterns".into(),
                dsa(self.gguf_attention_patterns),
            ),
            ("gguf_embedding".into(), ds(self.gguf_embedding)),
            ("gguf_final_norm".into(), ds(self.gguf_final_norm)),
            ("gguf_lm_head".into(), ds(self.gguf_lm_head)),
            (
                "gguf_routed_expert_patterns".into(),
                dsa(self.gguf_routed_expert_patterns),
            ),
            (
                "gguf_router_pattern".into(),
                self.gguf_router_pattern.map_or(DocValue::Null, ds),
            ),
            (
                "gguf_shared_expert_patterns".into(),
                dsa(self.gguf_shared_expert_patterns),
            ),
            (
                "safetensors_attention_patterns".into(),
                dsa(self.safetensors_attention_patterns),
            ),
            (
                "safetensors_embedding".into(),
                ds(self.safetensors_embedding),
            ),
            (
                "safetensors_final_norm".into(),
                ds(self.safetensors_final_norm),
            ),
            ("safetensors_lm_head".into(), ds(self.safetensors_lm_head)),
            (
                "safetensors_routed_expert_patterns".into(),
                dsa(self.safetensors_routed_expert_patterns),
            ),
            (
                "safetensors_router_pattern".into(),
                self.safetensors_router_pattern.map_or(DocValue::Null, ds),
            ),
            (
                "safetensors_shared_expert_patterns".into(),
                dsa(self.safetensors_shared_expert_patterns),
            ),
            (
                "supports_1m_rope_yarn".into(),
                DocValue::Bool(self.supports_1m_rope_yarn),
            ),
            (
                "supports_expert_surgery".into(),
                DocValue::Bool(self.supports_expert_surgery),
            ),
            (
                "supports_width_surgery".into(),
                DocValue::Bool(self.supports_width_surgery),
            ),
        ]))
    }
}

/// Per-tier 1M context memory mode sizing recommendation (`32 / 64 / 128 GiB`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryTierRecommendation {
    pub tier_gib: usize,
    pub budget_bytes: u64,
    pub recommended_memory_mode: RecommendedMemoryMode,
    pub estimated_total_fp16_bytes: u64,
    pub estimated_total_q8_bytes: u64,
    pub estimated_total_q4_bytes: u64,
}

impl MemoryTierRecommendation {
    #[must_use]
    pub fn to_doc_value(&self) -> DocValue {
        DocValue::Table(BTreeMap::from([
            (
                "budget_bytes".into(),
                DocValue::Int(self.budget_bytes as i64),
            ),
            (
                "estimated_total_fp16_bytes".into(),
                DocValue::Int(self.estimated_total_fp16_bytes as i64),
            ),
            (
                "estimated_total_q4_bytes".into(),
                DocValue::Int(self.estimated_total_q4_bytes as i64),
            ),
            (
                "estimated_total_q8_bytes".into(),
                DocValue::Int(self.estimated_total_q8_bytes as i64),
            ),
            (
                "recommended_memory_mode".into(),
                ds(self.recommended_memory_mode.as_str()),
            ),
            ("tier_gib".into(), di(self.tier_gib)),
        ]))
    }
}

/// Structured capability catalog entry returned by [`list_supported_families`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyCapabilityEntry {
    pub family: SupportedModelFamily,
    pub id: &'static str,
    pub display_name: &'static str,
    pub is_moe: bool,
    pub supports_inspect: bool,
    pub supports_expert_surgery: bool,
    pub supports_width_surgery: bool,
    pub supports_1m_rope_yarn: bool,
    pub baseline_context_tokens: usize,
    pub spec: FamilyTensorSpec,
}

impl FamilyCapabilityEntry {
    #[must_use]
    pub fn to_doc_value(&self) -> DocValue {
        DocValue::Table(BTreeMap::from([
            (
                "baseline_context_tokens".into(),
                di(self.baseline_context_tokens),
            ),
            ("display_name".into(), ds(self.display_name)),
            ("id".into(), ds(self.id)),
            ("is_moe".into(), DocValue::Bool(self.is_moe)),
            ("spec".into(), self.spec.to_doc_value()),
            (
                "supports_1m_rope_yarn".into(),
                DocValue::Bool(self.supports_1m_rope_yarn),
            ),
            (
                "supports_expert_surgery".into(),
                DocValue::Bool(self.supports_expert_surgery),
            ),
            (
                "supports_inspect".into(),
                DocValue::Bool(self.supports_inspect),
            ),
            (
                "supports_width_surgery".into(),
                DocValue::Bool(self.supports_width_surgery),
            ),
        ]))
    }
}

/// Per-operation readiness separating metadata inspection from inference, profiling, and surgery (`TV-19`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyOperationReadiness {
    pub inspect: bool,
    pub infer: bool,
    pub profile: bool,
    pub surgery: bool,
}

impl FamilyOperationReadiness {
    #[must_use]
    pub fn to_doc_value(&self) -> DocValue {
        DocValue::Table(BTreeMap::from([
            ("infer".into(), DocValue::Bool(self.infer)),
            ("inspect".into(), DocValue::Bool(self.inspect)),
            ("profile".into(), DocValue::Bool(self.profile)),
            ("surgery".into(), DocValue::Bool(self.surgery)),
        ]))
    }
}

/// Comprehensive auto-adaptation, 1M KV/YaRN sizing, and surgery preflight report.
#[derive(Clone, Debug, PartialEq)]
pub struct FamilyAutoAdaptReport {
    pub input_path: String,
    pub format: String,
    pub family: SupportedModelFamily,
    pub architecture_raw: String,
    pub readiness: ArtifactReadiness,
    /// `true` when the artifact directory/file format and model family are recognized (`TV-19`).
    pub directory_recognized: bool,
    /// `true` ONLY when physical shards, payload bounds, and ALL required per-layer tensors are bound (`TV-19`).
    pub tensors_bound: bool,
    /// Per-operation readiness (`inspect`, `infer`, `profile`, `surgery`) (`TV-19`).
    pub operation_readiness: FamilyOperationReadiness,
    /// `true` ONLY after numerical runtime parity validation (`ArtifactReadiness::Validated`) (`TV-19`).
    pub numerically_verified: bool,
    pub spec: FamilyTensorSpec,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub experts_per_tok: usize,
    pub native_context_length: usize,
    pub baseline_context_tokens: usize,
    pub kv_layers_effective: usize,
    pub kv_bytes_at_1m_fp16: u64,
    pub kv_bytes_at_1m_q8_0: u64,
    pub kv_bytes_at_1m_q4_0: u64,
    pub yarn_scale_factor_for_1m: f64,
    pub total_weight_bytes: u64,
    pub recommended_memory_mode: RecommendedMemoryMode,
    pub tier_recommendations: Vec<MemoryTierRecommendation>,
    pub preflight_ok: bool,
    pub detected_router_layers: Vec<usize>,
    pub detected_expert_tensors: usize,
    pub detected_shared_expert_layers: usize,
    pub detected_tensor_count: usize,
    pub warnings: Vec<String>,
    pub missing_tensors: Vec<String>,
}

impl FamilyAutoAdaptReport {
    #[must_use]
    pub fn to_doc_value(&self) -> DocValue {
        let routers = self.detected_router_layers.iter().map(|&l| di(l)).collect();
        let tiers = self
            .tier_recommendations
            .iter()
            .map(MemoryTierRecommendation::to_doc_value)
            .collect();
        DocValue::Table(BTreeMap::from([
            ("architecture_raw".into(), ds(&self.architecture_raw)),
            (
                "baseline_context_tokens".into(),
                di(self.baseline_context_tokens),
            ),
            (
                "detected_expert_tensors".into(),
                di(self.detected_expert_tensors),
            ),
            ("detected_router_layers".into(), DocValue::Array(routers)),
            (
                "detected_shared_expert_layers".into(),
                di(self.detected_shared_expert_layers),
            ),
            (
                "detected_tensor_count".into(),
                di(self.detected_tensor_count),
            ),
            (
                "directory_recognized".into(),
                DocValue::Bool(self.directory_recognized),
            ),
            ("experts_per_tok".into(), di(self.experts_per_tok)),
            ("family".into(), ds(self.family.as_str())),
            ("family_display_name".into(), ds(self.family.display_name())),
            ("format".into(), ds(&self.format)),
            ("head_dim".into(), di(self.head_dim)),
            ("hidden_size".into(), di(self.hidden_size)),
            ("input_path".into(), ds(&self.input_path)),
            (
                "kv_bytes_at_1m_fp16".into(),
                DocValue::Int(self.kv_bytes_at_1m_fp16 as i64),
            ),
            (
                "kv_bytes_at_1m_q4_0".into(),
                DocValue::Int(self.kv_bytes_at_1m_q4_0 as i64),
            ),
            (
                "kv_bytes_at_1m_q8_0".into(),
                DocValue::Int(self.kv_bytes_at_1m_q8_0 as i64),
            ),
            ("kv_layers_effective".into(), di(self.kv_layers_effective)),
            ("missing_tensors".into(), dsv(&self.missing_tensors)),
            (
                "native_context_length".into(),
                di(self.native_context_length),
            ),
            ("num_experts".into(), di(self.num_experts)),
            ("num_kv_heads".into(), di(self.num_kv_heads)),
            ("num_layers".into(), di(self.num_layers)),
            ("num_q_heads".into(), di(self.num_q_heads)),
            (
                "numerically_verified".into(),
                DocValue::Bool(self.numerically_verified),
            ),
            (
                "operation_readiness".into(),
                self.operation_readiness.to_doc_value(),
            ),
            ("preflight_ok".into(), DocValue::Bool(self.preflight_ok)),
            ("readiness".into(), ds(self.readiness.as_str())),
            (
                "recommended_memory_mode".into(),
                ds(self.recommended_memory_mode.as_str()),
            ),
            ("schema".into(), ds("tv-family-auto-adapt/v1")),
            ("spec".into(), self.spec.to_doc_value()),
            ("tensors_bound".into(), DocValue::Bool(self.tensors_bound)),
            ("tier_recommendations".into(), DocValue::Array(tiers)),
            (
                "total_weight_bytes".into(),
                DocValue::Int(self.total_weight_bytes as i64),
            ),
            ("vocab_size".into(), di(self.vocab_size)),
            ("warnings".into(), dsv(&self.warnings)),
            (
                "yarn_scale_factor_for_1m".into(),
                DocValue::Float(self.yarn_scale_factor_for_1m),
            ),
        ]))
    }

    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        self.to_doc_value().to_canonical_json()
    }
}

/// Returns the structured capability catalog for all 10 supported model families.
#[must_use]
pub fn list_supported_families() -> Vec<FamilyCapabilityEntry> {
    SupportedModelFamily::all_supported()
        .iter()
        .map(|&family| {
            let spec = family.spec();
            FamilyCapabilityEntry {
                family,
                id: family.as_str(),
                display_name: family.display_name(),
                is_moe: family.is_moe(),
                supports_inspect: true,
                supports_expert_surgery: spec.supports_expert_surgery,
                supports_width_surgery: spec.supports_width_surgery,
                supports_1m_rope_yarn: spec.supports_1m_rope_yarn,
                baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
                spec,
            }
        })
        .collect()
}

/// Serializes the full 10-family capability catalog to canonical JSON (`tv compose families`).
#[must_use]
pub fn supported_families_to_canonical_json() -> String {
    let entries = list_supported_families();
    DocValue::Table(BTreeMap::from([
        (
            "baseline_context_tokens".into(),
            di(FAMILY_ADAPTER_BASELINE_CONTEXT_1M),
        ),
        (
            "families".into(),
            DocValue::Array(
                entries
                    .iter()
                    .map(FamilyCapabilityEntry::to_doc_value)
                    .collect(),
            ),
        ),
        ("family_count".into(), di(entries.len())),
        ("schema".into(), ds("tv-supported-families/v1")),
    ]))
    .to_canonical_json()
}

/// Auto-detects model family, computes 1M KV/RoPE-YaRN sizing, and audits surgery readiness
/// for a GGUF file/directory or HuggingFace SafeTensors directory.
pub fn auto_adapt_model_path(path: &Path) -> CoreResult<FamilyAutoAdaptReport> {
    if !path.exists() {
        return Err(CoreError::IoError(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }
    if (path.is_file() && has_ext_ci(path, "gguf")) || (path.is_dir() && dir_contains_gguf(path)) {
        return auto_adapt_gguf(path);
    }
    if path.is_dir() && path.join("config.json").is_file() {
        return auto_adapt_hf_dir(path);
    }
    Err(CoreError::Config(
        "unrecognized model artifact path (expected GGUF or HF SafeTensors dir)",
    ))
}

struct Geometry {
    layers: usize,
    hidden: usize,
    vocab: usize,
    qh: usize,
    kvh: usize,
    hd: usize,
    experts: usize,
    top_k: usize,
    ctx: usize,
    mla_lora: Option<usize>,
    mla_rope: Option<usize>,
    tie_word_embeddings: Option<bool>,
    first_k_dense_replace: usize,
    moe_latent_size: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn build_report(
    path: &Path,
    format: &str,
    arch_raw: String,
    family: SupportedModelFamily,
    raw_readiness: ArtifactReadiness,
    g: Geometry,
    hybrid_pat: Option<&str>,
    total_weight_bytes: u64,
    mut warnings: Vec<String>,
    tensors: &[PreflightTensorInfo],
    gguf_reader: Option<&ShardedGgufReader>,
    payload_bounds_ok: bool,
    is_gguf: bool,
) -> FamilyAutoAdaptReport {
    let spec = family.spec();
    let preflight = validate_family_preflight(&PreflightContext {
        family,
        is_gguf,
        num_layers: g.layers,
        hidden_size: g.hidden,
        vocab_size: g.vocab,
        num_q_heads: g.qh,
        num_kv_heads: g.kvh,
        head_dim: g.hd,
        num_experts: g.experts,
        experts_per_tok: g.top_k,
        hybrid_pattern: hybrid_pat,
        tie_word_embeddings: g.tie_word_embeddings,
        first_k_dense_replace: g.first_k_dense_replace,
        moe_latent_size: g.moe_latent_size,
        tensors,
        gguf_reader,
        payload_bounds_ok,
    });
    let kv_layers =
        effective_kv_layers(family, g.layers, preflight.detected_gqa_layers, hybrid_pat);
    let (fp16, q8, q4, yarn) = project_1m_kv(
        family,
        kv_layers,
        g.kvh.max(1),
        g.hd.max(1),
        g.mla_lora,
        g.mla_rope,
        g.ctx,
    );
    let (mode, tiers) = tier_recommendations(total_weight_bytes, fp16, q8, q4);
    warnings.extend(preflight.warnings);

    let directory_recognized = family != SupportedModelFamily::Unknown;
    let preflight_ok = raw_readiness != ArtifactReadiness::MetadataOnly
        && payload_bounds_ok
        && directory_recognized
        && g.layers > 0
        && g.hidden > 0
        && preflight.missing_tensors.is_empty();

    // TV-19: If ANY required tensor/layer/shape is missing or corrupt, readiness MUST NOT be
    // `Executable` or `TensorsBound`!
    let readiness = if preflight_ok {
        raw_readiness
    } else {
        ArtifactReadiness::MetadataOnly
    };
    if readiness == ArtifactReadiness::MetadataOnly {
        warnings.push(
            "metadata_only: incomplete or unbound required weight tensors; execution/profiling/surgery blocked"
                .into(),
        );
    }
    let tensors_bound = preflight_ok && readiness != ArtifactReadiness::MetadataOnly;
    let numerically_verified = tensors_bound && readiness == ArtifactReadiness::Validated;
    let operation_readiness = FamilyOperationReadiness {
        inspect: directory_recognized,
        infer: tensors_bound && readiness.is_executable(),
        profile: tensors_bound && family.is_moe() && g.experts > 0,
        surgery: tensors_bound && (spec.supports_expert_surgery || spec.supports_width_surgery),
    };

    FamilyAutoAdaptReport {
        input_path: path.to_string_lossy().into_owned(),
        format: format.into(),
        family,
        architecture_raw: arch_raw,
        readiness,
        directory_recognized,
        tensors_bound,
        operation_readiness,
        numerically_verified,
        spec,
        num_layers: g.layers,
        hidden_size: g.hidden,
        vocab_size: g.vocab,
        num_q_heads: g.qh,
        num_kv_heads: g.kvh,
        head_dim: g.hd,
        num_experts: g.experts,
        experts_per_tok: g.top_k,
        native_context_length: g.ctx,
        baseline_context_tokens: FAMILY_ADAPTER_BASELINE_CONTEXT_1M,
        kv_layers_effective: kv_layers,
        kv_bytes_at_1m_fp16: fp16,
        kv_bytes_at_1m_q8_0: q8,
        kv_bytes_at_1m_q4_0: q4,
        yarn_scale_factor_for_1m: yarn,
        total_weight_bytes,
        recommended_memory_mode: mode,
        tier_recommendations: tiers,
        preflight_ok,
        detected_router_layers: preflight.detected_router_layers,
        detected_expert_tensors: preflight.detected_expert_tensors,
        detected_shared_expert_layers: preflight.detected_shared_expert_layers,
        detected_tensor_count: tensors.len(),
        warnings,
        missing_tensors: preflight.missing_tensors,
    }
}

fn auto_adapt_gguf(path: &Path) -> CoreResult<FamilyAutoAdaptReport> {
    let inspect = inspect_artifact_strict(path)?;
    let open_path = resolve_sharded_gguf_path(path);
    let mut warnings = inspect.missing_reasons.clone();
    let (reader, payload_bounds_ok) = match ShardedGgufReader::open(&open_path) {
        Ok(r) => (r, true),
        Err(e) => {
            warnings.push(format!("gguf_payload_bounds_warning: {e}"));
            (ShardedGgufReader::open_header_only(&open_path)?, false)
        }
    };
    let meta = reader.metadata();
    let arch = match meta.get("general.architecture") {
        Some(GgufValue::Str(s)) => s.clone(),
        _ => "unknown".into(),
    };
    let tensor_names: Vec<&str> = reader.tensor_names().collect();
    let blocks = gguf_u(meta, &format!("{arch}.block_count"))
        .or(inspect.num_layers)
        .unwrap_or(0);
    let nextn = gguf_u(meta, &format!("{arch}.nextn_predict_layers")).unwrap_or(0);
    let layers = blocks.saturating_sub(nextn).max(usize::from(blocks > 0));
    let hidden = gguf_u(meta, &format!("{arch}.embedding_length"))
        .or(inspect.hidden_dim)
        .unwrap_or(0);
    let qh = gguf_u(meta, &format!("{arch}.attention.head_count")).unwrap_or(0);
    let kvh = gguf_u(meta, &format!("{arch}.attention.head_count_kv")).unwrap_or(qh);
    let hd = gguf_u(meta, &format!("{arch}.attention.key_length"))
        .filter(|&d| d > 0)
        .unwrap_or_else(|| {
            if qh > 0 && hidden > 0 {
                hidden / qh
            } else {
                128
            }
        });
    let experts = gguf_u(meta, &format!("{arch}.expert_count"))
        .filter(|&e| e > 0)
        .unwrap_or_else(|| {
            tensor_names
                .iter()
                .filter(|n| n.ends_with(".ffn_gate_inp.weight"))
                .find_map(|n| reader.tensor_info(n).and_then(|l| l.dims.last().copied()))
                .unwrap_or(0)
        });
    let top_k = gguf_u(meta, &format!("{arch}.expert_used_count"))
        .filter(|&k| k > 0)
        .unwrap_or(if experts > 0 { 2.min(experts) } else { 0 });
    let family = detect_family(&arch, "", &tensor_names, experts);
    let ctx = gguf_u(meta, &format!("{arch}.context_length"))
        .or(inspect.declared_context_len)
        .filter(|&c| c > 0)
        .unwrap_or(family.spec().default_native_context);
    let tie_word_embeddings = match meta
        .get(&format!("{arch}.tie_word_embeddings"))
        .or_else(|| meta.get("general.tie_word_embeddings"))
    {
        Some(GgufValue::Bool(b)) => Some(*b),
        _ => None,
    };
    let first_k_dense_replace =
        gguf_u(meta, &format!("{arch}.leading_dense_block_count")).unwrap_or(0);
    let hybrid_pat = match meta.get(&format!("{arch}.hybrid_override_pattern")) {
        Some(GgufValue::Str(s)) => Some(s.clone()),
        _ => None,
    };
    let tensors: Vec<PreflightTensorInfo> = inspect
        .tensors
        .iter()
        .map(|t| PreflightTensorInfo {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype_label: t.dtype_label.clone(),
            byte_len: t.byte_len,
        })
        .collect();
    let g = Geometry {
        layers,
        hidden,
        vocab: inspect.vocab_size.unwrap_or(0),
        qh,
        kvh,
        hd,
        experts,
        top_k,
        ctx,
        mla_lora: gguf_u(meta, &format!("{arch}.attention.kv_lora_rank")),
        mla_rope: gguf_u(meta, &format!("{arch}.rope.dimension_count")),
        tie_word_embeddings,
        first_k_dense_replace,
        moe_latent_size: gguf_u(meta, &format!("{arch}.moe_latent_size")),
    };
    let bytes: u64 = inspect.shards.iter().map(|s| s.byte_len).sum();
    Ok(build_report(
        path,
        "gguf",
        arch,
        family,
        inspect.readiness,
        g,
        hybrid_pat.as_deref(),
        bytes,
        warnings,
        &tensors,
        Some(&reader),
        payload_bounds_ok,
        true,
    ))
}

fn auto_adapt_hf_dir(dir: &Path) -> CoreResult<FamilyAutoAdaptReport> {
    let cfg_text = fs::read_to_string(dir.join("config.json"))
        .map_err(|e| CoreError::IoError(format!("read config.json: {e}")))?;
    let doc = parse_json_doc(&cfg_text)?;
    let inspect = inspect_artifact_strict(dir)?;
    let (llm, text) = (doc.get("llm_config"), doc.get("text_config"));
    let gs = |k: &str| {
        llm.and_then(|c| c.get(k))
            .or_else(|| text.and_then(|c| c.get(k)))
            .or_else(|| doc.get(k))
            .and_then(DocValue::as_str)
            .map(ToOwned::to_owned)
    };
    let gu = |k: &str| {
        llm.and_then(|c| c.get(k))
            .or_else(|| text.and_then(|c| c.get(k)))
            .or_else(|| doc.get(k))
            .and_then(DocValue::as_usize)
    };
    let gb = |k: &str| {
        llm.and_then(|c| c.get(k))
            .or_else(|| text.and_then(|c| c.get(k)))
            .or_else(|| doc.get(k))
            .and_then(DocValue::as_bool)
    };
    let mt = gs("model_type").unwrap_or_else(|| "unknown".into());
    let arch_hint = doc
        .get("architectures")
        .and_then(DocValue::as_array)
        .and_then(|a| a.first())
        .and_then(DocValue::as_str)
        .unwrap_or("")
        .to_string();
    let hybrid_pat = gs("hybrid_override_pattern");
    let layers = gu("num_hidden_layers")
        .or_else(|| gu("n_layer"))
        .or(inspect.num_layers)
        .unwrap_or(0);
    let hidden = gu("hidden_size")
        .or_else(|| gu("d_model"))
        .or(inspect.hidden_dim)
        .unwrap_or(0);
    let qh = gu("num_attention_heads")
        .or_else(|| gu("n_head"))
        .unwrap_or(0);
    let kvh = gu("num_key_value_heads").unwrap_or(qh);
    let hd = gu("head_dim").filter(|&d| d > 0).unwrap_or_else(|| {
        if qh > 0 && hidden > 0 {
            hidden / qh
        } else {
            128
        }
    });
    let experts = gu("n_routed_experts")
        .or_else(|| gu("num_local_experts"))
        .or_else(|| gu("num_experts"))
        .unwrap_or(0);
    let top_k = gu("num_experts_per_tok")
        .or_else(|| gu("num_experts_per_token"))
        .or_else(|| gu("top_k"))
        .unwrap_or(if experts > 0 { 2.min(experts) } else { 0 });
    let tensor_names: Vec<&str> = inspect.tensors.iter().map(|t| t.name.as_str()).collect();
    let mut family = detect_family(&arch_hint, &mt, &tensor_names, experts);
    if family == SupportedModelFamily::Unknown && hybrid_pat.is_some() {
        family = SupportedModelFamily::NemotronH;
    }
    let ctx = gu("max_position_embeddings")
        .or_else(|| gu("max_sequence_length"))
        .or_else(|| gu("context_length"))
        .or(inspect.declared_context_len)
        .filter(|&c| c > 0)
        .unwrap_or(family.spec().default_native_context);
    let tensors: Vec<PreflightTensorInfo> = inspect
        .tensors
        .iter()
        .map(|t| PreflightTensorInfo {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype_label: t.dtype_label.clone(),
            byte_len: t.byte_len,
        })
        .collect();
    let g = Geometry {
        layers,
        hidden,
        vocab: gu("vocab_size").or(inspect.vocab_size).unwrap_or(0),
        qh,
        kvh,
        hd,
        experts,
        top_k,
        ctx,
        mla_lora: gu("kv_lora_rank"),
        mla_rope: gu("qk_rope_head_dim"),
        tie_word_embeddings: gb("tie_word_embeddings"),
        first_k_dense_replace: gu("first_k_dense_replace").unwrap_or(0),
        moe_latent_size: gu("moe_latent_size"),
    };
    let bytes: u64 = inspect.shards.iter().map(|s| s.byte_len).sum();
    let arch_raw = if mt != "unknown" { mt } else { arch_hint };
    let payload_bounds_ok = inspect.missing_reasons.is_empty() && !inspect.shards.is_empty();
    Ok(build_report(
        dir,
        "safetensors_hf",
        arch_raw,
        family,
        inspect.readiness,
        g,
        hybrid_pat.as_deref(),
        bytes,
        inspect.missing_reasons,
        &tensors,
        None,
        payload_bounds_ok,
        false,
    ))
}

/// Auto-detects [`SupportedModelFamily`] from metadata strings, tensor names, and expert count.
#[must_use]
pub fn detect_family(
    arch_hint: &str,
    model_type_hint: &str,
    tensor_names: &[&str],
    expert_count: usize,
) -> SupportedModelFamily {
    let (a, mt) = (
        arch_hint.trim().to_ascii_lowercase(),
        model_type_hint.trim().to_ascii_lowercase(),
    );
    let has = |keys: &[&str]| keys.iter().any(|n| a.contains(n) || mt.contains(n));
    let any_t = |needles: &[&str]| {
        tensor_names
            .iter()
            .any(|t| needles.iter().any(|n| t.contains(n)))
    };

    if has(&["qwen4exp", "qwen4_moe", "qwen4_hybrid", "qwen4"]) {
        return SupportedModelFamily::Qwen4Exp;
    }
    if has(&["inkling2"]) {
        return SupportedModelFamily::Inkling2;
    }
    if has(&["nemotron", "comet"]) {
        return SupportedModelFamily::NemotronH;
    }
    if has(&["deepseek"]) {
        return SupportedModelFamily::DeepSeekV3;
    }
    if has(&["mixtral"]) {
        return SupportedModelFamily::Mixtral;
    }
    if has(&[
        "qwen3moe",
        "qwen3_moe",
        "qwen3_5_moe",
        "qwen3-moe",
        "qwen2_moe",
        "qwen2moe",
    ]) {
        return SupportedModelFamily::Qwen3MoE;
    }
    if has(&["gemma3", "gemma2", "gemma"]) {
        return SupportedModelFamily::Gemma3;
    }
    if has(&["mistral", "ministral"]) {
        return SupportedModelFamily::Mistral;
    }
    if has(&["qwen3"]) && (expert_count > 0 || any_t(&["experts", "_exps"])) {
        return SupportedModelFamily::Qwen3MoE;
    }
    if has(&["qwen2", "qwen3"]) {
        return SupportedModelFamily::Qwen2;
    }
    if has(&["llama"]) {
        return if any_t(&["block_sparse_moe"]) {
            SupportedModelFamily::Mixtral
        } else {
            SupportedModelFamily::Llama3
        };
    }
    if any_t(&["output_hc_norm", "hc_attn_norm"]) {
        return SupportedModelFamily::Qwen4Exp;
    }
    if any_t(&["fc1_latent_proj", "mixer.A_log"]) {
        return SupportedModelFamily::NemotronH;
    }
    if any_t(&["kv_a_proj_with_mqa", "attn_kv_a_mqa"]) {
        return SupportedModelFamily::DeepSeekV3;
    }
    if any_t(&["shortconv_q", "loop_gate"]) {
        return SupportedModelFamily::Inkling2;
    }
    if any_t(&["block_sparse_moe"]) {
        return SupportedModelFamily::Mixtral;
    }
    SupportedModelFamily::Unknown
}

fn effective_kv_layers(
    family: SupportedModelFamily,
    num_layers: usize,
    detected_gqa: usize,
    hybrid_pat: Option<&str>,
) -> usize {
    match family {
        SupportedModelFamily::NemotronH => {
            if let Some(n) = hybrid_pat
                .map(|p| p.chars().filter(|&c| c == '*' || c == 'A').count())
                .filter(|&n| n > 0)
            {
                return n;
            }
            if detected_gqa > 0 {
                detected_gqa
            } else {
                num_layers.div_ceil(4).max(usize::from(num_layers > 0))
            }
        }
        SupportedModelFamily::Qwen4Exp if detected_gqa > 0 && detected_gqa < num_layers => {
            detected_gqa
        }
        _ => num_layers,
    }
}

fn project_1m_kv(
    family: SupportedModelFamily,
    kv_layers: usize,
    kvh: usize,
    hd: usize,
    mla_lora: Option<usize>,
    mla_rope: Option<usize>,
    native_ctx: usize,
) -> (u64, u64, u64, f64) {
    let per_tok_layer: u128 = match family {
        SupportedModelFamily::DeepSeekV3 => {
            mla_lora.unwrap_or(512) as u128 + mla_rope.unwrap_or(64) as u128
        }
        _ => 2_u128 * (kvh as u128) * (hd as u128),
    };
    let total = (kv_layers as u128)
        .saturating_mul(per_tok_layer)
        .saturating_mul(FAMILY_ADAPTER_BASELINE_CONTEXT_1M as u128);
    let fp16 = u64::try_from(total.saturating_mul(2)).unwrap_or(u64::MAX);
    let q8 = u64::try_from(total.div_ceil(32).saturating_mul(34)).unwrap_or(u64::MAX);
    let q4 = u64::try_from(total.div_ceil(32).saturating_mul(18)).unwrap_or(u64::MAX);
    let yarn = (FAMILY_ADAPTER_BASELINE_CONTEXT_1M as f64 / native_ctx.max(1) as f64).max(1.0);
    (fp16, q8, q4, yarn)
}

fn tier_recommendations(
    weights: u64,
    fp16: u64,
    q8: u64,
    q4: u64,
) -> (RecommendedMemoryMode, Vec<MemoryTierRecommendation>) {
    const GIB: u64 = 1024 * 1024 * 1024;
    let mut tiers = Vec::with_capacity(3);
    let mut baseline = RecommendedMemoryMode::SsdKvStreaming;
    for tier_gib in [32_usize, 64, 128] {
        let budget = (tier_gib as u64).saturating_mul(GIB);
        let usable = budget.saturating_mul(80) / 100;
        let (tot_fp16, tot_q8, tot_q4) = (
            weights.saturating_add(fp16),
            weights.saturating_add(q8),
            weights.saturating_add(q4),
        );
        let mode = if tot_fp16 <= usable {
            RecommendedMemoryMode::FullResident
        } else if tot_q8 <= usable {
            RecommendedMemoryMode::KvQuantizedQ8
        } else if tot_q4 <= usable {
            RecommendedMemoryMode::KvQuantizedQ4
        } else {
            RecommendedMemoryMode::SsdKvStreaming
        };
        if tier_gib == 64 {
            baseline = mode;
        }
        tiers.push(MemoryTierRecommendation {
            tier_gib,
            budget_bytes: budget,
            recommended_memory_mode: mode,
            estimated_total_fp16_bytes: tot_fp16,
            estimated_total_q8_bytes: tot_q8,
            estimated_total_q4_bytes: tot_q4,
        });
    }
    (baseline, tiers)
}

fn has_ext_ci(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn dir_contains_gguf(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|ent| {
            let p = ent.path();
            p.is_file()
                && has_ext_ci(&p, "gguf")
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("mmproj"))
        })
}

fn gguf_val_u(v: &GgufValue) -> Option<usize> {
    match v {
        GgufValue::U8(n) => Some(usize::from(*n)),
        GgufValue::U16(n) => Some(usize::from(*n)),
        GgufValue::U32(n) => Some(*n as usize),
        GgufValue::I32(n) if *n >= 0 => Some(*n as usize),
        GgufValue::U64(n) => usize::try_from(*n).ok(),
        GgufValue::I64(n) if *n >= 0 => usize::try_from(*n).ok(),
        GgufValue::Array(arr) => arr.iter().filter_map(gguf_val_u).max(),
        _ => None,
    }
}

fn gguf_u(meta: &BTreeMap<String, GgufValue>, key: &str) -> Option<usize> {
    meta.get(key).and_then(gguf_val_u)
}
fn ds(s: &str) -> DocValue {
    DocValue::Str(s.into())
}
fn di(v: usize) -> DocValue {
    DocValue::Int(v as i64)
}
fn dsa(items: &[&str]) -> DocValue {
    DocValue::Array(items.iter().map(|&s| ds(s)).collect())
}
fn dsv(items: &[String]) -> DocValue {
    DocValue::Array(items.iter().map(|s| ds(s)).collect())
}

const GGUF_STD_ATTN: &[&str] = &[
    "blk.{l}.attn_q.weight",
    "blk.{l}.attn_k.weight",
    "blk.{l}.attn_v.weight",
    "blk.{l}.attn_output.weight",
];
const GGUF_QKNORM_ATTN: &[&str] = &[
    "blk.{l}.attn_q.weight",
    "blk.{l}.attn_k.weight",
    "blk.{l}.attn_v.weight",
    "blk.{l}.attn_output.weight",
    "blk.{l}.attn_q_norm.weight",
    "blk.{l}.attn_k_norm.weight",
];
const ST_STD_ATTN: &[&str] = &[
    "model.layers.{l}.self_attn.q_proj.weight",
    "model.layers.{l}.self_attn.k_proj.weight",
    "model.layers.{l}.self_attn.v_proj.weight",
    "model.layers.{l}.self_attn.o_proj.weight",
];
const ST_QKNORM_ATTN: &[&str] = &[
    "model.layers.{l}.self_attn.q_proj.weight",
    "model.layers.{l}.self_attn.k_proj.weight",
    "model.layers.{l}.self_attn.v_proj.weight",
    "model.layers.{l}.self_attn.o_proj.weight",
    "model.layers.{l}.self_attn.q_norm.weight",
    "model.layers.{l}.self_attn.k_norm.weight",
];
const GGUF_EXPS: &[&str] = &[
    "blk.{l}.ffn_gate_exps.weight",
    "blk.{l}.ffn_up_exps.weight",
    "blk.{l}.ffn_down_exps.weight",
];
const ST_EXPS: &[&str] = &[
    "model.layers.{l}.mlp.experts.{e}.gate_proj.weight",
    "model.layers.{l}.mlp.experts.{e}.up_proj.weight",
    "model.layers.{l}.mlp.experts.{e}.down_proj.weight",
];

const fn dense_spec(
    family: SupportedModelFamily,
    attention_kind: AttentionMechanism,
    ga: &'static [&'static str],
    sa: &'static [&'static str],
    ctx: usize,
) -> FamilyTensorSpec {
    FamilyTensorSpec {
        family,
        attention_kind,
        expert_layout: ExpertLayoutKind::Dense,
        gguf_embedding: "token_embd.weight",
        safetensors_embedding: "model.embed_tokens.weight",
        gguf_final_norm: "output_norm.weight",
        safetensors_final_norm: "model.norm.weight",
        gguf_attention_patterns: ga,
        safetensors_attention_patterns: sa,
        gguf_router_pattern: None,
        safetensors_router_pattern: None,
        gguf_routed_expert_patterns: &[],
        safetensors_routed_expert_patterns: &[],
        gguf_shared_expert_patterns: &[],
        safetensors_shared_expert_patterns: &[],
        gguf_lm_head: "output.weight",
        safetensors_lm_head: "lm_head.weight",
        supports_expert_surgery: false,
        supports_width_surgery: true,
        supports_1m_rope_yarn: true,
        default_native_context: ctx,
    }
}

#[allow(clippy::too_many_arguments)]
const fn moe_spec(
    family: SupportedModelFamily,
    attn: AttentionMechanism,
    layout: ExpertLayoutKind,
    ga: &'static [&'static str],
    sa: &'static [&'static str],
    st_router: &'static str,
    ge: &'static [&'static str],
    se: &'static [&'static str],
    gsh: &'static [&'static str],
    ssh: &'static [&'static str],
    ctx: usize,
) -> FamilyTensorSpec {
    let mut s = dense_spec(family, attn, ga, sa, ctx);
    s.expert_layout = layout;
    s.gguf_router_pattern = Some("blk.{l}.ffn_gate_inp.weight");
    s.safetensors_router_pattern = Some(st_router);
    s.gguf_routed_expert_patterns = ge;
    s.safetensors_routed_expert_patterns = se;
    s.gguf_shared_expert_patterns = gsh;
    s.safetensors_shared_expert_patterns = ssh;
    s.supports_expert_surgery = true;
    s
}

const fn spec_for_family(family: SupportedModelFamily) -> FamilyTensorSpec {
    match family {
        SupportedModelFamily::Qwen4Exp => moe_spec(
            family,
            AttentionMechanism::DeltaNetGqaHybrid,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            &[
                "blk.{l}.attn_qkv.weight",
                "blk.{l}.ssm_out.weight",
                "blk.{l}.attn_q.weight",
                "blk.{l}.attn_k.weight",
                "blk.{l}.attn_v.weight",
                "blk.{l}.attn_output.weight",
            ],
            &[
                "model.layers.{l}.linear_attn.in_proj_qkvz.weight",
                "model.layers.{l}.linear_attn.out_proj.weight",
                "model.layers.{l}.self_attn.q_proj.weight",
                "model.layers.{l}.self_attn.k_proj.weight",
                "model.layers.{l}.self_attn.v_proj.weight",
                "model.layers.{l}.self_attn.o_proj.weight",
            ],
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[
                "blk.{l}.ffn_gate_shexp.weight",
                "blk.{l}.ffn_up_shexp.weight",
                "blk.{l}.ffn_down_shexp.weight",
                "blk.{l}.ffn_gate_inp_shexp.weight",
            ],
            &[
                "model.layers.{l}.mlp.shared_expert.gate_proj.weight",
                "model.layers.{l}.mlp.shared_expert.up_proj.weight",
                "model.layers.{l}.mlp.shared_expert.down_proj.weight",
                "model.layers.{l}.mlp.shared_expert_gate.weight",
            ],
            262_144,
        ),
        SupportedModelFamily::Qwen3MoE => moe_spec(
            family,
            AttentionMechanism::Gqa,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            GGUF_QKNORM_ATTN,
            ST_QKNORM_ATTN,
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[],
            &[],
            40_960,
        ),
        SupportedModelFamily::Qwen2 => dense_spec(
            family,
            AttentionMechanism::Gqa,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            131_072,
        ),
        SupportedModelFamily::Llama3 => dense_spec(
            family,
            AttentionMechanism::Gqa,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            131_072,
        ),
        SupportedModelFamily::DeepSeekV3 => moe_spec(
            family,
            AttentionMechanism::Mla,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            &[
                "blk.{l}.attn_q_a.weight",
                "blk.{l}.attn_q_b.weight",
                "blk.{l}.attn_kv_a_mqa.weight",
                "blk.{l}.attn_kv_b.weight",
                "blk.{l}.attn_output.weight",
            ],
            &[
                "model.layers.{l}.self_attn.q_a_proj.weight",
                "model.layers.{l}.self_attn.q_b_proj.weight",
                "model.layers.{l}.self_attn.kv_a_proj_with_mqa.weight",
                "model.layers.{l}.self_attn.kv_b_proj.weight",
                "model.layers.{l}.self_attn.o_proj.weight",
            ],
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[
                "blk.{l}.ffn_gate_shexp.weight",
                "blk.{l}.ffn_up_shexp.weight",
                "blk.{l}.ffn_down_shexp.weight",
            ],
            &[
                "model.layers.{l}.mlp.shared_experts.gate_proj.weight",
                "model.layers.{l}.mlp.shared_experts.up_proj.weight",
                "model.layers.{l}.mlp.shared_experts.down_proj.weight",
            ],
            163_840,
        ),
        SupportedModelFamily::Mixtral => moe_spec(
            family,
            AttentionMechanism::SlidingWindowGqa,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            "model.layers.{l}.block_sparse_moe.gate.weight",
            GGUF_EXPS,
            &[
                "model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight",
                "model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight",
                "model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight",
            ],
            &[],
            &[],
            32_768,
        ),
        SupportedModelFamily::Gemma3 => dense_spec(
            family,
            AttentionMechanism::InterleavedLocalGlobalGqa,
            GGUF_QKNORM_ATTN,
            ST_QKNORM_ATTN,
            131_072,
        ),
        SupportedModelFamily::Mistral => dense_spec(
            family,
            AttentionMechanism::SlidingWindowGqa,
            GGUF_STD_ATTN,
            ST_STD_ATTN,
            32_768,
        ),
        SupportedModelFamily::Inkling2 => moe_spec(
            family,
            AttentionMechanism::SwaShortConvLoop,
            ExpertLayoutKind::Stacked3DOrPerExpert,
            &[
                "blk.{l}.attn_q.weight",
                "blk.{l}.attn_k.weight",
                "blk.{l}.attn_v.weight",
                "blk.{l}.attn_output.weight",
                "blk.{l}.shortconv_q.weight",
            ],
            ST_STD_ATTN,
            "model.layers.{l}.mlp.gate.weight",
            GGUF_EXPS,
            ST_EXPS,
            &[
                "blk.{l}.ffn_gate_shexp.weight",
                "blk.{l}.ffn_up_shexp.weight",
                "blk.{l}.ffn_down_shexp.weight",
            ],
            &[],
            131_072,
        ),
        SupportedModelFamily::NemotronH => {
            let mut s = moe_spec(
                family,
                AttentionMechanism::Mamba2GqaHybrid,
                ExpertLayoutKind::LatentRelu2PerExpert,
                &[
                    "blk.{l}.ssm_in.weight",
                    "blk.{l}.ssm_out.weight",
                    "blk.{l}.attn_q.weight",
                    "blk.{l}.attn_k.weight",
                    "blk.{l}.attn_v.weight",
                    "blk.{l}.attn_output.weight",
                ],
                &[
                    "backbone.layers.{l}.mixer.in_proj.weight",
                    "backbone.layers.{l}.mixer.A_log",
                    "backbone.layers.{l}.mixer.q_proj.weight",
                    "backbone.layers.{l}.mixer.k_proj.weight",
                    "backbone.layers.{l}.mixer.v_proj.weight",
                    "backbone.layers.{l}.mixer.o_proj.weight",
                ],
                "backbone.layers.{l}.mixer.gate.weight",
                &["blk.{l}.ffn_up_exps.weight", "blk.{l}.ffn_down_exps.weight"],
                &[
                    "backbone.layers.{l}.mixer.fc1_latent_proj.weight",
                    "backbone.layers.{l}.mixer.experts.{e}.up_proj.weight",
                    "backbone.layers.{l}.mixer.experts.{e}.down_proj.weight",
                    "backbone.layers.{l}.mixer.fc2_latent_proj.weight",
                ],
                &[
                    "blk.{l}.ffn_up_shexp.weight",
                    "blk.{l}.ffn_down_shexp.weight",
                ],
                &[
                    "backbone.layers.{l}.mixer.shared_experts.up_proj.weight",
                    "backbone.layers.{l}.mixer.shared_experts.down_proj.weight",
                ],
                1_048_576,
            );
            s.safetensors_embedding = "backbone.embeddings.weight";
            s.safetensors_final_norm = "backbone.norm_f.weight";
            s
        }
        SupportedModelFamily::Unknown => {
            let mut s = dense_spec(family, AttentionMechanism::Unknown, &[], &[], 4096);
            s.expert_layout = ExpertLayoutKind::Unknown;
            s.supports_width_surgery = false;
            s.supports_1m_rope_yarn = false;
            s
        }
    }
}

#[cfg(test)]
#[path = "family_auto_adapter_tests.rs"]
mod tests;
