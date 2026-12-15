//! `tensvode-model-config` — Model architecture hyperparameters, HuggingFace `config.json` parser,
//! open-source security small-model & hybrid MoE presets (`Qwen2.5`, `Qwen4-35B-A3B`, `Llama-3.2`,
//! `ModernBERT`, `tv-micro-sec-hybrid`), fixed `ParamId` registry, and 3D-parallel orthogonal
//! `shard_groups` tags.

pub mod loop_models;

use serde::Deserialize;
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;

/// Orthogonal parallel axes bitflags for L2 gradient norm single-counting.
pub const AXIS_NONE_REPLICATED: u8 = 0;
pub const AXIS_DP_ZERO_SHARDED: u8 = 1 << 0;
pub const AXIS_TP_SHARDED: u8 = 1 << 1;
pub const AXIS_CP_SHARDED: u8 = 1 << 2; // Parameters are replicated across CP; only tokens are sharded!

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamMeta {
    pub id: ParamId,
    pub name: String,
    pub shape: Vec<usize>,
    pub shard_groups: u8,
    pub weight_decay: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeHybridSpec {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub shared_expert_intermediate_size: usize,
    pub partial_rotary_factor: f32,
    pub mtp_num_hidden_layers: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
}

impl MoeHybridSpec {
    /// Canonical MoE and hybrid-attention metadata for `Qwen4-35B-A3B`.
    #[must_use]
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            num_experts: 256,
            num_experts_per_tok: 8,
            shared_expert_intermediate_size: 512,
            partial_rotary_factor: 0.25,
            mtp_num_hidden_layers: 1,
            hc_count: 4,
            ple_embed_dim: 2048,
        }
    }

    /// Canonical sparse MoE metadata for `Qwen3-30B-A3B` (`128` experts, top-8, no shared expert).
    #[must_use]
    pub const fn qwen3_30b_a3b() -> Self {
        Self {
            num_experts: 128,
            num_experts_per_tok: 8,
            shared_expert_intermediate_size: 0,
            partial_rotary_factor: 1.0,
            mtp_num_hidden_layers: 0,
            hc_count: 1,
            ple_embed_dim: 0,
        }
    }
}

/// DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) and sparse MoE specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlaSpec {
    pub kv_lora_rank: usize,
    pub q_lora_rank: Option<usize>,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    pub first_k_dense_replace: usize,
}

impl MlaSpec {
    /// Canonical DeepSeek-V3 (`671B` total / `37B` active) MLA + MoE specification.
    #[must_use]
    pub const fn deepseek_v3() -> Self {
        Self {
            kv_lora_rank: 512,
            q_lora_rank: Some(1536),
            qk_rope_head_dim: 64,
            qk_nope_head_dim: 128,
            v_head_dim: 128,
            n_routed_experts: 256,
            n_shared_experts: 1,
            num_experts_per_tok: 8,
            routed_scaling_factor: 2.5,
            first_k_dense_replace: 3,
        }
    }

    /// Total compressed KV latent scalars stored per token (`kv_lora_rank + qk_rope_head_dim`).
    #[must_use]
    pub const fn kv_latent_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }
}

#[derive(Deserialize)]
struct RawRopeParametersJson {
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

#[derive(Deserialize)]
struct RawHfTextConfigJson {
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default)]
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    max_position_embeddings: Option<u32>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParametersJson>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    n_shared_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    routed_scaling_factor: Option<f32>,
    #[serde(default)]
    first_k_dense_replace: Option<usize>,
    #[serde(default)]
    kv_lora_rank: Option<usize>,
    #[serde(default)]
    q_lora_rank: Option<usize>,
    #[serde(default)]
    qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    v_head_dim: Option<usize>,
    #[serde(default)]
    mtp_num_hidden_layers: Option<usize>,
    #[serde(default)]
    hc_count: Option<usize>,
    #[serde(default)]
    ple_embed_dim: Option<usize>,
    #[serde(default)]
    num_labels: Option<usize>,
}

#[derive(Deserialize)]
struct RawHfModelConfigJson {
    #[serde(default)]
    text_config: Option<RawHfTextConfigJson>,
    #[serde(flatten)]
    top: RawHfTextConfigJson,
}

const fn default_max_pos() -> u32 {
    8192
}
const fn default_rms_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f32 {
    10_000.0
}
const fn default_num_labels() -> usize {
    4
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub arch_id: String,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub num_gqa_layers: usize,
    pub num_recurrent_layers: usize,
    /// Per-GQA-layer optional sliding window (`TV-05`: `Some(w)` for `sliding_attention`, `None` for full).
    pub layer_sliding_windows: Vec<Option<usize>>,
    pub max_context_window: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub num_classes: usize,
    pub num_sequence_tags: usize,
    pub embedding_space_id: String,
    pub dtype: DType,
}

impl ModelConfig {
    /// Frozen Tier-0 (`tv-micro-sec-hybrid`) golden fixture configuration
    #[must_use]
    pub fn tier0_micro_sec_hybrid() -> Self {
        Self {
            arch_id: "tv-micro-sec-hybrid".to_string(),
            vocab_size: 1024,
            hidden_dim: 128,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            ffn_dim: 256,
            num_gqa_layers: 2,
            num_recurrent_layers: 1,
            layer_sliding_windows: vec![None; 2],
            max_context_window: 512,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            num_classes: 4,
            num_sequence_tags: 5,
            embedding_space_id: "tv-sec-emb-v1".to_string(),
            dtype: DType::FP32,
        }
    }

    /// Open-source Qwen2.5-0.5B security fine-tune preset (`GQA 14Q/2KV`, `SwiGLU`, `RoPE 1e6`).
    #[must_use]
    pub fn qwen2_5_sec_0_5b() -> Self {
        Self {
            arch_id: "qwen2.5-sec-0.5b".to_string(),
            vocab_size: 151_936,
            hidden_dim: 896,
            num_q_heads: 14,
            num_kv_heads: 2,
            head_dim: 64,
            ffn_dim: 4864,
            num_gqa_layers: 24,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 24],
            max_context_window: 32_768,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            num_classes: 8,
            num_sequence_tags: 9,
            embedding_space_id: "tv-qwen25-sec-emb-v1".to_string(),
            dtype: DType::BF16,
        }
    }

    /// Open-source Qwen2.5-1.5B security fine-tune preset (`GQA 12Q/2KV`, `head_dim=128`).
    #[must_use]
    pub fn qwen2_5_sec_1_5b() -> Self {
        Self {
            arch_id: "qwen2.5-sec-1.5b".to_string(),
            vocab_size: 151_936,
            hidden_dim: 1536,
            num_q_heads: 12,
            num_kv_heads: 2,
            head_dim: 128,
            ffn_dim: 8960,
            num_gqa_layers: 28,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 28],
            max_context_window: 32_768,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            num_classes: 8,
            num_sequence_tags: 9,
            embedding_space_id: "tv-qwen25-1p5b-sec-emb-v1".to_string(),
            dtype: DType::BF16,
        }
    }

    /// Open-source Llama-3.2-1B security fine-tune preset (`GQA 32Q/8KV`, `RoPE 5e5`).
    #[must_use]
    pub fn llama3_2_sec_1b() -> Self {
        Self {
            arch_id: "llama3.2-sec-1b".to_string(),
            vocab_size: 128_256,
            hidden_dim: 2048,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 64,
            ffn_dim: 8192,
            num_gqa_layers: 16,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 16],
            max_context_window: 131_072,
            rms_eps: 1e-5,
            rope_theta: 500_000.0,
            num_classes: 8,
            num_sequence_tags: 9,
            embedding_space_id: "tv-llama32-1b-sec-emb-v1".to_string(),
            dtype: DType::BF16,
        }
    }

    /// Open-source ModernBERT-Base bidirectional security encoder preset (`8192` window, fast classification/NER/embedding/rerank).
    #[must_use]
    pub fn modernbert_sec_base() -> Self {
        Self {
            arch_id: "modernbert-sec-base".to_string(),
            vocab_size: 50_368,
            hidden_dim: 768,
            num_q_heads: 12,
            num_kv_heads: 12,
            head_dim: 64,
            ffn_dim: 1152,
            num_gqa_layers: 22,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 22],
            max_context_window: 8192,
            rms_eps: 1e-5,
            rope_theta: 160_000.0,
            num_classes: 8,
            num_sequence_tags: 11,
            embedding_space_id: "tv-modernbert-sec-emb-v1".to_string(),
            dtype: DType::BF16,
        }
    }

    /// Open-source Qwen4-35B-A3B hybrid GQA + Gated DeltaNet MoE preset
    /// (`10` full GQA layers + `30` linear-attention layers, `16Q/2KV`, `head_dim=256`, `RoPE 1e7`).
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            arch_id: "qwen4-35b-a3b".to_string(),
            vocab_size: 248_320,
            hidden_dim: 2048,
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            ffn_dim: 512,
            num_gqa_layers: 10,
            num_recurrent_layers: 30,
            layer_sliding_windows: vec![None; 10],
            max_context_window: 262_144,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            num_classes: 8,
            num_sequence_tags: 9,
            embedding_space_id: "tv-qwen4-35b-a3b-emb-v1".to_string(),
            dtype: DType::BF16,
        }
    }

    /// Open-source Qwen3-30B-A3B sparse MoE preset (`48` layers, `32Q/4KV`, `128` experts top-8, `1M` baseline).
    #[must_use]
    pub fn qwen3_30b_a3b() -> Self {
        Self {
            arch_id: "qwen3-30b-a3b".to_string(),
            vocab_size: 151_936,
            hidden_dim: 2048,
            num_q_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            ffn_dim: 768,
            num_gqa_layers: 48,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 48],
            max_context_window: 1_048_576,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            num_classes: 8,
            num_sequence_tags: 9,
            embedding_space_id: "tv-qwen3-30b-a3b-emb-v1".to_string(),
            dtype: DType::BF16,
        }
    }

    /// Open-source DeepSeek-V3 (`671B` / `37B` active) MLA + sparse MoE preset (`61` layers, `128` heads, `kv_lora_rank=512`).
    #[must_use]
    pub fn deepseek_v3() -> Self {
        Self {
            arch_id: "deepseek-v3".to_string(),
            vocab_size: 129_280,
            hidden_dim: 7168,
            num_q_heads: 128,
            num_kv_heads: 128,
            head_dim: 192,
            ffn_dim: 2048,
            num_gqa_layers: 61,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 61],
            max_context_window: 1_048_576,
            rms_eps: 1e-6,
            rope_theta: 10_000.0,
            num_classes: 8,
            num_sequence_tags: 9,
            embedding_space_id: "tv-deepseek-v3-emb-v1".to_string(),
            dtype: DType::BF16,
        }
    }

    /// Returns canonical MoE/hybrid metadata if this configuration represents a known MoE architecture.
    #[must_use]
    pub fn moe_hybrid_spec(&self) -> Option<MoeHybridSpec> {
        match self.arch_id.as_str() {
            "qwen4-35b-a3b" => Some(MoeHybridSpec::qwen4_35b_a3b()),
            "qwen3-30b-a3b" => Some(MoeHybridSpec::qwen3_30b_a3b()),
            _ => None,
        }
    }

    /// Returns canonical MLA metadata if this configuration represents DeepSeek-V3.
    #[must_use]
    pub fn mla_spec(&self) -> Option<MlaSpec> {
        if self.arch_id == "deepseek-v3" {
            Some(MlaSpec::deepseek_v3())
        } else {
            None
        }
    }

    /// Parses a HuggingFace `config.json` (both flat `qwen2`/`llama`/`modernbert` and nested
    /// multimodal/text configs such as `qwen4_moe` with `text_config`) into a validated
    /// `ModelConfig` and optional `MoeHybridSpec`.
    pub fn from_hf_config_json_with_moe(
        json_bytes: &[u8],
    ) -> CoreResult<(Self, Option<MoeHybridSpec>)> {
        let raw: RawHfModelConfigJson = serde_json::from_slice(json_bytes)
            .map_err(|_| CoreError::Config("invalid HuggingFace config.json"))?;
        let src = raw.text_config.as_ref().unwrap_or(&raw.top);

        let vocab_size = src
            .vocab_size
            .ok_or(CoreError::Config("missing vocab_size in config.json"))?;
        let hidden_size = src
            .hidden_size
            .ok_or(CoreError::Config("missing hidden_size in config.json"))?;
        let num_attention_heads = src.num_attention_heads.ok_or(CoreError::Config(
            "missing num_attention_heads in config.json",
        ))?;
        if vocab_size == 0 || hidden_size == 0 || num_attention_heads == 0 {
            return Err(CoreError::Config(
                "config.json contains zero dimension hyperparameter",
            ));
        }

        let kv_heads = src.num_key_value_heads.unwrap_or(num_attention_heads);
        if kv_heads == 0 || num_attention_heads % kv_heads != 0 {
            return Err(CoreError::Config(
                "num_attention_heads must be divisible by num_key_value_heads",
            ));
        }

        let ffn_dim =
            src.moe_intermediate_size
                .or(src.intermediate_size)
                .ok_or(CoreError::Config(
                    "missing intermediate_size or moe_intermediate_size in config.json",
                ))?;
        let head_dim = src.head_dim.unwrap_or(hidden_size / num_attention_heads);

        let effective_model_type = if !raw.top.model_type.is_empty() {
            raw.top.model_type.as_str()
        } else {
            src.model_type.as_str()
        };

        // TV-05: Parse ordered `layer_types` exhaustively, verify declared layer count equals
        // constructed layer count, preserve sliding_window per layer, and explicitly reject
        // unknown or unsupported interleaved layer types instead of silently dropping layers!
        let (num_gqa_layers, num_recurrent_layers, layer_sliding_windows) = if let Some(
            layer_types,
        ) = &src.layer_types
        {
            if layer_types.is_empty() {
                let total = src.num_hidden_layers.ok_or(CoreError::Config(
                    "missing num_hidden_layers in config.json",
                ))?;
                (total, 0, vec![src.sliding_window; total])
            } else {
                if let Some(declared) = src.num_hidden_layers {
                    if declared != layer_types.len() {
                        return Err(CoreError::Config(
                            "config.json layer_types length does not match num_hidden_layers",
                        ));
                    }
                }
                let mut gqa_windows = Vec::new();
                let mut linear_cnt = 0_usize;
                let mut saw_linear = false;
                let is_dedicated_qwen4 =
                    matches!(effective_model_type, "qwen4_moe" | "qwen4_moe_text");
                for lt in layer_types {
                    match lt.as_str() {
                        "full_attention" => {
                            if saw_linear && !is_dedicated_qwen4 {
                                return Err(CoreError::Unsupported(
                                    "interleaved linear_attention before full_attention is unsupported on generic HF path",
                                ));
                            }
                            gqa_windows.push(None);
                        }
                        "sliding_attention" => {
                            if saw_linear && !is_dedicated_qwen4 {
                                return Err(CoreError::Unsupported(
                                    "interleaved linear_attention before sliding_attention is unsupported on generic HF path",
                                ));
                            }
                            let sw = src.sliding_window.filter(|&w| w > 0).ok_or(
                                    CoreError::Config(
                                        "sliding_attention layer requires sliding_window > 0 in config.json",
                                    ),
                                )?;
                            gqa_windows.push(Some(sw));
                        }
                        "linear_attention" => {
                            saw_linear = true;
                            linear_cnt += 1;
                        }
                        _ => {
                            return Err(CoreError::Unsupported(
                                "unsupported layer_type in config.json layer_types (refusing silent layer drop)",
                            ));
                        }
                    }
                }
                let gqa_cnt = gqa_windows.len();
                if gqa_cnt + linear_cnt != layer_types.len() {
                    return Err(CoreError::Config(
                        "constructed layer count does not match declared layer_types",
                    ));
                }
                (gqa_cnt, linear_cnt, gqa_windows)
            }
        } else {
            let total = src.num_hidden_layers.ok_or(CoreError::Config(
                "missing num_hidden_layers in config.json",
            ))?;
            (total, 0, vec![src.sliding_window; total])
        };

        let arch_id = match effective_model_type {
            "qwen4_moe" | "qwen4_moe_text" => "qwen4-35b-a3b".to_string(),
            "qwen3_moe" => "qwen3-30b-a3b".to_string(),
            "deepseek_v3" | "deepseek_v2" => "deepseek-v3".to_string(),
            "qwen2" => "qwen2.5-sec-0.5b".to_string(),
            "llama" => "llama3.2-sec-1b".to_string(),
            "modernbert" => "modernbert-sec-base".to_string(),
            other if !other.is_empty() => other.to_string(),
            _ => "tv-sec-transformer-pure".to_string(),
        };

        let rope_theta = src
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(src.rope_theta)
            .unwrap_or_else(default_rope_theta);
        let partial_rotary_factor = src
            .rope_parameters
            .as_ref()
            .and_then(|r| r.partial_rotary_factor)
            .or(src.partial_rotary_factor)
            .unwrap_or(1.0);

        let moe_spec = if src.num_experts.is_some()
            || src.n_routed_experts.is_some()
            || matches!(
                effective_model_type,
                "qwen4_moe" | "qwen4_moe_text" | "qwen3_moe" | "deepseek_v3" | "deepseek_v2"
            ) {
            Some(MoeHybridSpec {
                num_experts: src.num_experts.or(src.n_routed_experts).unwrap_or(256),
                num_experts_per_tok: src.num_experts_per_tok.unwrap_or(8),
                shared_expert_intermediate_size: src.shared_expert_intermediate_size.unwrap_or(
                    if effective_model_type == "qwen3_moe" {
                        0
                    } else {
                        ffn_dim
                    },
                ),
                partial_rotary_factor,
                mtp_num_hidden_layers: src.mtp_num_hidden_layers.unwrap_or(0),
                hc_count: src.hc_count.unwrap_or(1),
                ple_embed_dim: src.ple_embed_dim.unwrap_or(0),
            })
        } else {
            None
        };

        let cfg = Self {
            arch_id,
            vocab_size,
            hidden_dim: hidden_size,
            num_q_heads: num_attention_heads,
            num_kv_heads: kv_heads,
            head_dim,
            ffn_dim,
            num_gqa_layers,
            num_recurrent_layers,
            layer_sliding_windows,
            max_context_window: src.max_position_embeddings.unwrap_or_else(default_max_pos),
            rms_eps: src.rms_norm_eps.unwrap_or_else(default_rms_eps),
            rope_theta,
            num_classes: src.num_labels.unwrap_or_else(default_num_labels).max(2),
            num_sequence_tags: 9,
            embedding_space_id: "tv-hf-imported-emb-v1".to_string(),
            dtype: DType::BF16,
        };
        Ok((cfg, moe_spec))
    }

    /// Parses a HuggingFace `config.json` (`qwen2`, `qwen3_moe`, `qwen4_moe`, `deepseek_v3`,
    /// `llama`, `modernbert`) into a validated `ModelConfig`.
    pub fn from_hf_config_json(json_bytes: &[u8]) -> CoreResult<Self> {
        Self::from_hf_config_json_with_moe(json_bytes).map(|(cfg, _)| cfg)
    }

    /// Parses a HuggingFace `config.json` and extracts DeepSeek-V2/V3 MLA metadata if present.
    pub fn from_hf_config_json_with_mla(json_bytes: &[u8]) -> CoreResult<(Self, Option<MlaSpec>)> {
        let raw: RawHfModelConfigJson = serde_json::from_slice(json_bytes)
            .map_err(|_| CoreError::Config("invalid HuggingFace config.json"))?;
        let src = raw.text_config.as_ref().unwrap_or(&raw.top);
        let (cfg, _) = Self::from_hf_config_json_with_moe(json_bytes)?;
        let mla = if let Some(kv_lora_rank) = src.kv_lora_rank {
            let qk_rope_head_dim = src.qk_rope_head_dim.unwrap_or(64);
            let qk_nope_head_dim = src.qk_nope_head_dim.unwrap_or(128);
            let v_head_dim = src.v_head_dim.unwrap_or(128);
            if kv_lora_rank == 0
                || qk_rope_head_dim == 0
                || qk_nope_head_dim == 0
                || v_head_dim == 0
            {
                return Err(CoreError::Config("invalid zero MLA head/rank dimension"));
            }
            Some(MlaSpec {
                kv_lora_rank,
                q_lora_rank: src.q_lora_rank,
                qk_rope_head_dim,
                qk_nope_head_dim,
                v_head_dim,
                n_routed_experts: src.n_routed_experts.or(src.num_experts).unwrap_or(0),
                n_shared_experts: src.n_shared_experts.unwrap_or(0),
                num_experts_per_tok: src.num_experts_per_tok.unwrap_or(0),
                routed_scaling_factor: src.routed_scaling_factor.unwrap_or(1.0),
                first_k_dense_replace: src.first_k_dense_replace.unwrap_or(0),
            })
        } else {
            None
        };
        Ok((cfg, mla))
    }

    #[must_use]
    pub const fn has_recurrent_layers(&self) -> bool {
        self.num_recurrent_layers > 0
    }

    /// Enumerates fixed `ParamMeta` entries tagging TP-sharded linear weights (`AXIS_TP_SHARDED`)
    /// separately from TP-replicated `RMSNorm` weights (`AXIS_NONE_REPLICATED`)
    #[must_use]
    pub fn enumerate_param_metas(&self, zero2_dp_sharded: bool) -> Vec<ParamMeta> {
        let dp_flag = if zero2_dp_sharded {
            AXIS_DP_ZERO_SHARDED
        } else {
            AXIS_NONE_REPLICATED
        };
        let mut out = Vec::new();
        let mut next_id = 0_u32;
        let mut push_p = |name: String, shape: Vec<usize>, tp_sharded: bool, decay: bool| {
            let shard_groups = dp_flag | if tp_sharded { AXIS_TP_SHARDED } else { 0 };
            out.push(ParamMeta {
                id: ParamId(next_id),
                name,
                shape,
                shard_groups,
                weight_decay: decay,
            });
            next_id += 1;
        };

        push_p(
            "embed.tokens.weight".to_string(),
            vec![self.vocab_size, self.hidden_dim],
            true,
            true,
        );
        let q_out = self.num_q_heads * self.head_dim;
        let kv_out = self.num_kv_heads * self.head_dim;
        for l in 0..self.num_gqa_layers {
            push_p(
                format!("layers.{l}.attn.norm.weight"),
                vec![self.hidden_dim],
                false,
                false,
            );
            push_p(
                format!("layers.{l}.attn.q_proj.weight"),
                vec![q_out, self.hidden_dim],
                true,
                true,
            );
            push_p(
                format!("layers.{l}.attn.k_proj.weight"),
                vec![kv_out, self.hidden_dim],
                true,
                true,
            );
            push_p(
                format!("layers.{l}.attn.v_proj.weight"),
                vec![kv_out, self.hidden_dim],
                true,
                true,
            );
            push_p(
                format!("layers.{l}.attn.o_proj.weight"),
                vec![self.hidden_dim, q_out],
                true,
                true,
            );
            push_p(
                format!("layers.{l}.ffn.norm.weight"),
                vec![self.hidden_dim],
                false,
                false,
            );
            push_p(
                format!("layers.{l}.ffn.gate_proj.weight"),
                vec![self.ffn_dim, self.hidden_dim],
                true,
                true,
            );
            push_p(
                format!("layers.{l}.ffn.up_proj.weight"),
                vec![self.ffn_dim, self.hidden_dim],
                true,
                true,
            );
            push_p(
                format!("layers.{l}.ffn.down_proj.weight"),
                vec![self.hidden_dim, self.ffn_dim],
                true,
                true,
            );
        }
        push_p(
            "norm.final.weight".to_string(),
            vec![self.hidden_dim],
            false,
            false,
        );
        push_p(
            "head.lm.weight".to_string(),
            vec![self.vocab_size, self.hidden_dim],
            true,
            true,
        );
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_qwen2_and_modernbert_configs_and_tags_orthogonal_tp_shard_groups() {
        let qwen_json = br#"{
            "model_type": "qwen2",
            "vocab_size": 151936,
            "hidden_size": 896,
            "intermediate_size": 4864,
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }"#;
        let cfg = ModelConfig::from_hf_config_json(qwen_json).unwrap();
        assert_eq!(cfg.arch_id, "qwen2.5-sec-0.5b");
        assert_eq!(cfg.head_dim, 64);

        let metas = ModelConfig::tier0_micro_sec_hybrid().enumerate_param_metas(false);
        let norm_meta = metas
            .iter()
            .find(|m| m.name == "layers.0.attn.norm.weight")
            .unwrap();
        let q_meta = metas
            .iter()
            .find(|m| m.name == "layers.0.attn.q_proj.weight")
            .unwrap();
        assert_eq!(norm_meta.shard_groups & AXIS_TP_SHARDED, 0);
        assert_ne!(q_meta.shard_groups & AXIS_TP_SHARDED, 0);
    }

    #[test]
    fn parses_nested_qwen4_35b_a3b_text_config_and_matches_canonical_preset() {
        let mut layer_types = Vec::with_capacity(40);
        for _ in 0..10 {
            layer_types.push("\"linear_attention\"");
            layer_types.push("\"linear_attention\"");
            layer_types.push("\"linear_attention\"");
            layer_types.push("\"full_attention\"");
        }
        let layer_types_json = layer_types.join(",");
        let qwen4_json = format!(
            r#"{{
                "model_type": "qwen4_moe",
                "text_config": {{
                    "model_type": "qwen4_moe_text",
                    "vocab_size": 248320,
                    "hidden_size": 2048,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "num_hidden_layers": 40,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "max_position_embeddings": 1048576,
                    "rms_norm_eps": 1e-6,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "mtp_num_hidden_layers": 1,
                    "hc_count": 4,
                    "ple_embed_dim": 2048,
                    "rope_parameters": {{
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.25
                    }},
                    "layer_types": [{layer_types_json}]
                }}
            }}"#
        );

        let (cfg, moe) = ModelConfig::from_hf_config_json_with_moe(qwen4_json.as_bytes()).unwrap();
        assert_eq!(cfg.arch_id, "qwen4-35b-a3b");
        assert_eq!(cfg.num_gqa_layers, 10);
        assert_eq!(cfg.num_recurrent_layers, 30);
        assert!(cfg.has_recurrent_layers());
        assert_eq!(cfg.hidden_dim, 2048);
        assert_eq!(cfg.num_q_heads, 16);
        assert_eq!(cfg.num_kv_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.ffn_dim, 512);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.max_context_window, 1_048_576);
        assert!((cfg.rms_eps - 1e-6).abs() < 1e-12);
        assert!((cfg.rope_theta - 10_000_000.0).abs() < 1.0);

        let moe = moe.unwrap();
        assert_eq!(moe, MoeHybridSpec::qwen4_35b_a3b());
        assert_eq!(moe.num_experts, 256);
        assert_eq!(moe.num_experts_per_tok, 8);
        assert_eq!(moe.shared_expert_intermediate_size, 512);
        assert!((moe.partial_rotary_factor - 0.25).abs() < 1e-6);
        assert_eq!(moe.mtp_num_hidden_layers, 1);
        assert_eq!(moe.hc_count, 4);
        assert_eq!(moe.ple_embed_dim, 2048);

        let preset = ModelConfig::qwen4_35b_a3b();
        assert_eq!(preset.arch_id, "qwen4-35b-a3b");
        assert_eq!(preset.num_gqa_layers, 10);
        assert_eq!(preset.num_recurrent_layers, 30);
        assert_eq!(preset.max_context_window, 262_144);
        assert_eq!(
            preset.moe_hybrid_spec(),
            Some(MoeHybridSpec::qwen4_35b_a3b())
        );
    }

    #[test]
    fn parses_deepseek_v3_mla_and_qwen3_moe_configs() {
        let ds_json = br#"{
            "model_type": "deepseek_v3",
            "vocab_size": 129280,
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 61,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128,
            "v_head_dim": 128,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "routed_scaling_factor": 2.5,
            "first_k_dense_replace": 3,
            "max_position_embeddings": 163840,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0
        }"#;
        let (ds_cfg, mla) = ModelConfig::from_hf_config_json_with_mla(ds_json).unwrap();
        assert_eq!(ds_cfg.arch_id, "deepseek-v3");
        let mla = mla.unwrap();
        assert_eq!(mla, MlaSpec::deepseek_v3());
        assert_eq!(mla.kv_latent_dim(), 576);
        assert_eq!(
            ModelConfig::deepseek_v3().mla_spec(),
            Some(MlaSpec::deepseek_v3())
        );

        let q3_json = br#"{
            "model_type": "qwen3_moe",
            "vocab_size": 151936,
            "hidden_size": 2048,
            "moe_intermediate_size": 768,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "max_position_embeddings": 1048576
        }"#;
        let (q3_cfg, q3_moe) = ModelConfig::from_hf_config_json_with_moe(q3_json).unwrap();
        assert_eq!(q3_cfg.arch_id, "qwen3-30b-a3b");
        assert_eq!(q3_moe.unwrap(), MoeHybridSpec::qwen3_30b_a3b());
        assert_eq!(ModelConfig::qwen3_30b_a3b().max_context_window, 1_048_576);
    }
}
