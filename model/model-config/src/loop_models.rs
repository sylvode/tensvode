//! Looped Transformer and multi-architecture HuggingFace/GGUF model configurations.
//!
//! Provides unified family classification and exact HuggingFace `config.json` parsers,
//! execution schedules, and VRAM estimators for `SenseNova-Loop-9B`, `Inkling-2-Mini`,
//! and `TML-d24-varloop-research`.

use serde::Deserialize;
use serde_json::Value;
use tensvode_core_error::{CoreError, CoreResult};

/// Unified model family taxonomy for HuggingFace `config.json` and GGUF classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GenericModelFamily {
    Qwen2,
    Qwen3,
    Qwen3MoE,
    Qwen4Exp,
    Llama,
    Gemma3,
    Mistral,
    SenseNovaLoop,
    Inkling2Loop,
    Inkling2VarLoop,
}

impl GenericModelFamily {
    /// Returns the canonical lowercase identifier for this model family.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3MoE => "qwen3_moe",
            Self::Qwen4Exp => "qwen4exp",
            Self::Llama => "llama",
            Self::Gemma3 => "gemma3",
            Self::Mistral => "mistral",
            Self::SenseNovaLoop => "sensenova_loop",
            Self::Inkling2Loop => "inkling2_loop",
            Self::Inkling2VarLoop => "inkling2_varloop",
        }
    }

    /// Returns true when the family executes a looped core schedule over shared physical weights.
    #[must_use]
    pub const fn is_looped(self) -> bool {
        matches!(
            self,
            Self::SenseNovaLoop | Self::Inkling2Loop | Self::Inkling2VarLoop
        )
    }

    /// Classifies a GGUF `general.architecture` string into a `GenericModelFamily`.
    #[must_use]
    pub fn from_gguf_arch(arch: &str) -> Option<Self> {
        match arch.trim().to_ascii_lowercase().as_str() {
            "qwen2" | "qwen2.5" | "qwen2_vl" => Some(Self::Qwen2),
            "qwen3" | "qwen3_5" | "qwen3_5_text" => Some(Self::Qwen3),
            "qwen3moe" | "qwen3_moe" | "qwen3_5_moe" => Some(Self::Qwen3MoE),
            "qwen4exp" | "qwen4" | "qwen4_moe" => Some(Self::Qwen4Exp),
            "llama" | "llama3" | "llama4" => Some(Self::Llama),
            "gemma3" | "gemma3_text" => Some(Self::Gemma3),
            "mistral" | "mistral3" | "mixtral" => Some(Self::Mistral),
            "sensenova_loop" | "sensenova-loop" => Some(Self::SenseNovaLoop),
            "inkling2" | "inkling2_loop" | "inkling-2-mini" => Some(Self::Inkling2Loop),
            "inkling2_varloop" | "tml_d24_varloop" | "varloop" => Some(Self::Inkling2VarLoop),
            _ => None,
        }
    }

    /// Classifies a HuggingFace `config.json` string into a `GenericModelFamily`.
    pub fn from_hf_json(json_str: &str) -> CoreResult<Self> {
        let v: Value = serde_json::from_str(json_str)
            .map_err(|_| CoreError::Config("invalid HuggingFace config.json for family probe"))?;
        let mt = v
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let text = v.get("text_config");
        let text_mt = text
            .and_then(|t| t.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let archs: Vec<String> = v
            .get("architectures")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .collect()
            })
            .unwrap_or_default();

        if mt == "sensenova_loop"
            || archs.iter().any(|a| a.contains("sensenovaloop"))
            || (v.get("loop_settings").is_some() && v.get("mhc").is_some())
        {
            return Ok(Self::SenseNovaLoop);
        }

        let loop_cfg = v
            .get("loop_config")
            .or_else(|| text.and_then(|t| t.get("loop_config")));
        if mt.contains("inkling")
            || text_mt.contains("inkling")
            || archs
                .iter()
                .any(|a| a.contains("inkling") || a.contains("varloop"))
            || loop_cfg.is_some()
        {
            let is_varloop = loop_cfg
                .and_then(|lc| lc.get("is_varloop"))
                .and_then(Value::as_bool)
                .unwrap_or_else(|| {
                    mt.contains("varloop") || archs.iter().any(|a| a.contains("varloop"))
                });
            return Ok(if is_varloop {
                Self::Inkling2VarLoop
            } else {
                Self::Inkling2Loop
            });
        }

        let eff = if !mt.is_empty() {
            mt.as_str()
        } else {
            text_mt.as_str()
        };
        let has_experts = v.get("num_experts").and_then(Value::as_u64).unwrap_or(0) > 1
            || text
                .and_then(|t| t.get("num_experts"))
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 1;

        if eff.contains("qwen4") || text_mt.contains("qwen4") {
            return Ok(Self::Qwen4Exp);
        }
        if matches!(eff, "qwen3_moe" | "qwen3_5_moe")
            || matches!(text_mt.as_str(), "qwen3_moe" | "qwen3_5_moe")
            || ((eff.starts_with("qwen3") || text_mt.starts_with("qwen3")) && has_experts)
        {
            return Ok(Self::Qwen3MoE);
        }
        if eff.starts_with("qwen3") || text_mt.starts_with("qwen3") {
            return Ok(Self::Qwen3);
        }
        if eff.starts_with("qwen2") || text_mt.starts_with("qwen2") {
            return Ok(Self::Qwen2);
        }
        if eff.starts_with("gemma3") || text_mt.starts_with("gemma3") {
            return Ok(Self::Gemma3);
        }
        if eff.starts_with("mistral")
            || eff.starts_with("mixtral")
            || text_mt.starts_with("mistral")
        {
            return Ok(Self::Mistral);
        }
        if eff.starts_with("llama")
            || text_mt.starts_with("llama")
            || archs.iter().any(|a| a.contains("llama"))
        {
            return Ok(Self::Llama);
        }
        Err(CoreError::Unsupported(
            "unrecognized HuggingFace model family in config.json",
        ))
    }
}

/// Estimated GPU/unified memory footprint breakdown in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramFootprintEstimate {
    pub weight_bytes: u64,
    pub kv_cache_bytes: u64,
    pub recurrent_state_bytes: u64,
    pub activation_bytes: u64,
    pub total_bytes: u64,
}

/// Attention mechanism type for a physical layer in `SenseNova-Loop-9B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SenseNovaLayerKind {
    LinearAttention,
    FullAttention,
}

/// Loop execution schedule parameters for `SenseNova-Loop-9B`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct SenseNovaLoopSettings {
    pub start: usize,
    pub end: usize,
    pub eval_count: usize,
    pub counts: Vec<usize>,
}

impl Default for SenseNovaLoopSettings {
    fn default() -> Self {
        Self {
            start: 4,
            end: 28,
            eval_count: 2,
            counts: vec![2],
        }
    }
}

/// 2-stream Manifold-Constrained Hyper-Connections (mHC) parameters.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct SenseNovaMhcConfig {
    pub start: usize,
    pub end: usize,
    pub streams: usize,
    pub iterations: usize,
    pub pre_scale: f32,
    pub fixed_identity: bool,
}

impl Default for SenseNovaMhcConfig {
    fn default() -> Self {
        Self {
            start: 4,
            end: 28,
            streams: 2,
            iterations: 20,
            pre_scale: 1.0,
            fixed_identity: false,
        }
    }
}

/// Vision encoder parameters (`qwen3_5_vision`, 27 layers) for `SenseNova-Loop-9B`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct SenseNovaVisionConfig {
    pub model_type: String,
    #[serde(alias = "num_hidden_layers")]
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
}

impl Default for SenseNovaVisionConfig {
    fn default() -> Self {
        Self {
            model_type: "qwen3_5_vision".to_string(),
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            patch_size: 16,
            spatial_merge_size: 2,
            out_hidden_size: 4096,
        }
    }
}

/// Text backbone parameters (`qwen3_5_text`) for `SenseNova-Loop-9B`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct SenseNovaTextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub full_attention_interval: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub attn_output_gate: bool,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub mtp_num_hidden_layers: usize,
    #[serde(skip)]
    pub layer_types: Vec<SenseNovaLayerKind>,
}

impl Default for SenseNovaTextConfig {
    fn default() -> Self {
        Self {
            model_type: "qwen3_5_text".to_string(),
            hidden_size: 4096,
            intermediate_size: 12_288,
            num_hidden_layers: 32,
            full_attention_interval: 4,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            head_dim: 256,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            attn_output_gate: true,
            rms_norm_eps: 1e-6,
            vocab_size: 248_320,
            max_position_embeddings: 524_288,
            mtp_num_hidden_layers: 1,
            layer_types: build_sn_layer_types(32, 4, None),
        }
    }
}

/// Full configuration for `sensenova/SenseNova-Loop-9B`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct SenseNovaLoopConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub loop_settings: SenseNovaLoopSettings,
    pub mhc: SenseNovaMhcConfig,
    pub text_config: SenseNovaTextConfig,
    pub vision_config: Option<SenseNovaVisionConfig>,
}

impl Default for SenseNovaLoopConfig {
    fn default() -> Self {
        Self::sensenova_loop_9b()
    }
}

impl SenseNovaLoopConfig {
    /// Canonical `sensenova/SenseNova-Loop-9B` preset (32 physical -> 56 effective layers).
    #[must_use]
    pub fn sensenova_loop_9b() -> Self {
        Self {
            model_type: "sensenova_loop".to_string(),
            architectures: vec!["SenseNovaLoopForConditionalGeneration".to_string()],
            loop_settings: SenseNovaLoopSettings::default(),
            mhc: SenseNovaMhcConfig::default(),
            text_config: SenseNovaTextConfig::default(),
            vision_config: Some(SenseNovaVisionConfig::default()),
        }
    }

    /// Parses a HuggingFace `config.json` string into a validated `SenseNovaLoopConfig`.
    pub fn from_hf_json(json_str: &str) -> CoreResult<Self> {
        let raw_val: Value = serde_json::from_str(json_str)
            .map_err(|_| CoreError::Config("invalid SenseNova-Loop HuggingFace config.json"))?;
        let mut cfg: Self = serde_json::from_value(raw_val.clone())
            .map_err(|_| CoreError::Config("failed to deserialize SenseNovaLoopConfig"))?;

        if let Some(tc_val) = raw_val.get("text_config") {
            if let Some(rp) = tc_val.get("rope_parameters") {
                if tc_val.get("partial_rotary_factor").is_none() {
                    if let Some(f) = rp.get("partial_rotary_factor").and_then(Value::as_f64) {
                        cfg.text_config.partial_rotary_factor = f as f32;
                    }
                }
                if tc_val.get("rope_theta").is_none() {
                    if let Some(t) = rp.get("rope_theta").and_then(Value::as_f64) {
                        cfg.text_config.rope_theta = t as f32;
                    }
                }
            }
            if tc_val.get("linear_value_head_dim").is_none() {
                cfg.text_config.linear_value_head_dim = cfg.text_config.linear_key_head_dim;
            }
            let raw_types: Option<Vec<String>> = tc_val
                .get("layer_types")
                .and_then(|lt| serde_json::from_value(lt.clone()).ok());
            cfg.text_config.layer_types = build_sn_layer_types(
                cfg.text_config.num_hidden_layers,
                cfg.text_config.full_attention_interval,
                raw_types.as_deref(),
            );
        } else {
            cfg.text_config.layer_types = build_sn_layer_types(
                cfg.text_config.num_hidden_layers,
                cfg.text_config.full_attention_interval,
                None,
            );
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates structural invariants of the loop, mHC, and text configuration.
    pub fn validate(&self) -> CoreResult<()> {
        let n = self.text_config.num_hidden_layers;
        if n == 0 || self.text_config.hidden_size == 0 || self.text_config.vocab_size == 0 {
            return Err(CoreError::Config(
                "SenseNova-Loop requires non-zero dimensions",
            ));
        }
        if self.loop_settings.start > self.loop_settings.end || self.loop_settings.end > n {
            return Err(CoreError::Config(
                "SenseNova-Loop loop_settings out of bounds",
            ));
        }
        if self.loop_settings.eval_count == 0 {
            return Err(CoreError::Config("SenseNova-Loop eval_count must be >= 1"));
        }
        if self.mhc.streams == 0 || self.mhc.start > self.mhc.end || self.mhc.end > n {
            return Err(CoreError::Config(
                "SenseNova-Loop mhc configuration out of bounds",
            ));
        }
        if self.text_config.num_key_value_heads == 0
            || self.text_config.num_attention_heads == 0
            || self.text_config.num_attention_heads % self.text_config.num_key_value_heads != 0
        {
            return Err(CoreError::Config("SenseNova-Loop invalid GQA head counts"));
        }
        Ok(())
    }

    /// Returns the attention kind for a physical layer index.
    #[must_use]
    pub fn layer_kind(&self, physical_layer: usize) -> SenseNovaLayerKind {
        self.text_config
            .layer_types
            .get(physical_layer)
            .copied()
            .unwrap_or_else(|| {
                if (physical_layer + 1) % self.text_config.full_attention_interval.max(1) == 0 {
                    SenseNovaLayerKind::FullAttention
                } else {
                    SenseNovaLayerKind::LinearAttention
                }
            })
    }

    /// Returns the declared loop depth policy (`FixedDepth` vs `VarLoop`) for SenseNova-Loop.
    #[must_use]
    pub fn depth_policy(&self) -> LoopDepthPolicy {
        let mut allowed: Vec<usize> = self
            .loop_settings
            .counts
            .iter()
            .copied()
            .filter(|&c| c > 0)
            .collect();
        allowed.sort_unstable();
        allowed.dedup();
        if allowed.len() > 1 {
            LoopDepthPolicy::VarLoop {
                default_passes: self.loop_settings.eval_count,
                allowed_depths: allowed,
            }
        } else {
            LoopDepthPolicy::FixedDepth {
                declared_passes: self.loop_settings.eval_count,
            }
        }
    }

    /// Resolves and strictly validates the SenseNova-Loop execution schedule for `passes`.
    pub fn strict_execution_schedule(&self, passes: usize) -> CoreResult<LoopExecutionSchedule> {
        self.validate()?;
        if self.loop_settings.start == self.loop_settings.end {
            let policy = self.depth_policy();
            policy.validate_depth(passes)?;
            let visits = (0..self.text_config.num_hidden_layers)
                .map(|layer| LoopScheduleVisit {
                    visit_index: layer,
                    physical_layer: layer,
                    pass: 0,
                    depth_cfg: passes,
                    in_loop_core: false,
                })
                .collect();
            return Ok(LoopExecutionSchedule {
                policy,
                num_physical_layers: self.text_config.num_hidden_layers,
                core_start: self.loop_settings.start,
                core_end: self.loop_settings.end,
                depth_cfg: passes,
                visits,
            });
        }
        resolve_checked_schedule(
            self.text_config.num_hidden_layers,
            self.loop_settings.start,
            self.loop_settings.end,
            self.depth_policy(),
            passes,
        )
    }

    /// Resolves the checked execution schedule at the configured `eval_count`.
    pub fn resolve_checked_schedule(&self) -> CoreResult<LoopExecutionSchedule> {
        self.strict_execution_schedule(self.loop_settings.eval_count)
    }

    /// Builds the ordered `(physical_layer, pass_idx)` execution schedule (56 steps for 9B).
    /// Routes through checked schedule resolution with zero silent `passes.max(1)` clamping.
    #[must_use]
    pub fn execution_schedule(&self) -> Vec<(usize, usize)> {
        self.resolve_checked_schedule()
            .map(|sched| sched.physical_pass_pairs())
            .unwrap_or_default()
    }

    /// Estimates VRAM footprint (shared physical weights + per-slot KV and DeltaNet states).
    #[must_use]
    pub fn estimate_vram_bytes(
        &self,
        quant_bits_per_weight: f32,
        context_len: usize,
        kv_bytes_per_elem: usize,
    ) -> VramFootprintEstimate {
        let tc = &self.text_config;
        let h = tc.hidden_size as u64;
        let ff = tc.intermediate_size as u64;
        let embed_params = (tc.vocab_size as u64).saturating_mul(h).saturating_mul(2);
        let mut layer_params: u64 = 0;
        for layer in 0..tc.num_hidden_layers {
            let ffn_p = h.saturating_mul(ff).saturating_mul(3);
            let attn_p = match self.layer_kind(layer) {
                SenseNovaLayerKind::FullAttention => {
                    let q_dim = (tc.num_attention_heads * tc.head_dim) as u64;
                    let kv_dim = (tc.num_key_value_heads * tc.head_dim) as u64;
                    let g = if tc.attn_output_gate { 2 } else { 1 };
                    h.saturating_mul(q_dim * g + kv_dim * 2 + q_dim)
                }
                SenseNovaLayerKind::LinearAttention => {
                    let k_dim = (tc.linear_num_key_heads * tc.linear_key_head_dim) as u64;
                    let v_dim = (tc.linear_num_value_heads * tc.linear_value_head_dim) as u64;
                    h.saturating_mul(k_dim * 2 + v_dim * 3)
                }
            };
            layer_params = layer_params.saturating_add(ffn_p).saturating_add(attn_p);
        }
        let weight_bytes = ((embed_params.saturating_add(layer_params) as f64)
            * f64::from(quant_bits_per_weight)
            / 8.0) as u64;

        let schedule = self.execution_schedule();
        let full_slots = schedule
            .iter()
            .filter(|&&(l, _)| self.layer_kind(l) == SenseNovaLayerKind::FullAttention)
            .count() as u64;
        let linear_slots = (schedule.len() as u64).saturating_sub(full_slots);
        let kv_per_slot = (context_len as u64)
            .saturating_mul((2 * tc.num_key_value_heads * tc.head_dim * kv_bytes_per_elem) as u64);
        let kv_cache_bytes = full_slots.saturating_mul(kv_per_slot);

        let delta_s =
            (tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4)
                as u64;
        let conv_ch = (tc.linear_num_key_heads * tc.linear_key_head_dim * 2
            + tc.linear_num_value_heads * tc.linear_value_head_dim) as u64;
        let recurrent_state_bytes =
            linear_slots
                .saturating_mul(delta_s.saturating_add(
                    conv_ch.saturating_mul((tc.linear_conv_kernel_dim * 4) as u64),
                ));
        let activation_bytes = h.saturating_mul(self.mhc.streams as u64).saturating_mul(32);

        VramFootprintEstimate {
            weight_bytes,
            kv_cache_bytes,
            recurrent_state_bytes,
            activation_bytes,
            total_bytes: weight_bytes
                .saturating_add(kv_cache_bytes)
                .saturating_add(recurrent_state_bytes)
                .saturating_add(activation_bytes),
        }
    }
}

/// Loop core configuration for `Inkling-2-Mini` and `TML-d24-varloop-research`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct Inkling2LoopSettings {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

impl Default for Inkling2LoopSettings {
    fn default() -> Self {
        Self {
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
            is_varloop: false,
        }
    }
}

/// Block-8 Markov Multi-Token Prediction (MTP) configuration for Inkling-2.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct Inkling2MtpConfig {
    pub num_hidden_layers: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub target_layer_ids: Vec<usize>,
}

impl Default for Inkling2MtpConfig {
    fn default() -> Self {
        Self {
            num_hidden_layers: 3,
            block_size: 8,
            markov_rank: 256,
            target_layer_ids: vec![5, 23, 41, 48],
        }
    }
}

/// Vision encoder parameters (`inkling2_vision`, 23 layers).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct Inkling2VisionConfig {
    pub model_type: String,
    #[serde(alias = "depth")]
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
}

impl Default for Inkling2VisionConfig {
    fn default() -> Self {
        Self {
            model_type: "inkling2_vision".to_string(),
            num_hidden_layers: 23,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            patch_size: 14,
        }
    }
}

/// Full configuration for `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/TML-d24-varloop-research`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct Inkling2LoopConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub eos_token_id: usize,
    pub final_logit_softcapping: f32,
    pub loop_config: Inkling2LoopSettings,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub qk_l2_clip_threshold: f32,
    pub use_value_norm_no_gamma: bool,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub mtp_config: Option<Inkling2MtpConfig>,
    pub vision_config: Option<Inkling2VisionConfig>,
}

impl Default for Inkling2LoopConfig {
    fn default() -> Self {
        Self::inkling2_mini()
    }
}

impl Inkling2LoopConfig {
    /// Canonical `thinkingmachines/Inkling-2-Mini` preset (`is_varloop = false, num_passes = 3`).
    #[must_use]
    pub fn inkling2_mini() -> Self {
        Self::preset(false)
    }

    /// Canonical `thinkingmachines/TML-d24-varloop-research` preset (`is_varloop = true, num_passes = 1..5`).
    #[must_use]
    pub fn tml_d24_varloop_research() -> Self {
        Self::preset(true)
    }

    fn preset(is_varloop: bool) -> Self {
        Self {
            model_type: if is_varloop {
                "inkling2_varloop"
            } else {
                "inkling2"
            }
            .to_string(),
            architectures: vec!["Inkling2ForConditionalGeneration".to_string()],
            hidden_size: 2304,
            num_hidden_layers: 24,
            num_attention_heads: 18,
            num_key_value_heads: 6,
            head_dim: 128,
            vocab_size: 201_024,
            unpadded_vocab_size: 200_058,
            eos_token_id: 200_006,
            final_logit_softcapping: 30.0,
            loop_config: Inkling2LoopSettings {
                core_start: 6,
                core_end: 18,
                num_passes: 3,
                gate_rank: 64,
                is_varloop,
            },
            local_layer_ids: (0..24).filter(|i| (i + 1) % 6 != 0).collect(),
            sliding_window_size: 1024,
            sconv_kernel_size: 4,
            d_rel: 16,
            rel_extent: 1024,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            qk_l2_clip_threshold: 22.6274,
            use_value_norm_no_gamma: true,
            n_layers_per_attn_res_block: 6,
            attn_res_normalize_values: true,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            intermediate_size: 1152,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            mtp_config: Some(Inkling2MtpConfig::default()),
            vision_config: Some(Inkling2VisionConfig::default()),
        }
    }

    /// Parses a HuggingFace `config.json` string for `Inkling-2-Mini` or `TML-d24-varloop-research`.
    pub fn from_hf_json(json_str: &str) -> CoreResult<Self> {
        let mut raw: Value = serde_json::from_str(json_str)
            .map_err(|_| CoreError::Config("invalid Inkling-2 HuggingFace config.json"))?;
        if let Some(obj) = raw.as_object_mut() {
            if let Some(Value::Object(text_map)) = obj.remove("text_config") {
                for (k, v) in text_map {
                    obj.entry(k).or_insert(v);
                }
            }
        }
        let cfg: Self = serde_json::from_value(raw)
            .map_err(|_| CoreError::Config("failed to deserialize Inkling2LoopConfig"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates structural invariants of the Inkling-2 loop configuration.
    pub fn validate(&self) -> CoreResult<()> {
        if self.num_hidden_layers == 0 || self.hidden_size == 0 || self.vocab_size == 0 {
            return Err(CoreError::Config("Inkling-2 requires non-zero dimensions"));
        }
        if self.loop_config.core_start > self.loop_config.core_end
            || self.loop_config.core_end > self.num_hidden_layers
        {
            return Err(CoreError::Config(
                "Inkling-2 loop_config out of physical layer bounds",
            ));
        }
        if self.loop_config.num_passes == 0
            || self.n_routed_experts == 0
            || self.num_experts_per_tok == 0
        {
            return Err(CoreError::Config(
                "Inkling-2 requires non-zero passes and MoE experts",
            ));
        }
        Ok(())
    }

    /// Returns true if `physical_layer` uses Local Sliding-Window Attention (SWA); false for Global.
    #[must_use]
    pub fn is_local_layer(&self, physical_layer: usize) -> bool {
        self.local_layer_ids.contains(&physical_layer)
    }

    /// Returns the explicit depth policy distinguishing fixed-depth Inkling Mini from VarLoop.
    #[must_use]
    pub fn depth_policy(&self) -> LoopDepthPolicy {
        if self.loop_config.is_varloop {
            LoopDepthPolicy::VarLoop {
                default_passes: self.loop_config.num_passes,
                allowed_depths: vec![1, 2, 3, 4, 5],
            }
        } else {
            LoopDepthPolicy::FixedDepth {
                declared_passes: self.loop_config.num_passes,
            }
        }
    }

    /// Strictly validates and resolves a full [`LoopExecutionSchedule`] keyed by
    /// `(physical_layer, pass, state_kind, depth_cfg)` (`A1.09` / `C04` / `S11`).
    pub fn strict_execution_schedule(&self, passes: usize) -> CoreResult<LoopExecutionSchedule> {
        self.validate()?;
        resolve_checked_schedule(
            self.num_hidden_layers,
            self.loop_config.core_start,
            self.loop_config.core_end,
            self.depth_policy(),
            passes,
        )
    }

    /// Alias for [`Self::strict_execution_schedule`] resolving a checked schedule.
    pub fn resolve_checked_schedule(&self, passes: usize) -> CoreResult<LoopExecutionSchedule> {
        self.strict_execution_schedule(passes)
    }

    /// Resolves a checked schedule against an explicit legal depth list for VarLoop models
    /// (fixed-depth models still reject any depth != `loop_config.num_passes`).
    pub fn resolve_checked_schedule_with_allowed(
        &self,
        allowed_depths: &[usize],
        passes: usize,
    ) -> CoreResult<LoopExecutionSchedule> {
        self.validate()?;
        let policy = if self.loop_config.is_varloop {
            LoopDepthPolicy::VarLoop {
                default_passes: self.loop_config.num_passes,
                allowed_depths: allowed_depths.to_vec(),
            }
        } else {
            LoopDepthPolicy::FixedDepth {
                declared_passes: self.loop_config.num_passes,
            }
        };
        resolve_checked_schedule(
            self.num_hidden_layers,
            self.loop_config.core_start,
            self.loop_config.core_end,
            policy,
            passes,
        )
    }

    /// Checked execution schedule enforcing `is_varloop`, permitted depth set, non-empty core,
    /// and `checked_mul` overflow bounds (`F04` / `C04`).
    pub fn checked_execution_schedule(&self, passes: usize) -> CoreResult<Vec<(usize, usize)>> {
        self.strict_execution_schedule(passes)
            .map(|sched| sched.physical_pass_pairs())
    }

    /// Checked execution schedule enforcing `is_varloop`, permitted depth set, non-empty core,
    /// and `checked_mul` overflow bounds (`F04` / `C04`).
    pub fn checked_schedule(&self, passes: usize) -> CoreResult<Vec<(usize, usize)>> {
        self.checked_execution_schedule(passes)
    }

    /// Builds `(physical_layer, pass_idx)` steps: `24 + 12 * (passes - 1)` (24/36/48/60/72 for 1..5 passes).
    /// Consolidated onto the checked schedule path: rejects illegal depths (including `0` and
    /// fixed-depth overrides) instead of silently clamping via `passes.max(1)` (`C04`).
    #[must_use]
    pub fn execution_schedule(&self, passes: usize) -> Vec<(usize, usize)> {
        self.checked_execution_schedule(passes).unwrap_or_default()
    }

    /// Estimates VRAM footprint for the requested pass count and context length.
    #[must_use]
    pub fn estimate_vram_bytes(
        &self,
        passes: usize,
        quant_bits_per_weight: f32,
        context_len: usize,
        kv_bytes_per_elem: usize,
    ) -> VramFootprintEstimate {
        let h = self.hidden_size as u64;
        let embed_params = (self.vocab_size as u64).saturating_mul(h).saturating_mul(2);
        let q_dim = (self.num_attention_heads * self.head_dim) as u64;
        let kv_dim = (self.num_key_value_heads * self.head_dim) as u64;
        let attn_p = h.saturating_mul(q_dim * 2 + kv_dim * 2);
        let moe_p = (self.n_routed_experts as u64)
            .saturating_mul(h)
            .saturating_mul((self.intermediate_size * 3) as u64);
        let total_params = embed_params.saturating_add(
            (self.num_hidden_layers as u64).saturating_mul(attn_p.saturating_add(moe_p)),
        );
        let weight_bytes = ((total_params as f64) * f64::from(quant_bits_per_weight) / 8.0) as u64;

        let kv_per_tok = (2 * self.num_key_value_heads * self.head_dim * kv_bytes_per_elem) as u64;
        let sconv_per_slot = h.saturating_mul((self.sconv_kernel_size * 4) as u64);
        let mut kv_cache_bytes: u64 = 0;
        let mut recurrent_state_bytes: u64 = 0;
        for &(layer, _) in &self.execution_schedule(passes) {
            if self.is_local_layer(layer) {
                kv_cache_bytes = kv_cache_bytes.saturating_add(
                    (context_len.min(self.sliding_window_size) as u64).saturating_mul(kv_per_tok),
                );
                recurrent_state_bytes = recurrent_state_bytes.saturating_add(sconv_per_slot);
            } else {
                kv_cache_bytes =
                    kv_cache_bytes.saturating_add((context_len as u64).saturating_mul(kv_per_tok));
            }
        }
        let activation_bytes = h.saturating_mul(64);
        VramFootprintEstimate {
            weight_bytes,
            kv_cache_bytes,
            recurrent_state_bytes,
            activation_bytes,
            total_bytes: weight_bytes
                .saturating_add(kv_cache_bytes)
                .saturating_add(recurrent_state_bytes)
                .saturating_add(activation_bytes),
        }
    }
}

fn build_sn_layer_types(
    num_layers: usize,
    full_interval: usize,
    raw: Option<&[String]>,
) -> Vec<SenseNovaLayerKind> {
    if let Some(names) = raw {
        if names.len() == num_layers {
            return names
                .iter()
                .map(|s| {
                    if s.eq_ignore_ascii_case("full_attention") {
                        SenseNovaLayerKind::FullAttention
                    } else {
                        SenseNovaLayerKind::LinearAttention
                    }
                })
                .collect();
        }
    }
    let interval = full_interval.max(1);
    (0..num_layers)
        .map(|i| {
            if (i + 1) % interval == 0 {
                SenseNovaLayerKind::FullAttention
            } else {
                SenseNovaLayerKind::LinearAttention
            }
        })
        .collect()
}

/// Explicit depth policy separating fixed-depth models (e.g., Inkling-2-Mini) from
/// variable-depth models (e.g., TML-d24-varloop-research) (`A1.09` / `C04`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LoopDepthPolicy {
    /// Fixed depth: rejects any requested depth other than `declared_passes`.
    FixedDepth { declared_passes: usize },
    /// Variable depth: accepts only depths explicitly listed in `allowed_depths`.
    VarLoop {
        default_passes: usize,
        allowed_depths: Vec<usize>,
    },
}

impl LoopDepthPolicy {
    /// Returns true if this policy locks execution to a single fixed depth.
    #[must_use]
    pub const fn is_fixed(&self) -> bool {
        matches!(self, Self::FixedDepth { .. })
    }

    /// Returns the default/declared pass count for this policy.
    #[must_use]
    pub const fn default_passes(&self) -> usize {
        match self {
            Self::FixedDepth { declared_passes } => *declared_passes,
            Self::VarLoop { default_passes, .. } => *default_passes,
        }
    }

    /// Returns the explicit set of permitted loop depths.
    #[must_use]
    pub fn allowed_depths(&self) -> Vec<usize> {
        match self {
            Self::FixedDepth { declared_passes } => vec![*declared_passes],
            Self::VarLoop { allowed_depths, .. } => allowed_depths.clone(),
        }
    }

    /// Strictly validates `requested_passes` against this policy without silent clamping.
    pub fn validate_depth(&self, requested_passes: usize) -> CoreResult<()> {
        if requested_passes == 0 {
            return Err(CoreError::compose(
                tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                    "",
                    Some("loop_region".to_string()),
                    Some("passes".to_string()),
                    ">= 1",
                    "0",
                    "requested loop pass count must be >= 1",
                ),
            ));
        }
        match self {
            Self::FixedDepth { declared_passes } => {
                if *declared_passes == 0 || requested_passes != *declared_passes {
                    return Err(CoreError::compose(
                        tensvode_core_error::ComposeDiagnostic::new(
                            tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                            "",
                            Some("loop_region".to_string()),
                            Some("passes".to_string()),
                            format!("fixed metadata depth {declared_passes}"),
                            requested_passes.to_string(),
                            "fixed-depth models reject any depth different from declared passes",
                        ),
                    ));
                }
            }
            Self::VarLoop {
                default_passes,
                allowed_depths,
            } => {
                if allowed_depths.is_empty()
                    || allowed_depths.contains(&0)
                    || *default_passes == 0
                {
                    return Err(CoreError::compose(
                        tensvode_core_error::ComposeDiagnostic::new(
                            tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                            "",
                            Some("loop_region".to_string()),
                            Some("allowed_depths".to_string()),
                            "non-empty positive allowed depth list",
                            format!("{allowed_depths:?} (default={default_passes})"),
                            "varloop models must declare an explicit non-empty set of legal depths >= 1",
                        ),
                    ));
                }
                if !allowed_depths.contains(&requested_passes) {
                    return Err(CoreError::compose(
                        tensvode_core_error::ComposeDiagnostic::new(
                            tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                            "",
                            Some("loop_region".to_string()),
                            Some("passes".to_string()),
                            format!("one of {allowed_depths:?}"),
                            requested_passes.to_string(),
                            "choose a loop depth explicitly present in the model's legal depth set",
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Distinct per-visit runtime state slot kinds for looped Transformer layers (`A1.09` / `S11`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoopStateKind {
    KvCache,
    ShortConv,
    AttnResBlock,
    LoopMessage,
    LinearRecurrent,
}

/// Canonical state slot key preventing visit-index collisions across physical layers, loop passes,
/// state kinds, and active depth configurations (`S11`: depth-1 visit-18 layer 18 vs depth-2
/// visit-18 pass-2 layer 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LoopStateSlotKey {
    pub physical_layer: usize,
    pub pass: usize,
    pub state_kind: LoopStateKind,
    pub depth_cfg: usize,
}

impl LoopStateSlotKey {
    /// Rejects cross-layer, cross-pass, cross-kind, or cross-depth state slot aliasing (`S11`).
    pub fn assert_compatible(existing: Self, incoming: Self) -> CoreResult<()> {
        if existing != incoming {
            return Err(CoreError::compose(
                tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::StateIncompatible,
                    "",
                    Some(format!(
                        "layer.{}.pass.{}",
                        incoming.physical_layer, incoming.pass
                    )),
                    Some(format!("{:?}", incoming.state_kind)),
                    format!(
                        "(layer={}, pass={}, kind={:?}, depth={})",
                        existing.physical_layer,
                        existing.pass,
                        existing.state_kind,
                        existing.depth_cfg
                    ),
                    format!(
                        "(layer={}, pass={}, kind={:?}, depth={})",
                        incoming.physical_layer,
                        incoming.pass,
                        incoming.state_kind,
                        incoming.depth_cfg
                    ),
                    "key KV/recurrent state slots by (physical_layer, pass, state_kind, depth_cfg) and never reuse across layers or depths",
                ),
            ));
        }
        Ok(())
    }
}

/// One scheduled physical-layer visit inside a checked [`LoopExecutionSchedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoopScheduleVisit {
    pub visit_index: usize,
    pub physical_layer: usize,
    pub pass: usize,
    pub depth_cfg: usize,
    pub in_loop_core: bool,
}

impl LoopScheduleVisit {
    /// Returns the collision-free [`LoopStateSlotKey`] for this visit and state kind.
    #[must_use]
    pub const fn state_slot_key(self, state_kind: LoopStateKind) -> LoopStateSlotKey {
        LoopStateSlotKey {
            physical_layer: self.physical_layer,
            pass: self.pass,
            state_kind,
            depth_cfg: self.depth_cfg,
        }
    }
}

/// Validated looped execution schedule carrying explicit depth policy and collision-free
/// `(physical_layer, pass, state_kind, depth_cfg)` state slot bindings (`A1.09` / `C04` / `S11`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopExecutionSchedule {
    pub policy: LoopDepthPolicy,
    pub num_physical_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub depth_cfg: usize,
    pub visits: Vec<LoopScheduleVisit>,
}

impl LoopExecutionSchedule {
    /// Strictly validates bounds, depth policy, and arithmetic overflow before building the schedule.
    pub fn resolve_checked(
        num_layers: usize,
        core_start: usize,
        core_end: usize,
        policy: LoopDepthPolicy,
        requested_passes: usize,
    ) -> CoreResult<Self> {
        if num_layers == 0 || core_start >= core_end || core_end > num_layers {
            return Err(CoreError::compose(
                tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                    "",
                    Some("loop_region".to_string()),
                    Some("core_bounds".to_string()),
                    format!("0 <= start < end <= {num_layers}"),
                    format!("[{core_start}, {core_end}) of {num_layers}"),
                    "provide a non-empty loop core strictly inside physical layers",
                ),
            ));
        }
        policy.validate_depth(requested_passes)?;
        let core_len = core_end - core_start;
        let total_steps = core_len
            .checked_mul(requested_passes)
            .and_then(|v| v.checked_add(core_start))
            .and_then(|v| v.checked_add(num_layers - core_end))
            .ok_or_else(|| {
                CoreError::compose(tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                    "",
                    Some("loop_region".to_string()),
                    Some("effective_layers".to_string()),
                    "non-overflowing effective layer count",
                    format!("core_len={core_len} * passes={requested_passes}"),
                    "reduce requested_passes to avoid effective layer overflow",
                ))
            })?;

        let mut visits = Vec::with_capacity(total_steps);
        let mut visit_index = 0_usize;
        for layer in 0..core_start {
            visits.push(LoopScheduleVisit {
                visit_index,
                physical_layer: layer,
                pass: 0,
                depth_cfg: requested_passes,
                in_loop_core: false,
            });
            visit_index += 1;
        }
        for pass_idx in 0..requested_passes {
            for layer in core_start..core_end {
                visits.push(LoopScheduleVisit {
                    visit_index,
                    physical_layer: layer,
                    pass: pass_idx,
                    depth_cfg: requested_passes,
                    in_loop_core: true,
                });
                visit_index += 1;
            }
        }
        for layer in core_end..num_layers {
            visits.push(LoopScheduleVisit {
                visit_index,
                physical_layer: layer,
                pass: 0,
                depth_cfg: requested_passes,
                in_loop_core: false,
            });
            visit_index += 1;
        }
        Ok(Self {
            policy,
            num_physical_layers: num_layers,
            core_start,
            core_end,
            depth_cfg: requested_passes,
            visits,
        })
    }

    #[must_use]
    pub fn visit_count(&self) -> usize {
        self.visits.len()
    }

    #[must_use]
    pub fn physical_pass_pairs(&self) -> Vec<(usize, usize)> {
        self.visits
            .iter()
            .map(|v| (v.physical_layer, v.pass))
            .collect()
    }

    #[must_use]
    pub fn visit_at(&self, visit_index: usize) -> Option<&LoopScheduleVisit> {
        self.visits.get(visit_index)
    }

    /// Returns the state slot key for `visit_index`, rejecting out-of-bounds visit indices.
    pub fn state_slot_key(
        &self,
        visit_index: usize,
        state_kind: LoopStateKind,
    ) -> CoreResult<LoopStateSlotKey> {
        let visit = self.visits.get(visit_index).ok_or_else(|| {
            CoreError::compose(tensvode_core_error::ComposeDiagnostic::new(
                tensvode_core_error::ComposeErrorCode::StateIncompatible,
                "",
                Some("loop_schedule".to_string()),
                Some("visit_index".to_string()),
                format!("< {}", self.visits.len()),
                visit_index.to_string(),
                "index state slots using a valid visit index in the resolved schedule",
            ))
        })?;
        Ok(visit.state_slot_key(state_kind))
    }

    /// Returns the state slot key for `(physical_layer, pass)`, validating that the pair
    /// actually exists in this schedule.
    pub fn state_slot_key_for_layer_pass(
        &self,
        physical_layer: usize,
        pass: usize,
        state_kind: LoopStateKind,
    ) -> CoreResult<LoopStateSlotKey> {
        let visit = self
            .visits
            .iter()
            .find(|v| v.physical_layer == physical_layer && v.pass == pass)
            .ok_or_else(|| {
                CoreError::compose(tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::StateIncompatible,
                    "",
                    Some(format!("layer.{physical_layer}.pass.{pass}")),
                    Some(format!("{state_kind:?}")),
                    format!("scheduled (physical_layer, pass) at depth={}", self.depth_cfg),
                    format!("({physical_layer}, {pass}) not present in schedule"),
                    "bind state slots only for (physical_layer, pass) pairs present in the active schedule",
                ))
            })?;
        Ok(visit.state_slot_key(state_kind))
    }

    /// Enumerates all state slot keys for `state_kind` in scheduled visit order.
    #[must_use]
    pub fn state_slot_keys(&self, state_kind: LoopStateKind) -> Vec<LoopStateSlotKey> {
        self.visits
            .iter()
            .map(|v| v.state_slot_key(state_kind))
            .collect()
    }
}

/// Resolves and strictly validates a [`LoopExecutionSchedule`] under an explicit [`LoopDepthPolicy`].
pub fn resolve_checked_schedule(
    num_layers: usize,
    core_start: usize,
    core_end: usize,
    policy: LoopDepthPolicy,
    requested_passes: usize,
) -> CoreResult<LoopExecutionSchedule> {
    LoopExecutionSchedule::resolve_checked(
        num_layers,
        core_start,
        core_end,
        policy,
        requested_passes,
    )
}

/// Strictly validates loop schedule parameters and constructs `(physical_layer, pass_idx)`
/// steps without silent `.max(1)` clamping (`F04` / `C04`).
pub fn validate_loop_schedule_checked(
    num_layers: usize,
    start: usize,
    end: usize,
    default_passes: usize,
    is_varying: bool,
    allowed_passes: &[usize],
    requested_passes: usize,
) -> CoreResult<Vec<(usize, usize)>> {
    let policy = if is_varying {
        LoopDepthPolicy::VarLoop {
            default_passes,
            allowed_depths: allowed_passes.to_vec(),
        }
    } else {
        if !allowed_passes.is_empty() && !allowed_passes.contains(&requested_passes) {
            return Err(CoreError::compose(
                tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                    "",
                    Some("loop_region".to_string()),
                    Some("passes".to_string()),
                    format!("one of {allowed_passes:?}"),
                    requested_passes.to_string(),
                    "choose a loop depth within the model's permitted depth set",
                ),
            ));
        }
        LoopDepthPolicy::FixedDepth {
            declared_passes: default_passes,
        }
    };
    let sched = resolve_checked_schedule(num_layers, start, end, policy, requested_passes)?;
    Ok(sched.physical_pass_pairs())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_ten_families_from_hf_and_gguf() {
        let gguf_cases = [
            ("qwen2", GenericModelFamily::Qwen2),
            ("qwen3", GenericModelFamily::Qwen3),
            ("qwen3moe", GenericModelFamily::Qwen3MoE),
            ("qwen4exp", GenericModelFamily::Qwen4Exp),
            ("llama", GenericModelFamily::Llama),
            ("gemma3", GenericModelFamily::Gemma3),
            ("mistral", GenericModelFamily::Mistral),
            ("sensenova_loop", GenericModelFamily::SenseNovaLoop),
            ("inkling2_loop", GenericModelFamily::Inkling2Loop),
            ("inkling2_varloop", GenericModelFamily::Inkling2VarLoop),
        ];
        for (arch, expected) in gguf_cases {
            assert_eq!(GenericModelFamily::from_gguf_arch(arch), Some(expected));
        }
        assert_eq!(
            GenericModelFamily::from_hf_json(r#"{"model_type":"sensenova_loop","architectures":["SenseNovaLoopForConditionalGeneration"]}"#).unwrap(),
            GenericModelFamily::SenseNovaLoop
        );
        assert_eq!(
            GenericModelFamily::from_hf_json(
                r#"{"model_type":"inkling2","loop_config":{"is_varloop":false}}"#
            )
            .unwrap(),
            GenericModelFamily::Inkling2Loop
        );
        assert_eq!(
            GenericModelFamily::from_hf_json(
                r#"{"model_type":"inkling2","loop_config":{"is_varloop":true}}"#
            )
            .unwrap(),
            GenericModelFamily::Inkling2VarLoop
        );
        assert!(GenericModelFamily::SenseNovaLoop.is_looped());
        assert!(!GenericModelFamily::Llama.is_looped());
    }

    #[test]
    fn parses_sensenova_loop_9b_and_computes_56_step_schedule() {
        let json = r#"{
            "model_type": "sensenova_loop",
            "architectures": ["SenseNovaLoopForConditionalGeneration"],
            "loop_settings": { "start": 4, "end": 28, "eval_count": 2, "counts": [2] },
            "mhc": { "start": 4, "end": 28, "streams": 2, "iterations": 20, "pre_scale": 1.0, "fixed_identity": false },
            "text_config": {
                "model_type": "qwen3_5_text", "hidden_size": 4096, "intermediate_size": 12288,
                "num_hidden_layers": 32, "full_attention_interval": 4,
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "head_dim": 256, "num_attention_heads": 16, "num_key_value_heads": 4,
                "partial_rotary_factor": 0.25, "attn_output_gate": true,
                "vocab_size": 248320, "max_position_embeddings": 524288, "mtp_num_hidden_layers": 1
            },
            "vision_config": { "model_type": "qwen3_5_vision", "depth": 27 }
        }"#;
        let cfg = SenseNovaLoopConfig::from_hf_json(json).unwrap();
        assert_eq!(cfg.text_config.num_hidden_layers, 32);
        assert_eq!(cfg.mhc.iterations, 20);
        assert_eq!(cfg.vision_config.as_ref().unwrap().depth, 27);
        let sched = cfg.execution_schedule();
        assert_eq!(sched.len(), 56);
        assert_eq!(sched[0], (0, 0));
        assert_eq!(sched[4], (4, 0));
        assert_eq!(sched[28], (4, 1));
        assert_eq!(sched[52], (28, 0));
        assert_eq!(sched[55], (31, 0));
        let vram = cfg.estimate_vram_bytes(4.5, 4096, 2);
        assert!(vram.weight_bytes > 0 && vram.kv_cache_bytes > 0 && vram.recurrent_state_bytes > 0);
    }

    #[test]
    fn parses_inkling2_mini_and_varloop_schedules() {
        let json = r#"{
            "model_type": "inkling2", "hidden_size": 2304, "num_hidden_layers": 24,
            "vocab_size": 201024, "unpadded_vocab_size": 200058, "eos_token_id": 200006,
            "final_logit_softcapping": 30.0,
            "loop_config": { "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": true },
            "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
            "sliding_window_size": 1024, "sconv_kernel_size": 4, "d_rel": 16, "rel_extent": 1024,
            "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "qk_l2_clip_threshold": 22.6274,
            "use_value_norm_no_gamma": true, "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": true, "n_routed_experts": 128, "num_experts_per_tok": 8,
            "intermediate_size": 1152, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
            "route_scale": 8.0, "use_gate_bias": true,
            "mtp_config": { "num_hidden_layers": 3, "block_size": 8, "markov_rank": 256, "target_layer_ids": [5, 23, 41, 48] },
            "vision_config": { "model_type": "inkling2_vision", "num_hidden_layers": 23 }
        }"#;
        let cfg = Inkling2LoopConfig::from_hf_json(json).unwrap();
        assert!(cfg.loop_config.is_varloop);
        assert_eq!(cfg.local_layer_ids.len(), 20);
        assert!(!cfg.is_local_layer(5) && !cfg.is_local_layer(23) && cfg.is_local_layer(0));
        assert_eq!(
            cfg.mtp_config.as_ref().unwrap().target_layer_ids,
            vec![5, 23, 41, 48]
        );
        assert_eq!(cfg.vision_config.as_ref().unwrap().num_hidden_layers, 23);
        assert_eq!(cfg.execution_schedule(1).len(), 24);
        assert_eq!(cfg.execution_schedule(2).len(), 36);
        assert_eq!(cfg.execution_schedule(3).len(), 48);
        assert_eq!(cfg.execution_schedule(4).len(), 60);
        assert_eq!(cfg.execution_schedule(5).len(), 72);

        let mini = Inkling2LoopConfig::inkling2_mini();
        let v3 = mini.estimate_vram_bytes(3, 4.5, 4096, 2);
        let v5 = cfg.estimate_vram_bytes(5, 4.5, 4096, 2);
        assert_eq!(v3.weight_bytes, v5.weight_bytes);
        assert!(v5.kv_cache_bytes > v3.kv_cache_bytes);
    }

    #[test]
    fn t_a1_09_config_pos() {
        use std::collections::BTreeSet;

        // 1) FixedDepth Mini accepts declared depth 3 and builds exact 48-visit schedule.
        let mini = Inkling2LoopConfig::inkling2_mini();
        assert_eq!(
            mini.depth_policy(),
            LoopDepthPolicy::FixedDepth { declared_passes: 3 }
        );
        assert!(mini.depth_policy().is_fixed());
        let s_mini = mini.strict_execution_schedule(3).unwrap();
        assert_eq!(s_mini.visit_count(), 48);
        assert_eq!(s_mini.depth_cfg, 3);
        assert_eq!(
            mini.resolve_checked_schedule(3).unwrap().physical_pass_pairs(),
            mini.checked_execution_schedule(3).unwrap()
        );
        assert_eq!(mini.execution_schedule(3).len(), 48);

        // 2) VarLoop accepts every explicitly listed legal depth 1..=5 cleanly.
        let varloop = Inkling2LoopConfig::tml_d24_varloop_research();
        assert!(!varloop.depth_policy().is_fixed());
        assert_eq!(varloop.depth_policy().allowed_depths(), vec![1, 2, 3, 4, 5]);
        let mut all_slot_keys = BTreeSet::new();
        for (passes, expected_visits) in [(1, 24), (2, 36), (3, 48), (4, 60), (5, 72)] {
            let sched = varloop.strict_execution_schedule(passes).unwrap();
            assert_eq!(sched.visit_count(), expected_visits);
            assert_eq!(sched.depth_cfg, passes);
            for kind in [LoopStateKind::KvCache, LoopStateKind::ShortConv] {
                let keys = sched.state_slot_keys(kind);
                assert_eq!(keys.len(), expected_visits);
                for key in keys {
                    assert!(
                        all_slot_keys.insert(key),
                        "duplicate LoopStateSlotKey across schedules: {key:?}"
                    );
                }
            }
        }

        // 3) S11 visit-18 collision prevention: depth 1 visit 18 is physical layer 18 pass 0;
        // depth 2 visit 18 is physical layer 6 pass 1 (2nd pass). Keys are strictly distinct!
        let d1 = varloop.strict_execution_schedule(1).unwrap();
        let d2 = varloop.strict_execution_schedule(2).unwrap();
        let k_d1_v18 = d1.state_slot_key(18, LoopStateKind::KvCache).unwrap();
        let k_d2_v18 = d2.state_slot_key(18, LoopStateKind::KvCache).unwrap();
        assert_eq!(k_d1_v18.physical_layer, 18);
        assert_eq!(k_d1_v18.pass, 0);
        assert_eq!(k_d1_v18.depth_cfg, 1);
        assert_eq!(k_d2_v18.physical_layer, 6);
        assert_eq!(k_d2_v18.pass, 1);
        assert_eq!(k_d2_v18.depth_cfg, 2);
        assert_ne!(k_d1_v18, k_d2_v18);

        // Same (physical_layer=6, pass=0) across depth 1 vs depth 2 is isolated by depth_cfg.
        let k_d1_l6 = d1
            .state_slot_key_for_layer_pass(6, 0, LoopStateKind::KvCache)
            .unwrap();
        let k_d2_l6 = d2
            .state_slot_key_for_layer_pass(6, 0, LoopStateKind::KvCache)
            .unwrap();
        assert_ne!(k_d1_l6, k_d2_l6);
        LoopStateSlotKey::assert_compatible(k_d1_l6, k_d1_l6).unwrap();

        // 4) Custom VarLoop allowed list accepts explicitly listed depths.
        let custom = varloop
            .resolve_checked_schedule_with_allowed(&[2, 4], 4)
            .unwrap();
        assert_eq!(custom.visit_count(), 60);

        // 5) SenseNova-Loop checked schedule resolves cleanly to 56 steps.
        let sn = SenseNovaLoopConfig::sensenova_loop_9b();
        let sn_sched = sn.resolve_checked_schedule().unwrap();
        assert_eq!(sn_sched.visit_count(), 56);
        assert_eq!(
            sn_sched.policy,
            LoopDepthPolicy::FixedDepth { declared_passes: 2 }
        );
    }

    #[test]
    fn t_a1_09_config_neg() {
        use tensvode_core_error::ComposeErrorCode;

        let mini = Inkling2LoopConfig::inkling2_mini();
        let varloop = Inkling2LoopConfig::tml_d24_varloop_research();

        // 1) C04 regression: execution_schedule(0) must NEVER clamp 0 -> 1 and return 24 visits!
        assert!(varloop.execution_schedule(0).is_empty());
        assert!(mini.execution_schedule(0).is_empty());
        assert_eq!(
            varloop
                .strict_execution_schedule(0)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        assert_eq!(
            mini.checked_execution_schedule(0)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 2) FixedDepth Mini rejects any depth != declared (3), both via strict API and execution_schedule.
        for bad_depth in [1_usize, 2, 4, 5] {
            assert_eq!(
                mini.strict_execution_schedule(bad_depth)
                    .unwrap_err()
                    .compose_code(),
                Some(ComposeErrorCode::DepthUnsupported)
            );
            assert!(mini.execution_schedule(bad_depth).is_empty());
        }

        // 3) VarLoop rejects unlisted depths, empty allowed sets, and arithmetic overflow.
        for bad_depth in [0_usize, 6, 99, usize::MAX] {
            assert_eq!(
                varloop
                    .resolve_checked_schedule(bad_depth)
                    .unwrap_err()
                    .compose_code(),
                Some(ComposeErrorCode::DepthUnsupported)
            );
        }
        assert_eq!(
            varloop
                .resolve_checked_schedule_with_allowed(&[2, 4], 3)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        assert_eq!(
            varloop
                .resolve_checked_schedule_with_allowed(&[], 3)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        assert_eq!(
            resolve_checked_schedule(
                24,
                6,
                18,
                LoopDepthPolicy::VarLoop {
                    default_passes: 3,
                    allowed_depths: vec![usize::MAX],
                },
                usize::MAX,
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        assert_eq!(
            resolve_checked_schedule(
                24,
                18,
                18,
                LoopDepthPolicy::FixedDepth { declared_passes: 3 },
                3,
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 4) S11 cross-layer / cross-pass / cross-depth visit-18 slot reuse MUST be rejected!
        let d1 = varloop.strict_execution_schedule(1).unwrap();
        let d2 = varloop.strict_execution_schedule(2).unwrap();
        let k_d1_v18 = d1.state_slot_key(18, LoopStateKind::KvCache).unwrap();
        let k_d2_v18 = d2.state_slot_key(18, LoopStateKind::KvCache).unwrap();
        assert_eq!(
            LoopStateSlotKey::assert_compatible(k_d1_v18, k_d2_v18)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        let k_d1_l6_kv = d1.state_slot_key(6, LoopStateKind::KvCache).unwrap();
        let k_d1_l6_sc = d1.state_slot_key(6, LoopStateKind::ShortConv).unwrap();
        assert_eq!(
            LoopStateSlotKey::assert_compatible(k_d1_l6_kv, k_d1_l6_sc)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert_eq!(
            d1.state_slot_key_for_layer_pass(6, 1, LoopStateKind::KvCache)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
    }
}
