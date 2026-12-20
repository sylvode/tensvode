//! Native `Inkling-2` weight input & format bridge (HF SafeTensors BF16/NVFP4 + GGUF
//! deterministic working-copy dequantizer -> editable FP32/BF16 master tensors -> standalone
//! `TVQPACK` v1.0 container export with 1M context baseline preservation).

use std::collections::BTreeMap;
use std::path::Path;

use crate::inkling2_fused_decode::{
    Inkling2CausalGlobalParams, Inkling2CausalLayerParams, Inkling2LoopControllerParams,
    Inkling2LoopLayerParams,
};
use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{GgufValue, ShardedGgufReader, decode_ggml_bytes_to_f32};
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_model_ir::{HeadBundle, sha256_hex};
use tensvode_quant_lowering::{
    CancelToken, CandidateOption, DecisionItem, LayerRoleKind, MemoryDomainCeiling, MemoryDomainId,
    ModelFamilyPlanProfile, PlanConstraints, ProtectedDecisionItem, ProtectedLayerPolicy,
    build_family_mixed_precision_plan,
};
use tensvode_quant_ops::{fp4_e2m1_to_f32, fp8_e4m3_to_f32};

/// Mandatory global 1M context baseline (`1,048,576` tokens).
pub const INKLING2_CONTEXT_BASELINE_1M: u64 = 1_048_576;

/// Source format ingested into [`Inkling2WorkingWeights`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Inkling2SourceFormat {
    /// Official HuggingFace SafeTensors (`thinkingmachines/Inkling-2-Mini`: BF16 attn/router + NVFP4 experts).
    HfSafeTensors,
    /// Deterministic GGUF working-copy dequantizer (`unsloth/Inkling-2-Mini-GGUF`).
    GgufDequantWorkingCopy,
    /// Compact deterministic native Inkling-2 topology for fast host unit/integration verification.
    CompactNativeTopology,
}

/// Exact native `Inkling-2` Looped-MoE architectural specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2TopologySpec {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub route_scale: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub sliding_window_size: usize,
    pub attn_res_block_size: usize,
    pub sconv_kernel_size: usize,
    pub vision_num_layers: Option<usize>,
    pub vision_hidden_size: Option<usize>,
    pub context_baseline_tokens: u64,
}

impl Inkling2TopologySpec {
    /// Official `thinkingmachines/Inkling-2-Mini` 128-expert Looped-48 (24 physical) specification.
    #[must_use]
    pub fn official_mini_128e() -> Self {
        Self {
            model_type: "inkling2_loop".to_string(),
            hidden_size: 2304,
            num_hidden_layers: 24,
            loop_start: 6,
            loop_end: 18,
            num_passes: 3,
            gate_rank: 64,
            is_varloop: false,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            intermediate_size: 1152,
            route_scale: 8.0,
            vocab_size: 201_024,
            unpadded_vocab_size: 200_058,
            rms_norm_eps: 1e-6,
            sliding_window_size: 1024,
            attn_res_block_size: 6,
            sconv_kernel_size: 4,
            vision_num_layers: Some(23),
            vision_hidden_size: Some(1024),
            context_baseline_tokens: INKLING2_CONTEXT_BASELINE_1M,
        }
    }

    /// Parses `config.json` from an official `thinkingmachines/Inkling-2-Mini` SafeTensors directory.
    pub fn from_hf_config_json(raw: &[u8]) -> CoreResult<Self> {
        let root: serde_json::Value = serde_json::from_slice(raw)
            .map_err(|_| CoreError::Config("invalid Inkling-2 config.json"))?;
        let model_type = root
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if model_type != "inkling2_loop" && model_type != "inkling2_loop_text" {
            return Err(CoreError::Unsupported(
                "config.json model_type is not inkling2_loop",
            ));
        }
        let tc = root.get("text_config").unwrap_or(&root);
        let lc = tc.get("loop_config").unwrap_or(tc);
        let u = |obj: &serde_json::Value, key: &str, default: usize| -> usize {
            obj.get(key)
                .and_then(serde_json::Value::as_u64)
                .map_or(default, |v| v as usize)
        };
        let f = |obj: &serde_json::Value, key: &str, default: f32| -> f32 {
            obj.get(key)
                .and_then(serde_json::Value::as_f64)
                .map_or(default, |v| v as f32)
        };
        let vc = root.get("vision_config");
        let spec = Self {
            model_type: model_type.to_string(),
            hidden_size: u(tc, "hidden_size", 2304),
            num_hidden_layers: u(tc, "num_hidden_layers", 24),
            loop_start: u(lc, "core_start", 6),
            loop_end: u(lc, "core_end", 18),
            num_passes: u(lc, "num_passes", 3),
            gate_rank: u(lc, "gate_rank", 64),
            is_varloop: lc
                .get("is_varloop")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            num_attention_heads: u(tc, "num_attention_heads", 24),
            num_key_value_heads: u(tc, "num_key_value_heads", 8),
            head_dim: u(tc, "head_dim", 128),
            n_routed_experts: u(tc, "n_routed_experts", 128),
            num_experts_per_tok: u(tc, "num_experts_per_tok", 8),
            intermediate_size: u(tc, "intermediate_size", 1152),
            route_scale: f(tc, "route_scale", 8.0),
            vocab_size: u(tc, "vocab_size", 201_024),
            unpadded_vocab_size: u(tc, "unpadded_vocab_size", u(tc, "vocab_size", 201_024)),
            rms_norm_eps: f(tc, "rms_norm_eps", 1e-6),
            sliding_window_size: u(tc, "sliding_window_size", 1024),
            attn_res_block_size: tc
                .get("n_layers_per_attn_res_block")
                .or_else(|| tc.get("attn_res_block_size"))
                .and_then(serde_json::Value::as_u64)
                .map_or(6, |v| v as usize),
            sconv_kernel_size: u(tc, "sconv_kernel_size", 4),
            vision_num_layers: vc.map(|v| u(v, "num_hidden_layers", 23)),
            vision_hidden_size: vc.map(|v| u(v, "hidden_size", 1024)),
            context_baseline_tokens: tc
                .get("model_max_length")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(INKLING2_CONTEXT_BASELINE_1M)
                .max(INKLING2_CONTEXT_BASELINE_1M),
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.n_routed_experts == 0
            || self.num_experts_per_tok == 0
            || self.num_experts_per_tok > self.n_routed_experts
            || self.intermediate_size == 0
        {
            return Err(CoreError::InvalidLayout(
                "invalid zero or out-of-range Inkling-2 topology dimensions",
            ));
        }
        if self.loop_start >= self.loop_end
            || self.loop_end > self.num_hidden_layers
            || self.num_passes == 0
        {
            return Err(CoreError::InvalidLayout(
                "invalid Inkling-2 loop_start / loop_end / num_passes geometry",
            ));
        }
        if self.context_baseline_tokens < INKLING2_CONTEXT_BASELINE_1M {
            return Err(CoreError::Config(
                "Inkling-2 topology violates mandatory 1M (1,048,576) context baseline",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub const fn is_loop_core_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.loop_start && layer_idx < self.loop_end
    }

    #[must_use]
    pub const fn effective_layer_count(&self, passes: usize) -> usize {
        let prelude = self.loop_start;
        let core = self.loop_end.saturating_sub(self.loop_start);
        let postlude = self.num_hidden_layers.saturating_sub(self.loop_end);
        prelude + core * passes + postlude
    }

    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[must_use]
    pub const fn effective_unpadded_vocab(&self) -> usize {
        if self.unpadded_vocab_size > 0 && self.unpadded_vocab_size <= self.vocab_size {
            self.unpadded_vocab_size
        } else {
            self.vocab_size
        }
    }

    /// Computes exact physical execution layer schedule for `passes` loop iterations.
    #[must_use]
    pub fn execution_schedule(&self, passes: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(self.effective_layer_count(passes));
        for l in 0..self.loop_start {
            out.push((l, 0));
        }
        for p in 0..passes {
            for l in self.loop_start..self.loop_end {
                out.push((l, p));
            }
        }
        for l in self.loop_end..self.num_hidden_layers {
            out.push((l, 0));
        }
        out
    }

    /// Estimates standalone `TVQPACK` disk footprint in bytes for `active_experts` (`128`, `96`,
    /// or `64`) under the `~2.0 bpw` protected mixed-precision policy (`router >= 4-bit`,
    /// `attention >= 4-bit`, `embed/lm_head >= 8-bit`, `jev+writeback == BF16`, `experts == 2.0 bpw`).
    #[must_use]
    pub fn estimate_2bpw_tvqpack_bytes(&self, active_experts: usize) -> u64 {
        let h = self.hidden_size as u64;
        let q = self.q_dim() as u64;
        let kv = self.kv_dim() as u64;
        let inter = self.intermediate_size as u64;
        let layers = self.num_hidden_layers as u64;
        let e = active_experts.min(self.n_routed_experts) as u64;
        let v = self.vocab_size as u64;

        // Embed + LM head at 8-bit (1 byte/param)
        let embed_lm_bytes = 2 * v * h;
        // Shared attention (q/k/v/o + gate_attn) at 4-bit (0.5 byte/param) + router/norms at 8-bit
        let attn_params_per_layer = h * q + 2 * h * kv + q * h + h * q;
        let attn_bytes = layers * (attn_params_per_layer / 2);
        let router_norm_bytes = layers * (h * e + 4 * h * 2);
        // Active MoE experts (gate + up + down = 3 * h * inter per expert) at ~2.125 bpw (2-bit + group scales)
        let expert_params = layers * e * 3 * h * inter;
        let expert_bytes = (expert_params * 2125) / 8000;
        // 16D JEV-MoR + ZeroInitGatedWriteback in BF16 (~4 MiB)
        let jev_wb_bytes = 4 * 1024 * 1024;
        embed_lm_bytes + attn_bytes + router_norm_bytes + expert_bytes + jev_wb_bytes
    }
}

/// Editable FP32/BF16 master tensors for one physical `Inkling-2` layer.
#[derive(Clone, Debug)]
pub struct Inkling2WorkingLayer {
    pub layer_idx: usize,
    pub in_loop_core: bool,
    pub attn_norm: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    /// Shared attention projections (`[out_dim, in_dim]` row-major FP32).
    pub wq_du: Vec<f32>,
    pub wk_dv: Vec<f32>,
    pub wv_dv: Vec<f32>,
    pub wo_ud: Vec<f32>,
    /// MoE router weights `[n_experts, hidden_size]` + bias `[n_experts]`.
    pub router_weight: Vec<f32>,
    pub router_bias: Vec<f32>,
    /// Per-expert SwiGLU/SITU gate+up `[n_experts][2 * intermediate_size * hidden_size]` (or empty when packed).
    pub experts_w13: Vec<Vec<f32>>,
    /// Per-expert down projection `[n_experts][hidden_size * intermediate_size]` (or empty when packed).
    pub experts_w2: Vec<Vec<f32>>,
    /// Compact per-group-32 packed `w13` expert slab (TVQPACK v5 zero-expansion serving path).
    pub packed_w13: Option<crate::inkling2_group_quant::Inkling2PackedExpertSlab>,
    /// Compact per-group-32 packed `w2` expert slab (TVQPACK v5 zero-expansion serving path).
    pub packed_w2: Option<crate::inkling2_group_quant::Inkling2PackedExpertSlab>,
    /// Causal attention, short-conv, AttnRes, sink, gate, and relative-bias parameters.
    pub causal: Inkling2CausalLayerParams,
}

/// Full editable FP32 master copy of an `Inkling-2` Looped-MoE model for Stages 0–4.
#[derive(Clone, Debug)]
pub struct Inkling2WorkingWeights {
    pub spec: Inkling2TopologySpec,
    pub source_format: Inkling2SourceFormat,
    pub base_sha256: String,
    pub tokenizer_json_bytes: Option<Vec<u8>>,
    pub embed_tokens: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub layers: Vec<Inkling2WorkingLayer>,
    pub causal_global: Inkling2CausalGlobalParams,
}

/// Report returned by Stage 4 2-bit STE QAT on active `Inkling-2` MoE experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2SteQatReport {
    pub steps_run: usize,
    pub updated_experts: usize,
    pub ptq_reconstruction_mse: f64,
    pub qat_reconstruction_mse: f64,
}

/// Receipt emitted by [`Inkling2WorkingWeights::export_to_tvqpack`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2TvqpackReceipt {
    pub schema: String,
    pub model_type: String,
    pub source_format: Inkling2SourceFormat,
    pub base_sha256: String,
    pub context_baseline_tokens: u64,
    pub physical_layers: usize,
    pub effective_layers_3pass: usize,
    pub active_experts: usize,
    pub abliteration_patch_sha256: Option<String>,
    pub sft_adapter_sha256: Option<String>,
    pub rl_adapter_sha256: Option<String>,
    pub adapter_sha256: Option<String>,
    pub quant_codec: String,
    pub jev_head_sha256: Option<String>,
    pub jev_head_source: Option<String>,
    pub writeback_enabled: bool,
    pub writeback_layer: Option<usize>,
    pub writeback_pass: Option<usize>,
    pub writeback_gate_alpha: Option<f32>,
    pub protected_layers_verified: usize,
    pub moe_expert_layers_2bpw: usize,
    pub manifest_sha256: String,
    pub payload_sha256: String,
    pub estimated_128e_2bpw_gib: f64,
    pub estimated_k96_2bpw_gib: f64,
    pub estimated_k64_2bpw_gib: f64,
}

impl Inkling2WorkingWeights {
    /// Builds a deterministic compact native `Inkling-2` topology (preserving exact prelude /
    /// looped-core / postlude + Top-K routed MoE geometry) for fast local verification.
    #[allow(clippy::too_many_arguments)]
    pub fn build_compact_native(
        hidden_size: usize,
        num_layers: usize,
        loop_start: usize,
        loop_end: usize,
        num_passes: usize,
        n_experts: usize,
        top_k: usize,
        intermediate_size: usize,
        vocab_size: usize,
    ) -> CoreResult<Self> {
        let num_heads = (hidden_size / 8).max(2);
        let head_dim = (hidden_size / num_heads).max(4);
        let num_kv = (num_heads / 2).max(1);
        let spec = Inkling2TopologySpec {
            model_type: "inkling2_loop".to_string(),
            hidden_size,
            num_hidden_layers: num_layers,
            loop_start,
            loop_end,
            num_passes,
            gate_rank: (hidden_size / 4).max(2),
            is_varloop: true,
            num_attention_heads: num_heads,
            num_key_value_heads: num_kv,
            head_dim,
            n_routed_experts: n_experts,
            num_experts_per_tok: top_k,
            intermediate_size,
            route_scale: 4.0,
            vocab_size,
            unpadded_vocab_size: vocab_size,
            rms_norm_eps: 1e-6,
            sliding_window_size: 1024,
            attn_res_block_size: 6,
            sconv_kernel_size: 4,
            vision_num_layers: None,
            vision_hidden_size: None,
            context_baseline_tokens: INKLING2_CONTEXT_BASELINE_1M,
        };
        spec.validate()?;

        let det = |seed: usize, len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let h = ((seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(i.wrapping_mul(1442695040888963407)))
                        >> 33) as u32;
                    let norm = ((h % 2001) as f32 / 1000.0) - 1.0;
                    norm * scale
                })
                .collect()
        };

        let q_dim = spec.q_dim();
        let kv_dim = spec.kv_dim();
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut experts_w13 = Vec::with_capacity(n_experts);
            let mut experts_w2 = Vec::with_capacity(n_experts);
            for e in 0..n_experts {
                experts_w13.push(det(
                    1000 + l * 257 + e * 13,
                    2 * intermediate_size * hidden_size,
                    0.06,
                ));
                experts_w2.push(det(
                    5000 + l * 257 + e * 17,
                    hidden_size * intermediate_size,
                    0.06,
                ));
            }
            let mut causal = Inkling2CausalLayerParams::default_for_layer(&spec, l);
            let n_conv = spec.sconv_kernel_size.max(1);
            causal.attn_k_conv = det(600 + l * 11, kv_dim * n_conv, 0.15);
            causal.attn_v_conv = det(650 + l * 11, kv_dim * n_conv, 0.15);
            causal.attn_post_conv = det(700 + l * 11, hidden_size * n_conv, 0.10);
            causal.ffn_post_conv = det(750 + l * 11, hidden_size * n_conv, 0.10);
            causal.attn_sink_proj = det(800 + l * 11, spec.num_attention_heads * hidden_size, 0.06);
            causal.ffn_res_query = det(850 + l * 11, hidden_size, 0.08);
            if l > 0 {
                causal.attn_res_query = Some(det(900 + l * 11, hidden_size, 0.08));
            }
            layers.push(Inkling2WorkingLayer {
                layer_idx: l,
                in_loop_core: spec.is_loop_core_layer(l),
                attn_norm: vec![1.0_f32; hidden_size],
                mlp_norm: vec![1.0_f32; hidden_size],
                wq_du: det(100 + l * 7, q_dim * hidden_size, 0.08),
                wk_dv: det(200 + l * 7, kv_dim * hidden_size, 0.08),
                wv_dv: det(300 + l * 7, kv_dim * hidden_size, 0.08),
                wo_ud: det(400 + l * 7, hidden_size * q_dim, 0.08),
                router_weight: det(500 + l * 7, n_experts * hidden_size, 0.12),
                router_bias: vec![0.0_f32; n_experts],
                experts_w13,
                experts_w2,
                packed_w13: None,
                packed_w2: None,
                causal,
            });
        }

        let mut causal_global = Inkling2CausalGlobalParams::default_for_spec(&spec);
        causal_global.output_res_query = det(951, hidden_size, 0.08);
        for (idx, lw) in causal_global.loop_layers.iter_mut().enumerate() {
            lw.msg_query = det(960 + idx * 19, 4 * hidden_size, 0.08);
            for (c_idx, ctrl) in lw.ctrls.iter_mut().enumerate() {
                let r = ctrl.rank;
                ctrl.ctrl_down = det(970 + idx * 31 + c_idx * 5, r * 2 * hidden_size, 0.06);
                ctrl.ctrl_gain = det(980 + idx * 31 + c_idx * 5, hidden_size * r, 0.06);
                ctrl.ctrl_forget = det(990 + idx * 31 + c_idx * 5, hidden_size * r, 0.04);
            }
        }

        let embed_tokens = det(11, vocab_size * hidden_size, 0.08);
        let final_norm = vec![1.0_f32; hidden_size];
        let lm_head = det(29, vocab_size * hidden_size, 0.08);
        let spec_json = serde_json::to_string(&spec).unwrap_or_default();
        let base_sha256 = sha256_hex(spec_json.as_bytes());
        Ok(Self {
            spec,
            source_format: Inkling2SourceFormat::CompactNativeTopology,
            base_sha256,
            tokenizer_json_bytes: None,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            causal_global,
        })
    }

    /// Detects and loads an `Inkling-2` model from either an official HuggingFace SafeTensors
    /// directory (`config.json` `model_type == "inkling2_loop"`) or a GGUF artifact
    /// (`general.architecture == "inkling2_loop"`), failing closed on unsupported formats.
    pub fn open_auto(path: &Path, max_layers_to_materialize: Option<usize>) -> CoreResult<Self> {
        if path.is_dir() && path.join("config.json").is_file() {
            return Self::open_hf_safetensors(path, max_layers_to_materialize);
        }
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return Self::open_gguf_working_copy(path, max_layers_to_materialize);
        }
        Err(CoreError::Unsupported(
            "Inkling2WorkingWeights::open_auto requires an Inkling-2 HF SafeTensors directory or .gguf file",
        ))
    }

    /// Loads official `thinkingmachines/Inkling-2-Mini` SafeTensors shards into editable FP32
    /// master tensors (decoding BF16/F16/F32 attention/router/norms and NVFP4 expert blocks).
    pub fn open_hf_safetensors(
        model_dir: &Path,
        max_layers_to_materialize: Option<usize>,
    ) -> CoreResult<Self> {
        let cfg_bytes = std::fs::read(model_dir.join("config.json")).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read Inkling-2 config.json in {}: {e}",
                model_dir.display()
            ))
        })?;
        let spec = Inkling2TopologySpec::from_hf_config_json(&cfg_bytes)?;
        let hf_cfg = crate::inkling2_hf_causal_load::HfInkling2CausalConfig::from_hf_config_json(
            &cfg_bytes,
        )?;
        let base_sha256 = sha256_hex(&cfg_bytes);

        let shard_paths = discover_safetensors_shards(model_dir)?;
        if shard_paths.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "Inkling-2 SafeTensors directory contains no .safetensors files",
            ));
        }

        let mut raw_shards: Vec<Vec<u8>> = Vec::with_capacity(shard_paths.len());
        let mut parsed_shards: Vec<ParsedSafeTensors> = Vec::with_capacity(shard_paths.len());
        for sp in &shard_paths {
            let bytes = std::fs::read(sp)
                .map_err(|e| CoreError::IoError(format!("failed to read {}: {e}", sp.display())))?;
            let sf = ParsedSafeTensors::parse_and_validate(&bytes)?;
            raw_shards.push(bytes);
            parsed_shards.push(sf);
        }

        let read_tensor = |name: &str| -> CoreResult<Option<Vec<f32>>> {
            for (sf, raw) in parsed_shards.iter().zip(raw_shards.iter()) {
                if sf.entries.contains_key(name) {
                    return Ok(Some(sf.tensor_as_f32_checked(raw, name)?));
                }
            }
            Ok(None)
        };

        let layer_limit = max_layers_to_materialize
            .unwrap_or(spec.num_hidden_layers)
            .min(spec.num_hidden_layers);
        let mut layers = Vec::with_capacity(layer_limit);
        for l in 0..layer_limit {
            let p = format!("model.llm.layers.{l}");
            let (attn_norm, mlp_norm, router_bias, causal) =
                crate::inkling2_hf_causal_load::load_hf_layer_norms_and_causal(
                    &read_tensor,
                    &spec,
                    &hf_cfg,
                    l,
                )?;
            let wq_du = read_tensor(&format!("{p}.attn.wq_du.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing Inkling-2 attn.wq_du.weight"),
            )?;
            let wk_dv = read_tensor(&format!("{p}.attn.wk_dv.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing Inkling-2 attn.wk_dv.weight"),
            )?;
            let wv_dv = read_tensor(&format!("{p}.attn.wv_dv.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing Inkling-2 attn.wv_dv.weight"),
            )?;
            let wo_ud = read_tensor(&format!("{p}.attn.wo_ud.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing Inkling-2 attn.wo_ud.weight"),
            )?;
            let router_weight = read_tensor(&format!("{p}.mlp.gate.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing Inkling-2 mlp.gate.weight"),
            )?;

            let (experts_w13, experts_w2) = decode_hf_experts_layer(
                &raw_shards,
                &parsed_shards,
                &p,
                spec.n_routed_experts,
                spec.hidden_size,
                spec.intermediate_size,
            )?;

            layers.push(Inkling2WorkingLayer {
                layer_idx: l,
                in_loop_core: spec.is_loop_core_layer(l),
                attn_norm,
                mlp_norm,
                wq_du,
                wk_dv,
                wv_dv,
                wo_ud,
                router_weight,
                router_bias,
                experts_w13,
                experts_w2,
                packed_w13: None,
                packed_w2: None,
                causal,
            });
        }

        let causal_global = crate::inkling2_hf_causal_load::load_hf_causal_global(
            &read_tensor,
            &spec,
            &hf_cfg,
            layer_limit,
        )?;

        let embed_tokens = match read_tensor("model.llm.embed.weight")? {
            Some(v) => v,
            None => match read_tensor("model.llm.tok_embeddings.weight")? {
                Some(v) => v,
                None => read_tensor("model.llm.embed_tokens.weight")?.ok_or(
                    CoreError::ArtifactCorrupted(
                        "missing Inkling-2 embed / tok_embeddings / embed_tokens weight",
                    ),
                )?,
            },
        };
        let final_norm = read_tensor("model.llm.norm.weight")?.ok_or(
            CoreError::ArtifactCorrupted("missing Inkling-2 model.llm.norm.weight"),
        )?;
        let lm_head = match read_tensor("model.llm.unembed.weight")? {
            Some(v) => v,
            None => match read_tensor("model.llm.lm_head.weight")? {
                Some(v) => v,
                None => read_tensor("lm_head.weight")?.unwrap_or_else(|| embed_tokens.clone()),
            },
        };

        let tokenizer_json_bytes = {
            let tok_path = model_dir.join("tokenizer.json");
            if tok_path.is_file() {
                Some(std::fs::read(&tok_path).map_err(|e| {
                    CoreError::IoError(format!(
                        "failed to read Inkling-2 tokenizer.json in {}: {e}",
                        model_dir.display()
                    ))
                })?)
            } else {
                None
            }
        };

        Ok(Self {
            spec,
            source_format: Inkling2SourceFormat::HfSafeTensors,
            base_sha256,
            tokenizer_json_bytes,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            causal_global,
        })
    }

    /// Deterministically dequantizes an `inkling2_loop` GGUF artifact into editable FP32 master
    /// tensors while preserving exact 1M context metadata, loop geometry, and provenance digest.
    pub fn open_gguf_working_copy(
        gguf_path: &Path,
        max_layers_to_materialize: Option<usize>,
    ) -> CoreResult<Self> {
        let reader = ShardedGgufReader::open(gguf_path)?;
        let arch = match reader.metadata().get("general.architecture") {
            Some(GgufValue::Str(s)) => s.as_str(),
            _ => "",
        };
        if arch != "inkling2_loop" {
            return Err(CoreError::Unsupported(
                "GGUF general.architecture is not inkling2_loop",
            ));
        }

        let get_u = |k: &str, def: usize| -> usize {
            match reader.metadata().get(k) {
                Some(GgufValue::U32(v)) => *v as usize,
                Some(GgufValue::U64(v)) => *v as usize,
                Some(GgufValue::I32(v)) if *v >= 0 => *v as usize,
                _ => def,
            }
        };
        let get_f = |k: &str, def: f32| -> f32 {
            match reader.metadata().get(k) {
                Some(GgufValue::F32(v)) => *v,
                Some(GgufValue::F64(v)) => *v as f32,
                _ => def,
            }
        };

        let spec = Inkling2TopologySpec {
            model_type: "inkling2_loop".to_string(),
            hidden_size: get_u("inkling2_loop.embedding_length", 2304),
            num_hidden_layers: get_u("inkling2_loop.block_count", 24),
            loop_start: get_u("inkling2_loop.loop.start_layer", 6),
            loop_end: get_u("inkling2_loop.loop.end_layer", 18),
            num_passes: get_u("inkling2_loop.loop.count", 3),
            gate_rank: get_u("inkling2_loop.loop.gate_rank", 64),
            is_varloop: false,
            num_attention_heads: get_u("inkling2_loop.attention.head_count", 24),
            num_key_value_heads: get_u("inkling2_loop.attention.head_count_kv", 8),
            head_dim: get_u("inkling2_loop.attention.key_length", 128),
            n_routed_experts: get_u("inkling2_loop.expert_count", 128),
            num_experts_per_tok: get_u("inkling2_loop.expert_used_count", 8),
            intermediate_size: get_u("inkling2_loop.expert_feed_forward_length", 1152),
            route_scale: get_f("inkling2_loop.expert_weights_scale", 8.0),
            vocab_size: get_u("inkling2_loop.vocab_size", 201_024),
            unpadded_vocab_size: get_u(
                "inkling2_loop.vocab_size_unpadded",
                get_u("inkling2_loop.vocab_size", 201_024),
            ),
            rms_norm_eps: get_f("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6),
            sliding_window_size: get_u("inkling2_loop.attention.sliding_window", 1024),
            attn_res_block_size: get_u("inkling2_loop.attn_res.block_size", 6),
            sconv_kernel_size: get_u("inkling2_loop.sconv.kernel_size", 4),
            vision_num_layers: None,
            vision_hidden_size: None,
            context_baseline_tokens: INKLING2_CONTEXT_BASELINE_1M,
        };
        spec.validate()?;

        let decode_tensor = |name: &str| -> CoreResult<Option<Vec<f32>>> {
            let Some(loc) = reader.tensor_info(name) else {
                return Ok(None);
            };
            let mut count = 1_usize;
            for &d in &loc.dims {
                count = count.checked_mul(d).ok_or(CoreError::InvalidLayout(
                    "GGUF tensor element count overflow",
                ))?;
            }
            let raw = reader.read_tensor_raw_bytes(name)?;
            Ok(Some(decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?))
        };

        let layer_limit = max_layers_to_materialize
            .unwrap_or(spec.num_hidden_layers)
            .min(spec.num_hidden_layers);
        let mut layers = Vec::with_capacity(layer_limit);
        for l in 0..layer_limit {
            let p = format!("blk.{l}");
            let attn_norm = decode_tensor(&format!("{p}.attn_norm.weight"))?
                .unwrap_or_else(|| vec![1.0_f32; spec.hidden_size]);
            let mlp_norm = decode_tensor(&format!("{p}.ffn_norm.weight"))?
                .unwrap_or_else(|| vec![1.0_f32; spec.hidden_size]);
            let wq_du = decode_tensor(&format!("{p}.attn_q.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.attn_q.weight"),
            )?;
            let wk_dv = decode_tensor(&format!("{p}.attn_k.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.attn_k.weight"),
            )?;
            let wv_dv = decode_tensor(&format!("{p}.attn_v.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.attn_v.weight"),
            )?;
            let wo_ud = decode_tensor(&format!("{p}.attn_output.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.attn_output.weight"),
            )?;
            let router_weight = decode_tensor(&format!("{p}.ffn_gate_inp.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.ffn_gate_inp.weight"),
            )?;
            let router_bias = decode_tensor(&format!("{p}.ffn_gate_inp.bias"))?
                .unwrap_or_else(|| vec![0.0_f32; spec.n_routed_experts]);

            let gate_slab = decode_tensor(&format!("{p}.ffn_gate_exps.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.ffn_gate_exps.weight"),
            )?;
            let up_slab = decode_tensor(&format!("{p}.ffn_up_exps.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.ffn_up_exps.weight"),
            )?;
            let down_slab = decode_tensor(&format!("{p}.ffn_down_exps.weight"))?.ok_or(
                CoreError::ArtifactCorrupted("missing GGUF blk.L.ffn_down_exps.weight"),
            )?;
            let exp_in = spec.hidden_size * spec.intermediate_size;
            let expected_slab = spec.n_routed_experts * exp_in;
            if gate_slab.len() < expected_slab
                || up_slab.len() < expected_slab
                || down_slab.len() < expected_slab
            {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated GGUF MoE expert weight tensor (refusing zero-fill)",
                ));
            }
            let mut experts_w13 = Vec::with_capacity(spec.n_routed_experts);
            let mut experts_w2 = Vec::with_capacity(spec.n_routed_experts);
            for e in 0..spec.n_routed_experts {
                let mut w13 = Vec::with_capacity(2 * exp_in);
                w13.extend_from_slice(&gate_slab[e * exp_in..(e + 1) * exp_in]);
                w13.extend_from_slice(&up_slab[e * exp_in..(e + 1) * exp_in]);
                experts_w13.push(w13);
                experts_w2.push(down_slab[e * exp_in..(e + 1) * exp_in].to_vec());
            }

            let mut causal = Inkling2CausalLayerParams::default_for_layer(&spec, l);
            if let Some(v) = decode_tensor(&format!("{p}.attn_res_query.weight"))? {
                causal.attn_res_query = Some(v);
            }
            if let Some(v) = decode_tensor(&format!("{p}.ffn_res_query.weight"))? {
                causal.ffn_res_query = v;
            }
            causal.attn_q_inp_norm = decode_tensor(&format!("{p}.attn_q_inp_norm.weight"))?;
            causal.attn_k_inp_norm = decode_tensor(&format!("{p}.attn_k_inp_norm.weight"))?;
            causal.attn_v_inp_norm = decode_tensor(&format!("{p}.attn_v_inp_norm.weight"))?;
            if causal.attn_q_inp_norm.is_some() {
                causal.is_swa = false;
            }
            if let Some(v) = decode_tensor(&format!("{p}.attn_k_conv.weight"))? {
                causal.attn_k_conv = v;
            }
            if let Some(v) = decode_tensor(&format!("{p}.attn_v_conv.weight"))? {
                causal.attn_v_conv = v;
            }
            causal.attn_k_conv_proj = decode_tensor(&format!("{p}.attn_k_conv_proj.weight"))?;
            causal.attn_v_conv_proj = decode_tensor(&format!("{p}.attn_v_conv_proj.weight"))?;
            if let Some(v) = decode_tensor(&format!("{p}.attn_post_conv.weight"))? {
                causal.attn_post_conv = v;
            }
            if let Some(v) = decode_tensor(&format!("{p}.ffn_post_conv.weight"))? {
                causal.ffn_post_conv = v;
            }
            if let Some(v) = decode_tensor(&format!("{p}.attn_sink_proj.weight"))? {
                causal.attn_sink_proj = v;
            }
            causal.attn_gate_proj = decode_tensor(&format!("{p}.attn_gate.weight"))?;
            causal.attn_rel_proj = decode_tensor(&format!("{p}.attn_rel.weight"))?;
            if let Some(v) = decode_tensor(&format!("{p}.attn_q_clip.weight"))? {
                causal.attn_q_clip = v;
            }
            if let Some(v) = decode_tensor(&format!("{p}.attn_rel_clip.weight"))? {
                causal.attn_rel_clip = v;
            }
            let d_rel_gguf = get_u("inkling2_loop.attention.relative_length", 16).max(1);
            if let Some(v) = decode_tensor(&format!("{p}.attn_rel_bias.weight"))? {
                causal.rel_extent = v.len() / d_rel_gguf;
                causal.attn_rel_bias = v;
            }
            layers.push(Inkling2WorkingLayer {
                layer_idx: l,
                in_loop_core: spec.is_loop_core_layer(l),
                attn_norm,
                mlp_norm,
                wq_du,
                wk_dv,
                wv_dv,
                wo_ud,
                router_weight,
                router_bias,
                experts_w13,
                experts_w2,
                packed_w13: None,
                packed_w2: None,
                causal,
            });
        }

        let mut causal_global = Inkling2CausalGlobalParams::default_for_spec(&spec);
        causal_global.qk_clip = get_f("inkling2_loop.attention.qk_clip", 22.627_417);
        causal_global.relative_length = get_u("inkling2_loop.attention.relative_length", 16).max(1);
        causal_global.relative_clip = get_f("inkling2_loop.attention.relative_clip", 8.0);
        causal_global.log_scale_floor = get_u("inkling2_loop.attention.log_scale_floor", 8192);
        causal_global.log_scale_alpha = get_f("inkling2_loop.attention.log_scale_alpha", 0.1);
        causal_global.situ_beta = get_f("inkling2_loop.activation.situ_beta", 4.0);
        causal_global.situ_linear_beta = get_f("inkling2_loop.activation.situ_linear_beta", 25.0);
        causal_global.final_logit_softcapping =
            get_f("inkling2_loop.final_logit_softcapping", 30.0);
        if let Some(v) = decode_tensor("token_embd_norm.weight")? {
            causal_global.embed_norm = v;
        }
        if let Some(v) = decode_tensor("output_res_query.weight")? {
            causal_global.output_res_query = v;
        }
        let mut gguf_loops = Vec::new();
        for ip in spec.loop_start..spec.loop_end.min(layer_limit) {
            if let Some(mq) = decode_tensor(&format!("blk.{ip}.loop_msg_query.weight"))? {
                let mut ctrls = Vec::with_capacity(4);
                for cname in ["q", "k", "v", "ffn"] {
                    let down = decode_tensor(&format!("blk.{ip}.loop_{cname}_ctrl_down.weight"))?;
                    let gain = decode_tensor(&format!("blk.{ip}.loop_{cname}_ctrl_gain.weight"))?;
                    let forget =
                        decode_tensor(&format!("blk.{ip}.loop_{cname}_ctrl_forget.weight"))?;
                    if let (Some(d), Some(g), Some(f)) = (down, gain, forget) {
                        let rank = d.len() / (2 * spec.hidden_size).max(1);
                        ctrls.push(Inkling2LoopControllerParams {
                            rank,
                            ctrl_down: d,
                            ctrl_gain: g,
                            ctrl_forget: f,
                        });
                    } else {
                        ctrls.push(Inkling2LoopControllerParams::zero_identity(
                            spec.hidden_size,
                            spec.gate_rank,
                        ));
                    }
                }
                if let Ok(arr) = ctrls.try_into() {
                    gguf_loops.push(Inkling2LoopLayerParams {
                        msg_query: mq,
                        ctrls: arr,
                    });
                }
            }
        }
        if gguf_loops.len() == causal_global.loop_layers.len() {
            causal_global.loop_layers = gguf_loops;
        }

        let embed_tokens = decode_tensor("token_embd.weight")?.ok_or(
            CoreError::ArtifactCorrupted("missing GGUF token_embd.weight"),
        )?;
        let final_norm = decode_tensor("output_norm.weight")?.ok_or(
            CoreError::ArtifactCorrupted("missing GGUF output_norm.weight"),
        )?;
        let lm_head = decode_tensor("output.weight")?.unwrap_or_else(|| embed_tokens.clone());

        let meta_digest =
            sha256_hex(format!("gguf:{}:{}", gguf_path.display(), spec.hidden_size).as_bytes());
        Ok(Self {
            spec,
            source_format: Inkling2SourceFormat::GgufDequantWorkingCopy,
            base_sha256: meta_digest,
            tokenizer_json_bytes: None,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            causal_global,
        })
    }

    /// Reversibly derives an edge-pruned working copy (`k96` or `k64` active experts) by ranking
    /// experts per physical layer by Frobenius norm (`||w13||_F + ||w2||_F`) and slicing router
    /// weights/biases + expert weights while returning exact kept expert indices per layer.
    pub fn derive_pruned_experts(
        &self,
        keep_experts: usize,
    ) -> CoreResult<(Self, Vec<Vec<usize>>)> {
        if keep_experts < self.spec.num_experts_per_tok || keep_experts > self.spec.n_routed_experts
        {
            return Err(CoreError::Config(
                "keep_experts must be within num_experts_per_tok..=n_routed_experts",
            ));
        }
        let h = self.spec.hidden_size;
        let mut next_spec = self.spec.clone();
        next_spec.n_routed_experts = keep_experts;
        let mut next_layers = Vec::with_capacity(self.layers.len());
        let mut kept_per_layer = Vec::with_capacity(self.layers.len());

        for layer in &self.layers {
            let mut ranked: Vec<(usize, f64)> = (0..self.spec.n_routed_experts)
                .map(|e| {
                    let s13: f64 = layer.experts_w13[e]
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum();
                    let s2: f64 = layer.experts_w2[e]
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum();
                    (e, s13.sqrt() + s2.sqrt())
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut kept: Vec<usize> = ranked.iter().take(keep_experts).map(|&(e, _)| e).collect();
            kept.sort_unstable();

            let mut router_weight = Vec::with_capacity(keep_experts * h);
            let mut router_bias = Vec::with_capacity(keep_experts);
            let mut experts_w13 = Vec::with_capacity(keep_experts);
            let mut experts_w2 = Vec::with_capacity(keep_experts);
            for &e in &kept {
                router_weight.extend_from_slice(&layer.router_weight[e * h..(e + 1) * h]);
                router_bias.push(layer.router_bias[e]);
                experts_w13.push(layer.experts_w13[e].clone());
                experts_w2.push(layer.experts_w2[e].clone());
            }
            next_layers.push(Inkling2WorkingLayer {
                layer_idx: layer.layer_idx,
                in_loop_core: layer.in_loop_core,
                attn_norm: layer.attn_norm.clone(),
                mlp_norm: layer.mlp_norm.clone(),
                wq_du: layer.wq_du.clone(),
                wk_dv: layer.wk_dv.clone(),
                wv_dv: layer.wv_dv.clone(),
                wo_ud: layer.wo_ud.clone(),
                router_weight,
                router_bias,
                experts_w13,
                experts_w2,
                packed_w13: None,
                packed_w2: None,
                causal: layer.causal.clone(),
            });
            kept_per_layer.push(kept);
        }

        let mut derived = self.clone();
        derived.spec = next_spec;
        derived.layers = next_layers;
        Ok((derived, kept_per_layer))
    }

    /// Stage 4: Runs real Straight-Through Estimator (STE) 2-bit QAT on active MoE expert `w2`
    /// projections against calibration activations (`calib_hidden`: `[N][hidden_size]`), minimizing
    /// quantized output distortion `||W_q x - W_ref x||^2` with exact analytical STE gradients.
    pub fn run_ste_2bit_expert_qat(
        &mut self,
        calib_hidden: &[Vec<f32>],
        steps: usize,
        lr: f32,
    ) -> CoreResult<Inkling2SteQatReport> {
        if calib_hidden.is_empty() || steps == 0 || !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config(
                "run_ste_2bit_expert_qat requires non-empty calib_hidden, steps > 0, and finite lr > 0",
            ));
        }
        let h_dim = self.spec.hidden_size;
        let inter = self.spec.intermediate_size;
        for h in calib_hidden {
            if h.len() != h_dim || !h.iter().all(|v| v.is_finite()) {
                return Err(CoreError::InvalidLayout(
                    "calib_hidden vectors must have finite length == hidden_size",
                ));
            }
        }

        let mut ptq_mse_sum = 0.0_f64;
        let mut qat_mse_sum = 0.0_f64;
        let mut sample_count = 0_usize;
        let mut updated_experts = 0_usize;

        let n_threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        for layer in &mut self.layers {
            let n_exp = layer.experts_w2.len();
            if n_exp == 0 {
                continue;
            }
            let chunk_exp = n_exp.div_ceil(n_threads.min(n_exp));
            let layer_stats: Vec<(f64, f64, usize)> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                let w13_ref = &layer.experts_w13;
                for (c_idx, w2_chunk) in layer.experts_w2.chunks_mut(chunk_exp).enumerate() {
                    let start_e = c_idx * chunk_exp;
                    handles.push(s.spawn(move || {
                        let (mut local_ptq, mut local_qat, mut local_cnt) =
                            (0.0_f64, 0.0_f64, 0_usize);
                        for (off, w2_mut) in w2_chunk.iter_mut().enumerate() {
                            let e_idx = start_e + off;
                            let w13 = &w13_ref[e_idx];
                            if w13.len() != 2 * inter * h_dim || w2_mut.len() != h_dim * inter {
                                continue;
                            }
                            let w2_ref = w2_mut.clone();
                            let mut acts: Vec<Vec<f32>> = Vec::with_capacity(calib_hidden.len());
                            let mut targets: Vec<Vec<f32>> = Vec::with_capacity(calib_hidden.len());
                            for x in calib_hidden {
                                let mut a = vec![0.0_f32; inter];
                                for j in 0..inter {
                                    let g_row = &w13[j * h_dim..(j + 1) * h_dim];
                                    let u_row = &w13[(inter + j) * h_dim..(inter + j + 1) * h_dim];
                                    let (mut gv, mut uv) = (0.0_f32, 0.0_f32);
                                    for c in 0..h_dim {
                                        gv += g_row[c] * x[c];
                                        uv += u_row[c] * x[c];
                                    }
                                    let gv_cap = 4.0_f32 * (gv / 4.0_f32).tanh();
                                    let uv_cap = 25.0_f32 * (uv / 25.0_f32).tanh();
                                    a[j] = (gv_cap / (1.0 + (-gv_cap).exp())) * uv_cap;
                                }
                                let mut y = vec![0.0_f32; h_dim];
                                for r in 0..h_dim {
                                    let row = &w2_ref[r * inter..(r + 1) * inter];
                                    let mut acc = 0.0_f32;
                                    for (&w, &av) in row.iter().zip(a.iter()) {
                                        acc += w * av;
                                    }
                                    y[r] = acc;
                                }
                                acts.push(a);
                                targets.push(y);
                            }

                            let eval_mse = |w_cur: &[f32]| -> (f64, Vec<f32>) {
                                let wq = dequantize_2bit_group_symmetric(w_cur);
                                let mut mse = 0.0_f64;
                                let mut grad = vec![0.0_f32; h_dim * inter];
                                let inv = 1.0_f64 / ((calib_hidden.len() * h_dim) as f64);
                                for (a, y_ref) in acts.iter().zip(targets.iter()) {
                                    for r in 0..h_dim {
                                        let row = &wq[r * inter..(r + 1) * inter];
                                        let mut y_q = 0.0_f64;
                                        for (&w, &av) in row.iter().zip(a.iter()) {
                                            y_q += f64::from(w) * f64::from(av);
                                        }
                                        let diff = y_q - f64::from(y_ref[r]);
                                        mse += diff * diff * inv;
                                        let d_y = (2.0 * diff * inv) as f32;
                                        let g_row = &mut grad[r * inter..(r + 1) * inter];
                                        for (g_slot, &av) in g_row.iter_mut().zip(a.iter()) {
                                            *g_slot += d_y * av;
                                        }
                                    }
                                }
                                (mse, grad)
                            };

                            let (mse0, _) = eval_mse(w2_mut);
                            local_ptq += mse0;
                            for _ in 0..steps {
                                let (_, grad) = eval_mse(w2_mut);
                                for (w, g) in w2_mut.iter_mut().zip(grad.iter()) {
                                    *w -= lr * *g;
                                }
                            }
                            let (mse_end, _) = eval_mse(w2_mut);
                            local_qat += mse_end;
                            local_cnt += 1;
                        }
                        (local_ptq, local_qat, local_cnt)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or((0.0, 0.0, 0)))
                    .collect()
            });
            for (p, q, c) in layer_stats {
                ptq_mse_sum += p;
                qat_mse_sum += q;
                sample_count += c;
                updated_experts += c;
            }
        }
        let denom = (sample_count.max(1)) as f64;
        Ok(Inkling2SteQatReport {
            steps_run: steps,
            updated_experts,
            ptq_reconstruction_mse: ptq_mse_sum / denom,
            qat_reconstruction_mse: qat_mse_sum / denom,
        })
    }

    /// Exports edited `Inkling-2` weights + protected mixed-precision plan + optional Stage 2b
    /// `JevMoRDecisionHead` / `ZeroInitGatedWriteback` bundle into a standalone Merkle-verified
    /// `TVQPACK` v1.0 directory with zero silent fallback.
    pub fn export_to_tvqpack(
        &self,
        out_dir: &Path,
        abliteration_patch_sha256: Option<&str>,
        jev_bundle: Option<&HeadBundle>,
    ) -> CoreResult<Inkling2TvqpackReceipt> {
        let lineage = crate::inkling2_fused_tvqpack::Inkling2FusionLineage::with_abliteration(
            abliteration_patch_sha256,
        );
        self.export_to_tvqpack_with_lineage(out_dir, &lineage, jev_bundle)
    }

    /// Exports edited + adapter-merged `Inkling-2` weights with complete Stage 0..4 lineage and
    /// embedded `HeadBundle` (unified `jev_head_sha256 == bundle.content_sha256()`) into a
    /// self-contained `tv-tvqpack-inkling2/v1` standalone package.
    pub fn export_to_tvqpack_with_lineage(
        &self,
        out_dir: &Path,
        lineage: &crate::inkling2_fused_tvqpack::Inkling2FusionLineage,
        jev_bundle: Option<&HeadBundle>,
    ) -> CoreResult<Inkling2TvqpackReceipt> {
        self.spec.validate()?;
        std::fs::create_dir_all(out_dir).map_err(|e| {
            CoreError::IoError(format!(
                "failed to create TVQPACK export dir {}: {e}",
                out_dir.display()
            ))
        })?;

        // 1. Validate protected precision policy natively on Inkling-2 tensor roles via MCKP planner.
        let policy = ProtectedLayerPolicy::inkling2_2bpw_production();
        let make_opts = |scalar_count: u64| -> Vec<CandidateOption> {
            let b_2 = ((scalar_count * 200) / 800).max(16);
            let b_4 = ((scalar_count * 400) / 800).max(32);
            let b_8 = scalar_count.max(64);
            let b_16 = (scalar_count * 2).max(128);
            vec![
                CandidateOption {
                    option_id: "qat_2p00".to_string(),
                    format_id: "tvq.2bit.qat_ste".to_string(),
                    bits_x100: 200,
                    index_bits: u128::from(scalar_count) * 2,
                    bytes_by_domain: BTreeMap::from([("unified:0".to_string(), b_2)]),
                    distortion_loss: 0.035,
                    decode_latency_us: 40,
                },
                CandidateOption {
                    option_id: "int4_4p00".to_string(),
                    format_id: "tvq.int4.awq".to_string(),
                    bits_x100: 400,
                    index_bits: u128::from(scalar_count) * 4,
                    bytes_by_domain: BTreeMap::from([("unified:0".to_string(), b_4)]),
                    distortion_loss: 0.008,
                    decode_latency_us: 60,
                },
                CandidateOption {
                    option_id: "fp8_8p00".to_string(),
                    format_id: "tvq.fp8.e4m3".to_string(),
                    bits_x100: 800,
                    index_bits: u128::from(scalar_count) * 8,
                    bytes_by_domain: BTreeMap::from([("unified:0".to_string(), b_8)]),
                    distortion_loss: 0.001,
                    decode_latency_us: 90,
                },
                CandidateOption {
                    option_id: "bf16_16p00".to_string(),
                    format_id: "tvq.bf16".to_string(),
                    bits_x100: 1600,
                    index_bits: u128::from(scalar_count) * 16,
                    bytes_by_domain: BTreeMap::from([("unified:0".to_string(), b_16)]),
                    distortion_loss: 0.0,
                    decode_latency_us: 120,
                },
            ]
        };

        let mut plan_items = Vec::new();
        let mut total_budget_bytes = 0_u64;
        let mut push_item = |id: String, layer_idx: u32, scalars: usize| {
            let role = LayerRoleKind::classify_tensor_name(&id);
            let sc = (scalars as u64).max(64);
            let min_bpw = policy.min_bpw_x100_for_role(role);
            let target_bpw = if matches!(role, LayerRoleKind::MoeExpertFfn) {
                200
            } else {
                min_bpw
            };
            total_budget_bytes =
                total_budget_bytes.saturating_add(((sc * u64::from(target_bpw)) / 800).max(128));
            plan_items.push(ProtectedDecisionItem {
                role,
                item: DecisionItem {
                    item_id: id,
                    layer_idx,
                    role: format!("{role:?}"),
                    scalar_count: sc,
                    options: make_opts(sc),
                },
            });
        };

        push_item(
            "model.llm.tok_embeddings.weight".to_string(),
            0,
            self.embed_tokens.len(),
        );
        push_item(
            "model.llm.lm_head.weight".to_string(),
            0,
            self.lm_head.len(),
        );
        push_item("jev_head.writeback_gate".to_string(), 0, 2048);
        for l in &self.layers {
            let li = l.layer_idx as u32;
            push_item(
                format!("model.llm.layers.{li}.attn.wq_du.weight"),
                li,
                l.wq_du.len(),
            );
            push_item(
                format!("model.llm.layers.{li}.attn.wo_ud.weight"),
                li,
                l.wo_ud.len(),
            );
            push_item(
                format!("model.llm.layers.{li}.mlp.gate.weight"),
                li,
                l.router_weight.len(),
            );
            let exp_scalars: usize = l.experts_w13.iter().map(Vec::len).sum::<usize>()
                + l.experts_w2.iter().map(Vec::len).sum::<usize>();
            push_item(
                format!("model.llm.layers.{li}.mlp.experts.w13_w2"),
                li,
                exp_scalars,
            );
        }

        let constraints = PlanConstraints {
            ceilings: vec![MemoryDomainCeiling {
                domain: MemoryDomainId("unified:0".to_string()),
                ceiling_bytes: total_budget_bytes.saturating_add(4096),
                reserve_bytes: 0,
            }],
            fixed_allocations: Vec::new(),
            bit_ceiling: None,
            required_context_tokens: self.spec.context_baseline_tokens,
            required_concurrency: 1,
            required_router_top_k: self.spec.num_experts_per_tok as u32,
            excluded_choices: std::collections::BTreeSet::new(),
            max_iterations: 64,
        };
        let cancel = CancelToken::new();
        let planned = build_family_mixed_precision_plan(
            ModelFamilyPlanProfile::Inkling2,
            plan_items,
            &constraints,
            &policy,
            &cancel,
        )?;

        // 2. Pack complete self-contained fused payload (`TVQINK2F`: 2-bit quantized experts +
        // protected weights + full embedded `HeadBundle` with unified `bundle.content_sha256()`).
        let (payload, jev_head_sha256, writeback_enabled, wb_site, wb_alpha) =
            crate::inkling2_fused_tvqpack::encode_inkling2_fused_payload(self, jev_bundle)?;
        let jev_head_source = jev_head_sha256.as_ref().map(|_| "embedded".to_string());
        let writeback_layer = wb_site.as_ref().map(|s| s.layer);
        let writeback_pass = wb_site.as_ref().map(|s| s.pass);
        let quant_codec = if lineage.quant_codec.trim().is_empty() {
            crate::inkling2_fused_tvqpack::INKLING2_FUSED_QUANT_CODEC.to_string()
        } else {
            lineage.quant_codec.clone()
        };

        let payload_sha256 = sha256_hex(&payload);
        std::fs::write(out_dir.join("payload.tvq"), &payload)
            .map_err(|e| CoreError::IoError(format!("failed writing payload.tvq: {e}")))?;

        let mut merkle_pages = Vec::new();
        for chunk in payload.chunks(16 * 1024) {
            merkle_pages.push(sha256_hex(chunk));
        }
        let merkle_json = serde_json::to_vec_pretty(&merkle_pages)
            .map_err(|e| CoreError::IoError(format!("serialize merkle.mrkl: {e}")))?;
        std::fs::write(out_dir.join("merkle.mrkl"), &merkle_json)
            .map_err(|e| CoreError::IoError(format!("failed writing merkle.mrkl: {e}")))?;

        let tokenizer_sha256 = if let Some(tok_bytes) = self.tokenizer_json_bytes.as_deref() {
            std::fs::write(out_dir.join("tokenizer.json"), tok_bytes)
                .map_err(|e| CoreError::IoError(format!("failed writing tokenizer.json: {e}")))?;
            Some(sha256_hex(tok_bytes))
        } else {
            None
        };

        let gb = 1024.0_f64 * 1024.0 * 1024.0;
        let receipt_stub = serde_json::json!({
            "schema": crate::inkling2_fused_tvqpack::INKLING2_FUSED_TVQPACK_SCHEMA,
            "model_type": self.spec.model_type,
            "source_format": self.source_format,
            "base_sha256": self.base_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "context_baseline_tokens": self.spec.context_baseline_tokens,
            "physical_layers": self.spec.num_hidden_layers,
            "effective_layers_3pass": self.spec.effective_layer_count(self.spec.num_passes),
            "active_experts": self.spec.n_routed_experts,
            "abliteration_patch_sha256": lineage.abliteration_patch_sha256,
            "sft_adapter_sha256": lineage.sft_adapter_sha256,
            "rl_adapter_sha256": lineage.rl_adapter_sha256,
            "adapter_sha256": lineage.merged_adapter_sha256,
            "quant_codec": quant_codec,
            "jev_head_sha256": jev_head_sha256,
            "jev_head_source": jev_head_source,
            "writeback_enabled": writeback_enabled,
            "writeback_layer": writeback_layer,
            "writeback_pass": writeback_pass,
            "writeback_gate_alpha": wb_alpha,
            "protected_layers_verified": planned.protected_item_count,
            "moe_expert_layers_2bpw": planned.moe_expert_item_count,
            "payload_sha256": payload_sha256,
            "merkle_root_sha256": sha256_hex(&merkle_json),
            "choices": planned.plan.choices.iter().map(|c| serde_json::json!({
                "item_id": c.item_id,
                "option_id": c.option_id,
                "bits_x100": c.bits_x100,
            })).collect::<Vec<_>>(),
        });
        let manifest_bytes = serde_json::to_vec_pretty(&receipt_stub)
            .map_err(|e| CoreError::IoError(format!("serialize quant.manifest.json: {e}")))?;
        let manifest_sha256 = sha256_hex(&manifest_bytes);
        std::fs::write(out_dir.join("quant.manifest.json"), &manifest_bytes)
            .map_err(|e| CoreError::IoError(format!("failed writing quant.manifest.json: {e}")))?;

        Ok(Inkling2TvqpackReceipt {
            schema: crate::inkling2_fused_tvqpack::INKLING2_FUSED_TVQPACK_SCHEMA.to_string(),
            model_type: self.spec.model_type.clone(),
            source_format: self.source_format,
            base_sha256: self.base_sha256.clone(),
            context_baseline_tokens: self.spec.context_baseline_tokens,
            physical_layers: self.spec.num_hidden_layers,
            effective_layers_3pass: self.spec.effective_layer_count(self.spec.num_passes),
            active_experts: self.spec.n_routed_experts,
            abliteration_patch_sha256: lineage.abliteration_patch_sha256.clone(),
            sft_adapter_sha256: lineage.sft_adapter_sha256.clone(),
            rl_adapter_sha256: lineage.rl_adapter_sha256.clone(),
            adapter_sha256: lineage.merged_adapter_sha256.clone(),
            quant_codec,
            jev_head_sha256,
            jev_head_source,
            writeback_enabled,
            writeback_layer,
            writeback_pass,
            writeback_gate_alpha: wb_alpha,
            protected_layers_verified: planned.protected_item_count,
            moe_expert_layers_2bpw: planned.moe_expert_item_count,
            manifest_sha256,
            payload_sha256,
            estimated_128e_2bpw_gib: self.spec.estimate_2bpw_tvqpack_bytes(128) as f64 / gb,
            estimated_k96_2bpw_gib: self.spec.estimate_2bpw_tvqpack_bytes(96) as f64 / gb,
            estimated_k64_2bpw_gib: self.spec.estimate_2bpw_tvqpack_bytes(64) as f64 / gb,
        })
    }
}

fn discover_safetensors_shards(dir: &Path) -> CoreResult<Vec<std::path::PathBuf>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)
        .map_err(|e| CoreError::IoError(format!("read_dir {}: {e}", dir.display())))?
    {
        let p = entry
            .map_err(|e| CoreError::IoError(format!("dir entry: {e}")))?
            .path();
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !n.starts_with("mtp."))
        {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

/// Decodes an official NVIDIA ModelOpt NVFP4 packed tensor (`U8` 2×FP4-E2M1 nibbles per byte,
/// 16-element block scales in `F8_E4M3`, and optional global FP32 `weight_scale_2`) into FP32.
pub fn decode_modelopt_nvfp4_to_f32(
    packed_u8: &[u8],
    block_scales_fp8_e4m3: &[u8],
    global_scale_2: f32,
    expected_elements: usize,
) -> CoreResult<Vec<f32>> {
    if packed_u8.len() * 2 < expected_elements {
        return Err(CoreError::ArtifactCorrupted(
            "ModelOpt NVFP4 packed U8 tensor shorter than expected element count",
        ));
    }
    let expected_blocks = expected_elements.div_ceil(16);
    if block_scales_fp8_e4m3.len() < expected_blocks {
        return Err(CoreError::ArtifactCorrupted(
            "ModelOpt NVFP4 weight_scale FP8_E4M3 tensor shorter than expected block count",
        ));
    }
    if !global_scale_2.is_finite() {
        return Err(CoreError::NumericalFault(
            "ModelOpt NVFP4 weight_scale_2 is non-finite",
        ));
    }
    let mut out = Vec::with_capacity(expected_elements);
    for idx in 0..expected_elements {
        let byte = packed_u8[idx / 2];
        let nibble = if idx % 2 == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        };
        let block_scale = fp8_e4m3_to_f32(block_scales_fp8_e4m3[idx / 16]);
        out.push(fp4_e2m1_to_f32(nibble) * block_scale * global_scale_2);
    }
    Ok(out)
}

/// Decodes an official `Inkling-2` MXFP8 (`F8_E4M3` data + `U8` UE8M0 32-element block scales)
/// tensor into FP32 (used by layers `20..23` in `thinkingmachines/Inkling-2-Mini`).
pub fn decode_mxfp8_ue8m0_to_f32(
    fp8_bytes: &[u8],
    ue8m0_scales: &[u8],
    expected_elements: usize,
) -> CoreResult<Vec<f32>> {
    if fp8_bytes.len() < expected_elements {
        return Err(CoreError::ArtifactCorrupted(
            "MXFP8 FP8_E4M3 tensor shorter than expected element count",
        ));
    }
    let expected_blocks = expected_elements.div_ceil(32);
    if ue8m0_scales.len() < expected_blocks {
        return Err(CoreError::ArtifactCorrupted(
            "MXFP8 UE8M0 scale tensor shorter than expected 32-element block count",
        ));
    }
    let mut out = Vec::with_capacity(expected_elements);
    for idx in 0..expected_elements {
        let e = ue8m0_scales[idx / 32];
        let scale = if e == 0 {
            0.0_f32
        } else {
            f32::from_bits(u32::from(e) << 23)
        };
        out.push(fp8_e4m3_to_f32(fp8_bytes[idx]) * scale);
    }
    Ok(out)
}

fn find_raw_tensor<'a>(
    raw_shards: &'a [Vec<u8>],
    parsed_shards: &'a [ParsedSafeTensors],
    name: &str,
) -> Option<(&'a ParsedSafeTensors, &'a [u8], &'a [u8])> {
    for (sf, raw) in parsed_shards.iter().zip(raw_shards.iter()) {
        if let Some(entry) = sf.entries.get(name) {
            let base = 8 + sf.header_len;
            if let Some(slice) = raw.get(base + entry.data_start..base + entry.data_end) {
                return Some((sf, raw.as_slice(), slice));
            }
        }
    }
    None
}

fn decode_stacked_hf_experts_tensor(
    raw_shards: &[Vec<u8>],
    parsed_shards: &[ParsedSafeTensors],
    weight_name: &str,
    n_experts: usize,
    each_elements: usize,
) -> CoreResult<Option<Vec<Vec<f32>>>> {
    let Some((sf, raw, raw_bytes)) = find_raw_tensor(raw_shards, parsed_shards, weight_name) else {
        return Ok(None);
    };
    let entry = sf
        .entries
        .get(weight_name)
        .ok_or(CoreError::ArtifactCorrupted("missing tensor entry"))?;
    let total_elements = n_experts * each_elements;
    let alt_scale_name = format!("{weight_name}_scale");
    let scale_name = weight_name
        .strip_suffix(".weight")
        .map(|p| format!("{p}.weight_scale"));

    if let Some((_, _, scale_bytes)) = find_raw_tensor(raw_shards, parsed_shards, &alt_scale_name)
        .or_else(|| {
            scale_name
                .as_deref()
                .and_then(|n| find_raw_tensor(raw_shards, parsed_shards, n))
        })
    {
        // Case A: MXFP8 (F8_E4M3 data + U8 UE8M0 block-32 scales, layers 20..23 of Inkling-2-Mini).
        if raw_bytes.len() == total_elements && format!("{:?}", entry.dtype) == "FP8E4M3" {
            let block_each = each_elements.div_ceil(32);
            if scale_bytes.len() < n_experts * block_each {
                return Err(CoreError::ArtifactCorrupted(
                    "HF Inkling-2 stacked MXFP8 expert scale shorter than expected",
                ));
            }
            let mut results: Vec<CoreResult<Vec<f32>>> = (0..n_experts)
                .map(|_| Err(CoreError::ArtifactCorrupted("uninitialized")))
                .collect();
            std::thread::scope(|s| {
                let n_threads = std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(4)
                    .min(n_experts.max(1));
                let chunk_exp = n_experts.div_ceil(n_threads);
                for (t_idx, slot_chunk) in results.chunks_mut(chunk_exp).enumerate() {
                    let start_e = t_idx * chunk_exp;
                    s.spawn(move || {
                        for (off, slot) in slot_chunk.iter_mut().enumerate() {
                            let e = start_e + off;
                            let rb = &raw_bytes[e * each_elements..(e + 1) * each_elements];
                            let sb = &scale_bytes[e * block_each..(e + 1) * block_each];
                            *slot = decode_mxfp8_ue8m0_to_f32(rb, sb, each_elements);
                        }
                    });
                }
            });
            let mut out = Vec::with_capacity(n_experts);
            for r in results {
                out.push(r?);
            }
            return Ok(Some(out));
        }

        // Case B: NVFP4 (U8 2xFP4 + F8_E4M3 block-16 scales + per-expert amax/outer_scale_denominator or scalar weight_scale_2).
        let amax_name = format!("{weight_name}_amax");
        let denom_name = format!("{weight_name}_outer_scale_denominator");
        let alt_scale2_name = format!("{weight_name}_scale_2");
        let scale2_name = weight_name
            .strip_suffix(".weight")
            .map(|p| format!("{p}.weight_scale_2"));

        let per_expert_scale2: Vec<f32> = if let (Some((a_sf, a_raw, _)), Some((d_sf, d_raw, _))) = (
            find_raw_tensor(raw_shards, parsed_shards, &amax_name),
            find_raw_tensor(raw_shards, parsed_shards, &denom_name),
        ) {
            let amax_vals = a_sf.tensor_as_f32_checked(a_raw, &amax_name)?;
            let denom = d_sf
                .tensor_as_f32_checked(d_raw, &denom_name)?
                .first()
                .copied()
                .unwrap_or(1.0);
            if !denom.is_finite() || denom <= 0.0 {
                return Err(CoreError::NumericalFault(
                    "Inkling-2 NVFP4 outer_scale_denominator must be finite and > 0",
                ));
            }
            if amax_vals.len() >= n_experts {
                amax_vals[..n_experts].iter().map(|&a| a / denom).collect()
            } else {
                let s = amax_vals.first().copied().unwrap_or(denom) / denom;
                vec![s; n_experts]
            }
        } else if let Some((s2_sf, s2_raw, _)) =
            find_raw_tensor(raw_shards, parsed_shards, &alt_scale2_name).or_else(|| {
                scale2_name
                    .as_deref()
                    .and_then(|n| find_raw_tensor(raw_shards, parsed_shards, n))
            })
        {
            let k = if s2_sf.entries.contains_key(&alt_scale2_name) {
                alt_scale2_name.as_str()
            } else {
                scale2_name.as_deref().unwrap_or(alt_scale2_name.as_str())
            };
            let s = s2_sf
                .tensor_as_f32_checked(s2_raw, k)?
                .first()
                .copied()
                .unwrap_or(1.0);
            vec![s; n_experts]
        } else {
            vec![1.0_f32; n_experts]
        };

        let packed_each = each_elements.div_ceil(2);
        let block_each = each_elements.div_ceil(16);
        if raw_bytes.len() < n_experts * packed_each || scale_bytes.len() < n_experts * block_each {
            return Err(CoreError::ArtifactCorrupted(
                "HF Inkling-2 stacked NVFP4 expert weight/scale shorter than expected",
            ));
        }
        let mut results: Vec<CoreResult<Vec<f32>>> = (0..n_experts)
            .map(|_| Err(CoreError::ArtifactCorrupted("uninitialized")))
            .collect();
        std::thread::scope(|s| {
            let n_threads = std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(4)
                .min(n_experts.max(1));
            let chunk_exp = n_experts.div_ceil(n_threads);
            let scale2_ref = &per_expert_scale2;
            for (t_idx, slot_chunk) in results.chunks_mut(chunk_exp).enumerate() {
                let start_e = t_idx * chunk_exp;
                s.spawn(move || {
                    for (off, slot) in slot_chunk.iter_mut().enumerate() {
                        let e = start_e + off;
                        let rb = &raw_bytes[e * packed_each..(e + 1) * packed_each];
                        let sb = &scale_bytes[e * block_each..(e + 1) * block_each];
                        *slot = decode_modelopt_nvfp4_to_f32(rb, sb, scale2_ref[e], each_elements);
                    }
                });
            }
        });
        let mut out = Vec::with_capacity(n_experts);
        for r in results {
            out.push(r?);
        }
        return Ok(Some(out));
    }

    let flat = sf.tensor_as_f32_checked(raw, weight_name)?;
    if flat.len() < total_elements {
        return Err(CoreError::ArtifactCorrupted(
            "HF Inkling-2 stacked expert tensor shorter than expected topology dimensions",
        ));
    }
    let mut out = Vec::with_capacity(n_experts);
    for e in 0..n_experts {
        out.push(flat[e * each_elements..(e + 1) * each_elements].to_vec());
    }
    Ok(Some(out))
}

fn decode_hf_tensor_bf16_or_nvfp4(
    raw_shards: &[Vec<u8>],
    parsed_shards: &[ParsedSafeTensors],
    weight_name: &str,
    expected_elements: usize,
) -> CoreResult<Option<Vec<f32>>> {
    let Some((sf, raw, raw_bytes)) = find_raw_tensor(raw_shards, parsed_shards, weight_name) else {
        return Ok(None);
    };
    let alt_scale_name = format!("{weight_name}_scale");
    let scale_name = weight_name
        .strip_suffix(".weight")
        .map(|p| format!("{p}.weight_scale"));
    let alt_scale2_name = format!("{weight_name}_scale_2");
    let scale2_name = weight_name
        .strip_suffix(".weight")
        .map(|p| format!("{p}.weight_scale_2"));

    if let Some((_, _, scale_bytes)) = find_raw_tensor(raw_shards, parsed_shards, &alt_scale_name)
        .or_else(|| {
            scale_name
                .as_deref()
                .and_then(|n| find_raw_tensor(raw_shards, parsed_shards, n))
        })
    {
        let scale2 = if let Some((s2_sf, s2_raw, _)) =
            find_raw_tensor(raw_shards, parsed_shards, &alt_scale2_name).or_else(|| {
                scale2_name
                    .as_deref()
                    .and_then(|n| find_raw_tensor(raw_shards, parsed_shards, n))
            }) {
            let k = if s2_sf.entries.contains_key(&alt_scale2_name) {
                alt_scale2_name.as_str()
            } else {
                scale2_name.as_deref().unwrap_or(alt_scale2_name.as_str())
            };
            s2_sf
                .tensor_as_f32_checked(s2_raw, k)?
                .first()
                .copied()
                .unwrap_or(1.0)
        } else {
            1.0
        };
        return Ok(Some(decode_modelopt_nvfp4_to_f32(
            raw_bytes,
            scale_bytes,
            scale2,
            expected_elements,
        )?));
    }
    let vals = sf.tensor_as_f32_checked(raw, weight_name)?;
    if vals.len() < expected_elements {
        return Err(CoreError::ArtifactCorrupted(
            "HF Inkling-2 expert tensor shorter than expected topology dimensions",
        ));
    }
    Ok(Some(vals))
}

type DecodedExpertPair = (Vec<Vec<f32>>, Vec<Vec<f32>>);

fn decode_hf_experts_layer(
    raw_shards: &[Vec<u8>],
    parsed_shards: &[ParsedSafeTensors],
    layer_prefix: &str,
    n_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> CoreResult<DecodedExpertPair> {
    let w13_each = 2 * intermediate_size * hidden_size;
    let w2_each = hidden_size * intermediate_size;

    // 1. Stacked expert tensor layout (BF16, ModelOpt/Inkling-2 NVFP4 with amax_denominator, or MXFP8 UE8M0).
    if let (Some(w13_raw), Some(w2)) = (
        decode_stacked_hf_experts_tensor(
            raw_shards,
            parsed_shards,
            &format!("{layer_prefix}.mlp.experts.w13_weight"),
            n_experts,
            w13_each,
        )?,
        decode_stacked_hf_experts_tensor(
            raw_shards,
            parsed_shards,
            &format!("{layer_prefix}.mlp.experts.w2_weight"),
            n_experts,
            w2_each,
        )?,
    ) {
        let w13 = w13_raw
            .into_iter()
            .map(|e| {
                crate::inkling2_hf_causal_load::deinterleave_hf_w13_gate_up(
                    &e,
                    intermediate_size,
                    hidden_size,
                )
            })
            .collect();
        return Ok((w13, w2));
    }

    // 2. Per-expert tensor layout (`mlp.experts.{e}.{w13_weight,w2_weight}` or `gate_proj/up_proj/down_proj`).
    let mut w13 = Vec::with_capacity(n_experts);
    let mut w2 = Vec::with_capacity(n_experts);
    let single_each = intermediate_size * hidden_size;
    for e in 0..n_experts {
        let ep = format!("{layer_prefix}.mlp.experts.{e}");
        let e_w13 = if let Some(v) = decode_hf_tensor_bf16_or_nvfp4(
            raw_shards,
            parsed_shards,
            &format!("{ep}.w13_weight"),
            w13_each,
        )? {
            crate::inkling2_hf_causal_load::deinterleave_hf_w13_gate_up(
                &v[..w13_each],
                intermediate_size,
                hidden_size,
            )
        } else if let (Some(g), Some(u)) = (
            decode_hf_tensor_bf16_or_nvfp4(
                raw_shards,
                parsed_shards,
                &format!("{ep}.gate_proj.weight"),
                single_each,
            )?,
            decode_hf_tensor_bf16_or_nvfp4(
                raw_shards,
                parsed_shards,
                &format!("{ep}.up_proj.weight"),
                single_each,
            )?,
        ) {
            let mut merged = Vec::with_capacity(w13_each);
            merged.extend_from_slice(&g[..single_each]);
            merged.extend_from_slice(&u[..single_each]);
            merged
        } else {
            return Err(CoreError::ArtifactCorrupted(
                "missing Inkling-2 HF MoE expert w13/gate_proj+up_proj weight (refusing silent zero-fill)",
            ));
        };
        let e_w2 = decode_hf_tensor_bf16_or_nvfp4(
            raw_shards,
            parsed_shards,
            &format!("{ep}.w2_weight"),
            w2_each,
        )?
        .or(decode_hf_tensor_bf16_or_nvfp4(
            raw_shards,
            parsed_shards,
            &format!("{ep}.down_proj.weight"),
            w2_each,
        )?)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing Inkling-2 HF MoE expert w2/down_proj weight (refusing silent zero-fill)",
        ))?;
        w13.push(e_w13[..w13_each].to_vec());
        w2.push(e_w2[..w2_each].to_vec());
    }
    Ok((w13, w2))
}

fn dequantize_2bit_group_symmetric(weights: &[f32]) -> Vec<f32> {
    let fmt = crate::inkling2_group_quant::Inkling2ExpertQuantFormat::default_from_env();
    crate::inkling2_group_quant::quantize_dequantize_group32_ste(weights, fmt)
}

/// Deterministic symmetric 2-bit packer (`{-1.5, -0.5, +0.5, +1.5} * scale`) packing 4 weights/byte.
#[must_use]
pub fn quantize_2bit_group_symmetric(weights: &[f32]) -> (Vec<u8>, f32) {
    let amax = weights
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let scale = if amax > 0.0 { amax / 1.5 } else { 1.0 };
    let inv = 1.0 / scale;
    let mut packed = vec![0_u8; weights.len().div_ceil(4)];
    for (i, &w) in weights.iter().enumerate() {
        let q = (w * inv).clamp(-1.5, 1.5);
        let code: u8 = if q < -1.0 {
            0
        } else if q < 0.0 {
            1
        } else if q < 1.0 {
            2
        } else {
            3
        };
        packed[i / 4] |= code << ((i % 4) * 2);
    }
    (packed, scale)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_official_inkling2_mini_hf_config_and_estimates_2bpw_sizes() {
        let sample = br#"{
          "model_type": "inkling2_loop",
          "text_config": {
            "model_max_length": 1048576,
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 1152,
            "route_scale": 8.0,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
          }
        }"#;
        let spec = Inkling2TopologySpec::from_hf_config_json(sample).unwrap();
        assert_eq!(spec.effective_layer_count(3), 48);
        assert_eq!(spec.context_baseline_tokens, 1_048_576);
        let gb = 1024.0_f64.powi(3);
        let s128 = spec.estimate_2bpw_tvqpack_bytes(128) as f64 / gb;
        let s96 = spec.estimate_2bpw_tvqpack_bytes(96) as f64 / gb;
        let s64 = spec.estimate_2bpw_tvqpack_bytes(64) as f64 / gb;
        assert!(s128 > s96 && s96 > s64);
        assert!((5.0..=9.0).contains(&s96), "k96 2bpw GiB={s96:.2}");
        assert!((3.5..=7.0).contains(&s64), "k64 2bpw GiB={s64:.2}");
    }

    #[test]
    fn compact_inkling2_exports_standalone_tvqpack_with_protected_policy() {
        let working =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
        let tmp = std::env::temp_dir().join(format!("tv_ink2_tvqpack_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let receipt = working
            .export_to_tvqpack(&tmp, Some("abc123"), None)
            .unwrap();
        assert_eq!(receipt.context_baseline_tokens, 1_048_576);
        assert_eq!(receipt.effective_layers_3pass, 10);
        assert!(receipt.protected_layers_verified >= 15);
        assert_eq!(receipt.moe_expert_layers_2bpw, 6);
        assert!(tmp.join("payload.tvq").is_file());
        assert!(tmp.join("merkle.mrkl").is_file());
        assert!(tmp.join("quant.manifest.json").is_file());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn modelopt_nvfp4_decode_pruning_ste_2bit_qat_and_fail_closed_missing_experts() {
        // 1. ModelOpt NVFP4 dequantizer: 16 nibbles (code 0x2 => +1.0, code 0xA => -1.0) * scale_fp8(1.0) * scale2(0.5)
        let packed = vec![0xA2_u8; 8]; // alternating +1.0, -1.0
        let fp8_one: u8 = 0x38; // FP8 E4M3 1.0
        let decoded = decode_modelopt_nvfp4_to_f32(&packed, &[fp8_one], 0.5, 16).unwrap();
        assert_eq!(decoded.len(), 16);
        assert!((decoded[0] - 0.5).abs() < 1e-6);
        assert!((decoded[1] + 0.5).abs() < 1e-6);
        // Truncated scale buffer must fail closed.
        assert!(decode_modelopt_nvfp4_to_f32(&packed, &[], 0.5, 16).is_err());

        // 2. Reversible k96/k64 expert pruning + Stage 4 2-bit STE QAT lowers MSE and mutates payload SHA-256.
        let base =
            Inkling2WorkingWeights::build_compact_native(16, 4, 1, 3, 3, 8, 2, 8, 32).unwrap();
        let (mut pruned, kept) = base.derive_pruned_experts(4).unwrap();
        assert_eq!(pruned.spec.n_routed_experts, 4);
        assert_eq!(kept.len(), 4);
        assert!(kept.iter().all(|k| k.len() == 4));

        let tmp1 = std::env::temp_dir().join(format!("tv_ink2_ptq_{}", std::process::id()));
        let tmp2 = std::env::temp_dir().join(format!("tv_ink2_qat_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp1);
        let _ = std::fs::remove_dir_all(&tmp2);
        let r_ptq = pruned.export_to_tvqpack(&tmp1, None, None).unwrap();

        let calib: Vec<Vec<f32>> = (0..6)
            .map(|s| {
                (0..16)
                    .map(|i| (((s * 7 + i * 3) % 11) as f32 - 5.0) * 0.25)
                    .collect()
            })
            .collect();
        let qat = pruned.run_ste_2bit_expert_qat(&calib, 25, 0.4).unwrap();
        assert!(qat.updated_experts > 0);
        assert!(
            qat.qat_reconstruction_mse < qat.ptq_reconstruction_mse,
            "Stage 4 STE 2-bit QAT must strictly reduce quantized MSE: ptq={} qat={}",
            qat.ptq_reconstruction_mse,
            qat.qat_reconstruction_mse
        );
        let r_qat = pruned.export_to_tvqpack(&tmp2, None, None).unwrap();
        assert_ne!(
            r_ptq.payload_sha256, r_qat.payload_sha256,
            "STE QAT update must change exported TVQPACK payload SHA-256"
        );
        let _ = std::fs::remove_dir_all(&tmp1);
        let _ = std::fs::remove_dir_all(&tmp2);

        // 3. Negative control: missing HF experts must fail closed (never zero-fill).
        let err = decode_hf_experts_layer(&[], &[], "model.llm.layers.0", 2, 16, 8).unwrap_err();
        assert!(matches!(err, CoreError::ArtifactCorrupted(_)));
    }
}
