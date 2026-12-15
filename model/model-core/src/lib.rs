//! `tensvode-model-core` — Unified hybrid model execution across all 5 security task contracts
//! and on-demand zero-leak `LayerTapSpec` / `HiddenTapBuffer` activation probes.

pub mod qwen4_hybrid;
pub mod site_budget;

pub use qwen4_hybrid::{
    Qwen4DecoderLayer, Qwen4GqaKvCache, Qwen4HybridModel, Qwen4HybridState, Qwen4LayerKind,
    Qwen4PartialRopeGqaLayer, Qwen4StagedOutput, Qwen4TokenMixer,
};
pub use site_budget::{
    AvailableSiteDescriptor, ExecutionSiteSpec, MissingPolicy, ObserverBudgetAllocation,
    TapBudgetLimits, TapBudgetPlan, TapBudgetPlanner, TapObserverRequest, TokenSelector,
};

use std::collections::BTreeMap;
use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_attention::GqaAttentionLayer;
use tensvode_model_config::ModelConfig;
use tensvode_model_embedding::TokenEmbedding;
use tensvode_model_ffn::SwiGluFfn;
use tensvode_model_head::{PoolingStrategy, SecurityTaskHeads};
use tensvode_model_linear::LinearLayer;
use tensvode_model_norm::RmsNormLayer;
use tensvode_model_recurrent::LinearRecurrentLayer;
use tensvode_model_state::MaterializedModelState;

/// Selective activation probe specification (default off -> zero extra copy or memory overhead).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerTapSpec {
    pub capture_final_norm: bool,
    pub capture_layers: Vec<usize>,
    pub max_capture_floats: usize,
}

#[derive(Clone, Debug, Default)]
pub struct HiddenTapBuffer {
    pub final_norm_hidden: Option<Vec<f32>>,
    pub layer_activations: BTreeMap<usize, Vec<f32>>,
}

/// Staged output of a speculative or prefill forward step over `step_tokens` starting from `base_state`.
#[derive(Clone, Debug)]
pub struct StagedForwardOutput {
    pub step_len: usize,
    pub vocab_size: usize,
    pub lm_logits: Vec<f32>,
    pub final_hidden: Vec<f32>,
    pub staged_gqa_k: Vec<Vec<f32>>,
    pub staged_gqa_v: Vec<Vec<f32>>,
    /// Per recurrent layer: trajectory of length `step_len`, where index `idx` is exact state after `step_tokens[0..=idx]`.
    pub staged_recurrent_trajectories: Vec<Vec<Vec<f32>>>,
}

impl StagedForwardOutput {
    /// Slices and commits exact materialized state at 0-based `slot_idx` (e.g. `slot_idx = accepted_a`
    /// after consuming `[frontier_token, c_1,..., c_a]`, yielding `M' = M + 1 + slot_idx`)!
    pub fn commit_at_slot(
        &self,
        base_state: &MaterializedModelState,
        slot_idx: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> CoreResult<MaterializedModelState> {
        if slot_idx >= self.step_len {
            return Err(CoreError::InvalidLayout(
                "commit_at_slot exceeds executed step_len",
            ));
        }
        let new_m = base_state.materialized_len + slot_idx + 1;
        let kv_stride = num_kv_heads * head_dim;
        let keep_floats = new_m * kv_stride;

        let mut gqa_k = Vec::with_capacity(self.staged_gqa_k.len());
        let mut gqa_v = Vec::with_capacity(self.staged_gqa_v.len());
        for (k_vec, v_vec) in self.staged_gqa_k.iter().zip(self.staged_gqa_v.iter()) {
            if k_vec.len() < keep_floats || v_vec.len() < keep_floats {
                return Err(CoreError::InvalidLayout(
                    "staged GQA KV buffer shorter than commit slot requirement",
                ));
            }
            gqa_k.push(k_vec[..keep_floats].to_vec());
            gqa_v.push(v_vec[..keep_floats].to_vec());
        }

        let mut recurrent_h = Vec::with_capacity(self.staged_recurrent_trajectories.len());
        for traj in &self.staged_recurrent_trajectories {
            if slot_idx >= traj.len() {
                return Err(CoreError::InvalidLayout(
                    "staged recurrent trajectory shorter than commit slot requirement",
                ));
            }
            recurrent_h.push(traj[slot_idx].clone());
        }

        Ok(MaterializedModelState {
            materialized_len: new_m,
            gqa_k,
            gqa_v,
            recurrent_h,
        })
    }
}

/// Complete hybrid GQA + LinearRecurrent security model (`tv-micro-sec-hybrid` and larger variants).
#[derive(Clone, Debug)]
pub struct HybridSecurityModel {
    pub config: ModelConfig,
    pub embedding: TokenEmbedding,
    pub gqa_blocks: Vec<(RmsNormLayer, GqaAttentionLayer, RmsNormLayer, SwiGluFfn)>,
    pub recurrent_blocks: Vec<(RmsNormLayer, LinearRecurrentLayer, RmsNormLayer, SwiGluFfn)>,
    pub final_norm: RmsNormLayer,
    pub heads: SecurityTaskHeads,
}

impl HybridSecurityModel {
    /// Deterministically constructs the frozen `Tier-0` (`tv-micro-sec-hybrid`) golden fixture
    /// from seed `0x5456_2026_0016` with normalized small weights.
    #[must_use]
    pub fn deterministic_tier0_fixture() -> Self {
        Self::build_deterministic_unchecked(ModelConfig::tier0_micro_sec_hybrid(), 0x5456_2026_0016)
    }

    /// Validates `cfg` and deterministically instantiates a `HybridSecurityModel` from any valid
    /// `ModelConfig`, supporting both pure Transformer models (`num_recurrent_layers == 0`, such as
    /// Qwen2.5, Llama-3.2, and ModernBERT) and hybrid GQA + Recurrent models (`num_recurrent_layers > 0`).
    pub fn from_config_deterministic(cfg: ModelConfig, seed: u64) -> CoreResult<Self> {
        Self::validate_config(&cfg)?;
        let effective_seed = if seed == 0 { 0x5456_2026_0016 } else { seed };
        Ok(Self::build_deterministic_unchecked(cfg, effective_seed))
    }

    /// Fast zero-initialized model skeleton for immediate external weight loading (HF safetensors
    /// or GGUF), avoiding billions of throwaway PRNG floats on large models while keeping small
    /// auxiliary security heads deterministically initialized.
    pub fn from_config_for_weight_load(cfg: ModelConfig, seed: u64) -> CoreResult<Self> {
        Self::validate_config(&cfg)?;
        let effective_seed = if seed == 0 { 0x5456_2026_0016 } else { seed };
        Ok(Self::build_zeroed_for_load_unchecked(cfg, effective_seed))
    }

    /// Zero-weight metadata shell for direct GPU-resident quantized GGUF sessions so 7B–70B GGUFs
    /// do not allocate tens of gigabytes of unused FP32 host weight buffers.
    pub fn from_config_resident_shell(cfg: ModelConfig) -> CoreResult<Self> {
        Self::validate_config(&cfg)?;
        let h = cfg.hidden_dim;
        Ok(Self {
            embedding: TokenEmbedding {
                table: Vec::new(),
                vocab_size: cfg.vocab_size,
                hidden_dim: h,
            },
            gqa_blocks: Vec::new(),
            recurrent_blocks: Vec::new(),
            final_norm: RmsNormLayer {
                weight: Vec::new(),
                eps: cfg.rms_eps,
            },
            heads: SecurityTaskHeads {
                lm_head: LinearLayer {
                    weight: Vec::new(),
                    in_features: h,
                    out_features: cfg.vocab_size,
                },
                classify_head: LinearLayer {
                    weight: vec![0.0_f32; h * cfg.num_classes],
                    in_features: h,
                    out_features: cfg.num_classes,
                },
                sequence_tag_head: LinearLayer {
                    weight: vec![0.0_f32; h * cfg.num_sequence_tags],
                    in_features: h,
                    out_features: cfg.num_sequence_tags,
                },
                rerank_head: LinearLayer {
                    weight: vec![0.0_f32; h],
                    in_features: h,
                    out_features: 1,
                },
                classify_temperature: 1.0,
                anomaly_threshold: 0.75,
                embedding_space_id: cfg.embedding_space_id.clone(),
            },
            config: cfg,
        })
    }

    fn build_zeroed_for_load_unchecked(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng_state: u64 = seed;
        let mut gen_small = |n: usize, scale: f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let unit = ((rng_state % 20_001) as f32 / 10_000.0) - 1.0;
                v.push(unit * scale);
            }
            v
        };
        let h = cfg.hidden_dim;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let ffn = cfg.ffn_dim;

        let embedding = TokenEmbedding {
            table: vec![0.0_f32; cfg.vocab_size * h],
            vocab_size: cfg.vocab_size,
            hidden_dim: h,
        };
        let mut gqa_blocks = Vec::with_capacity(cfg.num_gqa_layers);
        for layer_i in 0..cfg.num_gqa_layers {
            let sw = cfg.layer_sliding_windows.get(layer_i).copied().flatten();
            gqa_blocks.push((
                RmsNormLayer {
                    weight: vec![1.0; h],
                    eps: cfg.rms_eps,
                },
                GqaAttentionLayer {
                    q_proj: LinearLayer {
                        weight: vec![0.0_f32; h * q_dim],
                        in_features: h,
                        out_features: q_dim,
                    },
                    k_proj: LinearLayer {
                        weight: vec![0.0_f32; h * kv_dim],
                        in_features: h,
                        out_features: kv_dim,
                    },
                    v_proj: LinearLayer {
                        weight: vec![0.0_f32; h * kv_dim],
                        in_features: h,
                        out_features: kv_dim,
                    },
                    o_proj: LinearLayer {
                        weight: vec![0.0_f32; q_dim * h],
                        in_features: q_dim,
                        out_features: h,
                    },
                    q_bias: None,
                    k_bias: None,
                    v_bias: None,
                    q_norm_weight: None,
                    k_norm_weight: None,
                    qk_norm_eps: cfg.rms_eps,
                    sliding_window: sw,
                    num_q_heads: cfg.num_q_heads,
                    num_kv_heads: cfg.num_kv_heads,
                    head_dim: cfg.head_dim,
                    rope_theta: cfg.rope_theta,
                },
                RmsNormLayer {
                    weight: vec![1.0; h],
                    eps: cfg.rms_eps,
                },
                SwiGluFfn {
                    gate_proj: LinearLayer {
                        weight: vec![0.0_f32; h * ffn],
                        in_features: h,
                        out_features: ffn,
                    },
                    up_proj: LinearLayer {
                        weight: vec![0.0_f32; h * ffn],
                        in_features: h,
                        out_features: ffn,
                    },
                    down_proj: LinearLayer {
                        weight: vec![0.0_f32; ffn * h],
                        in_features: ffn,
                        out_features: h,
                    },
                },
            ));
        }
        let mut recurrent_blocks = Vec::with_capacity(cfg.num_recurrent_layers);
        for _ in 0..cfg.num_recurrent_layers {
            recurrent_blocks.push((
                RmsNormLayer {
                    weight: vec![1.0; h],
                    eps: cfg.rms_eps,
                },
                LinearRecurrentLayer {
                    in_proj_weight: vec![0.0_f32; h * h],
                    out_proj_weight: vec![0.0_f32; h * h],
                    decay: vec![0.85; h],
                    hidden_dim: h,
                },
                RmsNormLayer {
                    weight: vec![1.0; h],
                    eps: cfg.rms_eps,
                },
                SwiGluFfn {
                    gate_proj: LinearLayer {
                        weight: vec![0.0_f32; h * ffn],
                        in_features: h,
                        out_features: ffn,
                    },
                    up_proj: LinearLayer {
                        weight: vec![0.0_f32; h * ffn],
                        in_features: h,
                        out_features: ffn,
                    },
                    down_proj: LinearLayer {
                        weight: vec![0.0_f32; ffn * h],
                        in_features: ffn,
                        out_features: h,
                    },
                },
            ));
        }
        let final_norm = RmsNormLayer {
            weight: vec![1.0; h],
            eps: cfg.rms_eps,
        };
        let heads = SecurityTaskHeads {
            lm_head: LinearLayer {
                weight: vec![0.0_f32; h * cfg.vocab_size],
                in_features: h,
                out_features: cfg.vocab_size,
            },
            classify_head: LinearLayer {
                weight: gen_small(h * cfg.num_classes, 0.1),
                in_features: h,
                out_features: cfg.num_classes,
            },
            sequence_tag_head: LinearLayer {
                weight: gen_small(h * cfg.num_sequence_tags, 0.1),
                in_features: h,
                out_features: cfg.num_sequence_tags,
            },
            rerank_head: LinearLayer {
                weight: gen_small(h, 0.1),
                in_features: h,
                out_features: 1,
            },
            classify_temperature: 1.0,
            anomaly_threshold: 0.75,
            embedding_space_id: cfg.embedding_space_id.clone(),
        };
        Self {
            config: cfg,
            embedding,
            gqa_blocks,
            recurrent_blocks,
            final_norm,
            heads,
        }
    }

    fn validate_config(cfg: &ModelConfig) -> CoreResult<()> {
        if cfg.vocab_size == 0 {
            return Err(CoreError::Config("vocab_size must be > 0"));
        }
        if cfg.hidden_dim == 0 {
            return Err(CoreError::Config("hidden_dim must be > 0"));
        }
        if cfg.num_q_heads == 0 {
            return Err(CoreError::Config("num_q_heads must be > 0"));
        }
        if cfg.num_kv_heads == 0 {
            return Err(CoreError::Config("num_kv_heads must be > 0"));
        }
        if cfg.num_q_heads % cfg.num_kv_heads != 0 {
            return Err(CoreError::Config(
                "num_q_heads must be divisible by num_kv_heads",
            ));
        }
        if cfg.head_dim == 0 {
            return Err(CoreError::Config("head_dim must be > 0"));
        }
        if cfg.ffn_dim == 0 {
            return Err(CoreError::Config("ffn_dim must be > 0"));
        }
        if cfg.num_gqa_layers.saturating_add(cfg.num_recurrent_layers) == 0 {
            return Err(CoreError::Config(
                "num_gqa_layers + num_recurrent_layers must be > 0",
            ));
        }
        if cfg.num_classes == 0 {
            return Err(CoreError::Config("num_classes must be > 0"));
        }
        if cfg.num_sequence_tags == 0 {
            return Err(CoreError::Config("num_sequence_tags must be > 0"));
        }
        if !cfg.rms_eps.is_finite() || cfg.rms_eps <= 0.0 {
            return Err(CoreError::Config("rms_eps must be finite and > 0"));
        }
        let q_dim = cfg
            .num_q_heads
            .checked_mul(cfg.head_dim)
            .ok_or(CoreError::Config("num_q_heads * head_dim overflow"))?;
        let kv_dim = cfg
            .num_kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or(CoreError::Config("num_kv_heads * head_dim overflow"))?;
        let _ = cfg
            .vocab_size
            .checked_mul(cfg.hidden_dim)
            .ok_or(CoreError::Config("vocab_size * hidden_dim overflow"))?;
        let _ = cfg
            .hidden_dim
            .checked_mul(q_dim)
            .ok_or(CoreError::Config("hidden_dim * q_dim overflow"))?;
        let _ = cfg
            .hidden_dim
            .checked_mul(kv_dim)
            .ok_or(CoreError::Config("hidden_dim * kv_dim overflow"))?;
        let _ = cfg
            .hidden_dim
            .checked_mul(cfg.ffn_dim)
            .ok_or(CoreError::Config("hidden_dim * ffn_dim overflow"))?;
        Ok(())
    }

    fn build_deterministic_unchecked(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng_state: u64 = seed;
        let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let unit = ((rng_state % 20_001) as f32 / 10_000.0) - 1.0;
                v.push(unit * scale);
            }
            v
        };

        let h = cfg.hidden_dim;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let ffn = cfg.ffn_dim;

        let embedding = TokenEmbedding {
            table: gen_vec(cfg.vocab_size * h, 0.08),
            vocab_size: cfg.vocab_size,
            hidden_dim: h,
        };

        let mut gqa_blocks = Vec::with_capacity(cfg.num_gqa_layers);
        for layer_i in 0..cfg.num_gqa_layers {
            let sw = cfg.layer_sliding_windows.get(layer_i).copied().flatten();
            let n1 = RmsNormLayer {
                weight: vec![1.0; h],
                eps: cfg.rms_eps,
            };
            let attn = GqaAttentionLayer {
                q_proj: LinearLayer {
                    weight: gen_vec(h * q_dim, 0.06),
                    in_features: h,
                    out_features: q_dim,
                },
                k_proj: LinearLayer {
                    weight: gen_vec(h * kv_dim, 0.06),
                    in_features: h,
                    out_features: kv_dim,
                },
                v_proj: LinearLayer {
                    weight: gen_vec(h * kv_dim, 0.06),
                    in_features: h,
                    out_features: kv_dim,
                },
                o_proj: LinearLayer {
                    weight: gen_vec(q_dim * h, 0.06),
                    in_features: q_dim,
                    out_features: h,
                },
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm_weight: None,
                k_norm_weight: None,
                qk_norm_eps: cfg.rms_eps,
                sliding_window: sw,
                num_q_heads: cfg.num_q_heads,
                num_kv_heads: cfg.num_kv_heads,
                head_dim: cfg.head_dim,
                rope_theta: cfg.rope_theta,
            };
            let n2 = RmsNormLayer {
                weight: vec![1.0; h],
                eps: cfg.rms_eps,
            };
            let ffn_blk = SwiGluFfn {
                gate_proj: LinearLayer {
                    weight: gen_vec(h * ffn, 0.06),
                    in_features: h,
                    out_features: ffn,
                },
                up_proj: LinearLayer {
                    weight: gen_vec(h * ffn, 0.06),
                    in_features: h,
                    out_features: ffn,
                },
                down_proj: LinearLayer {
                    weight: gen_vec(ffn * h, 0.06),
                    in_features: ffn,
                    out_features: h,
                },
            };
            gqa_blocks.push((n1, attn, n2, ffn_blk));
        }

        let mut recurrent_blocks = Vec::with_capacity(cfg.num_recurrent_layers);
        for _ in 0..cfg.num_recurrent_layers {
            let n1 = RmsNormLayer {
                weight: vec![1.0; h],
                eps: cfg.rms_eps,
            };
            let rec = LinearRecurrentLayer {
                in_proj_weight: gen_vec(h * h, 0.05),
                out_proj_weight: gen_vec(h * h, 0.05),
                decay: vec![0.85; h],
                hidden_dim: h,
            };
            let n2 = RmsNormLayer {
                weight: vec![1.0; h],
                eps: cfg.rms_eps,
            };
            let ffn_blk = SwiGluFfn {
                gate_proj: LinearLayer {
                    weight: gen_vec(h * ffn, 0.06),
                    in_features: h,
                    out_features: ffn,
                },
                up_proj: LinearLayer {
                    weight: gen_vec(h * ffn, 0.06),
                    in_features: h,
                    out_features: ffn,
                },
                down_proj: LinearLayer {
                    weight: gen_vec(ffn * h, 0.06),
                    in_features: ffn,
                    out_features: h,
                },
            };
            recurrent_blocks.push((n1, rec, n2, ffn_blk));
        }

        let final_norm = RmsNormLayer {
            weight: vec![1.0; h],
            eps: cfg.rms_eps,
        };
        let heads = SecurityTaskHeads {
            lm_head: LinearLayer {
                weight: gen_vec(h * cfg.vocab_size, 0.06),
                in_features: h,
                out_features: cfg.vocab_size,
            },
            classify_head: LinearLayer {
                weight: gen_vec(h * cfg.num_classes, 0.1),
                in_features: h,
                out_features: cfg.num_classes,
            },
            sequence_tag_head: LinearLayer {
                weight: gen_vec(h * cfg.num_sequence_tags, 0.1),
                in_features: h,
                out_features: cfg.num_sequence_tags,
            },
            rerank_head: LinearLayer {
                weight: gen_vec(h, 0.1),
                in_features: h,
                out_features: 1,
            },
            classify_temperature: 1.0,
            anomaly_threshold: 0.65,
            embedding_space_id: cfg.embedding_space_id.clone(),
        };

        Self {
            config: cfg,
            embedding,
            gqa_blocks,
            recurrent_blocks,
            final_norm,
            heads,
        }
    }

    /// Exports all model parameters as a sorted `(name, shape, data)` list for standard SafeTensors export.
    #[must_use]
    pub fn collect_named_tensors(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let h = self.config.hidden_dim;
        let q = self.config.num_q_heads * self.config.head_dim;
        let kv = self.config.num_kv_heads * self.config.head_dim;
        let ffn = self.config.ffn_dim;
        let mut out = vec![
            (
                "embed.weight".to_string(),
                vec![self.config.vocab_size, h],
                self.embedding.table.clone(),
            ),
            (
                "final_norm.weight".to_string(),
                vec![h],
                self.final_norm.weight.clone(),
            ),
            (
                "heads.lm.weight".to_string(),
                vec![h, self.config.vocab_size],
                self.heads.lm_head.weight.clone(),
            ),
            (
                "heads.classify.weight".to_string(),
                vec![h, self.config.num_classes],
                self.heads.classify_head.weight.clone(),
            ),
            (
                "heads.seq_tag.weight".to_string(),
                vec![h, self.config.num_sequence_tags],
                self.heads.sequence_tag_head.weight.clone(),
            ),
            (
                "heads.rerank.weight".to_string(),
                vec![h, 1],
                self.heads.rerank_head.weight.clone(),
            ),
        ];
        for (i, (n1, attn, n2, f)) in self.gqa_blocks.iter().enumerate() {
            out.push((format!("gqa.{i}.n1"), vec![h], n1.weight.clone()));
            out.push((format!("gqa.{i}.q"), vec![h, q], attn.q_proj.weight.clone()));
            out.push((
                format!("gqa.{i}.k"),
                vec![h, kv],
                attn.k_proj.weight.clone(),
            ));
            out.push((
                format!("gqa.{i}.v"),
                vec![h, kv],
                attn.v_proj.weight.clone(),
            ));
            out.push((format!("gqa.{i}.o"), vec![q, h], attn.o_proj.weight.clone()));
            out.push((format!("gqa.{i}.n2"), vec![h], n2.weight.clone()));
            out.push((
                format!("gqa.{i}.gate"),
                vec![h, ffn],
                f.gate_proj.weight.clone(),
            ));
            out.push((
                format!("gqa.{i}.up"),
                vec![h, ffn],
                f.up_proj.weight.clone(),
            ));
            out.push((
                format!("gqa.{i}.down"),
                vec![ffn, h],
                f.down_proj.weight.clone(),
            ));
        }
        for (i, (n1, rec, n2, f)) in self.recurrent_blocks.iter().enumerate() {
            out.push((format!("rec.{i}.n1"), vec![h], n1.weight.clone()));
            out.push((
                format!("rec.{i}.in"),
                vec![h, h],
                rec.in_proj_weight.clone(),
            ));
            out.push((
                format!("rec.{i}.out"),
                vec![h, h],
                rec.out_proj_weight.clone(),
            ));
            out.push((format!("rec.{i}.decay"), vec![h], rec.decay.clone()));
            out.push((format!("rec.{i}.n2"), vec![h], n2.weight.clone()));
            out.push((
                format!("rec.{i}.gate"),
                vec![h, ffn],
                f.gate_proj.weight.clone(),
            ));
            out.push((
                format!("rec.{i}.up"),
                vec![h, ffn],
                f.up_proj.weight.clone(),
            ));
            out.push((
                format!("rec.{i}.down"),
                vec![ffn, h],
                f.down_proj.weight.clone(),
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Reconstructs model weights from a validated `BTreeMap<String, Vec<f32>>`.
    /// Supports both native Tensvode tensor names (`embed.weight`, `gqa.{i}.q`, ...) and
    /// canonical HuggingFace-normalized tensor names (`embed.tokens.weight`, `layers.{i}.attn.q_proj.weight`, ...).
    pub fn load_from_weight_map(&mut self, map: &BTreeMap<String, Vec<f32>>) -> CoreResult<()> {
        let get_w_opt = |keys: &[&str], expected_len: usize| -> CoreResult<Option<Vec<f32>>> {
            for &k in keys {
                if let Some(v) = map.get(k) {
                    if v.len() != expected_len {
                        return Err(CoreError::ArtifactCorrupted(
                            "weight tensor element count mismatch",
                        ));
                    }
                    return Ok(Some(v.clone()));
                }
            }
            Ok(None)
        };
        let get_w = |keys: &[&str], expected_len: usize| -> CoreResult<Vec<f32>> {
            get_w_opt(keys, expected_len)?.ok_or(CoreError::ArtifactCorrupted(
                "missing required weight tensor in map",
            ))
        };

        let is_hf_canonical = map.contains_key("embed.tokens.weight")
            || map.contains_key("model.embed_tokens.weight");

        let h = self.config.hidden_dim;
        let q = self.config.num_q_heads * self.config.head_dim;
        let kv = self.config.num_kv_heads * self.config.head_dim;
        let ffn = self.config.ffn_dim;

        self.embedding.table = get_w(
            &[
                "embed.weight",
                "embed.tokens.weight",
                "model.embed_tokens.weight",
            ],
            self.config.vocab_size * h,
        )?;
        self.final_norm.weight = get_w(
            &[
                "final_norm.weight",
                "norm.final.weight",
                "model.norm.weight",
            ],
            h,
        )?;

        if let Some(lm_w) = get_w_opt(
            &["heads.lm.weight", "head.lm.weight", "lm_head.weight"],
            h * self.config.vocab_size,
        )? {
            self.heads.lm_head.weight = lm_w;
        } else if is_hf_canonical {
            // Standard tied-embedding fallback when HF checkpoint omits explicit lm_head.weight.
            let mut tied = vec![0.0_f32; h * self.config.vocab_size];
            for row in 0..self.config.vocab_size {
                for col in 0..h {
                    tied[col * self.config.vocab_size + row] = self.embedding.table[row * h + col];
                }
            }
            self.heads.lm_head.weight = tied;
        } else {
            return Err(CoreError::ArtifactCorrupted(
                "missing required weight tensor in map",
            ));
        }

        if let Some(cls_w) = get_w_opt(
            &["heads.classify.weight", "head.classify.weight"],
            h * self.config.num_classes,
        )? {
            self.heads.classify_head.weight = cls_w;
        } else if !is_hf_canonical {
            return Err(CoreError::ArtifactCorrupted(
                "missing required weight tensor in map",
            ));
        }

        if let Some(tag_w) = get_w_opt(
            &["heads.seq_tag.weight", "head.seq_tag.weight"],
            h * self.config.num_sequence_tags,
        )? {
            self.heads.sequence_tag_head.weight = tag_w;
        } else if !is_hf_canonical {
            return Err(CoreError::ArtifactCorrupted(
                "missing required weight tensor in map",
            ));
        }

        if let Some(rr_w) = get_w_opt(&["heads.rerank.weight", "head.rerank.weight"], h)? {
            self.heads.rerank_head.weight = rr_w;
        } else if !is_hf_canonical {
            return Err(CoreError::ArtifactCorrupted(
                "missing required weight tensor in map",
            ));
        }

        for (i, (n1, attn, n2, f)) in self.gqa_blocks.iter_mut().enumerate() {
            let n1_native = format!("gqa.{i}.n1");
            let n1_hf = format!("layers.{i}.attn.norm.weight");
            n1.weight = get_w(&[&n1_native, &n1_hf], h)?;

            let q_native = format!("gqa.{i}.q");
            let q_hf = format!("layers.{i}.attn.q_proj.weight");
            let k_native = format!("gqa.{i}.k");
            let k_hf = format!("layers.{i}.attn.k_proj.weight");
            let v_native = format!("gqa.{i}.v");
            let v_hf = format!("layers.{i}.attn.v_proj.weight");
            let qkv_hf = format!("layers.{i}.attn.qkv_proj.weight");

            if let (Some(qw), Some(kw), Some(vw)) = (
                get_w_opt(&[&q_native, &q_hf], h * q)?,
                get_w_opt(&[&k_native, &k_hf], h * kv)?,
                get_w_opt(&[&v_native, &v_hf], h * kv)?,
            ) {
                attn.q_proj.weight = qw;
                attn.k_proj.weight = kw;
                attn.v_proj.weight = vw;
            } else if let Some(fused_qkv) = get_w_opt(&[&qkv_hf], h * (q + 2 * kv))? {
                let q_len = h * q;
                let kv_len = h * kv;
                attn.q_proj.weight = fused_qkv[..q_len].to_vec();
                attn.k_proj.weight = fused_qkv[q_len..q_len + kv_len].to_vec();
                attn.v_proj.weight = fused_qkv[q_len + kv_len..].to_vec();
            } else {
                return Err(CoreError::ArtifactCorrupted(
                    "missing required weight tensor in map",
                ));
            }

            let o_native = format!("gqa.{i}.o");
            let o_hf = format!("layers.{i}.attn.o_proj.weight");
            attn.o_proj.weight = get_w(&[&o_native, &o_hf], q * h)?;

            let n2_native = format!("gqa.{i}.n2");
            let n2_hf = format!("layers.{i}.ffn.norm.weight");
            n2.weight = get_w(&[&n2_native, &n2_hf], h)?;

            let gate_native = format!("gqa.{i}.gate");
            let gate_hf = format!("layers.{i}.ffn.gate_proj.weight");
            let up_native = format!("gqa.{i}.up");
            let up_hf = format!("layers.{i}.ffn.up_proj.weight");
            let gate_up_hf = format!("layers.{i}.ffn.gate_up_proj.weight");

            if let (Some(gw), Some(uw)) = (
                get_w_opt(&[&gate_native, &gate_hf], h * ffn)?,
                get_w_opt(&[&up_native, &up_hf], h * ffn)?,
            ) {
                f.gate_proj.weight = gw;
                f.up_proj.weight = uw;
            } else if let Some(fused_gu) = get_w_opt(&[&gate_up_hf], 2 * h * ffn)? {
                let half = h * ffn;
                f.gate_proj.weight = fused_gu[..half].to_vec();
                f.up_proj.weight = fused_gu[half..].to_vec();
            } else {
                return Err(CoreError::ArtifactCorrupted(
                    "missing required weight tensor in map",
                ));
            }

            let down_native = format!("gqa.{i}.down");
            let down_hf = format!("layers.{i}.ffn.down_proj.weight");
            f.down_proj.weight = get_w(&[&down_native, &down_hf], ffn * h)?;
        }
        for (i, (n1, rec, n2, f)) in self.recurrent_blocks.iter_mut().enumerate() {
            let n1_native = format!("rec.{i}.n1");
            let n1_hf = format!("recurrent.{i}.norm.weight");
            n1.weight = get_w(&[&n1_native, &n1_hf], h)?;

            let in_native = format!("rec.{i}.in");
            let in_hf = format!("recurrent.{i}.in_proj.weight");
            rec.in_proj_weight = get_w(&[&in_native, &in_hf], h * h)?;

            let out_native = format!("rec.{i}.out");
            let out_hf = format!("recurrent.{i}.out_proj.weight");
            rec.out_proj_weight = get_w(&[&out_native, &out_hf], h * h)?;

            let decay_native = format!("rec.{i}.decay");
            let decay_hf = format!("recurrent.{i}.decay");
            rec.decay = get_w(&[&decay_native, &decay_hf], h)?;

            let n2_native = format!("rec.{i}.n2");
            let n2_hf = format!("recurrent.{i}.ffn.norm.weight");
            n2.weight = get_w(&[&n2_native, &n2_hf], h)?;

            let gate_native = format!("rec.{i}.gate");
            let gate_hf = format!("recurrent.{i}.ffn.gate_proj.weight");
            f.gate_proj.weight = get_w(&[&gate_native, &gate_hf], h * ffn)?;

            let up_native = format!("rec.{i}.up");
            let up_hf = format!("recurrent.{i}.ffn.up_proj.weight");
            f.up_proj.weight = get_w(&[&up_native, &up_hf], h * ffn)?;

            let down_native = format!("rec.{i}.down");
            let down_hf = format!("recurrent.{i}.ffn.down_proj.weight");
            f.down_proj.weight = get_w(&[&down_native, &down_hf], ffn * h)?;
        }
        Ok(())
    }

    /// Loads a HuggingFace PyTorch weight map whose 2D linear projection weights are stored in
    /// `[out_features, in_features]` row-major layout, transposing them to `[in_features, out_features]`,
    /// binding optional Qwen2-style Q/K/V biases, and applying tied-embedding `lm_head` fallback when omitted.
    pub fn load_from_hf_weight_map(&mut self, map: &BTreeMap<String, Vec<f32>>) -> CoreResult<()> {
        let transpose = |src: &[f32], rows: usize, cols: usize| -> CoreResult<Vec<f32>> {
            if src.len() != rows.saturating_mul(cols) {
                return Err(CoreError::ArtifactCorrupted(
                    "HF weight tensor element count mismatch",
                ));
            }
            let mut dst = vec![0.0_f32; src.len()];
            for r in 0..rows {
                for c in 0..cols {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
            Ok(dst)
        };
        let get_opt = |keys: &[&str], expected_len: usize| -> CoreResult<Option<&[f32]>> {
            for &k in keys {
                if let Some(v) = map.get(k) {
                    if v.len() != expected_len {
                        return Err(CoreError::ArtifactCorrupted(
                            "HF weight tensor element count mismatch",
                        ));
                    }
                    return Ok(Some(v.as_slice()));
                }
            }
            Ok(None)
        };
        let get_req = |keys: &[&str], expected_len: usize| -> CoreResult<&[f32]> {
            get_opt(keys, expected_len)?.ok_or(CoreError::ArtifactCorrupted(
                "missing required HF weight tensor",
            ))
        };

        let h = self.config.hidden_dim;
        let q = self.config.num_q_heads * self.config.head_dim;
        let kv = self.config.num_kv_heads * self.config.head_dim;
        let ffn = self.config.ffn_dim;

        // Token embedding table stays `[vocab_size, hidden_dim]` (row lookup).
        self.embedding.table = get_req(
            &["embed.tokens.weight", "model.embed_tokens.weight"],
            self.config.vocab_size * h,
        )?
        .to_vec();

        self.final_norm.weight = get_req(&["norm.final.weight", "model.norm.weight"], h)?.to_vec();

        if let Some(lm_raw) = get_opt(
            &["head.lm.weight", "lm_head.weight", "output.weight"],
            self.config.vocab_size * h,
        )? {
            self.heads.lm_head.weight = transpose(lm_raw, self.config.vocab_size, h)?;
        } else {
            // Standard tied-embedding fallback when checkpoint omits explicit lm_head.weight.
            self.heads.lm_head.weight =
                transpose(&self.embedding.table, self.config.vocab_size, h)?;
        }

        for (i, (n1, attn, n2, f)) in self.gqa_blocks.iter_mut().enumerate() {
            let n1_c = format!("layers.{i}.attn.norm.weight");
            let n1_r = format!("model.layers.{i}.input_layernorm.weight");
            n1.weight = get_req(&[&n1_c, &n1_r], h)?.to_vec();

            let q_c = format!("layers.{i}.attn.q_proj.weight");
            let q_r = format!("model.layers.{i}.self_attn.q_proj.weight");
            let k_c = format!("layers.{i}.attn.k_proj.weight");
            let k_r = format!("model.layers.{i}.self_attn.k_proj.weight");
            let v_c = format!("layers.{i}.attn.v_proj.weight");
            let v_r = format!("model.layers.{i}.self_attn.v_proj.weight");
            let o_c = format!("layers.{i}.attn.o_proj.weight");
            let o_r = format!("model.layers.{i}.self_attn.o_proj.weight");

            attn.q_proj.weight = transpose(get_req(&[&q_c, &q_r], q * h)?, q, h)?;
            attn.k_proj.weight = transpose(get_req(&[&k_c, &k_r], kv * h)?, kv, h)?;
            attn.v_proj.weight = transpose(get_req(&[&v_c, &v_r], kv * h)?, kv, h)?;
            attn.o_proj.weight = transpose(get_req(&[&o_c, &o_r], h * q)?, h, q)?;

            let qb_c = format!("layers.{i}.attn.q_proj.bias");
            let qb_r = format!("model.layers.{i}.self_attn.q_proj.bias");
            let kb_c = format!("layers.{i}.attn.k_proj.bias");
            let kb_r = format!("model.layers.{i}.self_attn.k_proj.bias");
            let vb_c = format!("layers.{i}.attn.v_proj.bias");
            let vb_r = format!("model.layers.{i}.self_attn.v_proj.bias");
            attn.q_bias = get_opt(&[&qb_c, &qb_r], q)?.map(<[f32]>::to_vec);
            attn.k_bias = get_opt(&[&kb_c, &kb_r], kv)?.map(<[f32]>::to_vec);
            attn.v_bias = get_opt(&[&vb_c, &vb_r], kv)?.map(<[f32]>::to_vec);

            // TV-06: Load & enforce per-head Q/K RMSNorm weights (`[head_dim]`).
            // Required for Qwen3 architectures; loaded & validated whenever present on any model.
            let qn_c = format!("layers.{i}.attn.q_norm.weight");
            let qn_r = format!("model.layers.{i}.self_attn.q_norm.weight");
            let kn_c = format!("layers.{i}.attn.k_norm.weight");
            let kn_r = format!("model.layers.{i}.self_attn.k_norm.weight");
            let hd = self.config.head_dim;
            let require_qk_norm = self
                .config
                .arch_id
                .to_ascii_lowercase()
                .starts_with("qwen3");
            if require_qk_norm {
                attn.q_norm_weight = Some(get_req(&[&qn_c, &qn_r], hd)?.to_vec());
                attn.k_norm_weight = Some(get_req(&[&kn_c, &kn_r], hd)?.to_vec());
            } else {
                attn.q_norm_weight = get_opt(&[&qn_c, &qn_r], hd)?.map(<[f32]>::to_vec);
                attn.k_norm_weight = get_opt(&[&kn_c, &kn_r], hd)?.map(<[f32]>::to_vec);
            }
            attn.qk_norm_eps = self.config.rms_eps;

            let n2_c = format!("layers.{i}.ffn.norm.weight");
            let n2_r = format!("model.layers.{i}.post_attention_layernorm.weight");
            n2.weight = get_req(&[&n2_c, &n2_r], h)?.to_vec();

            let g_c = format!("layers.{i}.ffn.gate_proj.weight");
            let g_r = format!("model.layers.{i}.mlp.gate_proj.weight");
            let u_c = format!("layers.{i}.ffn.up_proj.weight");
            let u_r = format!("model.layers.{i}.mlp.up_proj.weight");
            let d_c = format!("layers.{i}.ffn.down_proj.weight");
            let d_r = format!("model.layers.{i}.mlp.down_proj.weight");

            f.gate_proj.weight = transpose(get_req(&[&g_c, &g_r], ffn * h)?, ffn, h)?;
            f.up_proj.weight = transpose(get_req(&[&u_c, &u_r], ffn * h)?, ffn, h)?;
            f.down_proj.weight = transpose(get_req(&[&d_c, &d_r], h * ffn)?, h, ffn)?;
        }
        Ok(())
    }

    /// Runs a staged causal forward step over `step_tokens` starting from `base_state` without mutating `base_state`.
    pub fn forward_causal_staged(
        &self,
        step_tokens: &[TokenId],
        base_state: &MaterializedModelState,
        tap: Option<(&LayerTapSpec, &mut HiddenTapBuffer)>,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<StagedForwardOutput> {
        self.forward_causal_staged_with_lm_option(step_tokens, base_state, tap, true, backend, ctx)
    }

    /// Runs a staged causal forward step with explicit `compute_logits` switch (`F07`: skips
    /// LM-head GEMV when `false` while still computing `final_hidden` after `final_norm`),
    /// emitting all 6 logical operator notifications into `ctx` when an `OpRecorder` is attached (`C07`).
    pub fn forward_causal_staged_with_lm_option(
        &self,
        step_tokens: &[TokenId],
        base_state: &MaterializedModelState,
        mut tap: Option<(&LayerTapSpec, &mut HiddenTapBuffer)>,
        compute_logits: bool,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<StagedForwardOutput> {
        if step_tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "forward_causal_staged requires >= 1 token",
            ));
        }
        if base_state.gqa_k.len() != self.gqa_blocks.len()
            || base_state.gqa_v.len() != self.gqa_blocks.len()
            || base_state.recurrent_h.len() != self.recurrent_blocks.len()
        {
            return Err(CoreError::InvalidLayout(
                "MaterializedModelState layer count does not match model configuration",
            ));
        }
        let seq_len = step_tokens.len();
        let start_pos = base_state.materialized_len;
        let mut x = self.embedding.forward(step_tokens)?;
        let mut next_tid = 1_u64;
        let mut cur_tid = next_tid;

        let mut staged_gqa_k = Vec::with_capacity(self.gqa_blocks.len());
        let mut staged_gqa_v = Vec::with_capacity(self.gqa_blocks.len());
        let mut layer_idx = 0_usize;

        let mut captured_floats_total = 0_usize;
        for (i, (n1, attn, n2, ffn)) in self.gqa_blocks.iter().enumerate() {
            let normed = n1.forward(&x, backend, ctx)?;
            next_tid += 1;
            let n1_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::RmsNorm,
                &[cur_tid],
                n1_tid,
            )?;

            let (attn_out, fk, fv) = attn.forward_with_kv(
                &normed,
                seq_len,
                start_pos,
                &base_state.gqa_k[i],
                &base_state.gqa_v[i],
                true,
                backend,
                ctx,
            )?;
            next_tid += 1;
            let attn_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::Attention,
                &[n1_tid],
                attn_tid,
            )?;

            for (dst, &a) in x.iter_mut().zip(attn_out.iter()) {
                *dst += a;
            }
            next_tid += 1;
            let add1_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::ElementwiseAdd,
                &[cur_tid, attn_tid],
                add1_tid,
            )?;

            let normed2 = n2.forward(&x, backend, ctx)?;
            next_tid += 1;
            let n2_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::RmsNorm,
                &[add1_tid],
                n2_tid,
            )?;

            let ffn_out = ffn.forward(&normed2, seq_len, backend, ctx)?;
            next_tid += 1;
            let ffn_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::SwiGLU,
                &[n2_tid],
                ffn_tid,
            )?;

            for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                *dst += f;
            }
            next_tid += 1;
            let add2_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::ElementwiseAdd,
                &[add1_tid, ffn_tid],
                add2_tid,
            )?;
            cur_tid = add2_tid;
            if let Some((spec, buf)) = tap.as_mut() {
                if spec.capture_layers.contains(&layer_idx) {
                    let next_total = captured_floats_total.saturating_add(x.len());
                    if x.len() > spec.max_capture_floats || next_total > spec.max_capture_floats {
                        return Err(CoreError::compose(
                            tensvode_core_error::ComposeDiagnostic::new(
                                tensvode_core_error::ComposeErrorCode::TapLimit,
                                "",
                                Some(format!("gqa_layer.{layer_idx}")),
                                Some("hidden".to_string()),
                                format!("<= {} floats", spec.max_capture_floats),
                                format!("{next_total} floats"),
                                "increase observer max_total_bytes or narrow token_selector to LastValid",
                            ),
                        ));
                    }
                    captured_floats_total = next_total;
                    buf.layer_activations.insert(layer_idx, x.clone());
                }
            }
            staged_gqa_k.push(fk);
            staged_gqa_v.push(fv);
            layer_idx += 1;
        }

        let mut staged_recurrent_trajectories = Vec::with_capacity(self.recurrent_blocks.len());
        for (i, (n1, rec, n2, ffn)) in self.recurrent_blocks.iter().enumerate() {
            let normed = n1.forward(&x, backend, ctx)?;
            next_tid += 1;
            let n1_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::RmsNorm,
                &[cur_tid],
                n1_tid,
            )?;

            let (rec_out, traj) =
                rec.forward_staged(&normed, seq_len, &base_state.recurrent_h[i], backend, ctx)?;
            next_tid += 1;
            let rec_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::LinearRecurrentScan,
                &[n1_tid],
                rec_tid,
            )?;

            for (dst, &r) in x.iter_mut().zip(rec_out.iter()) {
                *dst += r;
            }
            next_tid += 1;
            let add1_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::ElementwiseAdd,
                &[cur_tid, rec_tid],
                add1_tid,
            )?;

            let normed2 = n2.forward(&x, backend, ctx)?;
            next_tid += 1;
            let n2_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::RmsNorm,
                &[add1_tid],
                n2_tid,
            )?;

            let ffn_out = ffn.forward(&normed2, seq_len, backend, ctx)?;
            next_tid += 1;
            let ffn_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::SwiGLU,
                &[n2_tid],
                ffn_tid,
            )?;

            for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                *dst += f;
            }
            next_tid += 1;
            let add2_tid = next_tid;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::ElementwiseAdd,
                &[add1_tid, ffn_tid],
                add2_tid,
            )?;
            cur_tid = add2_tid;
            if let Some((spec, buf)) = tap.as_mut() {
                if spec.capture_layers.contains(&layer_idx) {
                    let next_total = captured_floats_total.saturating_add(x.len());
                    if x.len() > spec.max_capture_floats || next_total > spec.max_capture_floats {
                        return Err(CoreError::compose(
                            tensvode_core_error::ComposeDiagnostic::new(
                                tensvode_core_error::ComposeErrorCode::TapLimit,
                                "",
                                Some(format!("recurrent_layer.{layer_idx}")),
                                Some("hidden".to_string()),
                                format!("<= {} floats", spec.max_capture_floats),
                                format!("{next_total} floats"),
                                "increase observer max_total_bytes or narrow token_selector to LastValid",
                            ),
                        ));
                    }
                    captured_floats_total = next_total;
                    buf.layer_activations.insert(layer_idx, x.clone());
                }
            }
            staged_recurrent_trajectories.push(traj);
            layer_idx += 1;
        }

        let final_hidden = self.final_norm.forward(&x, backend, ctx)?;
        next_tid += 1;
        let final_tid = next_tid;
        ctx.notify_op(
            tensvode_backend_core::LogicalOpKind::RmsNorm,
            &[cur_tid],
            final_tid,
        )?;
        if let Some((spec, buf)) = tap {
            if spec.capture_final_norm {
                let next_total = captured_floats_total.saturating_add(final_hidden.len());
                if final_hidden.len() > spec.max_capture_floats
                    || next_total > spec.max_capture_floats
                {
                    return Err(CoreError::compose(
                        tensvode_core_error::ComposeDiagnostic::new(
                            tensvode_core_error::ComposeErrorCode::TapLimit,
                            "",
                            Some("final_norm".to_string()),
                            Some("epilogue.post_mix_norm".to_string()),
                            format!("<= {} floats", spec.max_capture_floats),
                            format!("{next_total} floats"),
                            "increase observer max_total_bytes or narrow token_selector to LastValid",
                        ),
                    ));
                }
                buf.final_norm_hidden = Some(final_hidden.clone());
            }
        }
        let lm_logits = if compute_logits {
            next_tid += 1;
            ctx.notify_op(
                tensvode_backend_core::LogicalOpKind::MatMul,
                &[final_tid],
                next_tid,
            )?;
            self.heads.lm_logits(&final_hidden, seq_len, backend, ctx)?
        } else {
            Vec::new()
        };
        Ok(StagedForwardOutput {
            step_len: seq_len,
            vocab_size: self.config.vocab_size,
            lm_logits,
            final_hidden,
            staged_gqa_k,
            staged_gqa_v,
            staged_recurrent_trajectories,
        })
    }

    /// Zero-KV non-autoregressive bidirectional forward pass for security classify / score / tag / embed / rerank!
    pub fn forward_bidirectional_encoder(
        &self,
        tokens: &[TokenId],
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "bidirectional encoder requires >= 1 token",
            ));
        }
        let seq_len = tokens.len();
        let mut x = self.embedding.forward(tokens)?;
        for (n1, attn, n2, ffn) in &self.gqa_blocks {
            let normed = n1.forward(&x, backend, ctx)?;
            let (attn_out, _, _) =
                attn.forward_with_kv(&normed, seq_len, 0, &[], &[], false, backend, ctx)?;
            for (dst, &a) in x.iter_mut().zip(attn_out.iter()) {
                *dst += a;
            }
            let normed2 = n2.forward(&x, backend, ctx)?;
            let ffn_out = ffn.forward(&normed2, seq_len, backend, ctx)?;
            for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                *dst += f;
            }
        }
        if !self.recurrent_blocks.is_empty() {
            let zero_h = vec![0.0_f32; self.config.hidden_dim];
            for (n1, rec, n2, ffn) in &self.recurrent_blocks {
                let normed = n1.forward(&x, backend, ctx)?;
                let (rec_out, _) = rec.forward_staged(&normed, seq_len, &zero_h, backend, ctx)?;
                for (dst, &r) in x.iter_mut().zip(rec_out.iter()) {
                    *dst += r;
                }
                let normed2 = n2.forward(&x, backend, ctx)?;
                let ffn_out = ffn.forward(&normed2, seq_len, backend, ctx)?;
                for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                    *dst += f;
                }
            }
        }
        self.final_norm.forward(&x, backend, ctx)
    }

    pub fn embed(
        &self,
        tokens: &[TokenId],
        pooling: PoolingStrategy,
        backend: &dyn ComputeBackend,
    ) -> CoreResult<Vec<f32>> {
        let mut ctx = ExecutionContext::eager();
        let hidden = self.forward_bidirectional_encoder(tokens, backend, &mut ctx)?;
        self.heads
            .embed_normalized(&hidden, tokens.len(), self.config.hidden_dim, pooling)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::DType;

    fn small_qwen25_config() -> ModelConfig {
        ModelConfig {
            arch_id: "qwen2.5-sec-0.5b".to_string(),
            vocab_size: 128,
            hidden_dim: 56,
            num_q_heads: 14,
            num_kv_heads: 2,
            head_dim: 4,
            ffn_dim: 112,
            num_gqa_layers: 2,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 2],
            max_context_window: 512,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            num_classes: 6,
            num_sequence_tags: 9,
            embedding_space_id: "tv-qwen25-test-emb-v1".to_string(),
            dtype: DType::FP32,
        }
    }

    fn small_modernbert_config() -> ModelConfig {
        ModelConfig {
            arch_id: "modernbert-sec-base".to_string(),
            vocab_size: 128,
            hidden_dim: 32,
            num_q_heads: 4,
            num_kv_heads: 4,
            head_dim: 8,
            ffn_dim: 64,
            num_gqa_layers: 2,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None; 2],
            max_context_window: 512,
            rms_eps: 1e-5,
            rope_theta: 160_000.0,
            num_classes: 8,
            num_sequence_tags: 11,
            embedding_space_id: "tv-modernbert-test-emb-v1".to_string(),
            dtype: DType::FP32,
        }
    }

    #[test]
    fn deterministic_tier0_fixture_is_bit_for_bit_identical_to_from_config() {
        let golden = HybridSecurityModel::deterministic_tier0_fixture();
        let rebuilt = HybridSecurityModel::from_config_deterministic(
            ModelConfig::tier0_micro_sec_hybrid(),
            0x5456_2026_0016,
        )
        .unwrap();
        assert_eq!(
            golden.collect_named_tensors(),
            rebuilt.collect_named_tensors()
        );
    }

    #[test]
    fn pure_transformer_qwen_llama_config_builds_and_roundtrips_native_and_hf_weights() {
        let cfg = small_qwen25_config();
        let model = HybridSecurityModel::from_config_deterministic(cfg.clone(), 42).unwrap();
        assert_eq!(model.gqa_blocks.len(), 2);
        assert!(model.recurrent_blocks.is_empty());
        assert_eq!(model.heads.lm_head.out_features, cfg.vocab_size);
        assert_eq!(model.heads.classify_head.out_features, cfg.num_classes);
        assert_eq!(
            model.heads.sequence_tag_head.out_features,
            cfg.num_sequence_tags
        );
        assert_eq!(model.heads.rerank_head.out_features, 1);

        // Native weight map roundtrip
        let exported = model.collect_named_tensors();
        assert!(!exported.iter().any(|(name, _, _)| name.starts_with("rec.")));
        let native_map: BTreeMap<String, Vec<f32>> = exported
            .iter()
            .map(|(n, _, d)| (n.clone(), d.clone()))
            .collect();

        let mut target = HybridSecurityModel::from_config_deterministic(cfg.clone(), 999).unwrap();
        assert_ne!(target.collect_named_tensors(), exported);
        target.load_from_weight_map(&native_map).unwrap();
        assert_eq!(target.collect_named_tensors(), exported);

        // Canonical HF-normalized weight map loading (with tied lm_head fallback and preserved security heads)
        let mut hf_map = BTreeMap::new();
        hf_map.insert(
            "embed.tokens.weight".to_string(),
            model.embedding.table.clone(),
        );
        hf_map.insert(
            "norm.final.weight".to_string(),
            model.final_norm.weight.clone(),
        );
        hf_map.insert(
            "head.lm.weight".to_string(),
            model.heads.lm_head.weight.clone(),
        );
        hf_map.insert(
            "head.classify.weight".to_string(),
            model.heads.classify_head.weight.clone(),
        );
        hf_map.insert(
            "head.seq_tag.weight".to_string(),
            model.heads.sequence_tag_head.weight.clone(),
        );
        hf_map.insert(
            "head.rerank.weight".to_string(),
            model.heads.rerank_head.weight.clone(),
        );
        for (i, (n1, attn, n2, f)) in model.gqa_blocks.iter().enumerate() {
            hf_map.insert(format!("layers.{i}.attn.norm.weight"), n1.weight.clone());
            hf_map.insert(
                format!("layers.{i}.attn.q_proj.weight"),
                attn.q_proj.weight.clone(),
            );
            hf_map.insert(
                format!("layers.{i}.attn.k_proj.weight"),
                attn.k_proj.weight.clone(),
            );
            hf_map.insert(
                format!("layers.{i}.attn.v_proj.weight"),
                attn.v_proj.weight.clone(),
            );
            hf_map.insert(
                format!("layers.{i}.attn.o_proj.weight"),
                attn.o_proj.weight.clone(),
            );
            hf_map.insert(format!("layers.{i}.ffn.norm.weight"), n2.weight.clone());
            hf_map.insert(
                format!("layers.{i}.ffn.gate_proj.weight"),
                f.gate_proj.weight.clone(),
            );
            hf_map.insert(
                format!("layers.{i}.ffn.up_proj.weight"),
                f.up_proj.weight.clone(),
            );
            hf_map.insert(
                format!("layers.{i}.ffn.down_proj.weight"),
                f.down_proj.weight.clone(),
            );
        }

        let mut hf_target =
            HybridSecurityModel::from_config_deterministic(cfg.clone(), 777).unwrap();
        hf_target.load_from_weight_map(&hf_map).unwrap();
        assert_eq!(hf_target.collect_named_tensors(), exported);

        // Verify staged commit works cleanly with 0 recurrent layers
        let base_state = MaterializedModelState::empty(cfg.num_gqa_layers, 0, cfg.hidden_dim);
        let kv_stride = cfg.num_kv_heads * cfg.head_dim;
        let step_len = 3;
        let staged = StagedForwardOutput {
            step_len,
            vocab_size: cfg.vocab_size,
            lm_logits: vec![0.0; step_len * cfg.vocab_size],
            final_hidden: vec![0.1; step_len * cfg.hidden_dim],
            staged_gqa_k: vec![vec![1.0; step_len * kv_stride]; cfg.num_gqa_layers],
            staged_gqa_v: vec![vec![2.0; step_len * kv_stride]; cfg.num_gqa_layers],
            staged_recurrent_trajectories: Vec::new(),
        };
        let committed = staged
            .commit_at_slot(&base_state, 1, cfg.num_kv_heads, cfg.head_dim)
            .unwrap();
        assert_eq!(committed.materialized_len, 2);
        assert_eq!(committed.gqa_k.len(), cfg.num_gqa_layers);
        assert_eq!(committed.gqa_k[0].len(), 2 * kv_stride);
        assert!(committed.recurrent_h.is_empty());
    }

    #[test]
    fn bidirectional_modernbert_config_builds_embeds_and_loads_fused_hf_qkv_and_gate_up() {
        let cfg = small_modernbert_config();
        let model = HybridSecurityModel::from_config_deterministic(cfg.clone(), 123).unwrap();
        assert_eq!(model.gqa_blocks.len(), 2);
        assert!(model.recurrent_blocks.is_empty());

        // Embedding lookup and normalized pooling path
        let tokens = [TokenId(1), TokenId(5), TokenId(9)];
        let emb_hidden = model.embedding.forward(&tokens).unwrap();
        assert_eq!(emb_hidden.len(), tokens.len() * cfg.hidden_dim);
        let emb_vec = model
            .heads
            .embed_normalized(
                &emb_hidden,
                tokens.len(),
                cfg.hidden_dim,
                PoolingStrategy::Mean,
            )
            .unwrap();
        assert_eq!(emb_vec.len(), cfg.hidden_dim);
        let norm_sq: f32 = emb_vec.iter().map(|v| v * v).sum();
        assert!((norm_sq - 1.0).abs() < 1e-4);

        // ModernBERT-style canonical HF map with fused qkv_proj and gate_up_proj and omitted lm/task heads
        let mut hf_map = BTreeMap::new();
        hf_map.insert(
            "embed.tokens.weight".to_string(),
            model.embedding.table.clone(),
        );
        hf_map.insert(
            "norm.final.weight".to_string(),
            model.final_norm.weight.clone(),
        );
        for (i, (n1, attn, n2, f)) in model.gqa_blocks.iter().enumerate() {
            hf_map.insert(format!("layers.{i}.attn.norm.weight"), n1.weight.clone());
            let mut fused_qkv = Vec::new();
            fused_qkv.extend_from_slice(&attn.q_proj.weight);
            fused_qkv.extend_from_slice(&attn.k_proj.weight);
            fused_qkv.extend_from_slice(&attn.v_proj.weight);
            hf_map.insert(format!("layers.{i}.attn.qkv_proj.weight"), fused_qkv);
            hf_map.insert(
                format!("layers.{i}.attn.o_proj.weight"),
                attn.o_proj.weight.clone(),
            );
            hf_map.insert(format!("layers.{i}.ffn.norm.weight"), n2.weight.clone());
            let mut fused_gu = Vec::new();
            fused_gu.extend_from_slice(&f.gate_proj.weight);
            fused_gu.extend_from_slice(&f.up_proj.weight);
            hf_map.insert(format!("layers.{i}.ffn.gate_up_proj.weight"), fused_gu);
            hf_map.insert(
                format!("layers.{i}.ffn.down_proj.weight"),
                f.down_proj.weight.clone(),
            );
        }

        let mut loaded = HybridSecurityModel::from_config_deterministic(cfg.clone(), 456).unwrap();
        loaded.load_from_weight_map(&hf_map).unwrap();
        assert_eq!(loaded.embedding.table, model.embedding.table);
        assert_eq!(loaded.final_norm.weight, model.final_norm.weight);
        assert_eq!(
            loaded.gqa_blocks[0].1.q_proj.weight,
            model.gqa_blocks[0].1.q_proj.weight
        );
        assert_eq!(
            loaded.gqa_blocks[1].3.up_proj.weight,
            model.gqa_blocks[1].3.up_proj.weight
        );
        // Verify tied LM head matches transpose of embedding table
        assert_eq!(loaded.heads.lm_head.weight[0], model.embedding.table[0]);
        assert_eq!(
            loaded.heads.lm_head.weight[cfg.vocab_size],
            model.embedding.table[1]
        );
    }

    #[test]
    fn rejects_invalid_model_configs() {
        let mut bad_gqa = small_qwen25_config();
        bad_gqa.num_q_heads = 5;
        bad_gqa.num_kv_heads = 2;
        assert!(HybridSecurityModel::from_config_deterministic(bad_gqa, 1).is_err());

        let mut zero_layers = small_qwen25_config();
        zero_layers.num_gqa_layers = 0;
        zero_layers.num_recurrent_layers = 0;
        assert!(HybridSecurityModel::from_config_deterministic(zero_layers, 1).is_err());

        let mut zero_vocab = small_qwen25_config();
        zero_vocab.vocab_size = 0;
        assert!(HybridSecurityModel::from_config_deterministic(zero_vocab, 1).is_err());

        let mut zero_hidden = small_qwen25_config();
        zero_hidden.hidden_dim = 0;
        assert!(HybridSecurityModel::from_config_deterministic(zero_hidden, 1).is_err());

        let mut zero_head_dim = small_qwen25_config();
        zero_head_dim.head_dim = 0;
        assert!(HybridSecurityModel::from_config_deterministic(zero_head_dim, 1).is_err());

        let mut zero_ffn = small_qwen25_config();
        zero_ffn.ffn_dim = 0;
        assert!(HybridSecurityModel::from_config_deterministic(zero_ffn, 1).is_err());

        let mut zero_kv = small_qwen25_config();
        zero_kv.num_kv_heads = 0;
        assert!(HybridSecurityModel::from_config_deterministic(zero_kv, 1).is_err());
    }

    #[test]
    fn hf_weight_map_transposes_pytorch_layouts_and_applies_qwen_qkv_biases() {
        let cfg = ModelConfig {
            arch_id: "qwen2-micro-test".to_string(),
            vocab_size: 16,
            hidden_dim: 8,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            ffn_dim: 12,
            num_gqa_layers: 1,
            num_recurrent_layers: 0,
            layer_sliding_windows: vec![None],
            max_context_window: 64,
            rms_eps: 1e-6,
            rope_theta: 1_000_000.0,
            num_classes: 2,
            num_sequence_tags: 3,
            embedding_space_id: "tv-qwen-test".to_string(),
            dtype: tensvode_core_dtype::DType::FP32,
        };
        let transpose = |src: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            let mut dst = vec![0.0_f32; src.len()];
            for r in 0..rows {
                for c in 0..cols {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
            dst
        };

        let ref_model =
            HybridSecurityModel::from_config_deterministic(cfg.clone(), 0xCAFE).unwrap();
        let h = cfg.hidden_dim;
        let q = cfg.num_q_heads * cfg.head_dim;
        let kv = cfg.num_kv_heads * cfg.head_dim;
        let ffn = cfg.ffn_dim;

        // Export weights in PyTorch `[out_features, in_features]` layout
        let mut hf_map = BTreeMap::new();
        hf_map.insert(
            "model.embed_tokens.weight".to_string(),
            ref_model.embedding.table.clone(),
        );
        hf_map.insert(
            "model.norm.weight".to_string(),
            ref_model.final_norm.weight.clone(),
        );
        hf_map.insert(
            "lm_head.weight".to_string(),
            transpose(&ref_model.heads.lm_head.weight, h, cfg.vocab_size),
        );
        let (n1, attn, n2, f) = &ref_model.gqa_blocks[0];
        hf_map.insert(
            "model.layers.0.input_layernorm.weight".to_string(),
            n1.weight.clone(),
        );
        hf_map.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            transpose(&attn.q_proj.weight, h, q),
        );
        hf_map.insert(
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            transpose(&attn.k_proj.weight, h, kv),
        );
        hf_map.insert(
            "model.layers.0.self_attn.v_proj.weight".to_string(),
            transpose(&attn.v_proj.weight, h, kv),
        );
        hf_map.insert(
            "model.layers.0.self_attn.o_proj.weight".to_string(),
            transpose(&attn.o_proj.weight, q, h),
        );
        hf_map.insert(
            "model.layers.0.post_attention_layernorm.weight".to_string(),
            n2.weight.clone(),
        );
        hf_map.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            transpose(&f.gate_proj.weight, h, ffn),
        );
        hf_map.insert(
            "model.layers.0.mlp.up_proj.weight".to_string(),
            transpose(&f.up_proj.weight, h, ffn),
        );
        hf_map.insert(
            "model.layers.0.mlp.down_proj.weight".to_string(),
            transpose(&f.down_proj.weight, ffn, h),
        );

        let mut loaded =
            HybridSecurityModel::from_config_deterministic(cfg.clone(), 0x1111).unwrap();
        loaded.load_from_hf_weight_map(&hf_map).unwrap();

        assert_eq!(loaded.embedding.table, ref_model.embedding.table);
        assert_eq!(loaded.final_norm.weight, ref_model.final_norm.weight);
        assert_eq!(loaded.heads.lm_head.weight, ref_model.heads.lm_head.weight);
        assert_eq!(
            loaded.gqa_blocks[0].1.q_proj.weight,
            ref_model.gqa_blocks[0].1.q_proj.weight
        );
        assert_eq!(
            loaded.gqa_blocks[0].1.k_proj.weight,
            ref_model.gqa_blocks[0].1.k_proj.weight
        );
        assert_eq!(
            loaded.gqa_blocks[0].1.v_proj.weight,
            ref_model.gqa_blocks[0].1.v_proj.weight
        );
        assert_eq!(
            loaded.gqa_blocks[0].1.o_proj.weight,
            ref_model.gqa_blocks[0].1.o_proj.weight
        );
        assert_eq!(
            loaded.gqa_blocks[0].3.gate_proj.weight,
            ref_model.gqa_blocks[0].3.gate_proj.weight
        );
        assert_eq!(
            loaded.gqa_blocks[0].3.up_proj.weight,
            ref_model.gqa_blocks[0].3.up_proj.weight
        );
        assert_eq!(
            loaded.gqa_blocks[0].3.down_proj.weight,
            ref_model.gqa_blocks[0].3.down_proj.weight
        );

        // Adding non-zero Qwen2 QKV biases must load cleanly
        hf_map.insert(
            "model.layers.0.self_attn.q_proj.bias".to_string(),
            vec![0.25; q],
        );
        hf_map.insert(
            "model.layers.0.self_attn.k_proj.bias".to_string(),
            vec![-0.15; kv],
        );
        hf_map.insert(
            "model.layers.0.self_attn.v_proj.bias".to_string(),
            vec![0.35; kv],
        );
        loaded.load_from_hf_weight_map(&hf_map).unwrap();
        assert_eq!(
            loaded.gqa_blocks[0].1.q_bias.as_deref(),
            Some(&vec![0.25; q][..])
        );
        assert_eq!(
            loaded.gqa_blocks[0].1.k_bias.as_deref(),
            Some(&vec![-0.15; kv][..])
        );
        assert_eq!(
            loaded.gqa_blocks[0].1.v_bias.as_deref(),
            Some(&vec![0.35; kv][..])
        );

        // Tied-embedding fallback when explicit lm_head.weight is removed
        hf_map.remove("lm_head.weight");
        loaded.load_from_hf_weight_map(&hf_map).unwrap();
        assert_eq!(
            loaded.heads.lm_head.weight,
            transpose(&ref_model.embedding.table, cfg.vocab_size, h)
        );
    }
}
