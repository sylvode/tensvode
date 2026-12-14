//! Executable `Qwen4HybridModel` assembling the interleaved 3:1 `Qwen4-35B-A3B` architecture:
//! 3 `GatedDeltaNetLayer` blocks + 1 Partial-RoPE GQA block per group, paired at every layer with
//! `SparseQuantizedMoeLayer` (Top-K Q4_0 experts + `GatedSharedExpert`), 4-stream
//! `HyperConnectionBlock` residual mixing, final-layer MTP hidden-state tap, and rollback-exact
//! speculative verification.

use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_config::{ModelConfig, MoeHybridSpec};
use tensvode_model_embedding::TokenEmbedding;
use tensvode_model_moe::{
    GatedSharedExpert, HyperConnectionBlock, QuantizedQ4ExpertWeights, SparseQuantizedMoeLayer,
};
use tensvode_model_norm::RmsNormLayer;
use tensvode_model_recurrent::{GatedDeltaNetConfig, GatedDeltaNetLayer, GatedDeltaNetState};
use tensvode_model_rope::apply_partial_rope_with_positions;

/// Decoder layer attention/recurrence family in the `Qwen4` 3:1 interleaved hybrid schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    GatedDeltaNet,
    FullPartialRopeGqa,
}

/// Per-GQA-layer KV cache storing partial-RoPE rotated keys and values in `[seq_len, kv_dim]` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4GqaKvCache {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl Qwen4GqaKvCache {
    #[must_use]
    pub fn empty(num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            num_kv_heads,
            head_dim,
        }
    }

    #[inline]
    #[must_use]
    pub fn kv_stride(&self) -> usize {
        self.num_kv_heads.saturating_mul(self.head_dim)
    }

    #[inline]
    #[must_use]
    pub fn seq_len(&self) -> usize {
        let stride = self.kv_stride();
        self.keys.len().checked_div(stride).unwrap_or(0)
    }

    pub fn validate(&self, expected_kv_heads: usize, expected_head_dim: usize) -> CoreResult<()> {
        if self.num_kv_heads != expected_kv_heads || self.head_dim != expected_head_dim {
            return Err(CoreError::InvalidLayout(
                "Qwen4GqaKvCache head geometry mismatch",
            ));
        }
        let stride = self.kv_stride();
        if stride == 0 || self.keys.len() != self.values.len() || self.keys.len() % stride != 0 {
            return Err(CoreError::InvalidLayout(
                "Qwen4GqaKvCache buffer length mismatch",
            ));
        }
        Ok(())
    }
}

/// Cloneable recurrent + KV state for `Qwen4HybridModel`, supporting exact speculative rollback.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4HybridState {
    pub seq_pos: usize,
    pub deltanet_states: Vec<GatedDeltaNetState>,
    pub gqa_kv_caches: Vec<Qwen4GqaKvCache>,
}

/// Staged verification output for a multi-token speculative batch starting from a base state.
#[derive(Clone, Debug)]
pub struct Qwen4StagedOutput {
    pub step_len: usize,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    /// Flattened `[step_len, vocab_size]` language-model logits.
    pub logits: Vec<f32>,
    /// Flattened `[step_len, hidden_dim]` post-final-norm hidden states.
    pub final_hidden: Vec<f32>,
    /// Optional final-layer MTP hidden tap (`[step_len, hidden_dim]`) for speculative drafting.
    pub mtp_hidden_tap: Option<Vec<f32>>,
    /// Per-slot rollbackable state trajectory: index `i` is exact state after `tokens[0..=i]`.
    pub state_trajectory: Vec<Qwen4HybridState>,
}

impl Qwen4StagedOutput {
    /// Commits and returns the exact `Qwen4HybridState` after consuming `tokens[0..=slot_idx]`,
    /// discarding any speculative state beyond `slot_idx`.
    pub fn commit_at_slot(&self, slot_idx: usize) -> CoreResult<Qwen4HybridState> {
        if slot_idx >= self.step_len || slot_idx >= self.state_trajectory.len() {
            return Err(CoreError::InvalidLayout(
                "Qwen4StagedOutput::commit_at_slot exceeds executed step_len",
            ));
        }
        Ok(self.state_trajectory[slot_idx].clone())
    }

    /// Returns the `[vocab_size]` logit slice for token slot `slot_idx`.
    pub fn logits_at_slot(&self, slot_idx: usize) -> CoreResult<&[f32]> {
        if slot_idx >= self.step_len {
            return Err(CoreError::InvalidLayout(
                "Qwen4StagedOutput::logits_at_slot exceeds executed step_len",
            ));
        }
        let start = slot_idx * self.vocab_size;
        let end = start + self.vocab_size;
        self.logits.get(start..end).ok_or(CoreError::InvalidLayout(
            "Qwen4StagedOutput logits buffer shorter than expected",
        ))
    }

    /// Returns the `[hidden_dim]` final-layer MTP hidden tap slice for token slot `slot_idx`.
    pub fn mtp_tap_at_slot(&self, slot_idx: usize) -> CoreResult<Option<&[f32]>> {
        if slot_idx >= self.step_len {
            return Err(CoreError::InvalidLayout(
                "Qwen4StagedOutput::mtp_tap_at_slot exceeds executed step_len",
            ));
        }
        let Some(tap) = &self.mtp_hidden_tap else {
            return Ok(None);
        };
        let start = slot_idx * self.hidden_dim;
        let end = start + self.hidden_dim;
        let slice = tap.get(start..end).ok_or(CoreError::InvalidLayout(
            "Qwen4StagedOutput mtp_hidden_tap shorter than expected",
        ))?;
        Ok(Some(slice))
    }
}

/// Full GQA causal attention layer applying Partial RoPE (`partial_rotary_factor`, interleaved).
#[derive(Clone, Debug)]
pub struct Qwen4PartialRopeGqaLayer {
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub interleaved_rope: bool,
    /// `[num_q_heads * head_dim, hidden_dim]` row-major.
    pub q_proj: Vec<f32>,
    /// `[num_kv_heads * head_dim, hidden_dim]` row-major.
    pub k_proj: Vec<f32>,
    /// `[num_kv_heads * head_dim, hidden_dim]` row-major.
    pub v_proj: Vec<f32>,
    /// `[hidden_dim, num_q_heads * head_dim]` row-major.
    pub o_proj: Vec<f32>,
}

impl Qwen4PartialRopeGqaLayer {
    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_dim == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.head_dim % 2 != 0
            || self.num_q_heads % self.num_kv_heads != 0
        {
            return Err(CoreError::Config(
                "invalid Qwen4PartialRopeGqaLayer head configuration",
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(CoreError::Config(
                "Qwen4PartialRopeGqaLayer requires finite positive rope_theta",
            ));
        }
        if !self.partial_rotary_factor.is_finite()
            || !(0.0..=1.0).contains(&self.partial_rotary_factor)
        {
            return Err(CoreError::Config(
                "Qwen4PartialRopeGqaLayer requires partial_rotary_factor in [0.0, 1.0]",
            ));
        }
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        if self.q_proj.len() != q_dim * self.hidden_dim
            || self.k_proj.len() != kv_dim * self.hidden_dim
            || self.v_proj.len() != kv_dim * self.hidden_dim
            || self.o_proj.len() != self.hidden_dim * q_dim
        {
            return Err(CoreError::InvalidLayout(
                "Qwen4PartialRopeGqaLayer weight dimension mismatch",
            ));
        }
        Ok(())
    }

    /// Executes one incremental causal GQA step with Partial RoPE, appending to `kv_cache`.
    pub fn forward_step(
        &self,
        x: &[f32],
        pos: usize,
        kv_cache: &mut Qwen4GqaKvCache,
    ) -> CoreResult<Vec<f32>> {
        self.validate()?;
        kv_cache.validate(self.num_kv_heads, self.head_dim)?;
        if x.len() != self.hidden_dim {
            return Err(CoreError::InvalidLayout(
                "Qwen4PartialRopeGqaLayer::forward_step input length mismatch",
            ));
        }
        if kv_cache.seq_len() != pos {
            return Err(CoreError::InvalidLayout(
                "Qwen4PartialRopeGqaLayer KV cache length does not match token position",
            ));
        }

        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;

        let q_raw = dense_matvec(&self.q_proj, x, q_dim, self.hidden_dim);
        let k_raw = dense_matvec(&self.k_proj, x, kv_dim, self.hidden_dim);
        let v_new = dense_matvec(&self.v_proj, x, kv_dim, self.hidden_dim);

        let positions = [pos as u32];
        let q_rope = apply_partial_rope_with_positions(
            &q_raw,
            &positions,
            self.num_q_heads,
            self.head_dim,
            self.rope_theta,
            self.partial_rotary_factor,
            self.interleaved_rope,
        )?;
        let k_rope = apply_partial_rope_with_positions(
            &k_raw,
            &positions,
            self.num_kv_heads,
            self.head_dim,
            self.rope_theta,
            self.partial_rotary_factor,
            self.interleaved_rope,
        )?;

        kv_cache.keys.extend_from_slice(&k_rope);
        kv_cache.values.extend_from_slice(&v_new);

        let kv_len = kv_cache.seq_len();
        let group_ratio = self.num_q_heads / self.num_kv_heads;
        let scale = 1.0_f64 / (self.head_dim as f64).sqrt();
        let mut attn_out = vec![0.0_f32; q_dim];

        for qh in 0..self.num_q_heads {
            let kvh = qh / group_ratio;
            let q_slice = &q_rope[qh * self.head_dim..(qh + 1) * self.head_dim];

            let mut scores = Vec::with_capacity(kv_len);
            let mut max_score = f64::NEG_INFINITY;
            for ki in 0..kv_len {
                let k_off = ki * kv_dim + kvh * self.head_dim;
                let k_slice = &kv_cache.keys[k_off..k_off + self.head_dim];
                let mut dot = 0.0_f64;
                for (&qv, &kv) in q_slice.iter().zip(k_slice.iter()) {
                    dot += f64::from(qv) * f64::from(kv);
                }
                let s = dot * scale;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }

            if !max_score.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite attention score in Qwen4PartialRopeGqaLayer",
                ));
            }

            let mut exp_sum = 0.0_f64;
            for s in &mut scores {
                let w = (*s - max_score).exp();
                *s = w;
                exp_sum += w;
            }
            let inv_sum = 1.0_f64 / exp_sum;

            let out_head = &mut attn_out[qh * self.head_dim..(qh + 1) * self.head_dim];
            for (d, dst) in out_head.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (ki, &w) in scores.iter().enumerate() {
                    let v_off = ki * kv_dim + kvh * self.head_dim + d;
                    acc += (w * inv_sum) * f64::from(kv_cache.values[v_off]);
                }
                *dst = acc as f32;
            }
        }

        Ok(dense_matvec(
            &self.o_proj,
            &attn_out,
            self.hidden_dim,
            q_dim,
        ))
    }
}

/// Token-mixing sub-layer inside a `Qwen4DecoderLayer`.
#[derive(Clone, Debug)]
pub enum Qwen4TokenMixer {
    GatedDeltaNet(GatedDeltaNetLayer),
    FullPartialRopeGqa(Qwen4PartialRopeGqaLayer),
}

/// Single decoder layer pairing either `GatedDeltaNet` or `FullPartialRopeGqa` with
/// `SparseQuantizedMoeLayer` (Top-K Q4_0 experts + `GatedSharedExpert`) and 4-stream
/// `HyperConnectionBlock` residual mixing.
#[derive(Clone, Debug)]
pub struct Qwen4DecoderLayer {
    pub kind: Qwen4LayerKind,
    pub input_norm: RmsNormLayer,
    pub mixer: Qwen4TokenMixer,
    pub attn_hc: HyperConnectionBlock,
    pub post_attn_norm: RmsNormLayer,
    pub moe: SparseQuantizedMoeLayer,
    pub moe_hc: HyperConnectionBlock,
}

/// Executable `Qwen4HybridModel` following the interleaved 3:1 `Qwen4-35B-A3B` layer topology
/// (`[GatedDeltaNet, GatedDeltaNet, GatedDeltaNet, FullPartialRopeGqa] x N`).
#[derive(Clone, Debug)]
pub struct Qwen4HybridModel {
    pub config: ModelConfig,
    pub moe_spec: MoeHybridSpec,
    pub embedding: TokenEmbedding,
    pub layers: Vec<Qwen4DecoderLayer>,
    pub final_norm: RmsNormLayer,
    /// `[vocab_size, hidden_dim]` row-major language-model output projection.
    pub lm_head_weight: Vec<f32>,
    /// Enables capturing the final decoder layer hidden state as an MTP hidden tap.
    pub capture_mtp_tap: bool,
}

impl Qwen4HybridModel {
    /// Deterministically constructs a scaled `Qwen4HybridModel` with `num_groups` 3:1 blocks
    /// (`3 * num_groups` `GatedDeltaNet` layers + `num_groups` `FullPartialRopeGqa` layers).
    ///
    /// For example, `num_groups = 1` builds 3 Gated DeltaNet layers followed by 1 Full
    /// Partial-RoPE (0.25, interleaved) GQA layer (4 layers total), every layer paired with
    /// Top-K Q4_0 MoE, a sigmoid-gated shared expert, and 4-stream Hyper-Connections.
    pub fn deterministic_scaled(
        num_groups: usize,
        hidden_dim: usize,
        num_experts: usize,
        top_k: usize,
        vocab_size: usize,
        seed: u64,
    ) -> CoreResult<Self> {
        if num_groups == 0 {
            return Err(CoreError::Config("num_groups must be > 0"));
        }
        if hidden_dim == 0 {
            return Err(CoreError::Config("hidden_dim must be > 0"));
        }
        if num_experts == 0 {
            return Err(CoreError::Config("num_experts must be > 0"));
        }
        if top_k == 0 || top_k > num_experts {
            return Err(CoreError::Config("top_k must be in 1..=num_experts"));
        }
        if vocab_size == 0 {
            return Err(CoreError::Config("vocab_size must be > 0"));
        }

        let mut rng_state = if seed == 0 { 0x5157_4E34_0001 } else { seed };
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

        let num_q_heads = if hidden_dim >= 32 && hidden_dim % 4 == 0 {
            4
        } else {
            2
        };
        let num_kv_heads = 2;
        let raw_head_dim = (hidden_dim / num_q_heads).max(8);
        let head_dim = if raw_head_dim % 2 == 0 {
            raw_head_dim
        } else {
            raw_head_dim + 1
        };
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let delta_key_heads = 2;
        let delta_value_heads = 4;
        let delta_head_dim = (hidden_dim / 4).clamp(4, 32);
        let delta_cfg = GatedDeltaNetConfig {
            hidden_dim,
            num_key_heads: delta_key_heads,
            num_value_heads: delta_value_heads,
            key_head_dim: delta_head_dim,
            value_head_dim: delta_head_dim,
            conv_kernel_dim: 4,
        };
        delta_cfg.validate()?;

        let expert_intermediate_dim = hidden_dim.max(16);
        let shared_intermediate_dim = hidden_dim.max(16);
        let hc_count = 4;
        let hc_low_rank = (hidden_dim / 4).clamp(2, 16);
        let partial_rotary_factor = 0.25_f32;
        let rope_theta = 10_000_000.0_f32;
        let rms_eps = 1e-6_f32;

        let embedding = TokenEmbedding {
            table: gen_vec(vocab_size * hidden_dim, 0.08),
            vocab_size,
            hidden_dim,
        };

        let total_layers = num_groups * 4;
        let mut layers = Vec::with_capacity(total_layers);

        for group in 0..num_groups {
            for slot in 0..4 {
                let kind = if slot < 3 {
                    Qwen4LayerKind::GatedDeltaNet
                } else {
                    Qwen4LayerKind::FullPartialRopeGqa
                };
                let _layer_idx = group * 4 + slot;

                let input_norm = RmsNormLayer {
                    weight: vec![1.0_f32; hidden_dim],
                    eps: rms_eps,
                };
                let post_attn_norm = RmsNormLayer {
                    weight: vec![1.0_f32; hidden_dim],
                    eps: rms_eps,
                };

                let mixer = match kind {
                    Qwen4LayerKind::GatedDeltaNet => {
                        let conv_dim = delta_cfg.conv_dim();
                        let v_dim = delta_cfg.v_dim();
                        let n_vh = delta_cfg.num_value_heads;
                        let delta_layer = GatedDeltaNetLayer {
                            config: delta_cfg.clone(),
                            qkv_proj_weight: gen_vec(hidden_dim * conv_dim, 0.06),
                            gate_proj_weight: gen_vec(hidden_dim * v_dim, 0.06),
                            alpha_proj_weight: gen_vec(hidden_dim * n_vh, 0.12),
                            beta_proj_weight: gen_vec(hidden_dim * n_vh, 0.12),
                            conv_weight: gen_vec(conv_dim * delta_cfg.conv_kernel_dim, 0.2),
                            conv_bias: gen_vec(conv_dim, 0.05),
                            out_proj_weight: gen_vec(v_dim * hidden_dim, 0.06),
                        };
                        delta_layer.validate()?;
                        Qwen4TokenMixer::GatedDeltaNet(delta_layer)
                    }
                    Qwen4LayerKind::FullPartialRopeGqa => {
                        let gqa_layer = Qwen4PartialRopeGqaLayer {
                            hidden_dim,
                            num_q_heads,
                            num_kv_heads,
                            head_dim,
                            rope_theta,
                            partial_rotary_factor,
                            interleaved_rope: true,
                            q_proj: gen_vec(q_dim * hidden_dim, 0.06),
                            k_proj: gen_vec(kv_dim * hidden_dim, 0.06),
                            v_proj: gen_vec(kv_dim * hidden_dim, 0.06),
                            o_proj: gen_vec(hidden_dim * q_dim, 0.06),
                        };
                        gqa_layer.validate()?;
                        Qwen4TokenMixer::FullPartialRopeGqa(gqa_layer)
                    }
                };

                let mut attn_hc =
                    HyperConnectionBlock::identity_initialized(hc_count, hidden_dim, hc_low_rank)?;
                attn_hc.down_proj = gen_vec(hc_low_rank * hidden_dim, 0.05);
                attn_hc.alpha_proj = gen_vec(hc_count * hc_count * hc_low_rank, 0.05);
                attn_hc.beta_proj = gen_vec(hc_count * hc_low_rank, 0.05);
                attn_hc.input_proj = gen_vec(hc_count * hc_low_rank, 0.05);
                attn_hc.validate()?;

                let mut moe_hc =
                    HyperConnectionBlock::identity_initialized(hc_count, hidden_dim, hc_low_rank)?;
                moe_hc.down_proj = gen_vec(hc_low_rank * hidden_dim, 0.05);
                moe_hc.alpha_proj = gen_vec(hc_count * hc_count * hc_low_rank, 0.05);
                moe_hc.beta_proj = gen_vec(hc_count * hc_low_rank, 0.05);
                moe_hc.input_proj = gen_vec(hc_count * hc_low_rank, 0.05);
                moe_hc.validate()?;

                let mut experts = Vec::with_capacity(num_experts);
                for _ in 0..num_experts {
                    let g = gen_vec(expert_intermediate_dim * hidden_dim, 0.08);
                    let u = gen_vec(expert_intermediate_dim * hidden_dim, 0.08);
                    let d = gen_vec(hidden_dim * expert_intermediate_dim, 0.08);
                    experts.push(QuantizedQ4ExpertWeights::quantize_from_f32(
                        &g,
                        &u,
                        &d,
                        hidden_dim,
                        expert_intermediate_dim,
                    )?);
                }

                let shared_expert = GatedSharedExpert {
                    hidden_dim,
                    intermediate_dim: shared_intermediate_dim,
                    gate_proj: gen_vec(shared_intermediate_dim * hidden_dim, 0.06),
                    up_proj: gen_vec(shared_intermediate_dim * hidden_dim, 0.06),
                    down_proj: gen_vec(hidden_dim * shared_intermediate_dim, 0.06),
                    shared_expert_gate: gen_vec(hidden_dim, 0.15),
                };

                let moe = SparseQuantizedMoeLayer {
                    router_weight: gen_vec(num_experts * hidden_dim, 0.15),
                    top_k,
                    experts,
                    shared_expert: Some(shared_expert),
                    hidden_dim,
                };

                layers.push(Qwen4DecoderLayer {
                    kind,
                    input_norm,
                    mixer,
                    attn_hc,
                    post_attn_norm,
                    moe,
                    moe_hc,
                });
            }
        }

        let final_norm = RmsNormLayer {
            weight: vec![1.0_f32; hidden_dim],
            eps: rms_eps,
        };
        let lm_head_weight = gen_vec(vocab_size * hidden_dim, 0.06);

        let config = ModelConfig {
            arch_id: "qwen4-35b-a3b-scaled".to_string(),
            vocab_size,
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            ffn_dim: expert_intermediate_dim,
            num_gqa_layers: num_groups,
            num_recurrent_layers: num_groups * 3,
            layer_sliding_windows: vec![None; num_groups],
            max_context_window: 262_144,
            rms_eps,
            rope_theta,
            num_classes: 8,
            num_sequence_tags: 9,
            embedding_space_id: "tv-qwen4-hybrid-emb-v1".to_string(),
            dtype: DType::FP32,
        };

        let moe_spec = MoeHybridSpec {
            num_experts,
            num_experts_per_tok: top_k,
            shared_expert_intermediate_size: shared_intermediate_dim,
            partial_rotary_factor,
            mtp_num_hidden_layers: 1,
            hc_count,
            ple_embed_dim: hidden_dim,
        };

        Ok(Self {
            config,
            moe_spec,
            embedding,
            layers,
            final_norm,
            lm_head_weight,
            capture_mtp_tap: true,
        })
    }

    /// Returns the ordered layer topology (`[GatedDeltaNet, GatedDeltaNet, GatedDeltaNet, FullPartialRopeGqa] x N`).
    #[must_use]
    pub fn layer_kinds(&self) -> Vec<Qwen4LayerKind> {
        self.layers.iter().map(|l| l.kind).collect()
    }

    /// Creates a zero-initialized `Qwen4HybridState` matching all DeltaNet and GQA layers.
    pub fn initial_state(&self) -> CoreResult<Qwen4HybridState> {
        let mut deltanet_states = Vec::new();
        let mut gqa_kv_caches = Vec::new();
        for layer in &self.layers {
            match &layer.mixer {
                Qwen4TokenMixer::GatedDeltaNet(delta) => {
                    deltanet_states.push(GatedDeltaNetState::zeros(&delta.config)?);
                }
                Qwen4TokenMixer::FullPartialRopeGqa(gqa) => {
                    gqa_kv_caches.push(Qwen4GqaKvCache::empty(gqa.num_kv_heads, gqa.head_dim));
                }
            }
        }
        Ok(Qwen4HybridState {
            seq_pos: 0,
            deltanet_states,
            gqa_kv_caches,
        })
    }

    /// Executes a single incremental autoregressive step for `token_id`, mutating `state` in place,
    /// and returning `(logits, mtp_hidden_tap)` where `logits` has length `vocab_size` and
    /// `mtp_hidden_tap` is the final decoder layer post-norm hidden state (`[hidden_dim]`).
    pub fn forward_step(
        &self,
        token_id: TokenId,
        state: &mut Qwen4HybridState,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let h = self.config.hidden_dim;
        let hc_count = self.moe_spec.hc_count;
        if hc_count == 0 || h == 0 || self.config.vocab_size == 0 {
            return Err(CoreError::Config("invalid Qwen4HybridModel dimensions"));
        }
        if self.lm_head_weight.len() != self.config.vocab_size * h {
            return Err(CoreError::InvalidLayout(
                "Qwen4HybridModel lm_head_weight dimension mismatch",
            ));
        }

        let emb = self.embedding.forward(&[token_id])?;
        let mut streams = Vec::with_capacity(hc_count * h);
        for _ in 0..hc_count {
            streams.extend_from_slice(&emb);
        }

        let pos = state.seq_pos;
        let mut delta_idx = 0_usize;
        let mut gqa_idx = 0_usize;

        for layer in &self.layers {
            let attn_in = layer.attn_hc.mix_input(&streams)?;
            let attn_normed =
                rms_norm_row(&attn_in, &layer.input_norm.weight, layer.input_norm.eps)?;

            let attn_out =
                match &layer.mixer {
                    Qwen4TokenMixer::GatedDeltaNet(delta_layer) => {
                        let delta_state = state.deltanet_states.get_mut(delta_idx).ok_or(
                            CoreError::InvalidLayout(
                                "Qwen4HybridState missing GatedDeltaNetState entry",
                            ),
                        )?;
                        delta_idx += 1;
                        delta_layer.forward_step(&attn_normed, delta_state)?
                    }
                    Qwen4TokenMixer::FullPartialRopeGqa(gqa_layer) => {
                        let kv_cache = state.gqa_kv_caches.get_mut(gqa_idx).ok_or(
                            CoreError::InvalidLayout(
                                "Qwen4HybridState missing Qwen4GqaKvCache entry",
                            ),
                        )?;
                        gqa_idx += 1;
                        gqa_layer.forward_step(&attn_normed, pos, kv_cache)?
                    }
                };
            streams = layer.attn_hc.mix_residual(&streams, &attn_out)?;

            let moe_in = layer.moe_hc.mix_input(&streams)?;
            let moe_normed = rms_norm_row(
                &moe_in,
                &layer.post_attn_norm.weight,
                layer.post_attn_norm.eps,
            )?;
            let (moe_out, _active_experts) = layer.moe.forward_token(&moe_normed)?;
            streams = layer.moe_hc.mix_residual(&streams, &moe_out)?;
        }

        if delta_idx != state.deltanet_states.len() || gqa_idx != state.gqa_kv_caches.len() {
            return Err(CoreError::InvalidLayout(
                "Qwen4HybridState layer count does not match Qwen4HybridModel",
            ));
        }

        let inv_streams = 1.0_f32 / (hc_count as f32);
        let mut collapsed = vec![0.0_f32; h];
        for s in 0..hc_count {
            let row = &streams[s * h..(s + 1) * h];
            for (dst, &v) in collapsed.iter_mut().zip(row.iter()) {
                *dst += v * inv_streams;
            }
        }

        let final_hidden = rms_norm_row(&collapsed, &self.final_norm.weight, self.final_norm.eps)?;
        let logits = dense_matvec(
            &self.lm_head_weight,
            &final_hidden,
            self.config.vocab_size,
            h,
        );
        state.seq_pos = pos + 1;

        Ok((logits, final_hidden))
    }

    /// Evaluates a speculative token batch `tokens` starting from `base_state` without mutating
    /// `base_state`, recording per-slot logits, final hidden states, optional MTP hidden tap,
    /// and exact rollbackable `Qwen4HybridState` snapshots for `commit_at_slot`.
    pub fn forward_staged_verify(
        &self,
        tokens: &[TokenId],
        base_state: &Qwen4HybridState,
    ) -> CoreResult<Qwen4StagedOutput> {
        if tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "Qwen4HybridModel::forward_staged_verify requires at least 1 token",
            ));
        }

        let step_len = tokens.len();
        let vocab_size = self.config.vocab_size;
        let hidden_dim = self.config.hidden_dim;

        let mut working_state = base_state.clone();
        let mut logits = Vec::with_capacity(step_len * vocab_size);
        let mut final_hidden = Vec::with_capacity(step_len * hidden_dim);
        let mut state_trajectory = Vec::with_capacity(step_len);

        for &tok in tokens {
            let (step_logits, step_hidden) = self.forward_step(tok, &mut working_state)?;
            logits.extend_from_slice(&step_logits);
            final_hidden.extend_from_slice(&step_hidden);
            state_trajectory.push(working_state.clone());
        }

        let mtp_hidden_tap = if self.capture_mtp_tap {
            Some(final_hidden.clone())
        } else {
            None
        };

        Ok(Qwen4StagedOutput {
            step_len,
            vocab_size,
            hidden_dim,
            logits,
            final_hidden,
            mtp_hidden_tap,
            state_trajectory,
        })
    }
}

fn dense_matvec(weights: &[f32], x: &[f32], out_features: usize, in_features: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_features];
    for (row, dst) in out.iter_mut().enumerate() {
        let w_row = &weights[row * in_features..(row + 1) * in_features];
        let mut acc = 0.0_f32;
        for (&w, &xi) in w_row.iter().zip(x.iter()) {
            acc = w.mul_add(xi, acc);
        }
        *dst = acc;
    }
    out
}

fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> CoreResult<Vec<f32>> {
    let h = weight.len();
    if h == 0 || x.len() != h {
        return Err(CoreError::InvalidLayout("RMSNorm row dimension mismatch"));
    }
    let mut sq_sum = 0.0_f64;
    for &v in x {
        sq_sum += f64::from(v) * f64::from(v);
    }
    let inv_rms = 1.0_f64 / (sq_sum / (h as f64) + f64::from(eps)).sqrt();
    let mut out = Vec::with_capacity(h);
    for (&v, &w) in x.iter().zip(weight.iter()) {
        out.push((f64::from(v) * inv_rms * f64::from(w)) as f32);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn scaled_4_layer_qwen4_hybrid_incremental_generation_produces_finite_logits_and_mtp_taps() {
        let model = Qwen4HybridModel::deterministic_scaled(
            1,   // 3 Gated DeltaNet + 1 Full Partial-RoPE GQA = 4 layers
            32,  // hidden_dim
            16,  // num_experts (Q4_0)
            4,   // top_k
            128, // vocab_size
            0x5157_0004,
        )
        .unwrap();

        assert_eq!(
            model.layer_kinds(),
            vec![
                Qwen4LayerKind::GatedDeltaNet,
                Qwen4LayerKind::GatedDeltaNet,
                Qwen4LayerKind::GatedDeltaNet,
                Qwen4LayerKind::FullPartialRopeGqa,
            ]
        );
        assert_eq!(model.moe_spec.hc_count, 4);
        assert!((model.moe_spec.partial_rotary_factor - 0.25).abs() < 1e-6);

        let mut state = model.initial_state().unwrap();
        assert_eq!(state.deltanet_states.len(), 3);
        assert_eq!(state.gqa_kv_caches.len(), 1);
        assert_eq!(state.seq_pos, 0);

        let prompt = [
            TokenId(3),
            TokenId(17),
            TokenId(42),
            TokenId(7),
            TokenId(99),
        ];
        let mut last_tap = Vec::new();
        for (step, &tok) in prompt.iter().enumerate() {
            let (logits, mtp_tap) = model.forward_step(tok, &mut state).unwrap();
            assert_eq!(logits.len(), 128);
            assert_eq!(mtp_tap.len(), 32);
            assert!(logits.iter().all(|v| v.is_finite()));
            assert!(mtp_tap.iter().all(|v| v.is_finite()));
            assert!(logits.iter().any(|&v| v.abs() > 1e-6));
            assert!(mtp_tap.iter().any(|&v| v.abs() > 1e-6));
            assert_eq!(state.seq_pos, step + 1);
            assert_eq!(state.gqa_kv_caches[0].seq_len(), step + 1);
            last_tap = mtp_tap;
        }

        // Greedy next-token step from the accumulated hybrid state
        let (next_logits, next_tap) = model.forward_step(TokenId(11), &mut state).unwrap();
        assert_eq!(state.seq_pos, 6);
        assert_eq!(state.gqa_kv_caches[0].seq_len(), 6);
        assert!(next_logits.iter().all(|v| v.is_finite()));
        assert_ne!(next_tap, last_tap);
    }

    #[test]
    fn staged_verify_and_rollback_commit_matches_sequential_steps_without_state_pollution() {
        let model = Qwen4HybridModel::deterministic_scaled(1, 32, 16, 4, 64, 0x5157_9903).unwrap();
        let mut base_state = model.initial_state().unwrap();

        // Warm up with a 2-token prefix so both DeltaNet recurrent state and GQA KV cache are non-zero
        let _ = model.forward_step(TokenId(5), &mut base_state).unwrap();
        let _ = model.forward_step(TokenId(12), &mut base_state).unwrap();
        let base_snapshot = base_state.clone();

        // Speculatively verify 5 tokens and accept only up to slot_idx = 2 (rejecting slots 3 and 4)
        let draft_tokens = [
            TokenId(20),
            TokenId(31),
            TokenId(8),
            TokenId(55),
            TokenId(61),
        ];
        let accept_slot = 2;

        let staged = model
            .forward_staged_verify(&draft_tokens, &base_state)
            .unwrap();

        // Base state must remain completely untouched
        assert_eq!(base_state, base_snapshot);
        assert_eq!(staged.step_len, draft_tokens.len());
        assert!(staged.mtp_hidden_tap.is_some());

        // Commit at accepted slot and continue with verified continuation tokens
        let mut rolled_back_state = staged.commit_at_slot(accept_slot).unwrap();
        assert_eq!(rolled_back_state.seq_pos, 2 + accept_slot + 1);
        assert_eq!(
            rolled_back_state.gqa_kv_caches[0].seq_len(),
            2 + accept_slot + 1
        );

        let continuation = [TokenId(14), TokenId(29), TokenId(3)];
        let mut rollback_logits = Vec::new();
        let mut rollback_taps = Vec::new();
        for &tok in &continuation {
            let (l, tap) = model.forward_step(tok, &mut rolled_back_state).unwrap();
            rollback_logits.push(l);
            rollback_taps.push(tap);
        }

        // Reference sequential execution: base_state -> accepted prefix [0..=accept_slot] -> continuation
        let mut ref_state = base_snapshot;
        for (slot, &tok) in draft_tokens.iter().enumerate().take(accept_slot + 1) {
            let (ref_l, ref_tap) = model.forward_step(tok, &mut ref_state).unwrap();
            let staged_l = staged.logits_at_slot(slot).unwrap();
            let staged_tap = staged.mtp_tap_at_slot(slot).unwrap().unwrap();
            for (&a, &b) in staged_l.iter().zip(ref_l.iter()) {
                assert!((a - b).abs() <= 1e-5, "staged logit mismatch: {a} vs {b}");
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (&a, &b) in staged_tap.iter().zip(ref_tap.iter()) {
                assert!((a - b).abs() <= 1e-5, "staged MTP tap mismatch: {a} vs {b}");
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        // Committed state must match reference state identically across all DeltaNet and GQA layers
        assert_eq!(staged.commit_at_slot(accept_slot).unwrap(), ref_state);

        // Continuation after rollback must match reference continuation bit-for-bit
        for (idx, &tok) in continuation.iter().enumerate() {
            let (ref_l, ref_tap) = model.forward_step(tok, &mut ref_state).unwrap();
            for (&a, &b) in rollback_logits[idx].iter().zip(ref_l.iter()) {
                assert!(
                    (a - b).abs() <= 1e-5,
                    "post-rollback logit mismatch: {a} vs {b}"
                );
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (&a, &b) in rollback_taps[idx].iter().zip(ref_tap.iter()) {
                assert!(
                    (a - b).abs() <= 1e-5,
                    "post-rollback tap mismatch: {a} vs {b}"
                );
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        assert_eq!(rolled_back_state, ref_state);
    }

    #[test]
    fn commit_at_slot_rejects_out_of_bounds_index() {
        let model = Qwen4HybridModel::deterministic_scaled(1, 32, 8, 2, 32, 7).unwrap();
        let state = model.initial_state().unwrap();
        let staged = model
            .forward_staged_verify(&[TokenId(1), TokenId(2)], &state)
            .unwrap();
        assert!(staged.commit_at_slot(2).is_err());
        assert!(staged.logits_at_slot(2).is_err());
        assert!(staged.mtp_tap_at_slot(2).is_err());
    }
}
