//! Native safe-Rust `JamSharedCausalPredictor` (`D05`, `F07`) for `JAM-LIBERO-Small`.
//!
//! Implements:
//! - Strict 129-tensor binding (`6` `StateCausalBlock`s + `15` shared tensors, `39,013,056` FP32 params)
//! - Physical-time `TimeIntervalEmbedding` (`[start / 0.05, duration / 0.05]` -> `64` -> `SiLU` -> `384`)
//! - Self-attention with **even/odd interleaved RoPE (`positions = state_time / 0.05`) BEFORE Q/K RMSNorm (`1e-6`)**
//! - Per-step Cross-attention with `norm_kv` (`1e-5`) and Q/K RMSNorm (`1e-6`)
//! - `_state_segments` causal isolation across `!state_valid` gaps and `episode_ids` transitions
//! - World full-history (`context_window = T`) forward (`H = 1..=8` 7-DoF controls OR mutually exclusive
//!   PRX 384-D pre-projected condition tokens) and Policy window-12 (`context_window = min(T, 12)`) forward
//! - Policy incremental sliding-window KV cache (`JamPolicySlidingCache`, verified against full-window Policy)
//! - Separated `hidden`, `delta`, `successor = z + delta` (`state_h` is NEVER used directly as `next`!)
//! - Pluggable hardware accelerator trait [`JamDeviceBackend`] + per-stage [`JamExecutionReceipt`].

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

use crate::jam_bundle::JamStandaloneBundle;
use crate::jam_lora_backward::JamAttentionLora;
use crate::jam_schema::{JamActionNormBounds, JamPredictorConfig, gelu_exact_f64, silu_f64};

/// Per-operator device execution provenance recorded by [`JamSharedCausalPredictor`] (`D05`, `N4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JamExecutionReceipt {
    pub backend_device: String,
    pub precision: String,
    pub op_placements: Vec<(String, String)>,
}

impl JamExecutionReceipt {
    #[must_use]
    pub fn cpu_fp32() -> Self {
        let ops = [
            "time_embedding",
            "condition_projection",
            "self_attn_rope_qk_rmsnorm",
            "cross_attn_qk_rmsnorm",
            "ffn_exact_gelu",
            "final_layernorm",
            "latent_displacement_head",
        ]
        .into_iter()
        .map(|op| (op.to_string(), "cpu:fp32_acc64".to_string()))
        .collect();
        Self {
            backend_device: "cpu".to_string(),
            precision: "fp32".to_string(),
            op_placements: ops,
        }
    }
}

/// Optional GPU accelerator hook (e.g. Apple Metal on macOS in `N4`) for dense matrix projections
/// inside [`JamSharedCausalPredictor`]. Missing/unsupported GPU backends return `CoreError::Unsupported`
/// and NEVER masquerade a CPU fallback as a GPU pass (`Anti-Fake-Green` Gate 1).
pub trait JamDeviceBackend: Send + Sync + std::fmt::Debug {
    fn device_name(&self) -> &'static str;
    fn precision_label(&self) -> &'static str;
    /// Computes `Y[rows, out_dim] = X[rows, in_dim] @ W[out_dim, in_dim]^T + bias`.
    fn linear_batch_f32(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        w: &[f32],
        bias: Option<&[f32]>,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>>;
}

/// Single `StateCausalBlock` weight slice (`19` tensors, `6,300,672` FP32 elements).
#[derive(Clone, Debug)]
pub struct JamLayerWeights {
    pub norm_self_w: Vec<f32>,
    pub norm_self_b: Vec<f32>,
    pub self_qkv_w: Vec<f32>, // [3072, 384]
    pub self_out_w: Vec<f32>, // [384, 1024]
    pub self_out_b: Vec<f32>, // [384]

    pub norm_cross_w: Vec<f32>,
    pub norm_cross_b: Vec<f32>,
    pub cross_norm_kv_w: Vec<f32>,
    pub cross_norm_kv_b: Vec<f32>,
    pub cross_q_w: Vec<f32>,   // [1024, 384]
    pub cross_kv_w: Vec<f32>,  // [2048, 384]
    pub cross_out_w: Vec<f32>, // [384, 1024]
    pub cross_out_b: Vec<f32>, // [384]

    pub norm_ff_w: Vec<f32>,
    pub norm_ff_b: Vec<f32>,
    pub ffn_0_w: Vec<f32>, // [4096, 384]
    pub ffn_0_b: Vec<f32>, // [4096]
    pub ffn_3_w: Vec<f32>, // [384, 4096]
    pub ffn_3_b: Vec<f32>, // [384]
}

/// Mutually exclusive World-branch condition input (`D05`, `D06` §6.2):
/// - `NormalizedRobotActions`: 7-DoF normalized controls `[B, T, H, 7]` (`H = 1..=8`) projected via `action_conditioner.proj`.
/// - `RawLiberoRobotActions`: raw 7-DoF LIBERO controls `[B, T, H, 7]` requiring bound `action_min`/`action_max` (`D04` §4).
/// - `PreProjectedTokens384`: PRX tool/candidate condition tokens `[B, T, H, 384]` bypassing the 7-DoF robot arm projector!
#[derive(Clone, Debug)]
pub enum JamWorldCondition<'a> {
    NormalizedRobotActions {
        actions: &'a [f32],
        mask: &'a [bool],
        action_time: &'a [f32],
        horizon: usize,
    },
    RawLiberoRobotActions {
        raw_actions: &'a [f32],
        mask: &'a [bool],
        action_time: &'a [f32],
        horizon: usize,
    },
    PreProjectedTokens384 {
        tokens: &'a [f32],
        mask: &'a [bool],
        action_time: &'a [f32],
        horizon: usize,
    },
}

/// Separated World-branch output (`hidden`, `delta`, `successor`, `valid_mask`, `receipt`).
#[derive(Clone, Debug, PartialEq)]
pub struct JamWorldOutput {
    pub batch_size: usize,
    pub seq_len: usize,
    pub dim: usize,
    pub hidden: Vec<f32>,
    pub delta: Vec<f32>,
    pub successor: Vec<f32>,
    pub valid_mask: Vec<bool>,
    pub receipt: JamExecutionReceipt,
}

/// Separated Policy-branch output (`hidden`, `delta`, `valid_mask`, `receipt`).
#[derive(Clone, Debug, PartialEq)]
pub struct JamPolicyOutput {
    pub batch_size: usize,
    pub seq_len: usize,
    pub dim: usize,
    pub hidden: Vec<f32>,
    pub delta: Vec<f32>,
    pub valid_mask: Vec<bool>,
    pub receipt: JamExecutionReceipt,
}

/// Incremental sliding-window KV cache (`window = 12`) for the Policy branch (`D05`).
#[derive(Clone, Debug)]
pub struct JamPolicySlidingCache {
    pub batch_size: usize,
    pub window: usize,
    pub text_len_with_plan: usize,
    pub text_mask: Vec<bool>,
    /// Per-layer cached `(tk, tv)` each `[B, heads, L+1, dim_head]`.
    pub text_kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per-layer cached `(k_self, v_self)` each `[B, heads, stored_tokens, dim_head]`.
    pub self_kv: Vec<(Vec<f32>, Vec<f32>)>,
    pub stored_tokens: usize,
    pub state_valid: Vec<bool>,
    pub episode_ids: Vec<i64>,
    pub segment_ids: Vec<i64>,
}

/// Native Rust `SharedCausalPredictor` bound strictly to 129 `tv-jam-predictor/v1` tensors.
#[derive(Clone, Debug)]
pub struct JamSharedCausalPredictor {
    pub config: JamPredictorConfig,
    pub container_sha256: String,
    pub action_norm_bounds: Option<JamActionNormBounds>,
    pub layers: Vec<JamLayerWeights>,
    pub final_norm_w: Vec<f32>,
    pub final_norm_b: Vec<f32>,
    pub time_net_0_w: Vec<f32>,              // [64, 2]
    pub time_net_0_b: Vec<f32>,              // [64]
    pub time_net_2_w: Vec<f32>,              // [384, 64]
    pub time_net_2_b: Vec<f32>,              // [384]
    pub rate_0_w: Vec<f32>,                  // [1536, 384]
    pub rate_0_b: Vec<f32>,                  // [1536]
    pub rate_1_w: Vec<f32>,                  // [1536]
    pub rate_1_b: Vec<f32>,                  // [1536]
    pub rate_3_w: Vec<f32>,                  // [384, 1536]
    pub rate_3_b: Vec<f32>,                  // [384]
    pub action_proj_w: Vec<f32>,             // [dim, action_entity_dim]
    pub action_proj_b: Vec<f32>,             // [dim]
    pub action_entity_pos: Option<Vec<f32>>, // [num_action_entities, dim] when num_action_entities > 1
    pub condition_type_w: Vec<f32>,          // [2, dim]
    pub backend: Option<Arc<dyn JamDeviceBackend>>,
}

impl JamSharedCausalPredictor {
    /// Binds all predictor tensors (`129` on Small, `244` on RoboTwin-Base) strictly from a verified [`JamStandaloneBundle`].
    pub fn from_bundle(bundle: &JamStandaloneBundle) -> CoreResult<Self> {
        let cfg = bundle.manifest.config;
        cfg.validate()?;
        let d = cfg.dim;
        let inner = cfg.inner_dim();
        let mlp = cfg.mlp_dim;
        let d_hid = cfg.delta_hidden_dim;
        let act_ent = cfg.action_entity_dim;
        let num_ent = cfg.num_action_entities();

        let mut layers = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let p = format!("layers.{l}");
            layers.push(JamLayerWeights {
                norm_self_w: bundle
                    .require_tensor(&format!("{p}.norm_self.weight"), &[d])?
                    .to_vec(),
                norm_self_b: bundle
                    .require_tensor(&format!("{p}.norm_self.bias"), &[d])?
                    .to_vec(),
                self_qkv_w: bundle
                    .require_tensor(&format!("{p}.self_attn.to_qkv.weight"), &[inner * 3, d])?
                    .to_vec(),
                self_out_w: bundle
                    .require_tensor(&format!("{p}.self_attn.to_out.0.weight"), &[d, inner])?
                    .to_vec(),
                self_out_b: bundle
                    .require_tensor(&format!("{p}.self_attn.to_out.0.bias"), &[d])?
                    .to_vec(),
                norm_cross_w: bundle
                    .require_tensor(&format!("{p}.norm_cross.weight"), &[d])?
                    .to_vec(),
                norm_cross_b: bundle
                    .require_tensor(&format!("{p}.norm_cross.bias"), &[d])?
                    .to_vec(),
                cross_norm_kv_w: bundle
                    .require_tensor(&format!("{p}.cross_attn.norm_kv.weight"), &[d])?
                    .to_vec(),
                cross_norm_kv_b: bundle
                    .require_tensor(&format!("{p}.cross_attn.norm_kv.bias"), &[d])?
                    .to_vec(),
                cross_q_w: bundle
                    .require_tensor(&format!("{p}.cross_attn.to_q.weight"), &[inner, d])?
                    .to_vec(),
                cross_kv_w: bundle
                    .require_tensor(&format!("{p}.cross_attn.to_kv.weight"), &[inner * 2, d])?
                    .to_vec(),
                cross_out_w: bundle
                    .require_tensor(&format!("{p}.cross_attn.to_out.0.weight"), &[d, inner])?
                    .to_vec(),
                cross_out_b: bundle
                    .require_tensor(&format!("{p}.cross_attn.to_out.0.bias"), &[d])?
                    .to_vec(),
                norm_ff_w: bundle
                    .require_tensor(&format!("{p}.norm_ff.weight"), &[d])?
                    .to_vec(),
                norm_ff_b: bundle
                    .require_tensor(&format!("{p}.norm_ff.bias"), &[d])?
                    .to_vec(),
                ffn_0_w: bundle
                    .require_tensor(&format!("{p}.ffn.0.weight"), &[mlp, d])?
                    .to_vec(),
                ffn_0_b: bundle
                    .require_tensor(&format!("{p}.ffn.0.bias"), &[mlp])?
                    .to_vec(),
                ffn_3_w: bundle
                    .require_tensor(&format!("{p}.ffn.3.weight"), &[d, mlp])?
                    .to_vec(),
                ffn_3_b: bundle
                    .require_tensor(&format!("{p}.ffn.3.bias"), &[d])?
                    .to_vec(),
            });
        }

        Ok(Self {
            config: cfg,
            container_sha256: bundle.manifest.container_sha256.clone(),
            action_norm_bounds: bundle.manifest.action_norm_bounds.clone(),
            layers,
            final_norm_w: bundle.require_tensor("final_norm.weight", &[d])?.to_vec(),
            final_norm_b: bundle.require_tensor("final_norm.bias", &[d])?.to_vec(),
            time_net_0_w: bundle
                .require_tensor("time_embedding.net.0.weight", &[64, 2])?
                .to_vec(),
            time_net_0_b: bundle
                .require_tensor("time_embedding.net.0.bias", &[64])?
                .to_vec(),
            time_net_2_w: bundle
                .require_tensor("time_embedding.net.2.weight", &[d, 64])?
                .to_vec(),
            time_net_2_b: bundle
                .require_tensor("time_embedding.net.2.bias", &[d])?
                .to_vec(),
            rate_0_w: bundle
                .require_tensor("latent_rate_head.0.weight", &[d_hid, d])?
                .to_vec(),
            rate_0_b: bundle
                .require_tensor("latent_rate_head.0.bias", &[d_hid])?
                .to_vec(),
            rate_1_w: bundle
                .require_tensor("latent_rate_head.1.weight", &[d_hid])?
                .to_vec(),
            rate_1_b: bundle
                .require_tensor("latent_rate_head.1.bias", &[d_hid])?
                .to_vec(),
            rate_3_w: bundle
                .require_tensor("latent_rate_head.3.weight", &[d, d_hid])?
                .to_vec(),
            rate_3_b: bundle
                .require_tensor("latent_rate_head.3.bias", &[d])?
                .to_vec(),
            action_proj_w: bundle
                .require_tensor("action_conditioner.proj.weight", &[d, act_ent])?
                .to_vec(),
            action_proj_b: bundle
                .require_tensor("action_conditioner.proj.bias", &[d])?
                .to_vec(),
            action_entity_pos: if num_ent > 1 {
                Some(
                    bundle
                        .require_tensor("action_conditioner.entity_position", &[num_ent, d])?
                        .to_vec(),
                )
            } else {
                None
            },
            condition_type_w: bundle
                .require_tensor("condition_type.weight", &[2, d])?
                .to_vec(),
            backend: None,
        })
    }

    #[must_use]
    pub fn with_backend(mut self, backend: Arc<dyn JamDeviceBackend>) -> Self {
        self.backend = Some(backend);
        self
    }

    fn receipt(&self) -> JamExecutionReceipt {
        if let Some(ref b) = self.backend {
            let dev = b.device_name().to_string();
            let prec = b.precision_label().to_string();
            let linear_place = format!("{dev}:{prec}");
            let host_norm = "cpu:fp32_acc64".to_string();
            JamExecutionReceipt {
                backend_device: dev,
                precision: prec,
                op_placements: vec![
                    ("time_embedding".into(), host_norm.clone()),
                    ("condition_projection".into(), linear_place.clone()),
                    ("self_attn_qkv_out_gemm".into(), linear_place.clone()),
                    ("self_attn_rope_qk_rmsnorm_sdpa".into(), host_norm.clone()),
                    ("cross_attn_qkv_out_gemm".into(), linear_place.clone()),
                    ("ffn_up_down_gemm".into(), linear_place.clone()),
                    ("latent_displacement_head".into(), linear_place),
                ],
            }
        } else {
            JamExecutionReceipt::cpu_fp32()
        }
    }

    pub(crate) fn linear_rows(
        &self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        w: &[f32],
        bias: Option<&[f32]>,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        if let Some(ref b) = self.backend {
            return b.linear_batch_f32(x, rows, in_dim, w, bias, out_dim);
        }
        Ok(cpu_linear_rows(x, rows, in_dim, w, bias, out_dim))
    }

    /// Encodes a physical time interval `(start_s, duration_s)` into `[dim]`.
    pub fn encode_time_interval(&self, start_s: f32, duration_s: f32) -> Vec<f32> {
        let inv_dt = 1.0_f64 / f64::from(self.config.reference_dt);
        let p0 = f64::from(start_s) * inv_dt;
        let p1 = f64::from(duration_s) * inv_dt;
        let mut h64 = [0.0_f64; 64];
        for i in 0..64 {
            let z = f64::from(self.time_net_0_b[i])
                + f64::from(self.time_net_0_w[i * 2]) * p0
                + f64::from(self.time_net_0_w[i * 2 + 1]) * p1;
            h64[i] = silu_f64(z);
        }
        let d = self.config.dim;
        let mut out = vec![0.0_f32; d];
        for o in 0..d {
            let row = &self.time_net_2_w[o * 64..(o + 1) * 64];
            let mut sum = f64::from(self.time_net_2_b[o]);
            for (c, &w) in row.iter().enumerate() {
                sum += f64::from(w) * h64[c];
            }
            out[o] = sum as f32;
        }
        out
    }

    /// Builds World condition tokens `[B * T, H * E + 1, D]` and mask `[B * T, H * E + 1]`
    /// (`E = num_action_entities` for robot controls: `1` on LIBERO-Small, `2` on RoboTwin-Base;
    /// `E = 1` for pre-projected PRX tokens).
    #[allow(clippy::type_complexity)]
    pub fn build_world_conditions(
        &self,
        batch_size: usize,
        seq_len: usize,
        cond: &JamWorldCondition<'_>,
    ) -> CoreResult<(Vec<f32>, Vec<bool>, Vec<f32>, Vec<bool>)> {
        let bt = batch_size
            .checked_mul(seq_len)
            .ok_or(CoreError::InvalidLayout("B*T overflow"))?;
        let d = self.config.dim;
        let act_dim = self.config.action_dim;
        let act_ent = self.config.action_entity_dim;
        let num_ent = self.config.num_action_entities();
        let (horizon, cond_entities, mask, action_time, base_tokens) = match cond {
            JamWorldCondition::NormalizedRobotActions {
                actions,
                mask,
                action_time,
                horizon,
            } => {
                let h = *horizon;
                if !(1..=self.config.action_chunk_size).contains(&h) {
                    return Err(CoreError::InvalidLayout(
                        "JAM World action horizon H exceeds configured action_chunk_size",
                    ));
                }
                if actions.len() != bt * h * act_dim
                    || mask.len() != bt * h
                    || action_time.len() != bt * h
                {
                    return Err(CoreError::InvalidLayout(
                        "JAM World action/mask/action_time shape mismatch",
                    ));
                }
                let mut masked_act = vec![0.0_f32; actions.len()];
                for idx in 0..(bt * h) {
                    if mask[idx] {
                        let slice = &actions[idx * act_dim..(idx + 1) * act_dim];
                        if slice.iter().any(|v| !v.is_finite()) {
                            return Err(CoreError::NumericalFault(
                                "non-finite valid World robot action",
                            ));
                        }
                        masked_act[idx * act_dim..(idx + 1) * act_dim].copy_from_slice(slice);
                    }
                }
                let mut proj = self.linear_rows(
                    &masked_act,
                    bt * h * num_ent,
                    act_ent,
                    &self.action_proj_w,
                    Some(&self.action_proj_b),
                    d,
                )?;
                if let Some(ref ent_pos) = self.action_entity_pos {
                    for idx in 0..(bt * h) {
                        for e in 0..num_ent {
                            let dst =
                                &mut proj[(idx * num_ent + e) * d..(idx * num_ent + e + 1) * d];
                            let ep = &ent_pos[e * d..(e + 1) * d];
                            for c in 0..d {
                                dst[c] += ep[c];
                            }
                        }
                    }
                }
                (h, num_ent, *mask, *action_time, proj)
            }
            JamWorldCondition::RawLiberoRobotActions {
                raw_actions,
                mask,
                action_time,
                horizon,
            } => {
                let bounds = self.action_norm_bounds.as_ref().ok_or(CoreError::Config(
                    "raw control normalization requested, but action_norm_bounds are missing from predictor bundle",
                ))?;
                let h = *horizon;
                if !(1..=self.config.action_chunk_size).contains(&h)
                    || raw_actions.len() != bt * h * act_dim
                    || mask.len() != bt * h
                    || action_time.len() != bt * h
                {
                    return Err(CoreError::InvalidLayout(
                        "JAM raw robot action shape mismatch",
                    ));
                }
                let mut norm_act = vec![0.0_f32; bt * h * act_dim];
                for idx in 0..(bt * h) {
                    if mask[idx] {
                        let raw_slice = &raw_actions[idx * act_dim..(idx + 1) * act_dim];
                        let n_vec = bounds.normalize_raw_control_vec(raw_slice, act_dim)?;
                        norm_act[idx * act_dim..(idx + 1) * act_dim].copy_from_slice(&n_vec);
                    }
                }
                let mut proj = self.linear_rows(
                    &norm_act,
                    bt * h * num_ent,
                    act_ent,
                    &self.action_proj_w,
                    Some(&self.action_proj_b),
                    d,
                )?;
                if let Some(ref ent_pos) = self.action_entity_pos {
                    for idx in 0..(bt * h) {
                        for e in 0..num_ent {
                            let dst =
                                &mut proj[(idx * num_ent + e) * d..(idx * num_ent + e + 1) * d];
                            let ep = &ent_pos[e * d..(e + 1) * d];
                            for c in 0..d {
                                dst[c] += ep[c];
                            }
                        }
                    }
                }
                (h, num_ent, *mask, *action_time, proj)
            }
            JamWorldCondition::PreProjectedTokens384 {
                tokens,
                mask,
                action_time,
                horizon,
            } => {
                let h = *horizon;
                if !(1..=self.config.action_chunk_size).contains(&h)
                    || tokens.len() != bt * h * d
                    || mask.len() != bt * h
                    || action_time.len() != bt * h
                {
                    return Err(CoreError::InvalidLayout(
                        "JAM PreProjectedTokens384 shape mismatch",
                    ));
                }
                let mut masked_tok = vec![0.0_f32; tokens.len()];
                for idx in 0..(bt * h) {
                    if mask[idx] {
                        let slice = &tokens[idx * d..(idx + 1) * d];
                        if slice.iter().any(|v| !v.is_finite()) {
                            return Err(CoreError::NumericalFault(
                                "non-finite valid PreProjectedTokens384 token",
                            ));
                        }
                        masked_tok[idx * d..(idx + 1) * d].copy_from_slice(slice);
                    }
                }
                (h, 1_usize, *mask, *action_time, masked_tok)
            }
        };

        let cond_tokens_per_step = horizon * cond_entities;
        let hp1 = cond_tokens_per_step + 1;
        let role = &self.condition_type_w[d..2 * d]; // row 1 = outgoing action
        let mut out_tokens = vec![0.0_f32; bt * hp1 * d];
        let mut out_mask = vec![false; bt * hp1];
        let mut horizon_ends = vec![self.config.reference_dt; bt];
        let mut any_action_valid = vec![false; bt];

        for row in 0..bt {
            let ends = &action_time[row * horizon..(row + 1) * horizon];
            let m_row = &mask[row * horizon..(row + 1) * horizon];
            let mut any_valid = false;
            for s in 0..horizon {
                let start = if s == 0 { 0.0_f32 } else { ends[s - 1] };
                let dur = ends[s] - start;
                if m_row[s] {
                    if !ends[s].is_finite() || !dur.is_finite() || dur <= 0.0 {
                        return Err(CoreError::InvalidLayout(
                            "JAM World valid action interval duration must be finite and > 0",
                        ));
                    }
                    any_valid = true;
                }
                let eff_start = if m_row[s] { start } else { 0.0 };
                let eff_dur = if m_row[s] {
                    dur
                } else {
                    self.config.reference_dt
                };
                let t_emb = self.encode_time_interval(eff_start, eff_dur);
                for e in 0..cond_entities {
                    let slot = s * cond_entities + e;
                    let src_idx = (row * horizon + s) * cond_entities + e;
                    let src = &base_tokens[src_idx * d..(src_idx + 1) * d];
                    let dst = &mut out_tokens[(row * hp1 + slot) * d..(row * hp1 + slot + 1) * d];
                    for c in 0..d {
                        dst[c] = src[c] + t_emb[c] + role[c];
                    }
                    out_mask[row * hp1 + slot] = m_row[s];
                }
            }
            any_action_valid[row] = any_valid;
            let plan_dur = if any_valid {
                let last_end = ends[horizon - 1];
                if !last_end.is_finite() || last_end <= 0.0 {
                    return Err(CoreError::InvalidLayout(
                        "JAM World plan horizon endpoint must be finite and > 0",
                    ));
                }
                horizon_ends[row] = last_end;
                last_end
            } else {
                self.config.reference_dt
            };
            let plan_emb = self.encode_time_interval(0.0, plan_dur);
            let plan_dst = &mut out_tokens[(row * hp1 + cond_tokens_per_step) * d
                ..(row * hp1 + cond_tokens_per_step + 1) * d];
            for c in 0..d {
                plan_dst[c] = plan_emb[c] + role[c];
            }
            out_mask[row * hp1 + cond_tokens_per_step] = any_valid;

            if !any_valid {
                // Upstream empty-chunk fallback: zero all slots, place role-only token at slot 0, set mask[0] = true.
                for s in 0..hp1 {
                    let dst = &mut out_tokens[(row * hp1 + s) * d..(row * hp1 + s + 1) * d];
                    if s == 0 {
                        dst.copy_from_slice(role);
                    } else {
                        dst.fill(0.0);
                    }
                    out_mask[row * hp1 + s] = s == 0;
                }
            }
        }
        Ok((out_tokens, out_mask, horizon_ends, any_action_valid))
    }

    /// Builds Policy condition tokens `[B, L + 1, D]` and mask `[B, L + 1]`.
    pub fn build_policy_conditions(
        &self,
        batch_size: usize,
        text_len: usize,
        text_tokens: &[f32],
        text_mask: &[bool],
    ) -> CoreResult<(Vec<f32>, Vec<bool>)> {
        let d = self.config.dim;
        if batch_size == 0
            || text_len == 0
            || text_tokens.len() != batch_size * text_len * d
            || text_mask.len() != batch_size * text_len
        {
            return Err(CoreError::InvalidLayout(
                "JAM Policy text_tokens/text_mask shape mismatch",
            ));
        }
        let lp1 = text_len + 1;
        let role0 = &self.condition_type_w[0..d];
        let plan = self.encode_time_interval(0.0, self.config.policy_horizon_seconds);
        let mut out_tokens = vec![0.0_f32; batch_size * lp1 * d];
        let mut out_mask = vec![false; batch_size * lp1];
        for b in 0..batch_size {
            for l in 0..text_len {
                let src = &text_tokens[(b * text_len + l) * d..(b * text_len + l + 1) * d];
                if text_mask[b * text_len + l] && src.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::NumericalFault(
                        "non-finite valid Policy text_token",
                    ));
                }
                let dst = &mut out_tokens[(b * lp1 + l) * d..(b * lp1 + l + 1) * d];
                for c in 0..d {
                    dst[c] = src[c] + role0[c];
                }
                out_mask[b * lp1 + l] = text_mask[b * text_len + l];
            }
            let plan_dst = &mut out_tokens[(b * lp1 + text_len) * d..(b * lp1 + text_len + 1) * d];
            plan_dst.copy_from_slice(&plan);
            out_mask[b * lp1 + text_len] = true;
        }
        Ok((out_tokens, out_mask))
    }

    /// Executes full World causal forward pass (`context_window = T`) with optional attention LoRA.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_world(
        &self,
        seq: &[f32],
        batch_size: usize,
        seq_len: usize,
        state_time: &[f32],
        state_valid: &[bool],
        episode_ids: &[i64],
        cond: &JamWorldCondition<'_>,
        lora: Option<&JamAttentionLora>,
    ) -> CoreResult<JamWorldOutput> {
        let d = self.config.dim;
        validate_state_inputs(
            seq,
            batch_size,
            seq_len,
            d,
            state_time,
            state_valid,
            episode_ids,
        )?;
        let (cond_tokens, cond_mask, horizon_ends, any_act_valid) =
            self.build_world_conditions(batch_size, seq_len, cond)?;
        let hp1 = cond_mask.len() / (batch_size * seq_len);

        let hidden = self.run_causal_backbone(
            seq,
            batch_size,
            seq_len,
            state_time,
            state_valid,
            episode_ids,
            seq_len, // World ALWAYS uses full passed causal history (`context_window = T`)
            &cond_tokens,
            &cond_mask,
            hp1,
            true, // per_step_cond = true (`[B*T, H+1, D]`)
            lora,
        )?;

        let bt = batch_size * seq_len;
        let mut valid_mask = vec![false; bt];
        for i in 0..bt {
            valid_mask[i] = state_valid[i] && any_act_valid[i];
        }
        let delta = self.predict_latent_displacement(&hidden, &horizon_ends, &valid_mask)?;
        let mut successor = vec![0.0_f32; bt * d];
        for i in 0..bt {
            if valid_mask[i] {
                for c in 0..d {
                    successor[i * d + c] = seq[i * d + c] + delta[i * d + c];
                }
            }
        }
        Ok(JamWorldOutput {
            batch_size,
            seq_len,
            dim: d,
            hidden,
            delta,
            successor,
            valid_mask,
            receipt: self.receipt(),
        })
    }

    /// Executes Policy causal forward pass (`context_window = min(T, 12)`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_policy(
        &self,
        seq: &[f32],
        batch_size: usize,
        seq_len: usize,
        state_time: &[f32],
        state_valid: &[bool],
        episode_ids: &[i64],
        text_tokens: &[f32],
        text_mask: &[bool],
        text_len: usize,
        lora: Option<&JamAttentionLora>,
    ) -> CoreResult<JamPolicyOutput> {
        let d = self.config.dim;
        validate_state_inputs(
            seq,
            batch_size,
            seq_len,
            d,
            state_time,
            state_valid,
            episode_ids,
        )?;
        let (cond_tokens, cond_mask) =
            self.build_policy_conditions(batch_size, text_len, text_tokens, text_mask)?;
        let lp1 = text_len + 1;
        let window = seq_len.min(self.config.context_length);

        let hidden = self.run_causal_backbone(
            seq,
            batch_size,
            seq_len,
            state_time,
            state_valid,
            episode_ids,
            window,
            &cond_tokens,
            &cond_mask,
            lp1,
            false,
            lora,
        )?;
        let bt = batch_size * seq_len;
        let horizons = vec![self.config.policy_horizon_seconds; bt];
        let delta = self.predict_latent_displacement(&hidden, &horizons, state_valid)?;
        Ok(JamPolicyOutput {
            batch_size,
            seq_len,
            dim: d,
            hidden,
            delta,
            valid_mask: state_valid.to_vec(),
            receipt: self.receipt(),
        })
    }

    /// Initializes Policy sliding-window KV cache (`window = 12`) with the first observation (`T = 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_policy_sliding_cache(
        &self,
        first_state: &[f32],
        batch_size: usize,
        first_time: &[f32],
        first_valid: &[bool],
        first_episode: &[i64],
        text_tokens: &[f32],
        text_mask: &[bool],
        text_len: usize,
    ) -> CoreResult<(Vec<f32>, JamPolicySlidingCache)> {
        let d = self.config.dim;
        validate_state_inputs(
            first_state,
            batch_size,
            1,
            d,
            first_time,
            first_valid,
            first_episode,
        )?;
        let (cond_tokens, cond_mask) =
            self.build_policy_conditions(batch_size, text_len, text_tokens, text_mask)?;
        let lp1 = text_len + 1;
        let heads = self.config.heads;
        let dh = self.config.dim_head;
        let inner = self.config.inner_dim();

        let mut text_kv = Vec::with_capacity(self.config.depth);
        for layer in &self.layers {
            let normed_kv = cpu_layer_norm_rows(
                &cond_tokens,
                batch_size * lp1,
                d,
                &layer.cross_norm_kv_w,
                &layer.cross_norm_kv_b,
                self.config.layer_norm_eps,
            );
            let kv_raw = self.linear_rows(
                &normed_kv,
                batch_size * lp1,
                d,
                &layer.cross_kv_w,
                None,
                inner * 2,
            )?;
            let (mut tk, tv) = split_kv_heads(&kv_raw, batch_size, lp1, heads, dh);
            if self.config.qk_rms_norm_cross {
                rms_normalize_heads_in_place(&mut tk, dh, self.config.qk_rms_norm_eps);
            }
            text_kv.push((tk, tv));
        }

        let seg_ids: Vec<i64> = first_valid.iter().map(|&v| i64::from(v)).collect();
        let self_kv = vec![(Vec::new(), Vec::new()); self.config.depth];
        let mut cache = JamPolicySlidingCache {
            batch_size,
            window: self.config.context_length,
            text_len_with_plan: lp1,
            text_mask: cond_mask,
            text_kv,
            self_kv,
            stored_tokens: 0,
            state_valid: Vec::new(),
            episode_ids: Vec::new(),
            segment_ids: Vec::new(),
        };
        let hidden = self.step_policy_sliding_cache_inner(
            first_state,
            first_time,
            first_valid,
            first_episode,
            Some(&seg_ids),
            &mut cache,
        )?;
        Ok((hidden, cache))
    }

    /// Appends one new observation step (`T = 1`) to an active [`JamPolicySlidingCache`].
    pub fn step_policy_sliding_cache(
        &self,
        step_state: &[f32],
        step_time: &[f32],
        step_valid: &[bool],
        step_episode: &[i64],
        cache: &mut JamPolicySlidingCache,
    ) -> CoreResult<Vec<f32>> {
        self.step_policy_sliding_cache_inner(
            step_state,
            step_time,
            step_valid,
            step_episode,
            None,
            cache,
        )
    }

    fn step_policy_sliding_cache_inner(
        &self,
        step_state: &[f32],
        step_time: &[f32],
        step_valid: &[bool],
        step_episode: &[i64],
        explicit_seg: Option<&[i64]>,
        cache: &mut JamPolicySlidingCache,
    ) -> CoreResult<Vec<f32>> {
        let b = cache.batch_size;
        let d = self.config.dim;
        validate_state_inputs(step_state, b, 1, d, step_time, step_valid, step_episode)?;
        let heads = self.config.heads;
        let dh = self.config.dim_head;
        let inner = self.config.inner_dim();

        let new_seg: Vec<i64> = if let Some(s) = explicit_seg {
            s.to_vec()
        } else {
            let prev_t = cache.stored_tokens;
            (0..b)
                .map(|bi| {
                    let prev_v = cache.state_valid[bi * prev_t + prev_t - 1];
                    let prev_ep = cache.episode_ids[bi * prev_t + prev_t - 1];
                    let prev_s = cache.segment_ids[bi * prev_t + prev_t - 1];
                    let starts = step_valid[bi] && (!prev_v || step_episode[bi] != prev_ep);
                    prev_s + i64::from(starts)
                })
                .collect()
        };

        let old_t = cache.stored_tokens;
        let total_t = old_t + 1;
        let attend_start = total_t.saturating_sub(cache.window);
        let attend_len = total_t - attend_start;

        let mut all_valid = vec![false; b * total_t];
        let mut all_ep = vec![0_i64; b * total_t];
        let mut all_seg = vec![0_i64; b * total_t];
        for bi in 0..b {
            if old_t > 0 {
                all_valid[bi * total_t..bi * total_t + old_t]
                    .copy_from_slice(&cache.state_valid[bi * old_t..(bi + 1) * old_t]);
                all_ep[bi * total_t..bi * total_t + old_t]
                    .copy_from_slice(&cache.episode_ids[bi * old_t..(bi + 1) * old_t]);
                all_seg[bi * total_t..bi * total_t + old_t]
                    .copy_from_slice(&cache.segment_ids[bi * old_t..(bi + 1) * old_t]);
            }
            all_valid[bi * total_t + old_t] = step_valid[bi];
            all_ep[bi * total_t + old_t] = step_episode[bi];
            all_seg[bi * total_t + old_t] = new_seg[bi];
        }

        let mut x = vec![0.0_f32; b * d];
        for bi in 0..b {
            if step_valid[bi] {
                x[bi * d..(bi + 1) * d].copy_from_slice(&step_state[bi * d..(bi + 1) * d]);
            }
        }
        let pos: Vec<f32> = step_time
            .iter()
            .map(|&t| t / self.config.reference_dt)
            .collect();
        let keep_t = total_t.min(cache.window);

        for (li, layer) in self.layers.iter().enumerate() {
            let h_self = cpu_layer_norm_rows(
                &x,
                b,
                d,
                &layer.norm_self_w,
                &layer.norm_self_b,
                self.config.layer_norm_eps,
            );
            let qkv_raw = self.linear_rows(&h_self, b, d, &layer.self_qkv_w, None, inner * 3)?;
            let (mut q, mut k_new, v_new) = split_qkv_heads(&qkv_raw, b, 1, heads, dh);
            apply_interleaved_rope_in_place(&mut q, b, heads, 1, dh, &pos);
            apply_interleaved_rope_in_place(&mut k_new, b, heads, 1, dh, &pos);
            if self.config.qk_rms_norm_self {
                rms_normalize_heads_in_place(&mut q, dh, self.config.qk_rms_norm_eps);
                rms_normalize_heads_in_place(&mut k_new, dh, self.config.qk_rms_norm_eps);
            }

            let mut k_cat = vec![0.0_f32; b * heads * total_t * dh];
            let mut v_cat = vec![0.0_f32; b * heads * total_t * dh];
            for bi in 0..b {
                for hi in 0..heads {
                    if old_t > 0 {
                        let src_off = (bi * heads + hi) * old_t * dh;
                        let dst_off = (bi * heads + hi) * total_t * dh;
                        k_cat[dst_off..dst_off + old_t * dh]
                            .copy_from_slice(&cache.self_kv[li].0[src_off..src_off + old_t * dh]);
                        v_cat[dst_off..dst_off + old_t * dh]
                            .copy_from_slice(&cache.self_kv[li].1[src_off..src_off + old_t * dh]);
                    }
                    let n_off = (bi * heads + hi) * dh;
                    let d_off = ((bi * heads + hi) * total_t + old_t) * dh;
                    k_cat[d_off..d_off + dh].copy_from_slice(&k_new[n_off..n_off + dh]);
                    v_cat[d_off..d_off + dh].copy_from_slice(&v_new[n_off..n_off + dh]);
                }
            }

            let mut attn_merged = vec![0.0_f32; b * inner];
            let scale = 1.0_f64 / (dh as f64).sqrt();
            for bi in 0..b {
                let q_valid = all_valid[bi * total_t + old_t];
                let q_seg = all_seg[bi * total_t + old_t];
                let mut allowed = vec![false; attend_len];
                if q_valid {
                    for (ki, slot) in allowed.iter_mut().enumerate().take(attend_len) {
                        let abs_k = attend_start + ki;
                        *slot = all_valid[bi * total_t + abs_k]
                            && all_seg[bi * total_t + abs_k] == q_seg;
                    }
                }
                for hi in 0..heads {
                    let q_slice = &q[(bi * heads + hi) * dh..(bi * heads + hi + 1) * dh];
                    let k_base = ((bi * heads + hi) * total_t + attend_start) * dh;
                    let v_base = k_base;
                    let out_h = sdpa_single_query(
                        q_slice,
                        &k_cat[k_base..k_base + attend_len * dh],
                        &v_cat[v_base..v_base + attend_len * dh],
                        &allowed,
                        dh,
                        scale,
                    );
                    let dst_off = bi * inner + hi * dh;
                    attn_merged[dst_off..dst_off + dh].copy_from_slice(&out_h);
                }
            }
            let sa_out = self.linear_rows(
                &attn_merged,
                b,
                inner,
                &layer.self_out_w,
                Some(&layer.self_out_b),
                d,
            )?;
            for i in 0..(b * d) {
                x[i] += sa_out[i];
            }

            let mut k_keep = vec![0.0_f32; b * heads * keep_t * dh];
            let mut v_keep = vec![0.0_f32; b * heads * keep_t * dh];
            let keep_start = total_t - keep_t;
            for bi in 0..b {
                for hi in 0..heads {
                    let src_off = ((bi * heads + hi) * total_t + keep_start) * dh;
                    let dst_off = (bi * heads + hi) * keep_t * dh;
                    k_keep[dst_off..dst_off + keep_t * dh]
                        .copy_from_slice(&k_cat[src_off..src_off + keep_t * dh]);
                    v_keep[dst_off..dst_off + keep_t * dh]
                        .copy_from_slice(&v_cat[src_off..src_off + keep_t * dh]);
                }
            }
            cache.self_kv[li] = (k_keep, v_keep);

            // Cross-attention against cached Policy text K/V
            let h_cross = cpu_layer_norm_rows(
                &x,
                b,
                d,
                &layer.norm_cross_w,
                &layer.norm_cross_b,
                self.config.layer_norm_eps,
            );
            let q_cross_raw = self.linear_rows(&h_cross, b, d, &layer.cross_q_w, None, inner)?;
            let mut q_cross = split_single_heads(&q_cross_raw, b, 1, heads, dh);
            if self.config.qk_rms_norm_cross {
                rms_normalize_heads_in_place(&mut q_cross, dh, self.config.qk_rms_norm_eps);
            }
            let lp1 = cache.text_len_with_plan;
            let (ref tk, ref tv) = cache.text_kv[li];
            let mut ca_merged = vec![0.0_f32; b * inner];
            for bi in 0..b {
                let allowed = &cache.text_mask[bi * lp1..(bi + 1) * lp1];
                for hi in 0..heads {
                    let q_slice = &q_cross[(bi * heads + hi) * dh..(bi * heads + hi + 1) * dh];
                    let kv_off = (bi * heads + hi) * lp1 * dh;
                    let out_h = sdpa_single_query(
                        q_slice,
                        &tk[kv_off..kv_off + lp1 * dh],
                        &tv[kv_off..kv_off + lp1 * dh],
                        allowed,
                        dh,
                        scale,
                    );
                    let dst_off = bi * inner + hi * dh;
                    ca_merged[dst_off..dst_off + dh].copy_from_slice(&out_h);
                }
            }
            let ca_out = self.linear_rows(
                &ca_merged,
                b,
                inner,
                &layer.cross_out_w,
                Some(&layer.cross_out_b),
                d,
            )?;
            for i in 0..(b * d) {
                x[i] += ca_out[i];
            }

            // FFN
            let h_ff = cpu_layer_norm_rows(
                &x,
                b,
                d,
                &layer.norm_ff_w,
                &layer.norm_ff_b,
                self.config.layer_norm_eps,
            );
            let mut ff_mid = self.linear_rows(
                &h_ff,
                b,
                d,
                &layer.ffn_0_w,
                Some(&layer.ffn_0_b),
                self.config.mlp_dim,
            )?;
            for v in &mut ff_mid {
                *v = gelu_exact_f64(f64::from(*v)) as f32;
            }
            let ff_out = self.linear_rows(
                &ff_mid,
                b,
                self.config.mlp_dim,
                &layer.ffn_3_w,
                Some(&layer.ffn_3_b),
                d,
            )?;
            for i in 0..(b * d) {
                x[i] += ff_out[i];
            }
        }

        let keep_start = total_t - keep_t;
        let mut next_valid = vec![false; b * keep_t];
        let mut next_ep = vec![0_i64; b * keep_t];
        let mut next_seg = vec![0_i64; b * keep_t];
        for bi in 0..b {
            next_valid[bi * keep_t..(bi + 1) * keep_t]
                .copy_from_slice(&all_valid[bi * total_t + keep_start..(bi + 1) * total_t]);
            next_ep[bi * keep_t..(bi + 1) * keep_t]
                .copy_from_slice(&all_ep[bi * total_t + keep_start..(bi + 1) * total_t]);
            next_seg[bi * keep_t..(bi + 1) * keep_t]
                .copy_from_slice(&all_seg[bi * total_t + keep_start..(bi + 1) * total_t]);
        }
        cache.stored_tokens = keep_t;
        cache.state_valid = next_valid;
        cache.episode_ids = next_ep;
        cache.segment_ids = next_seg;

        Ok(cpu_layer_norm_rows(
            &x,
            b,
            d,
            &self.final_norm_w,
            &self.final_norm_b,
            self.config.layer_norm_eps,
        ))
    }

    /// Predicts latent displacement `delta = (latent_rate_head(h + time_embedding(0, dt)) / 0.05) * dt`,
    /// masking `!valid` entries to exact `0.0` (`D05`).
    pub fn predict_latent_displacement(
        &self,
        hidden: &[f32],
        horizons_s: &[f32],
        valid_mask: &[bool],
    ) -> CoreResult<Vec<f32>> {
        let d = self.config.dim;
        let d_hid = self.config.delta_hidden_dim;
        let rows = valid_mask.len();
        if hidden.len() != rows * d || horizons_s.len() != rows {
            return Err(CoreError::InvalidLayout(
                "predict_latent_displacement shape mismatch",
            ));
        }
        let mut out = vec![0.0_f32; rows * d];
        for r in 0..rows {
            if !valid_mask[r] {
                continue;
            }
            let dt = horizons_s[r];
            if !dt.is_finite() || dt <= 0.0 {
                return Err(CoreError::InvalidLayout(
                    "valid prediction horizon duration must be finite and > 0",
                ));
            }
            let t_emb = self.encode_time_interval(0.0, dt);
            let mut query = vec![0.0_f32; d];
            for c in 0..d {
                query[c] = hidden[r * d + c] + t_emb[c];
            }
            let u0 = self.linear_rows(&query, 1, d, &self.rate_0_w, Some(&self.rate_0_b), d_hid)?;
            let mut u1 = cpu_layer_norm_rows(
                &u0,
                1,
                d_hid,
                &self.rate_1_w,
                &self.rate_1_b,
                self.config.layer_norm_eps,
            );
            for v in &mut u1 {
                *v = gelu_exact_f64(f64::from(*v)) as f32;
            }
            let raw_rate =
                self.linear_rows(&u1, 1, d_hid, &self.rate_3_w, Some(&self.rate_3_b), d)?;
            for c in 0..d {
                let vel = raw_rate[c] / self.config.reference_dt;
                out[r * d + c] = vel * dt;
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_causal_backbone(
        &self,
        seq: &[f32],
        b: usize,
        t: usize,
        state_time: &[f32],
        state_valid: &[bool],
        episode_ids: &[i64],
        context_window: usize,
        cond_tokens: &[f32],
        cond_mask: &[bool],
        cond_len: usize,
        per_step_cond: bool,
        lora: Option<&JamAttentionLora>,
    ) -> CoreResult<Vec<f32>> {
        let d = self.config.dim;
        let heads = self.config.heads;
        let dh = self.config.dim_head;
        let inner = self.config.inner_dim();
        let bt = b * t;
        let scale = 1.0_f64 / (dh as f64).sqrt();

        // Mask invalid state rows BEFORE layer 0 (`jam/predictor.py:276`).
        let mut x = vec![0.0_f32; bt * d];
        for i in 0..bt {
            if state_valid[i] {
                x[i * d..(i + 1) * d].copy_from_slice(&seq[i * d..(i + 1) * d]);
            }
        }
        let positions: Vec<f32> = state_time
            .iter()
            .map(|&s| s / self.config.reference_dt)
            .collect();
        let allowed_self =
            build_state_attention_allowed(b, t, state_valid, episode_ids, context_window);

        for (li, layer) in self.layers.iter().enumerate() {
            // 1. Self-Attention
            let h_self = cpu_layer_norm_rows(
                &x,
                bt,
                d,
                &layer.norm_self_w,
                &layer.norm_self_b,
                self.config.layer_norm_eps,
            );
            let mut qkv_raw =
                self.linear_rows(&h_self, bt, d, &layer.self_qkv_w, None, inner * 3)?;
            if let Some(l) = lora {
                l.apply_site_in_place(li, "self_attn.to_qkv", &h_self, bt, &mut qkv_raw)?;
            }
            let (mut q, mut k, v) = split_qkv_heads(&qkv_raw, b, t, heads, dh);
            apply_interleaved_rope_in_place(&mut q, b, heads, t, dh, &positions);
            apply_interleaved_rope_in_place(&mut k, b, heads, t, dh, &positions);
            if self.config.qk_rms_norm_self {
                rms_normalize_heads_in_place(&mut q, dh, self.config.qk_rms_norm_eps);
                rms_normalize_heads_in_place(&mut k, dh, self.config.qk_rms_norm_eps);
            }
            let mut sa_merged = vec![0.0_f32; bt * inner];
            for bi in 0..b {
                for qi in 0..t {
                    let allow_row = &allowed_self[(bi * t + qi) * t..(bi * t + qi + 1) * t];
                    for hi in 0..heads {
                        let q_off = ((bi * heads + hi) * t + qi) * dh;
                        let kv_off = (bi * heads + hi) * t * dh;
                        let out_h = sdpa_single_query(
                            &q[q_off..q_off + dh],
                            &k[kv_off..kv_off + t * dh],
                            &v[kv_off..kv_off + t * dh],
                            allow_row,
                            dh,
                            scale,
                        );
                        let dst_off = (bi * t + qi) * inner + hi * dh;
                        sa_merged[dst_off..dst_off + dh].copy_from_slice(&out_h);
                    }
                }
            }
            let mut sa_out = self.linear_rows(
                &sa_merged,
                bt,
                inner,
                &layer.self_out_w,
                Some(&layer.self_out_b),
                d,
            )?;
            if let Some(l) = lora {
                l.apply_site_in_place(li, "self_attn.to_out", &sa_merged, bt, &mut sa_out)?;
            }
            for i in 0..(bt * d) {
                x[i] += sa_out[i];
            }

            // 2. Condition Cross-Attention
            let h_cross = cpu_layer_norm_rows(
                &x,
                bt,
                d,
                &layer.norm_cross_w,
                &layer.norm_cross_b,
                self.config.layer_norm_eps,
            );
            let mut q_cross_raw =
                self.linear_rows(&h_cross, bt, d, &layer.cross_q_w, None, inner)?;
            if let Some(l) = lora {
                l.apply_site_in_place(li, "cross_attn.to_q", &h_cross, bt, &mut q_cross_raw)?;
            }

            let cond_groups = if per_step_cond { bt } else { b };
            let cond_normed = cpu_layer_norm_rows(
                cond_tokens,
                cond_groups * cond_len,
                d,
                &layer.cross_norm_kv_w,
                &layer.cross_norm_kv_b,
                self.config.layer_norm_eps,
            );
            let mut kv_cross_raw = self.linear_rows(
                &cond_normed,
                cond_groups * cond_len,
                d,
                &layer.cross_kv_w,
                None,
                inner * 2,
            )?;
            if let Some(l) = lora {
                l.apply_site_in_place(
                    li,
                    "cross_attn.to_kv",
                    &cond_normed,
                    cond_groups * cond_len,
                    &mut kv_cross_raw,
                )?;
            }

            let mut ca_merged = vec![0.0_f32; bt * inner];
            if per_step_cond {
                let mut q_c = split_single_heads(&q_cross_raw, bt, 1, heads, dh);
                let (mut k_c, v_c) = split_kv_heads(&kv_cross_raw, bt, cond_len, heads, dh);
                if self.config.qk_rms_norm_cross {
                    rms_normalize_heads_in_place(&mut q_c, dh, self.config.qk_rms_norm_eps);
                    rms_normalize_heads_in_place(&mut k_c, dh, self.config.qk_rms_norm_eps);
                }
                for row in 0..bt {
                    let allow = &cond_mask[row * cond_len..(row + 1) * cond_len];
                    for hi in 0..heads {
                        let q_off = (row * heads + hi) * dh;
                        let kv_off = (row * heads + hi) * cond_len * dh;
                        let out_h = sdpa_single_query(
                            &q_c[q_off..q_off + dh],
                            &k_c[kv_off..kv_off + cond_len * dh],
                            &v_c[kv_off..kv_off + cond_len * dh],
                            allow,
                            dh,
                            scale,
                        );
                        let dst_off = row * inner + hi * dh;
                        ca_merged[dst_off..dst_off + dh].copy_from_slice(&out_h);
                    }
                }
            } else {
                let mut q_c = split_single_heads(&q_cross_raw, b, t, heads, dh);
                let (mut k_c, v_c) = split_kv_heads(&kv_cross_raw, b, cond_len, heads, dh);
                if self.config.qk_rms_norm_cross {
                    rms_normalize_heads_in_place(&mut q_c, dh, self.config.qk_rms_norm_eps);
                    rms_normalize_heads_in_place(&mut k_c, dh, self.config.qk_rms_norm_eps);
                }
                for bi in 0..b {
                    let allow = &cond_mask[bi * cond_len..(bi + 1) * cond_len];
                    for qi in 0..t {
                        for hi in 0..heads {
                            let q_off = ((bi * heads + hi) * t + qi) * dh;
                            let kv_off = (bi * heads + hi) * cond_len * dh;
                            let out_h = sdpa_single_query(
                                &q_c[q_off..q_off + dh],
                                &k_c[kv_off..kv_off + cond_len * dh],
                                &v_c[kv_off..kv_off + cond_len * dh],
                                allow,
                                dh,
                                scale,
                            );
                            let dst_off = (bi * t + qi) * inner + hi * dh;
                            ca_merged[dst_off..dst_off + dh].copy_from_slice(&out_h);
                        }
                    }
                }
            }
            let mut ca_out = self.linear_rows(
                &ca_merged,
                bt,
                inner,
                &layer.cross_out_w,
                Some(&layer.cross_out_b),
                d,
            )?;
            if let Some(l) = lora {
                l.apply_site_in_place(li, "cross_attn.to_out", &ca_merged, bt, &mut ca_out)?;
            }
            for i in 0..(bt * d) {
                x[i] += ca_out[i];
            }

            // 3. FFN
            let h_ff = cpu_layer_norm_rows(
                &x,
                bt,
                d,
                &layer.norm_ff_w,
                &layer.norm_ff_b,
                self.config.layer_norm_eps,
            );
            let mut ff_mid = self.linear_rows(
                &h_ff,
                bt,
                d,
                &layer.ffn_0_w,
                Some(&layer.ffn_0_b),
                self.config.mlp_dim,
            )?;
            for v in &mut ff_mid {
                *v = gelu_exact_f64(f64::from(*v)) as f32;
            }
            let ff_out = self.linear_rows(
                &ff_mid,
                bt,
                self.config.mlp_dim,
                &layer.ffn_3_w,
                Some(&layer.ffn_3_b),
                d,
            )?;
            for i in 0..(bt * d) {
                x[i] += ff_out[i];
            }
        }

        Ok(cpu_layer_norm_rows(
            &x,
            bt,
            d,
            &self.final_norm_w,
            &self.final_norm_b,
            self.config.layer_norm_eps,
        ))
    }
}

pub(crate) fn validate_state_inputs(
    seq: &[f32],
    b: usize,
    t: usize,
    d: usize,
    state_time: &[f32],
    state_valid: &[bool],
    episode_ids: &[i64],
) -> CoreResult<()> {
    let bt = b
        .checked_mul(t)
        .ok_or(CoreError::InvalidLayout("B*T overflow"))?;
    if b == 0
        || t == 0
        || seq.len() != bt * d
        || state_time.len() != bt
        || state_valid.len() != bt
        || episode_ids.len() != bt
    {
        return Err(CoreError::InvalidLayout(
            "JAM state sequence or metadata shape mismatch",
        ));
    }
    if state_time.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault("non-finite JAM state_time"));
    }
    for i in 0..bt {
        if state_valid[i] && seq[i * d..(i + 1) * d].iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite value in valid JAM state frame",
            ));
        }
    }
    Ok(())
}

pub(crate) fn compute_state_segments(
    b: usize,
    t: usize,
    state_valid: &[bool],
    episode_ids: &[i64],
) -> Vec<i64> {
    let mut seg = vec![0_i64; b * t];
    for bi in 0..b {
        let mut cur = 0_i64;
        for ti in 0..t {
            let idx = bi * t + ti;
            let starts = if !state_valid[idx] {
                false
            } else if ti == 0 {
                true
            } else {
                !state_valid[idx - 1] || episode_ids[idx] != episode_ids[idx - 1]
            };
            if starts {
                cur += 1;
            }
            seg[idx] = cur;
        }
    }
    seg
}

pub(crate) fn build_state_attention_allowed(
    b: usize,
    t: usize,
    state_valid: &[bool],
    episode_ids: &[i64],
    context_window: usize,
) -> Vec<bool> {
    let seg = compute_state_segments(b, t, state_valid, episode_ids);
    let mut allowed = vec![false; b * t * t];
    for bi in 0..b {
        for q in 0..t {
            if !state_valid[bi * t + q] {
                continue;
            }
            let min_k = (q + 1).saturating_sub(context_window);
            let q_seg = seg[bi * t + q];
            for k in min_k..=q {
                if state_valid[bi * t + k] && seg[bi * t + k] == q_seg {
                    allowed[(bi * t + q) * t + k] = true;
                }
            }
        }
    }
    allowed
}

pub(crate) fn cpu_linear_rows(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        let out_row = &mut out[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut sum = bias.map_or(0.0_f64, |b| f64::from(b[o]));
            for (&wv, &xv) in w_row.iter().zip(x_row.iter()) {
                sum += f64::from(wv) * f64::from(xv);
            }
            out_row[o] = sum as f32;
        }
    }
    out
}

pub(crate) fn cpu_layer_norm_rows(
    x: &[f32],
    rows: usize,
    dim: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    let inv_d = 1.0_f64 / (dim as f64);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean: f64 = xr.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_d;
        let var: f64 = xr
            .iter()
            .map(|&v| {
                let d0 = f64::from(v) - mean;
                d0 * d0
            })
            .sum::<f64>()
            * inv_d;
        let inv_std = 1.0_f64 / (var + f64::from(eps)).sqrt();
        let yr = &mut out[r * dim..(r + 1) * dim];
        for c in 0..dim {
            let xhat = (f64::from(xr[c]) - mean) * inv_std;
            yr[c] = (xhat * f64::from(w[c]) + f64::from(b[c])) as f32;
        }
    }
    out
}

pub(crate) fn split_qkv_heads(
    qkv: &[f32],
    b: usize,
    t: usize,
    heads: usize,
    dh: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let inner = heads * dh;
    let total = b * heads * t * dh;
    let mut q = vec![0.0_f32; total];
    let mut k = vec![0.0_f32; total];
    let mut v = vec![0.0_f32; total];
    for bi in 0..b {
        for ti in 0..t {
            let base = (bi * t + ti) * (inner * 3);
            for hi in 0..heads {
                let dst = ((bi * heads + hi) * t + ti) * dh;
                let q_src = base + hi * dh;
                let k_src = base + inner + hi * dh;
                let v_src = base + 2 * inner + hi * dh;
                q[dst..dst + dh].copy_from_slice(&qkv[q_src..q_src + dh]);
                k[dst..dst + dh].copy_from_slice(&qkv[k_src..k_src + dh]);
                v[dst..dst + dh].copy_from_slice(&qkv[v_src..v_src + dh]);
            }
        }
    }
    (q, k, v)
}

pub(crate) fn split_kv_heads(
    kv: &[f32],
    b: usize,
    t: usize,
    heads: usize,
    dh: usize,
) -> (Vec<f32>, Vec<f32>) {
    let inner = heads * dh;
    let total = b * heads * t * dh;
    let mut k = vec![0.0_f32; total];
    let mut v = vec![0.0_f32; total];
    for bi in 0..b {
        for ti in 0..t {
            let base = (bi * t + ti) * (inner * 2);
            for hi in 0..heads {
                let dst = ((bi * heads + hi) * t + ti) * dh;
                let k_src = base + hi * dh;
                let v_src = base + inner + hi * dh;
                k[dst..dst + dh].copy_from_slice(&kv[k_src..k_src + dh]);
                v[dst..dst + dh].copy_from_slice(&kv[v_src..v_src + dh]);
            }
        }
    }
    (k, v)
}

pub(crate) fn split_single_heads(
    proj: &[f32],
    b: usize,
    t: usize,
    heads: usize,
    dh: usize,
) -> Vec<f32> {
    let inner = heads * dh;
    let mut out = vec![0.0_f32; b * heads * t * dh];
    for bi in 0..b {
        for ti in 0..t {
            let base = (bi * t + ti) * inner;
            for hi in 0..heads {
                let dst = ((bi * heads + hi) * t + ti) * dh;
                let src = base + hi * dh;
                out[dst..dst + dh].copy_from_slice(&proj[src..src + dh]);
            }
        }
    }
    out
}

pub(crate) fn apply_interleaved_rope_in_place(
    x: &mut [f32],
    b: usize,
    heads: usize,
    t: usize,
    dh: usize,
    positions: &[f32],
) {
    let half = dh / 2;
    let mut freqs = vec![0.0_f32; half];
    for (p, slot) in freqs.iter_mut().enumerate() {
        let exp = (2 * p) as f64 / (dh as f64);
        *slot = (1.0_f64 / 10_000.0_f64.powf(exp)) as f32;
    }
    for bi in 0..b {
        for ti in 0..t {
            let pos = positions[bi * t + ti];
            for hi in 0..heads {
                let off = ((bi * heads + hi) * t + ti) * dh;
                for p in 0..half {
                    let ang = pos * freqs[p];
                    let (s, c) = ang.sin_cos();
                    let even = x[off + 2 * p];
                    let odd = x[off + 2 * p + 1];
                    x[off + 2 * p] = even * c - odd * s;
                    x[off + 2 * p + 1] = even * s + odd * c;
                }
            }
        }
    }
}

pub(crate) fn rms_normalize_heads_in_place(x: &mut [f32], dh: usize, eps: f32) {
    let inv_dh = 1.0_f64 / (dh as f64);
    for chunk in x.chunks_exact_mut(dh) {
        let ms: f64 = chunk
            .iter()
            .map(|&v| {
                let vf = f64::from(v);
                vf * vf
            })
            .sum::<f64>()
            * inv_dh;
        let inv_rms = (1.0_f64 / (ms + f64::from(eps)).sqrt()) as f32;
        for v in chunk.iter_mut() {
            *v *= inv_rms;
        }
    }
}

pub(crate) fn sdpa_single_query(
    q: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    allowed: &[bool],
    dh: usize,
    scale: f64,
) -> Vec<f32> {
    let k_len = allowed.len();
    let mut scores = vec![f64::NEG_INFINITY; k_len];
    let mut max_s = f64::NEG_INFINITY;
    let mut any_allowed = false;
    for (ki, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        any_allowed = true;
        let k_slice = &k_seq[ki * dh..(ki + 1) * dh];
        let dot: f64 = q
            .iter()
            .zip(k_slice.iter())
            .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
            .sum();
        let sc = dot * scale;
        scores[ki] = sc;
        if sc > max_s {
            max_s = sc;
        }
    }
    if !any_allowed {
        return vec![0.0_f32; dh];
    }
    let mut probs = vec![0.0_f64; k_len];
    let mut sum = 0.0_f64;
    for (ki, &ok) in allowed.iter().enumerate() {
        if ok {
            let e = (scores[ki] - max_s).exp();
            probs[ki] = e;
            sum += e;
        }
    }
    let inv_sum = 1.0_f64 / sum.max(1e-30);
    let mut out = vec![0.0_f64; dh];
    for (ki, &ok) in allowed.iter().enumerate() {
        if ok {
            let p = probs[ki] * inv_sum;
            let v_slice = &v_seq[ki * dh..(ki + 1) * dh];
            for d in 0..dh {
                out[d] += p * f64::from(v_slice[d]);
            }
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}
