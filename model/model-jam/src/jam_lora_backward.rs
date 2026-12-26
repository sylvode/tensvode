//! Full analytical backward pass wrt state/condition inputs (`detach_actions = false`) and
//! last-2-layer attention LoRA (`rank = 8`) forward/backward for `JamSharedCausalPredictor`
//! (`D05`, `D08`, `F07`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_model_ir::sha256_hex;

use crate::jam_bundle::write_sync;
use crate::jam_predictor::{
    JamSharedCausalPredictor, JamWorldCondition, apply_interleaved_rope_in_place,
    build_state_attention_allowed, cpu_linear_rows, split_kv_heads, split_qkv_heads,
    split_single_heads, validate_state_inputs,
};
use crate::jam_schema::{gelu_exact_f64, gelu_exact_grad_f64};

/// Canonical 5 attention projection sites per `StateCausalBlock` eligible for `S2` LoRA.
pub const JAM_LORA_SITES: [&str; 5] = [
    "self_attn.to_qkv",
    "self_attn.to_out",
    "cross_attn.to_q",
    "cross_attn.to_kv",
    "cross_attn.to_out",
];

/// Single low-rank adapter matrix pair `(A: [rank, in_dim], B: [out_dim, rank])`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamLoraSiteWeights {
    pub layer_idx: usize,
    pub site: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub a_weight: Vec<f32>, // [rank, in_dim]
    pub b_weight: Vec<f32>, // [out_dim, rank]
}

/// Accumulated parameter gradients for [`JamAttentionLora`].
#[derive(Clone, Debug, Default)]
pub struct JamLoraGradients {
    pub sites: BTreeMap<(usize, String), (Vec<f32>, Vec<f32>)>,
}

/// Attention LoRA adapter set bound to `base_predictor_sha256` (`D02`, `D05`, `D08` `S2`).
/// When `enabled == false` (or at zero-`B` initialization), forward output is bit-for-bit
/// identical to the frozen parent `JamSharedCausalPredictor`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JamAttentionLora {
    pub base_predictor_sha256: String,
    pub rank: usize,
    pub alpha: f32,
    pub target_layers: Vec<usize>,
    pub enabled: bool,
    #[serde(with = "lora_sites_serde")]
    pub sites: BTreeMap<(usize, String), JamLoraSiteWeights>,
}

mod lora_sites_serde {
    use super::{BTreeMap, JamLoraSiteWeights};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        sites: &BTreeMap<(usize, String), JamLoraSiteWeights>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let values: Vec<&JamLoraSiteWeights> = sites.values().collect();
        values.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<(usize, String), JamLoraSiteWeights>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let list = Vec::<JamLoraSiteWeights>::deserialize(deserializer)?;
        let mut map = BTreeMap::new();
        for item in list {
            map.insert((item.layer_idx, item.site.clone()), item);
        }
        Ok(map)
    }
}

impl JamAttentionLora {
    /// Initializes zero-`B` / seeded-`A` LoRA adapters on `target_layers` (default `[4, 5]` for `S2`).
    pub fn try_new_for_predictor(
        predictor: &JamSharedCausalPredictor,
        rank: usize,
        alpha: f32,
        target_layers: &[usize],
        seed: u64,
    ) -> CoreResult<Self> {
        if rank == 0 || !alpha.is_finite() || alpha <= 0.0 || target_layers.is_empty() {
            return Err(CoreError::Config(
                "JamAttentionLora requires rank >= 1, finite alpha > 0, and non-empty target_layers",
            ));
        }
        let d = predictor.config.dim;
        let inner = predictor.config.inner_dim();
        let site_dims = [
            ("self_attn.to_qkv", d, inner * 3),
            ("self_attn.to_out", inner, d),
            ("cross_attn.to_q", d, inner),
            ("cross_attn.to_kv", d, inner * 2),
            ("cross_attn.to_out", inner, d),
        ];

        let mut rng = seed ^ 0x5A21_4C4F_5241_0008;
        let mut draw = |scale: f32| -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0;
            u * scale
        };

        let mut unique_layers = Vec::new();
        let mut seen = BTreeSet::new();
        for &l in target_layers {
            if l >= predictor.config.depth {
                return Err(CoreError::Config("LoRA target_layer exceeds JAM depth"));
            }
            if seen.insert(l) {
                unique_layers.push(l);
            }
        }

        let mut sites = BTreeMap::new();
        for &li in &unique_layers {
            for &(site_name, in_dim, out_dim) in &site_dims {
                let scale = 1.0_f32 / (in_dim as f32).sqrt() * 0.25;
                let a_weight = (0..(rank * in_dim)).map(|_| draw(scale)).collect();
                let b_weight = vec![0.0_f32; out_dim * rank];
                sites.insert(
                    (li, site_name.to_string()),
                    JamLoraSiteWeights {
                        layer_idx: li,
                        site: site_name.to_string(),
                        in_dim,
                        out_dim,
                        rank,
                        a_weight,
                        b_weight,
                    },
                );
            }
        }

        Ok(Self {
            base_predictor_sha256: predictor.container_sha256.clone(),
            rank,
            alpha,
            target_layers: unique_layers,
            enabled: true,
            sites,
        })
    }

    #[must_use]
    pub fn scale(&self) -> f64 {
        f64::from(self.alpha) / (self.rank.max(1) as f64)
    }

    pub fn validate_against_base(&self, expected_base_sha256: &str) -> CoreResult<()> {
        if self.base_predictor_sha256 != expected_base_sha256 {
            return Err(CoreError::ArtifactVerify(
                "adapters/lora.safetensors base_predictor_sha256 mismatch against jam/predictor.safetensors",
            ));
        }
        if self.rank == 0 || !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(CoreError::InvalidLayout(
                "invalid JamAttentionLora rank/alpha",
            ));
        }
        for sw in self.sites.values() {
            if sw.rank != self.rank
                || sw.a_weight.len() != sw.rank * sw.in_dim
                || sw.b_weight.len() != sw.out_dim * sw.rank
                || sw
                    .a_weight
                    .iter()
                    .chain(&sw.b_weight)
                    .any(|v| !v.is_finite())
            {
                return Err(CoreError::InvalidLayout(
                    "corrupt or non-finite weight in JamAttentionLora",
                ));
            }
        }
        Ok(())
    }

    /// Adds `scale * (X @ A^T) @ B^T` in place when `self.enabled == true`.
    /// When `self.enabled == false` (or `B == 0` at step 0), modifies zero bits of `y`!
    pub fn apply_site_in_place(
        &self,
        layer_idx: usize,
        site: &str,
        x: &[f32],
        rows: usize,
        y: &mut [f32],
    ) -> CoreResult<()> {
        if !self.enabled {
            return Ok(());
        }
        let Some(sw) = self.sites.get(&(layer_idx, site.to_string())) else {
            return Ok(());
        };
        if x.len() != rows * sw.in_dim || y.len() != rows * sw.out_dim {
            return Err(CoreError::InvalidLayout(
                "JamAttentionLora apply shape mismatch",
            ));
        }
        if sw.b_weight.iter().all(|&v| v == 0.0) {
            return Ok(());
        }
        let sc = self.scale();
        for r in 0..rows {
            let xr = &x[r * sw.in_dim..(r + 1) * sw.in_dim];
            let mut z = vec![0.0_f64; sw.rank];
            for k in 0..sw.rank {
                let a_row = &sw.a_weight[k * sw.in_dim..(k + 1) * sw.in_dim];
                z[k] = a_row
                    .iter()
                    .zip(xr.iter())
                    .map(|(&a, &xv)| f64::from(a) * f64::from(xv))
                    .sum();
            }
            let yr = &mut y[r * sw.out_dim..(r + 1) * sw.out_dim];
            for o in 0..sw.out_dim {
                let b_row = &sw.b_weight[o * sw.rank..(o + 1) * sw.rank];
                let delta: f64 = b_row
                    .iter()
                    .zip(z.iter())
                    .map(|(&bv, &zv)| f64::from(bv) * zv)
                    .sum();
                yr[o] = (f64::from(yr[o]) + sc * delta) as f32;
            }
        }
        Ok(())
    }

    /// Exports `adapters/lora.safetensors` binding `base_predictor_sha256` in SafeTensors metadata.
    pub fn save_safetensors(&self, path: &Path) -> CoreResult<String> {
        let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for ((li, site), sw) in &self.sites {
            let mut a_raw = Vec::with_capacity(sw.a_weight.len() * 4);
            for &v in &sw.a_weight {
                a_raw.extend_from_slice(&v.to_le_bytes());
            }
            let mut b_raw = Vec::with_capacity(sw.b_weight.len() * 4);
            for &v in &sw.b_weight {
                b_raw.extend_from_slice(&v.to_le_bytes());
            }
            raw_bufs.push((
                format!("layers.{li}.{site}.lora_a"),
                vec![sw.rank, sw.in_dim],
                a_raw,
            ));
            raw_bufs.push((
                format!("layers.{li}.{site}.lora_b"),
                vec![sw.out_dim, sw.rank],
                b_raw,
            ));
        }
        raw_bufs.sort_by(|a, b| a.0.cmp(&b.0));
        let mut views = Vec::with_capacity(raw_bufs.len());
        for (name, shape, buf) in &raw_bufs {
            let view = TensorView::new(Dtype::F32, shape.clone(), buf)
                .map_err(|_| CoreError::InvalidLayout("LoRA TensorView failed"))?;
            views.push((name.as_str(), view));
        }
        let mut meta = std::collections::HashMap::new();
        meta.insert(
            "base_predictor_sha256".to_string(),
            self.base_predictor_sha256.clone(),
        );
        meta.insert("rank".to_string(), self.rank.to_string());
        meta.insert("alpha".to_string(), self.alpha.to_string());
        let layers_csv = self
            .target_layers
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        meta.insert("target_layers".to_string(), layers_csv);
        let bytes = safetensors::serialize(views, &Some(meta))
            .map_err(|_| CoreError::ArtifactCorrupted("LoRA safetensors::serialize failed"))?;
        write_sync(path, &bytes)?;
        Ok(sha256_hex(&bytes))
    }

    /// Loads and validates `adapters/lora.safetensors` against `expected_base_sha256`.
    pub fn load_safetensors(path: &Path, expected_base_sha256: &str) -> CoreResult<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| CoreError::IoError(format!("read {}: {e}", path.display())))?;
        let parsed = ParsedSafeTensors::parse_and_validate(&bytes)?;
        let (_, raw_meta) = safetensors::SafeTensors::read_metadata(&bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("lora.safetensors invalid header"))?;
        let meta_map = raw_meta
            .metadata()
            .as_ref()
            .ok_or(CoreError::ArtifactVerify(
                "lora.safetensors missing __metadata__",
            ))?;
        let base_sha =
            meta_map
                .get("base_predictor_sha256")
                .cloned()
                .ok_or(CoreError::ArtifactVerify(
                    "lora.safetensors missing base_predictor_sha256 metadata",
                ))?;
        let rank: usize = meta_map.get("rank").and_then(|s| s.parse().ok()).ok_or(
            CoreError::ArtifactCorrupted("lora.safetensors invalid rank"),
        )?;
        let alpha: f32 = meta_map.get("alpha").and_then(|s| s.parse().ok()).ok_or(
            CoreError::ArtifactCorrupted("lora.safetensors invalid alpha"),
        )?;
        let target_layers: Vec<usize> = meta_map
            .get("target_layers")
            .ok_or(CoreError::ArtifactCorrupted(
                "lora.safetensors missing target_layers",
            ))?
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<usize>()
                    .map_err(|_| CoreError::ArtifactCorrupted("invalid target_layers entry"))
            })
            .collect::<CoreResult<Vec<_>>>()?;

        let mut sites = BTreeMap::new();
        for &li in &target_layers {
            for &site in &JAM_LORA_SITES {
                let ka = format!("layers.{li}.{site}.lora_a");
                let kb = format!("layers.{li}.{site}.lora_b");
                let ea = parsed
                    .entries
                    .get(&ka)
                    .ok_or(CoreError::ArtifactVerify("missing lora_a tensor"))?;
                let eb = parsed
                    .entries
                    .get(&kb)
                    .ok_or(CoreError::ArtifactVerify("missing lora_b tensor"))?;
                let ea_dims = ea.shape.as_slice();
                let eb_dims = eb.shape.as_slice();
                if ea_dims.len() != 2
                    || eb_dims.len() != 2
                    || ea_dims[0] != rank
                    || eb_dims[1] != rank
                {
                    return Err(CoreError::InvalidLayout("LoRA tensor rank mismatch"));
                }
                let a_weight = parsed.tensor_f32_slice(&bytes, &ka)?;
                let b_weight = parsed.tensor_f32_slice(&bytes, &kb)?;
                sites.insert(
                    (li, site.to_string()),
                    JamLoraSiteWeights {
                        layer_idx: li,
                        site: site.to_string(),
                        in_dim: ea_dims[1],
                        out_dim: eb_dims[0],
                        rank,
                        a_weight,
                        b_weight,
                    },
                );
            }
        }
        let lora = Self {
            base_predictor_sha256: base_sha,
            rank,
            alpha,
            target_layers,
            enabled: true,
            sites,
        };
        lora.validate_against_base(expected_base_sha256)?;
        Ok(lora)
    }
}

/// Complete World forward + backward result wrt `seq`, condition input (`detach_actions = false`),
/// and optional `JamAttentionLora` parameters (`D05`, `D08`).
#[derive(Clone, Debug)]
pub struct JamWorldBackwardResult {
    pub hidden: Vec<f32>,
    pub delta: Vec<f32>,
    pub successor: Vec<f32>,
    pub valid_mask: Vec<bool>,
    pub d_seq: Vec<f32>,
    /// Gradient wrt `NormalizedRobotActions` (`[B*T*H*7]`) or `PreProjectedTokens384` (`[B*T*H*384]`).
    pub d_condition_input: Vec<f32>,
    pub lora_grads: JamLoraGradients,
}

#[derive(Clone)]
struct LayerNormTape {
    x_hat: Vec<f64>,
    inv_std: Vec<f64>,
    dim: usize,
}

#[derive(Clone)]
struct RmsTape {
    y: Vec<f32>,
    inv_rms: Vec<f64>,
    dh: usize,
}

#[derive(Clone)]
struct BlockTape {
    ln_self: LayerNormTape,
    h_self: Vec<f32>,
    q_rope: Vec<f32>,
    k_rope: Vec<f32>,
    q_rms: RmsTape,
    k_rms: RmsTape,
    v_self: Vec<f32>,
    sa_probs: Vec<Vec<f64>>,
    sa_merged: Vec<f32>,

    ln_cross: LayerNormTape,
    h_cross: Vec<f32>,
    ln_kv: LayerNormTape,
    cond_normed: Vec<f32>,
    qc_rms: RmsTape,
    kc_rms: RmsTape,
    vc: Vec<f32>,
    ca_probs: Vec<Vec<f64>>,
    ca_merged: Vec<f32>,

    ln_ff: LayerNormTape,
    ff_pre_gelu: Vec<f32>,
}

impl JamSharedCausalPredictor {
    /// Runs World forward AND exact analytical backward pass from `d_delta` (`[B * T * 384]`),
    /// keeping `detach_actions = false` so upstream `P_cond` / action inputs receive true gradients
    /// (`S1`, `S2`) and accumulating `JamLoraGradients` when `lora` is active (`S2`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn forward_backward_world(
        &self,
        seq: &[f32],
        batch_size: usize,
        seq_len: usize,
        state_time: &[f32],
        state_valid: &[bool],
        episode_ids: &[i64],
        cond: &JamWorldCondition<'_>,
        lora: Option<&JamAttentionLora>,
        d_delta: &[f32],
    ) -> CoreResult<JamWorldBackwardResult> {
        let b = batch_size;
        let t = seq_len;
        let bt = b * t;
        let d = self.config.dim;
        let heads = self.config.heads;
        let dh = self.config.dim_head;
        let inner = self.config.inner_dim();
        let mlp = self.config.mlp_dim;
        let d_hid = self.config.delta_hidden_dim;
        validate_state_inputs(seq, b, t, d, state_time, state_valid, episode_ids)?;
        if d_delta.len() != bt * d || d_delta.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "d_delta shape mismatch or non-finite upstream gradient",
            ));
        }

        let (cond_tokens, cond_mask, horizon_ends, any_act_valid) =
            self.build_world_conditions(b, t, cond)?;
        let hp1 = cond_mask.len() / bt;
        let cond_entities = match cond {
            JamWorldCondition::PreProjectedTokens384 { .. } => 1,
            JamWorldCondition::NormalizedRobotActions { .. }
            | JamWorldCondition::RawLiberoRobotActions { .. } => {
                self.config.num_action_entities().max(1)
            }
        };
        let horizon = (hp1 - 1) / cond_entities;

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
        let allowed_self = build_state_attention_allowed(b, t, state_valid, episode_ids, t);
        let scale = 1.0_f64 / (dh as f64).sqrt();

        let mut block_tapes = Vec::with_capacity(self.config.depth);
        for (li, layer) in self.layers.iter().enumerate() {
            // Self-Attention forward + tape
            let (h_self, ln_self) = layer_norm_fwd_tape(
                &x,
                bt,
                d,
                &layer.norm_self_w,
                &layer.norm_self_b,
                self.config.layer_norm_eps,
            );
            let mut qkv_raw = cpu_linear_rows(&h_self, bt, d, &layer.self_qkv_w, None, inner * 3);
            if let Some(l) = lora {
                l.apply_site_in_place(li, "self_attn.to_qkv", &h_self, bt, &mut qkv_raw)?;
            }
            let (mut q_rope, mut k_rope, v_self) = split_qkv_heads(&qkv_raw, b, t, heads, dh);
            apply_interleaved_rope_in_place(&mut q_rope, b, heads, t, dh, &positions);
            apply_interleaved_rope_in_place(&mut k_rope, b, heads, t, dh, &positions);
            let q_rms = rms_fwd_tape(&q_rope, dh, self.config.qk_rms_norm_eps);
            let k_rms = rms_fwd_tape(&k_rope, dh, self.config.qk_rms_norm_eps);

            let mut sa_merged = vec![0.0_f32; bt * inner];
            let mut sa_probs = Vec::with_capacity(b * t * heads);
            for bi in 0..b {
                for qi in 0..t {
                    let allow = &allowed_self[(bi * t + qi) * t..(bi * t + qi + 1) * t];
                    for hi in 0..heads {
                        let q_off = ((bi * heads + hi) * t + qi) * dh;
                        let kv_off = (bi * heads + hi) * t * dh;
                        let (out_h, probs) = sdpa_fwd_with_probs(
                            &q_rms.y[q_off..q_off + dh],
                            &k_rms.y[kv_off..kv_off + t * dh],
                            &v_self[kv_off..kv_off + t * dh],
                            allow,
                            dh,
                            scale,
                        );
                        sa_probs.push(probs);
                        let dst = (bi * t + qi) * inner + hi * dh;
                        sa_merged[dst..dst + dh].copy_from_slice(&out_h);
                    }
                }
            }
            let mut sa_out = cpu_linear_rows(
                &sa_merged,
                bt,
                inner,
                &layer.self_out_w,
                Some(&layer.self_out_b),
                d,
            );
            if let Some(l) = lora {
                l.apply_site_in_place(li, "self_attn.to_out", &sa_merged, bt, &mut sa_out)?;
            }
            for i in 0..(bt * d) {
                x[i] += sa_out[i];
            }

            // Cross-Attention forward + tape
            let (h_cross, ln_cross) = layer_norm_fwd_tape(
                &x,
                bt,
                d,
                &layer.norm_cross_w,
                &layer.norm_cross_b,
                self.config.layer_norm_eps,
            );
            let mut qc_raw = cpu_linear_rows(&h_cross, bt, d, &layer.cross_q_w, None, inner);
            if let Some(l) = lora {
                l.apply_site_in_place(li, "cross_attn.to_q", &h_cross, bt, &mut qc_raw)?;
            }
            let (cond_normed, ln_kv) = layer_norm_fwd_tape(
                &cond_tokens,
                bt * hp1,
                d,
                &layer.cross_norm_kv_w,
                &layer.cross_norm_kv_b,
                self.config.layer_norm_eps,
            );
            let mut kvc_raw = cpu_linear_rows(
                &cond_normed,
                bt * hp1,
                d,
                &layer.cross_kv_w,
                None,
                inner * 2,
            );
            if let Some(l) = lora {
                l.apply_site_in_place(
                    li,
                    "cross_attn.to_kv",
                    &cond_normed,
                    bt * hp1,
                    &mut kvc_raw,
                )?;
            }
            let qc_heads = split_single_heads(&qc_raw, bt, 1, heads, dh);
            let (kc_heads, vc) = split_kv_heads(&kvc_raw, bt, hp1, heads, dh);
            let qc_rms = rms_fwd_tape(&qc_heads, dh, self.config.qk_rms_norm_eps);
            let kc_rms = rms_fwd_tape(&kc_heads, dh, self.config.qk_rms_norm_eps);

            let mut ca_merged = vec![0.0_f32; bt * inner];
            let mut ca_probs = Vec::with_capacity(bt * heads);
            for row in 0..bt {
                let allow = &cond_mask[row * hp1..(row + 1) * hp1];
                for hi in 0..heads {
                    let q_off = (row * heads + hi) * dh;
                    let kv_off = (row * heads + hi) * hp1 * dh;
                    let (out_h, probs) = sdpa_fwd_with_probs(
                        &qc_rms.y[q_off..q_off + dh],
                        &kc_rms.y[kv_off..kv_off + hp1 * dh],
                        &vc[kv_off..kv_off + hp1 * dh],
                        allow,
                        dh,
                        scale,
                    );
                    ca_probs.push(probs);
                    let dst = row * inner + hi * dh;
                    ca_merged[dst..dst + dh].copy_from_slice(&out_h);
                }
            }
            let mut ca_out = cpu_linear_rows(
                &ca_merged,
                bt,
                inner,
                &layer.cross_out_w,
                Some(&layer.cross_out_b),
                d,
            );
            if let Some(l) = lora {
                l.apply_site_in_place(li, "cross_attn.to_out", &ca_merged, bt, &mut ca_out)?;
            }
            for i in 0..(bt * d) {
                x[i] += ca_out[i];
            }

            // FFN forward + tape
            let (h_ff, ln_ff) = layer_norm_fwd_tape(
                &x,
                bt,
                d,
                &layer.norm_ff_w,
                &layer.norm_ff_b,
                self.config.layer_norm_eps,
            );
            let ff_pre_gelu =
                cpu_linear_rows(&h_ff, bt, d, &layer.ffn_0_w, Some(&layer.ffn_0_b), mlp);
            let ff_act: Vec<f32> = ff_pre_gelu
                .iter()
                .map(|&v| gelu_exact_f64(f64::from(v)) as f32)
                .collect();
            let ff_out = cpu_linear_rows(&ff_act, bt, mlp, &layer.ffn_3_w, Some(&layer.ffn_3_b), d);
            for i in 0..(bt * d) {
                x[i] += ff_out[i];
            }

            block_tapes.push(BlockTape {
                ln_self,
                h_self,
                q_rope,
                k_rope,
                q_rms,
                k_rms,
                v_self,
                sa_probs,
                sa_merged,
                ln_cross,
                h_cross,
                ln_kv,
                cond_normed,
                qc_rms,
                kc_rms,
                vc,
                ca_probs,
                ca_merged,
                ln_ff,
                ff_pre_gelu,
            });
        }

        let (hidden, ln_final) = layer_norm_fwd_tape(
            &x,
            bt,
            d,
            &self.final_norm_w,
            &self.final_norm_b,
            self.config.layer_norm_eps,
        );

        // Displacement head forward + backward (`delta = (rate_head(hidden + time_emb(0, dt)) / 0.05) * dt`)
        let mut valid_mask = vec![false; bt];
        let mut delta = vec![0.0_f32; bt * d];
        let mut successor = vec![0.0_f32; bt * d];
        let mut d_hidden = vec![0.0_f32; bt * d];

        for r in 0..bt {
            valid_mask[r] = state_valid[r] && any_act_valid[r];
            if !valid_mask[r] {
                continue;
            }
            let dt = horizon_ends[r];
            let t_emb = self.encode_time_interval(0.0, dt);
            let mut query = vec![0.0_f32; d];
            for c in 0..d {
                query[c] = hidden[r * d + c] + t_emb[c];
            }
            let u0 = cpu_linear_rows(&query, 1, d, &self.rate_0_w, Some(&self.rate_0_b), d_hid);
            let (u1, ln_rate) = layer_norm_fwd_tape(
                &u0,
                1,
                d_hid,
                &self.rate_1_w,
                &self.rate_1_b,
                self.config.layer_norm_eps,
            );
            let u2: Vec<f32> = u1
                .iter()
                .map(|&v| gelu_exact_f64(f64::from(v)) as f32)
                .collect();
            let raw_rate = cpu_linear_rows(&u2, 1, d_hid, &self.rate_3_w, Some(&self.rate_3_b), d);
            let scale_dt = f64::from(dt) / f64::from(self.config.reference_dt);
            let mut d_raw_rate = vec![0.0_f32; d];
            for c in 0..d {
                let del = (raw_rate[c] / self.config.reference_dt) * dt;
                delta[r * d + c] = del;
                successor[r * d + c] = seq[r * d + c] + del;
                d_raw_rate[c] = (f64::from(d_delta[r * d + c]) * scale_dt) as f32;
            }
            let d_u2 = linear_bwd_x(&d_raw_rate, 1, d_hid, d, &self.rate_3_w);
            let d_u1: Vec<f32> = d_u2
                .iter()
                .zip(u1.iter())
                .map(|(&dy, &uv)| (f64::from(dy) * gelu_exact_grad_f64(f64::from(uv))) as f32)
                .collect();
            let d_u0 = layer_norm_bwd_x(&d_u1, 1, &self.rate_1_w, &ln_rate);
            let d_q = linear_bwd_x(&d_u0, 1, d, d_hid, &self.rate_0_w);
            d_hidden[r * d..(r + 1) * d].copy_from_slice(&d_q);
        }

        // Backward through `final_norm`
        let mut dx = layer_norm_bwd_x(&d_hidden, bt, &self.final_norm_w, &ln_final);
        let mut d_cond_tokens = vec![0.0_f64; bt * hp1 * d];
        let mut lora_grads = JamLoraGradients::default();

        // Backward through 6 `StateCausalBlock`s in reverse
        for li in (0..self.config.depth).rev() {
            let layer = &self.layers[li];
            let tape = &block_tapes[li];

            // 3. FFN backward
            let d_ff_act = linear_bwd_x(&dx, bt, mlp, d, &layer.ffn_3_w);
            let d_ff_pre: Vec<f32> = d_ff_act
                .iter()
                .zip(tape.ff_pre_gelu.iter())
                .map(|(&dy, &u)| (f64::from(dy) * gelu_exact_grad_f64(f64::from(u))) as f32)
                .collect();
            let d_h_ff = linear_bwd_x(&d_ff_pre, bt, d, mlp, &layer.ffn_0_w);
            let dx_ff = layer_norm_bwd_x(&d_h_ff, bt, &layer.norm_ff_w, &tape.ln_ff);
            for i in 0..(bt * d) {
                dx[i] += dx_ff[i];
            }

            // 2. Cross-Attention backward
            let d_ca_merged = linear_and_lora_bwd(
                &dx,
                &tape.ca_merged,
                bt,
                inner,
                d,
                &layer.cross_out_w,
                lora,
                li,
                "cross_attn.to_out",
                &mut lora_grads,
            );
            let mut d_qc_rms = vec![0.0_f32; bt * heads * dh];
            let mut d_kc_rms = vec![0.0_f32; bt * heads * hp1 * dh];
            let mut d_vc = vec![0.0_f32; bt * heads * hp1 * dh];
            for row in 0..bt {
                let allow = &cond_mask[row * hp1..(row + 1) * hp1];
                for hi in 0..heads {
                    let probs = &tape.ca_probs[row * heads + hi];
                    let d_out_h = &d_ca_merged[row * inner + hi * dh..row * inner + (hi + 1) * dh];
                    let q_off = (row * heads + hi) * dh;
                    let kv_off = (row * heads + hi) * hp1 * dh;
                    sdpa_bwd_single_query(
                        d_out_h,
                        &tape.qc_rms.y[q_off..q_off + dh],
                        &tape.kc_rms.y[kv_off..kv_off + hp1 * dh],
                        &tape.vc[kv_off..kv_off + hp1 * dh],
                        probs,
                        allow,
                        dh,
                        scale,
                        &mut d_qc_rms[q_off..q_off + dh],
                        &mut d_kc_rms[kv_off..kv_off + hp1 * dh],
                        &mut d_vc[kv_off..kv_off + hp1 * dh],
                    );
                }
            }
            let d_qc_heads = rms_bwd(&d_qc_rms, &tape.qc_rms);
            let d_kc_heads = rms_bwd(&d_kc_rms, &tape.kc_rms);
            let d_qc_raw = merge_single_heads(&d_qc_heads, bt, 1, heads, dh);
            let d_kvc_raw = merge_kv_heads(&d_kc_heads, &d_vc, bt, hp1, heads, dh);

            let d_h_cross = linear_and_lora_bwd(
                &d_qc_raw,
                &tape.h_cross,
                bt,
                d,
                inner,
                &layer.cross_q_w,
                lora,
                li,
                "cross_attn.to_q",
                &mut lora_grads,
            );
            let dx_cross = layer_norm_bwd_x(&d_h_cross, bt, &layer.norm_cross_w, &tape.ln_cross);
            for i in 0..(bt * d) {
                dx[i] += dx_cross[i];
            }

            let d_cond_normed = linear_and_lora_bwd(
                &d_kvc_raw,
                &tape.cond_normed,
                bt * hp1,
                d,
                inner * 2,
                &layer.cross_kv_w,
                lora,
                li,
                "cross_attn.to_kv",
                &mut lora_grads,
            );
            let d_cond_step = layer_norm_bwd_x(
                &d_cond_normed,
                bt * hp1,
                &layer.cross_norm_kv_w,
                &tape.ln_kv,
            );
            for i in 0..(bt * hp1 * d) {
                d_cond_tokens[i] += f64::from(d_cond_step[i]);
            }

            // 1. Self-Attention backward
            let d_sa_merged = linear_and_lora_bwd(
                &dx,
                &tape.sa_merged,
                bt,
                inner,
                d,
                &layer.self_out_w,
                lora,
                li,
                "self_attn.to_out",
                &mut lora_grads,
            );
            let mut d_q_rms = vec![0.0_f32; b * heads * t * dh];
            let mut d_k_rms = vec![0.0_f32; b * heads * t * dh];
            let mut d_v_self = vec![0.0_f32; b * heads * t * dh];
            for bi in 0..b {
                for qi in 0..t {
                    let allow = &allowed_self[(bi * t + qi) * t..(bi * t + qi + 1) * t];
                    for hi in 0..heads {
                        let probs = &tape.sa_probs[(bi * t + qi) * heads + hi];
                        let d_out_h = &d_sa_merged[(bi * t + qi) * inner + hi * dh
                            ..(bi * t + qi) * inner + (hi + 1) * dh];
                        let q_off = ((bi * heads + hi) * t + qi) * dh;
                        let kv_off = (bi * heads + hi) * t * dh;
                        sdpa_bwd_single_query(
                            d_out_h,
                            &tape.q_rms.y[q_off..q_off + dh],
                            &tape.k_rms.y[kv_off..kv_off + t * dh],
                            &tape.v_self[kv_off..kv_off + t * dh],
                            probs,
                            allow,
                            dh,
                            scale,
                            &mut d_q_rms[q_off..q_off + dh],
                            &mut d_k_rms[kv_off..kv_off + t * dh],
                            &mut d_v_self[kv_off..kv_off + t * dh],
                        );
                    }
                }
            }
            let mut d_q_rope = rms_bwd(&d_q_rms, &tape.q_rms);
            let mut d_k_rope = rms_bwd(&d_k_rms, &tape.k_rms);
            let _ = (&tape.q_rope, &tape.k_rope);
            apply_interleaved_rope_bwd_in_place(&mut d_q_rope, b, heads, t, dh, &positions);
            apply_interleaved_rope_bwd_in_place(&mut d_k_rope, b, heads, t, dh, &positions);
            let d_qkv_raw = merge_qkv_heads(&d_q_rope, &d_k_rope, &d_v_self, b, t, heads, dh);
            let d_h_self = linear_and_lora_bwd(
                &d_qkv_raw,
                &tape.h_self,
                bt,
                d,
                inner * 3,
                &layer.self_qkv_w,
                lora,
                li,
                "self_attn.to_qkv",
                &mut lora_grads,
            );
            let dx_self = layer_norm_bwd_x(&d_h_self, bt, &layer.norm_self_w, &tape.ln_self);
            for i in 0..(bt * d) {
                dx[i] += dx_self[i];
            }
        }

        // Apply layer-0 `!state_valid` zero-mask to `d_seq`
        let mut d_seq = vec![0.0_f32; bt * d];
        for i in 0..bt {
            if state_valid[i] {
                d_seq[i * d..(i + 1) * d].copy_from_slice(&dx[i * d..(i + 1) * d]);
            }
        }

        // Propagate `d_cond_tokens` back to condition inputs (`detach_actions = false`!)
        let d_condition_input = match cond {
            JamWorldCondition::NormalizedRobotActions { mask, .. } => {
                let act_dim = self.config.action_dim;
                let act_ent = self.config.action_entity_dim;
                let num_ent = self.config.num_action_entities();
                let mut d_act = vec![0.0_f32; bt * horizon * act_dim];
                for row in 0..bt {
                    if !any_act_valid[row] {
                        continue;
                    }
                    for s in 0..horizon {
                        if !mask[row * horizon + s] {
                            continue;
                        }
                        for e in 0..num_ent {
                            let slot = s * num_ent + e;
                            let dc =
                                &d_cond_tokens[(row * hp1 + slot) * d..(row * hp1 + slot + 1) * d];
                            for c_idx in 0..act_ent {
                                let mut sum = 0.0_f64;
                                for o in 0..d {
                                    sum +=
                                        f64::from(self.action_proj_w[o * act_ent + c_idx]) * dc[o];
                                }
                                d_act[(row * horizon + s) * act_dim + e * act_ent + c_idx] =
                                    sum as f32;
                            }
                        }
                    }
                }
                d_act
            }
            JamWorldCondition::RawLiberoRobotActions { mask, .. } => {
                let bounds = self.action_norm_bounds.as_ref().ok_or(CoreError::Config(
                    "missing action_norm_bounds in raw action backward",
                ))?;
                let act_dim = self.config.action_dim;
                let act_ent = self.config.action_entity_dim;
                let num_ent = self.config.num_action_entities();
                let mut d_raw = vec![0.0_f32; bt * horizon * act_dim];
                for row in 0..bt {
                    if !any_act_valid[row] {
                        continue;
                    }
                    for s in 0..horizon {
                        if !mask[row * horizon + s] {
                            continue;
                        }
                        for e in 0..num_ent {
                            let slot = s * num_ent + e;
                            let dc =
                                &d_cond_tokens[(row * hp1 + slot) * d..(row * hp1 + slot + 1) * d];
                            for c_idx in 0..act_ent {
                                let coord = e * act_ent + c_idx;
                                let mut sum = 0.0_f64;
                                for o in 0..d {
                                    sum +=
                                        f64::from(self.action_proj_w[o * act_ent + c_idx]) * dc[o];
                                }
                                let g_scale = bounds.raw_grad_scale(coord)?;
                                d_raw[(row * horizon + s) * act_dim + coord] =
                                    (sum * g_scale) as f32;
                            }
                        }
                    }
                }
                d_raw
            }
            JamWorldCondition::PreProjectedTokens384 { mask, .. } => {
                let mut d_tok = vec![0.0_f32; bt * horizon * d];
                for row in 0..bt {
                    if !any_act_valid[row] {
                        continue;
                    }
                    for s in 0..horizon {
                        if !mask[row * horizon + s] {
                            continue;
                        }
                        let dc = &d_cond_tokens[(row * hp1 + s) * d..(row * hp1 + s + 1) * d];
                        let dst = &mut d_tok[(row * horizon + s) * d..(row * horizon + s + 1) * d];
                        for o in 0..d {
                            dst[o] = dc[o] as f32;
                        }
                    }
                }
                d_tok
            }
        };

        Ok(JamWorldBackwardResult {
            hidden,
            delta,
            successor,
            valid_mask,
            d_seq,
            d_condition_input,
            lora_grads,
        })
    }
}

fn layer_norm_fwd_tape(
    x: &[f32],
    rows: usize,
    dim: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) -> (Vec<f32>, LayerNormTape) {
    let mut out = vec![0.0_f32; rows * dim];
    let mut x_hat = vec![0.0_f64; rows * dim];
    let mut inv_std = vec![0.0_f64; rows];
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
        let istd = 1.0_f64 / (var + f64::from(eps)).sqrt();
        inv_std[r] = istd;
        for c in 0..dim {
            let xh = (f64::from(xr[c]) - mean) * istd;
            x_hat[r * dim + c] = xh;
            out[r * dim + c] = (xh * f64::from(w[c]) + f64::from(b[c])) as f32;
        }
    }
    (
        out,
        LayerNormTape {
            x_hat,
            inv_std,
            dim,
        },
    )
}

fn layer_norm_bwd_x(dy: &[f32], rows: usize, w: &[f32], tape: &LayerNormTape) -> Vec<f32> {
    let dim = tape.dim;
    let inv_d = 1.0_f64 / (dim as f64);
    let mut dx = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let dyr = &dy[r * dim..(r + 1) * dim];
        let xhr = &tape.x_hat[r * dim..(r + 1) * dim];
        let mut sum_dxh = 0.0_f64;
        let mut sum_dxh_xh = 0.0_f64;
        for c in 0..dim {
            let dxh = f64::from(dyr[c]) * f64::from(w[c]);
            sum_dxh += dxh;
            sum_dxh_xh += dxh * xhr[c];
        }
        let mean_dxh = sum_dxh * inv_d;
        let mean_dxh_xh = sum_dxh_xh * inv_d;
        let istd = tape.inv_std[r];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        for c in 0..dim {
            let dxh = f64::from(dyr[c]) * f64::from(w[c]);
            dxr[c] = (istd * (dxh - mean_dxh - xhr[c] * mean_dxh_xh)) as f32;
        }
    }
    dx
}

fn rms_fwd_tape(x: &[f32], dh: usize, eps: f32) -> RmsTape {
    let chunks = x.len() / dh;
    let inv_dh = 1.0_f64 / (dh as f64);
    let mut y = vec![0.0_f32; x.len()];
    let mut inv_rms = vec![0.0_f64; chunks];
    for (ci, chunk) in x.chunks_exact(dh).enumerate() {
        let ms: f64 = chunk
            .iter()
            .map(|&v| {
                let vf = f64::from(v);
                vf * vf
            })
            .sum::<f64>()
            * inv_dh;
        let ir = 1.0_f64 / (ms + f64::from(eps)).sqrt();
        inv_rms[ci] = ir;
        let ir_f = ir as f32;
        for d in 0..dh {
            y[ci * dh + d] = chunk[d] * ir_f;
        }
    }
    RmsTape { y, inv_rms, dh }
}

fn rms_bwd(dy: &[f32], tape: &RmsTape) -> Vec<f32> {
    let dh = tape.dh;
    let inv_dh = 1.0_f64 / (dh as f64);
    let mut dx = vec![0.0_f32; dy.len()];
    for (ci, (dy_c, y_c)) in dy.chunks_exact(dh).zip(tape.y.chunks_exact(dh)).enumerate() {
        let mean_dy_y: f64 = dy_c
            .iter()
            .zip(y_c.iter())
            .map(|(&g, &yv)| f64::from(g) * f64::from(yv))
            .sum::<f64>()
            * inv_dh;
        let ir = tape.inv_rms[ci];
        let dx_c = &mut dx[ci * dh..(ci + 1) * dh];
        for d in 0..dh {
            dx_c[d] = (ir * (f64::from(dy_c[d]) - f64::from(y_c[d]) * mean_dy_y)) as f32;
        }
    }
    dx
}

fn sdpa_fwd_with_probs(
    q: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    allowed: &[bool],
    dh: usize,
    scale: f64,
) -> (Vec<f32>, Vec<f64>) {
    let k_len = allowed.len();
    let mut scores = vec![f64::NEG_INFINITY; k_len];
    let mut max_s = f64::NEG_INFINITY;
    let mut any_ok = false;
    for (ki, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        any_ok = true;
        let ks = &k_seq[ki * dh..(ki + 1) * dh];
        let dot: f64 = q
            .iter()
            .zip(ks.iter())
            .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
            .sum();
        let sc = dot * scale;
        scores[ki] = sc;
        if sc > max_s {
            max_s = sc;
        }
    }
    if !any_ok {
        return (vec![0.0_f32; dh], vec![0.0_f64; k_len]);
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
            probs[ki] *= inv_sum;
            let vs = &v_seq[ki * dh..(ki + 1) * dh];
            for d in 0..dh {
                out[d] += probs[ki] * f64::from(vs[d]);
            }
        }
    }
    (out.into_iter().map(|v| v as f32).collect(), probs)
}

#[allow(clippy::too_many_arguments)]
fn sdpa_bwd_single_query(
    d_out: &[f32],
    q: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    probs: &[f64],
    allowed: &[bool],
    dh: usize,
    scale: f64,
    dq: &mut [f32],
    dk_seq: &mut [f32],
    dv_seq: &mut [f32],
) {
    if !allowed.iter().any(|&v| v) {
        return;
    }
    let k_len = allowed.len();
    let mut dp = vec![0.0_f64; k_len];
    let mut sum_p_dp = 0.0_f64;
    for (ki, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        let p = probs[ki];
        let vs = &v_seq[ki * dh..(ki + 1) * dh];
        let dvs = &mut dv_seq[ki * dh..(ki + 1) * dh];
        let mut dot = 0.0_f64;
        for d in 0..dh {
            let dy = f64::from(d_out[d]);
            dvs[d] = (f64::from(dvs[d]) + p * dy) as f32;
            dot += dy * f64::from(vs[d]);
        }
        dp[ki] = dot;
        sum_p_dp += p * dot;
    }
    for (ki, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        let ds = probs[ki] * (dp[ki] - sum_p_dp) * scale;
        let ks = &k_seq[ki * dh..(ki + 1) * dh];
        let dks = &mut dk_seq[ki * dh..(ki + 1) * dh];
        for d in 0..dh {
            dq[d] = (f64::from(dq[d]) + ds * f64::from(ks[d])) as f32;
            dks[d] = (f64::from(dks[d]) + ds * f64::from(q[d])) as f32;
        }
    }
}

fn apply_interleaved_rope_bwd_in_place(
    dx: &mut [f32],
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
                    let de = dx[off + 2 * p];
                    let dod = dx[off + 2 * p + 1];
                    dx[off + 2 * p] = de * c + dod * s;
                    dx[off + 2 * p + 1] = -de * s + dod * c;
                }
            }
        }
    }
}

fn merge_qkv_heads(
    dq: &[f32],
    dk: &[f32],
    dv: &[f32],
    b: usize,
    t: usize,
    heads: usize,
    dh: usize,
) -> Vec<f32> {
    let inner = heads * dh;
    let mut out = vec![0.0_f32; b * t * inner * 3];
    for bi in 0..b {
        for ti in 0..t {
            let base = (bi * t + ti) * (inner * 3);
            for hi in 0..heads {
                let src = ((bi * heads + hi) * t + ti) * dh;
                out[base + hi * dh..base + (hi + 1) * dh].copy_from_slice(&dq[src..src + dh]);
                out[base + inner + hi * dh..base + inner + (hi + 1) * dh]
                    .copy_from_slice(&dk[src..src + dh]);
                out[base + 2 * inner + hi * dh..base + 2 * inner + (hi + 1) * dh]
                    .copy_from_slice(&dv[src..src + dh]);
            }
        }
    }
    out
}

fn merge_kv_heads(dk: &[f32], dv: &[f32], b: usize, t: usize, heads: usize, dh: usize) -> Vec<f32> {
    let inner = heads * dh;
    let mut out = vec![0.0_f32; b * t * inner * 2];
    for bi in 0..b {
        for ti in 0..t {
            let base = (bi * t + ti) * (inner * 2);
            for hi in 0..heads {
                let src = ((bi * heads + hi) * t + ti) * dh;
                out[base + hi * dh..base + (hi + 1) * dh].copy_from_slice(&dk[src..src + dh]);
                out[base + inner + hi * dh..base + inner + (hi + 1) * dh]
                    .copy_from_slice(&dv[src..src + dh]);
            }
        }
    }
    out
}

fn merge_single_heads(dq: &[f32], b: usize, t: usize, heads: usize, dh: usize) -> Vec<f32> {
    let inner = heads * dh;
    let mut out = vec![0.0_f32; b * t * inner];
    for bi in 0..b {
        for ti in 0..t {
            let base = (bi * t + ti) * inner;
            for hi in 0..heads {
                let src = ((bi * heads + hi) * t + ti) * dh;
                out[base + hi * dh..base + (hi + 1) * dh].copy_from_slice(&dq[src..src + dh]);
            }
        }
    }
    out
}

fn linear_bwd_x(dy: &[f32], rows: usize, in_dim: usize, out_dim: usize, w: &[f32]) -> Vec<f32> {
    let mut dx = vec![0.0_f32; rows * in_dim];
    for r in 0..rows {
        let dyr = &dy[r * out_dim..(r + 1) * out_dim];
        let dxr = &mut dx[r * in_dim..(r + 1) * in_dim];
        for i in 0..in_dim {
            let mut sum = 0.0_f64;
            for o in 0..out_dim {
                sum += f64::from(w[o * in_dim + i]) * f64::from(dyr[o]);
            }
            dxr[i] = sum as f32;
        }
    }
    dx
}

#[allow(clippy::too_many_arguments)]
fn linear_and_lora_bwd(
    dy: &[f32],
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    w: &[f32],
    lora: Option<&JamAttentionLora>,
    layer_idx: usize,
    site: &str,
    lora_grads: &mut JamLoraGradients,
) -> Vec<f32> {
    let mut dx = linear_bwd_x(dy, rows, in_dim, out_dim, w);
    let Some(l) = lora.filter(|l| l.enabled) else {
        return dx;
    };
    let Some(sw) = l.sites.get(&(layer_idx, site.to_string())) else {
        return dx;
    };
    let sc = l.scale();
    let entry = lora_grads
        .sites
        .entry((layer_idx, site.to_string()))
        .or_insert_with(|| {
            (
                vec![0.0_f32; sw.rank * in_dim],
                vec![0.0_f32; out_dim * sw.rank],
            )
        });

    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let dyr = &dy[r * out_dim..(r + 1) * out_dim];
        let mut z = vec![0.0_f64; sw.rank];
        for k in 0..sw.rank {
            let a_row = &sw.a_weight[k * in_dim..(k + 1) * in_dim];
            z[k] = a_row
                .iter()
                .zip(xr.iter())
                .map(|(&a, &xv)| f64::from(a) * f64::from(xv))
                .sum();
        }
        let mut dz = vec![0.0_f64; sw.rank];
        for o in 0..out_dim {
            let dyo = f64::from(dyr[o]) * sc;
            for k in 0..sw.rank {
                entry.1[o * sw.rank + k] =
                    (f64::from(entry.1[o * sw.rank + k]) + dyo * z[k]) as f32;
                dz[k] += f64::from(sw.b_weight[o * sw.rank + k]) * dyo;
            }
        }
        let dxr = &mut dx[r * in_dim..(r + 1) * in_dim];
        for k in 0..sw.rank {
            for i in 0..in_dim {
                entry.0[k * in_dim + i] =
                    (f64::from(entry.0[k * in_dim + i]) + dz[k] * f64::from(xr[i])) as f32;
                dxr[i] =
                    (f64::from(dxr[i]) + f64::from(sw.a_weight[k * in_dim + i]) * dz[k]) as f32;
            }
        }
    }
    dx
}
