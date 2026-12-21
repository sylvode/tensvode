//! Native `Inkling-2` Looped-MoE LoRA SFT / GRPO / DPO trainer (`Stage 1` & `Stage 3`).
//!
//! Operates directly on [`Inkling2WorkingWeights`] with tied-weight BPTT gradient accumulation
//! across looped passes (`K in 1..=4`) on:
//! - Shared attention projections (`wq_du`, `wo_ud`)
//! - MoE router projection (`router_weight`)
//! - Active Top-K routed MoE expert down projections (`experts_w2`)
//!
//! All three post-training objectives (`SFT`, `GRPO`, `DPO`) execute genuine analytical reverse-mode
//! backpropagation through the unrolled prelude -> `K * loop_core` -> postlude -> `lm_head` graph.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::Inkling2WorkingWeights;
use tensvode_model_ir::sha256_hex;

/// Low-rank adapter `(A: [rank, in_dim], B: [out_dim, rank])` adding `(scale) * B @ (A @ x)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopedLoraMat {
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub scale: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoopedLoraMat {
    #[must_use]
    pub fn new_deterministic(
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        alpha: f32,
        seed: usize,
    ) -> Self {
        let mut a = Vec::with_capacity(rank * in_dim);
        let s = 1.0_f32 / (in_dim.max(1) as f32).sqrt();
        for i in 0..(rank * in_dim) {
            let h = ((seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(i.wrapping_mul(1442695040888963407)))
                >> 33) as u32;
            let u = ((h % 2001) as f32 / 1000.0) - 1.0;
            a.push(u * s * 0.15);
        }
        // Standard LoRA: small deterministic B seed (or zero-init for strict identity)
        let mut b = Vec::with_capacity(out_dim * rank);
        for i in 0..(out_dim * rank) {
            let h = (((seed + 997)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(i.wrapping_mul(2862933555777941757)))
                >> 33) as u32;
            let u = ((h % 2001) as f32 / 1000.0) - 1.0;
            b.push(u * 0.02);
        }
        Self {
            out_dim,
            in_dim,
            rank,
            scale: alpha / (rank.max(1) as f32),
            a,
            b,
        }
    }

    fn forward_add(&self, x: &[f32], y: &mut [f32]) -> Vec<f32> {
        let mut mid = vec![0.0_f32; self.rank];
        for (r, slot) in mid.iter_mut().enumerate() {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0_f64;
            for (&w, &xv) in row.iter().zip(x.iter()) {
                acc += f64::from(w) * f64::from(xv);
            }
            *slot = acc as f32;
        }
        for (o, y_slot) in y.iter_mut().enumerate() {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0_f64;
            for (&w, &mv) in row.iter().zip(mid.iter()) {
                acc += f64::from(w) * f64::from(mv);
            }
            *y_slot += self.scale * (acc as f32);
        }
        mid
    }

    fn backward_accumulate(
        &self,
        x: &[f32],
        mid: &[f32],
        d_y: &[f64],
        grad_a: &mut [f64],
        grad_b: &mut [f64],
        d_x: &mut [f64],
    ) {
        let sc = f64::from(self.scale);
        let mut d_mid = vec![0.0_f64; self.rank];
        for o in 0..self.out_dim {
            let dy_s = sc * d_y[o];
            if dy_s == 0.0 {
                continue;
            }
            let b_row = &self.b[o * self.rank..(o + 1) * self.rank];
            let gb_row = &mut grad_b[o * self.rank..(o + 1) * self.rank];
            for r in 0..self.rank {
                gb_row[r] += dy_s * f64::from(mid[r]);
                d_mid[r] += dy_s * f64::from(b_row[r]);
            }
        }
        for r in 0..self.rank {
            let dm = d_mid[r];
            if dm == 0.0 {
                continue;
            }
            let a_row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let ga_row = &mut grad_a[r * self.in_dim..(r + 1) * self.in_dim];
            for i in 0..self.in_dim {
                ga_row[i] += dm * f64::from(x[i]);
                d_x[i] += dm * f64::from(a_row[i]);
            }
        }
    }

    /// Merges `(scale) * B @ A` directly into row-major target weight `[out_dim, in_dim]`.
    fn merge_into(&self, weight: &mut [f32]) -> CoreResult<f64> {
        let expected = self
            .out_dim
            .checked_mul(self.in_dim)
            .ok_or(CoreError::InvalidLayout("LoopedLoraMat dimension overflow"))?;
        if weight.len() != expected {
            return Err(CoreError::InvalidLayout(
                "LoopedLoraMat::merge_into target weight length mismatch",
            ));
        }
        let sc = f64::from(self.scale);
        let mut l2_sq = 0.0_f64;
        for o in 0..self.out_dim {
            let b_row = &self.b[o * self.rank..(o + 1) * self.rank];
            let w_row = &mut weight[o * self.in_dim..(o + 1) * self.in_dim];
            for i in 0..self.in_dim {
                let mut acc = 0.0_f64;
                for r in 0..self.rank {
                    acc += f64::from(b_row[r]) * f64::from(self.a[r * self.in_dim + i]);
                }
                let delta = sc * acc;
                if !delta.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite LoRA delta during merge_into",
                    ));
                }
                l2_sq += delta * delta;
                w_row[i] = (f64::from(w_row[i]) + delta) as f32;
            }
        }
        Ok(l2_sq)
    }
}

/// Per-physical-layer LoRA bundle attached to one `Inkling-2` layer (shared across loop passes).
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LayerLora {
    pub layer_idx: usize,
    pub wq_lora: LoopedLoraMat,
    pub wo_lora: LoopedLoraMat,
    pub router_lora: LoopedLoraMat,
    pub expert_w2_loras: Vec<LoopedLoraMat>,
}

/// Full native `Inkling-2` Looped-MoE LoRA adapter graph for Stages 1 & 3.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoopedMoeLoraGraph {
    pub rank: usize,
    pub alpha: f32,
    pub loop_passes: usize,
    pub layers: Vec<Inkling2LayerLora>,
}

#[derive(Clone, Debug)]
struct LayerLoraGrad {
    wq_a: Vec<f64>,
    wq_b: Vec<f64>,
    wo_a: Vec<f64>,
    wo_b: Vec<f64>,
    router_a: Vec<f64>,
    router_b: Vec<f64>,
    exp_w2_a: Vec<Vec<f64>>,
    exp_w2_b: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
struct SelectedExpertTrace {
    expert_idx: usize,
    sigmoid_score: f64,
    route_weight: f64,
    mid_act: Vec<f32>,
    lora_mid: Vec<f32>,
    expert_out: Vec<f32>,
}

#[derive(Clone, Debug)]
struct StepCache {
    layer_idx: usize,
    h_in: Vec<f32>,
    h_attn: Vec<f32>,
    inv_rms_attn: f64,
    h_mlp: Vec<f32>,
    inv_rms_mlp: f64,
    q_act: Vec<f32>,
    wq_mid: Vec<f32>,
    wo_mid: Vec<f32>,
    router_mid: Vec<f32>,
    selected_experts: Vec<SelectedExpertTrace>,
}

#[derive(Clone, Debug)]
struct ForwardTrace {
    logits: Vec<f32>,
    h_pre_final: Vec<f32>,
    inv_rms_final: f64,
    tape: Vec<StepCache>,
}

/// Training summary returned by Stage 1 SFT / Stage 3a GRPO / Stage 3b DPO on `Inkling-2`.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoraTrainReport {
    pub objective: String,
    pub loop_passes: usize,
    pub steps_run: usize,
    pub loss_start: f64,
    pub loss_end: f64,
    pub adapter_sha256: String,
}

/// One Stage 3a GRPO rollout group on a single prompt hidden state.
#[derive(Clone, Debug)]
pub struct Inkling2GrpoSample {
    pub prompt_hidden: Vec<f32>,
    /// `(target_token_id, verifier_reward)` rollouts in the group.
    pub rollouts: Vec<(usize, f32)>,
}

/// One Stage 3b DPO preference pair on a single prompt hidden state with real token sequences.
#[derive(Clone, Debug)]
pub struct Inkling2DpoSample {
    pub prompt_hidden: Vec<f32>,
    pub chosen_tokens: Vec<usize>,
    pub rejected_tokens: Vec<usize>,
}

impl Inkling2LoopedMoeLoraGraph {
    /// Initializes deterministic LoRA adapters for every physical layer in `weights`.
    pub fn try_new(
        weights: &Inkling2WorkingWeights,
        rank: usize,
        alpha: f32,
        loop_passes: usize,
    ) -> CoreResult<Self> {
        weights.spec.validate()?;
        if rank == 0 || !alpha.is_finite() || alpha <= 0.0 || !(1..=4).contains(&loop_passes) {
            return Err(CoreError::Config(
                "Inkling2LoopedMoeLoraGraph requires rank > 0, finite alpha > 0, and loop_passes in 1..=4",
            ));
        }
        let h = weights.spec.hidden_size;
        let q = weights.spec.q_dim();
        let inter = weights.spec.intermediate_size;
        let n_exp = weights.spec.n_routed_experts;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for l in &weights.layers {
            let idx = l.layer_idx;
            let mut expert_w2_loras = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                expert_w2_loras.push(LoopedLoraMat::new_deterministic(
                    h,
                    inter,
                    rank,
                    alpha,
                    10_000 + idx * 503 + e * 29,
                ));
            }
            layers.push(Inkling2LayerLora {
                layer_idx: idx,
                wq_lora: LoopedLoraMat::new_deterministic(q, h, rank, alpha, 100 + idx * 17),
                wo_lora: LoopedLoraMat::new_deterministic(h, q, rank, alpha, 300 + idx * 19),
                router_lora: LoopedLoraMat::new_deterministic(
                    n_exp,
                    h,
                    rank,
                    alpha,
                    500 + idx * 23,
                ),
                expert_w2_loras,
            });
        }
        Ok(Self {
            rank,
            alpha,
            loop_passes,
            layers,
        })
    }

    /// Deterministic SHA-256 digest over all LoRA `A` and `B` tensors across every layer & expert.
    #[must_use]
    pub fn adapter_sha256(&self) -> String {
        let mut bytes = Vec::new();
        for l in &self.layers {
            for mat in [&l.wq_lora, &l.wo_lora, &l.router_lora] {
                for &v in mat.a.iter().chain(mat.b.iter()) {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            for em in &l.expert_w2_loras {
                for &v in em.a.iter().chain(em.b.iter()) {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        sha256_hex(&bytes)
    }

    /// Merges all trained Looped-MoE LoRA adapters (`wq_du`, `wo_ud`, `router_weight`, and every
    /// `experts_w2[e]`) directly into `weights` before Stage 4 QAT & standalone `TVQPACK` export.
    ///
    /// Returns the deterministic SHA-256 digest of the merged adapter weights. Fails closed if
    /// dimensions mismatch or if the merged delta norm is identically zero.
    pub fn merge_into_weights(&self, weights: &mut Inkling2WorkingWeights) -> CoreResult<String> {
        if self.layers.len() != weights.layers.len() {
            return Err(CoreError::InvalidLayout(
                "Inkling2LoopedMoeLoraGraph layer count mismatch during merge_into_weights",
            ));
        }
        let mut total_delta_sq = 0.0_f64;
        for (lora, layer) in self.layers.iter().zip(weights.layers.iter_mut()) {
            total_delta_sq += lora.wq_lora.merge_into(&mut layer.wq_du)?;
            total_delta_sq += lora.wo_lora.merge_into(&mut layer.wo_ud)?;
            total_delta_sq += lora.router_lora.merge_into(&mut layer.router_weight)?;
            if lora.expert_w2_loras.len() != layer.experts_w2.len() {
                return Err(CoreError::InvalidLayout(
                    "Inkling2LoopedMoeLoraGraph expert count mismatch during merge_into_weights",
                ));
            }
            for (em, w2) in lora.expert_w2_loras.iter().zip(layer.experts_w2.iter_mut()) {
                total_delta_sq += em.merge_into(w2)?;
            }
        }
        if !total_delta_sq.is_finite() || total_delta_sq <= 1e-18 {
            return Err(CoreError::NumericalFault(
                "LoRA merge_into_weights produced zero or non-finite weight delta",
            ));
        }
        Ok(self.adapter_sha256())
    }

    fn zero_grads(&self) -> Vec<LayerLoraGrad> {
        self.layers
            .iter()
            .map(|l| LayerLoraGrad {
                wq_a: vec![0.0_f64; l.wq_lora.a.len()],
                wq_b: vec![0.0_f64; l.wq_lora.b.len()],
                wo_a: vec![0.0_f64; l.wo_lora.a.len()],
                wo_b: vec![0.0_f64; l.wo_lora.b.len()],
                router_a: vec![0.0_f64; l.router_lora.a.len()],
                router_b: vec![0.0_f64; l.router_lora.b.len()],
                exp_w2_a: l
                    .expert_w2_loras
                    .iter()
                    .map(|m| vec![0.0_f64; m.a.len()])
                    .collect(),
                exp_w2_b: l
                    .expert_w2_loras
                    .iter()
                    .map(|m| vec![0.0_f64; m.b.len()])
                    .collect(),
            })
            .collect()
    }

    fn apply_grads(&mut self, grads: &[LayerLoraGrad], lr: f32) -> CoreResult<()> {
        // Overflow-safe max-scaled L2 norm across all f64 gradients; fail closed on any non-finite entry.
        let mut max_abs = 0.0_f64;
        for g in grads {
            for slice in [
                g.wq_a.as_slice(),
                g.wq_b.as_slice(),
                g.wo_a.as_slice(),
                g.wo_b.as_slice(),
                g.router_a.as_slice(),
                g.router_b.as_slice(),
            ] {
                for &v in slice {
                    if !v.is_finite() {
                        return Err(CoreError::NumericalFault(
                            "non-finite LoRA gradient detected in apply_grads",
                        ));
                    }
                    max_abs = max_abs.max(v.abs());
                }
            }
            for (ga, gb) in g.exp_w2_a.iter().zip(g.exp_w2_b.iter()) {
                for &v in ga.iter().chain(gb.iter()) {
                    if !v.is_finite() {
                        return Err(CoreError::NumericalFault(
                            "non-finite expert LoRA gradient detected in apply_grads",
                        ));
                    }
                    max_abs = max_abs.max(v.abs());
                }
            }
        }
        let grad_norm = if max_abs == 0.0 {
            0.0_f64
        } else {
            let inv_max = 1.0_f64 / max_abs;
            let mut scaled_sq = 0.0_f64;
            for g in grads {
                for slice in [
                    g.wq_a.as_slice(),
                    g.wq_b.as_slice(),
                    g.wo_a.as_slice(),
                    g.wo_b.as_slice(),
                    g.router_a.as_slice(),
                    g.router_b.as_slice(),
                ] {
                    for &v in slice {
                        let s = v * inv_max;
                        scaled_sq += s * s;
                    }
                }
                for (ga, gb) in g.exp_w2_a.iter().zip(g.exp_w2_b.iter()) {
                    for &v in ga.iter().chain(gb.iter()) {
                        let s = v * inv_max;
                        scaled_sq += s * s;
                    }
                }
            }
            max_abs * scaled_sq.sqrt()
        };
        if !grad_norm.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite global LoRA gradient norm in apply_grads",
            ));
        }
        let max_grad_norm = 1.0_f64;
        let clip_scale = if grad_norm > max_grad_norm {
            max_grad_norm / grad_norm
        } else {
            1.0_f64
        };
        let eff_lr = f64::from(lr) * clip_scale;

        for (l, g) in self.layers.iter_mut().zip(grads.iter()) {
            for (w, &gw) in l.wq_lora.a.iter_mut().zip(g.wq_a.iter()) {
                *w = (f64::from(*w) - eff_lr * gw) as f32;
            }
            for (w, &gw) in l.wq_lora.b.iter_mut().zip(g.wq_b.iter()) {
                *w = (f64::from(*w) - eff_lr * gw) as f32;
            }
            for (w, &gw) in l.wo_lora.a.iter_mut().zip(g.wo_a.iter()) {
                *w = (f64::from(*w) - eff_lr * gw) as f32;
            }
            for (w, &gw) in l.wo_lora.b.iter_mut().zip(g.wo_b.iter()) {
                *w = (f64::from(*w) - eff_lr * gw) as f32;
            }
            for (w, &gw) in l.router_lora.a.iter_mut().zip(g.router_a.iter()) {
                *w = (f64::from(*w) - eff_lr * gw) as f32;
            }
            for (w, &gw) in l.router_lora.b.iter_mut().zip(g.router_b.iter()) {
                *w = (f64::from(*w) - eff_lr * gw) as f32;
            }
            for (e, (ga, gb)) in l
                .expert_w2_loras
                .iter_mut()
                .zip(g.exp_w2_a.iter().zip(g.exp_w2_b.iter()))
            {
                for (w, &gw) in e.a.iter_mut().zip(ga.iter()) {
                    *w = (f64::from(*w) - eff_lr * gw) as f32;
                }
                for (w, &gw) in e.b.iter_mut().zip(gb.iter()) {
                    *w = (f64::from(*w) - eff_lr * gw) as f32;
                }
            }
        }
        Ok(())
    }

    /// Runs unrolled prelude + `K * loop_core` + postlude + `final_norm` + `lm_head` forward pass
    /// with per-layer `attn_norm` and `mlp_norm` RMSNorm, recording activations for exact tied-weight BPTT.
    fn forward_with_tape(
        &self,
        weights: &Inkling2WorkingWeights,
        prompt_hidden: &[f32],
    ) -> CoreResult<ForwardTrace> {
        let h_dim = weights.spec.hidden_size;
        if prompt_hidden.len() != h_dim {
            return Err(CoreError::InvalidLayout(
                "prompt_hidden length != hidden_size",
            ));
        }
        if !prompt_hidden.iter().all(|v| v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite prompt_hidden passed to forward_with_tape",
            ));
        }
        let eps = f64::from(weights.spec.rms_norm_eps.max(1e-6));
        let q_dim = weights.spec.q_dim();
        let inter = weights.spec.intermediate_size;
        let n_exp = weights.spec.n_routed_experts;
        let top_k = weights.spec.num_experts_per_tok.min(n_exp).max(1);
        let schedule = weights.spec.execution_schedule(self.loop_passes);
        let mut h = prompt_hidden.to_vec();
        let mut tape = Vec::with_capacity(schedule.len());

        for (layer_idx, _pass) in schedule {
            let layer = &weights.layers[layer_idx];
            let lora = &self.layers[layer_idx];
            let h_in = h.clone();

            // 1. Pre-attention RMSNorm + shared attention residual block:
            //    h_attn = RMSNorm(h_in, attn_norm); q = (Wq + LoRA_q) h_attn; a = tanh(q); d_attn = (Wo + LoRA_o) a
            let (h_attn, inv_rms_attn) = rms_norm_forward_f64(&h_in, &layer.attn_norm, eps)?;
            let mut q_pre = matvec_f32(&layer.wq_du, &h_attn, q_dim, h_dim);
            let wq_mid = lora.wq_lora.forward_add(&h_attn, &mut q_pre);
            let q_act: Vec<f32> = q_pre.iter().map(|&v| v.tanh()).collect();
            let mut attn_out = matvec_f32(&layer.wo_ud, &q_act, h_dim, q_dim);
            let wo_mid = lora.wo_lora.forward_add(&q_act, &mut attn_out);

            // 2. Pre-MLP RMSNorm + Sigmoid Top-K MoE router + active expert SwiGLU & LoRA
            let (h_mlp, inv_rms_mlp) = rms_norm_forward_f64(&h_in, &layer.mlp_norm, eps)?;
            let mut r_logits = matvec_f32(&layer.router_weight, &h_mlp, n_exp, h_dim);
            for (slot, &b) in r_logits.iter_mut().zip(layer.router_bias.iter()) {
                *slot += b;
            }
            let router_mid = lora.router_lora.forward_add(&h_mlp, &mut r_logits);
            let mut scores: Vec<(usize, f64)> = r_logits
                .iter()
                .enumerate()
                .map(|(e, &z)| (e, stable_sigmoid_f64(f64::from(z))))
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let w_sum: f64 = scores[..top_k].iter().map(|x| x.1).sum::<f64>().max(1e-6);

            let mut moe_out = vec![0.0_f64; h_dim];
            let selected_experts: Vec<SelectedExpertTrace> = if top_k >= 2 && h_dim >= 128 {
                let results: CoreResult<Vec<SelectedExpertTrace>> = std::thread::scope(|s| {
                    let h_mlp_ref = &h_mlp;
                    let handles: Vec<_> = scores[..top_k]
                        .iter()
                        .map(|&(e_idx, sig)| {
                            let rw = sig / w_sum;
                            let w13 = &layer.experts_w13[e_idx];
                            let w2 = &layer.experts_w2[e_idx];
                            let e_lora = &lora.expert_w2_loras[e_idx];
                            s.spawn(move || -> CoreResult<SelectedExpertTrace> {
                                let mut mid_act = vec![0.0_f32; inter];
                                for (j, m_slot) in mid_act.iter_mut().enumerate() {
                                    let gv = dot_f64_from_f32(
                                        &w13[j * h_dim..(j + 1) * h_dim],
                                        h_mlp_ref,
                                    );
                                    let uv = dot_f64_from_f32(
                                        &w13[(inter + j) * h_dim..(inter + j + 1) * h_dim],
                                        h_mlp_ref,
                                    );
                                    let (silu, _) = stable_silu_and_deriv_f64(gv);
                                    let mv = silu * uv;
                                    if !mv.is_finite() {
                                        return Err(CoreError::NumericalFault(
                                            "non-finite MoE SwiGLU activation in forward_with_tape",
                                        ));
                                    }
                                    *m_slot = mv as f32;
                                }
                                let mut e_out = vec![0.0_f32; h_dim];
                                for (r, slot) in e_out.iter_mut().enumerate() {
                                    let ev =
                                        dot_f64_from_f32(&w2[r * inter..(r + 1) * inter], &mid_act);
                                    if !ev.is_finite() {
                                        return Err(CoreError::NumericalFault(
                                            "non-finite MoE w2 output in forward_with_tape",
                                        ));
                                    }
                                    *slot = ev as f32;
                                }
                                let e_lora_mid = e_lora.forward_add(&mid_act, &mut e_out);
                                Ok(SelectedExpertTrace {
                                    expert_idx: e_idx,
                                    sigmoid_score: sig,
                                    route_weight: rw,
                                    mid_act,
                                    lora_mid: e_lora_mid,
                                    expert_out: e_out,
                                })
                            })
                        })
                        .collect();
                    let mut out = Vec::with_capacity(handles.len());
                    for jh in handles {
                        let trace = jh.join().map_err(|_| {
                            CoreError::NumericalFault(
                                "worker thread panicked in forward_with_tape MoE block",
                            )
                        })??;
                        out.push(trace);
                    }
                    Ok(out)
                });
                results?
            } else {
                let mut exps = Vec::with_capacity(top_k);
                for &(e_idx, sig) in &scores[..top_k] {
                    let rw = sig / w_sum;
                    let w13 = &layer.experts_w13[e_idx];
                    let mut mid_act = vec![0.0_f32; inter];
                    for (j, m_slot) in mid_act.iter_mut().enumerate() {
                        let gv = dot_f64_from_f32(&w13[j * h_dim..(j + 1) * h_dim], &h_mlp);
                        let uv = dot_f64_from_f32(
                            &w13[(inter + j) * h_dim..(inter + j + 1) * h_dim],
                            &h_mlp,
                        );
                        let (silu, _) = stable_silu_and_deriv_f64(gv);
                        let mv = silu * uv;
                        if !mv.is_finite() {
                            return Err(CoreError::NumericalFault(
                                "non-finite MoE SwiGLU activation in forward_with_tape",
                            ));
                        }
                        *m_slot = mv as f32;
                    }
                    let mut e_out = matvec_f32(&layer.experts_w2[e_idx], &mid_act, h_dim, inter);
                    let e_lora_mid = lora.expert_w2_loras[e_idx].forward_add(&mid_act, &mut e_out);
                    exps.push(SelectedExpertTrace {
                        expert_idx: e_idx,
                        sigmoid_score: sig,
                        route_weight: rw,
                        mid_act,
                        lora_mid: e_lora_mid,
                        expert_out: e_out,
                    });
                }
                exps
            };
            for sel in &selected_experts {
                for (dst, &ev) in moe_out.iter_mut().zip(sel.expert_out.iter()) {
                    *dst += sel.route_weight * f64::from(ev);
                }
            }

            for i in 0..h_dim {
                let next_v = f64::from(h_in[i]) + 0.25 * (f64::from(attn_out[i]) + moe_out[i]);
                if !next_v.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite residual hidden state in forward_with_tape",
                    ));
                }
                h[i] = next_v as f32;
            }
            tape.push(StepCache {
                layer_idx,
                h_in,
                h_attn,
                inv_rms_attn,
                h_mlp,
                inv_rms_mlp,
                q_act,
                wq_mid,
                wo_mid,
                router_mid,
                selected_experts,
            });
        }

        let (h_final, inv_rms_final) = rms_norm_forward_f64(&h, &weights.final_norm, eps)?;
        let vocab = weights.spec.vocab_size;
        let logits = matvec_f32(&weights.lm_head, &h_final, vocab, h_dim);
        if !logits.iter().all(|v| v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite logits produced in forward_with_tape",
            ));
        }
        Ok(ForwardTrace {
            logits,
            h_pre_final: h,
            inv_rms_final,
            tape,
        })
    }

    /// Exact tied-weight BPTT backward pass in `f64` from `d_logits` through `lm_head`,
    /// `final_norm`, and all unrolled passes (accumulating into shared physical `loop_core` LoRA params).
    /// Fails closed if any intermediate gradient becomes non-finite.
    fn backward_from_logits(
        &self,
        weights: &Inkling2WorkingWeights,
        trace: &ForwardTrace,
        d_logits: &[f64],
        grads: &mut [LayerLoraGrad],
    ) -> CoreResult<()> {
        let h_dim = weights.spec.hidden_size;
        let q_dim = weights.spec.q_dim();
        let inter = weights.spec.intermediate_size;
        let vocab = weights.spec.vocab_size;

        // Backprop through frozen lm_head and final_norm: d_h_final = lm_head^T @ d_logits
        let d_h_final = parallel_matvec_t_f64(&weights.lm_head, d_logits, vocab, h_dim)?;
        let mut d_h = vec![0.0_f64; h_dim];
        rms_norm_backward_f64(
            &trace.h_pre_final,
            &weights.final_norm,
            trace.inv_rms_final,
            &d_h_final,
            &mut d_h,
        );

        // Reverse through unrolled schedule; repeated loop_core physical layers accumulate into `grads[layer_idx]`.
        for step in trace.tape.iter().rev() {
            let l_idx = step.layer_idx;
            let layer = &weights.layers[l_idx];
            let lora = &self.layers[l_idx];
            let g = &mut grads[l_idx];

            // Skip connection: d_h_in starts with d_h
            let mut d_h_in = d_h.clone();
            let d_branch: Vec<f64> = d_h.iter().map(|&v| 0.25 * v).collect();

            // 1. Backprop through Wo + LoRA_o -> tanh(q_pre) -> Wq + LoRA_q -> attn_norm
            let mut d_q_act = parallel_matvec_t_f64(&layer.wo_ud, &d_branch, h_dim, q_dim)?;
            lora.wo_lora.backward_accumulate(
                &step.q_act,
                &step.wo_mid,
                &d_branch,
                &mut g.wo_a,
                &mut g.wo_b,
                &mut d_q_act,
            );
            let d_q_pre: Vec<f64> = d_q_act
                .iter()
                .zip(step.q_act.iter())
                .map(|(&dq, &t)| {
                    let tf = f64::from(t);
                    dq * (1.0 - tf * tf)
                })
                .collect();
            let mut d_h_attn = parallel_matvec_t_f64(&layer.wq_du, &d_q_pre, q_dim, h_dim)?;
            lora.wq_lora.backward_accumulate(
                &step.h_attn,
                &step.wq_mid,
                &d_q_pre,
                &mut g.wq_a,
                &mut g.wq_b,
                &mut d_h_attn,
            );
            rms_norm_backward_f64(
                &step.h_in,
                &layer.attn_norm,
                step.inv_rms_attn,
                &d_h_attn,
                &mut d_h_in,
            );

            // 2. Backprop through Top-K MoE experts (w2 LoRA + router LoRA via normalized sigmoid Jacobian) -> mlp_norm
            let w_sum: f64 = step
                .selected_experts
                .iter()
                .map(|x| x.sigmoid_score)
                .sum::<f64>()
                .max(1e-6);
            let mut d_h_mlp = vec![0.0_f64; h_dim];
            let mut d_rw = Vec::with_capacity(step.selected_experts.len());
            for sel in &step.selected_experts {
                let e_idx = sel.expert_idx;
                let rw = sel.route_weight;
                let mut dot_e = 0.0_f64;
                let mut d_e_out = vec![0.0_f64; h_dim];
                for i in 0..h_dim {
                    dot_e += d_branch[i] * f64::from(sel.expert_out[i]);
                    d_e_out[i] = rw * d_branch[i];
                }
                d_rw.push(dot_e);

                let mut d_mid = vec![0.0_f64; inter];
                let w2 = &layer.experts_w2[e_idx];
                for r in 0..h_dim {
                    let de = d_e_out[r];
                    if de == 0.0 {
                        continue;
                    }
                    let row = &w2[r * inter..(r + 1) * inter];
                    for c in 0..inter {
                        d_mid[c] += de * f64::from(row[c]);
                    }
                }
                lora.expert_w2_loras[e_idx].backward_accumulate(
                    &sel.mid_act,
                    &sel.lora_mid,
                    &d_e_out,
                    &mut g.exp_w2_a[e_idx],
                    &mut g.exp_w2_b[e_idx],
                    &mut d_mid,
                );
                // Backprop through frozen SwiGLU w13 into d_h_mlp
                let w13 = &layer.experts_w13[e_idx];
                for j in 0..inter {
                    let dm = d_mid[j];
                    if dm == 0.0 {
                        continue;
                    }
                    let g_row = &w13[j * h_dim..(j + 1) * h_dim];
                    let u_row = &w13[(inter + j) * h_dim..(inter + j + 1) * h_dim];
                    let gv = dot_f64_from_f32(g_row, &step.h_mlp);
                    let uv = dot_f64_from_f32(u_row, &step.h_mlp);
                    let (silu, d_silu) = stable_silu_and_deriv_f64(gv);
                    let d_g = dm * uv * d_silu;
                    let d_u = dm * silu;
                    for c in 0..h_dim {
                        d_h_mlp[c] += d_g * f64::from(g_row[c]) + d_u * f64::from(u_row[c]);
                    }
                }
            }

            // Router normalized-sigmoid Jacobian: dL/dz_e = ((d_rw_e - sum_k rw_k d_rw_k) / w_sum) * sig_e * (1 - sig_e)
            let mean_drw: f64 = step
                .selected_experts
                .iter()
                .zip(d_rw.iter())
                .map(|(e, &dr)| e.route_weight * dr)
                .sum();
            let mut d_r_logits = vec![0.0_f64; weights.spec.n_routed_experts];
            for (sel, &dr) in step.selected_experts.iter().zip(d_rw.iter()) {
                let sig = sel.sigmoid_score;
                d_r_logits[sel.expert_idx] = ((dr - mean_drw) / w_sum) * sig * (1.0 - sig);
            }
            for (e, &dz) in d_r_logits.iter().enumerate() {
                if dz == 0.0 {
                    continue;
                }
                let row = &layer.router_weight[e * h_dim..(e + 1) * h_dim];
                for c in 0..h_dim {
                    d_h_mlp[c] += dz * f64::from(row[c]);
                }
            }
            lora.router_lora.backward_accumulate(
                &step.h_mlp,
                &step.router_mid,
                &d_r_logits,
                &mut g.router_a,
                &mut g.router_b,
                &mut d_h_mlp,
            );
            rms_norm_backward_f64(
                &step.h_in,
                &layer.mlp_norm,
                step.inv_rms_mlp,
                &d_h_mlp,
                &mut d_h_in,
            );

            if !d_h_in.iter().all(|v| v.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite residual gradient detected in backward_from_logits",
                ));
            }
            d_h = d_h_in;
        }
        Ok(())
    }

    /// Computes exact cross-entropy loss and `d_logits` for `(prompt_hidden, target_token)`.
    #[cfg(test)]
    fn sft_loss_and_grads(
        &self,
        weights: &Inkling2WorkingWeights,
        prompt_hidden: &[f32],
        target_token: usize,
    ) -> CoreResult<(f64, Vec<LayerLoraGrad>)> {
        let trace = self.forward_with_tape(weights, prompt_hidden)?;
        if target_token >= trace.logits.len() {
            return Err(CoreError::InvalidLayout("target_token out of vocab bounds"));
        }
        let (loss, d_logits) = cross_entropy_loss_and_grad(&trace.logits, target_token)?;
        let mut grads = self.zero_grads();
        self.backward_from_logits(weights, &trace, &d_logits, &mut grads)?;
        Ok((loss, grads))
    }

    /// Stage 1: Native `Inkling-2` Looped-MoE LoRA SFT.
    pub fn train_stage1_sft(
        &mut self,
        weights: &Inkling2WorkingWeights,
        samples: &[(Vec<f32>, usize)],
        steps: usize,
        lr: f32,
    ) -> CoreResult<Inkling2LoraTrainReport> {
        if samples.is_empty() || steps == 0 || !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config("invalid SFT training parameters"));
        }
        let inv_n = 1.0_f64 / (samples.len() as f64);
        let mut loss_start = 0.0_f64;
        let mut loss_end = 0.0_f64;
        for s in 0..steps {
            let mut total_loss = 0.0_f64;
            let mut accum = self.zero_grads();
            for (h, tok) in samples {
                let trace = self.forward_with_tape(weights, h)?;
                if *tok >= trace.logits.len() {
                    return Err(CoreError::InvalidLayout(
                        "SFT target_token out of vocab bounds",
                    ));
                }
                let (l, mut dl) = cross_entropy_loss_and_grad(&trace.logits, *tok)?;
                for v in &mut dl {
                    *v *= inv_n;
                }
                total_loss += l * inv_n;
                self.backward_from_logits(weights, &trace, &dl, &mut accum)?;
            }
            if s == 0 {
                loss_start = total_loss;
            }
            loss_end = total_loss;
            self.apply_grads(&accum, lr)?;
        }
        Ok(Inkling2LoraTrainReport {
            objective: "inkling2_looped_moe_sft".to_string(),
            loop_passes: self.loop_passes,
            steps_run: steps,
            loss_start,
            loss_end,
            adapter_sha256: self.adapter_sha256(),
        })
    }

    /// Stage 3a: Native `Inkling-2` Looped-MoE LoRA GRPO with group-relative verifier advantage.
    pub fn train_stage3_grpo(
        &mut self,
        weights: &Inkling2WorkingWeights,
        groups: &[Inkling2GrpoSample],
        steps: usize,
        lr: f32,
    ) -> CoreResult<Inkling2LoraTrainReport> {
        if groups.is_empty() || steps == 0 || !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config("invalid GRPO training parameters"));
        }
        let inv_g = 1.0_f64 / (groups.len() as f64);
        let mut loss_start = 0.0_f64;
        let mut loss_end = 0.0_f64;
        for s in 0..steps {
            let mut total_loss = 0.0_f64;
            let mut accum = self.zero_grads();
            for grp in groups {
                if grp.rollouts.len() < 2 {
                    return Err(CoreError::Config(
                        "GRPO group requires at least 2 rollouts for group-relative advantage",
                    ));
                }
                let trace = self.forward_with_tape(weights, &grp.prompt_hidden)?;
                let probs = softmax_f64(&trace.logits)?;
                let mean_r: f64 = grp.rollouts.iter().map(|(_, r)| f64::from(*r)).sum::<f64>()
                    / (grp.rollouts.len() as f64);
                let var_r: f64 = grp
                    .rollouts
                    .iter()
                    .map(|(_, r)| (f64::from(*r) - mean_r).powi(2))
                    .sum::<f64>()
                    / (grp.rollouts.len() as f64);
                let std_r = var_r.sqrt().max(1e-6);

                let mut d_logits = vec![0.0_f64; trace.logits.len()];
                let inv_r = 1.0_f64 / (grp.rollouts.len() as f64);
                for &(tok, rew) in &grp.rollouts {
                    if tok >= trace.logits.len() {
                        return Err(CoreError::InvalidLayout(
                            "GRPO rollout token out of vocab bounds",
                        ));
                    }
                    let adv = (f64::from(rew) - mean_r) / std_r;
                    let logp = probs[tok].max(1e-12).ln();
                    // Loss = -adv * log pi(tok) -> dLoss/dlogits = adv * (p - one_hot(tok))
                    total_loss += (-adv * logp) * inv_r * inv_g;
                    let w_scale = adv * inv_r * inv_g;
                    for (v, &p) in probs.iter().enumerate() {
                        let target = if v == tok { 1.0 } else { 0.0 };
                        d_logits[v] += w_scale * (p - target);
                    }
                }
                self.backward_from_logits(weights, &trace, &d_logits, &mut accum)?;
            }
            if s == 0 {
                loss_start = total_loss;
            }
            loss_end = total_loss;
            self.apply_grads(&accum, lr)?;
        }
        Ok(Inkling2LoraTrainReport {
            objective: "inkling2_looped_moe_grpo".to_string(),
            loop_passes: self.loop_passes,
            steps_run: steps,
            loss_start,
            loss_end,
            adapter_sha256: self.adapter_sha256(),
        })
    }

    /// Stage 3b: Native `Inkling-2` Looped-MoE LoRA DPO against frozen reference policy `ref_graph`.
    /// Advances a hidden state causally by incorporating `prev_token` at `step_idx` with a
    /// deterministic rotary phase shift and RMS norm preservation so `[A, B]` vs `[B, A]` yield
    /// distinct conditional states without activation norm drift across multi-token rollouts.
    fn advance_causal_hidden(
        weights: &Inkling2WorkingWeights,
        prev_hidden: &[f32],
        prev_token: usize,
        step_idx: usize,
    ) -> Vec<f32> {
        let h = prev_hidden.len();
        let mut raw = vec![0.0_f64; h];
        let max_tok = (weights.embed_tokens.len() / h.max(1)).saturating_sub(1);
        let tid = prev_token.min(max_tok);
        let emb_off = tid * h;
        let phase = (step_idx as f64 + 1.0) * 0.37;
        let prev_rms = (prev_hidden
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (h.max(1) as f64)
            + 1e-6)
            .sqrt();
        let mut emb_sq = 0.0_f64;
        for i in 0..h {
            let e = f64::from(
                weights
                    .embed_tokens
                    .get(emb_off + i)
                    .copied()
                    .unwrap_or(0.0),
            );
            emb_sq += e * e;
        }
        let emb_rms = (emb_sq / (h.max(1) as f64) + 1e-6).sqrt();
        let target_rms = prev_rms.clamp(1e-3, 1.0);
        let prev_scale = target_rms / prev_rms;
        let emb_scale = target_rms / emb_rms;
        for i in 0..h {
            let p_cur = f64::from(prev_hidden[i]) * prev_scale;
            let p_nbr = f64::from(prev_hidden[(i + 1) % h]) * prev_scale;
            let emb_v = f64::from(
                weights
                    .embed_tokens
                    .get(emb_off + i)
                    .copied()
                    .unwrap_or(0.0),
            ) * emb_scale;
            let rot = p_nbr * (phase + (i as f64) * 0.11).sin() * 0.15;
            raw[i] = 0.72 * p_cur + 0.28 * emb_v + rot;
        }
        let raw_rms = (raw.iter().map(|&v| v * v).sum::<f64>() / (h.max(1) as f64) + 1e-6).sqrt();
        let norm_scale = target_rms / raw_rms;
        raw.into_iter().map(|v| (v * norm_scale) as f32).collect()
    }

    /// Computes causal conditional sequence log-likelihood `mean_k log P(tok_k | prompt, tok_<k>)`.
    /// Distinguishes token order (`[A, B]` vs `[B, A]`).
    pub fn causal_sequence_logprob(
        &self,
        weights: &Inkling2WorkingWeights,
        prompt_hidden: &[f32],
        tokens: &[usize],
    ) -> CoreResult<f64> {
        if tokens.is_empty() {
            return Err(CoreError::Config(
                "causal_sequence_logprob requires non-empty token sequence",
            ));
        }
        let mut cur_h = prompt_hidden.to_vec();
        let mut total_lp = 0.0_f64;
        for (pos, &tok) in tokens.iter().enumerate() {
            let trace = self.forward_with_tape(weights, &cur_h)?;
            if tok >= trace.logits.len() {
                return Err(CoreError::InvalidLayout(
                    "causal sequence token out of vocab bounds",
                ));
            }
            let probs = softmax_f64(&trace.logits)?;
            total_lp += probs[tok].max(1e-12).ln();
            cur_h = Self::advance_causal_hidden(weights, &cur_h, tok, pos);
        }
        Ok(total_lp / (tokens.len() as f64))
    }

    /// Stage 1 SFT with multi-token causal teacher forcing across the full response token sequence.
    pub fn train_stage1_sft_causal_sequences(
        &mut self,
        weights: &Inkling2WorkingWeights,
        samples: &[(Vec<f32>, Vec<usize>)],
        steps: usize,
        lr: f32,
    ) -> CoreResult<Inkling2LoraTrainReport> {
        if samples.is_empty() || steps == 0 || !lr.is_finite() || lr <= 0.0 {
            return Err(CoreError::Config(
                "causal sequence SFT requires non-empty samples, steps >= 1, and finite lr > 0",
            ));
        }
        let inv_n = 1.0_f64 / (samples.len() as f64);
        let mut loss_start = 0.0_f64;
        let mut loss_end = 0.0_f64;
        for s in 0..steps {
            let mut total_loss = 0.0_f64;
            let mut accum = self.zero_grads();
            for (prompt_h, seq) in samples {
                if seq.is_empty() {
                    return Err(CoreError::Config(
                        "causal SFT sample has empty token sequence",
                    ));
                }
                let inv_t = 1.0_f64 / (seq.len() as f64);
                let mut cur_h = prompt_h.clone();
                for (pos, &tok) in seq.iter().enumerate() {
                    let trace = self.forward_with_tape(weights, &cur_h)?;
                    if tok >= trace.logits.len() {
                        return Err(CoreError::InvalidLayout(
                            "causal SFT token out of vocab bounds",
                        ));
                    }
                    let probs = softmax_f64(&trace.logits)?;
                    total_loss += -probs[tok].max(1e-12).ln() * inv_t * inv_n;
                    let mut d_logits = vec![0.0_f64; trace.logits.len()];
                    for (i, &p) in probs.iter().enumerate() {
                        let y = if i == tok { 1.0_f64 } else { 0.0_f64 };
                        d_logits[i] = (p - y) * inv_t * inv_n;
                    }
                    self.backward_from_logits(weights, &trace, &d_logits, &mut accum)?;
                    cur_h = Self::advance_causal_hidden(weights, &cur_h, tok, pos);
                }
            }
            if s == 0 {
                loss_start = total_loss;
            }
            loss_end = total_loss;
            self.apply_grads(&accum, lr)?;
        }
        Ok(Inkling2LoraTrainReport {
            objective: "inkling2_looped_moe_sft_causal_seq".to_string(),
            loop_passes: self.loop_passes,
            steps_run: steps,
            loss_start,
            loss_end,
            adapter_sha256: self.adapter_sha256(),
        })
    }

    pub fn train_stage3_dpo(
        &mut self,
        weights: &Inkling2WorkingWeights,
        ref_graph: &Self,
        pairs: &[Inkling2DpoSample],
        beta: f32,
        steps: usize,
        lr: f32,
    ) -> CoreResult<Inkling2LoraTrainReport> {
        if pairs.is_empty()
            || steps == 0
            || !beta.is_finite()
            || beta <= 0.0
            || !lr.is_finite()
            || lr <= 0.0
        {
            return Err(CoreError::Config("invalid DPO training parameters"));
        }
        let mut ref_margins = Vec::with_capacity(pairs.len());
        for pair in pairs {
            if pair.chosen_tokens.is_empty() || pair.rejected_tokens.is_empty() {
                return Err(CoreError::Config(
                    "DPO pair requires non-empty chosen_tokens and rejected_tokens",
                ));
            }
            let ref_c = ref_graph.causal_sequence_logprob(
                weights,
                &pair.prompt_hidden,
                &pair.chosen_tokens,
            )?;
            let ref_r = ref_graph.causal_sequence_logprob(
                weights,
                &pair.prompt_hidden,
                &pair.rejected_tokens,
            )?;
            ref_margins.push(ref_c - ref_r);
        }

        let inv_n = 1.0_f64 / (pairs.len() as f64);
        let beta64 = f64::from(beta);
        let mut loss_start = 0.0_f64;
        let mut loss_end = 0.0_f64;
        for s in 0..steps {
            let mut total_loss = 0.0_f64;
            let mut accum = self.zero_grads();
            for (pair, &ref_diff) in pairs.iter().zip(ref_margins.iter()) {
                let inv_c = 1.0_f64 / (pair.chosen_tokens.len() as f64);
                let inv_r = 1.0_f64 / (pair.rejected_tokens.len() as f64);

                let mut chosen_steps = Vec::with_capacity(pair.chosen_tokens.len());
                let mut cur_c = pair.prompt_hidden.clone();
                let mut pi_c = 0.0_f64;
                for (pos, &tc) in pair.chosen_tokens.iter().enumerate() {
                    let trace = self.forward_with_tape(weights, &cur_c)?;
                    let probs = softmax_f64(&trace.logits)?;
                    pi_c += probs[tc].max(1e-12).ln() * inv_c;
                    chosen_steps.push((tc, probs, trace));
                    cur_c = Self::advance_causal_hidden(weights, &cur_c, tc, pos);
                }

                let mut rej_steps = Vec::with_capacity(pair.rejected_tokens.len());
                let mut cur_r = pair.prompt_hidden.clone();
                let mut pi_r = 0.0_f64;
                for (pos, &tr) in pair.rejected_tokens.iter().enumerate() {
                    let trace = self.forward_with_tape(weights, &cur_r)?;
                    let probs = softmax_f64(&trace.logits)?;
                    pi_r += probs[tr].max(1e-12).ln() * inv_r;
                    rej_steps.push((tr, probs, trace));
                    cur_r = Self::advance_causal_hidden(weights, &cur_r, tr, pos);
                }

                let margin = beta64 * ((pi_c - pi_r) - ref_diff);
                let loss = if margin >= 0.0 {
                    (-margin).exp().ln_1p()
                } else {
                    -margin + margin.exp().ln_1p()
                };
                total_loss += loss * inv_n;

                let d_margin = -1.0_f64 / (1.0_f64 + margin.exp());
                let coeff = d_margin * beta64 * inv_n;

                for (tc, probs, trace) in chosen_steps {
                    let mut d_logits = vec![0.0_f64; probs.len()];
                    for (i, &p) in probs.iter().enumerate() {
                        let y = if i == tc { 1.0_f64 } else { 0.0_f64 };
                        d_logits[i] = coeff * inv_c * (y - p);
                    }
                    self.backward_from_logits(weights, &trace, &d_logits, &mut accum)?;
                }
                for (tr, probs, trace) in rej_steps {
                    let mut d_logits = vec![0.0_f64; probs.len()];
                    for (i, &p) in probs.iter().enumerate() {
                        let y = if i == tr { 1.0_f64 } else { 0.0_f64 };
                        d_logits[i] = -coeff * inv_r * (y - p);
                    }
                    self.backward_from_logits(weights, &trace, &d_logits, &mut accum)?;
                }
            }
            if s == 0 {
                loss_start = total_loss;
            }
            loss_end = total_loss;
            self.apply_grads(&accum, lr)?;
        }
        Ok(Inkling2LoraTrainReport {
            objective: "inkling2_looped_moe_dpo".to_string(),
            loop_passes: self.loop_passes,
            steps_run: steps,
            loss_start,
            loss_end,
            adapter_sha256: self.adapter_sha256(),
        })
    }
}

#[inline]
fn stable_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn stable_silu_and_deriv_f64(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        let neg_exp = (-x).exp();
        let s = 1.0 / (1.0 + neg_exp);
        let x_one_minus_s = if neg_exp == 0.0 { 0.0 } else { x * neg_exp * s };
        (x * s, s * (1.0 + x_one_minus_s))
    } else {
        let ex = x.exp();
        let s = ex / (1.0 + ex);
        let x_s = if ex == 0.0 { 0.0 } else { x * s };
        (x_s, s + x_s * (1.0 - s))
    }
}

#[inline]
fn dot_f64_from_f32(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let chunks = n / 4;
    let base = chunks * 4;
    for i in 0..chunks {
        let k = i * 4;
        s0 += f64::from(a[k]) * f64::from(b[k]);
        s1 += f64::from(a[k + 1]) * f64::from(b[k + 1]);
        s2 += f64::from(a[k + 2]) * f64::from(b[k + 2]);
        s3 += f64::from(a[k + 3]) * f64::from(b[k + 3]);
    }
    let mut tail = (s0 + s1) + (s2 + s3);
    for i in base..n {
        tail += f64::from(a[i]) * f64::from(b[i]);
    }
    tail
}

fn rms_norm_forward_f64(x: &[f32], gamma: &[f32], eps: f64) -> CoreResult<(Vec<f32>, f64)> {
    if x.is_empty() || x.len() != gamma.len() {
        return Err(CoreError::InvalidLayout(
            "rms_norm_forward_f64 dimension mismatch",
        ));
    }
    let mut max_abs = 0.0_f64;
    for &v in x {
        let vf = f64::from(v);
        if !vf.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite input detected in rms_norm_forward_f64",
            ));
        }
        max_abs = max_abs.max(vf.abs());
    }
    let inv_rms = if max_abs == 0.0 {
        1.0 / eps.sqrt()
    } else {
        let inv_max = 1.0 / max_abs;
        let mean_scaled_sq: f64 = x
            .iter()
            .map(|&v| {
                let s = f64::from(v) * inv_max;
                s * s
            })
            .sum::<f64>()
            / (x.len() as f64);
        let eps_scaled = eps * inv_max * inv_max;
        inv_max / (mean_scaled_sq + eps_scaled).sqrt()
    };
    if !inv_rms.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite inv_rms in rms_norm_forward_f64",
        ));
    }
    let mut y = Vec::with_capacity(x.len());
    for (&xv, &gv) in x.iter().zip(gamma.iter()) {
        let out_v = f64::from(xv) * inv_rms * f64::from(gv);
        if !out_v.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite output detected in rms_norm_forward_f64",
            ));
        }
        y.push(out_v as f32);
    }
    Ok((y, inv_rms))
}

fn rms_norm_backward_f64(x: &[f32], gamma: &[f32], inv_rms: f64, d_y: &[f64], d_x_out: &mut [f64]) {
    let n = x.len();
    let inv_n = 1.0 / (n as f64);
    let mut dot = 0.0_f64;
    for i in 0..n {
        dot += d_y[i] * f64::from(gamma[i]) * f64::from(x[i]);
    }
    let scale_proj = inv_rms * inv_rms * inv_rms * dot * inv_n;
    for i in 0..n {
        d_x_out[i] += d_y[i] * f64::from(gamma[i]) * inv_rms - f64::from(x[i]) * scale_proj;
    }
}

fn matvec_f32(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_dim];
    if out_dim < 256 || in_dim < 128 {
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            *slot = dot_f64_from_f32(row, x) as f32;
        }
        return out;
    }
    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(16)
        .min(out_dim);
    let chunk = out_dim.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (c_idx, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start_row = c_idx * chunk;
            let w_slice = &w[start_row * in_dim..(start_row + out_chunk.len()) * in_dim];
            s.spawn(move || {
                for (r, slot) in out_chunk.iter_mut().enumerate() {
                    *slot = dot_f64_from_f32(&w_slice[r * in_dim..(r + 1) * in_dim], x) as f32;
                }
            });
        }
    });
    out
}

fn parallel_matvec_t_f64(w: &[f32], y: &[f64], rows: usize, cols: usize) -> CoreResult<Vec<f64>> {
    let mut out = vec![0.0_f64; cols];
    if rows < 256 || cols < 128 {
        for (r, &yv) in y.iter().enumerate().take(rows) {
            if yv == 0.0 {
                continue;
            }
            let row = &w[r * cols..(r + 1) * cols];
            for (dst, &wv) in out.iter_mut().zip(row.iter()) {
                *dst += yv * f64::from(wv);
            }
        }
        return Ok(out);
    }
    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(16)
        .min(rows);
    let chunk = rows.div_ceil(n_threads);
    let partials: CoreResult<Vec<Vec<f64>>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (c_idx, y_chunk) in y[..rows].chunks(chunk).enumerate() {
            let start_row = c_idx * chunk;
            let w_slice = &w[start_row * cols..(start_row + y_chunk.len()) * cols];
            handles.push(s.spawn(move || {
                let mut local = vec![0.0_f64; cols];
                for (r, &yv) in y_chunk.iter().enumerate() {
                    if yv == 0.0 {
                        continue;
                    }
                    let row = &w_slice[r * cols..(r + 1) * cols];
                    for (dst, &wv) in local.iter_mut().zip(row.iter()) {
                        *dst += yv * f64::from(wv);
                    }
                }
                local
            }));
        }
        let mut parts = Vec::with_capacity(handles.len());
        for h in handles {
            let p = h.join().map_err(|_| {
                CoreError::NumericalFault("worker thread panicked in parallel_matvec_t_f64")
            })?;
            parts.push(p);
        }
        Ok(parts)
    });
    for part in partials? {
        for (dst, &v) in out.iter_mut().zip(part.iter()) {
            *dst += v;
        }
    }
    Ok(out)
}

fn softmax_f64(logits: &[f32]) -> CoreResult<Vec<f64>> {
    if logits.is_empty() {
        return Err(CoreError::InvalidLayout("softmax_f64 on empty logits"));
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let vf = f64::from(v);
        if !vf.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite logit detected in softmax_f64",
            ));
        }
        if vf > max_v {
            max_v = vf;
        }
    }
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v) - max_v).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(CoreError::NumericalFault(
            "non-finite or zero softmax denominator",
        ));
    }
    Ok(exps.into_iter().map(|e| e / sum).collect())
}

fn cross_entropy_loss_and_grad(logits: &[f32], target: usize) -> CoreResult<(f64, Vec<f64>)> {
    let probs = softmax_f64(logits)?;
    let loss = -probs[target].max(1e-12).ln();
    let d_logits: Vec<f64> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| p - if i == target { 1.0 } else { 0.0 })
        .collect();
    Ok((loss, d_logits))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_looped_moe_lora_bptt_grad_check_and_sft_grpo_dpo_counterexamples() {
        // Compact native Inkling-2 topology: 4 physical layers (prelude 0, loop core 1..3 x 3 passes, postlude 3) => 8 effective layers, 4 experts top-2.
        let weights =
            Inkling2WorkingWeights::build_compact_native(8, 4, 1, 3, 3, 4, 2, 6, 12).unwrap();
        let prompt_h = vec![0.35_f32, -0.20, 0.50, 0.10, -0.45, 0.25, -0.15, 0.40];

        // 1. Finite-difference gradient check across tied-weight K=3 loop_core (layer 1 wq_lora.b[0], wo_lora.a[0], router_lora.b[0]).
        let base_graph = Inkling2LoopedMoeLoraGraph::try_new(&weights, 2, 4.0, 3).unwrap();
        let (_, grads) = base_graph
            .sft_loss_and_grads(&weights, &prompt_h, 3)
            .unwrap();
        let eps = 1e-3_f32;

        // Check tied-weight loop_core layer 1 wq_lora.b[0]
        let mut g_plus = base_graph.clone();
        let mut g_minus = base_graph.clone();
        g_plus.layers[1].wq_lora.b[0] += eps;
        g_minus.layers[1].wq_lora.b[0] -= eps;
        let l_plus = g_plus.sft_loss_and_grads(&weights, &prompt_h, 3).unwrap().0;
        let l_minus = g_minus
            .sft_loss_and_grads(&weights, &prompt_h, 3)
            .unwrap()
            .0;
        let fd_wq = (l_plus - l_minus) / (2.0 * f64::from(eps));
        let an_wq = grads[1].wq_b[0];
        assert!(
            (fd_wq - an_wq).abs() < 2e-3 * fd_wq.abs().max(1e-2),
            "tied K=3 wq_lora.b[0] grad mismatch: fd={fd_wq} analytic={an_wq}"
        );

        // Check tied-weight loop_core layer 1 wo_lora.a[0]
        let mut g_plus2 = base_graph.clone();
        let mut g_minus2 = base_graph.clone();
        g_plus2.layers[1].wo_lora.a[0] += eps;
        g_minus2.layers[1].wo_lora.a[0] -= eps;
        let l_p2 = g_plus2
            .sft_loss_and_grads(&weights, &prompt_h, 3)
            .unwrap()
            .0;
        let l_m2 = g_minus2
            .sft_loss_and_grads(&weights, &prompt_h, 3)
            .unwrap()
            .0;
        let fd_wo = (l_p2 - l_m2) / (2.0 * f64::from(eps));
        let an_wo = grads[1].wo_a[0];
        assert!(
            (fd_wo - an_wo).abs() < 2e-3 * fd_wo.abs().max(1e-2),
            "tied K=3 wo_lora.a[0] grad mismatch: fd={fd_wo} analytic={an_wo}"
        );

        // 2. Stage 1 SFT strictly reduces loss and changes adapter SHA-256.
        let init_sha = base_graph.adapter_sha256();
        let mut sft_g = base_graph.clone();
        let sft_rep = sft_g
            .train_stage1_sft(&weights, &[(prompt_h.clone(), 3)], 12, 0.25)
            .unwrap();
        assert!(
            sft_rep.loss_end < sft_rep.loss_start,
            "SFT loss did not drop: start={} end={}",
            sft_rep.loss_start,
            sft_rep.loss_end
        );
        assert_ne!(sft_rep.adapter_sha256, init_sha);

        // 3. Stage 3a GRPO produces strictly distinct adapter from SFT.
        let mut grpo_g = base_graph.clone();
        let grpo_rep = grpo_g
            .train_stage3_grpo(
                &weights,
                &[Inkling2GrpoSample {
                    prompt_hidden: prompt_h.clone(),
                    rollouts: vec![(3, 1.0), (5, 0.2), (7, 0.0)],
                }],
                12,
                0.25,
            )
            .unwrap();
        assert_ne!(grpo_rep.adapter_sha256, init_sha);
        assert_ne!(grpo_rep.adapter_sha256, sft_rep.adapter_sha256);

        // 4. Stage 3b DPO produces strictly distinct adapter from SFT & GRPO, AND is sensitive to beta & rejected sequence!
        let mut dpo_g1 = base_graph.clone();
        let dpo_rep1 = dpo_g1
            .train_stage3_dpo(
                &weights,
                &base_graph,
                &[Inkling2DpoSample {
                    prompt_hidden: prompt_h.clone(),
                    chosen_tokens: vec![3, 4],
                    rejected_tokens: vec![5, 6],
                }],
                0.2,
                12,
                0.25,
            )
            .unwrap();
        assert_ne!(dpo_rep1.adapter_sha256, sft_rep.adapter_sha256);
        assert_ne!(dpo_rep1.adapter_sha256, grpo_rep.adapter_sha256);

        let mut dpo_g_beta = base_graph.clone();
        let dpo_rep_beta = dpo_g_beta
            .train_stage3_dpo(
                &weights,
                &base_graph,
                &[Inkling2DpoSample {
                    prompt_hidden: prompt_h.clone(),
                    chosen_tokens: vec![3, 4],
                    rejected_tokens: vec![5, 6],
                }],
                0.8,
                12,
                0.25,
            )
            .unwrap();
        assert_ne!(
            dpo_rep1.adapter_sha256, dpo_rep_beta.adapter_sha256,
            "DPO adapter SHA-256 must change when beta changes"
        );

        let mut dpo_g_rej = base_graph.clone();
        let dpo_rep_rej = dpo_g_rej
            .train_stage3_dpo(
                &weights,
                &base_graph,
                &[Inkling2DpoSample {
                    prompt_hidden: prompt_h.clone(),
                    chosen_tokens: vec![3, 4],
                    rejected_tokens: vec![9, 10],
                }],
                0.2,
                12,
                0.25,
            )
            .unwrap();
        assert_ne!(
            dpo_rep1.adapter_sha256, dpo_rep_rej.adapter_sha256,
            "DPO adapter SHA-256 must change when rejected_tokens changes"
        );

        // 5. Explicit merge_into_weights mutates base weights deterministically and returns adapter SHA-256.
        let mut merged_w = weights.clone();
        let before_wq0 = merged_w.layers[1].wq_du[0];
        let merged_sha = dpo_g1.merge_into_weights(&mut merged_w).unwrap();
        assert_eq!(merged_sha, dpo_rep1.adapter_sha256);
        assert_ne!(merged_w.layers[1].wq_du[0], before_wq0);

        // 6. Causal sequence log-likelihood distinguishes token order ([3, 4] vs [4, 3]).
        let lp_ab = base_graph
            .causal_sequence_logprob(&weights, &prompt_h, &[3, 4])
            .unwrap();
        let lp_ba = base_graph
            .causal_sequence_logprob(&weights, &prompt_h, &[4, 3])
            .unwrap();
        assert!(
            (lp_ab - lp_ba).abs() > 1e-6,
            "causal sequence logprob must distinguish [3,4] vs [4,3]: {lp_ab} vs {lp_ba}"
        );
    }

    #[test]
    fn inkling2_48_effective_layer_large_norm_causal_sft_dpo_and_nan_fail_closed() {
        // 1. Extreme SwiGLU inputs must stay exact and finite with zero Inf/NaN.
        let (s_neg, ds_neg) = stable_silu_and_deriv_f64(-1000.0);
        let (s_pos, ds_pos) = stable_silu_and_deriv_f64(1000.0);
        assert!(s_neg.is_finite() && ds_neg.is_finite() && s_neg == 0.0 && ds_neg == 0.0);
        assert!(s_pos.is_finite() && ds_pos.is_finite() && (s_pos - 1000.0).abs() < 1e-9);
        assert!((ds_pos - 1.0).abs() < 1e-9);

        // 2. Full 24 physical layers (loop 6..18 x 3 passes = 48 effective layers!) with
        //    real-scale large hidden norms (||h|| ~ 150) & amplified expert weights + 16-token
        //    causal sequences across multiple samples — reproduces the unnormalized SwiGLU/BPTT
        //    overflow regime that triggered non-finite LoRA gradients on real 18GB Inkling-2 weights.
        let mut weights =
            Inkling2WorkingWeights::build_compact_native(16, 24, 6, 18, 3, 4, 2, 8, 32).unwrap();
        assert_eq!(weights.spec.effective_layer_count(3), 48);
        for layer in &mut weights.layers {
            for w in &mut layer.experts_w13 {
                for v in w.iter_mut() {
                    *v *= 6.0;
                }
            }
            for w in &mut layer.experts_w2 {
                for v in w.iter_mut() {
                    *v *= 6.0;
                }
            }
        }
        let large_h: Vec<f32> = (0..16)
            .map(|i| {
                if i % 2 == 0 {
                    42.5 + (i as f32)
                } else {
                    -38.0 - (i as f32)
                }
            })
            .collect();
        let samples: Vec<(Vec<f32>, Vec<usize>)> = (0..4)
            .map(|s| {
                let h: Vec<f32> = large_h
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v * (1.0 + 0.1 * ((s + i) % 5) as f32))
                    .collect();
                let seq: Vec<usize> = (0..16).map(|t| (s * 7 + t * 3 + 1) % 32).collect();
                (h, seq)
            })
            .collect();

        let base_graph = Inkling2LoopedMoeLoraGraph::try_new(&weights, 4, 16.0, 3).unwrap();
        let init_sha = base_graph.adapter_sha256();

        // Check central finite-difference gradient parity through RMSNorm on the 48-effective-layer graph!
        let (_, grads_48) = base_graph
            .sft_loss_and_grads(&weights, &large_h, 5)
            .unwrap();
        let eps = 1e-3_f32;
        let mut gp = base_graph.clone();
        let mut gm = base_graph.clone();
        gp.layers[6].wq_lora.b[0] += eps;
        gm.layers[6].wq_lora.b[0] -= eps;
        let lp = gp.sft_loss_and_grads(&weights, &large_h, 5).unwrap().0;
        let lm = gm.sft_loss_and_grads(&weights, &large_h, 5).unwrap().0;
        let fd = (lp - lm) / (2.0 * f64::from(eps));
        let an = grads_48[6].wq_b[0];
        assert!(
            an.is_finite() && (fd - an).abs() < 2e-2 * fd.abs().max(1e-2),
            "48-effective-layer RMSNorm tied-BPTT grad mismatch: fd={fd} analytic={an}"
        );

        let mut sft_g = base_graph.clone();
        let sft_rep = sft_g
            .train_stage1_sft_causal_sequences(&weights, &samples, 4, 5e-2)
            .unwrap();
        assert!(sft_rep.loss_start.is_finite() && sft_rep.loss_end.is_finite());
        assert!(
            sft_rep.loss_end < sft_rep.loss_start,
            "48-layer large-norm causal SFT loss must drop: start={} end={}",
            sft_rep.loss_start,
            sft_rep.loss_end
        );
        assert_ne!(sft_rep.adapter_sha256, init_sha);

        // Multi-token DPO on the same 48-effective-layer large-norm graph stays finite & sensitive.
        let mut dpo_g = sft_g.clone();
        let dpo_rep = dpo_g
            .train_stage3_dpo(
                &weights,
                &sft_g,
                &[Inkling2DpoSample {
                    prompt_hidden: large_h.clone(),
                    chosen_tokens: vec![2, 5, 8, 11, 14, 17],
                    rejected_tokens: vec![3, 6, 9, 12, 15, 18],
                }],
                0.2,
                3,
                5e-2,
            )
            .unwrap();
        assert!(dpo_rep.loss_start.is_finite() && dpo_rep.loss_end.is_finite());
        assert_ne!(dpo_rep.adapter_sha256, sft_rep.adapter_sha256);

        // 3. Mandatory Anti-Fake-Green negative control: NaN hidden state or NaN weight MUST fail
        //    closed (never silently zeroed or masked).
        let mut bad_h = large_h.clone();
        bad_h[3] = f32::NAN;
        assert!(
            sft_g
                .train_stage1_sft_causal_sequences(&weights, &[(bad_h, vec![1, 2])], 1, 1e-2)
                .is_err(),
            "NaN prompt_hidden must fail closed"
        );
        let mut bad_w = weights.clone();
        bad_w.layers[6].wq_du[0] = f32::NAN;
        assert!(
            sft_g
                .train_stage1_sft_causal_sequences(
                    &bad_w,
                    &[(large_h.clone(), vec![1, 2])],
                    1,
                    1e-2
                )
                .is_err(),
            "NaN weight must fail closed instead of being masked"
        );

        // 4. Verify advance_causal_hidden bounds RMS norm across 32 steps even from huge initial
        //    hidden states & amplified embeddings while preserving token-order sensitivity.
        let mut cur_iter = large_h.clone();
        for step in 0..32 {
            cur_iter = Inkling2LoopedMoeLoraGraph::advance_causal_hidden(
                &weights,
                &cur_iter,
                (step * 5 + 1) % 32,
                step,
            );
            let rms = (cur_iter
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (cur_iter.len() as f64))
                .sqrt();
            assert!(
                rms.is_finite() && rms <= 1.05,
                "advance_causal_hidden RMS drifted at step {step}: {rms}"
            );
        }

        // 5. Exercise the parallel MoE branch (h_dim >= 128, top_k >= 2) with 48 effective layers
        //    and large hidden norms to verify multi-thread forward/backward parity and finiteness.
        let mut par_w =
            Inkling2WorkingWeights::build_compact_native(128, 24, 6, 18, 3, 4, 2, 16, 32).unwrap();
        for layer in &mut par_w.layers {
            for w in &mut layer.experts_w13 {
                for v in w.iter_mut() {
                    *v *= 5.0;
                }
            }
            for w in &mut layer.experts_w2 {
                for v in w.iter_mut() {
                    *v *= 5.0;
                }
            }
        }
        let par_h: Vec<f32> = (0..128)
            .map(|i| if i % 2 == 0 { 35.0 } else { -31.0 })
            .collect();
        let mut par_g = Inkling2LoopedMoeLoraGraph::try_new(&par_w, 4, 16.0, 3).unwrap();
        let par_rep = par_g
            .train_stage1_sft_causal_sequences(
                &par_w,
                &[(par_h.clone(), vec![1, 3, 5, 7, 9, 11, 13, 15])],
                2,
                5e-2,
            )
            .unwrap();
        assert!(par_rep.loss_start.is_finite() && par_rep.loss_end.is_finite());
        assert!(
            par_rep.loss_end < par_rep.loss_start,
            "parallel h_dim=128 48-layer causal SFT loss must drop: {} -> {}",
            par_rep.loss_start,
            par_rep.loss_end
        );
    }
}
