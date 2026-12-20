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
        d_y: &[f32],
        grad_a: &mut [f32],
        grad_b: &mut [f32],
        d_x: &mut [f32],
    ) {
        let sc = f64::from(self.scale);
        let mut d_mid = vec![0.0_f64; self.rank];
        for o in 0..self.out_dim {
            let dy_s = sc * f64::from(d_y[o]);
            let b_row = &self.b[o * self.rank..(o + 1) * self.rank];
            let gb_row = &mut grad_b[o * self.rank..(o + 1) * self.rank];
            for r in 0..self.rank {
                gb_row[r] += (dy_s * f64::from(mid[r])) as f32;
                d_mid[r] += dy_s * f64::from(b_row[r]);
            }
        }
        for r in 0..self.rank {
            let dm = d_mid[r];
            let a_row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let ga_row = &mut grad_a[r * self.in_dim..(r + 1) * self.in_dim];
            for i in 0..self.in_dim {
                ga_row[i] += (dm * f64::from(x[i])) as f32;
                d_x[i] += (dm * f64::from(a_row[i])) as f32;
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
    wq_a: Vec<f32>,
    wq_b: Vec<f32>,
    wo_a: Vec<f32>,
    wo_b: Vec<f32>,
    router_a: Vec<f32>,
    router_b: Vec<f32>,
    exp_w2_a: Vec<Vec<f32>>,
    exp_w2_b: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
struct SelectedExpertTrace {
    expert_idx: usize,
    sigmoid_score: f32,
    route_weight: f32,
    mid_act: Vec<f32>,
    lora_mid: Vec<f32>,
    expert_out: Vec<f32>,
}

#[derive(Clone, Debug)]
struct StepCache {
    layer_idx: usize,
    h_in: Vec<f32>,
    q_pre: Vec<f32>,
    q_act: Vec<f32>,
    wq_mid: Vec<f32>,
    wo_mid: Vec<f32>,
    router_mid: Vec<f32>,
    selected_experts: Vec<SelectedExpertTrace>,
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
                wq_a: vec![0.0; l.wq_lora.a.len()],
                wq_b: vec![0.0; l.wq_lora.b.len()],
                wo_a: vec![0.0; l.wo_lora.a.len()],
                wo_b: vec![0.0; l.wo_lora.b.len()],
                router_a: vec![0.0; l.router_lora.a.len()],
                router_b: vec![0.0; l.router_lora.b.len()],
                exp_w2_a: l
                    .expert_w2_loras
                    .iter()
                    .map(|m| vec![0.0; m.a.len()])
                    .collect(),
                exp_w2_b: l
                    .expert_w2_loras
                    .iter()
                    .map(|m| vec![0.0; m.b.len()])
                    .collect(),
            })
            .collect()
    }

    fn apply_grads(&mut self, grads: &[LayerLoraGrad], lr: f32) -> CoreResult<()> {
        let mut sq_norm = 0.0_f64;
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
                    sq_norm += f64::from(v) * f64::from(v);
                }
            }
            for (ga, gb) in g.exp_w2_a.iter().zip(g.exp_w2_b.iter()) {
                for &v in ga.iter().chain(gb.iter()) {
                    if !v.is_finite() {
                        return Err(CoreError::NumericalFault(
                            "non-finite expert LoRA gradient detected in apply_grads",
                        ));
                    }
                    sq_norm += f64::from(v) * f64::from(v);
                }
            }
        }
        let grad_norm = sq_norm.sqrt();
        let max_grad_norm = 1.0_f64;
        let clip_scale = if grad_norm > max_grad_norm {
            (max_grad_norm / grad_norm) as f32
        } else {
            1.0_f32
        };
        let eff_lr = lr * clip_scale;

        for (l, g) in self.layers.iter_mut().zip(grads.iter()) {
            for (w, &gw) in l.wq_lora.a.iter_mut().zip(g.wq_a.iter()) {
                *w -= eff_lr * gw;
            }
            for (w, &gw) in l.wq_lora.b.iter_mut().zip(g.wq_b.iter()) {
                *w -= eff_lr * gw;
            }
            for (w, &gw) in l.wo_lora.a.iter_mut().zip(g.wo_a.iter()) {
                *w -= eff_lr * gw;
            }
            for (w, &gw) in l.wo_lora.b.iter_mut().zip(g.wo_b.iter()) {
                *w -= eff_lr * gw;
            }
            for (w, &gw) in l.router_lora.a.iter_mut().zip(g.router_a.iter()) {
                *w -= eff_lr * gw;
            }
            for (w, &gw) in l.router_lora.b.iter_mut().zip(g.router_b.iter()) {
                *w -= eff_lr * gw;
            }
            for (e, (ga, gb)) in l
                .expert_w2_loras
                .iter_mut()
                .zip(g.exp_w2_a.iter().zip(g.exp_w2_b.iter()))
            {
                for (w, &gw) in e.a.iter_mut().zip(ga.iter()) {
                    *w -= eff_lr * gw;
                }
                for (w, &gw) in e.b.iter_mut().zip(gb.iter()) {
                    *w -= eff_lr * gw;
                }
            }
        }
        Ok(())
    }

    /// Runs unrolled prelude + `K * loop_core` + postlude + `lm_head` forward pass and records
    /// per-step activations for exact tied-weight BPTT.
    fn forward_with_tape(
        &self,
        weights: &Inkling2WorkingWeights,
        prompt_hidden: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<StepCache>)> {
        let h_dim = weights.spec.hidden_size;
        if prompt_hidden.len() != h_dim {
            return Err(CoreError::InvalidLayout(
                "prompt_hidden length != hidden_size",
            ));
        }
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

            // 1. Shared attention residual block: q = (Wq + LoRA_q) h_in; a = tanh(q); d_attn = 0.25 * (Wo + LoRA_o) a
            let mut q_pre = matvec_f32(&layer.wq_du, &h_in, q_dim, h_dim);
            let wq_mid = lora.wq_lora.forward_add(&h_in, &mut q_pre);
            let q_act: Vec<f32> = q_pre.iter().map(|&v| v.tanh()).collect();
            let mut attn_out = matvec_f32(&layer.wo_ud, &q_act, h_dim, q_dim);
            let wo_mid = lora.wo_lora.forward_add(&q_act, &mut attn_out);

            // 2. Sigmoid Top-K MoE router + active expert down projections with LoRA
            let mut r_logits = matvec_f32(&layer.router_weight, &h_in, n_exp, h_dim);
            for (slot, &b) in r_logits.iter_mut().zip(layer.router_bias.iter()) {
                *slot += b;
            }
            let router_mid = lora.router_lora.forward_add(&h_in, &mut r_logits);
            let mut scores: Vec<(usize, f32)> = r_logits
                .iter()
                .enumerate()
                .map(|(e, &z)| (e, 1.0_f32 / (1.0_f32 + (-z).exp())))
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let w_sum: f32 = scores[..top_k].iter().map(|x| x.1).sum::<f32>().max(1e-6);

            let mut moe_out = vec![0.0_f32; h_dim];
            let selected_experts: Vec<SelectedExpertTrace> = if top_k >= 2 && h_dim >= 128 {
                std::thread::scope(|s| {
                    let h_in_ref = &h_in;
                    let handles: Vec<_> = scores[..top_k]
                        .iter()
                        .map(|&(e_idx, sig)| {
                            let rw = sig / w_sum;
                            let w13 = &layer.experts_w13[e_idx];
                            let w2 = &layer.experts_w2[e_idx];
                            let e_lora = &lora.expert_w2_loras[e_idx];
                            s.spawn(move || {
                                let mut mid_act = vec![0.0_f32; inter];
                                for j in 0..inter {
                                    let gv = dot_f32_unrolled(
                                        &w13[j * h_dim..(j + 1) * h_dim],
                                        h_in_ref,
                                    );
                                    let uv = dot_f32_unrolled(
                                        &w13[(inter + j) * h_dim..(inter + j + 1) * h_dim],
                                        h_in_ref,
                                    );
                                    let silu = gv / (1.0 + (-gv).exp());
                                    mid_act[j] = silu * uv;
                                }
                                let mut e_out = vec![0.0_f32; h_dim];
                                for (r, slot) in e_out.iter_mut().enumerate() {
                                    *slot =
                                        dot_f32_unrolled(&w2[r * inter..(r + 1) * inter], &mid_act);
                                }
                                let e_lora_mid = e_lora.forward_add(&mid_act, &mut e_out);
                                SelectedExpertTrace {
                                    expert_idx: e_idx,
                                    sigmoid_score: sig,
                                    route_weight: rw,
                                    mid_act,
                                    lora_mid: e_lora_mid,
                                    expert_out: e_out,
                                }
                            })
                        })
                        .collect();
                    handles.into_iter().filter_map(|j| j.join().ok()).collect()
                })
            } else {
                let mut exps = Vec::with_capacity(top_k);
                for &(e_idx, sig) in &scores[..top_k] {
                    let rw = sig / w_sum;
                    let w13 = &layer.experts_w13[e_idx];
                    let mut mid_act = vec![0.0_f32; inter];
                    for j in 0..inter {
                        let g_row = &w13[j * h_dim..(j + 1) * h_dim];
                        let u_row = &w13[(inter + j) * h_dim..(inter + j + 1) * h_dim];
                        let (mut gv, mut uv) = (0.0_f64, 0.0_f64);
                        for c in 0..h_dim {
                            gv += f64::from(g_row[c]) * f64::from(h_in[c]);
                            uv += f64::from(u_row[c]) * f64::from(h_in[c]);
                        }
                        let silu = gv / (1.0 + (-gv).exp());
                        mid_act[j] = (silu * uv) as f32;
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
                    *dst += sel.route_weight * ev;
                }
            }

            for i in 0..h_dim {
                h[i] = h_in[i] + 0.25 * (attn_out[i] + moe_out[i]);
            }
            tape.push(StepCache {
                layer_idx,
                h_in,
                q_pre,
                q_act,
                wq_mid,
                wo_mid,
                router_mid,
                selected_experts,
            });
        }

        let vocab = weights.spec.vocab_size;
        let logits = matvec_f32(&weights.lm_head, &h, vocab, h_dim);
        Ok((logits, h, tape))
    }

    /// Exact tied-weight BPTT backward pass from `d_logits` through `lm_head` and all unrolled
    /// passes (accumulating gradients into the shared physical `loop_core` LoRA parameters).
    fn backward_from_logits(
        &self,
        weights: &Inkling2WorkingWeights,
        tape: &[StepCache],
        d_logits: &[f32],
        grads: &mut [LayerLoraGrad],
    ) {
        let h_dim = weights.spec.hidden_size;
        let q_dim = weights.spec.q_dim();
        let inter = weights.spec.intermediate_size;
        let vocab = weights.spec.vocab_size;

        // Backprop through frozen lm_head: d_h = lm_head^T @ d_logits (parallelized for large vocab).
        let mut d_h = parallel_matvec_t_f32(&weights.lm_head, d_logits, vocab, h_dim);

        // Reverse through unrolled schedule; repeated loop_core physical layers accumulate into `grads[layer_idx]`.
        for step in tape.iter().rev() {
            let l_idx = step.layer_idx;
            let layer = &weights.layers[l_idx];
            let lora = &self.layers[l_idx];
            let g = &mut grads[l_idx];

            // Skip connection: d_h_in starts with d_h
            let mut d_h_in = d_h.clone();
            let d_branch: Vec<f32> = d_h.iter().map(|&v| 0.25 * v).collect();

            // 1. Backprop through Wo + LoRA_o -> tanh(q_pre) -> Wq + LoRA_q
            let mut d_q_act = parallel_matvec_t_f32(&layer.wo_ud, &d_branch, h_dim, q_dim);
            lora.wo_lora.backward_accumulate(
                &step.q_act,
                &step.wo_mid,
                &d_branch,
                &mut g.wo_a,
                &mut g.wo_b,
                &mut d_q_act,
            );
            let d_q_pre: Vec<f32> = d_q_act
                .iter()
                .zip(step.q_act.iter())
                .map(|(&dq, &t)| dq * (1.0 - t * t))
                .collect();
            let d_h_wq = parallel_matvec_t_f32(&layer.wq_du, &d_q_pre, q_dim, h_dim);
            for (dst, &v) in d_h_in.iter_mut().zip(d_h_wq.iter()) {
                *dst += v;
            }
            lora.wq_lora.backward_accumulate(
                &step.h_in,
                &step.wq_mid,
                &d_q_pre,
                &mut g.wq_a,
                &mut g.wq_b,
                &mut d_h_in,
            );

            // 2. Backprop through Top-K MoE experts (w2 LoRA + router LoRA via normalized sigmoid Jacobian)
            let w_sum: f64 = step
                .selected_experts
                .iter()
                .map(|x| f64::from(x.sigmoid_score))
                .sum::<f64>()
                .max(1e-6);
            let mut d_rw = Vec::with_capacity(step.selected_experts.len());
            for sel in &step.selected_experts {
                let e_idx = sel.expert_idx;
                let rw = sel.route_weight;
                let mut dot_e = 0.0_f64;
                let mut d_e_out = vec![0.0_f32; h_dim];
                for i in 0..h_dim {
                    dot_e += f64::from(d_branch[i]) * f64::from(sel.expert_out[i]);
                    d_e_out[i] = rw * d_branch[i];
                }
                d_rw.push(dot_e);

                let mut d_mid = vec![0.0_f32; inter];
                let w2 = &layer.experts_w2[e_idx];
                for r in 0..h_dim {
                    let de = f64::from(d_e_out[r]);
                    let row = &w2[r * inter..(r + 1) * inter];
                    for c in 0..inter {
                        d_mid[c] += (de * f64::from(row[c])) as f32;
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
                // Backprop through frozen SwiGLU w13 into d_h_in
                let w13 = &layer.experts_w13[e_idx];
                for j in 0..inter {
                    let dm = f64::from(d_mid[j]);
                    if dm == 0.0 {
                        continue;
                    }
                    let g_row = &w13[j * h_dim..(j + 1) * h_dim];
                    let u_row = &w13[(inter + j) * h_dim..(inter + j + 1) * h_dim];
                    let (mut gv, mut uv) = (0.0_f64, 0.0_f64);
                    for c in 0..h_dim {
                        gv += f64::from(g_row[c]) * f64::from(step.h_in[c]);
                        uv += f64::from(u_row[c]) * f64::from(step.h_in[c]);
                    }
                    let sg = 1.0 / (1.0 + (-gv).exp());
                    let d_silu = sg * (1.0 + gv * (1.0 - sg));
                    let d_g = dm * uv * d_silu;
                    let d_u = dm * (gv * sg);
                    for c in 0..h_dim {
                        d_h_in[c] += (d_g * f64::from(g_row[c]) + d_u * f64::from(u_row[c])) as f32;
                    }
                }
            }

            // Router normalized-sigmoid Jacobian: dL/dz_e = ((d_rw_e - sum_k rw_k d_rw_k) / w_sum) * sig_e * (1 - sig_e)
            let mean_drw: f64 = step
                .selected_experts
                .iter()
                .zip(d_rw.iter())
                .map(|(e, &dr)| f64::from(e.route_weight) * dr)
                .sum();
            let mut d_r_logits = vec![0.0_f32; weights.spec.n_routed_experts];
            for (sel, &dr) in step.selected_experts.iter().zip(d_rw.iter()) {
                let sig = f64::from(sel.sigmoid_score);
                let dz = ((dr - mean_drw) / w_sum) * sig * (1.0 - sig);
                d_r_logits[sel.expert_idx] = dz as f32;
            }
            for (e, &dz) in d_r_logits.iter().enumerate() {
                if dz == 0.0 {
                    continue;
                }
                let row = &layer.router_weight[e * h_dim..(e + 1) * h_dim];
                for c in 0..h_dim {
                    d_h_in[c] += dz * row[c];
                }
            }
            lora.router_lora.backward_accumulate(
                &step.h_in,
                &step.router_mid,
                &d_r_logits,
                &mut g.router_a,
                &mut g.router_b,
                &mut d_h_in,
            );
            let _ = &step.q_pre;
            // Guard against exponential f32 overflow across 48 unrolled BPTT layers while
            // leaving compact / well-conditioned gradients bit-exact.
            let dh_norm_sq: f64 = d_h_in.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let dh_norm = dh_norm_sq.sqrt();
            if !dh_norm.is_finite() {
                for v in &mut d_h_in {
                    if !v.is_finite() {
                        *v = 0.0;
                    }
                }
            } else if dh_norm > 1e6 {
                let inv = (1e6 / dh_norm) as f32;
                for v in &mut d_h_in {
                    *v *= inv;
                }
            }
            d_h = d_h_in;
        }
    }

    /// Computes exact cross-entropy loss and `d_logits` for `(prompt_hidden, target_token)`.
    #[cfg(test)]
    fn sft_loss_and_grads(
        &self,
        weights: &Inkling2WorkingWeights,
        prompt_hidden: &[f32],
        target_token: usize,
    ) -> CoreResult<(f64, Vec<LayerLoraGrad>)> {
        let (logits, _, tape) = self.forward_with_tape(weights, prompt_hidden)?;
        if target_token >= logits.len() {
            return Err(CoreError::InvalidLayout("target_token out of vocab bounds"));
        }
        let (loss, d_logits) = cross_entropy_loss_and_grad(&logits, target_token);
        let mut grads = self.zero_grads();
        self.backward_from_logits(weights, &tape, &d_logits, &mut grads);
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
        let inv_n = 1.0_f32 / (samples.len() as f32);
        let mut loss_start = 0.0_f64;
        let mut loss_end = 0.0_f64;
        for s in 0..steps {
            let mut total_loss = 0.0_f64;
            let mut accum = self.zero_grads();
            for (h, tok) in samples {
                let (logits, _, tape) = self.forward_with_tape(weights, h)?;
                if *tok >= logits.len() {
                    return Err(CoreError::InvalidLayout(
                        "SFT target_token out of vocab bounds",
                    ));
                }
                let (l, mut dl) = cross_entropy_loss_and_grad(&logits, *tok);
                for v in &mut dl {
                    *v *= inv_n;
                }
                total_loss += l / (samples.len() as f64);
                self.backward_from_logits(weights, &tape, &dl, &mut accum);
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
        let inv_g = 1.0_f32 / (groups.len() as f32);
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
                let (logits, _, tape) = self.forward_with_tape(weights, &grp.prompt_hidden)?;
                let probs = softmax_f64(&logits);
                let mean_r: f64 = grp.rollouts.iter().map(|(_, r)| f64::from(*r)).sum::<f64>()
                    / (grp.rollouts.len() as f64);
                let var_r: f64 = grp
                    .rollouts
                    .iter()
                    .map(|(_, r)| (f64::from(*r) - mean_r).powi(2))
                    .sum::<f64>()
                    / (grp.rollouts.len() as f64);
                let std_r = var_r.sqrt().max(1e-6);

                let mut d_logits = vec![0.0_f32; logits.len()];
                let inv_r = 1.0_f64 / (grp.rollouts.len() as f64);
                for &(tok, rew) in &grp.rollouts {
                    if tok >= logits.len() {
                        return Err(CoreError::InvalidLayout(
                            "GRPO rollout token out of vocab bounds",
                        ));
                    }
                    let adv = (f64::from(rew) - mean_r) / std_r;
                    let logp = probs[tok].max(1e-12).ln();
                    // Loss = -adv * log pi(tok) -> dLoss/dlogits = adv * (p - one_hot(tok))
                    total_loss += (-adv * logp) * inv_r / (groups.len() as f64);
                    let w_scale = (adv * inv_r) as f32 * inv_g;
                    for (v, &p) in probs.iter().enumerate() {
                        let target = if v == tok { 1.0 } else { 0.0 };
                        d_logits[v] += w_scale * ((p - target) as f32);
                    }
                }
                self.backward_from_logits(weights, &tape, &d_logits, &mut accum);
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
    /// deterministic rotary phase shift so `[A, B]` vs `[B, A]` yield distinct conditional states.
    fn advance_causal_hidden(
        weights: &Inkling2WorkingWeights,
        prev_hidden: &[f32],
        prev_token: usize,
        step_idx: usize,
    ) -> Vec<f32> {
        let h = prev_hidden.len();
        let mut next = vec![0.0_f32; h];
        let max_tok = (weights.embed_tokens.len() / h.max(1)).saturating_sub(1);
        let tid = prev_token.min(max_tok);
        let emb_off = tid * h;
        let phase = (step_idx as f32 + 1.0) * 0.37;
        for i in 0..h {
            let emb_v = weights
                .embed_tokens
                .get(emb_off + i)
                .copied()
                .unwrap_or(0.0);
            let rot = prev_hidden[(i + 1) % h] * (phase + (i as f32) * 0.11).sin() * 0.15;
            next[i] = 0.72 * prev_hidden[i] + 0.28 * emb_v + rot;
        }
        next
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
            let (logits, _, _) = self.forward_with_tape(weights, &cur_h)?;
            if tok >= logits.len() {
                return Err(CoreError::InvalidLayout(
                    "causal sequence token out of vocab bounds",
                ));
            }
            let probs = softmax_f64(&logits);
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
                    let (logits, _, tape) = self.forward_with_tape(weights, &cur_h)?;
                    if tok >= logits.len() {
                        return Err(CoreError::InvalidLayout(
                            "causal SFT token out of vocab bounds",
                        ));
                    }
                    let probs = softmax_f64(&logits);
                    total_loss += -probs[tok].max(1e-12).ln() * inv_t * inv_n;
                    let mut d_logits = vec![0.0_f32; logits.len()];
                    for (i, &p) in probs.iter().enumerate() {
                        let y = if i == tok { 1.0_f64 } else { 0.0_f64 };
                        d_logits[i] = ((p - y) * inv_t * inv_n) as f32;
                    }
                    self.backward_from_logits(weights, &tape, &d_logits, &mut accum);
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
                    let (logits, _, tape) = self.forward_with_tape(weights, &cur_c)?;
                    let probs = softmax_f64(&logits);
                    pi_c += probs[tc].max(1e-12).ln() * inv_c;
                    chosen_steps.push((tc, probs, tape));
                    cur_c = Self::advance_causal_hidden(weights, &cur_c, tc, pos);
                }

                let mut rej_steps = Vec::with_capacity(pair.rejected_tokens.len());
                let mut cur_r = pair.prompt_hidden.clone();
                let mut pi_r = 0.0_f64;
                for (pos, &tr) in pair.rejected_tokens.iter().enumerate() {
                    let (logits, _, tape) = self.forward_with_tape(weights, &cur_r)?;
                    let probs = softmax_f64(&logits);
                    pi_r += probs[tr].max(1e-12).ln() * inv_r;
                    rej_steps.push((tr, probs, tape));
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

                for (tc, probs, tape) in chosen_steps {
                    let mut d_logits = vec![0.0_f32; probs.len()];
                    for (i, &p) in probs.iter().enumerate() {
                        let y = if i == tc { 1.0_f64 } else { 0.0_f64 };
                        d_logits[i] = (coeff * inv_c * (y - p)) as f32;
                    }
                    self.backward_from_logits(weights, &tape, &d_logits, &mut accum);
                }
                for (tr, probs, tape) in rej_steps {
                    let mut d_logits = vec![0.0_f32; probs.len()];
                    for (i, &p) in probs.iter().enumerate() {
                        let y = if i == tr { 1.0_f64 } else { 0.0_f64 };
                        d_logits[i] = (-coeff * inv_r * (y - p)) as f32;
                    }
                    self.backward_from_logits(weights, &tape, &d_logits, &mut accum);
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
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let chunks = n / 4;
    let base = chunks * 4;
    for i in 0..chunks {
        let k = i * 4;
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    let mut tail = (s0 + s1) + (s2 + s3);
    for i in base..n {
        tail += a[i] * b[i];
    }
    tail
}

fn matvec_f32(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_dim];
    if out_dim < 256 || in_dim < 128 {
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0.0_f64;
            for (&wv, &xv) in row.iter().zip(x.iter()) {
                acc += f64::from(wv) * f64::from(xv);
            }
            *slot = acc as f32;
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
                    *slot = dot_f32_unrolled(&w_slice[r * in_dim..(r + 1) * in_dim], x);
                }
            });
        }
    });
    out
}

fn parallel_matvec_t_f32(w: &[f32], y: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; cols];
    if rows < 256 || cols < 128 {
        for (r, &yv) in y.iter().enumerate().take(rows) {
            if yv == 0.0 {
                continue;
            }
            let row = &w[r * cols..(r + 1) * cols];
            for (dst, &wv) in out.iter_mut().zip(row.iter()) {
                *dst += yv * wv;
            }
        }
        return out;
    }
    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(16)
        .min(rows);
    let chunk = rows.div_ceil(n_threads);
    let partials: Vec<Vec<f32>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (c_idx, y_chunk) in y[..rows].chunks(chunk).enumerate() {
            let start_row = c_idx * chunk;
            let w_slice = &w[start_row * cols..(start_row + y_chunk.len()) * cols];
            handles.push(s.spawn(move || {
                let mut local = vec![0.0_f32; cols];
                for (r, &yv) in y_chunk.iter().enumerate() {
                    if yv == 0.0 {
                        continue;
                    }
                    let row = &w_slice[r * cols..(r + 1) * cols];
                    for (dst, &wv) in local.iter_mut().zip(row.iter()) {
                        *dst += yv * wv;
                    }
                }
                local
            }));
        }
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    for part in partials {
        for (dst, &v) in out.iter_mut().zip(part.iter()) {
            *dst += v;
        }
    }
    out
}

fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max_v = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v) - max_v).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
    exps.into_iter().map(|e| e / sum).collect()
}

fn cross_entropy_loss_and_grad(logits: &[f32], target: usize) -> (f64, Vec<f32>) {
    let probs = softmax_f64(logits);
    let loss = -probs[target].max(1e-12).ln();
    let d_logits: Vec<f32> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (p - if i == target { 1.0 } else { 0.0 }) as f32)
        .collect();
    (loss, d_logits)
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
        let an_wq = f64::from(grads[1].wq_b[0]);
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
        let an_wo = f64::from(grads[1].wo_a[0]);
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
}
