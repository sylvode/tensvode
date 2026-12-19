//! DeepSeek-V4.1 Engram injection, 384-expert deduplicated MoE dispatch, and token generation.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};

use super::math_kernels::*;
use super::{Ds41GenerateOutput, Ds41RealEngine};
use crate::ds41_real_cuda::{try_cuda_batch_moe_dedup_ep, try_cuda_resident_moe_ep};
use crate::ds41_real_metal::{
    DS41_VERIFY_MAX_BATCH, try_metal_batch_moe_dedup, try_metal_resident_moe_fused,
};
use crate::ds41_real_weights::{
    Ds41EngramResidentWeights, Ds41ExpertWeights, Ds41LayerFixedWeights, Ds41LinearWeight,
};

/// Availability policy controlling how MoE routing reacts when fewer than `configured_top_k`
/// routed experts are present in a layer (D12A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeExpertAvailabilityPolicy {
    /// Reject routing whenever available experts < `configured_top_k`.
    StrictFixedWidth,
    /// Permit planned expert pruning (`effective_top_k = configured_top_k.min(available)`),
    /// while still failing closed on zero configured width, zero available experts, or
    /// unexpected missing tensors.
    AllowPlannedShrink,
}

/// Per-expert inventory status for a layer (D12A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertSlotStatus {
    Available,
    PlannedPruned,
    UnexpectedMissingTensor,
}

/// Structured MoE routing trace exported for single-token / batch parity and verification (D12B).
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRoutingDecision {
    pub configured_top_k: usize,
    pub effective_top_k: usize,
    pub policy: MoeExpertAvailabilityPolicy,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub expert_ids: Vec<usize>,
    pub raw_scores: Vec<f32>,
    pub scaled_weights: Vec<f32>,
}

/// Shared deterministic MoE candidate selection used by both single-token and batched dispatch
/// (D12A/D12B).
///
/// - Rejects `configured_top_k == 0`, non-finite scores/biases/hyperparameters, and any
///   `ExpertSlotStatus::UnexpectedMissingTensor` slot (fail-closed; never silently treated as
///   planned pruning).
/// - Uses `bias` strictly for ranking (tie-broken by lowest expert ID); weights are computed from
///   unbiased `scores[eid]`.
#[allow(clippy::too_many_arguments)]
pub fn select_routed_experts_checked(
    raw_logits: &[f32],
    bias: &[f32],
    slot_statuses: &[ExpertSlotStatus],
    scoring_func: &str,
    gate_temp: f32,
    configured_top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    policy: MoeExpertAvailabilityPolicy,
    context: &str,
) -> CoreResult<MoeRoutingDecision> {
    if configured_top_k == 0 {
        return Err(CoreError::Config(
            "MoE routing requires configured_top_k > 0",
        ));
    }
    if raw_logits.len() != slot_statuses.len() {
        return Err(CoreError::InvalidLayout(
            "MoE raw_logits length must match slot_statuses length",
        ));
    }
    if !gate_temp.is_finite()
        || gate_temp <= 0.0
        || !routed_scaling_factor.is_finite()
        || !raw_logits.iter().all(|v| v.is_finite())
        || !bias.iter().all(|v| v.is_finite())
    {
        return Err(CoreError::InvalidLayout(
            "MoE routing received non-finite score, bias, temperature, or scaling factor",
        ));
    }
    if let Some((missing_id, _)) = slot_statuses
        .iter()
        .enumerate()
        .find(|&(_, &st)| st == ExpertSlotStatus::UnexpectedMissingTensor)
    {
        return Err(CoreError::quant(
            tensvode_core_error::QuantErrorCode::ClosureIncomplete,
            context,
            format!("unexpected missing expert tensor at slot {missing_id}"),
        ));
    }

    let inv_temp = 1.0 / gate_temp.max(1e-6);
    let mut scores = Vec::with_capacity(raw_logits.len());
    for &r in raw_logits {
        let v = f64::from(r * inv_temp);
        let s = match scoring_func {
            "sigmoid" => 1.0 / (1.0 + (-v).exp()),
            _ => {
                let sp = if v > 20.0 {
                    v
                } else if v < -20.0 {
                    v.exp()
                } else {
                    (1.0 + v.exp()).ln()
                };
                sp.sqrt()
            }
        };
        scores.push(s as f32);
    }
    if scoring_func == "softmax" {
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f64;
        for s in &mut scores {
            let e = (f64::from(*s - mx)).exp();
            sum += e;
            *s = e as f32;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(CoreError::InvalidLayout(
                "MoE softmax normalizer is non-finite or non-positive",
            ));
        }
        for s in &mut scores {
            *s = (f64::from(*s) / sum) as f32;
        }
    }

    let mut biased: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|&(i, _)| slot_statuses[i] == ExpertSlotStatus::Available)
        .map(|(i, &s)| (i, s + bias.get(i).copied().unwrap_or(0.0)))
        .collect();
    if biased.is_empty() {
        return Err(CoreError::quant(
            tensvode_core_error::QuantErrorCode::ClosureIncomplete,
            context,
            "layer has zero alive routed experts",
        ));
    }
    if policy == MoeExpertAvailabilityPolicy::StrictFixedWidth && biased.len() < configured_top_k {
        return Err(CoreError::quant(
            tensvode_core_error::QuantErrorCode::ClosureIncomplete,
            context,
            format!(
                "strict fixed-width MoE requires {configured_top_k} experts, only {} available",
                biased.len()
            ),
        ));
    }

    biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let effective_top_k = configured_top_k.min(biased.len());
    let mut expert_ids = Vec::with_capacity(effective_top_k);
    let mut chosen_scores = Vec::with_capacity(effective_top_k);
    let mut w_sum = 0.0_f64;
    for &(eid, _) in biased.iter().take(effective_top_k) {
        expert_ids.push(eid);
        let s = scores[eid];
        chosen_scores.push(s);
        w_sum += f64::from(s);
    }
    let denom = if norm_topk_prob && effective_top_k > 1 {
        w_sum + 1e-20
    } else {
        1.0
    };
    let scaled_weights: Vec<f32> = chosen_scores
        .iter()
        .map(|&s| ((f64::from(s) / denom) as f32) * routed_scaling_factor)
        .collect();

    Ok(MoeRoutingDecision {
        configured_top_k,
        effective_top_k,
        policy,
        norm_topk_prob,
        routed_scaling_factor,
        expert_ids,
        raw_scores: chosen_scores,
        scaled_weights,
    })
}

impl Ds41RealEngine {
    pub(super) fn apply_engram_token(
        &self,
        layer_id: usize,
        row_ids: &[u64],
        eng_w: &Ds41EngramResidentWeights,
        h_4: &mut [f32],
    ) -> CoreResult<()> {
        let flat_emb = self.weights.gather_engram_rows(layer_id, row_ids)?;
        self.apply_engram_token_with_rows(&flat_emb, eng_w, h_4)
    }

    pub(super) fn apply_engram_token_with_rows(
        &self,
        flat_emb: &[f32],
        eng_w: &Ds41EngramResidentWeights,
        h_4: &mut [f32],
    ) -> CoreResult<()> {
        let dim = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let kv = linear_vec(flat_emb, &eng_w.wkv, true)?;
        let key_all = &kv[..hc * dim];
        let val = &kv[hc * dim..hc * dim + dim];
        let eps = self.cfg.rms_norm_eps;
        let inv_sqrt_d = (dim as f64).sqrt().recip();

        for c in 0..hc {
            let h_c = &mut h_4[c * dim..(c + 1) * dim];
            let k_c = &key_all[c * dim..(c + 1) * dim];
            let w_c = &eng_w.qk_weight[c * dim..(c + 1) * dim];
            let mut h_sq = 0.0_f64;
            let mut k_sq = 0.0_f64;
            let mut dot = 0.0_f64;
            for d in 0..dim {
                let hv = f64::from(h_c[d]);
                let kv_v = f64::from(k_c[d]);
                h_sq += hv * hv;
                k_sq += kv_v * kv_v;
                dot += hv * f64::from(w_c[d]) * kv_v;
            }
            let rstd = (h_sq / (dim as f64) + eps).sqrt().recip()
                * (k_sq / (dim as f64) + eps).sqrt().recip();
            let scaled_dot = dot * rstd * inv_sqrt_d;
            let signed_sqrt = scaled_dot.abs().max(1e-6).sqrt().copysign(scaled_dot);
            let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
            for d in 0..dim {
                h_c[d] = bf16_round((f64::from(h_c[d]) + gate * f64::from(val[d])) as f32);
            }
        }
        Ok(())
    }

    /// Batched `M >= 2` Engram injection: executes ONE Metal 4 NAX GEMM over the 157.3 MB
    /// `engram.wkv` weight for all valid tokens in the batch (6x bandwidth reduction vs serial!).
    pub(super) fn apply_engram_batch_with_rows(
        &self,
        prefetched: &[Option<Vec<f32>>],
        eng_w: &Ds41EngramResidentWeights,
        h_streams: &mut [Vec<f32>],
    ) -> CoreResult<()> {
        let mut valid_indices = Vec::with_capacity(prefetched.len());
        let mut valid_embs = Vec::with_capacity(prefetched.len());
        for (t, opt) in prefetched.iter().enumerate() {
            if let Some(rows) = opt {
                valid_indices.push(t);
                valid_embs.push(rows.clone());
            }
        }
        if valid_embs.is_empty() {
            return Ok(());
        }
        if valid_embs.len() == 1 {
            return self.apply_engram_token_with_rows(
                &valid_embs[0],
                eng_w,
                &mut h_streams[valid_indices[0]],
            );
        }
        let kvs = linear_batch_vecs(&valid_embs, &eng_w.wkv, true)?;
        let dim = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let eps = self.cfg.rms_norm_eps;
        let inv_sqrt_d = (dim as f64).sqrt().recip();

        for (&t, kv) in valid_indices.iter().zip(kvs.iter()) {
            let key_all = &kv[..hc * dim];
            let val = &kv[hc * dim..hc * dim + dim];
            let h_4 = &mut h_streams[t];
            for c in 0..hc {
                let h_c = &mut h_4[c * dim..(c + 1) * dim];
                let k_c = &key_all[c * dim..(c + 1) * dim];
                let w_c = &eng_w.qk_weight[c * dim..(c + 1) * dim];
                let mut h_sq = 0.0_f64;
                let mut k_sq = 0.0_f64;
                let mut dot = 0.0_f64;
                for d in 0..dim {
                    let hv = f64::from(h_c[d]);
                    let kv_v = f64::from(k_c[d]);
                    h_sq += hv * hv;
                    k_sq += kv_v * kv_v;
                    dot += hv * f64::from(w_c[d]) * kv_v;
                }
                let rstd = (h_sq / (dim as f64) + eps).sqrt().recip()
                    * (k_sq / (dim as f64) + eps).sqrt().recip();
                let scaled_dot = dot * rstd * inv_sqrt_d;
                let signed_sqrt = scaled_dot.abs().max(1e-6).sqrt().copysign(scaled_dot);
                let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
                for d in 0..dim {
                    h_c[d] = bf16_round((f64::from(h_c[d]) + gate * f64::from(val[d])) as f32);
                }
            }
        }
        Ok(())
    }

    /// Batched `M = 2..=8` multi-token expert-deduplicated MoE for non-pipe layers (`L2/L8/...`).
    /// Reads router gate ONCE, deduplicates active experts across all `M` tokens, loads each unique
    /// expert ONCE, and executes `try_metal_batch_moe_dedup` in 1 GPU command buffer!
    pub(super) fn forward_moe_batch(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        lw: &Ds41LayerFixedWeights,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let m = xs.len();
        let dim = self.cfg.hidden_size;
        let raw_scores_all = linear_batch_vecs(xs, &lw.gate_weight, false)?;

        let mut unique_ids: Vec<usize> = Vec::new();
        let mut unique_masks: Vec<u32> = Vec::new();
        let mut unique_weights: Vec<[f32; DS41_VERIFY_MAX_BATCH]> = Vec::new();
        let mut eid_to_slot: BTreeMap<usize, usize> = BTreeMap::new();

        for (t, raw_scores) in raw_scores_all.iter().enumerate() {
            let slot_statuses: Vec<ExpertSlotStatus> = (0..raw_scores.len())
                .map(|i| {
                    if self.weights.is_routed_expert_present(layer_id, i) {
                        ExpertSlotStatus::Available
                    } else {
                        ExpertSlotStatus::PlannedPruned
                    }
                })
                .collect();
            let decision = select_routed_experts_checked(
                raw_scores,
                &lw.gate_bias,
                &slot_statuses,
                self.cfg.scoring_func.as_str(),
                self.cfg.gate_temp,
                self.cfg.num_experts_per_tok,
                self.cfg.norm_topk_prob,
                self.cfg.routed_scaling_factor,
                MoeExpertAvailabilityPolicy::AllowPlannedShrink,
                "Ds41RealEngine::forward_moe_batch",
            )?;
            for (&eid, &rw) in decision
                .expert_ids
                .iter()
                .zip(decision.scaled_weights.iter())
            {
                if let Some(&slot) = eid_to_slot.get(&eid) {
                    unique_masks[slot] |= 1_u32 << t;
                    unique_weights[slot][t] = rw;
                } else {
                    let slot = unique_ids.len();
                    eid_to_slot.insert(eid, slot);
                    unique_ids.push(eid);
                    unique_masks.push(1_u32 << t);
                    let mut w8 = [0.0_f32; DS41_VERIFY_MAX_BATCH];
                    w8[t] = rw;
                    unique_weights.push(w8);
                }
            }
        }

        self.dedup_total_slots
            .fetch_add(m * self.cfg.num_experts_per_tok, Ordering::Relaxed);
        self.dedup_unique_experts
            .fetch_add(unique_ids.len(), Ordering::Relaxed);
        self.dedup_layers_measured.fetch_add(1, Ordering::Relaxed);

        let experts = self
            .weights
            .load_routed_experts_batch(layer_id, &unique_ids)?;
        let mut x_flat = Vec::with_capacity(m * dim);
        for x in xs {
            x_flat.extend_from_slice(x);
        }
        let routed_refs: Vec<(&Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])> = experts
            .iter()
            .zip(unique_masks.iter())
            .zip(unique_weights.iter())
            .map(|((arc, &mask), &w8)| (arc.as_ref(), mask, w8))
            .collect();
        if let Some(res) = try_metal_batch_moe_dedup(
            &x_flat,
            m,
            &routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            let y_flat = res?;
            let mut outs = Vec::with_capacity(m);
            for t in 0..m {
                outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
            }
            return Ok(outs);
        }
        let cuda_routed_refs: Vec<(usize, &Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])> =
            unique_ids
                .iter()
                .zip(experts.iter())
                .zip(unique_masks.iter())
                .zip(unique_weights.iter())
                .map(|(((&eid, arc), &mask), &w8)| (eid, arc.as_ref(), mask, w8))
                .collect();
        if let Some(res) = try_cuda_batch_moe_dedup_ep(
            &x_flat,
            m,
            &cuda_routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            let y_flat = res?;
            let mut outs = Vec::with_capacity(m);
            for t in 0..m {
                outs.push(y_flat[t * dim..(t + 1) * dim].to_vec());
            }
            return Ok(outs);
        }

        // CPU fallback reusing deduplicated loaded experts.
        let mut outs = vec![vec![0.0_f32; dim]; m];
        for ((exp, &mask), &w8) in experts
            .iter()
            .zip(unique_masks.iter())
            .zip(unique_weights.iter())
        {
            for t in 0..m {
                if (mask & (1_u32 << t)) != 0 {
                    let y =
                        self.run_expert_swiglu(&xs[t], &exp.w1, &exp.w2, &exp.w3, Some(w8[t]))?;
                    for d in 0..dim {
                        outs[t][d] += y[d];
                    }
                }
            }
        }
        for t in 0..m {
            let sh =
                self.run_expert_swiglu(&xs[t], &lw.shared_w1, &lw.shared_w2, &lw.shared_w3, None)?;
            for d in 0..dim {
                outs[t][d] = bf16_round(outs[t][d] + sh[d]);
            }
        }
        Ok(outs)
    }

    pub(super) fn forward_moe_token(
        &self,
        layer_id: usize,
        x: &[f32],
        is_image: bool,
        lw: &Ds41LayerFixedWeights,
    ) -> CoreResult<Vec<f32>> {
        let dim = self.cfg.hidden_size;
        // 1. Gate scores (`model.py` lines 813-829) via shared D12 selector.
        let raw_scores = linear_vec(x, &lw.gate_weight, false)?;
        let bias = if is_image {
            lw.gate_bias_vl.as_deref().unwrap_or(&lw.gate_bias)
        } else {
            &lw.gate_bias
        };
        let slot_statuses: Vec<ExpertSlotStatus> = (0..raw_scores.len())
            .map(|i| {
                if self.weights.is_routed_expert_present(layer_id, i) {
                    ExpertSlotStatus::Available
                } else {
                    ExpertSlotStatus::PlannedPruned
                }
            })
            .collect();
        let decision = select_routed_experts_checked(
            &raw_scores,
            bias,
            &slot_statuses,
            self.cfg.scoring_func.as_str(),
            self.cfg.gate_temp,
            self.cfg.num_experts_per_tok,
            self.cfg.norm_topk_prob,
            self.cfg.routed_scaling_factor,
            MoeExpertAvailabilityPolicy::AllowPlannedShrink,
            "Ds41RealEngine::forward_moe_token",
        )?;
        let indices = decision.expert_ids;
        let weights = decision.scaled_weights;

        // 2. Batch-load top-k routed experts (parallel NVMe `pread` into UMA buffers on misses).
        let experts = self.weights.load_routed_experts_batch(layer_id, &indices)?;

        // 3. Fused 1-command-buffer Metal GPU path for ALL 6 routed + 1 shared expert (21 GEMVs)!
        let routed_refs: Vec<(&Ds41ExpertWeights, f32)> = experts
            .iter()
            .zip(weights.iter())
            .map(|(arc, &rw)| (arc.as_ref(), rw))
            .collect();
        if let Some(res) = try_metal_resident_moe_fused(
            x,
            &routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            return res;
        }
        let cuda_routed_refs: Vec<(usize, &Ds41ExpertWeights, f32)> = indices
            .iter()
            .zip(experts.iter())
            .zip(weights.iter())
            .map(|((&eid, arc), &rw)| (eid, arc.as_ref(), rw))
            .collect();
        if let Some(res) = try_cuda_resident_moe_ep(
            x,
            &cuda_routed_refs,
            &lw.shared_w1,
            &lw.shared_w2,
            &lw.shared_w3,
            self.cfg.swiglu_limit,
        ) {
            return res;
        }

        // Fallback (CPU-only or `TVRQ` experts): per-expert SwiGLU + shared expert.
        let mut y = vec![0.0_f32; dim];
        for (exp, &rw) in experts.iter().zip(weights.iter()) {
            let out = self.run_expert_swiglu(x, &exp.w1, &exp.w2, &exp.w3, Some(rw))?;
            for d in 0..dim {
                y[d] += out[d];
            }
        }
        let shared_out =
            self.run_expert_swiglu(x, &lw.shared_w1, &lw.shared_w2, &lw.shared_w3, None)?;
        for d in 0..dim {
            y[d] = bf16_round(y[d] + shared_out[d]);
        }
        Ok(y)
    }

    pub(super) fn run_expert_swiglu(
        &self,
        x: &[f32],
        w1: &Ds41LinearWeight,
        w2: &Ds41LinearWeight,
        w3: &Ds41LinearWeight,
        route_weight: Option<f32>,
    ) -> CoreResult<Vec<f32>> {
        let mut gate = linear_vec(x, w1, true)?;
        let mut up = linear_vec(x, w3, true)?;
        let limit = self.cfg.swiglu_limit;
        let rw = route_weight.unwrap_or(1.0);
        let mut act = Vec::with_capacity(gate.len());
        for (g, u) in gate.iter_mut().zip(up.iter_mut()) {
            if limit > 0.0 {
                *u = u.clamp(-limit, limit);
                *g = g.min(limit);
            }
            let gf = f64::from(*g);
            let silu = gf / (1.0 + (-gf).exp());
            let val = (silu * f64::from(*u) * f64::from(rw)) as f32;
            act.push(bf16_round(val));
        }
        linear_vec(&act, w2, true)
    }

    /// Runs prompt prefill followed by `max_new_tokens` autoregressive decode steps.
    pub fn generate_tokens(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> CoreResult<Ds41GenerateOutput> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(CoreError::Config(
                "temperature must be a finite value >= 0.0",
            ));
        }
        let max_new = max_new_tokens.max(1);
        let t_start = Instant::now();
        let prompt_tokens = self.tokenizer.encode_user_prompt(prompt)?;
        let mut session = self.new_session();

        let mut logits = self.forward_logits(&prompt_tokens, 0, &mut session)?;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_new);
        let mut cur_pos = prompt_tokens.len();
        let mut finish_reason = "length";

        let mut next_tok = sample_logits_deterministic(&logits, temperature, cur_pos as u64);
        generated.push(next_tok);
        if next_tok == self.cfg.eos_token_id {
            finish_reason = "stop";
        } else {
            for step in 1..max_new {
                logits = self.forward_logits(&[next_tok], cur_pos, &mut session)?;
                cur_pos += 1;
                next_tok =
                    sample_logits_deterministic(&logits, temperature, (cur_pos + step) as u64);
                generated.push(next_tok);
                if next_tok == self.cfg.eos_token_id {
                    finish_reason = "stop";
                    break;
                }
            }
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.001);
        let itl_ms = if generated.len() > 1 {
            decode_ms / ((generated.len() - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = (generated.len() as f64) / (total_ms / 1000.0).max(1e-6);
        let (wb, er) = self.weights.stats();
        let text = self.tokenizer.decode_tokens(&generated);

        Ok(Ds41GenerateOutput {
            prompt_tokens,
            generated_tokens: generated,
            last_logits: logits,
            text,
            finish_reason,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
            verified_weight_bytes_read: wb,
            verified_engram_rows_read: er,
            backend_label: self.backend_label(),
        })
    }
}
