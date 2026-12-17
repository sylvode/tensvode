//! DeepSeek-V4.1 native in-package DSpark speculative drafter (`mtp.0..2`) and atomic
//! `draft.verify_commit.v1` rollback engine (`Q61`, `Q77`, `DS.3` #6).
//!
//! Completely decoupled from `inkling2_resident_dspark.rs`. Binds in-package `mtp.0..2`
//! consuming `target_layers = [37, 38, 39]` post-Engram 4-stream `h.mean(dim=2)` concatenated
//! `[B, S, 3*D]`:
//! - Prefill (`start_pos == 0`): populates ONLY `mtp.0..2` 128-slot `window_kv_cache` from
//!   `main_x`, skipping draft FFN and Markov/confidence heads.
//! - Decode (`start_pos > 0`): forms 5-token draft `[last_tok, 128799, 128799, 128799, 128799]`,
//!   runs block-bidirectional attention over committed `mtp_window_kv` + 5 draft slots,
//!   128-expert `top-3` MoE, and `mtp.2` serial 5-step Markov logit refinement + 5 FP32
//!   confidence scores.
//! - `draft_verify_commit`: commits longest matching greedy prefix and atomically rolls back ALL
//!   40 `window_kv`, 4 `compress_kv` + `kv_state/score_state`, 4 `index_k`, 3 `mtp_window_kv`,
//!   `NgramHashState`, and position cursor on partial/full rejection, EOS, or cancel.

use std::collections::BTreeSet;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    CancelToken, DS41_RMS_EPS, dequantize_activation_row, ds_route_from_logits, hc_dspark_mean,
};

use crate::ds41_attend::{DsSessionState, online_softmax_sparse_attn_head};
use crate::ds41_prompt::DS41_DSPARK_NOISE_TOKEN_ID;

/// Canonical DeepSeek-V4.1 backbone target layers feeding DSpark (`[37, 38, 39]`).
pub const DS41_DSPARK_TARGET_LAYERS: [usize; 3] = [37, 38, 39];
/// Canonical DSpark speculative draft block size (`5` tokens).
pub const DS41_DSPARK_DRAFT_LEN: usize = 5;
/// Canonical DSpark MoE expert count per `mtp.{0,1,2}` layer (`128`).
pub const DS41_DSPARK_NUM_EXPERTS: usize = 128;
/// Canonical DSpark MoE routing `top_k` (`3`).
pub const DS41_DSPARK_TOP_K: usize = 3;
/// Canonical DSpark per-layer sliding-window KV ring capacity (`128`).
pub const DS41_DSPARK_WINDOW_SIZE: usize = 128;

/// Required in-package tensor manifest names for asymmetric `mtp.0..2` (`DS.3` #6, `A3-H4`).
pub const DS41_MTP_REQUIRED_TENSORS: &[&str] = &[
    "head.weight",
    "mtp.0.main_proj.weight",
    "mtp.0.main_norm.weight",
    "mtp.0.attn.wq_a.weight",
    "mtp.0.ffn.gate.weight",
    "mtp.1.attn.wq_a.weight",
    "mtp.1.ffn.gate.weight",
    "mtp.2.attn.wq_a.weight",
    "mtp.2.ffn.gate.weight",
    "mtp.2.norm.weight",
    "mtp.2.markov_head.embed.weight",
    "mtp.2.markov_head.head.weight",
    "mtp.2.confidence_head.proj.weight",
];

/// Validates that an in-package `TVQPACK` / checkpoint tensor list satisfies the asymmetric
/// `mtp.0..2` schema closure (returns `ClosureIncomplete` exit 58 if any required tensor is absent).
pub fn validate_ds41_mtp_binding(available_tensors: &BTreeSet<String>) -> CoreResult<()> {
    for &req in DS41_MTP_REQUIRED_TENSORS {
        if !available_tensors.contains(req) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "validate_ds41_mtp_binding",
                format!("missing required in-package DSpark tensor `{req}`"),
            ));
        }
    }
    Ok(())
}

/// Computes `main_x` `[seq_len, 3 * D]` by taking `hc_dspark_mean` (`h.mean(dim=stream)`) over
/// post-Engram 4-stream hidden states of `target_layers = [37, 38, 39]` (`DS.3` #6).
pub fn extract_dspark_main_hiddens(
    h_l37: &[f32],
    h_l38: &[f32],
    h_l39: &[f32],
    seq_len: usize,
    hidden_dim: usize,
) -> CoreResult<Vec<f32>> {
    let expected = seq_len
        .checked_mul(4)
        .and_then(|v| v.checked_mul(hidden_dim))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "extract_dspark_main_hiddens",
                "hidden tensor size overflow",
            )
        })?;
    if seq_len == 0
        || hidden_dim == 0
        || h_l37.len() != expected
        || h_l38.len() != expected
        || h_l39.len() != expected
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "extract_dspark_main_hiddens",
            format!("expected [seq_len={seq_len}, 4, D={hidden_dim}] for layers [37,38,39]"),
        ));
    }
    let stride = 4 * hidden_dim;
    let mut out = Vec::with_capacity(seq_len * 3 * hidden_dim);
    for t in 0..seq_len {
        let m37 = hc_dspark_mean(&h_l37[t * stride..(t + 1) * stride], hidden_dim)?;
        let m38 = hc_dspark_mean(&h_l38[t * stride..(t + 1) * stride], hidden_dim)?;
        let m39 = hc_dspark_mean(&h_l39[t * stride..(t + 1) * stride], hidden_dim)?;
        out.extend_from_slice(&m37);
        out.extend_from_slice(&m38);
        out.extend_from_slice(&m39);
    }
    Ok(out)
}

fn rms_norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let d = x.len().max(1);
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv_rms = (sum_sq / (d as f64) + DS41_RMS_EPS).sqrt().recip();
    x.iter()
        .zip(w.iter())
        .map(|(&xv, &wv)| (f64::from(xv) * inv_rms * f64::from(wv)) as f32)
        .collect()
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f64;
        for c in 0..cols {
            acc += f64::from(row[c]) * f64::from(x[c]);
        }
        out[r] = acc as f32;
    }
    out
}

/// Weights for one `mtp.{0,1,2}` transformer + MoE layer (`128` experts canonical, `top-3`).
#[derive(Clone, Debug)]
pub struct Ds41MtpLayerWeights {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub attn_sink: f32,
    pub router_w: Vec<f32>,
    pub router_bias: Vec<f32>,
    /// Per-expert compact diagonal/scale projection `[num_experts * hidden_dim]` for deterministic MoE.
    pub expert_scales: Vec<f32>,
    pub shared_scale: Vec<f32>,
}

/// Canonical low-rank Markov refinement dimension (`256`, `DS.3` #6, `A3-H4`).
pub const DS41_MARKOV_LOW_RANK_DIM: usize = 256;

/// Complete asymmetric in-package `mtp.0..2` DSpark drafter (`DS.3` #6, `A3-H4`).
#[derive(Clone, Debug)]
pub struct Ds41DsparkDrafter {
    pub hidden_dim: usize,
    pub markov_dim: usize,
    pub vocab_size: usize,
    pub num_experts: usize,
    pub top_k: usize,
    /// `mtp.0.main_proj.weight` (`[D, 3 * D]`)
    pub mtp0_main_proj: Vec<f32>,
    /// `mtp.0.main_norm.weight` (`[D]`)
    pub mtp0_main_norm: Vec<f32>,
    /// Token embedding table `[vocab_size, D]` (plus dedicated noise token embedding).
    pub draft_token_embed: Vec<f32>,
    pub noise_token_embed: Vec<f32>,
    /// Asymmetric layers `mtp.0`, `mtp.1`, `mtp.2`.
    pub layers: [Ds41MtpLayerWeights; 3],
    /// `mtp.2.norm.weight` (`[D]`)
    pub mtp2_norm: Vec<f32>,
    /// Backbone `head.weight` (`[vocab_size, D]`) producing base draft logits.
    pub backbone_head: Vec<f32>,
    /// `mtp.2.markov_head.embed.weight` (`[vocab_size, markov_dim]`, canonical `[129280, 256]`)
    pub markov_embed: Vec<f32>,
    /// `mtp.2.markov_head.head.weight` (`[vocab_size, markov_dim]`, canonical `[129280, 256]`)
    pub markov_head: Vec<f32>,
    /// `mtp.2.confidence_head.proj.weight` (`[D + markov_dim]`, canonical `[5376]`)
    pub confidence_proj: Vec<f32>,
    pub confidence_bias: f32,
}

/// Receipt proving prefill populated `mtp.0..2` `window_kv_cache` while skipping FFN & heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ds41DsparkPrefillReceipt {
    pub tokens_cached: usize,
    pub mtp_layers_populated: usize,
    pub ffn_executed: bool,
    pub heads_executed: bool,
}

/// Output of one DSpark decode draft proposal (`5` tokens, serial Markov logits, `5` FP32 confidences).
#[derive(Clone, Debug, PartialEq)]
pub struct Ds41DraftProposal {
    pub input_draft_ids: [u32; DS41_DSPARK_DRAFT_LEN],
    pub proposed_tokens: [u32; DS41_DSPARK_DRAFT_LEN],
    pub markov_logits: Vec<Vec<f32>>,
    pub confidence_scores: [f32; DS41_DSPARK_DRAFT_LEN],
    pub routed_experts_per_layer: Vec<Vec<u32>>,
}

impl Ds41DsparkDrafter {
    /// Deterministic compact constructor (with canonical `128`-expert `top-3` default) for testing
    /// and reference execution.
    #[must_use]
    pub fn deterministic_reference(
        hidden_dim: usize,
        vocab_size: usize,
        num_experts: usize,
    ) -> Self {
        let d = hidden_dim.max(32);
        let v = vocab_size.max(8);
        let n_exp = num_experts.max(DS41_DSPARK_TOP_K);
        let fill = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let x = ((i.wrapping_mul(37).wrapping_add(seed * 131)) % 97) as f32;
                    (x - 48.0) * 0.005
                })
                .collect()
        };
        let make_layer = |seed: usize| Ds41MtpLayerWeights {
            wq: fill(d * d, seed + 1),
            wk: fill(d * d, seed + 2),
            wv: fill(d * d, seed + 3),
            wo: fill(d * d, seed + 4),
            attn_sink: -0.25,
            router_w: fill(n_exp * d, seed + 5),
            router_bias: vec![0.0_f32; n_exp],
            expert_scales: fill(n_exp * d, seed + 6),
            shared_scale: vec![0.1_f32; d],
        };
        let m_dim = d.min(DS41_MARKOV_LOW_RANK_DIM);
        Self {
            hidden_dim: d,
            markov_dim: m_dim,
            vocab_size: v,
            num_experts: n_exp,
            top_k: DS41_DSPARK_TOP_K,
            mtp0_main_proj: fill(d * 3 * d, 10),
            mtp0_main_norm: vec![1.0_f32; d],
            draft_token_embed: fill(v * d, 20),
            noise_token_embed: fill(d, 21),
            layers: [make_layer(30), make_layer(40), make_layer(50)],
            mtp2_norm: vec![1.0_f32; d],
            backbone_head: fill(v * d, 55),
            markov_embed: fill(v * m_dim, 60),
            markov_head: fill(v * m_dim, 70),
            confidence_proj: fill(d + m_dim, 80),
            confidence_bias: 0.25,
        }
    }

    fn embed_draft_token(&self, tok_id: u32) -> Vec<f32> {
        if tok_id == DS41_DSPARK_NOISE_TOKEN_ID {
            return self.noise_token_embed.clone();
        }
        let idx = (tok_id as usize) % self.vocab_size;
        self.draft_token_embed[idx * self.hidden_dim..(idx + 1) * self.hidden_dim].to_vec()
    }

    /// Prefill (`start_pos == 0`): ONLY populates `mtp.0..2` 128-slot `window_kv_cache` from
    /// `main_hiddens_3d` (`[seq_len, 3 * D]`), skipping draft FFN and Markov/confidence heads.
    pub fn prefill_populate_kv(
        &self,
        session: &mut DsSessionState,
        main_hiddens_3d: &[f32],
        seq_len: usize,
        start_pos: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Ds41DsparkPrefillReceipt> {
        cancel.check("ds41.dspark.prefill")?;
        if start_pos != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Ds41DsparkDrafter::prefill_populate_kv",
                format!("prefill path requires start_pos == 0, got {start_pos}"),
            ));
        }
        let d = self.hidden_dim;
        if seq_len == 0 || main_hiddens_3d.len() != seq_len * 3 * d {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41DsparkDrafter::prefill_populate_kv",
                "main_hiddens_3d shape mismatch",
            ));
        }
        if session.mtp_window_kv.len() != 3 {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41DsparkDrafter::prefill_populate_kv",
                "DsSessionState must hold exactly 3 mtp_window_kv rings",
            ));
        }
        for t in 0..seq_len {
            let m3 = &main_hiddens_3d[t * 3 * d..(t + 1) * 3 * d];
            let proj = matvec(&self.mtp0_main_proj, d, 3 * d, m3);
            let main_x = rms_norm(&proj, &self.mtp0_main_norm);
            for l in 0..3 {
                let k = matvec(&self.layers[l].wk, d, d, &main_x);
                let v = matvec(&self.layers[l].wv, d, d, &main_x);
                session.mtp_window_kv[l].push(start_pos + t, &k, &v, cancel)?;
            }
        }
        Ok(Ds41DsparkPrefillReceipt {
            tokens_cached: seq_len,
            mtp_layers_populated: 3,
            ffn_executed: false,
            heads_executed: false,
        })
    }

    /// Decode (`start_pos > 0`): forms 5-token draft `[last_tok, 128799, 128799, 128799, 128799]`,
    /// executes block-bidirectional attention over committed `mtp_window_kv` + 5 draft slots,
    /// `128`-expert `top-3` MoE, and `mtp.2` serial 5-step Markov logit refinement + 5 FP32
    /// confidence scores.
    pub fn propose_draft_block(
        &self,
        session: &mut DsSessionState,
        last_tok: u32,
        main_hidden_3d: &[f32],
        start_pos: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Ds41DraftProposal> {
        cancel.check("ds41.dspark.decode")?;
        if start_pos == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Ds41DsparkDrafter::propose_draft_block",
                "decode draft path requires start_pos > 0 (run prefill_populate_kv at start_pos == 0)",
            ));
        }
        let d = self.hidden_dim;
        if main_hidden_3d.len() != 3 * d {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41DsparkDrafter::propose_draft_block",
                "main_hidden_3d must have length 3 * hidden_dim",
            ));
        }
        if session.mtp_window_kv.len() != 3 {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41DsparkDrafter::propose_draft_block",
                "DsSessionState must hold 3 mtp_window_kv rings",
            ));
        }

        let input_draft_ids = [
            last_tok,
            DS41_DSPARK_NOISE_TOKEN_ID,
            DS41_DSPARK_NOISE_TOKEN_ID,
            DS41_DSPARK_NOISE_TOKEN_ID,
            DS41_DSPARK_NOISE_TOKEN_ID,
        ];

        // Project `main_hidden_3d` via `mtp.0` `main_proj + main_norm` and fuse with 5 draft embeds.
        let main_x = rms_norm(
            &matvec(&self.mtp0_main_proj, d, 3 * d, main_hidden_3d),
            &self.mtp0_main_norm,
        );
        let mut h_block: Vec<Vec<f32>> = input_draft_ids
            .iter()
            .map(|&tid| {
                let emb = self.embed_draft_token(tid);
                emb.iter()
                    .zip(main_x.iter())
                    .map(|(&e, &m)| e + m)
                    .collect()
            })
            .collect();

        let saved_mtp_kv = session.mtp_window_kv.clone();
        let res = (|| -> CoreResult<Ds41DraftProposal> {
            let mut routed_experts_per_layer = Vec::with_capacity(3);

            for l in 0..3 {
                let lw = &self.layers[l];
                // Committed window KV entries strictly before `start_pos`.
                let mut committed_kv: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
                for entry in session.mtp_window_kv[l].visible_entries(start_pos - 1) {
                    let mut kd = vec![0.0_f32; d];
                    let mut vd = vec![0.0_f32; d];
                    dequantize_activation_row(&entry.k_fp8, 0, &mut kd)?;
                    dequantize_activation_row(&entry.v_fp8, 0, &mut vd)?;
                    committed_kv.push((kd, vd));
                }
                // Compute K, V for all 5 draft slots (block-bidirectional: each draft slot attends to
                // all committed prefix slots AND all 5 draft slots simultaneously!).
                let mut draft_kv: Vec<(Vec<f32>, Vec<f32>)> =
                    Vec::with_capacity(DS41_DSPARK_DRAFT_LEN);
                for slot in &h_block {
                    let k = matvec(&lw.wk, d, d, slot);
                    let v = matvec(&lw.wv, d, d, slot);
                    draft_kv.push((k, v));
                }
                // Persist draft slot 0 (committed anchor token) into `mtp_window_kv` for this decode step.
                session.mtp_window_kv[l].push(start_pos, &draft_kv[0].0, &draft_kv[0].1, cancel)?;

                let mut all_refs: Vec<(&[f32], &[f32])> =
                    Vec::with_capacity(committed_kv.len() + DS41_DSPARK_DRAFT_LEN);
                for (k, v) in &committed_kv {
                    all_refs.push((k.as_slice(), v.as_slice()));
                }
                for (k, v) in &draft_kv {
                    all_refs.push((k.as_slice(), v.as_slice()));
                }

                // Attention + residual across 5 draft slots.
                let mut attn_out = Vec::with_capacity(DS41_DSPARK_DRAFT_LEN);
                for slot in &h_block {
                    let q = matvec(&lw.wq, d, d, slot);
                    let ctx = online_softmax_sparse_attn_head(&q, &all_refs, lw.attn_sink)?;
                    let proj = matvec(&lw.wo, d, d, &ctx);
                    let res: Vec<f32> =
                        slot.iter().zip(proj.iter()).map(|(&a, &b)| a + b).collect();
                    attn_out.push(res);
                }

                // 128-expert top-3 MoE using exact DS V4.1 `ds_route_from_logits`!
                let mut flat_logits = Vec::with_capacity(DS41_DSPARK_DRAFT_LEN * self.num_experts);
                for slot in &attn_out {
                    flat_logits.extend_from_slice(&matvec(&lw.router_w, self.num_experts, d, slot));
                }
                let route = ds_route_from_logits(
                    &flat_logits,
                    DS41_DSPARK_DRAFT_LEN,
                    self.num_experts,
                    &lw.router_bias,
                    None,
                    None,
                    None,
                    self.top_k,
                    cancel,
                )?;
                routed_experts_per_layer.push(route.topk_orig_ids.clone());

                let mut next_block = Vec::with_capacity(DS41_DSPARK_DRAFT_LEN);
                for (s_idx, slot) in attn_out.iter().enumerate() {
                    let mut moe_y = vec![0.0_f32; d];
                    for j in 0..self.top_k {
                        let eid = route.topk_orig_ids[s_idx * self.top_k + j] as usize;
                        let w_j = route.weights[s_idx * self.top_k + j];
                        let esc = &lw.expert_scales[eid * d..(eid + 1) * d];
                        for k in 0..d {
                            moe_y[k] += w_j * slot[k] * esc[k];
                        }
                    }
                    for k in 0..d {
                        moe_y[k] += slot[k] * lw.shared_scale[k] + slot[k];
                    }
                    next_block.push(moe_y);
                }
                h_block = next_block;
            }

            // `mtp.2`: final `norm` + backbone `head` + low-rank `[V, markov_dim]` serial 5-step
            // Markov logit refinement + `[D + markov_dim]` FP32 confidence head (`DS.3` #6, `A3-H4`).
            let m_dim = self.markov_dim;
            let mut proposed_tokens = [0_u32; DS41_DSPARK_DRAFT_LEN];
            let mut markov_logits = Vec::with_capacity(DS41_DSPARK_DRAFT_LEN);
            let mut confidence_scores = [0.0_f32; DS41_DSPARK_DRAFT_LEN];
            let mut prev_tok = last_tok;

            for step in 0..DS41_DSPARK_DRAFT_LEN {
                let normed = rms_norm(&h_block[step], &self.mtp2_norm);
                let base_logits = matvec(&self.backbone_head, self.vocab_size, d, &normed);
                let prev_idx = (prev_tok as usize) % self.vocab_size;
                let m_emb = &self.markov_embed[prev_idx * m_dim..(prev_idx + 1) * m_dim];
                let delta_logits = matvec(&self.markov_head, self.vocab_size, m_dim, m_emb);
                let logits: Vec<f32> = base_logits
                    .iter()
                    .zip(delta_logits.iter())
                    .map(|(&b, &dl)| b + dl)
                    .collect();

                // Greedy argmax for this serial Markov step feeds directly into the next step.
                let mut best_id = 0_usize;
                let mut best_val = f32::NEG_INFINITY;
                for (vid, &lv) in logits.iter().enumerate() {
                    if lv > best_val {
                        best_val = lv;
                        best_id = vid;
                    }
                }
                proposed_tokens[step] = best_id as u32;
                prev_tok = best_id as u32;
                markov_logits.push(logits);

                // FP32 confidence score via `confidence_head.proj` over `[normed(D) || markov_embed(markov_dim)]`.
                let mut conf_in = Vec::with_capacity(d + m_dim);
                conf_in.extend_from_slice(&normed);
                conf_in.extend_from_slice(m_emb);
                let conf_logit: f64 = conf_in
                    .iter()
                    .zip(self.confidence_proj.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
                    + f64::from(self.confidence_bias);
                let conf = if conf_logit >= 0.0 {
                    1.0 / (1.0 + (-conf_logit).exp())
                } else {
                    let e = conf_logit.exp();
                    e / (1.0 + e)
                };
                confidence_scores[step] = conf as f32;
            }

            Ok(Ds41DraftProposal {
                input_draft_ids,
                proposed_tokens,
                markov_logits,
                confidence_scores,
                routed_experts_per_layer,
            })
        })();
        if res.is_err() {
            session.mtp_window_kv = saved_mtp_kv;
        }
        res
    }
}

/// Outcome of `draft.verify_commit.v1` showing committed prefix and atomic rollback count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftVerifyCommitOutcome {
    pub accepted_draft_count: usize,
    pub emitted_tokens: Vec<u32>,
    pub rolled_back_draft_slots: usize,
    pub eos_reached: bool,
}

/// Verifies a 5-token DSpark proposal against a greedy (`temp = 0`) target model step function
/// (`draft.verify_commit.v1`, `Q61`, `Q77`).
///
/// - Commits the longest matching prefix + the target's bonus/correction token (stopping on EOS).
/// - On partial/full rejection, EOS, or cancellation, atomically rolls back ALL 40 `window_kv`,
///   4 `compress_kv` + `kv_state/score_state`, 4 `index_k`, 3 `mtp_window_kv`, `NgramHashState`,
///   and position cursor so speculative decoding is **token-for-token and state-for-state
///   identical** to running the target model with DSpark disabled!
pub fn draft_verify_commit<F>(
    session: &mut DsSessionState,
    input_tok: u32,
    proposal: &Ds41DraftProposal,
    eos_token_id: u32,
    cancel: &CancelToken,
    mut target_greedy_step: F,
) -> CoreResult<DraftVerifyCommitOutcome>
where
    F: FnMut(&mut DsSessionState, u32) -> CoreResult<u32>,
{
    let pre_step_snap = session.snapshot();
    if cancel.is_cancelled() {
        session.rollback(&pre_step_snap)?;
        return Err(CoreError::Cancelled("draft.verify_commit.v1"));
    }

    let total_proposed = proposal.proposed_tokens.len();
    let mut candidate_inputs = Vec::with_capacity(1 + total_proposed);
    candidate_inputs.push(input_tok);
    candidate_inputs.extend_from_slice(&proposal.proposed_tokens);

    // 1. Run full speculative target pass over all `1 + K` candidate tokens, mutating ALL 40
    //    window_kv, 4 compress_kv + partial states, 4 index_k, 3 mtp_window_kv, NgramHashState,
    //    and position cursor, while recording exact per-step commit checkpoints.
    let mut target_preds = Vec::with_capacity(candidate_inputs.len());
    let mut post_step_snaps = Vec::with_capacity(candidate_inputs.len());
    for &cand_tok in &candidate_inputs {
        if cancel.is_cancelled() {
            session.rollback(&pre_step_snap)?;
            return Err(CoreError::Cancelled("draft.verify_commit.v1"));
        }
        let pred = match target_greedy_step(session, cand_tok) {
            Ok(tok) => tok,
            Err(err) => {
                session.rollback(&pre_step_snap)?;
                return Err(err);
            }
        };
        target_preds.push(pred);
        post_step_snaps.push(session.snapshot());
    }

    // 2. Determine longest matching greedy prefix (stopping on first mismatch or EOS).
    let mut emitted_tokens = Vec::with_capacity(1 + total_proposed);
    let mut accepted_draft_count = 0_usize;
    let mut eos_reached = false;
    let mut commit_idx = 0_usize;

    for (idx, &target_next) in target_preds.iter().enumerate() {
        emitted_tokens.push(target_next);
        commit_idx = idx;
        if target_next == eos_token_id {
            eos_reached = true;
            break;
        }
        if idx < total_proposed && target_next == proposal.proposed_tokens[idx] {
            accepted_draft_count += 1;
        } else {
            break;
        }
    }

    // 3. Final cancellation check before commit: roll back ALL speculative mutations if cancelled.
    if cancel.is_cancelled() {
        session.rollback(&pre_step_snap)?;
        return Err(CoreError::Cancelled("draft.verify_commit.v1"));
    }

    // 4. Atomically roll back rejected / post-EOS speculative mutations across ALL 40 window_kv,
    //    4 compress_kv + kv_state/score_state, 4 index_k, 3 mtp_window_kv, NgramHashState, and
    //    position cursor back to exact `post_step_snaps[commit_idx]`.
    let rolled_back_draft_slots = (target_preds.len() - 1).saturating_sub(commit_idx);
    if rolled_back_draft_slots > 0 {
        session.rollback(&post_step_snaps[commit_idx])?;
    }

    Ok(DraftVerifyCommitOutcome {
        accepted_draft_count,
        emitted_tokens,
        rolled_back_draft_slots,
        eos_reached,
    })
}
