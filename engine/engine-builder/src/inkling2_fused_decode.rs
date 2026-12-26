//! Full causal autoregressive `Inkling-2` decode engine for standalone fused `TVQPACK` packages:
//! GQA + hybrid SWA/Global 1M KV cache + causal short convolutions (`k/v/attn_post/ffn_post`) +
//! block Attention Residuals (`AttnRes`) + multi-pass `VarLoop` cross-pass controllers +
//! Top-K SITU 2-bit MoE + embedded `JevMoRDecisionHead` & `layer=17 pass=2` gated writeback.

use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_head::{
    JevMoRDecisionHead, WritebackPassTracker, WritebackSiteId, ZeroInitGatedWritebackModule,
};

use crate::inkling2_fused_math::{dot_f32_unrolled, parallel_matvec_f32};
use crate::inkling2_fused_tvqpack::{Inkling2WritebackEvalMode, build_jev_16d_signal};
use crate::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2TopologySpec, Inkling2WorkingLayer,
    Inkling2WorkingWeights,
};

pub(crate) fn next_causal_session_uid() -> u64 {
    static NEXT_UID: AtomicU64 = AtomicU64::new(1);
    NEXT_UID.fetch_add(1, Ordering::Relaxed)
}

/// Low-rank `VarLoop` cross-pass forget/gain controller (`[rank, 2*h]`, `[h, rank]`, `[h, rank]`).
#[derive(Clone, Debug)]
pub struct Inkling2LoopControllerParams {
    pub rank: usize,
    pub ctrl_down: Vec<f32>,
    pub ctrl_gain: Vec<f32>,
    pub ctrl_forget: Vec<f32>,
}

impl Inkling2LoopControllerParams {
    #[must_use]
    pub fn zero_identity(h: usize, rank: usize) -> Self {
        Self {
            rank,
            ctrl_down: vec![0.0_f32; rank * 2 * h],
            ctrl_gain: vec![0.0_f32; h * rank],
            ctrl_forget: vec![0.0_f32; h * rank],
        }
    }
}

/// Cross-pass `VarLoop` message mixing query and 4 controllers (`q`, `k`, `v`, `ffn`) for one
/// looped-core physical layer.
#[derive(Clone, Debug)]
pub struct Inkling2LoopLayerParams {
    pub msg_query: Vec<f32>, // [4 * h]
    pub ctrls: [Inkling2LoopControllerParams; 4],
}

impl Inkling2LoopLayerParams {
    #[must_use]
    pub fn identity_default(h: usize, rank: usize) -> Self {
        Self {
            msg_query: vec![0.0_f32; 4 * h],
            ctrls: [
                Inkling2LoopControllerParams::zero_identity(h, rank),
                Inkling2LoopControllerParams::zero_identity(h, rank),
                Inkling2LoopControllerParams::zero_identity(h, rank),
                Inkling2LoopControllerParams::zero_identity(h, rank),
            ],
        }
    }
}

/// Global causal autoregressive parameters matching `Inkling2GgufEngine`.
#[derive(Clone, Debug)]
pub struct Inkling2CausalGlobalParams {
    pub embed_norm: Vec<f32>,       // [h]
    pub output_res_query: Vec<f32>, // [h]
    pub loop_layers: Vec<Inkling2LoopLayerParams>,
    pub qk_clip: f32,
    pub relative_length: usize,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
}

impl Inkling2CausalGlobalParams {
    #[must_use]
    pub fn default_for_spec(spec: &Inkling2TopologySpec) -> Self {
        let core_len = spec.loop_end.saturating_sub(spec.loop_start);
        let loop_layers = (0..core_len)
            .map(|_| Inkling2LoopLayerParams::identity_default(spec.hidden_size, spec.gate_rank))
            .collect();
        Self {
            embed_norm: vec![1.0_f32; spec.hidden_size],
            output_res_query: vec![0.0_f32; spec.hidden_size],
            loop_layers,
            qk_clip: 6.0,
            relative_length: 4,
            relative_clip: 6.0,
            log_scale_floor: 128,
            log_scale_alpha: 0.2,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            final_logit_softcapping: 0.0,
        }
    }
}

/// Per-physical-layer causal attention, short-convolution, AttnRes, sink, and relative-bias params.
#[derive(Clone, Debug)]
pub struct Inkling2CausalLayerParams {
    pub is_swa: bool,
    pub rel_extent: usize,
    pub attn_res_query: Option<Vec<f32>>, // [h] or [3*h]
    pub ffn_res_query: Vec<f32>,          // [h]
    pub attn_q_inp_norm: Option<Vec<f32>>,
    pub attn_k_inp_norm: Option<Vec<f32>>,
    pub attn_v_inp_norm: Option<Vec<f32>>,
    pub attn_k_conv: Vec<f32>,              // [kv_dim * n_conv]
    pub attn_v_conv: Vec<f32>,              // [kv_dim * n_conv]
    pub attn_k_conv_proj: Option<Vec<f32>>, // [n_head_kv * n_conv * h] (global layers)
    pub attn_v_conv_proj: Option<Vec<f32>>, // [n_head_kv * n_conv * h] (global layers)
    pub attn_post_conv: Vec<f32>,           // [h * n_conv]
    pub ffn_post_conv: Vec<f32>,            // [h * n_conv]
    pub attn_sink_proj: Vec<f32>,           // [n_head * h]
    pub attn_gate_proj: Option<Vec<f32>>,   // [q_dim * h]
    pub attn_rel_proj: Option<Vec<f32>>,    // [n_head * d_rel * h]
    pub attn_q_clip: Vec<f32>,              // [q_dim]
    pub attn_rel_clip: Vec<f32>,            // [n_head * d_rel]
    pub attn_rel_bias: Vec<f32>,            // [rel_extent * d_rel]
}

impl Inkling2CausalLayerParams {
    #[must_use]
    pub fn default_for_layer(spec: &Inkling2TopologySpec, layer_idx: usize) -> Self {
        let h = spec.hidden_size;
        let q_dim = spec.q_dim();
        let kv_dim = spec.kv_dim();
        let n_conv = spec.sconv_kernel_size.max(1);
        let d_rel = 4_usize;
        let block = spec.attn_res_block_size.max(1);
        let is_swa = (layer_idx + 1) % block != 0;
        let rel_extent = if is_swa {
            spec.sliding_window_size.clamp(4, 64)
        } else {
            64
        };
        Self {
            is_swa,
            rel_extent,
            attn_res_query: if layer_idx > 0 {
                Some(vec![0.0_f32; h])
            } else {
                None
            },
            ffn_res_query: vec![0.0_f32; h],
            attn_q_inp_norm: None,
            attn_k_inp_norm: None,
            attn_v_inp_norm: None,
            attn_k_conv: vec![0.0_f32; kv_dim * n_conv],
            attn_v_conv: vec![0.0_f32; kv_dim * n_conv],
            attn_k_conv_proj: None,
            attn_v_conv_proj: None,
            attn_post_conv: vec![0.0_f32; h * n_conv],
            ffn_post_conv: vec![0.0_f32; h * n_conv],
            attn_sink_proj: vec![0.0_f32; spec.num_attention_heads * h],
            attn_gate_proj: None,
            attn_rel_proj: None,
            attn_q_clip: vec![1.0_f32; q_dim],
            attn_rel_clip: vec![1.0_f32; spec.num_attention_heads * d_rel],
            attn_rel_bias: vec![0.0_f32; rel_extent * d_rel],
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CausalShortConvBuf {
    pub(crate) channels: usize,
    pub(crate) hist_len: usize,
    pub(crate) buf: Vec<f32>,
}

impl CausalShortConvBuf {
    fn new(channels: usize, n_conv: usize) -> Self {
        let hist_len = n_conv.saturating_sub(1);
        Self {
            channels,
            hist_len,
            buf: vec![0.0_f32; channels * hist_len],
        }
    }

    fn step(
        &mut self,
        cur: &[f32],
        weight: &[f32],
        dynamic: Option<&[f32]>,
        n_conv: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.channels];
        let hlen = self.hist_len;
        let dyn_heads = dynamic.map_or(0, |d| d.len() / n_conv.max(1));
        let head_dim = self.channels.checked_div(dyn_heads).unwrap_or(0);
        let scale =
            1.0_f32 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
        for c in 0..self.channels {
            let h_off = c * hlen;
            let w_off = c * n_conv;
            let mut acc = 0.0_f32;
            for k in 0..hlen {
                acc += self.buf[h_off + k] * weight[w_off + k];
            }
            acc += cur[c] * weight[w_off + hlen];
            if let Some(dyn_taps) = dynamic
                && head_dim > 0
            {
                let head = c / head_dim;
                let t_off = head * n_conv;
                acc += cur[c] * dyn_taps[t_off];
                for lag in 1..n_conv {
                    let h_idx = hlen - lag;
                    acc += self.buf[h_off + h_idx] * dyn_taps[t_off + lag];
                }
            }
            if hlen > 1 {
                self.buf.copy_within(h_off + 1..h_off + hlen, h_off);
            }
            if hlen > 0 {
                self.buf[h_off + hlen - 1] = cur[c];
            }
            out[c] = (cur[c] + acc) * scale;
        }
        out
    }
}

/// Per-effective-layer KV + causal short-convolution state slot (48 slots for 3-pass Inkling-2).
#[derive(Clone, Debug)]
pub struct Inkling2CausalKvConvSlot {
    pub(crate) is_swa: bool,
    pub(crate) window_size: usize,
    pub(crate) kv_dim: usize,
    pub(crate) k_flat: Vec<f32>,
    pub(crate) v_flat: Vec<f32>,
    pub(crate) pos_cache: Vec<usize>,
    pub(crate) k_conv: CausalShortConvBuf,
    pub(crate) v_conv: CausalShortConvBuf,
    pub(crate) attn_post_conv: CausalShortConvBuf,
    pub(crate) ffn_post_conv: CausalShortConvBuf,
}

impl Inkling2CausalKvConvSlot {
    fn new(
        is_swa: bool,
        window_size: usize,
        kv_dim: usize,
        hidden_size: usize,
        n_conv: usize,
    ) -> Self {
        Self {
            is_swa,
            window_size: window_size.max(1),
            kv_dim,
            k_flat: Vec::new(),
            v_flat: Vec::new(),
            pos_cache: Vec::new(),
            k_conv: CausalShortConvBuf::new(kv_dim, n_conv),
            v_conv: CausalShortConvBuf::new(kv_dim, n_conv),
            attn_post_conv: CausalShortConvBuf::new(hidden_size, n_conv),
            ffn_post_conv: CausalShortConvBuf::new(hidden_size, n_conv),
        }
    }

    fn append_kv(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        self.k_flat.extend_from_slice(k);
        self.v_flat.extend_from_slice(v);
        self.pos_cache.push(pos);
        if self.is_swa && self.pos_cache.len() > self.window_size {
            let excess = self.pos_cache.len() - self.window_size;
            let elem_excess = excess * self.kv_dim;
            self.k_flat.drain(0..elem_excess);
            self.v_flat.drain(0..elem_excess);
            self.pos_cache.drain(0..excess);
        }
    }

    #[must_use]
    pub fn cached_len(&self) -> usize {
        self.pos_cache.len()
    }

    #[must_use]
    pub fn estimated_heap_bytes(&self) -> usize {
        let f32_elems = self.k_flat.len()
            + self.v_flat.len()
            + self.k_conv.buf.len()
            + self.v_conv.buf.len()
            + self.attn_post_conv.buf.len()
            + self.ffn_post_conv.buf.len();
        f32_elems * core::mem::size_of::<f32>()
            + self.pos_cache.len() * core::mem::size_of::<usize>()
    }
}

/// Optional hardware-resident accelerator (e.g. `CudaInkling2CausalResident`) for the heavy
/// dense GEMV, loop-controller, 2-bit SITU MoE, and LM-head operations in
/// [`Inkling2CausalDecodeSession`]. Errors propagate fail-closed with zero silent CPU fallback.
#[allow(clippy::type_complexity)]
pub trait Inkling2CausalComputeAccel {
    fn device_label(&self) -> &'static str;

    fn project_attn_inputs(
        &mut self,
        layer_idx: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
    ) -> CoreResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
    )>;

    fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>>;

    fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>>;

    fn run_moe_2bit_situ(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        exp_ids: &[usize],
        exp_weights: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
    ) -> CoreResult<Vec<f32>>;

    fn run_loop_controller(
        &mut self,
        core_idx: usize,
        slot: usize,
        gate_in_2h: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)>;

    fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>>;
}

/// Output of one full causal autoregressive step through `Inkling2CausalDecodeSession`.
#[derive(Clone, Debug)]
pub struct Inkling2CausalStepOutput {
    pub loop1_hidden: Vec<f32>,
    pub final_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub decision_16d: [f32; 16],
    pub writeback_applied: bool,
    pub writeback_site: Option<WritebackSiteId>,
    pub writeback_gate_alpha: f32,
    pub head_eval_calls: usize,
    pub head_weight_clones: usize,
}

/// Continuation receipt decoupling `final_hidden` vs `logits`, `lm_head_calls`, and `WritebackConsumptionStatus` (`D08`).
#[derive(Clone, Debug)]
pub struct Inkling2ContinuationReceipt {
    pub step: Inkling2CausalStepOutput,
    pub lm_head_calls: usize,
    pub executed_passes: usize,
    pub writeback_status: tensvode_model_ir::WritebackConsumptionStatus,
    pub writeback_pre_digest: Option<String>,
    pub writeback_post_digest: Option<String>,
}

/// Resumable Loop-1 read-only probe boundary separating structured action readout (`lm_head_calls == 0`)
/// from full text generation (`lm_head_calls == 1`) with exact state continuation (`J13`).
#[derive(Clone, Debug)]
pub struct Inkling2Loop1Probe {
    pub pos: usize,
    pub token_id: u32,
    pub loop1_hidden: Vec<f32>,
    pub prelude: Vec<f32>,
    pub prelude_blocks: Vec<Vec<f32>>,
    pub blocks_norm: Vec<Vec<f32>>,
    pub decision_16d: [f32; 16],
    pub layers_executed: usize,
    pub lm_head_calls: usize,
}

/// Stateful causal autoregressive decode session maintaining per-effective-layer SWA/1M KV caches
/// and causal short-convolution histories across prompt prefill and generated tokens.
#[derive(Debug)]
pub struct Inkling2CausalDecodeSession {
    pub(crate) uid: u64,
    pub(crate) slots: Vec<Inkling2CausalKvConvSlot>,
    pub(crate) pos: usize,
    pub(crate) context_limit: usize,
}

impl Clone for Inkling2CausalDecodeSession {
    fn clone(&self) -> Self {
        Self {
            uid: next_causal_session_uid(),
            slots: self.slots.clone(),
            pos: self.pos,
            context_limit: self.context_limit,
        }
    }
}

impl Inkling2CausalDecodeSession {
    /// Creates a fresh 1M-baseline stateful causal decode session for `weights`.
    #[must_use]
    pub fn new(weights: &Inkling2WorkingWeights) -> Self {
        let baseline = (weights.spec.context_baseline_tokens as usize)
            .max(INKLING2_CONTEXT_BASELINE_1M as usize);
        Self::new_with_limit(weights, baseline)
    }

    /// Creates a stateful causal decode session enforcing an explicit `context_limit`.
    #[must_use]
    pub fn new_with_limit(weights: &Inkling2WorkingWeights, context_limit: usize) -> Self {
        let spec = &weights.spec;
        let n_phys = weights.layers.len();
        let start = spec.loop_start.min(n_phys);
        let end = spec.loop_end.min(n_phys);
        let core_len = end.saturating_sub(start);
        let passes = spec.num_passes.max(1);
        let n_slots = n_phys + passes.saturating_sub(1) * core_len;
        let kv_dim = spec.kv_dim();
        let n_conv = spec.sconv_kernel_size.max(1);
        let context_limit = context_limit.max(1);

        let mut slots = Vec::with_capacity(n_slots);
        for slot in 0..n_slots {
            let ip = if slot < n_phys {
                slot
            } else {
                start + (slot - n_phys) % core_len.max(1)
            };
            let is_swa = weights.layers[ip].causal.is_swa;
            let win = if is_swa {
                spec.sliding_window_size.max(1)
            } else {
                context_limit
            };
            slots.push(Inkling2CausalKvConvSlot::new(
                is_swa,
                win,
                kv_dim,
                spec.hidden_size,
                n_conv,
            ));
        }
        Self {
            uid: next_causal_session_uid(),
            slots,
            pos: 0,
            context_limit,
        }
    }

    #[must_use]
    pub const fn uid(&self) -> u64 {
        self.uid
    }

    #[must_use]
    pub fn estimated_heap_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(Inkling2CausalKvConvSlot::estimated_heap_bytes)
            .sum()
    }

    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub const fn context_limit(&self) -> usize {
        self.context_limit
    }

    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Executes ONLY causal prelude (`0..loop_start`) + first core pass (`loop_start..loop_end`)
    /// for one token on CPU, advancing `self.pos` by 1 with ZERO pass 2/3/postlude/LM-head calls.
    pub fn step_token_loop1_only(
        &mut self,
        weights: &Inkling2WorkingWeights,
        token_id: u32,
    ) -> CoreResult<Vec<f32>> {
        self.step_token_loop1_only_with_accel(weights, token_id, None)
    }

    /// Executes ONLY causal prelude (`0..loop_start`) + first core pass (`loop_start..loop_end`)
    /// for one token, dispatching heavy projections onto `accel` when provided (fail-closed, zero
    /// silent CPU fallback) with ZERO pass 2/3/postlude/LM-head calls.
    pub fn step_token_loop1_only_with_accel(
        &mut self,
        weights: &Inkling2WorkingWeights,
        token_id: u32,
        mut accel: Option<&mut dyn Inkling2CausalComputeAccel>,
    ) -> CoreResult<Vec<f32>> {
        if self.pos >= self.context_limit {
            return Err(CoreError::ResourceExhausted(
                "Inkling2CausalDecodeSession reached context_limit",
            ));
        }
        let spec = &weights.spec;
        let h = spec.hidden_size;
        let eps = spec.rms_norm_eps;
        let n_phys = weights.layers.len();
        let start = spec.loop_start.min(n_phys);
        let end = spec.loop_end.min(n_phys);
        let pos = self.pos;
        let g = &weights.causal_global;

        let max_tok = (weights.embed_tokens.len() / h.max(1)).saturating_sub(1);
        let tid = (token_id as usize).min(max_tok);
        let raw_emb = &weights.embed_tokens[tid * h..(tid + 1) * h];
        let mut cur = rms_norm_with_weight(raw_emb, &g.embed_norm, eps);
        let mut blocks_norm: Vec<Vec<f32>> = Vec::new();
        let tau = 1.0_f32
            + g.log_scale_alpha
                * (((pos + 1) as f32) / (g.log_scale_floor.max(1) as f32))
                    .max(1.0_f32)
                    .ln();

        for ip in 0..start {
            cur = run_causal_layer(
                spec,
                g,
                &weights.layers[ip],
                ip,
                pos,
                tau,
                cur,
                &mut blocks_norm,
                None,
                &mut self.slots[ip],
                &mut accel,
            )?;
        }
        for (ip, layer) in weights.layers.iter().enumerate().take(end).skip(start) {
            cur = run_causal_layer(
                spec,
                g,
                layer,
                ip,
                pos,
                tau,
                cur,
                &mut blocks_norm,
                None,
                &mut self.slots[ip],
                &mut accel,
            )?;
        }
        self.pos = pos.saturating_add(1);
        Ok(cur)
    }

    /// Executes a resumable causal Loop-1 probe (`prelude + pass 1`, `lm_head_calls == 0`) (`J13`).
    pub fn probe_token_loop1(
        &self,
        weights: &Inkling2WorkingWeights,
        token_id: u32,
        embedded_head: Option<&JevMoRDecisionHead>,
    ) -> CoreResult<(Self, Inkling2Loop1Probe)> {
        self.probe_token_loop1_with_accel(weights, token_id, embedded_head, None)
    }

    /// Accelerator-capable Loop-1 probe (`prelude + pass 1`, `lm_head_calls == 0`) (`D08`).
    pub fn probe_token_loop1_with_accel(
        &self,
        weights: &Inkling2WorkingWeights,
        token_id: u32,
        embedded_head: Option<&JevMoRDecisionHead>,
        mut accel: Option<&mut dyn Inkling2CausalComputeAccel>,
    ) -> CoreResult<(Self, Inkling2Loop1Probe)> {
        if self.pos >= self.context_limit {
            return Err(CoreError::ResourceExhausted(
                "Inkling2CausalDecodeSession reached context_limit",
            ));
        }
        let mut staged = self.clone();
        let spec = &weights.spec;
        let h = spec.hidden_size;
        let eps = spec.rms_norm_eps;
        let n_phys = weights.layers.len();
        let start = spec.loop_start.min(n_phys);
        let end = spec.loop_end.min(n_phys);
        let pos = staged.pos;
        let g = &weights.causal_global;

        let max_tok = (weights.embed_tokens.len() / h.max(1)).saturating_sub(1);
        let tid = (token_id as usize).min(max_tok);
        let raw_emb = &weights.embed_tokens[tid * h..(tid + 1) * h];
        let mut cur = rms_norm_with_weight(raw_emb, &g.embed_norm, eps);
        let mut blocks_norm: Vec<Vec<f32>> = Vec::new();
        let tau = 1.0_f32
            + g.log_scale_alpha
                * (((pos + 1) as f32) / (g.log_scale_floor.max(1) as f32))
                    .max(1.0_f32)
                    .ln();

        for ip in 0..start {
            cur = run_causal_layer(
                spec,
                g,
                &weights.layers[ip],
                ip,
                pos,
                tau,
                cur,
                &mut blocks_norm,
                None,
                &mut staged.slots[ip],
                &mut accel,
            )?;
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks_norm.clone();
        for (ip, layer) in weights.layers.iter().enumerate().take(end).skip(start) {
            cur = run_causal_layer(
                spec,
                g,
                layer,
                ip,
                pos,
                tau,
                cur,
                &mut blocks_norm,
                None,
                &mut staged.slots[ip],
                &mut accel,
            )?;
        }
        let decision_16d = if let Some(head) = embedded_head {
            build_jev_16d_signal(head, &cur)?
        } else {
            [0.0_f32; 16]
        };
        let probe = Inkling2Loop1Probe {
            pos,
            token_id,
            loop1_hidden: cur,
            prelude,
            prelude_blocks,
            blocks_norm,
            decision_16d,
            layers_executed: end,
            lm_head_calls: 0,
        };
        Ok((staged, probe))
    }

    /// Continues a staged Loop-1 probe through remaining loop passes + postlude + optional LM head (`J13`).
    pub fn continue_from_loop1_probe(
        &mut self,
        weights: &Inkling2WorkingWeights,
        probe: Inkling2Loop1Probe,
        mode: Inkling2WritebackEvalMode,
        embedded_writeback: Option<&ZeroInitGatedWritebackModule>,
        compute_logits: bool,
    ) -> CoreResult<Inkling2CausalStepOutput> {
        self.continue_from_loop1_probe_with_options(
            weights,
            probe,
            mode,
            embedded_writeback,
            compute_logits,
            compute_logits,
            None,
            None,
            None,
        )
        .map(|r| r.step)
    }

    /// Resumes a staged Loop-1 probe with decoupled `need_final_hidden` vs `compute_logits`,
    /// optional hardware accelerator dispatch, and exact `WritebackConsumptionStatus` accounting (`D08`, `C07`).
    #[allow(clippy::too_many_arguments)]
    pub fn continue_from_loop1_probe_with_options(
        &mut self,
        weights: &Inkling2WorkingWeights,
        probe: Inkling2Loop1Probe,
        mode: Inkling2WritebackEvalMode,
        embedded_writeback: Option<&ZeroInitGatedWritebackModule>,
        need_final_hidden: bool,
        compute_logits: bool,
        override_passes: Option<usize>,
        external_signal_16d: Option<&[f32; 16]>,
        mut accel: Option<&mut dyn Inkling2CausalComputeAccel>,
    ) -> CoreResult<Inkling2ContinuationReceipt> {
        use tensvode_model_ir::{WritebackConsumptionStatus, sha256_hex};
        let spec = &weights.spec;
        let h = spec.hidden_size;
        let eps = spec.rms_norm_eps;
        let n_phys = weights.layers.len();
        let start = spec.loop_start.min(n_phys);
        let end = spec.loop_end.min(n_phys);
        let default_passes = spec.num_passes.max(1);
        let passes = match override_passes {
            Some(p)
                if p > 0
                    && (spec.is_varloop || p == default_passes)
                    && n_phys + p.saturating_sub(1) * (end - start) <= self.slots.len() =>
            {
                p
            }
            Some(_) => {
                return Err(CoreError::InvalidLayout(
                    "illegal override_passes in continue_from_loop1_probe_with_options",
                ));
            }
            None => default_passes,
        };
        let pos = probe.pos;
        let g = &weights.causal_global;
        let tau = 1.0_f32
            + g.log_scale_alpha
                * (((pos + 1) as f32) / (g.log_scale_floor.max(1) as f32))
                    .max(1.0_f32)
                    .ln();

        let signal_16d = external_signal_16d.copied().unwrap_or(probe.decision_16d);
        let (mut cur, mut blocks_norm) = (probe.loop1_hidden.clone(), probe.blocks_norm);
        let mut tracker = WritebackPassTracker::new();
        let (mut writeback_applied, mut wb_p2, mut wb_p3) = (false, false, false);
        let (mut wb_pre_digest, mut wb_post_digest) = (None, None);
        let mut effective_alpha = 0.0_f32;
        let wb_site_opt = embedded_writeback.map(|w| w.site_id.clone());
        let hash_f32 = |xs: &[f32]| {
            sha256_hex(
                &xs.iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        };

        for pass_0based in 1..passes {
            let pass_1based = pass_0based + 1;
            let split_at = (probe.prelude_blocks.len() + 1).min(blocks_norm.len());
            let bank_norm: Vec<Vec<f32>> = blocks_norm[split_at..].to_vec();
            let bank_out = cur;
            cur = probe.prelude.clone();
            blocks_norm = probe.prelude_blocks.clone();

            for (ip, layer) in weights.layers.iter().enumerate().take(end).skip(start) {
                let slot = n_phys + (pass_0based - 1) * (end - start) + (ip - start);
                let core_idx = ip - start;
                let loop_ctx = g.loop_layers.get(core_idx).map(|lw| {
                    if wb_p2 && pass_1based == 3 {
                        wb_p3 = true;
                    }
                    let msgs = mix_depth(&bank_norm, &bank_out, &lw.msg_query, 4, h);
                    (core_idx, msgs, lw)
                });
                cur = run_causal_layer(
                    spec,
                    g,
                    layer,
                    ip,
                    pos,
                    tau,
                    cur,
                    &mut blocks_norm,
                    loop_ctx
                        .as_ref()
                        .map(|(ci, m, lw)| (*ci, m.as_slice(), *lw)),
                    &mut self.slots[slot],
                    &mut accel,
                )?;
                if let Some(wb) = embedded_writeback {
                    let actual_site = WritebackSiteId {
                        layer: ip,
                        pass: pass_1based,
                        site_name: "loop.pass_end".to_string(),
                    };
                    if actual_site == wb.site_id {
                        let alpha_override = mode.alpha_override();
                        effective_alpha = alpha_override.unwrap_or(wb.gate_alpha);
                        if !effective_alpha.is_finite() {
                            return Err(CoreError::NumericalFault(
                                "non-finite writeback gate_alpha in continue_from_loop1_probe",
                            ));
                        }
                        if effective_alpha == 0.0_f32 {
                            let saved = cur.clone();
                            writeback_applied = wb.apply_in_loop_with_gate_override(
                                &mut cur,
                                &signal_16d,
                                &actual_site,
                                &mut tracker,
                                alpha_override,
                            )?;
                            cur = saved;
                        } else if passes >= 3 {
                            wb_pre_digest = Some(hash_f32(&cur));
                            if wb.apply_in_loop_with_gate_override(
                                &mut cur,
                                &signal_16d,
                                &actual_site,
                                &mut tracker,
                                alpha_override,
                            )? {
                                (writeback_applied, wb_p2, wb_post_digest) =
                                    (true, true, Some(hash_f32(&cur)));
                            }
                        }
                    }
                }
            }
        }
        for ip in end..n_phys {
            cur = run_causal_layer(
                spec,
                g,
                &weights.layers[ip],
                ip,
                pos,
                tau,
                cur,
                &mut blocks_norm,
                None,
                &mut self.slots[ip],
                &mut accel,
            )?;
        }
        self.pos = pos.saturating_add(1);
        let writeback_status = match embedded_writeback {
            Some(wb) if mode.alpha_override().unwrap_or(wb.gate_alpha) != 0.0_f32 => {
                if wb_p2 && wb_p3 {
                    WritebackConsumptionStatus::ExecutedAndConsumed
                } else {
                    WritebackConsumptionStatus::ComputedOnly
                }
            }
            _ => WritebackConsumptionStatus::Disabled,
        };
        let mk_rcpt = |fh: Vec<f32>, lg: Vec<f32>, calls: usize| Inkling2ContinuationReceipt {
            step: Inkling2CausalStepOutput {
                loop1_hidden: probe.loop1_hidden,
                final_hidden: fh,
                logits: lg,
                decision_16d: signal_16d,
                writeback_applied,
                writeback_site: wb_site_opt,
                writeback_gate_alpha: effective_alpha,
                head_eval_calls: 1,
                head_weight_clones: 0,
            },
            lm_head_calls: calls,
            executed_passes: passes,
            writeback_status,
            writeback_pre_digest: wb_pre_digest,
            writeback_post_digest: wb_post_digest,
        };
        if !need_final_hidden && !compute_logits {
            return Ok(mk_rcpt(Vec::new(), Vec::new(), 0));
        }
        let mixed = mix_depth(&blocks_norm, &cur, &g.output_res_query, 1, h);
        let final_hidden = rms_norm_with_weight(&mixed[0], &weights.final_norm, eps);
        if !compute_logits {
            return Ok(mk_rcpt(final_hidden, Vec::new(), 0));
        }
        let mut logits = if let Some(gpu) = accel {
            gpu.project_lm_head(&final_hidden)?
        } else {
            parallel_matvec_f32(&weights.lm_head, &final_hidden, spec.vocab_size, h)
        };
        if g.final_logit_softcapping > 0.0_f32 {
            let cap = g.final_logit_softcapping;
            let inv_cap = 1.0_f32 / cap;
            for v in &mut logits {
                *v = cap * (*v * inv_cap).tanh();
            }
        }
        let unpadded = spec.effective_unpadded_vocab();
        if unpadded < logits.len() {
            for v in &mut logits[unpadded..] {
                *v = f32::NEG_INFINITY;
            }
        }
        Ok(mk_rcpt(
            if need_final_hidden {
                final_hidden
            } else {
                Vec::new()
            },
            logits,
            1,
        ))
    }

    /// Executes one full causal autoregressive token step on CPU.
    pub fn step_token(
        &mut self,
        weights: &Inkling2WorkingWeights,
        token_id: u32,
        mode: Inkling2WritebackEvalMode,
        embedded_head: Option<&JevMoRDecisionHead>,
        embedded_writeback: Option<&ZeroInitGatedWritebackModule>,
        compute_logits: bool,
    ) -> CoreResult<Inkling2CausalStepOutput> {
        self.step_token_with_accel(
            weights,
            token_id,
            mode,
            embedded_head,
            embedded_writeback,
            compute_logits,
            None,
        )
    }

    /// Executes one full causal autoregressive token step:
    /// prelude -> looped core (`num_passes`, with Loop-1 JEV head + `layer=17 pass=2` writeback) ->
    /// postlude -> epilogue `AttnRes` mix + `final_norm` + `lm_head`.
    ///
    /// When `accel` is `Some`, dispatches all dense projections, cross-pass controllers, 2-bit
    /// SITU MoE experts, and LM-head to the resident hardware accelerator fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub fn step_token_with_accel(
        &mut self,
        weights: &Inkling2WorkingWeights,
        token_id: u32,
        mode: Inkling2WritebackEvalMode,
        embedded_head: Option<&JevMoRDecisionHead>,
        embedded_writeback: Option<&ZeroInitGatedWritebackModule>,
        compute_logits: bool,
        mut accel: Option<&mut dyn Inkling2CausalComputeAccel>,
    ) -> CoreResult<Inkling2CausalStepOutput> {
        if self.pos >= self.context_limit {
            return Err(CoreError::ResourceExhausted(
                "Inkling2CausalDecodeSession reached context_limit",
            ));
        }
        let spec = &weights.spec;
        let h = spec.hidden_size;
        let eps = spec.rms_norm_eps;
        let n_phys = weights.layers.len();
        let start = spec.loop_start.min(n_phys);
        let end = spec.loop_end.min(n_phys);
        let passes = spec.num_passes.max(1);
        let pos = self.pos;
        let g = &weights.causal_global;

        let max_tok = (weights.embed_tokens.len() / h).saturating_sub(1);
        let tok_idx = (token_id as usize).min(max_tok);
        let raw_emb = &weights.embed_tokens[tok_idx * h..(tok_idx + 1) * h];
        let mut cur = rms_norm_with_weight(raw_emb, &g.embed_norm, eps);

        let tau = 1.0_f32
            + g.log_scale_alpha
                * (((pos + 1) as f32) / (g.log_scale_floor.max(1) as f32))
                    .max(1.0_f32)
                    .ln();
        let mut blocks_norm: Vec<Vec<f32>> = Vec::new();

        // 1. Prelude (`0..loop_start`)
        for ip in 0..start {
            cur = run_causal_layer(
                spec,
                g,
                &weights.layers[ip],
                ip,
                pos,
                tau,
                cur,
                &mut blocks_norm,
                None,
                &mut self.slots[ip],
                &mut accel,
            )?;
        }

        // 2. Looped core (`0..num_passes`) with Loop-1 JEV head and pass-aware gated writeback.
        let prelude = cur.clone();
        let prelude_blocks = blocks_norm.clone();
        let mut loop1_hidden = Vec::new();
        let mut decision_16d = [0.0_f32; 16];
        let mut tracker = WritebackPassTracker::new();
        let mut writeback_applied = false;
        let mut effective_alpha = 0.0_f32;
        let mut head_eval_calls = 0_usize;
        let mut head_weight_clones = 0_usize;
        let wb_site_opt = embedded_writeback.map(|w| w.site_id.clone());

        for pass_0based in 0..passes {
            let pass_1based = pass_0based + 1;
            let mut bank_norm: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Option<Vec<f32>> = None;
            if pass_0based > 0 {
                let split_at = (prelude_blocks.len() + 1).min(blocks_norm.len());
                bank_norm.extend_from_slice(&blocks_norm[split_at..]);
                bank_out = Some(cur);
                cur = prelude.clone();
                blocks_norm = prelude_blocks.clone();
            }
            for (ip, layer) in weights.layers.iter().enumerate().take(end).skip(start) {
                let slot = if pass_0based == 0 {
                    ip
                } else {
                    n_phys + (pass_0based - 1) * (end - start) + (ip - start)
                };
                let core_idx = ip - start;
                let loop_ctx = if pass_0based > 0 {
                    g.loop_layers.get(core_idx).map(|lw| {
                        let b_out = bank_out.as_deref().unwrap_or(&cur);
                        let msgs = mix_depth(&bank_norm, b_out, &lw.msg_query, 4, h);
                        (core_idx, msgs, lw)
                    })
                } else {
                    None
                };
                cur = run_causal_layer(
                    spec,
                    g,
                    layer,
                    ip,
                    pos,
                    tau,
                    cur,
                    &mut blocks_norm,
                    loop_ctx
                        .as_ref()
                        .map(|(ci, m, lw)| (*ci, m.as_slice(), *lw)),
                    &mut self.slots[slot],
                    &mut accel,
                )?;

                // Apply pass-aware gated writeback at `(wb.site_id.layer, wb.site_id.pass)` (e.g. layer=17, pass=2)
                // by borrowing the frozen writeback module directly (zero per-token weight clones).
                if let Some(wb) = embedded_writeback {
                    let actual_site = WritebackSiteId {
                        layer: ip,
                        pass: pass_1based,
                        site_name: "loop.pass_end".to_string(),
                    };
                    if actual_site == wb.site_id {
                        let alpha_override = mode.alpha_override();
                        effective_alpha = alpha_override.unwrap_or(wb.gate_alpha);
                        if !effective_alpha.is_finite() {
                            return Err(CoreError::NumericalFault(
                                "non-finite writeback gate_alpha in step_token_with_accel",
                            ));
                        }
                        if wb.apply_in_loop_with_gate_override(
                            &mut cur,
                            &decision_16d,
                            &actual_site,
                            &mut tracker,
                            alpha_override,
                        )? {
                            writeback_applied = true;
                        }
                    }
                }
            }

            if pass_0based == 0 {
                loop1_hidden = cur.clone();
                if let Some(base_head) = embedded_head {
                    head_eval_calls += 1;
                    decision_16d = match mode {
                        Inkling2WritebackEvalMode::PerturbedJevHead { delta } => {
                            head_weight_clones += 1;
                            let mut h_clone = base_head.clone();
                            let bias_shift = delta * 3.0;
                            for (idx, w) in h_clone.domain_weight.iter_mut().enumerate() {
                                *w += if (idx * 3 + 1) % 5 < 3 { delta } else { -delta };
                            }
                            for (idx, b) in h_clone.domain_bias.iter_mut().enumerate() {
                                *b += if idx % 3 == 0 {
                                    bias_shift
                                } else {
                                    -bias_shift * 0.5
                                };
                            }
                            for (idx, w) in h_clone.query_weight.iter_mut().enumerate() {
                                *w += if (idx * 3 + 2) % 5 < 3 { delta } else { -delta };
                            }
                            for (idx, b) in h_clone.query_bias.iter_mut().enumerate() {
                                *b += if idx % 2 == 0 {
                                    bias_shift
                                } else {
                                    -bias_shift * 0.5
                                };
                            }
                            for (idx, w) in h_clone.router_weight.iter_mut().enumerate() {
                                *w += if idx % 2 == 0 { delta } else { -delta };
                            }
                            for (idx, b) in h_clone.router_bias.iter_mut().enumerate() {
                                *b += if idx == 0 {
                                    bias_shift
                                } else {
                                    -bias_shift * 0.25
                                };
                            }
                            for (idx, w) in h_clone.expert_proj.iter_mut().enumerate() {
                                *w += if idx % 2 == 0 { delta } else { -delta };
                            }
                            build_jev_16d_signal(&h_clone, &loop1_hidden)?
                        }
                        // Normal inference & alpha override borrow frozen head weights directly (zero clone).
                        Inkling2WritebackEvalMode::TrainedEmbedded
                        | Inkling2WritebackEvalMode::AblateAlphaZero
                        | Inkling2WritebackEvalMode::OverrideGateAlpha { .. } => {
                            build_jev_16d_signal(base_head, &loop1_hidden)?
                        }
                    };
                }
            }
        }

        // 3. Postlude (`loop_end..num_hidden_layers`)
        for ip in end..n_phys {
            cur = run_causal_layer(
                spec,
                g,
                &weights.layers[ip],
                ip,
                pos,
                tau,
                cur,
                &mut blocks_norm,
                None,
                &mut self.slots[ip],
                &mut accel,
            )?;
        }

        self.pos = pos.saturating_add(1);

        if !compute_logits {
            return Ok(Inkling2CausalStepOutput {
                loop1_hidden,
                final_hidden: Vec::new(),
                logits: Vec::new(),
                decision_16d,
                writeback_applied,
                writeback_site: wb_site_opt,
                writeback_gate_alpha: effective_alpha,
                head_eval_calls,
                head_weight_clones,
            });
        }

        // 4. Epilogue AttnRes depth mix + final RMSNorm + LM head + optional softcapping.
        let mixed = mix_depth(&blocks_norm, &cur, &g.output_res_query, 1, h);
        let final_hidden = rms_norm_with_weight(&mixed[0], &weights.final_norm, eps);
        let vocab = spec.vocab_size;
        let mut logits = if let Some(gpu) = accel {
            gpu.project_lm_head(&final_hidden)?
        } else {
            parallel_matvec_f32(&weights.lm_head, &final_hidden, vocab, h)
        };
        if g.final_logit_softcapping > 0.0_f32 {
            let cap = g.final_logit_softcapping;
            let inv_cap = 1.0_f32 / cap;
            for l in &mut logits {
                *l = cap * (*l * inv_cap).tanh();
            }
        }
        let unpadded = spec.effective_unpadded_vocab();
        if unpadded < logits.len() {
            for l in &mut logits[unpadded..] {
                *l = f32::NEG_INFINITY;
            }
        }

        Ok(Inkling2CausalStepOutput {
            loop1_hidden,
            final_hidden,
            logits,
            decision_16d,
            writeback_applied,
            writeback_site: wb_site_opt,
            writeback_gate_alpha: effective_alpha,
            head_eval_calls,
            head_weight_clones,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_causal_layer(
    spec: &Inkling2TopologySpec,
    g: &Inkling2CausalGlobalParams,
    layer: &Inkling2WorkingLayer,
    ip: usize,
    pos: usize,
    tau: f32,
    inp_sa: Vec<f32>,
    blocks_norm: &mut Vec<Vec<f32>>,
    loop_ctx: Option<(usize, &[Vec<f32>], &Inkling2LoopLayerParams)>,
    state: &mut Inkling2CausalKvConvSlot,
    accel: &mut Option<&mut dyn Inkling2CausalComputeAccel>,
) -> CoreResult<Vec<f32>> {
    let h = spec.hidden_size;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    let n_head = spec.num_attention_heads;
    let n_head_kv = spec.num_key_value_heads.max(1);
    let hd = spec.head_dim;
    let inter = spec.intermediate_size;
    let n_exp = spec.n_routed_experts;
    let top_k = spec.num_experts_per_tok.min(n_exp).max(1);
    let n_conv = spec.sconv_kernel_size.max(1);
    let eps = spec.rms_norm_eps;
    let cp = &layer.causal;

    // 1. AttnRes depth mixing for attention inputs (Q, K, V).
    let mut inputs: [Vec<f32>; 3] = if let Some(ref rq) = cp.attn_res_query {
        let n_q = rq.len() / h.max(1);
        if n_q >= 3 {
            let mixed = mix_depth(blocks_norm, &inp_sa, rq, 3, h);
            [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()]
        } else {
            let m = mix_depth(blocks_norm, &inp_sa, rq, 1, h);
            [m[0].clone(), m[0].clone(), m[0].clone()]
        }
    } else {
        [inp_sa.clone(), inp_sa.clone(), inp_sa.clone()]
    };

    // 2. Optional VarLoop cross-pass controller on Q/K/V inputs.
    if let Some((core_idx, msgs, lw)) = loop_ctx {
        for slot in 0..3 {
            inputs[slot] = apply_loop_control(
                &inputs[slot],
                &msgs[slot],
                &lw.ctrls[slot],
                core_idx,
                slot,
                accel,
            )?;
        }
    }

    // 3. Attention input RMSNorm (shared SWA or separate full-attention Q/K/V).
    let q_in = rms_norm_with_weight(
        &inputs[0],
        cp.attn_q_inp_norm.as_deref().unwrap_or(&layer.attn_norm),
        eps,
    );
    let k_in = rms_norm_with_weight(
        &inputs[1],
        cp.attn_k_inp_norm.as_deref().unwrap_or(&layer.attn_norm),
        eps,
    );
    let v_in = rms_norm_with_weight(
        &inputs[2],
        cp.attn_v_inp_norm.as_deref().unwrap_or(&layer.attn_norm),
        eps,
    );

    // 4. Q, K, V, Gate, Rel, Sink projections + causal short convolutions on K & V.
    let d_rel = g.relative_length.max(1);
    let (mut q_vec, k_raw, v_raw, sinks, mut r_vec, gate_logits) =
        if let Some(gpu) = accel.as_deref_mut() {
            let (qv, kr, vr, sk, rv, gl) = gpu.project_attn_inputs(ip, &q_in, &k_in, &v_in)?;
            if qv.len() != q_dim
                || kr.len() != kv_dim
                || vr.len() != kv_dim
                || sk.len() != n_head
                || rv.as_ref().map(Vec::len) != cp.attn_rel_proj.as_ref().map(|_| n_head * d_rel)
                || gl.as_ref().map(Vec::len) != cp.attn_gate_proj.as_ref().map(|_| q_dim)
            {
                return Err(CoreError::InvalidLayout(
                    "GPU project_attn_inputs returned mismatched (q,k,v,sink,rel,gate) shapes",
                ));
            }
            (qv, kr, vr, sk, rv, gl)
        } else {
            let qv = parallel_matvec_f32(&layer.wq_du, &q_in, q_dim, h);
            let kr = parallel_matvec_f32(&layer.wk_dv, &k_in, kv_dim, h);
            let vr = parallel_matvec_f32(&layer.wv_dv, &v_in, kv_dim, h);
            let sk = parallel_matvec_f32(&cp.attn_sink_proj, &q_in, n_head, h);
            let rv = cp
                .attn_rel_proj
                .as_deref()
                .map(|rw| parallel_matvec_f32(rw, &q_in, n_head * d_rel, h));
            let gl = cp
                .attn_gate_proj
                .as_deref()
                .map(|gw| parallel_matvec_f32(gw, &q_in, q_dim, h));
            (qv, kr, vr, sk, rv, gl)
        };
    let k_dyn = cp
        .attn_k_conv_proj
        .as_deref()
        .map(|kp| parallel_matvec_f32(kp, &k_in, n_head_kv * n_conv, h));
    let v_dyn = cp
        .attn_v_conv_proj
        .as_deref()
        .map(|vp| parallel_matvec_f32(vp, &v_in, n_head_kv * n_conv, h));
    let mut k_vec = state
        .k_conv
        .step(&k_raw, &cp.attn_k_conv, k_dyn.as_deref(), n_conv);
    let mut v_vec = state
        .v_conv
        .step(&v_raw, &cp.attn_v_conv, v_dyn.as_deref(), n_conv);

    // 5. L2 Q/K/R clipping, no-gamma RMS V norm, and global log-scale tau.
    for head in 0..n_head {
        let qs = &mut q_vec[head * hd..(head + 1) * hd];
        let qsc = &cp.attn_q_clip[head * hd..(head + 1) * hd];
        l2_clip_scaled_in_place(qs, Some(qsc), g.qk_clip);
        if let Some(ref mut rv) = r_vec {
            let rs = &mut rv[head * d_rel..(head + 1) * d_rel];
            let rsc = &cp.attn_rel_clip[head * d_rel..(head + 1) * d_rel];
            l2_clip_scaled_in_place(rs, Some(rsc), g.relative_clip);
            if !cp.is_swa {
                for x in rs.iter_mut() {
                    *x *= tau;
                }
            }
        }
        if !cp.is_swa {
            for x in qs.iter_mut() {
                *x *= tau;
            }
        }
    }
    for kh in 0..n_head_kv {
        let ks = &mut k_vec[kh * hd..(kh + 1) * hd];
        l2_clip_scaled_in_place(ks, None, g.qk_clip);
        let vs = &mut v_vec[kh * hd..(kh + 1) * hd];
        rms_norm_no_gamma_in_place(vs, eps);
    }

    // 6. Append to KV cache (SWA windowed or 1M global) and compute causal GQA + zero sink.
    state.append_kv(pos, &k_vec, &v_vec);
    let mut attn_out = vec![0.0_f32; q_dim];
    let qk_scale = 1.0_f32 / (hd as f32).sqrt();
    let group_size = (n_head / n_head_kv).max(1);
    let cache_len = state.pos_cache.len();
    let mut scores = vec![0.0_f32; cache_len];

    for head in 0..n_head {
        let kh = (head / group_size).min(n_head_kv - 1);
        let qh = &q_vec[head * hd..(head + 1) * hd];
        let sink_h = sinks[head];
        let mut max_score = 0.0_f32; // Virtual zero-logit attention sink.
        for (idx, score_slot) in scores.iter_mut().enumerate().take(cache_len) {
            let dist = pos.saturating_sub(state.pos_cache[idx]);
            let kv_off = idx * kv_dim + kh * hd;
            let kh_vec = &state.k_flat[kv_off..kv_off + hd];
            let dot = dot_f32_unrolled(qh, kh_vec);
            let rel_b = if let Some(ref rv) = r_vec
                && dist < cp.rel_extent
            {
                let rh = &rv[head * d_rel..(head + 1) * d_rel];
                let rb = &cp.attn_rel_bias[dist * d_rel..(dist + 1) * d_rel];
                dot_f32_unrolled(rh, rb)
            } else {
                0.0_f32
            };
            let s = dot * qk_scale + rel_b - sink_h;
            *score_slot = s;
            if s > max_score {
                max_score = s;
            }
        }
        let mut denom = (-max_score).exp();
        for s in &mut scores {
            *s = (*s - max_score).exp();
            denom += *s;
        }
        let inv_denom = 1.0_f32 / denom;
        let out_h = &mut attn_out[head * hd..(head + 1) * hd];
        for (idx, &w_raw) in scores.iter().enumerate() {
            let w = w_raw * inv_denom;
            let kv_off = idx * kv_dim + kh * hd;
            let vh_vec = &state.v_flat[kv_off..kv_off + hd];
            for (dst, &vv) in out_h.iter_mut().zip(vh_vec.iter()) {
                *dst += w * vv;
            }
        }
    }

    // 7. Optional sigmoid output gate + W_o + post-attention causal short convolution.
    if let Some(ref gl) = gate_logits {
        for (o, &g_val) in attn_out.iter_mut().zip(gl.iter()) {
            *o *= sigmoid_f32(g_val);
        }
    }
    let wo_out = if let Some(gpu) = accel.as_deref_mut() {
        gpu.project_wo(ip, &attn_out)?
    } else {
        parallel_matvec_f32(&layer.wo_ud, &attn_out, h, q_dim)
    };
    let mut cur_after_attn = state
        .attn_post_conv
        .step(&wo_out, &cp.attn_post_conv, None, n_conv);

    // 8. Block attention residual boundary.
    let block = spec.attn_res_block_size.max(1);
    if ip % block == 0 {
        blocks_norm.push(rms_norm_no_gamma(&inp_sa, 1e-6_f32));
    } else {
        for (d, &s) in cur_after_attn.iter_mut().zip(inp_sa.iter()) {
            *d += s;
        }
    }
    let ffn_inp = cur_after_attn;

    // 9. MoE FFN with AttnRes depth mix, optional VarLoop controller, sigmoid+bias Top-K router,
    //    and SITU soft-capped activation over 2-bit-dequantized experts.
    let mut ffn_in = mix_depth(blocks_norm, &ffn_inp, &cp.ffn_res_query, 1, h)
        .into_iter()
        .next()
        .unwrap_or_else(|| ffn_inp.clone());
    if let Some((core_idx, msgs, lw)) = loop_ctx {
        ffn_in = apply_loop_control(&ffn_in, &msgs[3], &lw.ctrls[3], core_idx, 3, accel)?;
    }
    let ffn_normed = rms_norm_with_weight(&ffn_in, &layer.mlp_norm, eps);
    let router_logits = if let Some(gpu) = accel.as_deref_mut() {
        gpu.project_router(ip, &ffn_normed)?
    } else {
        parallel_matvec_f32(&layer.router_weight, &ffn_normed, n_exp, h)
    };
    let (exp_ids, exp_weights) = select_top_k_sigmoid(
        &router_logits,
        Some(&layer.router_bias),
        top_k,
        spec.route_scale,
    );

    let moe_out = if let Some(gpu) = accel.as_deref_mut() {
        gpu.run_moe_2bit_situ(
            ip,
            &ffn_normed,
            &exp_ids,
            &exp_weights,
            g.situ_beta,
            g.situ_linear_beta,
        )?
    } else {
        run_situ_moe_experts(
            layer,
            &ffn_normed,
            &exp_ids,
            &exp_weights,
            h,
            inter,
            g.situ_beta,
            g.situ_linear_beta,
        )
    };
    let mut ffn_out = state
        .ffn_post_conv
        .step(&moe_out, &cp.ffn_post_conv, None, n_conv);
    for (d, &s) in ffn_out.iter_mut().zip(ffn_inp.iter()) {
        *d += s;
    }
    Ok(ffn_out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_situ_moe_experts(
    layer: &Inkling2WorkingLayer,
    x: &[f32],
    exp_ids: &[usize],
    exp_weights: &[f32],
    h: usize,
    inter: usize,
    situ_beta: f32,
    situ_linear_beta: f32,
) -> Vec<f32> {
    let eval_one = |e_idx: usize, rw: f32| -> Vec<f32> {
        let inv_beta = 1.0_f32 / situ_beta.max(1e-6);
        let inv_lb = if situ_linear_beta > 0.0 {
            1.0_f32 / situ_linear_beta
        } else {
            0.0
        };
        let mut mid = vec![0.0_f32; inter];
        if let (Some(p13), Some(p2)) = (&layer.packed_w13, &layer.packed_w2) {
            for (j, slot) in mid.iter_mut().enumerate() {
                let gv = p13.dot_row(e_idx, j, x);
                let uv = p13.dot_row(e_idx, inter + j, x);
                let g_act = situ_beta * (gv * inv_beta).tanh() * sigmoid_f32(gv);
                let u_act = if situ_linear_beta > 0.0 {
                    situ_linear_beta * (uv * inv_lb).tanh()
                } else {
                    uv
                };
                *slot = g_act * u_act;
            }
            let mut out = vec![0.0_f32; h];
            for (r, slot) in out.iter_mut().enumerate() {
                *slot = rw * p2.dot_row(e_idx, r, &mid);
            }
            return out;
        }
        let w13 = &layer.experts_w13[e_idx];
        let w2 = &layer.experts_w2[e_idx];
        for (j, slot) in mid.iter_mut().enumerate() {
            let gv = dot_f32_unrolled(&w13[j * h..(j + 1) * h], x);
            let uv = dot_f32_unrolled(&w13[(inter + j) * h..(inter + j + 1) * h], x);
            let g_act = situ_beta * (gv * inv_beta).tanh() * sigmoid_f32(gv);
            let u_act = if situ_linear_beta > 0.0 {
                situ_linear_beta * (uv * inv_lb).tanh()
            } else {
                uv
            };
            *slot = g_act * u_act;
        }
        let mut out = vec![0.0_f32; h];
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = rw * dot_f32_unrolled(&w2[r * inter..(r + 1) * inter], &mid);
        }
        out
    };

    let parts: Vec<Vec<f32>> = if exp_ids.len() >= 2 && h >= 128 {
        std::thread::scope(|s| {
            let handles: Vec<_> = exp_ids
                .iter()
                .zip(exp_weights.iter())
                .map(|(&e_idx, &rw)| s.spawn(move || eval_one(e_idx, rw)))
                .collect();
            handles
                .into_iter()
                .map(|j| j.join().unwrap_or_else(|_| vec![0.0_f32; h]))
                .collect()
        })
    } else {
        exp_ids
            .iter()
            .zip(exp_weights.iter())
            .map(|(&e_idx, &rw)| eval_one(e_idx, rw))
            .collect()
    };

    let mut acc = vec![0.0_f32; h];
    for part in parts {
        for (dst, &v) in acc.iter_mut().zip(part.iter()) {
            *dst += v;
        }
    }
    acc
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

fn rms_norm_no_gamma(x: &[f32], eps: f32) -> Vec<f32> {
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0_f32 / (sum_sq / (x.len().max(1) as f32) + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

fn rms_norm_no_gamma_in_place(x: &mut [f32], eps: f32) {
    let mut sum_sq = 0.0_f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv = 1.0_f32 / (sum_sq / (x.len().max(1) as f32) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub(crate) fn rms_norm_with_weight(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0_f32 / (sum_sq / (x.len().max(1) as f32) + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wv)| v * inv * wv)
        .collect()
}

/// Evaluates embedded `JevMoRDecisionHead` and additive `ZeroInitGatedWritebackModule` residual
/// deltas `[batch_m, hidden_size]` across a batched Loop-1 hidden chunk.
#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
#[allow(clippy::type_complexity)]
pub(crate) fn compute_batch_jev_and_writeback(
    loop1_batch: &[f32],
    batch_m: usize,
    hidden_size: usize,
    mode: Inkling2WritebackEvalMode,
    embedded_head: Option<&JevMoRDecisionHead>,
    embedded_writeback: Option<&ZeroInitGatedWritebackModule>,
) -> CoreResult<(
    Option<(usize, usize)>,
    Option<Vec<f32>>,
    [f32; 16],
    bool,
    f32,
    usize,
    usize,
)> {
    let mut last_decision = [0.0_f32; 16];
    let mut head_eval_calls = 0_usize;
    let mut head_weight_clones = 0_usize;

    let perturbed_head = match (embedded_head, mode) {
        (Some(base_head), Inkling2WritebackEvalMode::PerturbedJevHead { delta }) => {
            let mut h_clone = base_head.clone();
            let bias_shift = delta * 3.0;
            for (idx, w) in h_clone.domain_weight.iter_mut().enumerate() {
                *w += if (idx * 3 + 1) % 5 < 3 { delta } else { -delta };
            }
            for (idx, b) in h_clone.domain_bias.iter_mut().enumerate() {
                *b += if idx % 3 == 0 {
                    bias_shift
                } else {
                    -bias_shift * 0.5
                };
            }
            for (idx, w) in h_clone.query_weight.iter_mut().enumerate() {
                *w += if (idx * 3 + 2) % 5 < 3 { delta } else { -delta };
            }
            for (idx, b) in h_clone.query_bias.iter_mut().enumerate() {
                *b += if idx % 2 == 0 {
                    bias_shift
                } else {
                    -bias_shift * 0.5
                };
            }
            for (idx, w) in h_clone.router_weight.iter_mut().enumerate() {
                *w += if idx % 2 == 0 { delta } else { -delta };
            }
            for (idx, b) in h_clone.router_bias.iter_mut().enumerate() {
                *b += if idx == 0 {
                    bias_shift
                } else {
                    -bias_shift * 0.25
                };
            }
            for (idx, w) in h_clone.expert_proj.iter_mut().enumerate() {
                *w += if idx % 2 == 0 { delta } else { -delta };
            }
            Some(h_clone)
        }
        _ => None,
    };

    let active_head = perturbed_head.as_ref().or(embedded_head);
    let mut decisions = vec![[0.0_f32; 16]; batch_m];
    if let Some(head_ref) = active_head {
        for (m, slot) in decisions.iter_mut().enumerate() {
            head_eval_calls += 1;
            if perturbed_head.is_some() {
                head_weight_clones += 1;
            }
            let h_slice = &loop1_batch[m * hidden_size..(m + 1) * hidden_size];
            *slot = build_jev_16d_signal(head_ref, h_slice)?;
        }
        if let Some(last) = decisions.last() {
            last_decision = *last;
        }
    }

    let Some(wb) = embedded_writeback else {
        return Ok((
            None,
            None,
            last_decision,
            false,
            0.0_f32,
            head_eval_calls,
            head_weight_clones,
        ));
    };

    let alpha_override = mode.alpha_override();
    let effective_alpha = alpha_override.unwrap_or(wb.gate_alpha);
    if !effective_alpha.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite writeback gate_alpha in compute_batch_jev_and_writeback",
        ));
    }
    let site_pair = (wb.site_id.layer, wb.site_id.pass);
    let mut deltas = vec![0.0_f32; batch_m * hidden_size];
    let mut applied = false;
    for (m, dec) in decisions.iter().enumerate() {
        let mut tracker = WritebackPassTracker::new();
        let dst = &mut deltas[m * hidden_size..(m + 1) * hidden_size];
        if wb.apply_in_loop_with_gate_override(
            dst,
            dec,
            &wb.site_id,
            &mut tracker,
            alpha_override,
        )? {
            applied = true;
        }
    }
    let deltas_opt = (applied && effective_alpha != 0.0_f32).then_some(deltas);
    Ok((
        Some(site_pair),
        deltas_opt,
        last_decision,
        applied,
        effective_alpha,
        head_eval_calls,
        head_weight_clones,
    ))
}

fn l2_clip_scaled_in_place(v: &mut [f32], scale: Option<&[f32]>, threshold: f32) {
    if let Some(sc) = scale {
        for (x, &s) in v.iter_mut().zip(sc.iter()) {
            *x *= s;
        }
    }
    let mut sum_sq = 0.0_f32;
    for &x in v.iter() {
        sum_sq += x * x;
    }
    let norm = sum_sq.sqrt();
    if norm > threshold && threshold > 0.0 {
        let factor = threshold / norm;
        for x in v.iter_mut() {
            *x *= factor;
        }
    }
}

fn mix_depth(
    blocks_norm: &[Vec<f32>],
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    n_embd: usize,
) -> Vec<Vec<f32>> {
    let cur_norm = rms_norm_no_gamma(cur, 1e-6_f32);
    let n_states = blocks_norm.len() + 1;
    let inv_sqrt = 1.0_f32 / (n_embd.max(1) as f32).sqrt();
    let mut outputs = Vec::with_capacity(n_queries);
    let mut scores = vec![0.0_f32; n_states];
    for q_idx in 0..n_queries {
        let qv = &query[q_idx * n_embd..(q_idx + 1) * n_embd];
        let mut max_s = f32::NEG_INFINITY;
        for (i, st) in blocks_norm.iter().enumerate() {
            let s = dot_f32_unrolled(st, qv) * inv_sqrt;
            scores[i] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let cur_s = dot_f32_unrolled(&cur_norm, qv) * inv_sqrt;
        scores[n_states - 1] = cur_s;
        if cur_s > max_s {
            max_s = cur_s;
        }
        let mut sum_e = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv_sum = 1.0_f32 / sum_e.max(1e-30);
        let mut acc = vec![0.0_f32; n_embd];
        for (i, st) in blocks_norm.iter().enumerate() {
            let w = scores[i] * inv_sum;
            for (dst, &sv) in acc.iter_mut().zip(st.iter()) {
                *dst += w * sv;
            }
        }
        let w_cur = scores[n_states - 1] * inv_sum;
        for (dst, &sv) in acc.iter_mut().zip(cur_norm.iter()) {
            *dst += w_cur * sv;
        }
        outputs.push(acc);
    }
    outputs
}

fn apply_loop_control(
    cur: &[f32],
    message: &[f32],
    ctrl: &Inkling2LoopControllerParams,
    core_idx: usize,
    slot: usize,
    accel: &mut Option<&mut dyn Inkling2CausalComputeAccel>,
) -> CoreResult<Vec<f32>> {
    let n_embd = cur.len();
    let cur_n = rms_norm_no_gamma(cur, 1e-6_f32);
    let msg_n = rms_norm_no_gamma(message, 1e-6_f32);
    let mut gate_in = Vec::with_capacity(2 * n_embd);
    gate_in.extend_from_slice(&cur_n);
    gate_in.extend_from_slice(&msg_n);
    let (gain, forget) = if let Some(gpu) = accel.as_deref_mut() {
        gpu.run_loop_controller(core_idx, slot, &gate_in)?
    } else {
        let h = parallel_matvec_f32(&ctrl.ctrl_down, &gate_in, ctrl.rank, 2 * n_embd);
        let g = parallel_matvec_f32(&ctrl.ctrl_gain, &h, n_embd, ctrl.rank);
        let f = parallel_matvec_f32(&ctrl.ctrl_forget, &h, n_embd, ctrl.rank);
        (g, f)
    };
    let mut out = vec![0.0_f32; n_embd];
    for i in 0..n_embd {
        let g = gain[i].tanh();
        let f = forget[i].tanh();
        out[i] = cur[i] - f * cur[i] + g * message[i];
    }
    Ok(out)
}

fn select_top_k_sigmoid(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid_f32(l)).collect();
    let mut scored: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let b = bias.and_then(|arr| arr.get(i).copied()).unwrap_or(0.0_f32);
            (i, p + b)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k.min(scored.len()));

    let mut ids = Vec::with_capacity(scored.len());
    let mut weights = Vec::with_capacity(scored.len());
    let mut w_sum = 0.0_f32;
    for (idx, _) in scored {
        let p = probs[idx];
        ids.push(idx);
        weights.push(p);
        w_sum += p;
    }
    let denom = (w_sum + 1e-20_f32).max(1e-20_f32);
    for w in &mut weights {
        *w = (*w / denom) * scale;
    }
    (ids, weights)
}
