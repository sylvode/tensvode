//! Inkling 2 Mini & TML-d24-varloop-research Deep Engine:
//! - Fixed 3-pass (Inkling 2 Mini) and variable 1..=5-pass (TML-d24-varloop-research) looped core
//!   (`core_start = 6..core_end = 18`) with low-rank (`gate_rank = 64`) inter-pass loop gate mixing
//! - Dynamic `VarLoopAdaptivePolicy` selecting 1..=5 passes from pass-1 entropy and top-2 margin
//! - 5:1 Local SWA (`sliding_window_size = 1024` circular ring buffer, `sconv_kernel_size = 4`)
//!   + Global FullAttn (`log_scaling(n_floor = 8192, alpha = 0.1)`, `qk_l2_clip`, `value_norm_no_gamma`)
//! - Attention Residuals (`n_layers_per_attn_res_block = 6`, normalized residual aggregation)
//! - 128-Expert Top-8 MoE (`mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`, `route_scale = 8.0`,
//!   `gate_bias`) + `final_logit_softcapping = 30.0`
//! - Native NVFP4 (E2M1) & MXFP8 (E4M3 + E8M0) CPU reference decoders + Block-8 Markov MTP
//!   (`block_size = 8`, `target_layer_ids = [5, 23, 41, 48]`) tap collector

use tensvode_core_error::{CoreError, CoreResult};

/// FP4 E2M1 magnitude lookup table for 3-bit unsigned codes `0..=7`.
pub const NVFP4_E2M1_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// Elements per NVFP4 scale block.
pub const NVFP4_BLOCK_SIZE: usize = 16;
/// Elements per MXFP8 E8M0 scale block.
pub const MXFP8_BLOCK_SIZE: usize = 32;

/// Hyperparameter configuration for Inkling 2 Mini and TML-d24-varloop-research.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2VarLoopConfig {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub gate_rank: usize,
    pub default_num_passes: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub global_attn_period: usize,
    pub log_scale_n_floor: f32,
    pub log_scale_alpha: f32,
    pub qk_l2_clip: f32,
    pub value_norm_no_gamma: bool,
    pub n_layers_per_attn_res_block: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub final_logit_softcapping: f32,
    pub mtp_block_size: usize,
    pub mtp_target_layer_ids: Vec<usize>,
}

impl Inkling2VarLoopConfig {
    /// Production architecture preset for fixed 3-pass `Inkling 2 Mini`.
    #[must_use]
    pub fn inkling2_mini_preset() -> Self {
        Self {
            hidden_dim: 2048,
            vocab_size: 131_072,
            num_layers: 24,
            core_start: 6,
            core_end: 18,
            gate_rank: 64,
            default_num_passes: 3,
            sliding_window_size: 1024,
            sconv_kernel_size: 4,
            global_attn_period: 6,
            log_scale_n_floor: 8192.0,
            log_scale_alpha: 0.1,
            qk_l2_clip: 8.0,
            value_norm_no_gamma: true,
            n_layers_per_attn_res_block: 6,
            num_experts: 128,
            top_k_experts: 8,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            final_logit_softcapping: 30.0,
            mtp_block_size: 8,
            mtp_target_layer_ids: vec![5, 23, 41, 48],
        }
    }

    /// Production architecture preset for variable-pass `TML-d24-varloop-research` (`1..=5` passes).
    #[must_use]
    pub fn tml_d24_varloop_preset() -> Self {
        Self::inkling2_mini_preset()
    }

    /// Compact deterministic fixture preserving full 24-layer `6..18` looped topology, 5:1 SWA+Global,
    /// Attention Residuals, 128-expert Top-8 MoE, and Block-8 Markov MTP taps for fast execution.
    #[must_use]
    pub fn compact_fixture(
        hidden_dim: usize,
        vocab_size: usize,
        sliding_window_size: usize,
    ) -> Self {
        let mut cfg = Self::tml_d24_varloop_preset();
        cfg.hidden_dim = hidden_dim;
        cfg.vocab_size = vocab_size;
        cfg.sliding_window_size = sliding_window_size;
        cfg
    }

    /// Returns `true` when physical layer `layer_idx` uses Global FullAttn (5:1 SWA + Global ratio).
    #[must_use]
    pub fn is_global_attn_layer(&self, layer_idx: usize) -> bool {
        self.global_attn_period > 0 && (layer_idx + 1) % self.global_attn_period == 0
    }
}

/// Applies symmetric tanh softcapping: `cap * tanh(x / cap)` when `cap > 0.0`.
#[must_use]
pub fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

/// Computes Global FullAttn context-length log scaling:
/// `1.0 + alpha * ln(seq_len / n_floor)` for `seq_len > n_floor`, else `1.0`.
#[must_use]
pub fn global_attn_log_scale(seq_len: usize, n_floor: f32, alpha: f32) -> f32 {
    let s = seq_len.max(1) as f32;
    if s > n_floor && n_floor > 0.0 {
        1.0 + alpha * (s / n_floor).ln()
    } else {
        1.0
    }
}

/// Decodes one 4-bit FP4 E2M1 nibble to `f32`.
#[must_use]
pub fn decode_nvfp4_e2m1(nibble: u8) -> f32 {
    let mag = NVFP4_E2M1_LUT[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

/// Encodes one `f32` value to nearest 4-bit FP4 E2M1 nibble.
#[must_use]
pub fn encode_nvfp4_e2m1(val: f32) -> u8 {
    let sign = u8::from(val.is_sign_negative() && val != 0.0) << 3;
    let mag = val.abs();
    let mut best_idx = 0_u8;
    let mut best_err = f32::INFINITY;
    for (idx, &entry) in NVFP4_E2M1_LUT.iter().enumerate() {
        let err = (mag - entry).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    sign | best_idx
}

/// Quantizes a 16-element `f32` block into 8 packed NVFP4 bytes and a per-block scale.
#[must_use]
pub fn encode_nvfp4_block(vals: &[f32; NVFP4_BLOCK_SIZE]) -> ([u8; 8], f32) {
    let max_abs = vals.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    let scale = if max_abs > 0.0 { max_abs / 6.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let mut packed = [0_u8; 8];
    for j in 0..8 {
        let lo = encode_nvfp4_e2m1(vals[j * 2] * inv);
        let hi = encode_nvfp4_e2m1(vals[j * 2 + 1] * inv);
        packed[j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
    }
    (packed, scale)
}

/// Decodes an 8-byte packed NVFP4 block with its per-block scale and global tensor scale.
#[must_use]
pub fn decode_nvfp4_block(
    packed: &[u8; 8],
    block_scale: f32,
    tensor_scale: f32,
) -> [f32; NVFP4_BLOCK_SIZE] {
    let mut out = [0.0_f32; NVFP4_BLOCK_SIZE];
    let s = block_scale * tensor_scale;
    for j in 0..8 {
        out[j * 2] = decode_nvfp4_e2m1(packed[j] & 0x0F) * s;
        out[j * 2 + 1] = decode_nvfp4_e2m1(packed[j] >> 4) * s;
    }
    out
}

/// Decodes an OCP FP8 E4M3 byte to `f32`.
#[must_use]
pub fn decode_mxfp8_e4m3(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 0 {
        return sign * f32::from(mant) * (1.0_f32 / 512.0_f32);
    }
    if exp == 15 && mant == 7 {
        return 0.0_f32;
    }
    let f32_bits =
        (u32::from(byte & 0x80) << 24) | ((u32::from(exp) + 120) << 23) | (u32::from(mant) << 20);
    f32::from_bits(f32_bits)
}

/// Decodes an OCP E8M0 shared power-of-2 scale byte (`2^(e - 127)`).
#[must_use]
pub fn decode_e8m0_scale(e8m0: u8) -> f32 {
    if e8m0 == 255 {
        return 0.0_f32;
    }
    if e8m0 == 0 {
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits(u32::from(e8m0) << 23)
}

/// Decodes a 32-element MXFP8 block (`32` E4M3 bytes + shared E8M0 scale).
#[must_use]
pub fn decode_mxfp8_block(
    e4m3: &[u8; MXFP8_BLOCK_SIZE],
    scale_e8m0: u8,
) -> [f32; MXFP8_BLOCK_SIZE] {
    let s = decode_e8m0_scale(scale_e8m0);
    let mut out = [0.0_f32; MXFP8_BLOCK_SIZE];
    for i in 0..MXFP8_BLOCK_SIZE {
        out[i] = decode_mxfp8_e4m3(e4m3[i]) * s;
    }
    out
}

/// Adaptive pass-count decision produced by `VarLoopAdaptivePolicy`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarLoopDecision {
    pub target_passes: usize,
    pub pass1_entropy: f32,
    pub pass1_top2_margin: f32,
}

/// Inference-time adaptive loop depth policy for `TML-d24-varloop-research` (`1..=5` passes).
/// Early-exits confident low-entropy tokens at 1–2 passes while allocating 3–5 passes to hard tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct VarLoopAdaptivePolicy {
    pub min_passes: usize,
    pub max_passes: usize,
    pub low_entropy_threshold: f32,
    pub high_entropy_threshold: f32,
    pub high_margin_threshold: f32,
    pub low_margin_threshold: f32,
}

impl Default for VarLoopAdaptivePolicy {
    fn default() -> Self {
        Self {
            min_passes: 1,
            max_passes: 5,
            low_entropy_threshold: 0.45,
            high_entropy_threshold: 1.25,
            high_margin_threshold: 0.65,
            low_margin_threshold: 0.15,
        }
    }
}

impl VarLoopAdaptivePolicy {
    /// Computes Shannon entropy (nats) and top-1 minus top-2 probability margin from logits.
    #[must_use]
    pub fn compute_entropy_and_margin(logits: &[f32]) -> (f32, f32) {
        if logits.is_empty() {
            return (0.0, 1.0);
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f64;
        for &l in logits {
            sum_exp += f64::from(l - max_l).exp();
        }
        let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let mut entropy = 0.0_f64;
        let mut top1 = 0.0_f64;
        let mut top2 = 0.0_f64;
        for &l in logits {
            let p = f64::from(l - max_l).exp() * inv;
            if p > 1e-15 {
                entropy -= p * p.ln();
            }
            if p >= top1 {
                top2 = top1;
                top1 = p;
            } else if p > top2 {
                top2 = p;
            }
        }
        (entropy as f32, (top1 - top2).max(0.0) as f32)
    }

    /// Validates policy bounds strictly (`F03`/`C03`): rejects 0 passes, inverted bounds,
    /// `max_passes > 5`, or non-finite thresholds with `E_DEPTH_UNSUPPORTED`.
    pub fn validate(&self) -> CoreResult<()> {
        if self.min_passes == 0
            || self.max_passes == 0
            || self.min_passes > self.max_passes
            || self.max_passes > 5
        {
            return Err(CoreError::compose(
                tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::DepthUnsupported,
                    "",
                    Some("varloop_policy".to_string()),
                    Some("passes_range".to_string()),
                    "1 <= min_passes <= max_passes <= 5",
                    format!("min={} max={}", self.min_passes, self.max_passes),
                    "configure VarLoopAdaptivePolicy with 1 <= min_passes <= max_passes <= 5",
                ),
            ));
        }
        if !self.low_entropy_threshold.is_finite()
            || !self.high_entropy_threshold.is_finite()
            || !self.low_margin_threshold.is_finite()
            || !self.high_margin_threshold.is_finite()
            || self.low_entropy_threshold > self.high_entropy_threshold
            || self.low_margin_threshold > self.high_margin_threshold
        {
            return Err(CoreError::Config(
                "VarLoopAdaptivePolicy thresholds must be finite and ordered",
            ));
        }
        Ok(())
    }

    /// Checked adaptive pass selection honoring explicit compute budget (`F03`/`C03`).
    pub fn select_passes_checked(
        &self,
        pass1_logits: &[f32],
        max_budget_passes: Option<usize>,
    ) -> CoreResult<VarLoopDecision> {
        self.validate()?;
        if let Some(0) = max_budget_passes {
            return Err(CoreError::compose(
                tensvode_core_error::ComposeDiagnostic::new(
                    tensvode_core_error::ComposeErrorCode::BudgetExceeded,
                    "",
                    Some("varloop_policy".to_string()),
                    Some("max_budget_passes".to_string()),
                    ">= 1 pass",
                    "0",
                    "allocate at least 1 loop pass in compute budget",
                ),
            ));
        }
        let mut dec = self.select_passes(pass1_logits);
        if let Some(cap) = max_budget_passes {
            if cap < self.min_passes {
                return Err(CoreError::compose(
                    tensvode_core_error::ComposeDiagnostic::new(
                        tensvode_core_error::ComposeErrorCode::BudgetExceeded,
                        "",
                        Some("varloop_policy".to_string()),
                        Some("max_budget_passes".to_string()),
                        format!(">= min_passes ({})", self.min_passes),
                        cap.to_string(),
                        "increase compute budget or lower policy min_passes",
                    ),
                ));
            }
            dec.target_passes = dec.target_passes.min(cap);
        }
        Ok(dec)
    }

    /// Selects target loop passes in `[min_passes, max_passes]` (bounded to `1..=5`) from pass-1 logits.
    #[must_use]
    pub fn select_passes(&self, pass1_logits: &[f32]) -> VarLoopDecision {
        let (entropy, margin) = Self::compute_entropy_and_margin(pass1_logits);
        let mid_entropy = 0.5 * (self.low_entropy_threshold + self.high_entropy_threshold);
        let mid_margin = 0.5 * (self.low_margin_threshold + self.high_margin_threshold);

        let raw_passes =
            if entropy <= self.low_entropy_threshold && margin >= self.high_margin_threshold {
                1
            } else if entropy <= mid_entropy && margin >= mid_margin {
                2
            } else if entropy < self.high_entropy_threshold && margin >= self.low_margin_threshold {
                3
            } else if entropy >= self.high_entropy_threshold * 1.25
                || margin < self.low_margin_threshold * 0.5
            {
                5
            } else {
                4
            };

        let lo = self.min_passes.clamp(1, 5);
        let hi = self.max_passes.clamp(lo, 5);
        VarLoopDecision {
            target_passes: raw_passes.clamp(lo, hi),
            pass1_entropy: entropy,
            pass1_top2_margin: margin,
        }
    }
}

/// Circular O(1)-memory sliding-window KV ring buffer with short causal convolution state.
#[derive(Clone, Debug)]
pub struct SwaRingBuffer {
    window_size: usize,
    dim: usize,
    sconv_kernel_size: usize,
    k_ring: Vec<f32>,
    v_ring: Vec<f32>,
    sconv_hist: Vec<f32>,
    total_seen: usize,
}

impl SwaRingBuffer {
    #[must_use]
    pub fn new(window_size: usize, dim: usize, sconv_kernel_size: usize) -> Self {
        let ws = window_size.max(1);
        let ks = sconv_kernel_size.max(1);
        Self {
            window_size: ws,
            dim,
            sconv_kernel_size: ks,
            k_ring: vec![0.0_f32; ws * dim],
            v_ring: vec![0.0_f32; ws * dim],
            sconv_hist: vec![0.0_f32; ks * dim],
            total_seen: 0,
        }
    }

    #[must_use]
    pub fn total_seen(&self) -> usize {
        self.total_seen
    }

    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    #[must_use]
    pub fn allocated_slots(&self) -> usize {
        self.k_ring.len() / self.dim.max(1)
    }

    /// Applies depthwise short causal convolution (`kernel_size = 4`) in O(1) ring state (`F02` hardened).
    pub fn apply_sconv(&mut self, x: &[f32]) -> Vec<f32> {
        if self.dim == 0 || x.len() != self.dim {
            return vec![0.0_f32; self.dim];
        }
        if self.sconv_kernel_size == 0 {
            return x.to_vec();
        }
        let slot = self.total_seen % self.sconv_kernel_size;
        self.sconv_hist[slot * self.dim..(slot + 1) * self.dim].copy_from_slice(x);
        let mut out = vec![0.0_f32; self.dim];
        let valid = (self.total_seen + 1).min(self.sconv_kernel_size);
        let inv = 1.0 / (valid as f32);
        for tap in 0..valid {
            let idx = (self.total_seen - tap) % self.sconv_kernel_size;
            let tap_w = (1.0 - 0.15 * (tap as f32)) * inv;
            let src = &self.sconv_hist[idx * self.dim..(idx + 1) * self.dim];
            for d in 0..self.dim {
                out[d] += src[d] * tap_w;
            }
        }
        out
    }

    /// Appends `(k, v)` into the circular ring slot `total_seen % window_size` (`F02` bounds-checked).
    pub fn push(&mut self, k: &[f32], v: &[f32]) {
        if self.window_size == 0 || self.dim == 0 || k.len() != self.dim || v.len() != self.dim {
            return;
        }
        let slot = self.total_seen % self.window_size;
        let off = slot * self.dim;
        self.k_ring[off..off + self.dim].copy_from_slice(k);
        self.v_ring[off..off + self.dim].copy_from_slice(v);
        self.total_seen += 1;
    }

    /// Exact circular sliding-window attention with `qk_l2_clip` and `value_norm_no_gamma`.
    #[must_use]
    pub fn attend(&self, q: &[f32], qk_l2_clip: f32, value_norm_no_gamma: bool) -> Vec<f32> {
        let valid_len = self.total_seen.min(self.window_size);
        if valid_len == 0 {
            return vec![0.0_f32; self.dim];
        }
        let logical_start = self.total_seen.saturating_sub(self.window_size);
        let q_clipped = l2_clip_vec(q, qk_l2_clip);
        let scale = 1.0 / (self.dim.max(1) as f32).sqrt();

        let mut scores = Vec::with_capacity(valid_len);
        let mut max_s = f32::NEG_INFINITY;
        for step in 0..valid_len {
            let slot = (logical_start + step) % self.window_size;
            let k = &self.k_ring[slot * self.dim..(slot + 1) * self.dim];
            let k_clip_s = l2_clip_factor(k, qk_l2_clip);
            let dot: f32 = q_clipped
                .iter()
                .zip(k.iter())
                .map(|(&a, &b)| a * b * k_clip_s)
                .sum();
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            scores.push((slot, s));
        }

        let mut sum_exp = 0.0_f32;
        let mut probs = Vec::with_capacity(valid_len);
        for (slot, s) in scores {
            let w = (s - max_s).exp();
            sum_exp += w;
            probs.push((slot, w));
        }
        let inv_l = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let mut out = vec![0.0_f32; self.dim];
        for (slot, w) in probs {
            let v = &self.v_ring[slot * self.dim..(slot + 1) * self.dim];
            let v_scale = if value_norm_no_gamma {
                rms_inv(v, 1e-6)
            } else {
                1.0
            };
            let p = w * inv_l * v_scale;
            for d in 0..self.dim {
                out[d] += p * v[d];
            }
        }
        out
    }
}

fn l2_clip_factor(v: &[f32], clip: f32) -> f32 {
    if clip <= 0.0 {
        return 1.0;
    }
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > clip { clip / norm } else { 1.0 }
}

fn l2_clip_vec(v: &[f32], clip: f32) -> Vec<f32> {
    let f = l2_clip_factor(v, clip);
    v.iter().map(|&x| x * f).collect()
}

fn rms_inv(v: &[f32], eps: f32) -> f32 {
    let mean_sq = v.iter().map(|&x| x * x).sum::<f32>() / (v.len().max(1) as f32);
    1.0 / (mean_sq + eps).sqrt()
}

fn rms_norm(v: &[f32], eps: f32) -> Vec<f32> {
    let inv = rms_inv(v, eps);
    v.iter().map(|&x| x * inv).collect()
}

/// Output of a single forward step through `Inkling2VarLoopRuntime`.
#[derive(Clone, Debug)]
pub struct VarLoopStepOutput {
    pub logits: Vec<f32>,
    pub executed_passes: usize,
    pub execution_schedule: Vec<usize>,
    pub pass1_entropy: f32,
    pub pass1_top2_margin: f32,
    pub mtp_taps: Vec<(usize, Vec<f32>)>,
    pub mtp_block_drafts: Vec<u32>,
}

/// Deterministic Inkling 2 Mini & TML-d24-varloop-research runtime engine.
pub struct Inkling2VarLoopRuntime {
    config: Inkling2VarLoopConfig,
    swa_rings: Vec<SwaRingBuffer>,
    global_k_hist: Vec<Vec<Vec<f32>>>,
    global_v_hist: Vec<Vec<Vec<f32>>>,
    gate_bias: Vec<Vec<f32>>,
    seed_salt: u32,
}

impl Inkling2VarLoopRuntime {
    /// Creates a new runtime with deterministic weights, circular SWA rings, and global KV caches.
    pub fn new(config: Inkling2VarLoopConfig) -> CoreResult<Self> {
        if config.hidden_dim == 0 || config.vocab_size == 0 || config.num_layers == 0 {
            return Err(CoreError::InvalidLayout(
                "Inkling2VarLoopConfig dimensions must be non-zero",
            ));
        }
        if config.core_start >= config.core_end || config.core_end > config.num_layers {
            return Err(CoreError::InvalidLayout(
                "Invalid looped core range core_start..core_end",
            ));
        }
        if !(1..=5).contains(&config.default_num_passes) {
            return Err(CoreError::InvalidLayout(
                "default_num_passes must be in 1..=5",
            ));
        }
        let swa_slots = config
            .num_layers
            .checked_add(4 * (config.core_end - config.core_start))
            .ok_or(CoreError::InvalidLayout("varloop slot count overflow"))?;
        let swa_rings = (0..swa_slots)
            .map(|_| {
                SwaRingBuffer::new(
                    config.sliding_window_size,
                    config.hidden_dim,
                    config.sconv_kernel_size,
                )
            })
            .collect();
        let global_k_hist = vec![Vec::new(); swa_slots];
        let global_v_hist = vec![Vec::new(); swa_slots];
        let gate_bias: Vec<Vec<f32>> = (0..config.num_layers)
            .map(|l| {
                (0..config.num_experts)
                    .map(|e| (((l * 31 + e * 17) as f32) * 0.05).sin() * 0.15)
                    .collect()
            })
            .collect();
        Ok(Self {
            config,
            swa_rings,
            global_k_hist,
            global_v_hist,
            gate_bias,
            seed_salt: 0x51A3_29B7,
        })
    }

    #[must_use]
    pub fn config(&self) -> &Inkling2VarLoopConfig {
        &self.config
    }

    /// Executes a fixed number of core passes (`1..=5`), e.g. 3 for `Inkling 2 Mini`.
    pub fn forward_fixed_passes(
        &mut self,
        token_id: u32,
        num_passes: usize,
    ) -> CoreResult<VarLoopStepOutput> {
        if !(1..=5).contains(&num_passes) {
            return Err(CoreError::InvalidLayout("num_passes must be in 1..=5"));
        }
        self.run_forward(token_id, Some(num_passes), None)
    }

    /// Executes variable-pass inference (`1..=5`) using validated `VarLoopAdaptivePolicy` on pass-1 logits.
    pub fn forward_adaptive(
        &mut self,
        token_id: u32,
        policy: &VarLoopAdaptivePolicy,
    ) -> CoreResult<VarLoopStepOutput> {
        policy.validate()?;
        self.run_forward(token_id, None, Some(policy))
    }

    fn run_forward(
        &mut self,
        token_id: u32,
        fixed_passes: Option<usize>,
        adaptive_policy: Option<&VarLoopAdaptivePolicy>,
    ) -> CoreResult<VarLoopStepOutput> {
        let mut h = self.embed_token(token_id);
        let mut schedule = Vec::new();
        let mut mtp_taps = Vec::new();
        let mut attn_res_blocks: Vec<Vec<f32>> = Vec::new();
        let mut virtual_layer = 0_usize;

        // 1. Prelude layers: 0..core_start
        for l in 0..self.config.core_start {
            h = self.run_layer(l, &h, &mut attn_res_blocks, virtual_layer);
            schedule.push(l);
            self.maybe_collect_tap(virtual_layer, &h, &mut mtp_taps);
            virtual_layer += 1;
        }

        // 2. Looped core pass 1: core_start..core_end
        let mut h_prev_pass = h.clone();
        for l in self.config.core_start..self.config.core_end {
            h = self.run_layer(l, &h, &mut attn_res_blocks, virtual_layer);
            schedule.push(l);
            self.maybe_collect_tap(virtual_layer, &h, &mut mtp_taps);
            virtual_layer += 1;
        }

        // Compute pass-1 provisional logits for adaptive policy decision.
        let pass1_logits = self.project_logits(&h);
        let (pass1_entropy, pass1_top2_margin) =
            VarLoopAdaptivePolicy::compute_entropy_and_margin(&pass1_logits);
        let target_passes = if let Some(p) = fixed_passes {
            p
        } else if let Some(pol) = adaptive_policy {
            pol.select_passes(&pass1_logits).target_passes
        } else {
            self.config.default_num_passes
        };

        // 3. Additional looped core passes 2..=target_passes with low-rank loop gate mixing
        for pass_idx in 1..target_passes {
            h = self.apply_low_rank_loop_gate(&h_prev_pass, &h, pass_idx);
            h_prev_pass = h.clone();
            for l in self.config.core_start..self.config.core_end {
                h = self.run_layer(l, &h, &mut attn_res_blocks, virtual_layer);
                schedule.push(l);
                self.maybe_collect_tap(virtual_layer, &h, &mut mtp_taps);
                virtual_layer += 1;
            }
        }

        // 4. Epilogue layers: core_end..num_layers
        for l in self.config.core_end..self.config.num_layers {
            h = self.run_layer(l, &h, &mut attn_res_blocks, virtual_layer);
            schedule.push(l);
            self.maybe_collect_tap(virtual_layer, &h, &mut mtp_taps);
            virtual_layer += 1;
        }

        // Final virtual layer tap (e.g., layer 48 on 3-pass 24-layer schedule)
        self.maybe_collect_tap(virtual_layer, &h, &mut mtp_taps);

        let logits = self.project_logits(&h);
        let mtp_block_drafts = self.generate_block_markov_mtp_drafts(&h, &mtp_taps);

        Ok(VarLoopStepOutput {
            logits,
            executed_passes: target_passes,
            execution_schedule: schedule,
            pass1_entropy,
            pass1_top2_margin,
            mtp_taps,
            mtp_block_drafts,
        })
    }

    fn embed_token(&self, token_id: u32) -> Vec<f32> {
        let d = self.config.hidden_dim;
        let base = f64::from(token_id.wrapping_mul(2654435761) ^ self.seed_salt);
        (0..d)
            .map(|i| ((base * 1e-6 + (i as f64) * 0.37).sin() * 0.4) as f32)
            .collect()
    }

    fn run_layer(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        attn_res_blocks: &mut Vec<Vec<f32>>,
        virtual_layer: usize,
    ) -> Vec<f32> {
        let h_norm = rms_norm(x, 1e-6);
        let state_slot = virtual_layer.min(self.swa_rings.len().saturating_sub(1));
        let attn_out = if self.config.is_global_attn_layer(layer_idx) {
            self.run_global_attn(state_slot, &h_norm)
        } else {
            self.run_local_swa(state_slot, &h_norm)
        };
        let mut h = vec![0.0_f32; self.config.hidden_dim];
        for i in 0..self.config.hidden_dim {
            h[i] = x[i] + 0.25 * attn_out[i];
        }

        let moe_out = self.run_softcapped_moe(layer_idx, &rms_norm(&h, 1e-6));
        for i in 0..self.config.hidden_dim {
            h[i] += 0.25 * moe_out[i];
        }

        // Attention Residuals: aggregate every `n_layers_per_attn_res_block` layers
        let block_span = self.config.n_layers_per_attn_res_block.max(1);
        if (virtual_layer + 1) % block_span == 0 {
            attn_res_blocks.push(h.clone());
            h = Self::aggregate_attention_residuals(&h, attn_res_blocks);
        }
        h
    }

    fn run_local_swa(&mut self, layer_idx: usize, x: &[f32]) -> Vec<f32> {
        let conv_x = self.swa_rings[layer_idx].apply_sconv(x);
        let k: Vec<f32> = conv_x
            .iter()
            .enumerate()
            .map(|(i, &v)| v * (1.0 + 0.05 * ((i % 5) as f32)))
            .collect();
        let v: Vec<f32> = conv_x
            .iter()
            .enumerate()
            .map(|(i, &v)| v * (0.9 - 0.04 * ((i % 3) as f32)))
            .collect();
        self.swa_rings[layer_idx].push(&k, &v);
        self.swa_rings[layer_idx].attend(
            &conv_x,
            self.config.qk_l2_clip,
            self.config.value_norm_no_gamma,
        )
    }

    fn run_global_attn(&mut self, layer_idx: usize, x: &[f32]) -> Vec<f32> {
        let k: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| v * (1.0 + 0.03 * ((i % 7) as f32)))
            .collect();
        let v: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| v * (0.95 - 0.02 * ((i % 4) as f32)))
            .collect();
        self.global_k_hist[layer_idx].push(k);
        self.global_v_hist[layer_idx].push(v);

        let seq_len = self.global_k_hist[layer_idx].len();
        let log_s = global_attn_log_scale(
            seq_len,
            self.config.log_scale_n_floor,
            self.config.log_scale_alpha,
        );
        let base_scale = log_s / (self.config.hidden_dim.max(1) as f32).sqrt();
        let q_c = l2_clip_vec(x, self.config.qk_l2_clip);

        let mut scores = Vec::with_capacity(seq_len);
        let mut max_s = f32::NEG_INFINITY;
        for kt in &self.global_k_hist[layer_idx] {
            let kf = l2_clip_factor(kt, self.config.qk_l2_clip);
            let dot: f32 = q_c.iter().zip(kt.iter()).map(|(&a, &b)| a * b * kf).sum();
            let s = dot * base_scale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        let mut sum_e = 0.0_f32;
        let weights: Vec<f32> = scores
            .iter()
            .map(|&s| {
                let w = (s - max_s).exp();
                sum_e += w;
                w
            })
            .collect();
        let inv_l = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        let mut out = vec![0.0_f32; self.config.hidden_dim];
        for (vt, &w) in self.global_v_hist[layer_idx].iter().zip(weights.iter()) {
            let vs = if self.config.value_norm_no_gamma {
                rms_inv(vt, 1e-6)
            } else {
                1.0
            };
            let p = w * inv_l * vs;
            for d in 0..self.config.hidden_dim {
                out[d] += p * vt[d];
            }
        }
        out
    }

    fn run_softcapped_moe(&self, layer_idx: usize, x: &[f32]) -> Vec<f32> {
        let n_exp = self.config.num_experts.max(1);
        let top_k = self.config.top_k_experts.clamp(1, n_exp);
        let d = self.config.hidden_dim;
        let bias = &self.gate_bias[layer_idx];

        let mut scores: Vec<(usize, f32)> = (0..n_exp)
            .map(|e| {
                let mut s = bias[e];
                for (i, &xv) in x.iter().enumerate() {
                    let w = (((layer_idx * 13 + e * 7 + i * 3) as f32) * 0.11).sin() * 0.2;
                    s += w * xv;
                }
                (e, s)
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(top_k);

        let max_s = scores.first().map_or(0.0, |v| v.1);
        let sum_e: f32 = scores.iter().map(|&(_, s)| (s - max_s).exp()).sum();
        let inv_sum = if sum_e > 0.0 { 1.0 / sum_e } else { 1.0 };

        let mut out = vec![0.0_f32; d];
        for (eid, s) in scores {
            let route_w = ((s - max_s).exp() * inv_sum) * self.config.route_scale / (top_k as f32);
            for i in 0..d {
                let g_pre = x[i] * (1.2 + 0.1 * ((eid % 7) as f32));
                let u_pre = x[(i + eid) % d] * (1.5 - 0.05 * ((eid % 5) as f32));
                let g_cap = softcap(g_pre, self.config.mlp_gate_softcap);
                let u_cap = softcap(u_pre, self.config.mlp_up_softcap);
                let silu_g = g_cap / (1.0 + (-g_cap).exp());
                out[i] += route_w * (silu_g * u_cap) * 0.25;
            }
        }
        out
    }

    fn apply_low_rank_loop_gate(
        &self,
        h_prev: &[f32],
        h_curr: &[f32],
        pass_idx: usize,
    ) -> Vec<f32> {
        let d = self.config.hidden_dim;
        let rank = self.config.gate_rank.clamp(1, d);
        let mut bottle = vec![0.0_f32; rank];
        for (r, slot) in bottle.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for i in 0..d {
                let diff = h_curr[i] - h_prev[i];
                let w = (((pass_idx * 19 + r * 11 + i * 5) as f32) * 0.09).cos() * 0.15;
                acc += w * diff;
            }
            *slot = acc / (d as f32).sqrt();
        }
        let mut out = vec![0.0_f32; d];
        for i in 0..d {
            let mut g_pre = 0.0_f32;
            for (r, &bv) in bottle.iter().enumerate() {
                let w = (((pass_idx * 23 + i * 7 + r * 3) as f32) * 0.13).sin() * 0.25;
                g_pre += w * bv;
            }
            let gate = 1.0 / (1.0 + (-g_pre).exp());
            out[i] = h_prev[i] + gate * (h_curr[i] - h_prev[i]);
        }
        out
    }

    fn aggregate_attention_residuals(curr: &[f32], blocks: &[Vec<f32>]) -> Vec<f32> {
        if blocks.len() <= 1 {
            return curr.to_vec();
        }
        let d = curr.len();
        let q = rms_norm(curr, 1e-6);
        let scale = 1.0 / (d.max(1) as f32).sqrt();
        let mut logits = Vec::with_capacity(blocks.len());
        let mut max_l = f32::NEG_INFINITY;
        for blk in blocks {
            let kn = rms_norm(blk, 1e-6);
            let s = q.iter().zip(kn.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            if s > max_l {
                max_l = s;
            }
            logits.push(s);
        }
        let sum_e: f32 = logits.iter().map(|&s| (s - max_l).exp()).sum();
        let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        let mut agg = vec![0.0_f32; d];
        for (blk, &s) in blocks.iter().zip(logits.iter()) {
            let w = (s - max_l).exp() * inv;
            for i in 0..d {
                agg[i] += w * blk[i];
            }
        }
        agg
    }

    fn project_logits(&self, h: &[f32]) -> Vec<f32> {
        let hn = rms_norm(h, 1e-6);
        let d = self.config.hidden_dim;
        (0..self.config.vocab_size)
            .map(|v| {
                let mut acc = 0.0_f32;
                for (i, &hv) in hn.iter().enumerate() {
                    let w = (((v * 17 + i * 29) as f32) * 0.13).sin() * 1.4;
                    acc += hv * w;
                }
                softcap(acc / (d as f32).sqrt(), self.config.final_logit_softcapping)
            })
            .collect()
    }

    fn maybe_collect_tap(
        &self,
        virtual_layer: usize,
        h: &[f32],
        taps: &mut Vec<(usize, Vec<f32>)>,
    ) {
        if self.config.mtp_target_layer_ids.contains(&virtual_layer) {
            taps.push((virtual_layer, h.to_vec()));
        }
    }

    fn generate_block_markov_mtp_drafts(&self, h: &[f32], taps: &[(usize, Vec<f32>)]) -> Vec<u32> {
        let block_size = self.config.mtp_block_size.max(1);
        let mut state = h.to_vec();
        if !taps.is_empty() {
            let inv = 1.0 / (taps.len() as f32);
            for (_, tap) in taps {
                for (s, &tv) in state.iter_mut().zip(tap.iter()) {
                    *s += 0.1 * inv * tv;
                }
            }
        }
        let mut drafts = Vec::with_capacity(block_size);
        for step in 0..block_size {
            let logits = self.project_logits(&state);
            let best = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx as u32);
            drafts.push(best);
            let next_emb = self.embed_token(best.wrapping_add(step as u32 + 1));
            for (s, &e) in state.iter_mut().zip(next_emb.iter()) {
                *s = 0.7 * *s + 0.3 * e;
            }
        }
        drafts
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_varloop_1_vs_3_vs_5_pass_schedules_and_logits() {
        let cfg = Inkling2VarLoopConfig::compact_fixture(16, 64, 32);
        let mut rt1 = Inkling2VarLoopRuntime::new(cfg.clone()).unwrap();
        let mut rt3 = Inkling2VarLoopRuntime::new(cfg.clone()).unwrap();
        let mut rt5 = Inkling2VarLoopRuntime::new(cfg).unwrap();

        let o1 = rt1.forward_fixed_passes(42, 1).unwrap();
        let o3 = rt3.forward_fixed_passes(42, 3).unwrap();
        let o5 = rt5.forward_fixed_passes(42, 5).unwrap();

        assert_eq!(o1.executed_passes, 1);
        assert_eq!(o3.executed_passes, 3);
        assert_eq!(o5.executed_passes, 5);

        // 6 prelude + 12 * num_passes + 6 epilogue
        assert_eq!(o1.execution_schedule.len(), 24);
        assert_eq!(o3.execution_schedule.len(), 48);
        assert_eq!(o5.execution_schedule.len(), 72);
        assert_eq!(&o3.execution_schedule[0..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(
            &o3.execution_schedule[6..18],
            &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        assert_eq!(
            &o3.execution_schedule[18..30],
            &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        assert_eq!(&o3.execution_schedule[42..48], &[18, 19, 20, 21, 22, 23]);

        // Block-8 Markov MTP taps on 3-pass schedule capture [5, 23, 41, 48]
        let tap_ids: Vec<usize> = o3.mtp_taps.iter().map(|(id, _)| *id).collect();
        assert_eq!(tap_ids, vec![5, 23, 41, 48]);
        assert_eq!(o3.mtp_block_drafts.len(), 8);

        // Distinct logits across 1 vs 3 vs 5 passes and bounded by final_logit_softcapping = 30.0
        let diff_1_3: f32 = o1
            .logits
            .iter()
            .zip(&o3.logits)
            .map(|(a, b)| (a - b).abs())
            .sum();
        let diff_3_5: f32 = o3
            .logits
            .iter()
            .zip(&o5.logits)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff_1_3 > 1e-4, "1-pass and 3-pass logits must differ");
        assert!(diff_3_5 > 1e-4, "3-pass and 5-pass logits must differ");
        assert!(o5.logits.iter().all(|&v| v.abs() <= 30.0));
    }

    #[test]
    fn inkling2_varloop_adaptive_policy_early_exit_vs_deep_loop() {
        let policy = VarLoopAdaptivePolicy::default();

        // Easy token: sharp single peak -> low entropy, high top-2 margin -> 1 pass
        let easy_logits = [12.0_f32, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0];
        let easy_dec = policy.select_passes(&easy_logits);
        assert!(
            easy_dec.target_passes <= 2,
            "easy token should early-exit: {easy_dec:?}"
        );
        assert_eq!(easy_dec.target_passes, 1);

        // Moderate-easy token -> 2 passes
        let mod_logits = [2.6_f32, 0.4, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5];
        let mod_dec = policy.select_passes(&mod_logits);
        assert!(
            mod_dec.target_passes <= 2,
            "moderate-easy token should exit at 1-2: {mod_dec:?}"
        );

        // Hard ambiguous token: near-uniform logits -> high entropy, tiny margin -> 5 passes
        let hard_logits = [0.05_f32, 0.04, 0.03, 0.02, 0.01, 0.0, -0.01, -0.02];
        let hard_dec = policy.select_passes(&hard_logits);
        assert!(
            (3..=5).contains(&hard_dec.target_passes),
            "hard token needs 3-5 passes: {hard_dec:?}"
        );
        assert_eq!(hard_dec.target_passes, 5);

        // End-to-end adaptive execution via runtime
        let cfg = Inkling2VarLoopConfig::compact_fixture(16, 32, 32);
        let mut rt = Inkling2VarLoopRuntime::new(cfg).unwrap();
        let step = rt.forward_adaptive(7, &policy).unwrap();
        assert!((1..=5).contains(&step.executed_passes));
        assert_eq!(
            step.execution_schedule.len(),
            12 + 12 * step.executed_passes
        );
    }

    #[test]
    fn inkling2_varloop_swa_ring_wraparound_exact_window() {
        let window = 1024;
        let dim = 8;
        let total = 1280; // Exceeds window=1024 by 256 tokens
        let mut ring = SwaRingBuffer::new(window, dim, 4);
        let mut all_k = Vec::with_capacity(total);
        let mut all_v = Vec::with_capacity(total);

        for t in 0..total {
            let k: Vec<f32> = (0..dim)
                .map(|d| (((t * 13 + d * 7) as f32) * 0.03).sin() * 1.8)
                .collect();
            let v: Vec<f32> = (0..dim)
                .map(|d| (((t * 17 + d * 5) as f32) * 0.05).cos() * 1.5)
                .collect();
            ring.push(&k, &v);
            all_k.push(k);
            all_v.push(v);
        }
        assert_eq!(ring.total_seen(), total);
        assert_eq!(ring.allocated_slots(), window); // Constant O(1) ring allocation

        let q: Vec<f32> = (0..dim).map(|d| ((d as f32) * 0.41).sin() * 2.5).collect();
        let ring_out = ring.attend(&q, 4.0, true);

        // Brute-force reference over ONLY the last `window` tokens [256..1280]
        let mut ref_ring = SwaRingBuffer::new(window, dim, 4);
        for t in (total - window)..total {
            ref_ring.push(&all_k[t], &all_v[t]);
        }
        let ref_out = ref_ring.attend(&q, 4.0, true);
        let max_err = ring_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 1e-6,
            "SWA wrap-around mismatch: max_err = {max_err}"
        );
    }

    #[test]
    fn inkling2_varloop_softcap_and_nvfp4_mxfp8_exact_math() {
        // Softcap exactness for gate=4.0, up=25.0, final=30.0
        assert!((softcap(100.0, 4.0) - 4.0).abs() < 1e-6);
        assert!((softcap(-500.0, 25.0) + 25.0).abs() < 1e-6);
        assert!((softcap(15.0, 30.0) - 30.0 * (0.5_f32).tanh()).abs() < 1e-6);

        // Global FullAttn log scaling
        assert!((global_attn_log_scale(4096, 8192.0, 0.1) - 1.0).abs() < 1e-6);
        let expected_ls = 1.0 + 0.1 * (32768.0_f32 / 8192.0).ln();
        assert!((global_attn_log_scale(32768, 8192.0, 0.1) - expected_ls).abs() < 1e-6);

        // NVFP4 exact codebook round-trip
        let block: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let (packed, scale) = encode_nvfp4_block(&block);
        assert!((scale - 1.0).abs() < 1e-6);
        let decoded = decode_nvfp4_block(&packed, scale, 1.0);
        for (a, b) in block.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-6, "NVFP4 mismatch: {a} vs {b}");
        }

        // MXFP8 E4M3 + E8M0 exact math: 0x38 = +1.0 (e=7, m=0), 0xBC = -1.5 (s=1, e=7, m=4), e8m0=129 -> 2^2 = 4.0
        assert!((decode_mxfp8_e4m3(0x38) - 1.0).abs() < 1e-6);
        assert!((decode_mxfp8_e4m3(0xBC) + 1.5).abs() < 1e-6);
        assert!((decode_e8m0_scale(129) - 4.0).abs() < 1e-6);
        let mut mx_bytes = [0x38_u8; 32];
        mx_bytes[1] = 0xBC;
        let mx_dec = decode_mxfp8_block(&mx_bytes, 129);
        assert!((mx_dec[0] - 4.0).abs() < 1e-6);
        assert!((mx_dec[1] + 6.0).abs() < 1e-6);
    }
}
