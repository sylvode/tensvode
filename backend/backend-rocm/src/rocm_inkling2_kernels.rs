//! Public `Inkling-2` TVQPACK v5 model/layer/loop descriptors and self-contained header-free HIP C++
//! device kernels (`BF16` projections, `AttnRes` depth mixing, `VarLoop` cross-pass controllers,
//! causal short convolutions, Q/K/Rel L2 clipping + V RMSNorm + `tau` log-scale, SWA 1024-ring &
//! 1M global causal GQA with virtual zero-logit sink, Top-K sigmoid router, per-projection
//! `tag=1` Q4 / `tag=2` Q2 grouped SITU MoE, and softcapped masked LM-head epilogue).

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::rocm_kernels::ROCM_DEVICE_PRELUDE_CPP;

/// Default 1M-token context baseline enforced across `Inkling-2` ROCm KV states.
pub const ROCM_INKLING2_CONTEXT_BASELINE_1M: usize = 1_048_576;

pub const ROCM_INKLING2_MODULE_LABEL: &str = "tv_rocm_inkling2_causal_v1";

pub const ROCM_INKLING2_KERNEL_NAMES: &[&str] = &[
    "tv_ink2_gemv_bf16",
    "tv_ink2_rmsnorm_f32",
    "tv_ink2_embed_rmsnorm_f32",
    "tv_ink2_copy_or_add_f32",
    "tv_ink2_mix_depth_f32",
    "tv_ink2_prepare_loop_gate_in_f32",
    "tv_ink2_apply_loop_gate_f32",
    "tv_ink2_short_conv_step_f32",
    "tv_ink2_qk_clip_vnorm_f32",
    "tv_ink2_append_kv_f32",
    "tv_ink2_causal_gqa_f32",
    "tv_ink2_block_res_boundary_f32",
    "tv_ink2_router_topk_sigmoid_f32",
    "tv_ink2_moe_g32_situ_w13",
    "tv_ink2_moe_g32_w2_accum",
    "tv_ink2_logits_epilogue_f32",
];

/// Complete `Inkling-2` topology and causal autoregressive hyperparameter specification for ROCm.
#[derive(Clone, Debug, PartialEq)]
pub struct RocmInkling2ModelSpec {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub route_scale: f32,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub qk_clip: f32,
    pub relative_length: usize,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
}

impl RocmInkling2ModelSpec {
    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.num_attention_heads.saturating_mul(self.head_dim)
    }

    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_key_value_heads.saturating_mul(self.head_dim)
    }

    #[must_use]
    pub const fn effective_unpadded_vocab(&self) -> usize {
        if self.unpadded_vocab_size == 0 || self.unpadded_vocab_size > self.vocab_size {
            self.vocab_size
        } else {
            self.unpadded_vocab_size
        }
    }

    #[must_use]
    pub fn effective_slot_count(&self) -> usize {
        let start = self.loop_start.min(self.num_hidden_layers);
        let end = self.loop_end.min(self.num_hidden_layers);
        let core_len = end.saturating_sub(start);
        self.num_hidden_layers.saturating_add(
            self.num_passes
                .max(1)
                .saturating_sub(1)
                .saturating_mul(core_len),
        )
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.n_routed_experts == 0
            || self.num_experts_per_tok == 0
            || self.intermediate_size == 0
            || self.vocab_size == 0
            || self.sliding_window_size == 0
            || self.sconv_kernel_size == 0
        {
            return Err(CoreError::Config(
                "RocmInkling2ModelSpec dimensions must all be non-zero",
            ));
        }
        if self.num_key_value_heads > self.num_attention_heads
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return Err(CoreError::Config(
                "RocmInkling2ModelSpec num_attention_heads must be divisible by num_key_value_heads",
            ));
        }
        if self.loop_start > self.loop_end || self.loop_end > self.num_hidden_layers {
            return Err(CoreError::Config(
                "RocmInkling2ModelSpec loop_start..loop_end range is out of bounds",
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(CoreError::Config(
                "RocmInkling2ModelSpec rms_norm_eps must be finite and > 0",
            ));
        }
        Ok(())
    }
}

/// Validates a TVQPACK v5 expert format tag (`1` = `Group32Q4`, `2` = `Group32Q2`) and returns
/// `(expert_packed_bytes, expert_groups)` for a single `[rows, cols]` expert matrix.
pub fn validate_v5_expert_format_geometry(
    format_tag: u8,
    n_experts: usize,
    rows: usize,
    cols: usize,
    packed: &[u8],
    scales_f16: &[u16],
    label: &'static str,
) -> CoreResult<(u64, u64)> {
    if format_tag != 1 && format_tag != 2 {
        return Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            label,
            format!(
                "unsupported TVQPACK v5 MoE expert format_tag={format_tag}; expected 1 (Q4) or 2 (Q2)"
            ),
        ));
    }
    let elems = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            label,
            "expert rows*cols overflow",
        )
    })?;
    let exp_packed_bytes = if format_tag == 1 {
        elems.div_ceil(2)
    } else {
        elems.div_ceil(4)
    };
    let exp_groups = elems.div_ceil(32);
    let total_packed = n_experts.checked_mul(exp_packed_bytes).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            label,
            "slab packed byte overflow",
        )
    })?;
    let total_groups = n_experts.checked_mul(exp_groups).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            label,
            "slab scale count overflow",
        )
    })?;
    if packed.len() != total_packed || scales_f16.len() != total_groups {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            label,
            format!(
                "v5 slab size mismatch: packed {} != {total_packed} or scales {} != {total_groups}",
                packed.len(),
                scales_f16.len()
            ),
        ));
    }
    Ok((exp_packed_bytes as u64, exp_groups as u64))
}

/// Borrowed host weights for one physical `Inkling-2` layer, preserving independent `w13` and `w2`
/// TVQPACK v5 format tags (`1` = Q4 `(code - 7.5) * s`, `2` = Q2 `(code - 1.5) * s`).
#[derive(Clone, Copy, Debug)]
pub struct RocmInkling2LayerRef<'a> {
    pub w13_format_tag: u8,
    pub w13_packed: &'a [u8],
    pub w13_scales_f16: &'a [u16],
    pub w2_format_tag: u8,
    pub w2_packed: &'a [u8],
    pub w2_scales_f16: &'a [u16],
    pub is_swa: bool,
    pub rel_extent: usize,
    pub attn_norm: &'a [f32],
    pub mlp_norm: &'a [f32],
    pub wq_du: &'a [f32],
    pub wk_dv: &'a [f32],
    pub wv_dv: &'a [f32],
    pub wo_ud: &'a [f32],
    pub router_weight: &'a [f32],
    pub router_bias: &'a [f32],
    pub attn_res_query: Option<&'a [f32]>,
    pub ffn_res_query: &'a [f32],
    pub attn_q_inp_norm: Option<&'a [f32]>,
    pub attn_k_inp_norm: Option<&'a [f32]>,
    pub attn_v_inp_norm: Option<&'a [f32]>,
    pub attn_k_conv: &'a [f32],
    pub attn_v_conv: &'a [f32],
    pub attn_k_conv_proj: Option<&'a [f32]>,
    pub attn_v_conv_proj: Option<&'a [f32]>,
    pub attn_post_conv: &'a [f32],
    pub ffn_post_conv: &'a [f32],
    pub attn_sink_proj: &'a [f32],
    pub attn_gate_proj: Option<&'a [f32]>,
    pub attn_rel_proj: Option<&'a [f32]>,
    pub attn_q_clip: &'a [f32],
    pub attn_rel_clip: &'a [f32],
    pub attn_rel_bias: &'a [f32],
}

/// Borrowed `(rank, ctrl_down, ctrl_gain, ctrl_forget)` tuple for a single `VarLoop` controller slot.
pub type RocmInkling2SingleLoopCtrl<'a> = (usize, &'a [f32], &'a [f32], &'a [f32]);

/// Borrowed host weights for one looped-core `VarLoop` controller group (`[q, k, v, ffn]`).
/// Each tuple in `ctrls` holds `(rank, ctrl_down, ctrl_gain, ctrl_forget)`.
#[derive(Clone, Copy, Debug)]
pub struct RocmInkling2LoopCtrlRef<'a> {
    pub msg_query: &'a [f32],
    pub ctrls: [RocmInkling2SingleLoopCtrl<'a>; 4],
}

/// Borrowed global embedding, epilogue depth-mix, final norm, and LM-head weights for full
/// device-resident or device-streamed causal execution.
#[derive(Clone, Copy, Debug)]
pub struct RocmInkling2GlobalWeightsRef<'a> {
    pub embed_tokens: &'a [f32],
    pub embed_norm: &'a [f32],
    pub output_res_query: &'a [f32],
    pub final_norm: &'a [f32],
    pub lm_head: &'a [f32],
}

/// Output of one full causal device token step (`step_token_full_causal_device`).
#[derive(Clone, Debug, PartialEq)]
pub struct RocmInkling2CausalStepResult {
    pub loop1_hidden: Vec<f32>,
    pub final_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub writeback_applied: bool,
}

const ROCM_INKLING2_BODY_CPP: &str = r#"
extern "C" __global__ void tv_ink2_gemv_bf16(
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ float s_sum[256];
    const unsigned short* w_row = w_bf16 + (unsigned long long)row * cols;
    float acc = 0.0f;
    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        acc += tv_bf16_to_f32(w_row[c]) * x[c];
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_sum[tid] += s_sum[tid + s]; }
        __syncthreads();
    }
    if (tid == 0u) {
        out[row] = s_sum[0];
    }
}

extern "C" __global__ void tv_ink2_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int hidden,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_sq[256];
    const float* r_in = x + (unsigned long long)row * hidden;
    float* r_out = out + (unsigned long long)row * hidden;
    double sq = 0.0;
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        double v = (double)r_in[c];
        sq += v * v;
    }
    s_sq[tid] = sq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
        __syncthreads();
    }
    float inv_rms = (float)(1.0 / sqrt(s_sq[0] / (double)hidden + (double)eps));
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        r_out[c] = r_in[c] * inv_rms * weight[c];
    }
}

extern "C" __global__ void tv_ink2_embed_rmsnorm_f32(
    const unsigned short* __restrict__ embed_bf16,
    const float* __restrict__ embed_norm,
    float* __restrict__ out_cur,
    unsigned int token_id,
    unsigned int vocab_rows,
    unsigned int hidden,
    float eps
) {
    unsigned int tid_tok = (token_id < vocab_rows) ? token_id : (vocab_rows - 1u);
    const unsigned short* row = embed_bf16 + (unsigned long long)tid_tok * hidden;
    unsigned int tid = threadIdx.x;
    __shared__ double s_sq[256];
    double sq = 0.0;
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        double v = (double)tv_bf16_to_f32(row[c]);
        sq += v * v;
    }
    s_sq[tid] = sq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
        __syncthreads();
    }
    float inv_rms = (float)(1.0 / sqrt(s_sq[0] / (double)hidden + (double)eps));
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        out_cur[c] = tv_bf16_to_f32(row[c]) * inv_rms * embed_norm[c];
    }
}

extern "C" __global__ void tv_ink2_copy_or_add_f32(
    const float* a,
    const float* b,
    float* out,
    unsigned int count,
    unsigned int mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = (mode == 0u) ? a[idx] : (a[idx] + b[idx]);
    }
}

extern "C" __global__ void tv_ink2_mix_depth_f32(
    const float* __restrict__ blocks_norm,
    const float* __restrict__ cur,
    const float* __restrict__ query,
    float* __restrict__ out,
    unsigned int n_blocks,
    unsigned int n_queries,
    unsigned int hidden
) {
    unsigned int q_idx = blockIdx.x;
    if (q_idx >= n_queries) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_red[256];
    __shared__ float s_weights[65];

    double sq = 0.0;
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        double v = (double)cur[c];
        sq += v * v;
    }
    s_red[tid] = sq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_red[tid] += s_red[tid + s]; }
        __syncthreads();
    }
    float cur_inv_rms = (float)(1.0 / sqrt(s_red[0] / (double)hidden + 1.0e-6));
    float inv_sqrt_h = 1.0f / sqrtf((float)hidden);
    const float* qv = query + (unsigned long long)q_idx * hidden;

    unsigned int cap_blocks = (n_blocks <= 64u) ? n_blocks : 64u;
    for (unsigned int b = 0u; b <= cap_blocks; ++b) {
        double dot = 0.0;
        if (b < cap_blocks) {
            const float* st = blocks_norm + (unsigned long long)b * hidden;
            for (unsigned int c = tid; c < hidden; c += blockDim.x) {
                dot += (double)st[c] * (double)qv[c];
            }
        } else {
            for (unsigned int c = tid; c < hidden; c += blockDim.x) {
                dot += (double)(cur[c] * cur_inv_rms) * (double)qv[c];
            }
        }
        s_red[tid] = dot;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (tid < s) { s_red[tid] += s_red[tid + s]; }
            __syncthreads();
        }
        if (tid == 0u) {
            s_weights[b] = (float)s_red[0] * inv_sqrt_h;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float max_s = s_weights[0];
        for (unsigned int b = 1u; b <= cap_blocks; ++b) {
            if (s_weights[b] > max_s) { max_s = s_weights[b]; }
        }
        float sum_e = 0.0f;
        for (unsigned int b = 0u; b <= cap_blocks; ++b) {
            float e = expf(s_weights[b] - max_s);
            s_weights[b] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / ((sum_e > 1.0e-30f) ? sum_e : 1.0e-30f);
        for (unsigned int b = 0u; b <= cap_blocks; ++b) {
            s_weights[b] *= inv_sum;
        }
    }
    __syncthreads();

    float* dst = out + (unsigned long long)q_idx * hidden;
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int b = 0u; b < cap_blocks; ++b) {
            acc += s_weights[b] * blocks_norm[(unsigned long long)b * hidden + c];
        }
        acc += s_weights[cap_blocks] * (cur[c] * cur_inv_rms);
        dst[c] = acc;
    }
}

extern "C" __global__ void tv_ink2_prepare_loop_gate_in_f32(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    float* __restrict__ gate_in_2h,
    unsigned int hidden
) {
    unsigned int tid = threadIdx.x;
    __shared__ double s_cur[256];
    __shared__ double s_msg[256];
    double sq_c = 0.0, sq_m = 0.0;
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        double vc = (double)cur[c];
        double vm = (double)msg[c];
        sq_c += vc * vc;
        sq_m += vm * vm;
    }
    s_cur[tid] = sq_c;
    s_msg[tid] = sq_m;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_cur[tid] += s_cur[tid + s];
            s_msg[tid] += s_msg[tid + s];
        }
        __syncthreads();
    }
    float inv_c = (float)(1.0 / sqrt(s_cur[0] / (double)hidden + 1.0e-6));
    float inv_m = (float)(1.0 / sqrt(s_msg[0] / (double)hidden + 1.0e-6));
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        gate_in_2h[c] = cur[c] * inv_c;
        gate_in_2h[hidden + c] = msg[c] * inv_m;
    }
}

extern "C" __global__ void tv_ink2_apply_loop_gate_f32(
    const float* cur,
    const float* msg,
    const float* gain,
    const float* forget,
    float* out,
    unsigned int hidden
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < hidden) {
        float c = cur[idx];
        float g = tanhf(gain[idx]);
        float f = tanhf(forget[idx]);
        out[idx] = c - f * c + g * msg[idx];
    }
}

extern "C" __global__ void tv_ink2_short_conv_step_f32(
    const float* __restrict__ cur,
    const float* __restrict__ weight,
    const float* __restrict__ dyn_taps,
    float* __restrict__ hist,
    float* __restrict__ out,
    unsigned int channels,
    unsigned int n_conv,
    unsigned int head_dim,
    unsigned int has_dynamic
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    unsigned int hlen = (n_conv > 1u) ? (n_conv - 1u) : 0u;
    float mult = (has_dynamic != 0u) ? 2.0f : 1.0f;
    float scale = 1.0f / sqrtf(mult * (float)n_conv + 1.0f);
    unsigned long long h_off = (unsigned long long)c * hlen;
    unsigned long long w_off = (unsigned long long)c * n_conv;
    float cur_v = cur[c];
    float acc = 0.0f;
    for (unsigned int k = 0u; k < hlen; ++k) {
        acc += hist[h_off + k] * weight[w_off + k];
    }
    acc += cur_v * weight[w_off + hlen];
    if (has_dynamic != 0u && dyn_taps != 0 && head_dim > 0u) {
        unsigned int head = c / head_dim;
        unsigned long long t_off = (unsigned long long)head * n_conv;
        acc += cur_v * dyn_taps[t_off];
        for (unsigned int lag = 1u; lag < n_conv; ++lag) {
            unsigned int h_idx = hlen - lag;
            acc += hist[h_off + h_idx] * dyn_taps[t_off + lag];
        }
    }
    if (hlen > 1u) {
        for (unsigned int k = 0u; k + 1u < hlen; ++k) {
            hist[h_off + k] = hist[h_off + k + 1u];
        }
    }
    if (hlen > 0u) {
        hist[h_off + hlen - 1u] = cur_v;
    }
    out[c] = (cur_v + acc) * scale;
}

extern "C" __global__ void tv_ink2_qk_clip_vnorm_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    float* __restrict__ rel,
    const float* __restrict__ q_clip_scale,
    const float* __restrict__ rel_clip_scale,
    unsigned int n_head,
    unsigned int n_head_kv,
    unsigned int head_dim,
    unsigned int d_rel,
    unsigned int has_rel,
    unsigned int is_swa,
    float qk_clip,
    float rel_clip,
    float tau,
    float eps
) {
    unsigned int bid = blockIdx.x;
    unsigned int tid = threadIdx.x;
    __shared__ float s_sq[256];

    if (bid < n_head) {
        float* qs = q + (unsigned long long)bid * head_dim;
        const float* qsc = q_clip_scale + (unsigned long long)bid * head_dim;
        float sq = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
            float val = qs[d] * qsc[d];
            qs[d] = val;
            sq += val * val;
        }
        s_sq[tid] = sq;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
            __syncthreads();
        }
        float norm = sqrtf(s_sq[0]);
        float factor = (norm > qk_clip && qk_clip > 0.0f) ? (qk_clip / norm) : 1.0f;
        if (is_swa == 0u) { factor *= tau; }
        for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
            qs[d] *= factor;
        }
        __syncthreads();

        if (has_rel != 0u && rel != 0 && rel_clip_scale != 0 && d_rel > 0u) {
            float* rs = rel + (unsigned long long)bid * d_rel;
            const float* rsc = rel_clip_scale + (unsigned long long)bid * d_rel;
            float rsq = 0.0f;
            for (unsigned int d = tid; d < d_rel; d += blockDim.x) {
                float val = rs[d] * rsc[d];
                rs[d] = val;
                rsq += val * val;
            }
            s_sq[tid] = rsq;
            __syncthreads();
            for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
                if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
                __syncthreads();
            }
            float rnorm = sqrtf(s_sq[0]);
            float rfactor = (rnorm > rel_clip && rel_clip > 0.0f) ? (rel_clip / rnorm) : 1.0f;
            if (is_swa == 0u) { rfactor *= tau; }
            for (unsigned int d = tid; d < d_rel; d += blockDim.x) {
                rs[d] *= rfactor;
            }
        }
    } else if (bid < n_head + n_head_kv) {
        unsigned int kh = bid - n_head;
        float* ks = k + (unsigned long long)kh * head_dim;
        float* vs = v + (unsigned long long)kh * head_dim;
        float ksq = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
            float kv = ks[d];
            ksq += kv * kv;
        }
        s_sq[tid] = ksq;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
            __syncthreads();
        }
        float knorm = sqrtf(s_sq[0]);
        if (knorm > qk_clip && qk_clip > 0.0f) {
            float kf = qk_clip / knorm;
            for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
                ks[d] *= kf;
            }
        }
        __syncthreads();

        float vsq = 0.0f;
        for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
            float vv = vs[d];
            vsq += vv * vv;
        }
        s_sq[tid] = vsq;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
            __syncthreads();
        }
        float v_inv = 1.0f / sqrtf(s_sq[0] / (float)head_dim + eps);
        for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
            vs[d] *= v_inv;
        }
    }
}

extern "C" __global__ void tv_ink2_append_kv_f32(
    const float* __restrict__ k_vec,
    const float* __restrict__ v_vec,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    unsigned int* __restrict__ pos_cache,
    unsigned int write_slot,
    unsigned int pos,
    unsigned int kv_dim
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < kv_dim) {
        unsigned long long off = (unsigned long long)write_slot * kv_dim + idx;
        k_cache[off] = k_vec[idx];
        v_cache[off] = v_vec[idx];
    }
    if (idx == 0u) {
        pos_cache[write_slot] = pos;
    }
}

extern "C" __global__ void tv_ink2_causal_gqa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const unsigned int* __restrict__ pos_cache,
    const float* __restrict__ sinks,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_bias,
    const float* __restrict__ gate_logits,
    float* __restrict__ attn_out,
    unsigned int cache_len,
    unsigned int cur_pos,
    unsigned int n_head,
    unsigned int n_head_kv,
    unsigned int head_dim,
    unsigned int d_rel,
    unsigned int rel_extent,
    unsigned int has_rel,
    unsigned int has_gate,
    float qk_scale
) {
    unsigned int head = blockIdx.x;
    if (head >= n_head) { return; }
    unsigned int group_size = (n_head / n_head_kv) > 0u ? (n_head / n_head_kv) : 1u;
    unsigned int kh = head / group_size;
    if (kh >= n_head_kv) { kh = n_head_kv - 1u; }
    unsigned int kv_dim = n_head_kv * head_dim;

    const float* qh = q + (unsigned long long)head * head_dim;
    float sink_h = sinks[head];
    unsigned int tid = threadIdx.x;
    __shared__ float s_dot[256];
    __shared__ float s_score;

    for (unsigned int d_base = 0u; d_base < head_dim; d_base += blockDim.x) {
        unsigned int d = d_base + tid;
        float m = 0.0f;
        float l = 1.0f;
        float acc = 0.0f;

        for (unsigned int idx = 0u; idx < cache_len; ++idx) {
            unsigned long long kv_off =
                (unsigned long long)idx * kv_dim + (unsigned long long)kh * head_dim;
            float part = 0.0f;
            for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
                part += qh[i] * k_cache[kv_off + i];
            }
            s_dot[tid] = part;
            __syncthreads();
            for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
                if (tid < s) { s_dot[tid] += s_dot[tid + s]; }
                __syncthreads();
            }
            if (tid == 0u) {
                unsigned int cached_p = pos_cache[idx];
                unsigned int dist = (cur_pos >= cached_p) ? (cur_pos - cached_p) : 0u;
                float rel_b = 0.0f;
                if (has_rel != 0u && rel_q != 0 && rel_bias != 0 && dist < rel_extent) {
                    const float* rh = rel_q + (unsigned long long)head * d_rel;
                    const float* rb = rel_bias + (unsigned long long)dist * d_rel;
                    for (unsigned int r = 0u; r < d_rel; ++r) {
                        rel_b += rh[r] * rb[r];
                    }
                }
                s_score = s_dot[0] * qk_scale + rel_b - sink_h;
            }
            __syncthreads();
            float sc = s_score;
            float m_new = (sc > m) ? sc : m;
            float alpha = expf(m - m_new);
            float beta = expf(sc - m_new);
            l = l * alpha + beta;
            if (d < head_dim) {
                acc = acc * alpha + beta * v_cache[kv_off + d];
            }
            m = m_new;
            __syncthreads();
        }

        if (d < head_dim) {
            float val = acc / l;
            if (has_gate != 0u && gate_logits != 0) {
                float g = gate_logits[(unsigned long long)head * head_dim + d];
                val *= 1.0f / (1.0f + expf(-g));
            }
            attn_out[(unsigned long long)head * head_dim + d] = val;
        }
        __syncthreads();
    }
}

extern "C" __global__ void tv_ink2_block_res_boundary_f32(
    const float* __restrict__ inp_sa,
    float* __restrict__ cur_after_attn,
    float* __restrict__ blocks_norm,
    unsigned int block_slot,
    unsigned int push_block,
    unsigned int hidden
) {
    unsigned int tid = threadIdx.x;
    if (push_block != 0u) {
        __shared__ double s_sq[256];
        double sq = 0.0;
        for (unsigned int c = tid; c < hidden; c += blockDim.x) {
            double v = (double)inp_sa[c];
            sq += v * v;
        }
        s_sq[tid] = sq;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (tid < s) { s_sq[tid] += s_sq[tid + s]; }
            __syncthreads();
        }
        float inv = (float)(1.0 / sqrt(s_sq[0] / (double)hidden + 1.0e-6));
        float* dst = blocks_norm + (unsigned long long)block_slot * hidden;
        for (unsigned int c = tid; c < hidden; c += blockDim.x) {
            dst[c] = inp_sa[c] * inv;
        }
    } else {
        for (unsigned int c = tid; c < hidden; c += blockDim.x) {
            cur_after_attn[c] += inp_sa[c];
        }
    }
}

extern "C" __global__ void tv_ink2_router_topk_sigmoid_f32(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_bias,
    unsigned int* __restrict__ exp_ids,
    float* __restrict__ exp_weights,
    unsigned int n_exp,
    unsigned int top_k,
    float route_scale,
    unsigned int use_softmax
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) { return; }
    unsigned int k_eff = (top_k < n_exp) ? top_k : n_exp;
    float sm_max = -1.0e30f;
    float sm_sum = 1.0f;
    if (use_softmax != 0u) {
        for (unsigned int i = 0u; i < n_exp; ++i) {
            if (router_logits[i] > sm_max) { sm_max = router_logits[i]; }
        }
        float acc = 0.0f;
        for (unsigned int i = 0u; i < n_exp; ++i) {
            acc += expf(router_logits[i] - sm_max);
        }
        sm_sum = (acc > 1.0e-30f) ? acc : 1.0e-30f;
    }
    float w_sum = 0.0f;
    for (unsigned int slot = 0u; slot < k_eff; ++slot) {
        unsigned int best_idx = 0u;
        float best_score = -1.0e30f;
        int found = 0;
        for (unsigned int i = 0u; i < n_exp; ++i) {
            int already = 0;
            for (unsigned int prev = 0u; prev < slot; ++prev) {
                if (exp_ids[prev] == i) { already = 1; break; }
            }
            if (already != 0) { continue; }
            float p = (use_softmax != 0u)
                ? (expf(router_logits[i] - sm_max) / sm_sum)
                : (1.0f / (1.0f + expf(-router_logits[i])));
            float sc = p + ((router_bias != 0) ? router_bias[i] : 0.0f);
            if (found == 0 || sc > best_score) {
                best_score = sc;
                best_idx = i;
                found = 1;
            }
        }
        float p_win = (use_softmax != 0u)
            ? (expf(router_logits[best_idx] - sm_max) / sm_sum)
            : (1.0f / (1.0f + expf(-router_logits[best_idx])));
        exp_ids[slot] = best_idx;
        exp_weights[slot] = p_win;
        w_sum += p_win;
    }
    float denom = (w_sum + 1.0e-20f) > 1.0e-20f ? (w_sum + 1.0e-20f) : 1.0e-20f;
    for (unsigned int slot = 0u; slot < k_eff; ++slot) {
        exp_weights[slot] = (exp_weights[slot] / denom) * route_scale;
    }
}

extern "C" __global__ void tv_ink2_moe_g32_situ_w13(
    const unsigned char* __restrict__ packed_w13,
    const unsigned short* __restrict__ scales_w13_f16,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ x,
    float* __restrict__ mid,
    unsigned int top_k,
    unsigned int inter,
    unsigned int h,
    unsigned long long exp_bytes,
    unsigned long long exp_groups,
    unsigned int format_tag,
    float beta,
    float inv_beta,
    float lb,
    float inv_lb
) {
    unsigned int j = blockIdx.x;
    unsigned int slot = blockIdx.y;
    if (j >= inter || slot >= top_k) { return; }
    __shared__ float s_g[256];
    __shared__ float s_u[256];
    unsigned int tid = threadIdx.x;
    unsigned int eid = exp_ids[slot];
    const unsigned char* base = packed_w13 + (unsigned long long)eid * exp_bytes;
    const unsigned short* s_base = scales_w13_f16 + (unsigned long long)eid * exp_groups;
    unsigned long long g_base = (unsigned long long)j * h;
    unsigned long long u_base = (unsigned long long)(inter + j) * h;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (format_tag == 1u) {
        for (unsigned int c = tid; c < h; c += blockDim.x) {
            unsigned long long gi = g_base + c;
            unsigned long long ui = u_base + c;
            unsigned int gc = (gi & 1ull) ? (((unsigned int)base[gi >> 1] >> 4) & 0xFu) : ((unsigned int)base[gi >> 1] & 0xFu);
            unsigned int uc = (ui & 1ull) ? (((unsigned int)base[ui >> 1] >> 4) & 0xFu) : ((unsigned int)base[ui >> 1] & 0xFu);
            float sg = tv_f16_to_f32(s_base[gi >> 5]);
            float su = tv_f16_to_f32(s_base[ui >> 5]);
            float xv = x[c];
            acc_g += ((float)gc - 7.5f) * sg * xv;
            acc_u += ((float)uc - 7.5f) * su * xv;
        }
    } else {
        for (unsigned int c = tid; c < h; c += blockDim.x) {
            unsigned long long gi = g_base + c;
            unsigned long long ui = u_base + c;
            unsigned int gc = ((unsigned int)base[gi >> 2] >> ((gi & 3ull) << 1)) & 3u;
            unsigned int uc = ((unsigned int)base[ui >> 2] >> ((ui & 3ull) << 1)) & 3u;
            float sg = tv_f16_to_f32(s_base[gi >> 5]);
            float su = tv_f16_to_f32(s_base[ui >> 5]);
            float xv = x[c];
            acc_g += ((float)gc - 1.5f) * sg * xv;
            acc_u += ((float)uc - 1.5f) * su * xv;
        }
    }
    s_g[tid] = acc_g;
    s_u[tid] = acc_u;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_g[tid] += s_g[tid + s];
            s_u[tid] += s_u[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float gv = s_g[0];
        float uv = s_u[0];
        float sig = 1.0f / (1.0f + expf(-gv));
        float g_act = beta * tanhf(gv * inv_beta) * sig;
        float u_act = (lb > 0.0f) ? (lb * tanhf(uv * inv_lb)) : uv;
        mid[(unsigned long long)slot * inter + j] = g_act * u_act;
    }
}

extern "C" __global__ void tv_ink2_moe_g32_w2_accum(
    const unsigned char* __restrict__ packed_w2,
    const unsigned short* __restrict__ scales_w2_f16,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    const float* __restrict__ mid,
    float* __restrict__ out,
    unsigned int top_k,
    unsigned int h,
    unsigned int inter,
    unsigned long long exp_bytes,
    unsigned long long exp_groups,
    unsigned int format_tag
) {
    unsigned int row = blockIdx.x;
    if (row >= h) { return; }
    __shared__ float s_sum[256];
    unsigned int tid = threadIdx.x;
    float total = 0.0f;
    for (unsigned int slot = 0u; slot < top_k; ++slot) {
        unsigned int eid = exp_ids[slot];
        float rw = exp_weights[slot];
        const unsigned char* base = packed_w2 + (unsigned long long)eid * exp_bytes;
        const unsigned short* s_base = scales_w2_f16 + (unsigned long long)eid * exp_groups;
        const float* m_slot = mid + (unsigned long long)slot * inter;
        unsigned long long r_base = (unsigned long long)row * inter;
        float acc = 0.0f;
        if (format_tag == 1u) {
            for (unsigned int c = tid; c < inter; c += blockDim.x) {
                unsigned long long wi = r_base + c;
                unsigned int wc = (wi & 1ull) ? (((unsigned int)base[wi >> 1] >> 4) & 0xFu) : ((unsigned int)base[wi >> 1] & 0xFu);
                float sw = tv_f16_to_f32(s_base[wi >> 5]);
                acc += ((float)wc - 7.5f) * sw * m_slot[c];
            }
        } else {
            for (unsigned int c = tid; c < inter; c += blockDim.x) {
                unsigned long long wi = r_base + c;
                unsigned int wc = ((unsigned int)base[wi >> 2] >> ((wi & 3ull) << 1)) & 3u;
                float sw = tv_f16_to_f32(s_base[wi >> 5]);
                acc += ((float)wc - 1.5f) * sw * m_slot[c];
            }
        }
        s_sum[tid] = acc;
        __syncthreads();
        for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
            if (tid < s) { s_sum[tid] += s_sum[tid + s]; }
            __syncthreads();
        }
        if (tid == 0u) {
            total += rw * s_sum[0];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out[row] = total;
    }
}

extern "C" __global__ void tv_ink2_logits_epilogue_f32(
    float* __restrict__ logits,
    unsigned int vocab_size,
    unsigned int unpadded_vocab_size,
    float softcap
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vocab_size) { return; }
    if (idx >= unpadded_vocab_size) {
        logits[idx] = tv_bits_to_f32(0xff800000u);
    } else if (softcap > 0.0f) {
        logits[idx] = softcap * tanhf(logits[idx] / softcap);
    }
}
"#;

/// Builds the self-contained header-free HIP C++ source for `Inkling-2` causal execution.
#[must_use]
pub fn build_rocm_inkling2_kernels_source() -> String {
    let mut s =
        String::with_capacity(ROCM_DEVICE_PRELUDE_CPP.len() + ROCM_INKLING2_BODY_CPP.len() + 8);
    s.push_str(ROCM_DEVICE_PRELUDE_CPP);
    s.push('\n');
    s.push_str(ROCM_INKLING2_BODY_CPP);
    s
}
