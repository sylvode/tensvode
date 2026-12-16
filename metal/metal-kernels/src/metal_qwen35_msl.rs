//! Batched multi-token & fused single-token Metal Shading Language kernels for dense-FFN
//! Qwen3.5 (`general.architecture == "qwen35"`).
//!
//! Designed to pair with `metal_gemma4_kquant_msl::MSL_KQUANT_FAST_KERNELS` (`KqFastPipelines`)
//! so `Qwen3.5-4B` / `Qwen3.5-9B` run full Metal 4 NAX / `simdgroup_half8x8` batched GEMMs on
//! prefill (`Q35_PREFILL_CHUNK = 64`), register-resident multi-token Gated DeltaNet state
//! recurrence (64x DRAM traffic reduction), batched causal FP16 GQA prefill, and zero-barrier
//! serial-encoder vectorized K-Quant decode with fused residual-add + next-RMSNorm.

#![allow(dead_code)]

/// Embedded multi-token & fused single-token MSL kernel library for `Qwen35DenseRuntime`.
pub(crate) const MSL_QWEN35_DENSE_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q35_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float q35_silu(float x) { return x / (1.0f + exp(-x)); }

struct Q35NormParams {
    uint hidden_size;
    uint m_tokens;
    float eps;
    uint _pad;
};

struct Q35VecParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q35ConvMParams {
    uint channels;
    uint in_stride;
    uint kernel_size;
    uint hist_steps;
    uint step_idx;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
};

struct Q35DeltaNetMParams {
    uint num_k_heads;
    uint num_v_heads;
    uint k_dim;
    uint v_dim;
    uint z_stride;
    uint z_offset;
    uint flags;
    uint m_tokens;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q35GqaMParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos0;
    uint max_seq_len;
    uint fused_q_gate;
    uint rope_neox;
    uint m_tokens;
    float eps;
    float rope_theta;
    uint _pad;
};

inline float q35_tg_sum(
    float val, uint tid, uint tg_size, uint sg, uint lane, threadgroup float* tg_red)
{
    uint n_sg = (tg_size + 31u) >> 5u;
    val = simd_sum(val);
    if (lane == 0u) { tg_red[sg] = val; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum((tid < n_sg) ? tg_red[tid] : 0.0f);
    if (tid == 0u) { tg_red[0] = total; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tg_red[0];
}

// Multi-token RMSNorm: grid = (m_tokens, 1, 1), tg = (256, 1, 1).
kernel void tv_q35_rmsnorm_m_f32(
    device const float* In [[buffer(0)]],
    device const float* NormW [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q35NormParams& p [[buffer(3)]],
    uint mt [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (mt >= p.m_tokens) { return; }
    ulong base = ulong(mt) * ulong(p.hidden_size);
    threadgroup float tg_red[32];
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(In + base);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) { float4 v = r4[i]; s4 = fma(v, v, s4); }
        float sq = (s4.x + s4.y) + (s4.z + s4.w);
        float total = q35_tg_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.hidden_size) + p.eps);
        device const float4* w4 = reinterpret_cast<device const float4*>(NormW);
        device float4* o4 = reinterpret_cast<device float4*>(Out + base);
        for (uint i = tid; i < n4; i += tg_size) { o4[i] = r4[i] * inv_rms * w4[i]; }
    } else {
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            float v = In[base + i]; sq = fma(v, v, sq);
        }
        float total = q35_tg_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.hidden_size) + p.eps);
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            Out[base + i] = In[base + i] * inv_rms * NormW[i];
        }
    }
}

// Fused multi-token residual add (Hidden += Delta) + next RMSNorm(Hidden, NextW) -> Out.
// grid = (m_tokens, 1, 1), tg = (256, 1, 1).
kernel void tv_q35_res_add_next_norm_m_f32(
    device float* Hidden [[buffer(0)]],
    device const float* Delta [[buffer(1)]],
    device const float* NextW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Q35NormParams& p [[buffer(4)]],
    uint mt [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (mt >= p.m_tokens) { return; }
    ulong base = ulong(mt) * ulong(p.hidden_size);
    threadgroup float tg_red[32];
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device float4* h4 = reinterpret_cast<device float4*>(Hidden + base);
        device const float4* d4 = reinterpret_cast<device const float4*>(Delta + base);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) {
            float4 hv = h4[i] + d4[i];
            h4[i] = hv;
            s4 = fma(hv, hv, s4);
        }
        float sq = (s4.x + s4.y) + (s4.z + s4.w);
        float total = q35_tg_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.hidden_size) + p.eps);
        device const float4* w4 = reinterpret_cast<device const float4*>(NextW);
        device float4* o4 = reinterpret_cast<device float4*>(Out + base);
        for (uint i = tid; i < n4; i += tg_size) { o4[i] = h4[i] * inv_rms * w4[i]; }
    } else {
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            float hv = Hidden[base + i] + Delta[base + i];
            Hidden[base + i] = hv;
            sq = fma(hv, hv, sq);
        }
        float total = q35_tg_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(p.hidden_size) + p.eps);
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            Out[base + i] = Hidden[base + i] * inv_rms * NextW[i];
        }
    }
}

// Vectorized residual add fallback when no next RMSNorm follows.
// grid = (ceil(count / 256), 1, 1), tg = (256, 1, 1).
kernel void tv_q35_residual_add_m_f32(
    device float* Hidden [[buffer(0)]],
    device const float* Delta [[buffer(1)]],
    constant Q35VecParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Hidden[gid] += Delta[gid];
}

// Elementwise SwiGLU fallback for non-Q4_K FFN weights across M tokens.
kernel void tv_q35_swiglu_mul_m_f32(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q35VecParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Out[gid] = q35_silu(Gate[gid]) * Up[gid];
}

// Multi-token causal Conv1d + SiLU updating the exact rolling ring buffer in registers.
// grid = (ceil(channels / 256), 1, 1), tg = (256, 1, 1).
kernel void tv_q35_conv1d_silu_m_tok(
    device const float* QkvIn [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device float* ConvHist [[buffer(2)]],
    device float* QkvConvOut [[buffer(3)]],
    constant Q35ConvMParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) { return; }
    uint ks = p.kernel_size;
    uint k_max = ks - 1u;
    uint hs = p.hist_steps;
    ulong w_base = ulong(c) * ulong(ks);

    if (ks <= 8u) {
        float w[8];
        for (uint k = 0u; k < ks; ++k) { w[k] = ConvW[w_base + k]; }
        float h[8];
        for (uint s = 0u; s < hs; ++s) { h[s] = ConvHist[ulong(s) * ulong(p.channels) + ulong(c)]; }
        for (uint t = 0u; t < p.m_tokens; ++t) {
            uint step = p.step_idx + t;
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint k = 0u; k < k_max; ++k) {
                    uint lag = k_max - k;
                    uint slot = (lag == hs) ? (step % hs) : ((step + hs - (lag % hs)) % hs);
                    acc = fma(w[k], h[slot], acc);
                }
            }
            float x_cur = QkvIn[ulong(t) * ulong(p.in_stride) + ulong(c)];
            acc = fma(w[k_max], x_cur, acc);
            if (hs > 0u) { h[step % hs] = x_cur; }
            QkvConvOut[ulong(t) * ulong(p.channels) + ulong(c)] = q35_silu(acc);
        }
        for (uint s = 0u; s < hs; ++s) { ConvHist[ulong(s) * ulong(p.channels) + ulong(c)] = h[s]; }
    } else {
        for (uint t = 0u; t < p.m_tokens; ++t) {
            uint step = p.step_idx + t;
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint k = 0u; k < k_max; ++k) {
                    uint lag = k_max - k;
                    uint slot = (lag == hs) ? (step % hs) : ((step + hs - (lag % hs)) % hs);
                    acc = fma(ConvW[w_base + k], ConvHist[ulong(slot) * ulong(p.channels) + ulong(c)], acc);
                }
            }
            float x_cur = QkvIn[ulong(t) * ulong(p.in_stride) + ulong(c)];
            acc = fma(ConvW[w_base + k_max], x_cur, acc);
            if (hs > 0u) { ConvHist[ulong(step % hs) * ulong(p.channels) + ulong(c)] = x_cur; }
            QkvConvOut[ulong(t) * ulong(p.channels) + ulong(c)] = q35_silu(acc);
        }
    }
}

// Register-resident multi-token Gated DeltaNet recurrence + RMSNorm + SiLU/Sigmoid output gate.
// For k_dim == 128 && v_dim == 128 && tg_size == 256 (Qwen3.5-4B/9B): loads the 128x128 state
// tile into s_local[64] ONCE, processes ALL m_tokens in registers, and writes back ONCE!
// grid = (num_v_heads, 1, 1), tg = (256 or 128, 1, 1).
kernel void tv_q35_deltanet_fused_m_tok(
    device const float* QkvConv [[buffer(0)]],
    device const float* ZBuf [[buffer(1)]],
    device const float* Ba [[buffer(2)]],
    device const float* SsmA [[buffer(3)]],
    device const float* DtBias [[buffer(4)]],
    device const float* SsmNorm [[buffer(5)]],
    device float* State [[buffer(6)]],
    device float* DnOut [[buffer(7)]],
    constant Q35DeltaNetMParams& p [[buffer(8)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (vh >= p.num_v_heads) { return; }
    uint ratio = max(p.num_v_heads / p.num_k_heads, 1u);
    uint kh = ((p.flags & 2u) != 0u) ? (vh / ratio) : (vh % p.num_k_heads);
    uint k_total = p.num_k_heads * p.k_dim;
    uint v_total = p.num_v_heads * p.v_dim;
    uint conv_ch = 2u * k_total + v_total;
    uint ba_stride = 2u * p.num_v_heads;
    bool use_silu = (p.flags & 1u) != 0u;
    float ssm_a = SsmA[vh];
    float dt_b = DtBias[vh];
    float inv_sqrt_k = rsqrt(float(p.k_dim));
    ulong s_base = ulong(vh) * ulong(p.k_dim) * ulong(p.v_dim);

    threadgroup float tg_q[256];
    threadgroup float tg_k[256];
    threadgroup float tg_out[256];
    threadgroup float tg_red[256];
    threadgroup float tg_s0[32];
    threadgroup float tg_s1[32];

    if (p.k_dim == 128u && p.v_dim == 128u && tg_size == 256u) {
        uint half_k = tid >> 7u;
        uint j = tid & 127u;
        uint i_start = half_k * 64u;
        ulong col_base = s_base + ulong(i_start) * 128ul + ulong(j);
        float norm_j = SsmNorm[j];

        // Load entire 128x128 head state into per-thread registers ONCE.
        float s_local[64];
        for (uint ii = 0u; ii < 64u; ++ii) {
            s_local[ii] = State[col_base + ulong(ii) * 128ul];
        }

        for (uint t = 0u; t < p.m_tokens; ++t) {
            ulong qkv_t = ulong(t) * ulong(conv_ch);
            ulong q_base = qkv_t + ulong(kh * 128u);
            ulong k_base = qkv_t + ulong(k_total + kh * 128u);
            ulong v_base = qkv_t + ulong(2u * k_total + vh * 128u);
            ulong ba_t = ulong(t) * ulong(ba_stride);
            ulong z_base = ulong(t) * ulong(p.z_stride) + ulong(p.z_offset + vh * 128u);
            ulong out_base = ulong(t) * ulong(v_total) + ulong(vh * 128u);

            float sq_q = 0.0f, sq_k = 0.0f;
            if (tid < 128u) {
                float qv = QkvConv[q_base + tid];
                float kv = QkvConv[k_base + tid];
                tg_q[tid] = qv;
                tg_k[tid] = kv;
                sq_q = qv * qv;
                sq_k = kv * kv;
            }
            sq_q = simd_sum(sq_q);
            sq_k = simd_sum(sq_k);
            if (lane == 0u) { tg_s0[sg] = sq_q; tg_s1[sg] = sq_k; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_q = simd_sum((tid < 8u) ? tg_s0[tid] : 0.0f);
            float tot_k = simd_sum((tid < 8u) ? tg_s1[tid] : 0.0f);
            if (tid == 0u) { tg_s0[0] = rsqrt(tot_q + p.eps) * inv_sqrt_k; tg_s1[0] = rsqrt(tot_k + p.eps); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                tg_q[tid] *= tg_s0[0];
                tg_k[tid] *= tg_s1[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = q35_sigmoid(Ba[ba_t + vh]);
            float a_in = Ba[ba_t + p.num_v_heads + vh] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float decay = exp(sp * ssm_a);

            float pred_part = 0.0f;
            for (uint ii = 0u; ii < 64u; ++ii) {
                float sd = s_local[ii] * decay;
                s_local[ii] = sd;
                pred_part = fma(sd, tg_k[i_start + ii], pred_part);
            }
            tg_red[tid] = pred_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float pred = tg_red[j] + tg_red[j + 128u];
            float delta = beta * (QkvConv[v_base + j] - pred);

            float out_part = 0.0f;
            for (uint ii = 0u; ii < 64u; ++ii) {
                float sn = fma(tg_k[i_start + ii], delta, s_local[ii]);
                s_local[ii] = sn;
                out_part = fma(sn, tg_q[i_start + ii], out_part);
            }
            tg_out[tid] = out_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sq_out = 0.0f;
            float out_val = 0.0f;
            if (half_k == 0u) {
                out_val = tg_out[j] + tg_out[j + 128u];
                sq_out = out_val * out_val;
            }
            float tot_o = q35_tg_sum(sq_out, tid, tg_size, sg, lane, tg_s0);
            float inv_rms = rsqrt(tot_o / 128.0f + p.eps);
            if (half_k == 0u) {
                float zv = ZBuf[z_base + j];
                float g = use_silu ? q35_silu(zv) : q35_sigmoid(zv);
                DnOut[out_base + j] = out_val * inv_rms * norm_j * g;
            }
            // Barrier before next token overwrites tg_q/tg_k/tg_out/tg_s0.
            if (t + 1u < p.m_tokens) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Store updated 128x128 state tile back to unified memory ONCE.
        for (uint ii = 0u; ii < 64u; ++ii) {
            State[col_base + ulong(ii) * 128ul] = s_local[ii];
        }
    } else {
        for (uint t = 0u; t < p.m_tokens; ++t) {
            ulong qkv_t = ulong(t) * ulong(conv_ch);
            ulong q_base = qkv_t + ulong(kh * p.k_dim);
            ulong k_base = qkv_t + ulong(k_total + kh * p.k_dim);
            ulong v_base = qkv_t + ulong(2u * k_total + vh * p.v_dim);
            ulong ba_t = ulong(t) * ulong(ba_stride);
            ulong z_base = ulong(t) * ulong(p.z_stride) + ulong(p.z_offset + vh * p.v_dim);
            ulong out_base = ulong(t) * ulong(v_total) + ulong(vh * p.v_dim);

            float sq_q = 0.0f, sq_k = 0.0f;
            for (uint i = tid; i < p.k_dim; i += tg_size) {
                float qv = QkvConv[q_base + i], kv = QkvConv[k_base + i];
                tg_q[i] = qv; tg_k[i] = kv;
                sq_q = fma(qv, qv, sq_q); sq_k = fma(kv, kv, sq_k);
            }
            float tot_q = q35_tg_sum(sq_q, tid, tg_size, sg, lane, tg_s0);
            float tot_k = q35_tg_sum(sq_k, tid, tg_size, sg, lane, tg_s1);
            float inv_q = rsqrt(tot_q + p.eps) * inv_sqrt_k;
            float inv_k = rsqrt(tot_k + p.eps);
            for (uint i = tid; i < p.k_dim; i += tg_size) {
                tg_q[i] *= inv_q; tg_k[i] *= inv_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = q35_sigmoid(Ba[ba_t + vh]);
            float a_in = Ba[ba_t + p.num_v_heads + vh] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float decay = exp(sp * ssm_a);

            float sq_out = 0.0f;
            for (uint j = tid; j < p.v_dim; j += tg_size) {
                float pred = 0.0f;
                for (uint i = 0u; i < p.k_dim; ++i) {
                    ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                    pred = fma(State[idx] * decay, tg_k[i], pred);
                }
                float delta = beta * (QkvConv[v_base + j] - pred);
                float out_acc = 0.0f;
                for (uint i = 0u; i < p.k_dim; ++i) {
                    ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                    float s_new = fma(tg_k[i], delta, State[idx] * decay);
                    State[idx] = s_new;
                    out_acc = fma(s_new, tg_q[i], out_acc);
                }
                tg_out[j] = out_acc;
                sq_out = fma(out_acc, out_acc, sq_out);
            }
            float tot_o = q35_tg_sum(sq_out, tid, tg_size, sg, lane, tg_s0);
            float inv_rms = rsqrt(tot_o / float(p.v_dim) + p.eps);
            for (uint j = tid; j < p.v_dim; j += tg_size) {
                float zv = ZBuf[z_base + j];
                float g = use_silu ? q35_silu(zv) : q35_sigmoid(zv);
                DnOut[out_base + j] = tg_out[j] * inv_rms * SsmNorm[j] * g;
            }
            if (t + 1u < p.m_tokens) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Multi-token QK-RMSNorm + NeoX/interleaved Partial-RoPE + FP16 KV cache store.
// grid = (num_q_heads + num_kv_heads, m_tokens, 1), tg = (next_pow2(head_dim) <= 256, 1, 1).
kernel void tv_q35_gqa_qknorm_rope_kv_m_tok(
    device const float* QFull [[buffer(0)]],
    device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]],
    device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]],
    device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]],
    device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]],
    constant Q35GqaMParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tptg.x;
    uint tg_size = tg_sz.x;
    uint mt = tgid.y;
    if (mt >= p.m_tokens) { return; }
    uint pos = p.pos0 + mt;
    uint hd = p.head_dim;
    uint half_rot = p.rotary_dim >> 1u;
    uint q_total = p.num_q_heads * hd;
    uint kv_total = p.num_kv_heads * hd;
    uint q_full_stride = (p.fused_q_gate != 0u) ? (2u * q_total) : q_total;

    threadgroup float tg_vec[256];
    threadgroup float tg_red[32];

    if (tgid.x < p.num_q_heads) {
        uint h = tgid.x;
        uint head_stride = (p.fused_q_gate != 0u) ? (2u * hd) : hd;
        ulong src_base = ulong(mt) * ulong(q_full_stride) + ulong(h * head_stride);
        ulong dst_base = ulong(mt) * ulong(q_total) + ulong(h * hd);
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[src_base + tid];
            tg_vec[tid] = v;
            sq = v * v;
            if (p.fused_q_gate != 0u) {
                QGate[dst_base + tid] = QFull[src_base + hd + tid];
            }
        }
        float total = q35_tg_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                if (p.rope_neox != 0u) {
                    uint d = (tid < half_rot) ? tid : (tid - half_rot);
                    float angle = float(pos) * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle);
                    float x0 = tg_vec[d], x1 = tg_vec[d + half_rot];
                    out_val = (tid < half_rot) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                } else {
                    uint pair = tid & ~1u;
                    float angle = float(pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                    out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
            }
            QRot[dst_base + tid] = out_val;
        }
    } else if (tgid.x < p.num_q_heads + p.num_kv_heads) {
        uint kvh = tgid.x - p.num_q_heads;
        ulong src_base = ulong(mt) * ulong(kv_total) + ulong(kvh * hd);
        float sq = 0.0f;
        if (tid < hd) { float v = KCur[src_base + tid]; tg_vec[tid] = v; sq = v * v; }
        float total = q35_tg_sum(sq, tid, tg_size, sg, lane, tg_red);
        float inv_rms = rsqrt(total / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float k_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                if (p.rope_neox != 0u) {
                    uint d = (tid < half_rot) ? tid : (tid - half_rot);
                    float angle = float(pos) * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle);
                    float x0 = tg_vec[d], x1 = tg_vec[d + half_rot];
                    k_val = (tid < half_rot) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                } else {
                    uint pair = tid & ~1u;
                    float angle = float(pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                    k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
            }
            ulong kv_off = (ulong(kvh) * ulong(p.max_seq_len) + ulong(pos)) * ulong(hd) + ulong(tid);
            KCache[kv_off] = half(k_val);
            VCache[kv_off] = half(VCur[src_base + tid]);
        }
    }
}

// Batched causal FP16 GQA attention with fused sigmoid(QGate) output gate across M tokens.
// grid = (num_q_heads, m_tokens, 1), tg = (128, 1, 1).
kernel void tv_q35_gqa_prefill_attn_m_tok(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const half* KCache [[buffer(2)]],
    device const half* VCache [[buffer(3)]],
    device float* AttnCtx [[buffer(4)]],
    constant Q35GqaMParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint qh = tgid.x, mt = tgid.y;
    if (qh >= p.num_q_heads || mt >= p.m_tokens) { return; }
    uint hd = p.head_dim;
    uint q_total = p.num_q_heads * hd;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len = p.pos0 + mt + 1u;
    float scale = rsqrt(float(hd));
    ulong q_off = ulong(mt) * ulong(q_total) + ulong(qh * hd);

    threadgroup float tg_q[256], tg_m[4], tg_l[4], tg_o[4 * 256];
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[q_off + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u, lane = tid & 31u, ob = sg * 256u;
    float m_sg = -INFINITY, l_sg = 0.0f;
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);

    if ((hd & 3u) == 0u && hd <= 256u) {
        uint hd4 = hd >> 2u, d0 = lane << 2u, d1 = (lane + 32u) << 2u;
        bool h0 = lane < hd4, h1 = (lane + 32u) < hd4;
        float4 q0 = h0 ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
        float4 q1 = h1 ? float4(tg_q[d1], tg_q[d1 + 1u], tg_q[d1 + 2u], tg_q[d1 + 3u]) : float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            device const half4* kp = (device const half4*)(KCache + row_off);
            device const half4* vp = (device const half4*)(VCache + row_off);
            float4 d4 = h0 ? (q0 * float4(kp[lane])) : float4(0.0f);
            if (h1) { d4 = fma(q1, float4(kp[lane + 32u]), d4); }
            float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            if (h0) { o0 = fma(float4(beta), float4(vp[lane]), o0 * alpha); }
            if (h1) { o1 = fma(float4(beta), float4(vp[lane + 32u]), o1 * alpha); }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        if (h0) { tg_o[ob + d0] = o0.x; tg_o[ob + d0 + 1u] = o0.y; tg_o[ob + d0 + 2u] = o0.z; tg_o[ob + d0 + 3u] = o0.w; }
        if (h1) { tg_o[ob + d1] = o1.x; tg_o[ob + d1 + 1u] = o1.y; tg_o[ob + d1 + 2u] = o1.z; tg_o[ob + d1 + 3u] = o1.w; }
    } else {
        uint chunks = (hd + 31u) >> 5u;
        float o_sg[8];
        for (uint c = 0u; c < 8u; ++c) { o_sg[c] = 0.0f; }
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            float dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { dot = fma(tg_q[d], float(KCache[row_off + d]), dot); }
            }
            float score = simd_sum(dot) * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { o_sg[c] = fma(beta, float(VCache[row_off + d]), o_sg[c] * alpha); }
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { tg_o[ob + d] = o_sg[c]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_global = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) { m_global = max(m_global, tg_m[s]); } }
    float denom = 0.0f, w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = exp(tg_m[s] - m_global); denom += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w_s[s], tg_o[s * 256u + d], acc); }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) { val *= q35_sigmoid(QGate[q_off + d]); }
        AttnCtx[q_off + d] = val;
    }
}
"#;
