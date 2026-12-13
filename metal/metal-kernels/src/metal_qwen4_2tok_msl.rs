//! Embedded Metal Shading Language (MSL 2.4/3.0) fused M-token (`M in 2..=4`) kernels for
//! Qwen4 speculative verification, prompt prefill, and single-command-buffer verify+draft.
//!
//! Eliminates per-token GPU pipeline barriers and redundant DeltaNet state / GQA KV-cache
//! DRAM traffic by fusing `M in 2..=4` tokens (plus optional intermediate snapshot writes)
//! into single compute dispatches.
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

/// Embedded MSL source for the fused M-token (`M in 2..=4`) DeltaNet + Conv1d + GQA kernels
/// and verified-tail selection + `token_embd` lookup + NextN norm/concat kernels.
pub(crate) const MSL_QWEN4_2TOK_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4mConvMTokParams {
    uint channels; uint kernel_size; uint hist_steps; uint step_idx0;
    uint do_snap; uint m_tokens; uint qkv_z_stride_elems; uint _pad0;
};

struct Q4mDeltaNetMTokParams {
    uint num_k_heads; uint num_v_heads; uint k_dim; uint v_dim;
    uint conv_channels; float eps; uint do_snap; uint m_tokens;
    uint qkv_z_stride_elems; uint ba_stride_elems; uint out_stride_elems; uint _pad0;
};

struct Q4mGqaMTokParams {
    uint num_q_heads; uint num_kv_heads; uint head_dim; uint rotary_dim;
    uint pos0; uint max_seq_len; uint fused_q_gate; float eps;
    float rope_theta; uint q_full_stride_elems; uint kv_stride_elems; uint q_stride_elems;
    uint m_tokens; uint _pad0; uint _pad1; uint _pad2;
};

struct Q4mTailLookupParams {
    uint hidden_size; uint hc_count; uint vocab_size; uint blocks_per_row;
    uint m_tokens; uint draft0; uint draft1; uint draft2;
    float eps; uint _pad0; uint _pad1; uint _pad2;
};

inline float q4m2_silu(float x) { return x / (1.0f + exp(-x)); }
inline float q4m2_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline void q4m2_unpack_k4_scales(
    device const uchar* blk,
    thread uint& sc_lo, thread uint& sc_hi,
    thread uint& m_lo, thread uint& m_hi)
{
    device const uint* sp = (device const uint*)(blk + 4u);
    uint u0 = sp[0], u1 = sp[1], u2 = sp[2];
    sc_lo = u0 & 0x3F3F3F3Fu;
    m_lo  = u1 & 0x3F3F3F3Fu;
    sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u);
    m_hi  = ((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u);
}

// -----------------------------------------------------------------------------
// 1) Fused M-token (M in 2..=4) DeltaNet Conv1d + SiLU + optional history snaps
// -----------------------------------------------------------------------------

// Dispatched with ceil(channels / 256) threadgroups of 256 threads (1 thread per channel).
// Reads ConvHist ONCE into registers, loops t = 0..m_tokens computing QkvConvOut[t * channels + c],
// writes intermediate ring buffers to Snap0/1/2 for t < m_tokens - 1 when do_snap != 0,
// and writes final ConvHist ONCE.
kernel void tv_q4m_conv1d_silu_mtok_snap(
    device const float* QkvIn [[buffer(0)]], device const float* ConvW [[buffer(1)]],
    device float* ConvHist [[buffer(2)]], device float* QkvConvOut [[buffer(3)]],
    device float* Snap0 [[buffer(4)]], device float* Snap1 [[buffer(5)]],
    device float* Snap2 [[buffer(6)]], constant Q4mConvMTokParams& p [[buffer(7)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) { return; }
    uint k_max = p.kernel_size - 1u, w_base = c * p.kernel_size;
    uint hs = p.hist_steps;

    if (hs <= 8u && k_max <= 8u) {
        float h[8], w[8];
        for (uint slot = 0u; slot < hs; ++slot) { h[slot] = ConvHist[slot * p.channels + c]; }
        for (uint k = 0u; k < k_max; ++k) { w[k] = ConvW[w_base + k]; }
        float w_last = ConvW[w_base + k_max];

        for (uint t = 0u; t < p.m_tokens; ++t) {
            uint st = p.step_idx0 + t;
            float xt = QkvIn[t * p.qkv_z_stride_elems + c];
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint k = 0u; k < k_max; ++k) {
                    uint lag = k_max - k;
                    uint slot = (lag == hs) ? (st % hs) : ((st + hs - (lag % hs)) % hs);
                    acc = fma(w[k], h[slot], acc);
                }
            }
            acc = fma(w_last, xt, acc);
            QkvConvOut[t * p.channels + c] = q4m2_silu(acc);

            if (hs > 0u) {
                h[st % hs] = xt;
                if (p.do_snap != 0u && (t + 1u) < p.m_tokens) {
                    device float* snap_dst = (t == 0u) ? Snap0 : ((t == 1u) ? Snap1 : Snap2);
                    for (uint slot = 0u; slot < hs; ++slot) {
                        snap_dst[slot * p.channels + c] = h[slot];
                    }
                }
            }
        }
        if (hs > 0u) {
            for (uint slot = 0u; slot < hs; ++slot) { ConvHist[slot * p.channels + c] = h[slot]; }
        }
    } else {
        for (uint t = 0u; t < p.m_tokens; ++t) {
            uint st = p.step_idx0 + t;
            float xt = QkvIn[t * p.qkv_z_stride_elems + c];
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint k = 0u; k < k_max; ++k) {
                    uint lag = k_max - k;
                    uint slot = (lag == hs) ? (st % hs) : ((st + hs - (lag % hs)) % hs);
                    acc = fma(ConvW[w_base + k], ConvHist[slot * p.channels + c], acc);
                }
            }
            acc = fma(ConvW[w_base + k_max], xt, acc);
            if (hs > 0u) {
                ConvHist[(st % hs) * p.channels + c] = xt;
                if (p.do_snap != 0u && (t + 1u) < p.m_tokens) {
                    device float* snap_dst = (t == 0u) ? Snap0 : ((t == 1u) ? Snap1 : Snap2);
                    for (uint slot = 0u; slot < hs; ++slot) {
                        snap_dst[slot * p.channels + c] = ConvHist[slot * p.channels + c];
                    }
                }
            }
            QkvConvOut[t * p.channels + c] = q4m2_silu(acc);
        }
    }
}

// -----------------------------------------------------------------------------
// 2) Fused M-token (M in 2..=4) DeltaNet recurrent step + RMSNorm + gate + snaps
// -----------------------------------------------------------------------------

// Dispatched with num_v_heads threadgroups, tg_size = 256 (128x128 fast path or dim > 128)
// or 128 for small test dimensions.
// Reads State ONCE into registers (s_local[64] in the 128x128 fast path), loops t = 0..m_tokens
// updating s_local in registers, writing Snap0/1/2 for t < m_tokens - 1 when do_snap != 0,
// and writing final State ONCE at t == m_tokens - 1.
kernel void tv_q4m_deltanet_fused_mtok_snap(
    device const float* QkvConv [[buffer(0)]], device const float* QkvZ [[buffer(1)]],
    device const float* Ba [[buffer(2)]], device const float* SsmA [[buffer(3)]],
    device const float* DtBias [[buffer(4)]], device const float* SsmNorm [[buffer(5)]],
    device float* State [[buffer(6)]], device float* DnOut [[buffer(7)]],
    device float* Snap0 [[buffer(8)]], device float* Snap1 [[buffer(9)]],
    device float* Snap2 [[buffer(10)]], constant Q4mDeltaNetMTokParams& p [[buffer(11)]],
    uint vh [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (vh >= p.num_v_heads) { return; }
    uint kh = vh % p.num_k_heads, k_total = p.num_k_heads * p.k_dim;
    uint q_base = kh * p.k_dim, k_base = k_total + kh * p.k_dim;
    uint v_base = 2u * k_total + vh * p.v_dim, z_base = p.conv_channels + vh * p.v_dim;
    float ssm_a_vh = SsmA[vh], dt_bias_vh = DtBias[vh];
    ulong s_base = ulong(vh) * ulong(p.k_dim) * ulong(p.v_dim);

    threadgroup float tg_q[256], tg_k[256], tg_out[256], tg_red0[256], tg_red1[256];

    if (p.k_dim == 128u && p.v_dim == 128u && tg_size == 256u) {
        uint half_k = tid >> 7u, j = tid & 127u, i_start = half_k * 64u;
        ulong col_base = s_base + ulong(i_start) * 128ul + ulong(j);
        float s_local[64];
        for (uint ii = 0u; ii < 64u; ++ii) {
            s_local[ii] = State[col_base + ulong(ii) * 128ul];
        }

        for (uint t = 0u; t < p.m_tokens; ++t) {
            device const float* conv_t = QkvConv + ulong(t) * ulong(p.conv_channels);
            device const float* z_t = QkvZ + ulong(t) * ulong(p.qkv_z_stride_elems);
            device const float* ba_t = Ba + ulong(t) * ulong(p.ba_stride_elems);
            device float* out_t = DnOut + ulong(t) * ulong(p.out_stride_elems);

            float sq_q = 0.0f, sq_k = 0.0f;
            for (uint i = tid; i < 128u; i += 256u) {
                float qv = conv_t[q_base + i], kv = conv_t[k_base + i];
                tg_q[i] = qv; tg_k[i] = kv;
                sq_q = fma(qv, qv, sq_q); sq_k = fma(kv, kv, sq_k);
            }
            tg_red0[tid] = sq_q; tg_red1[tid] = sq_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; tg_red1[tid] += tg_red1[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_q = rsqrt(tg_red0[0] + p.eps) * rsqrt(128.0f), inv_k = rsqrt(tg_red1[0] + p.eps);
            for (uint i = tid; i < 128u; i += 256u) { tg_q[i] *= inv_q; tg_k[i] *= inv_k; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = q4m2_sigmoid(ba_t[vh]);
            float a_in = ba_t[p.num_v_heads + vh] + dt_bias_vh;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float decay = exp(sp * ssm_a_vh);

            float pred_part = 0.0f;
            for (uint ii = 0u; ii < 64u; ++ii) {
                float s_dec = s_local[ii] * decay;
                s_local[ii] = s_dec;
                pred_part = fma(s_dec, tg_k[i_start + ii], pred_part);
            }
            tg_red1[tid] = pred_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float delta = beta * (conv_t[v_base + j] - (tg_red1[j] + tg_red1[j + 128u]));
            float out_part = 0.0f;
            bool is_last = ((t + 1u) == p.m_tokens);
            if (!is_last && p.do_snap != 0u) {
                device float* snap_dst = (t == 0u) ? Snap0 : ((t == 1u) ? Snap1 : Snap2);
                for (uint ii = 0u; ii < 64u; ++ii) {
                    float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
                    s_local[ii] = s_new;
                    snap_dst[col_base + ulong(ii) * 128ul] = s_new;
                    out_part = fma(s_new, tg_q[i_start + ii], out_part);
                }
            } else if (is_last) {
                for (uint ii = 0u; ii < 64u; ++ii) {
                    float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
                    State[col_base + ulong(ii) * 128ul] = s_new;
                    out_part = fma(s_new, tg_q[i_start + ii], out_part);
                }
            } else {
                for (uint ii = 0u; ii < 64u; ++ii) {
                    float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
                    s_local[ii] = s_new;
                    out_part = fma(s_new, tg_q[i_start + ii], out_part);
                }
            }
            tg_out[tid] = out_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sq_out = 0.0f;
            if (half_k == 0u) {
                float out_val = tg_out[j] + tg_out[j + 128u];
                tg_out[j] = out_val; sq_out = out_val * out_val;
            }
            tg_red0[tid] = sq_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms = rsqrt(tg_red0[0] / 128.0f + p.eps);
            for (uint jj = tid; jj < 128u; jj += 256u) {
                out_t[vh * 128u + jj] = tg_out[jj] * inv_rms * SsmNorm[jj] * q4m2_sigmoid(z_t[z_base + jj]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // General fallback for non-128x128 dimensions (e.g. unit tests).
        for (uint t = 0u; t < p.m_tokens; ++t) {
            device const float* conv_t = QkvConv + ulong(t) * ulong(p.conv_channels);
            device const float* z_t = QkvZ + ulong(t) * ulong(p.qkv_z_stride_elems);
            device const float* ba_t = Ba + ulong(t) * ulong(p.ba_stride_elems);
            device float* out_t = DnOut + ulong(t) * ulong(p.out_stride_elems);

            float sq_q = 0.0f, sq_k = 0.0f;
            for (uint i = tid; i < p.k_dim; i += tg_size) {
                float qv = conv_t[q_base + i], kv = conv_t[k_base + i];
                tg_q[i] = qv; tg_k[i] = kv;
                sq_q = fma(qv, qv, sq_q); sq_k = fma(kv, kv, sq_k);
            }
            tg_red0[tid] = sq_q; tg_red1[tid] = sq_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; tg_red1[tid] += tg_red1[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_q = rsqrt(tg_red0[0] + p.eps) * rsqrt(float(p.k_dim));
            float inv_k = rsqrt(tg_red1[0] + p.eps);
            for (uint i = tid; i < p.k_dim; i += tg_size) { tg_q[i] *= inv_q; tg_k[i] *= inv_k; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = q4m2_sigmoid(ba_t[vh]);
            float a_in = ba_t[p.num_v_heads + vh] + dt_bias_vh;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float decay = exp(sp * ssm_a_vh);
            bool write_snap = (p.do_snap != 0u && (t + 1u) < p.m_tokens);
            device float* snap_dst = (t == 0u) ? Snap0 : ((t == 1u) ? Snap1 : Snap2);

            float sq_out = 0.0f;
            for (uint j = tid; j < p.v_dim; j += tg_size) {
                float pred = 0.0f;
                for (uint i = 0u; i < p.k_dim; ++i) {
                    pred = fma(State[s_base + ulong(i) * ulong(p.v_dim) + ulong(j)] * decay, tg_k[i], pred);
                }
                float delta = beta * (conv_t[v_base + j] - pred), out_acc = 0.0f;
                for (uint i = 0u; i < p.k_dim; ++i) {
                    ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                    float s_new = fma(tg_k[i], delta, State[idx] * decay);
                    State[idx] = s_new;
                    if (write_snap) { snap_dst[idx] = s_new; }
                    out_acc = fma(s_new, tg_q[i], out_acc);
                }
                tg_out[j] = out_acc; sq_out = fma(out_acc, out_acc, sq_out);
            }
            tg_red0[tid] = sq_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms = rsqrt(tg_red0[0] / float(p.v_dim) + p.eps);
            for (uint j = tid; j < p.v_dim; j += tg_size) {
                out_t[vh * p.v_dim + j] = tg_out[j] * inv_rms * SsmNorm[j] * q4m2_sigmoid(z_t[z_base + j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// -----------------------------------------------------------------------------
// 3) Fused M-token (M in 2..=4) GQA QK-RMSNorm + Partial-RoPE + FP16 KV Store
// -----------------------------------------------------------------------------

// Dispatched with grid (num_q_heads + num_kv_heads, m_tokens, 1), tg_size = next_pow2(head_dim) <= 256.
// Threadgroup tgid.y in 0..m_tokens processes token m = tgid.y at pos = pos0 + m concurrently.
kernel void tv_q4m_gqa_qknorm_rope_kv_mtok(
    device const float* QFull [[buffer(0)]], device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]], device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]], device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]], device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]], constant Q4mGqaMTokParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint head_idx = tgid.x, tok = tgid.y, tid = tid2.x, tg_size = tg_size2.x;
    if (tok >= p.m_tokens) { return; }
    uint pos = p.pos0 + tok, hd = p.head_dim;
    threadgroup float tg_vec[256], tg_red[256];

    if (head_idx < p.num_q_heads) {
        uint h = head_idx, src_stride = (p.fused_q_gate != 0u) ? (2u * hd) : hd;
        uint q_in_base = tok * p.q_full_stride_elems + h * src_stride;
        uint q_out_base = tok * p.q_stride_elems + h * hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[q_in_base + tid];
            tg_vec[tid] = v; sq = v * v;
            if (p.fused_q_gate != 0u) { QGate[q_out_base + tid] = QFull[q_in_base + hd + tid]; }
        }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            QRot[q_out_base + tid] = out_val;
        }
    } else if (head_idx < p.num_q_heads + p.num_kv_heads) {
        uint kvh = head_idx - p.num_q_heads, kv_in_base = tok * p.kv_stride_elems + kvh * hd;
        float sq = 0.0f;
        if (tid < hd) { float v = KCur[kv_in_base + tid]; tg_vec[tid] = v; sq = v * v; }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float k_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            ulong kv_off = (ulong(kvh) * ulong(p.max_seq_len) + ulong(pos)) * ulong(hd) + ulong(tid);
            KCache[kv_off] = half(k_val);
            VCache[kv_off] = half(VCur[kv_in_base + tid]);
        }
    }
}

// -----------------------------------------------------------------------------
// 4) Fused M-token (M in 2..=4) GQA Decode Attention (single K/V cache pass)
// -----------------------------------------------------------------------------

// Dispatched with num_q_heads threadgroups, 128 threads (4 SIMD-groups) per threadgroup.
// Reads KCache[0..=pos0] and VCache[0..=pos0] ONCE for all M queries simultaneously,
// then causally attends each query k in dt..m_tokens to t = pos0 + dt (for dt = 1..m_tokens),
// applies optional sigmoid(QGate), and writes AttnCtx[0..m_tokens].
kernel void tv_q4m_gqa_decode_attn_mtok(
    device const float* QRot [[buffer(0)]], device const float* QGate [[buffer(1)]],
    device const half* KCache [[buffer(2)]], device const half* VCache [[buffer(3)]],
    device float* AttnCtx [[buffer(4)]], constant Q4mGqaMTokParams& p [[buffer(5)]],
    uint qh [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim, m_tok = p.m_tokens;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len0 = p.pos0 + 1u;
    float scale = rsqrt(float(hd));

    threadgroup float tg_q[4][256];
    threadgroup float tg_m[4], tg_l[4];
    threadgroup float tg_o[4 * 256];

    for (uint k = 0u; k < m_tok; ++k) {
        uint q_base = k * p.q_stride_elems + qh * hd;
        for (uint d = tid; d < hd; d += 128u) { tg_q[k][d] = QRot[q_base + d]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u, lane = tid & 31u, chunks = (hd + 31u) >> 5u;
    float m_acc[4], l_acc[4], o_acc[4][8];
    for (uint k = 0u; k < 4u; ++k) {
        m_acc[k] = -INFINITY; l_acc[k] = 0.0f;
        for (uint c = 0u; c < 8u; ++c) { o_acc[k][c] = 0.0f; }
    }

    // Shared prefix pass: KCache[0..=pos0] and VCache[0..=pos0] read ONCE for all M queries.
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);
    for (uint t = sg; t < seq_len0; t += 4u) {
        ulong row_off = kv_head_base + ulong(t) * ulong(hd);
        float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) {
                float kv = float(KCache[row_off + d]);
                for (uint k = 0u; k < m_tok; ++k) { dot[k] = fma(tg_q[k][d], kv, dot[k]); }
            }
        }
        float alpha[4], beta[4];
        for (uint k = 0u; k < m_tok; ++k) {
            float score = simd_sum(dot[k]) * scale;
            float m_new = max(m_acc[k], score);
            alpha[k] = (l_acc[k] > 0.0f) ? exp(m_acc[k] - m_new) : 0.0f;
            beta[k] = exp(score - m_new);
            l_acc[k] = l_acc[k] * alpha[k] + beta[k];
            m_acc[k] = m_new;
        }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) {
                float vv = float(VCache[row_off + d]);
                for (uint k = 0u; k < m_tok; ++k) {
                    o_acc[k][c] = fma(beta[k], vv, o_acc[k][c] * alpha[k]);
                }
            }
        }
    }

    // Causal tail: position t = pos0 + dt (dt = 1..m_tok) visible to queries k = dt..m_tok.
    for (uint dt = 1u; dt < m_tok; ++dt) {
        uint t = p.pos0 + dt;
        if (sg == (t & 3u)) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) {
                    float kv = float(KCache[row_off + d]);
                    for (uint k = dt; k < m_tok; ++k) { dot[k] = fma(tg_q[k][d], kv, dot[k]); }
                }
            }
            float alpha[4], beta[4];
            for (uint k = dt; k < m_tok; ++k) {
                float score = simd_sum(dot[k]) * scale;
                float m_new = max(m_acc[k], score);
                alpha[k] = (l_acc[k] > 0.0f) ? exp(m_acc[k] - m_new) : 0.0f;
                beta[k] = exp(score - m_new);
                l_acc[k] = l_acc[k] * alpha[k] + beta[k];
                m_acc[k] = m_new;
            }
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) {
                    float vv = float(VCache[row_off + d]);
                    for (uint k = dt; k < m_tok; ++k) {
                        o_acc[k][c] = fma(beta[k], vv, o_acc[k][c] * alpha[k]);
                    }
                }
            }
        }
    }

    // Cross-SIMD reduction and output write, reusing 4 KB tg_o across k = 0..m_tok.
    for (uint k = 0u; k < m_tok; ++k) {
        if (lane == 0u) { tg_m[sg] = m_acc[k]; tg_l[sg] = l_acc[k]; }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { tg_o[sg * 256u + d] = o_acc[k][c]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_glob = -INFINITY;
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) { m_glob = max(m_glob, tg_m[s]); }
        }
        float denom = 0.0f, w[4];
        for (uint s = 0u; s < 4u; ++s) {
            if (tg_l[s] > 0.0f) { w[s] = exp(tg_m[s] - m_glob); denom += w[s] * tg_l[s]; }
            else { w[s] = 0.0f; }
        }
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        uint q_base = k * p.q_stride_elems + qh * hd;
        for (uint d = tid; d < hd; d += 128u) {
            float acc = 0.0f;
            for (uint s = 0u; s < 4u; ++s) { acc = fma(w[s], tg_o[s * 256u + d], acc); }
            float val = acc * inv_denom;
            if (p.fused_q_gate != 0u) { val *= q4m2_sigmoid(QGate[q_base + d]); }
            AttnCtx[q_base + d] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// 4b) Parallel Split-KV (SPLITS=16) half4 Flash-Decoding for M in 1..=4
// -----------------------------------------------------------------------------

// Stage 1: grid = (num_q_heads, 16, m_tokens), tg = (128, 1, 1) (4 SIMD-groups).
// Splits causal KV range [0, pos0 + m + 1) across 16 threadgroups per (head, token).
// Uses vectorized half4 loads (2 float4s per lane for head_dim=256 -> 8 FP32 regs).
kernel void tv_q4m_gqa_splitkv_stage1(
    device const float* QRot [[buffer(0)]], device const half* KCache [[buffer(1)]],
    device const half* VCache [[buffer(2)]], device float* SplitM [[buffer(3)]],
    device float* SplitL [[buffer(4)]], device float* SplitO [[buffer(5)]],
    constant Q4mGqaMTokParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tptg [[thread_position_in_threadgroup]])
{
    uint qh = tgid.x, sp = tgid.y, m = tgid.z, tid = tptg.x;
    if (qh >= p.num_q_heads || sp >= 16u || m >= p.m_tokens) { return; }
    uint hd = p.head_dim;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len = p.pos0 + m + 1u;
    uint chunk = (seq_len + 15u) >> 4u;
    uint t_start = sp * chunk;
    uint t_end = min(t_start + chunk, seq_len);
    uint slot = (m * p.num_q_heads + qh) * 16u + sp;
    ulong o_base = ulong(slot) * ulong(hd);

    if (t_start >= t_end) {
        if (tid == 0u) { SplitM[slot] = -INFINITY; SplitL[slot] = 0.0f; }
        for (uint d = tid; d < hd; d += 128u) { SplitO[o_base + d] = 0.0f; }
        return;
    }

    float scale = rsqrt(float(hd));
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);
    threadgroup float tg_q[256], tg_m[4], tg_l[4], tg_o[4 * 256];
    uint q_base = m * p.q_stride_elems + qh * hd;
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[q_base + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u, lane = tid & 31u;
    float m_sg = -INFINITY, l_sg = 0.0f;
    uint ob = sg * 256u;

    if (hd == 256u) {
        uint d0 = lane << 2u, d1 = (lane + 32u) << 2u;
        float4 q0 = float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]);
        float4 q1 = float4(tg_q[d1], tg_q[d1 + 1u], tg_q[d1 + 2u], tg_q[d1 + 3u]);
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint t = t_start + sg; t < t_end; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * 256ul;
            device const half4* kp = (device const half4*)(KCache + row_off);
            device const half4* vp = (device const half4*)(VCache + row_off);
            float4 d4 = fma(q1, float4(kp[lane + 32u]), q0 * float4(kp[lane]));
            float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            o0 = fma(float4(beta), float4(vp[lane]), o0 * alpha);
            o1 = fma(float4(beta), float4(vp[lane + 32u]), o1 * alpha);
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        tg_o[ob + d0] = o0.x; tg_o[ob + d0 + 1u] = o0.y; tg_o[ob + d0 + 2u] = o0.z; tg_o[ob + d0 + 3u] = o0.w;
        tg_o[ob + d1] = o1.x; tg_o[ob + d1 + 1u] = o1.y; tg_o[ob + d1 + 2u] = o1.z; tg_o[ob + d1 + 3u] = o1.w;
    } else if ((hd & 3u) == 0u && hd <= 256u) {
        uint hd4 = hd >> 2u, d0 = lane << 2u, d1 = (lane + 32u) << 2u;
        bool h0 = lane < hd4, h1 = (lane + 32u) < hd4;
        float4 q0 = h0 ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
        float4 q1 = h1 ? float4(tg_q[d1], tg_q[d1 + 1u], tg_q[d1 + 2u], tg_q[d1 + 3u]) : float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint t = t_start + sg; t < t_end; t += 4u) {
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
        for (uint t = t_start + sg; t < t_end; t += 4u) {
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
    float m_sp = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) { m_sp = max(m_sp, tg_m[s]); } }
    float l_sp = 0.0f, w[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w[s] = exp(tg_m[s] - m_sp); l_sp += w[s] * tg_l[s]; }
        else { w[s] = 0.0f; }
    }
    if (tid == 0u) { SplitM[slot] = m_sp; SplitL[slot] = l_sp; }
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w[s], tg_o[s * 256u + d], acc); }
        SplitO[o_base + d] = acc;
    }
}

// Stage 1 (GQA-Grouped): grid = (num_kv_heads * ceil(group_size / 8), 16, m_tokens), tg = (256, 1, 1).
// All 8 SIMD-groups cooperatively load 8 KV tokens ONCE from DRAM into 8 KB SRAM (tg_k + tg_v)
// and share them across all query heads in the GQA group (4x-8x less DRAM KV bandwidth!).
// Writes identical SplitM/SplitL/SplitO layout consumed directly by `tv_q4m_gqa_splitkv_reduce`.
kernel void tv_q4m_gqa_splitkv_grouped_stage1(
    device const float* QRot [[buffer(0)]], device const half* KCache [[buffer(1)]],
    device const half* VCache [[buffer(2)]], device float* SplitM [[buffer(3)]],
    device float* SplitL [[buffer(4)]], device float* SplitO [[buffer(5)]],
    constant Q4mGqaMTokParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint group_size = max(p.num_q_heads / max(p.num_kv_heads, 1u), 1u);
    uint n_gblk = (group_size + 7u) >> 3u;
    uint kvh = tgid.x / n_gblk;
    uint g_in_grp = (tgid.x % n_gblk) * 8u + sg;
    uint sp = tgid.y;
    uint m = tgid.z;
    if (kvh >= p.num_kv_heads || sp >= 16u || m >= p.m_tokens) { return; }

    bool sg_active = (g_in_grp < group_size);
    uint qh = kvh * group_size + (sg_active ? g_in_grp : 0u);
    uint hd = p.head_dim;
    uint seq_len = p.pos0 + m + 1u;
    uint chunk = (seq_len + 15u) >> 4u;
    uint t_start = sp * chunk;
    uint t_end = min(t_start + chunk, seq_len);
    uint slot = (m * p.num_q_heads + qh) * 16u + sp;
    ulong o_base = ulong(slot) * ulong(hd);

    if (t_start >= t_end) {
        if (sg_active) {
            if (lane == 0u) { SplitM[slot] = -INFINITY; SplitL[slot] = 0.0f; }
            for (uint d = lane; d < hd; d += 32u) { SplitO[o_base + d] = 0.0f; }
        }
        return;
    }

    threadgroup half tg_k[8 * 256];
    threadgroup half tg_v[8 * 256];

    float scale = rsqrt(float(hd));
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);
    uint hd4 = hd >> 2u;
    uint d0 = lane << 2u;
    uint d1 = (lane + 32u) << 2u;
    bool h0 = lane < hd4;
    bool h1 = (lane + 32u) < hd4;

    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    if (sg_active) {
        ulong q_base = ulong(m) * ulong(p.q_stride_elems) + ulong(qh * hd);
        if (h0) { q0 = *reinterpret_cast<device const float4*>(QRot + q_base + d0); }
        if (h1) { q1 = *reinterpret_cast<device const float4*>(QRot + q_base + d1); }
    }

    float m_sg = -INFINITY, l_sg = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint kv_base = t_start; kv_base < t_end; kv_base += 8u) {
        uint t_ld = kv_base + sg;
        if (t_ld < t_end) {
            ulong row_off = kv_head_base + ulong(t_ld) * ulong(hd);
            device const half4* kp = reinterpret_cast<device const half4*>(KCache + row_off);
            device const half4* vp = reinterpret_cast<device const half4*>(VCache + row_off);
            if (h0) {
                *reinterpret_cast<threadgroup half4*>(&tg_k[sg * 256u + d0]) = kp[lane];
                *reinterpret_cast<threadgroup half4*>(&tg_v[sg * 256u + d0]) = vp[lane];
            }
            if (h1) {
                *reinterpret_cast<threadgroup half4*>(&tg_k[sg * 256u + d1]) = kp[lane + 32u];
                *reinterpret_cast<threadgroup half4*>(&tg_v[sg * 256u + d1]) = vp[lane + 32u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            uint u_cnt = min(8u, t_end - kv_base);
            for (uint u = 0u; u < u_cnt; ++u) {
                uint kb = u * 256u;
                float4 d4 = h0 ? (q0 * float4(*reinterpret_cast<threadgroup const half4*>(&tg_k[kb + d0]))) : float4(0.0f);
                if (h1) {
                    d4 = fma(q1, float4(*reinterpret_cast<threadgroup const half4*>(&tg_k[kb + d1])), d4);
                }
                float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * scale;
                float m_new = max(m_sg, score);
                float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
                float beta = exp(score - m_new);
                l_sg = l_sg * alpha + beta;
                if (h0) {
                    o0 = fma(float4(beta), float4(*reinterpret_cast<threadgroup const half4*>(&tg_v[kb + d0])), o0 * alpha);
                }
                if (h1) {
                    o1 = fma(float4(beta), float4(*reinterpret_cast<threadgroup const half4*>(&tg_v[kb + d1])), o1 * alpha);
                }
                m_sg = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        if (lane == 0u) { SplitM[slot] = m_sg; SplitL[slot] = l_sg; }
        if (h0) { *reinterpret_cast<device float4*>(SplitO + o_base + d0) = o0; }
        if (h1) { *reinterpret_cast<device float4*>(SplitO + o_base + d1) = o1; }
    }
}

// Stage 2: grid = (num_q_heads, m_tokens, 1), tg = (128, 1, 1).
// Exact log-sum-exp combine over the 16 splits + optional sigmoid(QGate).
kernel void tv_q4m_gqa_splitkv_reduce(
    device const float* SplitM [[buffer(0)]], device const float* SplitL [[buffer(1)]],
    device const float* SplitO [[buffer(2)]], device const float* QGate [[buffer(3)]],
    device float* AttnCtx [[buffer(4)]], constant Q4mGqaMTokParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint qh = tgid.x, m = tgid.y, tid = tptg.x;
    if (qh >= p.num_q_heads || m >= p.m_tokens) { return; }
    uint hd = p.head_dim;
    uint base_slot = (m * p.num_q_heads + qh) * 16u;
    threadgroup float tg_m[16], tg_l[16];
    if (tid < 16u) {
        tg_m[tid] = SplitM[base_slot + tid];
        tg_l[tid] = SplitL[base_slot + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = -INFINITY;
    for (uint sp = 0u; sp < 16u; ++sp) {
        if (tg_l[sp] > 0.0f) { m_glob = max(m_glob, tg_m[sp]); }
    }
    float denom = 0.0f, w[16];
    for (uint sp = 0u; sp < 16u; ++sp) {
        if (tg_l[sp] > 0.0f) { w[sp] = exp(tg_m[sp] - m_glob); denom += w[sp] * tg_l[sp]; }
        else { w[sp] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    uint q_base = m * p.q_stride_elems + qh * hd;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < 16u; ++sp) {
            if (w[sp] > 0.0f) {
                acc = fma(w[sp], SplitO[ulong(base_slot + sp) * ulong(hd) + d], acc);
            }
        }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) { val *= q4m2_sigmoid(QGate[q_base + d]); }
        AttnCtx[q_base + d] = val;
    }
}

// -----------------------------------------------------------------------------
// 5) GPU Verified-Tail Selection + token_embd Decode + NextN enorm/hnorm/concat
// -----------------------------------------------------------------------------

// Scans ArgmaxOut[0..m_tokens-1] against draft0..draft2 on GPU to find the longest
// accepted prefix `acc`, selects tail_tok = ArgmaxOut[acc] and ResHc = ResHcBatch[acc],
// decodes TokenEmbd[tail_tok] into MtpTokEmbd, and writes enorm + hnorm + concat to EhIn.
// Also supports m_tokens == 1 (chained draft d-1 -> d) by selecting acc = 0 directly.

inline uint q4m2_select_verified_tail_idx(device const uint* ArgmaxOut, constant Q4mTailLookupParams& p) {
    uint drafts[3] = { p.draft0, p.draft1, p.draft2 };
    uint acc = 0u;
    while (acc + 1u < p.m_tokens && ArgmaxOut[acc] == drafts[acc]) { acc += 1u; }
    return acc;
}

inline void q4m2_finish_enorm_hnorm_concat(
    device const float* MtpTokEmbd, device const float* ResHc,
    device const float* Enorm, device const float* Hnorm,
    device float* EhIn, constant Q4mTailLookupParams& p,
    threadgroup float* tg_e, threadgroup float* tg_h,
    float sq_e, uint tid, uint tg_size)
{
    uint h_dim = p.hidden_size, hc_dim = p.hc_count * h_dim;
    float sq_h = 0.0f;
    for (uint i = tid; i < hc_dim; i += tg_size) {
        float v = ResHc[i];
        sq_h = fma(v, v, sq_h);
    }
    tg_e[tid] = sq_e; tg_h[tid] = sq_h;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_e[tid] += tg_e[tid + s]; tg_h[tid] += tg_h[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_e = rsqrt(tg_e[0] / float(h_dim) + p.eps);
    float inv_h = rsqrt(tg_h[0] / float(hc_dim) + p.eps);
    uint stride = 2u * h_dim;
    for (uint s = 0u; s < p.hc_count; ++s) {
        uint out_base = s * stride, h_base = s * h_dim;
        for (uint i = tid; i < h_dim; i += tg_size) {
            EhIn[out_base + i] = MtpTokEmbd[i] * inv_e * Enorm[i];
            EhIn[out_base + h_dim + i] = ResHc[h_base + i] * inv_h * Hnorm[h_base + i];
        }
    }
}

// Dispatched with 1 threadgroup of 256 threads (Q5_K token_embd: 176 bytes / 256 elems).
kernel void tv_q4m_select_verified_tail_and_lookup_embd_q5_k(
    device const uchar* TokenEmbd [[buffer(0)]], device const uint* ArgmaxOut [[buffer(1)]],
    device const float* ResHcBatch [[buffer(2)]], device const float* Enorm [[buffer(3)]],
    device const float* Hnorm [[buffer(4)]], device float* MtpTokEmbd [[buffer(5)]],
    device float* EhIn [[buffer(6)]], constant Q4mTailLookupParams& p [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    uint acc = q4m2_select_verified_tail_idx(ArgmaxOut, p);
    uint tok = ArgmaxOut[acc];
    if (tok >= p.vocab_size) { tok = (p.vocab_size > 0u) ? (p.vocab_size - 1u) : 0u; }
    device const uchar* row_ptr = TokenEmbd + ulong(tok) * ulong(p.blocks_per_row) * 176ul;

    uint chunk = tid >> 6u, is_hi = (tid >> 5u) & 1u, lane = tid & 31u;
    uint sh = (chunk & 1u) * 16u + is_hi * 8u;
    uint qh_bit = 1u << (chunk * 2u + is_hi);
    float sq_e = 0.0f;
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        uint idx = b * 256u + tid;
        if (idx >= p.hidden_size) { break; }
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        float d = float(*(device const half*)(blk));
        float dmin = float(*(device const half*)(blk + 2u));
        uint sc_lo, sc_hi, m_lo, m_hi;
        q4m2_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
        float sc = float((((chunk < 2u) ? sc_lo : sc_hi) >> sh) & 0xFFu);
        float m = float((((chunk < 2u) ? m_lo : m_hi) >> sh) & 0xFFu);
        uchar q_byte = blk[48u + chunk * 32u + lane];
        uchar qh_byte = blk[16u + lane];
        uint q4 = (is_hi != 0u) ? (q_byte >> 4u) : (q_byte & 0x0Fu);
        float q5 = float(q4 + (((qh_byte & qh_bit) != 0u) ? 16u : 0u));
        float val = fma(d * sc, q5, -(dmin * m));
        MtpTokEmbd[idx] = val;
        sq_e = fma(val, val, sq_e);
    }
    threadgroup float tg_e[256], tg_h[256];
    device const float* ResHc = ResHcBatch + ulong(acc) * ulong(p.hc_count * p.hidden_size);
    q4m2_finish_enorm_hnorm_concat(MtpTokEmbd, ResHc, Enorm, Hnorm, EhIn, p, tg_e, tg_h, sq_e, tid, tg_size);
}

// Dispatched with 1 threadgroup of 256 threads (Q8_0 token_embd: 34 bytes / 32 elems).
kernel void tv_q4m_select_verified_tail_and_lookup_embd_q8_0(
    device const uchar* TokenEmbd [[buffer(0)]], device const uint* ArgmaxOut [[buffer(1)]],
    device const float* ResHcBatch [[buffer(2)]], device const float* Enorm [[buffer(3)]],
    device const float* Hnorm [[buffer(4)]], device float* MtpTokEmbd [[buffer(5)]],
    device float* EhIn [[buffer(6)]], constant Q4mTailLookupParams& p [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    uint acc = q4m2_select_verified_tail_idx(ArgmaxOut, p);
    uint tok = ArgmaxOut[acc];
    if (tok >= p.vocab_size) { tok = (p.vocab_size > 0u) ? (p.vocab_size - 1u) : 0u; }
    device const uchar* row_ptr = TokenEmbd + ulong(tok) * ulong(p.blocks_per_row) * 34ul;

    float sq_e = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_size) {
        device const uchar* blk = row_ptr + ulong(i >> 5u) * 34ul;
        float val = float(*(device const half*)(blk)) * float(as_type<char>(blk[2u + (i & 31u)]));
        MtpTokEmbd[i] = val;
        sq_e = fma(val, val, sq_e);
    }
    threadgroup float tg_e[256], tg_h[256];
    device const float* ResHc = ResHcBatch + ulong(acc) * ulong(p.hc_count * p.hidden_size);
    q4m2_finish_enorm_hnorm_concat(MtpTokEmbd, ResHc, Enorm, Hnorm, EhIn, p, tg_e, tg_h, sq_e, tid, tg_size);
}

// Dispatched with 1 threadgroup of 256 threads (F32 token_embd).
kernel void tv_q4m_select_verified_tail_and_lookup_embd_f32(
    device const float* TokenEmbd [[buffer(0)]], device const uint* ArgmaxOut [[buffer(1)]],
    device const float* ResHcBatch [[buffer(2)]], device const float* Enorm [[buffer(3)]],
    device const float* Hnorm [[buffer(4)]], device float* MtpTokEmbd [[buffer(5)]],
    device float* EhIn [[buffer(6)]], constant Q4mTailLookupParams& p [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    uint acc = q4m2_select_verified_tail_idx(ArgmaxOut, p);
    uint tok = ArgmaxOut[acc];
    if (tok >= p.vocab_size) { tok = (p.vocab_size > 0u) ? (p.vocab_size - 1u) : 0u; }
    device const float* row_ptr = TokenEmbd + ulong(tok) * ulong(p.hidden_size);

    float sq_e = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_size) {
        float val = row_ptr[i];
        MtpTokEmbd[i] = val;
        sq_e = fma(val, val, sq_e);
    }
    threadgroup float tg_e[256], tg_h[256];
    device const float* ResHc = ResHcBatch + ulong(acc) * ulong(p.hc_count * p.hidden_size);
    q4m2_finish_enorm_hnorm_concat(MtpTokEmbd, ResHc, Enorm, Hnorm, EhIn, p, tg_e, tg_h, sq_e, tid, tg_size);
}
"#;
