//! Pure Metal 2.4/3.0 Shading Language kernels for Qwen4 sparse Top-K gather GQA decode
//! attention and per-head symmetric INT8 KV cache quantization/decode.
//!
//! Compatible with both Apple M2 Max (Apple8) and Apple M5 Max GPUs.

/// Embedded Metal 2.4/3.0 MSL source for sparse Top-K GQA decode and INT8 KV cache kernels.
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) const MSL_QWEN4_SPARSE_GQA_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q4s_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

struct Q4sSparseGqaParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint max_seq_len;
    uint seq_len;
    uint k_sel;
    uint fused_q_gate;
    uint use_sparse;
};

struct Q4sKvQuantParams {
    uint num_kv_heads;
    uint head_dim;
    uint max_seq_len;
    uint pos;
};

// (a) Sparse Top-K gather GQA decode attention over FP16 KV cache.
// Dispatched with num_q_heads threadgroups, 128 threads (4 SIMD-groups) per threadgroup.
// When use_sparse != 0, attends only over GPU TopIndices[0..k_sel].
// When use_sparse == 0, attends densely over 0..seq_len.
kernel void tv_q4s_gqa_sparse_decode_attn(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const half* KCache [[buffer(2)]],
    device const half* VCache [[buffer(3)]],
    device const uint* TopIndices [[buffer(4)]],
    device float* AttnCtx [[buffer(5)]],
    constant Q4sSparseGqaParams& p [[buffer(6)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint n_tokens = (p.use_sparse != 0u) ? p.k_sel : p.seq_len;
    float scale = rsqrt(float(hd));

    threadgroup float tg_q[256];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 256];

    for (uint d = tid; d < hd; d += 128u) {
        tg_q[d] = QRot[qh * hd + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint ob = sg * 256u;
    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);

    if ((hd & 3u) == 0u && hd <= 256u) {
        uint hd4 = hd >> 2u;
        uint d0 = lane << 2u;
        uint d1 = (lane + 32u) << 2u;
        bool h0 = lane < hd4;
        bool h1 = (lane + 32u) < hd4;
        float4 q0 = h0 ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
        float4 q1 = h1 ? float4(tg_q[d1], tg_q[d1 + 1u], tg_q[d1 + 2u], tg_q[d1 + 3u]) : float4(0.0f);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);

        for (uint idx = sg; idx < n_tokens; idx += 4u) {
            uint t = (p.use_sparse != 0u) ? TopIndices[idx] : idx;
            if (t >= p.max_seq_len) { continue; }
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
        if (lane == 0u) {
            tg_m[sg] = m_sg;
            tg_l[sg] = l_sg;
        }
        if (h0) {
            tg_o[ob + d0] = o0.x;
            tg_o[ob + d0 + 1u] = o0.y;
            tg_o[ob + d0 + 2u] = o0.z;
            tg_o[ob + d0 + 3u] = o0.w;
        }
        if (h1) {
            tg_o[ob + d1] = o1.x;
            tg_o[ob + d1 + 1u] = o1.y;
            tg_o[ob + d1 + 2u] = o1.z;
            tg_o[ob + d1 + 3u] = o1.w;
        }
    } else {
        uint chunks = (hd + 31u) >> 5u;
        float o_sg[8];
        for (uint c = 0u; c < 8u; ++c) { o_sg[c] = 0.0f; }

        for (uint idx = sg; idx < n_tokens; idx += 4u) {
            uint t = (p.use_sparse != 0u) ? TopIndices[idx] : idx;
            if (t >= p.max_seq_len) { continue; }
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
        if (lane == 0u) {
            tg_m[sg] = m_sg;
            tg_l[sg] = l_sg;
        }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { tg_o[ob + d] = o_sg[c]; }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_global = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { m_global = max(m_global, tg_m[s]); }
    }
    float denom = 0.0f;
    float w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            w_s[s] = exp(tg_m[s] - m_global);
            denom += w_s[s] * tg_l[s];
        } else {
            w_s[s] = 0.0f;
        }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            acc = fma(w_s[s], tg_o[s * 256u + d], acc);
        }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) {
            val *= q4s_sigmoid(QGate[qh * hd + d]);
        }
        AttnCtx[qh * hd + d] = val;
    }
}

// (b) Quantizes current-step K and V rows to per-head symmetric INT8 (char) + FP16 scale.
// Dispatched with num_kv_heads threadgroups, 256 threads per threadgroup.
kernel void tv_q4s_kv_quantize_int8_store(
    device const float* KCur [[buffer(0)]],
    device const float* VCur [[buffer(1)]],
    device char* KCacheI8 [[buffer(2)]],
    device half* KScaleF16 [[buffer(3)]],
    device char* VCacheI8 [[buffer(4)]],
    device half* VScaleF16 [[buffer(5)]],
    constant Q4sKvQuantParams& p [[buffer(6)]],
    uint kvh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (kvh >= p.num_kv_heads || p.pos >= p.max_seq_len) { return; }
    uint hd = p.head_dim;

    threadgroup float tg_kmax[256];
    threadgroup float tg_vmax[256];

    float local_kmax = 0.0f;
    float local_vmax = 0.0f;
    for (uint d = tid; d < hd; d += tg_size) {
        float kv = KCur[kvh * hd + d];
        float vv = VCur[kvh * hd + d];
        local_kmax = max(local_kmax, fabs(kv));
        local_vmax = max(local_vmax, fabs(vv));
    }
    tg_kmax[tid] = local_kmax;
    tg_vmax[tid] = local_vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            tg_kmax[tid] = max(tg_kmax[tid], tg_kmax[tid + s]);
            tg_vmax[tid] = max(tg_vmax[tid], tg_vmax[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    half k_scale_h = half((tg_kmax[0] > 0.0f) ? (tg_kmax[0] / 127.0f) : 0.0f);
    half v_scale_h = half((tg_vmax[0] > 0.0f) ? (tg_vmax[0] / 127.0f) : 0.0f);
    ulong scale_off = ulong(kvh) * ulong(p.max_seq_len) + ulong(p.pos);
    if (tid == 0u) {
        KScaleF16[scale_off] = k_scale_h;
        VScaleF16[scale_off] = v_scale_h;
    }

    float k_scale_f = float(k_scale_h);
    float v_scale_f = float(v_scale_h);
    float k_inv_scale = (k_scale_f > 0.0f) ? (1.0f / k_scale_f) : 0.0f;
    float v_inv_scale = (v_scale_f > 0.0f) ? (1.0f / v_scale_f) : 0.0f;

    ulong row_off = scale_off * ulong(hd);
    for (uint d = tid; d < hd; d += tg_size) {
        float kv = KCur[kvh * hd + d];
        float vv = VCur[kvh * hd + d];
        int kq = int(rint(clamp(kv * k_inv_scale, -127.0f, 127.0f)));
        int vq = int(rint(clamp(vv * v_inv_scale, -127.0f, 127.0f)));
        KCacheI8[row_off + ulong(d)] = char(kq);
        VCacheI8[row_off + ulong(d)] = char(vq);
    }
}

// (c) GQA decode attention over per-head symmetric INT8 K/V cache with optional sparse TopIndices.
// Dispatched with num_q_heads threadgroups, 128 threads (4 SIMD-groups) per threadgroup.
kernel void tv_q4s_gqa_decode_int8_kv(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const char* KCacheI8 [[buffer(2)]],
    device const half* KScaleF16 [[buffer(3)]],
    device const char* VCacheI8 [[buffer(4)]],
    device const half* VScaleF16 [[buffer(5)]],
    device const uint* TopIndices [[buffer(6)]],
    device float* AttnCtx [[buffer(7)]],
    constant Q4sSparseGqaParams& p [[buffer(8)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint n_tokens = (p.use_sparse != 0u) ? p.k_sel : p.seq_len;
    float scale = rsqrt(float(hd));

    threadgroup float tg_q[256];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 256];

    for (uint d = tid; d < hd; d += 128u) {
        tg_q[d] = QRot[qh * hd + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint ob = sg * 256u;
    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    ulong scale_head_base = ulong(kvh) * ulong(p.max_seq_len);
    ulong kv_head_base = scale_head_base * ulong(hd);

    if ((hd & 3u) == 0u && hd <= 256u) {
        uint hd4 = hd >> 2u;
        uint d0 = lane << 2u;
        uint d1 = (lane + 32u) << 2u;
        bool h0 = lane < hd4;
        bool h1 = (lane + 32u) < hd4;
        float4 q0 = h0 ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
        float4 q1 = h1 ? float4(tg_q[d1], tg_q[d1 + 1u], tg_q[d1 + 2u], tg_q[d1 + 3u]) : float4(0.0f);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);

        for (uint idx = sg; idx < n_tokens; idx += 4u) {
            uint t = (p.use_sparse != 0u) ? TopIndices[idx] : idx;
            if (t >= p.max_seq_len) { continue; }
            ulong scale_off = scale_head_base + ulong(t);
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            float k_sc = float(KScaleF16[scale_off]);
            float v_sc = float(VScaleF16[scale_off]);
            device const char4* kp = (device const char4*)(KCacheI8 + row_off);
            device const char4* vp = (device const char4*)(VCacheI8 + row_off);

            float4 d4 = h0 ? (q0 * float4(kp[lane])) : float4(0.0f);
            if (h1) { d4 = fma(q1, float4(kp[lane + 32u]), d4); }
            float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * k_sc * scale;

            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            float beta_v = beta * v_sc;
            l_sg = l_sg * alpha + beta;
            if (h0) { o0 = fma(float4(beta_v), float4(vp[lane]), o0 * alpha); }
            if (h1) { o1 = fma(float4(beta_v), float4(vp[lane + 32u]), o1 * alpha); }
            m_sg = m_new;
        }
        if (lane == 0u) {
            tg_m[sg] = m_sg;
            tg_l[sg] = l_sg;
        }
        if (h0) {
            tg_o[ob + d0] = o0.x;
            tg_o[ob + d0 + 1u] = o0.y;
            tg_o[ob + d0 + 2u] = o0.z;
            tg_o[ob + d0 + 3u] = o0.w;
        }
        if (h1) {
            tg_o[ob + d1] = o1.x;
            tg_o[ob + d1 + 1u] = o1.y;
            tg_o[ob + d1 + 2u] = o1.z;
            tg_o[ob + d1 + 3u] = o1.w;
        }
    } else {
        uint chunks = (hd + 31u) >> 5u;
        float o_sg[8];
        for (uint c = 0u; c < 8u; ++c) { o_sg[c] = 0.0f; }

        for (uint idx = sg; idx < n_tokens; idx += 4u) {
            uint t = (p.use_sparse != 0u) ? TopIndices[idx] : idx;
            if (t >= p.max_seq_len) { continue; }
            ulong scale_off = scale_head_base + ulong(t);
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            float k_sc = float(KScaleF16[scale_off]);
            float v_sc = float(VScaleF16[scale_off]);
            float dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { dot = fma(tg_q[d], float(KCacheI8[row_off + d]), dot); }
            }
            float score = simd_sum(dot) * k_sc * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            float beta_v = beta * v_sc;
            l_sg = l_sg * alpha + beta;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { o_sg[c] = fma(beta_v, float(VCacheI8[row_off + d]), o_sg[c] * alpha); }
            }
            m_sg = m_new;
        }
        if (lane == 0u) {
            tg_m[sg] = m_sg;
            tg_l[sg] = l_sg;
        }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { tg_o[ob + d] = o_sg[c]; }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_global = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { m_global = max(m_global, tg_m[s]); }
    }
    float denom = 0.0f;
    float w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            w_s[s] = exp(tg_m[s] - m_global);
            denom += w_s[s] * tg_l[s];
        } else {
            w_s[s] = 0.0f;
        }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            acc = fma(w_s[s], tg_o[s * 256u + d], acc);
        }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) {
            val *= q4s_sigmoid(QGate[qh * hd + d]);
        }
        AttnCtx[qh * hd + d] = val;
    }
}
"#;
