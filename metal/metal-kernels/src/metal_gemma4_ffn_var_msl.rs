//! Fused FFN GeGLU, variable-batch prefill GEMM, quantized token embedding, and PLE/RMSNorm
//! MSL kernels for `MetalResidentGemma4Session`.

#![allow(dead_code)]

/// Middle MSL segment concatenated between `MSL_GEMMA4_HEAD` and `MSL_GEMMA4_TAIL`.
pub(crate) const MSL_GEMMA4_FFN_VAR_KERNELS: &str = r#"
// -----------------------------------------------------------------------------
// 3) M=1 Fused FFN Gate+Up GeGLU kernels (grid = ceil(out_dim/2), tg = (32, 2, 1))
// -----------------------------------------------------------------------------

kernel void tv_g4_ffn_geglu_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 18ul;
    float2 gu = g4_q4_0_row_dot2(X, GateW + off, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

kernel void tv_g4_ffn_geglu_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 34ul;
    float2 gu = g4_q8_0_row_dot2(X, GateW + off, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

kernel void tv_g4_ffn_geglu_f16(
    device const float* X [[buffer(0)]],
    device const half* GateW [[buffer(1)]],
    device const half* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.in_dim);
    float2 gu = g4_f16_row_dot2(X, GateW + off, UpW + off, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

kernel void tv_g4_ffn_geglu_f32(
    device const float* X [[buffer(0)]],
    device const float* GateW [[buffer(1)]],
    device const float* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.in_dim);
    float g = g4_f32_row_dot(X, GateW + off, p.in_dim, tptg.x);
    float u = g4_f32_row_dot(X, UpW + off, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(g, (p.m_tokens & 0x80000000u) != 0u) * u; }
}

kernel void tv_g4_ffn_geglu_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 144ul;
    float g = g4_q4_k_row_dot(X, GateW + off, p.blocks_per_row, p.in_dim, tptg.x);
    float u = g4_q4_k_row_dot(X, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(g, (p.m_tokens & 0x80000000u) != 0u) * u; }
}

kernel void tv_g4_ffn_geglu_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 176ul;
    float g = g4_q5_k_row_dot(X, GateW + off, p.blocks_per_row, p.in_dim, tptg.x);
    float u = g4_q5_k_row_dot(X, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(g, (p.m_tokens & 0x80000000u) != 0u) * u; }
}

kernel void tv_g4_ffn_geglu_q6_k(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong off = ulong(row) * ulong(p.blocks_per_row) * 210ul;
    float2 gu = g4_q6_k_row_dot2(X, GateW + off, UpW + off, p.blocks_per_row, p.in_dim, tptg.x);
    if (tptg.x == 0u) { Out[row] = g4_ffn_act(gu.x, (p.m_tokens & 0x80000000u) != 0u) * gu.y; }
}

// -----------------------------------------------------------------------------
// 4) Batched Prefill GEMM kernels (1 <= m_tokens <= 8, weight read ONCE per chunk!)
//    grid = (ceil(out_dim/2), 1, 1), tg = (32, 2, 1)
// -----------------------------------------------------------------------------

kernel void tv_g4_gemm_m_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u);
    uint x_off = sub_q << 2u;
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 18ul;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong in_stride = ulong(p.in_dim);
    for (uint b = blk_in_warp; b < p.blocks_per_row; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uint k_base = b * 32u + x_off;
        float d = g4_read_f16_le(blk);
        if (k_base + 20u <= p.in_dim) {
            float4 ql, qh;
            g4_q4_unpack4(blk + q_off, ql, qh);
            for (uint m = 0u; m < m_tok; ++m) {
                acc[m] = fma(d, g4_q4_dot8(ql, qh, X + ulong(m) * in_stride + k_base), acc[m]);
            }
        } else {
            for (uint m = 0u; m < m_tok; ++m) {
                device const float* xm = X + ulong(m) * in_stride;
                float sub = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar by = blk[q_off + j];
                    uint lo = k_base + j, hi = lo + 16u;
                    if (lo < p.in_dim) { sub = fma(float(int(by & 0x0Fu) - 8), xm[lo], sub); }
                    if (hi < p.in_dim) { sub = fma(float(int(by >> 4u) - 8), xm[hi], sub); }
                }
                acc[m] = fma(d, sub, acc[m]);
            }
        }
    }
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_ffn_geglu_m_q4_0(
    device const float* X [[buffer(0)]],
    device const uchar* GateW [[buffer(1)]],
    device const uchar* UpW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant G4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    bool swiglu = (p.m_tokens & 0x80000000u) != 0u;
    uint m_tok = min(p.m_tokens & 0x7FFFFFFFu, 8u);
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 2u);
    uint x_off = sub_q << 2u;
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * 18ul;
    device const uchar* g_ptr = GateW + row_off;
    device const uchar* u_ptr = UpW + row_off;
    float ga[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ua[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong in_stride = ulong(p.in_dim);
    for (uint b = blk_in_warp; b < p.blocks_per_row; b += 8u) {
        ulong boff = ulong(b) * 18ul;
        device const uchar* gb = g_ptr + boff;
        device const uchar* ub = u_ptr + boff;
        uint k_base = b * 32u + x_off;
        float gd = g4_read_f16_le(gb);
        float ud = g4_read_f16_le(ub);
        if (k_base + 20u <= p.in_dim) {
            float4 gql, gqh, uql, uqh;
            g4_q4_unpack4(gb + q_off, gql, gqh);
            g4_q4_unpack4(ub + q_off, uql, uqh);
            for (uint m = 0u; m < m_tok; ++m) {
                device const float* xp = X + ulong(m) * in_stride + k_base;
                float4 xl = *reinterpret_cast<device const float4*>(xp);
                float4 xh = *reinterpret_cast<device const float4*>(xp + 16u);
                float4 gs = fma(gqh, xh, gql * xl);
                float4 us = fma(uqh, xh, uql * xl);
                ga[m] = fma(gd, (gs.x + gs.y) + (gs.z + gs.w), ga[m]);
                ua[m] = fma(ud, (us.x + us.y) + (us.z + us.w), ua[m]);
            }
        } else {
            for (uint m = 0u; m < m_tok; ++m) {
                device const float* xm = X + ulong(m) * in_stride;
                float sg = 0.0f, su = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uchar gby = gb[q_off + j], uby = ub[q_off + j];
                    uint lo = k_base + j, hi = lo + 16u;
                    if (lo < p.in_dim) {
                        float xv = xm[lo];
                        sg = fma(float(int(gby & 0x0Fu) - 8), xv, sg);
                        su = fma(float(int(uby & 0x0Fu) - 8), xv, su);
                    }
                    if (hi < p.in_dim) {
                        float xv = xm[hi];
                        sg = fma(float(int(gby >> 4u) - 8), xv, sg);
                        su = fma(float(int(uby >> 4u) - 8), xv, su);
                    }
                }
                ga[m] = fma(gd, sg, ga[m]);
                ua[m] = fma(ud, su, ua[m]);
            }
        }
    }
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float g = simd_sum(ga[m]);
        float u = simd_sum(ua[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = g4_ffn_act(g, swiglu) * u; }
    }
}

kernel void tv_g4_gemm_m_f16(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const half* row_ptr = W + ulong(row) * ulong(p.in_dim);
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    if ((p.in_dim & 3u) == 0u) {
        uint k4 = p.in_dim >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(row_ptr);
        float4 acc[8];
        for (uint m = 0u; m < m_tok; ++m) { acc[m] = float4(0.0f); }
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv = float4(w4[i]);
            for (uint m = 0u; m < m_tok; ++m) {
                device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(m) * in_stride);
                acc[m] = fma(wv, x4[i], acc[m]);
            }
        }
        for (uint m = 0u; m < m_tok; ++m) {
            float s = simd_sum((acc[m].x + acc[m].y) + (acc[m].z + acc[m].w));
            if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
        }
    } else {
        for (uint m = 0u; m < m_tok; ++m) {
            float s = g4_f16_row_dot(X + ulong(m) * in_stride, row_ptr, p.in_dim, lane);
            if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
        }
    }
}

kernel void tv_g4_gemm_m_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const float* row_ptr = W + ulong(row) * ulong(p.in_dim);
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = g4_f32_row_dot(X + ulong(m) * in_stride, row_ptr, p.in_dim, lane);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 34ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = g4_q8_0_row_dot(X + ulong(m) * in_stride, row_ptr, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 144ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
        float d = g4_read_f16_le(blk);
        float dmin = g4_read_f16_le(blk + 2u);
        uint sc_lo, sc_hi, m_lo, m_hi;
        g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
        device const uchar* qs = blk + 16u;
        uint k_base = b * 256u;
        #pragma unroll
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
            uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
            uint sh = (chunk & 1u) * 16u;
            float d1 = d * float((sc_w >> sh) & 0xFFu);
            float min1 = dmin * float((m_w >> sh) & 0xFFu);
            float d2 = d * float((sc_w >> (sh + 8u)) & 0xFFu);
            float min2 = dmin * float((m_w >> (sh + 8u)) & 0xFFu);
            uchar q = qs[chunk * 32u + lane];
            float w_lo = fma(d1, float(q & 0x0Fu), -min1);
            float w_hi = fma(d2, float(q >> 4u), -min2);
            uint idx_lo = k_base + chunk * 64u + lane;
            uint idx_hi = idx_lo + 32u;
            if (idx_hi < p.in_dim) {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    acc[m] = fma(w_lo, xm[idx_lo], fma(w_hi, xm[idx_hi], acc[m]));
                }
            } else {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    if (idx_lo < p.in_dim) { acc[m] = fma(w_lo, xm[idx_lo], acc[m]); }
                    if (idx_hi < p.in_dim) { acc[m] = fma(w_hi, xm[idx_hi], acc[m]); }
                }
            }
        }
    }
    for (uint m = 0u; m < m_tok; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 176ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    for (uint m = 0u; m < m_tok; ++m) {
        float s = g4_q5_k_row_dot(X + ulong(m) * in_stride, row_ptr, p.blocks_per_row, p.in_dim, lane);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

kernel void tv_g4_gemm_m_q6_k(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint row = tgid.x * 2u + tptg.y;
    if (row >= p.out_dim) { return; }
    uint lane = tptg.x;
    uint is = lane >> 4u;
    uint m_tok = min(p.m_tokens, 8u);
    device const uchar* row_ptr = W + ulong(row) * ulong(p.blocks_per_row) * 210ul;
    ulong in_stride = ulong(p.in_dim);
    ulong out_stride = ulong(p.out_dim);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 210ul;
        device const uchar* ql_all = blk;
        device const uchar* qh_all = blk + 128u;
        device const uchar* sc_all = blk + 192u;
        float d = g4_read_f16_le(blk + 208u);
        uint k_base = b * 256u;
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            device const uchar* ql = ql_all + half_idx * 64u;
            device const uchar* qh = qh_all + half_idx * 32u;
            device const uchar* sc = sc_all + half_idx * 8u;
            uint h_base = k_base + half_idx * 128u;
            uchar ql_lo = ql[lane];
            uchar ql_hi = ql[lane + 32u];
            uchar qh_b = qh[lane];
            float w0 = d * float(as_type<char>(sc[is + 0u])) * float(int((ql_lo & 0x0Fu) | (((qh_b >> 0u) & 3u) << 4u)) - 32);
            float w1 = d * float(as_type<char>(sc[is + 2u])) * float(int((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32);
            float w2 = d * float(as_type<char>(sc[is + 4u])) * float(int((ql_lo >> 4u)   | (((qh_b >> 4u) & 3u) << 4u)) - 32);
            float w3 = d * float(as_type<char>(sc[is + 6u])) * float(int((ql_hi >> 4u)   | (((qh_b >> 6u) & 3u) << 4u)) - 32);
            uint i0 = h_base + lane, i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
            if (i3 < p.in_dim) {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    acc[m] = fma(w0, xm[i0], fma(w1, xm[i1], fma(w2, xm[i2], fma(w3, xm[i3], acc[m]))));
                }
            } else {
                for (uint m = 0u; m < m_tok; ++m) {
                    device const float* xm = X + ulong(m) * in_stride;
                    if (i0 < p.in_dim) { acc[m] = fma(w0, xm[i0], acc[m]); }
                    if (i1 < p.in_dim) { acc[m] = fma(w1, xm[i1], acc[m]); }
                    if (i2 < p.in_dim) { acc[m] = fma(w2, xm[i2], acc[m]); }
                    if (i3 < p.in_dim) { acc[m] = fma(w3, xm[i3], acc[m]); }
                }
            }
        }
    }
    for (uint m = 0u; m < m_tok; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) { Out[ulong(m) * out_stride + row] = s; }
    }
}

// -----------------------------------------------------------------------------
// 5) GPU Token Embedding Lookup (dequantizes row(s) of resident token_embd * scale)
//    grid = (ceil(hidden_dim/256), m_tokens, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------

kernel void tv_g4_embed_f32(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    device const float* tbl = reinterpret_cast<device const float*>(Table);
    ulong row = ulong(TokenIds[m]);
    Out[ulong(m) * ulong(p.hidden_dim) + d] = tbl[row * ulong(p.hidden_dim) + d] * p.scale;
}

kernel void tv_g4_embed_f16(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    device const half* tbl = reinterpret_cast<device const half*>(Table);
    ulong row = ulong(TokenIds[m]);
    Out[ulong(m) * ulong(p.hidden_dim) + d] = float(tbl[row * ulong(p.hidden_dim) + d]) * p.scale;
}

kernel void tv_g4_embed_q4_0(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 18ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 5u) * 18ul;
    uint r = d & 31u;
    float sc = g4_read_f16_le(blk);
    uchar by = blk[2u + (r & 15u)];
    int q = (r < 16u) ? (int(by & 0x0Fu) - 8) : (int(by >> 4u) - 8);
    Out[ulong(m) * ulong(p.hidden_dim) + d] = sc * float(q) * p.scale;
}

kernel void tv_g4_embed_q8_0(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 34ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 5u) * 34ul;
    float sc = g4_read_f16_le(blk);
    float q = float(as_type<char>(blk[2u + (d & 31u)]));
    Out[ulong(m) * ulong(p.hidden_dim) + d] = sc * q * p.scale;
}

kernel void tv_g4_embed_q4_k(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 144ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 8u) * 144ul;
    uint r = d & 255u;
    uint chunk = r >> 6u;
    uint sub = (r >> 5u) & 1u;
    uint l = r & 31u;
    float d_val = g4_read_f16_le(blk);
    float dmin = g4_read_f16_le(blk + 2u);
    uint sc_lo, sc_hi, m_lo, m_hi;
    g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
    uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
    uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
    uint sh = ((chunk & 1u) * 2u + sub) * 8u;
    float sc = d_val * float((sc_w >> sh) & 0xFFu);
    float mn = dmin * float((m_w >> sh) & 0xFFu);
    uchar qb = blk[16u + chunk * 32u + l];
    float q = float((sub == 0u) ? (qb & 0x0Fu) : (qb >> 4u));
    Out[ulong(m) * ulong(p.hidden_dim) + d] = fma(sc, q, -mn) * p.scale;
}

kernel void tv_g4_embed_q5_k(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 176ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 8u) * 176ul;
    uint r = d & 255u;
    uint chunk = r >> 6u;
    uint sub = (r >> 5u) & 1u;
    uint l = r & 31u;
    float d_val = g4_read_f16_le(blk);
    float dmin = g4_read_f16_le(blk + 2u);
    uint sc_lo, sc_hi, m_lo, m_hi;
    g4_unpack_k4_scales(blk, sc_lo, sc_hi, m_lo, m_hi);
    uint sc_w = (chunk < 2u) ? sc_lo : sc_hi;
    uint m_w  = (chunk < 2u) ? m_lo  : m_hi;
    uint sh = ((chunk & 1u) * 2u + sub) * 8u;
    float sc = d_val * float((sc_w >> sh) & 0xFFu);
    float mn = dmin * float((m_w >> sh) & 0xFFu);
    uchar qh_b = blk[16u + l];
    uchar qb = blk[48u + chunk * 32u + l];
    uint bit = 1u << (chunk * 2u + sub);
    float q = float(((sub == 0u) ? (qb & 0x0Fu) : (qb >> 4u)) + (((qh_b & bit) != 0u) ? 16u : 0u));
    Out[ulong(m) * ulong(p.hidden_dim) + d] = fma(sc, q, -mn) * p.scale;
}

kernel void tv_g4_embed_q6_k(
    device const uchar* Table [[buffer(0)]],
    device const uint* TokenIds [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, m = gid.y;
    if (d >= p.hidden_dim || m >= p.m_tokens) { return; }
    ulong rb = ulong(p.blocks_per_row) * 210ul;
    device const uchar* blk = Table + ulong(TokenIds[m]) * rb + ulong(d >> 8u) * 210ul;
    uint off = d & 255u;
    uint half_idx = off >> 7u;
    uint rem = off & 127u;
    uint qg = rem >> 5u;
    uint l = rem & 31u;
    uint is = l >> 4u;
    device const uchar* ql = blk + half_idx * 64u;
    device const uchar* qh = blk + 128u + half_idx * 32u;
    device const uchar* sc = blk + 192u + half_idx * 8u;
    float d_val = g4_read_f16_le(blk + 208u);
    uchar hb = qh[l];
    int q;
    float s;
    if (qg == 0u) {
        q = int((ql[l] & 0x0Fu) | (((hb >> 0u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 0u]));
    } else if (qg == 1u) {
        q = int((ql[l + 32u] & 0x0Fu) | (((hb >> 2u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 2u]));
    } else if (qg == 2u) {
        q = int((ql[l] >> 4u) | (((hb >> 4u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 4u]));
    } else {
        q = int((ql[l + 32u] >> 4u) | (((hb >> 6u) & 3u) << 4u)) - 32;
        s = float(as_type<char>(sc[is + 6u]));
    }
    Out[ulong(m) * ulong(p.hidden_dim) + d] = d_val * s * float(q) * p.scale;
}

// -----------------------------------------------------------------------------
// 6) PLE Init, RMSNorm, Residual Add + Scale, GeGLU PLE Gate
// -----------------------------------------------------------------------------

// grid = (num_layers, m_tokens, 1), tg = (256, 1, 1)
kernel void tv_g4_ple_norm_add(
    device const float* PleProj [[buffer(0)]],
    device const float* PleTok [[buffer(1)]],
    device const float* ProjNorm [[buffer(2)]],
    device float* InpPle [[buffer(3)]],
    constant G4PleInitParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint tid = tptg.x;
    uint tg_size = tg_dims.x;
    uint l = tgid.x, m = tgid.y;
    if (l >= p.num_layers || m >= p.m_tokens) { return; }
    ulong base = (ulong(m) * ulong(p.num_layers) + ulong(l)) * ulong(p.ple_dim);
    threadgroup float tg_red[256];
    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += tg_size) {
        float v = PleProj[base + i];
        sq = fma(v, v, sq);
    }
    tg_red[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red[0] / float(p.ple_dim) + p.proj_eps);
    for (uint i = tid; i < p.ple_dim; i += tg_size) {
        float proj_v = PleProj[base + i] * inv_rms * ProjNorm[i] * p.proj_scale;
        float tok_v = PleTok[base + i] * p.tok_scale;
        InpPle[base + i] = proj_v + tok_v;
    }
}

// grid = (m_tokens, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_rmsnorm(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant G4NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.m_tokens) { return; }
    ulong base = ulong(tgid) * ulong(p.dim);
    threadgroup float tg_red[256];
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = X[base + i];
        sq = fma(v, v, sq);
    }
    tg_red[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red[0] / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tg_size) {
        Out[base + i] = X[base + i] * inv_rms * W[i];
    }
}

// Fuses post-branch RMSNorm + residual add + optional layer_output_scale:
// H[m, i] = (H[m, i] + rms_norm(Branch[m], W, eps)[i]) * p.out_scale
// grid = (m_tokens, 1, 1), tg = (256, 1, 1)
kernel void tv_g4_rmsnorm_residual_add_scale(
    device float* H [[buffer(0)]],
    device const float* Branch [[buffer(1)]],
    device const float* W [[buffer(2)]],
    constant G4NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.m_tokens) { return; }
    ulong base = ulong(tgid) * ulong(p.dim);
    float sc = p.out_scale;
    if (p.eps < 0.0f) {
        for (uint i = tid; i < p.dim; i += tg_size) {
            H[base + i] = (H[base + i] + Branch[base + i]) * sc;
        }
        return;
    }
    threadgroup float tg_red[256];
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = Branch[base + i];
        sq = fma(v, v, sq);
    }
    tg_red[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red[0] / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tg_size) {
        float normed = Branch[base + i] * inv_rms * W[i];
        H[base + i] = (H[base + i] + normed) * sc;
    }
}

// Elementwise gate_out[m, i] = gelu_tanh(gate_out[m, i]) * InpPle[(m * num_layers + layer_idx) * ple_dim + i]
// grid = (ceil(ple_dim/256), m_tokens, 1), tg = (256, 1, 1)
kernel void tv_g4_geglu_mul_ple(
    device float* GateOut [[buffer(0)]],
    device const float* InpPle [[buffer(1)]],
    constant G4PleGateParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x, m = gid.y;
    if (i >= p.ple_dim || m >= p.m_tokens) { return; }
    ulong g_idx = ulong(m) * ulong(p.ple_dim) + i;
    ulong ple_idx = (ulong(m) * ulong(p.num_layers) + ulong(p.layer_idx)) * ulong(p.ple_dim) + i;
    GateOut[g_idx] = g4_gelu_tanh(GateOut[g_idx]) * InpPle[ple_idx];
}

// Elementwise GeGLU/SwiGLU for non-Q4_0 batched prefill fallback (_pad0 != 0 selects SiLU).
kernel void tv_g4_geglu_mul(
    device float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    constant G4VecParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Gate[gid] = g4_ffn_act(Gate[gid], p._pad0 != 0u) * Up[gid];
}
"#;
