//! MoE routing, GPU expert deduplication, NVFP4/Q5_K/Q8_0 expert kernels, batched Q8_0
//! LM head + argmax, and lossless short-conv ring commit MSL kernels for `inkling2_loop`
//! batched `M=1..8` verification.
//!
//! Composed with `metal_shared_msl` and `metal_inkling2_verify_msl` into a single `MTLLibrary`.
//! Pure Metal 2.4/3.0 compatible with Apple8 (M2 Max) through Metal 4 (M5 Max).

#![allow(dead_code)]

pub(crate) const MSL_INKLING2_VERIFY_MOE_BODY: &str = r#"
// 13) Fused Batched Router Top-K + GPU Expert Deduplication Planner!
// Grid: (1, 1), TPTG: (32, 8) (1 SIMD-group per token m, zero barriers inside Top-K,
// eliminates 48 global roundtrips and 48 full-GPU memory barriers per forward pass).
kernel void tv_ink2v_router_topk_dedup_plan(
    device const float* Logits [[buffer(0)]],
    device const float* Bias [[buffer(1)]],
    device uint* UniqueCount [[buffer(2)]],
    device uint* UniqueExpId [[buffer(3)]],
    device uint* UniqueMask [[buffer(4)]],
    device uint* UniqueSlot [[buffer(5)]],
    device float* UniqueWeight [[buffer(6)]],
    constant Ink2VRouterSelectParams& p [[buffer(7)]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint m = tptg.y;
    uint tid = m * 32u + lane;

    threadgroup float probs[8][256];
    threadgroup float sel_scores[8][256];
    threadgroup uint  tg_ids[8][16];
    threadgroup float tg_wts[8][16];
    threadgroup uint  exp_map[256];

    if (tid < 256u) { exp_map[tid] = 0u; }

    if (m < p.batch_m) {
        device const float* log_m = Logits + ulong(m) * ulong(p.n_expert);
        for (uint e = lane; e < p.n_expert; e += 32u) {
            float pr = tv_sigmoid(log_m[e]);
            float b = (p.has_bias != 0u) ? Bias[e] : 0.0f;
            probs[m][e] = pr;
            sel_scores[m][e] = pr + b;
        }
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float my_v = -INFINITY;
            uint my_i = 0xFFFFFFFFu;
            for (uint e = lane; e < p.n_expert; e += 32u) {
                float v = sel_scores[m][e];
                if (v > my_v || (v == my_v && e < my_i)) {
                    my_v = v;
                    my_i = e;
                }
            }
            float wmax = simd_max(my_v);
            uint cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
            uint best_i = simd_min(cand);
            if (lane == 0u) {
                tg_ids[m][k] = best_i;
                float pr = probs[m][best_i];
                tg_wts[m][k] = pr;
                w_sum += pr;
                sel_scores[m][best_i] = -INFINITY;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float denom = max(w_sum + 1e-20f, 1e-20f);
            float mult = p.weight_scale / denom;
            for (uint k = 0u; k < p.top_k; ++k) {
                tg_wts[m][k] *= mult;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint u_cnt = 0u;
        for (uint bm = 0u; bm < p.batch_m; ++bm) {
            for (uint s = 0u; s < p.top_k; ++s) {
                uint eid = tg_ids[bm][s];
                float wt = tg_wts[bm][s];
                uint u_idx = exp_map[eid];
                if (u_idx == 0u) {
                    u_idx = u_cnt + 1u;
                    exp_map[eid] = u_idx;
                    UniqueExpId[u_cnt] = eid;
                    UniqueMask[u_cnt] = (1u << bm);
                    UniqueSlot[u_cnt * 8u + bm] = s;
                    UniqueWeight[u_cnt * 8u + bm] = wt;
                    u_cnt += 1u;
                } else {
                    uint u = u_idx - 1u;
                    UniqueMask[u] |= (1u << bm);
                    UniqueSlot[u * 8u + bm] = s;
                    UniqueWeight[u * 8u + bm] = wt;
                }
            }
        }
        UniqueCount[0] = u_cnt;
    }
}

// 15) Zero-spill Expert-deduplicated NVFP4 Gate+Up + SITU: grid (ceil(n_ff/4), max_u), TPTG (32, 4).
// Uses split gate/up register reuse and bit-identical FMA scaling order across all multiplicities.
kernel void tv_ink2v_moe_gate_up_dedup_nvfp4(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* UniqueCount [[buffer(3)]],
    device const uint* UniqueExpId [[buffer(4)]],
    device const uint* UniqueMask [[buffer(5)]],
    device const uint* UniqueSlot [[buffer(6)]],
    device float* HiddenOut [[buffer(7)]],
    constant Ink2VMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint u = tgid.y;
    if (u >= UniqueCount[0]) { return; }
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.n_ff) { return; }

    uint eid = UniqueExpId[u];
    uint mask = UniqueMask[u];
    uint cnt = popcount(mask);
    float sc = ExpScales[eid];

    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* base = Slab + ulong(eid) * exp_bytes;
    device const uchar* r_gate = base + ulong(row) * row_bytes;
    device const uchar* r_up   = base + ulong(row + p.n_ff) * row_bytes;

    uint blk_in_warp = lane >> 2u;
    uint sub = lane & 3u;
    uint q_off = 4u + (sub << 3u);
    uint x_off = sub << 4u;
    ulong xs = ulong(p.in_dim);

    if (cnt == 1u && p.in_dim == p.blocks * 64u) {
        uint m0 = ctz(mask);
        device const float* xm0 = X + ulong(m0) * xs;
        float g0 = 0.0f, u0 = 0.0f;
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 36ul;
            device const uchar* b0 = r_gate + boff;
            device const uchar* b1 = r_up + boff;
            float sc0 = tv_decode_ue4m3(b0[sub]);
            float sc1 = tv_decode_ue4m3(b1[sub]);
            device const float* xp = xm0 + b * 64u + x_off;
            device const uint* qp0 = reinterpret_cast<device const uint*>(b0 + q_off);
            device const uint* qp1 = reinterpret_cast<device const uint*>(b1 + q_off);
            float4 wlo, whi;
            tv_decode_fp4x8(qp0[0], wlo, whi);
            float dg = tv_fp4_dot_pair(wlo, whi, xp, 0u, 2u);
            tv_decode_fp4x8(qp0[1], wlo, whi);
            dg += tv_fp4_dot_pair(wlo, whi, xp, 1u, 3u);
            g0 = fma(sc0, dg, g0);

            tv_decode_fp4x8(qp1[0], wlo, whi);
            float du = tv_fp4_dot_pair(wlo, whi, xp, 0u, 2u);
            tv_decode_fp4x8(qp1[1], wlo, whi);
            du += tv_fp4_dot_pair(wlo, whi, xp, 1u, 3u);
            u0 = fma(sc1, du, u0);
        }
        float g = simd_sum(g0) * sc;
        float uv = simd_sum(u0) * sc;
        if (lane == 0u) {
            uint slot = UniqueSlot[u * 8u + m0];
            float g_act = p.situ_beta * tv_safe_tanh(g / p.situ_beta) * tv_sigmoid(g);
            float u_act = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uv / p.situ_linear_beta)) : uv;
            HiddenOut[ulong(m0 * p.top_k + slot) * ulong(p.n_ff) + ulong(row)] = g_act * u_act;
        }
        return;
    }

    if (cnt == 2u && p.in_dim == p.blocks * 64u) {
        uint m0 = ctz(mask);
        uint m1 = ctz(mask & ~(1u << m0));
        device const float* xm0 = X + ulong(m0) * xs;
        device const float* xm1 = X + ulong(m1) * xs;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 36ul;
            uint kb = b * 64u + x_off;
            float4 wlo, whi;
            device const uchar* b0 = r_gate + boff;
            float sc0 = tv_decode_ue4m3(b0[sub]);
            device const uint* qp0 = reinterpret_cast<device const uint*>(b0 + q_off);
            tv_decode_fp4x8(qp0[0], wlo, whi);
            float dg0 = tv_fp4_dot_pair(wlo, whi, xm0 + kb, 0u, 2u);
            float dg1 = tv_fp4_dot_pair(wlo, whi, xm1 + kb, 0u, 2u);
            tv_decode_fp4x8(qp0[1], wlo, whi);
            dg0 += tv_fp4_dot_pair(wlo, whi, xm0 + kb, 1u, 3u);
            dg1 += tv_fp4_dot_pair(wlo, whi, xm1 + kb, 1u, 3u);
            g0 = fma(sc0, dg0, g0);
            g1 = fma(sc0, dg1, g1);

            device const uchar* b1 = r_up + boff;
            float sc1 = tv_decode_ue4m3(b1[sub]);
            device const uint* qp1 = reinterpret_cast<device const uint*>(b1 + q_off);
            tv_decode_fp4x8(qp1[0], wlo, whi);
            float du0 = tv_fp4_dot_pair(wlo, whi, xm0 + kb, 0u, 2u);
            float du1 = tv_fp4_dot_pair(wlo, whi, xm1 + kb, 0u, 2u);
            tv_decode_fp4x8(qp1[1], wlo, whi);
            du0 += tv_fp4_dot_pair(wlo, whi, xm0 + kb, 1u, 3u);
            du1 += tv_fp4_dot_pair(wlo, whi, xm1 + kb, 1u, 3u);
            u0 = fma(sc1, du0, u0);
            u1 = fma(sc1, du1, u1);
        }
        float gg0 = simd_sum(g0) * sc, uu0 = simd_sum(u0) * sc;
        float gg1 = simd_sum(g1) * sc, uu1 = simd_sum(u1) * sc;
        if (lane == 0u) {
            uint s0 = UniqueSlot[u * 8u + m0];
            float ga0 = p.situ_beta * tv_safe_tanh(gg0 / p.situ_beta) * tv_sigmoid(gg0);
            float ua0 = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu0 / p.situ_linear_beta)) : uu0;
            HiddenOut[ulong(m0 * p.top_k + s0) * ulong(p.n_ff) + ulong(row)] = ga0 * ua0;

            uint s1 = UniqueSlot[u * 8u + m1];
            float ga1 = p.situ_beta * tv_safe_tanh(gg1 / p.situ_beta) * tv_sigmoid(gg1);
            float ua1 = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu1 / p.situ_linear_beta)) : uu1;
            HiddenOut[ulong(m1 * p.top_k + s1) * ulong(p.n_ff) + ulong(row)] = ga1 * ua1;
        }
        return;
    }

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#if !INK2V_M4_ONLY
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
#endif
    for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
        ulong boff = ulong(b) * 36ul;
        device const uchar* b0 = r_gate + boff;
        device const uchar* b1 = r_up + boff;
        float sc0 = tv_decode_ue4m3(b0[sub]);
        float sc1 = tv_decode_ue4m3(b1[sub]);
        uint k_base = b * 64u + x_off;
        if (k_base + 16u <= p.in_dim) {
            ulong kb = ulong(k_base);
            float4 wlo, whi;
            device const uint* qp0 = reinterpret_cast<device const uint*>(b0 + q_off);
            tv_decode_fp4x8(qp0[0], wlo, whi);
            if (mask & 1u)   { g0 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + kb, 0u, 2u), g0); }
            if (mask & 2u)   { g1 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + xs + kb, 0u, 2u), g1); }
            if (mask & 4u)   { g2 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 2ul*xs + kb, 0u, 2u), g2); }
            if (mask & 8u)   { g3 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 3ul*xs + kb, 0u, 2u), g3); }
#if !INK2V_M4_ONLY
            if (mask & 16u)  { g4 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 4ul*xs + kb, 0u, 2u), g4); }
            if (mask & 32u)  { g5 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 5ul*xs + kb, 0u, 2u), g5); }
            if (mask & 64u)  { g6 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 6ul*xs + kb, 0u, 2u), g6); }
            if (mask & 128u) { g7 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 7ul*xs + kb, 0u, 2u), g7); }
#endif
            tv_decode_fp4x8(qp0[1], wlo, whi);
            if (mask & 1u)   { g0 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + kb, 1u, 3u), g0); }
            if (mask & 2u)   { g1 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + xs + kb, 1u, 3u), g1); }
            if (mask & 4u)   { g2 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 2ul*xs + kb, 1u, 3u), g2); }
            if (mask & 8u)   { g3 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 3ul*xs + kb, 1u, 3u), g3); }
#if !INK2V_M4_ONLY
            if (mask & 16u)  { g4 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 4ul*xs + kb, 1u, 3u), g4); }
            if (mask & 32u)  { g5 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 5ul*xs + kb, 1u, 3u), g5); }
            if (mask & 64u)  { g6 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 6ul*xs + kb, 1u, 3u), g6); }
            if (mask & 128u) { g7 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + 7ul*xs + kb, 1u, 3u), g7); }
#endif

            device const uint* qp1 = reinterpret_cast<device const uint*>(b1 + q_off);
            tv_decode_fp4x8(qp1[0], wlo, whi);
            if (mask & 1u)   { u0 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + kb, 0u, 2u), u0); }
            if (mask & 2u)   { u1 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + xs + kb, 0u, 2u), u1); }
            if (mask & 4u)   { u2 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 2ul*xs + kb, 0u, 2u), u2); }
            if (mask & 8u)   { u3 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 3ul*xs + kb, 0u, 2u), u3); }
#if !INK2V_M4_ONLY
            if (mask & 16u)  { u4 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 4ul*xs + kb, 0u, 2u), u4); }
            if (mask & 32u)  { u5 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 5ul*xs + kb, 0u, 2u), u5); }
            if (mask & 64u)  { u6 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 6ul*xs + kb, 0u, 2u), u6); }
            if (mask & 128u) { u7 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 7ul*xs + kb, 0u, 2u), u7); }
#endif
            tv_decode_fp4x8(qp1[1], wlo, whi);
            if (mask & 1u)   { u0 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + kb, 1u, 3u), u0); }
            if (mask & 2u)   { u1 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + xs + kb, 1u, 3u), u1); }
            if (mask & 4u)   { u2 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 2ul*xs + kb, 1u, 3u), u2); }
            if (mask & 8u)   { u3 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 3ul*xs + kb, 1u, 3u), u3); }
#if !INK2V_M4_ONLY
            if (mask & 16u)  { u4 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 4ul*xs + kb, 1u, 3u), u4); }
            if (mask & 32u)  { u5 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 5ul*xs + kb, 1u, 3u), u5); }
            if (mask & 64u)  { u6 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 6ul*xs + kb, 1u, 3u), u6); }
            if (mask & 128u) { u7 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + 7ul*xs + kb, 1u, 3u), u7); }
#endif
        } else {
            device const uchar* qs0 = b0 + q_off;
            device const uchar* qs1 = b1 + q_off;
            for (uint j = 0u; j < 8u; ++j) {
                uchar a = qs0[j], c = qs1[j];
                uint k_lo = k_base + j;
                uint k_hi = k_lo + 8u;
                if (k_lo < p.in_dim) {
                    float wgl = sc0 * tv_e2m1_2x(a & 0x0Fu), wul = sc1 * tv_e2m1_2x(c & 0x0Fu);
                    if (mask & 1u)   { float xv = X[k_lo];          g0 = fma(wgl, xv, g0); u0 = fma(wul, xv, u0); }
                    if (mask & 2u)   { float xv = X[xs + k_lo];     g1 = fma(wgl, xv, g1); u1 = fma(wul, xv, u1); }
                    if (mask & 4u)   { float xv = X[2ul*xs + k_lo]; g2 = fma(wgl, xv, g2); u2 = fma(wul, xv, u2); }
                    if (mask & 8u)   { float xv = X[3ul*xs + k_lo]; g3 = fma(wgl, xv, g3); u3 = fma(wul, xv, u3); }
#if !INK2V_M4_ONLY
                    if (mask & 16u)  { float xv = X[4ul*xs + k_lo]; g4 = fma(wgl, xv, g4); u4 = fma(wul, xv, u4); }
                    if (mask & 32u)  { float xv = X[5ul*xs + k_lo]; g5 = fma(wgl, xv, g5); u5 = fma(wul, xv, u5); }
                    if (mask & 64u)  { float xv = X[6ul*xs + k_lo]; g6 = fma(wgl, xv, g6); u6 = fma(wul, xv, u6); }
                    if (mask & 128u) { float xv = X[7ul*xs + k_lo]; g7 = fma(wgl, xv, g7); u7 = fma(wul, xv, u7); }
#endif
                }
                if (k_hi < p.in_dim) {
                    float wgh = sc0 * tv_e2m1_2x(a >> 4u), wuh = sc1 * tv_e2m1_2x(c >> 4u);
                    if (mask & 1u)   { float xv = X[k_hi];          g0 = fma(wgh, xv, g0); u0 = fma(wuh, xv, u0); }
                    if (mask & 2u)   { float xv = X[xs + k_hi];     g1 = fma(wgh, xv, g1); u1 = fma(wuh, xv, u1); }
                    if (mask & 4u)   { float xv = X[2ul*xs + k_hi]; g2 = fma(wgh, xv, g2); u2 = fma(wuh, xv, u2); }
                    if (mask & 8u)   { float xv = X[3ul*xs + k_hi]; g3 = fma(wgh, xv, g3); u3 = fma(wuh, xv, u3); }
#if !INK2V_M4_ONLY
                    if (mask & 16u)  { float xv = X[4ul*xs + k_hi]; g4 = fma(wgh, xv, g4); u4 = fma(wuh, xv, u4); }
                    if (mask & 32u)  { float xv = X[5ul*xs + k_hi]; g5 = fma(wgh, xv, g5); u5 = fma(wuh, xv, u5); }
                    if (mask & 64u)  { float xv = X[6ul*xs + k_hi]; g6 = fma(wgh, xv, g6); u6 = fma(wuh, xv, u6); }
                    if (mask & 128u) { float xv = X[7ul*xs + k_hi]; g7 = fma(wgh, xv, g7); u7 = fma(wuh, xv, u7); }
#endif
                }
            }
        }
    }
    #define INK2V_EMIT_GU(M_IDX, BIT, GR, UR) \
        if (mask & (BIT)) { \
            float gg = simd_sum(GR) * sc; \
            float uu = simd_sum(UR) * sc; \
            if (lane == 0u) { \
                uint sl = UniqueSlot[u * 8u + (M_IDX)]; \
                float ga = p.situ_beta * tv_safe_tanh(gg / p.situ_beta) * tv_sigmoid(gg); \
                float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu / p.situ_linear_beta)) : uu; \
                HiddenOut[ulong((M_IDX) * p.top_k + sl) * ulong(p.n_ff) + ulong(row)] = ga * ua; \
            } \
        }
    INK2V_EMIT_GU(0u, 1u,   g0, u0)
    INK2V_EMIT_GU(1u, 2u,   g1, u1)
    INK2V_EMIT_GU(2u, 4u,   g2, u2)
    INK2V_EMIT_GU(3u, 8u,   g3, u3)
#if !INK2V_M4_ONLY
    INK2V_EMIT_GU(4u, 16u,  g4, u4)
    INK2V_EMIT_GU(5u, 32u,  g5, u5)
    INK2V_EMIT_GU(6u, 64u,  g6, u6)
    INK2V_EMIT_GU(7u, 128u, g7, u7)
#endif
    #undef INK2V_EMIT_GU
}

// 16) High-bandwidth Expert-deduplicated Q5_K Gate+Up + SITU (blk.20..23):
// Specialized branchless cnt==1 and cnt==2 fast paths + split gate/up register reuse; 4 rows/TG.
kernel void tv_ink2v_moe_gate_up_dedup_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* UniqueCount [[buffer(3)]],
    device const uint* UniqueExpId [[buffer(4)]],
    device const uint* UniqueMask [[buffer(5)]],
    device const uint* UniqueSlot [[buffer(6)]],
    device float* HiddenOut [[buffer(7)]],
    constant Ink2VMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint u = tgid.y;
    if (u >= UniqueCount[0]) { return; }
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.n_ff) { return; }

    uint eid = UniqueExpId[u];
    uint mask = UniqueMask[u];
    uint cnt = popcount(mask);
    float sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 176ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* base = Slab + ulong(eid) * exp_bytes;
    device const uchar* r_gate = base + ulong(row) * row_bytes;
    device const uchar* r_up   = base + ulong(row + p.n_ff) * row_bytes;
    ulong xs = ulong(p.in_dim);

    if (cnt == 1u && p.in_dim == p.blocks * 256u) {
        uint m0 = ctz(mask);
        device const float* xm0 = X + ulong(m0) * xs;
        float g0 = 0.0f, u0 = 0.0f;
        for (uint b = 0u; b < p.blocks; ++b) {
            ulong boff = ulong(b) * 176ul;
            uint k_base = b * 256u;
            // Gate block
            device const uchar* bg = r_gate + boff;
            float dg = float(*(device const half*)(bg)), dming = float(*(device const half*)(bg + 2u));
            uint slo, shi, mlo, mhi;
            tv_unpack_k4_scales(bg, slo, shi, mlo, mhi);
            uchar qh = bg[16u + lane];
            device const uchar* qs = bg + 48u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint sh = (ch & 1u) * 16u;
                uint sw = (ch < 2u) ? slo : shi;
                uint mw = (ch < 2u) ? mlo : mhi;
                float d1 = dg * float((sw >> sh) & 0xFFu), mn1 = dming * float((mw >> sh) & 0xFFu);
                float d2 = dg * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dming * float((mw >> (sh + 8u)) & 0xFFu);
                uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
                uchar q = qs[ch * 32u + lane];
                uint il = k_base + ch * 64u + lane;
                g0 = fma(fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1), xm0[il], g0);
                g0 = fma(fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2), xm0[il + 32u], g0);
            }
            // Up block (reuses slo/shi/mlo/mhi/qh/qs registers)
            device const uchar* bu = r_up + boff;
            float du = float(*(device const half*)(bu)), dminu = float(*(device const half*)(bu + 2u));
            tv_unpack_k4_scales(bu, slo, shi, mlo, mhi);
            qh = bu[16u + lane];
            qs = bu + 48u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint sh = (ch & 1u) * 16u;
                uint sw = (ch < 2u) ? slo : shi;
                uint mw = (ch < 2u) ? mlo : mhi;
                float d1 = du * float((sw >> sh) & 0xFFu), mn1 = dminu * float((mw >> sh) & 0xFFu);
                float d2 = du * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dminu * float((mw >> (sh + 8u)) & 0xFFu);
                uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
                uchar q = qs[ch * 32u + lane];
                uint il = k_base + ch * 64u + lane;
                u0 = fma(fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1), xm0[il], u0);
                u0 = fma(fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2), xm0[il + 32u], u0);
            }
        }
        float gg = simd_sum(g0) * sc;
        float uu = simd_sum(u0) * sc;
        if (lane == 0u) {
            uint sl = UniqueSlot[u * 8u + m0];
            float ga = p.situ_beta * tv_safe_tanh(gg / p.situ_beta) * tv_sigmoid(gg);
            float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu / p.situ_linear_beta)) : uu;
            HiddenOut[ulong(m0 * p.top_k + sl) * ulong(p.n_ff) + ulong(row)] = ga * ua;
        }
        return;
    }

    if (cnt == 2u && p.in_dim == p.blocks * 256u) {
        uint m0 = ctz(mask);
        uint m1 = ctz(mask & ~(1u << m0));
        device const float* xm0 = X + ulong(m0) * xs;
        device const float* xm1 = X + ulong(m1) * xs;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint b = 0u; b < p.blocks; ++b) {
            ulong boff = ulong(b) * 176ul;
            uint k_base = b * 256u;
            device const uchar* bg = r_gate + boff;
            float dg = float(*(device const half*)(bg)), dming = float(*(device const half*)(bg + 2u));
            uint slo, shi, mlo, mhi;
            tv_unpack_k4_scales(bg, slo, shi, mlo, mhi);
            uchar qh = bg[16u + lane];
            device const uchar* qs = bg + 48u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint sh = (ch & 1u) * 16u;
                uint sw = (ch < 2u) ? slo : shi;
                uint mw = (ch < 2u) ? mlo : mhi;
                float d1 = dg * float((sw >> sh) & 0xFFu), mn1 = dming * float((mw >> sh) & 0xFFu);
                float d2 = dg * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dming * float((mw >> (sh + 8u)) & 0xFFu);
                uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
                uchar q = qs[ch * 32u + lane];
                float wl = fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1);
                float wh = fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2);
                uint il = k_base + ch * 64u + lane;
                g0 = fma(wl, xm0[il], fma(wh, xm0[il + 32u], g0));
                g1 = fma(wl, xm1[il], fma(wh, xm1[il + 32u], g1));
            }
            device const uchar* bu = r_up + boff;
            float du = float(*(device const half*)(bu)), dminu = float(*(device const half*)(bu + 2u));
            tv_unpack_k4_scales(bu, slo, shi, mlo, mhi);
            qh = bu[16u + lane];
            qs = bu + 48u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint sh = (ch & 1u) * 16u;
                uint sw = (ch < 2u) ? slo : shi;
                uint mw = (ch < 2u) ? mlo : mhi;
                float d1 = du * float((sw >> sh) & 0xFFu), mn1 = dminu * float((mw >> sh) & 0xFFu);
                float d2 = du * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dminu * float((mw >> (sh + 8u)) & 0xFFu);
                uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
                uchar q = qs[ch * 32u + lane];
                float wl = fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1);
                float wh = fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2);
                uint il = k_base + ch * 64u + lane;
                u0 = fma(wl, xm0[il], fma(wh, xm0[il + 32u], u0));
                u1 = fma(wl, xm1[il], fma(wh, xm1[il + 32u], u1));
            }
        }
        float gg0 = simd_sum(g0) * sc, uu0 = simd_sum(u0) * sc;
        float gg1 = simd_sum(g1) * sc, uu1 = simd_sum(u1) * sc;
        if (lane == 0u) {
            uint s0 = UniqueSlot[u * 8u + m0];
            float ga0 = p.situ_beta * tv_safe_tanh(gg0 / p.situ_beta) * tv_sigmoid(gg0);
            float ua0 = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu0 / p.situ_linear_beta)) : uu0;
            HiddenOut[ulong(m0 * p.top_k + s0) * ulong(p.n_ff) + ulong(row)] = ga0 * ua0;

            uint s1 = UniqueSlot[u * 8u + m1];
            float ga1 = p.situ_beta * tv_safe_tanh(gg1 / p.situ_beta) * tv_sigmoid(gg1);
            float ua1 = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu1 / p.situ_linear_beta)) : uu1;
            HiddenOut[ulong(m1 * p.top_k + s1) * ulong(p.n_ff) + ulong(row)] = ga1 * ua1;
        }
        return;
    }

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    for (uint b = 0u; b < p.blocks; ++b) {
        ulong boff = ulong(b) * 176ul;
        uint k_base = b * 256u;
        device const uchar* bg = r_gate + boff;
        float dg = float(*(device const half*)(bg)), dming = float(*(device const half*)(bg + 2u));
        uint slo, shi, mlo, mhi;
        tv_unpack_k4_scales(bg, slo, shi, mlo, mhi);
        uchar qh = bg[16u + lane];
        device const uchar* qs = bg + 48u;
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint sh = (ch & 1u) * 16u;
            uint sw = (ch < 2u) ? slo : shi;
            uint mw = (ch < 2u) ? mlo : mhi;
            float d1 = dg * float((sw >> sh) & 0xFFu), mn1 = dming * float((mw >> sh) & 0xFFu);
            float d2 = dg * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dming * float((mw >> (sh + 8u)) & 0xFFu);
            uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
            uchar q = qs[ch * 32u + lane];
            float wl = fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1);
            float wh = fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2);
            uint il = k_base + ch * 64u + lane;
            uint ih = il + 32u;
            if (il < p.in_dim) {
                if (mask & 1u)   { g0 = fma(wl, X[il], g0); }
                if (mask & 2u)   { g1 = fma(wl, X[xs + il], g1); }
                if (mask & 4u)   { g2 = fma(wl, X[2ul*xs + il], g2); }
                if (mask & 8u)   { g3 = fma(wl, X[3ul*xs + il], g3); }
                if (mask & 16u)  { g4 = fma(wl, X[4ul*xs + il], g4); }
                if (mask & 32u)  { g5 = fma(wl, X[5ul*xs + il], g5); }
                if (mask & 64u)  { g6 = fma(wl, X[6ul*xs + il], g6); }
                if (mask & 128u) { g7 = fma(wl, X[7ul*xs + il], g7); }
            }
            if (ih < p.in_dim) {
                if (mask & 1u)   { g0 = fma(wh, X[ih], g0); }
                if (mask & 2u)   { g1 = fma(wh, X[xs + ih], g1); }
                if (mask & 4u)   { g2 = fma(wh, X[2ul*xs + ih], g2); }
                if (mask & 8u)   { g3 = fma(wh, X[3ul*xs + ih], g3); }
                if (mask & 16u)  { g4 = fma(wh, X[4ul*xs + ih], g4); }
                if (mask & 32u)  { g5 = fma(wh, X[5ul*xs + ih], g5); }
                if (mask & 64u)  { g6 = fma(wh, X[6ul*xs + ih], g6); }
                if (mask & 128u) { g7 = fma(wh, X[7ul*xs + ih], g7); }
            }
        }
        device const uchar* bu = r_up + boff;
        float du = float(*(device const half*)(bu)), dminu = float(*(device const half*)(bu + 2u));
        tv_unpack_k4_scales(bu, slo, shi, mlo, mhi);
        qh = bu[16u + lane];
        qs = bu + 48u;
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint sh = (ch & 1u) * 16u;
            uint sw = (ch < 2u) ? slo : shi;
            uint mw = (ch < 2u) ? mlo : mhi;
            float d1 = du * float((sw >> sh) & 0xFFu), mn1 = dminu * float((mw >> sh) & 0xFFu);
            float d2 = du * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dminu * float((mw >> (sh + 8u)) & 0xFFu);
            uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
            uchar q = qs[ch * 32u + lane];
            float wl = fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1);
            float wh = fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2);
            uint il = k_base + ch * 64u + lane;
            uint ih = il + 32u;
            if (il < p.in_dim) {
                if (mask & 1u)   { u0 = fma(wl, X[il], u0); }
                if (mask & 2u)   { u1 = fma(wl, X[xs + il], u1); }
                if (mask & 4u)   { u2 = fma(wl, X[2ul*xs + il], u2); }
                if (mask & 8u)   { u3 = fma(wl, X[3ul*xs + il], u3); }
                if (mask & 16u)  { u4 = fma(wl, X[4ul*xs + il], u4); }
                if (mask & 32u)  { u5 = fma(wl, X[5ul*xs + il], u5); }
                if (mask & 64u)  { u6 = fma(wl, X[6ul*xs + il], u6); }
                if (mask & 128u) { u7 = fma(wl, X[7ul*xs + il], u7); }
            }
            if (ih < p.in_dim) {
                if (mask & 1u)   { u0 = fma(wh, X[ih], u0); }
                if (mask & 2u)   { u1 = fma(wh, X[xs + ih], u1); }
                if (mask & 4u)   { u2 = fma(wh, X[2ul*xs + ih], u2); }
                if (mask & 8u)   { u3 = fma(wh, X[3ul*xs + ih], u3); }
                if (mask & 16u)  { u4 = fma(wh, X[4ul*xs + ih], u4); }
                if (mask & 32u)  { u5 = fma(wh, X[5ul*xs + ih], u5); }
                if (mask & 64u)  { u6 = fma(wh, X[6ul*xs + ih], u6); }
                if (mask & 128u) { u7 = fma(wh, X[7ul*xs + ih], u7); }
            }
        }
    }

    #define INK2V_EMIT_Q5(M_IDX, BIT, GR, UR) \
        if (mask & (BIT)) { \
            float gg = simd_sum(GR) * sc; \
            float uu = simd_sum(UR) * sc; \
            if (lane == 0u) { \
                uint sl = UniqueSlot[u * 8u + (M_IDX)]; \
                float ga = p.situ_beta * tv_safe_tanh(gg / p.situ_beta) * tv_sigmoid(gg); \
                float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu / p.situ_linear_beta)) : uu; \
                HiddenOut[ulong((M_IDX) * p.top_k + sl) * ulong(p.n_ff) + ulong(row)] = ga * ua; \
            } \
        }
    INK2V_EMIT_Q5(0u, 1u,   g0, u0)
    INK2V_EMIT_Q5(1u, 2u,   g1, u1)
    INK2V_EMIT_Q5(2u, 4u,   g2, u2)
    INK2V_EMIT_Q5(3u, 8u,   g3, u3)
    INK2V_EMIT_Q5(4u, 16u,  g4, u4)
    INK2V_EMIT_Q5(5u, 32u,  g5, u5)
    INK2V_EMIT_Q5(6u, 64u,  g6, u6)
    INK2V_EMIT_Q5(7u, 128u, g7, u7)
    #undef INK2V_EMIT_Q5
}

// 17) Stage-1 Parallel Expert-deduplicated NVFP4 MoE Down: grid (ceil(out_dim/8), max_u), TPTG (32, 4).
// 2 rows per SIMD-group (8 rows/TG) cuts TG count 4x and reuses Hidden vectors in registers!
kernel void tv_ink2v_moe_down_stage1_nvfp4(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* UniqueCount [[buffer(3)]],
    device const uint* UniqueExpId [[buffer(4)]],
    device const uint* UniqueMask [[buffer(5)]],
    device const uint* UniqueSlot [[buffer(6)]],
    device const float* UniqueWeight [[buffer(7)]],
    device float* DownParts [[buffer(8)]],
    constant Ink2VMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint u = tgid.y;
    if (u >= UniqueCount[0]) { return; }
    uint lane = tptg.x;
    uint row0 = (tgid.x * 4u + tptg.y) * 2u;
    if (row0 >= p.out_dim) { return; }
    bool has_row1 = (row0 + 1u < p.out_dim);

    uint eid = UniqueExpId[u];
    uint mask = UniqueMask[u];
    uint cnt = popcount(mask);
    float exp_sc = ExpScales[eid];

    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* r0_ptr = Slab + ulong(eid) * exp_bytes + ulong(row0) * row_bytes;
    device const uchar* r1_ptr = r0_ptr + row_bytes;
    uint blk_in_warp = lane >> 2u;
    uint sub = lane & 3u;
    uint q_off = 4u + (sub << 3u);
    uint x_off = sub << 4u;
    ulong hid_s = ulong(p.in_dim);
    ulong od = ulong(p.out_dim);

    if (cnt == 1u && has_row1 && p.in_dim == p.blocks * 64u) {
        uint m0 = ctz(mask);
        uint s0 = UniqueSlot[u * 8u + m0];
        float w0_sc = UniqueWeight[u * 8u + m0] * exp_sc;
        device const float* xm0 = Hidden + ulong(m0 * p.top_k + s0) * hid_s;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 36ul;
            device const float* xp = xm0 + b * 64u + x_off;
            float4 wlo, whi;

            device const uchar* b0 = r0_ptr + boff;
            float sc0 = tv_decode_ue4m3(b0[sub]);
            device const uint* qp0 = reinterpret_cast<device const uint*>(b0 + q_off);
            tv_decode_fp4x8(qp0[0], wlo, whi);
            float d0v = tv_fp4_dot_pair(wlo, whi, xp, 0u, 2u);
            tv_decode_fp4x8(qp0[1], wlo, whi);
            d0v += tv_fp4_dot_pair(wlo, whi, xp, 1u, 3u);
            acc0 = fma(sc0, d0v, acc0);

            device const uchar* b1 = r1_ptr + boff;
            float sc1 = tv_decode_ue4m3(b1[sub]);
            device const uint* qp1 = reinterpret_cast<device const uint*>(b1 + q_off);
            tv_decode_fp4x8(qp1[0], wlo, whi);
            float d1v = tv_fp4_dot_pair(wlo, whi, xp, 0u, 2u);
            tv_decode_fp4x8(qp1[1], wlo, whi);
            d1v += tv_fp4_dot_pair(wlo, whi, xp, 1u, 3u);
            acc1 = fma(sc1, d1v, acc1);
        }
        float v0 = simd_sum(acc0) * w0_sc;
        float v1 = simd_sum(acc1) * w0_sc;
        if (lane == 0u) {
            ulong dst = ulong(m0 * p.top_k + s0) * od + ulong(row0);
            DownParts[dst] = v0;
            DownParts[dst + 1ul] = v1;
        }
        return;
    }

    if (cnt == 2u && has_row1 && p.in_dim == p.blocks * 64u) {
        uint m0 = ctz(mask);
        uint m1 = ctz(mask & ~(1u << m0));
        uint s0 = UniqueSlot[u * 8u + m0], s1 = UniqueSlot[u * 8u + m1];
        float w0_sc = UniqueWeight[u * 8u + m0] * exp_sc;
        float w1_sc = UniqueWeight[u * 8u + m1] * exp_sc;
        device const float* xm0 = Hidden + ulong(m0 * p.top_k + s0) * hid_s;
        device const float* xm1 = Hidden + ulong(m1 * p.top_k + s1) * hid_s;
        float r0_m0 = 0.0f, r0_m1 = 0.0f, r1_m0 = 0.0f, r1_m1 = 0.0f;
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 36ul;
            uint kb = b * 64u + x_off;
            float4 wlo, whi;

            device const uchar* b0 = r0_ptr + boff;
            float sc0 = tv_decode_ue4m3(b0[sub]);
            device const uint* qp0 = reinterpret_cast<device const uint*>(b0 + q_off);
            tv_decode_fp4x8(qp0[0], wlo, whi);
            float t00 = tv_fp4_dot_pair(wlo, whi, xm0 + kb, 0u, 2u);
            float t01 = tv_fp4_dot_pair(wlo, whi, xm1 + kb, 0u, 2u);
            tv_decode_fp4x8(qp0[1], wlo, whi);
            t00 += tv_fp4_dot_pair(wlo, whi, xm0 + kb, 1u, 3u);
            t01 += tv_fp4_dot_pair(wlo, whi, xm1 + kb, 1u, 3u);
            r0_m0 = fma(sc0, t00, r0_m0);
            r0_m1 = fma(sc0, t01, r0_m1);

            device const uchar* b1 = r1_ptr + boff;
            float sc1 = tv_decode_ue4m3(b1[sub]);
            device const uint* qp1 = reinterpret_cast<device const uint*>(b1 + q_off);
            tv_decode_fp4x8(qp1[0], wlo, whi);
            float t10 = tv_fp4_dot_pair(wlo, whi, xm0 + kb, 0u, 2u);
            float t11 = tv_fp4_dot_pair(wlo, whi, xm1 + kb, 0u, 2u);
            tv_decode_fp4x8(qp1[1], wlo, whi);
            t10 += tv_fp4_dot_pair(wlo, whi, xm0 + kb, 1u, 3u);
            t11 += tv_fp4_dot_pair(wlo, whi, xm1 + kb, 1u, 3u);
            r1_m0 = fma(sc1, t10, r1_m0);
            r1_m1 = fma(sc1, t11, r1_m1);
        }
        float v00 = simd_sum(r0_m0) * w0_sc, v01 = simd_sum(r0_m1) * w1_sc;
        float v10 = simd_sum(r1_m0) * w0_sc, v11 = simd_sum(r1_m1) * w1_sc;
        if (lane == 0u) {
            ulong d0 = ulong(m0 * p.top_k + s0) * od + ulong(row0);
            ulong d1 = ulong(m1 * p.top_k + s1) * od + ulong(row0);
            DownParts[d0] = v00; DownParts[d0 + 1ul] = v10;
            DownParts[d1] = v01; DownParts[d1 + 1ul] = v11;
        }
        return;
    }

    // General path (handles row0 and optional row0+1 cleanly).
    for (uint rr = 0u; rr < 2u; ++rr) {
        uint row = row0 + rr;
        if (row >= p.out_dim) { break; }
        device const uchar* row_ptr = (rr == 0u) ? r0_ptr : r1_ptr;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if !INK2V_M4_ONLY
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
#endif
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 36ul;
            float sc = tv_decode_ue4m3(blk[sub]);
            uint k_base = b * 64u + x_off;
            if (k_base + 16u <= p.in_dim) {
                device const uint* qp = reinterpret_cast<device const uint*>(blk + q_off);
                float4 wlo, whi;
                tv_decode_fp4x8(qp[0], wlo, whi);
                if (mask & 1u)   { d0 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(0u * p.top_k + UniqueSlot[u*8u + 0u]) * hid_s + k_base, 0u, 2u), d0); }
                if (mask & 2u)   { d1 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(1u * p.top_k + UniqueSlot[u*8u + 1u]) * hid_s + k_base, 0u, 2u), d1); }
                if (mask & 4u)   { d2 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(2u * p.top_k + UniqueSlot[u*8u + 2u]) * hid_s + k_base, 0u, 2u), d2); }
                if (mask & 8u)   { d3 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(3u * p.top_k + UniqueSlot[u*8u + 3u]) * hid_s + k_base, 0u, 2u), d3); }
#if !INK2V_M4_ONLY
                if (mask & 16u)  { d4 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(4u * p.top_k + UniqueSlot[u*8u + 4u]) * hid_s + k_base, 0u, 2u), d4); }
                if (mask & 32u)  { d5 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(5u * p.top_k + UniqueSlot[u*8u + 5u]) * hid_s + k_base, 0u, 2u), d5); }
                if (mask & 64u)  { d6 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(6u * p.top_k + UniqueSlot[u*8u + 6u]) * hid_s + k_base, 0u, 2u), d6); }
                if (mask & 128u) { d7 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(7u * p.top_k + UniqueSlot[u*8u + 7u]) * hid_s + k_base, 0u, 2u), d7); }
#endif
                tv_decode_fp4x8(qp[1], wlo, whi);
                if (mask & 1u)   { d0 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(0u * p.top_k + UniqueSlot[u*8u + 0u]) * hid_s + k_base, 1u, 3u), d0); }
                if (mask & 2u)   { d1 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(1u * p.top_k + UniqueSlot[u*8u + 1u]) * hid_s + k_base, 1u, 3u), d1); }
                if (mask & 4u)   { d2 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(2u * p.top_k + UniqueSlot[u*8u + 2u]) * hid_s + k_base, 1u, 3u), d2); }
                if (mask & 8u)   { d3 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(3u * p.top_k + UniqueSlot[u*8u + 3u]) * hid_s + k_base, 1u, 3u), d3); }
#if !INK2V_M4_ONLY
                if (mask & 16u)  { d4 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(4u * p.top_k + UniqueSlot[u*8u + 4u]) * hid_s + k_base, 1u, 3u), d4); }
                if (mask & 32u)  { d5 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(5u * p.top_k + UniqueSlot[u*8u + 5u]) * hid_s + k_base, 1u, 3u), d5); }
                if (mask & 64u)  { d6 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(6u * p.top_k + UniqueSlot[u*8u + 6u]) * hid_s + k_base, 1u, 3u), d6); }
                if (mask & 128u) { d7 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + ulong(7u * p.top_k + UniqueSlot[u*8u + 7u]) * hid_s + k_base, 1u, 3u), d7); }
#endif
            } else {
                device const uchar* qs = blk + q_off;
                for (uint j = 0u; j < 8u; ++j) {
                    uchar q = qs[j];
                    uint k_lo = k_base + j;
                    uint k_hi = k_lo + 8u;
                    if (k_lo < p.in_dim) {
                        float wl = sc * tv_e2m1_2x(q & 0x0Fu);
                        if (mask & 1u)   { d0 = fma(wl, Hidden[ulong(0u * p.top_k + UniqueSlot[u*8u + 0u]) * hid_s + k_lo], d0); }
                        if (mask & 2u)   { d1 = fma(wl, Hidden[ulong(1u * p.top_k + UniqueSlot[u*8u + 1u]) * hid_s + k_lo], d1); }
                        if (mask & 4u)   { d2 = fma(wl, Hidden[ulong(2u * p.top_k + UniqueSlot[u*8u + 2u]) * hid_s + k_lo], d2); }
                        if (mask & 8u)   { d3 = fma(wl, Hidden[ulong(3u * p.top_k + UniqueSlot[u*8u + 3u]) * hid_s + k_lo], d3); }
#if !INK2V_M4_ONLY
                        if (mask & 16u)  { d4 = fma(wl, Hidden[ulong(4u * p.top_k + UniqueSlot[u*8u + 4u]) * hid_s + k_lo], d4); }
                        if (mask & 32u)  { d5 = fma(wl, Hidden[ulong(5u * p.top_k + UniqueSlot[u*8u + 5u]) * hid_s + k_lo], d5); }
                        if (mask & 64u)  { d6 = fma(wl, Hidden[ulong(6u * p.top_k + UniqueSlot[u*8u + 6u]) * hid_s + k_lo], d6); }
                        if (mask & 128u) { d7 = fma(wl, Hidden[ulong(7u * p.top_k + UniqueSlot[u*8u + 7u]) * hid_s + k_lo], d7); }
#endif
                    }
                    if (k_hi < p.in_dim) {
                        float wh = sc * tv_e2m1_2x(q >> 4u);
                        if (mask & 1u)   { d0 = fma(wh, Hidden[ulong(0u * p.top_k + UniqueSlot[u*8u + 0u]) * hid_s + k_hi], d0); }
                        if (mask & 2u)   { d1 = fma(wh, Hidden[ulong(1u * p.top_k + UniqueSlot[u*8u + 1u]) * hid_s + k_hi], d1); }
                        if (mask & 4u)   { d2 = fma(wh, Hidden[ulong(2u * p.top_k + UniqueSlot[u*8u + 2u]) * hid_s + k_hi], d2); }
                        if (mask & 8u)   { d3 = fma(wh, Hidden[ulong(3u * p.top_k + UniqueSlot[u*8u + 3u]) * hid_s + k_hi], d3); }
#if !INK2V_M4_ONLY
                        if (mask & 16u)  { d4 = fma(wh, Hidden[ulong(4u * p.top_k + UniqueSlot[u*8u + 4u]) * hid_s + k_hi], d4); }
                        if (mask & 32u)  { d5 = fma(wh, Hidden[ulong(5u * p.top_k + UniqueSlot[u*8u + 5u]) * hid_s + k_hi], d5); }
                        if (mask & 64u)  { d6 = fma(wh, Hidden[ulong(6u * p.top_k + UniqueSlot[u*8u + 6u]) * hid_s + k_hi], d6); }
                        if (mask & 128u) { d7 = fma(wh, Hidden[ulong(7u * p.top_k + UniqueSlot[u*8u + 7u]) * hid_s + k_hi], d7); }
#endif
                    }
                }
            }
        }
        #define INK2V_EMIT_DN(M_IDX, BIT, REG) \
            if (mask & (BIT)) { \
                float v = simd_sum(REG) * (UniqueWeight[u*8u + (M_IDX)] * exp_sc); \
                if (lane == 0u) { \
                    uint sl = UniqueSlot[u*8u + (M_IDX)]; \
                    DownParts[ulong((M_IDX) * p.top_k + sl) * od + ulong(row)] = v; \
                } \
            }
        INK2V_EMIT_DN(0u, 1u,   d0)
        INK2V_EMIT_DN(1u, 2u,   d1)
        INK2V_EMIT_DN(2u, 4u,   d2)
        INK2V_EMIT_DN(3u, 8u,   d3)
#if !INK2V_M4_ONLY
        INK2V_EMIT_DN(4u, 16u,  d4)
        INK2V_EMIT_DN(5u, 32u,  d5)
        INK2V_EMIT_DN(6u, 64u,  d6)
        INK2V_EMIT_DN(7u, 128u, d7)
#endif
        #undef INK2V_EMIT_DN
    }
}

// 18) Stage-1 Parallel Expert-deduplicated Q8_0 MoE Down (blk.20..23): grid (ceil(out_dim/4), max_u), TPTG (32, 4).
kernel void tv_ink2v_moe_down_stage1_q8_0(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* UniqueCount [[buffer(3)]],
    device const uint* UniqueExpId [[buffer(4)]],
    device const uint* UniqueMask [[buffer(5)]],
    device const uint* UniqueSlot [[buffer(6)]],
    device const float* UniqueWeight [[buffer(7)]],
    device float* DownParts [[buffer(8)]],
    constant Ink2VMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint u = tgid.y;
    if (u >= UniqueCount[0]) { return; }
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }

    uint eid = UniqueExpId[u];
    uint mask = UniqueMask[u];
    uint cnt = popcount(mask);
    float exp_sc = ExpScales[eid];

    ulong row_bytes = ulong(p.blocks) * 34ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* row_ptr = Slab + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    ulong hid_s = ulong(p.in_dim);
    ulong od = ulong(p.out_dim);

    if (cnt == 1u && p.in_dim == p.blocks * 32u) {
        uint m0 = ctz(mask);
        uint s0 = UniqueSlot[u * 8u + m0];
        float w0_sc = UniqueWeight[u * 8u + m0] * exp_sc;
        device const float* xm0 = Hidden + ulong(m0 * p.top_k + s0) * hid_s;
        float acc = 0.0f;
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            acc = fma(d, tv_q8_dot_pair(float4(char4(qp[0])), float4(char4(qp[1])), xm0 + b * 32u + x_off), acc);
        }
        float v = simd_sum(acc) * w0_sc;
        if (lane == 0u) { DownParts[ulong(m0 * p.top_k + s0) * od + ulong(row)] = v; }
        return;
    }

    if (cnt == 2u && p.in_dim == p.blocks * 32u) {
        uint m0 = ctz(mask);
        uint m1 = ctz(mask & ~(1u << m0));
        uint s0 = UniqueSlot[u * 8u + m0], s1 = UniqueSlot[u * 8u + m1];
        float w0_sc = UniqueWeight[u * 8u + m0] * exp_sc;
        float w1_sc = UniqueWeight[u * 8u + m1] * exp_sc;
        device const float* xm0 = Hidden + ulong(m0 * p.top_k + s0) * hid_s;
        device const float* xm1 = Hidden + ulong(m1 * p.top_k + s1) * hid_s;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])), w1 = float4(char4(qp[1]));
            uint kb = b * 32u + x_off;
            acc0 = fma(d, tv_q8_dot_pair(w0, w1, xm0 + kb), acc0);
            acc1 = fma(d, tv_q8_dot_pair(w0, w1, xm1 + kb), acc1);
        }
        float v0 = simd_sum(acc0) * w0_sc;
        float v1 = simd_sum(acc1) * w1_sc;
        if (lane == 0u) {
            DownParts[ulong(m0 * p.top_k + s0) * od + ulong(row)] = v0;
            DownParts[ulong(m1 * p.top_k + s1) * od + ulong(row)] = v1;
        }
        return;
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        float d = float(*(device const half*)(blk));
        uint k_base = b * 32u + x_off;
        if (k_base + 8u <= p.in_dim) {
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])), w1 = float4(char4(qp[1]));
            if (mask & 1u)   { d0 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(0u * p.top_k + UniqueSlot[u*8u + 0u]) * hid_s + k_base), d0); }
            if (mask & 2u)   { d1 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(1u * p.top_k + UniqueSlot[u*8u + 1u]) * hid_s + k_base), d1); }
            if (mask & 4u)   { d2 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(2u * p.top_k + UniqueSlot[u*8u + 2u]) * hid_s + k_base), d2); }
            if (mask & 8u)   { d3 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(3u * p.top_k + UniqueSlot[u*8u + 3u]) * hid_s + k_base), d3); }
            if (mask & 16u)  { d4 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(4u * p.top_k + UniqueSlot[u*8u + 4u]) * hid_s + k_base), d4); }
            if (mask & 32u)  { d5 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(5u * p.top_k + UniqueSlot[u*8u + 5u]) * hid_s + k_base), d5); }
            if (mask & 64u)  { d6 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(6u * p.top_k + UniqueSlot[u*8u + 6u]) * hid_s + k_base), d6); }
            if (mask & 128u) { d7 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + ulong(7u * p.top_k + UniqueSlot[u*8u + 7u]) * hid_s + k_base), d7); }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                uint idx = k_base + j;
                if (idx < p.in_dim) {
                    float wv = d * float(as_type<char>(blk[q_off + j]));
                    if (mask & 1u)   { d0 = fma(wv, Hidden[ulong(0u * p.top_k + UniqueSlot[u*8u + 0u]) * hid_s + idx], d0); }
                    if (mask & 2u)   { d1 = fma(wv, Hidden[ulong(1u * p.top_k + UniqueSlot[u*8u + 1u]) * hid_s + idx], d1); }
                    if (mask & 4u)   { d2 = fma(wv, Hidden[ulong(2u * p.top_k + UniqueSlot[u*8u + 2u]) * hid_s + idx], d2); }
                    if (mask & 8u)   { d3 = fma(wv, Hidden[ulong(3u * p.top_k + UniqueSlot[u*8u + 3u]) * hid_s + idx], d3); }
                    if (mask & 16u)  { d4 = fma(wv, Hidden[ulong(4u * p.top_k + UniqueSlot[u*8u + 4u]) * hid_s + idx], d4); }
                    if (mask & 32u)  { d5 = fma(wv, Hidden[ulong(5u * p.top_k + UniqueSlot[u*8u + 5u]) * hid_s + idx], d5); }
                    if (mask & 64u)  { d6 = fma(wv, Hidden[ulong(6u * p.top_k + UniqueSlot[u*8u + 6u]) * hid_s + idx], d6); }
                    if (mask & 128u) { d7 = fma(wv, Hidden[ulong(7u * p.top_k + UniqueSlot[u*8u + 7u]) * hid_s + idx], d7); }
                }
            }
        }
    }
    #define INK2V_EMIT_DN8(M_IDX, BIT, REG) \
        if (mask & (BIT)) { \
            float v = simd_sum(REG) * (UniqueWeight[u*8u + (M_IDX)] * exp_sc); \
            if (lane == 0u) { \
                uint sl = UniqueSlot[u*8u + (M_IDX)]; \
                DownParts[ulong((M_IDX) * p.top_k + sl) * od + ulong(row)] = v; \
            } \
        }
    INK2V_EMIT_DN8(0u, 1u,   d0)
    INK2V_EMIT_DN8(1u, 2u,   d1)
    INK2V_EMIT_DN8(2u, 4u,   d2)
    INK2V_EMIT_DN8(3u, 8u,   d3)
    INK2V_EMIT_DN8(4u, 16u,  d4)
    INK2V_EMIT_DN8(5u, 32u,  d5)
    INK2V_EMIT_DN8(6u, 64u,  d6)
    INK2V_EMIT_DN8(7u, 128u, d7)
    #undef INK2V_EMIT_DN8
}

// 18b) Stage-2 Reduce L2-hot DownParts[m * top_k + 0..top_k] + causal post-FFN short-conv + residual.
kernel void tv_ink2v_moe_down_reduce_postconv_res(
    device const float* DownParts [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device float* ConvRing [[buffer(2)]],
    device const float* ResInp [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant Ink2VMoeDownParams& p [[buffer(5)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.out_dim) { return; }
    uint hlen = p.n_conv - 1u;
    ulong r_off = ulong(row) * ulong(p.hist_stride);
    ulong w_off = ulong(row) * ulong(p.n_conv);
    ulong od = ulong(p.out_dim);
    float scale = rsqrt(float(p.n_conv + 1u));

    for (uint m = 0u; m < p.batch_m; ++m) {
        float xc = 0.0f;
        uint slot_base = m * p.top_k;
        for (uint s = 0u; s < p.top_k; ++s) {
            xc += DownParts[ulong(slot_base + s) * od + ulong(row)];
        }
        ConvRing[r_off + hlen + m] = xc;
        float c_acc = 0.0f;
        for (uint k = 0u; k < hlen; ++k) {
            c_acc = fma(ConvRing[r_off + m + k], ConvW[w_off + k], c_acc);
        }
        c_acc = fma(xc, ConvW[w_off + hlen], c_acc);
        float y = (xc + c_acc) * scale + ResInp[ulong(m) * od + ulong(row)];
        Out[ulong(m) * od + ulong(row)] = y;
    }
}

// 19) Zero-spill batched Q8_0 LM head + softcap + Stage-1 Argmax (reads output.weight ONCE!).
kernel void tv_ink2v_lmhead_q8_0_argmax1(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* PartialVals [[buffer(2)]],
    device uint* PartialIdx [[buffer(3)]],
    constant Ink2VLmHeadParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
#if INK2V_M4_ONLY
    threadgroup float sg_v[4][4];
    threadgroup uint  sg_i[4][4];
#else
    threadgroup float sg_v[8][4];
    threadgroup uint  sg_i[8][4];
#endif

    uint lane = tptg.x;
    uint sg = tptg.y;
    uint row = tgid.x * 4u + sg;
    ulong row_bytes = ulong(p.blocks) * 34ul;
    ulong xs = ulong(p.in_dim);

    float a0 = -INFINITY, a1 = -INFINITY, a2 = -INFINITY, a3 = -INFINITY;
#if !INK2V_M4_ONLY
    float a4 = -INFINITY, a5 = -INFINITY, a6 = -INFINITY, a7 = -INFINITY;
#endif

    if (row < p.vocab_size) {
        a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
#if !INK2V_M4_ONLY
        a4 = 0.0f; a5 = 0.0f; a6 = 0.0f; a7 = 0.0f;
#endif
        device const uchar* row_ptr = W + ulong(row) * row_bytes;
        uint blk_in_warp = lane >> 2u;
        uint sub_q = lane & 3u;
        uint q_off = 2u + (sub_q << 3u);
        uint x_off = sub_q << 3u;
        if (p.batch_m == 4u && p.in_dim == p.blocks * 32u) {
            for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
                device const uchar* blk = row_ptr + ulong(b) * 34ul;
                float d = float(*(device const half*)(blk));
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0]));
                float4 w1 = float4(char4(qp[1]));
                ulong kb = ulong(b * 32u + x_off);
                a0 = fma(d, tv_q8_dot_pair(w0, w1, X + kb), a0);
                a1 = fma(d, tv_q8_dot_pair(w0, w1, X + xs + kb), a1);
                a2 = fma(d, tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb), a2);
                a3 = fma(d, tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb), a3);
            }
        }
#if !INK2V_M4_ONLY
        else if (p.batch_m == 8u && p.in_dim == p.blocks * 32u) {
            for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
                device const uchar* blk = row_ptr + ulong(b) * 34ul;
                float d = float(*(device const half*)(blk));
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0]));
                float4 w1 = float4(char4(qp[1]));
                ulong kb = ulong(b * 32u + x_off);
                a0 = fma(d, tv_q8_dot_pair(w0, w1, X + kb), a0);
                a1 = fma(d, tv_q8_dot_pair(w0, w1, X + xs + kb), a1);
                a2 = fma(d, tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb), a2);
                a3 = fma(d, tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb), a3);
                a4 = fma(d, tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb), a4);
                a5 = fma(d, tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb), a5);
                a6 = fma(d, tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb), a6);
                a7 = fma(d, tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb), a7);
            }
        }
#endif
        else {
            for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
                device const uchar* blk = row_ptr + ulong(b) * 34ul;
                float d = float(*(device const half*)(blk));
                uint k_base = b * 32u + x_off;
                if (k_base + 8u <= p.in_dim) {
                    device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                    float4 w0 = float4(char4(qp[0]));
                    float4 w1 = float4(char4(qp[1]));
                    ulong kb = ulong(k_base);
                    a0 = fma(d, tv_q8_dot_pair(w0, w1, X + kb), a0);
                    if (p.batch_m > 1u) { a1 = fma(d, tv_q8_dot_pair(w0, w1, X + xs + kb), a1); }
                    if (p.batch_m > 2u) { a2 = fma(d, tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb), a2); }
                    if (p.batch_m > 3u) { a3 = fma(d, tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb), a3); }
#if !INK2V_M4_ONLY
                    if (p.batch_m > 4u) { a4 = fma(d, tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb), a4); }
                    if (p.batch_m > 5u) { a5 = fma(d, tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb), a5); }
                    if (p.batch_m > 6u) { a6 = fma(d, tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb), a6); }
                    if (p.batch_m > 7u) { a7 = fma(d, tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb), a7); }
#endif
                } else {
                    for (uint j = 0u; j < 8u; ++j) {
                        uint idx = k_base + j;
                        if (idx < p.in_dim) {
                            float wv = d * float(as_type<char>(blk[q_off + j]));
                            a0 = fma(wv, X[idx], a0);
                            if (p.batch_m > 1u) { a1 = fma(wv, X[xs + idx], a1); }
                            if (p.batch_m > 2u) { a2 = fma(wv, X[2ul * xs + idx], a2); }
                            if (p.batch_m > 3u) { a3 = fma(wv, X[3ul * xs + idx], a3); }
#if !INK2V_M4_ONLY
                            if (p.batch_m > 4u) { a4 = fma(wv, X[4ul * xs + idx], a4); }
                            if (p.batch_m > 5u) { a5 = fma(wv, X[5ul * xs + idx], a5); }
                            if (p.batch_m > 6u) { a6 = fma(wv, X[6ul * xs + idx], a6); }
                            if (p.batch_m > 7u) { a7 = fma(wv, X[7ul * xs + idx], a7); }
#endif
                        }
                    }
                }
            }
        }
        #define INK2V_SCAP(REG) \
            REG = simd_sum(REG); \
            if (p.softcap > 0.0f) { REG = p.softcap * tv_safe_tanh(REG / p.softcap); }
        INK2V_SCAP(a0)
        if (p.batch_m > 1u) { INK2V_SCAP(a1) }
        if (p.batch_m > 2u) { INK2V_SCAP(a2) }
        if (p.batch_m > 3u) { INK2V_SCAP(a3) }
#if !INK2V_M4_ONLY
        if (p.batch_m > 4u) { INK2V_SCAP(a4) }
        if (p.batch_m > 5u) { INK2V_SCAP(a5) }
        if (p.batch_m > 6u) { INK2V_SCAP(a6) }
        if (p.batch_m > 7u) { INK2V_SCAP(a7) }
#endif
        #undef INK2V_SCAP
    }

    if (lane == 0u) {
        sg_v[0][sg] = a0; sg_i[0][sg] = row;
        if (p.batch_m > 1u) { sg_v[1][sg] = a1; sg_i[1][sg] = row; }
        if (p.batch_m > 2u) { sg_v[2][sg] = a2; sg_i[2][sg] = row; }
        if (p.batch_m > 3u) { sg_v[3][sg] = a3; sg_i[3][sg] = row; }
#if !INK2V_M4_ONLY
        if (p.batch_m > 4u) { sg_v[4][sg] = a4; sg_i[4][sg] = row; }
        if (p.batch_m > 5u) { sg_v[5][sg] = a5; sg_i[5][sg] = row; }
        if (p.batch_m > 6u) { sg_v[6][sg] = a6; sg_i[6][sg] = row; }
        if (p.batch_m > 7u) { sg_v[7][sg] = a7; sg_i[7][sg] = row; }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < p.batch_m) {
        uint m = lane;
        float bv = sg_v[m][0];
        uint bi = sg_i[m][0];
        for (uint g = 1u; g < 4u; ++g) {
            if (sg_v[m][g] > bv || (sg_v[m][g] == bv && sg_i[m][g] < bi)) {
                bv = sg_v[m][g];
                bi = sg_i[m][g];
            }
        }
        PartialVals[ulong(m) * ulong(p.n_groups) + ulong(tgid.x)] = bv;
        PartialIdx[ulong(m) * ulong(p.n_groups) + ulong(tgid.x)] = bi;
    }
}

// 20) Batched Stage-2 Argmax reduction (grid: batch_m TGs of 256 threads -> OutTokens[batch_m]).
kernel void tv_ink2v_argmax_stage2(
    device const float* PartialVals [[buffer(0)]],
    device const uint* PartialIdx [[buffer(1)]],
    device uint* OutTokens [[buffer(2)]],
    constant Ink2VLmHeadParams& p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (m >= p.batch_m) { return; }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    device const float* pv = PartialVals + ulong(m) * ulong(p.n_groups);
    device const uint*  pi = PartialIdx  + ulong(m) * ulong(p.n_groups);
    float my_v = -INFINITY;
    uint my_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_groups; i += 256u) {
        float v = pv[i];
        uint idx = pi[i];
        if (v > my_v || (v == my_v && idx < my_i)) {
            my_v = v;
            my_i = idx;
        }
    }
    float wmax = simd_max(my_v);
    uint cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
    uint widx = simd_min(cand);
    if (lane == 0u) {
        sg_v[sgitg] = wmax;
        sg_i[sgitg] = widx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sg_v[0];
        uint bi = sg_i[0];
        for (uint g = 1u; g < 8u; ++g) {
            if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) {
                bv = sg_v[g];
                bi = sg_i[g];
            }
        }
        OutTokens[m] = bi;
    }
}

// 21) Lossless short-conv ring commit/rollback: shifts [accepted..accepted+hlen] into [0..hlen].
kernel void tv_ink2v_commit_conv_ring(
    device float* ConvRing [[buffer(0)]],
    constant Ink2VCommitConvParams& p [[buffer(1)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.n_channels) { return; }
    ulong base = ulong(c) * ulong(p.hist_stride);
    float t0 = (p.hlen > 0u) ? ConvRing[base + p.accepted + 0u] : 0.0f;
    float t1 = (p.hlen > 1u) ? ConvRing[base + p.accepted + 1u] : 0.0f;
    float t2 = (p.hlen > 2u) ? ConvRing[base + p.accepted + 2u] : 0.0f;
    float t3 = (p.hlen > 3u) ? ConvRing[base + p.accepted + 3u] : 0.0f;
    if (p.hlen > 0u) { ConvRing[base + 0u] = t0; }
    if (p.hlen > 1u) { ConvRing[base + 1u] = t1; }
    if (p.hlen > 2u) { ConvRing[base + 2u] = t2; }
    if (p.hlen > 3u) { ConvRing[base + 3u] = t3; }
}
"#;
