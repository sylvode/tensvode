kernel void tv_ds41_v_bf16_nax_gemm(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Ds41BatchBf16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint rn = tid >> 2u;
    uint k_grp = tid & 3u;
    uint n_row = n_base + rn;
    bool valid_row = (n_row < p.rows);

    threadgroup uint tg_m[8];
    threadgroup uint tg_cnt;
    if (tid == 0u) {
        uint c = 0u;
        for (uint m = 0u; m < 8u; ++m) {
            if ((p.token_mask & (1u << m)) != 0u) {
                tg_m[c++] = m;
            }
        }
        tg_cnt = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = tg_cnt;
    if (cnt == 0u) {
        return;
    }

    threadgroup half tg_x[8 * 32];
    threadgroup half tg_w[32 * 32];
    constexpr auto desc = matmul2d_descriptor(
        8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 8));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    _Pragma("clang loop unroll(full)")
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device const ushort* w_row = W + ulong(n_row) * ulong(p.cols);
    uint num_blocks = p.cols >> 5u;
    for (uint b = 0u; b < num_blocks; ++b) {
        uint k_base = b << 5u;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint slot = idx >> 5u;
            uint k_l = idx & 31u;
            tg_x[idx] = (slot < cnt)
                ? half(X[ulong(tg_m[slot]) * ulong(p.x_stride) + ulong(k_base + k_l)])
                : half(0.0h);
        }
        uint w_off = rn * 32u + k_grp * 8u;
        if (valid_row) {
            device const ushort4* wp4 = reinterpret_cast<device const ushort4*>(w_row + k_base + k_grp * 8u);
            ushort4 a = wp4[0];
            ushort4 c = wp4[1];
            tg_w[w_off + 0u] = half(as_type<float>(uint(a.x) << 16u));
            tg_w[w_off + 1u] = half(as_type<float>(uint(a.y) << 16u));
            tg_w[w_off + 2u] = half(as_type<float>(uint(a.z) << 16u));
            tg_w[w_off + 3u] = half(as_type<float>(uint(a.w) << 16u));
            tg_w[w_off + 4u] = half(as_type<float>(uint(c.x) << 16u));
            tg_w[w_off + 5u] = half(as_type<float>(uint(c.y) << 16u));
            tg_w[w_off + 6u] = half(as_type<float>(uint(c.z) << 16u));
            tg_w[w_off + 7u] = half(as_type<float>(uint(c.w) << 16u));
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_w[w_off + j] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row = n_base + uint(idx[0]);
            uint slot = uint(idx[1]);
            if (row < p.rows && slot < cnt) {
                float v = cT[i];
                Y[ulong(tg_m[slot]) * ulong(p.y_stride) + ulong(row)] =
                    (p.round_bf16 != 0u) ? ds41_bf16_round(v) : v;
            }
        }
    }
}
#endif

// --- 4. Rate-Specialized Zero-Spill `IH-4 SWAR` GEMM (`b4`, `b6`, `b16`, `b18`, `gen` x `c1..c8` + Metal 4 NAX) ---

inline float4 ds41_ih4_decode_w4_b4(uint code) {
    float c0 = ((code & 1u) != 0u) ? 1.0f : -1.0f;
    float c1 = ((code & 2u) != 0u) ? 1.0f : -1.0f;
    float c2 = ((code & 4u) != 0u) ? 1.0f : -1.0f;
    float c3 = ((code & 8u) != 0u) ? 1.0f : -1.0f;
    float t0 = c0 + c1, t1 = c0 - c1, t2 = c2 + c3, t3 = c2 - c3;
    return float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
}

inline float4 ds41_ih4_decode_w4_b6(uint code) {
    float c0 = float(int(code & 3u) * 2 - 3);
    float c1 = float(int((code >> 2u) & 3u) * 2 - 3);
    float c2 = ((code & 16u) != 0u) ? 2.0f : -2.0f;
    float c3 = ((code & 32u) != 0u) ? 2.0f : -2.0f;
    float t0 = c0 + c1, t1 = c0 - c1, t2 = c2 + c3, t3 = c2 - c3;
    return float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
}

inline float4 ds41_ih4_decode_w4_b8(uint code) {
    float c0 = float(int(code & 3u) * 2 - 3);
    float c1 = float(int((code >> 2u) & 3u) * 2 - 3);
    float c2 = float(int((code >> 4u) & 3u) * 2 - 3);
    float c3 = float(int((code >> 6u) & 3u) * 2 - 3);
    float t0 = c0 + c1, t1 = c0 - c1, t2 = c2 + c3, t3 = c2 - c3;
    return float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
}

inline float4 ds41_ih4_decode_w4_b16(uint code) {
    float c0 = float(int(code & 0xFu) * 2 - 15);
    float c1 = float(int((code >> 4u) & 0xFu) * 2 - 15);
    float c2 = float(int((code >> 8u) & 0xFu) * 2 - 15);
    float c3 = float(int((code >> 12u) & 0xFu) * 2 - 15);
    float t0 = c0 + c1, t1 = c0 - c1, t2 = c2 + c3, t3 = c2 - c3;
    return float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
}

inline float4 ds41_ih4_decode_w4_b18(uint code) {
    float c0 = float(int(code & 31u) * 2 - 31);
    float c1 = float(int((code >> 5u) & 31u) * 2 - 31);
    float c2 = float((int((code >> 10u) & 15u) * 2 - 15) * 2);
    float c3 = float((int((code >> 14u) & 15u) * 2 - 15) * 2);
    float t0 = c0 + c1, t1 = c0 - c1, t2 = c2 + c3, t3 = c2 - c3;
    return float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
}

// Dedicated 1.0 bpw (`b4 = 4`): 1-row for CNT==1, 2-row X-reuse for CNT>=2 (2x less X cache traffic!).
template<uint CNT>
inline void ds41_v_ih4_b4_impl(
    device const uint* SwarWords,
    device const half* Scales,
    device const float* X,
    device float* Y,
    constant Ds41BatchIh4Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    device const float4* x4 = reinterpret_cast<device const float4*>(X);
    uint xs4 = p.x_stride >> 2u;
    uint w_shift = ctz(p.group_size >> 5u);
    if (CNT == 1u) {
        uint row = tgid.x * 4u + tptg.y;
        if (row >= p.rows) { return; }
        DS41_UNPACK_MASK_SCALAR(1u, p.token_mask)
        DS41_OFF4_SETUP(1u, xs4)
        device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
        device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint wi = lane; wi < p.words_per_row; wi += 32u) {
            uint word = row_words[wi];
            float hs = 0.5f * float(row_scales[wi >> w_shift]);
            uint qb = wi << 3u;
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4(word & 0xFu) * hs, qb + 0u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4((word >> 4u) & 0xFu) * hs, qb + 1u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4((word >> 8u) & 0xFu) * hs, qb + 2u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4((word >> 12u) & 0xFu) * hs, qb + 3u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4((word >> 16u) & 0xFu) * hs, qb + 4u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4((word >> 20u) & 0xFu) * hs, qb + 5u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4((word >> 24u) & 0xFu) * hs, qb + 6u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b4((word >> 28u) & 0xFu) * hs, qb + 7u, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        DS41_STORE_SCALAR_Y(1u, Y, p.y_stride, row, p.round_bf16, lane);
        return;
    }
    uint row0 = (tgid.x * 4u + tptg.y) * 2u;
    if (row0 >= p.rows) { return; }
    bool has_r1 = (row0 + 1u) < p.rows;
    uint row1 = has_r1 ? (row0 + 1u) : row0;
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)
    DS41_OFF4_SETUP(CNT, xs4)
    device const uint* rwA = SwarWords + ulong(row0) * ulong(p.words_per_row);
    device const half* rsA = Scales + ulong(row0) * ulong(p.groups_per_row);
    device const uint* rwB = SwarWords + ulong(row1) * ulong(p.words_per_row);
    device const half* rsB = Scales + ulong(row1) * ulong(p.groups_per_row);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4_r = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    for (uint wi = lane; wi < p.words_per_row; wi += 32u) {
        uint wA = rwA[wi], wB = rwB[wi];
        float hsA = 0.5f * float(rsA[wi >> w_shift]);
        float hsB = 0.5f * float(rsB[wi >> w_shift]);
        uint qb = wi << 3u;
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4(wA & 0xFu) * hsA, ds41_ih4_decode_w4_b4(wB & 0xFu) * hsB, qb + 0u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4((wA >> 4u) & 0xFu) * hsA, ds41_ih4_decode_w4_b4((wB >> 4u) & 0xFu) * hsB, qb + 1u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4((wA >> 8u) & 0xFu) * hsA, ds41_ih4_decode_w4_b4((wB >> 8u) & 0xFu) * hsB, qb + 2u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4((wA >> 12u) & 0xFu) * hsA, ds41_ih4_decode_w4_b4((wB >> 12u) & 0xFu) * hsB, qb + 3u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4((wA >> 16u) & 0xFu) * hsA, ds41_ih4_decode_w4_b4((wB >> 16u) & 0xFu) * hsB, qb + 4u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4((wA >> 20u) & 0xFu) * hsA, ds41_ih4_decode_w4_b4((wB >> 20u) & 0xFu) * hsB, qb + 5u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4((wA >> 24u) & 0xFu) * hsA, ds41_ih4_decode_w4_b4((wB >> 24u) & 0xFu) * hsB, qb + 6u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b4((wA >> 28u) & 0xFu) * hsA, ds41_ih4_decode_w4_b4((wB >> 28u) & 0xFu) * hsB, qb + 7u);
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row0, p.round_bf16, lane);
    if (has_r1) { DS41_STORE_SCALAR_Y_B(CNT, Y, p.y_stride, row1, p.round_bf16, lane); }
}

// Dedicated 1.5 bpw (`b4 = 6`): 1-row for CNT==1, 2-row X-reuse for CNT>=2!
template<uint CNT>
inline void ds41_v_ih4_b6_impl(
    device const uint* SwarWords,
    device const half* Scales,
    device const float* X,
    device float* Y,
    constant Ds41BatchIh4Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    device const float4* x4 = reinterpret_cast<device const float4*>(X);
    uint xs4 = p.x_stride >> 2u;
    uint triples = p.cols >> 6u;
    uint q_shift = ctz(p.group_size >> 2u);
    if (CNT == 1u) {
        uint row = tgid.x * 4u + tptg.y;
        if (row >= p.rows) { return; }
        DS41_UNPACK_MASK_SCALAR(1u, p.token_mask)
        DS41_OFF4_SETUP(1u, xs4)
        device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
        device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint tr = lane; tr < triples; tr += 32u) {
            uint bw = tr * 3u;
            uint qb = tr << 4u;
            float hs0 = 0.5f * float(row_scales[qb >> q_shift]);
            uint w0 = row_words[bw];
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6(w0 & 0x3Fu) * hs0, qb + 0u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w0 >> 6u) & 0x3Fu) * hs0, qb + 1u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w0 >> 12u) & 0x3Fu) * hs0, qb + 2u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w0 >> 18u) & 0x3Fu) * hs0, qb + 3u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w0 >> 24u) & 0x3Fu) * hs0, qb + 4u, a0, a1, a2, a3, a4, a5, a6, a7);
            uint w1 = row_words[bw + 1u];
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6(((w0 >> 30u) | ((w1 & 0xFu) << 2u)) & 0x3Fu) * hs0, qb + 5u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w1 >> 4u) & 0x3Fu) * hs0, qb + 6u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w1 >> 10u) & 0x3Fu) * hs0, qb + 7u, a0, a1, a2, a3, a4, a5, a6, a7);
            float hs1 = 0.5f * float(row_scales[(qb + 8u) >> q_shift]);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w1 >> 16u) & 0x3Fu) * hs1, qb + 8u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w1 >> 22u) & 0x3Fu) * hs1, qb + 9u, a0, a1, a2, a3, a4, a5, a6, a7);
            uint w2 = row_words[bw + 2u];
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6(((w1 >> 28u) | ((w2 & 0x3u) << 4u)) & 0x3Fu) * hs1, qb + 10u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w2 >> 2u) & 0x3Fu) * hs1, qb + 11u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w2 >> 8u) & 0x3Fu) * hs1, qb + 12u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w2 >> 14u) & 0x3Fu) * hs1, qb + 13u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w2 >> 20u) & 0x3Fu) * hs1, qb + 14u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b6((w2 >> 26u) & 0x3Fu) * hs1, qb + 15u, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        DS41_STORE_SCALAR_Y(1u, Y, p.y_stride, row, p.round_bf16, lane);
        return;
    }
    uint row0 = (tgid.x * 4u + tptg.y) * 2u;
    if (row0 >= p.rows) { return; }
    bool has_r1 = (row0 + 1u) < p.rows;
    uint row1 = has_r1 ? (row0 + 1u) : row0;
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)
    DS41_OFF4_SETUP(CNT, xs4)
    device const uint* rwA = SwarWords + ulong(row0) * ulong(p.words_per_row);
    device const half* rsA = Scales + ulong(row0) * ulong(p.groups_per_row);
    device const uint* rwB = SwarWords + ulong(row1) * ulong(p.words_per_row);
    device const half* rsB = Scales + ulong(row1) * ulong(p.groups_per_row);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4_r = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    for (uint tr = lane; tr < triples; tr += 32u) {
        uint bw = tr * 3u;
        uint qb = tr << 4u;
        float hs0A = 0.5f * float(rsA[qb >> q_shift]);
        float hs0B = 0.5f * float(rsB[qb >> q_shift]);
        uint w0A = rwA[bw], w0B = rwB[bw];
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6(w0A & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6(w0B & 0x3Fu) * hs0B, qb + 0u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w0A >> 6u) & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6((w0B >> 6u) & 0x3Fu) * hs0B, qb + 1u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w0A >> 12u) & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6((w0B >> 12u) & 0x3Fu) * hs0B, qb + 2u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w0A >> 18u) & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6((w0B >> 18u) & 0x3Fu) * hs0B, qb + 3u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w0A >> 24u) & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6((w0B >> 24u) & 0x3Fu) * hs0B, qb + 4u);
        uint w1A = rwA[bw + 1u], w1B = rwB[bw + 1u];
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6(((w0A >> 30u) | ((w1A & 0xFu) << 2u)) & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6(((w0B >> 30u) | ((w1B & 0xFu) << 2u)) & 0x3Fu) * hs0B, qb + 5u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w1A >> 4u) & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6((w1B >> 4u) & 0x3Fu) * hs0B, qb + 6u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w1A >> 10u) & 0x3Fu) * hs0A, ds41_ih4_decode_w4_b6((w1B >> 10u) & 0x3Fu) * hs0B, qb + 7u);
        float hs1A = 0.5f * float(rsA[(qb + 8u) >> q_shift]);
        float hs1B = 0.5f * float(rsB[(qb + 8u) >> q_shift]);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w1A >> 16u) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6((w1B >> 16u) & 0x3Fu) * hs1B, qb + 8u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w1A >> 22u) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6((w1B >> 22u) & 0x3Fu) * hs1B, qb + 9u);
        uint w2A = rwA[bw + 2u], w2B = rwB[bw + 2u];
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6(((w1A >> 28u) | ((w2A & 0x3u) << 4u)) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6(((w1B >> 28u) | ((w2B & 0x3u) << 4u)) & 0x3Fu) * hs1B, qb + 10u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w2A >> 2u) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6((w2B >> 2u) & 0x3Fu) * hs1B, qb + 11u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w2A >> 8u) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6((w2B >> 8u) & 0x3Fu) * hs1B, qb + 12u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w2A >> 14u) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6((w2B >> 14u) & 0x3Fu) * hs1B, qb + 13u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w2A >> 20u) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6((w2B >> 20u) & 0x3Fu) * hs1B, qb + 14u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b6((w2A >> 26u) & 0x3Fu) * hs1A, ds41_ih4_decode_w4_b6((w2B >> 26u) & 0x3Fu) * hs1B, qb + 15u);
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row0, p.round_bf16, lane);
    if (has_r1) { DS41_STORE_SCALAR_Y_B(CNT, Y, p.y_stride, row1, p.round_bf16, lane); }
}

// Dedicated 4.0 bpw (`b4 = 16`): 1-row for CNT==1, 2-row X-reuse for CNT>=2!
template<uint CNT>
inline void ds41_v_ih4_b16_impl(
    device const uint* SwarWords,
    device const half* Scales,
    device const float* X,
    device float* Y,
    constant Ds41BatchIh4Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    device const float4* x4 = reinterpret_cast<device const float4*>(X);
    uint xs4 = p.x_stride >> 2u;
    uint w2_shift = ctz(p.group_size >> 4u);
    uint n_pairs = p.words_per_row >> 1u;
    if (CNT == 1u) {
        uint row = tgid.x * 4u + tptg.y;
        if (row >= p.rows) { return; }
        DS41_UNPACK_MASK_SCALAR(1u, p.token_mask)
        DS41_OFF4_SETUP(1u, xs4)
        device const uint2* rw2 = reinterpret_cast<device const uint2*>(SwarWords + ulong(row) * ulong(p.words_per_row));
        device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint wi2 = lane; wi2 < n_pairs; wi2 += 32u) {
            uint2 ww = rw2[wi2];
            float hs = 0.5f * float(row_scales[wi2 >> w2_shift]);
            uint qb = wi2 << 2u;
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b16(ww.x & 0xFFFFu) * hs, qb + 0u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b16(ww.x >> 16u) * hs, qb + 1u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b16(ww.y & 0xFFFFu) * hs, qb + 2u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(1u, ds41_ih4_decode_w4_b16(ww.y >> 16u) * hs, qb + 3u, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        DS41_STORE_SCALAR_Y(1u, Y, p.y_stride, row, p.round_bf16, lane);
        return;
    }
    uint row0 = (tgid.x * 4u + tptg.y) * 2u;
    if (row0 >= p.rows) { return; }
    bool has_r1 = (row0 + 1u) < p.rows;
    uint row1 = has_r1 ? (row0 + 1u) : row0;
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)
    DS41_OFF4_SETUP(CNT, xs4)
    device const uint2* rwA = reinterpret_cast<device const uint2*>(SwarWords + ulong(row0) * ulong(p.words_per_row));
    device const half* rsA = Scales + ulong(row0) * ulong(p.groups_per_row);
    device const uint2* rwB = reinterpret_cast<device const uint2*>(SwarWords + ulong(row1) * ulong(p.words_per_row));
    device const half* rsB = Scales + ulong(row1) * ulong(p.groups_per_row);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4_r = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    for (uint wi2 = lane; wi2 < n_pairs; wi2 += 32u) {
        uint2 wwA = rwA[wi2], wwB = rwB[wi2];
        float hsA = 0.5f * float(rsA[wi2 >> w2_shift]);
        float hsB = 0.5f * float(rsB[wi2 >> w2_shift]);
        uint qb = wi2 << 2u;
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.x & 0xFFFFu) * hsA, ds41_ih4_decode_w4_b16(wwB.x & 0xFFFFu) * hsB, qb + 0u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.x >> 16u) * hsA, ds41_ih4_decode_w4_b16(wwB.x >> 16u) * hsB, qb + 1u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.y & 0xFFFFu) * hsA, ds41_ih4_decode_w4_b16(wwB.y & 0xFFFFu) * hsB, qb + 2u);
        DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.y >> 16u) * hsA, ds41_ih4_decode_w4_b16(wwB.y >> 16u) * hsB, qb + 3u);
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row0, p.round_bf16, lane);
    if (has_r1) { DS41_STORE_SCALAR_Y_B(CNT, Y, p.y_stride, row1, p.round_bf16, lane); }
}

// Dedicated 4.5 bpw (`b4 = 18`, `lm_head`): clean 1-row zero-spill (`CNT == 1` & non-NAX fallback;
// large `rows >= 32768, CNT >= 2` dispatches dedicated Metal 4 NAX `tv_ds41_v_ih4_b18_nax_gemm`!).
template<uint CNT>
inline void ds41_v_ih4_b18_impl(
    device const uint* SwarWords,
    device const half* Scales,
    device const float* X,
    device float* Y,
    constant Ds41BatchIh4Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) { return; }
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)
    device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
    device const float4* x4 = reinterpret_cast<device const float4*>(X);
    uint xs4 = p.x_stride >> 2u;
    DS41_OFF4_SETUP(CNT, xs4)
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint blocks = p.cols >> 6u;
    uint q_shift = ctz(p.group_size >> 2u);
    for (uint bl = lane; bl < blocks; bl += 32u) {
        uint bw = bl * 9u;
        uint qb = bl << 4u;
        float hs0 = 0.5f * float(row_scales[qb >> q_shift]);
        uint wa = row_words[bw];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18(wa & 0x3FFFFu) * hs0, qb + 0u, a0, a1, a2, a3, a4, a5, a6, a7);
        uint wb = row_words[bw + 1u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wa >> 18u) | ((wb & 0xFu) << 14u)) * hs0, qb + 1u, a0, a1, a2, a3, a4, a5, a6, a7);
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 4u) & 0x3FFFFu) * hs0, qb + 2u, a0, a1, a2, a3, a4, a5, a6, a7);
        wa = row_words[bw + 2u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 22u) | ((wa & 0xFFu) << 10u)) * hs0, qb + 3u, a0, a1, a2, a3, a4, a5, a6, a7);
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wa >> 8u) & 0x3FFFFu) * hs0, qb + 4u, a0, a1, a2, a3, a4, a5, a6, a7);
        wb = row_words[bw + 3u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wa >> 26u) | ((wb & 0xFFFu) << 6u)) * hs0, qb + 5u, a0, a1, a2, a3, a4, a5, a6, a7);
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 12u) & 0x3FFFFu) * hs0, qb + 6u, a0, a1, a2, a3, a4, a5, a6, a7);
        wa = row_words[bw + 4u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 30u) | ((wa & 0xFFFFu) << 2u)) * hs0, qb + 7u, a0, a1, a2, a3, a4, a5, a6, a7);
        float hs1 = 0.5f * float(row_scales[(qb + 8u) >> q_shift]);
        wb = row_words[bw + 5u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wa >> 16u) | ((wb & 0x3u) << 16u)) * hs1, qb + 8u, a0, a1, a2, a3, a4, a5, a6, a7);
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 2u) & 0x3FFFFu) * hs1, qb + 9u, a0, a1, a2, a3, a4, a5, a6, a7);
        wa = row_words[bw + 6u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 20u) | ((wa & 0x3Fu) << 12u)) * hs1, qb + 10u, a0, a1, a2, a3, a4, a5, a6, a7);
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wa >> 6u) & 0x3FFFFu) * hs1, qb + 11u, a0, a1, a2, a3, a4, a5, a6, a7);
        wb = row_words[bw + 7u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wa >> 24u) | ((wb & 0x3FFu) << 8u)) * hs1, qb + 12u, a0, a1, a2, a3, a4, a5, a6, a7);
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 10u) & 0x3FFFFu) * hs1, qb + 13u, a0, a1, a2, a3, a4, a5, a6, a7);
        wa = row_words[bw + 8u];
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18((wb >> 28u) | ((wa & 0x3FFFu) << 4u)) * hs1, qb + 14u, a0, a1, a2, a3, a4, a5, a6, a7);
        DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b18(wa >> 14u) * hs1, qb + 15u, a0, a1, a2, a3, a4, a5, a6, a7);
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, p.round_bf16, lane);
}

// General IH-4 fallback (`0.5, 2.0, 2.5, 3.0, 3.5 bpw` or arbitrary cols/group_size).
template<uint CNT>
inline void ds41_v_ih4_gen_impl(
    device const uint* SwarWords,
    device const half* Scales,
    device const float* X,
    device float* Y,
    constant Ds41BatchIh4Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) { return; }
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)
    device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
    device const float4* x4 = reinterpret_cast<device const float4*>(X);
    uint xs4 = p.x_stride >> 2u;
    DS41_OFF4_SETUP(CNT, xs4)
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint b4 = p.bits_per_4;
    bool pow2_grp = (p.group_size >= 4u) && ((p.group_size & (p.group_size - 1u)) == 0u);
    if (b4 == 8u && (p.cols & 15u) == 0u && pow2_grp && p.group_size >= 16u) {
        uint w_shift = ctz(p.group_size >> 4u);
        for (uint wi = lane; wi < p.words_per_row; wi += 32u) {
            uint word = row_words[wi];
            float hs = 0.5f * float(row_scales[wi >> w_shift]);
            uint qb = wi << 2u;
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b8(word & 0xFFu) * hs, qb + 0u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b8((word >> 8u) & 0xFFu) * hs, qb + 1u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b8((word >> 16u) & 0xFFu) * hs, qb + 2u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b8((word >> 24u) & 0xFFu) * hs, qb + 3u, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else {
        uint quads_per_row = p.cols >> 2u;
        uint quads_per_group = max(p.group_size >> 2u, 1u);
        uint code_mask = (1u << b4) - 1u;
        uint b_hi = (b4 + 2u) >> 2u;
        uint b_lo = b4 >> 2u;
        uint shift_lo = b_hi - b_lo;
        uint mask_hi = (1u << b_hi) - 1u;
        uint mask_lo = (1u << b_lo) - 1u;
        int bias_hi = 1 << int(b_hi);
        int bias_lo = 1 << int(b_lo);
        uint sh2 = b_hi * 2u;
        uint sh3 = sh2 + b_lo;
        int ls = 1 << int(shift_lo);
        for (uint q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint bit_pos = q_idx * b4;
            uint word_idx = bit_pos >> 5u;
            uint bit_off = bit_pos & 31u;
            uint raw = row_words[word_idx] >> bit_off;
            if (bit_off + b4 > 32u) {
                raw |= row_words[word_idx + 1u] << (32u - bit_off);
            }
            uint code = raw & code_mask;
            float hs = 0.5f * float(row_scales[q_idx / quads_per_group]);
            float4 wv;
            if (b4 == 2u) {
                float c0 = float(int(code & 1u) * 2 - 1);
                float c1 = float(int((code >> 1u) & 1u) * 2 - 1);
                float t0 = c0 + c1, t1 = c0 - c1;
                wv = float4(t0, t1, t0, t1) * hs;
            } else {
                float c0 = float((int(code & mask_hi) * 2 + 1) - bias_hi);
                float c1 = float((int((code >> b_hi) & mask_hi) * 2 + 1) - bias_hi);
                float c2 = float(((int((code >> sh2) & mask_lo) * 2 + 1) - bias_lo) * ls);
                float c3 = float(((int((code >> sh3) & mask_lo) * 2 + 1) - bias_lo) * ls);
                float t0 = c0 + c1, t1 = c0 - c1, t2 = c2 + c3, t3 = c2 - c3;
                wv = float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3) * hs;
            }
            DS41_DOT4_OFF(CNT, wv, q_idx, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, p.round_bf16, lane);
}

#define DS41_INST_IH4_FAMILY(TAG, IMPL) \
    kernel void tv_ds41_v_ih4_##TAG##_c1(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<1>(W, S, X, Y, p, tgid, tptg); } \
    kernel void tv_ds41_v_ih4_##TAG##_c2(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<2>(W, S, X, Y, p, tgid, tptg); } \
    kernel void tv_ds41_v_ih4_##TAG##_c3(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<3>(W, S, X, Y, p, tgid, tptg); } \
    kernel void tv_ds41_v_ih4_##TAG##_c4(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<4>(W, S, X, Y, p, tgid, tptg); } \
    kernel void tv_ds41_v_ih4_##TAG##_c5(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<5>(W, S, X, Y, p, tgid, tptg); } \
    kernel void tv_ds41_v_ih4_##TAG##_c6(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<6>(W, S, X, Y, p, tgid, tptg); } \
    kernel void tv_ds41_v_ih4_##TAG##_c7(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<7>(W, S, X, Y, p, tgid, tptg); } \
    kernel void tv_ds41_v_ih4_##TAG##_c8(device const uint* W [[buffer(0)]], device const half* S [[buffer(1)]], device const float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant Ds41BatchIh4Params& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]]) { IMPL<8>(W, S, X, Y, p, tgid, tptg); }

DS41_INST_IH4_FAMILY(b4, ds41_v_ih4_b4_impl)
DS41_INST_IH4_FAMILY(b6, ds41_v_ih4_b6_impl)
DS41_INST_IH4_FAMILY(b16, ds41_v_ih4_b16_impl)
DS41_INST_IH4_FAMILY(b18, ds41_v_ih4_b18_impl)
DS41_INST_IH4_FAMILY(swar, ds41_v_ih4_gen_impl)

#ifdef TV_USE_METAL4_NAX
inline void ds41_v_ih4_decode_2quads_half(
    device const uint* row_words,
    device const half* row_scales,
    uint b,
    uint k_grp,
    uint b4,
    uint q_shift,
    threadgroup half* dst)
{
    uint q0 = (b << 3u) + (k_grp << 1u);
    float hs = 0.5f * float(row_scales[q0 >> q_shift]);
    float4 w0, w1;
    if (b4 == 4u) {
        uint w = row_words[b];
        uint sh = k_grp << 3u;
        w0 = ds41_ih4_decode_w4_b4((w >> sh) & 0xFu) * hs;
        w1 = ds41_ih4_decode_w4_b4((w >> (sh + 4u)) & 0xFu) * hs;
    } else if (b4 == 6u) {
        uint bp = q0 * 6u;
        uint wi = bp >> 5u;
        uint bo = bp & 31u;
        uint raw = row_words[wi] >> bo;
        if (bo > 20u) {
            raw |= row_words[wi + 1u] << (32u - bo);
        }
        w0 = ds41_ih4_decode_w4_b6(raw & 0x3Fu) * hs;
        w1 = ds41_ih4_decode_w4_b6((raw >> 6u) & 0x3Fu) * hs;
    } else if (b4 == 8u) {
        uint w = row_words[(b << 1u) + (k_grp >> 1u)];
        uint sh = (k_grp & 1u) << 4u;
        w0 = ds41_ih4_decode_w4_b8((w >> sh) & 0xFFu) * hs;
        w1 = ds41_ih4_decode_w4_b8((w >> (sh + 8u)) & 0xFFu) * hs;
    } else if (b4 == 16u) {
        uint w = row_words[(b << 2u) + k_grp];
        w0 = ds41_ih4_decode_w4_b16(w & 0xFFFFu) * hs;
        w1 = ds41_ih4_decode_w4_b16(w >> 16u) * hs;
    } else if (b4 == 18u) {
        uint bp0 = q0 * 18u;
        uint wi0 = bp0 >> 5u;
        uint bo0 = bp0 & 31u;
        uint raw0 = row_words[wi0] >> bo0;
        if (bo0 > 14u) {
            raw0 |= row_words[wi0 + 1u] << (32u - bo0);
        }
        uint bp1 = bp0 + 18u;
        uint wi1 = bp1 >> 5u;
        uint bo1 = bp1 & 31u;
        uint raw1 = row_words[wi1] >> bo1;
        if (bo1 > 14u) {
            raw1 |= row_words[wi1 + 1u] << (32u - bo1);
        }
        w0 = ds41_ih4_decode_w4_b18(raw0 & 0x3FFFFu) * hs;
        w1 = ds41_ih4_decode_w4_b18(raw1 & 0x3FFFFu) * hs;
    } else {
        uint code_mask = (1u << b4) - 1u;
        uint b_hi = (b4 + 2u) >> 2u;
        uint b_lo = b4 >> 2u;
        uint shift_lo = b_hi - b_lo;
        uint mask_hi = (1u << b_hi) - 1u;
        uint mask_lo = (1u << b_lo) - 1u;
        int bias_hi = 1 << int(b_hi);
        int bias_lo = 1 << int(b_lo);
        uint sh2 = b_hi * 2u;
        uint sh3 = sh2 + b_lo;
        int ls = 1 << int(shift_lo);
        uint bp0 = q0 * b4;
        uint wi0 = bp0 >> 5u;
        uint bo0 = bp0 & 31u;
        uint c0r = row_words[wi0] >> bo0;
        if (bo0 + b4 > 32u) { c0r |= row_words[wi0 + 1u] << (32u - bo0); }
        c0r &= code_mask;
        uint bp1 = bp0 + b4;
        uint wi1 = bp1 >> 5u;
        uint bo1 = bp1 & 31u;
        uint c1r = row_words[wi1] >> bo1;
        if (bo1 + b4 > 32u) { c1r |= row_words[wi1 + 1u] << (32u - bo1); }
        c1r &= code_mask;
        float a0 = float((int(c0r & mask_hi) * 2 + 1) - bias_hi);
        float a1 = float((int((c0r >> b_hi) & mask_hi) * 2 + 1) - bias_hi);
        float a2 = float(((int((c0r >> sh2) & mask_lo) * 2 + 1) - bias_lo) * ls);
        float a3 = float(((int((c0r >> sh3) & mask_lo) * 2 + 1) - bias_lo) * ls);
        float t0 = a0 + a1, t1 = a0 - a1, t2 = a2 + a3, t3 = a2 - a3;
        w0 = float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3) * hs;
        float e0 = float((int(c1r & mask_hi) * 2 + 1) - bias_hi);
        float e1 = float((int((c1r >> b_hi) & mask_hi) * 2 + 1) - bias_hi);
        float e2 = float(((int((c1r >> sh2) & mask_lo) * 2 + 1) - bias_lo) * ls);
        float e3 = float(((int((c1r >> sh3) & mask_lo) * 2 + 1) - bias_lo) * ls);
        float u0 = e0 + e1, u1 = e0 - e1, u2 = e2 + e3, u3 = e2 - e3;
        w1 = float4(u0 + u2, u1 + u3, u0 - u2, u1 - u3) * hs;
    }
    dst[0] = half(w0.x); dst[1] = half(w0.y); dst[2] = half(w0.z); dst[3] = half(w0.w);
    dst[4] = half(w1.x); dst[5] = half(w1.y); dst[6] = half(w1.z); dst[7] = half(w1.w);
}

kernel void tv_ds41_v_ih4_swar_nax_gemm(
    device const uint* SwarWords [[buffer(0)]],
    device const half* Scales [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41BatchIh4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint rn = tid >> 2u;
    uint k_grp = tid & 3u;
    uint n_row = n_base + rn;
    bool valid_row = (n_row < p.rows);

    threadgroup uint tg_m[8];
    threadgroup uint tg_cnt;
    if (tid == 0u) {
        uint c = 0u;
        for (uint m = 0u; m < 8u; ++m) {
            if ((p.token_mask & (1u << m)) != 0u) {
                tg_m[c++] = m;
            }
        }
        tg_cnt = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = tg_cnt;
    if (cnt == 0u) {
        return;
    }

    threadgroup half tg_x[8 * 32];
    threadgroup half tg_w[32 * 32];
    constexpr auto desc = matmul2d_descriptor(
        8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 8));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    _Pragma("clang loop unroll(full)")
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device const uint* row_words = SwarWords + ulong(n_row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(n_row) * ulong(p.groups_per_row);
    uint num_blocks = p.cols >> 5u;
    uint q_shift = ctz(p.group_size >> 2u);
    uint w_off = rn * 32u + k_grp * 8u;

    for (uint b = 0u; b < num_blocks; ++b) {
        uint k_base = b << 5u;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint slot = idx >> 5u;
            uint k_l = idx & 31u;
            tg_x[idx] = (slot < cnt)
                ? half(X[ulong(tg_m[slot]) * ulong(p.x_stride) + ulong(k_base + k_l)])
                : half(0.0h);
        }
        if (valid_row) {
            ds41_v_ih4_decode_2quads_half(
                row_words, row_scales, b, k_grp, p.bits_per_4, q_shift, tg_w + w_off);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_w[w_off + j] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row = n_base + uint(idx[0]);
            uint slot = uint(idx[1]);
            if (row < p.rows && slot < cnt) {
                float v = cT[i];
                Y[ulong(tg_m[slot]) * ulong(p.y_stride) + ulong(row)] =
                    (p.round_bf16 != 0u) ? ds41_bf16_round(v) : v;
            }
        }
    }
}
#endif

#ifdef TV_USE_METAL4_NAX
// Dedicated branch-free Metal 4 NAX `matmul2d(8, 32, 64)` for `IH-4 4.5 bpw` (`lm_head`!):
// `K = 64` aligns 1:1 with the 9-uint 16-quad 4.5 bpw block AND cuts K-loop barriers in HALF (80 vs 160)!
kernel void tv_ds41_v_ih4_b18_nax_gemm(
    device const uint* SwarWords [[buffer(0)]],
    device const half* Scales [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41BatchIh4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint rn = tid >> 2u;          // 0..31 row
    uint k_grp = tid & 3u;        // 0..3 -> 4 quads = 16 cols each = 64 cols!
    uint n_row = n_base + rn;
    bool valid_row = (n_row < p.rows);

    threadgroup uint tg_m[8];
    threadgroup uint tg_cnt;
    if (tid == 0u) {
        uint c = 0u;
        for (uint m = 0u; m < 8u; ++m) {
            if ((p.token_mask & (1u << m)) != 0u) {
                tg_m[c++] = m;
            }
        }
        tg_cnt = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = tg_cnt;
    if (cnt == 0u) { return; }

    threadgroup half tg_x[8 * 64];
    threadgroup half tg_w[32 * 64];
    constexpr auto desc = matmul2d_descriptor(
        8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(64, 8));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(64, 32));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    _Pragma("clang loop unroll(full)")
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }

    device const uint* row_words = SwarWords + ulong(n_row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(n_row) * ulong(p.groups_per_row);
    uint num_blocks = p.cols >> 6u;
    uint q_shift = ctz(p.group_size >> 2u);
    uint w_off = rn * 64u + k_grp * 16u;

    for (uint bl = 0u; bl < num_blocks; ++bl) {
        uint k_base = bl << 6u;
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint slot = idx >> 6u;
            uint k_l = idx & 63u;
            tg_x[idx] = (slot < cnt)
                ? half(X[ulong(tg_m[slot]) * ulong(p.x_stride) + ulong(k_base + k_l)])
                : half(0.0h);
        }
        if (valid_row) {
            uint q0 = (bl << 4u) + (k_grp << 2u);
            float hs = 0.5f * float(row_scales[q0 >> q_shift]);
            uint bp = q0 * 18u;
            threadgroup half* dst = tg_w + w_off;
            for (uint j = 0u; j < 4u; ++j) {
                uint wi = bp >> 5u;
                uint bo = bp & 31u;
                uint raw = row_words[wi] >> bo;
                if (bo > 14u) { raw |= row_words[wi + 1u] << (32u - bo); }
                float4 wv = ds41_ih4_decode_w4_b18(raw & 0x3FFFFu) * hs;
                dst[j * 4u + 0u] = half(wv.x);
                dst[j * 4u + 1u] = half(wv.y);
                dst[j * 4u + 2u] = half(wv.z);
                dst[j * 4u + 3u] = half(wv.w);
                bp += 18u;
            }
        } else {
            for (uint j = 0u; j < 16u; ++j) { tg_w[w_off + j] = half(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row = n_base + uint(idx[0]);
            uint slot = uint(idx[1]);
            if (row < p.rows && slot < cnt) {
                float v = cT[i];
                Y[ulong(tg_m[slot]) * ulong(p.y_stride) + ulong(row)] =
                    (p.round_bf16 != 0u) ? ds41_bf16_round(v) : v;
            }
        }
    }
}
#endif

// --- 5. Batched Grouped `wo_a` GEMM (Zero-Spill Ultra-Low-Register `c1..c8` for `FP8`, `BF16`, `IH-4 SWAR`) ---

template<uint CNT>
inline void ds41_v_wo_a_fp8_impl(
    device const uchar* W,
    device const uchar* S,
    device const float* X,
    device float* Y,
    constant Ds41BatchWoAFp8Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint total_rows = p.o_groups * p.o_rank;
    if (row >= total_rows) { return; }
    uint g = row / p.o_rank;
    device const uchar* w_row = W + ulong(row) * ulong(p.group_in);
    device const uchar* s_row = S + ulong(row >> 5u) * ulong(p.scale_cols);
    device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(g) * ulong(p.group_in));
    uint xs4 = p.x_stride >> 2u;
    uint m0 = 0u, m1 = 1u, m2 = 2u, m3 = 3u, m4 = 4u, m5 = 5u, m6 = 6u, m7 = 7u;
    DS41_OFF4_SETUP(CNT, xs4)

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint num_blocks = p.group_in >> 5u;
    uint grp = lane >> 3u;
    uint sub = lane & 7u;
    for (uint b = grp; b < num_blocks; b += 4u) {
        float sc = ds41_ue8m0_to_f32(s_row[b]);
        uint col = (b << 5u) + (sub << 2u);
        uchar4 wb = *reinterpret_cast<device const uchar4*>(w_row + col);
        float4 wf = float4(
            ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.x) * sc),
            ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.y) * sc),
            ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.z) * sc),
            ds41_bf16_round(ds41_fp8_e4m3_to_f32(wb.w) * sc));
        DS41_DOT4_OFF(CNT, wf, col >> 2u, a0, a1, a2, a3, a4, a5, a6, a7);
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, 1u, lane);
}

#define DS41_INST_WO_A_FP8(N) \
kernel void tv_ds41_v_wo_a_grouped_fp8_c##N( \
    device const uchar* W [[buffer(0)]], \
    device const uchar* S [[buffer(1)]], \
    device const float* X [[buffer(2)]], \
    device float* Y [[buffer(3)]], \
    constant Ds41BatchWoAFp8Params& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ ds41_v_wo_a_fp8_impl<N>(W, S, X, Y, p, tgid, tptg); }

DS41_INST_WO_A_FP8(1)
DS41_INST_WO_A_FP8(2)
DS41_INST_WO_A_FP8(3)
DS41_INST_WO_A_FP8(4)
DS41_INST_WO_A_FP8(5)
DS41_INST_WO_A_FP8(6)
DS41_INST_WO_A_FP8(7)
DS41_INST_WO_A_FP8(8)

template<uint CNT>
inline void ds41_v_wo_a_bf16_impl(
    device const ushort* W,
    device const float* X,
    device float* Y,
    constant Ds41BatchWoABf16Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint total_rows = p.o_groups * p.o_rank;
    if (row >= total_rows) { return; }
    uint g = row / p.o_rank;
    device const ushort4* w4 = reinterpret_cast<device const ushort4*>(W + ulong(row) * ulong(p.group_in));
    device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(g) * ulong(p.group_in));
    uint xs4 = p.x_stride >> 2u;
    uint m0 = 0u, m1 = 1u, m2 = 2u, m3 = 3u, m4 = 4u, m5 = 5u, m6 = 6u, m7 = 7u;
    DS41_OFF4_SETUP(CNT, xs4)

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint n4 = p.group_in >> 2u;
    for (uint i4 = lane; i4 < n4; i4 += 32u) {
        ushort4 bw = w4[i4];
        float4 wf = float4(
            as_type<float>(uint(bw.x) << 16u),
            as_type<float>(uint(bw.y) << 16u),
            as_type<float>(uint(bw.z) << 16u),
            as_type<float>(uint(bw.w) << 16u));
        DS41_DOT4_OFF(CNT, wf, i4, a0, a1, a2, a3, a4, a5, a6, a7);
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, 1u, lane);
}

#define DS41_INST_WO_A_BF16(N) \
kernel void tv_ds41_v_wo_a_grouped_bf16_c##N( \
    device const ushort* W [[buffer(0)]], \
    device const float* X [[buffer(1)]], \
    device float* Y [[buffer(2)]], \
    constant Ds41BatchWoABf16Params& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ ds41_v_wo_a_bf16_impl<N>(W, X, Y, p, tgid, tptg); }

DS41_INST_WO_A_BF16(1)
DS41_INST_WO_A_BF16(2)
DS41_INST_WO_A_BF16(3)
DS41_INST_WO_A_BF16(4)
DS41_INST_WO_A_BF16(5)
DS41_INST_WO_A_BF16(6)
DS41_INST_WO_A_BF16(7)
DS41_INST_WO_A_BF16(8)

// Dedicated `wo_a` IH-4 4.0 bpw (`b16`, standard DS41 dense rate) with 2-row X-reuse for CNT>=2!
template<uint CNT>
inline void ds41_v_wo_a_ih4_impl(
    device const uint* SwarWords,
    device const half* Scales,
    device const float* X,
    device float* Y,
    constant Ds41BatchWoAIh4Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    uint total_rows = p.o_groups * p.o_rank;
    uint xs4 = p.x_stride >> 2u;
    uint m0 = 0u, m1 = 1u, m2 = 2u, m3 = 3u, m4 = 4u, m5 = 5u, m6 = 6u, m7 = 7u;
    DS41_OFF4_SETUP(CNT, xs4)

    uint b4 = p.bits_per_4;
    bool pow2_grp = (p.group_size >= 16u) && ((p.group_size & (p.group_size - 1u)) == 0u);
    if (CNT >= 2u && b4 == 16u && (p.group_in & 15u) == 0u && pow2_grp && ((p.o_rank & 1u) == 0u)) {
        uint row0 = (tgid.x * 4u + tptg.y) * 2u;
        if (row0 >= total_rows) { return; }
        uint row1 = row0 + 1u;
        uint g = row0 / p.o_rank;
        device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(g) * ulong(p.group_in));
        device const uint2* rwA = reinterpret_cast<device const uint2*>(SwarWords + ulong(row0) * ulong(p.words_per_row));
        device const half* rsA = Scales + ulong(row0) * ulong(p.groups_per_row);
        device const uint2* rwB = reinterpret_cast<device const uint2*>(SwarWords + ulong(row1) * ulong(p.words_per_row));
        device const half* rsB = Scales + ulong(row1) * ulong(p.groups_per_row);
        uint w2_shift = ctz(p.group_size >> 4u);
        uint n_pairs = p.words_per_row >> 1u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4_r = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        for (uint wi2 = lane; wi2 < n_pairs; wi2 += 32u) {
            uint2 wwA = rwA[wi2], wwB = rwB[wi2];
            float hsA = 0.5f * float(rsA[wi2 >> w2_shift]);
            float hsB = 0.5f * float(rsB[wi2 >> w2_shift]);
            uint qb = wi2 << 2u;
            DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.x & 0xFFFFu) * hsA, ds41_ih4_decode_w4_b16(wwB.x & 0xFFFFu) * hsB, qb + 0u);
            DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.x >> 16u) * hsA, ds41_ih4_decode_w4_b16(wwB.x >> 16u) * hsB, qb + 1u);
            DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.y & 0xFFFFu) * hsA, ds41_ih4_decode_w4_b16(wwB.y & 0xFFFFu) * hsB, qb + 2u);
            DS41_DOT4_2ROW(CNT, ds41_ih4_decode_w4_b16(wwA.y >> 16u) * hsA, ds41_ih4_decode_w4_b16(wwB.y >> 16u) * hsB, qb + 3u);
        }
        DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row0, 1u, lane);
        DS41_STORE_SCALAR_Y_B(CNT, Y, p.y_stride, row1, 1u, lane);
        return;
    }

    uint row = tgid.x * 4u + tptg.y;
    if (row >= total_rows) { return; }
    uint g = row / p.o_rank;
    device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
    device const float4* x4 = reinterpret_cast<device const float4*>(X + ulong(g) * ulong(p.group_in));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (b4 == 16u && (p.group_in & 15u) == 0u && pow2_grp) {
        uint w2_shift = ctz(p.group_size >> 4u);
        uint n_pairs = p.words_per_row >> 1u;
        device const uint2* rw2 = reinterpret_cast<device const uint2*>(row_words);
        for (uint wi2 = lane; wi2 < n_pairs; wi2 += 32u) {
            uint2 ww = rw2[wi2];
            float hs = 0.5f * float(row_scales[wi2 >> w2_shift]);
            uint qb = wi2 << 2u;
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b16(ww.x & 0xFFFFu) * hs, qb + 0u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b16(ww.x >> 16u) * hs, qb + 1u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b16(ww.y & 0xFFFFu) * hs, qb + 2u, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(CNT, ds41_ih4_decode_w4_b16(ww.y >> 16u) * hs, qb + 3u, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else {
        uint quads_per_row = p.group_in >> 2u;
        uint quads_per_group = max(p.group_size >> 2u, 1u);
        uint code_mask = (1u << b4) - 1u;
        uint b_hi = (b4 + 2u) >> 2u;
        uint b_lo = b4 >> 2u;
        uint shift_lo = b_hi - b_lo;
        uint mask_hi = (1u << b_hi) - 1u;
        uint mask_lo = (1u << b_lo) - 1u;
        int bias_hi = 1 << int(b_hi);
        int bias_lo = 1 << int(b_lo);
        uint sh2 = b_hi * 2u;
        uint sh3 = sh2 + b_lo;
        int ls = 1 << int(shift_lo);
        for (uint q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint bit_pos = q_idx * b4;
            uint word_idx = bit_pos >> 5u;
            uint bit_off = bit_pos & 31u;
            uint raw = row_words[word_idx] >> bit_off;
            if (bit_off + b4 > 32u) { raw |= row_words[word_idx + 1u] << (32u - bit_off); }
            uint code = raw & code_mask;
            float hs = 0.5f * float(row_scales[q_idx / quads_per_group]);
            float c0 = float((int(code & mask_hi) * 2 + 1) - bias_hi);
            float c1 = float((int((code >> b_hi) & mask_hi) * 2 + 1) - bias_hi);
            float c2 = float(((int((code >> sh2) & mask_lo) * 2 + 1) - bias_lo) * ls);
            float c3 = float(((int((code >> sh3) & mask_lo) * 2 + 1) - bias_lo) * ls);
            float t0 = c0 + c1, t1 = c0 - c1, t2 = c2 + c3, t3 = c2 - c3;
            DS41_DOT4_OFF(CNT, float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3) * hs, q_idx, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, 1u, lane);
}

#define DS41_INST_WO_A_IH4(N) \
kernel void tv_ds41_v_wo_a_grouped_ih4_c##N( \
    device const uint* SwarWords [[buffer(0)]], \
    device const half* Scales [[buffer(1)]], \
    device const float* X [[buffer(2)]], \
    device float* Y [[buffer(3)]], \
    constant Ds41BatchWoAIh4Params& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ ds41_v_wo_a_ih4_impl<N>(SwarWords, Scales, X, Y, p, tgid, tptg); }

DS41_INST_WO_A_IH4(1)
DS41_INST_WO_A_IH4(2)
DS41_INST_WO_A_IH4(3)
DS41_INST_WO_A_IH4(4)
DS41_INST_WO_A_IH4(5)
DS41_INST_WO_A_IH4(6)
DS41_INST_WO_A_IH4(7)
DS41_INST_WO_A_IH4(8)

