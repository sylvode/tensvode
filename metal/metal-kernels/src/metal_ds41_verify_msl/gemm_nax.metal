#ifdef TV_USE_METAL4_NAX
using namespace mpp::tensor_ops;
#endif

struct Ds41BatchFp8Params {
    uint rows;
    uint cols;
    uint scale_cols;
    uint m_tokens;
    uint x_stride;
    uint y_stride;
    uint token_mask;
    uint round_bf16;
};

struct Ds41BatchMxfp4Params {
    uint rows;
    uint cols;
    uint packed_cols;
    uint scale_cols;
    uint x_stride;
    uint y_stride;
    uint token_mask;
    uint round_bf16;
};

struct Ds41BatchBf16Params {
    uint rows;
    uint cols;
    uint m_tokens;
    uint x_stride;
    uint y_stride;
    uint token_mask;
    uint round_bf16;
    uint _pad;
};

struct Ds41BatchIh4Params {
    uint rows;
    uint cols;
    uint group_size;
    uint bits_per_4;
    uint words_per_row;
    uint groups_per_row;
    uint x_stride;
    uint y_stride;
    uint token_mask;
    uint round_bf16;
    uint _pad0;
    uint _pad1;
};

struct Ds41BatchWoAFp8Params {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint scale_cols;
    uint m_tokens;
    uint x_stride;
    uint y_stride;
    uint _pad;
};

struct Ds41BatchWoABf16Params {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint m_tokens;
    uint x_stride;
    uint y_stride;
    uint _pad0;
    uint _pad1;
};

struct Ds41BatchWoAIh4Params {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint group_size;
    uint bits_per_4;
    uint words_per_row;
    uint groups_per_row;
    uint m_tokens;
    uint x_stride;
    uint y_stride;
    uint _pad0;
    uint _pad1;
};

struct Ds41BatchActQuantParams {
    uint len;
    uint stride;
    uint m_tokens;
    uint _pad;
};

struct Ds41BatchRmsNormParams {
    uint len;
    uint stride;
    float eps;
    uint m_tokens;
};

struct Ds41BatchHcDotParams {
    uint flat_len;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
};

struct Ds41BatchHcSinkhornParams {
    float base[24];
    float scale[3];
    float _pad;
};

struct Ds41BatchHcPreNormParams {
    uint dim;
    float eps;
    uint pre_stride;
    uint m_tokens;
};

struct Ds41BatchHcPostParams {
    uint dim;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
};

struct Ds41BatchRopeParams {
    uint n_heads;
    uint head_dim;
    uint half_rd;
    uint q_stride;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ds41BatchKvWriteParams {
    uint head_dim;
    uint half_rd;
    uint m_tokens;
    float eps;
};

struct Ds41BatchKvCommitParams {
    uint head_dim;
    uint win_size;
    uint start_pos;
    uint m_tokens;
};

struct Ds41BatchSparseAttnParams {
    uint n_heads;
    uint head_dim;
    uint win_size;
    uint start_pos;
    uint m_tokens;
    uint n_comp;
    uint comp_stride;
    int comp_offset;
    uint comp_len;
    uint half_rd;
    float scale;
    uint bidir_mode;
};

struct Ds41BatchGateDedupParams {
    uint n_experts;
    uint top_k;
    uint m_tokens;
    float inv_temp;
    float routed_scaling;
    uint scoring_mode;
    uint norm_topk_prob;
    uint _pad;
};

struct Ds41BatchSwiGluParams {
    uint len;
    uint stride;
    uint token_mask;
    float limit;
    uint do_act_quant;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    float route_weights[8];
};

struct Ds41BatchMoeAccumParams {
    uint dim;
    uint n_unique;
    uint m_tokens;
    uint _pad;
};

// --- 0. Zero-Spill Ultra-Low-Register Multi-Token Macros (1 base ptr + 32-bit offsets, ZERO arrays!) ---

#define DS41_UNPACK_MASK_SCALAR(CNT, MASK) \
    uint _msk = (MASK); \
    uint m0 = ctz(_msk); _msk &= (_msk - 1u); \
    uint m1 = ((CNT) >= 2u) ? ctz(_msk) : m0; if ((CNT) >= 2u) { _msk &= (_msk - 1u); } \
    uint m2 = ((CNT) >= 3u) ? ctz(_msk) : m0; if ((CNT) >= 3u) { _msk &= (_msk - 1u); } \
    uint m3 = ((CNT) >= 4u) ? ctz(_msk) : m0; if ((CNT) >= 4u) { _msk &= (_msk - 1u); } \
    uint m4 = ((CNT) >= 5u) ? ctz(_msk) : m0; if ((CNT) >= 5u) { _msk &= (_msk - 1u); } \
    uint m5 = ((CNT) >= 6u) ? ctz(_msk) : m0; if ((CNT) >= 6u) { _msk &= (_msk - 1u); } \
    uint m6 = ((CNT) >= 7u) ? ctz(_msk) : m0; if ((CNT) >= 7u) { _msk &= (_msk - 1u); } \
    uint m7 = ((CNT) >= 8u) ? ctz(_msk) : m0;

#define DS41_OFF4_SETUP(CNT, XSTRIDE4) \
    uint o0 = m0 * (XSTRIDE4); \
    uint o1 = ((CNT) >= 2u) ? (m1 * (XSTRIDE4)) : o0; \
    uint o2 = ((CNT) >= 3u) ? (m2 * (XSTRIDE4)) : o0; \
    uint o3 = ((CNT) >= 4u) ? (m3 * (XSTRIDE4)) : o0; \
    uint o4 = ((CNT) >= 5u) ? (m4 * (XSTRIDE4)) : o0; \
    uint o5 = ((CNT) >= 6u) ? (m5 * (XSTRIDE4)) : o0; \
    uint o6 = ((CNT) >= 7u) ? (m6 * (XSTRIDE4)) : o0; \
    uint o7 = ((CNT) >= 8u) ? (m7 * (XSTRIDE4)) : o0;

#define DS41_DOT4_OFF(CNT, W4, Q, A0, A1, A2, A3, A4, A5, A6, A7) do { \
    float4 _w = (W4); \
    uint _q = (Q); \
    (A0) += dot(_w, x4[o0 + _q]); \
    if ((CNT) >= 2u) { (A1) += dot(_w, x4[o1 + _q]); } \
    if ((CNT) >= 3u) { (A2) += dot(_w, x4[o2 + _q]); } \
    if ((CNT) >= 4u) { (A3) += dot(_w, x4[o3 + _q]); } \
    if ((CNT) >= 5u) { (A4) += dot(_w, x4[o4 + _q]); } \
    if ((CNT) >= 6u) { (A5) += dot(_w, x4[o5 + _q]); } \
    if ((CNT) >= 7u) { (A6) += dot(_w, x4[o6 + _q]); } \
    if ((CNT) >= 8u) { (A7) += dot(_w, x4[o7 + _q]); } \
} while (0)

#define DS41_STORE_SCALAR_Y(CNT, YPTR, YSTRIDE, ROW, RB, LANE) do { \
    { float _s = simd_sum(a0); if ((LANE) == 0u) { (YPTR)[ulong(m0) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 2u) { float _s = simd_sum(a1); if ((LANE) == 0u) { (YPTR)[ulong(m1) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 3u) { float _s = simd_sum(a2); if ((LANE) == 0u) { (YPTR)[ulong(m2) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 4u) { float _s = simd_sum(a3); if ((LANE) == 0u) { (YPTR)[ulong(m3) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 5u) { float _s = simd_sum(a4); if ((LANE) == 0u) { (YPTR)[ulong(m4) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 6u) { float _s = simd_sum(a5); if ((LANE) == 0u) { (YPTR)[ulong(m5) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 7u) { float _s = simd_sum(a6); if ((LANE) == 0u) { (YPTR)[ulong(m6) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 8u) { float _s = simd_sum(a7); if ((LANE) == 0u) { (YPTR)[ulong(m7) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
} while (0)


#define DS41_DOT4_2ROW(CNT, WA, WB, Q) do { \
    float4 _wa = (WA); \
    float4 _wb = (WB); \
    uint _q = (Q); \
    { float4 _x = x4[o0 + _q]; a0 += dot(_wa, _x); b0 += dot(_wb, _x); } \
    if ((CNT) >= 2u) { float4 _x = x4[o1 + _q]; a1 += dot(_wa, _x); b1 += dot(_wb, _x); } \
    if ((CNT) >= 3u) { float4 _x = x4[o2 + _q]; a2 += dot(_wa, _x); b2 += dot(_wb, _x); } \
    if ((CNT) >= 4u) { float4 _x = x4[o3 + _q]; a3 += dot(_wa, _x); b3 += dot(_wb, _x); } \
    if ((CNT) >= 5u) { float4 _x = x4[o4 + _q]; a4 += dot(_wa, _x); b4_r += dot(_wb, _x); } \
    if ((CNT) >= 6u) { float4 _x = x4[o5 + _q]; a5 += dot(_wa, _x); b5 += dot(_wb, _x); } \
    if ((CNT) >= 7u) { float4 _x = x4[o6 + _q]; a6 += dot(_wa, _x); b6 += dot(_wb, _x); } \
    if ((CNT) >= 8u) { float4 _x = x4[o7 + _q]; a7 += dot(_wa, _x); b7 += dot(_wb, _x); } \
} while (0)

#define DS41_STORE_SCALAR_Y_B(CNT, YPTR, YSTRIDE, ROW, RB, LANE) do { \
    { float _s = simd_sum(b0); if ((LANE) == 0u) { (YPTR)[ulong(m0) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 2u) { float _s = simd_sum(b1); if ((LANE) == 0u) { (YPTR)[ulong(m1) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 3u) { float _s = simd_sum(b2); if ((LANE) == 0u) { (YPTR)[ulong(m2) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 4u) { float _s = simd_sum(b3); if ((LANE) == 0u) { (YPTR)[ulong(m3) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 5u) { float _s = simd_sum(b4_r); if ((LANE) == 0u) { (YPTR)[ulong(m4) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 6u) { float _s = simd_sum(b5); if ((LANE) == 0u) { (YPTR)[ulong(m5) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 7u) { float _s = simd_sum(b6); if ((LANE) == 0u) { (YPTR)[ulong(m6) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
    if ((CNT) >= 8u) { float _s = simd_sum(b7); if ((LANE) == 0u) { (YPTR)[ulong(m7) * ulong(YSTRIDE) + ulong(ROW)] = ((RB) != 0u) ? ds41_bf16_round(_s) : _s; } } \
} while (0)

// --- 1. Batched FP8 32x32 GEMM (Zero-Spill Scalar-Register SIMD `c1..c8` + Metal 4 NAX 8x32x32) ---

template<uint CNT>
inline void ds41_v_fp8_impl(
    device const uchar* W,
    device const uchar* S,
    device const float* X,
    device float* Y,
    constant Ds41BatchFp8Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)

    device const uchar* w_row = W + ulong(row) * ulong(p.cols);
    device const uchar* s_row = S + ulong(row >> 5u) * ulong(p.scale_cols);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if ((p.cols & 31u) == 0u && (p.x_stride & 3u) == 0u) {
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        uint xs4 = p.x_stride >> 2u;
        DS41_OFF4_SETUP(CNT, xs4)
        uint num_blocks = p.cols >> 5u;
        uint grp = lane >> 3u;
        uint sub = lane & 7u;
        for (uint b = grp; b < num_blocks; b += 4u) {
            float sc = ds41_ue8m0_to_f32(s_row[b]);
            uint col = (b << 5u) + (sub << 2u);
            uchar4 wb = *reinterpret_cast<device const uchar4*>(w_row + col);
            float4 wf = float4(
                ds41_fp8_e4m3_to_f32(wb.x),
                ds41_fp8_e4m3_to_f32(wb.y),
                ds41_fp8_e4m3_to_f32(wb.z),
                ds41_fp8_e4m3_to_f32(wb.w)) * sc;
            DS41_DOT4_OFF(CNT, wf, col >> 2u, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else {
        uint s0 = m0 * p.x_stride;
        uint s1 = (CNT >= 2u) ? (m1 * p.x_stride) : s0;
        uint s2 = (CNT >= 3u) ? (m2 * p.x_stride) : s0;
        uint s3 = (CNT >= 4u) ? (m3 * p.x_stride) : s0;
        uint s4 = (CNT >= 5u) ? (m4 * p.x_stride) : s0;
        uint s5 = (CNT >= 6u) ? (m5 * p.x_stride) : s0;
        uint s6 = (CNT >= 7u) ? (m6 * p.x_stride) : s0;
        uint s7 = (CNT >= 8u) ? (m7 * p.x_stride) : s0;
        for (uint col = lane; col < p.cols; col += 32u) {
            float sc = ds41_ue8m0_to_f32(s_row[col >> 5u]);
            float wv = ds41_fp8_e4m3_to_f32(w_row[col]) * sc;
            a0 = fma(wv, X[s0 + col], a0);
            if (CNT >= 2u) { a1 = fma(wv, X[s1 + col], a1); }
            if (CNT >= 3u) { a2 = fma(wv, X[s2 + col], a2); }
            if (CNT >= 4u) { a3 = fma(wv, X[s3 + col], a3); }
            if (CNT >= 5u) { a4 = fma(wv, X[s4 + col], a4); }
            if (CNT >= 6u) { a5 = fma(wv, X[s5 + col], a5); }
            if (CNT >= 7u) { a6 = fma(wv, X[s6 + col], a6); }
            if (CNT >= 8u) { a7 = fma(wv, X[s7 + col], a7); }
        }
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, p.round_bf16, lane);
}

#define DS41_INST_FP8(N) \
kernel void tv_ds41_v_fp8_32x32_c##N( \
    device const uchar* W [[buffer(0)]], \
    device const uchar* S [[buffer(1)]], \
    device const float* X [[buffer(2)]], \
    device float* Y [[buffer(3)]], \
    constant Ds41BatchFp8Params& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ ds41_v_fp8_impl<N>(W, S, X, Y, p, tgid, tptg); }

DS41_INST_FP8(1)
DS41_INST_FP8(2)
DS41_INST_FP8(3)
DS41_INST_FP8(4)
DS41_INST_FP8(5)
DS41_INST_FP8(6)
DS41_INST_FP8(7)
DS41_INST_FP8(8)

#ifdef TV_USE_METAL4_NAX
kernel void tv_ds41_v_fp8_32x32_nax_gemm(
    device const uchar* W [[buffer(0)]],
    device const uchar* S [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41BatchFp8Params& p [[buffer(4)]],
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

    device const uchar* w_row = W + ulong(n_row) * ulong(p.cols);
    device const uchar* s_row = S + ulong(n_row >> 5u) * ulong(p.scale_cols);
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
            float sc = ds41_ue8m0_to_f32(s_row[b]);
            device const uchar4* wp4 = reinterpret_cast<device const uchar4*>(w_row + k_base + k_grp * 8u);
            uchar4 a = wp4[0];
            uchar4 c = wp4[1];
            tg_w[w_off + 0u] = half(ds41_fp8_e4m3_to_f32(a.x) * sc);
            tg_w[w_off + 1u] = half(ds41_fp8_e4m3_to_f32(a.y) * sc);
            tg_w[w_off + 2u] = half(ds41_fp8_e4m3_to_f32(a.z) * sc);
            tg_w[w_off + 3u] = half(ds41_fp8_e4m3_to_f32(a.w) * sc);
            tg_w[w_off + 4u] = half(ds41_fp8_e4m3_to_f32(c.x) * sc);
            tg_w[w_off + 5u] = half(ds41_fp8_e4m3_to_f32(c.y) * sc);
            tg_w[w_off + 6u] = half(ds41_fp8_e4m3_to_f32(c.z) * sc);
            tg_w[w_off + 7u] = half(ds41_fp8_e4m3_to_f32(c.w) * sc);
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

kernel void tv_ds41_v_mxfp4_nax_gemm(
    device const uchar* W [[buffer(0)]],
    device const uchar* S [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41BatchMxfp4Params& p [[buffer(4)]],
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

    device const uchar* w_row = W + ulong(n_row) * ulong(p.packed_cols);
    device const uchar* s_row = S + ulong(n_row) * ulong(p.scale_cols);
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
            float sc = ds41_ue8m0_to_f32(s_row[b]);
            uchar4 pb = *reinterpret_cast<device const uchar4*>(w_row + (b << 4u) + (k_grp << 2u));
            tg_w[w_off + 0u] = half(DS41_FP4_LUT[pb.x & 0x0Fu] * sc);
            tg_w[w_off + 1u] = half(DS41_FP4_LUT[(pb.x >> 4u) & 0x0Fu] * sc);
            tg_w[w_off + 2u] = half(DS41_FP4_LUT[pb.y & 0x0Fu] * sc);
            tg_w[w_off + 3u] = half(DS41_FP4_LUT[(pb.y >> 4u) & 0x0Fu] * sc);
            tg_w[w_off + 4u] = half(DS41_FP4_LUT[pb.z & 0x0Fu] * sc);
            tg_w[w_off + 5u] = half(DS41_FP4_LUT[(pb.z >> 4u) & 0x0Fu] * sc);
            tg_w[w_off + 6u] = half(DS41_FP4_LUT[pb.w & 0x0Fu] * sc);
            tg_w[w_off + 7u] = half(DS41_FP4_LUT[(pb.w >> 4u) & 0x0Fu] * sc);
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

// --- 2. Batched MXFP4 GEMM (Zero-Spill Ultra-Low-Register SIMD `c1..c8`) ---

template<uint CNT>
inline void ds41_v_mxfp4_impl(
    device const uchar* W,
    device const uchar* S,
    device const float* X,
    device float* Y,
    constant Ds41BatchMxfp4Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    if (CNT >= 2u && (p.cols & 31u) == 0u && (p.x_stride & 3u) == 0u) {
        uint row0 = (tgid.x * 4u + tptg.y) * 2u;
        if (row0 >= p.rows) { return; }
        bool has_r1 = (row0 + 1u) < p.rows;
        uint row1 = has_r1 ? (row0 + 1u) : row0;
        DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        uint xs4 = p.x_stride >> 2u;
        DS41_OFF4_SETUP(CNT, xs4)
        device const uchar* wA = W + ulong(row0) * ulong(p.packed_cols);
        device const uchar* sA = S + ulong(row0) * ulong(p.scale_cols);
        device const uchar* wB = W + ulong(row1) * ulong(p.packed_cols);
        device const uchar* sB = S + ulong(row1) * ulong(p.scale_cols);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4_r = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        uint num_blocks = p.cols >> 5u;
        uint grp = lane >> 2u;
        uint sub = lane & 3u;
        for (uint b = grp; b < num_blocks; b += 8u) {
            float scA = ds41_ue8m0_to_f32(sA[b]);
            float scB = ds41_ue8m0_to_f32(sB[b]);
            uint p_off = (b << 4u) + (sub << 2u);
            uint q = (b << 3u) + (sub << 1u);
            uchar4 pA = *reinterpret_cast<device const uchar4*>(wA + p_off);
            uchar4 pB = *reinterpret_cast<device const uchar4*>(wB + p_off);
            float4 wA0 = float4(DS41_FP4_LUT[pA.x & 0x0Fu], DS41_FP4_LUT[(pA.x >> 4u) & 0x0Fu], DS41_FP4_LUT[pA.y & 0x0Fu], DS41_FP4_LUT[(pA.y >> 4u) & 0x0Fu]) * scA;
            float4 wB0 = float4(DS41_FP4_LUT[pB.x & 0x0Fu], DS41_FP4_LUT[(pB.x >> 4u) & 0x0Fu], DS41_FP4_LUT[pB.y & 0x0Fu], DS41_FP4_LUT[(pB.y >> 4u) & 0x0Fu]) * scB;
            DS41_DOT4_2ROW(CNT, wA0, wB0, q);
            float4 wA1 = float4(DS41_FP4_LUT[pA.z & 0x0Fu], DS41_FP4_LUT[(pA.z >> 4u) & 0x0Fu], DS41_FP4_LUT[pA.w & 0x0Fu], DS41_FP4_LUT[(pA.w >> 4u) & 0x0Fu]) * scA;
            float4 wB1 = float4(DS41_FP4_LUT[pB.z & 0x0Fu], DS41_FP4_LUT[(pB.z >> 4u) & 0x0Fu], DS41_FP4_LUT[pB.w & 0x0Fu], DS41_FP4_LUT[(pB.w >> 4u) & 0x0Fu]) * scB;
            DS41_DOT4_2ROW(CNT, wA1, wB1, q + 1u);
        }
        DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row0, p.round_bf16, lane);
        if (has_r1) { DS41_STORE_SCALAR_Y_B(CNT, Y, p.y_stride, row1, p.round_bf16, lane); }
        return;
    }
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) { return; }
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)
    device const uchar* w_row = W + ulong(row) * ulong(p.packed_cols);
    device const uchar* s_row = S + ulong(row) * ulong(p.scale_cols);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if ((p.cols & 31u) == 0u && (p.x_stride & 3u) == 0u) {
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        uint xs4 = p.x_stride >> 2u;
        DS41_OFF4_SETUP(CNT, xs4)
        uint num_blocks = p.cols >> 5u;
        uint grp = lane >> 2u;
        uint sub = lane & 3u;
        for (uint b = grp; b < num_blocks; b += 8u) {
            float sc = ds41_ue8m0_to_f32(s_row[b]);
            uint p_off = (b << 4u) + (sub << 2u);
            uint q = (b << 3u) + (sub << 1u);
            uchar4 pb = *reinterpret_cast<device const uchar4*>(w_row + p_off);
            float4 w0 = float4(DS41_FP4_LUT[pb.x & 0x0Fu], DS41_FP4_LUT[(pb.x >> 4u) & 0x0Fu], DS41_FP4_LUT[pb.y & 0x0Fu], DS41_FP4_LUT[(pb.y >> 4u) & 0x0Fu]) * sc;
            float4 w1 = float4(DS41_FP4_LUT[pb.z & 0x0Fu], DS41_FP4_LUT[(pb.z >> 4u) & 0x0Fu], DS41_FP4_LUT[pb.w & 0x0Fu], DS41_FP4_LUT[(pb.w >> 4u) & 0x0Fu]) * sc;
            DS41_DOT4_OFF(CNT, w0, q, a0, a1, a2, a3, a4, a5, a6, a7);
            DS41_DOT4_OFF(CNT, w1, q + 1u, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else {
        uint s0 = m0 * p.x_stride;
        uint s1 = (CNT >= 2u) ? (m1 * p.x_stride) : s0;
        uint s2 = (CNT >= 3u) ? (m2 * p.x_stride) : s0;
        uint s3 = (CNT >= 4u) ? (m3 * p.x_stride) : s0;
        uint s4 = (CNT >= 5u) ? (m4 * p.x_stride) : s0;
        uint s5 = (CNT >= 6u) ? (m5 * p.x_stride) : s0;
        uint s6 = (CNT >= 7u) ? (m6 * p.x_stride) : s0;
        uint s7 = (CNT >= 8u) ? (m7 * p.x_stride) : s0;
        for (uint j = lane; j < p.packed_cols; j += 32u) {
            uint c0 = j * 2u;
            float sc = ds41_ue8m0_to_f32(s_row[c0 >> 5u]);
            uchar bv = w_row[j];
            float v0 = DS41_FP4_LUT[bv & 0x0Fu] * sc;
            float v1 = DS41_FP4_LUT[(bv >> 4u) & 0x0Fu] * sc;
            a0 = fma(v0, X[s0 + c0], fma(v1, X[s0 + c0 + 1u], a0));
            if (CNT >= 2u) { a1 = fma(v0, X[s1 + c0], fma(v1, X[s1 + c0 + 1u], a1)); }
            if (CNT >= 3u) { a2 = fma(v0, X[s2 + c0], fma(v1, X[s2 + c0 + 1u], a2)); }
            if (CNT >= 4u) { a3 = fma(v0, X[s3 + c0], fma(v1, X[s3 + c0 + 1u], a3)); }
            if (CNT >= 5u) { a4 = fma(v0, X[s4 + c0], fma(v1, X[s4 + c0 + 1u], a4)); }
            if (CNT >= 6u) { a5 = fma(v0, X[s5 + c0], fma(v1, X[s5 + c0 + 1u], a5)); }
            if (CNT >= 7u) { a6 = fma(v0, X[s6 + c0], fma(v1, X[s6 + c0 + 1u], a6)); }
            if (CNT >= 8u) { a7 = fma(v0, X[s7 + c0], fma(v1, X[s7 + c0 + 1u], a7)); }
        }
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, p.round_bf16, lane);
}

#define DS41_INST_MXFP4(N) \
kernel void tv_ds41_v_mxfp4_c##N( \
    device const uchar* W [[buffer(0)]], \
    device const uchar* S [[buffer(1)]], \
    device const float* X [[buffer(2)]], \
    device float* Y [[buffer(3)]], \
    constant Ds41BatchMxfp4Params& p [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ ds41_v_mxfp4_impl<N>(W, S, X, Y, p, tgid, tptg); }

DS41_INST_MXFP4(1)
DS41_INST_MXFP4(2)
DS41_INST_MXFP4(3)
DS41_INST_MXFP4(4)
DS41_INST_MXFP4(5)
DS41_INST_MXFP4(6)
DS41_INST_MXFP4(7)
DS41_INST_MXFP4(8)

// --- 3. Batched BF16 GEMM (Zero-Spill Ultra-Low-Register SIMD `c1..c8` + Metal 4 NAX) ---

template<uint CNT>
inline void ds41_v_bf16_impl(
    device const ushort* W,
    device const float* X,
    device float* Y,
    constant Ds41BatchBf16Params& p,
    uint2 tgid,
    uint2 tptg)
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    DS41_UNPACK_MASK_SCALAR(CNT, p.token_mask)

    device const ushort* w_row = W + ulong(row) * ulong(p.cols);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if ((p.cols & 3u) == 0u && (p.x_stride & 3u) == 0u) {
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        uint xs4 = p.x_stride >> 2u;
        DS41_OFF4_SETUP(CNT, xs4)
        uint n4 = p.cols >> 2u;
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_row);
        for (uint i4 = lane; i4 < n4; i4 += 32u) {
            ushort4 bw = w4[i4];
            float4 wf = float4(
                as_type<float>(uint(bw.x) << 16u),
                as_type<float>(uint(bw.y) << 16u),
                as_type<float>(uint(bw.z) << 16u),
                as_type<float>(uint(bw.w) << 16u));
            DS41_DOT4_OFF(CNT, wf, i4, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    } else {
        uint s0 = m0 * p.x_stride;
        uint s1 = (CNT >= 2u) ? (m1 * p.x_stride) : s0;
        uint s2 = (CNT >= 3u) ? (m2 * p.x_stride) : s0;
        uint s3 = (CNT >= 4u) ? (m3 * p.x_stride) : s0;
        uint s4 = (CNT >= 5u) ? (m4 * p.x_stride) : s0;
        uint s5 = (CNT >= 6u) ? (m5 * p.x_stride) : s0;
        uint s6 = (CNT >= 7u) ? (m6 * p.x_stride) : s0;
        uint s7 = (CNT >= 8u) ? (m7 * p.x_stride) : s0;
        for (uint col = lane; col < p.cols; col += 32u) {
            float wv = as_type<float>(uint(w_row[col]) << 16u);
            a0 = fma(wv, X[s0 + col], a0);
            if (CNT >= 2u) { a1 = fma(wv, X[s1 + col], a1); }
            if (CNT >= 3u) { a2 = fma(wv, X[s2 + col], a2); }
            if (CNT >= 4u) { a3 = fma(wv, X[s3 + col], a3); }
            if (CNT >= 5u) { a4 = fma(wv, X[s4 + col], a4); }
            if (CNT >= 6u) { a5 = fma(wv, X[s5 + col], a5); }
            if (CNT >= 7u) { a6 = fma(wv, X[s6 + col], a6); }
            if (CNT >= 8u) { a7 = fma(wv, X[s7 + col], a7); }
        }
    }
    DS41_STORE_SCALAR_Y(CNT, Y, p.y_stride, row, p.round_bf16, lane);
}

#define DS41_INST_BF16(N) \
kernel void tv_ds41_v_bf16_c##N( \
    device const ushort* W [[buffer(0)]], \
    device const float* X [[buffer(1)]], \
    device float* Y [[buffer(2)]], \
    constant Ds41BatchBf16Params& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ ds41_v_bf16_impl<N>(W, X, Y, p, tgid, tptg); }

DS41_INST_BF16(1)
DS41_INST_BF16(2)
DS41_INST_BF16(3)
DS41_INST_BF16(4)
DS41_INST_BF16(5)
DS41_INST_BF16(6)
DS41_INST_BF16(7)
DS41_INST_BF16(8)

#ifdef TV_USE_METAL4_NAX
