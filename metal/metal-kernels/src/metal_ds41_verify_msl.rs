//! Phase 2C Apple Silicon Metal 4 NAX + Batched `M = 1..8` Speculative Verification &
//! Multi-Token Expert-Deduplicated MSL kernels for DeepSeek-V4.1-Flash-1214.
//!
//! Compiled via `compile_with_optional_metal4_nax` so Apple M5 Max (`Apple10` / Metal 4)
//! automatically activates `mpp::tensor_ops::matmul2d(8, 32, 32)` Tensor Core paths while
//! Apple M1..M4 GPUs fall back cleanly to multi-token register-reused SIMD kernels.

/// Supplemental batched `M = 1..8` MSL kernels appended after `MSL_DS41_REAL_GEMV_SOURCE`
/// helper definitions (compiled in a dedicated Metal 4 NAX `MTLLibrary`).
#[allow(dead_code)]
pub const MSL_DS41_VERIFY_KERNELS: &str = r#"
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

// --- 6. Batched `M = 1..8` Pipe Support Kernels (HC, RMSNorm, RoPE, Causal SparseAttn, Dedup Gate, MoE) ---

kernel void tv_ds41_v_act_quant_fp8_ue8m0(
    device const float* X [[buffer(0)]],
    device float* Xq [[buffer(1)]],
    constant Ds41BatchActQuantParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.m_tokens) {
        return;
    }
    uint idx = tgid.x * 32u + lane;
    bool valid = idx < p.len;
    ulong off = ulong(m) * ulong(p.stride) + ulong(idx);
    float val = valid ? X[off] : 0.0f;
    float q = ds41_simd32_act_quant_fp8_ue8m0(val, valid);
    if (valid) {
        Xq[off] = q;
    }
}

kernel void tv_ds41_v_rmsnorm_bf16(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Ds41BatchRmsNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    device const float* xm = X + ulong(m) * ulong(p.stride);
    device float* ym = Y + ulong(m) * ulong(p.stride);
    float sq = 0.0f;
    for (uint i = tid; i < p.len; i += 256u) {
        float v = xm[i];
        sq = fma(v, v, sq);
    }
    float sg = simd_sum(sq);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float lv = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(lv);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(tot / float(p.len) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < p.len; i += 256u) {
        ym[i] = ds41_bf16_round(xm[i] * inv * W[i]);
    }
}

// Grid: `(25, M, 1)`, TG: `(256, 1, 1)`. Output `MOut[m * 32 + k]`.
kernel void tv_ds41_v_hc_dot24_and_rms(
    device const float* H4 [[buffer(0)]],
    device const float* FnW [[buffer(1)]],
    device float* MOut [[buffer(2)]],
    constant Ds41BatchHcDotParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    device const float* hm = H4 + ulong(m) * ulong(p.flat_len);
    float local_sum = 0.0f;
    if (tgid.x < 24u) {
        device const float* w_row = FnW + ulong(tgid.x) * ulong(p.flat_len);
        uint n4 = p.flat_len >> 2u;
        device const float4* h4 = reinterpret_cast<device const float4*>(hm);
        device const float4* w4 = reinterpret_cast<device const float4*>(w_row);
        float4 acc4 = float4(0.0f);
        for (uint i = tid; i < n4; i += 256u) {
            acc4 = fma(h4[i], w4[i], acc4);
        }
        local_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        uint n4 = p.flat_len >> 2u;
        device const float4* h4 = reinterpret_cast<device const float4*>(hm);
        float4 acc4 = float4(0.0f);
        for (uint i = tid; i < n4; i += 256u) {
            acc4 = fma(h4[i], h4[i], acc4);
        }
        local_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    }
    float sg = simd_sum(local_sum);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float v = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(v);
        if (simd_lane == 0u) {
            ulong m_off = ulong(m) * 32ul;
            if (tgid.x < 24u) {
                MOut[m_off + tgid.x] = tot;
            } else {
                MOut[m_off + 24ul] = rsqrt(tot / float(p.flat_len) + 1e-20f);
            }
        }
    }
}

// Grid: `(M, 1, 1)`, TG: `(32, 1, 1)`. Reads `MIn[m * 32..]`, writes `CoeffsOut[m * 32..]`.
kernel void tv_ds41_v_hc_sinkhorn(
    device const float* MIn [[buffer(0)]],
    device float* CoeffsOut [[buffer(1)]],
    constant Ds41BatchHcSinkhornParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) {
        return;
    }
    device const float* mi = MIn + ulong(tgid) * 32ul;
    device float* co = CoeffsOut + ulong(tgid) * 32ul;
    const float eps = 1e-6f;
    float inv_rms = mi[24];
    float s0 = p.scale[0];
    float s1 = p.scale[1];
    float s2 = p.scale[2];
    for (uint j = 0u; j < 4u; ++j) {
        float x0 = mi[j] * inv_rms * s0 + p.base[j];
        float sig0 = (x0 >= 0.0f) ? (1.0f / (1.0f + exp(-x0))) : (exp(x0) / (1.0f + exp(x0)));
        co[j] = sig0 + eps;
        float x1 = mi[4u + j] * inv_rms * s1 + p.base[4u + j];
        float sig1 = (x1 >= 0.0f) ? (1.0f / (1.0f + exp(-x1))) : (exp(x1) / (1.0f + exp(x1)));
        co[4u + j] = 2.0f * sig1;
    }
    float c[4][4];
    for (uint r = 0u; r < 4u; ++r) {
        float row_max = -INFINITY;
        float raw[4];
        for (uint col = 0u; col < 4u; ++col) {
            uint idx = 8u + r * 4u + col;
            float v = mi[idx] * inv_rms * s2 + p.base[idx];
            raw[col] = v;
            row_max = max(row_max, v);
        }
        float esum = 0.0f;
        for (uint col = 0u; col < 4u; ++col) {
            float e = exp(raw[col] - row_max);
            c[r][col] = e;
            esum += e;
        }
        for (uint col = 0u; col < 4u; ++col) {
            c[r][col] = c[r][col] / esum + eps;
        }
    }
    for (uint col = 0u; col < 4u; ++col) {
        float denom = c[0][col] + c[1][col] + c[2][col] + c[3][col] + eps;
        for (uint r = 0u; r < 4u; ++r) {
            c[r][col] /= denom;
        }
    }
    for (uint round = 0u; round < 19u; ++round) {
        for (uint r = 0u; r < 4u; ++r) {
            float denom = c[r][0] + c[r][1] + c[r][2] + c[r][3] + eps;
            for (uint col = 0u; col < 4u; ++col) {
                c[r][col] /= denom;
            }
        }
        for (uint col = 0u; col < 4u; ++col) {
            float denom = c[0][col] + c[1][col] + c[2][col] + c[3][col] + eps;
            for (uint r = 0u; r < 4u; ++r) {
                c[r][col] /= denom;
            }
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        for (uint col = 0u; col < 4u; ++col) {
            co[8u + r * 4u + col] = c[r][col];
        }
    }
}

// Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`.
kernel void tv_ds41_v_hc_pre_and_rmsnorm(
    device const float* H4 [[buffer(0)]],
    device const float* PreMix [[buffer(1)]],
    device const float* NormW [[buffer(2)]],
    device float* NormedOut [[buffer(3)]],
    constant Ds41BatchHcPreNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    device const float* pm = PreMix + ulong(m) * ulong(p.pre_stride);
    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    ulong d_stride = ulong(p.dim);
    device const float* hm = H4 + ulong(m) * 4ul * d_stride;
    device float* ym = NormedOut + ulong(m) * d_stride;

    float local_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = p0 * hm[i] + p1 * hm[d_stride + i] + p2 * hm[2ul * d_stride + i] + p3 * hm[3ul * d_stride + i];
        local_sq = fma(v, v, local_sq);
    }
    float sg = simd_sum(local_sq);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float lv = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(lv);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(tot / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = p0 * hm[i] + p1 * hm[d_stride + i] + p2 * hm[2ul * d_stride + i] + p3 * hm[3ul * d_stride + i];
        ym[i] = ds41_bf16_round(v * inv * NormW[i]);
    }
}

// Grid: `(ceil(dim/256), M, 1)`, TG: `(256, 1, 1)`.
kernel void tv_ds41_v_hc_post_comb_bf16(
    device const float* H4In [[buffer(0)]],
    device const float* SubOut [[buffer(1)]],
    device const float* Coeffs [[buffer(2)]],
    device float* H4Out [[buffer(3)]],
    constant Ds41BatchHcPostParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint d_u = tgid.x * 256u + tid;
    if (m >= p.m_tokens || d_u >= p.dim) {
        return;
    }
    ulong d = ulong(d_u);
    ulong stride = ulong(p.dim);
    device const float* hin = H4In + ulong(m) * 4ul * stride;
    device float* hout = H4Out + ulong(m) * 4ul * stride;
    device const float* co = Coeffs + ulong(m) * 32ul;
    float h0 = hin[d];
    float h1 = hin[stride + d];
    float h2 = hin[2ul * stride + d];
    float h3 = hin[3ul * stride + d];
    float sub = SubOut[ulong(m) * stride + d];
    for (uint j = 0u; j < 4u; ++j) {
        float acc = co[8u + j] * h0
                  + co[12u + j] * h1
                  + co[16u + j] * h2
                  + co[20u + j] * h3
                  + co[4u + j] * sub;
        hout[ulong(j) * stride + d] = ds41_bf16_round(acc);
    }
}

// Grid: `(n_heads, M, 1)`, TG: `(32, 1, 1)`.
kernel void tv_ds41_v_rope_heads_inplace(
    device float* Q [[buffer(0)]],
    device const float2* SinCos [[buffer(1)]],
    constant Ds41BatchRopeParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_heads || m >= p.m_tokens) {
        return;
    }
    device const float2* sc_m = SinCos + ulong(m) * ulong(p.half_rd);
    uint rd = p.half_rd * 2u;
    ulong base = ulong(m) * ulong(p.q_stride) + ulong(h) * ulong(p.head_dim) + ulong(p.head_dim - rd);
    for (uint i = lane; i < p.half_rd; i += 32u) {
        float2 sc = sc_m[i];
        float x0 = Q[base + 2ul * ulong(i)];
        float x1 = Q[base + 2ul * ulong(i) + 1ul];
        Q[base + 2ul * ulong(i)] = ds41_bf16_round(x0 * sc.y - x1 * sc.x);
        Q[base + 2ul * ulong(i) + 1ul] = ds41_bf16_round(x0 * sc.x + x1 * sc.y);
    }
}

// Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`. Writes `NewKv[m * head_dim..]` WITHOUT clobbering `WindowKv`.
kernel void tv_ds41_v_kv_norm_rope_aq_batch(
    device const float* KvRaw [[buffer(0)]],
    device const float* KvNorm [[buffer(1)]],
    device const float2* SinCos [[buffer(2)]],
    device float* NewKv [[buffer(3)]],
    constant Ds41BatchKvWriteParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    threadgroup float kv_buf[512];
    device const float* raw = KvRaw + ulong(m) * ulong(p.head_dim);
    float local_sq = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 256u) {
        float v = raw[i];
        local_sq = fma(v, v, local_sq);
    }
    float sg = simd_sum(local_sq);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float lv = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(lv);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < p.head_dim; i += 256u) {
        kv_buf[i] = ds41_bf16_round(raw[i] * inv * KvNorm[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float2* sc_m = SinCos + ulong(m) * ulong(p.half_rd);
    uint rd = p.half_rd * 2u;
    uint tail_start = p.head_dim - rd;
    if (tid < p.half_rd) {
        float2 sc = sc_m[tid];
        float x0 = kv_buf[tail_start + 2u * tid];
        float x1 = kv_buf[tail_start + 2u * tid + 1u];
        kv_buf[tail_start + 2u * tid] = ds41_bf16_round(x0 * sc.y - x1 * sc.x);
        kv_buf[tail_start + 2u * tid + 1u] = ds41_bf16_round(x0 * sc.x + x1 * sc.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_blocks = (p.head_dim + 31u) >> 5u;
    device float* dst = NewKv + ulong(m) * ulong(p.head_dim);
    for (uint blk = simd_gid; blk < n_blocks; blk += 8u) {
        uint idx = blk * 32u + simd_lane;
        bool valid = idx < p.head_dim;
        float val = valid ? kv_buf[idx] : 0.0f;
        float q = ds41_simd32_act_quant_fp8_ue8m0(val, valid);
        if (valid) {
            dst[idx] = q;
        }
    }
}

// Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`. Commits `NewKv[0..M]` into `WindowKv[(start_pos + m) % win]`.
kernel void tv_ds41_v_kv_commit_ring(
    device const float* NewKv [[buffer(0)]],
    device float* WindowKv [[buffer(1)]],
    constant Ds41BatchKvCommitParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    uint slot = (p.start_pos + m) % p.win_size;
    device const float* src = NewKv + ulong(m) * ulong(p.head_dim);
    device float* dst = WindowKv + ulong(slot) * ulong(p.head_dim);
    for (uint i = tid; i < p.head_dim; i += 256u) {
        dst[i] = src[i];
    }
}

// Zero-barrier causal 64-head batched `M = 1..8` Sparse Attention (100% ring-wraparound exact to 1M!).
// Grid: `(n_heads, M, 1)`, TG: `(32, 1, 1)`.
kernel void tv_ds41_v_sparse_attn_64h(
    device const float* Q [[buffer(0)]],
    device const float* WindowKv [[buffer(1)]],
    device const float* NewKv [[buffer(2)]],
    device const uchar* CompPacked [[buffer(3)]],
    device const uchar* CompScales [[buffer(4)]],
    device const int* CompIdxs [[buffer(5)]],
    device const float* AttnSink [[buffer(6)]],
    device const float2* SinCos [[buffer(7)]],
    device float* OFlat [[buffer(8)]],
    constant Ds41BatchSparseAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_heads || m >= p.m_tokens) {
        return;
    }
    uint hd = p.head_dim;
    uint pos_m = p.start_pos + m;
    uint lo_pos = (p.bidir_mode != 0u)
        ? ((p.start_pos > p.win_size) ? (p.start_pos - p.win_size) : 0u)
        : ((pos_m + 1u > p.win_size) ? (pos_m + 1u - p.win_size) : 0u);
    uint new_kv_end = (p.bidir_mode != 0u) ? p.m_tokens : (m + 1u);
    ulong q_stride = ulong(p.n_heads) * ulong(hd);
    device const float2* sc_m = SinCos + ulong(m) * ulong(p.half_rd);
    device const int* comp_m = CompIdxs + ulong(m) * ulong(p.comp_stride);

    if (hd == 512u && p.half_rd == 32u) {
        device const float4* q4 = reinterpret_cast<device const float4*>(
            Q + ulong(m) * q_stride + ulong(h) * 512ul);
        float4 q0 = q4[lane];
        float4 q1 = q4[32u + lane];
        float4 q2 = q4[64u + lane];
        float4 q3 = q4[96u + lane];
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        float max_s = -1e30f;
        float sum_exp = 0.0f;

        // 1. Committed sliding-window positions `[lo_pos .. start_pos)` in `WindowKv[pos % win]`.
        for (uint pos = lo_pos; pos < p.start_pos; ++pos) {
            uint slot = pos % p.win_size;
            device const float4* kv4 = reinterpret_cast<device const float4*>(
                WindowKv + ulong(slot) * 512ul);
            float4 k0 = kv4[lane];
            float4 k1 = kv4[32u + lane];
            float4 k2 = kv4[64u + lane];
            float4 k3 = kv4[96u + lane];
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * p.scale;
            float new_max = max(max_s, score);
            float alpha = exp(max_s - new_max);
            float w = exp(score - new_max);
            a0 = fma(a0, alpha, w * k0);
            a1 = fma(a1, alpha, w * k1);
            a2 = fma(a2, alpha, w * k2);
            a3 = fma(a3, alpha, w * k3);
            sum_exp = fma(sum_exp, alpha, w);
            max_s = new_max;
        }

        // 2. Causal prefix `[0 ..= m]` or full bidirectional draft block `[0 .. m_tokens)` in `NewKv`.
        for (uint k_m = 0u; k_m < new_kv_end; ++k_m) {
            device const float4* kv4 = reinterpret_cast<device const float4*>(
                NewKv + ulong(k_m) * 512ul);
            float4 k0 = kv4[lane];
            float4 k1 = kv4[32u + lane];
            float4 k2 = kv4[64u + lane];
            float4 k3 = kv4[96u + lane];
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * p.scale;
            float new_max = max(max_s, score);
            float alpha = exp(max_s - new_max);
            float w = exp(score - new_max);
            a0 = fma(a0, alpha, w * k0);
            a1 = fma(a1, alpha, w * k1);
            a2 = fma(a2, alpha, w * k2);
            a3 = fma(a3, alpha, w * k3);
            sum_exp = fma(sum_exp, alpha, w);
            max_s = new_max;
        }

        // 3. Sparse selected 1M compressed KV slots (`FP4 E2M1 + E4M3(G=16)`).
        uint sc_sub = lane >> 2u;
        for (uint ci = 0u; ci < p.n_comp; ++ci) {
            int raw_idx = comp_m[ci];
            int slot = raw_idx - p.comp_offset;
            if (slot < 0 || uint(slot) >= p.comp_len) {
                continue;
            }
            device const uchar2* cp2 = reinterpret_cast<device const uchar2*>(
                CompPacked + ulong(slot) * 256ul);
            device const uchar* cs = CompScales + ulong(slot) * 32ul;

            float s0 = ds41_fp8_e4m3_to_f32(cs[sc_sub]);
            uchar2 b0 = cp2[lane];
            float4 k0 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b0.x & 0xFu] * s0),
                ds41_bf16_round(DS41_FP4_LUT[(b0.x >> 4u) & 0xFu] * s0),
                ds41_bf16_round(DS41_FP4_LUT[b0.y & 0xFu] * s0),
                ds41_bf16_round(DS41_FP4_LUT[(b0.y >> 4u) & 0xFu] * s0));

            float s1 = ds41_fp8_e4m3_to_f32(cs[8u + sc_sub]);
            uchar2 b1 = cp2[32u + lane];
            float4 k1 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b1.x & 0xFu] * s1),
                ds41_bf16_round(DS41_FP4_LUT[(b1.x >> 4u) & 0xFu] * s1),
                ds41_bf16_round(DS41_FP4_LUT[b1.y & 0xFu] * s1),
                ds41_bf16_round(DS41_FP4_LUT[(b1.y >> 4u) & 0xFu] * s1));

            float s2 = ds41_fp8_e4m3_to_f32(cs[16u + sc_sub]);
            uchar2 b2 = cp2[64u + lane];
            float4 k2 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b2.x & 0xFu] * s2),
                ds41_bf16_round(DS41_FP4_LUT[(b2.x >> 4u) & 0xFu] * s2),
                ds41_bf16_round(DS41_FP4_LUT[b2.y & 0xFu] * s2),
                ds41_bf16_round(DS41_FP4_LUT[(b2.y >> 4u) & 0xFu] * s2));

            float s3 = ds41_fp8_e4m3_to_f32(cs[24u + sc_sub]);
            uchar2 b3 = cp2[96u + lane];
            float4 k3 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b3.x & 0xFu] * s3),
                ds41_bf16_round(DS41_FP4_LUT[(b3.x >> 4u) & 0xFu] * s3),
                ds41_bf16_round(DS41_FP4_LUT[b3.y & 0xFu] * s3),
                ds41_bf16_round(DS41_FP4_LUT[(b3.y >> 4u) & 0xFu] * s3));

            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * p.scale;
            float new_max = max(max_s, score);
            float alpha = exp(max_s - new_max);
            float w = exp(score - new_max);
            a0 = fma(a0, alpha, w * k0);
            a1 = fma(a1, alpha, w * k1);
            a2 = fma(a2, alpha, w * k2);
            a3 = fma(a3, alpha, w * k3);
            sum_exp = fma(sum_exp, alpha, w);
            max_s = new_max;
        }

        sum_exp += exp(AttnSink[h] - max_s);
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        a0 = float4(ds41_bf16_round(a0.x * inv_sum), ds41_bf16_round(a0.y * inv_sum),
                    ds41_bf16_round(a0.z * inv_sum), ds41_bf16_round(a0.w * inv_sum));
        a1 = float4(ds41_bf16_round(a1.x * inv_sum), ds41_bf16_round(a1.y * inv_sum),
                    ds41_bf16_round(a1.z * inv_sum), ds41_bf16_round(a1.w * inv_sum));
        a2 = float4(ds41_bf16_round(a2.x * inv_sum), ds41_bf16_round(a2.y * inv_sum),
                    ds41_bf16_round(a2.z * inv_sum), ds41_bf16_round(a2.w * inv_sum));
        a3 = float4(ds41_bf16_round(a3.x * inv_sum), ds41_bf16_round(a3.y * inv_sum),
                    ds41_bf16_round(a3.z * inv_sum), ds41_bf16_round(a3.w * inv_sum));

        if (lane >= 16u) {
            uint r0 = (lane - 16u) * 2u;
            float2 sc0 = sc_m[r0];
            float2 sc1 = sc_m[r0 + 1u];
            a3 = float4(
                ds41_bf16_round(a3.x * sc0.y + a3.y * sc0.x),
                ds41_bf16_round(-a3.x * sc0.x + a3.y * sc0.y),
                ds41_bf16_round(a3.z * sc1.y + a3.w * sc1.x),
                ds41_bf16_round(-a3.z * sc1.x + a3.w * sc1.y));
        }

        device float4* o4 = reinterpret_cast<device float4*>(
            OFlat + ulong(m) * q_stride + ulong(h) * 512ul);
        o4[lane] = a0;
        o4[32u + lane] = a1;
        o4[64u + lane] = a2;
        o4[96u + lane] = a3;
        return;
    }

    // General fallback for non-512 `head_dim <= 512`.
    threadgroup float o_smem[512];
    device const float* q_h = Q + ulong(m) * q_stride + ulong(h) * ulong(hd);
    float qv[16], av[16];
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        qv[j] = (d < hd) ? q_h[d] : 0.0f;
        av[j] = 0.0f;
    }
    float max_s = -1e30f;
    float sum_exp = 0.0f;
    for (uint pos = lo_pos; pos < p.start_pos; ++pos) {
        device const float* kv = WindowKv + ulong(pos % p.win_size) * ulong(hd);
        float kv_l[16], partial = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uint d = j * 32u + lane;
            float k = (d < hd) ? kv[d] : 0.0f;
            kv_l[j] = k;
            partial = fma(qv[j], k, partial);
        }
        float score = simd_sum(partial) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        for (uint j = 0u; j < 16u; ++j) { av[j] = fma(av[j], alpha, w * kv_l[j]); }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    for (uint k_m = 0u; k_m < new_kv_end; ++k_m) {
        device const float* kv = NewKv + ulong(k_m) * ulong(hd);
        float kv_l[16], partial = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uint d = j * 32u + lane;
            float k = (d < hd) ? kv[d] : 0.0f;
            kv_l[j] = k;
            partial = fma(qv[j], k, partial);
        }
        float score = simd_sum(partial) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        for (uint j = 0u; j < 16u; ++j) { av[j] = fma(av[j], alpha, w * kv_l[j]); }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    uint packed_row = hd >> 1u;
    uint scale_row = (hd + 15u) >> 4u;
    for (uint ci = 0u; ci < p.n_comp; ++ci) {
        int raw_idx = comp_m[ci];
        int slot = raw_idx - p.comp_offset;
        if (slot < 0 || uint(slot) >= p.comp_len) { continue; }
        device const uchar* cp = CompPacked + ulong(slot) * ulong(packed_row);
        device const uchar* cs = CompScales + ulong(slot) * ulong(scale_row);
        float kv_l[16], partial = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uint d = j * 32u + lane;
            float k = 0.0f;
            if (d < hd) {
                float sc = ds41_fp8_e4m3_to_f32(cs[d >> 4u]);
                uchar pb = cp[d >> 1u];
                uint nib = ((d & 1u) == 0u) ? (pb & 0xFu) : ((pb >> 4u) & 0xFu);
                k = ds41_bf16_round(DS41_FP4_LUT[nib] * sc);
            }
            kv_l[j] = k;
            partial = fma(qv[j], k, partial);
        }
        float score = simd_sum(partial) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        for (uint j = 0u; j < 16u; ++j) { av[j] = fma(av[j], alpha, w * kv_l[j]); }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    sum_exp += exp(AttnSink[h] - max_s);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        if (d < hd) { o_smem[d] = ds41_bf16_round(av[j] * inv_sum); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rd = p.half_rd * 2u;
    uint tail_start = hd - rd;
    for (uint i = lane; i < p.half_rd; i += 32u) {
        float2 sc = sc_m[i];
        float x0 = o_smem[tail_start + 2u * i];
        float x1 = o_smem[tail_start + 2u * i + 1u];
        o_smem[tail_start + 2u * i] = ds41_bf16_round(x0 * sc.y + x1 * sc.x);
        o_smem[tail_start + 2u * i + 1u] = ds41_bf16_round(-x0 * sc.x + x1 * sc.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o_dst = OFlat + ulong(m) * q_stride + ulong(h) * ulong(hd);
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        if (d < hd) { o_dst[d] = o_smem[d]; }
    }
}

// Fused Batched Router Top-K + Multi-Token GPU Expert Deduplication Planner (`M = 1..8`, `n <= 512`).
// Grid: `(1, 1, 1)`, TG: `(32, 8, 1)` (1 SIMD group per token `m`).
kernel void tv_ds41_v_gate_topk_dedup(
    device const float* RawScores [[buffer(0)]],
    device const float* GateBias [[buffer(1)]],
    device uint* UniqueCount [[buffer(2)]],
    device uint* UniqueExpId [[buffer(3)]],
    device uint* UniqueMask [[buffer(4)]],
    device float* UniqueWeight [[buffer(5)]],
    constant Ds41BatchGateDedupParams& p [[buffer(6)]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint m = tptg.y;
    uint tid = m * 32u + lane;

    threadgroup float scores[8][512];
    threadgroup uint picked[8][16];
    threadgroup float pweights[8][16];
    threadgroup uint exp_map[512];

    for (uint e = tid; e < 512u; e += 256u) {
        exp_map[e] = 0u;
    }

    uint n = min(p.n_experts, 512u);
    uint k = min(p.top_k, min(n, 16u));

    if (m < p.m_tokens) {
        device const float* raw_m = RawScores + ulong(m) * ulong(p.n_experts);
        float local_max = -INFINITY;
        for (uint i = lane; i < n; i += 32u) {
            float v = raw_m[i] * p.inv_temp;
            float sc;
            if (p.scoring_mode == 1u) {
                sc = 1.0f / (1.0f + exp(-v));
            } else {
                float sp = (v > 20.0f) ? v : ((v < -20.0f) ? exp(v) : log(1.0f + exp(v)));
                sc = sqrt(sp);
            }
            scores[m][i] = sc;
            local_max = max(local_max, sc);
        }
        if (p.scoring_mode == 2u) {
            float g_max = simd_max(local_max);
            float l_sum = 0.0f;
            for (uint i = lane; i < n; i += 32u) {
                float e = exp(scores[m][i] - g_max);
                scores[m][i] = e;
                l_sum += e;
            }
            float inv_s = 1.0f / simd_sum(l_sum);
            for (uint i = lane; i < n; i += 32u) {
                scores[m][i] *= inv_s;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float w_sum = 0.0f;
        for (uint r = 0u; r < k; ++r) {
            uint best_i = 0xFFFFFFFFu;
            float best_b = -INFINITY;
            for (uint i = lane; i < n; i += 32u) {
                bool used = false;
                for (uint pi = 0u; pi < r; ++pi) {
                    if (picked[m][pi] == i) {
                        used = true;
                        break;
                    }
                }
                if (used) {
                    continue;
                }
                float bv = scores[m][i] + GateBias[i];
                if (bv > best_b || (bv == best_b && i < best_i)) {
                    best_b = bv;
                    best_i = i;
                }
            }
            float g_max = simd_max(best_b);
            uint cand = (best_b == g_max) ? best_i : 0xFFFFFFFFu;
            uint win_i = simd_min(cand);
            if (lane == 0u) {
                picked[m][r] = win_i;
                float ws = scores[m][win_i];
                pweights[m][r] = ws;
                w_sum += ws;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float denom = (p.norm_topk_prob != 0u && k > 1u) ? (w_sum + 1e-20f) : 1.0f;
            for (uint r = 0u; r < k; ++r) {
                pweights[m][r] = (pweights[m][r] / denom) * p.routed_scaling;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint u_cnt = 0u;
        for (uint bm = 0u; bm < p.m_tokens; ++bm) {
            for (uint r = 0u; r < k; ++r) {
                uint eid = picked[bm][r];
                float wt = pweights[bm][r];
                uint u_idx = exp_map[eid];
                if (u_idx == 0u) {
                    uint u = u_cnt;
                    exp_map[eid] = u + 1u;
                    UniqueExpId[u] = eid;
                    UniqueMask[u] = (1u << bm);
                    for (uint j = 0u; j < 8u; ++j) {
                        UniqueWeight[u * 8u + j] = 0.0f;
                    }
                    UniqueWeight[u * 8u + bm] = wt;
                    u_cnt += 1u;
                } else {
                    uint u = u_idx - 1u;
                    UniqueMask[u] |= (1u << bm);
                    UniqueWeight[u * 8u + bm] = wt;
                }
            }
        }
        UniqueCount[0] = u_cnt;
    }
}

// Masked batched SwiGLU + optional FP8 UE8M0 act_quant: Grid `(ceil(len/32), M, 1)`, TG `(32, 1, 1)`.
kernel void tv_ds41_v_swiglu_actquant_masked(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ds41BatchSwiGluParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    if ((p.token_mask & (1u << m)) == 0u) {
        return;
    }
    uint idx = tgid.x * 32u + lane;
    bool valid = idx < p.len;
    float v = 0.0f;
    if (valid) {
        ulong off = ulong(m) * ulong(p.stride) + ulong(idx);
        float g = Gate[off];
        float u = Up[off];
        if (p.limit > 0.0f) {
            u = clamp(u, -p.limit, p.limit);
            g = min(g, p.limit);
        }
        float silu = g / (1.0f + exp(-g));
        v = ds41_bf16_round(silu * u * p.route_weights[m]);
    }
    float out_v = (p.do_act_quant != 0u) ? ds41_simd32_act_quant_fp8_ue8m0(v, valid) : v;
    if (valid) {
        Out[ulong(m) * ulong(p.stride) + ulong(idx)] = out_v;
    }
}

// Deduplicated batched MoE accumulate (`SharedOut[m]` + all unique experts matching `m`):
// Grid `(ceil(dim/256), M, 1)`, TG `(256, 1, 1)`.
// `ExpertOuts` layout: `[(n_unique + 1) * 8 * dim]` (`slot = n_unique` is shared expert!).
kernel void tv_ds41_v_moe_accum_dedup_bf16(
    device const float* ExpertOuts [[buffer(0)]],
    device const uint* UniqueMasks [[buffer(1)]],
    device float* MoeY [[buffer(2)]],
    constant Ds41BatchMoeAccumParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint d = tgid.x * 256u + tid;
    if (m >= p.m_tokens || d >= p.dim) {
        return;
    }
    ulong slot_stride = 8ul * ulong(p.dim);
    ulong tok_off = ulong(m) * ulong(p.dim) + ulong(d);
    float acc = 0.0f;
    uint bit = 1u << m;
    for (uint u = 0u; u < p.n_unique; ++u) {
        if ((UniqueMasks[u] & bit) != 0u) {
            acc += ExpertOuts[ulong(u) * slot_stride + tok_off];
        }
    }
    float shared_v = ExpertOuts[ulong(p.n_unique) * slot_stride + tok_off];
    MoeY[tok_off] = ds41_bf16_round(acc + shared_v);
}
"#;
