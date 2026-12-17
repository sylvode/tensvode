//! Apple8..Apple10 / Metal 4 matrix-core prefill kernels for `inkling2_loop`:
//! - Dense batched `Q8_0` and `FP16` GEMMs (`BM=64, BN=64, BK=32`, 4 SGs / 128 threads, 8-9 KB TG SRAM)
//! - Compact-tile `NVFP4` & `Q5_K` MoE Gate+Up + SITU (`BM=64, BN=32, BK=32`, 4 SGs, 8.5-10.5 KB TG SRAM)
//! - Compact-tile `NVFP4` & `Q8_0` MoE Down (`BM=64, BN=64, BK=32`, 4 SGs, 8.5-9.5 KB TG SRAM)
//! - Register-resident FlashAttention-2 GQA (`BQ=32, BKV=32`, hardware `exp2`, block-skip RelBias)
//!
//! When compiled on Apple M5+ / macOS 26+ with `TV_USE_METAL4_NAX=1`, all 6 dense and MoE GEMM
//! kernels execute directly on Apple M5 per-core Neural Accelerators via `mpp::tensor_ops::matmul2d`
//! with direct cooperative-tensor register epilogues (zero `tg_c` SRAM, ~40 TFLOPS).
//! On M1..M4 (Apple7..Apple9), the same entry points execute 4x4-accumulator `simdgroup_half8x8`
//! matrix-core tiles with zero `float`/`half` TBAA aliasing.

#![allow(dead_code)]

pub(crate) const MSL_INKLING2_PREFILL_MM_BODY: &str = r#"
// =============================================================================
// Matrix-Core (simdgroup_half8x8 & Metal 4 NAX mpp::tensor_ops) Prefill Kernels
// =============================================================================

#ifdef TV_USE_METAL4_NAX
using namespace mpp::tensor_ops;
#endif

struct Ink2PFlashAttnParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint cache_len;
    uint start_pos;
    uint window_limit;
    uint batch_m;
    float qk_scale;
    uint _pad0;
    uint _pad1;
};

#ifndef TV_USE_METAL4_NAX
#define INK2P_SG64X64_MMA_STEP(ACC, TG_X, TG_W) \
    for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) { \
        simdgroup_half8x8 a[4]; \
        simdgroup_load(a[0], &(TG_X)[(m0 + 0u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[1], &(TG_X)[(m0 + 8u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[2], &(TG_X)[(m0 + 16u) * 32u + k_sub], 32ul); \
        simdgroup_load(a[3], &(TG_X)[(m0 + 24u) * 32u + k_sub], 32ul); \
        for (uint nj = 0u; nj < 4u; ++nj) { \
            simdgroup_half8x8 bj; \
            simdgroup_load(bj, &(TG_W)[(n0 + nj * 8u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
            simdgroup_multiply_accumulate((ACC)[0][nj], a[0], bj, (ACC)[0][nj]); \
            simdgroup_multiply_accumulate((ACC)[1][nj], a[1], bj, (ACC)[1][nj]); \
            simdgroup_multiply_accumulate((ACC)[2][nj], a[2], bj, (ACC)[2][nj]); \
            simdgroup_multiply_accumulate((ACC)[3][nj], a[3], bj, (ACC)[3][nj]); \
        } \
    }

#define INK2P_SG64X32_GU_MMA_STEP(GACC, UACC, TG_X, TG_WG, TG_WU) \
    for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) { \
        simdgroup_half8x8 a[4], bg0, bg1, bu0, bu1; \
        simdgroup_load(a[0], &(TG_X)[(m0 + 0u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[1], &(TG_X)[(m0 + 8u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[2], &(TG_X)[(m0 + 16u) * 32u + k_sub], 32ul); \
        simdgroup_load(a[3], &(TG_X)[(m0 + 24u) * 32u + k_sub], 32ul); \
        simdgroup_load(bg0, &(TG_WG)[(n0 + 0u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
        simdgroup_load(bg1, &(TG_WG)[(n0 + 8u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
        simdgroup_load(bu0, &(TG_WU)[(n0 + 0u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
        simdgroup_load(bu1, &(TG_WU)[(n0 + 8u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
        for (uint mi = 0u; mi < 4u; ++mi) { \
            simdgroup_multiply_accumulate((GACC)[mi][0], a[mi], bg0, (GACC)[mi][0]); \
            simdgroup_multiply_accumulate((GACC)[mi][1], a[mi], bg1, (GACC)[mi][1]); \
            simdgroup_multiply_accumulate((UACC)[mi][0], a[mi], bu0, (UACC)[mi][0]); \
            simdgroup_multiply_accumulate((UACC)[mi][1], a[mi], bu1, (UACC)[mi][1]); \
        } \
    }
#endif

// Helper: 128 threads load X[64 x 32] (float -> half) into tg_x[64 * 32].
inline void tv_ink2p_load_dense_x64x32_h(
    device const float* X,
    ulong xs,
    ulong xoff,
    uint m_base,
    uint batch_m,
    uint k_base,
    uint in_dim,
    bool exact_k,
    uint tid,
    threadgroup half* tg_x)
{
    uint xm = tid >> 3u;
    uint xk = (tid & 7u) * 4u;
    uint gk = k_base + xk;
    for (uint rm = 0u; rm < 64u; rm += 16u) {
        uint m = m_base + rm + xm;
        uint dst_i = (rm + xm) * 32u + xk;
        if (m < batch_m && (exact_k || gk + 4u <= in_dim)) {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst_i) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(m) * xs + xoff + ulong(gk)));
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[dst_i + j] = (m < batch_m && (gk + j < in_dim))
                    ? half(X[ulong(m) * xs + xoff + ulong(gk + j)])
                    : half(0.0h);
            }
        }
    }
}

// 13) Batched 64x64x32 Q8_0 GEMM (4 SGs / 128 threads, 8-9 KB TG SRAM, M5 NAX + Apple8..9 SG-MM).
// Grid: (ceil(out_dim/64), ceil(batch_m/64), 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_gemm64_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 64u;
    uint m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32];
    threadgroup half tg_w[64 * 32];

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 32u;
    threadgroup float tg_ep[4 * 64];
    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 4u; ++nj) { acc[mi][nj] = simdgroup_float8x8(0.0f); }
    }
#endif

    uint rn = tid >> 3u;
    uint k0 = (tid & 7u) * 4u;
    ulong xs = ulong(p.x_tok_stride);
    ulong xoff = ulong(p.x_off);
    bool exact_k = (p.in_dim == p.blocks * 32u);

    for (uint b = 0u; b < p.blocks; ++b) {
        uint k_base = b * 32u;
        tv_ink2p_load_dense_x64x32_h(X, xs, xoff, m_base, p.batch_m, k_base, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint row_loc = ro + rn;
            uint n_row = n_base + row_loc;
            if (n_row < p.out_dim) {
                device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks) + ulong(b)) * 34ul;
                float d = float(*(device const half*)blk);
                if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                    char4 q4 = char4(*reinterpret_cast<device const packed_char4*>(blk + 2u + k0));
                    *reinterpret_cast<threadgroup half4*>(tg_w + row_loc * 32u + k0) = half4(float4(q4) * d);
                } else {
                    device const char* qs = (device const char*)(blk + 2u);
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_w[row_loc * 32u + k0 + j] = (gk < p.in_dim) ? half(d * float(qs[k0 + j])) : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + row_loc * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
        op.run(tX, tW, cT);
#else
        INK2P_SG64X64_MMA_STEP(acc, tg_x, tg_w);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint n = n_base + uint(idx[0]);
            uint m = m_base + uint(idx[1]);
            if (m < p.batch_m && n < p.out_dim) {
                Out[ulong(m) * ulong(p.out_tok_stride) + ulong(p.out_off + n)] = cT[i];
            }
        }
    }
#else
    threadgroup float* ep = &tg_ep[sg * 64u];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 4u; ++nj) {
            simdgroup_store(acc[mi][nj], ep, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint m = m_base + m0 + mi * 8u + (idx >> 3u);
                uint n = n_base + n0 + nj * 8u + (idx & 7u);
                if (m < p.batch_m && n < p.out_dim) {
                    Out[ulong(m) * ulong(p.out_tok_stride) + ulong(p.out_off + n)] = ep[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

// 14) Batched 64x64x32 FP16 GEMM (4 SGs / 128 threads, 8-9 KB TG SRAM, M5 NAX + Apple8..9 SG-MM).
// Grid: (ceil(out_dim/64), ceil(batch_m/64), 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_gemm64_f16(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 64u;
    uint m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32];
    threadgroup half tg_w[64 * 32];

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 32u;
    threadgroup float tg_ep[4 * 64];
    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 4u; ++nj) { acc[mi][nj] = simdgroup_float8x8(0.0f); }
    }
#endif

    uint rn = tid >> 3u;
    uint k0 = (tid & 7u) * 4u;
    uint n_blocks = (p.in_dim + 31u) >> 5u;
    ulong xs = ulong(p.x_tok_stride);
    ulong xoff = ulong(p.x_off);
    bool exact_k = (p.in_dim == n_blocks * 32u);

    for (uint b = 0u; b < n_blocks; ++b) {
        uint k_base = b * 32u;
        tv_ink2p_load_dense_x64x32_h(X, xs, xoff, m_base, p.batch_m, k_base, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint row_loc = ro + rn;
            uint n_row = n_base + row_loc;
            if (n_row < p.out_dim) {
                ulong row_off = ulong(n_row) * ulong(p.in_dim) + ulong(k_base);
                if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                    *reinterpret_cast<threadgroup half4*>(tg_w + row_loc * 32u + k0) =
                        *reinterpret_cast<device const half4*>(W + row_off + k0);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_w[row_loc * 32u + k0 + j] = (gk < p.in_dim) ? W[row_off + k0 + j] : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + row_loc * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
        op.run(tX, tW, cT);
#else
        INK2P_SG64X64_MMA_STEP(acc, tg_x, tg_w);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint n = n_base + uint(idx[0]);
            uint m = m_base + uint(idx[1]);
            if (m < p.batch_m && n < p.out_dim) {
                Out[ulong(m) * ulong(p.out_tok_stride) + ulong(p.out_off + n)] = cT[i];
            }
        }
    }
#else
    threadgroup float* ep = &tg_ep[sg * 64u];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 4u; ++nj) {
            simdgroup_store(acc[mi][nj], ep, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint m = m_base + m0 + mi * 8u + (idx >> 3u);
                uint n = n_base + n0 + nj * 8u + (idx & 7u);
                if (m < p.batch_m && n < p.out_dim) {
                    Out[ulong(m) * ulong(p.out_tok_stride) + ulong(p.out_off + n)] = ep[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

// Helper: 128 threads gather FP16 X[64 x 32] via tg_row_idx[64] directly as half4 into tg_x[64 * 32].
inline void tv_ink2p_gather_x64x32_half(
    device const half* X,
    threadgroup const uint* tg_row_idx,
    uint rem,
    uint in_dim,
    uint k_base,
    bool exact_k,
    uint tid,
    threadgroup half* tg_x)
{
    uint xm = tid >> 3u;
    uint xk = (tid & 7u) * 4u;
    uint gk = k_base + xk;
    for (uint rm = 0u; rm < 64u; rm += 16u) {
        uint m = rm + xm;
        uint dst_i = m * 32u + xk;
        if (m < rem && (exact_k || gk + 4u <= in_dim)) {
            ulong row_off = ulong(tg_row_idx[m]) * ulong(in_dim);
            *reinterpret_cast<threadgroup half4*>(tg_x + dst_i) =
                *reinterpret_cast<device const half4*>(X + row_off + ulong(gk));
        } else if (m < rem) {
            ulong row_off = ulong(tg_row_idx[m]) * ulong(in_dim);
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[dst_i + j] = (gk + j < in_dim) ? X[row_off + ulong(gk + j)] : half(0.0h);
            }
        } else {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst_i) = half4(0.0h);
        }
    }
}

// Helper: 128 threads gather X[64 x 32] via tg_row_idx[64] into half tg_x[64 * 32].
inline void tv_ink2p_gather_x64x32_h(
    device const float* X,
    threadgroup const uint* tg_row_idx,
    uint rem,
    uint in_dim,
    uint k_base,
    bool exact_k,
    uint tid,
    threadgroup half* tg_x)
{
    uint xm = tid >> 3u;
    uint xk = (tid & 7u) * 4u;
    uint gk = k_base + xk;
    for (uint rm = 0u; rm < 64u; rm += 16u) {
        uint m = rm + xm;
        uint dst_i = m * 32u + xk;
        if (m < rem && (exact_k || gk + 4u <= in_dim)) {
            ulong row_off = ulong(tg_row_idx[m]) * ulong(in_dim);
            *reinterpret_cast<threadgroup half4*>(tg_x + dst_i) =
                half4(*reinterpret_cast<device const float4*>(X + row_off + ulong(gk)));
        } else if (m < rem) {
            ulong row_off = ulong(tg_row_idx[m]) * ulong(in_dim);
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[dst_i + j] = (gk + j < in_dim) ? half(X[row_off + ulong(gk + j)]) : half(0.0h);
            }
        } else {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst_i) = half4(0.0h);
        }
    }
}

// Helper: 1 thread decodes 1 NVFP4 uint32 word (8 nibbles -> 2 half4s) into tg_w[row * 32 + col].
// sub_k in {0, 1} selects k = b*64 + [0..31] or [32..63].
// For 32x32 tile: call with sub_tid in 0..63 (wn = sub_tid >> 2 -> 0..15? No: 32*4 = 128 words!).
// Wait: 32 rows x 32 cols = 1024 nibbles = 128 uint32 words; 64 rows x 32 cols = 256 uint32 words!
inline void tv_ink2p_load_nvfp4_word_32(
    device const uchar* mat_base,
    uint n_base,
    uint out_dim,
    uint in_dim,
    ulong row_bytes,
    uint b,
    uint sub_k,
    uint wn,
    uint wchunk,
    threadgroup half* tg_w)
{
    uint sub_rel = wchunk >> 1u;
    uint word = wchunk & 1u;
    uint sub = sub_k * 2u + sub_rel;
    uint row = n_base + wn;
    uint dst_lo = wn * 32u + sub_rel * 16u + word * 4u;
    uint dst_hi = dst_lo + 8u;
    uint k_lo = b * 64u + sub * 16u + word * 4u;
    if (row < out_dim) {
        device const uchar* blk = mat_base + ulong(row) * row_bytes + ulong(b) * 36ul;
        float sc = tv_decode_ue4m3(blk[sub]);
        uint q = reinterpret_cast<device const uint*>(blk + 4u + (sub << 3u))[word];
        float4 wlo, whi;
        tv_decode_fp4x8(q, wlo, whi);
        half4 hlo = half4(wlo * sc);
        half4 hhi = half4(whi * sc);
        if (k_lo + 12u <= in_dim) {
            *reinterpret_cast<threadgroup half4*>(tg_w + dst_lo) = hlo;
            *reinterpret_cast<threadgroup half4*>(tg_w + dst_hi) = hhi;
        } else {
            tg_w[dst_lo + 0u] = (k_lo + 0u < in_dim) ? hlo.x : half(0.0h);
            tg_w[dst_lo + 1u] = (k_lo + 1u < in_dim) ? hlo.y : half(0.0h);
            tg_w[dst_lo + 2u] = (k_lo + 2u < in_dim) ? hlo.z : half(0.0h);
            tg_w[dst_lo + 3u] = (k_lo + 3u < in_dim) ? hlo.w : half(0.0h);
            tg_w[dst_hi + 0u] = (k_lo + 8u < in_dim) ? hhi.x : half(0.0h);
            tg_w[dst_hi + 1u] = (k_lo + 9u < in_dim) ? hhi.y : half(0.0h);
            tg_w[dst_hi + 2u] = (k_lo + 10u < in_dim) ? hhi.z : half(0.0h);
            tg_w[dst_hi + 3u] = (k_lo + 11u < in_dim) ? hhi.w : half(0.0h);
        }
    } else {
        *reinterpret_cast<threadgroup half4*>(tg_w + dst_lo) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(tg_w + dst_hi) = half4(0.0h);
    }
}

// 15) Compact Work-Tile NVFP4 MoE Gate+Up + SITU (BM=64, BN=32, BK=32, 4 SGs, M5 NAX + SG-MM).
// Grid: (ceil(n_ff/32), max_tiles, 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_moe_gate_up_nvfp4_mm(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device half* HiddenOut [[buffer(7)]],
    constant Ink2PMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.n_ff) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 23u;
    uint off = (meta >> 7u) & 0xFFFFu;
    uint rem = meta & 0x7Fu;

    threadgroup half tg_x[64 * 32];
    threadgroup half tg_wg[32 * 32];
    threadgroup half tg_wu[32 * 32];
    threadgroup uint tg_tok[64];
    threadgroup uint tg_slot[64];

    uint e_base = eid * p.max_batch + off;
    if (tid < 64u) {
        tg_tok[tid] = (tid < rem) ? ExpTok[e_base + tid] : 0u;
        tg_slot[tid] = (tid < rem) ? ExpSlot[e_base + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* gate_base = Slab + ulong(eid) * exp_bytes;
    device const uchar* up_base = gate_base + ulong(p.n_ff) * row_bytes;

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64));
    auto tWg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wg, dextents<int, 2>(32, 32));
    auto tWu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wu, dextents<int, 2>(32, 32));
    auto gT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
    auto uT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) { gT[i] = 0.0f; uT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 16u;
    bool active_m = (m0 < rem);
    threadgroup float tg_ep[4 * 128];
    simdgroup_float8x8 g_acc[4][2], u_acc[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        g_acc[mi][0] = simdgroup_float8x8(0.0f); g_acc[mi][1] = simdgroup_float8x8(0.0f);
        u_acc[mi][0] = simdgroup_float8x8(0.0f); u_acc[mi][1] = simdgroup_float8x8(0.0f);
    }
#endif

    uint wn = tid >> 2u;
    uint wchunk = tid & 3u;
    bool exact_k = (p.in_dim == p.blocks * 64u);

    for (uint b = 0u; b < p.blocks; ++b) {
        for (uint sub_k = 0u; sub_k < 2u; ++sub_k) {
            uint k_base = b * 64u + sub_k * 32u;
            if (k_base >= p.in_dim) { break; }
            tv_ink2p_gather_x64x32_h(X, tg_tok, rem, p.in_dim, k_base, exact_k, tid, tg_x);
            tv_ink2p_load_nvfp4_word_32(gate_base, n_base, p.n_ff, p.in_dim, row_bytes, b, sub_k, wn, wchunk, tg_wg);
            tv_ink2p_load_nvfp4_word_32(up_base, n_base, p.n_ff, p.in_dim, row_bytes, b, sub_k, wn, wchunk, tg_wu);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
            op.run(tX, tWg, gT);
            op.run(tX, tWu, uT);
#else
            if (active_m) {
                INK2P_SG64X32_GU_MMA_STEP(g_acc, u_acc, tg_x, tg_wg, tg_wu);
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) {
            auto idx = gT.get_multidimensional_index(i);
            uint col = uint(idx[0]);
            uint m = uint(idx[1]);
            uint row = n_base + col;
            if (m < rem && row < p.n_ff) {
                float gg = gT[i] * exp_sc;
                float uu = uT[i] * exp_sc;
                float ga = p.situ_beta * tv_safe_tanh(gg / p.situ_beta) * tv_sigmoid(gg);
                float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu / p.situ_linear_beta)) : uu;
                HiddenOut[ulong(tg_tok[m] * p.top_k + tg_slot[m]) * ulong(p.n_ff) + ulong(row)] = half(ga * ua);
            }
        }
    }
#else
    if (active_m) {
        threadgroup float* ep_g = &tg_ep[sg * 128u];
        threadgroup float* ep_u = ep_g + 64u;
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (m0 + mi * 8u >= rem) { break; }
            for (uint nj = 0u; nj < 2u; ++nj) {
                simdgroup_store(g_acc[mi][nj], ep_g, 8ul);
                simdgroup_store(u_acc[mi][nj], ep_u, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint m = m0 + mi * 8u + (idx >> 3u);
                    uint row = n_base + n0 + nj * 8u + (idx & 7u);
                    if (m < rem && row < p.n_ff) {
                        float gg = ep_g[idx] * exp_sc;
                        float uu = ep_u[idx] * exp_sc;
                        float ga = p.situ_beta * tv_safe_tanh(gg / p.situ_beta) * tv_sigmoid(gg);
                        float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu / p.situ_linear_beta)) : uu;
                        HiddenOut[ulong(tg_tok[m] * p.top_k + tg_slot[m]) * ulong(p.n_ff) + ulong(row)] = half(ga * ua);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#endif
}

// Helper: 128 threads decode 32 rows x 32 Q5_K weights (sub_k=0: low nibbles, sub_k=1: high nibbles).
inline void tv_ink2p_load_q5k_w32x32_h(
    device const uchar* mat_base,
    uint n_base,
    uint out_dim,
    uint in_dim,
    ulong row_bytes,
    uint b,
    uint ch,
    uint sub_k,
    uint tid,
    threadgroup half* tg_w)
{
    uint wn = tid >> 2u;
    uint l0 = (tid & 3u) * 8u;
    uint row = n_base + wn;
    uint k_base = b * 256u + ch * 64u + sub_k * 32u;
    if (row < out_dim) {
        device const uchar* blk = mat_base + ulong(row) * row_bytes + ulong(b) * 176ul;
        float dg = float(*(device const half*)(blk));
        float dming = float(*(device const half*)(blk + 2u));
        uint slo, shi, mlo, mhi;
        tv_unpack_k4_scales(blk, slo, shi, mlo, mhi);
        uint sh = (ch & 1u) * 16u + sub_k * 8u;
        uint sw = (ch < 2u) ? slo : shi;
        uint mw = (ch < 2u) ? mlo : mhi;
        float d = dg * float((sw >> sh) & 0xFFu);
        float mn = dming * float((mw >> sh) & 0xFFu);
        uint hbit = 1u << (ch * 2u + sub_k);
        device const uchar* qs = blk + 48u + ch * 32u;
        for (uint u = 0u; u < 8u; ++u) {
            uint l = l0 + u;
            uchar qh = blk[16u + l];
            uchar q = qs[l];
            uint nib = (sub_k == 0u) ? (q & 0x0Fu) : (q >> 4u);
            float w = fma(d, float(nib + (((qh & hbit) != 0u) ? 16u : 0u)), -mn);
            tg_w[wn * 32u + l] = (k_base + l < in_dim) ? half(w) : half(0.0h);
        }
    } else {
        *reinterpret_cast<threadgroup half4*>(tg_w + wn * 32u + l0) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(tg_w + wn * 32u + l0 + 4u) = half4(0.0h);
    }
}

// 16) Compact Work-Tile Q5_K MoE Gate+Up + SITU (BM=64, BN=32, BK=32, 4 SGs, M5 NAX + SG-MM).
// Grid: (ceil(n_ff/32), max_tiles, 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_moe_gate_up_q5_k_mm(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device half* HiddenOut [[buffer(7)]],
    constant Ink2PMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.n_ff) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 23u;
    uint off = (meta >> 7u) & 0xFFFFu;
    uint rem = meta & 0x7Fu;

    threadgroup half tg_x[64 * 32];
    threadgroup half tg_wg[32 * 32];
    threadgroup half tg_wu[32 * 32];
    threadgroup uint tg_tok[64];
    threadgroup uint tg_slot[64];

    uint e_base = eid * p.max_batch + off;
    if (tid < 64u) {
        tg_tok[tid] = (tid < rem) ? ExpTok[e_base + tid] : 0u;
        tg_slot[tid] = (tid < rem) ? ExpSlot[e_base + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 176ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* gate_base = Slab + ulong(eid) * exp_bytes;
    device const uchar* up_base = gate_base + ulong(p.n_ff) * row_bytes;

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64));
    auto tWg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wg, dextents<int, 2>(32, 32));
    auto tWu = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wu, dextents<int, 2>(32, 32));
    auto gT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWg), float>();
    auto uT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) { gT[i] = 0.0f; uT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 16u;
    bool active_m = (m0 < rem);
    threadgroup float tg_ep[4 * 128];
    simdgroup_float8x8 g_acc[4][2], u_acc[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        g_acc[mi][0] = simdgroup_float8x8(0.0f); g_acc[mi][1] = simdgroup_float8x8(0.0f);
        u_acc[mi][0] = simdgroup_float8x8(0.0f); u_acc[mi][1] = simdgroup_float8x8(0.0f);
    }
#endif

    bool exact_k = (p.in_dim == p.blocks * 256u);
    for (uint b = 0u; b < p.blocks; ++b) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            for (uint sub_k = 0u; sub_k < 2u; ++sub_k) {
                uint k_base = b * 256u + ch * 64u + sub_k * 32u;
                if (k_base >= p.in_dim) { break; }
                tv_ink2p_gather_x64x32_h(X, tg_tok, rem, p.in_dim, k_base, exact_k, tid, tg_x);
                tv_ink2p_load_q5k_w32x32_h(gate_base, n_base, p.n_ff, p.in_dim, row_bytes, b, ch, sub_k, tid, tg_wg);
                tv_ink2p_load_q5k_w32x32_h(up_base, n_base, p.n_ff, p.in_dim, row_bytes, b, ch, sub_k, tid, tg_wu);
                threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
                op.run(tX, tWg, gT);
                op.run(tX, tWu, uT);
#else
                if (active_m) {
                    INK2P_SG64X32_GU_MMA_STEP(g_acc, u_acc, tg_x, tg_wg, tg_wu);
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) {
            auto idx = gT.get_multidimensional_index(i);
            uint col = uint(idx[0]);
            uint m = uint(idx[1]);
            uint row = n_base + col;
            if (m < rem && row < p.n_ff) {
                float gg = gT[i] * exp_sc;
                float uu = uT[i] * exp_sc;
                float ga = p.situ_beta * tv_safe_tanh(gg / p.situ_beta) * tv_sigmoid(gg);
                float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu / p.situ_linear_beta)) : uu;
                HiddenOut[ulong(tg_tok[m] * p.top_k + tg_slot[m]) * ulong(p.n_ff) + ulong(row)] = half(ga * ua);
            }
        }
    }
#else
    if (active_m) {
        threadgroup float* ep_g = &tg_ep[sg * 128u];
        threadgroup float* ep_u = ep_g + 64u;
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (m0 + mi * 8u >= rem) { break; }
            for (uint nj = 0u; nj < 2u; ++nj) {
                simdgroup_store(g_acc[mi][nj], ep_g, 8ul);
                simdgroup_store(u_acc[mi][nj], ep_u, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint m = m0 + mi * 8u + (idx >> 3u);
                    uint row = n_base + n0 + nj * 8u + (idx & 7u);
                    if (m < rem && row < p.n_ff) {
                        float gg = ep_g[idx] * exp_sc;
                        float uu = ep_u[idx] * exp_sc;
                        float ga = p.situ_beta * tv_safe_tanh(gg / p.situ_beta) * tv_sigmoid(gg);
                        float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tv_safe_tanh(uu / p.situ_linear_beta)) : uu;
                        HiddenOut[ulong(tg_tok[m] * p.top_k + tg_slot[m]) * ulong(p.n_ff) + ulong(row)] = half(ga * ua);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#endif
}

// 17) Compact Work-Tile NVFP4 MoE Down Stage-1 (BM=64, BN=64, BK=32, 4 SGs, M5 NAX + SG-MM).
// Grid: (ceil(out_dim/64), max_tiles, 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_moe_down_nvfp4_mm(
    device const half* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device const float* ExpWeight [[buffer(7)]],
    device half* DownParts [[buffer(8)]],
    constant Ink2PMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 64u;
    if (n_base >= p.out_dim) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 23u;
    uint off = (meta >> 7u) & 0xFFFFu;
    uint rem = meta & 0x7Fu;

    threadgroup half tg_x[64 * 32];
    threadgroup half tg_w[64 * 32];
    threadgroup uint tg_ts[64];
    threadgroup float tg_wt[64];

    float exp_sc = ExpScales[eid];
    uint e_base = eid * p.max_batch + off;
    if (tid < 64u) {
        if (tid < rem) {
            tg_ts[tid] = ExpTok[e_base + tid] * p.top_k + ExpSlot[e_base + tid];
            tg_wt[tid] = ExpWeight[e_base + tid] * exp_sc;
        } else {
            tg_ts[tid] = 0u;
            tg_wt[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* mat_base = Slab + ulong(eid) * exp_bytes;

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 32u;
    bool active_m = (m0 < rem);
    threadgroup float tg_ep[4 * 64];
    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 4u; ++nj) { acc[mi][nj] = simdgroup_float8x8(0.0f); }
    }
#endif

    uint wn = tid >> 2u;
    uint wchunk = tid & 3u;
    bool exact_k = (p.in_dim == p.blocks * 64u);

    for (uint b = 0u; b < p.blocks; ++b) {
        for (uint sub_k = 0u; sub_k < 2u; ++sub_k) {
            uint k_base = b * 64u + sub_k * 32u;
            if (k_base >= p.in_dim) { break; }
            tv_ink2p_gather_x64x32_half(Hidden, tg_ts, rem, p.in_dim, k_base, exact_k, tid, tg_x);
            tv_ink2p_load_nvfp4_word_32(mat_base, n_base, p.out_dim, p.in_dim, row_bytes, b, sub_k, wn, wchunk, tg_w);
            tv_ink2p_load_nvfp4_word_32(mat_base, n_base, p.out_dim, p.in_dim, row_bytes, b, sub_k, wn + 32u, wchunk, tg_w);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
            op.run(tX, tW, cT);
#else
            if (active_m) {
                INK2P_SG64X64_MMA_STEP(acc, tg_x, tg_w);
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    ulong od = ulong(p.out_dim);
#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row = n_base + uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < rem && row < p.out_dim) {
                DownParts[ulong(tg_ts[m]) * od + ulong(row)] = half(cT[i] * tg_wt[m]);
            }
        }
    }
#else
    if (active_m) {
        threadgroup float* ep = &tg_ep[sg * 64u];
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (m0 + mi * 8u >= rem) { break; }
            for (uint nj = 0u; nj < 4u; ++nj) {
                simdgroup_store(acc[mi][nj], ep, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint m = m0 + mi * 8u + (idx >> 3u);
                    uint row = n_base + n0 + nj * 8u + (idx & 7u);
                    if (m < rem && row < p.out_dim) {
                        DownParts[ulong(tg_ts[m]) * od + ulong(row)] = half(ep[idx] * tg_wt[m]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#endif
}

// 18) Compact Work-Tile Q8_0 MoE Down Stage-1 (BM=64, BN=64, BK=32, 4 SGs, M5 NAX + SG-MM).
// Grid: (ceil(out_dim/64), max_tiles, 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_moe_down_q8_0_mm(
    device const half* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device const float* ExpWeight [[buffer(7)]],
    device half* DownParts [[buffer(8)]],
    constant Ink2PMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 64u;
    if (n_base >= p.out_dim) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 23u;
    uint off = (meta >> 7u) & 0xFFFFu;
    uint rem = meta & 0x7Fu;

    threadgroup half tg_x[64 * 32];
    threadgroup half tg_w[64 * 32];
    threadgroup uint tg_ts[64];
    threadgroup float tg_wt[64];

    float exp_sc = ExpScales[eid];
    uint e_base = eid * p.max_batch + off;
    if (tid < 64u) {
        if (tid < rem) {
            tg_ts[tid] = ExpTok[e_base + tid] * p.top_k + ExpSlot[e_base + tid];
            tg_wt[tid] = ExpWeight[e_base + tid] * exp_sc;
        } else {
            tg_ts[tid] = 0u;
            tg_wt[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong row_bytes = ulong(p.blocks) * 34ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* mat_base = Slab + ulong(eid) * exp_bytes;

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64));
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 32u;
    bool active_m = (m0 < rem);
    threadgroup float tg_ep[4 * 64];
    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 4u; ++nj) { acc[mi][nj] = simdgroup_float8x8(0.0f); }
    }
#endif

    uint rn = tid >> 3u;
    uint k0 = (tid & 7u) * 4u;
    bool exact_k = (p.in_dim == p.blocks * 32u);

    for (uint b = 0u; b < p.blocks; ++b) {
        uint k_base = b * 32u;
        tv_ink2p_gather_x64x32_half(Hidden, tg_ts, rem, p.in_dim, k_base, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint row_loc = ro + rn;
            uint n_row = n_base + row_loc;
            if (n_row < p.out_dim) {
                device const uchar* blk = mat_base + ulong(n_row) * row_bytes + ulong(b) * 34ul;
                float d = float(*(device const half*)blk);
                if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                    char4 q4 = char4(*reinterpret_cast<device const packed_char4*>(blk + 2u + k0));
                    *reinterpret_cast<threadgroup half4*>(tg_w + row_loc * 32u + k0) = half4(float4(q4) * d);
                } else {
                    device const char* qs = (device const char*)(blk + 2u);
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_w[row_loc * 32u + k0 + j] = (gk < p.in_dim) ? half(d * float(qs[k0 + j])) : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + row_loc * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
        op.run(tX, tW, cT);
#else
        if (active_m) {
            INK2P_SG64X64_MMA_STEP(acc, tg_x, tg_w);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong od = ulong(p.out_dim);
#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint row = n_base + uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < rem && row < p.out_dim) {
                DownParts[ulong(tg_ts[m]) * od + ulong(row)] = half(cT[i] * tg_wt[m]);
            }
        }
    }
#else
    if (active_m) {
        threadgroup float* ep = &tg_ep[sg * 64u];
        for (uint mi = 0u; mi < 4u; ++mi) {
            if (m0 + mi * 8u >= rem) { break; }
            for (uint nj = 0u; nj < 4u; ++nj) {
                simdgroup_store(acc[mi][nj], ep, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint m = m0 + mi * 8u + (idx >> 3u);
                    uint row = n_base + n0 + nj * 8u + (idx & 7u);
                    if (m < rem && row < p.out_dim) {
                        DownParts[ulong(tg_ts[m]) * od + ulong(row)] = half(ep[idx] * tg_wt[m]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#endif
}

// 19) High-Reuse Register-Resident FlashAttention-2 Matrix-Core GQA (BQ=32, BKV=32)
// + Hardware exp2 + Block-Skip RelBias + Zero-Sink + Sigmoid Gate.
// 2x lower KV cache DRAM bandwidth vs BQ=16; zero float/half TBAA aliasing (23.3 KB TG SRAM).
// Grid: (n_head_kv, ceil(group_size * batch_m / 32), 1), TPTG: (128, 1, 1) = 4 SIMD-groups.
kernel void tv_ink2p_flash_gqa_rel_sink_gate(
    device const float* Q [[buffer(0)]],
    device const float* R [[buffer(1)]],
    device const float* Sinks [[buffer(2)]],
    device const float* RelBias [[buffer(3)]],
    device const half* KCache [[buffer(4)]],
    device const half* VCache [[buffer(5)]],
    device const uint* PosCache [[buffer(6)]],
    device const float* GateLogits [[buffer(7)]],
    device float* Out [[buffer(8)]],
    constant Ink2PFlashAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint kh = tgid.x;
    if (kh >= p.n_head_kv) { return; }
    uint tid = tptg.x;
    uint group_size = p.n_head / p.n_head_kv;
    uint total_q = group_size * p.batch_m;
    uint q_base = tgid.y * 32u;
    if (q_base >= total_q) { return; }
    uint q_cnt = min(32u, total_q - q_base);

    constexpr float LOG2E = 1.4426950408889634f;
    threadgroup half tg_q[32 * 128];
    threadgroup half tg_kv[32 * 128];
    threadgroup float tg_s[32 * 32];
    threadgroup half tg_p[32 * 32];
    threadgroup uint tg_kpos[32];
    threadgroup uint tg_pos[32];
    threadgroup float tg_sink[32];
    threadgroup float tg_m_max[32];
    threadgroup float tg_l_sum[32];
    threadgroup float tg_alpha[32];
    threadgroup uint tg_sg_rescale[4];
    threadgroup uint tg_any_active;
    threadgroup uint tg_max_kpos;

    uint q_dim = p.n_head * p.head_dim;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint r_dim = p.n_head * p.d_rel;

    if (tid < 32u) {
        if (tid < q_cnt) {
            uint qi = q_base + tid;
            uint m = qi / group_size;
            uint h = kh * group_size + (qi - m * group_size);
            tg_pos[tid] = p.start_pos + m;
            tg_sink[tid] = Sinks[ulong(m) * ulong(p.n_head) + ulong(h)];
        } else {
            tg_pos[tid] = p.start_pos;
            tg_sink[tid] = 0.0f;
        }
        tg_m_max[tid] = 0.0f;
        tg_l_sum[tid] = 1.0f;
        tg_alpha[tid] = 1.0f;
    }
    for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
        uint r = idx >> 7u;
        uint d = idx & 127u;
        half qv = half(0.0h);
        if (r < q_cnt && d < p.head_dim) {
            uint qi = q_base + r;
            uint m = qi / group_size;
            uint h = kh * group_size + (qi - m * group_size);
            qv = half(Q[ulong(m) * ulong(q_dim) + ulong(h * p.head_dim + d)]);
        }
        tg_q[idx] = qv;
    }
    float r_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt && lane < p.d_rel) {
            uint qi = q_base + r;
            uint m = qi / group_size;
            uint h = kh * group_size + (qi - m * group_size);
            r_reg[i] = R[ulong(m) * ulong(r_dim) + ulong(h * p.d_rel + lane)];
        } else {
            r_reg[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint min_pos_tile = tg_pos[0];
    uint max_pos_tile = tg_pos[q_cnt - 1u];
    uint kv_end = (p.window_limit == 0xFFFFFFFFu)
        ? min(p.cache_len, max_pos_tile + 1u)
        : p.cache_len;

    uint n0 = sg * 8u;
    uint d_base = sg * 32u;
    uint kv_row = tid >> 2u;
    uint kv_d0 = (tid & 3u) * 32u;
    bool full_d128 = (p.head_dim == 128u);

    simdgroup_float8x8 o[4][4];
    for (uint q = 0u; q < 4u; ++q) {
        for (uint c = 0u; c < 4u; ++c) { o[q][c] = simdgroup_float8x8(0.0f); }
    }
    bool has_o = false;

    for (uint kv_base = 0u; kv_base < kv_end; kv_base += 32u) {
        if (sg == 0u) {
            uint idx_kv = kv_base + lane;
            uint kp = (idx_kv < kv_end) ? PosCache[idx_kv] : 0xFFFFFFFFu;
            tg_kpos[lane] = kp;
            bool slot_ok = (idx_kv < kv_end)
                && (kp <= max_pos_tile)
                && (min_pos_tile <= kp || (min_pos_tile - kp) < p.window_limit);
            uint any_ok = simd_or(slot_ok ? 1u : 0u);
            uint max_kp = simd_max(slot_ok ? kp : 0u);
            if (lane == 0u) {
                tg_any_active = any_ok;
                tg_max_kpos = max_kp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_any_active == 0u) { continue; }

        uint gk_slot = kv_base + kv_row;
        bool kslot_ok = (gk_slot < kv_end);
        ulong kv_slot_base = kslot_ok ? (ulong(gk_slot) * ulong(kv_dim) + ulong(kh * p.head_dim)) : 0ul;
        if (kslot_ok && full_d128) {
            device const half4* kp4 = reinterpret_cast<device const half4*>(KCache + kv_slot_base + ulong(kv_d0));
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&tg_kv[kv_row * 128u + kv_d0]);
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) { dst4[u] = kp4[u]; }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint d_cur = kv_d0 + j;
                tg_kv[kv_row * 128u + d_cur] = (kslot_ok && (d_cur < p.head_dim))
                    ? KCache[kv_slot_base + ulong(d_cur)]
                    : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: S[32 x 32] = Q[32 x head_dim] @ K[32 x head_dim]^T.
        simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f), s1 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 s2 = simdgroup_float8x8(0.0f), s3 = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < p.head_dim; d += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, bk;
            simdgroup_load(a0, &tg_q[0u  * 128u + d], 128ul);
            simdgroup_load(a1, &tg_q[8u  * 128u + d], 128ul);
            simdgroup_load(a2, &tg_q[16u * 128u + d], 128ul);
            simdgroup_load(a3, &tg_q[24u * 128u + d], 128ul);
            simdgroup_load(bk, &tg_kv[n0 * 128u + d], 128ul, ulong2(0ul), true);
            simdgroup_multiply_accumulate(s0, a0, bk, s0);
            simdgroup_multiply_accumulate(s1, a1, bk, s1);
            simdgroup_multiply_accumulate(s2, a2, bk, s2);
            simdgroup_multiply_accumulate(s3, a3, bk, s3);
        }
        simdgroup_store(s0, &tg_s[0u  * 32u + n0], 32ul);
        simdgroup_store(s1, &tg_s[8u  * 32u + n0], 32ul);
        simdgroup_store(s2, &tg_s[16u * 32u + n0], 32ul);
        simdgroup_store(s3, &tg_s[24u * 32u + n0], 32ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Block-skip RelBias + causal/SWA mask + zero-sink online softmax (hardware exp2).
        bool blk_needs_rel = !(min_pos_tile > tg_max_kpos && (min_pos_tile - tg_max_kpos) >= p.rel_extent);
        uint kp_lane = tg_kpos[lane];
        bool slot_in_range = (kv_base + lane < kv_end);
        uint sg_need_rescale = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint pos_m = tg_pos[r];
                bool ok = slot_in_range && (kp_lane <= pos_m) && ((pos_m - kp_lane) < p.window_limit);
                float rel_b = 0.0f;
                if (blk_needs_rel && p.d_rel > 0u) {
                    uint dist = ok ? (pos_m - kp_lane) : 0xFFFFFFFFu;
                    bool do_rel = ok && (dist < p.rel_extent);
                    device const float* rb = RelBias + (do_rel ? (ulong(dist) * ulong(p.d_rel)) : 0ul);
                    float rv = r_reg[i];
                    for (uint j = 0u; j < p.d_rel; ++j) {
                        float rj = simd_shuffle(rv, j);
                        if (do_rel) { rel_b = fma(rj, rb[j], rel_b); }
                    }
                }
                float score = ok ? (tg_s[r * 32u + lane] * p.qk_scale + rel_b - tg_sink[r]) : -INFINITY;
                float blk_max = simd_max(score);
                float m_old = tg_m_max[r];
                float m_new = max(m_old, blk_max);
                float alpha = exp2((m_old - m_new) * LOG2E);
                float w = ok ? exp2((score - m_new) * LOG2E) : 0.0f;
                float w_sum = simd_sum(w);
                tg_p[r * 32u + lane] = half(w);
                if (lane == 0u) {
                    tg_m_max[r] = m_new;
                    tg_l_sum[r] = tg_l_sum[r] * alpha + w_sum;
                    tg_alpha[r] = alpha;
                    if (alpha != 1.0f) { sg_need_rescale = 1u; }
                }
            } else {
                tg_p[r * 32u + lane] = half(0.0h);
            }
        }
        if (lane == 0u) { tg_sg_rescale[sg] = sg_need_rescale; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rare rescale path: reuse dead float tg_s[sg * 256] (same type, zero aliasing!).
        bool any_rescale = has_o && ((tg_sg_rescale[0] | tg_sg_rescale[1] | tg_sg_rescale[2] | tg_sg_rescale[3]) != 0u);
        if (any_rescale && d_base < p.head_dim) {
            threadgroup float* sg_tmp = &tg_s[sg * 256u];
            for (uint c = 0u; c < 4u; ++c) {
                uint d_col = d_base + c * 8u;
                if (d_col >= p.head_dim) { break; }
                simdgroup_store(o[0][c], sg_tmp + 0u,   8ul);
                simdgroup_store(o[1][c], sg_tmp + 64u,  8ul);
                simdgroup_store(o[2][c], sg_tmp + 128u, 8ul);
                simdgroup_store(o[3][c], sg_tmp + 192u, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 256u; idx += 32u) {
                    float a = tg_alpha[idx >> 3u];
                    if (a != 1.0f) { sg_tmp[idx] *= a; }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(o[0][c], sg_tmp + 0u,   8ul);
                simdgroup_load(o[1][c], sg_tmp + 64u,  8ul);
                simdgroup_load(o[2][c], sg_tmp + 128u, 8ul);
                simdgroup_load(o[3][c], sg_tmp + 192u, 8ul);
            }
        }

        if (kslot_ok && full_d128) {
            device const half4* vp4 = reinterpret_cast<device const half4*>(VCache + kv_slot_base + ulong(kv_d0));
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&tg_kv[kv_row * 128u + kv_d0]);
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) { dst4[u] = vp4[u]; }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint d_cur = kv_d0 + j;
                tg_kv[kv_row * 128u + d_cur] = (kslot_ok && (d_cur < p.head_dim))
                    ? VCache[kv_slot_base + ulong(d_cur)]
                    : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Accumulate P[32x32] @ V[32x128] into register-resident o[4][4].
        if (d_base < p.head_dim) {
            for (uint c = 0u; c < 4u; ++c) {
                uint d_col = d_base + c * 8u;
                if (d_col >= p.head_dim) { break; }
                for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) {
                    simdgroup_half8x8 p0, p1, p2, p3, bv;
                    simdgroup_load(p0, &tg_p[0u  * 32u + k_sub], 32ul);
                    simdgroup_load(p1, &tg_p[8u  * 32u + k_sub], 32ul);
                    simdgroup_load(p2, &tg_p[16u * 32u + k_sub], 32ul);
                    simdgroup_load(p3, &tg_p[24u * 32u + k_sub], 32ul);
                    simdgroup_load(bv, &tg_kv[k_sub * 128u + d_col], 128ul);
                    simdgroup_multiply_accumulate(o[0][c], p0, bv, o[0][c]);
                    simdgroup_multiply_accumulate(o[1][c], p1, bv, o[1][c]);
                    simdgroup_multiply_accumulate(o[2][c], p2, bv, o[2][c]);
                    simdgroup_multiply_accumulate(o[3][c], p3, bv, o[3][c]);
                }
            }
        }
        has_o = true;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: spill each 32x8 O strip into dead float tg_s[sg * 256], normalize & gate.
    if (d_base < p.head_dim) {
        threadgroup float* sg_tmp = &tg_s[sg * 256u];
        for (uint c = 0u; c < 4u; ++c) {
            uint d_col = d_base + c * 8u;
            if (d_col >= p.head_dim) { break; }
            simdgroup_store(o[0][c], sg_tmp + 0u,   8ul);
            simdgroup_store(o[1][c], sg_tmp + 64u,  8ul);
            simdgroup_store(o[2][c], sg_tmp + 128u, 8ul);
            simdgroup_store(o[3][c], sg_tmp + 192u, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 256u; idx += 32u) {
                uint r = idx >> 3u;
                uint d = d_col + (idx & 7u);
                if (r < q_cnt && d < p.head_dim) {
                    uint qi = q_base + r;
                    uint m = qi / group_size;
                    uint h = kh * group_size + (qi - m * group_size);
                    ulong out_i = ulong(m) * ulong(q_dim) + ulong(h * p.head_dim + d);
                    Out[out_i] = (sg_tmp[idx] / tg_l_sum[r]) * tv_sigmoid(GateLogits[out_i]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 20) Paired Shared-X Q8_0 GEMM (BM=64, BN=32, BK=32, 4 SGs): computes Out0 = X@W0^T and Out1 = X@W1^T
// in one pass (cuts attn_normed DRAM reads by 2x for Q+Gate and SWA K+V, M5 NAX + Apple8..9 SG-MM).
// Grid: (ceil(out_dim/32), ceil(batch_m/64), 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_gemm64_q8_0_pair(
    device const float* X [[buffer(0)]],
    device const uchar* W0 [[buffer(1)]],
    device const uchar* W1 [[buffer(2)]],
    device float* Out0 [[buffer(3)]],
    device float* Out1 [[buffer(4)]],
    constant Ink2PGemmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32];
    threadgroup half tg_w0[32 * 32];
    threadgroup half tg_w1[32 * 32];

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64));
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w0, dextents<int, 2>(32, 32));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w1, dextents<int, 2>(32, 32));
    auto c0 = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW0), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW1), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 16u;
    threadgroup float tg_ep[4 * 128];
    simdgroup_float8x8 a0[4][2], a1[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        a0[mi][0] = simdgroup_float8x8(0.0f); a0[mi][1] = simdgroup_float8x8(0.0f);
        a1[mi][0] = simdgroup_float8x8(0.0f); a1[mi][1] = simdgroup_float8x8(0.0f);
    }
#endif

    uint rn = tid >> 3u;
    uint k0 = (tid & 7u) * 4u;
    ulong xs = ulong(p.x_tok_stride);
    ulong xoff = ulong(p.x_off);
    bool exact_k = (p.in_dim == p.blocks * 32u);

    for (uint b = 0u; b < p.blocks; ++b) {
        uint k_base = b * 32u;
        tv_ink2p_load_dense_x64x32_h(X, xs, xoff, m_base, p.batch_m, k_base, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 32u; ro += 16u) {
            uint rl = ro + rn;
            uint n_row = n_base + rl;
            if (n_row < p.out_dim) {
                ulong boff = (ulong(n_row) * ulong(p.blocks) + ulong(b)) * 34ul;
                device const uchar* b0 = W0 + boff;
                device const uchar* b1 = W1 + boff;
                float d0 = float(*(device const half*)b0);
                float d1 = float(*(device const half*)b1);
                if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                    char4 q0 = char4(*reinterpret_cast<device const packed_char4*>(b0 + 2u + k0));
                    char4 q1 = char4(*reinterpret_cast<device const packed_char4*>(b1 + 2u + k0));
                    *reinterpret_cast<threadgroup half4*>(tg_w0 + rl * 32u + k0) = half4(float4(q0) * d0);
                    *reinterpret_cast<threadgroup half4*>(tg_w1 + rl * 32u + k0) = half4(float4(q1) * d1);
                } else {
                    device const char* s0 = (device const char*)(b0 + 2u);
                    device const char* s1 = (device const char*)(b1 + 2u);
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_w0[rl * 32u + k0 + j] = (gk < p.in_dim) ? half(d0 * float(s0[k0 + j])) : half(0.0h);
                        tg_w1[rl * 32u + k0 + j] = (gk < p.in_dim) ? half(d1 * float(s1[k0 + j])) : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w0 + rl * 32u + k0) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(tg_w1 + rl * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
        op.run(tX, tW0, c0);
        op.run(tX, tW1, c1);
#else
        INK2P_SG64X32_GU_MMA_STEP(a0, a1, tg_x, tg_w0, tg_w1);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) {
            auto idx = c0.get_multidimensional_index(i);
            uint n = n_base + uint(idx[0]);
            uint m = m_base + uint(idx[1]);
            if (m < p.batch_m && n < p.out_dim) {
                ulong oi = ulong(m) * ulong(p.out_tok_stride) + ulong(p.out_off + n);
                Out0[oi] = c0[i];
                Out1[oi] = c1[i];
            }
        }
    }
#else
    threadgroup float* ep0 = &tg_ep[sg * 128u];
    threadgroup float* ep1 = ep0 + 64u;
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 2u; ++nj) {
            simdgroup_store(a0[mi][nj], ep0, 8ul);
            simdgroup_store(a1[mi][nj], ep1, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint m = m_base + m0 + mi * 8u + (idx >> 3u);
                uint n = n_base + n0 + nj * 8u + (idx & 7u);
                if (m < p.batch_m && n < p.out_dim) {
                    ulong oi = ulong(m) * ulong(p.out_tok_stride) + ulong(p.out_off + n);
                    Out0[oi] = ep0[idx];
                    Out1[oi] = ep1[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

// 21) Matrix-Core / Metal 4 NAX Fused Loop Controller Apply (BM=64, BN=32, BK=32, 4 SGs).
// Replaces 31.4M scalar 4x4 TGs/tile with 128x fewer hardware matrix-core/NAX TGs.
// Grid: (ceil(n_embd/32), ceil(batch_m/64), 1), TPTG: (128, 1, 1).
kernel void tv_ink2p_loop_ctrl_apply64_f16(
    device float* Cur [[buffer(0)]],
    device const float* Msg [[buffer(1)]],
    device const float* H [[buffer(2)]],
    device const half* WGain [[buffer(3)]],
    device const half* WForget [[buffer(4)]],
    constant Ink2PLoopApplyParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint m_base = tgid.y * 64u;
    threadgroup half tg_h[64 * 32];
    threadgroup half tg_wg[32 * 32];
    threadgroup half tg_wf[32 * 32];

#ifdef TV_USE_METAL4_NAX
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tH  = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_h, dextents<int, 2>(32, 64));
    auto tWg = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wg, dextents<int, 2>(32, 32));
    auto tWf = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_wf, dextents<int, 2>(32, 32));
    auto gT = op.get_destination_cooperative_tensor<decltype(tH), decltype(tWg), float>();
    auto fT = op.get_destination_cooperative_tensor<decltype(tH), decltype(tWf), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) { gT[i] = 0.0f; fT[i] = 0.0f; }
    }
#else
    uint m0 = (sg >> 1u) * 32u;
    uint n0 = (sg & 1u) * 16u;
    threadgroup float tg_ep[4 * 128];
    simdgroup_float8x8 g_acc[4][2], f_acc[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        g_acc[mi][0] = simdgroup_float8x8(0.0f); g_acc[mi][1] = simdgroup_float8x8(0.0f);
        f_acc[mi][0] = simdgroup_float8x8(0.0f); f_acc[mi][1] = simdgroup_float8x8(0.0f);
    }
#endif

    uint rn = tid >> 3u;
    uint k0 = (tid & 7u) * 4u;
    uint n_blocks = (p.rank + 31u) >> 5u;
    ulong hs = ulong(p.h_tok_stride);
    bool exact_k = (p.rank == n_blocks * 32u);

    for (uint b = 0u; b < n_blocks; ++b) {
        uint k_base = b * 32u;
        tv_ink2p_load_dense_x64x32_h(H, hs, 0ul, m_base, p.batch_m, k_base, p.rank, exact_k, tid, tg_h);
        for (uint ro = 0u; ro < 32u; ro += 16u) {
            uint rl = ro + rn;
            uint n_row = n_base + rl;
            if (n_row < p.n_embd) {
                ulong row_off = ulong(n_row) * ulong(p.rank) + ulong(k_base);
                if (exact_k || k_base + k0 + 4u <= p.rank) {
                    *reinterpret_cast<threadgroup half4*>(tg_wg + rl * 32u + k0) =
                        *reinterpret_cast<device const half4*>(WGain + row_off + k0);
                    *reinterpret_cast<threadgroup half4*>(tg_wf + rl * 32u + k0) =
                        *reinterpret_cast<device const half4*>(WForget + row_off + k0);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_wg[rl * 32u + k0 + j] = (gk < p.rank) ? WGain[row_off + k0 + j] : half(0.0h);
                        tg_wf[rl * 32u + k0 + j] = (gk < p.rank) ? WForget[row_off + k0 + j] : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_wg + rl * 32u + k0) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(tg_wf + rl * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TV_USE_METAL4_NAX
        op.run(tH, tWg, gT);
        op.run(tH, tWf, fT);
#else
        INK2P_SG64X32_GU_MMA_STEP(g_acc, f_acc, tg_h, tg_wg, tg_wf);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#ifdef TV_USE_METAL4_NAX
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) {
            auto idx = gT.get_multidimensional_index(i);
            uint row = n_base + uint(idx[0]);
            uint m = m_base + uint(idx[1]);
            if (m < p.batch_m && row < p.n_embd) {
                ulong ci = ulong(m) * ulong(p.cur_tok_stride) + ulong(p.cur_off + row);
                ulong mi_idx = ulong(m) * ulong(p.msg_tok_stride) + ulong(p.msg_off + row);
                float cv = Cur[ci];
                Cur[ci] = cv - tv_safe_tanh(fT[i]) * cv + tv_safe_tanh(gT[i]) * Msg[mi_idx];
            }
        }
    }
#else
    threadgroup float* ep_g = &tg_ep[sg * 128u];
    threadgroup float* ep_f = ep_g + 64u;
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint nj = 0u; nj < 2u; ++nj) {
            simdgroup_store(g_acc[mi][nj], ep_g, 8ul);
            simdgroup_store(f_acc[mi][nj], ep_f, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint m = m_base + m0 + mi * 8u + (idx >> 3u);
                uint row = n_base + n0 + nj * 8u + (idx & 7u);
                if (m < p.batch_m && row < p.n_embd) {
                    ulong ci = ulong(m) * ulong(p.cur_tok_stride) + ulong(p.cur_off + row);
                    ulong mi_idx = ulong(m) * ulong(p.msg_tok_stride) + ulong(p.msg_off + row);
                    float cv = Cur[ci];
                    Cur[ci] = cv - tv_safe_tanh(ep_f[idx]) * cv + tv_safe_tanh(ep_g[idx]) * Msg[mi_idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
"#;
