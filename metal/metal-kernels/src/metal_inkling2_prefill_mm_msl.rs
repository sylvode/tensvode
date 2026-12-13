//! Apple8/Metal4 `simdgroup_half8x8 -> simdgroup_float8x8` hardware matrix-core prefill kernels
//! for `inkling2_loop`:
//! - Dense batched `Q8_0` and `FP16` GEMMs (`BM=64, BN=32, BK=32`, 8 KB TG SRAM)
//! - Compact-tile `NVFP4`, `Q5_K`, and `Q8_0` MoE Gate+Up & Down (`BM=32, BN=32, BK=64/32`, 8 KB TG SRAM)
//! - 5-barrier FlashAttention-2 GQA with relative bias, zero-sink, and sigmoid gate (`BQ=16, BKV=32`, 25.5 KB TG SRAM)
//!
//! Uses FP16 matrix-core inputs with 100% FP32 `simdgroup_float8x8` accumulation for 2x Apple8
//! (M2 Max) matrix-core throughput (27.2 TFLOPS) and 2x higher threadgroup occupancy.
//! Zero `bfloat`, zero Apple9-only features, zero constant-LUT serialization.

#![allow(dead_code)]

pub(crate) const MSL_INKLING2_PREFILL_MM_BODY: &str = r#"
// =============================================================================
// Matrix-Core (simdgroup_half8x8 -> simdgroup_float8x8) Prefill Kernels
// =============================================================================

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

#define INK2P_GEMM64_MMA_STEP() \
    for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) { \
        simdgroup_half8x8 a0, a1, b0, b1; \
        simdgroup_load(a0, &tg_x[m0 * 32u + k_sub], 32ul); \
        simdgroup_load(a1, &tg_x[(m0 + 8u) * 32u + k_sub], 32ul); \
        simdgroup_load(b0, &tg_w[n0 * 32u + k_sub], 32ul, ulong2(0ul), true); \
        simdgroup_load(b1, &tg_w[(n0 + 8u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
        simdgroup_multiply_accumulate(c00, a0, b0, c00); \
        simdgroup_multiply_accumulate(c01, a0, b1, c01); \
        simdgroup_multiply_accumulate(c10, a1, b0, c10); \
        simdgroup_multiply_accumulate(c11, a1, b1, c11); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define INK2P_GEMM64_STORE() \
    simdgroup_store(c00, &tg_buf[m0 * 32u + n0], 32ul); \
    simdgroup_store(c01, &tg_buf[m0 * 32u + n0 + 8u], 32ul); \
    simdgroup_store(c10, &tg_buf[(m0 + 8u) * 32u + n0], 32ul); \
    simdgroup_store(c11, &tg_buf[(m0 + 8u) * 32u + n0 + 8u], 32ul); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint idx = tid; idx < 2048u; idx += 256u) { \
        uint m = m_base + (idx >> 5u); \
        uint col = idx & 31u; \
        uint n = n_base + col; \
        if (m < p.batch_m && n < p.out_dim) { \
            Out[ulong(m) * ulong(p.out_tok_stride) + ulong(p.out_off + n)] = tg_buf[idx]; \
        } \
    }

// 13) Batched simdgroup_half8x8 -> float8x8 Q8_0 GEMM (BM=64, BN=32, BK=32, 8 KB TG SRAM).
// Grid: (ceil(out_dim/32), ceil(batch_m/64), 1), TPTG: (256, 1, 1).
kernel void tv_ink2p_gemm64_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint m_base = tgid.y * 64u;
    uint m0 = (sg >> 1u) * 16u;
    uint n0 = (sg & 1u) * 16u;
    threadgroup float tg_buf[64 * 32];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf);
    threadgroup half* tg_w = tg_x + 2048u;

    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);
    uint rn = tid >> 3u;
    uint n_row = n_base + rn;
    uint k0 = (tid & 7u) * 4u;
    ulong xs = ulong(p.x_tok_stride);
    ulong xoff = ulong(p.x_off);
    bool exact_k = (p.in_dim == p.blocks * 32u);

    for (uint b = 0u; b < p.blocks; ++b) {
        uint k_base = b * 32u;
        uint xm = tid >> 3u;
        uint xk = (tid & 7u) * 4u;
        uint gk_x = k_base + xk;
        for (uint rm = 0u; rm < 64u; rm += 32u) {
            uint m = m_base + rm + xm;
            uint dst_i = (rm + xm) * 32u + xk;
            if (m < p.batch_m && (exact_k || gk_x + 4u <= p.in_dim)) {
                *reinterpret_cast<threadgroup half4*>(tg_x + dst_i) =
                    half4(*reinterpret_cast<device const float4*>(X + ulong(m) * xs + xoff + ulong(gk_x)));
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    tg_x[dst_i + j] = (m < p.batch_m && (gk_x + j < p.in_dim))
                        ? half(X[ulong(m) * xs + xoff + ulong(gk_x + j)])
                        : half(0.0h);
                }
            }
        }
        if (n_row < p.out_dim) {
            device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks) + ulong(b)) * 34ul;
            float d = float(*(device const half*)blk);
            if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                char4 q4 = char4(*reinterpret_cast<device const packed_char4*>(blk + 2u + k0));
                *reinterpret_cast<threadgroup half4*>(tg_w + rn * 32u + k0) = half4(float4(q4) * d);
            } else {
                device const char* qs = (device const char*)(blk + 2u);
                for (uint j = 0u; j < 4u; ++j) {
                    uint gk = k_base + k0 + j;
                    tg_w[rn * 32u + k0 + j] = (gk < p.in_dim) ? half(d * float(qs[k0 + j])) : half(0.0h);
                }
            }
        } else {
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 32u + k0) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        INK2P_GEMM64_MMA_STEP();
    }
    INK2P_GEMM64_STORE();
}

// 14) Batched simdgroup_half8x8 -> float8x8 FP16 GEMM (BM=64, BN=32, BK=32, 8 KB TG SRAM).
// Grid: (ceil(out_dim/32), ceil(batch_m/64), 1), TPTG: (256, 1, 1).
kernel void tv_ink2p_gemm64_f16(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint m_base = tgid.y * 64u;
    uint m0 = (sg >> 1u) * 16u;
    uint n0 = (sg & 1u) * 16u;
    threadgroup float tg_buf[64 * 32];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf);
    threadgroup half* tg_w = tg_x + 2048u;

    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);
    uint rn = tid >> 3u;
    uint n_row = n_base + rn;
    uint k0 = (tid & 7u) * 4u;
    uint n_blocks = (p.in_dim + 31u) >> 5u;
    ulong xs = ulong(p.x_tok_stride);
    ulong xoff = ulong(p.x_off);

    for (uint b = 0u; b < n_blocks; ++b) {
        uint k_base = b * 32u;
        uint xm = tid >> 3u;
        uint xk = (tid & 7u) * 4u;
        uint gk_x = k_base + xk;
        for (uint rm = 0u; rm < 64u; rm += 32u) {
            uint m = m_base + rm + xm;
            uint dst_i = (rm + xm) * 32u + xk;
            if (m < p.batch_m && gk_x + 4u <= p.in_dim) {
                *reinterpret_cast<threadgroup half4*>(tg_x + dst_i) =
                    half4(*reinterpret_cast<device const float4*>(X + ulong(m) * xs + xoff + ulong(gk_x)));
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    tg_x[dst_i + j] = (m < p.batch_m && (gk_x + j < p.in_dim))
                        ? half(X[ulong(m) * xs + xoff + ulong(gk_x + j)])
                        : half(0.0h);
                }
            }
        }
        if (n_row < p.out_dim) {
            ulong row_off = ulong(n_row) * ulong(p.in_dim) + ulong(k_base);
            if (k_base + k0 + 4u <= p.in_dim) {
                *reinterpret_cast<threadgroup half4*>(tg_w + rn * 32u + k0) =
                    *reinterpret_cast<device const half4*>(W + row_off + k0);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    uint gk = k_base + k0 + j;
                    tg_w[rn * 32u + k0 + j] = (gk < p.in_dim) ? W[row_off + k0 + j] : half(0.0h);
                }
            }
        } else {
            *reinterpret_cast<threadgroup half4*>(tg_w + rn * 32u + k0) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        INK2P_GEMM64_MMA_STEP();
    }
    INK2P_GEMM64_STORE();
}

// Helper: decode 32 rows x 64 NVFP4 weights (1 uint32 word = 8 nibbles per thread) into half tg_w[32*64].
inline void tv_ink2p_load_nvfp4_w32x64_h(
    device const uchar* mat_base,
    uint n_base,
    uint out_dim,
    uint in_dim,
    ulong row_bytes,
    uint b,
    uint tid,
    threadgroup half* tg_w)
{
    uint wn = tid >> 3u;
    uint wchunk = tid & 7u;
    uint sub = wchunk >> 1u;
    uint word = wchunk & 1u;
    uint row = n_base + wn;
    uint dst_lo = wn * 64u + sub * 16u + word * 4u;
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

// 15) Matrix-Core Compact Work-Tile NVFP4 MoE Gate+Up + SITU (BM=32, BN=32, BK=64, 8.25 KB TG SRAM).
// Grid: (ceil(n_ff/32), max_tiles, 1), TPTG: (256, 1, 1) = 8 SIMD-groups.
// Uses simdgroup_half8x8 inputs -> FP32 simdgroup_float8x8 accumulators (2x Apple8 throughput).
kernel void tv_ink2p_moe_gate_up_nvfp4_mm(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device float* HiddenOut [[buffer(7)]],
    constant Ink2PMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.n_ff) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    threadgroup float tg_buf_x[32 * 32];
    threadgroup float tg_buf_w[32 * 32];
    threadgroup half tg_w_up[32 * 64];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf_x);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_buf_w);
    threadgroup uint tg_tok[32];
    threadgroup uint tg_slot[32];

    uint e_base = eid * p.max_batch + off;
    if (tid < 32u) {
        tg_tok[tid] = (tid < rem) ? ExpTok[e_base + tid] : 0u;
        tg_slot[tid] = (tid < rem) ? ExpSlot[e_base + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* gate_base = Slab + ulong(eid) * exp_bytes;
    device const uchar* up_base = gate_base + ulong(p.n_ff) * row_bytes;

    uint m0 = (sg >> 2u) * 16u;
    uint n0 = (sg & 3u) * 8u;
    bool active_m = (m0 < rem);

    simdgroup_float8x8 g0 = simdgroup_float8x8(0.0f), g1 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 u0 = simdgroup_float8x8(0.0f), u1 = simdgroup_float8x8(0.0f);

    uint xm = tid >> 3u;
    uint xk = (tid & 7u) << 3u;
    bool xm_ok = (xm < rem);
    ulong x_row_off = xm_ok ? (ulong(tg_tok[xm]) * ulong(p.in_dim)) : 0ul;

    for (uint b = 0u; b < p.blocks; ++b) {
        uint k_base = b * 64u;
        uint gk = k_base + xk;
        if (xm_ok && gk + 8u <= p.in_dim) {
            device const float4* xp = reinterpret_cast<device const float4*>(X + x_row_off + ulong(gk));
            *reinterpret_cast<threadgroup half4*>(&tg_x[xm * 64u + xk]) = half4(xp[0]);
            *reinterpret_cast<threadgroup half4*>(&tg_x[xm * 64u + xk + 4u]) = half4(xp[1]);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_x[xm * 64u + xk + j] = (xm_ok && (gk + j < p.in_dim)) ? half(X[x_row_off + ulong(gk + j)]) : half(0.0h);
            }
        }
        tv_ink2p_load_nvfp4_w32x64_h(gate_base, n_base, p.n_ff, p.in_dim, row_bytes, b, tid, tg_w);
        tv_ink2p_load_nvfp4_w32x64_h(up_base, n_base, p.n_ff, p.in_dim, row_bytes, b, tid, tg_w_up);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_m) {
            for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) {
                simdgroup_half8x8 a0, a1, bg, bu;
                simdgroup_load(a0, &tg_x[m0 * 64u + k_sub], 64ul);
                simdgroup_load(a1, &tg_x[(m0 + 8u) * 64u + k_sub], 64ul);
                simdgroup_load(bg, &tg_w[n0 * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_load(bu, &tg_w_up[n0 * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_multiply_accumulate(g0, a0, bg, g0);
                simdgroup_multiply_accumulate(g1, a1, bg, g1);
                simdgroup_multiply_accumulate(u0, a0, bu, u0);
                simdgroup_multiply_accumulate(u1, a1, bu, u1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_m) {
        simdgroup_store(g0, &tg_buf_x[m0 * 32u + n0], 32ul);
        simdgroup_store(g1, &tg_buf_x[(m0 + 8u) * 32u + n0], 32ul);
        simdgroup_store(u0, &tg_buf_w[m0 * 32u + n0], 32ul);
        simdgroup_store(u1, &tg_buf_w[(m0 + 8u) * 32u + n0], 32ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint m = idx >> 5u;
        uint col = idx & 31u;
        uint row = n_base + col;
        if (m < rem && row < p.n_ff) {
            float gg = tg_buf_x[idx] * exp_sc;
            float uu = tg_buf_w[idx] * exp_sc;
            float ga = p.situ_beta * tanh(gg / p.situ_beta) * tv_sigmoid(gg);
            float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tanh(uu / p.situ_linear_beta)) : uu;
            HiddenOut[ulong(tg_tok[m] * p.top_k + tg_slot[m]) * ulong(p.n_ff) + ulong(row)] = ga * ua;
        }
    }
}

// Helper: decode 32 rows x 64 Q5_K weights (sub-chunk ch in 0..3 of superblock b) into half tg_w[32*64].
inline void tv_ink2p_load_q5k_w32x64_h(
    device const uchar* mat_base,
    uint n_base,
    uint out_dim,
    uint in_dim,
    ulong row_bytes,
    uint b,
    uint ch,
    uint tid,
    threadgroup half* tg_w)
{
    uint wn = tid >> 3u;
    uint j0 = (tid & 7u) * 4u;
    uint row = n_base + wn;
    uint k_chunk = b * 256u + ch * 64u;
    if (row < out_dim) {
        device const uchar* blk = mat_base + ulong(row) * row_bytes + ulong(b) * 176ul;
        float dg = float(*(device const half*)(blk));
        float dming = float(*(device const half*)(blk + 2u));
        uint slo, shi, mlo, mhi;
        tv_unpack_k4_scales(blk, slo, shi, mlo, mhi);
        uint sh = (ch & 1u) * 16u;
        uint sw = (ch < 2u) ? slo : shi;
        uint mw = (ch < 2u) ? mlo : mhi;
        float d1 = dg * float((sw >> sh) & 0xFFu), mn1 = dming * float((mw >> sh) & 0xFFu);
        float d2 = dg * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dming * float((mw >> (sh + 8u)) & 0xFFu);
        uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
        device const uchar* qs = blk + 48u + ch * 32u;
        for (uint u = 0u; u < 4u; ++u) {
            uint l = j0 + u;
            uchar qh = blk[16u + l];
            uchar q = qs[l];
            float wl = fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1);
            float wh = fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2);
            tg_w[wn * 64u + l]       = (k_chunk + l < in_dim) ? half(wl) : half(0.0h);
            tg_w[wn * 64u + 32u + l] = (k_chunk + 32u + l < in_dim) ? half(wh) : half(0.0h);
        }
    } else {
        for (uint u = 0u; u < 4u; ++u) {
            tg_w[wn * 64u + j0 + u] = half(0.0h);
            tg_w[wn * 64u + 32u + j0 + u] = half(0.0h);
        }
    }
}

// 16) Matrix-Core Compact Work-Tile Q5_K MoE Gate+Up + SITU (BM=32, BN=32, BK=64, 8.25 KB TG SRAM).
// Grid: (ceil(n_ff/32), max_tiles, 1), TPTG: (256, 1, 1).
kernel void tv_ink2p_moe_gate_up_q5_k_mm(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device float* HiddenOut [[buffer(7)]],
    constant Ink2PMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.n_ff) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    threadgroup float tg_buf_x[32 * 32];
    threadgroup float tg_buf_w[32 * 32];
    threadgroup half tg_w_up[32 * 64];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf_x);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_buf_w);
    threadgroup uint tg_tok[32];
    threadgroup uint tg_slot[32];

    uint e_base = eid * p.max_batch + off;
    if (tid < 32u) {
        tg_tok[tid] = (tid < rem) ? ExpTok[e_base + tid] : 0u;
        tg_slot[tid] = (tid < rem) ? ExpSlot[e_base + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 176ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* gate_base = Slab + ulong(eid) * exp_bytes;
    device const uchar* up_base = gate_base + ulong(p.n_ff) * row_bytes;

    uint m0 = (sg >> 2u) * 16u;
    uint n0 = (sg & 3u) * 8u;
    bool active_m = (m0 < rem);

    simdgroup_float8x8 g0 = simdgroup_float8x8(0.0f), g1 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 u0 = simdgroup_float8x8(0.0f), u1 = simdgroup_float8x8(0.0f);

    uint xm = tid >> 3u;
    uint xk = (tid & 7u) << 3u;
    bool xm_ok = (xm < rem);
    ulong x_row_off = xm_ok ? (ulong(tg_tok[xm]) * ulong(p.in_dim)) : 0ul;

    for (uint b = 0u; b < p.blocks; ++b) {
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint k_base = b * 256u + ch * 64u;
            if (k_base >= p.in_dim) { break; }
            uint gk = k_base + xk;
            if (xm_ok && gk + 8u <= p.in_dim) {
                device const float4* xp = reinterpret_cast<device const float4*>(X + x_row_off + ulong(gk));
                *reinterpret_cast<threadgroup half4*>(&tg_x[xm * 64u + xk]) = half4(xp[0]);
                *reinterpret_cast<threadgroup half4*>(&tg_x[xm * 64u + xk + 4u]) = half4(xp[1]);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    tg_x[xm * 64u + xk + j] = (xm_ok && (gk + j < p.in_dim)) ? half(X[x_row_off + ulong(gk + j)]) : half(0.0h);
                }
            }
            tv_ink2p_load_q5k_w32x64_h(gate_base, n_base, p.n_ff, p.in_dim, row_bytes, b, ch, tid, tg_w);
            tv_ink2p_load_q5k_w32x64_h(up_base, n_base, p.n_ff, p.in_dim, row_bytes, b, ch, tid, tg_w_up);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_m) {
                for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) {
                    simdgroup_half8x8 a0, a1, bg, bu;
                    simdgroup_load(a0, &tg_x[m0 * 64u + k_sub], 64ul);
                    simdgroup_load(a1, &tg_x[(m0 + 8u) * 64u + k_sub], 64ul);
                    simdgroup_load(bg, &tg_w[n0 * 64u + k_sub], 64ul, ulong2(0ul), true);
                    simdgroup_load(bu, &tg_w_up[n0 * 64u + k_sub], 64ul, ulong2(0ul), true);
                    simdgroup_multiply_accumulate(g0, a0, bg, g0);
                    simdgroup_multiply_accumulate(g1, a1, bg, g1);
                    simdgroup_multiply_accumulate(u0, a0, bu, u0);
                    simdgroup_multiply_accumulate(u1, a1, bu, u1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (active_m) {
        simdgroup_store(g0, &tg_buf_x[m0 * 32u + n0], 32ul);
        simdgroup_store(g1, &tg_buf_x[(m0 + 8u) * 32u + n0], 32ul);
        simdgroup_store(u0, &tg_buf_w[m0 * 32u + n0], 32ul);
        simdgroup_store(u1, &tg_buf_w[(m0 + 8u) * 32u + n0], 32ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint m = idx >> 5u;
        uint col = idx & 31u;
        uint row = n_base + col;
        if (m < rem && row < p.n_ff) {
            float gg = tg_buf_x[idx] * exp_sc;
            float uu = tg_buf_w[idx] * exp_sc;
            float ga = p.situ_beta * tanh(gg / p.situ_beta) * tv_sigmoid(gg);
            float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tanh(uu / p.situ_linear_beta)) : uu;
            HiddenOut[ulong(tg_tok[m] * p.top_k + tg_slot[m]) * ulong(p.n_ff) + ulong(row)] = ga * ua;
        }
    }
}

// 17) Matrix-Core Compact Work-Tile NVFP4 MoE Down Stage-1 (BM=32, BN=32, BK=64, 8.25 KB TG SRAM).
// Grid: (ceil(out_dim/32), max_tiles, 1), TPTG: (256, 1, 1).
kernel void tv_ink2p_moe_down_nvfp4_mm(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device const float* ExpWeight [[buffer(7)]],
    device float* DownParts [[buffer(8)]],
    constant Ink2PMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.out_dim) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    threadgroup float tg_buf_x[32 * 32];
    threadgroup float tg_buf_w[32 * 32];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf_x);
    threadgroup half* tg_w = reinterpret_cast<threadgroup half*>(tg_buf_w);
    threadgroup uint tg_ts[32];
    threadgroup float tg_wt[32];

    float exp_sc = ExpScales[eid];
    uint e_base = eid * p.max_batch + off;
    if (tid < 32u) {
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

    uint m0 = (sg >> 2u) * 16u;
    uint n0 = (sg & 3u) * 8u;
    bool active_m = (m0 < rem);

    simdgroup_float8x8 d0 = simdgroup_float8x8(0.0f), d1 = simdgroup_float8x8(0.0f);

    uint xm = tid >> 3u;
    uint xk = (tid & 7u) << 3u;
    bool xm_ok = (xm < rem);
    ulong h_row_off = xm_ok ? (ulong(tg_ts[xm]) * ulong(p.in_dim)) : 0ul;

    for (uint b = 0u; b < p.blocks; ++b) {
        uint k_base = b * 64u;
        uint gk = k_base + xk;
        if (xm_ok && gk + 8u <= p.in_dim) {
            device const float4* hp = reinterpret_cast<device const float4*>(Hidden + h_row_off + ulong(gk));
            *reinterpret_cast<threadgroup half4*>(&tg_x[xm * 64u + xk]) = half4(hp[0]);
            *reinterpret_cast<threadgroup half4*>(&tg_x[xm * 64u + xk + 4u]) = half4(hp[1]);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_x[xm * 64u + xk + j] = (xm_ok && (gk + j < p.in_dim)) ? half(Hidden[h_row_off + ulong(gk + j)]) : half(0.0h);
            }
        }
        tv_ink2p_load_nvfp4_w32x64_h(mat_base, n_base, p.out_dim, p.in_dim, row_bytes, b, tid, tg_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_m) {
            for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) {
                simdgroup_half8x8 a0, a1, bw;
                simdgroup_load(a0, &tg_x[m0 * 64u + k_sub], 64ul);
                simdgroup_load(a1, &tg_x[(m0 + 8u) * 64u + k_sub], 64ul);
                simdgroup_load(bw, &tg_w[n0 * 64u + k_sub], 64ul, ulong2(0ul), true);
                simdgroup_multiply_accumulate(d0, a0, bw, d0);
                simdgroup_multiply_accumulate(d1, a1, bw, d1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_m) {
        simdgroup_store(d0, &tg_buf_x[m0 * 32u + n0], 32ul);
        simdgroup_store(d1, &tg_buf_x[(m0 + 8u) * 32u + n0], 32ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong od = ulong(p.out_dim);
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint m = idx >> 5u;
        uint col = idx & 31u;
        uint row = n_base + col;
        if (m < rem && row < p.out_dim) {
            DownParts[ulong(tg_ts[m]) * od + ulong(row)] = tg_buf_x[idx] * tg_wt[m];
        }
    }
}

// 18) Matrix-Core Compact Work-Tile Q8_0 MoE Down Stage-1 (BM=32, BN=32, BK=32, 4.25 KB TG SRAM).
// Grid: (ceil(out_dim/32), max_tiles, 1), TPTG: (256, 1, 1).
kernel void tv_ink2p_moe_down_q8_0_mm(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device const float* ExpWeight [[buffer(7)]],
    device float* DownParts [[buffer(8)]],
    constant Ink2PMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.out_dim) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    threadgroup float tg_buf[32 * 32];
    threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf);
    threadgroup half* tg_w = tg_x + 1024u;
    threadgroup uint tg_ts[32];
    threadgroup float tg_wt[32];

    float exp_sc = ExpScales[eid];
    uint e_base = eid * p.max_batch + off;
    if (tid < 32u) {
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

    uint m0 = (sg >> 2u) * 16u;
    uint n0 = (sg & 3u) * 8u;
    bool active_m = (m0 < rem);

    simdgroup_float8x8 d0 = simdgroup_float8x8(0.0f), d1 = simdgroup_float8x8(0.0f);

    uint xm = tid >> 3u;
    uint xk = (tid & 7u) * 4u;
    bool xm_ok = (xm < rem);
    ulong h_row_off = xm_ok ? (ulong(tg_ts[xm]) * ulong(p.in_dim)) : 0ul;
    uint n_row = n_base + xm;

    for (uint b = 0u; b < p.blocks; ++b) {
        uint k_base = b * 32u;
        uint gk = k_base + xk;
        if (xm_ok && gk + 4u <= p.in_dim) {
            *reinterpret_cast<threadgroup half4*>(&tg_x[xm * 32u + xk]) =
                half4(*reinterpret_cast<device const float4*>(Hidden + h_row_off + ulong(gk)));
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[xm * 32u + xk + j] = (xm_ok && (gk + j < p.in_dim)) ? half(Hidden[h_row_off + ulong(gk + j)]) : half(0.0h);
            }
        }
        if (n_row < p.out_dim) {
            device const uchar* blk = mat_base + ulong(n_row) * row_bytes + ulong(b) * 34ul;
            float d = float(*(device const half*)blk);
            device const char* qs = (device const char*)(blk + 2u);
            for (uint j = 0u; j < 4u; ++j) {
                tg_w[xm * 32u + xk + j] = (gk + j < p.in_dim) ? half(d * float(qs[xk + j])) : half(0.0h);
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) { tg_w[xm * 32u + xk + j] = half(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_m) {
            for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) {
                simdgroup_half8x8 a0, a1, bw;
                simdgroup_load(a0, &tg_x[m0 * 32u + k_sub], 32ul);
                simdgroup_load(a1, &tg_x[(m0 + 8u) * 32u + k_sub], 32ul);
                simdgroup_load(bw, &tg_w[n0 * 32u + k_sub], 32ul, ulong2(0ul), true);
                simdgroup_multiply_accumulate(d0, a0, bw, d0);
                simdgroup_multiply_accumulate(d1, a1, bw, d1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_m) {
        simdgroup_store(d0, &tg_buf[m0 * 32u + n0], 32ul);
        simdgroup_store(d1, &tg_buf[(m0 + 8u) * 32u + n0], 32ul);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong od = ulong(p.out_dim);
    for (uint idx = tid; idx < 1024u; idx += 256u) {
        uint m = idx >> 5u;
        uint col = idx & 31u;
        uint row = n_base + col;
        if (m < rem && row < p.out_dim) {
            DownParts[ulong(tg_ts[m]) * od + ulong(row)] = tg_buf[idx] * tg_wt[m];
        }
    }
}

// 19) Low-SRAM (<16 KB -> 2x occupancy M1..M5) Register-Resident FlashAttention-2 Matrix-Core GQA
// + Block-Skip RelBias + Zero-Sink + Sigmoid Gate (BQ=16, BKV=32).
// Keeps O accumulators in simdgroup_float8x8 registers (eliminating 8 KB tg_o), broadcasts R via
// simd_shuffle (eliminating 2 KB tg_r), aliases tg_kv for rare rescale & epilogue, and skips the
// RelBias loop completely whenever min_pos_tile >= max_kpos_blk + rel_extent.
// Grid: (n_head_kv, ceil(group_size * batch_m / 16), 1), TPTG: (128, 1, 1) = 4 SIMD-groups.
// Supports head_dim <= 128 and d_rel <= 32.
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
    uint q_base = tgid.y * 16u;
    if (q_base >= total_q) { return; }
    uint q_cnt = min(16u, total_q - q_base);

    // Total TG SRAM: 4096 + 8192 + 2048 + 1024 + 480 = 15,840 B (< 16 KB => 2 TGs/core on M1..M5!).
    threadgroup half tg_q[16 * 128];
    threadgroup float tg_kv_f[16 * 128];
    threadgroup half* tg_kv = reinterpret_cast<threadgroup half*>(tg_kv_f);
    threadgroup float tg_s[16 * 32];
    threadgroup half tg_p[16 * 32];
    threadgroup uint tg_kpos[32];
    threadgroup uint tg_pos[16];
    threadgroup float tg_sink[16];
    threadgroup float tg_m_max[16];
    threadgroup float tg_l_sum[16];
    threadgroup float tg_alpha[16];
    threadgroup uint tg_sg_rescale[4];
    threadgroup uint tg_any_active;
    threadgroup uint tg_max_kpos;

    uint q_dim = p.n_head * p.head_dim;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint r_dim = p.n_head * p.d_rel;

    if (tid < 16u) {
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
    for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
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
    // Keep R[4 rows x d_rel] in per-lane FP32 registers (0 bytes TG SRAM; broadcast via simd_shuffle).
    float r_reg[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg * 4u + i;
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
    uint kv_row = tid >> 2u;       // 0..31 (KV slot within 32-slot block)
    uint kv_d0 = (tid & 3u) * 32u; // 0, 32, 64, 96 (32 halfs = 8 half4s per thread)
    bool full_d128 = (p.head_dim == 128u);

    simdgroup_float8x8 o0[4], o1[4];
    for (uint c = 0u; c < 4u; ++c) {
        o0[c] = simdgroup_float8x8(0.0f);
        o1[c] = simdgroup_float8x8(0.0f);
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

        // Load full 32 x head_dim K directly as raw half4 into tg_kv.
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

        // Phase 1: S[16 x 32] = Q[16 x head_dim] @ K[32 x head_dim]^T (simdgroup_half8x8 -> float8x8).
        simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 s1 = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < p.head_dim; d += 8u) {
            simdgroup_half8x8 a0, a1, bk;
            simdgroup_load(a0, &tg_q[0u * 128u + d], 128ul);
            simdgroup_load(a1, &tg_q[8u * 128u + d], 128ul);
            simdgroup_load(bk, &tg_kv[n0 * 128u + d], 128ul, ulong2(0ul), true);
            simdgroup_multiply_accumulate(s0, a0, bk, s0);
            simdgroup_multiply_accumulate(s1, a1, bk, s1);
        }
        simdgroup_store(s0, &tg_s[0u * 32u + n0], 32ul);
        simdgroup_store(s1, &tg_s[8u * 32u + n0], 32ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Block-skip RelBias + causal/SWA mask + zero-sink online softmax -> half tg_p[16 x 32].
        bool blk_needs_rel = !(min_pos_tile > tg_max_kpos && (min_pos_tile - tg_max_kpos) >= p.rel_extent);
        uint kp_lane = tg_kpos[lane];
        bool slot_in_range = (kv_base + lane < kv_end);
        uint sg_need_rescale = 0u;
        for (uint i = 0u; i < 4u; ++i) {
            uint r = sg * 4u + i;
            if (r < q_cnt) {
                uint pos_m = tg_pos[r];
                bool ok = slot_in_range && (kp_lane <= pos_m) && ((pos_m - kp_lane) < p.window_limit);
                float rel_b = 0.0f;
                if (blk_needs_rel && p.d_rel > 0u) {
                    uint dist = ok ? (pos_m - kp_lane) : 0xFFFFFFFFu;
                    bool do_rel = ok && (dist < p.rel_extent);
                    device const float* rb = do_rel ? (RelBias + ulong(dist) * ulong(p.d_rel)) : nullptr;
                    float rv = r_reg[i];
                    for (uint j = 0u; j < p.d_rel; ++j) {
                        float rj = simd_shuffle(rv, j);
                        if (do_rel) {
                            rel_b = fma(rj, rb[j], rel_b);
                        }
                    }
                }
                float score = ok ? (tg_s[r * 32u + lane] * p.qk_scale + rel_b - tg_sink[r]) : -INFINITY;
                float blk_max = simd_max(score);
                float m_old = tg_m_max[r];
                float m_new = max(m_old, blk_max);
                float alpha = exp(m_old - m_new);
                float w = ok ? exp(score - m_new) : 0.0f;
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

        // Rare rescale path: temporarily reuse dead tg_kv_f (8 KB) only when any row's max grew.
        bool any_rescale = has_o && ((tg_sg_rescale[0] | tg_sg_rescale[1] | tg_sg_rescale[2] | tg_sg_rescale[3]) != 0u);
        if (any_rescale) {
            if (d_base < p.head_dim) {
                for (uint c = 0u; c < 4u; ++c) {
                    uint d_col = d_base + c * 8u;
                    if (d_col >= p.head_dim) { break; }
                    simdgroup_store(o0[c], &tg_kv_f[0u * 128u + d_col], 128ul);
                    simdgroup_store(o1[c], &tg_kv_f[8u * 128u + d_col], 128ul);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 16u; ++r) {
                    float a = tg_alpha[r];
                    if (a != 1.0f) {
                        tg_kv_f[r * 128u + d_base + lane] *= a;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint c = 0u; c < 4u; ++c) {
                    uint d_col = d_base + c * 8u;
                    if (d_col >= p.head_dim) { break; }
                    simdgroup_load(o0[c], &tg_kv_f[0u * 128u + d_col], 128ul);
                    simdgroup_load(o1[c], &tg_kv_f[8u * 128u + d_col], 128ul);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Load full 32 x head_dim V directly as raw half4 into tg_kv.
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

        // Phase 3: Accumulate P @ V directly into register-resident o0[0..3], o1[0..3] (zero tg_o SRAM traffic!).
        if (d_base < p.head_dim) {
            for (uint c = 0u; c < 4u; ++c) {
                uint d_col = d_base + c * 8u;
                if (d_col >= p.head_dim) { break; }
                for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) {
                    simdgroup_half8x8 p0, p1, bv;
                    simdgroup_load(p0, &tg_p[0u * 32u + k_sub], 32ul);
                    simdgroup_load(p1, &tg_p[8u * 32u + k_sub], 32ul);
                    simdgroup_load(bv, &tg_kv[k_sub * 128u + d_col], 128ul);
                    simdgroup_multiply_accumulate(o0[c], p0, bv, o0[c]);
                    simdgroup_multiply_accumulate(o1[c], p1, bv, o1[c]);
                }
            }
        }
        has_o = true;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: spill register-resident O once into dead tg_kv_f, normalize by l_sum, apply sigmoid gate.
    if (d_base < p.head_dim) {
        for (uint c = 0u; c < 4u; ++c) {
            uint d_col = d_base + c * 8u;
            if (d_col >= p.head_dim) { break; }
            simdgroup_store(o0[c], &tg_kv_f[0u * 128u + d_col], 128ul);
            simdgroup_store(o1[c], &tg_kv_f[8u * 128u + d_col], 128ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
        uint r = idx >> 7u;
        uint d = idx & 127u;
        if (r < q_cnt && d < p.head_dim) {
            uint qi = q_base + r;
            uint m = qi / group_size;
            uint h = kh * group_size + (qi - m * group_size);
            ulong out_i = ulong(m) * ulong(q_dim) + ulong(h * p.head_dim + d);
            Out[out_i] = (tg_kv_f[idx] / tg_l_sum[r]) * tv_sigmoid(GateLogits[out_i]);
        }
    }
}
"#;
