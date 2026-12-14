//! High-throughput `dp4a.s32.s32` (`Q8_1` quantized activation x `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` /
//! `Q4_0`) CUDA C++ kernels + on-GPU GGML-to-FP16 dequantizer and batched GGML embedding lookup
//! for `B <= 256` cuBLAS Tensor Core prefill on direct GGUF models (`Qwen2.5-7B-Q4_K_M`, etc.).

/// Header-free SM70–SM120 CUDA C++ source appended to `CUDA_GGUF_KQUANT_SOURCE`.
pub const CUDA_GGUF_DP4A_EXT_SOURCE: &str = r#"
__device__ __forceinline__ int tv_kq_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ uint16_t tv_kq_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// 1. On-the-fly FP32 -> Q8_1 activation quantizer (1 warp = 32 threads per 32-elem block).
// Writes:
//   X_qs[num_blocks32 * 8] : packed int8x4 quantized activations
//   X_d[num_blocks32]      : per-32-elem float scale `amax / 127`
//   X_s[num_blocks32]      : `X_d[b] * sum(q_0..31)` for exact K-Quant `-dmin * m * sum(x)` term
extern "C" __global__ void tv_cuda_quantize_x_q8_1_ggml(
    const float* __restrict__ X,
    int* __restrict__ X_qs,
    float* __restrict__ X_d,
    float* __restrict__ X_s,
    uint32_t k,
    uint32_t num_blocks32)
{
    uint32_t b = blockIdx.x;
    uint32_t lane = threadIdx.x; // 0..31
    if (b >= num_blocks32) return;

    uint32_t idx = b * 32u + lane;
    float v = (idx < k) ? X[idx] : 0.0f;
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int q0 = q;
    int q1 = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    int q2 = __shfl_down_sync(0xFFFFFFFFu, q, 2);
    int q3 = __shfl_down_sync(0xFFFFFFFFu, q, 3);
    if ((lane & 3u) == 0u) {
        uint32_t packed = ((uint32_t)(q0 & 0xFF))
            | (((uint32_t)(q1 & 0xFF)) << 8u)
            | (((uint32_t)(q2 & 0xFF)) << 16u)
            | (((uint32_t)(q3 & 0xFF)) << 24u);
        X_qs[b * 8u + (lane >> 2u)] = (int)packed;
    }

    int sum_q = q;
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 16);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 8);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 4);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
    if (lane == 0u) {
        X_d[b] = d;
        X_s[b] = d * (float)sum_q;
    }
}

__device__ __forceinline__ float tv_dot_q4_k_dp4a(
    const int* __restrict__ X_qs,
    const float* __restrict__ X_d,
    const float* __restrict__ X_s,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t lane)
{
    uint32_t chunk = lane >> 3u; // 0..3
    uint32_t sub = lane & 7u;    // 0..7 (4 bytes = 8 nibbles)
    float acc = 0.0f;

    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 144ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        uint8_t sc0, m0, sc1, m1;
        tv_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
        tv_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);

        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 16u);
        uint32_t q4 = qs32[lane];
        int w_lo = (int)(q4 & 0x0F0F0F0Fu);
        int w_hi = (int)((q4 >> 4u) & 0x0F0F0F0Fu);

        uint32_t b_lo = b * 8u + chunk * 2u;
        uint32_t b_hi = b_lo + 1u;
        int x_lo = X_qs[b_lo * 8u + sub];
        int x_hi = X_qs[b_hi * 8u + sub];

        int id_lo = tv_kq_dp4a(w_lo, x_lo, 0);
        int id_hi = tv_kq_dp4a(w_hi, x_hi, 0);

        acc = fmaf(d * (float)sc0 * X_d[b_lo], (float)id_lo, acc);
        acc = fmaf(d * (float)sc1 * X_d[b_hi], (float)id_hi, acc);
        if (sub == 0u) {
            acc = fmaf(-(dmin * (float)m0), X_s[b_lo], acc);
            acc = fmaf(-(dmin * (float)m1), X_s[b_hi], acc);
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_q5_k_dp4a(
    const int* __restrict__ X_qs,
    const float* __restrict__ X_d,
    const float* __restrict__ X_s,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t lane)
{
    uint32_t chunk = lane >> 3u; // 0..3
    uint32_t sub = lane & 7u;    // 0..7
    uint32_t sh_lo = chunk * 2u;
    uint32_t sh_hi = sh_lo + 1u;
    float acc = 0.0f;

    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 176ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        uint8_t sc0, m0, sc1, m1;
        tv_get_scale_min_k4(sh_lo, blk + 4u, &sc0, &m0);
        tv_get_scale_min_k4(sh_hi, blk + 4u, &sc1, &m1);

        const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16u);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48u);
        uint32_t qh4 = qh32[sub];
        uint32_t q4 = qs32[lane];
        uint32_t hi_lo = ((qh4 >> sh_lo) & 0x01010101u) << 4u;
        uint32_t hi_hi = ((qh4 >> sh_hi) & 0x01010101u) << 4u;
        int w_lo = (int)((q4 & 0x0F0F0F0Fu) | hi_lo);
        int w_hi = (int)(((q4 >> 4u) & 0x0F0F0F0Fu) | hi_hi);

        uint32_t b_lo = b * 8u + sh_lo;
        uint32_t b_hi = b_lo + 1u;
        int x_lo = X_qs[b_lo * 8u + sub];
        int x_hi = X_qs[b_hi * 8u + sub];

        int id_lo = tv_kq_dp4a(w_lo, x_lo, 0);
        int id_hi = tv_kq_dp4a(w_hi, x_hi, 0);

        acc = fmaf(d * (float)sc0 * X_d[b_lo], (float)id_lo, acc);
        acc = fmaf(d * (float)sc1 * X_d[b_hi], (float)id_hi, acc);
        if (sub == 0u) {
            acc = fmaf(-(dmin * (float)m0), X_s[b_lo], acc);
            acc = fmaf(-(dmin * (float)m1), X_s[b_hi], acc);
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_q6_k_dp4a(
    const int* __restrict__ X_qs,
    const float* __restrict__ X_d,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t lane)
{
    const int8_t* x8 = reinterpret_cast<const int8_t*>(X_qs);
    uint32_t is = lane >> 4u;
    float acc = 0.0f;

    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 210ULL;
        const uint8_t* ql_all = blk;
        const uint8_t* qh_all = blk + 128u;
        const uint8_t* sc_all = blk + 192u;
        float d = tv_kq_read_f16_le(blk + 208u);
        uint32_t k_base = b * 256u;

        #pragma unroll
        for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
            const uint8_t* ql = ql_all + half_idx * 64u;
            const uint8_t* qh = qh_all + half_idx * 32u;
            const uint8_t* sc = sc_all + half_idx * 8u;
            uint32_t h_base = k_base + half_idx * 128u;
            uint32_t blk32 = b * 8u + half_idx * 4u;

            uint8_t ql_lo = ql[lane];
            uint8_t ql_hi = ql[lane + 32u];
            uint8_t qh_b = qh[lane];

            int q1 = (int)((ql_lo & 0x0Fu) | (((qh_b >> 0u) & 3u) << 4u)) - 32;
            int q2 = (int)((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32;
            int q3 = (int)((ql_lo >> 4u)   | (((qh_b >> 4u) & 3u) << 4u)) - 32;
            int q4 = (int)((ql_hi >> 4u)   | (((qh_b >> 6u) & 3u) << 4u)) - 32;

            float s0 = (float)((int8_t)sc[is + 0u]) * X_d[blk32 + 0u];
            float s2 = (float)((int8_t)sc[is + 2u]) * X_d[blk32 + 1u];
            float s4 = (float)((int8_t)sc[is + 4u]) * X_d[blk32 + 2u];
            float s6 = (float)((int8_t)sc[is + 6u]) * X_d[blk32 + 3u];

            uint32_t i0 = h_base + lane;
            float sub = fmaf(s0, (float)(q1 * (int)x8[i0]), 0.0f);
            sub = fmaf(s2, (float)(q2 * (int)x8[i0 + 32u]), sub);
            sub = fmaf(s4, (float)(q3 * (int)x8[i0 + 64u]), sub);
            sub = fmaf(s6, (float)(q4 * (int)x8[i0 + 96u]), sub);
            acc = fmaf(d, sub, acc);
        }
    }
    return tv_kq_warp_sum(acc);
}

__device__ __forceinline__ float tv_dot_q8_0_dp4a(
    const int* __restrict__ X_qs,
    const float* __restrict__ X_d,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t lane)
{
    uint32_t total_words = blocks * 8u;
    float acc = 0.0f;
    for (uint32_t w_idx = lane; w_idx < total_words; w_idx += 32u) {
        uint32_t b = w_idx >> 3u;
        uint32_t sub = w_idx & 7u;
        const uint8_t* blk = row_ptr + (uint64_t)b * 34ULL;
        const uint8_t* qp = blk + 2u + sub * 4u;
        uint32_t w4 = (uint32_t)qp[0]
            | ((uint32_t)qp[1] << 8u)
            | ((uint32_t)qp[2] << 16u)
            | ((uint32_t)qp[3] << 24u);
        int idot = tv_kq_dp4a((int)w4, X_qs[w_idx], 0);
        acc = fmaf(tv_kq_read_f16_le(blk) * X_d[b], (float)idot, acc);
    }
    return tv_kq_warp_sum(acc);
}

// 2. High-occupancy 4-warp-per-block dp4a GGML K-Quant GEMV (saturates H100 132 SMs & 5090 170 SMs).
// Launched with grid = (ceil(out_dim / 4), 1, 1), block = (32, 4, 1).
extern "C" __global__ void tv_cuda_ggml_gemv_dp4a(
    const float* __restrict__ X_f32,
    const int* __restrict__ X_qs,
    const float* __restrict__ X_d,
    const float* __restrict__ X_s,
    const uint8_t* __restrict__ W,
    const float* __restrict__ Bias,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes,
    uint32_t has_bias,
    uint32_t add_res)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= out_dim) return;

    const uint8_t* row_ptr = W + (uint64_t)row * (uint64_t)row_bytes;
    float sum;
    if (ggml_type == 12u && (in_dim & 255u) == 0u) {
        sum = tv_dot_q4_k_dp4a(X_qs, X_d, X_s, row_ptr, blocks_per_row, lane);
    } else if (ggml_type == 13u && (in_dim & 255u) == 0u) {
        sum = tv_dot_q5_k_dp4a(X_qs, X_d, X_s, row_ptr, blocks_per_row, lane);
    } else if (ggml_type == 14u && (in_dim & 255u) == 0u) {
        sum = tv_dot_q6_k_dp4a(X_qs, X_d, row_ptr, blocks_per_row, lane);
    } else if (ggml_type == 8u && (in_dim & 31u) == 0u) {
        sum = tv_dot_q8_0_dp4a(X_qs, X_d, row_ptr, blocks_per_row, lane);
    } else {
        sum = tv_dispatch_row_dot(ggml_type, X_f32, row_ptr, blocks_per_row, in_dim, lane);
    }

    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        if (add_res != 0u) sum += Out[row];
        Out[row] = sum;
    }
}

// 3. Zero-division 2D-grid Super-Block GGML -> FP16 matrix dequantizer for cuBLAS Tensor Core
// prefill and multi-slot continuous batching.
// grid = (out_dim, ceil(in_dim / 256), 1), block = (256, 1, 1).
extern "C" __global__ void tv_cuda_ggml_dequant_to_f16(
    const uint8_t* __restrict__ W,
    uint16_t* __restrict__ Out_f16,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t row_bytes)
{
    uint32_t row = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t off = threadIdx.x;
    if (row >= out_dim) return;

    uint32_t col = b * 256u + off;
    const uint8_t* rptr = W + (uint64_t)row * (uint64_t)row_bytes;
    uint64_t out_idx = (uint64_t)row * (uint64_t)in_dim + (uint64_t)col;

    if (ggml_type == 12u) {
        __shared__ float sh_d[8];
        __shared__ float sh_m[8];
        const uint8_t* blk = rptr + (uint64_t)b * 144ULL;
        if (off < 8u) {
            float d = tv_kq_read_f16_le(blk);
            float dmin = tv_kq_read_f16_le(blk + 2u);
            uint8_t sc, m;
            tv_get_scale_min_k4(off, blk + 4u, &sc, &m);
            sh_d[off] = d * (float)sc;
            sh_m[off] = -(dmin * (float)m);
        }
        __syncthreads();
        if (col >= in_dim) return;
        uint32_t chunk = off >> 6u;
        uint32_t rem = off & 63u;
        uint32_t sub = chunk * 2u + (rem >= 32u ? 1u : 0u);
        uint8_t q = blk[16u + chunk * 32u + (rem & 31u)];
        float qv = (rem < 32u) ? (float)(q & 0x0Fu) : (float)(q >> 4u);
        Out_f16[out_idx] = tv_kq_f32_to_f16(fmaf(sh_d[sub], qv, sh_m[sub]));
        return;
    }
    if (ggml_type == 13u) {
        __shared__ float sh_d[8];
        __shared__ float sh_m[8];
        const uint8_t* blk = rptr + (uint64_t)b * 176ULL;
        if (off < 8u) {
            float d = tv_kq_read_f16_le(blk);
            float dmin = tv_kq_read_f16_le(blk + 2u);
            uint8_t sc, m;
            tv_get_scale_min_k4(off, blk + 4u, &sc, &m);
            sh_d[off] = d * (float)sc;
            sh_m[off] = -(dmin * (float)m);
        }
        __syncthreads();
        if (col >= in_dim) return;
        uint32_t chunk = off >> 6u;
        uint32_t rem = off & 63u;
        uint32_t l = rem & 31u;
        uint32_t sub = chunk * 2u + (rem >= 32u ? 1u : 0u);
        uint8_t qh_b = blk[16u + l];
        uint8_t q = blk[48u + chunk * 32u + l];
        uint32_t bit = 1u << sub;
        float qv = (float)(((rem < 32u) ? (q & 0x0Fu) : (q >> 4u)) + (((qh_b & bit) != 0u) ? 16u : 0u));
        Out_f16[out_idx] = tv_kq_f32_to_f16(fmaf(sh_d[sub], qv, sh_m[sub]));
        return;
    }
    if (ggml_type == 14u) {
        __shared__ float sh_sc[16];
        const uint8_t* blk = rptr + (uint64_t)b * 210ULL;
        if (off < 16u) {
            float d = tv_kq_read_f16_le(blk + 208u);
            sh_sc[off] = d * (float)((int8_t)blk[192u + off]);
        }
        __syncthreads();
        if (col >= in_dim) return;
        uint32_t half_idx = off >> 7u;
        uint32_t h_off = off & 127u;
        uint32_t quad = h_off >> 5u;
        uint32_t l = h_off & 31u;
        const uint8_t* ql = blk + half_idx * 64u;
        const uint8_t* qh = blk + 128u + half_idx * 32u;
        uint8_t ql_b = ((quad & 1u) == 0u) ? ql[l] : ql[l + 32u];
        uint32_t low4 = (quad < 2u) ? (uint32_t)(ql_b & 0x0Fu) : (uint32_t)(ql_b >> 4u);
        uint32_t hi2 = ((uint32_t)qh[l] >> (quad * 2u)) & 3u;
        int qv = (int)(low4 | (hi2 << 4u)) - 32;
        uint32_t is = half_idx * 8u + (l >> 4u) + quad * 2u;
        Out_f16[out_idx] = tv_kq_f32_to_f16(sh_sc[is] * (float)qv);
        return;
    }
    if (col >= in_dim) return;
    float v = 0.0f;
    if (ggml_type == 8u) {
        uint32_t b32 = col >> 5u;
        uint32_t j = col & 31u;
        const uint8_t* blk = rptr + (uint64_t)b32 * 34ULL;
        v = tv_kq_read_f16_le(blk) * (float)((int8_t)blk[2u + j]);
    } else if (ggml_type == 2u) {
        uint32_t b32 = col >> 5u;
        uint32_t j = col & 31u;
        const uint8_t* blk = rptr + (uint64_t)b32 * 18ULL;
        float d = tv_kq_read_f16_le(blk);
        uint8_t p = blk[2u + (j & 15u)];
        int q = (j < 16u) ? ((int)(p & 0x0Fu) - 8) : ((int)(p >> 4u) - 8);
        v = d * (float)q;
    } else if (ggml_type == 1u) {
        Out_f16[out_idx] = reinterpret_cast<const uint16_t*>(rptr)[col];
        return;
    } else if (ggml_type == 30u) {
        v = tv_kq_bf16_to_f32(reinterpret_cast<const uint16_t*>(rptr)[col]);
    } else if (ggml_type == 0u) {
        v = reinterpret_cast<const float*>(rptr)[col];
    }
    Out_f16[out_idx] = tv_kq_f32_to_f16(v);
}

// 4. Batched GGML embedding lookup for Direct-GGUF prefill (`M` tokens -> `Hidden[M, hidden_dim]`).
extern "C" __global__ void tv_cuda_ggml_embed_batch(
    const uint8_t* __restrict__ Embed,
    const uint32_t* __restrict__ TokenIds,
    float* __restrict__ Hidden,
    uint32_t ggml_type,
    uint32_t m_len,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t row_bytes)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (gid >= hidden_dim || m >= m_len) return;

    uint32_t token_id = TokenIds[m];
    uint32_t row = (token_id < vocab_size) ? token_id : (vocab_size - 1u);
    const uint8_t* rptr = Embed + (uint64_t)row * (uint64_t)row_bytes;
    float v = 0.0f;
    if (ggml_type == 1u) {
        v = tv_kq_f16_to_f32(reinterpret_cast<const uint16_t*>(rptr)[gid]);
    } else if (ggml_type == 30u) {
        v = tv_kq_bf16_to_f32(reinterpret_cast<const uint16_t*>(rptr)[gid]);
    } else if (ggml_type == 0u) {
        v = reinterpret_cast<const float*>(rptr)[gid];
    } else if (ggml_type == 8u) {
        uint32_t b = gid >> 5u;
        const uint8_t* blk = rptr + (uint64_t)b * 34ULL;
        v = tv_kq_read_f16_le(blk) * (float)((int8_t)blk[2u + (gid & 31u)]);
    } else if (ggml_type == 12u) {
        uint32_t b = gid >> 8u;
        uint32_t off = gid & 255u;
        uint32_t chunk = off >> 6u;
        uint32_t rem = off & 63u;
        const uint8_t* blk = rptr + (uint64_t)b * 144ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        uint8_t sc, m_sc;
        tv_get_scale_min_k4(chunk * 2u + (rem >= 32u ? 1u : 0u), blk + 4u, &sc, &m_sc);
        uint8_t q = blk[16u + chunk * 32u + (rem & 31u)];
        float qv = (rem < 32u) ? (float)(q & 0x0Fu) : (float)(q >> 4u);
        v = fmaf(d * (float)sc, qv, -(dmin * (float)m_sc));
    } else if (ggml_type == 13u) {
        uint32_t b = gid >> 8u;
        uint32_t off = gid & 255u;
        uint32_t chunk = off >> 6u;
        uint32_t rem = off & 63u;
        uint32_t l = rem & 31u;
        const uint8_t* blk = rptr + (uint64_t)b * 176ULL;
        float d = tv_kq_read_f16_le(blk);
        float dmin = tv_kq_read_f16_le(blk + 2u);
        uint8_t sc, m_sc;
        uint32_t sub = chunk * 2u + (rem >= 32u ? 1u : 0u);
        tv_get_scale_min_k4(sub, blk + 4u, &sc, &m_sc);
        uint8_t qh_b = blk[16u + l];
        uint8_t q = blk[48u + chunk * 32u + l];
        float qv = (float)(((rem < 32u) ? (q & 0x0Fu) : (q >> 4u)) + (((qh_b & (1u << sub)) != 0u) ? 16u : 0u));
        v = fmaf(d * (float)sc, qv, -(dmin * (float)m_sc));
    } else if (ggml_type == 14u) {
        uint32_t b = gid >> 8u;
        uint32_t off = gid & 255u;
        uint32_t half_idx = off >> 7u;
        uint32_t h_off = off & 127u;
        uint32_t quad = h_off >> 5u;
        uint32_t l = h_off & 31u;
        const uint8_t* blk = rptr + (uint64_t)b * 210ULL;
        const uint8_t* ql = blk + half_idx * 64u;
        const uint8_t* qh = blk + 128u + half_idx * 32u;
        const uint8_t* sc = blk + 192u + half_idx * 8u;
        float d = tv_kq_read_f16_le(blk + 208u);
        uint8_t ql_b = ((quad & 1u) == 0u) ? ql[l] : ql[l + 32u];
        uint32_t low4 = (quad < 2u) ? (uint32_t)(ql_b & 0x0Fu) : (uint32_t)(ql_b >> 4u);
        uint32_t hi2 = ((uint32_t)qh[l] >> (quad * 2u)) & 3u;
        int qv = (int)(low4 | (hi2 << 4u)) - 32;
        uint32_t is = (l >> 4u) + quad * 2u;
        v = d * (float)((int8_t)sc[is]) * (float)qv;
    } else if (ggml_type == 2u) {
        uint32_t b = gid >> 5u;
        uint32_t j = gid & 31u;
        const uint8_t* blk = rptr + (uint64_t)b * 18ULL;
        float d = tv_kq_read_f16_le(blk);
        uint8_t p = blk[2u + (j & 15u)];
        int q = (j < 16u) ? ((int)(p & 0x0Fu) - 8) : ((int)(p >> 4u) - 8);
        v = d * (float)q;
    }
    Hidden[(uint64_t)m * (uint64_t)hidden_dim + gid] = v;
}

// 5. Pack separate batched Q[M, q_dim], K[M, kv_dim], V[M, kv_dim] into QKV[M, q_dim + 2*kv_dim].
extern "C" __global__ void tv_cuda_pack_qkv_batch(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ QKV,
    uint32_t m_len,
    uint32_t q_dim,
    uint32_t kv_dim)
{
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (col >= qkv_dim || m >= m_len) return;
    float v;
    if (col < q_dim) {
        v = Q[(uint64_t)m * (uint64_t)q_dim + col];
    } else if (col < q_dim + kv_dim) {
        v = K[(uint64_t)m * (uint64_t)kv_dim + (col - q_dim)];
    } else {
        v = V[(uint64_t)m * (uint64_t)kv_dim + (col - q_dim - kv_dim)];
    }
    QKV[(uint64_t)m * (uint64_t)qkv_dim + col] = v;
}
"#;
