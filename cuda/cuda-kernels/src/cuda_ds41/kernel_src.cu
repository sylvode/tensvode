typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_ds41_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16u);
}

__device__ __forceinline__ float tv_ds41_bf16_round(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    uint32_t lsb = (u >> 16u) & 1u;
    u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ float tv_ds41_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = (float)mant * 5.9604644775390625e-8f;
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) return __uint_as_float(sign | 0x7F800000u | (mant << 13u));
    return __uint_as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

__device__ __forceinline__ float tv_ds41_ue8m0_to_f32(uint8_t u) {
    if (u == 255u) return 1.0f;
    if (u == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(((uint32_t)u) << 23u);
}

__device__ __forceinline__ float tv_ds41_fp4_to_f32(uint32_t nib) {
    uint32_t mag = nib & 0x07u;
    float v = (mag <= 4u) ? ((float)mag * 0.5f)
            : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

__device__ __forceinline__ float tv_ds41_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24u;
    uint32_t exp = (uint32_t)((b >> 3u) & 0x0Fu);
    uint32_t man = (uint32_t)(b & 0x07u);
    if (exp == 0u) {
        if (man == 0u) return __uint_as_float(sign);
        float v = (float)man * 0.001953125f;
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (man << 20u));
}

__device__ __forceinline__ uint8_t tv_ds41_f32_to_fp8_e4m3_rne(float x) {
    if (x != x) return 0u;
    uint32_t u = __float_as_uint(x);
    uint8_t sign = (uint8_t)((u >> 24u) & 0x80u);
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        float scaled = ax * 512.0f;
        uint32_t q = (uint32_t)rintf(scaled);
        if (q >= 8u) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)q);
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int32_t e = (int32_t)((au >> 23u) & 0xFFu) - 127 + 7;
    uint32_t m = au & 0x007FFFFFu;
    uint32_t trunc_m = m >> 20u;
    uint32_t rem = m & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (trunc_m & 1u) != 0u)) {
        trunc_m += 1u;
        if (trunc_m == 8u) {
            trunc_m = 0u;
            e += 1;
        }
    }
    if (e >= 15) {
        if (e > 15 || trunc_m > 6u) return (uint8_t)(sign | 0x7Eu);
    }
    if (e <= 0) return sign;
    return (uint8_t)(sign | (((uint32_t)e) << 3u) | trunc_m);
}

__device__ __forceinline__ float tv_ds41_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float tv_ds41_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// 1 warp (32 threads) per 32-element block per token: exact DeepSeek-V4.1 power-of-two FP8 act_quant.
extern "C" __global__ void tv_cuda_ds41_act_quant_fp8_ue8m0(
    const float* __restrict__ X,
    float* __restrict__ Xq,
    uint32_t cols,
    uint32_t m_tokens)
{
    uint32_t m = blockIdx.y;
    if (m >= m_tokens) return;
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t blk = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    uint32_t col = blk * 32u + lane;
    if (blk * 32u >= cols) return;

    uint64_t idx = (uint64_t)m * (uint64_t)cols + (uint64_t)col;
    float v = (col < cols) ? X[idx] : 0.0f;
    float amax = fmaxf(tv_ds41_warp_max(fabsf(v)), 1e-4f);
    uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    int32_t exp = (int32_t)((bits >> 23u) & 0xFFu) - 127 + (((bits & 0x007FFFFFu) != 0u) ? 1 : 0);
    int32_t biased = exp + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    float scale = __uint_as_float(((uint32_t)biased) << 23u);
    float inv_s = 1.0f / scale;
    if (col < cols) {
        float clamped = fminf(fmaxf(v * inv_s, -448.0f), 448.0f);
        uint8_t q = tv_ds41_f32_to_fp8_e4m3_rne(clamped);
        Xq[idx] = tv_ds41_bf16_round(tv_ds41_fp8_e4m3_to_f32(q) * scale);
    }
}

// Batched M=1..8 masked FP8 Block32 + UE8M0 GEMM (1 warp per output row, 128B coalesced u32 loads).
extern "C" __global__ void tv_cuda_ds41_batch_fp8_block32_gemm(
    const uint8_t* __restrict__ Weights,
    const uint8_t* __restrict__ Scales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t m_tokens,
    uint32_t token_mask,
    uint32_t round_bf16)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint32_t s_cols = (cols + 31u) >> 5u;
    const uint8_t* w_row = Weights + (uint64_t)row * (uint64_t)cols;
    const uint8_t* s_row = Scales + (uint64_t)(row >> 5u) * (uint64_t)s_cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((cols & 127u) == 0u) {
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
        uint32_t q_cols = cols >> 2u;
        for (uint32_t q = lane; q < q_cols; q += 32u) {
            uint32_t c0 = q << 2u;
            uint32_t pack = w_u32[q];
            float sc = tv_ds41_ue8m0_to_f32(s_row[c0 >> 5u]);
            float w0 = tv_ds41_fp8_e4m3_to_f32((uint8_t)(pack & 0xFFu)) * sc;
            float w1 = tv_ds41_fp8_e4m3_to_f32((uint8_t)((pack >> 8u) & 0xFFu)) * sc;
            float w2 = tv_ds41_fp8_e4m3_to_f32((uint8_t)((pack >> 16u) & 0xFFu)) * sc;
            float w3 = tv_ds41_fp8_e4m3_to_f32((uint8_t)((pack >> 24u) & 0xFFu)) * sc;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                    uint64_t xb = (uint64_t)m * (uint64_t)cols + (uint64_t)c0;
                    acc[m] = fmaf(w0, X[xb + 0ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL], acc[m]);
                    acc[m] = fmaf(w2, X[xb + 2ULL], acc[m]);
                    acc[m] = fmaf(w3, X[xb + 3ULL], acc[m]);
                }
            }
        }
    } else {
        for (uint32_t blk = 0u; blk < s_cols; ++blk) {
            uint32_t c = (blk << 5u) + lane;
            if (c < cols) {
                float sc = tv_ds41_ue8m0_to_f32(s_row[blk]);
                float w = tv_ds41_fp8_e4m3_to_f32(w_row[c]) * sc;
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                        acc[m] = fmaf(w, X[(uint64_t)m * (uint64_t)cols + (uint64_t)c], acc[m]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
            float s = tv_ds41_warp_sum(acc[m]);
            if (lane == 0u) {
                Y[(uint64_t)m * (uint64_t)rows + (uint64_t)row] =
                    (round_bf16 != 0u) ? tv_ds41_bf16_round(s) : s;
            }
        }
    }
}

// Batched M=1..8 masked MXFP4 (packed I8 E2M1) + UE8M0 GEMM (128B coalesced u32 loads = 8 nibbles/lane).
extern "C" __global__ void tv_cuda_ds41_batch_mxfp4_gemm(
    const uint8_t* __restrict__ Packed,
    const uint8_t* __restrict__ Scales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t m_tokens,
    uint32_t token_mask,
    uint32_t round_bf16)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint32_t p_cols = cols >> 1u;
    uint32_t s_cols = (cols + 31u) >> 5u;
    const uint8_t* p_row = Packed + (uint64_t)row * (uint64_t)p_cols;
    const uint8_t* s_row = Scales + (uint64_t)row * (uint64_t)s_cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((cols & 255u) == 0u) {
        // 4 bytes = 8 FP4 weights inside a single 32-element UE8M0 scale block -> full 128B warp coalescing!
        const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(p_row);
        uint32_t q_cols = p_cols >> 2u;
        for (uint32_t q = lane; q < q_cols; q += 32u) {
            uint32_t c0 = q << 3u;
            uint32_t pack = p_u32[q];
            float sc = tv_ds41_ue8m0_to_f32(s_row[c0 >> 5u]);
            float w0 = tv_ds41_fp4_to_f32((pack >> 0u) & 0x0Fu) * sc;
            float w1 = tv_ds41_fp4_to_f32((pack >> 4u) & 0x0Fu) * sc;
            float w2 = tv_ds41_fp4_to_f32((pack >> 8u) & 0x0Fu) * sc;
            float w3 = tv_ds41_fp4_to_f32((pack >> 12u) & 0x0Fu) * sc;
            float w4 = tv_ds41_fp4_to_f32((pack >> 16u) & 0x0Fu) * sc;
            float w5 = tv_ds41_fp4_to_f32((pack >> 20u) & 0x0Fu) * sc;
            float w6 = tv_ds41_fp4_to_f32((pack >> 24u) & 0x0Fu) * sc;
            float w7 = tv_ds41_fp4_to_f32((pack >> 28u) & 0x0Fu) * sc;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                    uint64_t xb = (uint64_t)m * (uint64_t)cols + (uint64_t)c0;
                    acc[m] = fmaf(w0, X[xb + 0ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL], acc[m]);
                    acc[m] = fmaf(w2, X[xb + 2ULL], acc[m]);
                    acc[m] = fmaf(w3, X[xb + 3ULL], acc[m]);
                    acc[m] = fmaf(w4, X[xb + 4ULL], acc[m]);
                    acc[m] = fmaf(w5, X[xb + 5ULL], acc[m]);
                    acc[m] = fmaf(w6, X[xb + 6ULL], acc[m]);
                    acc[m] = fmaf(w7, X[xb + 7ULL], acc[m]);
                }
            }
        }
    } else {
        for (uint32_t j = lane; j < p_cols; j += 32u) {
            uint32_t c0 = j << 1u;
            uint8_t byte = p_row[j];
            float sc = tv_ds41_ue8m0_to_f32(s_row[c0 >> 5u]);
            float w0 = tv_ds41_fp4_to_f32(byte & 0x0Fu) * sc;
            float w1 = tv_ds41_fp4_to_f32((byte >> 4u) & 0x0Fu) * sc;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                    uint64_t x_base = (uint64_t)m * (uint64_t)cols + (uint64_t)c0;
                    acc[m] = fmaf(w0, X[x_base], acc[m]);
                    acc[m] = fmaf(w1, X[x_base + 1ULL], acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
            float s = tv_ds41_warp_sum(acc[m]);
            if (lane == 0u) {
                Y[(uint64_t)m * (uint64_t)rows + (uint64_t)row] =
                    (round_bf16 != 0u) ? tv_ds41_bf16_round(s) : s;
            }
        }
    }
}

// Batched M=1..8 masked BF16 GEMM (128B coalesced u32 pair loads + multi-token weight reuse).
extern "C" __global__ void tv_cuda_ds41_batch_bf16_gemm(
    const uint16_t* __restrict__ WeightsBf16,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t m_tokens,
    uint32_t token_mask,
    uint32_t round_bf16)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    const uint16_t* w_row = WeightsBf16 + (uint64_t)row * (uint64_t)cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((cols & 63u) == 0u) {
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
        uint32_t p_cols = cols >> 1u;
        for (uint32_t p = lane; p < p_cols; p += 32u) {
            uint32_t pair = w_u32[p];
            float w0 = tv_ds41_bf16_to_f32((uint16_t)(pair & 0xFFFFu));
            float w1 = tv_ds41_bf16_to_f32((uint16_t)(pair >> 16u));
            uint32_t c0 = p << 1u;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                    uint64_t xb = (uint64_t)m * (uint64_t)cols + (uint64_t)c0;
                    acc[m] = fmaf(w0, X[xb], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL], acc[m]);
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < cols; c += 32u) {
            float w = tv_ds41_bf16_to_f32(w_row[c]);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                    acc[m] = fmaf(w, X[(uint64_t)m * (uint64_t)cols + (uint64_t)c], acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
            float s = tv_ds41_warp_sum(acc[m]);
            if (lane == 0u) {
                Y[(uint64_t)m * (uint64_t)rows + (uint64_t)row] =
                    (round_bf16 != 0u) ? tv_ds41_bf16_round(s) : s;
            }
        }
    }
}

// Batched M=1..8 masked Zero-LUT Pure-ALU 4D Hadamard Butterfly IH-4 SWAR GEMM (all 9 half-bit rates).
extern "C" __global__ void tv_cuda_ds41_batch_ih4_swar_gemm(
    const uint32_t* __restrict__ SwarWords,
    const uint16_t* __restrict__ ScalesF16,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t group_size,
    uint32_t bits_per_4,
    uint32_t words_per_row,
    uint32_t groups_per_row,
    uint32_t m_tokens,
    uint32_t token_mask,
    uint32_t round_bf16)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint32_t quads_per_row = cols >> 2u;
    uint32_t quads_per_group = group_size >> 2u;
    bool pow2_grp = (quads_per_group != 0u) && ((quads_per_group & (quads_per_group - 1u)) == 0u);
    uint32_t grp_shift = pow2_grp ? (uint32_t)(__ffs((int32_t)quads_per_group) - 1) : 0u;
    uint32_t code_mask = (1u << bits_per_4) - 1u;

    const uint32_t* row_words = SwarWords + (uint64_t)row * (uint64_t)words_per_row;
    const uint16_t* row_scales = ScalesF16 + (uint64_t)row * (uint64_t)groups_per_row;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (bits_per_4 == 2u) {
        for (uint32_t q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint32_t bit_pos = q_idx << 1u;
            uint32_t code = (row_words[bit_pos >> 5u] >> (bit_pos & 31u)) & 0x3u;
            uint32_t g_idx = pow2_grp ? (q_idx >> grp_shift) : (q_idx / quads_per_group);
            float half_s = 0.5f * tv_ds41_f16_to_f32(row_scales[g_idx]);
            float c0 = (float)(((int32_t)(code & 1u) * 2) - 1);
            float c1 = (float)(((int32_t)((code >> 1u) & 1u) * 2) - 1);
            float w0 = half_s * (c0 + c1);
            float w1 = half_s * (c0 - c1);
            uint32_t x_off = q_idx << 2u;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                    uint64_t xb = (uint64_t)m * (uint64_t)cols + (uint64_t)x_off;
                    acc[m] = fmaf(w0, X[xb + 0ULL] + X[xb + 2ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL] + X[xb + 3ULL], acc[m]);
                }
            }
        }
    } else {
        uint32_t b_hi = (bits_per_4 + 2u) >> 2u;
        uint32_t b_lo = bits_per_4 >> 2u;
        uint32_t shift_lo = b_hi - b_lo;
        uint32_t mask_hi = (1u << b_hi) - 1u;
        uint32_t mask_lo = (1u << b_lo) - 1u;
        int32_t bias_hi = 1 << (int32_t)b_hi;
        int32_t bias_lo = 1 << (int32_t)b_lo;
        uint32_t sh2 = b_hi * 2u;
        uint32_t sh3 = sh2 + b_lo;
        int32_t lo_scale = 1 << (int32_t)shift_lo;

        for (uint32_t q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint32_t bit_pos = q_idx * bits_per_4;
            uint32_t word_idx = bit_pos >> 5u;
            uint32_t bit_off = bit_pos & 31u;
            uint32_t raw = row_words[word_idx] >> bit_off;
            if (bit_off + bits_per_4 > 32u) {
                raw |= row_words[word_idx + 1u] << (32u - bit_off);
            }
            uint32_t code = raw & code_mask;

            int32_t q0 = (int32_t)(code & mask_hi);
            int32_t q1 = (int32_t)((code >> b_hi) & mask_hi);
            int32_t q2 = (int32_t)((code >> sh2) & mask_lo);
            int32_t q3 = (int32_t)((code >> sh3) & mask_lo);

            float c0 = (float)((q0 * 2 + 1) - bias_hi);
            float c1 = (float)((q1 * 2 + 1) - bias_hi);
            float c2 = (float)(((q2 * 2 + 1) - bias_lo) * lo_scale);
            float c3 = (float)(((q3 * 2 + 1) - bias_lo) * lo_scale);

            float t0 = c0 + c1;
            float t1 = c0 - c1;
            float t2 = c2 + c3;
            float t3 = c2 - c3;
            uint32_t g_idx = pow2_grp ? (q_idx >> grp_shift) : (q_idx / quads_per_group);
            float half_s = 0.5f * tv_ds41_f16_to_f32(row_scales[g_idx]);

            float w0 = half_s * (t0 + t2);
            float w1 = half_s * (t1 + t3);
            float w2 = half_s * (t0 - t2);
            float w3 = half_s * (t1 - t3);
            uint32_t x_off = q_idx << 2u;

            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
                    uint64_t xb = (uint64_t)m * (uint64_t)cols + (uint64_t)x_off;
                    acc[m] = fmaf(w0, X[xb + 0ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL], acc[m]);
                    acc[m] = fmaf(w2, X[xb + 2ULL], acc[m]);
                    acc[m] = fmaf(w3, X[xb + 3ULL], acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_tokens && ((token_mask >> m) & 1u) != 0u) {
            float s = tv_ds41_warp_sum(acc[m]);
            if (lane == 0u) {
                Y[(uint64_t)m * (uint64_t)rows + (uint64_t)row] =
                    (round_bf16 != 0u) ? tv_ds41_bf16_round(s) : s;
            }
        }
    }
}

// Fused masked SwiGLU (`silu(min(g, limit)) * clamp(u, -limit, limit) * rw[m]`) + BF16 rounding.
extern "C" __global__ void tv_cuda_ds41_batch_swiglu_mul(
    const float* __restrict__ Gate,
    const float* __restrict__ Up,
    float* __restrict__ Out,
    uint32_t inter,
    uint32_t m_tokens,
    uint32_t token_mask,
    float limit,
    float rw0,
    float rw1,
    float rw2,
    float rw3,
    float rw4,
    float rw5,
    float rw6,
    float rw7)
{
    uint32_t m = blockIdx.y;
    if (m >= m_tokens || ((token_mask >> m) & 1u) == 0u) return;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;

    float rw = (m == 0u) ? rw0
             : (m == 1u) ? rw1
             : (m == 2u) ? rw2
             : (m == 3u) ? rw3
             : (m == 4u) ? rw4
             : (m == 5u) ? rw5
             : (m == 6u) ? rw6
             : rw7;
    uint64_t idx = (uint64_t)m * (uint64_t)inter + (uint64_t)i;
    float g = Gate[idx];
    float u = Up[idx];
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    float silu = g / (1.0f + expf(-g));
    Out[idx] = tv_ds41_bf16_round(silu * u * rw);
}

// Zero buffer `[len]` floats.
extern "C" __global__ void tv_cuda_ds41_zero_f32(float* __restrict__ Dst, uint32_t len) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) Dst[i] = 0.0f;
}

// Accumulate masked `[m_tokens, dim]` expert output `Src` into `Dst`.
extern "C" __global__ void tv_cuda_ds41_batch_accum_add(
    float* __restrict__ Dst,
    const float* __restrict__ Src,
    uint32_t dim,
    uint32_t m_tokens,
    uint32_t token_mask)
{
    uint32_t m = blockIdx.y;
    if (m >= m_tokens || ((token_mask >> m) & 1u) == 0u) return;
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    uint64_t idx = (uint64_t)m * (uint64_t)dim + (uint64_t)d;
    Dst[idx] += Src[idx];
}

// Grouped block-diagonal `wo_a` FP8 Block32+UE8M0 (`[o_groups * o_rank, group_in]`) batched M=1..8.
// Applies bit-exact `bf16(fp8 * scale)` matching `convert.py` & Apple Metal kernels.
extern "C" __global__ void tv_cuda_ds41_batch_wo_a_fp8(
    const uint8_t* __restrict__ Weights,
    const uint8_t* __restrict__ Scales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t o_groups,
    uint32_t o_rank,
    uint32_t group_in,
    uint32_t m_tokens)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t total_rows = o_groups * o_rank;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= total_rows) return;

    uint32_t g = row / o_rank;
    uint32_t x_stride = o_groups * group_in;
    uint32_t x_g_off = g * group_in;
    uint32_t s_cols = (group_in + 31u) >> 5u;
    const uint8_t* w_row = Weights + (uint64_t)row * (uint64_t)group_in;
    const uint8_t* s_row = Scales + (uint64_t)(row >> 5u) * (uint64_t)s_cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((group_in & 127u) == 0u) {
        const uint32_t* w_row_u32 = (const uint32_t*)w_row;
        for (uint32_t c_base = 0u; c_base < group_in; c_base += 128u) {
            uint32_t c0 = c_base + (lane << 2u);
            uint32_t packed = w_row_u32[(c_base >> 2u) + lane];
            float sc = tv_ds41_ue8m0_to_f32(s_row[c0 >> 5u]);
            float w0 = tv_ds41_bf16_round(tv_ds41_fp8_e4m3_to_f32((uint8_t)(packed & 0xFFu)) * sc);
            float w1 = tv_ds41_bf16_round(tv_ds41_fp8_e4m3_to_f32((uint8_t)((packed >> 8u) & 0xFFu)) * sc);
            float w2 = tv_ds41_bf16_round(tv_ds41_fp8_e4m3_to_f32((uint8_t)((packed >> 16u) & 0xFFu)) * sc);
            float w3 = tv_ds41_bf16_round(tv_ds41_fp8_e4m3_to_f32((uint8_t)((packed >> 24u) & 0xFFu)) * sc);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens) {
                    uint64_t xb = (uint64_t)m * (uint64_t)x_stride + (uint64_t)(x_g_off + c0);
                    acc[m] = fmaf(w0, X[xb + 0ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL], acc[m]);
                    acc[m] = fmaf(w2, X[xb + 2ULL], acc[m]);
                    acc[m] = fmaf(w3, X[xb + 3ULL], acc[m]);
                }
            }
        }
    } else {
        for (uint32_t blk = 0u; blk < s_cols; ++blk) {
            uint32_t c = (blk << 5u) + lane;
            if (c < group_in) {
                float sc = tv_ds41_ue8m0_to_f32(s_row[blk]);
                float w = tv_ds41_bf16_round(tv_ds41_fp8_e4m3_to_f32(w_row[c]) * sc);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_tokens) {
                        acc[m] = fmaf(w, X[(uint64_t)m * (uint64_t)x_stride + (uint64_t)(x_g_off + c)], acc[m]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_tokens) {
            float s = tv_ds41_warp_sum(acc[m]);
            if (lane == 0u) {
                Y[(uint64_t)m * (uint64_t)total_rows + (uint64_t)row] = tv_ds41_bf16_round(s);
            }
        }
    }
}


// Grouped block-diagonal `wo_a` BF16 (`[o_groups * o_rank, group_in]`) batched M=1..8.
extern "C" __global__ void tv_cuda_ds41_batch_wo_a_bf16(
    const uint16_t* __restrict__ WeightsBf16,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t o_groups,
    uint32_t o_rank,
    uint32_t group_in,
    uint32_t m_tokens)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t total_rows = o_groups * o_rank;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= total_rows) return;

    uint32_t g = row / o_rank;
    uint32_t x_stride = o_groups * group_in;
    uint32_t x_g_off = g * group_in;
    const uint16_t* w_row = WeightsBf16 + (uint64_t)row * (uint64_t)group_in;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((group_in & 63u) == 0u) {
        const uint32_t* w_row_u32 = (const uint32_t*)w_row;
        for (uint32_t c_base = 0u; c_base < group_in; c_base += 64u) {
            uint32_t c0 = c_base + (lane << 1u);
            uint32_t packed = w_row_u32[(c_base >> 1u) + lane];
            float w0 = tv_ds41_bf16_to_f32((uint16_t)(packed & 0xFFFFu));
            float w1 = tv_ds41_bf16_to_f32((uint16_t)(packed >> 16u));
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens) {
                    uint64_t xb = (uint64_t)m * (uint64_t)x_stride + (uint64_t)(x_g_off + c0);
                    acc[m] = fmaf(w0, X[xb + 0ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL], acc[m]);
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < group_in; c += 32u) {
            float w = tv_ds41_bf16_to_f32(w_row[c]);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens) {
                    acc[m] = fmaf(w, X[(uint64_t)m * (uint64_t)x_stride + (uint64_t)(x_g_off + c)], acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_tokens) {
            float s = tv_ds41_warp_sum(acc[m]);
            if (lane == 0u) {
                Y[(uint64_t)m * (uint64_t)total_rows + (uint64_t)row] = tv_ds41_bf16_round(s);
            }
        }
    }
}


// Grouped block-diagonal `wo_a` Zero-LUT 4D Hadamard Butterfly IH-4 SWAR batched M=1..8.
extern "C" __global__ void tv_cuda_ds41_batch_wo_a_ih4(
    const uint32_t* __restrict__ SwarWords,
    const uint16_t* __restrict__ ScalesF16,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t o_groups,
    uint32_t o_rank,
    uint32_t group_in,
    uint32_t group_size,
    uint32_t bits_per_4,
    uint32_t words_per_row,
    uint32_t groups_per_row,
    uint32_t m_tokens)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t total_rows = o_groups * o_rank;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= total_rows) return;

    uint32_t g = row / o_rank;
    uint32_t x_stride = o_groups * group_in;
    uint32_t x_g_off = g * group_in;
    uint32_t quads_per_row = group_in >> 2u;
    uint32_t quads_per_group = group_size >> 2u;
    bool pow2_grp = (quads_per_group != 0u) && ((quads_per_group & (quads_per_group - 1u)) == 0u);
    uint32_t grp_shift = pow2_grp ? (uint32_t)(__ffs((int32_t)quads_per_group) - 1) : 0u;
    uint32_t code_mask = (1u << bits_per_4) - 1u;

    const uint32_t* row_words = SwarWords + (uint64_t)row * (uint64_t)words_per_row;
    const uint16_t* row_scales = ScalesF16 + (uint64_t)row * (uint64_t)groups_per_row;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (bits_per_4 == 2u) {
        for (uint32_t q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint32_t bit_pos = q_idx << 1u;
            uint32_t code = (row_words[bit_pos >> 5u] >> (bit_pos & 31u)) & 0x3u;
            uint32_t g_idx = pow2_grp ? (q_idx >> grp_shift) : (q_idx / quads_per_group);
            float half_s = 0.5f * tv_ds41_f16_to_f32(row_scales[g_idx]);
            float c0 = (float)(((int32_t)(code & 1u) * 2) - 1);
            float c1 = (float)(((int32_t)((code >> 1u) & 1u) * 2) - 1);
            float w0 = half_s * (c0 + c1);
            float w1 = half_s * (c0 - c1);
            uint32_t x_off = x_g_off + (q_idx << 2u);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens) {
                    uint64_t xb = (uint64_t)m * (uint64_t)x_stride + (uint64_t)x_off;
                    acc[m] = fmaf(w0, X[xb + 0ULL] + X[xb + 2ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL] + X[xb + 3ULL], acc[m]);
                }
            }
        }
    } else {
        uint32_t b_hi = (bits_per_4 + 2u) >> 2u;
        uint32_t b_lo = bits_per_4 >> 2u;
        uint32_t shift_lo = b_hi - b_lo;
        uint32_t mask_hi = (1u << b_hi) - 1u;
        uint32_t mask_lo = (1u << b_lo) - 1u;
        int32_t bias_hi = 1 << (int32_t)b_hi;
        int32_t bias_lo = 1 << (int32_t)b_lo;
        uint32_t sh2 = b_hi * 2u;
        uint32_t sh3 = sh2 + b_lo;
        int32_t lo_scale = 1 << (int32_t)shift_lo;

        for (uint32_t q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint32_t bit_pos = q_idx * bits_per_4;
            uint32_t word_idx = bit_pos >> 5u;
            uint32_t bit_off = bit_pos & 31u;
            uint32_t raw = row_words[word_idx] >> bit_off;
            if (bit_off + bits_per_4 > 32u) {
                raw |= row_words[word_idx + 1u] << (32u - bit_off);
            }
            uint32_t code = raw & code_mask;
            int32_t q0 = (int32_t)(code & mask_hi);
            int32_t q1 = (int32_t)((code >> b_hi) & mask_hi);
            int32_t q2 = (int32_t)((code >> sh2) & mask_lo);
            int32_t q3 = (int32_t)((code >> sh3) & mask_lo);
            float c0 = (float)((q0 * 2 + 1) - bias_hi);
            float c1 = (float)((q1 * 2 + 1) - bias_hi);
            float c2 = (float)(((q2 * 2 + 1) - bias_lo) * lo_scale);
            float c3 = (float)(((q3 * 2 + 1) - bias_lo) * lo_scale);
            float t0 = c0 + c1;
            float t1 = c0 - c1;
            float t2 = c2 + c3;
            float t3 = c2 - c3;
            uint32_t g_idx = pow2_grp ? (q_idx >> grp_shift) : (q_idx / quads_per_group);
            float half_s = 0.5f * tv_ds41_f16_to_f32(row_scales[g_idx]);
            float w0 = half_s * (t0 + t2);
            float w1 = half_s * (t1 + t3);
            float w2 = half_s * (t0 - t2);
            float w3 = half_s * (t1 - t3);
            uint32_t x_off = x_g_off + (q_idx << 2u);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_tokens) {
                    uint64_t xb = (uint64_t)m * (uint64_t)x_stride + (uint64_t)x_off;
                    acc[m] = fmaf(w0, X[xb + 0ULL], acc[m]);
                    acc[m] = fmaf(w1, X[xb + 1ULL], acc[m]);
                    acc[m] = fmaf(w2, X[xb + 2ULL], acc[m]);
                    acc[m] = fmaf(w3, X[xb + 3ULL], acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m < m_tokens) {
            float s = tv_ds41_warp_sum(acc[m]);
            if (lane == 0u) {
                Y[(uint64_t)m * (uint64_t)total_rows + (uint64_t)row] = tv_ds41_bf16_round(s);
            }
        }
    }
}

// --- Zero-Sync 40L Single-Stream & CUDA Graph Device Kernels (Phase 2E CUDA Parity) ---

// Batched RMSNorm + BF16 rounding (`[m_tokens, dim]`) keeping activations strictly on GPU.
extern "C" __global__ void tv_cuda_ds41_rmsnorm_bf16(
    const float* __restrict__ X,
    const float* __restrict__ Weight,
    float* __restrict__ Y,
    uint32_t dim,
    uint32_t m_tokens,
    float eps)
{
    uint32_t m = blockIdx.x;
    if (m >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5u;
    uint32_t n_warps = blockDim.x >> 5u;
    __shared__ float smem[8];

    const float* x_row = X + (uint64_t)m * (uint64_t)dim;
    float* y_row = Y + (uint64_t)m * (uint64_t)dim;

    float sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = x_row[i];
        sq = fmaf(v, v, sq);
    }
    sq = tv_ds41_warp_sum(sq);
    if (lane == 0u) smem[wid] = sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (wid == 0u) {
        float v = (lane < n_warps) ? smem[lane] : 0.0f;
        total_sq = tv_ds41_warp_sum(v);
        if (lane == 0u) smem[0] = rsqrtf(total_sq / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        y_row[i] = tv_ds41_bf16_round(x_row[i] * inv_rms * Weight[i]);
    }
}

// Batched 4-stream Hyper-Connections pre-collapse + RMSNorm (`H4[M, 4, dim] -> Y[M, dim]`).
extern "C" __global__ void tv_cuda_ds41_hc_pre_and_rmsnorm(
    const float* __restrict__ H4,
    const float* __restrict__ PreMix,
    const float* __restrict__ Weight,
    float* __restrict__ Y,
    uint32_t dim,
    uint32_t m_tokens,
    float eps)
{
    uint32_t m = blockIdx.x;
    if (m >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5u;
    uint32_t n_warps = blockDim.x >> 5u;
    __shared__ float smem[8];

    const float* h_base = H4 + (uint64_t)m * 4ULL * (uint64_t)dim;
    const float* pm = PreMix + (uint64_t)m * 4ULL;
    float* y_row = Y + (uint64_t)m * (uint64_t)dim;

    float sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float c = pm[0] * h_base[i]
                + pm[1] * h_base[(uint64_t)dim + i]
                + pm[2] * h_base[2ULL * (uint64_t)dim + i]
                + pm[3] * h_base[3ULL * (uint64_t)dim + i];
        y_row[i] = c;
        sq = fmaf(c, c, sq);
    }
    sq = tv_ds41_warp_sum(sq);
    if (lane == 0u) smem[wid] = sq;
    __syncthreads();

    if (wid == 0u) {
        float v = (lane < n_warps) ? smem[lane] : 0.0f;
        float tot = tv_ds41_warp_sum(v);
        if (lane == 0u) smem[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        y_row[i] = tv_ds41_bf16_round(y_row[i] * inv_rms * Weight[i]);
    }
}

// Batched 4-stream Hyper-Connections post-combine (`H4_out[m, s, d] = sum_k Comb[m, s, k]*H4_in[m, k, d] + Post[m, s]*Sub[m, d]`).
extern "C" __global__ void tv_cuda_ds41_hc_post_comb_bf16(
    const float* __restrict__ H4In,
    const float* __restrict__ SubOut,
    const float* __restrict__ PostMix,
    const float* __restrict__ CombMix,
    float* __restrict__ H4Out,
    uint32_t dim,
    uint32_t m_tokens)
{
    uint32_t m = blockIdx.y;
    if (m >= m_tokens) return;
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;

    const float* hin = H4In + (uint64_t)m * 4ULL * (uint64_t)dim;
    float* hout = H4Out + (uint64_t)m * 4ULL * (uint64_t)dim;
    const float* post = PostMix + (uint64_t)m * 4ULL;
    const float* comb = CombMix + (uint64_t)m * 16ULL;
    float sub = SubOut[(uint64_t)m * (uint64_t)dim + (uint64_t)d];

    float h0 = hin[d];
    float h1 = hin[(uint64_t)dim + d];
    float h2 = hin[2ULL * (uint64_t)dim + d];
    float h3 = hin[3ULL * (uint64_t)dim + d];

    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        float acc = comb[s * 4u + 0u] * h0
                  + comb[s * 4u + 1u] * h1
                  + comb[s * 4u + 2u] * h2
                  + comb[s * 4u + 3u] * h3
                  + post[s] * sub;
        hout[(uint64_t)s * (uint64_t)dim + (uint64_t)d] = tv_ds41_bf16_round(acc);
    }
}

// In-place YaRN tail RoPE over `[m_tokens, n_heads, head_dim]` using precomputed `(sin, cos)` pairs.
extern "C" __global__ void tv_cuda_ds41_rope_inplace(
    float* __restrict__ Data,
    const float* __restrict__ SinCos,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t half_rd,
    uint32_t m_tokens,
    uint32_t inverse)
{
    uint32_t m = blockIdx.z;
    uint32_t h = blockIdx.y;
    uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= m_tokens || h >= n_heads || pair >= half_rd) return;

    uint32_t rope_start = head_dim - (half_rd << 1u);
    uint64_t base = ((uint64_t)m * (uint64_t)n_heads + (uint64_t)h) * (uint64_t)head_dim
                  + (uint64_t)rope_start + (uint64_t)(pair << 1u);
    uint64_t sc_off = ((uint64_t)m * (uint64_t)half_rd + (uint64_t)pair) * 2ULL;
    float s = SinCos[sc_off];
    float c = SinCos[sc_off + 1ULL];
    if (inverse != 0u) s = -s;

    float x0 = Data[base];
    float x1 = Data[base + 1ULL];
    Data[base]        = tv_ds41_bf16_round(x0 * c - x1 * s);
    Data[base + 1ULL] = tv_ds41_bf16_round(x0 * s + x1 * c);
}

// Device-cursor sliding-window ring KV commit (`WindowKv[(d_step_pos[0] + m) % win_size] = NewKv[m]`).
// Reads `d_step_pos[0]` from device memory so captured CUDA Graphs replay across advancing token positions!
extern "C" __global__ void tv_cuda_ds41_kv_ring_commit(
    const float* __restrict__ NewKv,
    float* __restrict__ WindowKv,
    const uint32_t* __restrict__ StepPos,
    uint32_t head_dim,
    uint32_t win_size,
    uint32_t m_tokens)
{
    uint32_t m = blockIdx.y;
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= m_tokens || d >= head_dim || win_size == 0u) return;

    uint32_t slot = (StepPos[0] + m) % win_size;
    WindowKv[(uint64_t)slot * (uint64_t)head_dim + (uint64_t)d] =
        NewKv[(uint64_t)m * (uint64_t)head_dim + (uint64_t)d];
}
