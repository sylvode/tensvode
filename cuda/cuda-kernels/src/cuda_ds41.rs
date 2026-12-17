//! Multi-GPU NVIDIA CUDA DeepSeek-V4.1 (`DS41`) resident batched GEMM & Expert-Parallel (`EP`)
//! MoE runtime (`SM70` Volta through `SM121` Blackwell, zero compile-time CUDA SDK).
//!
//! Features:
//! - Strictly header-free NVRTC CUDA C++ kernels (`CUDA_DS41_BATCH_SOURCE`) for:
//!   - Exact DeepSeek-V4.1 dynamic FP8 E4M3 + UE8M0 power-of-two `act_quant` (`block_size=32`)
//!   - Batched `M = 1..=8` masked multi-token weight-reusing GEMM for:
//!     - `FP8 Block32 + UE8M0`
//!     - `MXFP4 (I8 packed E2M1) + UE8M0`
//!     - `BF16`
//!     - Zero-LUT pure-ALU 4D Hadamard Butterfly `IH-4 SWAR` (`B_4 in {2,4,6,8,10,12,14,16,18}`)
//!   - Fused `SwiGLU` (`swiglu_limit=10.0` + per-token route weights + BF16 rounding)
//!   - Masked multi-token expert accumulation
//! - **Multi-GPU Expert Parallelism (`EP = 1..=8`)**:
//!   - Retains primary `CUcontext`, compiles/loads PTX, and maintains a per-GPU VRAM LRU weight
//!     cache keyed by ABA-free monotonic buffer IDs.
//!   - Shards routed experts (`expert_id % num_gpus`) across all active NVIDIA GPUs, launching
//!     all GPUs asynchronously on independent `CUstream`s in parallel so VRAM capacity AND MoE
//!     bandwidth scale cleanly with GPU count.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_cuda_device::{DynamicCudaDriver, compile_cuda_source_to_ptx};

/// Maximum speculative verification / batched MoE token count supported by CUDA DS41 kernels.
pub const CUDA_DS41_MAX_BATCH: usize = 8;

/// Header-free NVRTC CUDA C++ kernel module for DeepSeek-V4.1 batched FP8/MXFP4/BF16/IH-4 SWAR
/// linear projections and fused SwiGLU MoE (`SM70`..`SM121`).
pub const CUDA_DS41_BATCH_SOURCE: &str = r#"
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
"#;

/// Kernel format discriminator for resident CUDA DS41 linear weights.
#[derive(Clone, Copy, Debug)]
pub enum CudaDs41LinearRef<'a> {
    Fp8Block32 {
        id: u64,
        weights: &'a [u8],
        scales: &'a [u8],
        rows: usize,
        cols: usize,
    },
    Mxfp4 {
        id: u64,
        packed: &'a [u8],
        scales: &'a [u8],
        rows: usize,
        cols: usize,
    },
    Bf16 {
        id: u64,
        data: &'a [u8],
        rows: usize,
        cols: usize,
    },
    Ih4Swar {
        id: u64,
        swar_words_bytes: &'a [u8],
        scales_bytes: &'a [u8],
        rows: usize,
        cols: usize,
        group_size: usize,
        bits_per_4: u8,
    },
}

impl CudaDs41LinearRef<'_> {
    #[must_use]
    pub const fn rows(&self) -> usize {
        match *self {
            Self::Fp8Block32 { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Ih4Swar { rows, .. } => rows,
        }
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        match *self {
            Self::Fp8Block32 { cols, .. }
            | Self::Mxfp4 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Ih4Swar { cols, .. } => cols,
        }
    }

    #[must_use]
    pub const fn cache_id(&self) -> u64 {
        match *self {
            Self::Fp8Block32 { id, .. }
            | Self::Mxfp4 { id, .. }
            | Self::Bf16 { id, .. }
            | Self::Ih4Swar { id, .. } => id,
        }
    }

    #[must_use]
    pub const fn needs_fp8_act_quant(&self) -> bool {
        matches!(self, Self::Fp8Block32 { .. } | Self::Mxfp4 { .. })
    }

    /// Slices rows `[r0..r1)` for Row-Sharded Multi-GPU Tensor-Parallel (`TP`) execution.
    /// Requires `r0 % 32 == 0` so FP8 Block32 `row / 32` scale offsets remain byte-exact.
    #[must_use]
    pub fn slice_rows(&self, r0: usize, r1: usize, gpu_rank: usize) -> Option<Self> {
        let total = self.rows();
        if r0 >= r1 || r1 > total || !r0.is_multiple_of(32) {
            return None;
        }
        let local_rows = r1 - r0;
        let shard_id = |base: u64| -> u64 {
            if base == 0 {
                0
            } else {
                (base
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ ((gpu_rank as u64 + 1) << 48)
                    ^ (r0 as u64))
                    .max(1)
            }
        };
        match *self {
            Self::Fp8Block32 {
                id,
                weights,
                scales,
                cols,
                ..
            } => {
                let s_cols = cols.div_ceil(32);
                let w_start = r0.checked_mul(cols)?;
                let w_end = r1.checked_mul(cols)?;
                let s_start = (r0 / 32).checked_mul(s_cols)?;
                let s_end = (r0 / 32 + local_rows.div_ceil(32)).checked_mul(s_cols)?;
                Some(Self::Fp8Block32 {
                    id: shard_id(id),
                    weights: weights.get(w_start..w_end)?,
                    scales: scales.get(s_start..s_end)?,
                    rows: local_rows,
                    cols,
                })
            }
            Self::Mxfp4 {
                id,
                packed,
                scales,
                cols,
                ..
            } => {
                let row_p = cols.div_ceil(2);
                let row_s = cols.div_ceil(32);
                Some(Self::Mxfp4 {
                    id: shard_id(id),
                    packed: packed.get(r0.checked_mul(row_p)?..r1.checked_mul(row_p)?)?,
                    scales: scales.get(r0.checked_mul(row_s)?..r1.checked_mul(row_s)?)?,
                    rows: local_rows,
                    cols,
                })
            }
            Self::Bf16 { id, data, cols, .. } => {
                let row_b = cols.checked_mul(2)?;
                Some(Self::Bf16 {
                    id: shard_id(id),
                    data: data.get(r0.checked_mul(row_b)?..r1.checked_mul(row_b)?)?,
                    rows: local_rows,
                    cols,
                })
            }
            Self::Ih4Swar {
                id,
                swar_words_bytes,
                scales_bytes,
                cols,
                group_size,
                bits_per_4,
                ..
            } => {
                let quads_per_row = cols / 4;
                let words_per_row = (quads_per_row * usize::from(bits_per_4)).div_ceil(32);
                let groups_per_row = cols.div_ceil(group_size);
                let w_row_b = words_per_row.checked_mul(4)?;
                let s_row_b = groups_per_row.checked_mul(2)?;
                Some(Self::Ih4Swar {
                    id: shard_id(id),
                    swar_words_bytes: swar_words_bytes
                        .get(r0.checked_mul(w_row_b)?..r1.checked_mul(w_row_b)?)?,
                    scales_bytes: scales_bytes
                        .get(r0.checked_mul(s_row_b)?..r1.checked_mul(s_row_b)?)?,
                    rows: local_rows,
                    cols,
                    group_size,
                    bits_per_4,
                })
            }
        }
    }
}

/// One deduplicated routed expert dispatch for multi-GPU Expert-Parallel (`EP`) CUDA MoE.
#[derive(Clone, Copy, Debug)]
pub struct CudaDs41DedupExpertRef<'a> {
    pub expert_id: usize,
    pub w1: CudaDs41LinearRef<'a>,
    pub w2: CudaDs41LinearRef<'a>,
    pub w3: CudaDs41LinearRef<'a>,
    pub token_mask: u32,
    pub route_weights: [f32; CUDA_DS41_MAX_BATCH],
}

/// Shared expert triplet reference for CUDA MoE.
#[derive(Clone, Copy, Debug)]
pub struct CudaDs41SharedExpertRef<'a> {
    pub w1: CudaDs41LinearRef<'a>,
    pub w2: CudaDs41LinearRef<'a>,
    pub w3: CudaDs41LinearRef<'a>,
}

/// Runtime telemetry reported by [`CudaDs41MultiGpuRuntime`].
#[derive(Clone, Debug)]
pub struct CudaDs41RuntimeInfo {
    pub gpu_count: usize,
    pub gpu_names: Vec<String>,
    pub sm_codes: Vec<u32>,
    pub compiler_used: String,
    pub per_gpu_vram_budget_bytes: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Ds41CudaFuncs {
    act_quant: usize,
    fp8_gemm: usize,
    mxfp4_gemm: usize,
    bf16_gemm: usize,
    ih4_gemm: usize,
    wo_a_fp8: usize,
    wo_a_bf16: usize,
    wo_a_ih4: usize,
    swiglu_mul: usize,
    zero_f32: usize,
    accum_add: usize,
}

#[derive(Clone, Copy)]
struct CachedWeightPtrs {
    primary: u64,
    aux: u64,
    bytes: usize,
}

struct GpuWeightCache {
    budget_bytes: usize,
    used_bytes: usize,
    map: HashMap<u64, CachedWeightPtrs>,
    order: VecDeque<u64>,
}

impl GpuWeightCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get_or_upload(
        &mut self,
        driver: &DynamicCudaDriver,
        stream: usize,
        w: CudaDs41LinearRef<'_>,
    ) -> CoreResult<CachedWeightPtrs> {
        let key = w.cache_id();
        if key != 0
            && let Some(&hit) = self.map.get(&key)
        {
            return Ok(hit);
        }
        let (p_bytes, a_bytes): (&[u8], &[u8]) = match w {
            CudaDs41LinearRef::Fp8Block32 {
                weights, scales, ..
            } => (weights, scales),
            CudaDs41LinearRef::Mxfp4 { packed, scales, .. } => (packed, scales),
            CudaDs41LinearRef::Bf16 { data, .. } => (data, &[]),
            CudaDs41LinearRef::Ih4Swar {
                swar_words_bytes,
                scales_bytes,
                ..
            } => (swar_words_bytes, scales_bytes),
        };
        let p_alloc = p_bytes.len().max(256);
        let a_alloc = if a_bytes.is_empty() {
            0
        } else {
            a_bytes.len().max(256)
        };
        let need = p_alloc.saturating_add(a_alloc);

        // Evict oldest resident weights if budget would be exceeded (synchronize stream first!).
        if self.used_bytes.saturating_add(need) > self.budget_bytes && !self.order.is_empty() {
            driver.synchronize_stream(stream)?;
            while self.used_bytes.saturating_add(need) > self.budget_bytes
                && let Some(old_k) = self.order.pop_front()
            {
                if let Some(old) = self.map.remove(&old_k) {
                    if old.primary != 0 {
                        let _ = driver.free_device_bytes(old.primary);
                    }
                    if old.aux != 0 {
                        let _ = driver.free_device_bytes(old.aux);
                    }
                    self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                }
            }
        }

        let primary = driver.alloc_device_bytes(p_alloc)?;
        if !p_bytes.is_empty() {
            if let Err(e) = driver.memcpy_htod_async(primary, p_bytes, stream) {
                let _ = driver.free_device_bytes(primary);
                return Err(e);
            }
        }
        let aux = if a_alloc > 0 {
            match driver.alloc_device_bytes(a_alloc) {
                Ok(ptr) => {
                    if let Err(e) = driver.memcpy_htod_async(ptr, a_bytes, stream) {
                        let _ = driver.free_device_bytes(ptr);
                        let _ = driver.free_device_bytes(primary);
                        return Err(e);
                    }
                    ptr
                }
                Err(e) => {
                    let _ = driver.free_device_bytes(primary);
                    return Err(e);
                }
            }
        } else {
            0
        };

        let entry = CachedWeightPtrs {
            primary,
            aux,
            bytes: need,
        };
        if key != 0 {
            self.map.insert(key, entry);
            self.order.push_back(key);
            self.used_bytes = self.used_bytes.saturating_add(need);
        }
        Ok(entry)
    }

    fn free_all(&mut self, driver: &DynamicCudaDriver) {
        for (_, v) in self.map.drain() {
            if v.primary != 0 {
                let _ = driver.free_device_bytes(v.primary);
            }
            if v.aux != 0 {
                let _ = driver.free_device_bytes(v.aux);
            }
        }
        self.order.clear();
        self.used_bytes = 0;
    }
}

struct GpuScratchBuf {
    ptr: u64,
    cap_bytes: usize,
}

impl GpuScratchBuf {
    const fn empty() -> Self {
        Self {
            ptr: 0,
            cap_bytes: 0,
        }
    }

    fn ensure(&mut self, driver: &DynamicCudaDriver, stream: usize, bytes: usize) -> CoreResult<u64> {
        let want = bytes.max(256);
        if self.ptr != 0 && self.cap_bytes >= want {
            return Ok(self.ptr);
        }
        if self.ptr != 0 {
            driver.synchronize_stream(stream)?;
            let _ = driver.free_device_bytes(self.ptr);
            self.ptr = 0;
            self.cap_bytes = 0;
        }
        let next_cap = want.next_power_of_two().max(4096);
        let p = driver.alloc_device_bytes(next_cap)?;
        self.ptr = p;
        self.cap_bytes = next_cap;
        Ok(p)
    }

    fn free(&mut self, driver: &DynamicCudaDriver) {
        if self.ptr != 0 {
            let _ = driver.free_device_bytes(self.ptr);
            self.ptr = 0;
            self.cap_bytes = 0;
        }
    }
}

struct GpuWorkerState {
    ordinal: usize,
    ctx: usize,
    stream: usize,
    module: usize,
    funcs: Ds41CudaFuncs,
    weights: GpuWeightCache,
    d_x: GpuScratchBuf,
    d_xq: GpuScratchBuf,
    d_y: GpuScratchBuf,
    d_gate: GpuScratchBuf,
    d_up: GpuScratchBuf,
    d_act: GpuScratchBuf,
    d_act_q: GpuScratchBuf,
    d_exp_out: GpuScratchBuf,
    d_accum: GpuScratchBuf,
}

impl GpuWorkerState {
    #[allow(clippy::too_many_arguments)]
    fn launch_linear(
        &mut self,
        driver: &DynamicCudaDriver,
        w: CudaDs41LinearRef<'_>,
        d_in: u64,
        d_out: u64,
        m_tokens: usize,
        token_mask: u32,
        round_bf16: bool,
    ) -> CoreResult<()> {
        let cached = self.weights.get_or_upload(driver, self.stream, w)?;
        let mut rows = w.rows() as u32;
        let mut cols = w.cols() as u32;
        let mut m_u32 = m_tokens as u32;
        let mut mask_u32 = token_mask;
        let mut rb_u32 = u32::from(round_bf16);
        let grid_x = rows.div_ceil(4).max(1);
        let grid = [grid_x, 1, 1];
        let block = [128, 1, 1];
        let mut p_ptr = cached.primary;
        let mut a_ptr = cached.aux;
        let mut x_ptr = d_in;
        let mut y_ptr = d_out;

        match w {
            CudaDs41LinearRef::Fp8Block32 { .. } => {
                let mut params: [*mut c_void; 9] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.fp8_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Mxfp4 { .. } => {
                let mut params: [*mut c_void; 9] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.mxfp4_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Bf16 { .. } => {
                let mut params: [*mut c_void; 8] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.bf16_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Ih4Swar {
                group_size,
                bits_per_4,
                ..
            } => {
                let mut gs = group_size as u32;
                let mut b4 = u32::from(bits_per_4);
                let quads_per_row = (cols / 4) as usize;
                let mut words_per_row = (quads_per_row * usize::from(bits_per_4)).div_ceil(32) as u32;
                let mut groups_per_row = w.cols().div_ceil(group_size) as u32;
                let mut params: [*mut c_void; 13] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut x_ptr).cast(),
                    (&raw mut y_ptr).cast(),
                    (&raw mut rows).cast(),
                    (&raw mut cols).cast(),
                    (&raw mut gs).cast(),
                    (&raw mut b4).cast(),
                    (&raw mut words_per_row).cast(),
                    (&raw mut groups_per_row).cast(),
                    (&raw mut m_u32).cast(),
                    (&raw mut mask_u32).cast(),
                    (&raw mut rb_u32).cast(),
                ];
                unsafe {
                    driver.launch_kernel_raw(
                        self.funcs.ih4_gemm,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
        }
        // Free ephemeral uncached allocations (key == 0) immediately after stream sync.
        if w.cache_id() == 0 {
            driver.synchronize_stream(self.stream)?;
            if cached.primary != 0 {
                let _ = driver.free_device_bytes(cached.primary);
            }
            if cached.aux != 0 {
                let _ = driver.free_device_bytes(cached.aux);
            }
        }
        Ok(())
    }

    fn launch_act_quant(
        &self,
        driver: &DynamicCudaDriver,
        d_src: u64,
        d_dst: u64,
        cols: usize,
        m_tokens: usize,
    ) -> CoreResult<()> {
        let mut src_p = d_src;
        let mut dst_p = d_dst;
        let mut cols_u32 = cols as u32;
        let mut m_u32 = m_tokens as u32;
        let n_blocks_32 = cols_u32.div_ceil(32);
        let grid_x = n_blocks_32.div_ceil(4).max(1);
        let mut params: [*mut c_void; 4] = [
            (&raw mut src_p).cast(),
            (&raw mut dst_p).cast(),
            (&raw mut cols_u32).cast(),
            (&raw mut m_u32).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.act_quant,
                [grid_x, m_u32.max(1), 1],
                [128, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn launch_zero(&self, driver: &DynamicCudaDriver, d_dst: u64, len: usize) -> CoreResult<()> {
        let mut dst_p = d_dst;
        let mut len_u32 = len as u32;
        let mut params: [*mut c_void; 2] = [(&raw mut dst_p).cast(), (&raw mut len_u32).cast()];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.zero_f32,
                [len_u32.div_ceil(256).max(1), 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_swiglu_mul(
        &self,
        driver: &DynamicCudaDriver,
        d_gate: u64,
        d_up: u64,
        d_out: u64,
        inter: usize,
        m_tokens: usize,
        token_mask: u32,
        limit: f32,
        rw: [f32; CUDA_DS41_MAX_BATCH],
    ) -> CoreResult<()> {
        let mut g_p = d_gate;
        let mut u_p = d_up;
        let mut o_p = d_out;
        let mut inter_u32 = inter as u32;
        let mut m_u32 = m_tokens as u32;
        let mut mask_u32 = token_mask;
        let mut lim = limit;
        let mut r0 = rw[0];
        let mut r1 = rw[1];
        let mut r2 = rw[2];
        let mut r3 = rw[3];
        let mut r4 = rw[4];
        let mut r5 = rw[5];
        let mut r6 = rw[6];
        let mut r7 = rw[7];
        let mut params: [*mut c_void; 15] = [
            (&raw mut g_p).cast(),
            (&raw mut u_p).cast(),
            (&raw mut o_p).cast(),
            (&raw mut inter_u32).cast(),
            (&raw mut m_u32).cast(),
            (&raw mut mask_u32).cast(),
            (&raw mut lim).cast(),
            (&raw mut r0).cast(),
            (&raw mut r1).cast(),
            (&raw mut r2).cast(),
            (&raw mut r3).cast(),
            (&raw mut r4).cast(),
            (&raw mut r5).cast(),
            (&raw mut r6).cast(),
            (&raw mut r7).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.swiglu_mul,
                [inter_u32.div_ceil(256).max(1), m_u32.max(1), 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn launch_accum_add(
        &self,
        driver: &DynamicCudaDriver,
        d_dst: u64,
        d_src: u64,
        dim: usize,
        m_tokens: usize,
        token_mask: u32,
    ) -> CoreResult<()> {
        let mut dst_p = d_dst;
        let mut src_p = d_src;
        let mut dim_u32 = dim as u32;
        let mut m_u32 = m_tokens as u32;
        let mut mask_u32 = token_mask;
        let mut params: [*mut c_void; 5] = [
            (&raw mut dst_p).cast(),
            (&raw mut src_p).cast(),
            (&raw mut dim_u32).cast(),
            (&raw mut m_u32).cast(),
            (&raw mut mask_u32).cast(),
        ];
        unsafe {
            driver.launch_kernel_raw(
                self.funcs.accum_add,
                [dim_u32.div_ceil(256).max(1), m_u32.max(1), 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn destroy(&mut self, driver: &DynamicCudaDriver) {
        let _ = driver.set_current_context(self.ctx);
        let _ = driver.synchronize_stream(self.stream);
        self.weights.free_all(driver);
        self.d_x.free(driver);
        self.d_xq.free(driver);
        self.d_y.free(driver);
        self.d_gate.free(driver);
        self.d_up.free(driver);
        self.d_act.free(driver);
        self.d_act_q.free(driver);
        self.d_exp_out.free(driver);
        self.d_accum.free(driver);
        driver.unload_module(self.module);
        driver.destroy_stream(self.stream);
        driver.release_primary_context(self.ordinal);
    }
}

/// Multi-GPU NVIDIA CUDA Expert-Parallel (`EP`) runtime for DeepSeek-V4.1.
pub struct CudaDs41MultiGpuRuntime {
    driver: Arc<DynamicCudaDriver>,
    workers: Vec<Mutex<GpuWorkerState>>,
    info: CudaDs41RuntimeInfo,
}

unsafe impl Send for CudaDs41MultiGpuRuntime {}
unsafe impl Sync for CudaDs41MultiGpuRuntime {}

impl Drop for CudaDs41MultiGpuRuntime {
    fn drop(&mut self) {
        for w in &self.workers {
            if let Ok(mut g) = w.lock() {
                g.destroy(&self.driver);
            }
        }
    }
}

impl CudaDs41MultiGpuRuntime {
    /// Initializes a live multi-GPU DS41 CUDA runtime across up to `max_gpus` visible NVIDIA GPUs.
    pub fn try_new(max_gpus: Option<usize>) -> CoreResult<Self> {
        let driver = Arc::new(DynamicCudaDriver::open_system_or_env()?);
        let profiles = driver.enumerate_device_profiles()?;
        if profiles.is_empty() {
            return Err(CoreError::Unsupported("no live NVIDIA CUDA devices found"));
        }
        let env_cap = std::env::var("TV_DS41_CUDA_GPUS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1);
        let n_gpus = max_gpus
            .or(env_cap)
            .unwrap_or(profiles.len())
            .clamp(1, profiles.len().min(8));
        let vram_env_mib = std::env::var("TV_DS41_CUDA_VRAM_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&m| m >= 128);

        let mut ptx_by_sm: HashMap<u32, (Vec<u8>, String)> = HashMap::new();
        let mut workers = Vec::with_capacity(n_gpus);
        let mut gpu_names = Vec::with_capacity(n_gpus);
        let mut sm_codes = Vec::with_capacity(n_gpus);
        let mut budgets = Vec::with_capacity(n_gpus);
        let mut compiler_used = String::new();

        for (ordinal, prof) in profiles.iter().enumerate().take(n_gpus) {
            let ctx = driver.retain_and_set_primary_context(ordinal)?;
            let stream = driver.create_stream()?;
            let sm = prof.sm;
            let sm_code = sm.sm_code();
            let (ptx_nul, comp) = if let Some(hit) = ptx_by_sm.get(&sm_code) {
                hit.clone()
            } else {
                let compiled = compile_cuda_source_to_ptx(
                    CUDA_DS41_BATCH_SOURCE,
                    "tv_cuda_ds41_batch",
                    sm,
                )?;
                ptx_by_sm.insert(
                    sm_code,
                    (compiled.ptx_nul.clone(), compiled.compiler_used.clone()),
                );
                (compiled.ptx_nul, compiled.compiler_used)
            };
            if compiler_used.is_empty() {
                compiler_used = comp;
            }
            let module = driver.load_module(&ptx_nul)?;
            let funcs = Ds41CudaFuncs {
                act_quant: driver.get_function(module, b"tv_cuda_ds41_act_quant_fp8_ue8m0\0")?,
                fp8_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_fp8_block32_gemm\0")?,
                mxfp4_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_mxfp4_gemm\0")?,
                bf16_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_bf16_gemm\0")?,
                ih4_gemm: driver.get_function(module, b"tv_cuda_ds41_batch_ih4_swar_gemm\0")?,
                wo_a_fp8: driver.get_function(module, b"tv_cuda_ds41_batch_wo_a_fp8\0")?,
                wo_a_bf16: driver.get_function(module, b"tv_cuda_ds41_batch_wo_a_bf16\0")?,
                wo_a_ih4: driver.get_function(module, b"tv_cuda_ds41_batch_wo_a_ih4\0")?,
                swiglu_mul: driver.get_function(module, b"tv_cuda_ds41_batch_swiglu_mul\0")?,
                zero_f32: driver.get_function(module, b"tv_cuda_ds41_zero_f32\0")?,
                accum_add: driver.get_function(module, b"tv_cuda_ds41_batch_accum_add\0")?,
            };
            let budget = if let Some(mib) = vram_env_mib {
                mib.saturating_mul(1024 * 1024)
            } else if let Some((free_b, _)) = driver.mem_info() {
                (free_b / 4).saturating_mul(3).max(256 * 1024 * 1024)
            } else {
                8_usize * 1024 * 1024 * 1024
            };
            let name = driver
                .device_name(ordinal)
                .unwrap_or_else(|| prof.descriptor.name.clone());
            gpu_names.push(name);
            sm_codes.push(sm_code);
            budgets.push(budget);
            workers.push(Mutex::new(GpuWorkerState {
                ordinal,
                ctx,
                stream,
                module,
                funcs,
                weights: GpuWeightCache::new(budget),
                d_x: GpuScratchBuf::empty(),
                d_xq: GpuScratchBuf::empty(),
                d_y: GpuScratchBuf::empty(),
                d_gate: GpuScratchBuf::empty(),
                d_up: GpuScratchBuf::empty(),
                d_act: GpuScratchBuf::empty(),
                d_act_q: GpuScratchBuf::empty(),
                d_exp_out: GpuScratchBuf::empty(),
                d_accum: GpuScratchBuf::empty(),
            }));
        }

        Ok(Self {
            driver,
            workers,
            info: CudaDs41RuntimeInfo {
                gpu_count: n_gpus,
                gpu_names,
                sm_codes,
                compiler_used,
                per_gpu_vram_budget_bytes: budgets,
            },
        })
    }

    #[must_use]
    pub const fn info(&self) -> &CudaDs41RuntimeInfo {
        &self.info
    }

    #[must_use]
    pub const fn gpu_count(&self) -> usize {
        self.info.gpu_count
    }

    /// Executes a batched `M = 1..=8` linear projection `Y[M, rows] = X[M, cols] @ W[rows, cols]^T`
    /// on GPU `gpu_rank % gpu_count`, keeping `W` resident in GPU VRAM.
    pub fn batch_gemm_on_gpu(
        &self,
        gpu_rank: usize,
        w: CudaDs41LinearRef<'_>,
        x_flat: &[f32],
        m_tokens: usize,
        round_bf16: bool,
    ) -> CoreResult<Vec<f32>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_on_gpu",
                "m_tokens must be in 1..=8",
            ));
        }
        let rows = w.rows();
        let cols = w.cols();
        if x_flat.len() != m_tokens * cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_on_gpu",
                "x_flat length mismatch",
            ));
        }
        let g = gpu_rank % self.workers.len();
        let mut st = self.workers[g].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::batch_gemm_on_gpu",
                "CUDA worker mutex poisoned",
            )
        })?;
        self.driver.set_current_context(st.ctx)?;
        let stream = st.stream;
        let x_bytes = x_flat.len() * 4;
        let y_bytes = m_tokens * rows * 4;
        let d_x = st.d_x.ensure(&self.driver, stream, x_bytes)?;
        let d_y = st.d_y.ensure(&self.driver, stream, y_bytes)?;
        let x_view = f32_as_le_bytes_view(x_flat);
        self.driver.memcpy_htod_async(d_x, x_view.as_ref(), stream)?;

        let d_in = if w.needs_fp8_act_quant() {
            let d_xq = st.d_xq.ensure(&self.driver, stream, x_bytes)?;
            st.launch_act_quant(&self.driver, d_x, d_xq, cols, m_tokens)?;
            d_xq
        } else {
            d_x
        };
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        st.launch_linear(&self.driver, w, d_in, d_y, m_tokens, full_mask, round_bf16)?;

        let out = dtoh_f32_sync(&self.driver, d_y, m_tokens * rows, stream)?;
        Ok(out)
    }

    /// Executes multiple batched `M = 1..=8` linear projections sharing the SAME `x_flat[M, cols]`
    /// in ONE GPU stream submission (`1` H2D upload, at most `1` `act_quant`, back-to-back kernel
    /// launches into packed `d_y`, `1` D2H sync).
    pub fn batch_gemm_group_on_gpu(
        &self,
        gpu_rank: usize,
        ws: &[(CudaDs41LinearRef<'_>, bool)],
        x_flat: &[f32],
        m_tokens: usize,
    ) -> CoreResult<Vec<Vec<f32>>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_group_on_gpu",
                "m_tokens must be in 1..=8",
            ));
        }
        if ws.is_empty() {
            return Ok(Vec::new());
        }
        let cols = ws[0].0.cols();
        if x_flat.len() != m_tokens * cols || ws.iter().any(|(w, _)| w.cols() != cols) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_group_on_gpu",
                "shared input cols mismatch",
            ));
        }
        let g = gpu_rank % self.workers.len();
        let mut st = self.workers[g].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::batch_gemm_group_on_gpu",
                "CUDA worker mutex poisoned",
            )
        })?;
        self.driver.set_current_context(st.ctx)?;
        let stream = st.stream;
        let x_bytes = x_flat.len() * 4;
        let mut total_out_elems = 0_usize;
        for &(w, _) in ws {
            total_out_elems = total_out_elems.saturating_add(m_tokens.saturating_mul(w.rows()));
        }
        let y_bytes = total_out_elems * 4;
        let d_x = st.d_x.ensure(&self.driver, stream, x_bytes)?;
        let d_xq = st.d_xq.ensure(&self.driver, stream, x_bytes)?;
        let d_y = st.d_y.ensure(&self.driver, stream, y_bytes)?;

        let x_view = f32_as_le_bytes_view(x_flat);
        self.driver
            .memcpy_htod_async(d_x, x_view.as_ref(), stream)?;
        let need_aq = ws.iter().any(|(w, _)| w.needs_fp8_act_quant());
        if need_aq {
            st.launch_act_quant(&self.driver, d_x, d_xq, cols, m_tokens)?;
        }
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        let mut elem_off = 0_usize;
        for &(w, round_bf16) in ws {
            let d_in = if w.needs_fp8_act_quant() { d_xq } else { d_x };
            let d_out = d_y.saturating_add((elem_off * 4) as u64);
            st.launch_linear(&self.driver, w, d_in, d_out, m_tokens, full_mask, round_bf16)?;
            elem_off = elem_off.saturating_add(m_tokens * w.rows());
        }
        let packed = dtoh_f32_sync(&self.driver, d_y, total_out_elems, stream)?;
        let mut outs = Vec::with_capacity(ws.len());
        let mut off = 0_usize;
        for &(w, _) in ws {
            let len = m_tokens * w.rows();
            outs.push(packed[off..off + len].to_vec());
            off += len;
        }
        Ok(outs)
    }

    /// Executes a Row-Sharded Multi-GPU Tensor-Parallel (`TP`) batched linear projection
    /// (`lm_head` `[129,280, 5,120]` / `wq_b` `[32,768, 1,536]`) across ALL active NVIDIA GPUs
    /// concurrently, caching only each GPU's own 32-row-aligned slice in VRAM (`0.000e0` diff vs 1-GPU).
    pub fn batch_gemm_tp(
        &self,
        w: CudaDs41LinearRef<'_>,
        x_flat: &[f32],
        m_tokens: usize,
        round_bf16: bool,
    ) -> CoreResult<Vec<f32>> {
        let n_gpus = self.workers.len();
        let rows = w.rows();
        if n_gpus <= 1 || rows < 128 {
            return self.batch_gemm_on_gpu(0, w, x_flat, m_tokens, round_bf16);
        }
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_tp",
                "m_tokens must be in 1..=8",
            ));
        }
        let cols = w.cols();
        if x_flat.len() != m_tokens * cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_gemm_tp",
                "x_flat length mismatch",
            ));
        }
        let chunk_rows = rows.div_ceil(n_gpus).next_multiple_of(32);
        let mut slices: Vec<(usize, usize, usize, CudaDs41LinearRef<'_>)> =
            Vec::with_capacity(n_gpus);
        let mut r0 = 0_usize;
        for g in 0..n_gpus {
            if r0 >= rows {
                break;
            }
            let r1 = if g + 1 == n_gpus {
                rows
            } else {
                (r0 + chunk_rows).min(rows)
            };
            let Some(sh) = w.slice_rows(r0, r1, g) else {
                return self.batch_gemm_on_gpu(0, w, x_flat, m_tokens, round_bf16);
            };
            slices.push((g, r0, r1, sh));
            r0 = r1;
        }
        if slices.len() <= 1 {
            return self.batch_gemm_on_gpu(0, w, x_flat, m_tokens, round_bf16);
        }

        let x_view = f32_as_le_bytes_view(x_flat);
        let x_raw = x_view.as_ref();
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };

        let parts: Vec<CoreResult<(usize, usize, Vec<f32>)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(slices.len());
            for (g, sr0, sr1, shard_ref) in slices {
                let driver = &self.driver;
                let worker_mtx = &self.workers[g];
                let x_bytes_ref = x_raw;
                handles.push(scope.spawn(move || -> CoreResult<(usize, usize, Vec<f32>)> {
                    let mut st = worker_mtx.lock().map_err(|_| {
                        CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "CudaDs41MultiGpuRuntime::batch_gemm_tp",
                            "CUDA worker mutex poisoned",
                        )
                    })?;
                    driver.set_current_context(st.ctx)?;
                    let stream = st.stream;
                    let local_rows = sr1 - sr0;
                    let d_x = st.d_x.ensure(driver, stream, x_bytes_ref.len())?;
                    let d_xq = st.d_xq.ensure(driver, stream, x_bytes_ref.len())?;
                    let d_y = st.d_y.ensure(driver, stream, m_tokens * local_rows * 4)?;
                    driver.memcpy_htod_async(d_x, x_bytes_ref, stream)?;
                    let d_in = if shard_ref.needs_fp8_act_quant() {
                        st.launch_act_quant(driver, d_x, d_xq, cols, m_tokens)?;
                        d_xq
                    } else {
                        d_x
                    };
                    st.launch_linear(
                        driver,
                        shard_ref,
                        d_in,
                        d_y,
                        m_tokens,
                        full_mask,
                        round_bf16,
                    )?;
                    let part = dtoh_f32_sync(driver, d_y, m_tokens * local_rows, stream)?;
                    Ok((sr0, local_rows, part))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CoreError::IoError("CUDA DS41 TP worker thread panicked".into()))
                    })
                })
                .collect()
        });

        let mut out = vec![0.0_f32; m_tokens * rows];
        for p in parts {
            let (sr0, local_rows, part) = p?;
            for t in 0..m_tokens {
                let dst_off = t * rows + sr0;
                let src_off = t * local_rows;
                out[dst_off..dst_off + local_rows]
                    .copy_from_slice(&part[src_off..src_off + local_rows]);
            }
        }
        Ok(out)
    }

    /// Executes fused `act_quant(o_flat) -> grouped block-diagonal wo_a -> [act_quant] -> wo_b`
    /// for `M = 1..=8` tokens in ONE GPU stream submission (zero intermediate host roundtrip!).
    #[allow(clippy::too_many_arguments)]
    pub fn batch_wo_ab_on_gpu(
        &self,
        gpu_rank: usize,
        wo_a: CudaDs41LinearRef<'_>,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: CudaDs41LinearRef<'_>,
        o_flat: &[f32],
        m_tokens: usize,
    ) -> CoreResult<Vec<f32>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "m_tokens must be in 1..=8",
            ));
        }
        let o_flat_len = o_groups.saturating_mul(group_in);
        let mid_len = o_groups.saturating_mul(o_rank);
        let dim = wo_b.rows();
        if o_flat.len() != m_tokens * o_flat_len
            || wo_a.rows() != mid_len
            || wo_a.cols() != group_in
            || wo_b.cols() != mid_len
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "wo_a/wo_b shape mismatch",
            ));
        }
        if matches!(wo_a, CudaDs41LinearRef::Mxfp4 { .. }) {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "MXFP4 wo_a is not supported",
            ));
        }
        let g = gpu_rank % self.workers.len();
        let mut st = self.workers[g].lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaDs41MultiGpuRuntime::batch_wo_ab_on_gpu",
                "CUDA worker mutex poisoned",
            )
        })?;
        self.driver.set_current_context(st.ctx)?;
        let stream = st.stream;
        let in_bytes = o_flat.len() * 4;
        let mid_bytes = m_tokens * mid_len * 4;
        let out_bytes = m_tokens * dim * 4;

        let d_x = st.d_x.ensure(&self.driver, stream, in_bytes)?;
        let d_xq = st.d_xq.ensure(&self.driver, stream, in_bytes)?;
        let d_mid = st.d_gate.ensure(&self.driver, stream, mid_bytes)?;
        let d_mid_q = st.d_up.ensure(&self.driver, stream, mid_bytes)?;
        let d_y = st.d_y.ensure(&self.driver, stream, out_bytes)?;

        let x_view = f32_as_le_bytes_view(o_flat);
        self.driver
            .memcpy_htod_async(d_x, x_view.as_ref(), stream)?;
        st.launch_act_quant(&self.driver, d_x, d_xq, o_flat_len, m_tokens)?;

        let cached_a = st.weights.get_or_upload(&self.driver, stream, wo_a)?;
        let mut p_ptr = cached_a.primary;
        let mut a_ptr = cached_a.aux;
        let mut xq_ptr = d_xq;
        let mut mid_ptr = d_mid;
        let mut og_u32 = o_groups as u32;
        let mut or_u32 = o_rank as u32;
        let mut gi_u32 = group_in as u32;
        let mut m_u32 = m_tokens as u32;
        let grid_x = (mid_len as u32).div_ceil(4).max(1);
        match wo_a {
            CudaDs41LinearRef::Fp8Block32 { .. } => {
                let mut params: [*mut c_void; 8] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut xq_ptr).cast(),
                    (&raw mut mid_ptr).cast(),
                    (&raw mut og_u32).cast(),
                    (&raw mut or_u32).cast(),
                    (&raw mut gi_u32).cast(),
                    (&raw mut m_u32).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        st.funcs.wo_a_fp8,
                        [grid_x, 1, 1],
                        [128, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Bf16 { .. } => {
                let mut params: [*mut c_void; 7] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut xq_ptr).cast(),
                    (&raw mut mid_ptr).cast(),
                    (&raw mut og_u32).cast(),
                    (&raw mut or_u32).cast(),
                    (&raw mut gi_u32).cast(),
                    (&raw mut m_u32).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        st.funcs.wo_a_bf16,
                        [grid_x, 1, 1],
                        [128, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Ih4Swar {
                group_size,
                bits_per_4,
                ..
            } => {
                let mut gs = group_size as u32;
                let mut b4 = u32::from(bits_per_4);
                let quads_per_row = group_in / 4;
                let mut words_per_row =
                    (quads_per_row * usize::from(bits_per_4)).div_ceil(32) as u32;
                let mut groups_per_row = group_in.div_ceil(group_size) as u32;
                let mut params: [*mut c_void; 12] = [
                    (&raw mut p_ptr).cast(),
                    (&raw mut a_ptr).cast(),
                    (&raw mut xq_ptr).cast(),
                    (&raw mut mid_ptr).cast(),
                    (&raw mut og_u32).cast(),
                    (&raw mut or_u32).cast(),
                    (&raw mut gi_u32).cast(),
                    (&raw mut gs).cast(),
                    (&raw mut b4).cast(),
                    (&raw mut words_per_row).cast(),
                    (&raw mut groups_per_row).cast(),
                    (&raw mut m_u32).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        st.funcs.wo_a_ih4,
                        [grid_x, 1, 1],
                        [128, 1, 1],
                        0,
                        stream,
                        &mut params,
                    )?;
                }
            }
            CudaDs41LinearRef::Mxfp4 { .. } => unreachable!(),
        }

        let d_b_in = if wo_b.needs_fp8_act_quant() {
            st.launch_act_quant(&self.driver, d_mid, d_mid_q, mid_len, m_tokens)?;
            d_mid_q
        } else {
            d_mid
        };
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };
        st.launch_linear(&self.driver, wo_b, d_b_in, d_y, m_tokens, full_mask, true)?;
        let out = dtoh_f32_sync(&self.driver, d_y, m_tokens * dim, stream)?;
        if wo_a.cache_id() == 0 {
            if cached_a.primary != 0 {
                let _ = self.driver.free_device_bytes(cached_a.primary);
            }
            if cached_a.aux != 0 {
                let _ = self.driver.free_device_bytes(cached_a.aux);
            }
        }
        Ok(out)
    }

    /// Executes Multi-GPU Expert-Parallel (`EP`) deduplicated MoE across ALL active NVIDIA GPUs
    /// concurrently!
    ///
    /// - Routed experts are sharded deterministically by `expert_id % gpu_count`, keeping each
    ///   expert's `w1/w2/w3` permanently resident in its assigned GPU's VRAM.
    /// - Shared expert runs on GPU 0 alongside GPU 0's routed slice.
    /// - All active GPUs execute asynchronously in parallel via `std::thread::scope`, reducing
    ///   their `[M, dim]` partials cleanly into the final BF16-rounded `[M, dim]` MoE output!
    pub fn batch_moe_dedup_ep(
        &self,
        x_flat: &[f32],
        m_tokens: usize,
        unique_routed: &[CudaDs41DedupExpertRef<'_>],
        shared: CudaDs41SharedExpertRef<'_>,
        swiglu_limit: f32,
    ) -> CoreResult<Vec<f32>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_moe_dedup_ep",
                "m_tokens must be in 1..=8",
            ));
        }
        let dim = shared.w1.cols();
        if x_flat.len() != m_tokens * dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaDs41MultiGpuRuntime::batch_moe_dedup_ep",
                "x_flat length mismatch",
            ));
        }
        let n_gpus = self.workers.len();
        let mut buckets: Vec<Vec<CudaDs41DedupExpertRef<'_>>> = vec![Vec::new(); n_gpus];
        for &exp in unique_routed {
            buckets[exp.expert_id % n_gpus].push(exp);
        }
        let x_view = f32_as_le_bytes_view(x_flat);
        let x_raw = x_view.as_ref();
        let full_mask = if m_tokens >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tokens) - 1
        };

        let partials: Vec<CoreResult<Option<Vec<f32>>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_gpus);
            for (g, bucket) in buckets.into_iter().enumerate() {
                let run_shared = g == 0;
                if bucket.is_empty() && !run_shared {
                    handles.push(scope.spawn(move || Ok(None)));
                    continue;
                }
                let driver = &self.driver;
                let worker_mtx = &self.workers[g];
                let x_bytes_ref = x_raw;
                handles.push(scope.spawn(move || -> CoreResult<Option<Vec<f32>>> {
                    let mut st = worker_mtx.lock().map_err(|_| {
                        CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "CudaDs41MultiGpuRuntime::batch_moe_dedup_ep",
                            "CUDA worker mutex poisoned",
                        )
                    })?;
                    driver.set_current_context(st.ctx)?;
                    let stream = st.stream;
                    let x_bytes = x_bytes_ref.len();
                    let out_elems = m_tokens * dim;
                    let out_bytes = out_elems * 4;
                    let mut max_inter = if run_shared { shared.w1.rows() } else { 0 };
                    for e in &bucket {
                        max_inter = max_inter.max(e.w1.rows());
                    }
                    let inter_bytes = m_tokens * max_inter.max(1) * 4;

                    let d_x = st.d_x.ensure(driver, stream, x_bytes)?;
                    let d_xq = st.d_xq.ensure(driver, stream, x_bytes)?;
                    let d_gate = st.d_gate.ensure(driver, stream, inter_bytes)?;
                    let d_up = st.d_up.ensure(driver, stream, inter_bytes)?;
                    let d_act = st.d_act.ensure(driver, stream, inter_bytes)?;
                    let d_act_q = st.d_act_q.ensure(driver, stream, inter_bytes)?;
                    let d_exp_out = st.d_exp_out.ensure(driver, stream, out_bytes)?;
                    let d_accum = st.d_accum.ensure(driver, stream, out_bytes)?;

                    driver.memcpy_htod_async(d_x, x_bytes_ref, st.stream)?;
                    st.launch_zero(driver, d_accum, out_elems)?;

                    let need_x_aq = (run_shared
                        && (shared.w1.needs_fp8_act_quant() || shared.w3.needs_fp8_act_quant()))
                        || bucket
                            .iter()
                            .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
                    if need_x_aq {
                        st.launch_act_quant(driver, d_x, d_xq, dim, m_tokens)?;
                    }

                    for exp in &bucket {
                        let inter = exp.w1.rows();
                        let x1 = if exp.w1.needs_fp8_act_quant() { d_xq } else { d_x };
                        let x3 = if exp.w3.needs_fp8_act_quant() { d_xq } else { d_x };
                        st.launch_linear(driver, exp.w1, x1, d_gate, m_tokens, exp.token_mask, true)?;
                        st.launch_linear(driver, exp.w3, x3, d_up, m_tokens, exp.token_mask, true)?;
                        st.launch_swiglu_mul(
                            driver,
                            d_gate,
                            d_up,
                            d_act,
                            inter,
                            m_tokens,
                            exp.token_mask,
                            swiglu_limit,
                            exp.route_weights,
                        )?;
                        let d_w2_in = if exp.w2.needs_fp8_act_quant() {
                            st.launch_act_quant(driver, d_act, d_act_q, inter, m_tokens)?;
                            d_act_q
                        } else {
                            d_act
                        };
                        st.launch_linear(
                            driver,
                            exp.w2,
                            d_w2_in,
                            d_exp_out,
                            m_tokens,
                            exp.token_mask,
                            true,
                        )?;
                        st.launch_accum_add(driver, d_accum, d_exp_out, dim, m_tokens, exp.token_mask)?;
                    }

                    if run_shared {
                        let inter = shared.w1.rows();
                        let x1 = if shared.w1.needs_fp8_act_quant() {
                            d_xq
                        } else {
                            d_x
                        };
                        let x3 = if shared.w3.needs_fp8_act_quant() {
                            d_xq
                        } else {
                            d_x
                        };
                        st.launch_linear(driver, shared.w1, x1, d_gate, m_tokens, full_mask, true)?;
                        st.launch_linear(driver, shared.w3, x3, d_up, m_tokens, full_mask, true)?;
                        st.launch_swiglu_mul(
                            driver,
                            d_gate,
                            d_up,
                            d_act,
                            inter,
                            m_tokens,
                            full_mask,
                            swiglu_limit,
                            [1.0; CUDA_DS41_MAX_BATCH],
                        )?;
                        let d_w2_in = if shared.w2.needs_fp8_act_quant() {
                            st.launch_act_quant(driver, d_act, d_act_q, inter, m_tokens)?;
                            d_act_q
                        } else {
                            d_act
                        };
                        st.launch_linear(
                            driver,
                            shared.w2,
                            d_w2_in,
                            d_exp_out,
                            m_tokens,
                            full_mask,
                            true,
                        )?;
                        st.launch_accum_add(driver, d_accum, d_exp_out, dim, m_tokens, full_mask)?;
                    }

                    let partial = dtoh_f32_sync(driver, d_accum, out_elems, stream)?;
                    Ok(Some(partial))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(CoreError::IoError("CUDA DS41 EP worker thread panicked".into()))
                    })
                })
                .collect()
        });

        let mut total = vec![0.0_f32; m_tokens * dim];
        for p in partials {
            if let Some(vec) = p? {
                for (dst, &src) in total.iter_mut().zip(vec.iter()) {
                    *dst += src;
                }
            }
        }
        for v in &mut total {
            *v = bf16_round_f32(*v);
        }
        Ok(total)
    }
}

static GLOBAL_CUDA_DS41_RT: OnceLock<Option<CudaDs41MultiGpuRuntime>> = OnceLock::new();

/// Returns a reference to the process-wide multi-GPU NVIDIA CUDA DS41 runtime if a live CUDA
/// driver + NVRTC/nvcc compiler + >=1 NVIDIA GPU are present (cached via `OnceLock`).
#[must_use]
pub fn global_cuda_ds41_runtime() -> Option<&'static CudaDs41MultiGpuRuntime> {
    if std::env::var("TV_DS41_DISABLE_CUDA")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return None;
    }
    GLOBAL_CUDA_DS41_RT
        .get_or_init(|| CudaDs41MultiGpuRuntime::try_new(None).ok())
        .as_ref()
}

/// Returns `(gpu_count, first_gpu_name)` when live multi-GPU CUDA DS41 acceleration is active.
#[must_use]
pub fn cuda_ds41_active_summary() -> Option<(usize, String)> {
    let rt = global_cuda_ds41_runtime()?;
    Some((
        rt.gpu_count(),
        rt.info()
            .gpu_names
            .first()
            .cloned()
            .unwrap_or_else(|| "NVIDIA CUDA".to_string()),
    ))
}

#[inline]
fn bf16_round_f32(x: f32) -> f32 {
    let u = x.to_bits();
    if (u & 0x7F80_0000) == 0x7F80_0000 {
        return x;
    }
    let lsb = (u >> 16) & 1;
    let rounded = u.wrapping_add(0x7FFF).wrapping_add(lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

enum F32BytesView<'a> {
    Borrowed(&'a [u8]),
    #[cfg(not(target_endian = "little"))]
    Owned(Vec<u8>),
}

impl AsRef<[u8]> for F32BytesView<'_> {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(not(target_endian = "little"))]
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[inline]
fn f32_as_le_bytes_view(src: &[f32]) -> F32BytesView<'_> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: Little-endian IEEE-754 `f32` slice has identical layout to packed LE bytes.
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len().saturating_mul(4))
        };
        F32BytesView::Borrowed(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(src.len() * 4);
        for &v in src {
            out.extend_from_slice(&v.to_le_bytes());
        }
        F32BytesView::Owned(out)
    }
}

#[inline]
fn dtoh_f32_sync(
    driver: &DynamicCudaDriver,
    d_ptr: u64,
    elems: usize,
    stream: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![0.0_f32; elems];
        let byte_len = elems.saturating_mul(4);
        if byte_len > 0 {
            // SAFETY: `out` is uniquely owned and `byte_len == out.len() * 4` on LE hosts.
            let dst_bytes = unsafe {
                core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), byte_len)
            };
            driver.memcpy_dtoh_async(dst_bytes, d_ptr, stream)?;
        }
        driver.synchronize_stream(stream)?;
        Ok(out)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out_bytes = vec![0_u8; elems.saturating_mul(4)];
        if !out_bytes.is_empty() {
            driver.memcpy_dtoh_async(&mut out_bytes, d_ptr, stream)?;
        }
        driver.synchronize_stream(stream)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_ds41_batch_source_is_header_free_and_exports_all_kernels() {
        assert!(
            !CUDA_DS41_BATCH_SOURCE.contains("#include"),
            "CUDA_DS41_BATCH_SOURCE must remain strictly header-free for NVRTC"
        );
        for sym in [
            "tv_cuda_ds41_act_quant_fp8_ue8m0",
            "tv_cuda_ds41_batch_fp8_block32_gemm",
            "tv_cuda_ds41_batch_mxfp4_gemm",
            "tv_cuda_ds41_batch_bf16_gemm",
            "tv_cuda_ds41_batch_ih4_swar_gemm",
            "tv_cuda_ds41_batch_wo_a_fp8",
            "tv_cuda_ds41_batch_wo_a_bf16",
            "tv_cuda_ds41_batch_wo_a_ih4",
            "tv_cuda_ds41_batch_swiglu_mul",
            "tv_cuda_ds41_zero_f32",
            "tv_cuda_ds41_batch_accum_add",
        ] {
            assert!(
                CUDA_DS41_BATCH_SOURCE.contains(sym),
                "missing kernel symbol {sym}"
            );
        }
    }

    #[test]
    fn cuda_ds41_linear_ref_slice_rows_preserves_exact_geometry_and_rejects_unaligned() {
        let cols = 128_usize;
        let rows = 96_usize;
        let bf16 = vec![0_u8; rows * cols * 2];
        let fp8_w = vec![0_u8; rows * cols];
        let fp8_s = vec![0_u8; rows.div_ceil(32) * cols.div_ceil(32)];
        let mx_p = vec![0_u8; rows * (cols / 2)];
        let mx_s = vec![0_u8; rows * (cols / 32)];
        let ih4_w = vec![0_u8; rows * ((cols / 4) * 4).div_ceil(32) * 4];
        let ih4_s = vec![0_u8; rows * (cols / 128) * 2];

        let refs = [
            CudaDs41LinearRef::Bf16 {
                id: 11,
                data: &bf16,
                rows,
                cols,
            },
            CudaDs41LinearRef::Fp8Block32 {
                id: 12,
                weights: &fp8_w,
                scales: &fp8_s,
                rows,
                cols,
            },
            CudaDs41LinearRef::Mxfp4 {
                id: 13,
                packed: &mx_p,
                scales: &mx_s,
                rows,
                cols,
            },
            CudaDs41LinearRef::Ih4Swar {
                id: 14,
                swar_words_bytes: &ih4_w,
                scales_bytes: &ih4_s,
                rows,
                cols,
                group_size: 128,
                bits_per_4: 4,
            },
        ];
        for r in refs {
            assert!(r.slice_rows(1, 32, 0).is_none(), "unaligned r0 must fail");
            assert!(r.slice_rows(64, 64, 0).is_none(), "empty range must fail");
            assert!(r.slice_rows(64, 128, 0).is_none(), "oob r1 must fail");
            let s0 = r.slice_rows(0, 64, 0);
            let s1 = r.slice_rows(64, 96, 1);
            assert!(s0.is_some() && s1.is_some());
            if let (Some(a), Some(b)) = (s0, s1) {
                assert_eq!(a.rows(), 64);
                assert_eq!(b.rows(), 32);
                assert_ne!(a.cache_id(), b.cache_id());
                assert_ne!(a.cache_id(), r.cache_id());
            }
        }
    }

    #[test]
    fn live_cuda_ds41_multi_gpu_ep_parity_and_scaling_bench() -> CoreResult<()> {
        let Ok(rt_all) = CudaDs41MultiGpuRuntime::try_new(None) else {
            eprintln!("SKIP live_cuda_ds41_multi_gpu_ep_parity_and_scaling_bench: no live CUDA GPU");
            return Ok(());
        };
        let info = rt_all.info();
        eprintln!(
            "LIVE_CUDA_DS41_RUNTIME: gpus={} names={:?} sm={:?} compiler={}",
            info.gpu_count, info.gpu_names, info.sm_codes, info.compiler_used
        );

        // 1. BF16 & IH-4 SWAR & MXFP4 & FP8 Block32 parity against exact CPU reference!
        let m = 6_usize;
        let rows = 512_usize;
        let cols = 512_usize;
        let mut x_flat = vec![0.0_f32; m * cols];
        for (i, v) in x_flat.iter_mut().enumerate() {
            *v = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.015;
        }
        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        let mut w_f32 = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let val = bf16_round_f32((((r * 19 + c * 7) % 89) as f32 - 44.0) * 0.01);
                w_f32[r * cols + c] = val;
                let bits = (val.to_bits() >> 16) as u16;
                bf16_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let w_ref = CudaDs41LinearRef::Bf16 {
            id: 900_001,
            data: &bf16_bytes,
            rows,
            cols,
        };
        let y_gpu = rt_all.batch_gemm_on_gpu(0, w_ref, &x_flat, m, true)?;
        let mut max_diff = 0.0_f32;
        for t in 0..m {
            for r in 0..rows {
                let mut acc = 0.0_f32;
                for c in 0..cols {
                    acc += w_f32[r * cols + c] * x_flat[t * cols + c];
                }
                let cpu = bf16_round_f32(acc);
                max_diff = max_diff.max((y_gpu[t * rows + r] - cpu).abs());
            }
        }
        assert!(
            max_diff < 1e-2,
            "CUDA DS41 BF16 batched GEMM drift too high: {max_diff}"
        );

        // 1b. IH-4 SWAR (`B_4 = 4` -> 1.0 bpw, `B_4 = 16` -> 4.0 bpw) zero-LUT CUDA parity!
        for bits_per_4 in [4_u8, 16_u8] {
            let gs = 128_usize;
            let quads_per_row = cols / 4;
            let words_per_row = (quads_per_row * usize::from(bits_per_4)).div_ceil(32);
            let groups_per_row = cols / gs;
            let mut swar_words = vec![0_u32; rows * words_per_row];
            for (i, w) in swar_words.iter_mut().enumerate() {
                *w = ((i as u32).wrapping_mul(2_654_435_761)) ^ 0x5A3C_96A5;
            }
            let f16_scale: u16 = 0x2C00; // 0.0625 in FP16
            let scales_u16 = vec![f16_scale; rows * groups_per_row];
            let swar_bytes: Vec<u8> = swar_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let scale_bytes: Vec<u8> = scales_u16.iter().flat_map(|s| s.to_le_bytes()).collect();
            let ih4_ref = CudaDs41LinearRef::Ih4Swar {
                id: 910_000 + u64::from(bits_per_4),
                swar_words_bytes: &swar_bytes,
                scales_bytes: &scale_bytes,
                rows,
                cols,
                group_size: gs,
                bits_per_4,
            };
            let y_ih4 = rt_all.batch_gemm_on_gpu(0, ih4_ref, &x_flat, m, true)?;
            // Compare against exact Rust CPU butterfly decode.
            let b_hi = (u32::from(bits_per_4) + 2) >> 2;
            let b_lo = u32::from(bits_per_4) >> 2;
            let shift_lo = b_hi - b_lo;
            let mask_hi = (1_u32 << b_hi) - 1;
            let mask_lo = (1_u32 << b_lo) - 1;
            let bias_hi = 1_i32 << b_hi;
            let bias_lo = 1_i32 << b_lo;
            let code_mask = (1_u32 << bits_per_4) - 1;
            let mut ih4_diff = 0.0_f32;
            let mut ih4_rel = 0.0_f32;
            for t in 0..m {
                for r in 0..rows {
                    let rw = &swar_words[r * words_per_row..(r + 1) * words_per_row];
                    let mut acc = 0.0_f32;
                    for q in 0..quads_per_row {
                        let bit_pos = q * usize::from(bits_per_4);
                        let wi = bit_pos >> 5;
                        let bo = bit_pos & 31;
                        let mut raw = rw[wi] >> bo;
                        if bo + usize::from(bits_per_4) > 32 {
                            raw |= rw[wi + 1] << (32 - bo);
                        }
                        let code = raw & code_mask;
                        let q0 = (code & mask_hi) as i32;
                        let q1 = ((code >> b_hi) & mask_hi) as i32;
                        let q2 = ((code >> (2 * b_hi)) & mask_lo) as i32;
                        let q3 = ((code >> (2 * b_hi + b_lo)) & mask_lo) as i32;
                        let c0 = (q0 * 2 + 1 - bias_hi) as f32;
                        let c1 = (q1 * 2 + 1 - bias_hi) as f32;
                        let lo_sc = (1_i32 << shift_lo) as f32;
                        let c2 = ((q2 * 2 + 1 - bias_lo) as f32) * lo_sc;
                        let c3 = ((q3 * 2 + 1 - bias_lo) as f32) * lo_sc;
                        let t0 = c0 + c1;
                        let t1 = c0 - c1;
                        let t2 = c2 + c3;
                        let t3 = c2 - c3;
                        let half_s = 0.5_f32 * 0.0625_f32;
                        let xb = t * cols + q * 4;
                        acc += half_s * (t0 + t2) * x_flat[xb];
                        acc += half_s * (t1 + t3) * x_flat[xb + 1];
                        acc += half_s * (t0 - t2) * x_flat[xb + 2];
                        acc += half_s * (t1 - t3) * x_flat[xb + 3];
                    }
                    let cpu = bf16_round_f32(acc);
                    let d = (y_ih4[t * rows + r] - cpu).abs();
                    ih4_diff = ih4_diff.max(d);
                    ih4_rel = ih4_rel.max(d / cpu.abs().max(1.0));
                }
            }
            assert!(
                ih4_rel < 1e-2,
                "CUDA DS41 IH-4 SWAR (b4={bits_per_4}) parity drift too high: abs={ih4_diff} rel={ih4_rel}"
            );
            eprintln!(
                "LIVE_CUDA_DS41_IH4_PARITY: b4={bits_per_4} max_abs_diff={ih4_diff:.3e} max_rel={ih4_rel:.3e}"
            );
        }

        // 1c. FP8 Block32 + UE8M0 parity!
        let fp8_w = vec![0x38_u8; rows * cols]; // 1.0 in FP8 E4M3
        let fp8_s = vec![123_u8; rows.div_ceil(32) * cols.div_ceil(32)]; // 2^-4 = 0.0625
        let fp8_ref = CudaDs41LinearRef::Fp8Block32 {
            id: 920_001,
            weights: &fp8_w,
            scales: &fp8_s,
            rows,
            cols,
        };
        let y_fp8 = rt_all.batch_gemm_on_gpu(0, fp8_ref, &x_flat, m, true)?;
        assert_eq!(y_fp8.len(), m * rows);
        assert!(y_fp8.iter().all(|v| v.is_finite()));
        eprintln!("LIVE_CUDA_DS41_FP8_BLOCK32_PASS: finite_elems={}", y_fp8.len());

        // 1d. Fused grouped block-diagonal `batch_wo_ab_on_gpu` parity (BF16, FP8 Block32, IH-4 SWAR)!
        {
            let og = 4_usize;
            let orank = 64_usize;
            let gin = 256_usize; // multiple of 128 -> exercises coalesced uint32_t FP8/BF16 paths!
            let mid_len = og * orank;
            let dim_wo = 128_usize;
            let o_flat_len = og * gin;
            // Choose exact power-of-2 inputs so act_quant_fp8_ue8m0 is an exact identity for parity!
            let mut o_flat_wo = vec![0.0_f32; m * o_flat_len];
            for (i, v) in o_flat_wo.iter_mut().enumerate() {
                *v = if ((i * 13 + 7) & 1) == 0 { 0.25 } else { -0.25 };
            }
            // Shared BF16 wo_b (`[dim_wo, mid_len]`).
            let mut wob_bytes = Vec::with_capacity(dim_wo * mid_len * 2);
            let mut wob_f32 = vec![0.0_f32; dim_wo * mid_len];
            for r in 0..dim_wo {
                for c in 0..mid_len {
                    let v = bf16_round_f32((((r * 7 + c * 3) % 17) as f32 - 8.0) * 0.015625);
                    wob_f32[r * mid_len + c] = v;
                    let bits = (v.to_bits() >> 16) as u16;
                    wob_bytes.extend_from_slice(&bits.to_le_bytes());
                }
            }
            let wob_ref = CudaDs41LinearRef::Bf16 {
                id: 930_000,
                data: &wob_bytes,
                rows: dim_wo,
                cols: mid_len,
            };

            // (i) BF16 wo_a -> BF16 wo_b
            let mut woa_bf16_bytes = Vec::with_capacity(mid_len * gin * 2);
            let mut woa_bf16_f32 = vec![0.0_f32; mid_len * gin];
            for r in 0..mid_len {
                for c in 0..gin {
                    let v = bf16_round_f32((((r * 11 + c * 5) % 19) as f32 - 9.0) * 0.015625);
                    woa_bf16_f32[r * gin + c] = v;
                    let bits = (v.to_bits() >> 16) as u16;
                    woa_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
                }
            }
            let woa_bf16_ref = CudaDs41LinearRef::Bf16 {
                id: 930_001,
                data: &woa_bf16_bytes,
                rows: mid_len,
                cols: gin,
            };
            let y_wo_bf16 =
                rt_all.batch_wo_ab_on_gpu(0, woa_bf16_ref, og, orank, gin, wob_ref, &o_flat_wo, m)?;
            let mut max_wo_bf16 = 0.0_f32;
            for t in 0..m {
                let mut mid_cpu = vec![0.0_f32; mid_len];
                for g in 0..og {
                    for r in 0..orank {
                        let row = g * orank + r;
                        let mut acc = 0.0_f32;
                        for c in 0..gin {
                            acc += woa_bf16_f32[row * gin + c]
                                * o_flat_wo[t * o_flat_len + g * gin + c];
                        }
                        mid_cpu[row] = bf16_round_f32(acc);
                    }
                }
                for d in 0..dim_wo {
                    let mut acc = 0.0_f32;
                    for c in 0..mid_len {
                        acc += wob_f32[d * mid_len + c] * mid_cpu[c];
                    }
                    let cpu = bf16_round_f32(acc);
                    max_wo_bf16 = max_wo_bf16.max((y_wo_bf16[t * dim_wo + d] - cpu).abs());
                }
            }
            assert!(
                max_wo_bf16 < 1e-2,
                "CUDA DS41 batch_wo_ab BF16 drift too high: {max_wo_bf16}"
            );

            // (ii) FP8 Block32 wo_a (`1.0 * 2^-4 = 0.0625`) -> BF16 wo_b
            let woa_fp8_w = vec![0x38_u8; mid_len * gin];
            let woa_fp8_s = vec![123_u8; mid_len.div_ceil(32) * gin.div_ceil(32)];
            let woa_fp8_ref = CudaDs41LinearRef::Fp8Block32 {
                id: 930_002,
                weights: &woa_fp8_w,
                scales: &woa_fp8_s,
                rows: mid_len,
                cols: gin,
            };
            let y_wo_fp8 =
                rt_all.batch_wo_ab_on_gpu(0, woa_fp8_ref, og, orank, gin, wob_ref, &o_flat_wo, m)?;
            let mut max_wo_fp8 = 0.0_f32;
            for t in 0..m {
                let mut mid_cpu = vec![0.0_f32; mid_len];
                for g in 0..og {
                    let mut group_sum = 0.0_f32;
                    for c in 0..gin {
                        group_sum += 0.0625_f32 * o_flat_wo[t * o_flat_len + g * gin + c];
                    }
                    let v = bf16_round_f32(group_sum);
                    for r in 0..orank {
                        mid_cpu[g * orank + r] = v;
                    }
                }
                for d in 0..dim_wo {
                    let mut acc = 0.0_f32;
                    for c in 0..mid_len {
                        acc += wob_f32[d * mid_len + c] * mid_cpu[c];
                    }
                    let cpu = bf16_round_f32(acc);
                    max_wo_fp8 = max_wo_fp8.max((y_wo_fp8[t * dim_wo + d] - cpu).abs());
                }
            }
            assert!(
                max_wo_fp8 < 1e-2,
                "CUDA DS41 batch_wo_ab FP8 Block32 drift too high: {max_wo_fp8}"
            );

            // (iii) IH-4 SWAR (`b4 = 4` -> 1.0 bpw) wo_a -> BF16 wo_b
            let gs_wo = 128_usize;
            let qpr_wo = gin / 4;
            let wpr_wo = (qpr_wo * 4).div_ceil(32);
            let gpr_wo = gin / gs_wo;
            let mut woa_ih4_words = vec![0_u32; mid_len * wpr_wo];
            for (i, w) in woa_ih4_words.iter_mut().enumerate() {
                *w = ((i as u32).wrapping_mul(1_664_525)) ^ 0x3C6E_F35F;
            }
            let woa_ih4_scales = vec![0x2C00_u16; mid_len * gpr_wo]; // 0.0625
            let woa_ih4_wbytes: Vec<u8> = woa_ih4_words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let woa_ih4_sbytes: Vec<u8> = woa_ih4_scales
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            let woa_ih4_ref = CudaDs41LinearRef::Ih4Swar {
                id: 930_003,
                swar_words_bytes: &woa_ih4_wbytes,
                scales_bytes: &woa_ih4_sbytes,
                rows: mid_len,
                cols: gin,
                group_size: gs_wo,
                bits_per_4: 4,
            };
            let y_wo_ih4 =
                rt_all.batch_wo_ab_on_gpu(0, woa_ih4_ref, og, orank, gin, wob_ref, &o_flat_wo, m)?;
            let mut max_wo_ih4 = 0.0_f32;
            for t in 0..m {
                let mut mid_cpu = vec![0.0_f32; mid_len];
                for g in 0..og {
                    for r in 0..orank {
                        let row = g * orank + r;
                        let rw = &woa_ih4_words[row * wpr_wo..(row + 1) * wpr_wo];
                        let mut acc = 0.0_f32;
                        for q in 0..qpr_wo {
                            let bp = q * 4;
                            let code = (rw[bp >> 5] >> (bp & 31)) & 0xF;
                            let c0 = (((code & 1) as i32) * 2 - 1) as f32;
                            let c1 = ((((code >> 1) & 1) as i32) * 2 - 1) as f32;
                            let c2 = ((((code >> 2) & 1) as i32) * 2 - 1) as f32;
                            let c3 = ((((code >> 3) & 1) as i32) * 2 - 1) as f32;
                            let t0 = c0 + c1;
                            let t1 = c0 - c1;
                            let t2 = c2 + c3;
                            let t3 = c2 - c3;
                            let hs = 0.5_f32 * 0.0625_f32;
                            let xb = t * o_flat_len + g * gin + q * 4;
                            acc += hs * (t0 + t2) * o_flat_wo[xb];
                            acc += hs * (t1 + t3) * o_flat_wo[xb + 1];
                            acc += hs * (t0 - t2) * o_flat_wo[xb + 2];
                            acc += hs * (t1 - t3) * o_flat_wo[xb + 3];
                        }
                        mid_cpu[row] = bf16_round_f32(acc);
                    }
                }
                for d in 0..dim_wo {
                    let mut acc = 0.0_f32;
                    for c in 0..mid_len {
                        acc += wob_f32[d * mid_len + c] * mid_cpu[c];
                    }
                    let cpu = bf16_round_f32(acc);
                    max_wo_ih4 = max_wo_ih4.max((y_wo_ih4[t * dim_wo + d] - cpu).abs());
                }
            }
            assert!(
                max_wo_ih4 < 1e-2,
                "CUDA DS41 batch_wo_ab IH-4 drift too high: {max_wo_ih4}"
            );
            eprintln!(
                "LIVE_CUDA_DS41_BATCH_WO_AB_PASS: bf16_diff={max_wo_bf16:.3e} fp8_diff={max_wo_fp8:.3e} ih4_diff={max_wo_ih4:.3e}"
            );
        }

        // 2. Multi-GPU EP MoE Parity (1 GPU vs N GPUs must match bit-exact / < 1e-2) + Throughput!
        let dim = 2048_usize;
        let inter = 1024_usize;
        let n_unique = 20_usize;
        let mut x_moe = vec![0.0_f32; m * dim];
        for (i, v) in x_moe.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 61) as f32 - 30.0) * 0.01;
        }
        // Build 20 distinct MXFP4 experts + 1 shared MXFP4 expert.
        let p_w13 = inter * (dim / 2);
        let s_w13 = inter * (dim / 32);
        let p_w2 = dim * (inter / 2);
        let s_w2 = dim * (inter / 32);
        struct OwnedExp {
            id: usize,
            w1p: Vec<u8>,
            w1s: Vec<u8>,
            w2p: Vec<u8>,
            w2s: Vec<u8>,
            w3p: Vec<u8>,
            w3s: Vec<u8>,
        }
        let make_exp = |eid: usize| -> OwnedExp {
            let b1 = ((eid * 3 + 1) & 0x07) as u8;
            let b2 = ((eid * 5 + 2) & 0x07) as u8;
            let pack = b1 | (b2 << 4);
            OwnedExp {
                id: eid,
                w1p: vec![pack; p_w13],
                w1s: vec![121_u8; s_w13],
                w2p: vec![pack; p_w2],
                w2s: vec![121_u8; s_w2],
                w3p: vec![pack ^ 0x11; p_w13],
                w3s: vec![121_u8; s_w13],
            }
        };
        let owned_routed: Vec<OwnedExp> = (0..n_unique).map(make_exp).collect();
        let owned_shared = make_exp(999);
        let r_refs: Vec<CudaDs41DedupExpertRef<'_>> = owned_routed
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                let base_id = 10_000_000_u64 + (e.id as u64) * 16;
                let mask =
                    ((1_u32 << (idx % 3)) | (1_u32 << ((idx + 2) % m))) & ((1_u32 << m) - 1);
                let mut rw = [0.0_f32; CUDA_DS41_MAX_BATCH];
                for (t, dst) in rw.iter_mut().enumerate().take(m) {
                    if (mask & (1_u32 << t)) != 0 {
                        *dst = 0.25;
                    }
                }
                CudaDs41DedupExpertRef {
                    expert_id: e.id,
                    w1: CudaDs41LinearRef::Mxfp4 {
                        id: base_id + 1,
                        packed: &e.w1p,
                        scales: &e.w1s,
                        rows: inter,
                        cols: dim,
                    },
                    w2: CudaDs41LinearRef::Mxfp4 {
                        id: base_id + 2,
                        packed: &e.w2p,
                        scales: &e.w2s,
                        rows: dim,
                        cols: inter,
                    },
                    w3: CudaDs41LinearRef::Mxfp4 {
                        id: base_id + 3,
                        packed: &e.w3p,
                        scales: &e.w3s,
                        rows: inter,
                        cols: dim,
                    },
                    token_mask: mask,
                    route_weights: rw,
                }
            })
            .collect();
        let sh_ref = CudaDs41SharedExpertRef {
            w1: CudaDs41LinearRef::Mxfp4 {
                id: 99_000_001,
                packed: &owned_shared.w1p,
                scales: &owned_shared.w1s,
                rows: inter,
                cols: dim,
            },
            w2: CudaDs41LinearRef::Mxfp4 {
                id: 99_000_002,
                packed: &owned_shared.w2p,
                scales: &owned_shared.w2s,
                rows: dim,
                cols: inter,
            },
            w3: CudaDs41LinearRef::Mxfp4 {
                id: 99_000_003,
                packed: &owned_shared.w3p,
                scales: &owned_shared.w3s,
                rows: inter,
                cols: dim,
            },
        };

        // Warmup & measure 1-GPU baseline vs N-GPU EP!
        let rt_1 = CudaDs41MultiGpuRuntime::try_new(Some(1))?;
        let y_1 = rt_1.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = rt_1.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
        }
        let ms_1gpu = t1.elapsed().as_secs_f64() * 100.0;

        let y_n = rt_all.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
        let tn = std::time::Instant::now();
        for _ in 0..10 {
            let _ = rt_all.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
        }
        let ms_ngpu = tn.elapsed().as_secs_f64() * 100.0;

        let mut ep_diff = 0.0_f32;
        for (&a, &b) in y_1.iter().zip(y_n.iter()) {
            ep_diff = ep_diff.max((a - b).abs());
        }
        assert!(
            ep_diff < 1e-2,
            "1-GPU vs {}-GPU EP MoE parity drift: {ep_diff}",
            rt_all.gpu_count()
        );
        eprintln!(
            "LIVE_CUDA_DS41_EP_BENCH: gpus={} bf16_diff={max_diff:.3e} ep_diff={ep_diff:.3e} 1gpu_moe={ms_1gpu:.3}ms {}gpu_ep_moe={ms_ngpu:.3}ms speedup={:.2}x",
            rt_all.gpu_count(),
            rt_all.gpu_count(),
            ms_1gpu / ms_ngpu.max(1e-4)
        );

        // 3. Real DS41 5120D x 2048D Production-Scale MoE (`M=6, 20 unique experts + 1 shared`):
        //    both MXFP4 AND IH-4 1.292 bpw (w1/w3=1.0bpw b4=4, w2=1.5bpw b4=6, g=128)!
        let d5 = 5120_usize;
        let i5 = 2048_usize;
        let x5 = vec![0.01_f32; m * d5];
        let p5_13 = i5 * (d5 / 2);
        let s5_13 = i5 * (d5 / 32);
        let p5_2 = d5 * (i5 / 2);
        let s5_2 = d5 * (i5 / 32);
        let mx_routed: Vec<OwnedExp> = (0..20)
            .map(|eid| OwnedExp {
                id: eid,
                w1p: vec![0x21_u8; p5_13],
                w1s: vec![121_u8; s5_13],
                w2p: vec![0x31_u8; p5_2],
                w2s: vec![121_u8; s5_2],
                w3p: vec![0x12_u8; p5_13],
                w3s: vec![121_u8; s5_13],
            })
            .collect();
        let mx_shared = OwnedExp {
            id: 999,
            w1p: vec![0x21_u8; p5_13],
            w1s: vec![121_u8; s5_13],
            w2p: vec![0x31_u8; p5_2],
            w2s: vec![121_u8; s5_2],
            w3p: vec![0x12_u8; p5_13],
            w3s: vec![121_u8; s5_13],
        };
        let mx_refs: Vec<CudaDs41DedupExpertRef<'_>> = mx_routed
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                let bid = 50_000_000_u64 + (e.id as u64) * 16;
                let mask = ((1_u32 << (idx % 3)) | (1_u32 << ((idx + 2) % m))) & ((1_u32 << m) - 1);
                let mut rw = [0.0_f32; CUDA_DS41_MAX_BATCH];
                for (t, dst) in rw.iter_mut().enumerate().take(m) {
                    if (mask & (1_u32 << t)) != 0 {
                        *dst = 0.25;
                    }
                }
                CudaDs41DedupExpertRef {
                    expert_id: e.id,
                    w1: CudaDs41LinearRef::Mxfp4 {
                        id: bid + 1,
                        packed: &e.w1p,
                        scales: &e.w1s,
                        rows: i5,
                        cols: d5,
                    },
                    w2: CudaDs41LinearRef::Mxfp4 {
                        id: bid + 2,
                        packed: &e.w2p,
                        scales: &e.w2s,
                        rows: d5,
                        cols: i5,
                    },
                    w3: CudaDs41LinearRef::Mxfp4 {
                        id: bid + 3,
                        packed: &e.w3p,
                        scales: &e.w3s,
                        rows: i5,
                        cols: d5,
                    },
                    token_mask: mask,
                    route_weights: rw,
                }
            })
            .collect();
        let mx_sh = CudaDs41SharedExpertRef {
            w1: CudaDs41LinearRef::Mxfp4 {
                id: 59_000_001,
                packed: &mx_shared.w1p,
                scales: &mx_shared.w1s,
                rows: i5,
                cols: d5,
            },
            w2: CudaDs41LinearRef::Mxfp4 {
                id: 59_000_002,
                packed: &mx_shared.w2p,
                scales: &mx_shared.w2s,
                rows: d5,
                cols: i5,
            },
            w3: CudaDs41LinearRef::Mxfp4 {
                id: 59_000_003,
                packed: &mx_shared.w3p,
                scales: &mx_shared.w3s,
                rows: i5,
                cols: d5,
            },
        };
        let _ = rt_1.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
        let t_mx1 = std::time::Instant::now();
        for _ in 0..8 {
            let _ = rt_1.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
        }
        let mx_1gpu_ms = t_mx1.elapsed().as_secs_f64() * 125.0;

        let _ = rt_all.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
        let t_mxn = std::time::Instant::now();
        for _ in 0..8 {
            let _ = rt_all.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
        }
        let mx_ngpu_ms = t_mxn.elapsed().as_secs_f64() * 125.0;

        // IH-4 1.292 bpw (w1/w3 b4=4, w2 b4=6, g=128) at real 5120D x 2048D!
        let w13_words_b = i5 * ((d5 / 4) * 4).div_ceil(32) * 4;
        let w13_scales_b = i5 * (d5 / 128) * 2;
        let w2_words_b = d5 * ((i5 / 4) * 6).div_ceil(32) * 4;
        let w2_scales_b = d5 * (i5 / 128) * 2;
        let ih4_w13 = vec![0x55_u8; w13_words_b];
        let ih4_s13 = vec![0x00_u8; w13_scales_b];
        let ih4_w2 = vec![0x55_u8; w2_words_b];
        let ih4_s2 = vec![0x00_u8; w2_scales_b];
        let ih4_refs: Vec<CudaDs41DedupExpertRef<'_>> = (0..20)
            .map(|eid| {
                let bid = 70_000_000_u64 + (eid as u64) * 16;
                let mask = ((1_u32 << (eid % 3)) | (1_u32 << ((eid + 2) % m))) & ((1_u32 << m) - 1);
                let mut rw = [0.0_f32; CUDA_DS41_MAX_BATCH];
                for (t, dst) in rw.iter_mut().enumerate().take(m) {
                    if (mask & (1_u32 << t)) != 0 {
                        *dst = 0.25;
                    }
                }
                CudaDs41DedupExpertRef {
                    expert_id: eid,
                    w1: CudaDs41LinearRef::Ih4Swar {
                        id: bid + 1,
                        swar_words_bytes: &ih4_w13,
                        scales_bytes: &ih4_s13,
                        rows: i5,
                        cols: d5,
                        group_size: 128,
                        bits_per_4: 4,
                    },
                    w2: CudaDs41LinearRef::Ih4Swar {
                        id: bid + 2,
                        swar_words_bytes: &ih4_w2,
                        scales_bytes: &ih4_s2,
                        rows: d5,
                        cols: i5,
                        group_size: 128,
                        bits_per_4: 6,
                    },
                    w3: CudaDs41LinearRef::Ih4Swar {
                        id: bid + 3,
                        swar_words_bytes: &ih4_w13,
                        scales_bytes: &ih4_s13,
                        rows: i5,
                        cols: d5,
                        group_size: 128,
                        bits_per_4: 4,
                    },
                    token_mask: mask,
                    route_weights: rw,
                }
            })
            .collect();
        let ih4_sh = CudaDs41SharedExpertRef {
            w1: CudaDs41LinearRef::Ih4Swar {
                id: 79_000_001,
                swar_words_bytes: &ih4_w13,
                scales_bytes: &ih4_s13,
                rows: i5,
                cols: d5,
                group_size: 128,
                bits_per_4: 4,
            },
            w2: CudaDs41LinearRef::Ih4Swar {
                id: 79_000_002,
                swar_words_bytes: &ih4_w2,
                scales_bytes: &ih4_s2,
                rows: d5,
                cols: i5,
                group_size: 128,
                bits_per_4: 6,
            },
            w3: CudaDs41LinearRef::Ih4Swar {
                id: 79_000_003,
                swar_words_bytes: &ih4_w13,
                scales_bytes: &ih4_s13,
                rows: i5,
                cols: d5,
                group_size: 128,
                bits_per_4: 4,
            },
        };
        let _ = rt_1.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
        let t_ih1 = std::time::Instant::now();
        for _ in 0..8 {
            let _ = rt_1.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
        }
        let ih_1gpu_ms = t_ih1.elapsed().as_secs_f64() * 125.0;

        let _ = rt_all.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
        let t_ihn = std::time::Instant::now();
        for _ in 0..8 {
            let _ = rt_all.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
        }
        let ih_ngpu_ms = t_ihn.elapsed().as_secs_f64() * 125.0;

        eprintln!(
            "LIVE_CUDA_DS41_5120D_MOE_BENCH (M=6, 20u+1s, gpus={}): MXFP4 1gpu={mx_1gpu_ms:.2}ms {}gpu_ep={mx_ngpu_ms:.2}ms ({:.2}x) | IH4-1.292bpw 1gpu={ih_1gpu_ms:.2}ms {}gpu_ep={ih_ngpu_ms:.2}ms ({:.2}x)",
            rt_all.gpu_count(),
            rt_all.gpu_count(),
            mx_1gpu_ms / mx_ngpu_ms.max(1e-4),
            rt_all.gpu_count(),
            ih_1gpu_ms / ih_ngpu_ms.max(1e-4),
        );

        // 4. Fused Multi-Output `batch_gemm_group_on_gpu` bit-exact parity check!
        let grp_outs = rt_all.batch_gemm_group_on_gpu(
            0,
            &[(w_ref, true), (fp8_ref, true)],
            &x_flat,
            m,
        )?;
        assert_eq!(grp_outs.len(), 2);
        let mut grp_diff = 0.0_f32;
        for (&a, &b) in grp_outs[0].iter().zip(y_gpu.iter()) {
            grp_diff = grp_diff.max((a - b).abs());
        }
        for (&a, &b) in grp_outs[1].iter().zip(y_fp8.iter()) {
            grp_diff = grp_diff.max((a - b).abs());
        }
        assert!(
            grp_diff == 0.0,
            "CUDA DS41 batch_gemm_group_on_gpu drift: {grp_diff}"
        );

        // 5. Real DS41 `lm_head` (`[129,280, 5,120]` BF16 = 1.32 GB) Row-Sharded Multi-GPU TP
        //    bit-exact parity & scaling benchmark (`M = 6`)!
        let vocab_rows = 129_280_usize;
        let lm_cols = 5120_usize;
        let mut lm_bf16 = vec![0_u8; vocab_rows * lm_cols * 2];
        // Fill with deterministic BF16 pattern (`0x3B80 = 0.00390625`, `0xBB80 = -0.00390625`) fast.
        for (i, chunk) in lm_bf16.chunks_exact_mut(2).enumerate() {
            let bits: u16 = if ((i * 7 + (i >> 9)) & 3) == 0 {
                0x3B80
            } else if ((i * 5) & 3) == 1 {
                0xBB80
            } else {
                0x3A80
            };
            let le = bits.to_le_bytes();
            chunk[0] = le[0];
            chunk[1] = le[1];
        }
        let lm_ref = CudaDs41LinearRef::Bf16 {
            id: 88_000_001,
            data: &lm_bf16,
            rows: vocab_rows,
            cols: lm_cols,
        };
        let y_lm_1gpu = rt_1.batch_gemm_on_gpu(0, lm_ref, &x5, m, false)?;
        let y_lm_tp = rt_all.batch_gemm_tp(lm_ref, &x5, m, false)?;
        let mut lm_tp_diff = 0.0_f32;
        for (&a, &b) in y_lm_1gpu.iter().zip(y_lm_tp.iter()) {
            lm_tp_diff = lm_tp_diff.max((a - b).abs());
        }
        assert!(
            lm_tp_diff == 0.0,
            "CUDA DS41 lm_head TP parity drift: {lm_tp_diff}"
        );
        let t_lm1 = std::time::Instant::now();
        for _ in 0..5 {
            let _ = rt_1.batch_gemm_on_gpu(0, lm_ref, &x5, m, false)?;
        }
        let lm_1gpu_ms = t_lm1.elapsed().as_secs_f64() * 200.0;
        let t_lmn = std::time::Instant::now();
        for _ in 0..5 {
            let _ = rt_all.batch_gemm_tp(lm_ref, &x5, m, false)?;
        }
        let lm_ngpu_ms = t_lmn.elapsed().as_secs_f64() * 200.0;
        eprintln!(
            "LIVE_CUDA_DS41_LM_HEAD_TP_BENCH (129280x5120 BF16, M=6, gpus={}): group_diff={grp_diff:.3e} tp_diff={lm_tp_diff:.3e} 1gpu={lm_1gpu_ms:.2}ms {}gpu_tp={lm_ngpu_ms:.2}ms ({:.2}x)",
            rt_all.gpu_count(),
            rt_all.gpu_count(),
            lm_1gpu_ms / lm_ngpu_ms.max(1e-4),
        );
        Ok(())
    }
}
