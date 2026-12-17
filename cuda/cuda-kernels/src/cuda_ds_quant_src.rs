//! Header-free NVRTC CUDA C++ quantization kernels for DeepSeek-V4.1, zero-LUT 4D IH-4 SWAR,
//! 2D OutPair VQ (`b=1..=9`), native `MXFP4 + UE8M0` + dynamic `FP8` power-of-two `act_quant`,
//! GGML `IQ2_S` (`256 elems / 82 B`), and Volta SM70 `W4A16` / `__dp4a` (`Q29`, `Q51`, `Q75`).
//!
//! Every source constant is strictly header-free (zero `#include` directives) so NVRTC compiles
//! cleanly across SM70..SM121 without system CUDA header dependencies.

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_cuda_device::{CompiledPtxModule, SmVersion, compile_cuda_source_to_ptx};

/// Zero-LUT pure-ALU 4D Hadamard butterfly SWAR unpack kernel (`tv_cuda_ds_ih4_swar_gemv`, `Q75`).
///
/// - Register-only: ZERO `__shared__` memory LUT, ZERO shared-memory bank conflicts.
/// - Supports all 9 exact half-bit rates `B_4 in {2, 4, 6, 8, 10, 12, 14, 16, 18}`.
pub const CUDA_DS_IH4_SWAR_GEMV_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_ih4_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = (float)mant * 5.9604644775390625e-8f;
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7F800000u | (mant << 13u));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

__device__ __forceinline__ float tv_ih4_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// 1 warp (32 threads) per output row, register-only zero-LUT pure-ALU 4D Hadamard butterfly.
extern "C" __global__ void tv_cuda_ds_ih4_swar_gemv(
    const uint32_t* __restrict__ SwarWords,
    const uint16_t* __restrict__ ScalesF16,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t group_size,
    uint32_t bits_per_4,
    uint32_t words_per_row,
    uint32_t groups_per_row)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint32_t quads_per_row = cols >> 2u;
    uint32_t quads_per_group = group_size >> 2u;
    uint32_t code_mask = (1u << bits_per_4) - 1u;

    const uint32_t* row_words = SwarWords + (uint64_t)row * (uint64_t)words_per_row;
    const uint16_t* row_scales = ScalesF16 + (uint64_t)row * (uint64_t)groups_per_row;
    float acc = 0.0f;

    if (bits_per_4 == 2u) {
        for (uint32_t q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint32_t bit_pos = q_idx << 1u;
            uint32_t code = (row_words[bit_pos >> 5u] >> (bit_pos & 31u)) & 0x3u;
            float half_s = 0.5f * tv_ih4_f16_to_f32(row_scales[q_idx / quads_per_group]);
            float c0 = (float)(((int32_t)(code & 1u) * 2) - 1);
            float c1 = (float)(((int32_t)((code >> 1u) & 1u) * 2) - 1);
            float t0 = c0 + c1;
            float t1 = c0 - c1;
            uint32_t x_off = q_idx << 2u;
            acc = fmaf(half_s * t0, X[x_off + 0u], acc);
            acc = fmaf(half_s * t1, X[x_off + 1u], acc);
            acc = fmaf(half_s * t0, X[x_off + 2u], acc);
            acc = fmaf(half_s * t1, X[x_off + 3u], acc);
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
            int32_t lo_scale = 1 << (int32_t)shift_lo;
            float c2 = (float)(((q2 * 2 + 1) - bias_lo) * lo_scale);
            float c3 = (float)(((q3 * 2 + 1) - bias_lo) * lo_scale);

            float t0 = c0 + c1;
            float t1 = c0 - c1;
            float t2 = c2 + c3;
            float t3 = c2 - c3;
            float half_s = 0.5f * tv_ih4_f16_to_f32(row_scales[q_idx / quads_per_group]);

            uint32_t x_off = q_idx << 2u;
            acc = fmaf(half_s * (t0 + t2), X[x_off + 0u], acc);
            acc = fmaf(half_s * (t1 + t3), X[x_off + 1u], acc);
            acc = fmaf(half_s * (t0 - t2), X[x_off + 2u], acc);
            acc = fmaf(half_s * (t1 - t3), X[x_off + 3u], acc);
        }
    }

    float sum = tv_ih4_warp_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// 2D output-row pair VQ GEMV (`tv_cuda_ds_pair_gemv`, `b in 1..=9`, `uint16_t` index, `Q75`).
pub const CUDA_DS_PAIR_GEMV_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_pair_f16_to_f32(uint16_t h) {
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

__device__ __forceinline__ float tv_pair_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// 1 warp per output-row pair (2p, 2p+1). Uses uint16_t code_idx so b=9 (0..=511) never truncates.
extern "C" __global__ void tv_cuda_ds_pair_gemv(
    const uint8_t* __restrict__ PackedIdx,
    const uint16_t* __restrict__ CodebookF16,
    const uint16_t* __restrict__ RowScalesF16,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t bits_per_pair,
    uint32_t tier_mode)
{
    __shared__ uint16_t smem_cb[128];
    uint32_t cb_len = 1u << bits_per_pair;
    bool use_fused = (bits_per_pair <= 6u) && (tier_mode == 0u);
    if (use_fused) {
        for (uint32_t i = threadIdx.x; i < cb_len * 2u; i += blockDim.x) {
            smem_cb[i] = CodebookF16[i];
        }
    }
    __syncthreads();

    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t pair_rows = (rows + 1u) >> 1u;
    uint32_t pair_row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (pair_row >= pair_rows) return;

    uint32_t mask = (1u << bits_per_pair) - 1u;
    uint64_t pair_base = (uint64_t)pair_row * (uint64_t)cols;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t k = lane; k < cols; k += 32u) {
        uint64_t bit_pos = (pair_base + (uint64_t)k) * (uint64_t)bits_per_pair;
        uint64_t byte_idx = bit_pos >> 3ULL;
        uint32_t bit_off = (uint32_t)(bit_pos & 7ULL);
        uint32_t raw = (uint32_t)PackedIdx[byte_idx];
        if (bit_off + bits_per_pair > 8u) {
            raw |= ((uint32_t)PackedIdx[byte_idx + 1ULL]) << 8u;
        }
        if (bit_off + bits_per_pair > 16u) {
            raw |= ((uint32_t)PackedIdx[byte_idx + 2ULL]) << 16u;
        }
        uint16_t code_idx = (uint16_t)((raw >> bit_off) & mask);
        uint32_t cb_off = ((uint32_t)code_idx) << 1u;
        uint16_t h0 = use_fused ? smem_cb[cb_off] : CodebookF16[cb_off];
        uint16_t h1 = use_fused ? smem_cb[cb_off + 1u] : CodebookF16[cb_off + 1u];
        float xv = X[k];
        acc0 = fmaf(tv_pair_f16_to_f32(h0), xv, acc0);
        acc1 = fmaf(tv_pair_f16_to_f32(h1), xv, acc1);
    }

    float sum0 = tv_pair_warp_sum(acc0);
    float sum1 = tv_pair_warp_sum(acc1);
    if (lane == 0u) {
        uint32_t r0 = pair_row * 2u;
        uint32_t r1 = r0 + 1u;
        Y[r0] = sum0 * tv_pair_f16_to_f32(RowScalesF16[r0]);
        if (r1 < rows) {
            Y[r1] = sum1 * tv_pair_f16_to_f32(RowScalesF16[r1]);
        }
    }
}
"#;

/// DeepSeek-V4.1 native `MXFP4 + UE8M0` + dynamic `FP8` power-of-two `act_quant` GEMV
/// (`tv_cuda_mxfp4_ue8m0_gemv`, `Q29`).
pub const CUDA_MXFP4_UE8M0_GEMV_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_mx_fp4_e2m1_to_f32(uint32_t nib) {
    uint32_t mag = nib & 0x07u;
    float v = (mag <= 4u) ? ((float)mag * 0.5f)
            : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

__device__ __forceinline__ float tv_mx_ue8m0_to_f32(uint8_t u) {
    if (u == 255u) return __uint_as_float(0x7FC00000u);
    if (u == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(((uint32_t)u) << 23u);
}

__device__ __forceinline__ uint8_t tv_mx_f32_to_ue8m0_ceil_pow2(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t exp_bits = (bits >> 23u) & 0xFFu;
    uint32_t mant_bits = bits & 0x007FFFFFu;
    if ((bits & 0x80000000u) != 0u || exp_bits == 0xFFu || (exp_bits == 0u && mant_bits == 0u)) {
        return 255u;
    }
    uint32_t biased = (exp_bits == 0u) ? ((bits > 0x00400000u) ? 1u : 0u)
                                       : (exp_bits + ((mant_bits != 0u) ? 1u : 0u));
    return (uint8_t)((biased > 254u) ? 255u : biased);
}

__device__ __forceinline__ uint8_t tv_mx_f32_to_fp8_e4m3_sat(float val) {
    uint32_t bits = __float_as_uint(val);
    uint8_t sign = (uint8_t)((bits >> 31u) << 7u);
    int32_t exp32 = (int32_t)((bits >> 23u) & 0xFFu);
    uint32_t mant32 = bits & 0x007FFFFFu;
    if (exp32 == 0xFF) return (mant32 != 0u) ? (uint8_t)(sign | 0x7Fu) : (uint8_t)(sign | 0x7Eu);
    if (exp32 == 0) return sign;
    int32_t unbiased = exp32 - 127;
    if (unbiased < -10) return sign;
    if (unbiased < -6) {
        uint32_t sig = 0x00800000u | mant32;
        uint32_t shift = (uint32_t)(14 - unbiased);
        uint32_t q = sig >> shift;
        uint32_t guard_bit = 1u << (shift - 1u);
        bool guard = (sig & guard_bit) != 0u;
        bool sticky = (sig & (guard_bit - 1u)) != 0u;
        uint32_t q_r = q + ((guard && (sticky || ((q & 1u) != 0u))) ? 1u : 0u);
        return (q_r >= 8u) ? (uint8_t)(sign | 0x08u) : (uint8_t)(sign | (uint8_t)q_r);
    }
    int32_t exp_out = unbiased + 7;
    bool guard = (mant32 & (1u << 19u)) != 0u;
    bool sticky = (mant32 & ((1u << 19u) - 1u)) != 0u;
    bool lsb = ((mant32 >> 20u) & 1u) != 0u;
    uint32_t mant_out = (mant32 >> 20u) + ((guard && (sticky || lsb)) ? 1u : 0u);
    if (mant_out >= 8u) { mant_out = 0u; exp_out += 1; }
    if (exp_out > 15 || (exp_out == 15 && mant_out >= 7u)) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | (uint8_t)(exp_out << 3) | (uint8_t)mant_out);
}

__device__ __forceinline__ float tv_mx_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = ((uint32_t)(b & 0x80u)) << 24u;
    uint32_t e = (uint32_t)((b >> 3u) & 0x0Fu);
    uint32_t m = (uint32_t)(b & 0x07u);
    if (e == 0u) { float v = (float)m * 0.001953125f; return (s != 0u) ? -v : v; }
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ float tv_mx_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float tv_mx_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// Native DS V4.1 MXFP4 + UE8M0 GEMV with optional online dynamic FP8 power-of-two act_quant
// (act_quant_mode == 1 quantizes each 32-element activation group via exact bit-level UE8M0).
extern "C" __global__ void tv_cuda_mxfp4_ue8m0_gemv(
    const uint8_t* __restrict__ WPacked,
    const uint8_t* __restrict__ WScales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t cols,
    uint32_t act_quant_mode)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint32_t packed_cols = cols >> 1u;
    uint32_t scale_cols = (cols + 31u) >> 5u;
    const uint8_t* row_packed = WPacked + (uint64_t)row * (uint64_t)packed_cols;
    const uint8_t* row_scales = WScales + (uint64_t)row * (uint64_t)scale_cols;
    float acc = 0.0f;

    if (act_quant_mode != 0u) {
        for (uint32_t g = 0u; g < scale_cols; ++g) {
            uint32_t col = g * 32u + lane;
            float xv = (col < cols) ? X[col] : 0.0f;
            float amax = tv_mx_warp_max(fabsf(xv));
            float a = fmaxf(amax, 1e-4f);
            uint8_t s_u8 = tv_mx_f32_to_ue8m0_ceil_pow2(a / 448.0f);
            float s_act = tv_mx_ue8m0_to_f32(s_u8);
            float scaled = fminf(fmaxf(xv / s_act, -448.0f), 448.0f);
            float x_q = tv_mx_fp8_e4m3_to_f32(tv_mx_f32_to_fp8_e4m3_sat(scaled)) * s_act;
            if (col < cols) {
                uint8_t p_byte = row_packed[col >> 1u];
                uint32_t nib = ((col & 1u) == 0u) ? (uint32_t)(p_byte & 0x0Fu)
                                                  : (uint32_t)((p_byte >> 4u) & 0x0Fu);
                float w = tv_mx_fp4_e2m1_to_f32(nib) * tv_mx_ue8m0_to_f32(row_scales[g]);
                acc = fmaf(w, x_q, acc);
            }
        }
    } else {
        for (uint32_t j = lane; j < packed_cols; j += 32u) {
            uint32_t col_even = j << 1u;
            float scale = tv_mx_ue8m0_to_f32(row_scales[col_even >> 5u]);
            uint8_t packed = row_packed[j];
            float w_even = tv_mx_fp4_e2m1_to_f32((uint32_t)(packed & 0x0Fu)) * scale;
            float w_odd = tv_mx_fp4_e2m1_to_f32((uint32_t)((packed >> 4u) & 0x0Fu)) * scale;
            acc = fmaf(w_even, X[col_even], acc);
            acc = fmaf(w_odd, X[col_even + 1u], acc);
        }
    }

    float sum = tv_mx_warp_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// GGML `IQ2_S` (`256 elems / 82 B`) tiled warp-reduce GEMV (`tv_cuda_iq2_s_gemv`, `Q29`).
pub const CUDA_IQ2_S_GEMV_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_iq2s_f16_to_f32(uint16_t h) {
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

__device__ __forceinline__ float tv_iq2s_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

static __constant__ const uint16_t TV_CUDA_IQ2S_GRID_PACKED[1024] = {
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0014, 0x0016, 0x0019, 0x0020, 0x0022, 0x0025, 0x0028, 0x0041, 0x0044, 0x0046,
    0x0049, 0x0050, 0x0052, 0x0055, 0x0058, 0x0061, 0x0064, 0x0066, 0x0069, 0x0080, 0x0082, 0x0085, 0x0088, 0x0091, 0x0094, 0x00a0,
    0x00a5, 0x00aa, 0x0101, 0x0104, 0x0106, 0x0109, 0x0110, 0x0112, 0x0115, 0x0118, 0x0121, 0x0124, 0x0140, 0x0142, 0x0145, 0x0148,
    0x0151, 0x0154, 0x0156, 0x0159, 0x0160, 0x0165, 0x0168, 0x0181, 0x0184, 0x0190, 0x0192, 0x0195, 0x01a1, 0x01a4, 0x0200, 0x0202,
    0x0205, 0x0208, 0x0211, 0x0214, 0x0220, 0x022a, 0x0241, 0x0244, 0x0246, 0x0249, 0x0250, 0x0255, 0x0280, 0x0285, 0x028a, 0x0294,
    0x02a2, 0x0401, 0x0404, 0x0406, 0x0409, 0x0410, 0x0412, 0x0415, 0x0418, 0x0421, 0x0424, 0x0426, 0x0429, 0x0440, 0x0442, 0x0445,
    0x0448, 0x044a, 0x0451, 0x0454, 0x0456, 0x0459, 0x0460, 0x0462, 0x0465, 0x0481, 0x0484, 0x0486, 0x0489, 0x0490, 0x0495, 0x0498,
    0x04a1, 0x04a4, 0x0500, 0x0502, 0x0505, 0x0508, 0x050a, 0x0511, 0x0514, 0x0516, 0x0519, 0x0520, 0x0525, 0x0528, 0x0541, 0x0544,
    0x0546, 0x0549, 0x0550, 0x0552, 0x0555, 0x0558, 0x0561, 0x0564, 0x0580, 0x0582, 0x0585, 0x0588, 0x0591, 0x0594, 0x05a0, 0x0601,
    0x0604, 0x0606, 0x0609, 0x0610, 0x0615, 0x0640, 0x0645, 0x0648, 0x0651, 0x0654, 0x0660, 0x0681, 0x0684, 0x0690, 0x0800, 0x0802,
    0x0805, 0x0808, 0x0811, 0x0814, 0x0816, 0x0819, 0x0820, 0x0825, 0x082a, 0x0841, 0x0844, 0x0846, 0x0849, 0x0850, 0x0852, 0x0855,
    0x0858, 0x0861, 0x0864, 0x0880, 0x0885, 0x0894, 0x08aa, 0x0901, 0x0904, 0x0910, 0x0912, 0x0915, 0x0918, 0x0921, 0x0940, 0x0945,
    0x0948, 0x0951, 0x0954, 0x0960, 0x0981, 0x0990, 0x0a00, 0x0a11, 0x0a14, 0x0a22, 0x0a28, 0x0a2a, 0x0a50, 0x0a99, 0x1001, 0x1004,
    0x1006, 0x1009, 0x1010, 0x1012, 0x1015, 0x1018, 0x1021, 0x1024, 0x1026, 0x1040, 0x1042, 0x1045, 0x1048, 0x1051, 0x1054, 0x1056,
    0x1059, 0x1060, 0x1062, 0x1065, 0x1068, 0x1081, 0x1084, 0x1086, 0x1090, 0x1095, 0x1098, 0x10a1, 0x10a4, 0x1100, 0x1102, 0x1105,
    0x1108, 0x110a, 0x1111, 0x1114, 0x1116, 0x1119, 0x1120, 0x1122, 0x1125, 0x1128, 0x1141, 0x1144, 0x1146, 0x1149, 0x1150, 0x1152,
    0x1155, 0x1158, 0x1161, 0x1164, 0x1180, 0x1182, 0x1185, 0x1188, 0x1191, 0x1194, 0x1201, 0x1204, 0x1209, 0x1210, 0x1215, 0x1221,
    0x1224, 0x1240, 0x1245, 0x1251, 0x1254, 0x1281, 0x1284, 0x1290, 0x1400, 0x1402, 0x1405, 0x1408, 0x1411, 0x1414, 0x1416, 0x1419,
    0x1420, 0x1425, 0x1428, 0x1441, 0x1444, 0x1446, 0x1449, 0x1450, 0x1452, 0x1455, 0x1458, 0x1461, 0x1464, 0x1480, 0x1482, 0x1485,
    0x1488, 0x1491, 0x1494, 0x14a0, 0x1501, 0x1504, 0x1506, 0x1509, 0x1510, 0x1512, 0x1515, 0x1518, 0x1521, 0x1524, 0x1540, 0x1542,
    0x1545, 0x1548, 0x1551, 0x1554, 0x1560, 0x1581, 0x1584, 0x1590, 0x1600, 0x1605, 0x1608, 0x1611, 0x1614, 0x1620, 0x1641, 0x1644,
    0x1650, 0x1680, 0x16aa, 0x1801, 0x1804, 0x1806, 0x1809, 0x1810, 0x1815, 0x1818, 0x1821, 0x1840, 0x1842, 0x1845, 0x1848, 0x1851,
    0x1854, 0x1860, 0x1881, 0x1884, 0x1900, 0x1902, 0x1905, 0x1908, 0x1911, 0x1914, 0x1920, 0x1941, 0x1944, 0x1950, 0x1969, 0x19a2,
    0x1a04, 0x1a10, 0x1a40, 0x1a56, 0x2000, 0x2002, 0x2005, 0x2008, 0x2011, 0x2014, 0x2016, 0x2019, 0x2020, 0x2025, 0x202a, 0x2041,
    0x2044, 0x2050, 0x2052, 0x2055, 0x2064, 0x2080, 0x208a, 0x2094, 0x20aa, 0x2101, 0x2104, 0x2110, 0x2112, 0x2115, 0x2121, 0x2140,
    0x2142, 0x2145, 0x2151, 0x2154, 0x2160, 0x2181, 0x2184, 0x2190, 0x2200, 0x220a, 0x2222, 0x2228, 0x222a, 0x2244, 0x2250, 0x2288,
    0x228a, 0x22a8, 0x2401, 0x2404, 0x2406, 0x2409, 0x2410, 0x2415, 0x2418, 0x2421, 0x2424, 0x2440, 0x2442, 0x2445, 0x2448, 0x2451,
    0x2454, 0x2460, 0x2481, 0x2484, 0x2490, 0x2500, 0x2505, 0x2508, 0x2511, 0x2514, 0x2520, 0x2541, 0x2544, 0x2550, 0x2566, 0x2580,
    0x2601, 0x2604, 0x2610, 0x2640, 0x2659, 0x2800, 0x2805, 0x2811, 0x2814, 0x2841, 0x2844, 0x2850, 0x288a, 0x28aa, 0x2901, 0x2904,
    0x2910, 0x2995, 0x2a0a, 0x2a22, 0x2a64, 0x2a88, 0x2a8a, 0x4001, 0x4004, 0x4006, 0x4009, 0x4010, 0x4012, 0x4015, 0x4018, 0x401a,
    0x4021, 0x4024, 0x4026, 0x4040, 0x4042, 0x4045, 0x4048, 0x404a, 0x4051, 0x4054, 0x4056, 0x4059, 0x4060, 0x4062, 0x4065, 0x4081,
    0x4084, 0x4090, 0x4095, 0x4098, 0x40a1, 0x40a4, 0x4100, 0x4102, 0x4105, 0x4108, 0x4111, 0x4114, 0x4116, 0x4119, 0x4120, 0x4122,
    0x4125, 0x4141, 0x4144, 0x4146, 0x4149, 0x4150, 0x4152, 0x4155, 0x4158, 0x4161, 0x4164, 0x4180, 0x4182, 0x4185, 0x4188, 0x4191,
    0x4194, 0x41a0, 0x4201, 0x4204, 0x4210, 0x4212, 0x4215, 0x4218, 0x4224, 0x4240, 0x4245, 0x4248, 0x4251, 0x4254, 0x4260, 0x4281,
    0x4284, 0x4400, 0x4402, 0x4405, 0x4408, 0x440a, 0x4411, 0x4414, 0x4416, 0x4419, 0x4420, 0x4422, 0x4425, 0x4428, 0x4441, 0x4444,
    0x4446, 0x4449, 0x4450, 0x4452, 0x4455, 0x4458, 0x4461, 0x4464, 0x4480, 0x4482, 0x4485, 0x4488, 0x4491, 0x4494, 0x44a0, 0x4501,
    0x4504, 0x4506, 0x4509, 0x4510, 0x4512, 0x4515, 0x4518, 0x4521, 0x4524, 0x4540, 0x4542, 0x4545, 0x4548, 0x4551, 0x4554, 0x4560,
    0x456a, 0x4581, 0x4584, 0x4590, 0x4600, 0x4602, 0x4605, 0x4608, 0x4611, 0x4614, 0x4620, 0x4641, 0x4644, 0x4650, 0x4680, 0x46a5,
    0x4801, 0x4804, 0x4809, 0x4810, 0x4812, 0x4815, 0x4818, 0x4821, 0x4824, 0x4840, 0x4842, 0x4845, 0x4848, 0x4851, 0x4854, 0x4860,
    0x4884, 0x4890, 0x4900, 0x4902, 0x4905, 0x4908, 0x4911, 0x4914, 0x4920, 0x4941, 0x4944, 0x4950, 0x4980, 0x4996, 0x4a01, 0x4a04,
    0x4a10, 0x4a40, 0x5000, 0x5002, 0x5005, 0x5008, 0x5011, 0x5014, 0x5016, 0x5019, 0x5020, 0x5022, 0x5025, 0x5028, 0x5041, 0x5044,
    0x5046, 0x5049, 0x5050, 0x5052, 0x5055, 0x5058, 0x5061, 0x5064, 0x5080, 0x5082, 0x5085, 0x5088, 0x5091, 0x5094, 0x5101, 0x5104,
    0x5106, 0x5109, 0x5110, 0x5112, 0x5115, 0x5118, 0x5121, 0x5124, 0x5140, 0x5142, 0x5145, 0x5148, 0x5151, 0x5154, 0x5160, 0x5181,
    0x5184, 0x5190, 0x5200, 0x5205, 0x5208, 0x5211, 0x5214, 0x5220, 0x5241, 0x5244, 0x5250, 0x5269, 0x5280, 0x5401, 0x5404, 0x5406,
    0x5409, 0x5410, 0x5412, 0x5415, 0x5418, 0x5421, 0x5424, 0x5440, 0x5442, 0x5445, 0x5448, 0x5451, 0x5454, 0x5460, 0x5481, 0x5484,
    0x5490, 0x5500, 0x5502, 0x5505, 0x5508, 0x5511, 0x5514, 0x5520, 0x5541, 0x5544, 0x5550, 0x5580, 0x5601, 0x5604, 0x5610, 0x5626,
    0x5640, 0x5800, 0x5802, 0x5805, 0x5808, 0x5811, 0x5814, 0x5820, 0x5841, 0x5844, 0x5850, 0x585a, 0x5880, 0x5901, 0x5904, 0x5910,
    0x5940, 0x5a00, 0x5a19, 0x5a85, 0x5aa8, 0x6001, 0x6004, 0x6006, 0x6010, 0x6012, 0x6015, 0x6018, 0x6021, 0x6024, 0x6040, 0x6045,
    0x6048, 0x6051, 0x6054, 0x6060, 0x6084, 0x6090, 0x6100, 0x6102, 0x6105, 0x6108, 0x6111, 0x6114, 0x6120, 0x6141, 0x6144, 0x6150,
    0x6180, 0x6199, 0x6204, 0x6210, 0x6240, 0x6256, 0x62a1, 0x6400, 0x6405, 0x6408, 0x6411, 0x6414, 0x6420, 0x6441, 0x6444, 0x6450,
    0x6480, 0x6501, 0x6504, 0x6510, 0x6540, 0x654a, 0x6568, 0x6592, 0x6600, 0x6694, 0x6801, 0x6804, 0x6810, 0x6865, 0x6898, 0x6900,
    0x692a, 0x6a42, 0x6aa1, 0x8000, 0x8002, 0x8005, 0x8008, 0x8011, 0x8014, 0x8019, 0x8020, 0x8025, 0x8041, 0x8044, 0x8050, 0x8052,
    0x8055, 0x8058, 0x8061, 0x8080, 0x8085, 0x8091, 0x8094, 0x8101, 0x8104, 0x8109, 0x8110, 0x8112, 0x8115, 0x8118, 0x8121, 0x8124,
    0x8140, 0x8142, 0x8145, 0x8148, 0x8151, 0x8154, 0x8181, 0x8184, 0x8190, 0x81a9, 0x8200, 0x8205, 0x820a, 0x8211, 0x8214, 0x8241,
    0x8244, 0x8250, 0x8401, 0x8404, 0x8406, 0x8409, 0x8410, 0x8412, 0x8415, 0x8418, 0x8421, 0x8440, 0x8442, 0x8445, 0x8448, 0x8451,
    0x8454, 0x8460, 0x8481, 0x8484, 0x8490, 0x8500, 0x8502, 0x8505, 0x8508, 0x8511, 0x8514, 0x8520, 0x8541, 0x8544, 0x8550, 0x8580,
    0x858a, 0x8601, 0x8604, 0x8610, 0x8629, 0x8640, 0x8800, 0x8805, 0x8811, 0x8814, 0x8841, 0x8844, 0x8850, 0x88a2, 0x8901, 0x8904,
    0x8940, 0x8965, 0x8a22, 0x8a58, 0x8a5a, 0x8a82, 0x8aa2, 0x9001, 0x9004, 0x9009, 0x9010, 0x9012, 0x9015, 0x9018, 0x9024, 0x9040,
    0x9042, 0x9045, 0x9048, 0x9051, 0x9054, 0x9060, 0x9081, 0x9084, 0x9090, 0x9100, 0x9105, 0x9111, 0x9114, 0x9141, 0x9144, 0x9150,
    0x915a, 0x9201, 0x9204, 0x9210, 0x9240, 0x92a6, 0x9400, 0x9402, 0x9405, 0x9408, 0x9411, 0x9414, 0x9420, 0x9441, 0x9444, 0x9450,
    0x9480, 0x9496, 0x9501, 0x9504, 0x9510, 0x9540, 0x9598, 0x95a1, 0x9600, 0x9646, 0x9664, 0x9801, 0x9804, 0x9810, 0x9826, 0x9840,
    0x98a9, 0x9900, 0x9949, 0x9952, 0x9a90, 0xa000, 0xa005, 0xa00a, 0xa014, 0xa022, 0xa02a, 0xa041, 0xa044, 0xa050, 0xa0a2, 0xa0aa,
    0xa140, 0xa165, 0xa202, 0xa20a, 0xa222, 0xa228, 0xa22a, 0xa282, 0xa288, 0xa28a, 0xa2a8, 0xa401, 0xa404, 0xa410, 0xa440, 0xa489,
    0xa4a4, 0xa500, 0xa519, 0xa651, 0xa80a, 0xa828, 0xa8a2, 0xa954, 0xa986, 0xaa08, 0xaa0a, 0xaa20, 0xaa22, 0xaa28, 0xaa88, 0xaaaa
};

// Tiled 256-elem / 82-byte IQ2_S warp-reduce GEMV (1 warp per output row, 8 weights per lane).
extern "C" __global__ void tv_cuda_iq2_s_gemv(
    const uint8_t* __restrict__ WIq2s,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t blocks_per_row)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint32_t ib32 = lane >> 2u;
    uint32_t l = lane & 3u;
    uint64_t row_off = (uint64_t)row * (uint64_t)blocks_per_row * 82ULL;
    float acc = 0.0f;

    for (uint32_t b = 0u; b < blocks_per_row; ++b) {
        const uint8_t* blk = WIq2s + row_off + (uint64_t)b * 82ULL;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8u);
        float d = tv_iq2s_f16_to_f32(d_bits);

        uint8_t sc_byte = blk[74u + ib32];
        float sc_nib = (l < 2u) ? (float)(sc_byte & 0x0Fu) : (float)(sc_byte >> 4u);
        float dl = d * (0.5f + sc_nib) * 0.25f;

        uint32_t idx_lo = (uint32_t)blk[2u + ib32 * 4u + l];
        uint8_t qh_byte = blk[66u + ib32];
        uint32_t idx_hi = ((uint32_t)((qh_byte >> (2u * l)) & 0x03u)) << 8u;
        uint16_t packed_g = TV_CUDA_IQ2S_GRID_PACKED[(idx_lo | idx_hi) & 0x3FFu];
        uint8_t sign_byte = blk[34u + ib32 * 4u + l];

        uint32_t x_base = b * 256u + ib32 * 32u + l * 8u;
        float sub = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t sym = (uint32_t)((packed_g >> (2u * j)) & 0x03u);
            float mag = (sym == 0u) ? 8.0f : ((sym == 1u) ? 25.0f : 43.0f);
            float sgn = ((sign_byte & (uint8_t)(1u << j)) != 0u) ? -1.0f : 1.0f;
            sub = fmaf(mag * sgn, X[x_base + j], sub);
        }
        acc = fmaf(dl, sub, acc);
    }

    float sum = tv_iq2s_warp_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// Volta SM70 FP16-unpack + `__dp4a` quantized GEMV (`tv_cuda_sm70_w4a16_dp4a`, `Q29`).
///
/// STRICTLY Volta SM70-clean: ZERO BF16, ZERO FP8, ZERO NVFP4, ZERO `cp.async`, ZERO `wgmma`,
/// ZERO `tcgen05` instructions!
pub const CUDA_SM70_W4A16_DP4A_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ int32_t tv_sm70_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float tv_sm70_f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float tv_sm70_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Volta SM70 W4A16 FP16-unpack (use_dp4a == 0) + INT8x4 dp4a (use_dp4a == 1) GEMV.
// Block format: standard 18B Q4_0 (2B FP16 scale + 16B split-half 4-bit nibbles centered at -8).
extern "C" __global__ void tv_cuda_sm70_w4a16_dp4a(
    const uint8_t* __restrict__ W4,
    const uint16_t* __restrict__ XF16,
    const int32_t* __restrict__ XQ8,
    const float* __restrict__ XScales,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t blocks_per_row,
    uint32_t use_dp4a)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint64_t row_off = (uint64_t)row * (uint64_t)blocks_per_row * 18ULL;
    float acc = 0.0f;

    if (use_dp4a != 0u) {
        for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
            const uint8_t* blk = W4 + row_off + (uint64_t)b * 18ULL;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8u);
            float d_w = tv_sm70_f16_to_f32(d_bits);
            float d_x = XScales[b];
            int32_t idot = 0;
            for (uint32_t g = 0u; g < 4u; ++g) {
                uint32_t w_lo = 0u;
                uint32_t w_hi = 0u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint8_t q = blk[2u + g * 4u + j];
                    int8_t q0 = (int8_t)((int32_t)(q & 0x0Fu) - 8);
                    int8_t q1 = (int8_t)((int32_t)(q >> 4u) - 8);
                    w_lo |= ((uint32_t)(uint8_t)q0) << (j * 8u);
                    w_hi |= ((uint32_t)(uint8_t)q1) << (j * 8u);
                }
                idot = tv_sm70_dp4a((int32_t)w_lo, XQ8[b * 8u + g], idot);
                idot = tv_sm70_dp4a((int32_t)w_hi, XQ8[b * 8u + 4u + g], idot);
            }
            acc = fmaf(d_w * d_x, (float)idot, acc);
        }
    } else {
        for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
            const uint8_t* blk = W4 + row_off + (uint64_t)b * 18ULL;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8u);
            float d_w = tv_sm70_f16_to_f32(d_bits);
            uint32_t x_base = b * 32u;
            float sub = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint8_t q = blk[2u + j];
                float w0 = (float)((int32_t)(q & 0x0Fu) - 8);
                float w1 = (float)((int32_t)(q >> 4u) - 8);
                sub = fmaf(w0, tv_sm70_f16_to_f32(XF16[x_base + j]), sub);
                sub = fmaf(w1, tv_sm70_f16_to_f32(XF16[x_base + 16u + j]), sub);
            }
            acc = fmaf(d_w, sub, acc);
        }
    }

    float sum = tv_sm70_warp_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// Dedicated GGML type-40 `ggml.nvfp4.g64_ue4m3_v1` (`G=64`, `36 B`: `d[4]` UE4M3*0.5 + `qs[32]`
/// split-half `(j, j+8)` nibbles) GEMV kernel (`tv_cuda_ggml_nvfp4_g64_gemv`, `D05`/`Q51`, `A4-C2`).
/// Strictly separate from Blackwell `tcgen05` `G=16` NVFP4 (`tv.nvfp4.g16_e4m3_global_v1`).
pub const CUDA_GGML_NVFP4_G64_GEMV_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_ggml_nvfp4_ue4m3_half(uint8_t x) {
    if ((x & 0x80u) != 0u) return __uint_as_float(0x7FC00000u);
    if (x == 0u || x == 0x7Fu) return 0.0f;
    uint32_t e = (uint32_t)((x >> 3u) & 0x0Fu);
    uint32_t m = (uint32_t)(x & 0x07u);
    if (e == 0u) return ((float)m * 0.001953125f) * 0.5f;
    return __uint_as_float(((e + 120u) << 23u) | (m << 20u)) * 0.5f;
}

__device__ __forceinline__ float tv_ggml_nvfp4_kval(uint32_t nib) {
    uint32_t mag = nib & 0x07u;
    float v = (mag <= 4u) ? (float)mag : ((mag == 5u) ? 6.0f : ((mag == 6u) ? 8.0f : 12.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

__device__ __forceinline__ float tv_ggml_nvfp4_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

extern "C" __global__ void tv_cuda_ggml_nvfp4_g64_gemv(
    const uint8_t* __restrict__ WBlocks,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t rows,
    uint32_t blocks64_per_row)
{
    uint32_t warp_in_block = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_in_block;
    if (row >= rows) return;

    uint64_t row_off = (uint64_t)row * (uint64_t)blocks64_per_row * 36ULL;
    float acc = 0.0f;
    for (uint32_t b = lane; b < blocks64_per_row; b += 32u) {
        const uint8_t* blk = WBlocks + row_off + (uint64_t)b * 36ULL;
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4u;
        uint32_t x_blk = b * 64u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            float sc = tv_ggml_nvfp4_ue4m3_half(d[s]);
            uint32_t x_sub = x_blk + s * 16u;
            float sub = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t byte = qs[s * 8u + j];
                sub = fmaf(tv_ggml_nvfp4_kval((uint32_t)(byte & 0x0Fu)), X[x_sub + j], sub);
                sub = fmaf(tv_ggml_nvfp4_kval((uint32_t)(byte >> 4u)), X[x_sub + j + 8u], sub);
            }
            acc = fmaf(sc, sub, acc);
        }
    }
    float sum = tv_ggml_nvfp4_warp_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// Header-free SM80+ BF16 Tensor Core GEMM kernel (`tv_cuda_gemm_bf16_tc`, `A4-C3`).
/// Executes native `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` on SM80+ for aligned
/// `K % 16 == 0` tiles, with exact BF16->FP32 tile fallback for unaligned tails.
pub const CUDA_SM80_BF16_TC_SOURCE: &str = r#"
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16u);
}

extern "C" __global__ void tv_cuda_gemm_bf16_tc(
    const uint16_t* __restrict__ A_bf16,
    const uint16_t* __restrict__ B_bf16,
    float* __restrict__ C_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (K > 0u && (K % 16u) == 0u && blockDim.x == 32u && blockDim.y == 1u) {
        uint32_t lane = threadIdx.x & 31u;
        uint32_t grp = lane >> 2u;
        uint32_t tid_in_grp = lane & 3u;
        uint32_t m0 = blockIdx.y * 16u;
        uint32_t n0 = blockIdx.x * 8u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t r0 = m0 + grp;
        uint32_t r1 = r0 + 8u;
        uint32_t bn = n0 + grp;
        for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
            uint32_t ka0 = k0 + tid_in_grp * 2u;
            uint32_t ka1 = ka0 + 8u;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, b0 = 0u, b1 = 0u;
            if (r0 < M) {
                a0 = (uint32_t)A_bf16[(uint64_t)r0 * K + ka0] | ((uint32_t)A_bf16[(uint64_t)r0 * K + ka0 + 1u] << 16u);
                a2 = (uint32_t)A_bf16[(uint64_t)r0 * K + ka1] | ((uint32_t)A_bf16[(uint64_t)r0 * K + ka1 + 1u] << 16u);
            }
            if (r1 < M) {
                a1 = (uint32_t)A_bf16[(uint64_t)r1 * K + ka0] | ((uint32_t)A_bf16[(uint64_t)r1 * K + ka0 + 1u] << 16u);
                a3 = (uint32_t)A_bf16[(uint64_t)r1 * K + ka1] | ((uint32_t)A_bf16[(uint64_t)r1 * K + ka1 + 1u] << 16u);
            }
            if (bn < N) {
                b0 = (uint32_t)B_bf16[(uint64_t)bn * K + ka0] | ((uint32_t)B_bf16[(uint64_t)bn * K + ka0 + 1u] << 16u);
                b1 = (uint32_t)B_bf16[(uint64_t)bn * K + ka1] | ((uint32_t)B_bf16[(uint64_t)bn * K + ka1 + 1u] << 16u);
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        uint32_t c0 = n0 + tid_in_grp * 2u;
        uint32_t c1 = c0 + 1u;
        if (r0 < M && c0 < N) C_f32[(uint64_t)r0 * N + c0] = d0;
        if (r0 < M && c1 < N) C_f32[(uint64_t)r0 * N + c1] = d1;
        if (r1 < M && c0 < N) C_f32[(uint64_t)r1 * N + c0] = d2;
        if (r1 < M && c1 < N) C_f32[(uint64_t)r1 * N + c1] = d3;
        return;
    }
#endif
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        acc = fmaf(tv_bf16_to_f32(A_bf16[(uint64_t)row * K + k]),
                   tv_bf16_to_f32(B_bf16[(uint64_t)col * K + k]), acc);
    }
    C_f32[(uint64_t)row * N + col] = acc;
}
"#;

/// Descriptor for one header-free NVRTC CUDA quantization kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsQuantCudaKernelSpec {
    pub symbol: &'static str,
    pub format_id: &'static str,
    pub min_sm_code: u32,
    pub uses_shared_mem_lut: bool,
    pub cuda_source: &'static str,
}

static DS_QUANT_CUDA_CATALOG: [DsQuantCudaKernelSpec; 7] = [
    DsQuantCudaKernelSpec {
        symbol: "tv_cuda_ds_ih4_swar_gemv",
        format_id: "tv.ds_ih4_swar_v1",
        min_sm_code: 70,
        uses_shared_mem_lut: false,
        cuda_source: CUDA_DS_IH4_SWAR_GEMV_SOURCE,
    },
    DsQuantCudaKernelSpec {
        symbol: "tv_cuda_ds_pair_gemv",
        format_id: "tv.ds_pair_v1",
        min_sm_code: 70,
        uses_shared_mem_lut: true,
        cuda_source: CUDA_DS_PAIR_GEMV_SOURCE,
    },
    DsQuantCudaKernelSpec {
        symbol: "tv_cuda_mxfp4_ue8m0_gemv",
        format_id: "ds.mxfp4_ue8m0_v1",
        min_sm_code: 70,
        uses_shared_mem_lut: false,
        cuda_source: CUDA_MXFP4_UE8M0_GEMV_SOURCE,
    },
    DsQuantCudaKernelSpec {
        symbol: "tv_cuda_iq2_s_gemv",
        format_id: "ggml.iq2_s_v1",
        min_sm_code: 70,
        uses_shared_mem_lut: false,
        cuda_source: CUDA_IQ2_S_GEMV_SOURCE,
    },
    DsQuantCudaKernelSpec {
        symbol: "tv_cuda_sm70_w4a16_dp4a",
        format_id: "ggml.q4_0_sm70_v1",
        min_sm_code: 70,
        uses_shared_mem_lut: false,
        cuda_source: CUDA_SM70_W4A16_DP4A_SOURCE,
    },
    DsQuantCudaKernelSpec {
        symbol: "tv_cuda_ggml_nvfp4_g64_gemv",
        format_id: "ggml.nvfp4.g64_ue4m3_v1",
        min_sm_code: 70,
        uses_shared_mem_lut: false,
        cuda_source: CUDA_GGML_NVFP4_G64_GEMV_SOURCE,
    },
    DsQuantCudaKernelSpec {
        symbol: "tv_cuda_gemm_bf16_tc",
        format_id: "tv.bf16_tc_sm80_v1",
        min_sm_code: 80,
        uses_shared_mem_lut: false,
        cuda_source: CUDA_SM80_BF16_TC_SOURCE,
    },
];

/// Returns all header-free NVRTC CUDA quantization kernel descriptors (5 DS/unified + GGML NVFP4 G=64 + SM80 BF16 TC).
#[must_use]
pub const fn ds_quant_cuda_catalog() -> &'static [DsQuantCudaKernelSpec] {
    &DS_QUANT_CUDA_CATALOG
}

/// Finds a CUDA quantization kernel spec by symbol name.
#[must_use]
pub fn find_ds_quant_cuda_kernel(symbol: &str) -> Option<&'static DsQuantCudaKernelSpec> {
    DS_QUANT_CUDA_CATALOG
        .iter()
        .find(|spec| spec.symbol == symbol)
}

/// Compiles any registered header-free DS / unified-quant CUDA kernel via NVRTC / `nvcc --ptx`
/// targeting `sm`, enforcing `min_sm_code` and header-free purity before invocation (`A4-C3`).
pub fn compile_ds_quant_cuda_kernel_nvrtc(
    symbol: &str,
    sm: SmVersion,
) -> CoreResult<CompiledPtxModule> {
    let spec = find_ds_quant_cuda_kernel(symbol).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "compile_ds_quant_cuda_kernel_nvrtc",
            format!("unknown DS/quant CUDA kernel symbol `{symbol}`"),
        )
    })?;
    if sm.sm_code() < spec.min_sm_code {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "compile_ds_quant_cuda_kernel_nvrtc",
            format!(
                "kernel `{symbol}` requires sm_{}, got {}",
                spec.min_sm_code,
                sm.sm_arch_tag()
            ),
        ));
    }
    verify_cuda_nvrtc_header_free(spec.cuda_source)?;
    compile_cuda_source_to_ptx(spec.cuda_source, spec.symbol, sm)
}

/// Verifies that an NVRTC CUDA C++ source string is strictly header-free (zero `#include`).
pub fn verify_cuda_nvrtc_header_free(cuda_source: &str) -> CoreResult<()> {
    if cuda_source.contains("#include") {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "verify_cuda_nvrtc_header_free",
            "NVRTC CUDA source must be header-free (found #include)",
        ));
    }
    Ok(())
}

/// Verifies that `tv_cuda_ds_ih4_swar_gemv` declares ZERO `__shared__` memory LUT (`Q75`).
pub fn verify_cuda_ih4_zero_shared_lut(cuda_source: &str) -> CoreResult<()> {
    verify_cuda_nvrtc_header_free(cuda_source)?;
    if !cuda_source.contains("tv_cuda_ds_ih4_swar_gemv") {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "verify_cuda_ih4_zero_shared_lut",
            "missing tv_cuda_ds_ih4_swar_gemv symbol",
        ));
    }
    if cuda_source.contains("__shared__") {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "verify_cuda_ih4_zero_shared_lut",
            "CUDA IH-4 SWAR kernel must be register-only with zero __shared__ LUT memory",
        ));
    }
    Ok(())
}

/// Verifies that `tv_cuda_ds_pair_gemv` uses `uint16_t code_idx` so `b=9` never truncates (`Q75`).
pub fn verify_cuda_pair_u16_index(cuda_source: &str) -> CoreResult<()> {
    verify_cuda_nvrtc_header_free(cuda_source)?;
    if !cuda_source.contains("tv_cuda_ds_pair_gemv") {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "verify_cuda_pair_u16_index",
            "missing tv_cuda_ds_pair_gemv symbol",
        ));
    }
    if !cuda_source.contains("uint16_t code_idx") {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "verify_cuda_pair_u16_index",
            "CUDA OutPair kernel must use uint16_t code_idx so b=9 never truncates to uint8_t",
        ));
    }
    Ok(())
}

/// Strictly audits a Volta SM70 CUDA C++ source for forbidden post-Volta instructions (`Q29`):
/// ZERO BF16, FP8, NVFP4, `tcgen05`, `wgmma`, or `cp.async` tokens are permitted!
pub fn verify_cuda_sm70_source_purity(cuda_source: &str) -> CoreResult<()> {
    verify_cuda_nvrtc_header_free(cuda_source)?;
    let lower = cuda_source.to_ascii_lowercase();
    const FORBIDDEN_SM70_TOKENS: [&str; 11] = [
        "bf16", "bfloat16", "fp8", "e4m3", "e5m2", "nvfp4", "mxf4", "e2m1", "tcgen05", "wgmma",
        "cp.async",
    ];
    for tok in FORBIDDEN_SM70_TOKENS {
        if lower.contains(tok) {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "verify_cuda_sm70_source_purity",
                format!("Volta SM70 CUDA kernel contains forbidden post-SM70 token `{tok}`"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cuda_ds_quant_sources_are_header_free_and_structurally_verified() {
        let cat = ds_quant_cuda_catalog();
        assert_eq!(cat.len(), 7);
        for spec in cat {
            verify_cuda_nvrtc_header_free(spec.cuda_source).unwrap();
            assert!(spec.cuda_source.contains("extern \"C\" __global__ void"));
            assert!(spec.cuda_source.contains(spec.symbol));
            assert!(find_ds_quant_cuda_kernel(spec.symbol).is_some());
        }
        verify_cuda_ih4_zero_shared_lut(CUDA_DS_IH4_SWAR_GEMV_SOURCE).unwrap();
        verify_cuda_pair_u16_index(CUDA_DS_PAIR_GEMV_SOURCE).unwrap();
        verify_cuda_sm70_source_purity(CUDA_SM70_W4A16_DP4A_SOURCE).unwrap();
        assert!(CUDA_SM70_W4A16_DP4A_SOURCE.contains("dp4a.s32.s32"));
        assert!(CUDA_MXFP4_UE8M0_GEMV_SOURCE.contains("tv_mx_f32_to_ue8m0_ceil_pow2"));
        assert!(CUDA_IQ2_S_GEMV_SOURCE.contains("TV_CUDA_IQ2S_GRID_PACKED[1024]"));
    }
}
