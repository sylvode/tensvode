//! Header-free, SM70-safe (Volta V100 through Blackwell SM120) CUDA C++ kernel source
//! for batched multi-token GPU prefill (`B <= 64`) in `CudaResidentDecodeSession`.
//!
//! Uses shared-memory tiled GEMMs (`TILE_M = 16, TILE_N = 32, TILE_K = 32`) so each weight matrix
//! (FP16 or split-array Q4_0) is loaded once from HBM and reused across 16 prompt tokens, paired
//! with batched RoPE + KV cache write and causal Split-KV FlashAttention prefill.

/// Maximum prompt tokens processed in one batched CUDA prefill chunk (`B <= 512` for cuBLAS Tensor Cores).
pub const CUDA_PREFILL_MAX_CHUNK: usize = 512;

/// Complete SM70-compatible CUDA C++ source for batched multi-token prefill.
pub const CUDA_RESIDENT_PREFILL_SM70_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_pf_f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint16_t tv_pf_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float tv_pf_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24u;
    uint32_t exp = (uint32_t)((b >> 3u) & 0x0Fu);
    uint32_t mant = (uint32_t)(b & 0x07u);
    if (exp == 0u) {
        float mag = (float)mant * 0.001953125f;
        return (sign != 0u) ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ uint8_t tv_pf_f32_to_fp8_e4m3(float val) {
    uint32_t bits = __float_as_uint(val);
    uint8_t sign = (uint8_t)((bits >> 24u) & 0x80u);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return sign;
    float av = __uint_as_float(abs_bits);
    if (av >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (av < 0.015625f) {
        uint32_t q = (uint32_t)rintf(av * 512.0f);
        if (q >= 8u) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)q);
    }
    int32_t exp_unbiased = (int32_t)((abs_bits >> 23u) & 0xFFu) - 127;
    int32_t e = exp_unbiased + 7;
    uint32_t frac = abs_bits & 0x7FFFFFu;
    uint32_t mant = frac >> 20u;
    uint32_t rem = frac & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u) != 0u)) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            e += 1;
        }
    }
    if (e >= 15 && mant >= 7u) {
        return (uint8_t)(sign | 0x7Eu);
    }
    return (uint8_t)(sign | ((uint32_t)e << 3u) | mant);
}

__device__ __forceinline__ float tv_pf_fp4_e2m1_to_f32(uint32_t nib) {
    uint32_t mag = nib & 0x07u;
    float v = (mag <= 4u) ? ((float)mag * 0.5f) : (mag == 5u ? 3.0f : (mag == 6u ? 4.0f : 6.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

__device__ __forceinline__ float tv_pf_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// 1. Batched FP16 embedding lookup: Hidden[m, h] = Embed[TokenIds[m], h].
extern "C" __global__ void tv_cuda_embed_batch_f16(
    const uint16_t* __restrict__ Embed,
    float* __restrict__ Hidden,
    const uint32_t* __restrict__ TokenIds,
    uint32_t m_len,
    uint32_t vocab_size,
    uint32_t hidden_dim)
{
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (h >= hidden_dim || m >= m_len) return;
    uint32_t tok = TokenIds[m];
    uint32_t row = (tok < vocab_size) ? tok : (vocab_size - 1u);
    Hidden[(uint64_t)m * (uint64_t)hidden_dim + h] =
        tv_pf_f16_to_f32(Embed[(uint64_t)row * (uint64_t)hidden_dim + h]);
}

// 2. Batched RMSNorm: grid = (M, 1, 1), block = (256, 1, 1).
extern "C" __global__ void tv_cuda_rmsnorm_batch(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    uint32_t hidden,
    float eps)
{
    __shared__ float warp_sums[8];
    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    const float* x_row = X + (uint64_t)m * (uint64_t)hidden;
    float* y_row = Y + (uint64_t)m * (uint64_t)hidden;

    float sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        float v = x_row[i];
        sq = fmaf(v, v, sq);
    }
    float w_sq = tv_pf_warp_sum(sq);
    if (lane == 0u) warp_sums[warp_id] = w_sq;
    __syncthreads();

    if (warp_id == 0u) {
        float v = (lane < 8u) ? warp_sums[lane] : 0.0f;
        float tot = tv_pf_warp_sum(v);
        if (lane == 0u) warp_sums[0] = rsqrtf(tot / (float)hidden + eps);
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (uint32_t i = tid; i < hidden; i += 256u) {
        y_row[i] = x_row[i] * inv_rms * W[i];
    }
}

// 3. Batched fused residual add + RMSNorm: grid = (M, 1, 1), block = (256, 1, 1).
extern "C" __global__ void tv_cuda_add_rmsnorm_batch(
    float* __restrict__ Hidden,
    const float* __restrict__ Delta,
    const float* __restrict__ W,
    float* __restrict__ Y,
    uint32_t hidden,
    float eps)
{
    __shared__ float warp_sums[8];
    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    float* h_row = Hidden + (uint64_t)m * (uint64_t)hidden;
    const float* d_row = Delta + (uint64_t)m * (uint64_t)hidden;
    float* y_row = Y + (uint64_t)m * (uint64_t)hidden;

    float sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        float v = h_row[i] + d_row[i];
        h_row[i] = v;
        sq = fmaf(v, v, sq);
    }
    float w_sq = tv_pf_warp_sum(sq);
    if (lane == 0u) warp_sums[warp_id] = w_sq;
    __syncthreads();

    if (warp_id == 0u) {
        float v = (lane < 8u) ? warp_sums[lane] : 0.0f;
        float tot = tv_pf_warp_sum(v);
        if (lane == 0u) warp_sums[0] = rsqrtf(tot / (float)hidden + eps);
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (uint32_t i = tid; i < hidden; i += 256u) {
        y_row[i] = h_row[i] * inv_rms * W[i];
    }
}

// 4. Shared-memory tiled FP16 GEMM: Y[M, N] = X[M, K] * W[N, K]^T (+ Bias) (+ Y if add_res).
// Tile: BM=16, BN=32, BK=32; blockDim = (16, 16, 1) -> each thread computes 2 N outputs.
extern "C" __global__ void tv_cuda_gemm_f16_tiled(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t m_len,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t has_bias,
    uint32_t add_res)
{
    __shared__ float sX[16][33];
    __shared__ float sW[32][33];

    uint32_t tx = threadIdx.x; // 0..15 (along N half)
    uint32_t ty = threadIdx.y; // 0..15 (along M)
    uint32_t tid = ty * 16u + tx; // 0..255

    uint32_t m0 = blockIdx.y * 16u;
    uint32_t n0 = blockIdx.x * 32u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 32u) {
        // Load sX[16][32]: 512 floats by 256 threads -> 2 loads/thread.
        for (uint32_t i = tid; i < 512u; i += 256u) {
            uint32_t rm = i >> 5u;
            uint32_t ck = i & 31u;
            uint32_t gm = m0 + rm;
            uint32_t gk = k0 + ck;
            sX[rm][ck] = (gm < m_len && gk < k_dim)
                ? X[(uint64_t)gm * (uint64_t)k_dim + gk]
                : 0.0f;
        }
        // Load sW[32][32]: 1024 fp16 values by 256 threads -> 4 loads/thread.
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            uint32_t rn = i >> 5u;
            uint32_t ck = i & 31u;
            uint32_t gn = n0 + rn;
            uint32_t gk = k0 + ck;
            sW[rn][ck] = (gn < n_dim && gk < k_dim)
                ? tv_pf_f16_to_f32(W[(uint64_t)gn * (uint64_t)k_dim + gk])
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            float xv = sX[ty][kk];
            acc0 = fmaf(xv, sW[tx][kk], acc0);
            acc1 = fmaf(xv, sW[tx + 16u][kk], acc1);
        }
        __syncthreads();
    }

    uint32_t gm = m0 + ty;
    if (gm < m_len) {
        uint32_t gn0 = n0 + tx;
        if (gn0 < n_dim) {
            if (has_bias != 0u) acc0 += Bias[gn0];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn0;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc0) : acc0;
        }
        uint32_t gn1 = n0 + tx + 16u;
        if (gn1 < n_dim) {
            if (has_bias != 0u) acc1 += Bias[gn1];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn1;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc1) : acc1;
        }
    }
}

// 5. Shared-memory tiled split-array Q4_0 GEMM: dequantizes each 32-element block ONCE into
// shared memory `sW[32][33]` and reuses it across 16 prompt tokens!
extern "C" __global__ void tv_cuda_gemm_q4_0_tiled(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W_scales,
    const uint32_t* __restrict__ W_qs,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t m_len,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t blocks_per_row,
    uint32_t has_bias,
    uint32_t add_res)
{
    __shared__ float sX[16][33];
    __shared__ float sW[32][33];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t tid = ty * 16u + tx;

    uint32_t m0 = blockIdx.y * 16u;
    uint32_t n0 = blockIdx.x * 32u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t b = 0u; b < blocks_per_row; ++b) {
        uint32_t k0 = b * 32u;
        for (uint32_t i = tid; i < 512u; i += 256u) {
            uint32_t rm = i >> 5u;
            uint32_t ck = i & 31u;
            uint32_t gm = m0 + rm;
            uint32_t gk = k0 + ck;
            sX[rm][ck] = (gm < m_len && gk < k_dim)
                ? X[(uint64_t)gm * (uint64_t)k_dim + gk]
                : 0.0f;
        }
        // Dequantize 32 rows * 1 Q4_0 block (128 uint32 words) by first 128 threads -> 8 floats/thread!
        if (tid < 128u) {
            uint32_t rn = tid >> 2u;   // 0..31
            uint32_t sub = tid & 3u;   // 0..3 (each word holds 4 lo + 4 hi nibbles)
            uint32_t gn = n0 + rn;
            if (gn < n_dim) {
                float d = tv_pf_f16_to_f32(W_scales[(uint64_t)gn * (uint64_t)blocks_per_row + b]);
                uint32_t word = W_qs[((uint64_t)gn * (uint64_t)blocks_per_row + b) * 4ULL + sub];
                uint32_t c_lo = sub * 4u;
                uint32_t c_hi = c_lo + 16u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint8_t packed = (uint8_t)((word >> (j * 8u)) & 0xFFu);
                    sW[rn][c_lo + j] = (k0 + c_lo + j < k_dim)
                        ? d * (float)((int)(packed & 0x0Fu) - 8)
                        : 0.0f;
                    sW[rn][c_hi + j] = (k0 + c_hi + j < k_dim)
                        ? d * (float)((int)(packed >> 4u) - 8)
                        : 0.0f;
                }
            } else {
                uint32_t c_lo = sub * 4u;
                uint32_t c_hi = c_lo + 16u;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    sW[rn][c_lo + j] = 0.0f;
                    sW[rn][c_hi + j] = 0.0f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            float xv = sX[ty][kk];
            acc0 = fmaf(xv, sW[tx][kk], acc0);
            acc1 = fmaf(xv, sW[tx + 16u][kk], acc1);
        }
        __syncthreads();
    }

    uint32_t gm = m0 + ty;
    if (gm < m_len) {
        uint32_t gn0 = n0 + tx;
        if (gn0 < n_dim) {
            if (has_bias != 0u) acc0 += Bias[gn0];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn0;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc0) : acc0;
        }
        uint32_t gn1 = n0 + tx + 16u;
        if (gn1 < n_dim) {
            if (has_bias != 0u) acc1 += Bias[gn1];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn1;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc1) : acc1;
        }
    }
}

// 5b. Shared-memory tiled FP8 E4M3 GEMM (per-row FP32 scale).
extern "C" __global__ void tv_cuda_gemm_fp8_tiled(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t m_len,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t has_bias,
    uint32_t add_res)
{
    __shared__ float sX[16][33];
    __shared__ float sW[32][33];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t tid = ty * 16u + tx;
    uint32_t m0 = blockIdx.y * 16u;
    uint32_t n0 = blockIdx.x * 32u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t k0 = 0u; k0 < k_dim; k0 += 32u) {
        for (uint32_t i = tid; i < 512u; i += 256u) {
            uint32_t rm = i >> 5u;
            uint32_t ck = i & 31u;
            uint32_t gm = m0 + rm;
            uint32_t gk = k0 + ck;
            sX[rm][ck] = (gm < m_len && gk < k_dim)
                ? X[(uint64_t)gm * (uint64_t)k_dim + gk]
                : 0.0f;
        }
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            uint32_t rn = i >> 5u;
            uint32_t ck = i & 31u;
            uint32_t gn = n0 + rn;
            uint32_t gk = k0 + ck;
            sW[rn][ck] = (gn < n_dim && gk < k_dim)
                ? tv_pf_fp8_e4m3_to_f32(W_fp8[(uint64_t)gn * (uint64_t)k_dim + gk])
                : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            float xv = sX[ty][kk];
            acc0 = fmaf(xv, sW[tx][kk], acc0);
            acc1 = fmaf(xv, sW[tx + 16u][kk], acc1);
        }
        __syncthreads();
    }

    uint32_t gm = m0 + ty;
    if (gm < m_len) {
        uint32_t gn0 = n0 + tx;
        if (gn0 < n_dim) {
            acc0 *= W_scales[gn0];
            if (has_bias != 0u) acc0 += Bias[gn0];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn0;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc0) : acc0;
        }
        uint32_t gn1 = n0 + tx + 16u;
        if (gn1 < n_dim) {
            acc1 *= W_scales[gn1];
            if (has_bias != 0u) acc1 += Bias[gn1];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn1;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc1) : acc1;
        }
    }
}

// 5c. Shared-memory tiled Blackwell NVFP4 GEMM (16-elem E2M1 + E4M3 micro-block scale).
extern "C" __global__ void tv_cuda_gemm_nvfp4_tiled(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_scales,
    const uint2* __restrict__ W_qs,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t m_len,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t blocks16_per_row,
    uint32_t has_bias,
    uint32_t add_res)
{
    __shared__ float sX[16][33];
    __shared__ float sW[32][33];

    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t tid = ty * 16u + tx;
    uint32_t m0 = blockIdx.y * 16u;
    uint32_t n0 = blockIdx.x * 32u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t b0 = 0u; b0 < blocks16_per_row; b0 += 2u) {
        uint32_t k0 = b0 * 16u;
        for (uint32_t i = tid; i < 512u; i += 256u) {
            uint32_t rm = i >> 5u;
            uint32_t ck = i & 31u;
            uint32_t gm = m0 + rm;
            uint32_t gk = k0 + ck;
            sX[rm][ck] = (gm < m_len && gk < k_dim)
                ? X[(uint64_t)gm * (uint64_t)k_dim + gk]
                : 0.0f;
        }
        // 32 rows * 2 blocks of 16 = 64 blocks -> first 64 threads each unpack 16 weights!
        if (tid < 64u) {
            uint32_t rn = tid >> 1u;
            uint32_t sub_b = tid & 1u;
            uint32_t gn = n0 + rn;
            uint32_t b = b0 + sub_b;
            uint32_t c_base = sub_b * 16u;
            if (gn < n_dim && b < blocks16_per_row) {
                uint64_t slot = (uint64_t)gn * (uint64_t)blocks16_per_row + b;
                float sc = tv_pf_fp8_e4m3_to_f32(W_scales[slot]);
                uint2 qv = W_qs[slot];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sW[rn][c_base + j] = (k0 + c_base + j < k_dim)
                        ? sc * tv_pf_fp4_e2m1_to_f32((qv.x >> (j * 4u)) & 0x0Fu)
                        : 0.0f;
                    sW[rn][c_base + 8u + j] = (k0 + c_base + 8u + j < k_dim)
                        ? sc * tv_pf_fp4_e2m1_to_f32((qv.y >> (j * 4u)) & 0x0Fu)
                        : 0.0f;
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    sW[rn][c_base + j] = 0.0f;
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            float xv = sX[ty][kk];
            acc0 = fmaf(xv, sW[tx][kk], acc0);
            acc1 = fmaf(xv, sW[tx + 16u][kk], acc1);
        }
        __syncthreads();
    }

    uint32_t gm = m0 + ty;
    if (gm < m_len) {
        uint32_t gn0 = n0 + tx;
        if (gn0 < n_dim) {
            if (has_bias != 0u) acc0 += Bias[gn0];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn0;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc0) : acc0;
        }
        uint32_t gn1 = n0 + tx + 16u;
        if (gn1 < n_dim) {
            if (has_bias != 0u) acc1 += Bias[gn1];
            uint64_t idx = (uint64_t)gm * (uint64_t)n_dim + gn1;
            Y[idx] = (add_res != 0u) ? (Y[idx] + acc1) : acc1;
        }
    }
}

// 6. Batched SwiGLU elementwise: Gate[i] = silu(Gate[i]) * Up[i].
extern "C" __global__ void tv_cuda_swiglu_batch(
    float* __restrict__ Gate,
    const float* __restrict__ Up,
    uint32_t total)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float g = Gate[idx];
        Gate[idx] = (g / (1.0f + expf(-g))) * Up[idx];
    }
}

// 7. Batched NeoX RoPE on QKV[M, qkv_dim] + write rotated K & V into FP16 KV cache.
// grid = (ceil(half_dim/32), num_q_heads, M), block = (32, 1, 1).
extern "C" __global__ void tv_cuda_rope_kv_write_batch_f16(
    float* __restrict__ QKV,
    const float* __restrict__ InvFreqs,
    uint16_t* __restrict__ K_cache,
    uint16_t* __restrict__ V_cache,
    uint32_t start_pos,
    uint32_t head_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t qkv_dim)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head = blockIdx.y;
    uint32_t m = blockIdx.z;
    uint32_t half_dim = head_dim >> 1u;
    if (i >= half_dim || head >= num_q_heads) return;

    uint32_t pos = start_pos + m;
    float angle = (float)pos * InvFreqs[i];
    float cs, sn;
    __sincosf(angle, &sn, &cs);

    float* row = QKV + (uint64_t)m * (uint64_t)qkv_dim;
    float* q_ptr = row + head * head_dim;
    float q0 = q_ptr[i];
    float q1 = q_ptr[half_dim + i];
    q_ptr[i] = q0 * cs - q1 * sn;
    q_ptr[half_dim + i] = q1 * cs + q0 * sn;

    if (head < num_kv_heads) {
        uint32_t kv_off = head * head_dim;
        const float* k_ptr = row + q_dim + kv_off;
        const float* v_ptr = row + q_dim + kv_dim + kv_off;
        float k0 = k_ptr[i];
        float k1 = k_ptr[half_dim + i];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k1 * cs + k0 * sn;
        uint64_t cache_base = (uint64_t)pos * (uint64_t)kv_dim + (uint64_t)kv_off;
        K_cache[cache_base + i] = tv_pf_f32_to_f16(rk0);
        K_cache[cache_base + half_dim + i] = tv_pf_f32_to_f16(rk1);
        V_cache[cache_base + i] = tv_pf_f32_to_f16(v_ptr[i]);
        V_cache[cache_base + half_dim + i] = tv_pf_f32_to_f16(v_ptr[half_dim + i]);
    }
}

// 8. Batched causal Split-KV 4-warp online-softmax FlashAttention prefill over 0..=(start_pos + m).
// grid = (num_q_heads, M, 1), block = (128, 1, 1).
extern "C" __global__ void tv_cuda_gqa_prefill_causal_f16(
    const float* __restrict__ QKV,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ Out,
    uint32_t start_pos,
    uint32_t num_q_heads,
    uint32_t gqa_ratio,
    uint32_t head_dim,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t qkv_dim)
{
    uint32_t qh = blockIdx.x;
    uint32_t m = blockIdx.y;
    if (qh >= num_q_heads) return;

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4 * 256];

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    const float* q_ptr = QKV + (uint64_t)m * (uint64_t)qkv_dim + qh * head_dim;
    uint32_t kv_head = qh / gqa_ratio;
    uint32_t kv_len = start_pos + m + 1u;
    float scale = rsqrtf((float)head_dim);
    uint32_t num_chunks = (head_dim + 31u) >> 5u;

    float q_reg[8];
    float acc_reg[8];
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t d = c * 32u + lane;
        q_reg[c] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc_reg[c] = 0.0f;
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    for (uint32_t t = warp_id; t < kv_len; t += 4u) {
        uint64_t kv_base = (uint64_t)t * (uint64_t)kv_dim + (uint64_t)(kv_head * head_dim);
        float dot = 0.0f;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            uint32_t d = c * 32u + lane;
            if (d < head_dim) {
                dot = fmaf(q_reg[c], tv_pf_f16_to_f32(K_cache[kv_base + d]), dot);
            }
        }
        float score = tv_pf_warp_sum(dot) * scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (t == warp_id) ? 0.0f : expf(m_w - m_new);
        float beta = expf(score - m_new);
        l_w = l_w * alpha + beta;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            uint32_t d = c * 32u + lane;
            if (d < head_dim) {
                acc_reg[c] = fmaf(beta, tv_pf_f16_to_f32(V_cache[kv_base + d]), acc_reg[c] * alpha);
            }
        }
        m_w = m_new;
    }

    if (lane == 0u) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t d = c * 32u + lane;
        if (d < head_dim) {
            sm_acc[warp_id * 256u + d] = acc_reg[c];
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        float m_global = -3.402823466e+38f;
        for (uint32_t g = 0u; g < 4u; ++g) {
            if (sm_l[g] > 0.0f) m_global = fmaxf(m_global, sm_m[g]);
        }
        float l_total = 0.0f;
        float merged[8];
        for (uint32_t c = 0u; c < num_chunks; ++c) merged[c] = 0.0f;
        for (uint32_t g = 0u; g < 4u; ++g) {
            if (sm_l[g] > 0.0f) {
                float w_g = expf(sm_m[g] - m_global);
                l_total += sm_l[g] * w_g;
                for (uint32_t c = 0u; c < num_chunks; ++c) {
                    uint32_t d = c * 32u + lane;
                    if (d < head_dim) {
                        merged[c] = fmaf(w_g, sm_acc[g * 256u + d], merged[c]);
                    }
                }
            }
        }
        float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
        float* out_ptr = Out + (uint64_t)m * (uint64_t)q_dim + qh * head_dim;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            uint32_t d = c * 32u + lane;
            if (d < head_dim) {
                out_ptr[d] = merged[c] * inv_l;
            }
        }
    }
}

// 9. Vectorized FP32 -> FP16 cast for cuBLAS Tensor Core prefill activations.
extern "C" __global__ void tv_cuda_f32_to_f16_vec(
    const float* __restrict__ Src,
    uint16_t* __restrict__ Dst,
    uint32_t total)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        Dst[idx] = tv_pf_f32_to_f16(Src[idx]);
    }
}

// 10. Batched row-wise bias addition: Y[m, n] += Bias[n].
extern "C" __global__ void tv_cuda_add_bias_batch(
    float* __restrict__ Y,
    const float* __restrict__ Bias,
    uint32_t m_len,
    uint32_t n_dim)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = m_len * n_dim;
    if (idx < total) {
        Y[idx] += Bias[idx % n_dim];
    }
}

// 11. Coalesced split-array Q4_0 -> FP16 dequantizer for cuBLAS Tensor Core prefill.
// 1 thread per uint32 word (8 weights = 4 lo + 4 hi nibbles).
extern "C" __global__ void tv_cuda_dequant_q4_0_to_f16(
    const uint16_t* __restrict__ W_scales,
    const uint32_t* __restrict__ W_qs,
    uint16_t* __restrict__ Out_f16,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t blocks_per_row)
{
    uint32_t words_per_row = blocks_per_row * 4u;
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t total_words = (uint64_t)n_dim * (uint64_t)words_per_row;
    if (tid >= total_words) return;

    uint32_t row = (uint32_t)(tid / words_per_row);
    uint32_t w_idx = (uint32_t)(tid % words_per_row);
    uint32_t b = w_idx >> 2u;
    uint32_t sub = w_idx & 3u;
    float d = tv_pf_f16_to_f32(W_scales[(uint64_t)row * (uint64_t)blocks_per_row + b]);
    uint32_t word = W_qs[tid];
    uint64_t row_base = (uint64_t)row * (uint64_t)k_dim;
    uint32_t c_lo = b * 32u + sub * 4u;
    uint32_t c_hi = c_lo + 16u;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint8_t p = (uint8_t)((word >> (j * 8u)) & 0xFFu);
        if (c_lo + j < k_dim) {
            Out_f16[row_base + c_lo + j] = tv_pf_f32_to_f16(d * (float)((int)(p & 0x0Fu) - 8));
        }
        if (c_hi + j < k_dim) {
            Out_f16[row_base + c_hi + j] = tv_pf_f32_to_f16(d * (float)((int)(p >> 4u) - 8));
        }
    }
}

// 12. Coalesced FP8 E4M3FN -> FP16 dequantizer for cuBLAS Tensor Core prefill.
extern "C" __global__ void tv_cuda_dequant_fp8_to_f16(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    uint16_t* __restrict__ Out_f16,
    uint32_t k_dim,
    uint32_t n_dim)
{
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t total = (uint64_t)n_dim * (uint64_t)k_dim;
    if (idx >= total) return;
    uint32_t row = (uint32_t)(idx / k_dim);
    Out_f16[idx] = tv_pf_f32_to_f16(tv_pf_fp8_e4m3_to_f32(W_fp8[idx]) * W_scales[row]);
}

// 13. Coalesced Blackwell NVFP4 -> FP16 dequantizer (1 thread per 16-elem micro-block).
extern "C" __global__ void tv_cuda_dequant_nvfp4_to_f16(
    const uint8_t* __restrict__ W_scales,
    const uint2* __restrict__ W_qs,
    uint16_t* __restrict__ Out_f16,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t blocks16_per_row)
{
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t total_blks = (uint64_t)n_dim * (uint64_t)blocks16_per_row;
    if (tid >= total_blks) return;

    uint32_t row = (uint32_t)(tid / blocks16_per_row);
    uint32_t b = (uint32_t)(tid % blocks16_per_row);
    float sc = tv_pf_fp8_e4m3_to_f32(W_scales[tid]);
    uint2 qv = W_qs[tid];
    uint64_t row_base = (uint64_t)row * (uint64_t)k_dim;
    uint32_t c0 = b * 16u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (c0 + j < k_dim) {
            Out_f16[row_base + c0 + j] = tv_pf_f32_to_f16(sc * tv_pf_fp4_e2m1_to_f32((qv.x >> (j * 4u)) & 0x0Fu));
        }
        if (c0 + 8u + j < k_dim) {
            Out_f16[row_base + c0 + 8u + j] = tv_pf_f32_to_f16(sc * tv_pf_fp4_e2m1_to_f32((qv.y >> (j * 4u)) & 0x0Fu));
        }
    }
}

// 14. Exact per-row target log-softmax over [M, vocab_size] logits on GPU (1 block of 256 threads per row).
// Writes out_lp[r] = logits[r, targets[r]] - logsumexp(logits[r, :]), eliminating host 151K-vocab copies.
extern "C" __global__ void tv_cuda_row_target_logprob_f32(
    const float* __restrict__ Logits,
    const uint32_t* __restrict__ Targets,
    float* __restrict__ OutLp,
    uint32_t vocab_size)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    const float* row_ptr = Logits + (uint64_t)row * (uint64_t)vocab_size;

    float local_max = -3.402823466e+38f;
    for (uint32_t c = tid; c < vocab_size; c += blockDim.x) {
        local_max = fmaxf(local_max, row_ptr[c]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    if (lane == 0u) sm_max[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0u) {
        float v = (lane < 8u) ? sm_max[lane] : -3.402823466e+38f;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) sm_max[0] = v;
    }
    __syncthreads();
    float row_max = sm_max[0];

    float local_sum = 0.0f;
    for (uint32_t c = tid; c < vocab_size; c += blockDim.x) {
        local_sum += expf(row_ptr[c] - row_max);
    }
    local_sum = tv_pf_warp_sum(local_sum);
    if (lane == 0u) sm_sum[warp_id] = local_sum;
    __syncthreads();
    if (warp_id == 0u) {
        float v = (lane < 8u) ? sm_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0u) {
            uint32_t tgt = Targets[row];
            float t_val = (tgt < vocab_size) ? row_ptr[tgt] : row_max;
            float lse = row_max + logf(fmaxf(v, 1e-30f));
            OutLp[row] = t_val - lse;
        }
    }
}

// 15. Single-block per-tensor FP8 activation scale reducer: OutScale[0] = max(|X|) / 448.0f.
// grid = (1, 1, 1), block = (256, 1, 1). Zero host synchronization required.
extern "C" __global__ void tv_cuda_fp8_amax_reduce_f32(
    const float* __restrict__ X,
    float* __restrict__ OutScale,
    uint32_t total)
{
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    float amax = 0.0f;
    for (uint32_t i = tid; i < total; i += 256u) {
        amax = fmaxf(amax, fabsf(X[i]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float sm[8];
    if (lane == 0u) sm[warp_id] = amax;
    __syncthreads();
    if (warp_id == 0u) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0u) {
            OutScale[0] = (v > 0.0f) ? (v / 448.0f) : 1.0f;
        }
    }
}

// 16. Dynamic FP32 -> OCP FP8 E4M3FN activation quantizer with 16-row zero padding for cuBLASLt.
extern "C" __global__ void tv_cuda_quantize_f32_to_fp8_e4m3_padded(
    const float* __restrict__ X,
    const float* __restrict__ InScale,
    uint8_t* __restrict__ DstFp8,
    uint32_t m_len,
    uint32_t m_pad,
    uint32_t k_dim)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total_pad = m_pad * k_dim;
    if (idx >= total_pad) return;
    uint32_t active = m_len * k_dim;
    if (idx >= active) {
        DstFp8[idx] = 0u;
        return;
    }
    float sc = InScale[0];
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 1.0f;
    DstFp8[idx] = tv_pf_f32_to_fp8_e4m3(X[idx] * inv_sc);
}

// 17. Fused per-row weight scale + optional bias + optional residual epilogue for cuBLASLt FP8 GEMM.
// Strictly writes rows 0..m_len without touching padded rows m_len..m_pad.
extern "C" __global__ void tv_cuda_fp8_epilogue_scale_bias(
    const void* __restrict__ RawY,
    const float* __restrict__ WScales,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t m_len,
    uint32_t n_dim,
    uint32_t has_bias,
    uint32_t add_res,
    uint32_t raw_is_f16)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = m_len * n_dim;
    if (idx >= total) return;
    uint32_t col = idx % n_dim;
    float raw = (raw_is_f16 != 0u)
        ? tv_pf_f16_to_f32(((const uint16_t*)RawY)[idx])
        : ((const float*)RawY)[idx];
    float val = raw * WScales[col];
    if (has_bias != 0u) {
        val += Bias[col];
    }
    Y[idx] = (add_res != 0u) ? (Y[idx] + val) : val;
}
"#;
