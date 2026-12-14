//! Header-free, SM70-safe (Volta V100 through Blackwell SM120) CUDA C++ kernel source
//! for the GPU-resident Transformer decode session (Wave 2 Fused Edition).
//!
//! Key SM70 optimizations:
//! - Zero external headers (`cvt.f32.f16` / `cvt.rn.f16.f32` PTX asm) for instant NVRTC compilation.
//! - 8-warp (256-thread) GEMV blocks for high SM occupancy across V100's 80 SMs.
//! - Fused QKV GEMV (`Q`, `K`, `V` written to contiguous `d_qkv` in 1 launch).
//! - Fused Gate+Up+SwiGLU GEMV (reads `d_normed` once, computes `silu(gate)*up` in 1 launch).
//! - Fused residual-add in `down_proj` (`add_residual=1`) eliminating standalone residual kernels.
//! - 128-byte-coalesced split-array `Q4_0` GEMV (4 lanes/block = 1 cache line per warp).
//! - Dynamic `[token_id, pos]` read from 8-byte `StepState` for 100% single-launch CUDA Graphs.

/// Complete SM70-compatible fused CUDA C++ source for resident dense Transformer inference.
pub const CUDA_RESIDENT_SM70_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tv_f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint16_t tv_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float tv_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// 1. Token embedding lookup from resident FP16 embedding table [vocab_size, hidden_dim].
extern "C" __global__ void tv_cuda_embed_f16(
    const uint16_t* __restrict__ Embed,
    float* __restrict__ Hidden,
    const uint32_t* __restrict__ StepState,
    uint32_t vocab_size,
    uint32_t hidden_dim)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= hidden_dim) return;
    uint32_t token_id = StepState[0];
    uint32_t row = (token_id < vocab_size) ? token_id : (vocab_size - 1u);
    Hidden[gid] = tv_f16_to_f32(Embed[(uint64_t)row * (uint64_t)hidden_dim + gid]);
}

// 2. Single-row warp-reduced RMSNorm (1 block of 256 threads = 8 warps).
extern "C" __global__ void tv_cuda_rmsnorm_1row(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    uint32_t hidden,
    float eps)
{
    __shared__ float warp_sums[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    float sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        float v = X[i];
        sq = fmaf(v, v, sq);
    }
    float w_sq = tv_warp_sum(sq);
    if (lane == 0u) warp_sums[warp_id] = w_sq;
    __syncthreads();

    if (warp_id == 0u) {
        float v = (lane < 8u) ? warp_sums[lane] : 0.0f;
        float tot = tv_warp_sum(v);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(tot / (float)hidden + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (uint32_t i = tid; i < hidden; i += 256u) {
        Y[i] = X[i] * inv_rms * W[i];
    }
}

// 3. Fused residual add + RMSNorm: Hidden[i] += Delta[i]; Y[i] = rmsnorm(Hidden) * W[i].
extern "C" __global__ void tv_cuda_add_rmsnorm_1row(
    float* __restrict__ Hidden,
    const float* __restrict__ Delta,
    const float* __restrict__ W,
    float* __restrict__ Y,
    uint32_t hidden,
    float eps)
{
    __shared__ float warp_sums[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    float sq = 0.0f;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        float v = Hidden[i] + Delta[i];
        Hidden[i] = v;
        sq = fmaf(v, v, sq);
    }
    float w_sq = tv_warp_sum(sq);
    if (lane == 0u) warp_sums[warp_id] = w_sq;
    __syncthreads();

    if (warp_id == 0u) {
        float v = (lane < 8u) ? warp_sums[lane] : 0.0f;
        float tot = tv_warp_sum(v);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(tot / (float)hidden + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (uint32_t i = tid; i < hidden; i += 256u) {
        Y[i] = Hidden[i] * inv_rms * W[i];
    }
}

// 4. Vectorized FP16 GEMV with optional bias & optional residual add:
//    Y[row] = (add_res ? Y[row] : 0) + dot(W[row], X) + (has_bias ? Bias[row] : 0).
// Launched with blockDim = (32, 8, 1) -> 8 warps = 8 output rows per block.
extern "C" __global__ void tv_cuda_gemv_f16_bias(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n,
    uint32_t has_bias,
    uint32_t add_res)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    const uint16_t* w_row = W + (uint64_t)row * (uint64_t)k;
    float acc = 0.0f;

    if ((k & 7u) == 0u) {
        uint32_t k8 = k >> 3u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        for (uint32_t idx = lane; idx < k8; idx += 32u) {
            uint4 wv = w8[idx];
            float4 xa = x4[idx * 2u];
            float4 xb = x4[idx * 2u + 1u];
            acc = fmaf(xa.x, tv_f16_to_f32((uint16_t)(wv.x & 0xFFFFu)), acc);
            acc = fmaf(xa.y, tv_f16_to_f32((uint16_t)(wv.x >> 16u)), acc);
            acc = fmaf(xa.z, tv_f16_to_f32((uint16_t)(wv.y & 0xFFFFu)), acc);
            acc = fmaf(xa.w, tv_f16_to_f32((uint16_t)(wv.y >> 16u)), acc);
            acc = fmaf(xb.x, tv_f16_to_f32((uint16_t)(wv.z & 0xFFFFu)), acc);
            acc = fmaf(xb.y, tv_f16_to_f32((uint16_t)(wv.z >> 16u)), acc);
            acc = fmaf(xb.z, tv_f16_to_f32((uint16_t)(wv.w & 0xFFFFu)), acc);
            acc = fmaf(xb.w, tv_f16_to_f32((uint16_t)(wv.w >> 16u)), acc);
        }
    } else if ((k & 3u) == 0u) {
        uint32_t k4 = k >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (uint32_t idx = lane; idx < k4; idx += 32u) {
            float4 xv = x4[idx];
            uint2 wv = w4[idx];
            acc = fmaf(xv.x, tv_f16_to_f32((uint16_t)(wv.x & 0xFFFFu)), acc);
            acc = fmaf(xv.y, tv_f16_to_f32((uint16_t)(wv.x >> 16u)), acc);
            acc = fmaf(xv.z, tv_f16_to_f32((uint16_t)(wv.y & 0xFFFFu)), acc);
            acc = fmaf(xv.w, tv_f16_to_f32((uint16_t)(wv.y >> 16u)), acc);
        }
    } else {
        for (uint32_t idx = lane; idx < k; idx += 32u) {
            acc = fmaf(X[idx], tv_f16_to_f32(w_row[idx]), acc);
        }
    }

    float sum = tv_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        if (add_res != 0u) sum += Y[row];
        Y[row] = sum;
    }
}

// 5. Fused Gate+Up+SwiGLU FP16 GEMV: reads X once, computes silu(W_gate[row]*X) * (W_up[row]*X).
// Launched with blockDim = (32, 8, 1) -> 8 warps = 8 output rows per block.
extern "C" __global__ void tv_cuda_gemv_swiglu_f16(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W_gate,
    const uint16_t* __restrict__ W_up,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    const uint16_t* wg_row = W_gate + (uint64_t)row * (uint64_t)k;
    const uint16_t* wu_row = W_up + (uint64_t)row * (uint64_t)k;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((k & 7u) == 0u) {
        uint32_t k8 = k >> 3u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const uint4* wg8 = reinterpret_cast<const uint4*>(wg_row);
        const uint4* wu8 = reinterpret_cast<const uint4*>(wu_row);
        for (uint32_t idx = lane; idx < k8; idx += 32u) {
            float4 xa = x4[idx * 2u];
            float4 xb = x4[idx * 2u + 1u];
            uint4 gv = wg8[idx];
            uint4 uv = wu8[idx];
            acc_g = fmaf(xa.x, tv_f16_to_f32((uint16_t)(gv.x & 0xFFFFu)), acc_g);
            acc_g = fmaf(xa.y, tv_f16_to_f32((uint16_t)(gv.x >> 16u)), acc_g);
            acc_g = fmaf(xa.z, tv_f16_to_f32((uint16_t)(gv.y & 0xFFFFu)), acc_g);
            acc_g = fmaf(xa.w, tv_f16_to_f32((uint16_t)(gv.y >> 16u)), acc_g);
            acc_g = fmaf(xb.x, tv_f16_to_f32((uint16_t)(gv.z & 0xFFFFu)), acc_g);
            acc_g = fmaf(xb.y, tv_f16_to_f32((uint16_t)(gv.z >> 16u)), acc_g);
            acc_g = fmaf(xb.z, tv_f16_to_f32((uint16_t)(gv.w & 0xFFFFu)), acc_g);
            acc_g = fmaf(xb.w, tv_f16_to_f32((uint16_t)(gv.w >> 16u)), acc_g);

            acc_u = fmaf(xa.x, tv_f16_to_f32((uint16_t)(uv.x & 0xFFFFu)), acc_u);
            acc_u = fmaf(xa.y, tv_f16_to_f32((uint16_t)(uv.x >> 16u)), acc_u);
            acc_u = fmaf(xa.z, tv_f16_to_f32((uint16_t)(uv.y & 0xFFFFu)), acc_u);
            acc_u = fmaf(xa.w, tv_f16_to_f32((uint16_t)(uv.y >> 16u)), acc_u);
            acc_u = fmaf(xb.x, tv_f16_to_f32((uint16_t)(uv.z & 0xFFFFu)), acc_u);
            acc_u = fmaf(xb.y, tv_f16_to_f32((uint16_t)(uv.z >> 16u)), acc_u);
            acc_u = fmaf(xb.z, tv_f16_to_f32((uint16_t)(uv.w & 0xFFFFu)), acc_u);
            acc_u = fmaf(xb.w, tv_f16_to_f32((uint16_t)(uv.w >> 16u)), acc_u);
        }
    } else {
        for (uint32_t idx = lane; idx < k; idx += 32u) {
            float xv = X[idx];
            acc_g = fmaf(xv, tv_f16_to_f32(wg_row[idx]), acc_g);
            acc_u = fmaf(xv, tv_f16_to_f32(wu_row[idx]), acc_u);
        }
    }

    float g = tv_warp_sum(acc_g);
    float u = tv_warp_sum(acc_u);
    if (lane == 0u) {
        Y[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// 6. 128-byte-coalesced split-array Q4_0 GEMV with optional bias & optional residual add.
// Launched with blockDim = (32, 8, 1) -> 8 warps = 8 output rows per block.
extern "C" __global__ void tv_cuda_gemv_q4_0_bias(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W_scales,
    const uint32_t* __restrict__ W_qs,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n,
    uint32_t blocks_per_row,
    uint32_t has_bias,
    uint32_t add_res)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    const uint16_t* sc_row = W_scales + (uint64_t)row * (uint64_t)blocks_per_row;
    const uint32_t* qs_row = W_qs + (uint64_t)row * (uint64_t)blocks_per_row * 4ULL;
    uint32_t total_words = blocks_per_row * 4u;
    float acc = 0.0f;

    if ((k & 31u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(X);
        for (uint32_t w_idx = lane; w_idx < total_words; w_idx += 32u) {
            uint32_t b = w_idx >> 2u;
            uint32_t sub = w_idx & 3u;
            uint32_t word = qs_row[w_idx];
            float d = tv_f16_to_f32(sc_row[b]);
            float4 x_lo = x4[b * 8u + sub];
            float4 x_hi = x4[b * 8u + 4u + sub];

            float b0 = (float)((int)(word & 0x0Fu) - 8);
            float b1 = (float)((int)((word >> 8u) & 0x0Fu) - 8);
            float b2 = (float)((int)((word >> 16u) & 0x0Fu) - 8);
            float b3 = (float)((int)((word >> 24u) & 0x0Fu) - 8);

            float h0 = (float)((int)((word >> 4u) & 0x0Fu) - 8);
            float h1 = (float)((int)((word >> 12u) & 0x0Fu) - 8);
            float h2 = (float)((int)((word >> 20u) & 0x0Fu) - 8);
            float h3 = (float)((int)((word >> 28u) & 0x0Fu) - 8);

            float dot = fmaf(b0, x_lo.x, fmaf(b1, x_lo.y, fmaf(b2, x_lo.z, b3 * x_lo.w)));
            dot = fmaf(h0, x_hi.x, fmaf(h1, x_hi.y, fmaf(h2, x_hi.z, fmaf(h3, x_hi.w, dot))));
            acc = fmaf(d, dot, acc);
        }
    } else {
        for (uint32_t w_idx = lane; w_idx < total_words; w_idx += 32u) {
            uint32_t b = w_idx >> 2u;
            uint32_t sub = w_idx & 3u;
            uint32_t word = qs_row[w_idx];
            float d = tv_f16_to_f32(sc_row[b]);
            uint32_t base_lo = b * 32u + sub * 4u;
            uint32_t base_hi = base_lo + 16u;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t packed = (uint8_t)((word >> (j * 8u)) & 0xFFu);
                if (base_lo + j < k) {
                    dot = fmaf((float)((int)(packed & 0x0Fu) - 8), X[base_lo + j], dot);
                }
                if (base_hi + j < k) {
                    dot = fmaf((float)((int)(packed >> 4u) - 8), X[base_hi + j], dot);
                }
            }
            acc = fmaf(d, dot, acc);
        }
    }

    float sum = tv_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        if (add_res != 0u) sum += Y[row];
        Y[row] = sum;
    }
}

// 7. Fused Gate+Up+SwiGLU split-array Q4_0 GEMV: reads X once, computes silu(gate)*up in 1 launch.
// Launched with blockDim = (32, 8, 1) -> 8 warps = 8 output rows per block.
extern "C" __global__ void tv_cuda_gemv_swiglu_q4_0(
    const float* __restrict__ X,
    const uint16_t* __restrict__ Wg_scales,
    const uint32_t* __restrict__ Wg_qs,
    const uint16_t* __restrict__ Wu_scales,
    const uint32_t* __restrict__ Wu_qs,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n,
    uint32_t blocks_per_row)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    const uint16_t* scg = Wg_scales + (uint64_t)row * (uint64_t)blocks_per_row;
    const uint32_t* qsg = Wg_qs + (uint64_t)row * (uint64_t)blocks_per_row * 4ULL;
    const uint16_t* scu = Wu_scales + (uint64_t)row * (uint64_t)blocks_per_row;
    const uint32_t* qsu = Wu_qs + (uint64_t)row * (uint64_t)blocks_per_row * 4ULL;
    uint32_t total_words = blocks_per_row * 4u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((k & 31u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(X);
        for (uint32_t w_idx = lane; w_idx < total_words; w_idx += 32u) {
            uint32_t b = w_idx >> 2u;
            uint32_t sub = w_idx & 3u;
            float4 x_lo = x4[b * 8u + sub];
            float4 x_hi = x4[b * 8u + 4u + sub];

            uint32_t wg = qsg[w_idx];
            float dg = tv_f16_to_f32(scg[b]);
            float dot_g = fmaf((float)((int)(wg & 0x0Fu) - 8), x_lo.x,
                          fmaf((float)((int)((wg >> 8u) & 0x0Fu) - 8), x_lo.y,
                          fmaf((float)((int)((wg >> 16u) & 0x0Fu) - 8), x_lo.z,
                               (float)((int)((wg >> 24u) & 0x0Fu) - 8) * x_lo.w)));
            dot_g = fmaf((float)((int)((wg >> 4u) & 0x0Fu) - 8), x_hi.x,
                    fmaf((float)((int)((wg >> 12u) & 0x0Fu) - 8), x_hi.y,
                    fmaf((float)((int)((wg >> 20u) & 0x0Fu) - 8), x_hi.z,
                    fmaf((float)((int)((wg >> 28u) & 0x0Fu) - 8), x_hi.w, dot_g))));
            acc_g = fmaf(dg, dot_g, acc_g);

            uint32_t wu = qsu[w_idx];
            float du = tv_f16_to_f32(scu[b]);
            float dot_u = fmaf((float)((int)(wu & 0x0Fu) - 8), x_lo.x,
                          fmaf((float)((int)((wu >> 8u) & 0x0Fu) - 8), x_lo.y,
                          fmaf((float)((int)((wu >> 16u) & 0x0Fu) - 8), x_lo.z,
                               (float)((int)((wu >> 24u) & 0x0Fu) - 8) * x_lo.w)));
            dot_u = fmaf((float)((int)((wu >> 4u) & 0x0Fu) - 8), x_hi.x,
                    fmaf((float)((int)((wu >> 12u) & 0x0Fu) - 8), x_hi.y,
                    fmaf((float)((int)((wu >> 20u) & 0x0Fu) - 8), x_hi.z,
                    fmaf((float)((int)((wu >> 28u) & 0x0Fu) - 8), x_hi.w, dot_u))));
            acc_u = fmaf(du, dot_u, acc_u);
        }
    } else {
        for (uint32_t w_idx = lane; w_idx < total_words; w_idx += 32u) {
            uint32_t b = w_idx >> 2u;
            uint32_t sub = w_idx & 3u;
            uint32_t wg = qsg[w_idx];
            uint32_t wu = qsu[w_idx];
            float dg = tv_f16_to_f32(scg[b]);
            float du = tv_f16_to_f32(scu[b]);
            uint32_t base_lo = b * 32u + sub * 4u;
            uint32_t base_hi = base_lo + 16u;
            float dot_g = 0.0f;
            float dot_u = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t pg = (uint8_t)((wg >> (j * 8u)) & 0xFFu);
                uint8_t pu = (uint8_t)((wu >> (j * 8u)) & 0xFFu);
                if (base_lo + j < k) {
                    float xl = X[base_lo + j];
                    dot_g = fmaf((float)((int)(pg & 0x0Fu) - 8), xl, dot_g);
                    dot_u = fmaf((float)((int)(pu & 0x0Fu) - 8), xl, dot_u);
                }
                if (base_hi + j < k) {
                    float xh = X[base_hi + j];
                    dot_g = fmaf((float)((int)(pg >> 4u) - 8), xh, dot_g);
                    dot_u = fmaf((float)((int)(pu >> 4u) - 8), xh, dot_u);
                }
            }
            acc_g = fmaf(dg, dot_g, acc_g);
            acc_u = fmaf(du, dot_u, acc_u);
        }
    }

    float g = tv_warp_sum(acc_g);
    float u = tv_warp_sum(acc_u);
    if (lane == 0u) {
        Y[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// 8. Split-half NeoX RoPE on Q & K + write K & V into resident FP16 KV cache at `pos = StepState[1]`.
extern "C" __global__ void tv_cuda_rope_kv_write_f16(
    float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ InvFreqs,
    uint16_t* __restrict__ K_cache,
    uint16_t* __restrict__ V_cache,
    const uint32_t* __restrict__ StepState,
    uint32_t head_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t kv_dim)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head = blockIdx.y;
    uint32_t half_dim = head_dim >> 1u;
    if (i >= half_dim || head >= num_q_heads) return;

    uint32_t pos = StepState[1];
    float angle = (float)pos * InvFreqs[i];
    float cs, sn;
    __sincosf(angle, &sn, &cs);

    uint32_t q_base = head * head_dim;
    float q0 = Q[q_base + i];
    float q1 = Q[q_base + half_dim + i];
    Q[q_base + i] = q0 * cs - q1 * sn;
    Q[q_base + half_dim + i] = q1 * cs + q0 * sn;

    if (head < num_kv_heads) {
        uint32_t kv_head_base = head * head_dim;
        float k0 = K[kv_head_base + i];
        float k1 = K[kv_head_base + half_dim + i];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k1 * cs + k0 * sn;
        uint64_t cache_base = (uint64_t)pos * (uint64_t)kv_dim + (uint64_t)kv_head_base;
        K_cache[cache_base + i] = tv_f32_to_f16(rk0);
        K_cache[cache_base + half_dim + i] = tv_f32_to_f16(rk1);
        V_cache[cache_base + i] = tv_f32_to_f16(V[kv_head_base + i]);
        V_cache[cache_base + half_dim + i] = tv_f32_to_f16(V[kv_head_base + half_dim + i]);
    }
}

// 9. Split-KV 4-warp online-softmax Flash-Decoding over resident FP16 KV cache (0..=StepState[1]).
extern "C" __global__ void tv_cuda_gqa_decode_f16kv(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ Out,
    const uint32_t* __restrict__ StepState,
    uint32_t num_q_heads,
    uint32_t gqa_ratio,
    uint32_t head_dim,
    uint32_t kv_dim)
{
    uint32_t qh = blockIdx.x;
    if (qh >= num_q_heads) return;

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4 * 256];

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    uint32_t q_base = qh * head_dim;
    uint32_t kv_head = qh / gqa_ratio;
    uint32_t kv_len = StepState[1] + 1u;
    float scale = rsqrtf((float)head_dim);
    uint32_t num_chunks = (head_dim + 31u) >> 5u;

    float q_reg[8];
    float acc_reg[8];
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t d = c * 32u + lane;
        q_reg[c] = (d < head_dim) ? Q[q_base + d] : 0.0f;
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
                dot = fmaf(q_reg[c], tv_f16_to_f32(K_cache[kv_base + d]), dot);
            }
        }
        float score = tv_warp_sum(dot) * scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (t == warp_id) ? 0.0f : expf(m_w - m_new);
        float beta = expf(score - m_new);
        l_w = l_w * alpha + beta;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            uint32_t d = c * 32u + lane;
            if (d < head_dim) {
                acc_reg[c] = fmaf(beta, tv_f16_to_f32(V_cache[kv_base + d]), acc_reg[c] * alpha);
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
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            uint32_t d = c * 32u + lane;
            if (d < head_dim) {
                Out[q_base + d] = merged[c] * inv_l;
            }
        }
    }
}

// 10. Single-block parallel argmax over `vocab_size` FP32 logits (256 threads = 8 warps).
extern "C" __global__ void tv_cuda_argmax_f32(
    const float* __restrict__ Logits,
    uint32_t* __restrict__ OutToken,
    uint32_t vocab_size)
{
    __shared__ float sm_val[8];
    __shared__ uint32_t sm_idx[8];

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < vocab_size; i += 256u) {
        float v = Logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_val[warp_id] = best_v;
        sm_idx[warp_id] = best_i;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float v = (lane < 8u) ? sm_val[lane] : -3.402823466e+38f;
        uint32_t idx = (lane < 8u) ? sm_idx[lane] : 0u;
        for (uint32_t off = 4u; off > 0u; off >>= 1u) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            OutToken[0] = idx;
        }
    }
}
"#;
