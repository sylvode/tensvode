//! Header-free, SM70-safe (Volta V100 through Blackwell SM120) CUDA C++ kernel source
//! for the GPU-resident Transformer decode session.
//!
//! Avoids `#include <cuda_fp16.h>` by using native PTX `cvt.f32.f16` / `cvt.rn.f16.f32` inline
//! assembly (supported on every NVIDIA GPU since SM53), so dynamic `libnvrtc.so` compiles cleanly
//! inside minimal containers even without `/usr/local/cuda/include`.

/// Complete SM70-compatible CUDA C++ source for resident dense Transformer inference (FP16 & Q4_0).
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
    uint32_t token_id,
    uint32_t vocab_size,
    uint32_t hidden_dim)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= hidden_dim) return;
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

// 4. Residual vector add: Dst[i] += Src[i].
extern "C" __global__ void tv_cuda_add_vec_f32(
    float* __restrict__ Dst,
    const float* __restrict__ Src,
    uint32_t n)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        Dst[gid] += Src[gid];
    }
}

// 5. Vectorized FP16 GEMV with optional FP32 bias: Y[n] = W[n, k] * X[k] (+ Bias[n]).
// Launched with blockDim = (32, 4, 1) -> 4 warps = 4 output rows per block.
extern "C" __global__ void tv_cuda_gemv_f16_bias(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n,
    uint32_t has_bias)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= n) return;

    const uint16_t* w_row = W + (uint64_t)row * (uint64_t)k;
    float acc = 0.0f;

    if ((k & 3u) == 0u) {
        uint32_t k4 = k >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        for (uint32_t idx = lane; idx < k4; idx += 32u) {
            float4 xv = x4[idx];
            uint2 wv = w4[idx];
            uint16_t h0 = (uint16_t)(wv.x & 0xFFFFu);
            uint16_t h1 = (uint16_t)(wv.x >> 16u);
            uint16_t h2 = (uint16_t)(wv.y & 0xFFFFu);
            uint16_t h3 = (uint16_t)(wv.y >> 16u);
            acc = fmaf(xv.x, tv_f16_to_f32(h0), acc);
            acc = fmaf(xv.y, tv_f16_to_f32(h1), acc);
            acc = fmaf(xv.z, tv_f16_to_f32(h2), acc);
            acc = fmaf(xv.w, tv_f16_to_f32(h3), acc);
        }
    } else {
        for (uint32_t idx = lane; idx < k; idx += 32u) {
            acc = fmaf(X[idx], tv_f16_to_f32(w_row[idx]), acc);
        }
    }

    float sum = tv_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        Y[row] = sum;
    }
}

// 6. Vectorized Q4_0 GEMV with optional FP32 bias: 18-byte blocks (2B FP16 scale + 16B packed nibbles).
// Launched with blockDim = (32, 4, 1) -> 4 warps = 4 output rows per block.
extern "C" __global__ void tv_cuda_gemv_q4_0_bias(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n,
    uint32_t blocks_per_row,
    uint32_t has_bias)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= n) return;

    const uint8_t* row_ptr = W + (uint64_t)row * (uint64_t)blocks_per_row * 18ULL;
    float acc = 0.0f;

    for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
        const uint8_t* blk = row_ptr + (uint64_t)b * 18ULL;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8u);
        float d = tv_f16_to_f32(d_bits);
        const uint8_t* qs = blk + 2;
        uint32_t k_base = b * 32u;
        float blk_acc = 0.0f;
        if (k_base + 32u <= k) {
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint8_t packed = qs[j];
                float q_lo = (float)((int)(packed & 0x0Fu) - 8);
                float q_hi = (float)((int)(packed >> 4u) - 8);
                blk_acc = fmaf(q_lo, X[k_base + j], blk_acc);
                blk_acc = fmaf(q_hi, X[k_base + j + 16u], blk_acc);
            }
        } else {
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint8_t packed = qs[j];
                uint32_t i0 = k_base + j;
                uint32_t i1 = i0 + 16u;
                if (i0 < k) {
                    float q_lo = (float)((int)(packed & 0x0Fu) - 8);
                    blk_acc = fmaf(q_lo, X[i0], blk_acc);
                }
                if (i1 < k) {
                    float q_hi = (float)((int)(packed >> 4u) - 8);
                    blk_acc = fmaf(q_hi, X[i1], blk_acc);
                }
            }
        }
        acc = fmaf(d, blk_acc, acc);
    }

    float sum = tv_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        Y[row] = sum;
    }
}

// 7. Split-half NeoX RoPE on Q & K + write K & V into resident FP16 KV cache at `pos`.
// Launched with grid = (ceil(half_dim/32), num_q_heads, 1), block = (32, 1, 1).
extern "C" __global__ void tv_cuda_rope_kv_write_f16(
    float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ InvFreqs,
    uint16_t* __restrict__ K_cache,
    uint16_t* __restrict__ V_cache,
    uint32_t pos,
    uint32_t head_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t kv_dim)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t head = blockIdx.y;
    uint32_t half_dim = head_dim >> 1u;
    if (i >= half_dim || head >= num_q_heads) return;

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

// 8. Split-KV 4-warp online-softmax Flash-Decoding over resident FP16 KV cache (0..=pos).
// Launched with grid = (num_q_heads, 1, 1), block = (128, 1, 1) (4 warps per head).
extern "C" __global__ void tv_cuda_gqa_decode_f16kv(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ Out,
    uint32_t num_q_heads,
    uint32_t gqa_ratio,
    uint32_t head_dim,
    uint32_t kv_dim,
    uint32_t pos)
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
    uint32_t kv_len = pos + 1u;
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

// 9. Fused SwiGLU: Gate[i] = (Gate[i] / (1 + exp(-Gate[i]))) * Up[i].
extern "C" __global__ void tv_cuda_silu_mul_f32(
    float* __restrict__ Gate,
    const float* __restrict__ Up,
    uint32_t n)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        float g = Gate[gid];
        float silu = g / (1.0f + expf(-g));
        Gate[gid] = silu * Up[gid];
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
