//! Header-free SM70–SM120 CUDA C++ kernels for Multi-Slot Continuous Batching (`B = 1..=16`)
//! and tiled Tensor Core batched Argmax on [`CudaGgufResidentSession`].

/// Header-free CUDA C++ source for multi-slot RoPE/KV store, multi-slot GQA decode,
/// and tiled batched argmax reduction.
pub const CUDA_GGUF_BATCH_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float tvb_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t tvb_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float tvb_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// 1. Multi-slot RoPE + FP16 KV cache write:
// Grid: (ceil(half_dim / 32), num_q_heads, B), Block: (32, 1, 1).
extern "C" __global__ void tv_cuda_rope_kv_write_multislot_f16(
    float* __restrict__ QKV,
    const float* __restrict__ InvFreqs,
    uint16_t* __restrict__ KPool,
    uint16_t* __restrict__ VPool,
    const uint32_t* __restrict__ SlotIds,
    const uint32_t* __restrict__ Positions,
    uint32_t head_dim,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t qkv_dim,
    uint32_t slot_max_seq)
{
    uint32_t half_dim = head_dim >> 1u;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t b = blockIdx.z;
    if (i >= half_dim || h >= num_q_heads) return;

    uint32_t slot = SlotIds[b];
    uint32_t pos = Positions[b];
    float angle = (float)pos * InvFreqs[i];
    float c = cosf(angle);
    float s = sinf(angle);

    float* qkv_b = QKV + (uint64_t)b * (uint64_t)qkv_dim;
    uint32_t q0 = h * head_dim + i;
    uint32_t q1 = q0 + half_dim;
    float qr0 = qkv_b[q0];
    float qr1 = qkv_b[q1];
    qkv_b[q0] = qr0 * c - qr1 * s;
    qkv_b[q1] = qr0 * s + qr1 * c;

    if (h < num_kv_heads) {
        float* k_b = qkv_b + q_dim;
        float* v_b = k_b + kv_dim;
        uint32_t k0 = h * head_dim + i;
        uint32_t k1 = k0 + half_dim;
        float kr0 = k_b[k0];
        float kr1 = k_b[k1];
        float nk0 = kr0 * c - kr1 * s;
        float nk1 = kr0 * s + kr1 * c;
        uint64_t dst_base = ((uint64_t)slot * (uint64_t)slot_max_seq + (uint64_t)pos) * (uint64_t)kv_dim;
        KPool[dst_base + k0] = tvb_f32_to_f16(nk0);
        KPool[dst_base + k1] = tvb_f32_to_f16(nk1);
        VPool[dst_base + k0] = tvb_f32_to_f16(v_b[k0]);
        VPool[dst_base + k1] = tvb_f32_to_f16(v_b[k1]);
    }
}

// 2. Multi-slot GQA decode attention over independent per-slot FP16 KV pools.
// Grid: (num_q_heads, B, 1), Block: (128, 1, 1) — 4 warps cooperating across sequence positions.
extern "C" __global__ void tv_cuda_gqa_decode_multislot_f16(
    const float* __restrict__ QKV,
    const uint16_t* __restrict__ KPool,
    const uint16_t* __restrict__ VPool,
    const uint32_t* __restrict__ SlotIds,
    const uint32_t* __restrict__ Positions,
    float* __restrict__ Out,
    uint32_t num_q_heads,
    uint32_t gqa_ratio,
    uint32_t head_dim,
    uint32_t q_dim,
    uint32_t kv_dim,
    uint32_t qkv_dim,
    uint32_t slot_max_seq)
{
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (h >= num_q_heads) return;

    uint32_t slot = SlotIds[b];
    uint32_t seq_len = Positions[b] + 1u;
    uint32_t kvh = h / gqa_ratio;
    float scale = rsqrtf((float)head_dim);

    __shared__ float tg_q[256];
    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 256];

    uint32_t tid = threadIdx.x;
    const float* q_row = QKV + (uint64_t)b * (uint64_t)qkv_dim + (uint64_t)(h * head_dim);
    for (uint32_t d = tid; d < head_dim; d += 128u) tg_q[d] = q_row[d];
    __syncthreads();

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ob = warp * 256u;
    uint32_t chunks = (head_dim + 31u) >> 5u;
    float o_sg[8];
    for (uint32_t c = 0u; c < 8u; ++c) o_sg[c] = 0.0f;

    float m_sg = -1e30f;
    float l_sg = 0.0f;
    uint64_t slot_base = (uint64_t)slot * (uint64_t)slot_max_seq * (uint64_t)kv_dim;
    uint32_t kv_head_off = kvh * head_dim;

    for (uint32_t t = warp; t < seq_len; t += 4u) {
        uint64_t row_off = slot_base + (uint64_t)t * (uint64_t)kv_dim + (uint64_t)kv_head_off;
        float dot = 0.0f;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < head_dim) dot = fmaf(tg_q[d], tvb_f16_to_f32(KPool[row_off + d]), dot);
        }
        float score = tvb_warp_sum(dot) * scale;
        float m_new = fmaxf(m_sg, score);
        float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
        float beta = expf(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < head_dim) o_sg[c] = fmaf(beta, tvb_f16_to_f32(VPool[row_off + d]), o_sg[c] * alpha);
        }
        m_sg = m_new;
    }

    if (lane == 0u) { tg_m[warp] = m_sg; tg_l[warp] = l_sg; }
    for (uint32_t c = 0u; c < chunks; ++c) {
        uint32_t d = lane + c * 32u;
        if (d < head_dim) tg_o[ob + d] = o_sg[c];
    }
    __syncthreads();

    float m_global = -1e30f;
    for (uint32_t s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) m_global = fmaxf(m_global, tg_m[s]); }
    float denom = 0.0f, w_s[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = expf(tg_m[s] - m_global); denom += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float* out_row = Out + (uint64_t)b * (uint64_t)q_dim + (uint64_t)(h * head_dim);
    for (uint32_t d = tid; d < head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) acc = fmaf(w_s[s], tg_o[s * 256u + d], acc);
        out_row[d] = acc * inv_denom;
    }
}

// 3. Tiled batched argmax update: merges `TileLogits[B, tile_n]` (vocab offset `v_start`)
// into running `BestVals[B]` / `BestIdxs[B]`. Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_cuda_batch_argmax_tile_reduce(
    const float* __restrict__ TileLogits,
    float* __restrict__ BestVals,
    uint32_t* __restrict__ BestIdxs,
    uint32_t tile_n,
    uint32_t v_start,
    uint32_t reset_flag)
{
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    __shared__ float tg_v[256];
    __shared__ uint32_t tg_i[256];

    const float* row = TileLogits + (uint64_t)b * (uint64_t)tile_n;
    float bv = -1e30f;
    uint32_t bi = v_start;
    for (uint32_t j = tid; j < tile_n; j += 256u) {
        float v = row[j];
        if (isfinite(v) && (v > bv || (v == bv && (v_start + j) < bi))) {
            bv = v;
            bi = v_start + j;
        }
    }
    tg_v[tid] = bv;
    tg_i[tid] = bi;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint32_t oi = tg_i[tid + s], ci = tg_i[tid];
            if (ov > cv || (ov == cv && oi < ci)) { tg_v[tid] = ov; tg_i[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (reset_flag != 0u || tg_v[0] > BestVals[b] || (tg_v[0] == BestVals[b] && tg_i[0] < BestIdxs[b])) {
            BestVals[b] = tg_v[0];
            BestIdxs[b] = tg_i[0];
        }
    }
}
"#;
