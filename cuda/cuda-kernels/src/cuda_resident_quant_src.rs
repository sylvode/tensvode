//! SM70–SM120 CUDA C++ kernels for quantized activation `dp4a` (`Q8_1 x Q4_0`),
//! `FP8 E4M3` (Ada SM89 / Hopper SM90 / Blackwell SM120), Blackwell `NVFP4` (`E2M1` + `E4M3`
//! micro-block scale), and 2-stage Multi-Block Split-KV Flash-Decoding.
//!
//! Zero external headers — compiles cleanly via runtime NVRTC (`libnvrtc.so`) across all
//! NVIDIA SM70+ targets without a compile-time CUDA Toolkit.

/// CUDA C++ source concatenated with `CUDA_RESIDENT_SM70_SOURCE` for quantized & Split-KV kernels.
pub const CUDA_RESIDENT_QUANT_EXT_SOURCE: &str = r#"
// --- Fast E4M3FN (FP8) and E2M1 (NVFP4) pure-ALU register decoders (zero LUT, SM70..SM120) ---

__device__ __forceinline__ float tv_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24u;
    uint32_t exp = (uint32_t)((b >> 3u) & 0x0Fu);
    uint32_t mant = (uint32_t)(b & 0x07u);
    if (exp == 0u) {
        float mag = (float)mant * 0.001953125f; // 2^-9
        return (sign != 0u) ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    uint32_t bits = sign | ((exp + 120u) << 23u) | (mant << 20u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float tv_fp4_e2m1_to_f32(uint32_t nib) {
    // 4-bit IEEE E2M1: bit3 = sign, bits[2:0] = magnitude index 0..7 -> {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    uint32_t mag = nib & 0x07u;
    float v;
    if (mag <= 4u) {
        v = (float)mag * 0.5f;
    } else if (mag == 5u) {
        v = 3.0f;
    } else if (mag == 6u) {
        v = 4.0f;
    } else {
        v = 6.0f;
    }
    return ((nib & 0x08u) != 0u) ? -v : v;
}

__device__ __forceinline__ int tv_dp4a_s32(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

// --- 11. On-the-fly FP32 -> Q8_1 activation quantizer for dp4a GEMV (1 warp per 32-elem block) ---
// Writes:
//   X_qs[k/4]     : packed int8x4 quantized activations (layout: [b*8 + 0..3] = lo 16, [b*8 + 4..7] = hi 16)
//   X_d[blocks]   : per-32-element block float scale
//   X_sub_sum[blocks*4] : sum of the 8 int8 elements (4 lo + 4 hi) handled by each sub-lane (0..3)
extern "C" __global__ void tv_cuda_quantize_x_q8_1(
    const float* __restrict__ X,
    int* __restrict__ X_qs,
    float* __restrict__ X_d,
    int* __restrict__ X_sub_sum,
    uint32_t k,
    uint32_t num_blocks)
{
    uint32_t b = blockIdx.x;
    uint32_t lane = threadIdx.x; // 0..31
    if (b >= num_blocks) return;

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

    if (lane == 0u) {
        X_d[b] = d;
    }

    // Pack 4 consecutive lanes into 1 int32 word via warp shuffles.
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

    // Compute sum of the 8 elements (lane 4*sub..4*sub+3 and 16+4*sub..16+4*sub+3).
    int sum4 = q0 + q1 + q2 + q3;
    int hi_sum4 = __shfl_down_sync(0xFFFFFFFFu, sum4, 16);
    if (lane < 16u && (lane & 3u) == 0u) {
        uint32_t sub = lane >> 2u;
        X_sub_sum[b * 4u + sub] = sum4 + hi_sum4;
    }
}

// --- 12. dp4a.s32.s32 split-array Q4_0 GEMV (8 warps = 8 output rows per block) ---
extern "C" __global__ void tv_cuda_gemv_q4_0_dp4a_bias(
    const int* __restrict__ X_qs,
    const float* __restrict__ X_d,
    const int* __restrict__ X_sub_sum,
    const uint16_t* __restrict__ W_scales,
    const uint32_t* __restrict__ W_qs,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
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

    for (uint32_t w_idx = lane; w_idx < total_words; w_idx += 32u) {
        uint32_t b = w_idx >> 2u;
        uint32_t sub = w_idx & 3u;
        uint32_t word = qs_row[w_idx];
        int w_lo = (int)(word & 0x0F0F0F0Fu);
        int w_hi = (int)((word >> 4u) & 0x0F0F0F0Fu);
        int x_lo = X_qs[b * 8u + sub];
        int x_hi = X_qs[b * 8u + 4u + sub];
        int idot = tv_dp4a_s32(w_lo, x_lo, 0);
        idot = tv_dp4a_s32(w_hi, x_hi, idot);
        idot -= 8 * X_sub_sum[w_idx];
        float d = tv_f16_to_f32(sc_row[b]) * X_d[b];
        acc = fmaf(d, (float)idot, acc);
    }

    float sum = tv_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        if (add_res != 0u) sum += Y[row];
        Y[row] = sum;
    }
}

// --- 13. Fused Gate+Up+SwiGLU dp4a.s32.s32 split-array Q4_0 GEMV ---
extern "C" __global__ void tv_cuda_gemv_swiglu_q4_0_dp4a(
    const int* __restrict__ X_qs,
    const float* __restrict__ X_d,
    const int* __restrict__ X_sub_sum,
    const uint16_t* __restrict__ Wg_scales,
    const uint32_t* __restrict__ Wg_qs,
    const uint16_t* __restrict__ Wu_scales,
    const uint32_t* __restrict__ Wu_qs,
    float* __restrict__ Y,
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

    for (uint32_t w_idx = lane; w_idx < total_words; w_idx += 32u) {
        uint32_t b = w_idx >> 2u;
        uint32_t sub = w_idx & 3u;
        int x_lo = X_qs[b * 8u + sub];
        int x_hi = X_qs[b * 8u + 4u + sub];
        int x_bias = 8 * X_sub_sum[w_idx];
        float dx = X_d[b];

        uint32_t wg = qsg[w_idx];
        int ig = tv_dp4a_s32((int)(wg & 0x0F0F0F0Fu), x_lo, 0);
        ig = tv_dp4a_s32((int)((wg >> 4u) & 0x0F0F0F0Fu), x_hi, ig) - x_bias;
        acc_g = fmaf(tv_f16_to_f32(scg[b]) * dx, (float)ig, acc_g);

        uint32_t wu = qsu[w_idx];
        int iu = tv_dp4a_s32((int)(wu & 0x0F0F0F0Fu), x_lo, 0);
        iu = tv_dp4a_s32((int)((wu >> 4u) & 0x0F0F0F0Fu), x_hi, iu) - x_bias;
        acc_u = fmaf(tv_f16_to_f32(scu[b]) * dx, (float)iu, acc_u);
    }

    float g = tv_warp_sum(acc_g);
    float u = tv_warp_sum(acc_u);
    if (lane == 0u) {
        Y[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// --- 14. Vectorized FP8 E4M3 GEMV (16 weights per uint4 load + per-row FP32 scale) ---
extern "C" __global__ void tv_cuda_gemv_fp8_bias(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_row_scales,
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

    const uint8_t* w_row = W_fp8 + (uint64_t)row * (uint64_t)k;
    float acc = 0.0f;

    if ((k & 15u) == 0u) {
        uint32_t k16 = k >> 4u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const uint4* w16 = reinterpret_cast<const uint4*>(w_row);
        for (uint32_t idx = lane; idx < k16; idx += 32u) {
            uint4 wv = w16[idx];
            float4 x0 = x4[idx * 4u];
            float4 x1 = x4[idx * 4u + 1u];
            float4 x2 = x4[idx * 4u + 2u];
            float4 x3 = x4[idx * 4u + 3u];

            acc = fmaf(x0.x, tv_fp8_e4m3_to_f32((uint8_t)(wv.x & 0xFFu)), acc);
            acc = fmaf(x0.y, tv_fp8_e4m3_to_f32((uint8_t)((wv.x >> 8u) & 0xFFu)), acc);
            acc = fmaf(x0.z, tv_fp8_e4m3_to_f32((uint8_t)((wv.x >> 16u) & 0xFFu)), acc);
            acc = fmaf(x0.w, tv_fp8_e4m3_to_f32((uint8_t)((wv.x >> 24u) & 0xFFu)), acc);

            acc = fmaf(x1.x, tv_fp8_e4m3_to_f32((uint8_t)(wv.y & 0xFFu)), acc);
            acc = fmaf(x1.y, tv_fp8_e4m3_to_f32((uint8_t)((wv.y >> 8u) & 0xFFu)), acc);
            acc = fmaf(x1.z, tv_fp8_e4m3_to_f32((uint8_t)((wv.y >> 16u) & 0xFFu)), acc);
            acc = fmaf(x1.w, tv_fp8_e4m3_to_f32((uint8_t)((wv.y >> 24u) & 0xFFu)), acc);

            acc = fmaf(x2.x, tv_fp8_e4m3_to_f32((uint8_t)(wv.z & 0xFFu)), acc);
            acc = fmaf(x2.y, tv_fp8_e4m3_to_f32((uint8_t)((wv.z >> 8u) & 0xFFu)), acc);
            acc = fmaf(x2.z, tv_fp8_e4m3_to_f32((uint8_t)((wv.z >> 16u) & 0xFFu)), acc);
            acc = fmaf(x2.w, tv_fp8_e4m3_to_f32((uint8_t)((wv.z >> 24u) & 0xFFu)), acc);

            acc = fmaf(x3.x, tv_fp8_e4m3_to_f32((uint8_t)(wv.w & 0xFFu)), acc);
            acc = fmaf(x3.y, tv_fp8_e4m3_to_f32((uint8_t)((wv.w >> 8u) & 0xFFu)), acc);
            acc = fmaf(x3.z, tv_fp8_e4m3_to_f32((uint8_t)((wv.w >> 16u) & 0xFFu)), acc);
            acc = fmaf(x3.w, tv_fp8_e4m3_to_f32((uint8_t)((wv.w >> 24u) & 0xFFu)), acc);
        }
    } else {
        for (uint32_t idx = lane; idx < k; idx += 32u) {
            acc = fmaf(X[idx], tv_fp8_e4m3_to_f32(w_row[idx]), acc);
        }
    }

    float sum = tv_warp_sum(acc) * W_row_scales[row];
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        if (add_res != 0u) sum += Y[row];
        Y[row] = sum;
    }
}

// --- 15. Fused Gate+Up+SwiGLU FP8 E4M3 GEMV ---
extern "C" __global__ void tv_cuda_gemv_swiglu_fp8(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Wg_fp8,
    const float* __restrict__ Wg_scales,
    const uint8_t* __restrict__ Wu_fp8,
    const float* __restrict__ Wu_scales,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    const uint8_t* wg_row = Wg_fp8 + (uint64_t)row * (uint64_t)k;
    const uint8_t* wu_row = Wu_fp8 + (uint64_t)row * (uint64_t)k;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((k & 15u) == 0u) {
        uint32_t k16 = k >> 4u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const uint4* wg16 = reinterpret_cast<const uint4*>(wg_row);
        const uint4* wu16 = reinterpret_cast<const uint4*>(wu_row);
        for (uint32_t idx = lane; idx < k16; idx += 32u) {
            float4 x0 = x4[idx * 4u];
            float4 x1 = x4[idx * 4u + 1u];
            float4 x2 = x4[idx * 4u + 2u];
            float4 x3 = x4[idx * 4u + 3u];
            uint4 gv = wg16[idx];
            uint4 uv = wu16[idx];

            acc_g = fmaf(x0.x, tv_fp8_e4m3_to_f32((uint8_t)(gv.x & 0xFFu)), acc_g);
            acc_g = fmaf(x0.y, tv_fp8_e4m3_to_f32((uint8_t)((gv.x >> 8u) & 0xFFu)), acc_g);
            acc_g = fmaf(x0.z, tv_fp8_e4m3_to_f32((uint8_t)((gv.x >> 16u) & 0xFFu)), acc_g);
            acc_g = fmaf(x0.w, tv_fp8_e4m3_to_f32((uint8_t)((gv.x >> 24u) & 0xFFu)), acc_g);
            acc_g = fmaf(x1.x, tv_fp8_e4m3_to_f32((uint8_t)(gv.y & 0xFFu)), acc_g);
            acc_g = fmaf(x1.y, tv_fp8_e4m3_to_f32((uint8_t)((gv.y >> 8u) & 0xFFu)), acc_g);
            acc_g = fmaf(x1.z, tv_fp8_e4m3_to_f32((uint8_t)((gv.y >> 16u) & 0xFFu)), acc_g);
            acc_g = fmaf(x1.w, tv_fp8_e4m3_to_f32((uint8_t)((gv.y >> 24u) & 0xFFu)), acc_g);
            acc_g = fmaf(x2.x, tv_fp8_e4m3_to_f32((uint8_t)(gv.z & 0xFFu)), acc_g);
            acc_g = fmaf(x2.y, tv_fp8_e4m3_to_f32((uint8_t)((gv.z >> 8u) & 0xFFu)), acc_g);
            acc_g = fmaf(x2.z, tv_fp8_e4m3_to_f32((uint8_t)((gv.z >> 16u) & 0xFFu)), acc_g);
            acc_g = fmaf(x2.w, tv_fp8_e4m3_to_f32((uint8_t)((gv.z >> 24u) & 0xFFu)), acc_g);
            acc_g = fmaf(x3.x, tv_fp8_e4m3_to_f32((uint8_t)(gv.w & 0xFFu)), acc_g);
            acc_g = fmaf(x3.y, tv_fp8_e4m3_to_f32((uint8_t)((gv.w >> 8u) & 0xFFu)), acc_g);
            acc_g = fmaf(x3.z, tv_fp8_e4m3_to_f32((uint8_t)((gv.w >> 16u) & 0xFFu)), acc_g);
            acc_g = fmaf(x3.w, tv_fp8_e4m3_to_f32((uint8_t)((gv.w >> 24u) & 0xFFu)), acc_g);

            acc_u = fmaf(x0.x, tv_fp8_e4m3_to_f32((uint8_t)(uv.x & 0xFFu)), acc_u);
            acc_u = fmaf(x0.y, tv_fp8_e4m3_to_f32((uint8_t)((uv.x >> 8u) & 0xFFu)), acc_u);
            acc_u = fmaf(x0.z, tv_fp8_e4m3_to_f32((uint8_t)((uv.x >> 16u) & 0xFFu)), acc_u);
            acc_u = fmaf(x0.w, tv_fp8_e4m3_to_f32((uint8_t)((uv.x >> 24u) & 0xFFu)), acc_u);
            acc_u = fmaf(x1.x, tv_fp8_e4m3_to_f32((uint8_t)(uv.y & 0xFFu)), acc_u);
            acc_u = fmaf(x1.y, tv_fp8_e4m3_to_f32((uint8_t)((uv.y >> 8u) & 0xFFu)), acc_u);
            acc_u = fmaf(x1.z, tv_fp8_e4m3_to_f32((uint8_t)((uv.y >> 16u) & 0xFFu)), acc_u);
            acc_u = fmaf(x1.w, tv_fp8_e4m3_to_f32((uint8_t)((uv.y >> 24u) & 0xFFu)), acc_u);
            acc_u = fmaf(x2.x, tv_fp8_e4m3_to_f32((uint8_t)(uv.z & 0xFFu)), acc_u);
            acc_u = fmaf(x2.y, tv_fp8_e4m3_to_f32((uint8_t)((uv.z >> 8u) & 0xFFu)), acc_u);
            acc_u = fmaf(x2.z, tv_fp8_e4m3_to_f32((uint8_t)((uv.z >> 16u) & 0xFFu)), acc_u);
            acc_u = fmaf(x2.w, tv_fp8_e4m3_to_f32((uint8_t)((uv.z >> 24u) & 0xFFu)), acc_u);
            acc_u = fmaf(x3.x, tv_fp8_e4m3_to_f32((uint8_t)(uv.w & 0xFFu)), acc_u);
            acc_u = fmaf(x3.y, tv_fp8_e4m3_to_f32((uint8_t)((uv.w >> 8u) & 0xFFu)), acc_u);
            acc_u = fmaf(x3.z, tv_fp8_e4m3_to_f32((uint8_t)((uv.w >> 16u) & 0xFFu)), acc_u);
            acc_u = fmaf(x3.w, tv_fp8_e4m3_to_f32((uint8_t)((uv.w >> 24u) & 0xFFu)), acc_u);
        }
    } else {
        for (uint32_t idx = lane; idx < k; idx += 32u) {
            float xv = X[idx];
            acc_g = fmaf(xv, tv_fp8_e4m3_to_f32(wg_row[idx]), acc_g);
            acc_u = fmaf(xv, tv_fp8_e4m3_to_f32(wu_row[idx]), acc_u);
        }
    }

    float g = tv_warp_sum(acc_g) * Wg_scales[row];
    float u = tv_warp_sum(acc_u) * Wu_scales[row];
    if (lane == 0u) {
        Y[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// --- 16. Blackwell NVFP4 (16-element E2M1 micro-block + E4M3 scale) split-array GEMV ---
// Layout per row (blocks16 = ceil(k / 16)):
//   W_scales[row * blocks16 + b] : uint8_t FP8 E4M3 block scale (already incorporates row scale)
//   W_qs[row * blocks16 + b]     : uint2 (8 bytes = 16 FP4 nibbles: byte j holds elem 2*j in lo, 2*j+1 in hi)
extern "C" __global__ void tv_cuda_gemv_nvfp4_bias(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_scales,
    const uint2* __restrict__ W_qs,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n,
    uint32_t blocks16_per_row,
    uint32_t has_bias,
    uint32_t add_res)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    const uint8_t* sc_row = W_scales + (uint64_t)row * (uint64_t)blocks16_per_row;
    const uint2* qs_row = W_qs + (uint64_t)row * (uint64_t)blocks16_per_row;
    float acc = 0.0f;

    if ((k & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(X);
        for (uint32_t b = lane; b < blocks16_per_row; b += 32u) {
            float sc = tv_fp8_e4m3_to_f32(sc_row[b]);
            uint2 qv = qs_row[b];
            float4 x0 = x4[b * 4u];
            float4 x1 = x4[b * 4u + 1u];
            float4 x2 = x4[b * 4u + 2u];
            float4 x3 = x4[b * 4u + 3u];
            float dot = 0.0f;
            dot = fmaf(tv_fp4_e2m1_to_f32(qv.x & 0x0Fu), x0.x, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> 4u) & 0x0Fu), x0.y, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> 8u) & 0x0Fu), x0.z, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> 12u) & 0x0Fu), x0.w, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> 16u) & 0x0Fu), x1.x, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> 20u) & 0x0Fu), x1.y, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> 24u) & 0x0Fu), x1.z, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> 28u) & 0x0Fu), x1.w, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32(qv.y & 0x0Fu), x2.x, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> 4u) & 0x0Fu), x2.y, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> 8u) & 0x0Fu), x2.z, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> 12u) & 0x0Fu), x2.w, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> 16u) & 0x0Fu), x3.x, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> 20u) & 0x0Fu), x3.y, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> 24u) & 0x0Fu), x3.z, dot);
            dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> 28u) & 0x0Fu), x3.w, dot);
            acc = fmaf(sc, dot, acc);
        }
    } else {
        for (uint32_t b = lane; b < blocks16_per_row; b += 32u) {
            float sc = tv_fp8_e4m3_to_f32(sc_row[b]);
            uint2 qv = qs_row[b];
            uint32_t base = b * 16u;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (base + j < k) dot = fmaf(tv_fp4_e2m1_to_f32((qv.x >> (j * 4u)) & 0x0Fu), X[base + j], dot);
                if (base + 8u + j < k) dot = fmaf(tv_fp4_e2m1_to_f32((qv.y >> (j * 4u)) & 0x0Fu), X[base + 8u + j], dot);
            }
            acc = fmaf(sc, dot, acc);
        }
    }

    float sum = tv_warp_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) sum += Bias[row];
        if (add_res != 0u) sum += Y[row];
        Y[row] = sum;
    }
}

// --- 17. Fused Gate+Up+SwiGLU Blackwell NVFP4 GEMV ---
extern "C" __global__ void tv_cuda_gemv_swiglu_nvfp4(
    const float* __restrict__ X,
    const uint8_t* __restrict__ Wg_scales,
    const uint2* __restrict__ Wg_qs,
    const uint8_t* __restrict__ Wu_scales,
    const uint2* __restrict__ Wu_qs,
    float* __restrict__ Y,
    uint32_t k,
    uint32_t n,
    uint32_t blocks16_per_row)
{
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;

    const uint8_t* scg = Wg_scales + (uint64_t)row * (uint64_t)blocks16_per_row;
    const uint2* qsg = Wg_qs + (uint64_t)row * (uint64_t)blocks16_per_row;
    const uint8_t* scu = Wu_scales + (uint64_t)row * (uint64_t)blocks16_per_row;
    const uint2* qsu = Wu_qs + (uint64_t)row * (uint64_t)blocks16_per_row;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((k & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(X);
        for (uint32_t b = lane; b < blocks16_per_row; b += 32u) {
            float4 x0 = x4[b * 4u];
            float4 x1 = x4[b * 4u + 1u];
            float4 x2 = x4[b * 4u + 2u];
            float4 x3 = x4[b * 4u + 3u];

            uint2 gv = qsg[b];
            float dg = tv_fp8_e4m3_to_f32(scg[b]);
            float dot_g = 0.0f;
            dot_g = fmaf(tv_fp4_e2m1_to_f32(gv.x & 0x0Fu), x0.x, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> 4u) & 0x0Fu), x0.y, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> 8u) & 0x0Fu), x0.z, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> 12u) & 0x0Fu), x0.w, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> 16u) & 0x0Fu), x1.x, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> 20u) & 0x0Fu), x1.y, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> 24u) & 0x0Fu), x1.z, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> 28u) & 0x0Fu), x1.w, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32(gv.y & 0x0Fu), x2.x, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> 4u) & 0x0Fu), x2.y, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> 8u) & 0x0Fu), x2.z, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> 12u) & 0x0Fu), x2.w, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> 16u) & 0x0Fu), x3.x, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> 20u) & 0x0Fu), x3.y, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> 24u) & 0x0Fu), x3.z, dot_g);
            dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> 28u) & 0x0Fu), x3.w, dot_g);
            acc_g = fmaf(dg, dot_g, acc_g);

            uint2 uv = qsu[b];
            float du = tv_fp8_e4m3_to_f32(scu[b]);
            float dot_u = 0.0f;
            dot_u = fmaf(tv_fp4_e2m1_to_f32(uv.x & 0x0Fu), x0.x, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> 4u) & 0x0Fu), x0.y, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> 8u) & 0x0Fu), x0.z, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> 12u) & 0x0Fu), x0.w, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> 16u) & 0x0Fu), x1.x, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> 20u) & 0x0Fu), x1.y, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> 24u) & 0x0Fu), x1.z, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> 28u) & 0x0Fu), x1.w, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32(uv.y & 0x0Fu), x2.x, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> 4u) & 0x0Fu), x2.y, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> 8u) & 0x0Fu), x2.z, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> 12u) & 0x0Fu), x2.w, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> 16u) & 0x0Fu), x3.x, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> 20u) & 0x0Fu), x3.y, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> 24u) & 0x0Fu), x3.z, dot_u);
            dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> 28u) & 0x0Fu), x3.w, dot_u);
            acc_u = fmaf(du, dot_u, acc_u);
        }
    } else {
        for (uint32_t b = lane; b < blocks16_per_row; b += 32u) {
            uint2 gv = qsg[b];
            uint2 uv = qsu[b];
            float dg = tv_fp8_e4m3_to_f32(scg[b]);
            float du = tv_fp8_e4m3_to_f32(scu[b]);
            uint32_t base = b * 16u;
            float dot_g = 0.0f;
            float dot_u = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (base + j < k) {
                    float xv = X[base + j];
                    dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.x >> (j * 4u)) & 0x0Fu), xv, dot_g);
                    dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.x >> (j * 4u)) & 0x0Fu), xv, dot_u);
                }
                if (base + 8u + j < k) {
                    float xv = X[base + 8u + j];
                    dot_g = fmaf(tv_fp4_e2m1_to_f32((gv.y >> (j * 4u)) & 0x0Fu), xv, dot_g);
                    dot_u = fmaf(tv_fp4_e2m1_to_f32((uv.y >> (j * 4u)) & 0x0Fu), xv, dot_u);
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

// --- 18. Multi-Block Split-KV Flash-Decoding Stage 1 (grid = (num_q_heads, num_splits, 1)) ---
// Saturates all 80..170 SMs on V100/A100/4090/H100/5090 for 1K..32K+ context decoding!
// 100% CUDA Graph safe (reads kv_len dynamically from StepState[1] + 1).
extern "C" __global__ void tv_cuda_gqa_splitkv_part1(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ SplitM,
    float* __restrict__ SplitL,
    float* __restrict__ SplitAcc,
    const uint32_t* __restrict__ StepState,
    uint32_t num_q_heads,
    uint32_t gqa_ratio,
    uint32_t head_dim,
    uint32_t kv_dim,
    uint32_t num_splits)
{
    uint32_t qh = blockIdx.x;
    uint32_t s = blockIdx.y;
    if (qh >= num_q_heads || s >= num_splits) return;

    uint32_t slot = qh * num_splits + s;
    uint32_t kv_len = StepState[1] + 1u;
    uint32_t chunk = (kv_len + num_splits - 1u) / num_splits;
    uint32_t t_start = s * chunk;
    uint32_t t_end = t_start + chunk;
    if (t_end > kv_len) t_end = kv_len;

    uint32_t tid = threadIdx.x;
    if (t_start >= t_end) {
        if (tid == 0u) {
            SplitM[slot] = -3.402823466e+38f;
            SplitL[slot] = 0.0f;
        }
        return;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4 * 256];

    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5u;

    uint32_t q_base = qh * head_dim;
    uint32_t kv_head = qh / gqa_ratio;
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
    uint32_t first = 1u;

    for (uint32_t t = t_start + warp_id; t < t_end; t += 4u) {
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
        float alpha = (first != 0u) ? 0.0f : expf(m_w - m_new);
        float beta = expf(score - m_new);
        l_w = l_w * alpha + beta;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            uint32_t d = c * 32u + lane;
            if (d < head_dim) {
                acc_reg[c] = fmaf(beta, tv_f16_to_f32(V_cache[kv_base + d]), acc_reg[c] * alpha);
            }
        }
        m_w = m_new;
        first = 0u;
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
        float m_s = -3.402823466e+38f;
        for (uint32_t g = 0u; g < 4u; ++g) {
            if (sm_l[g] > 0.0f) m_s = fmaxf(m_s, sm_m[g]);
        }
        float l_s = 0.0f;
        float merged[8];
        for (uint32_t c = 0u; c < num_chunks; ++c) merged[c] = 0.0f;
        for (uint32_t g = 0u; g < 4u; ++g) {
            if (sm_l[g] > 0.0f) {
                float wg = expf(sm_m[g] - m_s);
                l_s += sm_l[g] * wg;
                for (uint32_t c = 0u; c < num_chunks; ++c) {
                    uint32_t d = c * 32u + lane;
                    if (d < head_dim) {
                        merged[c] = fmaf(wg, sm_acc[g * 256u + d], merged[c]);
                    }
                }
            }
        }
        if (lane == 0u) {
            SplitM[slot] = m_s;
            SplitL[slot] = l_s;
        }
        uint64_t out_base = (uint64_t)slot * (uint64_t)head_dim;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            uint32_t d = c * 32u + lane;
            if (d < head_dim) {
                SplitAcc[out_base + d] = merged[c];
            }
        }
    }
}

// --- 19. Multi-Block Split-KV Flash-Decoding Stage 2 Reduction (grid = (num_q_heads, 1, 1)) ---
// Zero __syncthreads(), zero shared memory: each thread `d < head_dim` reduces all `num_splits` splits.
extern "C" __global__ void tv_cuda_gqa_splitkv_reduce(
    const float* __restrict__ SplitM,
    const float* __restrict__ SplitL,
    const float* __restrict__ SplitAcc,
    float* __restrict__ Out,
    uint32_t num_q_heads,
    uint32_t head_dim,
    uint32_t num_splits)
{
    uint32_t qh = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (qh >= num_q_heads || d >= head_dim) return;

    uint32_t base_slot = qh * num_splits;
    float m_global = -3.402823466e+38f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (SplitL[base_slot + s] > 0.0f) {
            m_global = fmaxf(m_global, SplitM[base_slot + s]);
        }
    }
    float l_total = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float ls = SplitL[base_slot + s];
        if (ls > 0.0f) {
            float ws = expf(SplitM[base_slot + s] - m_global);
            l_total += ls * ws;
            acc = fmaf(ws, SplitAcc[(uint64_t)(base_slot + s) * (uint64_t)head_dim + d], acc);
        }
    }
    float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    Out[(uint64_t)qh * (uint64_t)head_dim + d] = acc * inv_l;
}
"#;
