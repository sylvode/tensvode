//! Header-free SM70-SM121 CUDA C++ kernels for full GPU-resident dense GQA inference
//! (`Gemma 4 E2B/E4B`, `Gemma 3 / TranslateGemma`, `Qwen3-4B/8B`, `HY-MT1.5-1.8B/7B`).
//!
//! Zero header-include directives; compiles cleanly via dynamic `libnvrtc.so` or `nvcc --ptx`
//! from Volta SM70 through Blackwell SM121.

/// Ordered manifest of all 16 `extern "C" __global__` entry points in `CUDA_GEMMA4_RESIDENT_SOURCE`.
pub const CUDA_GEMMA4_KERNEL_NAMES: [&str; 16] = [
    "tv_g4c_embed",
    "tv_g4c_gemv",
    "tv_g4c_ffn_act_gemv",
    "tv_g4c_gemm_m",
    "tv_g4c_ffn_act_mul",
    "tv_g4c_rmsnorm",
    "tv_g4c_res_add_scale",
    "tv_g4c_ple_norm_add",
    "tv_g4c_geglu_mul_ple",
    "tv_g4c_qkv_norm_rope_kv_store",
    "tv_g4c_attn_decode",
    "tv_g4c_attn_splitkv_s1",
    "tv_g4c_attn_splitkv_reduce",
    "tv_g4c_softcap",
    "tv_g4c_argmax_stage1",
    "tv_g4c_argmax_stage2",
];

pub(crate) const FN_EMBED: usize = 0;
pub(crate) const FN_GEMV: usize = 1;
pub(crate) const FN_FFN_ACT_GEMV: usize = 2;
pub(crate) const FN_GEMM_M: usize = 3;
pub(crate) const FN_FFN_ACT_MUL: usize = 4;
pub(crate) const FN_RMSNORM: usize = 5;
pub(crate) const FN_RES_ADD_SCALE: usize = 6;
pub(crate) const FN_PLE_NORM_ADD: usize = 7;
pub(crate) const FN_GEGLU_MUL_PLE: usize = 8;
pub(crate) const FN_QKV_ROPE_KV: usize = 9;
pub(crate) const FN_ATTN_DECODE: usize = 10;
pub(crate) const FN_SPLITKV_S1: usize = 11;
pub(crate) const FN_SPLITKV_RED: usize = 12;
pub(crate) const FN_SOFTCAP: usize = 13;
pub(crate) const FN_ARGMAX1: usize = 14;
pub(crate) const FN_ARGMAX2: usize = 15;

/// Complete header-free CUDA C++ source for `CudaResidentGemma4Session`.
pub const CUDA_GEMMA4_RESIDENT_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long g4c_u64;
typedef long long g4c_i64;

__device__ __forceinline__ float g4c_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t g4c_f32_to_f16(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float g4c_read_f16_le(const uint8_t* p) {
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
    return g4c_f16_to_f32(h);
}

__device__ __forceinline__ float g4c_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float g4c_gelu_tanh(float x) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float COEFF = 0.044715f;
    float c = fminf(fmaxf(x, -15.0f), 15.0f);
    float inner = SQRT_2_OVER_PI * (c + COEFF * c * c * c);
    float t = tanhf(fminf(fmaxf(inner, -15.0f), 15.0f));
    return 0.5f * x * (1.0f + t);
}

__device__ __forceinline__ float g4c_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float g4c_ffn_act(float x, uint32_t use_swiglu) {
    return (use_swiglu != 0u) ? g4c_silu(x) : g4c_gelu_tanh(x);
}

__device__ __forceinline__ void g4c_get_scale_min_k4(
    uint32_t j,
    const uint8_t* q,
    uint8_t* sc,
    uint8_t* mn)
{
    if (j < 4u) {
        *sc = q[j] & 63u;
        *mn = q[j + 4u] & 63u;
    } else {
        *sc = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6u) << 4u);
        *mn = (q[j + 4u] >> 4u)   | ((q[j]      >> 6u) << 4u);
    }
}

// High-precision 1M-context-safe RoPE sin/cos via FP64 modulo-2pi reduction before sinf/cosf.
__device__ __forceinline__ void g4c_rope_sincos(
    uint32_t pos,
    float inv_freq,
    float* sn_out,
    float* cs_out)
{
    double angle = (double)pos * (double)inv_freq;
    g4c_i64 turns = (g4c_i64)(angle * 0.15915494309189533576888376337251);
    float reduced = (float)(angle - (double)turns * 6.283185307179586476925286766559);
    *sn_out = sinf(reduced);
    *cs_out = cosf(reduced);
}

// -----------------------------------------------------------------------------
// 1) M=1 Quantized Row Dot-Product Primitives (32-lane warp cooperative)
//    GGML types: F32=0, F16=1, Q4_0=2, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14
// -----------------------------------------------------------------------------

__device__ __forceinline__ float g4c_dot_f32(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t in_dim,
    uint32_t lane)
{
    const float* wf = reinterpret_cast<const float*>(row_ptr);
    float acc = 0.0f;
    if ((in_dim & 3u) == 0u) {
        uint32_t k4 = in_dim >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const float4* w4 = reinterpret_cast<const float4*>(wf);
        float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            s4.x = fmaf(wv.x, xv.x, s4.x);
            s4.y = fmaf(wv.y, xv.y, s4.y);
            s4.z = fmaf(wv.z, xv.z, s4.z);
            s4.w = fmaf(wv.w, xv.w, s4.w);
        }
        acc = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            acc = fmaf(wf[i], X[i], acc);
        }
    }
    return g4c_warp_sum(acc);
}

__device__ __forceinline__ float g4c_dot_f16(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t in_dim,
    uint32_t lane)
{
    const uint16_t* wh = reinterpret_cast<const uint16_t*>(row_ptr);
    float acc = 0.0f;
    if ((in_dim & 3u) == 0u) {
        uint32_t k4 = in_dim >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(X);
        const uint2* w4 = reinterpret_cast<const uint2*>(wh);
        float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = lane; i < k4; i += 32u) {
            float4 xv = x4[i];
            uint2 pk = w4[i];
            s4.x = fmaf(g4c_f16_to_f32((uint16_t)(pk.x & 0xFFFFu)), xv.x, s4.x);
            s4.y = fmaf(g4c_f16_to_f32((uint16_t)(pk.x >> 16u)),    xv.y, s4.y);
            s4.z = fmaf(g4c_f16_to_f32((uint16_t)(pk.y & 0xFFFFu)), xv.z, s4.z);
            s4.w = fmaf(g4c_f16_to_f32((uint16_t)(pk.y >> 16u)),    xv.w, s4.w);
        }
        acc = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            acc = fmaf(g4c_f16_to_f32(wh[i]), X[i], acc);
        }
    }
    return g4c_warp_sum(acc);
}

__device__ __forceinline__ float g4c_dot_q4_0(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub_q = lane & 3u;
    uint32_t q_off = 2u + (sub_q << 2u);
    uint32_t x_off = sub_q << 2u;
    float acc = 0.0f;
    if (in_dim == blocks * 32u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 18ULL;
            float d = g4c_read_f16_le(blk);
            uint8_t q0 = blk[q_off + 0u];
            uint8_t q1 = blk[q_off + 1u];
            uint8_t q2 = blk[q_off + 2u];
            uint8_t q3 = blk[q_off + 3u];
            uint32_t kb = b * 32u + x_off;
            float4 xl = *reinterpret_cast<const float4*>(X + kb);
            float4 xh = *reinterpret_cast<const float4*>(X + kb + 16u);
            float s = fmaf((float)((int)(q0 & 0x0Fu) - 8), xl.x,
                      fmaf((float)((int)(q1 & 0x0Fu) - 8), xl.y,
                      fmaf((float)((int)(q2 & 0x0Fu) - 8), xl.z,
                      fmaf((float)((int)(q3 & 0x0Fu) - 8), xl.w,
                      fmaf((float)((int)(q0 >> 4u)   - 8), xh.x,
                      fmaf((float)((int)(q1 >> 4u)   - 8), xh.y,
                      fmaf((float)((int)(q2 >> 4u)   - 8), xh.z,
                           (float)((int)(q3 >> 4u)   - 8) * xh.w)))))));
            acc = fmaf(d, s, acc);
        }
    } else {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 18ULL;
            float d = g4c_read_f16_le(blk);
            uint32_t kb = b * 32u + x_off;
            float s = 0.0f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t by = blk[q_off + j];
                uint32_t lo = kb + j;
                uint32_t hi = lo + 16u;
                if (lo < in_dim) s = fmaf((float)((int)(by & 0x0Fu) - 8), X[lo], s);
                if (hi < in_dim) s = fmaf((float)((int)(by >> 4u)   - 8), X[hi], s);
            }
            acc = fmaf(d, s, acc);
        }
    }
    return g4c_warp_sum(acc);
}

__device__ __forceinline__ float g4c_dot_q8_0(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t blk_in_warp = lane >> 2u;
    uint32_t sub = lane & 3u;
    uint32_t q_off = 2u + (sub << 3u);
    uint32_t x_off = sub << 3u;
    float acc = 0.0f;
    if (in_dim == blocks * 32u) {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 34ULL;
            float d = g4c_read_f16_le(blk);
            const float4* xp = reinterpret_cast<const float4*>(X + (b * 32u + x_off));
            float4 x0 = xp[0];
            float4 x1 = xp[1];
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            float s = fmaf((float)qp[0], x0.x,
                      fmaf((float)qp[1], x0.y,
                      fmaf((float)qp[2], x0.z,
                      fmaf((float)qp[3], x0.w,
                      fmaf((float)qp[4], x1.x,
                      fmaf((float)qp[5], x1.y,
                      fmaf((float)qp[6], x1.z,
                           (float)qp[7] * x1.w)))))));
            acc = fmaf(d, s, acc);
        }
    } else {
        for (uint32_t b = blk_in_warp; b < blocks; b += 8u) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 34ULL;
            float d = g4c_read_f16_le(blk);
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            uint32_t kb = b * 32u + x_off;
            float s = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (kb + j < in_dim) s = fmaf((float)qp[j], X[kb + j], s);
            }
            acc = fmaf(d, s, acc);
        }
    }
    return g4c_warp_sum(acc);
}

__device__ __forceinline__ float g4c_dot_q4_k(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    float acc = 0.0f;
    if ((in_dim & 255u) == 0u) {
        uint32_t chunk = lane >> 3u;
        uint32_t sub = lane & 7u;
        uint32_t sub_off = sub * 4u;
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 144ULL;
            float d = g4c_read_f16_le(blk);
            float dmin = g4c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            g4c_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
            g4c_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 16u);
            uint32_t q4 = qs32[lane];
            uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
            float4 xl = *reinterpret_cast<const float4*>(X + idx_lo);
            float4 xh = *reinterpret_cast<const float4*>(X + idx_lo + 32u);
            float slo = fmaf((float)((q4 >> 0u)  & 0x0Fu), xl.x,
                        fmaf((float)((q4 >> 8u)  & 0x0Fu), xl.y,
                        fmaf((float)((q4 >> 16u) & 0x0Fu), xl.z,
                             (float)((q4 >> 24u) & 0x0Fu) * xl.w)));
            float shi = fmaf((float)((q4 >> 4u)  & 0x0Fu), xh.x,
                        fmaf((float)((q4 >> 12u) & 0x0Fu), xh.y,
                        fmaf((float)((q4 >> 20u) & 0x0Fu), xh.z,
                             (float)((q4 >> 28u) & 0x0Fu) * xh.w)));
            float sum_xl = (xl.x + xl.y) + (xl.z + xl.w);
            float sum_xh = (xh.x + xh.y) + (xh.z + xh.w);
            acc = fmaf(d1, slo, fmaf(-min1, sum_xl, acc));
            acc = fmaf(d2, shi, fmaf(-min2, sum_xh, acc));
        }
    } else {
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 144ULL;
            float d = g4c_read_f16_le(blk);
            float dmin = g4c_read_f16_le(blk + 2u);
            const uint8_t* qs = blk + 16u;
            uint32_t kb = b * 256u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint8_t sc0, m0, sc1, m1;
                g4c_get_scale_min_k4(c * 2u, blk + 4u, &sc0, &m0);
                g4c_get_scale_min_k4(c * 2u + 1u, blk + 4u, &sc1, &m1);
                uint8_t q = qs[c * 32u + lane];
                uint32_t il = kb + c * 64u + lane;
                uint32_t ih = il + 32u;
                if (il < in_dim) acc = fmaf(fmaf(d * (float)sc0, (float)(q & 0x0Fu), -(dmin * (float)m0)), X[il], acc);
                if (ih < in_dim) acc = fmaf(fmaf(d * (float)sc1, (float)(q >> 4u),   -(dmin * (float)m1)), X[ih], acc);
            }
        }
    }
    return g4c_warp_sum(acc);
}

__device__ __forceinline__ float g4c_dot_q5_k(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    float acc = 0.0f;
    if ((in_dim & 255u) == 0u) {
        uint32_t chunk = lane >> 3u;
        uint32_t sub = lane & 7u;
        uint32_t sub_off = sub * 4u;
        uint32_t sh_lo = chunk * 2u;
        uint32_t sh_hi = sh_lo + 1u;
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 176ULL;
            float d = g4c_read_f16_le(blk);
            float dmin = g4c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            g4c_get_scale_min_k4(sh_lo, blk + 4u, &sc0, &m0);
            g4c_get_scale_min_k4(sh_hi, blk + 4u, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk + 16u);
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 48u);
            uint32_t qh4 = qh32[sub];
            uint32_t q4 = qs32[lane];
            uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
            float4 xl = *reinterpret_cast<const float4*>(X + idx_lo);
            float4 xh = *reinterpret_cast<const float4*>(X + idx_lo + 32u);
            float slo = fmaf((float)(((q4 >> 0u)  & 0x0Fu) | (((qh4 >> (sh_lo + 0u))  & 1u) << 4u)), xl.x,
                        fmaf((float)(((q4 >> 8u)  & 0x0Fu) | (((qh4 >> (sh_lo + 8u))  & 1u) << 4u)), xl.y,
                        fmaf((float)(((q4 >> 16u) & 0x0Fu) | (((qh4 >> (sh_lo + 16u)) & 1u) << 4u)), xl.z,
                             (float)(((q4 >> 24u) & 0x0Fu) | (((qh4 >> (sh_lo + 24u)) & 1u) << 4u)) * xl.w)));
            float shi = fmaf((float)(((q4 >> 4u)  & 0x0Fu) | (((qh4 >> (sh_hi + 0u))  & 1u) << 4u)), xh.x,
                        fmaf((float)(((q4 >> 12u) & 0x0Fu) | (((qh4 >> (sh_hi + 8u))  & 1u) << 4u)), xh.y,
                        fmaf((float)(((q4 >> 20u) & 0x0Fu) | (((qh4 >> (sh_hi + 16u)) & 1u) << 4u)), xh.z,
                             (float)(((q4 >> 28u) & 0x0Fu) | (((qh4 >> (sh_hi + 24u)) & 1u) << 4u)) * xh.w)));
            float sum_xl = (xl.x + xl.y) + (xl.z + xl.w);
            float sum_xh = (xh.x + xh.y) + (xh.z + xh.w);
            acc = fmaf(d1, slo, fmaf(-min1, sum_xl, acc));
            acc = fmaf(d2, shi, fmaf(-min2, sum_xh, acc));
        }
    } else {
        for (uint32_t b = 0u; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 176ULL;
            float d = g4c_read_f16_le(blk);
            float dmin = g4c_read_f16_le(blk + 2u);
            uint8_t qh_b = blk[16u + lane];
            const uint8_t* qs = blk + 48u;
            uint32_t kb = b * 256u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint8_t sc0, m0, sc1, m1;
                g4c_get_scale_min_k4(c * 2u, blk + 4u, &sc0, &m0);
                g4c_get_scale_min_k4(c * 2u + 1u, blk + 4u, &sc1, &m1);
                uint8_t q = qs[c * 32u + lane];
                uint32_t u1 = 1u << (c * 2u), u2 = u1 << 1u;
                float ql = (float)((q & 0x0Fu) + (((qh_b & u1) != 0u) ? 16u : 0u));
                float qh = (float)((q >> 4u)   + (((qh_b & u2) != 0u) ? 16u : 0u));
                uint32_t il = kb + c * 64u + lane;
                uint32_t ih = il + 32u;
                if (il < in_dim) acc = fmaf(fmaf(d * (float)sc0, ql, -(dmin * (float)m0)), X[il], acc);
                if (ih < in_dim) acc = fmaf(fmaf(d * (float)sc1, qh, -(dmin * (float)m1)), X[ih], acc);
            }
        }
    }
    return g4c_warp_sum(acc);
}

__device__ __forceinline__ float g4c_dot_q6_k(
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    uint32_t is = lane >> 4u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + (g4c_u64)b * 210ULL;
        const uint8_t* ql_all = blk;
        const uint8_t* qh_all = blk + 128u;
        const uint8_t* sc_all = blk + 192u;
        float d = g4c_read_f16_le(blk + 208u);
        uint32_t kb = b * 256u;
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint8_t* ql = ql_all + h * 64u;
            const uint8_t* qh = qh_all + h * 32u;
            const uint8_t* sc = sc_all + h * 8u;
            uint32_t hb = kb + h * 128u;
            uint8_t qll = ql[lane], qlh = ql[lane + 32u], qhb = qh[lane];
            int q1 = (int)((qll & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32;
            int q2 = (int)((qlh & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
            int q3 = (int)((qll >> 4u)   | (((qhb >> 4u) & 3u) << 4u)) - 32;
            int q4 = (int)((qlh >> 4u)   | (((qhb >> 6u) & 3u) << 4u)) - 32;
            float s0 = (float)((int8_t)sc[is + 0u]);
            float s2 = (float)((int8_t)sc[is + 2u]);
            float s4 = (float)((int8_t)sc[is + 4u]);
            float s6 = (float)((int8_t)sc[is + 6u]);
            uint32_t i0 = hb + lane;
            float sub = 0.0f;
            if (i0 < in_dim)       sub = fmaf(s0 * (float)q1, X[i0], sub);
            if (i0 + 32u < in_dim) sub = fmaf(s2 * (float)q2, X[i0 + 32u], sub);
            if (i0 + 64u < in_dim) sub = fmaf(s4 * (float)q3, X[i0 + 64u], sub);
            if (i0 + 96u < in_dim) sub = fmaf(s6 * (float)q4, X[i0 + 96u], sub);
            acc = fmaf(d, sub, acc);
        }
    }
    return g4c_warp_sum(acc);
}

__device__ __forceinline__ float g4c_dispatch_dot(
    uint32_t ggml_type,
    const float* __restrict__ X,
    const uint8_t* __restrict__ row_ptr,
    uint32_t blocks,
    uint32_t in_dim,
    uint32_t lane)
{
    switch (ggml_type) {
        case 0u:  return g4c_dot_f32(X, row_ptr, in_dim, lane);
        case 1u:  return g4c_dot_f16(X, row_ptr, in_dim, lane);
        case 2u:  return g4c_dot_q4_0(X, row_ptr, blocks, in_dim, lane);
        case 8u:  return g4c_dot_q8_0(X, row_ptr, blocks, in_dim, lane);
        case 12u: return g4c_dot_q4_k(X, row_ptr, blocks, in_dim, lane);
        case 13u: return g4c_dot_q5_k(X, row_ptr, blocks, in_dim, lane);
        case 14u: return g4c_dot_q6_k(X, row_ptr, blocks, in_dim, lane);
        default:  return 0.0f;
    }
}

// -----------------------------------------------------------------------------
// 2) M=1 Fast GEMV, Fused FFN Gate+Up+Act GEMV, and Batched M<=8 GEMM
// -----------------------------------------------------------------------------

// 4-warp-per-block quantized GEMV. Grid: (ceil(out_dim/4), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_g4c_gemv(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes)
{
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= out_dim) return;
    float sum = g4c_dispatch_dot(
        ggml_type, X, W + (g4c_u64)row * (g4c_u64)row_bytes,
        blocks_per_row, in_dim, threadIdx.x);
    if (threadIdx.x == 0u) Out[row] = sum;
}

// M=1 Fused FFN Gate + Up + GeGLU/SwiGLU supporting mixed gate/up quant types.
// Grid: (ceil(out_dim/4), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_g4c_ffn_act_gemv(
    const float* __restrict__ X,
    const uint8_t* __restrict__ GateW,
    const uint8_t* __restrict__ UpW,
    float* __restrict__ Out,
    uint32_t gate_type,
    uint32_t gate_blocks,
    uint32_t gate_row_bytes,
    uint32_t up_type,
    uint32_t up_blocks,
    uint32_t up_row_bytes,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t use_swiglu)
{
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= out_dim) return;
    float g = g4c_dispatch_dot(
        gate_type, X, GateW + (g4c_u64)row * (g4c_u64)gate_row_bytes,
        gate_blocks, in_dim, threadIdx.x);
    float u = g4c_dispatch_dot(
        up_type, X, UpW + (g4c_u64)row * (g4c_u64)up_row_bytes,
        up_blocks, in_dim, threadIdx.x);
    if (threadIdx.x == 0u) {
        Out[row] = g4c_ffn_act(g, use_swiglu) * u;
    }
}

// Multi-token batched quantized GEMM (1 <= m_tokens <= 8; reads each weight row ONCE per chunk!).
// Grid: (ceil(out_dim/4), 1, 1), Block: (32, 4, 1).
extern "C" __global__ void tv_g4c_gemm_m(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t blocks_per_row,
    uint32_t row_bytes,
    uint32_t m_tokens)
{
    uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= out_dim) return;
    uint32_t lane = threadIdx.x;
    uint32_t m_tok = (m_tokens < 8u) ? m_tokens : 8u;
    const uint8_t* row_ptr = W + (g4c_u64)row * (g4c_u64)row_bytes;
    g4c_u64 in_stride = (g4c_u64)in_dim;
    g4c_u64 out_stride = (g4c_u64)out_dim;

    float acc[8];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    if (ggml_type == 2u && in_dim == blocks_per_row * 32u) {
        uint32_t blk_in_warp = lane >> 2u;
        uint32_t sub_q = lane & 3u;
        uint32_t q_off = 2u + (sub_q << 2u);
        uint32_t x_off = sub_q << 2u;
        for (uint32_t b = blk_in_warp; b < blocks_per_row; b += 8u) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 18ULL;
            float d = g4c_read_f16_le(blk);
            uint8_t q0 = blk[q_off + 0u];
            uint8_t q1 = blk[q_off + 1u];
            uint8_t q2 = blk[q_off + 2u];
            uint8_t q3 = blk[q_off + 3u];
            float wl0 = d * (float)((int)(q0 & 0x0Fu) - 8);
            float wl1 = d * (float)((int)(q1 & 0x0Fu) - 8);
            float wl2 = d * (float)((int)(q2 & 0x0Fu) - 8);
            float wl3 = d * (float)((int)(q3 & 0x0Fu) - 8);
            float wh0 = d * (float)((int)(q0 >> 4u)   - 8);
            float wh1 = d * (float)((int)(q1 >> 4u)   - 8);
            float wh2 = d * (float)((int)(q2 >> 4u)   - 8);
            float wh3 = d * (float)((int)(q3 >> 4u)   - 8);
            uint32_t kb = b * 32u + x_off;
            for (uint32_t m = 0u; m < m_tok; ++m) {
                const float* xm = X + (g4c_u64)m * in_stride + kb;
                float4 xl = *reinterpret_cast<const float4*>(xm);
                float4 xh = *reinterpret_cast<const float4*>(xm + 16u);
                acc[m] = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, fmaf(wl3, xl.w,
                         fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc[m]))))))));
            }
        }
    } else if (ggml_type == 8u && in_dim == blocks_per_row * 32u) {
        uint32_t blk_in_warp = lane >> 2u;
        uint32_t sub = lane & 3u;
        uint32_t q_off = 2u + (sub << 3u);
        uint32_t x_off = sub << 3u;
        for (uint32_t b = blk_in_warp; b < blocks_per_row; b += 8u) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 34ULL;
            float d = g4c_read_f16_le(blk);
            const int8_t* qp = reinterpret_cast<const int8_t*>(blk + q_off);
            float w0 = d * (float)qp[0], w1 = d * (float)qp[1];
            float w2 = d * (float)qp[2], w3 = d * (float)qp[3];
            float w4 = d * (float)qp[4], w5 = d * (float)qp[5];
            float w6 = d * (float)qp[6], w7 = d * (float)qp[7];
            uint32_t kb = b * 32u + x_off;
            for (uint32_t m = 0u; m < m_tok; ++m) {
                const float4* xp = reinterpret_cast<const float4*>(X + (g4c_u64)m * in_stride + kb);
                float4 x0 = xp[0], x1 = xp[1];
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                         fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))))))));
            }
        }
    } else if (ggml_type == 12u && (in_dim & 255u) == 0u) {
        uint32_t chunk = lane >> 3u;
        uint32_t sub = lane & 7u;
        uint32_t sub_off = sub * 4u;
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 144ULL;
            float d = g4c_read_f16_le(blk);
            float dmin = g4c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            g4c_get_scale_min_k4(chunk * 2u, blk + 4u, &sc0, &m0);
            g4c_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk + 16u);
            uint32_t q4 = qs32[lane];
            float wl0 = fmaf(d1, (float)((q4 >> 0u)  & 0x0Fu), -min1);
            float wl1 = fmaf(d1, (float)((q4 >> 8u)  & 0x0Fu), -min1);
            float wl2 = fmaf(d1, (float)((q4 >> 16u) & 0x0Fu), -min1);
            float wl3 = fmaf(d1, (float)((q4 >> 24u) & 0x0Fu), -min1);
            float wh0 = fmaf(d2, (float)((q4 >> 4u)  & 0x0Fu), -min2);
            float wh1 = fmaf(d2, (float)((q4 >> 12u) & 0x0Fu), -min2);
            float wh2 = fmaf(d2, (float)((q4 >> 20u) & 0x0Fu), -min2);
            float wh3 = fmaf(d2, (float)((q4 >> 28u) & 0x0Fu), -min2);
            uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
            for (uint32_t m = 0u; m < m_tok; ++m) {
                const float* xm = X + (g4c_u64)m * in_stride + idx_lo;
                float4 xl = *reinterpret_cast<const float4*>(xm);
                float4 xh = *reinterpret_cast<const float4*>(xm + 32u);
                acc[m] = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, fmaf(wl3, xl.w,
                         fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc[m]))))))));
            }
        }
    } else if (ggml_type == 13u && (in_dim & 255u) == 0u) {
        uint32_t chunk = lane >> 3u;
        uint32_t sub = lane & 7u;
        uint32_t sub_off = sub * 4u;
        uint32_t sh_lo = chunk * 2u;
        uint32_t sh_hi = sh_lo + 1u;
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 176ULL;
            float d = g4c_read_f16_le(blk);
            float dmin = g4c_read_f16_le(blk + 2u);
            uint8_t sc0, m0, sc1, m1;
            g4c_get_scale_min_k4(sh_lo, blk + 4u, &sc0, &m0);
            g4c_get_scale_min_k4(sh_hi, blk + 4u, &sc1, &m1);
            float d1 = d * (float)sc0, min1 = dmin * (float)m0;
            float d2 = d * (float)sc1, min2 = dmin * (float)m1;
            uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 16u)[sub];
            uint32_t q4 = reinterpret_cast<const uint32_t*>(blk + 48u)[lane];
            float wl0 = fmaf(d1, (float)(((q4 >> 0u)  & 0x0Fu) | (((qh4 >> (sh_lo + 0u))  & 1u) << 4u)), -min1);
            float wl1 = fmaf(d1, (float)(((q4 >> 8u)  & 0x0Fu) | (((qh4 >> (sh_lo + 8u))  & 1u) << 4u)), -min1);
            float wl2 = fmaf(d1, (float)(((q4 >> 16u) & 0x0Fu) | (((qh4 >> (sh_lo + 16u)) & 1u) << 4u)), -min1);
            float wl3 = fmaf(d1, (float)(((q4 >> 24u) & 0x0Fu) | (((qh4 >> (sh_lo + 24u)) & 1u) << 4u)), -min1);
            float wh0 = fmaf(d2, (float)(((q4 >> 4u)  & 0x0Fu) | (((qh4 >> (sh_hi + 0u))  & 1u) << 4u)), -min2);
            float wh1 = fmaf(d2, (float)(((q4 >> 12u) & 0x0Fu) | (((qh4 >> (sh_hi + 8u))  & 1u) << 4u)), -min2);
            float wh2 = fmaf(d2, (float)(((q4 >> 20u) & 0x0Fu) | (((qh4 >> (sh_hi + 16u)) & 1u) << 4u)), -min2);
            float wh3 = fmaf(d2, (float)(((q4 >> 28u) & 0x0Fu) | (((qh4 >> (sh_hi + 24u)) & 1u) << 4u)), -min2);
            uint32_t idx_lo = b * 256u + chunk * 64u + sub_off;
            for (uint32_t m = 0u; m < m_tok; ++m) {
                const float* xm = X + (g4c_u64)m * in_stride + idx_lo;
                float4 xl = *reinterpret_cast<const float4*>(xm);
                float4 xh = *reinterpret_cast<const float4*>(xm + 32u);
                acc[m] = fmaf(wl0, xl.x, fmaf(wl1, xl.y, fmaf(wl2, xl.z, fmaf(wl3, xl.w,
                         fmaf(wh0, xh.x, fmaf(wh1, xh.y, fmaf(wh2, xh.z, fmaf(wh3, xh.w, acc[m]))))))));
            }
        }
    } else if (ggml_type == 14u) {
        uint32_t is = lane >> 4u;
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + (g4c_u64)b * 210ULL;
            const uint8_t* ql_all = blk;
            const uint8_t* qh_all = blk + 128u;
            const uint8_t* sc_all = blk + 192u;
            float d = g4c_read_f16_le(blk + 208u);
            uint32_t kb = b * 256u;
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint8_t* ql = ql_all + h * 64u;
                const uint8_t* qh = qh_all + h * 32u;
                const uint8_t* sc = sc_all + h * 8u;
                uint32_t hb = kb + h * 128u;
                uint8_t qll = ql[lane], qlh = ql[lane + 32u], qhb = qh[lane];
                float w0 = d * (float)((int8_t)sc[is + 0u]) * (float)((int)((qll & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32);
                float w1 = d * (float)((int8_t)sc[is + 2u]) * (float)((int)((qlh & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32);
                float w2 = d * (float)((int8_t)sc[is + 4u]) * (float)((int)((qll >> 4u)   | (((qhb >> 4u) & 3u) << 4u)) - 32);
                float w3 = d * (float)((int8_t)sc[is + 6u]) * (float)((int)((qlh >> 4u)   | (((qhb >> 6u) & 3u) << 4u)) - 32);
                uint32_t i0 = hb + lane;
                if (i0 + 96u < in_dim) {
                    for (uint32_t m = 0u; m < m_tok; ++m) {
                        const float* xm = X + (g4c_u64)m * in_stride;
                        acc[m] = fmaf(w0, xm[i0], fmaf(w1, xm[i0 + 32u], fmaf(w2, xm[i0 + 64u], fmaf(w3, xm[i0 + 96u], acc[m]))));
                    }
                } else {
                    for (uint32_t m = 0u; m < m_tok; ++m) {
                        const float* xm = X + (g4c_u64)m * in_stride;
                        if (i0 < in_dim)       acc[m] = fmaf(w0, xm[i0], acc[m]);
                        if (i0 + 32u < in_dim) acc[m] = fmaf(w1, xm[i0 + 32u], acc[m]);
                        if (i0 + 64u < in_dim) acc[m] = fmaf(w2, xm[i0 + 64u], acc[m]);
                        if (i0 + 96u < in_dim) acc[m] = fmaf(w3, xm[i0 + 96u], acc[m]);
                    }
                }
            }
        }
    } else if (ggml_type == 1u && (in_dim & 3u) == 0u) {
        uint32_t k4 = in_dim >> 2u;
        const uint2* w4 = reinterpret_cast<const uint2*>(row_ptr);
        for (uint32_t i = lane; i < k4; i += 32u) {
            uint2 pk = w4[i];
            float w0 = g4c_f16_to_f32((uint16_t)(pk.x & 0xFFFFu));
            float w1 = g4c_f16_to_f32((uint16_t)(pk.x >> 16u));
            float w2 = g4c_f16_to_f32((uint16_t)(pk.y & 0xFFFFu));
            float w3 = g4c_f16_to_f32((uint16_t)(pk.y >> 16u));
            for (uint32_t m = 0u; m < m_tok; ++m) {
                float4 xv = reinterpret_cast<const float4*>(X + (g4c_u64)m * in_stride)[i];
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
            }
        }
    } else if (ggml_type == 0u && (in_dim & 3u) == 0u) {
        uint32_t k4 = in_dim >> 2u;
        const float4* w4 = reinterpret_cast<const float4*>(row_ptr);
        for (uint32_t i = lane; i < k4; i += 32u) {
            float4 wv = w4[i];
            for (uint32_t m = 0u; m < m_tok; ++m) {
                float4 xv = reinterpret_cast<const float4*>(X + (g4c_u64)m * in_stride)[i];
                acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
        }
    } else {
        for (uint32_t m = 0u; m < m_tok; ++m) {
            float s = g4c_dispatch_dot(
                ggml_type, X + (g4c_u64)m * in_stride, row_ptr, blocks_per_row, in_dim, lane);
            if (lane == 0u) Out[(g4c_u64)m * out_stride + row] = s;
        }
        return;
    }

    for (uint32_t m = 0u; m < m_tok; ++m) {
        float s = g4c_warp_sum(acc[m]);
        if (lane == 0u) Out[(g4c_u64)m * out_stride + row] = s;
    }
}

// Elementwise FFN activation for batched M > 1: Gate[i] = act(Gate[i], use_swiglu) * Up[i].
extern "C" __global__ void tv_g4c_ffn_act_mul(
    float* __restrict__ Gate,
    const float* __restrict__ Up,
    uint32_t count,
    uint32_t use_swiglu)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) {
        Gate[gid] = g4c_ffn_act(Gate[gid], use_swiglu) * Up[gid];
    }
}

// -----------------------------------------------------------------------------
// 3) GPU Token Embedding Lookup (dequantizes resident token_embd * embed_scale)
//    Grid: (ceil(hidden_dim/256), m_tokens, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------

extern "C" __global__ void tv_g4c_embed(
    const uint8_t* __restrict__ Table,
    const uint32_t* __restrict__ TokenIds,
    float* __restrict__ Out,
    uint32_t ggml_type,
    uint32_t hidden_dim,
    uint32_t row_bytes,
    uint32_t m_tokens,
    float embed_scale)
{
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (d >= hidden_dim || m >= m_tokens) return;

    const uint8_t* rptr = Table + (g4c_u64)TokenIds[m] * (g4c_u64)row_bytes;
    float val = 0.0f;
    if (ggml_type == 0u) {
        val = reinterpret_cast<const float*>(rptr)[d];
    } else if (ggml_type == 1u) {
        val = g4c_f16_to_f32(reinterpret_cast<const uint16_t*>(rptr)[d]);
    } else if (ggml_type == 2u) {
        uint32_t b = d >> 5u;
        uint32_t r = d & 31u;
        const uint8_t* blk = rptr + (g4c_u64)b * 18ULL;
        float sc = g4c_read_f16_le(blk);
        uint8_t by = blk[2u + (r & 15u)];
        int q = (r < 16u) ? ((int)(by & 0x0Fu) - 8) : ((int)(by >> 4u) - 8);
        val = sc * (float)q;
    } else if (ggml_type == 8u) {
        uint32_t b = d >> 5u;
        uint32_t r = d & 31u;
        const uint8_t* blk = rptr + (g4c_u64)b * 34ULL;
        val = g4c_read_f16_le(blk) * (float)((int8_t)blk[2u + r]);
    } else if (ggml_type == 12u) {
        uint32_t b = d >> 8u;
        uint32_t r = d & 255u;
        uint32_t chunk = r >> 6u;
        uint32_t sub = (r >> 5u) & 1u;
        uint32_t l = r & 31u;
        const uint8_t* blk = rptr + (g4c_u64)b * 144ULL;
        float d_val = g4c_read_f16_le(blk);
        float dmin = g4c_read_f16_le(blk + 2u);
        uint8_t sc, mn;
        g4c_get_scale_min_k4(chunk * 2u + sub, blk + 4u, &sc, &mn);
        uint8_t qb = blk[16u + chunk * 32u + l];
        float q = (float)((sub == 0u) ? (qb & 0x0Fu) : (qb >> 4u));
        val = fmaf(d_val * (float)sc, q, -(dmin * (float)mn));
    } else if (ggml_type == 13u) {
        uint32_t b = d >> 8u;
        uint32_t r = d & 255u;
        uint32_t chunk = r >> 6u;
        uint32_t sub = (r >> 5u) & 1u;
        uint32_t l = r & 31u;
        const uint8_t* blk = rptr + (g4c_u64)b * 176ULL;
        float d_val = g4c_read_f16_le(blk);
        float dmin = g4c_read_f16_le(blk + 2u);
        uint32_t j = chunk * 2u + sub;
        uint8_t sc, mn;
        g4c_get_scale_min_k4(j, blk + 4u, &sc, &mn);
        uint8_t qh_b = blk[16u + l];
        uint8_t qb = blk[48u + chunk * 32u + l];
        uint32_t bit = 1u << j;
        float q = (float)(((sub == 0u) ? (qb & 0x0Fu) : (qb >> 4u)) + (((qh_b & bit) != 0u) ? 16u : 0u));
        val = fmaf(d_val * (float)sc, q, -(dmin * (float)mn));
    } else if (ggml_type == 14u) {
        uint32_t b = d >> 8u;
        uint32_t off = d & 255u;
        uint32_t half_idx = off >> 7u;
        uint32_t rem = off & 127u;
        uint32_t qg = rem >> 5u;
        uint32_t l = rem & 31u;
        const uint8_t* blk = rptr + (g4c_u64)b * 210ULL;
        const uint8_t* ql = blk + half_idx * 64u;
        const uint8_t* qh = blk + 128u + half_idx * 32u;
        const uint8_t* sc = blk + 192u + half_idx * 8u;
        float d_val = g4c_read_f16_le(blk + 208u);
        uint8_t ql_b = ((qg & 1u) == 0u) ? ql[l] : ql[l + 32u];
        uint32_t low4 = (qg < 2u) ? (uint32_t)(ql_b & 0x0Fu) : (uint32_t)(ql_b >> 4u);
        uint32_t hi2 = ((uint32_t)qh[l] >> (qg * 2u)) & 3u;
        int q = (int)(low4 | (hi2 << 4u)) - 32;
        uint32_t is = (l >> 4u) + qg * 2u;
        val = d_val * (float)((int8_t)sc[is]) * (float)q;
    }
    Out[(g4c_u64)m * (g4c_u64)hidden_dim + d] = val * embed_scale;
}

// -----------------------------------------------------------------------------
// 4) RMSNorm, Residual Add (+ optional Post-Norm & layer_output_scale), and PLE
// -----------------------------------------------------------------------------

// Grid: (m_tokens, 1, 1), Block: (256, 1, 1). Multiplies directly by W[i] (GGUF baked weights).
extern "C" __global__ void tv_g4c_rmsnorm(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Out,
    uint32_t dim,
    uint32_t m_tokens,
    float eps)
{
    uint32_t m = blockIdx.x;
    if (m >= m_tokens) return;
    __shared__ float sg_sq[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    g4c_u64 base = (g4c_u64)m * (g4c_u64)dim;
    float sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float v = X[base + i];
        sq = fmaf(v, v, sq);
    }
    float ws = g4c_warp_sum(sq);
    if (lane == 0u) sg_sq[warp] = ws;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) tot += sg_sq[w];
    float inv_rms = rsqrtf(tot / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256u) {
        Out[base + i] = X[base + i] * inv_rms * W[i];
    }
}

// Fuses optional post-branch RMSNorm (when eps >= 0) + residual add + layer_output_scale:
// H[m, i] = (H[m, i] + (eps >= 0 ? rms_norm(Branch[m], W, eps)[i] : Branch[m, i])) * out_scale.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_g4c_res_add_scale(
    float* __restrict__ H,
    const float* __restrict__ Branch,
    const float* __restrict__ W,
    uint32_t dim,
    uint32_t m_tokens,
    float eps,
    float out_scale)
{
    uint32_t m = blockIdx.x;
    if (m >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    g4c_u64 base = (g4c_u64)m * (g4c_u64)dim;
    if (eps < 0.0f) {
        for (uint32_t i = tid; i < dim; i += 256u) {
            H[base + i] = (H[base + i] + Branch[base + i]) * out_scale;
        }
        return;
    }
    __shared__ float sg_sq[8];
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    float sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += 256u) {
        float v = Branch[base + i];
        sq = fmaf(v, v, sq);
    }
    float ws = g4c_warp_sum(sq);
    if (lane == 0u) sg_sq[warp] = ws;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) tot += sg_sq[w];
    float inv_rms = rsqrtf(tot / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 256u) {
        float normed = Branch[base + i] * inv_rms * W[i];
        H[base + i] = (H[base + i] + normed) * out_scale;
    }
}

// PLE initialization: normalizes per_layer_model_proj with proj_eps = rms_eps * hidden_dim,
// multiplies by ProjNorm * FRAC_1_SQRT_2, and adds PleTok * (sqrt(ple_dim) * FRAC_1_SQRT_2).
// Grid: (active_layers, m_tokens, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_g4c_ple_norm_add(
    const float* __restrict__ PleProj,
    const float* __restrict__ PleTok,
    const float* __restrict__ ProjNorm,
    float* __restrict__ InpPle,
    uint32_t active_layers,
    uint32_t ple_dim,
    uint32_t m_tokens,
    float proj_eps,
    float proj_scale,
    float tok_scale)
{
    uint32_t l = blockIdx.x;
    uint32_t m = blockIdx.y;
    if (l >= active_layers || m >= m_tokens) return;
    __shared__ float sg_sq[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    g4c_u64 base = ((g4c_u64)m * (g4c_u64)active_layers + (g4c_u64)l) * (g4c_u64)ple_dim;
    float sq = 0.0f;
    for (uint32_t i = tid; i < ple_dim; i += 256u) {
        float v = PleProj[base + i];
        sq = fmaf(v, v, sq);
    }
    float ws = g4c_warp_sum(sq);
    if (lane == 0u) sg_sq[warp] = ws;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) tot += sg_sq[w];
    float inv_rms = rsqrtf(tot / (float)ple_dim + proj_eps);
    for (uint32_t i = tid; i < ple_dim; i += 256u) {
        float pv = PleProj[base + i] * inv_rms * ProjNorm[i] * proj_scale;
        float tv = PleTok[base + i] * tok_scale;
        InpPle[base + i] = pv + tv;
    }
}

// Elementwise PLE gate: GateOut[m, i] = gelu_tanh(GateOut[m, i]) * InpPle[m, layer_idx, i].
// Grid: (ceil(ple_dim/256), m_tokens, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_g4c_geglu_mul_ple(
    float* __restrict__ GateOut,
    const float* __restrict__ InpPle,
    uint32_t ple_dim,
    uint32_t active_layers,
    uint32_t layer_idx,
    uint32_t m_tokens)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (i >= ple_dim || m >= m_tokens) return;
    g4c_u64 g_idx = (g4c_u64)m * (g4c_u64)ple_dim + (g4c_u64)i;
    g4c_u64 p_idx = ((g4c_u64)m * (g4c_u64)active_layers + (g4c_u64)layer_idx) * (g4c_u64)ple_dim + (g4c_u64)i;
    GateOut[g_idx] = g4c_gelu_tanh(GateOut[g_idx]) * InpPle[p_idx];
}

// -----------------------------------------------------------------------------
// 5) Per-Head Q/K/V RMSNorm + NEOX Split-Half RoPE + FP16 KV Cache Store
//    flags: bit 0 = use_v_norm, bit 1 = qk_norm_after_rope, bit 2 = skip_q
//    Grid: (heads_to_run, m_tokens, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------

extern "C" __global__ void tv_g4c_qkv_norm_rope_kv_store(
    const float* __restrict__ QCur,
    const float* __restrict__ KCur,
    const float* __restrict__ VCur,
    const float* __restrict__ QNorm,
    const float* __restrict__ KNorm,
    const float* __restrict__ InvFreqs,
    float* __restrict__ QRot,
    uint16_t* __restrict__ KCache,
    uint16_t* __restrict__ VCache,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t start_pos,
    uint32_t kv_cap,
    uint32_t is_swa,
    uint32_t owns_kv,
    uint32_t m_tokens,
    float eps,
    uint32_t flags)
{
    uint32_t m = blockIdx.y;
    if (m >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t hd = head_dim;
    uint32_t half_hd = hd >> 1u;
    uint32_t pos = start_pos + m;

    uint32_t use_v_norm = flags & 1u;
    uint32_t qk_norm_after_rope = (flags >> 1u) & 1u;
    uint32_t skip_q = (flags >> 2u) & 1u;
    uint32_t h_idx = (skip_q != 0u) ? (num_q_heads + blockIdx.x) : blockIdx.x;

    __shared__ float tg_vec[512];
    __shared__ float tg_red[8];

    if (h_idx < num_q_heads) {
        g4c_u64 q_base = ((g4c_u64)m * (g4c_u64)num_q_heads + (g4c_u64)h_idx) * (g4c_u64)hd;
        if (qk_norm_after_rope != 0u) {
            for (uint32_t d = tid; d < hd; d += 256u) tg_vec[d] = QCur[q_base + d];
            __syncthreads();
            for (uint32_t i = tid; i < half_hd; i += 256u) {
                float sn, cs;
                g4c_rope_sincos(pos, InvFreqs[i], &sn, &cs);
                float x0 = tg_vec[i];
                float x1 = tg_vec[i + half_hd];
                tg_vec[i] = fmaf(x0, cs, -x1 * sn);
                tg_vec[i + half_hd] = fmaf(x0, sn, x1 * cs);
            }
            __syncthreads();
            float sq = 0.0f;
            for (uint32_t d = tid; d < hd; d += 256u) {
                float v = tg_vec[d];
                sq = fmaf(v, v, sq);
            }
            float ws = g4c_warp_sum(sq);
            if (lane == 0u) tg_red[warp] = ws;
            __syncthreads();
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += tg_red[w];
            float inv_rms = rsqrtf(tot / (float)hd + eps);
            for (uint32_t d = tid; d < hd; d += 256u) {
                QRot[q_base + d] = tg_vec[d] * inv_rms * QNorm[d];
            }
        } else {
            float sq = 0.0f;
            for (uint32_t d = tid; d < hd; d += 256u) {
                float v = QCur[q_base + d];
                tg_vec[d] = v;
                sq = fmaf(v, v, sq);
            }
            float ws = g4c_warp_sum(sq);
            if (lane == 0u) tg_red[warp] = ws;
            __syncthreads();
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += tg_red[w];
            float inv_rms = rsqrtf(tot / (float)hd + eps);
            for (uint32_t d = tid; d < hd; d += 256u) {
                tg_vec[d] = tg_vec[d] * inv_rms * QNorm[d];
            }
            __syncthreads();
            for (uint32_t i = tid; i < half_hd; i += 256u) {
                float sn, cs;
                g4c_rope_sincos(pos, InvFreqs[i], &sn, &cs);
                float x0 = tg_vec[i];
                float x1 = tg_vec[i + half_hd];
                QRot[q_base + i] = fmaf(x0, cs, -x1 * sn);
                QRot[q_base + i + half_hd] = fmaf(x0, sn, x1 * cs);
            }
        }
    } else if (owns_kv != 0u && h_idx < num_q_heads + num_kv_heads) {
        uint32_t kvh = h_idx - num_q_heads;
        g4c_u64 kv_in_base = ((g4c_u64)m * (g4c_u64)num_kv_heads + (g4c_u64)kvh) * (g4c_u64)hd;
        uint32_t slot = (is_swa != 0u) ? (pos % kv_cap) : pos;
        g4c_u64 cache_base = ((g4c_u64)kvh * (g4c_u64)kv_cap + (g4c_u64)slot) * (g4c_u64)hd;

        if (qk_norm_after_rope != 0u) {
            for (uint32_t d = tid; d < hd; d += 256u) tg_vec[d] = KCur[kv_in_base + d];
            __syncthreads();
            for (uint32_t i = tid; i < half_hd; i += 256u) {
                float sn, cs;
                g4c_rope_sincos(pos, InvFreqs[i], &sn, &cs);
                float x0 = tg_vec[i];
                float x1 = tg_vec[i + half_hd];
                tg_vec[i] = fmaf(x0, cs, -x1 * sn);
                tg_vec[i + half_hd] = fmaf(x0, sn, x1 * cs);
            }
            __syncthreads();
            float sq_k = 0.0f;
            for (uint32_t d = tid; d < hd; d += 256u) {
                float v = tg_vec[d];
                sq_k = fmaf(v, v, sq_k);
            }
            float ws = g4c_warp_sum(sq_k);
            if (lane == 0u) tg_red[warp] = ws;
            __syncthreads();
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += tg_red[w];
            float inv_rms_k = rsqrtf(tot / (float)hd + eps);
            for (uint32_t d = tid; d < hd; d += 256u) {
                KCache[cache_base + d] = g4c_f32_to_f16(tg_vec[d] * inv_rms_k * KNorm[d]);
            }
        } else {
            float sq_k = 0.0f;
            for (uint32_t d = tid; d < hd; d += 256u) {
                float v = KCur[kv_in_base + d];
                tg_vec[d] = v;
                sq_k = fmaf(v, v, sq_k);
            }
            float ws = g4c_warp_sum(sq_k);
            if (lane == 0u) tg_red[warp] = ws;
            __syncthreads();
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += tg_red[w];
            float inv_rms_k = rsqrtf(tot / (float)hd + eps);
            for (uint32_t d = tid; d < hd; d += 256u) {
                tg_vec[d] = tg_vec[d] * inv_rms_k * KNorm[d];
            }
            __syncthreads();
            for (uint32_t i = tid; i < half_hd; i += 256u) {
                float sn, cs;
                g4c_rope_sincos(pos, InvFreqs[i], &sn, &cs);
                float x0 = tg_vec[i];
                float x1 = tg_vec[i + half_hd];
                KCache[cache_base + i] = g4c_f32_to_f16(fmaf(x0, cs, -x1 * sn));
                KCache[cache_base + i + half_hd] = g4c_f32_to_f16(fmaf(x0, sn, x1 * cs));
            }
        }

        if (use_v_norm != 0u) {
            __syncthreads();
            float sq_v = 0.0f;
            for (uint32_t d = tid; d < hd; d += 256u) {
                float v = VCur[kv_in_base + d];
                tg_vec[d] = v;
                sq_v = fmaf(v, v, sq_v);
            }
            float ws = g4c_warp_sum(sq_v);
            if (lane == 0u) tg_red[warp] = ws;
            __syncthreads();
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += tg_red[w];
            float inv_rms_v = rsqrtf(tot / (float)hd + eps);
            for (uint32_t d = tid; d < hd; d += 256u) {
                VCache[cache_base + d] = g4c_f32_to_f16(tg_vec[d] * inv_rms_v);
            }
        } else {
            for (uint32_t d = tid; d < hd; d += 256u) {
                VCache[cache_base + d] = g4c_f32_to_f16(VCur[kv_in_base + d]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 6) Causal GQA/MQA Attention (SWA ring-buffer & Global 1M linear, hd <= 512)
// -----------------------------------------------------------------------------

// Single-stage multi-token attention. Grid: (num_q_heads, m_tokens, 1), Block: (128, 1, 1).
extern "C" __global__ void tv_g4c_attn_decode(
    const float* __restrict__ QRot,
    const uint16_t* __restrict__ KCache,
    const uint16_t* __restrict__ VCache,
    float* __restrict__ AttnCtx,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t start_pos,
    uint32_t kv_cap,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t m_tokens,
    float attn_scale)
{
    uint32_t qh = blockIdx.x;
    uint32_t m = blockIdx.y;
    if (qh >= num_q_heads || m >= m_tokens) return;
    uint32_t tid = threadIdx.x;
    uint32_t hd = head_dim;
    uint32_t gqa = (num_q_heads / num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 1u;
    uint32_t kvh = (qh / gqa < num_kv_heads) ? (qh / gqa) : (num_kv_heads - 1u);
    uint32_t pos = start_pos + m;
    uint32_t win_start = (is_swa != 0u && pos + 1u > sliding_window)
        ? (pos + 1u - sliding_window) : 0u;
    uint32_t seq_count = pos + 1u - win_start;

    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 512];

    g4c_u64 q_base = ((g4c_u64)m * (g4c_u64)num_q_heads + (g4c_u64)qh) * (g4c_u64)hd;
    g4c_u64 kv_head_base = (g4c_u64)kvh * (g4c_u64)kv_cap * (g4c_u64)hd;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ob = warp * 512u;
    float m_sg = 0.0f;
    float l_sg = 0.0f;

    if ((hd & 3u) == 0u && hd <= 512u) {
        uint32_t hd4 = hd >> 2u;
        const float4* q4p = reinterpret_cast<const float4*>(QRot + q_base);
        float4 qv[4];
        float4 ov[4];
        bool hv[4];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t idx4 = lane + c * 32u;
            hv[c] = (idx4 < hd4);
            qv[c] = hv[c] ? q4p[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ov[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (uint32_t idx = warp; idx < seq_count; idx += 4u) {
            uint32_t t_log = win_start + idx;
            uint32_t slot = (is_swa != 0u) ? (t_log % kv_cap) : t_log;
            g4c_u64 row_off = kv_head_base + (g4c_u64)slot * (g4c_u64)hd;
            const uint2* kp = reinterpret_cast<const uint2*>(KCache + row_off);
            const uint2* vp = reinterpret_cast<const uint2*>(VCache + row_off);
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (hv[c]) {
                    uint2 pk = kp[lane + c * 32u];
                    dot = fmaf(qv[c].x, g4c_f16_to_f32((uint16_t)(pk.x & 0xFFFFu)), dot);
                    dot = fmaf(qv[c].y, g4c_f16_to_f32((uint16_t)(pk.x >> 16u)),    dot);
                    dot = fmaf(qv[c].z, g4c_f16_to_f32((uint16_t)(pk.y & 0xFFFFu)), dot);
                    dot = fmaf(qv[c].w, g4c_f16_to_f32((uint16_t)(pk.y >> 16u)),    dot);
                }
            }
            float score = g4c_warp_sum(dot) * attn_scale;
            float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, score) : score;
            float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
            float beta = expf(score - m_new);
            l_sg = l_sg * alpha + beta;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (hv[c]) {
                    uint2 pv = vp[lane + c * 32u];
                    ov[c].x = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.x & 0xFFFFu)), ov[c].x * alpha);
                    ov[c].y = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.x >> 16u)),    ov[c].y * alpha);
                    ov[c].z = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.y & 0xFFFFu)), ov[c].z * alpha);
                    ov[c].w = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.y >> 16u)),    ov[c].w * alpha);
                }
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[warp] = m_sg; tg_l[warp] = l_sg; }
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            if (hv[c]) {
                uint32_t d0 = (lane + c * 32u) << 2u;
                tg_o[ob + d0 + 0u] = ov[c].x;
                tg_o[ob + d0 + 1u] = ov[c].y;
                tg_o[ob + d0 + 2u] = ov[c].z;
                tg_o[ob + d0 + 3u] = ov[c].w;
            }
        }
    } else {
        uint32_t chunks = (hd + 31u) >> 5u;
        float q_reg[16];
        float o_sg[16];
        for (uint32_t c = 0u; c < 16u; ++c) {
            uint32_t d = lane + c * 32u;
            q_reg[c] = (d < hd) ? QRot[q_base + d] : 0.0f;
            o_sg[c] = 0.0f;
        }
        for (uint32_t idx = warp; idx < seq_count; idx += 4u) {
            uint32_t t_log = win_start + idx;
            uint32_t slot = (is_swa != 0u) ? (t_log % kv_cap) : t_log;
            g4c_u64 row_off = kv_head_base + (g4c_u64)slot * (g4c_u64)hd;
            float dot = 0.0f;
            for (uint32_t c = 0u; c < chunks; ++c) {
                uint32_t d = lane + c * 32u;
                if (d < hd) dot = fmaf(q_reg[c], g4c_f16_to_f32(KCache[row_off + d]), dot);
            }
            float score = g4c_warp_sum(dot) * attn_scale;
            float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, score) : score;
            float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
            float beta = expf(score - m_new);
            l_sg = l_sg * alpha + beta;
            for (uint32_t c = 0u; c < chunks; ++c) {
                uint32_t d = lane + c * 32u;
                if (d < hd) o_sg[c] = fmaf(beta, g4c_f16_to_f32(VCache[row_off + d]), o_sg[c] * alpha);
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[warp] = m_sg; tg_l[warp] = l_sg; }
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) tg_o[ob + d] = o_sg[c];
        }
    }
    __syncthreads();

    float m_global = 0.0f;
    bool has_any = false;
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            m_global = has_any ? fmaxf(m_global, tg_m[s]) : tg_m[s];
            has_any = true;
        }
    }
    float denom = 0.0f;
    float w_s[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            w_s[s] = expf(tg_m[s] - m_global);
            denom += w_s[s] * tg_l[s];
        } else {
            w_s[s] = 0.0f;
        }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            acc = fmaf(w_s[s], tg_o[s * 512u + d], acc);
        }
        AttnCtx[q_base + d] = acc * inv_denom;
    }
}

// Split-KV Stage 1 for M=1 long context (SWA and Global up to 1M tokens).
// Grid: (num_q_heads, num_splits, 1), Block: (128, 1, 1).
extern "C" __global__ void tv_g4c_attn_splitkv_s1(
    const float* __restrict__ QRot,
    const uint16_t* __restrict__ KCache,
    const uint16_t* __restrict__ VCache,
    float* __restrict__ SplitM,
    float* __restrict__ SplitL,
    float* __restrict__ SplitO,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    uint32_t kv_cap,
    uint32_t is_swa,
    uint32_t sliding_window,
    uint32_t num_splits,
    float attn_scale)
{
    uint32_t qh = blockIdx.x;
    uint32_t sp = blockIdx.y;
    if (qh >= num_q_heads || sp >= num_splits) return;
    uint32_t tid = threadIdx.x;
    uint32_t hd = head_dim;
    uint32_t gqa = (num_q_heads / num_kv_heads > 0u) ? (num_q_heads / num_kv_heads) : 1u;
    uint32_t kvh = (qh / gqa < num_kv_heads) ? (qh / gqa) : (num_kv_heads - 1u);
    uint32_t win_start = (is_swa != 0u && pos + 1u > sliding_window)
        ? (pos + 1u - sliding_window) : 0u;
    uint32_t seq_count = pos + 1u - win_start;
    uint32_t chunk = (seq_count + num_splits - 1u) / num_splits;
    uint32_t idx_beg = sp * chunk;
    uint32_t idx_end = (idx_beg + chunk < seq_count) ? (idx_beg + chunk) : seq_count;
    uint32_t part_idx = qh * num_splits + sp;
    if (idx_beg >= idx_end) {
        if (tid == 0u) { SplitM[part_idx] = 0.0f; SplitL[part_idx] = 0.0f; }
        return;
    }

    __shared__ float tg_m[4];
    __shared__ float tg_l[4];
    __shared__ float tg_o[4 * 512];

    g4c_u64 q_base = (g4c_u64)qh * (g4c_u64)hd;
    g4c_u64 kv_head_base = (g4c_u64)kvh * (g4c_u64)kv_cap * (g4c_u64)hd;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ob = warp * 512u;
    float m_sg = 0.0f;
    float l_sg = 0.0f;

    if ((hd & 3u) == 0u && hd <= 512u) {
        uint32_t hd4 = hd >> 2u;
        const float4* q4p = reinterpret_cast<const float4*>(QRot + q_base);
        float4 qv[4];
        float4 ov[4];
        bool hv[4];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t idx4 = lane + c * 32u;
            hv[c] = (idx4 < hd4);
            qv[c] = hv[c] ? q4p[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ov[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (uint32_t idx = idx_beg + warp; idx < idx_end; idx += 4u) {
            uint32_t t_log = win_start + idx;
            uint32_t slot = (is_swa != 0u) ? (t_log % kv_cap) : t_log;
            g4c_u64 row_off = kv_head_base + (g4c_u64)slot * (g4c_u64)hd;
            const uint2* kp = reinterpret_cast<const uint2*>(KCache + row_off);
            const uint2* vp = reinterpret_cast<const uint2*>(VCache + row_off);
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (hv[c]) {
                    uint2 pk = kp[lane + c * 32u];
                    dot = fmaf(qv[c].x, g4c_f16_to_f32((uint16_t)(pk.x & 0xFFFFu)), dot);
                    dot = fmaf(qv[c].y, g4c_f16_to_f32((uint16_t)(pk.x >> 16u)),    dot);
                    dot = fmaf(qv[c].z, g4c_f16_to_f32((uint16_t)(pk.y & 0xFFFFu)), dot);
                    dot = fmaf(qv[c].w, g4c_f16_to_f32((uint16_t)(pk.y >> 16u)),    dot);
                }
            }
            float score = g4c_warp_sum(dot) * attn_scale;
            float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, score) : score;
            float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
            float beta = expf(score - m_new);
            l_sg = l_sg * alpha + beta;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (hv[c]) {
                    uint2 pv = vp[lane + c * 32u];
                    ov[c].x = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.x & 0xFFFFu)), ov[c].x * alpha);
                    ov[c].y = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.x >> 16u)),    ov[c].y * alpha);
                    ov[c].z = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.y & 0xFFFFu)), ov[c].z * alpha);
                    ov[c].w = fmaf(beta, g4c_f16_to_f32((uint16_t)(pv.y >> 16u)),    ov[c].w * alpha);
                }
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[warp] = m_sg; tg_l[warp] = l_sg; }
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            if (hv[c]) {
                uint32_t d0 = (lane + c * 32u) << 2u;
                tg_o[ob + d0 + 0u] = ov[c].x;
                tg_o[ob + d0 + 1u] = ov[c].y;
                tg_o[ob + d0 + 2u] = ov[c].z;
                tg_o[ob + d0 + 3u] = ov[c].w;
            }
        }
    } else {
        uint32_t chunks = (hd + 31u) >> 5u;
        float q_reg[16];
        float o_sg[16];
        for (uint32_t c = 0u; c < 16u; ++c) {
            uint32_t d = lane + c * 32u;
            q_reg[c] = (d < hd) ? QRot[q_base + d] : 0.0f;
            o_sg[c] = 0.0f;
        }
        for (uint32_t idx = idx_beg + warp; idx < idx_end; idx += 4u) {
            uint32_t t_log = win_start + idx;
            uint32_t slot = (is_swa != 0u) ? (t_log % kv_cap) : t_log;
            g4c_u64 row_off = kv_head_base + (g4c_u64)slot * (g4c_u64)hd;
            float dot = 0.0f;
            for (uint32_t c = 0u; c < chunks; ++c) {
                uint32_t d = lane + c * 32u;
                if (d < hd) dot = fmaf(q_reg[c], g4c_f16_to_f32(KCache[row_off + d]), dot);
            }
            float score = g4c_warp_sum(dot) * attn_scale;
            float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, score) : score;
            float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
            float beta = expf(score - m_new);
            l_sg = l_sg * alpha + beta;
            for (uint32_t c = 0u; c < chunks; ++c) {
                uint32_t d = lane + c * 32u;
                if (d < hd) o_sg[c] = fmaf(beta, g4c_f16_to_f32(VCache[row_off + d]), o_sg[c] * alpha);
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[warp] = m_sg; tg_l[warp] = l_sg; }
        for (uint32_t c = 0u; c < chunks; ++c) {
            uint32_t d = lane + c * 32u;
            if (d < hd) tg_o[ob + d] = o_sg[c];
        }
    }
    __syncthreads();

    float m_part = 0.0f;
    bool has_any = false;
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            m_part = has_any ? fmaxf(m_part, tg_m[s]) : tg_m[s];
            has_any = true;
        }
    }
    float l_part = 0.0f;
    float w_s[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) {
            w_s[s] = expf(tg_m[s] - m_part);
            l_part += w_s[s] * tg_l[s];
        } else {
            w_s[s] = 0.0f;
        }
    }
    if (tid == 0u) { SplitM[part_idx] = m_part; SplitL[part_idx] = l_part; }
    g4c_u64 out_base = (g4c_u64)part_idx * (g4c_u64)hd;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < 4u; ++s) {
            acc = fmaf(w_s[s], tg_o[s * 512u + d], acc);
        }
        SplitO[out_base + d] = acc;
    }
}

// Split-KV Stage 2 Reduce. Grid: (num_q_heads, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tv_g4c_attn_splitkv_reduce(
    const float* __restrict__ SplitM,
    const float* __restrict__ SplitL,
    const float* __restrict__ SplitO,
    float* __restrict__ AttnCtx,
    uint32_t num_q_heads,
    uint32_t head_dim,
    uint32_t num_splits)
{
    uint32_t qh = blockIdx.x;
    if (qh >= num_q_heads) return;
    uint32_t tid = threadIdx.x;
    uint32_t hd = head_dim;
    uint32_t base_part = qh * num_splits;

    float m_global = 0.0f;
    bool has_any = false;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        if (SplitL[base_part + sp] > 0.0f) {
            float ms = SplitM[base_part + sp];
            m_global = has_any ? fmaxf(m_global, ms) : ms;
            has_any = true;
        }
    }
    float denom = 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        float l = SplitL[base_part + sp];
        if (l > 0.0f) denom += expf(SplitM[base_part + sp] - m_global) * l;
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint32_t d = tid; d < hd; d += 256u) {
        float acc = 0.0f;
        for (uint32_t sp = 0u; sp < num_splits; ++sp) {
            float l = SplitL[base_part + sp];
            if (l > 0.0f) {
                float w = expf(SplitM[base_part + sp] - m_global);
                acc = fmaf(w, SplitO[(g4c_u64)(base_part + sp) * (g4c_u64)hd + d], acc);
            }
        }
        AttnCtx[(g4c_u64)qh * (g4c_u64)hd + d] = acc * inv_denom;
    }
}

// -----------------------------------------------------------------------------
// 7) Final Logit Softcap + 2-Stage Deterministic GPU Argmax
// -----------------------------------------------------------------------------

extern "C" __global__ void tv_g4c_softcap(
    float* __restrict__ Logits,
    uint32_t count,
    float softcap)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    float v = Logits[gid];
    Logits[gid] = softcap * tanhf(fminf(fmaxf(v / softcap, -15.0f), 15.0f));
}

extern "C" __global__ void tv_g4c_argmax_stage1(
    const float* __restrict__ Logits,
    float* __restrict__ Stage1Vals,
    uint32_t* __restrict__ Stage1Idxs,
    uint32_t count)
{
    __shared__ float tg_v[256];
    __shared__ uint32_t tg_i[256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * 256u + tid;
    uint32_t stride = 256u * 256u;
    float bv = 0.0f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = gid; i < count; i += stride) {
        float v = Logits[i];
        if (isfinite(v) && (bi == 0xFFFFFFFFu || v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    tg_v[tid] = bv;
    tg_i[tid] = bi;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint32_t oi = tg_i[tid + s], ci = tg_i[tid];
            if (oi != 0xFFFFFFFFu && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {
                tg_v[tid] = ov;
                tg_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        Stage1Vals[blockIdx.x] = tg_v[0];
        Stage1Idxs[blockIdx.x] = tg_i[0];
    }
}

extern "C" __global__ void tv_g4c_argmax_stage2(
    const float* __restrict__ Stage1Vals,
    const uint32_t* __restrict__ Stage1Idxs,
    uint32_t* __restrict__ ArgmaxOut)
{
    __shared__ float tg_v[256];
    __shared__ uint32_t tg_i[256];
    uint32_t tid = threadIdx.x;
    tg_v[tid] = Stage1Vals[tid];
    tg_i[tid] = Stage1Idxs[tid];
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint32_t oi = tg_i[tid + s], ci = tg_i[tid];
            if (oi != 0xFFFFFFFFu && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {
                tg_v[tid] = ov;
                tg_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        ArgmaxOut[0] = (tg_i[0] == 0xFFFFFFFFu) ? 0u : tg_i[0];
    }
}
"#;
