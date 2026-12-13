//! Embedded Metal Shading Language (MSL 2.4/3.0) `B = 256` full-FP32 `simdgroup_float8x8`
//! batched prefill and GPU expert-grouped MoE kernels for `MetalResidentQwen4Session`.
//!
//! Reads every `Q8_0`, `Q4_0`, and `F32` dense weight matrix across 2D `(N/32, M/64)` tiles in
//! full FP32 precision, groups routed MoE tokens by expert on GPU (zero atomics, 100%
//! deterministic) with 8-token micro-batch weight reuse, runs up to 256-token register-resident
//! Conv1d and DeltaNet recurrence in a single pass, and dispatches 2D `(num_q_heads, M)`
//! vectorized `half4` causal GQA attention across all GPU cores.
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

/// Embedded MSL source for the `B = 256` `simdgroup_float8x8` batched prefill engine.
pub(crate) const MSL_QWEN4_PREFILL16_KERNELS: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#ifdef TV_USE_METAL4_NAX
using namespace mpp::tensor_ops;
#endif

struct Q4pGemm16Params {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint m_tokens;
};

struct Q4pLoad16Params {
    uint hidden_size;
    uint hc_count;
    uint ple_dim;
    uint tok_base;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint has_ple[8];
};

struct Q4pHc16Params {
    uint hidden_size;
    uint hc_count;
    float eps;
    float inv_hc;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q4pHcScale16Params {
    uint n_lo;
    uint n_inj;
    float inv_hc;
    uint m_tokens;
};

struct Q4pConv16Params {
    uint channels;
    uint kernel_size;
    uint hist_steps;
    uint step_idx0;
    uint m_tokens;
    uint qkv_z_stride_elems;
    uint _pad0;
    uint _pad1;
};

struct Q4pDeltaNet16Params {
    uint num_k_heads;
    uint num_v_heads;
    uint k_dim;
    uint v_dim;
    uint conv_channels;
    float eps;
    uint m_tokens;
    uint qkv_z_stride_elems;
    uint ba_stride_elems;
    uint out_stride_elems;
    uint _pad0;
    uint _pad1;
};

struct Q4pGqa16Params {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos0;
    uint max_seq_len;
    uint fused_q_gate;
    float eps;
    float rope_theta;
    uint q_full_stride_elems;
    uint kv_stride_elems;
    uint q_stride_elems;
    uint m_tokens;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q4pRouter16Params {
    uint hidden_size;
    uint num_experts;
    uint top_k;
    uint m_tokens;
};

struct Q4pVec16Params {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q4pMoeGroupParams {
    uint m_tokens;
    uint top_k;
    uint num_experts;
    uint _pad;
};

struct Q4pMoeGateUpGroupParams {
    uint in_dim;
    uint ffn_dim;
    uint blocks_per_row;
    uint top_k;
};

struct Q4pMoeDownGroupParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
};

struct Q4pMoeReduceParams {
    uint hidden_size;
    uint top_k;
    uint hc_count;
    uint m_tokens;
};

constant char Q4P_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float q4p_silu(float x) { return x / (1.0f + exp(-x)); }
inline float q4p_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline void q4p_unpack_k4_scales(
    device const uchar* blk,
    thread uint& sc_lo, thread uint& sc_hi,
    thread uint& m_lo, thread uint& m_hi)
{
    device const uint* sp = (device const uint*)(blk + 4u);
    uint u0 = sp[0], u1 = sp[1], u2 = sp[2];
    sc_lo = u0 & 0x3F3F3F3Fu;
    m_lo  = u1 & 0x3F3F3F3Fu;
    sc_hi = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2u);
    m_hi  = ((u2 >> 4u) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2u);
}

// -----------------------------------------------------------------------------
// 1) Dual-Path Batched GEMM (BM = 64, BN = 64, BK = 32, 4 SGs / 128 threads)
//    - Apple M5+ (Metal 4 NAX): mpp::tensor_ops::matmul2d (8 KB TG SRAM, ~40 TFLOPS)
//    - Apple M1..M4: simdgroup_half8x8 -> float8x8 4x4 MMA (9 KB TG SRAM, zero aliasing)
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------

inline void q4p_load_x64x32_h(
    device const float* X, uint m_base, uint m_tokens, uint k_base, uint in_dim,
    bool exact_k, uint tid, threadgroup half* tg_x)
{
    uint xm = tid >> 3u, xk = (tid & 7u) * 4u, gk = k_base + xk;
    for (uint rm = 0u; rm < 64u; rm += 16u) {
        uint m = m_base + rm + xm, dst = (rm + xm) * 32u + xk;
        if (m < m_tokens && (exact_k || gk + 4u <= in_dim)) {
            *reinterpret_cast<threadgroup half4*>(tg_x + dst) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(m) * ulong(in_dim) + ulong(gk)));
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[dst + j] = (m < m_tokens && gk + j < in_dim)
                    ? half(X[ulong(m) * ulong(in_dim) + ulong(gk + j)]) : half(0.0h);
            }
        }
    }
}

#ifdef TV_USE_METAL4_NAX
#define Q4P_GEMM64_PROLOGUE() \
    constexpr auto desc = matmul2d_descriptor( \
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<desc, execution_simdgroups<4>> op; \
    auto tX = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_x, dextents<int, 2>(32, 64)); \
    auto tW = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_w, dextents<int, 2>(32, 64)); \
    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) { cT[i] = 0.0f; } }

#define Q4P_GEMM64_MMA_STEP() \
    op.run(tX, tW, cT); \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define Q4P_GEMM64_STORE() \
    _Pragma("clang loop unroll(full)") \
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) { \
        if (cT.is_valid_element(i)) { \
            auto idx = cT.get_multidimensional_index(i); \
            uint n = n_base + uint(idx[0]), m = m_base + uint(idx[1]); \
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = cT[i]; } \
        } \
    }
#else
#define Q4P_GEMM64_PROLOGUE() \
    uint m0 = (sg >> 1u) * 32u, n0 = (sg & 1u) * 32u; \
    threadgroup float tg_ep[4 * 64]; \
    simdgroup_float8x8 acc[4][4]; \
    for (uint mi = 0u; mi < 4u; ++mi) for (uint nj = 0u; nj < 4u; ++nj) acc[mi][nj] = simdgroup_float8x8(0.0f);

#define Q4P_GEMM64_MMA_STEP() \
    for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) { \
        simdgroup_half8x8 a[4]; \
        simdgroup_load(a[0], &tg_x[(m0 + 0u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[1], &tg_x[(m0 + 8u)  * 32u + k_sub], 32ul); \
        simdgroup_load(a[2], &tg_x[(m0 + 16u) * 32u + k_sub], 32ul); \
        simdgroup_load(a[3], &tg_x[(m0 + 24u) * 32u + k_sub], 32ul); \
        for (uint nj = 0u; nj < 4u; ++nj) { \
            simdgroup_half8x8 bj; \
            simdgroup_load(bj, &tg_w[(n0 + nj * 8u) * 32u + k_sub], 32ul, ulong2(0ul), true); \
            simdgroup_multiply_accumulate(acc[0][nj], a[0], bj, acc[0][nj]); \
            simdgroup_multiply_accumulate(acc[1][nj], a[1], bj, acc[1][nj]); \
            simdgroup_multiply_accumulate(acc[2][nj], a[2], bj, acc[2][nj]); \
            simdgroup_multiply_accumulate(acc[3][nj], a[3], bj, acc[3][nj]); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup)

#define Q4P_GEMM64_STORE() \
    threadgroup float* ep = &tg_ep[sg * 64u]; \
    for (uint mi = 0u; mi < 4u; ++mi) for (uint nj = 0u; nj < 4u; ++nj) { \
        simdgroup_store(acc[mi][nj], ep, 8ul); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            uint m = m_base + m0 + mi * 8u + (idx >> 3u), n = n_base + n0 + nj * 8u + (idx & 7u); \
            if (m < p.m_tokens && n < p.out_dim) { Out[ulong(m) * ulong(p.out_dim) + ulong(n)] = ep[idx]; } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }
#endif

#define Q4P_GEMM64_SIG(WTYPE) \
    device const float* X [[buffer(0)]], device const WTYPE* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], constant Q4pGemm16Params& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tptg [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

kernel void tv_q4p_gemm64_q8_0(Q4P_GEMM64_SIG(uchar)) {
    uint tid = tptg.x, n_base = tgid.x * 64u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32], tg_w[64 * 32];
    Q4P_GEMM64_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u;
    bool exact_k = (p.in_dim == p.blocks_per_row * 32u);
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        q4p_load_x64x32_h(X, m_base, p.m_tokens, b * 32u, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(b)) * 34ul;
                float d = float(*(device const half*)blk);
                char4 q4 = char4(*reinterpret_cast<device const packed_char4*>(blk + 2u + k0));
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(float4(q4) * d);
            } else { *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_GEMM64_MMA_STEP();
    }
    Q4P_GEMM64_STORE();
}

kernel void tv_q4p_gemm64_q4_0(Q4P_GEMM64_SIG(uchar)) {
    uint tid = tptg.x, n_base = tgid.x * 64u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32], tg_w[64 * 32];
    Q4P_GEMM64_PROLOGUE();
    uint rn = tid >> 3u, j0 = (tid & 7u) * 2u;
    bool exact_k = (p.in_dim == p.blocks_per_row * 32u);
    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        q4p_load_x64x32_h(X, m_base, p.m_tokens, b * 32u, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                device const uchar* blk = W + (ulong(n_row) * ulong(p.blocks_per_row) + ulong(b)) * 18ul;
                float d = float(*(device const half*)blk);
                device const uchar* qs = blk + 2u;
                for (uint i = 0u; i < 2u; ++i) {
                    uchar bv = qs[j0 + i];
                    tg_w[rl * 32u + j0 + i]       = half(d * float(int(bv & 0x0Fu) - 8));
                    tg_w[rl * 32u + 16u + j0 + i] = half(d * float(int(bv >> 4u) - 8));
                }
            } else {
                tg_w[rl * 32u + j0] = half(0.0h); tg_w[rl * 32u + j0 + 1u] = half(0.0h);
                tg_w[rl * 32u + 16u + j0] = half(0.0h); tg_w[rl * 32u + 16u + j0 + 1u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_GEMM64_MMA_STEP();
    }
    Q4P_GEMM64_STORE();
}

kernel void tv_q4p_gemm64_f32(Q4P_GEMM64_SIG(float)) {
    uint tid = tptg.x, n_base = tgid.x * 64u, m_base = tgid.y * 64u;
    threadgroup half tg_x[64 * 32], tg_w[64 * 32];
    Q4P_GEMM64_PROLOGUE();
    uint rn = tid >> 3u, k0 = (tid & 7u) * 4u, n_blocks = (p.in_dim + 31u) >> 5u;
    bool exact_k = (p.in_dim == n_blocks * 32u);
    for (uint b = 0u; b < n_blocks; ++b) {
        uint k_base = b * 32u;
        q4p_load_x64x32_h(X, m_base, p.m_tokens, k_base, p.in_dim, exact_k, tid, tg_x);
        for (uint ro = 0u; ro < 64u; ro += 16u) {
            uint rl = ro + rn, n_row = n_base + rl;
            if (n_row < p.out_dim) {
                ulong row_off = ulong(n_row) * ulong(p.in_dim) + ulong(k_base);
                if (exact_k || k_base + k0 + 4u <= p.in_dim) {
                    *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) =
                        half4(*reinterpret_cast<device const float4*>(W + row_off + k0));
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        uint gk = k_base + k0 + j;
                        tg_w[rl * 32u + k0 + j] = (gk < p.in_dim) ? half(W[row_off + k0 + j]) : half(0.0h);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(tg_w + rl * 32u + k0) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Q4P_GEMM64_MMA_STEP();
    }
    Q4P_GEMM64_STORE();
}

// -----------------------------------------------------------------------------
// 2) Batched Token Loader, Hyper-Connections Epilogues, SwiGLU, and Copy
// -----------------------------------------------------------------------------

kernel void tv_q4p_load_batch16_tokens(
    device const float* TokBuf [[buffer(0)]],
    device const float* PleBuf [[buffer(1)]],
    device float* ResHc [[buffer(2)]],
    device float* PleOut [[buffer(3)]],
    constant Q4pLoad16Params& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint hc_dim = p.hc_count * p.hidden_size;
    uint stride = max(hc_dim, p.ple_dim);
    uint total = p.m_tokens * stride;
    if (gid >= total) { return; }
    uint m = gid / stride;
    uint idx = gid - m * stride;
    uint src_tok = p.tok_base + m;
    if (idx < hc_dim) {
        uint d = idx % p.hidden_size;
        ResHc[m * hc_dim + idx] = TokBuf[src_tok * p.hidden_size + d];
    }
    if (p.ple_dim > 0u && idx < p.ple_dim) {
        bool has_ple = ((p.has_ple[m >> 5u] & (1u << (m & 31u))) != 0u);
        PleOut[m * p.ple_dim + idx] = has_ple ? PleBuf[src_tok * p.ple_dim + idx] : 0.0f;
    }
}

// Dispatched with grid (hc_count, m_tokens, 1), tg (256, 1, 1).
kernel void tv_q4p_hc_grouped_rmsnorm_16(
    device const float* ResHc [[buffer(0)]],
    device const float* NormW [[buffer(1)]],
    device float* HcXn [[buffer(2)]],
    constant Q4pHc16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint s = tgid.x;
    uint tok = tgid.y;
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    if (s >= p.hc_count || tok >= p.m_tokens) { return; }
    uint hc_dim = p.hc_count * p.hidden_size;
    uint w_base = s * p.hidden_size;
    uint base = tok * hc_dim + w_base;

    float sq = 0.0f;
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(ResHc + base);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) { float4 v = r4[i]; s4 = fma(v, v, s4); }
        sq = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            float v = ResHc[base + i];
            sq = fma(v, v, sq);
        }
    }
    uint n_sg = (tg_size + 31u) >> 5u;
    sq = simd_sum(sq);
    threadgroup float tg_red[32];
    if (lane == 0u) { tg_red[sg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = simd_sum((tid < n_sg) ? tg_red[tid] : 0.0f);
    if (tid == 0u) { tg_red[0] = total_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(tg_red[0] / float(p.hidden_size) + p.eps);

    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(ResHc + base);
        device const float4* w4 = reinterpret_cast<device const float4*>(NormW + w_base);
        device float4* o4 = reinterpret_cast<device float4*>(HcXn + base);
        for (uint i = tid; i < n4; i += tg_size) { o4[i] = r4[i] * inv_rms * w4[i]; }
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) {
            HcXn[base + i] = ResHc[base + i] * inv_rms * NormW[w_base + i];
        }
    }
}

kernel void tv_q4p_hc_scale_silu_16(
    device const float* LoInject [[buffer(0)]],
    device float* LoSilu [[buffer(1)]],
    device float* Inject [[buffer(2)]],
    constant Q4pHcScale16Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint stride = p.n_lo + p.n_inj;
    uint total = p.m_tokens * stride;
    if (gid >= total) { return; }
    uint m = gid / stride;
    uint idx = gid - m * stride;
    float v = LoInject[gid] * p.inv_hc;
    if (idx < p.n_lo) {
        LoSilu[m * p.n_lo + idx] = q4p_silu(v);
    } else {
        Inject[m * p.n_inj + (idx - p.n_lo)] = v;
    }
}

kernel void tv_q4p_hc_mix_reduce_16(
    device const float* HcXn [[buffer(0)]],
    device const float* HcGate [[buffer(1)]],
    device float* Cur [[buffer(2)]],
    constant Q4pHc16Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.m_tokens * p.hidden_size;
    if (gid >= total) { return; }
    uint m = gid / p.hidden_size;
    uint d = gid - m * p.hidden_size;
    uint hc_base = m * p.hc_count * p.hidden_size;
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        uint idx = hc_base + s * p.hidden_size + d;
        acc = fma(HcXn[idx], q4p_sigmoid(HcGate[idx]), acc);
    }
    Cur[gid] = acc * p.inv_hc;
}

kernel void tv_q4p_hc_combine_16(
    device float* ResHc [[buffer(0)]],
    device const float* BlockOut [[buffer(1)]],
    device const float* Inject [[buffer(2)]],
    constant Q4pHc16Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint hc_dim = p.hc_count * p.hidden_size;
    uint total = p.m_tokens * hc_dim;
    if (gid >= total) { return; }
    uint m = gid / hc_dim;
    uint rem = gid - m * hc_dim;
    uint s = rem / p.hidden_size;
    uint d = rem - s * p.hidden_size;
    float w = 2.0f * q4p_sigmoid(Inject[m * p.hc_count + s]);
    ResHc[gid] = fma(w, BlockOut[m * p.hidden_size + d], ResHc[gid]);
}

kernel void tv_q4p_swiglu_16(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q4pVec16Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Out[gid] = q4p_silu(Gate[gid]) * Up[gid];
}

kernel void tv_q4p_copy_f32(
    device const float* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant Q4pVec16Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Dst[gid] = Src[gid];
}

// -----------------------------------------------------------------------------
// 3) 16-Token Register-Resident DeltaNet Conv1d + SiLU
// -----------------------------------------------------------------------------

kernel void tv_q4p_conv1d_silu_16tok(
    device const float* QkvIn [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device float* ConvHist [[buffer(2)]],
    device float* QkvConvOut [[buffer(3)]],
    constant Q4pConv16Params& p [[buffer(4)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) { return; }
    uint k_max = p.kernel_size - 1u;
    uint w_base = c * p.kernel_size;
    uint hs = p.hist_steps;

    if (hs <= 8u && k_max <= 8u) {
        float h[8], w[8];
        for (uint slot = 0u; slot < hs; ++slot) { h[slot] = ConvHist[slot * p.channels + c]; }
        for (uint k = 0u; k < k_max; ++k) { w[k] = ConvW[w_base + k]; }
        float w_last = ConvW[w_base + k_max];

        for (uint t = 0u; t < p.m_tokens; ++t) {
            uint st = p.step_idx0 + t;
            float xt = QkvIn[ulong(t) * ulong(p.qkv_z_stride_elems) + ulong(c)];
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint k = 0u; k < k_max; ++k) {
                    uint lag = k_max - k;
                    uint slot = (lag == hs) ? (st % hs) : ((st + hs - (lag % hs)) % hs);
                    acc = fma(w[k], h[slot], acc);
                }
            }
            acc = fma(w_last, xt, acc);
            QkvConvOut[ulong(t) * ulong(p.channels) + ulong(c)] = q4p_silu(acc);
            if (hs > 0u) { h[st % hs] = xt; }
        }
        if (hs > 0u) {
            for (uint slot = 0u; slot < hs; ++slot) { ConvHist[slot * p.channels + c] = h[slot]; }
        }
    } else {
        for (uint t = 0u; t < p.m_tokens; ++t) {
            uint st = p.step_idx0 + t;
            float xt = QkvIn[ulong(t) * ulong(p.qkv_z_stride_elems) + ulong(c)];
            float acc = 0.0f;
            if (hs > 0u) {
                for (uint k = 0u; k < k_max; ++k) {
                    uint lag = k_max - k;
                    uint slot = (lag == hs) ? (st % hs) : ((st + hs - (lag % hs)) % hs);
                    acc = fma(ConvW[w_base + k], ConvHist[slot * p.channels + c], acc);
                }
            }
            acc = fma(ConvW[w_base + k_max], xt, acc);
            if (hs > 0u) { ConvHist[(st % hs) * p.channels + c] = xt; }
            QkvConvOut[ulong(t) * ulong(p.channels) + ulong(c)] = q4p_silu(acc);
        }
    }
}

// -----------------------------------------------------------------------------
// 4) 16-Token Register-Resident DeltaNet Recurrent Step + RMSNorm + Gate
// -----------------------------------------------------------------------------

kernel void tv_q4p_deltanet_fused_16tok(
    device const float* QkvConv [[buffer(0)]],
    device const float* QkvZ [[buffer(1)]],
    device const float* Ba [[buffer(2)]],
    device const float* SsmA [[buffer(3)]],
    device const float* DtBias [[buffer(4)]],
    device const float* SsmNorm [[buffer(5)]],
    device float* State [[buffer(6)]],
    device float* DnOut [[buffer(7)]],
    constant Q4pDeltaNet16Params& p [[buffer(8)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (vh >= p.num_v_heads) { return; }
    uint kh = vh % p.num_k_heads;
    uint k_total = p.num_k_heads * p.k_dim;
    uint q_base = kh * p.k_dim;
    uint k_base = k_total + kh * p.k_dim;
    uint v_base = 2u * k_total + vh * p.v_dim;
    uint z_base = p.conv_channels + vh * p.v_dim;
    float ssm_a_vh = SsmA[vh];
    float dt_bias_vh = DtBias[vh];
    ulong s_base = ulong(vh) * ulong(p.k_dim) * ulong(p.v_dim);

    threadgroup float tg_q[256], tg_k[256], tg_out[256], tg_red0[256], tg_red1[256];

    if (p.k_dim == 128u && p.v_dim == 128u && tg_size == 256u) {
        uint half_k = tid >> 7u;
        uint j = tid & 127u;
        uint i_start = half_k * 64u;
        ulong col_base = s_base + ulong(i_start) * 128ul + ulong(j);
        float s_local[64];
        for (uint ii = 0u; ii < 64u; ++ii) {
            s_local[ii] = State[col_base + ulong(ii) * 128ul];
        }

        for (uint t = 0u; t < p.m_tokens; ++t) {
            device const float* conv_t = QkvConv + ulong(t) * ulong(p.conv_channels);
            device const float* z_t = QkvZ + ulong(t) * ulong(p.qkv_z_stride_elems);
            device const float* ba_t = Ba + ulong(t) * ulong(p.ba_stride_elems);
            device float* out_t = DnOut + ulong(t) * ulong(p.out_stride_elems);

            float sq_q = 0.0f, sq_k = 0.0f;
            for (uint i = tid; i < 128u; i += 256u) {
                float qv = conv_t[q_base + i], kv = conv_t[k_base + i];
                tg_q[i] = qv; tg_k[i] = kv;
                sq_q = fma(qv, qv, sq_q); sq_k = fma(kv, kv, sq_k);
            }
            tg_red0[tid] = sq_q; tg_red1[tid] = sq_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) {
                    tg_red0[tid] += tg_red0[tid + s];
                    tg_red1[tid] += tg_red1[tid + s];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_q = rsqrt(tg_red0[0] + p.eps) * rsqrt(128.0f);
            float inv_k = rsqrt(tg_red1[0] + p.eps);
            for (uint i = tid; i < 128u; i += 256u) {
                tg_q[i] *= inv_q;
                tg_k[i] *= inv_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = q4p_sigmoid(ba_t[vh]);
            float a_in = ba_t[p.num_v_heads + vh] + dt_bias_vh;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float decay = exp(sp * ssm_a_vh);

            float pred_part = 0.0f;
            for (uint ii = 0u; ii < 64u; ++ii) {
                float s_dec = s_local[ii] * decay;
                s_local[ii] = s_dec;
                pred_part = fma(s_dec, tg_k[i_start + ii], pred_part);
            }
            tg_red1[tid] = pred_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float delta = beta * (conv_t[v_base + j] - (tg_red1[j] + tg_red1[j + 128u]));

            float out_part = 0.0f;
            bool is_last = ((t + 1u) == p.m_tokens);
            if (is_last) {
                for (uint ii = 0u; ii < 64u; ++ii) {
                    float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
                    State[col_base + ulong(ii) * 128ul] = s_new;
                    out_part = fma(s_new, tg_q[i_start + ii], out_part);
                }
            } else {
                for (uint ii = 0u; ii < 64u; ++ii) {
                    float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
                    s_local[ii] = s_new;
                    out_part = fma(s_new, tg_q[i_start + ii], out_part);
                }
            }
            tg_out[tid] = out_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sq_out = 0.0f;
            if (half_k == 0u) {
                float out_val = tg_out[j] + tg_out[j + 128u];
                tg_out[j] = out_val;
                sq_out = out_val * out_val;
            }
            tg_red0[tid] = sq_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms = rsqrt(tg_red0[0] / 128.0f + p.eps);
            for (uint jj = tid; jj < 128u; jj += 256u) {
                out_t[vh * 128u + jj] = tg_out[jj] * inv_rms * SsmNorm[jj] * q4p_sigmoid(z_t[z_base + jj]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint t = 0u; t < p.m_tokens; ++t) {
            device const float* conv_t = QkvConv + ulong(t) * ulong(p.conv_channels);
            device const float* z_t = QkvZ + ulong(t) * ulong(p.qkv_z_stride_elems);
            device const float* ba_t = Ba + ulong(t) * ulong(p.ba_stride_elems);
            device float* out_t = DnOut + ulong(t) * ulong(p.out_stride_elems);

            float sq_q = 0.0f, sq_k = 0.0f;
            for (uint i = tid; i < p.k_dim; i += tg_size) {
                float qv = conv_t[q_base + i], kv = conv_t[k_base + i];
                tg_q[i] = qv; tg_k[i] = kv;
                sq_q = fma(qv, qv, sq_q); sq_k = fma(kv, kv, sq_k);
            }
            tg_red0[tid] = sq_q; tg_red1[tid] = sq_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) {
                    tg_red0[tid] += tg_red0[tid + s];
                    tg_red1[tid] += tg_red1[tid + s];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_q = rsqrt(tg_red0[0] + p.eps) * rsqrt(float(p.k_dim));
            float inv_k = rsqrt(tg_red1[0] + p.eps);
            for (uint i = tid; i < p.k_dim; i += tg_size) {
                tg_q[i] *= inv_q;
                tg_k[i] *= inv_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float beta = q4p_sigmoid(ba_t[vh]);
            float a_in = ba_t[p.num_v_heads + vh] + dt_bias_vh;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float decay = exp(sp * ssm_a_vh);

            float sq_out = 0.0f;
            for (uint j = tid; j < p.v_dim; j += tg_size) {
                float pred = 0.0f;
                for (uint i = 0u; i < p.k_dim; ++i) {
                    pred = fma(State[s_base + ulong(i) * ulong(p.v_dim) + ulong(j)] * decay, tg_k[i], pred);
                }
                float delta = beta * (conv_t[v_base + j] - pred);
                float out_acc = 0.0f;
                for (uint i = 0u; i < p.k_dim; ++i) {
                    ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                    float s_new = fma(tg_k[i], delta, State[idx] * decay);
                    State[idx] = s_new;
                    out_acc = fma(s_new, tg_q[i], out_acc);
                }
                tg_out[j] = out_acc;
                sq_out = fma(out_acc, out_acc, sq_out);
            }
            tg_red0[tid] = sq_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv_rms = rsqrt(tg_red0[0] / float(p.v_dim) + p.eps);
            for (uint j = tid; j < p.v_dim; j += tg_size) {
                out_t[vh * p.v_dim + j] = tg_out[j] * inv_rms * SsmNorm[j] * q4p_sigmoid(z_t[z_base + j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// -----------------------------------------------------------------------------
// 5) 16-Token GQA QK-RMSNorm + Partial-RoPE + FP16 KV Store & Causal Attention
// -----------------------------------------------------------------------------

// Dispatched with grid (num_q_heads + num_kv_heads, m_tokens, 1), tg = next_pow2(head_dim).
kernel void tv_q4p_gqa_qknorm_rope_kv_16tok(
    device const float* QFull [[buffer(0)]],
    device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]],
    device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]],
    device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]],
    device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]],
    constant Q4pGqa16Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint head_idx = tgid.x;
    uint tok = tgid.y;
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    if (tok >= p.m_tokens) { return; }
    uint pos = p.pos0 + tok;
    uint hd = p.head_dim;
    threadgroup float tg_vec[256], tg_red[256];

    if (head_idx < p.num_q_heads) {
        uint h = head_idx;
        uint src_stride = (p.fused_q_gate != 0u) ? (2u * hd) : hd;
        uint q_in_base = tok * p.q_full_stride_elems + h * src_stride;
        uint q_out_base = tok * p.q_stride_elems + h * hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[q_in_base + tid];
            tg_vec[tid] = v;
            sq = v * v;
            if (p.fused_q_gate != 0u) { QGate[q_out_base + tid] = QFull[q_in_base + hd + tid]; }
        }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle);
                float x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            QRot[q_out_base + tid] = out_val;
        }
    } else if (head_idx < p.num_q_heads + p.num_kv_heads) {
        uint kvh = head_idx - p.num_q_heads;
        uint kv_in_base = tok * p.kv_stride_elems + kvh * hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = KCur[kv_in_base + tid];
            tg_vec[tid] = v;
            sq = v * v;
        }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float k_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle);
                float x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            ulong kv_off = (ulong(kvh) * ulong(p.max_seq_len) + ulong(pos)) * ulong(hd) + ulong(tid);
            KCache[kv_off] = half(k_val);
            VCache[kv_off] = half(VCur[kv_in_base + tid]);
        }
    }
}

// Dispatched with grid (num_q_heads, m_tokens, 1), tg (128, 1, 1) = 4 SIMD-groups.
// Each threadgroup computes causal attention over 0..=(pos0 + tok) + optional sigmoid(QGate).
kernel void tv_q4p_gqa_prefill_attn_16tok(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const half* KCache [[buffer(2)]],
    device const half* VCache [[buffer(3)]],
    device float* AttnCtx [[buffer(4)]],
    constant Q4pGqa16Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint qh = tgid.x;
    uint tok = tgid.y;
    uint tid = tid2.x;
    if (qh >= p.num_q_heads || tok >= p.m_tokens) { return; }

    uint hd = p.head_dim;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len = p.pos0 + tok + 1u;
    float scale = rsqrt(float(hd));

    threadgroup float tg_q[256];
    threadgroup float tg_m[4], tg_l[4];
    threadgroup float tg_o[4 * 256];

    uint q_base = tok * p.q_stride_elems + qh * hd;
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[q_base + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);

    if ((hd & 3u) == 0u && hd <= 256u) {
        uint hd4 = hd >> 2u;
        uint chunks4 = (hd4 + 31u) >> 5u;
        float4 q_reg[2] = { float4(0.0f), float4(0.0f) };
        float4 o_acc4[2] = { float4(0.0f), float4(0.0f) };
        for (uint c = 0u; c < chunks4; ++c) {
            uint d4 = lane + c * 32u;
            if (d4 < hd4) {
                uint d = d4 << 2u;
                q_reg[c] = float4(tg_q[d], tg_q[d + 1u], tg_q[d + 2u], tg_q[d + 3u]);
            }
        }
        device const half4* k_base4 = reinterpret_cast<device const half4*>(KCache);
        device const half4* v_base4 = reinterpret_cast<device const half4*>(VCache);
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off4 = (kv_head_base + ulong(t) * ulong(hd)) >> 2u;
            device const half4* k4 = k_base4 + row_off4;
            device const half4* v4 = v_base4 + row_off4;
            float dot = 0.0f;
            for (uint c = 0u; c < chunks4; ++c) {
                uint d4 = lane + c * 32u;
                if (d4 < hd4) {
                    float4 prod = q_reg[c] * float4(k4[d4]);
                    dot += (prod.x + prod.y) + (prod.z + prod.w);
                }
            }
            float score = simd_sum(dot) * scale;
            float m_new = max(m_acc, score);
            float alpha = (l_acc > 0.0f) ? exp(m_acc - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_acc = l_acc * alpha + beta;
            m_acc = m_new;
            for (uint c = 0u; c < chunks4; ++c) {
                uint d4 = lane + c * 32u;
                if (d4 < hd4) {
                    o_acc4[c] = fma(float4(beta), float4(v4[d4]), o_acc4[c] * alpha);
                }
            }
        }
        if (lane == 0u) { tg_m[sg] = m_acc; tg_l[sg] = l_acc; }
        for (uint c = 0u; c < chunks4; ++c) {
            uint d4 = lane + c * 32u;
            if (d4 < hd4) {
                uint d = d4 << 2u;
                tg_o[sg * 256u + d]      = o_acc4[c].x;
                tg_o[sg * 256u + d + 1u] = o_acc4[c].y;
                tg_o[sg * 256u + d + 2u] = o_acc4[c].z;
                tg_o[sg * 256u + d + 3u] = o_acc4[c].w;
            }
        }
    } else {
        uint chunks = (hd + 31u) >> 5u;
        float o_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            float dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { dot = fma(tg_q[d], float(KCache[row_off + d]), dot); }
            }
            float score = simd_sum(dot) * scale;
            float m_new = max(m_acc, score);
            float alpha = (l_acc > 0.0f) ? exp(m_acc - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_acc = l_acc * alpha + beta;
            m_acc = m_new;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) {
                    o_acc[c] = fma(beta, float(VCache[row_off + d]), o_acc[c] * alpha);
                }
            }
        }
        if (lane == 0u) { tg_m[sg] = m_acc; tg_l[sg] = l_acc; }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { tg_o[sg * 256u + d] = o_acc[c]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { m_glob = max(m_glob, tg_m[s]); }
    }
    float denom = 0.0f;
    float w[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w[s] = exp(tg_m[s] - m_glob); denom += w[s] * tg_l[s]; }
        else { w[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w[s], tg_o[s * 256u + d], acc); }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) { val *= q4p_sigmoid(QGate[q_base + d]); }
        AttnCtx[q_base + d] = val;
    }
}

// -----------------------------------------------------------------------------
// 6) 16-Token Parallel MoE Router Softmax + Top-K + Shared-Expert Gate Scalar
//    Grid: (m_tokens, 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------

kernel void tv_q4p_router_topk_16(
    device const float* RouterLogits [[buffer(0)]],
    device const float* Cur [[buffer(1)]],
    device const float* ShexpGateInp [[buffer(2)]],
    device uint* TopIds [[buffer(3)]],
    device float* TopWeights [[buffer(4)]],
    constant Q4pRouter16Params& p [[buffer(5)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tok >= p.m_tokens) { return; }
    device const float* logits_t = RouterLogits + ulong(tok) * ulong(p.num_experts);
    device const float* cur_t = Cur + ulong(tok) * ulong(p.hidden_size);
    device uint* ids_t = TopIds + ulong(tok) * ulong(p.top_k);
    device float* weights_t = TopWeights + ulong(tok) * ulong(p.top_k + 1u);

    threadgroup float tg_logits[512];
    threadgroup float tg_red[256];
    threadgroup float tg_red_val[8];
    threadgroup uint tg_red_idx[8];

    float local_max = -INFINITY;
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        float acc = logits_t[e];
        tg_logits[e] = acc;
        local_max = max(local_max, acc);
    }
    tg_red[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] = max(tg_red[tid], tg_red[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_val = tg_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        float ex = exp(tg_logits[e] - max_val);
        tg_logits[e] = ex;
        local_sum += ex;
    }
    tg_red[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (tg_red[0] > 0.0f) ? (1.0f / tg_red[0]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.num_experts; e += tg_size) { tg_logits[e] *= inv_sum; }

    float sh_dot = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_size) {
        sh_dot = fma(ShexpGateInp[i], cur_t[i], sh_dot);
    }
    tg_red[tid] = sh_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint k = min(p.top_k, p.num_experts);
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_sgs = (tg_size + 31u) >> 5u;
    uint sel_ids[32];
    float sel_w[32];
    float top_sum = 0.0f;
    for (uint slot = 0u; slot < k; ++slot) {
        uint best_e = 0u;
        float best_p = -1.0f;
        for (uint e = tid; e < p.num_experts; e += tg_size) {
            float prob = tg_logits[e];
            if (prob > best_p) { best_p = prob; best_e = e; }
        }
        float sg_max = simd_max(best_p);
        uint win_e = simd_min((best_p == sg_max) ? best_e : 0xFFFFFFFFu);
        if (lane == 0u) { tg_red_val[sg] = sg_max; tg_red_idx[sg] = win_e; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < num_sgs) ? tg_red_val[lane] : -2.0f;
            uint idx = (lane < num_sgs) ? tg_red_idx[lane] : 0xFFFFFFFFu;
            float g_max = simd_max(v);
            uint g_e = simd_min((v == g_max) ? idx : 0xFFFFFFFFu);
            if (lane == 0u) {
                sel_ids[slot] = g_e;
                sel_w[slot] = max(g_max, 0.0f);
                top_sum += sel_w[slot];
                tg_logits[g_e] = -2.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / float(max(k, 1u)));
        for (uint slot = 0u; slot < k; ++slot) {
            ids_t[slot] = sel_ids[slot];
            weights_t[slot] = sel_w[slot] * inv_top;
        }
        weights_t[p.top_k] = q4p_sigmoid(tg_red[0]);
    }
}

// -----------------------------------------------------------------------------
// 7) GPU Expert-Grouped B <= 256 MoE (Zero Atomics, 8-Token Micro-Batches!)
// -----------------------------------------------------------------------------

// Single-TG expert histogram, exclusive prefix sum, and (tok, slot) scatter.
// Supports M * top_k <= 2048 (M <= 256, top_k <= 8), num_experts <= 512.
// Grid: (1, 1, 1), Threadgroup: (256, 1, 1)
kernel void tv_q4p_moe_group_64(
    device const uint* TopIds [[buffer(0)]],
    device uint* ExpCounts [[buffer(1)]],
    device uint* ExpOffsets [[buffer(2)]],
    device uint* AssignTok [[buffer(3)]],
    device uint* AssignSlot [[buffer(4)]],
    constant Q4pMoeGroupParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup uint tg_cnt[512];
    threadgroup uint tg_off[512];

    for (uint e = tid; e < p.num_experts; e += 256u) { tg_cnt[e] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint total = p.m_tokens * p.top_k;
        for (uint i = 0u; i < total; ++i) {
            uint eid = TopIds[i];
            if (eid < p.num_experts) { tg_cnt[eid] += 1u; }
        }
        uint run = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            tg_off[e] = run;
            run += tg_cnt[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < p.num_experts; e += 256u) {
        ExpCounts[e] = tg_cnt[e];
        ExpOffsets[e] = tg_off[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint total = p.m_tokens * p.top_k;
        for (uint i = 0u; i < total; ++i) {
            uint eid = TopIds[i];
            if (eid < p.num_experts) {
                uint pos = tg_off[eid]++;
                AssignTok[pos] = i / p.top_k;
                AssignSlot[pos] = i % p.top_k;
            }
        }
    }
}

// --- Pure-scalar-register 8-token micro-batch dot1/dot2 helpers (no spills) ---

struct Q4pX8 {
    device const float* p0; device const float* p1;
    device const float* p2; device const float* p3;
    device const float* p4; device const float* p5;
    device const float* p6; device const float* p7;
};

struct Q4pAcc8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

#define Q4P_ZERO8 { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }

#define Q4P_FOR8(F) \
    F(0) \
    if (nt > 1u) { F(1) } \
    if (nt > 2u) { F(2) } \
    if (nt > 3u) { F(3) } \
    if (nt > 4u) { F(4) } \
    if (nt > 5u) { F(5) } \
    if (nt > 6u) { F(6) } \
    if (nt > 7u) { F(7) }

inline void q4p_f32_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const float* r0,
    uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((in_dim & 3u) == 0u) {
        uint n4 = in_dim >> 2u;
        device const float4* w0 = reinterpret_cast<device const float4*>(r0);
        for (uint i = lane; i < n4; i += 32u) {
            float4 wv0 = w0[i];
            #define Q4P_S(K) { \
                float4 v = reinterpret_cast<device const float4*>(xs.p##K)[i]; \
                float4 q = wv0 * v; a0.v##K += (q.x + q.y) + (q.z + q.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            float wv0 = r0[i];
            #define Q4P_S(K) { a0.v##K = fma(wv0, xs.p##K[i], a0.v##K); }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_f32_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const float* r0, device const float* r1,
    uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((in_dim & 3u) == 0u) {
        uint n4 = in_dim >> 2u;
        device const float4* w0 = reinterpret_cast<device const float4*>(r0);
        device const float4* w1 = reinterpret_cast<device const float4*>(r1);
        for (uint i = lane; i < n4; i += 32u) {
            float4 wv0 = w0[i], wv1 = w1[i];
            #define Q4P_S(K) { \
                float4 v = reinterpret_cast<device const float4*>(xs.p##K)[i]; \
                float4 q0 = wv0 * v, q1 = wv1 * v; \
                a0.v##K += (q0.x + q0.y) + (q0.z + q0.w); \
                a1.v##K += (q1.x + q1.y) + (q1.z + q1.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    } else {
        for (uint i = lane; i < in_dim; i += 32u) {
            float wv0 = r0[i], wv1 = r1[i];
            #define Q4P_S(K) { float v = xs.p##K[i]; a0.v##K = fma(wv0, v, a0.v##K); a1.v##K = fma(wv1, v, a1.v##K); }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_iq4_xs_decode_u32(
    uint q4, threadgroup const char* lut, float dl, thread float4& wl, thread float4& wh)
{
    wl = dl * float4(
        float(lut[q4 & 0xFu]), float(lut[(q4 >> 8u) & 0xFu]),
        float(lut[(q4 >> 16u) & 0xFu]), float(lut[(q4 >> 24u) & 0xFu]));
    wh = dl * float4(
        float(lut[(q4 >> 4u) & 0xFu]), float(lut[(q4 >> 12u) & 0xFu]),
        float(lut[(q4 >> 20u) & 0xFu]), float(lut[q4 >> 28u]));
}

inline float q4p_iq4_xs_f4_dot(float4 wl, float4 wh, float4 xl, float4 xh) {
    float4 s = fma(wh, xh, wl * xl);
    return (s.x + s.y) + (s.z + s.w);
}

inline void q4p_iq4_xs_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        uint hl = lane & 15u, sub_off = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 136ul;
            float d0 = float(*(device const half*)(blk0));
            uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), k_base = b * 256u;
            for (uint pair = 0u; pair < 4u; ++pair) {
                uint ib = pair * 2u + sub_off;
                float dl0 = d0 * float(int(((uint(blk0[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                uchar q0 = blk0[8u + ib * 16u + hl];
                uint il = k_base + ib * 32u + hl, ih = il + 16u;
                float w0l = dl0 * float(lut[q0 & 0x0Fu]), w0h = dl0 * float(lut[q0 >> 4u]);
                if (il < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0l, xs.p##K[il], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint q_byte = (lane & 3u) << 2u;
    for (uint b = lane >> 2u; b < blocks; b += 8u) {
        device const uchar* blk0 = r0 + ulong(b) * 136ul;
        float d0 = float(*(device const half*)(blk0));
        uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sl0 = *(device const uint*)(blk0 + 4u);
        device const uchar* qs0 = blk0 + 8u + q_byte;
        uint k_base = b * 256u + q_byte;
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint x_idx = k_base + ib * 32u;
            float dl0 = d0 * float(int(((sl0 >> (4u * ib)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
            float4 wl0, wh0;
            q4p_iq4_xs_decode_u32(*(device const uint*)(qs0 + ib * 16u), lut, dl0, wl0, wh0);
            #define Q4P_S(K) { \
                float4 xl = *(device const float4*)(xs.p##K + x_idx), xh = *(device const float4*)(xs.p##K + x_idx + 16u); \
                a0.v##K += q4p_iq4_xs_f4_dot(wl0, wh0, xl, xh); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_iq4_xs_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, threadgroup const char* lut,
    thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 7u) != 0u || (in_dim & 255u) != 0u) {
        uint hl = lane & 15u, sub_off = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 136ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), d1 = float(*(device const half*)(blk1));
            uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sh1 = uint(*(device const ushort*)(blk1 + 2u));
            uint k_base = b * 256u;
            for (uint pair = 0u; pair < 4u; ++pair) {
                uint ib = pair * 2u + sub_off;
                float dl0 = d0 * float(int(((uint(blk0[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                float dl1 = d1 * float(int(((uint(blk1[4u + pair]) >> (4u * sub_off)) & 0x0Fu) | (((sh1 >> (2u * ib)) & 0x03u) << 4u)) - 32);
                uchar q0 = blk0[8u + ib * 16u + hl], q1 = blk1[8u + ib * 16u + hl];
                uint il = k_base + ib * 32u + hl, ih = il + 16u;
                float w0l = dl0 * float(lut[q0 & 0x0Fu]), w1l = dl1 * float(lut[q1 & 0x0Fu]);
                float w0h = dl0 * float(lut[q0 >> 4u]),   w1h = dl1 * float(lut[q1 >> 4u]);
                if (il < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[il]; a0.v##K = fma(w0l, v, a0.v##K); a1.v##K = fma(w1l, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[ih]; a0.v##K = fma(w0h, v, a0.v##K); a1.v##K = fma(w1h, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint q_byte = (lane & 3u) << 2u;
    for (uint b = lane >> 2u; b < blocks; b += 8u) {
        ulong boff = ulong(b) * 136ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0)), d1 = float(*(device const half*)(blk1));
        uint sh0 = uint(*(device const ushort*)(blk0 + 2u)), sh1 = uint(*(device const ushort*)(blk1 + 2u));
        uint sl0 = *(device const uint*)(blk0 + 4u), sl1 = *(device const uint*)(blk1 + 4u);
        device const uchar* qs0 = blk0 + 8u + q_byte;
        device const uchar* qs1 = blk1 + 8u + q_byte;
        uint k_base = b * 256u + q_byte;
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint x_idx = k_base + ib * 32u, sl_sh = 4u * ib, sh_sh = 2u * ib;
            float dl0 = d0 * float(int(((sl0 >> sl_sh) & 0x0Fu) | (((sh0 >> sh_sh) & 0x03u) << 4u)) - 32);
            float dl1 = d1 * float(int(((sl1 >> sl_sh) & 0x0Fu) | (((sh1 >> sh_sh) & 0x03u) << 4u)) - 32);
            float4 wl0, wh0, wl1, wh1;
            q4p_iq4_xs_decode_u32(*(device const uint*)(qs0 + ib * 16u), lut, dl0, wl0, wh0);
            q4p_iq4_xs_decode_u32(*(device const uint*)(qs1 + ib * 16u), lut, dl1, wl1, wh1);
            #define Q4P_S(K) { \
                float4 xl = *(device const float4*)(xs.p##K + x_idx), xh = *(device const float4*)(xs.p##K + x_idx + 16u); \
                a0.v##K += q4p_iq4_xs_f4_dot(wl0, wh0, xl, xh); \
                a1.v##K += q4p_iq4_xs_f4_dot(wl1, wh1, xl, xh); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q4_k_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 144ul;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            uint sl0, sh0, ml0, mh0;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uchar q0 = blk0[16u + ch * 32u + lane];
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), float(q0 & 0x0Fu), -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), float(q0 >> 4u), -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                if (il < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0l, xs.p##K[il], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 144ul;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        uint sl0, sh0, ml0, mh0;
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        device const uchar* qs0 = blk0 + 16u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float2 w0l = fma(ds0l, float2(float(q0 & 0x0Fu), float((q0 >> 8u) & 0x0Fu)), dm0l);
            float2 w0h = fma(ds0h, float2(float((q0 >> 4u) & 0x0Fu), float(q0 >> 12u)), dm0h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q4_k_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 144ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
            uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u;
                uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
                uchar q0 = blk0[16u + ch * 32u + lane], q1 = blk1[16u + ch * 32u + lane];
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), float(q0 & 0x0Fu), -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), float(q0 >> 4u), -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                float w1l = fma(d1 * float((sc1 >> s) & 0xFFu), float(q1 & 0x0Fu), -(dm1 * float((mn1 >> s) & 0xFFu)));
                float w1h = fma(d1 * float((sc1 >> (s + 8u)) & 0xFFu), float(q1 >> 4u), -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                if (il < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[il]; a0.v##K = fma(w0l, v, a0.v##K); a1.v##K = fma(w1l, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[ih]; a0.v##K = fma(w0h, v, a0.v##K); a1.v##K = fma(w1h, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 144ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
        uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
        device const uchar* qs0 = blk0 + 16u + hl2;
        device const uchar* qs1 = blk1 + 16u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            ushort q1 = *(device const ushort*)(qs1 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float ds1l = d1 * float((sc1 >> s) & 0xFFu), ds1h = d1 * float((sc1 >> (s + 8u)) & 0xFFu);
            float dm1l = -(dm1 * float((mn1 >> s) & 0xFFu)), dm1h = -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu));
            float2 w0l = fma(ds0l, float2(float(q0 & 0x0Fu), float((q0 >> 8u) & 0x0Fu)), dm0l);
            float2 w0h = fma(ds0h, float2(float((q0 >> 4u) & 0x0Fu), float(q0 >> 12u)), dm0h);
            float2 w1l = fma(ds1l, float2(float(q1 & 0x0Fu), float((q1 >> 8u) & 0x0Fu)), dm1l);
            float2 w1h = fma(ds1h, float2(float((q1 >> 4u) & 0x0Fu), float(q1 >> 12u)), dm1h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
                a1.v##K = fma(w1l.x, xl.x, fma(w1l.y, xl.y, fma(w1h.x, xh.x, fma(w1h.y, xh.y, a1.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q5_k_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 176ul;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            uint sl0, sh0, ml0, mh0;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            uchar qh0 = blk0[16u + lane];
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, u1 = 1u << (ch * 2u), u2 = u1 << 1u;
                uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uchar q0 = blk0[48u + ch * 32u + lane];
                float q0l = float((q0 & 0x0Fu) + (((qh0 & u1) != 0u) ? 16u : 0u));
                float q0h = float((q0 >> 4u)   + (((qh0 & u2) != 0u) ? 16u : 0u));
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), q0l, -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), q0h, -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                if (il < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0l, xs.p##K[il], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { a0.v##K = fma(w0h, xs.p##K[ih], a0.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 176ul;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        uint sl0, sh0, ml0, mh0;
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        uint qh0 = uint(*(device const ushort*)(blk0 + 16u + hl2));
        device const uchar* qs0 = blk0 + 48u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u, qhs = ch * 2u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float2 q0l = float2(float((q0 & 0x0Fu) | (((qh0 >> qhs) & 1u) << 4u)), float(((q0 >> 8u) & 0x0Fu) | (((qh0 >> (qhs + 8u)) & 1u) << 4u)));
            float2 q0h = float2(float(((q0 >> 4u) & 0x0Fu) | (((qh0 >> (qhs + 1u)) & 1u) << 4u)), float((q0 >> 12u) | (((qh0 >> (qhs + 9u)) & 1u) << 4u)));
            float2 w0l = fma(ds0l, q0l, dm0l), w0h = fma(ds0h, q0h, dm0h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q5_k_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 176ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
            float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
            uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
            q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
            q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
            uchar qh0 = blk0[16u + lane], qh1 = blk1[16u + lane];
            uint k_base = b * 256u;
            #pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint s = (ch & 1u) * 16u, u1 = 1u << (ch * 2u), u2 = u1 << 1u;
                uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
                uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
                uchar q0 = blk0[48u + ch * 32u + lane], q1 = blk1[48u + ch * 32u + lane];
                float q0l = float((q0 & 0x0Fu) + (((qh0 & u1) != 0u) ? 16u : 0u));
                float q0h = float((q0 >> 4u)   + (((qh0 & u2) != 0u) ? 16u : 0u));
                float q1l = float((q1 & 0x0Fu) + (((qh1 & u1) != 0u) ? 16u : 0u));
                float q1h = float((q1 >> 4u)   + (((qh1 & u2) != 0u) ? 16u : 0u));
                float w0l = fma(d0 * float((sc0 >> s) & 0xFFu), q0l, -(dm0 * float((mn0 >> s) & 0xFFu)));
                float w0h = fma(d0 * float((sc0 >> (s + 8u)) & 0xFFu), q0h, -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu)));
                float w1l = fma(d1 * float((sc1 >> s) & 0xFFu), q1l, -(dm1 * float((mn1 >> s) & 0xFFu)));
                float w1h = fma(d1 * float((sc1 >> (s + 8u)) & 0xFFu), q1h, -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu)));
                uint il = k_base + ch * 64u + lane, ih = il + 32u;
                if (il < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[il]; a0.v##K = fma(w0l, v, a0.v##K); a1.v##K = fma(w1l, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
                if (ih < in_dim) {
                    #define Q4P_S(K) { float v = xs.p##K[ih]; a0.v##K = fma(w0h, v, a0.v##K); a1.v##K = fma(w1h, v, a1.v##K); }
                    Q4P_FOR8(Q4P_S)
                    #undef Q4P_S
                }
            }
        }
        return;
    }
    uint hl2 = (lane & 15u) << 1u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 176ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0)), dm0 = float(*(device const half*)(blk0 + 2u));
        float d1 = float(*(device const half*)(blk1)), dm1 = float(*(device const half*)(blk1 + 2u));
        uint sl0, sh0, ml0, mh0, sl1, sh1, ml1, mh1;
        q4p_unpack_k4_scales(blk0, sl0, sh0, ml0, mh0);
        q4p_unpack_k4_scales(blk1, sl1, sh1, ml1, mh1);
        uint qh0 = uint(*(device const ushort*)(blk0 + 16u + hl2));
        uint qh1 = uint(*(device const ushort*)(blk1 + 16u + hl2));
        device const uchar* qs0 = blk0 + 48u + hl2;
        device const uchar* qs1 = blk1 + 48u + hl2;
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            uint il = k_base + ch * 64u, s = (ch & 1u) * 16u, qhs = ch * 2u;
            uint sc0 = (ch < 2u) ? sl0 : sh0, mn0 = (ch < 2u) ? ml0 : mh0;
            uint sc1 = (ch < 2u) ? sl1 : sh1, mn1 = (ch < 2u) ? ml1 : mh1;
            ushort q0 = *(device const ushort*)(qs0 + ch * 32u);
            ushort q1 = *(device const ushort*)(qs1 + ch * 32u);
            float ds0l = d0 * float((sc0 >> s) & 0xFFu), ds0h = d0 * float((sc0 >> (s + 8u)) & 0xFFu);
            float dm0l = -(dm0 * float((mn0 >> s) & 0xFFu)), dm0h = -(dm0 * float((mn0 >> (s + 8u)) & 0xFFu));
            float ds1l = d1 * float((sc1 >> s) & 0xFFu), ds1h = d1 * float((sc1 >> (s + 8u)) & 0xFFu);
            float dm1l = -(dm1 * float((mn1 >> s) & 0xFFu)), dm1h = -(dm1 * float((mn1 >> (s + 8u)) & 0xFFu));
            float2 q0l = float2(float((q0 & 0x0Fu) | (((qh0 >> qhs) & 1u) << 4u)), float(((q0 >> 8u) & 0x0Fu) | (((qh0 >> (qhs + 8u)) & 1u) << 4u)));
            float2 q0h = float2(float(((q0 >> 4u) & 0x0Fu) | (((qh0 >> (qhs + 1u)) & 1u) << 4u)), float((q0 >> 12u) | (((qh0 >> (qhs + 9u)) & 1u) << 4u)));
            float2 q1l = float2(float((q1 & 0x0Fu) | (((qh1 >> qhs) & 1u) << 4u)), float(((q1 >> 8u) & 0x0Fu) | (((qh1 >> (qhs + 8u)) & 1u) << 4u)));
            float2 q1h = float2(float(((q1 >> 4u) & 0x0Fu) | (((qh1 >> (qhs + 1u)) & 1u) << 4u)), float((q1 >> 12u) | (((qh1 >> (qhs + 9u)) & 1u) << 4u)));
            float2 w0l = fma(ds0l, q0l, dm0l), w0h = fma(ds0h, q0h, dm0h);
            float2 w1l = fma(ds1l, q1l, dm1l), w1h = fma(ds1h, q1h, dm1h);
            #define Q4P_S(K) { \
                float2 xl = *(device const float2*)(xs.p##K + il), xh = *(device const float2*)(xs.p##K + il + 32u); \
                a0.v##K = fma(w0l.x, xl.x, fma(w0l.y, xl.y, fma(w0h.x, xh.x, fma(w0h.y, xh.y, a0.v##K)))); \
                a1.v##K = fma(w1l.x, xl.x, fma(w1l.y, xl.y, fma(w1h.x, xh.x, fma(w1h.y, xh.y, a1.v##K)))); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q6_k_decode_half(
    device const uchar* blk, uint half_idx, uint hl2, uint is, float d,
    thread float4& w_even, thread float4& w_odd)
{
    device const uchar* ql = blk + half_idx * 64u + hl2;
    ushort qll = *(device const ushort*)(ql);
    ushort qlh = *(device const ushort*)(ql + 32u);
    ushort qhb = *(device const ushort*)(blk + 128u + half_idx * 32u + hl2);
    device const uchar* sc = blk + 192u + half_idx * 8u + is;
    float s0 = d * float(as_type<char>(sc[0u])), s2 = d * float(as_type<char>(sc[2u]));
    float s4 = d * float(as_type<char>(sc[4u])), s6 = d * float(as_type<char>(sc[6u]));
    w_even = float4(
        s0 * float(int((qll & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32),
        s2 * float(int((qlh & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32),
        s4 * float(int(((qll >> 4u) & 0x0Fu) | (((qhb >> 4u) & 3u) << 4u)) - 32),
        s6 * float(int(((qlh >> 4u) & 0x0Fu) | (((qhb >> 6u) & 3u) << 4u)) - 32));
    w_odd = float4(
        s0 * float(int(((qll >> 8u) & 0x0Fu) | (((qhb >> 8u) & 3u) << 4u)) - 32),
        s2 * float(int(((qlh >> 8u) & 0x0Fu) | (((qhb >> 10u) & 3u) << 4u)) - 32),
        s4 * float(int((qll >> 12u) | (((qhb >> 12u) & 3u) << 4u)) - 32),
        s6 * float(int((qlh >> 12u) | (((qhb >> 14u) & 3u) << 4u)) - 32));
}

inline void q4p_q6_k_dot1_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0)
{
    a0 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        uint is = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            device const uchar* blk0 = r0 + ulong(b) * 210ul;
            float d0 = float(*(device const half*)(blk0 + 208u));
            uint k_base = b * 256u;
            for (uint h = 0u; h < 2u; ++h) {
                uint h_base = k_base + h * 128u, i0 = h_base + lane;
                uchar ql0a = blk0[h * 64u + lane], ql0b = blk0[h * 64u + lane + 32u], qh0 = blk0[128u + h * 32u + lane];
                device const uchar* sc0 = blk0 + 192u + h * 8u + is;
                float4 w0 = d0 * float4(
                    float(as_type<char>(sc0[0u])) * float(int((ql0a & 0x0Fu) | (((qh0 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[2u])) * float(int((ql0b & 0x0Fu) | (((qh0 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[4u])) * float(int((ql0a >> 4u)   | (((qh0 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[6u])) * float(int((ql0b >> 4u)   | (((qh0 >> 6u) & 3u) << 4u)) - 32));
                #define Q4P_S(K) { \
                    float4 xv = float4( \
                        (i0 < in_dim) ? xs.p##K[i0] : 0.0f, (i0 + 32u < in_dim) ? xs.p##K[i0 + 32u] : 0.0f, \
                        (i0 + 64u < in_dim) ? xs.p##K[i0 + 64u] : 0.0f, (i0 + 96u < in_dim) ? xs.p##K[i0 + 96u] : 0.0f); \
                    a0.v##K += dot(w0, xv); \
                }
                Q4P_FOR8(Q4P_S)
                #undef Q4P_S
            }
        }
        return;
    }
    uint hl = lane & 15u, hl2 = hl << 1u, is = hl >> 3u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        device const uchar* blk0 = r0 + ulong(b) * 210ul;
        float d0 = float(*(device const half*)(blk0 + 208u));
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint i0 = k_base + h * 128u;
            float4 w0e, w0o;
            q4p_q6_k_decode_half(blk0, h, hl2, is, d0, w0e, w0o);
            #define Q4P_S(K) { \
                device const float* xt = xs.p##K + i0; \
                float2 x0 = *(device const float2*)(xt), x1 = *(device const float2*)(xt + 32u); \
                float2 x2 = *(device const float2*)(xt + 64u), x3 = *(device const float2*)(xt + 96u); \
                float4 p0 = fma(w0o, float4(x0.y, x1.y, x2.y, x3.y), w0e * float4(x0.x, x1.x, x2.x, x3.x)); \
                a0.v##K += (p0.x + p0.y) + (p0.z + p0.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

inline void q4p_q6_k_dot2_8tok_nosum(
    thread const Q4pX8& xs, uint nt, device const uchar* r0, device const uchar* r1,
    uint blocks, uint in_dim, uint lane, thread Q4pAcc8& a0, thread Q4pAcc8& a1)
{
    a0 = Q4P_ZERO8; a1 = Q4P_ZERO8;
    if ((blocks & 1u) != 0u || (in_dim & 255u) != 0u) {
        uint is = lane >> 4u;
        for (uint b = 0u; b < blocks; ++b) {
            ulong boff = ulong(b) * 210ul;
            device const uchar* blk0 = r0 + boff;
            device const uchar* blk1 = r1 + boff;
            float d0 = float(*(device const half*)(blk0 + 208u)), d1 = float(*(device const half*)(blk1 + 208u));
            uint k_base = b * 256u;
            for (uint h = 0u; h < 2u; ++h) {
                uint h_base = k_base + h * 128u, i0 = h_base + lane;
                uchar ql0a = blk0[h * 64u + lane], ql0b = blk0[h * 64u + lane + 32u], qh0 = blk0[128u + h * 32u + lane];
                uchar ql1a = blk1[h * 64u + lane], ql1b = blk1[h * 64u + lane + 32u], qh1 = blk1[128u + h * 32u + lane];
                device const uchar* sc0 = blk0 + 192u + h * 8u + is;
                device const uchar* sc1 = blk1 + 192u + h * 8u + is;
                float4 w0 = d0 * float4(
                    float(as_type<char>(sc0[0u])) * float(int((ql0a & 0x0Fu) | (((qh0 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[2u])) * float(int((ql0b & 0x0Fu) | (((qh0 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[4u])) * float(int((ql0a >> 4u)   | (((qh0 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc0[6u])) * float(int((ql0b >> 4u)   | (((qh0 >> 6u) & 3u) << 4u)) - 32));
                float4 w1 = d1 * float4(
                    float(as_type<char>(sc1[0u])) * float(int((ql1a & 0x0Fu) | (((qh1 >> 0u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[2u])) * float(int((ql1b & 0x0Fu) | (((qh1 >> 2u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[4u])) * float(int((ql1a >> 4u)   | (((qh1 >> 4u) & 3u) << 4u)) - 32),
                    float(as_type<char>(sc1[6u])) * float(int((ql1b >> 4u)   | (((qh1 >> 6u) & 3u) << 4u)) - 32));
                #define Q4P_S(K) { \
                    float4 xv = float4( \
                        (i0 < in_dim) ? xs.p##K[i0] : 0.0f, (i0 + 32u < in_dim) ? xs.p##K[i0 + 32u] : 0.0f, \
                        (i0 + 64u < in_dim) ? xs.p##K[i0 + 64u] : 0.0f, (i0 + 96u < in_dim) ? xs.p##K[i0 + 96u] : 0.0f); \
                    a0.v##K += dot(w0, xv); a1.v##K += dot(w1, xv); \
                }
                Q4P_FOR8(Q4P_S)
                #undef Q4P_S
            }
        }
        return;
    }
    uint hl = lane & 15u, hl2 = hl << 1u, is = hl >> 3u;
    for (uint b = lane >> 4u; b < blocks; b += 2u) {
        ulong boff = ulong(b) * 210ul;
        device const uchar* blk0 = r0 + boff;
        device const uchar* blk1 = r1 + boff;
        float d0 = float(*(device const half*)(blk0 + 208u)), d1 = float(*(device const half*)(blk1 + 208u));
        uint k_base = b * 256u + hl2;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            uint i0 = k_base + h * 128u;
            float4 w0e, w0o, w1e, w1o;
            q4p_q6_k_decode_half(blk0, h, hl2, is, d0, w0e, w0o);
            q4p_q6_k_decode_half(blk1, h, hl2, is, d1, w1e, w1o);
            #define Q4P_S(K) { \
                device const float* xt = xs.p##K + i0; \
                float2 x0 = *(device const float2*)(xt), x1 = *(device const float2*)(xt + 32u); \
                float2 x2 = *(device const float2*)(xt + 64u), x3 = *(device const float2*)(xt + 96u); \
                float4 xe = float4(x0.x, x1.x, x2.x, x3.x), xo = float4(x0.y, x1.y, x2.y, x3.y); \
                float4 p0 = fma(w0o, xo, w0e * xe), p1 = fma(w1o, xo, w1e * xe); \
                a0.v##K += (p0.x + p0.y) + (p0.z + p0.w); \
                a1.v##K += (p1.x + p1.y) + (p1.z + p1.w); \
            }
            Q4P_FOR8(Q4P_S)
            #undef Q4P_S
        }
    }
}

// --- Expert-Grouped MoE gate_up_swiglu kernels: grid=(ceil(ffn/2), num_experts), tg=(32, 2) ---
// Each SIMD-group processes 1 row x 8 tokens per micro-batch (reads gate & up weights ONCE per 8 tokens).

#define Q4P_GU_RED(K) { g.v##K = simd_sum(g.v##K); u.v##K = simd_sum(u.v##K); }
#define Q4P_GU_ST(K)  { MoeHidden[ulong(tk##K * p.top_k + sl##K) * ulong(p.ffn_dim) + ulong(row)] = q4p_silu(g.v##K) * u.v##K; }

#define DEFINE_Q4P_MOE_GATE_UP_GROUPED(NAME, WTYPE, SETUP_LUT, ROW_OFF_EXPR, DOT_CALL) \
kernel void NAME( \
    device const float* Cur [[buffer(0)]], \
    device const WTYPE* GateSlab [[buffer(1)]], \
    device const WTYPE* UpSlab [[buffer(2)]], \
    device const uint* ExpCounts [[buffer(3)]], \
    device const uint* ExpOffsets [[buffer(4)]], \
    device const uint* AssignTok [[buffer(5)]], \
    device const uint* AssignSlot [[buffer(6)]], \
    device float* MoeHidden [[buffer(7)]], \
    constant Q4pMoeGateUpGroupParams& p [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    SETUP_LUT \
    uint row = tgid.x * 2u + tptg.y; \
    if (row >= p.ffn_dim) { return; } \
    uint start = ExpOffsets[eid]; \
    ulong row_off = ROW_OFF_EXPR; \
    device const WTYPE* gp = GateSlab + row_off; \
    device const WTYPE* up = UpSlab + row_off; \
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) { \
        uint nt = min(8u, cnt - t0); \
        uint tk0 = AssignTok[start + t0], sl0 = AssignSlot[start + t0]; \
        uint tk1 = (nt > 1u) ? AssignTok[start + t0 + 1u] : tk0, sl1 = (nt > 1u) ? AssignSlot[start + t0 + 1u] : sl0; \
        uint tk2 = (nt > 2u) ? AssignTok[start + t0 + 2u] : tk0, sl2 = (nt > 2u) ? AssignSlot[start + t0 + 2u] : sl0; \
        uint tk3 = (nt > 3u) ? AssignTok[start + t0 + 3u] : tk0, sl3 = (nt > 3u) ? AssignSlot[start + t0 + 3u] : sl0; \
        uint tk4 = (nt > 4u) ? AssignTok[start + t0 + 4u] : tk0, sl4 = (nt > 4u) ? AssignSlot[start + t0 + 4u] : sl0; \
        uint tk5 = (nt > 5u) ? AssignTok[start + t0 + 5u] : tk0, sl5 = (nt > 5u) ? AssignSlot[start + t0 + 5u] : sl0; \
        uint tk6 = (nt > 6u) ? AssignTok[start + t0 + 6u] : tk0, sl6 = (nt > 6u) ? AssignSlot[start + t0 + 6u] : sl0; \
        uint tk7 = (nt > 7u) ? AssignTok[start + t0 + 7u] : tk0, sl7 = (nt > 7u) ? AssignSlot[start + t0 + 7u] : sl0; \
        Q4pX8 xs = { \
            Cur + ulong(tk0) * ulong(p.in_dim), Cur + ulong(tk1) * ulong(p.in_dim), \
            Cur + ulong(tk2) * ulong(p.in_dim), Cur + ulong(tk3) * ulong(p.in_dim), \
            Cur + ulong(tk4) * ulong(p.in_dim), Cur + ulong(tk5) * ulong(p.in_dim), \
            Cur + ulong(tk6) * ulong(p.in_dim), Cur + ulong(tk7) * ulong(p.in_dim) \
        }; \
        Q4pAcc8 g, u; \
        DOT_CALL; \
        Q4P_FOR8(Q4P_GU_RED) \
        if (tptg.x == 0u) { Q4P_FOR8(Q4P_GU_ST) } \
    } \
}

#define Q4P_NO_LUT
#define Q4P_IQ4_LUT \
    threadgroup char tg_lut[16]; \
    if (tptg.y == 0u && tptg.x < 16u) { tg_lut[tptg.x] = Q4P_KVALUES_IQ4NL[tptg.x]; } \
    threadgroup_barrier(mem_flags::mem_threadgroup);

DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_q4_k, uchar, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 144ul,
    q4p_q4_k_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_q5_k, uchar, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 176ul,
    q4p_q5_k_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_q6_k, uchar, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 210ul,
    q4p_q6_k_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_iq4_xs, uchar, Q4P_IQ4_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.blocks_per_row) * 136ul,
    q4p_iq4_xs_dot2_8tok_nosum(xs, nt, gp, up, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, g, u))
DEFINE_Q4P_MOE_GATE_UP_GROUPED(tv_q4p_moe_gate_up_grouped_f32, float, Q4P_NO_LUT,
    (ulong(eid) * ulong(p.ffn_dim) + ulong(row)) * ulong(p.in_dim),
    q4p_f32_dot2_8tok_nosum(xs, nt, gp, up, p.in_dim, tptg.x, g, u))

// --- Expert-Grouped MoE down kernels: grid=(ceil(hidden/2), num_experts), tg=(32, 2) ---
// Each SIMD-group processes 1 row x 8 tokens per micro-batch (8 scalar regs, reads down weights ONCE per 8 tokens).

#define Q4P_DN_RED(K) { a.v##K = simd_sum(a.v##K); }
#define Q4P_DN_ST(K)  { MoeSlotOut[ulong(idx##K) * ulong(p.out_dim) + ulong(row)] = a.v##K; }

#define DEFINE_Q4P_MOE_DOWN_GROUPED(NAME, WTYPE, SETUP_LUT, ROW_STRIDE_EXPR, DOT_CALL) \
kernel void NAME( \
    device const float* MoeHidden [[buffer(0)]], \
    device const WTYPE* DownSlab [[buffer(1)]], \
    device const uint* ExpCounts [[buffer(2)]], \
    device const uint* ExpOffsets [[buffer(3)]], \
    device const uint* AssignTok [[buffer(4)]], \
    device const uint* AssignSlot [[buffer(5)]], \
    device float* MoeSlotOut [[buffer(6)]], \
    constant Q4pMoeDownGroupParams& p [[buffer(7)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 tptg [[thread_position_in_threadgroup]]) \
{ \
    uint eid = tgid.y, cnt = ExpCounts[eid]; \
    if (cnt == 0u) { return; } \
    SETUP_LUT \
    uint row = tgid.x * 2u + tptg.y; \
    if (row >= p.out_dim) { return; } \
    uint start = ExpOffsets[eid]; \
    ulong row_stride = ROW_STRIDE_EXPR; \
    device const WTYPE* r0 = DownSlab + (ulong(eid) * ulong(p.out_dim) + ulong(row)) * row_stride; \
    for (uint t0 = 0u; t0 < cnt; t0 += 8u) { \
        uint nt = min(8u, cnt - t0); \
        uint idx0 = AssignTok[start + t0] * p.top_k + AssignSlot[start + t0]; \
        uint idx1 = (nt > 1u) ? (AssignTok[start + t0 + 1u] * p.top_k + AssignSlot[start + t0 + 1u]) : idx0; \
        uint idx2 = (nt > 2u) ? (AssignTok[start + t0 + 2u] * p.top_k + AssignSlot[start + t0 + 2u]) : idx0; \
        uint idx3 = (nt > 3u) ? (AssignTok[start + t0 + 3u] * p.top_k + AssignSlot[start + t0 + 3u]) : idx0; \
        uint idx4 = (nt > 4u) ? (AssignTok[start + t0 + 4u] * p.top_k + AssignSlot[start + t0 + 4u]) : idx0; \
        uint idx5 = (nt > 5u) ? (AssignTok[start + t0 + 5u] * p.top_k + AssignSlot[start + t0 + 5u]) : idx0; \
        uint idx6 = (nt > 6u) ? (AssignTok[start + t0 + 6u] * p.top_k + AssignSlot[start + t0 + 6u]) : idx0; \
        uint idx7 = (nt > 7u) ? (AssignTok[start + t0 + 7u] * p.top_k + AssignSlot[start + t0 + 7u]) : idx0; \
        Q4pX8 xs = { \
            MoeHidden + ulong(idx0) * ulong(p.in_dim), MoeHidden + ulong(idx1) * ulong(p.in_dim), \
            MoeHidden + ulong(idx2) * ulong(p.in_dim), MoeHidden + ulong(idx3) * ulong(p.in_dim), \
            MoeHidden + ulong(idx4) * ulong(p.in_dim), MoeHidden + ulong(idx5) * ulong(p.in_dim), \
            MoeHidden + ulong(idx6) * ulong(p.in_dim), MoeHidden + ulong(idx7) * ulong(p.in_dim) \
        }; \
        Q4pAcc8 a; \
        DOT_CALL; \
        Q4P_FOR8(Q4P_DN_RED) \
        if (tptg.x == 0u) { Q4P_FOR8(Q4P_DN_ST) } \
    } \
}

DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_q4_k, uchar, Q4P_NO_LUT,
    ulong(p.blocks_per_row) * 144ul,
    q4p_q4_k_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_q5_k, uchar, Q4P_NO_LUT,
    ulong(p.blocks_per_row) * 176ul,
    q4p_q5_k_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_q6_k, uchar, Q4P_NO_LUT,
    ulong(p.blocks_per_row) * 210ul,
    q4p_q6_k_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_iq4_xs, uchar, Q4P_IQ4_LUT,
    ulong(p.blocks_per_row) * 136ul,
    q4p_iq4_xs_dot1_8tok_nosum(xs, nt, r0, p.blocks_per_row, p.in_dim, tptg.x, tg_lut, a))
DEFINE_Q4P_MOE_DOWN_GROUPED(tv_q4p_moe_down_grouped_f32, float, Q4P_NO_LUT,
    ulong(p.in_dim),
    q4p_f32_dot1_8tok_nosum(xs, nt, r0, p.in_dim, tptg.x, a))

// --- Deterministic Weighted Slot Reduction + Shared Expert + HC Combine ---
// Grid: (ceil(hidden_size / 256), M, 1), Threadgroup: (256, 1, 1)
kernel void tv_q4p_moe_reduce_shexp_hc_64(
    device const float* MoeSlotOut [[buffer(0)]],
    device const float* TopWeights [[buffer(1)]],
    device const float* ShexpOut [[buffer(2)]],
    device const float* HcInject [[buffer(3)]],
    device float* ResHc [[buffer(4)]],
    constant Q4pMoeReduceParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint d = tgid.x * 256u + tid2.x;
    uint m = tgid.y;
    if (d >= p.hidden_size || m >= p.m_tokens) { return; }
    device const float* w = TopWeights + ulong(m) * ulong(p.top_k + 1u);
    float total = 0.0f;
    ulong base_slot = ulong(m) * ulong(p.top_k);
    for (uint s = 0u; s < p.top_k; ++s) {
        total = fma(w[s], MoeSlotOut[(base_slot + ulong(s)) * ulong(p.hidden_size) + ulong(d)], total);
    }
    total = fma(w[p.top_k], ShexpOut[ulong(m) * ulong(p.hidden_size) + ulong(d)], total);
    device const float* inj = HcInject + ulong(m) * ulong(p.hc_count);
    ulong res_base = ulong(m) * ulong(p.hc_count) * ulong(p.hidden_size) + ulong(d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        float hw = 2.0f * q4p_sigmoid(inj[c]);
        ResHc[res_base + ulong(c) * ulong(p.hidden_size)] =
            fma(hw, total, ResHc[res_base + ulong(c) * ulong(p.hidden_size)]);
    }
}
"#;
