//! Pure Metal 2.4/3.0 MSL shader library for GPU-resident `dspark` (Block-8 DFlash +
//! Markov RNN head) speculative drafting attached to `MetalResidentInkling2Session`.
//!
//! Compatible across Apple Silicon Apple8 (M2 Max 32 GB) through Metal 4 (M5 Max 128 GB):
//! zero `bfloat` or Apple9-only features.

#![allow(dead_code)]

/// Maximum DSpark draft block size supported (`[anchor, mask_1..mask_7]`).
pub const MAX_DSPARK_BLOCK_SIZE: usize = 8;

/// Builds the complete MSL source by composing shared Metal primitives with DSpark kernels.
pub fn build_inkling2_dspark_msl_source() -> String {
    crate::metal_shared_msl::compose_msl_with_shared(MSL_INKLING2_DSPARK_BODY)
}

const MSL_INKLING2_DSPARK_BODY: &str = r#"
// --- Parameter structs ---

struct DspCtxMixParams {
    uint n_embd;
    uint n_target;
    uint batch_m;
    float eps;
};

struct DspGemmQ8Params {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint batch_m;
    uint x_tok_stride;
    uint out_tok_stride;
    uint _pad0;
    uint _pad1;
};

struct DspKvInjectParams {
    uint n_head_kv;
    uint head_dim;
    uint start_pos;
    uint batch_m;
    float eps;
    float rope_theta;
    uint _pad0;
    uint _pad1;
};

struct DspBlockBuildParams {
    uint n_embd;
    uint blocks;
    uint block_size;
    float eps;
};

struct DspRmsNormParams {
    uint n_embd;
    uint batch_m;
    float eps;
    uint _pad0;
};

struct DspQkNormRopeParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint block_size;
    uint anchor_pos;
    float eps;
    float rope_theta;
    uint _pad0;
};

struct DspAttnParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint block_size;
    uint ctx_start;
    uint ctx_end;
    float qk_scale;
    uint _pad0;
};

struct DspSwiGluParams {
    uint in_dim;
    uint n_ff;
    uint blocks;
    uint block_size;
};

struct DspLmHeadF16Params {
    uint in_dim;
    uint vocab_size;
    uint blocks;
    uint n_draft;
};

struct DspMarkovPackParams {
    uint n_embd;
    uint rank;
    uint draft_idx;
    uint _pad0;
};

struct DspJointProjParams {
    uint in_dim;
    uint out_dim;
    uint _pad0;
    uint _pad1;
};

struct DspW2ArgmaxParams {
    uint rank;
    uint vocab_size;
    uint blocks;
    uint draft_idx;
    uint n_groups;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct DspArgmax2Params {
    uint n_groups;
    uint out_slot;
    uint _pad0;
    uint _pad1;
};

// --- Kernels ---

// 1) Context feature mix + RMSNorm: out[m] = rms_norm(sum_t mix[t] * taps[m, t]) * norm_w.
// Grid: batch_m TGs of 256 threads.
kernel void tv_dsp_ctx_mix_norm(
    device const float* Taps [[buffer(0)]],
    device const float* MixW [[buffer(1)]],
    device const float* NormW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant DspCtxMixParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (m >= p.batch_m) { return; }
    threadgroup float sg_sq[8];
    device const float* tap_m = Taps + ulong(m) * ulong(p.n_target * p.n_embd);
    device float* dst = Out + ulong(m) * ulong(p.n_embd);

    float sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float acc = 0.0f;
        for (uint t = 0u; t < p.n_target; ++t) {
            acc = fma(MixW[t], tap_m[ulong(t) * ulong(p.n_embd) + i], acc);
        }
        dst[i] = acc;
        sq = fma(acc, acc, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { total += sg_sq[g]; }
    float inv = rsqrt(total / float(p.n_embd) + p.eps);
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = dst[i] * inv * NormW[i];
    }
}

// 2) Zero-spill batched Q8_0 GEMM (M<=8): reads W ONCE across all M tokens! 4 rows/TG.
kernel void tv_dsp_gemm_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant DspGemmQ8Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }

    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* row_ptr = W + ulong(row) * row_bytes;
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    ulong xs = ulong(p.x_tok_stride);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if (p.batch_m == 4u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])) * d;
            float4 w1 = float4(char4(qp[1])) * d;
            ulong kb = ulong(b * 32u + x_off);
            a0 += tv_q8_dot_pair(w0, w1, X + kb);
            a1 += tv_q8_dot_pair(w0, w1, X + xs + kb);
            a2 += tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb);
            a3 += tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb);
        }
    } else if (p.batch_m == 8u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])) * d;
            float4 w1 = float4(char4(qp[1])) * d;
            ulong kb = ulong(b * 32u + x_off);
            a0 += tv_q8_dot_pair(w0, w1, X + kb);
            a1 += tv_q8_dot_pair(w0, w1, X + xs + kb);
            a2 += tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb);
            a3 += tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb);
            a4 += tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb);
            a5 += tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb);
            a6 += tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb);
            a7 += tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 8u <= p.in_dim) {
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0])) * d;
                float4 w1 = float4(char4(qp[1])) * d;
                ulong kb = ulong(k_base);
                a0 += tv_q8_dot_pair(w0, w1, X + kb);
                if (p.batch_m > 1u) { a1 += tv_q8_dot_pair(w0, w1, X + xs + kb); }
                if (p.batch_m > 2u) { a2 += tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb); }
                if (p.batch_m > 3u) { a3 += tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb); }
                if (p.batch_m > 4u) { a4 += tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb); }
                if (p.batch_m > 5u) { a5 += tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb); }
                if (p.batch_m > 6u) { a6 += tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb); }
                if (p.batch_m > 7u) { a7 += tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb); }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < p.in_dim) {
                        float wv = d * float(as_type<char>(blk[q_off + j]));
                        a0 = fma(wv, X[idx], a0);
                        if (p.batch_m > 1u) { a1 = fma(wv, X[xs + idx], a1); }
                        if (p.batch_m > 2u) { a2 = fma(wv, X[2ul * xs + idx], a2); }
                        if (p.batch_m > 3u) { a3 = fma(wv, X[3ul * xs + idx], a3); }
                        if (p.batch_m > 4u) { a4 = fma(wv, X[4ul * xs + idx], a4); }
                        if (p.batch_m > 5u) { a5 = fma(wv, X[5ul * xs + idx], a5); }
                        if (p.batch_m > 6u) { a6 = fma(wv, X[6ul * xs + idx], a6); }
                        if (p.batch_m > 7u) { a7 = fma(wv, X[7ul * xs + idx], a7); }
                    }
                }
            }
        }
    }

    ulong os = ulong(p.out_tok_stride);
    #define DSP_STORE(M_IDX, REG) \
        if (p.batch_m > (M_IDX)) { \
            float r = simd_sum(REG); \
            if (lane == 0u) { Out[ulong(M_IDX) * os + ulong(row)] = r; } \
        }
    DSP_STORE(0u, a0)
    DSP_STORE(1u, a1)
    DSP_STORE(2u, a2)
    DSP_STORE(3u, a3)
    DSP_STORE(4u, a4)
    DSP_STORE(5u, a5)
    DSP_STORE(6u, a6)
    DSP_STORE(7u, a7)
    #undef DSP_STORE
}

// 2b) Zero-spill batched Q8_0 GEMM + residual add.
kernel void tv_dsp_gemm_q8_0_res(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* Res [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant DspGemmQ8Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }

    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* row_ptr = W + ulong(row) * row_bytes;
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    ulong xs = ulong(p.x_tok_stride);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if (p.batch_m == 4u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])) * d;
            float4 w1 = float4(char4(qp[1])) * d;
            ulong kb = ulong(b * 32u + x_off);
            a0 += tv_q8_dot_pair(w0, w1, X + kb);
            a1 += tv_q8_dot_pair(w0, w1, X + xs + kb);
            a2 += tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb);
            a3 += tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb);
        }
    } else if (p.batch_m == 8u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])) * d;
            float4 w1 = float4(char4(qp[1])) * d;
            ulong kb = ulong(b * 32u + x_off);
            a0 += tv_q8_dot_pair(w0, w1, X + kb);
            a1 += tv_q8_dot_pair(w0, w1, X + xs + kb);
            a2 += tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb);
            a3 += tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb);
            a4 += tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb);
            a5 += tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb);
            a6 += tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb);
            a7 += tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 8u <= p.in_dim) {
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0])) * d;
                float4 w1 = float4(char4(qp[1])) * d;
                ulong kb = ulong(k_base);
                a0 += tv_q8_dot_pair(w0, w1, X + kb);
                if (p.batch_m > 1u) { a1 += tv_q8_dot_pair(w0, w1, X + xs + kb); }
                if (p.batch_m > 2u) { a2 += tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb); }
                if (p.batch_m > 3u) { a3 += tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb); }
                if (p.batch_m > 4u) { a4 += tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb); }
                if (p.batch_m > 5u) { a5 += tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb); }
                if (p.batch_m > 6u) { a6 += tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb); }
                if (p.batch_m > 7u) { a7 += tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb); }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < p.in_dim) {
                        float wv = d * float(as_type<char>(blk[q_off + j]));
                        a0 = fma(wv, X[idx], a0);
                        if (p.batch_m > 1u) { a1 = fma(wv, X[xs + idx], a1); }
                        if (p.batch_m > 2u) { a2 = fma(wv, X[2ul * xs + idx], a2); }
                        if (p.batch_m > 3u) { a3 = fma(wv, X[3ul * xs + idx], a3); }
                        if (p.batch_m > 4u) { a4 = fma(wv, X[4ul * xs + idx], a4); }
                        if (p.batch_m > 5u) { a5 = fma(wv, X[5ul * xs + idx], a5); }
                        if (p.batch_m > 6u) { a6 = fma(wv, X[6ul * xs + idx], a6); }
                        if (p.batch_m > 7u) { a7 = fma(wv, X[7ul * xs + idx], a7); }
                    }
                }
            }
        }
    }

    ulong os = ulong(p.out_tok_stride);
    #define DSP_STORE_RES(M_IDX, REG) \
        if (p.batch_m > (M_IDX)) { \
            float r = simd_sum(REG); \
            if (lane == 0u) { \
                ulong idx = ulong(M_IDX) * os + ulong(row); \
                Out[idx] = r + Res[idx]; \
            } \
        }
    DSP_STORE_RES(0u, a0)
    DSP_STORE_RES(1u, a1)
    DSP_STORE_RES(2u, a2)
    DSP_STORE_RES(3u, a3)
    DSP_STORE_RES(4u, a4)
    DSP_STORE_RES(5u, a5)
    DSP_STORE_RES(6u, a6)
    DSP_STORE_RES(7u, a7)
    #undef DSP_STORE_RES
}

// 3) Context K per-head RMSNorm + NeoX RoPE + FP16 KV cache store, plus V FP16 store.
// Grid: (n_head_kv, batch_m), TPTG: (128, 1).
kernel void tv_dsp_kv_ctx_norm_rope_store(
    device const float* KRaw [[buffer(0)]],
    device const float* VRaw [[buffer(1)]],
    device const float* KNormW [[buffer(2)]],
    device half* KCache [[buffer(3)]],
    device half* VCache [[buffer(4)]],
    constant DspKvInjectParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint kh = tgid.x;
    uint m = tgid.y;
    if (kh >= p.n_head_kv || m >= p.batch_m) { return; }
    uint tid = tid2.x;

    threadgroup float sg_sq[4];
    threadgroup float k_sh[128];

    uint kv_dim = p.n_head_kv * p.head_dim;
    ulong src_off = ulong(m) * ulong(kv_dim) + ulong(kh * p.head_dim);
    ulong dst_off = ulong(p.start_pos + m) * ulong(kv_dim) + ulong(kh * p.head_dim);

    float kv = 0.0f;
    if (tid < p.head_dim) {
        kv = KRaw[src_off + tid];
        VCache[dst_off + tid] = half(VRaw[src_off + tid]);
    }
    float sq = simd_sum(kv * kv);
    if (lane == 0u) { sg_sq[sgitg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) / float(p.head_dim) + p.eps);
    if (tid < p.head_dim) {
        k_sh[tid] = kv * inv * KNormW[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // NeoX split-half RoPE: pairs (i, i + head_dim/2).
    uint half_d = p.head_dim >> 1u;
    if (tid < half_d) {
        float pos = float(p.start_pos + m);
        float freq = pow(p.rope_theta, -2.0f * float(tid) / float(p.head_dim));
        float angle = pos * freq;
        float ca = cos(angle);
        float sa = sin(angle);
        float x0 = k_sh[tid];
        float x1 = k_sh[tid + half_d];
        KCache[dst_off + tid]          = half(x0 * ca - x1 * sa);
        KCache[dst_off + tid + half_d] = half(x0 * sa + x1 * ca);
    }
}

// 4) Build DSpark block input [norm(token_embd[anchor]), mask_embd[0..block_size-2]].
// Grid: block_size TGs of 256 threads.
kernel void tv_dsp_build_block_inp(
    device const uint* AnchorTok [[buffer(0)]],
    device const uchar* TokenEmbd [[buffer(1)]],
    device const float* TokNormW [[buffer(2)]],
    device const float* MaskEmbd [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant DspBlockBuildParams& p [[buffer(5)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (slot >= p.block_size) { return; }
    device float* dst = Out + ulong(slot) * ulong(p.n_embd);
    if (slot > 0u) {
        device const float* mrow = MaskEmbd + ulong(slot - 1u) * ulong(p.n_embd);
        for (uint i = tid; i < p.n_embd; i += 256u) {
            dst[i] = mrow[i];
        }
        return;
    }

    threadgroup float sg_sq[8];
    uint tok = AnchorTok[0];
    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* row_ptr = TokenEmbd + ulong(tok) * row_bytes;
    float sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        uint b = i >> 5u;
        uint j = i & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        float d = float(*(device const half*)(blk));
        float v = d * float(as_type<char>(blk[2u + j]));
        dst[i] = v;
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { total += sg_sq[g]; }
    float inv = rsqrt(total / float(p.n_embd) + p.eps);
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = dst[i] * inv * TokNormW[i];
    }
}

// 5) Batched RMSNorm with gamma (grid: batch_m TGs of 256 threads).
kernel void tv_dsp_rmsnorm(
    device const float* Src [[buffer(0)]],
    device const float* Gamma [[buffer(1)]],
    device float* Dst [[buffer(2)]],
    constant DspRmsNormParams& p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (m >= p.batch_m) { return; }
    threadgroup float sg_sq[8];
    device const float* src = Src + ulong(m) * ulong(p.n_embd);
    device float* dst = Dst + ulong(m) * ulong(p.n_embd);
    float sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float v = src[i];
        sq = fma(v, v, sq);
    }
    float s = simd_sum(sq);
    if (lane == 0u) { sg_sq[sgitg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { total += sg_sq[g]; }
    float inv = rsqrt(total / float(p.n_embd) + p.eps);
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = src[i] * inv * Gamma[i];
    }
}

// 6) Block Q and K per-head RMSNorm + NeoX RoPE (in-place on Q and K).
// Grid: (n_head + n_head_kv, block_size), TPTG: (128, 1).
kernel void tv_dsp_qk_norm_rope(
    device float* Q [[buffer(0)]],
    device float* K [[buffer(1)]],
    device const float* QNormW [[buffer(2)]],
    device const float* KNormW [[buffer(3)]],
    constant DspQkNormRopeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint idx_h = tgid.x;
    uint m = tgid.y;
    if (m >= p.block_size || idx_h >= p.n_head + p.n_head_kv) { return; }
    uint tid = tid2.x;

    threadgroup float sg_sq[4];
    threadgroup float sh[128];

    bool is_q = (idx_h < p.n_head);
    uint h = is_q ? idx_h : (idx_h - p.n_head);
    uint dim_tot = (is_q ? p.n_head : p.n_head_kv) * p.head_dim;
    device float* vec = (is_q ? Q : K) + ulong(m) * ulong(dim_tot) + ulong(h * p.head_dim);
    device const float* nw = is_q ? QNormW : KNormW;

    float v = (tid < p.head_dim) ? vec[tid] : 0.0f;
    float sq = simd_sum(v * v);
    if (lane == 0u) { sg_sq[sgitg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]) / float(p.head_dim) + p.eps);
    if (tid < p.head_dim) {
        sh[tid] = v * inv * nw[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_d = p.head_dim >> 1u;
    if (tid < half_d) {
        float pos = float(p.anchor_pos + m);
        float freq = pow(p.rope_theta, -2.0f * float(tid) / float(p.head_dim));
        float angle = pos * freq;
        float ca = cos(angle);
        float sa = sin(angle);
        float x0 = sh[tid];
        float x1 = sh[tid + half_d];
        vec[tid]          = x0 * ca - x1 * sa;
        vec[tid + half_d] = x0 * sa + x1 * ca;
    }
}

// 7) Non-causal Block-8 GQA over [ctx_k/v_cache[ctx_start..ctx_end] ++ ephemeral blk_k/v[0..block_size]].
// Grid: (n_head, block_size), TPTG: (256, 1) (8 SIMD-groups).
kernel void tv_dsp_gqa_block_noncausal(
    device const float* Q [[buffer(0)]],
    device const half* CtxK [[buffer(1)]],
    device const half* CtxV [[buffer(2)]],
    device const float* BlkK [[buffer(3)]],
    device const float* BlkV [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant DspAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_head || m >= p.block_size) { return; }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float4 sg_acc[8][32];

    uint group_size = p.n_head / p.n_head_kv;
    uint kh = h / group_size;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint q_dim = p.n_head * p.head_dim;
    ulong q_base = ulong(m) * ulong(q_dim) + ulong(h * p.head_dim);
    uint d4 = lane * 4u;
    bool full4 = (d4 + 4u <= p.head_dim);

    float4 q4 = float4(0.0f);
    if (full4) {
        q4 = *reinterpret_cast<device const float4*>(Q + q_base + d4);
    } else {
        if (d4 < p.head_dim)      { q4.x = Q[q_base + d4]; }
        if (d4 + 1u < p.head_dim) { q4.y = Q[q_base + d4 + 1u]; }
        if (d4 + 2u < p.head_dim) { q4.z = Q[q_base + d4 + 2u]; }
        if (d4 + 3u < p.head_dim) { q4.w = Q[q_base + d4 + 3u]; }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc4 = float4(0.0f);

    // 1. Attend over persistent injected context KV [ctx_start..ctx_end].
    uint ctx_len = (p.ctx_end > p.ctx_start) ? (p.ctx_end - p.ctx_start) : 0u;
    for (uint off = sgitg; off < ctx_len; off += 8u) {
        uint pos = p.ctx_start + off;
        ulong kv_base = ulong(pos) * ulong(kv_dim) + ulong(kh * p.head_dim);
        float4 k4 = float4(0.0f);
        if (full4) {
            k4 = float4(*reinterpret_cast<device const half4*>(CtxK + kv_base + d4));
        } else {
            if (d4 < p.head_dim)      { k4.x = float(CtxK[kv_base + d4]); }
            if (d4 + 1u < p.head_dim) { k4.y = float(CtxK[kv_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { k4.z = float(CtxK[kv_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { k4.w = float(CtxK[kv_base + d4 + 3u]); }
        }
        float4 prod = q4 * k4;
        float s = simd_sum((prod.x + prod.y) + (prod.z + prod.w)) * p.qk_scale;
        float m_new = max(m_max, s);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float w = exp(s - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;

        float4 v4 = float4(0.0f);
        if (full4) {
            v4 = float4(*reinterpret_cast<device const half4*>(CtxV + kv_base + d4));
        } else {
            if (d4 < p.head_dim)      { v4.x = float(CtxV[kv_base + d4]); }
            if (d4 + 1u < p.head_dim) { v4.y = float(CtxV[kv_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { v4.z = float(CtxV[kv_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { v4.w = float(CtxV[kv_base + d4 + 3u]); }
        }
        acc4 = fma(float4(w), v4, acc4 * alpha);
    }

    // 2. Attend over ALL ephemeral block tokens [0..block_size] (non-causal).
    if (sgitg < p.block_size) {
        ulong b_base = ulong(sgitg) * ulong(kv_dim) + ulong(kh * p.head_dim);
        float4 k4 = float4(0.0f);
        if (full4) {
            k4 = *reinterpret_cast<device const float4*>(BlkK + b_base + d4);
        } else {
            if (d4 < p.head_dim)      { k4.x = BlkK[b_base + d4]; }
            if (d4 + 1u < p.head_dim) { k4.y = BlkK[b_base + d4 + 1u]; }
            if (d4 + 2u < p.head_dim) { k4.z = BlkK[b_base + d4 + 2u]; }
            if (d4 + 3u < p.head_dim) { k4.w = BlkK[b_base + d4 + 3u]; }
        }
        float4 prod = q4 * k4;
        float s = simd_sum((prod.x + prod.y) + (prod.z + prod.w)) * p.qk_scale;
        float m_new = max(m_max, s);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float w = exp(s - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;

        float4 v4 = float4(0.0f);
        if (full4) {
            v4 = *reinterpret_cast<device const float4*>(BlkV + b_base + d4);
        } else {
            if (d4 < p.head_dim)      { v4.x = BlkV[b_base + d4]; }
            if (d4 + 1u < p.head_dim) { v4.y = BlkV[b_base + d4 + 1u]; }
            if (d4 + 2u < p.head_dim) { v4.z = BlkV[b_base + d4 + 2u]; }
            if (d4 + 3u < p.head_dim) { v4.w = BlkV[b_base + d4 + 3u]; }
        }
        acc4 = fma(float4(w), v4, acc4 * alpha);
    }

    if (lane == 0u) {
        sg_m[sgitg] = m_max;
        sg_l[sgitg] = l_sum;
    }
    sg_acc[sgitg][lane] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float g_max = sg_m[0];
        #pragma unroll
        for (uint g = 1u; g < 8u; ++g) { g_max = max(g_max, sg_m[g]); }
        float total_l = 0.0f;
        float4 total_acc = float4(0.0f);
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            if (sg_l[g] > 0.0f) {
                float sc = exp(sg_m[g] - g_max);
                total_l += sg_l[g] * sc;
                total_acc = fma(float4(sc), sg_acc[g][lane], total_acc);
            }
        }
        float4 out4 = total_acc / total_l;
        if (full4) {
            *reinterpret_cast<device float4*>(Out + q_base + d4) = out4;
        } else {
            if (d4 < p.head_dim)      { Out[q_base + d4]      = out4.x; }
            if (d4 + 1u < p.head_dim) { Out[q_base + d4 + 1u] = out4.y; }
            if (d4 + 2u < p.head_dim) { Out[q_base + d4 + 2u] = out4.z; }
            if (d4 + 3u < p.head_dim) { Out[q_base + d4 + 3u] = out4.w; }
        }
    }
}

// 8) Zero-spill fused Block-8 Q8_0 SwiGLU (silu(W_gate @ X) * (W_up @ X)).
kernel void tv_dsp_ffn_swiglu_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* WGate [[buffer(1)]],
    device const uchar* WUp [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant DspSwiGluParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.n_ff) { return; }

    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* rg = WGate + ulong(row) * row_bytes;
    device const uchar* ru = WUp   + ulong(row) * row_bytes;
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    ulong xs = ulong(p.in_dim);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    if (p.block_size == 4u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 34ul;
            device const uchar* bg = rg + boff;
            device const uchar* bu = ru + boff;
            float dg = float(*(device const half*)(bg));
            float du = float(*(device const half*)(bu));
            device const packed_char4* qg = reinterpret_cast<device const packed_char4*>(bg + q_off);
            device const packed_char4* qu = reinterpret_cast<device const packed_char4*>(bu + q_off);
            float4 wg0 = float4(char4(qg[0])) * dg, wg1 = float4(char4(qg[1])) * dg;
            ulong kb = ulong(b * 32u + x_off);
            g0 += tv_q8_dot_pair(wg0, wg1, X + kb);
            g1 += tv_q8_dot_pair(wg0, wg1, X + xs + kb);
            g2 += tv_q8_dot_pair(wg0, wg1, X + 2ul*xs + kb);
            g3 += tv_q8_dot_pair(wg0, wg1, X + 3ul*xs + kb);
            wg0 = float4(char4(qu[0])) * du; wg1 = float4(char4(qu[1])) * du;
            u0 += tv_q8_dot_pair(wg0, wg1, X + kb);
            u1 += tv_q8_dot_pair(wg0, wg1, X + xs + kb);
            u2 += tv_q8_dot_pair(wg0, wg1, X + 2ul*xs + kb);
            u3 += tv_q8_dot_pair(wg0, wg1, X + 3ul*xs + kb);
        }
    } else if (p.block_size == 8u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 34ul;
            device const uchar* bg = rg + boff;
            device const uchar* bu = ru + boff;
            float dg = float(*(device const half*)(bg));
            float du = float(*(device const half*)(bu));
            device const packed_char4* qg = reinterpret_cast<device const packed_char4*>(bg + q_off);
            device const packed_char4* qu = reinterpret_cast<device const packed_char4*>(bu + q_off);
            float4 wg0 = float4(char4(qg[0])) * dg, wg1 = float4(char4(qg[1])) * dg;
            ulong kb = ulong(b * 32u + x_off);
            g0 += tv_q8_dot_pair(wg0, wg1, X + kb);
            g1 += tv_q8_dot_pair(wg0, wg1, X + xs + kb);
            g2 += tv_q8_dot_pair(wg0, wg1, X + 2ul*xs + kb);
            g3 += tv_q8_dot_pair(wg0, wg1, X + 3ul*xs + kb);
            g4 += tv_q8_dot_pair(wg0, wg1, X + 4ul*xs + kb);
            g5 += tv_q8_dot_pair(wg0, wg1, X + 5ul*xs + kb);
            g6 += tv_q8_dot_pair(wg0, wg1, X + 6ul*xs + kb);
            g7 += tv_q8_dot_pair(wg0, wg1, X + 7ul*xs + kb);
            wg0 = float4(char4(qu[0])) * du; wg1 = float4(char4(qu[1])) * du;
            u0 += tv_q8_dot_pair(wg0, wg1, X + kb);
            u1 += tv_q8_dot_pair(wg0, wg1, X + xs + kb);
            u2 += tv_q8_dot_pair(wg0, wg1, X + 2ul*xs + kb);
            u3 += tv_q8_dot_pair(wg0, wg1, X + 3ul*xs + kb);
            u4 += tv_q8_dot_pair(wg0, wg1, X + 4ul*xs + kb);
            u5 += tv_q8_dot_pair(wg0, wg1, X + 5ul*xs + kb);
            u6 += tv_q8_dot_pair(wg0, wg1, X + 6ul*xs + kb);
            u7 += tv_q8_dot_pair(wg0, wg1, X + 7ul*xs + kb);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 34ul;
            device const uchar* bg = rg + boff;
            device const uchar* bu = ru + boff;
            float dg = float(*(device const half*)(bg));
            float du = float(*(device const half*)(bu));
            uint k_base = b * 32u + x_off;
            if (k_base + 8u <= p.in_dim) {
                device const packed_char4* qg = reinterpret_cast<device const packed_char4*>(bg + q_off);
                device const packed_char4* qu = reinterpret_cast<device const packed_char4*>(bu + q_off);
                float4 wg0 = float4(char4(qg[0])) * dg, wg1 = float4(char4(qg[1])) * dg;
                float4 wu0 = float4(char4(qu[0])) * du, wu1 = float4(char4(qu[1])) * du;
                ulong kb = ulong(k_base);
                g0 += tv_q8_dot_pair(wg0, wg1, X + kb); u0 += tv_q8_dot_pair(wu0, wu1, X + kb);
                if (p.block_size > 1u) { g1 += tv_q8_dot_pair(wg0, wg1, X + xs + kb);     u1 += tv_q8_dot_pair(wu0, wu1, X + xs + kb); }
                if (p.block_size > 2u) { g2 += tv_q8_dot_pair(wg0, wg1, X + 2ul*xs + kb); u2 += tv_q8_dot_pair(wu0, wu1, X + 2ul*xs + kb); }
                if (p.block_size > 3u) { g3 += tv_q8_dot_pair(wg0, wg1, X + 3ul*xs + kb); u3 += tv_q8_dot_pair(wu0, wu1, X + 3ul*xs + kb); }
                if (p.block_size > 4u) { g4 += tv_q8_dot_pair(wg0, wg1, X + 4ul*xs + kb); u4 += tv_q8_dot_pair(wu0, wu1, X + 4ul*xs + kb); }
                if (p.block_size > 5u) { g5 += tv_q8_dot_pair(wg0, wg1, X + 5ul*xs + kb); u5 += tv_q8_dot_pair(wu0, wu1, X + 5ul*xs + kb); }
                if (p.block_size > 6u) { g6 += tv_q8_dot_pair(wg0, wg1, X + 6ul*xs + kb); u6 += tv_q8_dot_pair(wu0, wu1, X + 6ul*xs + kb); }
                if (p.block_size > 7u) { g7 += tv_q8_dot_pair(wg0, wg1, X + 7ul*xs + kb); u7 += tv_q8_dot_pair(wu0, wu1, X + 7ul*xs + kb); }
            }
        }
    }
    #define DSP_EMIT_SWIGLU(M_IDX, GR, UR) \
        if (p.block_size > (M_IDX)) { \
            float gg = simd_sum(GR); \
            float uu = simd_sum(UR); \
            if (lane == 0u) { Out[ulong(M_IDX) * ulong(p.n_ff) + ulong(row)] = tv_silu(gg) * uu; } \
        }
    DSP_EMIT_SWIGLU(0u, g0, u0)
    DSP_EMIT_SWIGLU(1u, g1, u1)
    DSP_EMIT_SWIGLU(2u, g2, u2)
    DSP_EMIT_SWIGLU(3u, g3, u3)
    DSP_EMIT_SWIGLU(4u, g4, u4)
    DSP_EMIT_SWIGLU(5u, g5, u5)
    DSP_EMIT_SWIGLU(6u, g6, u6)
    DSP_EMIT_SWIGLU(7u, g7, u7)
    #undef DSP_EMIT_SWIGLU
}

// 9) Zero-spill shared Q8_0 LM head for draft positions 1..block_size-1 -> FP16 base_logits!
kernel void tv_dsp_lmhead_q8_to_f16(
    device const float* Hidden [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device half* BaseLogitsF16 [[buffer(2)]],
    constant DspLmHeadF16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.vocab_size) { return; }

    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* row_ptr = W + ulong(row) * row_bytes;
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    ulong xs = ulong(p.in_dim);
    // Draft slot d reads Hidden[d + 1].
    device const float* h1 = Hidden + xs;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;

    if (p.n_draft == 3u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float sc = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])) * sc;
            float4 w1 = float4(char4(qp[1])) * sc;
            ulong kb = ulong(b * 32u + x_off);
            a0 += tv_q8_dot_pair(w0, w1, h1 + kb);
            a1 += tv_q8_dot_pair(w0, w1, h1 + xs + kb);
            a2 += tv_q8_dot_pair(w0, w1, h1 + 2ul * xs + kb);
        }
    } else if (p.n_draft == 7u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float sc = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])) * sc;
            float4 w1 = float4(char4(qp[1])) * sc;
            ulong kb = ulong(b * 32u + x_off);
            a0 += tv_q8_dot_pair(w0, w1, h1 + kb);
            a1 += tv_q8_dot_pair(w0, w1, h1 + xs + kb);
            a2 += tv_q8_dot_pair(w0, w1, h1 + 2ul * xs + kb);
            a3 += tv_q8_dot_pair(w0, w1, h1 + 3ul * xs + kb);
            a4 += tv_q8_dot_pair(w0, w1, h1 + 4ul * xs + kb);
            a5 += tv_q8_dot_pair(w0, w1, h1 + 5ul * xs + kb);
            a6 += tv_q8_dot_pair(w0, w1, h1 + 6ul * xs + kb);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float sc = float(*(device const half*)(blk));
            uint k_base = b * 32u + x_off;
            if (k_base + 8u <= p.in_dim) {
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0])) * sc;
                float4 w1 = float4(char4(qp[1])) * sc;
                ulong kb = ulong(k_base);
                a0 += tv_q8_dot_pair(w0, w1, h1 + kb);
                if (p.n_draft > 1u) { a1 += tv_q8_dot_pair(w0, w1, h1 + xs + kb); }
                if (p.n_draft > 2u) { a2 += tv_q8_dot_pair(w0, w1, h1 + 2ul * xs + kb); }
                if (p.n_draft > 3u) { a3 += tv_q8_dot_pair(w0, w1, h1 + 3ul * xs + kb); }
                if (p.n_draft > 4u) { a4 += tv_q8_dot_pair(w0, w1, h1 + 4ul * xs + kb); }
                if (p.n_draft > 5u) { a5 += tv_q8_dot_pair(w0, w1, h1 + 5ul * xs + kb); }
                if (p.n_draft > 6u) { a6 += tv_q8_dot_pair(w0, w1, h1 + 6ul * xs + kb); }
            }
        }
    }

    #define DSP_STORE_LM(D_IDX, REG) \
        if (p.n_draft > (D_IDX)) { \
            float v = simd_sum(REG); \
            if (lane == 0u) { BaseLogitsF16[ulong(D_IDX) * ulong(p.vocab_size) + ulong(row)] = half(v); } \
        }
    DSP_STORE_LM(0u, a0)
    DSP_STORE_LM(1u, a1)
    DSP_STORE_LM(2u, a2)
    DSP_STORE_LM(3u, a3)
    DSP_STORE_LM(4u, a4)
    DSP_STORE_LM(5u, a5)
    DSP_STORE_LM(6u, a6)
    #undef DSP_STORE_LM
}

// 10) Markov RNN pack: JointIn = [State[R], W1[prev][R], Hidden[draft_idx+1][n_embd], FRnn[n_embd]].
// Grid: (ceil((2*R + 2*n_embd)/256), 1), TPTG: (256, 1).
kernel void tv_dsp_markov_pack(
    device const uint* DraftToks [[buffer(0)]],
    device const half* MarkovW1 [[buffer(1)]],
    device const float* State [[buffer(2)]],
    device const float* Hidden [[buffer(3)]],
    device const float* FRnn [[buffer(4)]],
    device float* JointIn [[buffer(5)]],
    constant DspMarkovPackParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint r = p.rank;
    uint e = p.n_embd;
    uint total = 2u * r + 2u * e;
    if (gid >= total) { return; }

    if (gid < r) {
        JointIn[gid] = (p.draft_idx == 0u) ? 0.0f : State[gid];
    } else if (gid < 2u * r) {
        uint prev_tok = DraftToks[p.draft_idx];
        JointIn[gid] = float(MarkovW1[ulong(prev_tok) * ulong(r) + ulong(gid - r)]);
    } else if (gid < 2u * r + e) {
        JointIn[gid] = Hidden[ulong(p.draft_idx + 1u) * ulong(e) + ulong(gid - 2u * r)];
    } else {
        JointIn[gid] = FRnn[gid - 2u * r - e];
    }
}

// 11) Markov joint_proj (FP16 GEMV + bias) -> JointOut[3*rank].
// Grid: (ceil(3*rank/4), 1), TPTG: (32, 4).
kernel void tv_dsp_joint_proj_f16(
    device const float* JointIn [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* Bias [[buffer(2)]],
    device float* JointOut [[buffer(3)]],
    constant DspJointProjParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }
    device const half* rp = W + ulong(row) * ulong(p.in_dim);
    float acc = 0.0f;
    if ((p.in_dim & 3u) == 0u) {
        uint k4 = p.in_dim >> 2u;
        device const float4* x4 = reinterpret_cast<device const float4*>(JointIn);
        device const half4* w4 = reinterpret_cast<device const half4*>(rp);
        float4 s4 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            s4 = fma(float4(w4[i]), x4[i], s4);
        }
        acc = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = lane; i < p.in_dim; i += 32u) {
            acc = fma(float(rp[i]), JointIn[i], acc);
        }
    }
    float res = simd_sum(acc);
    if (lane == 0u) { JointOut[row] = res + Bias[row]; }
}

// 12) Markov RNN state gate update:
//   state = cand + gate * (prev_state - cand), markov = tanh(chunk2).
// Grid: (ceil(rank/256), 1), TPTG: (256, 1).
kernel void tv_dsp_markov_rnn_update(
    device const float* JointOut [[buffer(0)]],
    device float* State [[buffer(1)]],
    device float* MarkovOut [[buffer(2)]],
    constant DspMarkovPackParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.rank) { return; }
    float prev_s = (p.draft_idx == 0u) ? 0.0f : State[gid];
    float gate = tv_sigmoid(JointOut[gid]);
    float cand = tv_safe_tanh(JointOut[p.rank + gid]);
    State[gid] = fma(gate, prev_s - cand, cand);
    MarkovOut[gid] = tv_safe_tanh(JointOut[2u * p.rank + gid]);
}

// 13) Fused Q8_0 markov_w2 @ markov + w2_bias + BaseLogitsF16[draft_idx] + Stage-1 Argmax!
// 16 rows/TG (4 rows/SG) for peak M5 Max bandwidth on [200058, 256] Q8_0 (54 MB -> ~0.10 ms/step!).
kernel void tv_dsp_w2_q8_add_base_argmax1(
    device const float* Markov [[buffer(0)]],
    device const uchar* W2Q8 [[buffer(1)]],
    device const float* W2Bias [[buffer(2)]],
    device const half* BaseLogitsF16 [[buffer(3)]],
    device float* PartialVals [[buffer(4)]],
    device uint* PartialIdx [[buffer(5)]],
    constant DspW2ArgmaxParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];

    uint lane = tptg.x;
    uint sg = tptg.y;
    uint row0 = (tgid.x * 4u + sg) * 4u;
    ulong row_bytes = ulong(p.blocks) * 34ul;
    ulong base_off = ulong(p.draft_idx) * ulong(p.vocab_size);
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;

    float best_v = -INFINITY;
    uint best_i = 0u;

    if (row0 + 3u < p.vocab_size && p.rank == p.blocks * 32u) {
        device const uchar* r0 = W2Q8 + ulong(row0) * row_bytes;
        device const uchar* r1 = r0 + row_bytes;
        device const uchar* r2 = r1 + row_bytes;
        device const uchar* r3 = r2 + row_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            ulong boff = ulong(b) * 34ul;
            device const uchar* b0 = r0 + boff;
            device const uchar* b1 = r1 + boff;
            device const uchar* b2 = r2 + boff;
            device const uchar* b3 = r3 + boff;
            device const float4* xp = reinterpret_cast<device const float4*>(Markov + b * 32u + x_off);
            float4 x0 = xp[0], x1 = xp[1];
            device const packed_char4* q0 = reinterpret_cast<device const packed_char4*>(b0 + q_off);
            device const packed_char4* q1 = reinterpret_cast<device const packed_char4*>(b1 + q_off);
            device const packed_char4* q2 = reinterpret_cast<device const packed_char4*>(b2 + q_off);
            device const packed_char4* q3 = reinterpret_cast<device const packed_char4*>(b3 + q_off);
            float4 s0 = fma(float4(char4(q0[1])), x1, float4(char4(q0[0])) * x0);
            float4 s1 = fma(float4(char4(q1[1])), x1, float4(char4(q1[0])) * x0);
            float4 s2 = fma(float4(char4(q2[1])), x1, float4(char4(q2[0])) * x0);
            float4 s3 = fma(float4(char4(q3[1])), x1, float4(char4(q3[0])) * x0);
            a0 = fma(float(*(device const half*)(b0)), (s0.x + s0.y) + (s0.z + s0.w), a0);
            a1 = fma(float(*(device const half*)(b1)), (s1.x + s1.y) + (s1.z + s1.w), a1);
            a2 = fma(float(*(device const half*)(b2)), (s2.x + s2.y) + (s2.z + s2.w), a2);
            a3 = fma(float(*(device const half*)(b3)), (s3.x + s3.y) + (s3.z + s3.w), a3);
        }
        float v0 = simd_sum(a0);
        float v1 = simd_sum(a1);
        float v2 = simd_sum(a2);
        float v3 = simd_sum(a3);
        if (lane == 0u) {
            v0 += W2Bias[row0]      + float(BaseLogitsF16[base_off + row0]);
            v1 += W2Bias[row0 + 1u] + float(BaseLogitsF16[base_off + row0 + 1u]);
            v2 += W2Bias[row0 + 2u] + float(BaseLogitsF16[base_off + row0 + 2u]);
            v3 += W2Bias[row0 + 3u] + float(BaseLogitsF16[base_off + row0 + 3u]);
            best_v = v0; best_i = row0;
            if (v1 > best_v) { best_v = v1; best_i = row0 + 1u; }
            if (v2 > best_v) { best_v = v2; best_i = row0 + 2u; }
            if (v3 > best_v) { best_v = v3; best_i = row0 + 3u; }
        }
    } else {
        for (uint k = 0u; k < 4u && row0 + k < p.vocab_size; ++k) {
            uint r = row0 + k;
            device const uchar* rp = W2Q8 + ulong(r) * row_bytes;
            float a = 0.0f;
            for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
                device const uchar* blk = rp + ulong(b) * 34ul;
                float d = float(*(device const half*)(blk));
                uint k_base = b * 32u + x_off;
                float s = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < p.rank) { s = fma(float(as_type<char>(blk[q_off + j])), Markov[idx], s); }
                }
                a = fma(d, s, a);
            }
            float vk = simd_sum(a);
            if (lane == 0u) {
                vk += W2Bias[r] + float(BaseLogitsF16[base_off + r]);
                if (vk > best_v) { best_v = vk; best_i = r; }
            }
        }
    }

    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sg_v[0];
        uint bi = sg_i[0];
        for (uint g = 1u; g < 4u; ++g) {
            if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) {
                bv = sg_v[g];
                bi = sg_i[g];
            }
        }
        PartialVals[tgid.x] = bv;
        PartialIdx[tgid.x] = bi;
    }
}

// 14) Stage-2 GPU Argmax writing winning token directly into DraftToks[p.out_slot]!
kernel void tv_dsp_argmax_stage2(
    device const float* PartialVals [[buffer(0)]],
    device const uint* PartialIdx [[buffer(1)]],
    device uint* DraftToks [[buffer(2)]],
    constant DspArgmax2Params& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    float my_v = -INFINITY;
    uint my_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_groups; i += 256u) {
        float v = PartialVals[i];
        uint idx = PartialIdx[i];
        if (v > my_v || (v == my_v && idx < my_i)) {
            my_v = v;
            my_i = idx;
        }
    }
    float wmax = simd_max(my_v);
    uint cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
    uint widx = simd_min(cand);
    if (lane == 0u) {
        sg_v[sgitg] = wmax;
        sg_i[sgitg] = widx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sg_v[0];
        uint bi = sg_i[0];
        for (uint g = 1u; g < 8u; ++g) {
            if (sg_v[g] > bv || (sg_v[g] == bv && sg_i[g] < bi)) {
                bv = sg_v[g];
                bi = sg_i[g];
            }
        }
        DraftToks[p.out_slot] = bi;
    }
}
"#;
