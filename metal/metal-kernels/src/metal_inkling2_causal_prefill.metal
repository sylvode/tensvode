#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float tv_ink2_safe_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

inline float tv_ink2_safe_sigmoid(float x) {
    float c = clamp(x, -88.0f, 88.0f);
    return 1.0f / (1.0f + exp(-c));
}

struct Ink2PBf16MmParams {
    uint rows;
    uint cols;
    uint batch_m;
    uint x_tok_stride;
    uint x_off;
    uint out_tok_stride;
    uint out_off;
    uint _pad0;
};

struct Ink2PRmsNormBatchParams {
    uint dim;
    uint batch_m;
    uint src_stride;
    uint src_off;
    uint dst_stride;
    uint dst_off;
    float eps;
    uint has_gamma;
};

struct Ink2PStridedOpParams {
    uint count;
    uint batch_m;
    uint src_stride;
    uint src_off;
    uint dst_stride;
    uint dst_off;
    uint _pad0;
    uint _pad1;
};

struct Ink2PMixDepthBatchParams {
    uint h;
    uint n_blocks;
    uint n_queries;
    uint batch_m;
    uint blocks_tok_stride;
    uint out_tok_stride;
    uint broadcast_3;
    uint _pad0;
};

struct Ink2PLoopPrepParams {
    uint h;
    uint n_branches;
    uint batch_m;
    uint cur_tok_stride;
    uint cur_base;
    uint msg_tok_stride;
    uint msg_base;
    uint _pad0;
};

struct Ink2PLoopApplyBatchParams {
    uint h;
    uint batch_m;
    uint cur_tok_stride;
    uint cur_off;
    uint msg_tok_stride;
    uint msg_off;
    uint gf_tok_stride;
    uint gf_off;
};

struct Ink2PShortConvBatchParams {
    uint channels;
    uint batch_m;
    uint n_conv;
    uint has_dyn;
    uint n_head_kv;
    uint head_dim;
    uint add_res;
    uint _pad0;
};

struct Ink2PQkrvPrepParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint d_rel;
    uint batch_m;
    uint prev_len;
    uint start_pos;
    uint is_swa;
    uint has_rel;
    float qk_clip;
    float rel_clip;
    float eps;
};

struct Ink2PCausalAttnParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint batch_m;
    uint prev_len;
    uint start_pos;
    uint is_swa;
    uint window_size;
    uint has_rel;
    uint has_gate;
    float qk_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ink2PSwaCompactParams {
    uint kv_dim;
    uint window_size;
    uint excess;
    uint _pad0;
};

struct Ink2PRouterBinParams {
    uint n_exp;
    uint top_k;
    uint batch_m;
    uint max_batch;
    float route_scale;
    uint tile_m;
    uint _pad0;
    uint _pad1;
};

struct Ink2MoeWorkTile {
    uint eid;
    uint off;
    uint rem;
    uint _pad0;
};

struct Ink2PMoeGroupedW13Params {
    uint inter;
    uint h;
    uint top_k;
    uint max_batch;
    uint expert_bits;
    uint exp_bytes_lo;
    uint exp_bytes_hi;
    uint exp_groups_lo;
    uint exp_groups_hi;
    float beta;
    float inv_beta;
    float lb;
    float inv_lb;
};

struct Ink2PMoeGroupedW2Params {
    uint h;
    uint inter;
    uint top_k;
    uint max_batch;
    uint expert_bits;
    uint exp_bytes_lo;
    uint exp_bytes_hi;
    uint exp_groups_lo;
    uint exp_groups_hi;
    uint _pad0;
};

struct Ink2PMoeReduceParams {
    uint h;
    uint top_k;
    uint batch_m;
    uint _pad0;
};

// 1a) Register-tiled BF16 GEMM for small M (1..=4): reads each W row once across M tokens.
// Grid: (ceil(rows / 4), 1, 1), TPTG: (32, 4, 1).
kernel void tv_ink2_bf16_gemv_batch4(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PBf16MmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows || p.batch_m == 0u) {
        return;
    }
    device const ushort* w_row = W + ulong(row) * ulong(p.cols);
    ulong xs = ulong(p.x_tok_stride);
    device const float* x0 = X + ulong(p.x_off);
    uint m_cnt = min(4u, p.batch_m);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((p.cols & 3u) == 0u && (p.x_off & 3u) == 0u && (p.x_tok_stride & 3u) == 0u) {
        uint col4 = p.cols >> 2u;
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_row);
        if (m_cnt == 1u) {
            device const float4* xp0 = reinterpret_cast<device const float4*>(x0);
            float4 v0 = float4(0.0f);
            for (uint i = lane; i < col4; i += 32u) {
                float4 wf = as_type<float4>(uint4(w4[i]) << 16u);
                v0 = fma(wf, xp0[i], v0);
            }
            a0 = (v0.x + v0.y) + (v0.z + v0.w);
        } else {
            for (uint i = lane; i < col4; i += 32u) {
                float4 wf = as_type<float4>(uint4(w4[i]) << 16u);
                ulong c0 = ulong(i) << 2u;
                float4 s0 = wf * (*reinterpret_cast<device const float4*>(x0 + c0));
                a0 += (s0.x + s0.y) + (s0.z + s0.w);
                if (m_cnt > 1u) {
                    float4 s1 = wf * (*reinterpret_cast<device const float4*>(x0 + xs + c0));
                    a1 += (s1.x + s1.y) + (s1.z + s1.w);
                }
                if (m_cnt > 2u) {
                    float4 s2 = wf * (*reinterpret_cast<device const float4*>(x0 + 2ul * xs + c0));
                    a2 += (s2.x + s2.y) + (s2.z + s2.w);
                }
                if (m_cnt > 3u) {
                    float4 s3 = wf * (*reinterpret_cast<device const float4*>(x0 + 3ul * xs + c0));
                    a3 += (s3.x + s3.y) + (s3.z + s3.w);
                }
            }
        }
    } else {
        for (uint col = lane; col < p.cols; col += 32u) {
            float wv = as_type<float>(uint(w_row[col]) << 16u);
            a0 = fma(wv, x0[col], a0);
            if (m_cnt > 1u) { a1 = fma(wv, x0[xs + col], a1); }
            if (m_cnt > 2u) { a2 = fma(wv, x0[2ul * xs + col], a2); }
            if (m_cnt > 3u) { a3 = fma(wv, x0[3ul * xs + col], a3); }
        }
    }

    ulong os = ulong(p.out_tok_stride);
    ulong ob = ulong(p.out_off + row);
    float s0 = simd_sum(a0);
    if (lane == 0u) { Out[ob] = s0; }
    if (m_cnt > 1u) {
        float s1 = simd_sum(a1);
        if (lane == 0u) { Out[os + ob] = s1; }
    }
    if (m_cnt > 2u) {
        float s2 = simd_sum(a2);
        if (lane == 0u) { Out[2ul * os + ob] = s2; }
    }
    if (m_cnt > 3u) {
        float s3 = simd_sum(a3);
        if (lane == 0u) { Out[3ul * os + ob] = s3; }
    }
}

// 1b) Full-FP32 hardware simdgroup_float8x8 tiled BF16 GEMM (BM=32, BN=32, BK=32, 4 SGs / 128 threads).
// Grid: (ceil(rows / 32), ceil(batch_m / 32), 1), TPTG: (128, 1, 1).
kernel void tv_ink2_bf16_gemm32(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PBf16MmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    uint m_base = tgid.y * 32u;

    threadgroup float tg_x[32 * 32];
    threadgroup float tg_w[32 * 32];
    threadgroup float tg_ep[4 * 64];

    uint m0 = (sg >> 1u) * 16u;
    uint n0 = (sg & 1u) * 16u;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = simdgroup_float8x8(0.0f);
    acc[0][1] = simdgroup_float8x8(0.0f);
    acc[1][0] = simdgroup_float8x8(0.0f);
    acc[1][1] = simdgroup_float8x8(0.0f);

    uint row_loc = tid >> 2u;       // 0..31
    uint k_sub = (tid & 3u) * 8u;   // 0, 8, 16, 24
    ulong xs = ulong(p.x_tok_stride);
    ulong xoff = ulong(p.x_off);

    for (uint kb = 0u; kb < p.cols; kb += 32u) {
        uint gm = m_base + row_loc;
        uint gn = n_base + row_loc;
        uint gk = kb + k_sub;
        uint dst_off = row_loc * 32u + k_sub;

        if (gm < p.batch_m && gk + 8u <= p.cols && (xs & 3ul) == 0ul && (xoff & 3ul) == 0ul) {
            device const float* xp = X + ulong(gm) * xs + xoff + ulong(gk);
            *reinterpret_cast<threadgroup float4*>(tg_x + dst_off) =
                *reinterpret_cast<device const float4*>(xp);
            *reinterpret_cast<threadgroup float4*>(tg_x + dst_off + 4u) =
                *reinterpret_cast<device const float4*>(xp + 4u);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_x[dst_off + j] = (gm < p.batch_m && (gk + j < p.cols))
                    ? X[ulong(gm) * xs + xoff + ulong(gk + j)]
                    : 0.0f;
            }
        }

        if (gn < p.rows && gk + 8u <= p.cols) {
            device const ushort* wp = W + ulong(gn) * ulong(p.cols) + ulong(gk);
            ushort4 w0 = *reinterpret_cast<device const ushort4*>(wp);
            ushort4 w1 = *reinterpret_cast<device const ushort4*>(wp + 4u);
            *reinterpret_cast<threadgroup float4*>(tg_w + dst_off) =
                as_type<float4>(uint4(w0) << 16u);
            *reinterpret_cast<threadgroup float4*>(tg_w + dst_off + 4u) =
                as_type<float4>(uint4(w1) << 16u);
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_w[dst_off + j] = (gn < p.rows && (gk + j < p.cols))
                    ? as_type<float>(uint(W[ulong(gn) * ulong(p.cols) + ulong(gk + j)]) << 16u)
                    : 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &tg_x[(m0 + 0u) * 32u + ks], 32ul);
            simdgroup_load(a1, &tg_x[(m0 + 8u) * 32u + ks], 32ul);
            simdgroup_load(b0, &tg_w[(n0 + 0u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_load(b1, &tg_w[(n0 + 8u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* ep = &tg_ep[sg * 64u];
    ulong os = ulong(p.out_tok_stride);
    for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint nj = 0u; nj < 2u; ++nj) {
            simdgroup_store(acc[mi][nj], ep, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint m = m_base + m0 + mi * 8u + (idx >> 3u);
                uint n = n_base + n0 + nj * 8u + (idx & 7u);
                if (m < p.batch_m && n < p.rows) {
                    Out[ulong(m) * os + ulong(p.out_off + n)] = ep[idx];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 1c) Exact FP32 batched matmul for small output projections (e.g. global dynamic short-conv taps).
// Grid: (ceil(rows / 4), ceil(batch_m / 4), 1), TPTG: (32, 4, 1).
kernel void tv_ink2_f32_gemm_small(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PBf16MmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint m_base = tgid.y * 4u;
    if (row >= p.rows || m_base >= p.batch_m) {
        return;
    }
    uint m_cnt = min(4u, p.batch_m - m_base);
    device const float* w_row = W + ulong(row) * ulong(p.cols);
    ulong xs = ulong(p.x_tok_stride);
    device const float* x0 = X + ulong(m_base) * xs + ulong(p.x_off);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint col = lane; col < p.cols; col += 32u) {
        float wv = w_row[col];
        a0 = fma(wv, x0[col], a0);
        if (m_cnt > 1u) { a1 = fma(wv, x0[xs + col], a1); }
        if (m_cnt > 2u) { a2 = fma(wv, x0[2ul * xs + col], a2); }
        if (m_cnt > 3u) { a3 = fma(wv, x0[3ul * xs + col], a3); }
    }

    ulong os = ulong(p.out_tok_stride);
    ulong ob = ulong(p.out_off + row);
    float s0 = simd_sum(a0);
    if (lane == 0u) { Out[ulong(m_base) * os + ob] = s0; }
    if (m_cnt > 1u) {
        float s1 = simd_sum(a1);
        if (lane == 0u) { Out[ulong(m_base + 1u) * os + ob] = s1; }
    }
    if (m_cnt > 2u) {
        float s2 = simd_sum(a2);
        if (lane == 0u) { Out[ulong(m_base + 2u) * os + ob] = s2; }
    }
    if (m_cnt > 3u) {
        float s3 = simd_sum(a3);
        if (lane == 0u) { Out[ulong(m_base + 3u) * os + ob] = s3; }
    }
}

// 2) Batched RMSNorm (with or without gamma).
// Grid: (1, batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_rmsnorm_batch(
    device const float* Src [[buffer(0)]],
    device const float* Gamma [[buffer(1)]],
    device float* Dst [[buffer(2)]],
    constant Ink2PRmsNormBatchParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    if (m >= p.batch_m || p.dim == 0u) {
        return;
    }
    threadgroup float sg_sq[8];
    uint tid = tptg.x;
    device const float* src_m = Src + ulong(m) * ulong(p.src_stride) + ulong(p.src_off);
    device float* dst_m = Dst + ulong(m) * ulong(p.dst_stride) + ulong(p.dst_off);

    float acc = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = src_m[i];
        acc = fma(v, v, acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) {
        sg_sq[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])
                + (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
    float inv = rsqrt(total / float(p.dim) + p.eps);

    if (p.has_gamma != 0u) {
        for (uint i = tid; i < p.dim; i += 256u) {
            dst_m[i] = src_m[i] * inv * Gamma[i];
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            dst_m[i] = src_m[i] * inv;
        }
    }
}

// 3a) Strided [batch_m, count] copy. Grid: (ceil(count / 256), batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_copy_strided(
    device const float* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant Ink2PStridedOpParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.count || m >= p.batch_m) {
        return;
    }
    Dst[ulong(m) * ulong(p.dst_stride) + ulong(p.dst_off + i)] =
        Src[ulong(m) * ulong(p.src_stride) + ulong(p.src_off + i)];
}

// 3b) Strided [batch_m, count] in-place addition. Grid: (ceil(count / 256), batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_add_inplace(
    device const float* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant Ink2PStridedOpParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.count || m >= p.batch_m) {
        return;
    }
    Dst[ulong(m) * ulong(p.dst_stride) + ulong(p.dst_off + i)] +=
        Src[ulong(m) * ulong(p.src_stride) + ulong(p.src_off + i)];
}

// 4) Batched AttnRes depth mixing (`mix_depth`).
// Grid: (n_queries, batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_mix_depth_batch(
    device const float* BlocksNorm [[buffer(0)]],
    device const float* Cur [[buffer(1)]],
    device const float* Query [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Ink2PMixDepthBatchParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_idx = tgid.x;
    uint m = tgid.y;
    if (q_idx >= p.n_queries || m >= p.batch_m || p.h == 0u) {
        return;
    }
    threadgroup float sg_red[8];
    threadgroup float tg_scores[36];
    threadgroup float tg_weights[36];

    uint tid = tptg.x;
    uint n_blk = min(p.n_blocks, 34u);
    device const float* cur_m = Cur + ulong(m) * ulong(p.h);
    device const float* qv = Query + ulong(q_idx) * ulong(p.h);
    device const float* blk_base = BlocksNorm + ulong(m) * ulong(p.blocks_tok_stride);

    float sq = 0.0f;
    float cur_dot = 0.0f;
    for (uint i = tid; i < p.h; i += 256u) {
        float cv = cur_m[i];
        sq = fma(cv, cv, sq);
        cur_dot = fma(cv, qv[i], cur_dot);
    }
    float s_sq = simd_sum(sq);
    if (lane == 0u) { sg_red[sg] = s_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3])
                 + (sg_red[4] + sg_red[5]) + (sg_red[6] + sg_red[7]);
    float inv_cur = rsqrt(tot_sq / float(p.h) + 1e-6f);
    float inv_sqrt_h = rsqrt(float(p.h));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s_cd = simd_sum(cur_dot);
    if (lane == 0u) { sg_red[sg] = s_cd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float d_cur = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3])
                    + (sg_red[4] + sg_red[5]) + (sg_red[6] + sg_red[7]);
        tg_scores[n_blk] = (d_cur * inv_cur) * inv_sqrt_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < n_blk; ++b) {
        device const float* st = blk_base + ulong(b) * ulong(p.h);
        float bd = 0.0f;
        for (uint i = tid; i < p.h; i += 256u) {
            bd = fma(st[i], qv[i], bd);
        }
        float s_bd = simd_sum(bd);
        if (lane == 0u) { sg_red[sg] = s_bd; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float d_b = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3])
                      + (sg_red[4] + sg_red[5]) + (sg_red[6] + sg_red[7]);
            tg_scores[b] = d_b * inv_sqrt_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint n_states = n_blk + 1u;
        float max_s = tg_scores[0];
        for (uint b = 1u; b < n_states; ++b) {
            max_s = max(max_s, tg_scores[b]);
        }
        float sum_e = 0.0f;
        for (uint b = 0u; b < n_states; ++b) {
            float e = exp(tg_scores[b] - max_s);
            tg_weights[b] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / max(sum_e, 1e-30f);
        for (uint b = 0u; b < n_states; ++b) {
            tg_weights[b] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_cur = tg_weights[n_blk];
    device float* out_base = Out + ulong(m) * ulong(p.out_tok_stride);
    for (uint i = tid; i < p.h; i += 256u) {
        float acc = w_cur * (cur_m[i] * inv_cur);
        for (uint b = 0u; b < n_blk; ++b) {
            acc = fma(tg_weights[b], blk_base[ulong(b) * ulong(p.h) + ulong(i)], acc);
        }
        if (p.broadcast_3 != 0u && p.n_queries == 1u) {
            out_base[i] = acc;
            out_base[p.h + i] = acc;
            out_base[2u * p.h + i] = acc;
        } else {
            out_base[ulong(q_idx) * ulong(p.h) + ulong(i)] = acc;
        }
    }
}

// 5a) Loop controller input preparation: [rms_norm_no_gamma(cur, 1e-6); rms_norm_no_gamma(msg, 1e-6)].
// Grid: (n_branches, batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_loop_ctrl_prep(
    device const float* Cur [[buffer(0)]],
    device const float* Msgs [[buffer(1)]],
    device float* GateIn [[buffer(2)]],
    constant Ink2PLoopPrepParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint b = tgid.x;
    uint m = tgid.y;
    if (b >= p.n_branches || m >= p.batch_m || p.h == 0u) {
        return;
    }
    threadgroup float sg_c[8];
    threadgroup float sg_m[8];
    uint tid = tptg.x;

    device const float* cur_p =
        Cur + ulong(m) * ulong(p.cur_tok_stride) + ulong(p.cur_base + b) * ulong(p.h);
    device const float* msg_p =
        Msgs + ulong(m) * ulong(p.msg_tok_stride) + ulong(p.msg_base + b) * ulong(p.h);
    device float* dst_p =
        GateIn + ulong(m * p.n_branches + b) * ulong(2u * p.h);

    float sq_c = 0.0f;
    float sq_m = 0.0f;
    for (uint i = tid; i < p.h; i += 256u) {
        float cv = cur_p[i];
        float mv = msg_p[i];
        sq_c = fma(cv, cv, sq_c);
        sq_m = fma(mv, mv, sq_m);
    }
    float sc = simd_sum(sq_c);
    float sm = simd_sum(sq_m);
    if (lane == 0u) {
        sg_c[sg] = sc;
        sg_m[sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_c = rsqrt(((sg_c[0] + sg_c[1]) + (sg_c[2] + sg_c[3])
                       + (sg_c[4] + sg_c[5]) + (sg_c[6] + sg_c[7])) / float(p.h) + 1e-6f);
    float inv_m = rsqrt(((sg_m[0] + sg_m[1]) + (sg_m[2] + sg_m[3])
                       + (sg_m[4] + sg_m[5]) + (sg_m[6] + sg_m[7])) / float(p.h) + 1e-6f);

    for (uint i = tid; i < p.h; i += 256u) {
        dst_p[i] = cur_p[i] * inv_c;
        dst_p[p.h + i] = msg_p[i] * inv_m;
    }
}

// 5b) Loop controller apply: cur = cur - tanh(forget) * cur + tanh(gain) * msg.
// Grid: (ceil(h / 256), batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_loop_ctrl_apply(
    device float* Cur [[buffer(0)]],
    device const float* Msgs [[buffer(1)]],
    device const float* Gain [[buffer(2)]],
    device const float* Forget [[buffer(3)]],
    constant Ink2PLoopApplyBatchParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.h || m >= p.batch_m) {
        return;
    }
    ulong ci = ulong(m) * ulong(p.cur_tok_stride) + ulong(p.cur_off + i);
    ulong mi = ulong(m) * ulong(p.msg_tok_stride) + ulong(p.msg_off + i);
    ulong gi = ulong(m) * ulong(p.gf_tok_stride) + ulong(p.gf_off + i);
    float cv = Cur[ci];
    float g = tv_ink2_safe_tanh(Gain[gi]);
    float f = tv_ink2_safe_tanh(Forget[gi]);
    Cur[ci] = cv - f * cv + g * Msgs[mi];
}

// 6a) Parallel causal short-convolution across batch_m reading Hist read-only.
// Grid: (ceil(channels / 256), batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_shortconv_batch(
    device const float* XRaw [[buffer(0)]],
    device const float* Weight [[buffer(1)]],
    device const float* DynTaps [[buffer(2)]],
    device const float* Hist [[buffer(3)]],
    device const float* Res [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant Ink2PShortConvBatchParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint m = gid.y;
    if (c >= p.channels || m >= p.batch_m) {
        return;
    }
    uint n_conv = max(p.n_conv, 1u);
    uint hlen = n_conv - 1u;
    ulong ch = ulong(p.channels);
    ulong h_off = ulong(c) * ulong(hlen);
    ulong w_off = ulong(c) * ulong(n_conv);

    float cur = XRaw[ulong(m) * ch + ulong(c)];
    float acc = cur * Weight[w_off + ulong(hlen)];
    for (uint k = 0u; k < hlen; ++k) {
        uint lag = hlen - k;
        float v_lag = (m >= lag)
            ? XRaw[ulong(m - lag) * ch + ulong(c)]
            : Hist[h_off + ulong(hlen + m - lag)];
        acc = fma(v_lag, Weight[w_off + ulong(k)], acc);
    }
    if (p.has_dyn != 0u && p.head_dim > 0u) {
        uint head = c / p.head_dim;
        ulong t_off = ulong(m) * ulong(p.n_head_kv * n_conv) + ulong(head * n_conv);
        acc = fma(cur, DynTaps[t_off], acc);
        for (uint lag = 1u; lag < n_conv; ++lag) {
            float v_lag = (m >= lag)
                ? XRaw[ulong(m - lag) * ch + ulong(c)]
                : Hist[h_off + ulong(hlen + m - lag)];
            acc = fma(v_lag, DynTaps[t_off + ulong(lag)], acc);
        }
    }
    float scale = rsqrt(float(((p.has_dyn != 0u) ? 2u : 1u) * n_conv + 1u));
    float y = (cur + acc) * scale;
    if (p.add_res != 0u) {
        y += Res[ulong(m) * ch + ulong(c)];
    }
    Out[ulong(m) * ch + ulong(c)] = y;
}

// 6b) Commit updated short-convolution history tail after tv_ink2_shortconv_batch.
// Grid: (ceil(channels / 256), 1, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_shortconv_commit_hist(
    device const float* XRaw [[buffer(0)]],
    device float* Hist [[buffer(1)]],
    constant Ink2PShortConvBatchParams& p [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    uint n_conv = max(p.n_conv, 1u);
    if (c >= p.channels || n_conv <= 1u || p.batch_m == 0u) {
        return;
    }
    uint hlen = min(n_conv - 1u, 16u);
    ulong ch = ulong(p.channels);
    ulong h_off = ulong(c) * ulong(n_conv - 1u);
    float old_h[16];
    for (uint k = 0u; k < hlen; ++k) {
        old_h[k] = Hist[h_off + ulong(k)];
    }
    for (uint k = 0u; k < hlen; ++k) {
        uint lag = hlen - k;
        Hist[h_off + ulong(k)] = (p.batch_m >= lag)
            ? XRaw[ulong(p.batch_m - lag) * ch + ulong(c)]
            : old_h[k + p.batch_m];
    }
}

// 7a) Per-(head, token) Q & Rel scaled L2 clip + global tau scaling.
// Grid: (ceil(n_head / 4), batch_m, 1), TPTG: (32, 4, 1).
kernel void tv_ink2_qr_clip_tau(
    device float* Q [[buffer(0)]],
    device float* R [[buffer(1)]],
    device const float* QClip [[buffer(2)]],
    device const float* RelClip [[buffer(3)]],
    device const float* Tau [[buffer(4)]],
    constant Ink2PQkrvPrepParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint head = tgid.x * 4u + tptg.y;
    uint m = tgid.y;
    if (head >= p.n_head || m >= p.batch_m) {
        return;
    }
    float tau_m = (p.is_swa != 0u) ? 1.0f : Tau[m];
    ulong q_dim = ulong(p.n_head) * ulong(p.head_dim);
    device float* qh = Q + ulong(m) * q_dim + ulong(head * p.head_dim);
    device const float* qsc = QClip + ulong(head * p.head_dim);

    float q_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = qh[d] * qsc[d];
        qh[d] = v;
        q_sq = fma(v, v, q_sq);
    }
    float q_norm = sqrt(simd_sum(q_sq));
    float q_fac = ((q_norm > p.qk_clip && p.qk_clip > 0.0f) ? (p.qk_clip / q_norm) : 1.0f) * tau_m;
    if (q_fac != 1.0f) {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            qh[d] *= q_fac;
        }
    }

    if (p.has_rel != 0u && p.d_rel > 0u) {
        ulong r_dim = ulong(p.n_head) * ulong(p.d_rel);
        device float* rh = R + ulong(m) * r_dim + ulong(head * p.d_rel);
        device const float* rsc = RelClip + ulong(head * p.d_rel);
        float r_sq = 0.0f;
        for (uint j = lane; j < p.d_rel; j += 32u) {
            float v = rh[j] * rsc[j];
            rh[j] = v;
            r_sq = fma(v, v, r_sq);
        }
        float r_norm = sqrt(simd_sum(r_sq));
        float r_fac =
            ((r_norm > p.rel_clip && p.rel_clip > 0.0f) ? (p.rel_clip / r_norm) : 1.0f) * tau_m;
        if (r_fac != 1.0f) {
            for (uint j = lane; j < p.d_rel; j += 32u) {
                rh[j] *= r_fac;
            }
        }
    }
}

// 7b) Per-(kv_head, token) K L2 clip, V no-gamma RMSNorm, and FP32 KV cache append.
// Grid: (ceil(n_head_kv / 4), batch_m, 1), TPTG: (32, 4, 1).
kernel void tv_ink2_kv_clip_norm_store(
    device const float* KIn [[buffer(0)]],
    device const float* VIn [[buffer(1)]],
    device float* KCache [[buffer(2)]],
    device float* VCache [[buffer(3)]],
    device uint* PosCache [[buffer(4)]],
    constant Ink2PQkrvPrepParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint kh = tgid.x * 4u + tptg.y;
    uint m = tgid.y;
    if (kh >= p.n_head_kv || m >= p.batch_m || p.head_dim == 0u) {
        return;
    }
    ulong kv_dim = ulong(p.n_head_kv) * ulong(p.head_dim);
    device const float* ks = KIn + ulong(m) * kv_dim + ulong(kh * p.head_dim);
    device const float* vs = VIn + ulong(m) * kv_dim + ulong(kh * p.head_dim);

    float k_sq = 0.0f;
    float v_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float kv = ks[d];
        float vv = vs[d];
        k_sq = fma(kv, kv, k_sq);
        v_sq = fma(vv, vv, v_sq);
    }
    float k_norm = sqrt(simd_sum(k_sq));
    float k_fac = (k_norm > p.qk_clip && p.qk_clip > 0.0f) ? (p.qk_clip / k_norm) : 1.0f;
    float v_inv = rsqrt(simd_sum(v_sq) / float(p.head_dim) + p.eps);

    ulong slot_idx = ulong(p.prev_len + m);
    device float* k_dst = KCache + slot_idx * kv_dim + ulong(kh * p.head_dim);
    device float* v_dst = VCache + slot_idx * kv_dim + ulong(kh * p.head_dim);
    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_dst[d] = ks[d] * k_fac;
        v_dst[d] = vs[d] * v_inv;
    }
    if (kh == 0u && lane == 0u) {
        PosCache[slot_idx] = p.start_pos + m;
    }
}

// 8a) Parallel Causal GQA + Virtual Zero Sink + Relative Bias + Sigmoid Output Gate.
// Grid: (ceil(n_head / 4), batch_m, 1), TPTG: (32, 4, 1) = 1 SIMD-group per (head, token).
kernel void tv_ink2_causal_gqa_attn(
    device const float* Q [[buffer(0)]],
    device const float* KCache [[buffer(1)]],
    device const float* VCache [[buffer(2)]],
    device const uint* PosCache [[buffer(3)]],
    device const float* Sinks [[buffer(4)]],
    device const float* R [[buffer(5)]],
    device const float* RelBias [[buffer(6)]],
    device const float* GateLogits [[buffer(7)]],
    device float* AttnOut [[buffer(8)]],
    constant Ink2PCausalAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint head = tgid.x * 4u + tptg.y;
    uint m = tgid.y;
    if (head >= p.n_head || m >= p.batch_m) {
        return;
    }
    uint group_size = max(p.n_head / max(p.n_head_kv, 1u), 1u);
    uint kh = min(head / group_size, p.n_head_kv - 1u);
    ulong q_dim = ulong(p.n_head) * ulong(p.head_dim);
    ulong kv_dim = ulong(p.n_head_kv) * ulong(p.head_dim);

    uint pos_m = p.start_pos + m;
    uint end_idx = p.prev_len + m;
    uint start_idx = (p.is_swa != 0u && (end_idx + 1u > p.window_size))
        ? (end_idx + 1u - p.window_size)
        : 0u;

    float sink_h = Sinks[ulong(m) * ulong(p.n_head) + ulong(head)];
    device const float* qh = Q + ulong(m) * q_dim + ulong(head * p.head_dim);
    bool use_fast_r = (p.has_rel != 0u && p.d_rel > 0u && p.d_rel <= 32u);
    float r_lane = (use_fast_r && lane < p.d_rel)
        ? R[ulong(m) * ulong(p.n_head * p.d_rel) + ulong(head * p.d_rel + lane)]
        : 0.0f;

    float m_max = 0.0f; // Virtual zero-logit sink
    float l_sum = 1.0f;

    if (p.head_dim == 128u) {
        float4 q4 = reinterpret_cast<device const float4*>(qh)[lane];
        float4 o4 = float4(0.0f);

        for (uint idx = start_idx; idx <= end_idx; ++idx) {
            uint c_pos = PosCache[idx];
            uint dist = (pos_m >= c_pos) ? (pos_m - c_pos) : 0u;
            ulong kv_off = ulong(idx) * kv_dim + ulong(kh * 128u);
            float4 k4 = reinterpret_cast<device const float4*>(KCache + kv_off)[lane];
            float4 prod = q4 * k4;
            float dot = simd_sum((prod.x + prod.y) + (prod.z + prod.w));

            float rel_b = 0.0f;
            if (p.has_rel != 0u && dist < p.rel_extent) {
                if (use_fast_r) {
                    float rb_lane = (lane < p.d_rel)
                        ? RelBias[ulong(dist) * ulong(p.d_rel) + ulong(lane)]
                        : 0.0f;
                    rel_b = simd_sum(r_lane * rb_lane);
                } else {
                    device const float* rh =
                        R + ulong(m) * ulong(p.n_head * p.d_rel) + ulong(head * p.d_rel);
                    device const float* rb = RelBias + ulong(dist) * ulong(p.d_rel);
                    float racc = 0.0f;
                    for (uint j = lane; j < p.d_rel; j += 32u) {
                        racc = fma(rh[j], rb[j], racc);
                    }
                    rel_b = simd_sum(racc);
                }
            }

            float s = fma(dot, p.qk_scale, rel_b) - sink_h;
            float m_new = max(m_max, s);
            float alpha = exp(m_max - m_new);
            float beta = exp(s - m_new);
            l_sum = fma(l_sum, alpha, beta);
            float4 v4 = reinterpret_cast<device const float4*>(VCache + kv_off)[lane];
            o4 = o4 * alpha + v4 * beta;
            m_max = m_new;
        }

        float inv_l = 1.0f / l_sum;
        float4 res = o4 * inv_l;
        ulong out_off = ulong(m) * q_dim + ulong(head * 128u);
        if (p.has_gate != 0u) {
            float4 g4 = reinterpret_cast<device const float4*>(GateLogits + out_off)[lane];
            res.x *= tv_ink2_safe_sigmoid(g4.x);
            res.y *= tv_ink2_safe_sigmoid(g4.y);
            res.z *= tv_ink2_safe_sigmoid(g4.z);
            res.w *= tv_ink2_safe_sigmoid(g4.w);
        }
        reinterpret_cast<device float4*>(AttnOut + out_off)[lane] = res;
    } else {
        float q_reg[8];
        float o_reg[8];
        uint n_chunks = min((p.head_dim + 31u) >> 5u, 8u);
        for (uint u = 0u; u < n_chunks; ++u) {
            uint d = u * 32u + lane;
            q_reg[u] = (d < p.head_dim) ? qh[d] : 0.0f;
            o_reg[u] = 0.0f;
        }

        for (uint idx = start_idx; idx <= end_idx; ++idx) {
            uint c_pos = PosCache[idx];
            uint dist = (pos_m >= c_pos) ? (pos_m - c_pos) : 0u;
            ulong kv_off = ulong(idx) * kv_dim + ulong(kh * p.head_dim);
            device const float* kh_p = KCache + kv_off;
            device const float* vh_p = VCache + kv_off;
            float p_acc = 0.0f;
            for (uint u = 0u; u < n_chunks; ++u) {
                uint d = u * 32u + lane;
                if (d < p.head_dim) {
                    p_acc = fma(q_reg[u], kh_p[d], p_acc);
                }
            }
            float dot = simd_sum(p_acc);

            float rel_b = 0.0f;
            if (p.has_rel != 0u && dist < p.rel_extent) {
                if (use_fast_r) {
                    float rb_lane = (lane < p.d_rel)
                        ? RelBias[ulong(dist) * ulong(p.d_rel) + ulong(lane)]
                        : 0.0f;
                    rel_b = simd_sum(r_lane * rb_lane);
                } else {
                    device const float* rh =
                        R + ulong(m) * ulong(p.n_head * p.d_rel) + ulong(head * p.d_rel);
                    device const float* rb = RelBias + ulong(dist) * ulong(p.d_rel);
                    float racc = 0.0f;
                    for (uint j = lane; j < p.d_rel; j += 32u) {
                        racc = fma(rh[j], rb[j], racc);
                    }
                    rel_b = simd_sum(racc);
                }
            }

            float s = fma(dot, p.qk_scale, rel_b) - sink_h;
            float m_new = max(m_max, s);
            float alpha = exp(m_max - m_new);
            float beta = exp(s - m_new);
            l_sum = fma(l_sum, alpha, beta);
            for (uint u = 0u; u < n_chunks; ++u) {
                uint d = u * 32u + lane;
                if (d < p.head_dim) {
                    o_reg[u] = fma(o_reg[u], alpha, beta * vh_p[d]);
                }
            }
            m_max = m_new;
        }

        float inv_l = 1.0f / l_sum;
        ulong out_off = ulong(m) * q_dim + ulong(head * p.head_dim);
        for (uint u = 0u; u < n_chunks; ++u) {
            uint d = u * 32u + lane;
            if (d < p.head_dim) {
                float val = o_reg[u] * inv_l;
                if (p.has_gate != 0u) {
                    val *= tv_ink2_safe_sigmoid(GateLogits[out_off + ulong(d)]);
                }
                AttnOut[out_off + ulong(d)] = val;
            }
        }
    }
}

// 8b) Race-free per-column SWA sliding-window KV compaction when prev_len + batch_m > window_size.
// Grid: (ceil(kv_dim / 256), 1, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_swa_compact_kv(
    device float* KCache [[buffer(0)]],
    device float* VCache [[buffer(1)]],
    device uint* PosCache [[buffer(2)]],
    constant Ink2PSwaCompactParams& p [[buffer(3)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.kv_dim || p.excess == 0u) {
        return;
    }
    ulong kvd = ulong(p.kv_dim);
    for (uint r = 0u; r < p.window_size; ++r) {
        ulong dst = ulong(r) * kvd + ulong(c);
        ulong src = ulong(r + p.excess) * kvd + ulong(c);
        KCache[dst] = KCache[src];
        VCache[dst] = VCache[src];
    }
    if (c == 0u) {
        for (uint r = 0u; r < p.window_size; ++r) {
            PosCache[r] = PosCache[r + p.excess];
        }
    }
}

// 9a) Parallel Top-K Sigmoid+Bias Router + Atomic Per-Expert Bin Assignment.
// Grid: (ceil(batch_m / 4), 1, 1), TPTG: (32, 4, 1) = 4 tokens per TG.
kernel void tv_ink2_router_topk_bin(
    device const float* Logits [[buffer(0)]],
    device const float* Bias [[buffer(1)]],
    device atomic_uint* ExpCounts [[buffer(2)]],
    device uint* ExpTok [[buffer(3)]],
    device uint* ExpSlot [[buffer(4)]],
    device float* ExpWeight [[buffer(5)]],
    device uint* DirectIds [[buffer(6)]],
    device float* DirectWeights [[buffer(7)]],
    constant Ink2PRouterBinParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint sg = tptg.y;
    uint m = tgid.x * 4u + sg;
    if (m >= p.batch_m || p.n_exp == 0u || p.top_k == 0u) {
        return;
    }

    threadgroup float probs[4][256];
    threadgroup float scores[4][256];

    uint n_exp = min(p.n_exp, 256u);
    uint top_k = min(p.top_k, min(n_exp, 16u));
    device const float* log_m = Logits + ulong(m) * ulong(p.n_exp);
    for (uint e = lane; e < n_exp; e += 32u) {
        float pr = tv_ink2_safe_sigmoid(log_m[e]);
        probs[sg][e] = pr;
        scores[sg][e] = pr + Bias[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint top_ids[16];
    float top_wts[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < top_k; ++k) {
        float my_v = -INFINITY;
        uint my_i = 0xFFFFFFFFu;
        for (uint e = lane; e < n_exp; e += 32u) {
            float v = scores[sg][e];
            if (v > my_v || (v == my_v && e < my_i)) {
                my_v = v;
                my_i = e;
            }
        }
        float wmax = simd_max(my_v);
        uint cand = (my_v == wmax) ? my_i : 0xFFFFFFFFu;
        uint best_i = simd_min(cand);
        if (lane == 0u) {
            top_ids[k] = best_i;
            float pr = probs[sg][best_i];
            top_wts[k] = pr;
            w_sum += pr;
            scores[sg][best_i] = -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        float denom = max(w_sum + 1e-20f, 1e-20f);
        float mult = p.route_scale / denom;
        for (uint k = 0u; k < top_k; ++k) {
            uint eid = top_ids[k];
            float rw = top_wts[k] * mult;
            DirectIds[ulong(m) * ulong(top_k) + ulong(k)] = eid;
            DirectWeights[ulong(m) * ulong(top_k) + ulong(k)] = rw;
            if (p.batch_m > 1u) {
                uint pos = atomic_fetch_add_explicit(&ExpCounts[eid], 1u, memory_order_relaxed);
                ulong bidx = ulong(eid) * ulong(p.max_batch) + ulong(pos);
                ExpTok[bidx] = m;
                ExpSlot[bidx] = k;
                ExpWeight[bidx] = rw;
            }
        }
    }
}

// 9b) Pack per-expert bins into compact BM=16 work tiles and reset ExpCounts to 0.
// Grid: (1, 1, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_router_pack_tiles(
    device atomic_uint* ExpCounts [[buffer(0)]],
    device uint* TileCount [[buffer(1)]],
    device Ink2MoeWorkTile* Tiles [[buffer(2)]],
    constant Ink2PRouterBinParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup uint tg_cnt[256];
    uint n_exp = min(p.n_exp, 256u);
    if (tid < 256u) {
        tg_cnt[tid] = (tid < n_exp)
            ? atomic_exchange_explicit(&ExpCounts[tid], 0u, memory_order_relaxed)
            : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint ts = (p.tile_m > 0u) ? p.tile_m : 16u;
        uint n_tiles = 0u;
        for (uint eid = 0u; eid < n_exp; ++eid) {
            uint cnt = tg_cnt[eid];
            for (uint off = 0u; off < cnt; off += ts) {
                Ink2MoeWorkTile t;
                t.eid = eid;
                t.off = off;
                t.rem = min(ts, cnt - off);
                t._pad0 = 0u;
                Tiles[n_tiles] = t;
                n_tiles += 1u;
            }
        }
        TileCount[0] = n_tiles;
    }
}

// 9c) Expert-Grouped simdgroup_float8x8 Group32 (Q4/Q2) MoE Gate+Up + SITU (BM=16, BN=32, BK=32).
// Grid: (ceil(inter / 32), max_tiles, 1), TPTG: (128, 1, 1) = 4 SIMD-groups.
kernel void tv_ink2_moe_g32_w13_grouped(
    device const uchar* PackedW13 [[buffer(0)]],
    device const half* ScalesW13 [[buffer(1)]],
    device const uint* TileCount [[buffer(2)]],
    device const Ink2MoeWorkTile* Tiles [[buffer(3)]],
    device const uint* ExpTok [[buffer(4)]],
    device const uint* ExpSlot [[buffer(5)]],
    device const float* X [[buffer(6)]],
    device float* MidOut [[buffer(7)]],
    constant Ink2PMoeGroupedW13Params& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) {
        return;
    }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.inter) {
        return;
    }

    Ink2MoeWorkTile tile = Tiles[t_idx];
    uint eid = tile.eid;
    uint off = tile.off;
    uint rem = min(tile.rem, 16u);

    threadgroup uint tg_tok[16];
    threadgroup uint tg_slot[16];
    threadgroup float tg_x[16 * 32];
    threadgroup float tg_wg[32 * 32];
    threadgroup float tg_wu[32 * 32];
    threadgroup float tg_epg[4 * 64];
    threadgroup float tg_epu[4 * 64];

    if (tid < 16u) {
        ulong bidx = ulong(eid) * ulong(p.max_batch) + ulong(off + tid);
        tg_tok[tid] = (tid < rem) ? ExpTok[bidx] : 0u;
        tg_slot[tid] = (tid < rem) ? ExpSlot[bidx] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong exp_bytes = ulong(p.exp_bytes_lo) | (ulong(p.exp_bytes_hi) << 32u);
    ulong exp_groups = ulong(p.exp_groups_lo) | (ulong(p.exp_groups_hi) << 32u);
    device const uchar* base = PackedW13 + ulong(eid) * exp_bytes;
    device const half* s_base = ScalesW13 + ulong(eid) * exp_groups;

    uint m0 = (sg >> 1u) * 8u;   // 0 or 8
    uint n0 = (sg & 1u) * 16u;   // 0 or 16
    simdgroup_float8x8 cg0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 cg1 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 cu0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 cu1 = simdgroup_float8x8(0.0f);

    uint xm = tid >> 3u;           // 0..15
    uint xk = (tid & 7u) * 4u;     // 0, 4, ..., 28
    uint wn = tid >> 2u;           // 0..31
    uint wk = (tid & 3u) * 8u;     // 0, 8, 16, 24

    for (uint kb = 0u; kb < p.h; kb += 32u) {
        uint x_dst = xm * 32u + xk;
        if (xm < rem && kb + xk + 4u <= p.h && (p.h & 3u) == 0u) {
            device const float* xp = X + ulong(tg_tok[xm]) * ulong(p.h) + ulong(kb + xk);
            *reinterpret_cast<threadgroup float4*>(tg_x + x_dst) =
                *reinterpret_cast<device const float4*>(xp);
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[x_dst + j] = (xm < rem && (kb + xk + j < p.h))
                    ? X[ulong(tg_tok[xm]) * ulong(p.h) + ulong(kb + xk + j)]
                    : 0.0f;
            }
        }

        uint row_j = n_base + wn;
        uint w_dst = wn * 32u + wk;
        if (row_j < p.inter && p.expert_bits == 4u && (p.h & 31u) == 0u) {
            ulong g_elem = ulong(row_j) * ulong(p.h) + ulong(kb + wk);
            ulong u_elem = ulong(p.inter + row_j) * ulong(p.h) + ulong(kb + wk);
            float sg_val = float(s_base[g_elem >> 5u]);
            float su_val = float(s_base[u_elem >> 5u]);
            uint gp4 = *reinterpret_cast<device const uint*>(base + (g_elem >> 1u));
            uint up4 = *reinterpret_cast<device const uint*>(base + (u_elem >> 1u));
            for (uint j = 0u; j < 8u; ++j) {
                uint gc = (gp4 >> (j * 4u)) & 0xFu;
                uint uc = (up4 >> (j * 4u)) & 0xFu;
                tg_wg[w_dst + j] = (float(gc) - 7.5f) * sg_val;
                tg_wu[w_dst + j] = (float(uc) - 7.5f) * su_val;
            }
        } else if (row_j < p.inter && p.expert_bits == 4u) {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kb + wk + j;
                if (col < p.h) {
                    ulong gi = ulong(row_j) * ulong(p.h) + ulong(col);
                    ulong ui = ulong(p.inter + row_j) * ulong(p.h) + ulong(col);
                    uint gc = (gi & 1ul) ? ((uint(base[gi >> 1u]) >> 4u) & 0xFu) : (uint(base[gi >> 1u]) & 0xFu);
                    uint uc = (ui & 1ul) ? ((uint(base[ui >> 1u]) >> 4u) & 0xFu) : (uint(base[ui >> 1u]) & 0xFu);
                    tg_wg[w_dst + j] = (float(gc) - 7.5f) * float(s_base[gi >> 5u]);
                    tg_wu[w_dst + j] = (float(uc) - 7.5f) * float(s_base[ui >> 5u]);
                } else {
                    tg_wg[w_dst + j] = 0.0f;
                    tg_wu[w_dst + j] = 0.0f;
                }
            }
        } else if (row_j < p.inter) {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kb + wk + j;
                if (col < p.h) {
                    ulong gi = ulong(row_j) * ulong(p.h) + ulong(col);
                    ulong ui = ulong(p.inter + row_j) * ulong(p.h) + ulong(col);
                    uint gc = (uint(base[gi >> 2u]) >> ((gi & 3ul) << 1u)) & 3u;
                    uint uc = (uint(base[ui >> 2u]) >> ((ui & 3ul) << 1u)) & 3u;
                    tg_wg[w_dst + j] = (float(gc) - 1.5f) * float(s_base[gi >> 5u]);
                    tg_wu[w_dst + j] = (float(uc) - 1.5f) * float(s_base[ui >> 5u]);
                } else {
                    tg_wg[w_dst + j] = 0.0f;
                    tg_wu[w_dst + j] = 0.0f;
                }
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_wg[w_dst + j] = 0.0f;
                tg_wu[w_dst + j] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a, bg0, bg1, bu0, bu1;
            simdgroup_load(a, &tg_x[m0 * 32u + ks], 32ul);
            simdgroup_load(bg0, &tg_wg[(n0 + 0u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_load(bg1, &tg_wg[(n0 + 8u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_load(bu0, &tg_wu[(n0 + 0u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_load(bu1, &tg_wu[(n0 + 8u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_multiply_accumulate(cg0, a, bg0, cg0);
            simdgroup_multiply_accumulate(cg1, a, bg1, cg1);
            simdgroup_multiply_accumulate(cu0, a, bu0, cu0);
            simdgroup_multiply_accumulate(cu1, a, bu1, cu1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* epg = &tg_epg[sg * 64u];
    threadgroup float* epu = &tg_epu[sg * 64u];
    for (uint nj = 0u; nj < 2u; ++nj) {
        simdgroup_store((nj == 0u) ? cg0 : cg1, epg, 8ul);
        simdgroup_store((nj == 0u) ? cu0 : cu1, epu, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint loc_m = m0 + (idx >> 3u);
            uint n = n_base + n0 + nj * 8u + (idx & 7u);
            if (loc_m < rem && n < p.inter) {
                float gv = epg[idx];
                float uv = epu[idx];
                float sig = tv_ink2_safe_sigmoid(gv);
                float g_act = p.beta * tv_ink2_safe_tanh(gv * p.inv_beta) * sig;
                float u_act = (p.lb > 0.0f) ? (p.lb * tv_ink2_safe_tanh(uv * p.inv_lb)) : uv;
                ulong dst_idx =
                    ulong(tg_tok[loc_m] * p.top_k + tg_slot[loc_m]) * ulong(p.inter) + ulong(n);
                MidOut[dst_idx] = g_act * u_act;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9d) Expert-Grouped simdgroup_float8x8 Group32 (Q4/Q2) MoE W2 Down (BM=16, BN=32, BK=32).
// Writes weighted output into SlotOut[(tok_m * top_k + slot_k) * h + row] for deterministic sum.
// Grid: (ceil(h / 32), max_tiles, 1), TPTG: (128, 1, 1).
kernel void tv_ink2_moe_g32_w2_grouped(
    device const uchar* PackedW2 [[buffer(0)]],
    device const half* ScalesW2 [[buffer(1)]],
    device const uint* TileCount [[buffer(2)]],
    device const Ink2MoeWorkTile* Tiles [[buffer(3)]],
    device const uint* ExpTok [[buffer(4)]],
    device const uint* ExpSlot [[buffer(5)]],
    device const float* ExpWeight [[buffer(6)]],
    device const float* MidIn [[buffer(7)]],
    device float* SlotOut [[buffer(8)]],
    constant Ink2PMoeGroupedW2Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) {
        return;
    }
    uint tid = tptg.x;
    uint n_base = tgid.x * 32u;
    if (n_base >= p.h) {
        return;
    }

    Ink2MoeWorkTile tile = Tiles[t_idx];
    uint eid = tile.eid;
    uint off = tile.off;
    uint rem = min(tile.rem, 16u);

    threadgroup uint tg_mslot[16];
    threadgroup float tg_rw[16];
    threadgroup float tg_x[16 * 32];
    threadgroup float tg_w[32 * 32];
    threadgroup float tg_ep[4 * 64];

    if (tid < 16u) {
        ulong bidx = ulong(eid) * ulong(p.max_batch) + ulong(off + tid);
        if (tid < rem) {
            tg_mslot[tid] = ExpTok[bidx] * p.top_k + ExpSlot[bidx];
            tg_rw[tid] = ExpWeight[bidx];
        } else {
            tg_mslot[tid] = 0u;
            tg_rw[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong exp_bytes = ulong(p.exp_bytes_lo) | (ulong(p.exp_bytes_hi) << 32u);
    ulong exp_groups = ulong(p.exp_groups_lo) | (ulong(p.exp_groups_hi) << 32u);
    device const uchar* base = PackedW2 + ulong(eid) * exp_bytes;
    device const half* s_base = ScalesW2 + ulong(eid) * exp_groups;

    uint m0 = (sg >> 1u) * 8u;
    uint n0 = (sg & 1u) * 16u;
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);

    uint xm = tid >> 3u;
    uint xk = (tid & 7u) * 4u;
    uint wn = tid >> 2u;
    uint wk = (tid & 3u) * 8u;

    for (uint kb = 0u; kb < p.inter; kb += 32u) {
        uint x_dst = xm * 32u + xk;
        if (xm < rem && kb + xk + 4u <= p.inter && (p.inter & 3u) == 0u) {
            device const float* mp = MidIn + ulong(tg_mslot[xm]) * ulong(p.inter) + ulong(kb + xk);
            *reinterpret_cast<threadgroup float4*>(tg_x + x_dst) =
                *reinterpret_cast<device const float4*>(mp);
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                tg_x[x_dst + j] = (xm < rem && (kb + xk + j < p.inter))
                    ? MidIn[ulong(tg_mslot[xm]) * ulong(p.inter) + ulong(kb + xk + j)]
                    : 0.0f;
            }
        }

        uint row_r = n_base + wn;
        uint w_dst = wn * 32u + wk;
        if (row_r < p.h && p.expert_bits == 4u && (p.inter & 31u) == 0u) {
            ulong w_elem = ulong(row_r) * ulong(p.inter) + ulong(kb + wk);
            float sw_val = float(s_base[w_elem >> 5u]);
            uint wp4 = *reinterpret_cast<device const uint*>(base + (w_elem >> 1u));
            for (uint j = 0u; j < 8u; ++j) {
                uint wc = (wp4 >> (j * 4u)) & 0xFu;
                tg_w[w_dst + j] = (float(wc) - 7.5f) * sw_val;
            }
        } else if (row_r < p.h && p.expert_bits == 4u) {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kb + wk + j;
                if (col < p.inter) {
                    ulong wi = ulong(row_r) * ulong(p.inter) + ulong(col);
                    uint wc = (wi & 1ul) ? ((uint(base[wi >> 1u]) >> 4u) & 0xFu) : (uint(base[wi >> 1u]) & 0xFu);
                    tg_w[w_dst + j] = (float(wc) - 7.5f) * float(s_base[wi >> 5u]);
                } else {
                    tg_w[w_dst + j] = 0.0f;
                }
            }
        } else if (row_r < p.h) {
            for (uint j = 0u; j < 8u; ++j) {
                uint col = kb + wk + j;
                if (col < p.inter) {
                    ulong wi = ulong(row_r) * ulong(p.inter) + ulong(col);
                    uint wc = (uint(base[wi >> 2u]) >> ((wi & 3ul) << 1u)) & 3u;
                    tg_w[w_dst + j] = (float(wc) - 1.5f) * float(s_base[wi >> 5u]);
                } else {
                    tg_w[w_dst + j] = 0.0f;
                }
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                tg_w[w_dst + j] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a, b0, b1;
            simdgroup_load(a, &tg_x[m0 * 32u + ks], 32ul);
            simdgroup_load(b0, &tg_w[(n0 + 0u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_load(b1, &tg_w[(n0 + 8u) * 32u + ks], 32ul, ulong2(0ul), true);
            simdgroup_multiply_accumulate(c0, a, b0, c0);
            simdgroup_multiply_accumulate(c1, a, b1, c1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* ep = &tg_ep[sg * 64u];
    for (uint nj = 0u; nj < 2u; ++nj) {
        simdgroup_store((nj == 0u) ? c0 : c1, ep, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint loc_m = m0 + (idx >> 3u);
            uint n = n_base + n0 + nj * 8u + (idx & 7u);
            if (loc_m < rem && n < p.h) {
                SlotOut[ulong(tg_mslot[loc_m]) * ulong(p.h) + ulong(n)] = tg_rw[loc_m] * ep[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9e) Deterministic canonical-order reduction over top_k slots: MoeOut[m, row] = sum_{k=0..top_k} SlotOut[m, k, row].
// Grid: (ceil(h / 256), batch_m, 1), TPTG: (256, 1, 1).
kernel void tv_ink2_moe_reduce_slots(
    device const float* SlotOut [[buffer(0)]],
    device float* MoeOut [[buffer(1)]],
    constant Ink2PMoeReduceParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.x;
    uint m = gid.y;
    if (row >= p.h || m >= p.batch_m) {
        return;
    }
    ulong base = ulong(m * p.top_k) * ulong(p.h) + ulong(row);
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        acc += SlotOut[base + ulong(k) * ulong(p.h)];
    }
    MoeOut[ulong(m) * ulong(p.h) + ulong(row)] = acc;
}
