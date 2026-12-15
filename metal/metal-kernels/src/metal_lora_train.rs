//! TV-18: Native Apple Silicon Metal FP32 LoRA Forward, Backward & AdamW Training Kernels.
//!
//! Compiles embedded Metal Shading Language (MSL) FP32 kernels (16x16 tiled GEMM NN/NT/TN,
//! batched `XA` / `GB^T` LoRA reuse, RMSNorm fwd/bwd, SwiGLU fwd/bwd, RoPE fwd/bwd, causal
//! streaming Flash GQA fwd/bwd, chunked cross-entropy fwd/bwd, and on-GPU FP32 AdamW) into
//! `MTLComputePipelineState` objects on Apple Silicon unified memory (`StorageModeShared`).
//! All kernels execute in a batched `MTLCommandBuffer` and synchronize only at explicit
//! host readbacks / step boundaries.
//!
//! On non-Apple targets or without `feature = "metal"`, zero Apple frameworks are linked and
//! session creation deterministically returns `Err(CoreError::Unsupported(...))`.

use tensvode_core_error::CoreResult;

/// Embedded pure-FP32 MSL source for Apple Silicon LoRA training (17 compute kernels).
pub const MSL_TRAIN_BACKWARD_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MatmulParams {
    uint m;
    uint k;
    uint n;
    uint accumulate;
};

struct ElemParams {
    uint n;
    float alpha;
    uint _p0;
    uint _p1;
};

struct BiasParams {
    uint rows;
    uint cols;
    uint _p0;
    uint _p1;
};

struct RmsParams {
    uint rows;
    uint hidden;
    float eps;
    uint _p0;
};

struct RopeParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float rope_theta;
    uint is_backward;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct GqaParams {
    uint seq_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    float scale;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct CeParams {
    uint rows;
    uint vocab;
    float inv_sup;
    uint _p0;
};

struct AdamWParams {
    uint n;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float wd;
    float bc1;
    float bc2;
};

// 1. Tiled 16x16 FP32 GEMM: C[m,n] = (accumulate ? C : 0) + A[m,k] @ B[k,n]
kernel void tv_mtl_matmul_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint a_col = t * 16u + lid.x;
        uint b_row = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && a_col < p.k) ? A[row * p.k + a_col] : 0.0f;
        bs_tile[lid.y][lid.x] = (b_row < p.k && col < p.n) ? B[b_row * p.n + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = (p.accumulate != 0u) ? (C[idx] + acc) : acc;
    }
}

// 2. Tiled 16x16 FP32 GEMM NT: C[m,n] = (accumulate ? C : 0) + A[m,k] @ B[n,k]^T
kernel void tv_mtl_matmul_nt_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint k_a = t * 16u + lid.x;
        uint k_b = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && k_a < p.k) ? A[row * p.k + k_a] : 0.0f;
        bs_tile[lid.y][lid.x] = (col < p.n && k_b < p.k) ? B[col * p.k + k_b] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = (p.accumulate != 0u) ? (C[idx] + acc) : acc;
    }
}

// 3. Tiled 16x16 FP32 GEMM TN: C[m,n] = (accumulate ? C : 0) + A[k,m]^T @ B[k,n]
kernel void tv_mtl_matmul_tn_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint k_a = t * 16u + lid.x;
        uint k_b = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (k_a < p.k && row < p.m) ? A[k_a * p.m + row] : 0.0f;
        bs_tile[lid.y][lid.x] = (k_b < p.k && col < p.n) ? B[k_b * p.n + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = (p.accumulate != 0u) ? (C[idx] + acc) : acc;
    }
}

// 4. In-place / out-of-place scale: Y[i] = alpha * X[i]
kernel void tv_mtl_scale_f32(
    device const float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        Y[gid] = X[gid] * p.alpha;
    }
}

// 5. Vector add: Y[i] = A[i] + B[i]
kernel void tv_mtl_vec_add_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        Y[gid] = A[gid] + B[gid];
    }
}

// 6. In-place add: Y[i] += X[i]
kernel void tv_mtl_vec_add_inplace_f32(
    device const float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        Y[gid] += X[gid];
    }
}

// 7. Broadcast bias add: Y[r, c] += bias[c]
kernel void tv_mtl_bias_add_rows_f32(
    device float* Y [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.rows * p.cols;
    if (gid < total) {
        Y[gid] += bias[gid % p.cols];
    }
}

// 8. RMSNorm forward: one threadgroup (256 threads) per row
kernel void tv_mtl_rmsnorm_fwd_f32(
    device const float* X [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device float* inv_rms_out [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    threadgroup float sh[256];
    device const float* xr = X + tgid * p.hidden;
    device float* yr = Y + tgid * p.hidden;
    float ss = 0.0f;
    for (uint i = lid; i < p.hidden; i += tg_size) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    sh[lid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh[lid] += sh[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(sh[0] / float(p.hidden) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        inv_rms_out[tgid] = inv_rms;
    }
    for (uint i = lid; i < p.hidden; i += tg_size) {
        yr[i] = xr[i] * inv_rms * gamma[i];
    }
}

// 9. RMSNorm backward: one threadgroup (256 threads) per row
kernel void tv_mtl_rmsnorm_bwd_f32(
    device const float* X [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* inv_rms_buf [[buffer(2)]],
    device const float* dY [[buffer(3)]],
    device float* dX [[buffer(4)]],
    constant RmsParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    threadgroup float sh[256];
    device const float* xr = X + tgid * p.hidden;
    device const float* dyr = dY + tgid * p.hidden;
    device float* dxr = dX + tgid * p.hidden;
    float inv_rms = inv_rms_buf[tgid];
    float dot = 0.0f;
    for (uint i = lid; i < p.hidden; i += tg_size) {
        dot = fma(dyr[i] * gamma[i], xr[i], dot);
    }
    sh[lid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh[lid] += sh[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float coeff = (inv_rms * inv_rms * inv_rms) * sh[0] / float(p.hidden);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < p.hidden; i += tg_size) {
        dxr[i] = dyr[i] * gamma[i] * inv_rms - xr[i] * coeff;
    }
}

// 10. SwiGLU forward: act = silu(gate) * up
kernel void tv_mtl_swiglu_fwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* act [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float g = gate[gid];
        float sig = 1.0f / (1.0f + exp(-g));
        act[gid] = (g * sig) * up[gid];
    }
}

// 11. SwiGLU backward
kernel void tv_mtl_swiglu_bwd_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* d_act [[buffer(2)]],
    device float* d_gate [[buffer(3)]],
    device float* d_up [[buffer(4)]],
    constant ElemParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float g = gate[gid];
        float u = up[gid];
        float da = d_act[gid];
        float sig = 1.0f / (1.0f + exp(-g));
        float silu = g * sig;
        float d_silu = sig * (1.0f + g * (1.0f - sig));
        d_up[gid] = da * silu;
        d_gate[gid] = da * u * d_silu;
    }
}

// 12. RoPE forward & inverse-rotation backward in-place
kernel void tv_mtl_rope_f32(
    device float* buf [[buffer(0)]],
    constant RopeParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint half_d = p.head_dim >> 1u;
    uint total = p.seq_len * p.num_heads * half_d;
    if (gid >= total) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint h = tmp % p.num_heads;
    uint pos = tmp / p.num_heads;
    float exponent = float(2u * i) / float(p.head_dim);
    float angle = float(pos) / pow(p.rope_theta, exponent);
    float s = sin(angle);
    float c = cos(angle);
    uint base = (pos * p.num_heads + h) * p.head_dim;
    float x0 = buf[base + i];
    float x1 = buf[base + half_d + i];
    if (p.is_backward != 0u) {
        buf[base + i] = x0 * c + x1 * s;
        buf[base + half_d + i] = x1 * c - x0 * s;
    } else {
        buf[base + i] = x0 * c - x1 * s;
        buf[base + half_d + i] = x1 * c + x0 * s;
    }
}

// 13. Causal streaming Flash GQA forward: one threadgroup (64 threads) per (head, query_pos)
// Saves logsumexp `lse[h * seq_len + t]` for exact backward (zero SxS matrix!).
// Includes explicit threadgroup_barrier after every shared read before reuse (TV-07 safe!).
kernel void tv_mtl_gqa_flash_fwd_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* lse [[buffer(4)]],
    constant GqaParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid_v [[thread_position_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]])
{
    uint lid = lid_v.x;
    uint tg_size = tg_size_v.x;
    uint h = tgid.y;
    uint t = tgid.x;
    if (h >= p.num_q_heads || t >= p.seq_len) return;
    uint gqa_ratio = max(p.num_q_heads / max(p.num_kv_heads, 1u), 1u);
    uint kvh = h / gqa_ratio;
    uint q_dim = p.num_q_heads * p.head_dim;
    uint kv_dim = p.num_kv_heads * p.head_dim;
    device const float* q_ptr = Q + t * q_dim + h * p.head_dim;
    device float* o_ptr = out + t * q_dim + h * p.head_dim;

    threadgroup float sh_scores[64];
    threadgroup float sh_red[64];

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    for (uint d = lid; d < p.head_dim; d += tg_size) {
        o_ptr[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0u; ks <= t; ks += 64u) {
        uint tile_end = min(ks + 64u, t + 1u);
        uint tile_len = tile_end - ks;
        float sc = -1.0e30f;
        if (lid < tile_len) {
            device const float* k_ptr = K + (ks + lid) * kv_dim + kvh * p.head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dot = fma(q_ptr[d], k_ptr[d], dot);
            }
            sc = dot * p.scale;
        }
        sh_scores[lid] = sc;
        sh_red[lid] = sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                sh_red[lid] = max(sh_red[lid], sh_red[lid + stride]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float tile_max = sh_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new = max(m_i, tile_max);
        float alpha = (m_i > -1.0e20f) ? exp(m_i - m_new) : 0.0f;
        float w = (lid < tile_len) ? exp(sh_scores[lid] - m_new) : 0.0f;
        sh_scores[lid] = w;
        sh_red[lid] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                sh_red[lid] += sh_red[lid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float tile_sum = sh_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float l_new = l_i * alpha + tile_sum;
        for (uint d = lid; d < p.head_dim; d += tg_size) {
            float acc = o_ptr[d] * alpha;
            for (uint j = 0u; j < tile_len; ++j) {
                float v_val = V[(ks + j) * kv_dim + kvh * p.head_dim + d];
                acc = fma(sh_scores[j], v_val, acc);
            }
            o_ptr[d] = acc;
        }
        m_i = m_new;
        l_i = l_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint d = lid; d < p.head_dim; d += tg_size) {
        o_ptr[d] *= inv_l;
    }
    if (lid == 0u) {
        lse[h * p.seq_len + t] = m_i + log(max(l_i, 1.0e-30f));
    }
}

// 14. Causal streaming Flash GQA backward dQ: one thread per (h, t, d)
kernel void tv_mtl_gqa_flash_bwd_dq_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* O [[buffer(3)]],
    device const float* dO [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device float* dQ [[buffer(6)]],
    constant GqaParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_q_heads * p.seq_len * p.head_dim;
    if (gid >= total) return;
    uint d = gid % p.head_dim;
    uint tmp = gid / p.head_dim;
    uint t = tmp % p.seq_len;
    uint h = tmp / p.seq_len;
    uint gqa_ratio = max(p.num_q_heads / max(p.num_kv_heads, 1u), 1u);
    uint kvh = h / gqa_ratio;
    uint q_dim = p.num_q_heads * p.head_dim;
    uint kv_dim = p.num_kv_heads * p.head_dim;

    device const float* q_ptr = Q + t * q_dim + h * p.head_dim;
    device const float* o_ptr = O + t * q_dim + h * p.head_dim;
    device const float* do_ptr = dO + t * q_dim + h * p.head_dim;
    float lse_ht = lse[h * p.seq_len + t];

    float D_i = 0.0f;
    for (uint dd = 0u; dd < p.head_dim; ++dd) {
        D_i = fma(o_ptr[dd], do_ptr[dd], D_i);
    }

    float dq_acc = 0.0f;
    for (uint s = 0u; s <= t; ++s) {
        device const float* k_ptr = K + s * kv_dim + kvh * p.head_dim;
        device const float* v_ptr = V + s * kv_dim + kvh * p.head_dim;
        float dot_qk = 0.0f;
        float dp_s = 0.0f;
        for (uint dd = 0u; dd < p.head_dim; ++dd) {
            dot_qk = fma(q_ptr[dd], k_ptr[dd], dot_qk);
            dp_s = fma(do_ptr[dd], v_ptr[dd], dp_s);
        }
        float prob = exp(dot_qk * p.scale - lse_ht);
        float d_score = prob * (dp_s - D_i) * p.scale;
        dq_acc = fma(d_score, k_ptr[d], dq_acc);
    }
    dQ[t * q_dim + h * p.head_dim + d] = dq_acc;
}

// 15. Causal streaming Flash GQA backward dK & dV: one thread per (kvh, s, d) (race-free!)
kernel void tv_mtl_gqa_flash_bwd_dkv_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* O [[buffer(3)]],
    device const float* dO [[buffer(4)]],
    device const float* lse [[buffer(5)]],
    device float* dK [[buffer(6)]],
    device float* dV [[buffer(7)]],
    constant GqaParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_kv_heads * p.seq_len * p.head_dim;
    if (gid >= total) return;
    uint d = gid % p.head_dim;
    uint tmp = gid / p.head_dim;
    uint s = tmp % p.seq_len;
    uint kvh = tmp / p.seq_len;
    uint gqa_ratio = max(p.num_q_heads / max(p.num_kv_heads, 1u), 1u);
    uint q_dim = p.num_q_heads * p.head_dim;
    uint kv_dim = p.num_kv_heads * p.head_dim;

    device const float* k_ptr = K + s * kv_dim + kvh * p.head_dim;
    device const float* v_ptr = V + s * kv_dim + kvh * p.head_dim;

    float dk_acc = 0.0f;
    float dv_acc = 0.0f;
    for (uint g = 0u; g < gqa_ratio; ++g) {
        uint h = kvh * gqa_ratio + g;
        if (h >= p.num_q_heads) break;
        for (uint t = s; t < p.seq_len; ++t) {
            device const float* q_ptr = Q + t * q_dim + h * p.head_dim;
            device const float* o_ptr = O + t * q_dim + h * p.head_dim;
            device const float* do_ptr = dO + t * q_dim + h * p.head_dim;
            float lse_ht = lse[h * p.seq_len + t];
            float dot_qk = 0.0f;
            float dp_s = 0.0f;
            float D_i = 0.0f;
            for (uint dd = 0u; dd < p.head_dim; ++dd) {
                dot_qk = fma(q_ptr[dd], k_ptr[dd], dot_qk);
                dp_s = fma(do_ptr[dd], v_ptr[dd], dp_s);
                D_i = fma(o_ptr[dd], do_ptr[dd], D_i);
            }
            float prob = exp(dot_qk * p.scale - lse_ht);
            float d_score = prob * (dp_s - D_i) * p.scale;
            dv_acc = fma(prob, do_ptr[d], dv_acc);
            dk_acc = fma(d_score, q_ptr[d], dk_acc);
        }
    }
    dK[s * kv_dim + kvh * p.head_dim + d] = dk_acc;
    dV[s * kv_dim + kvh * p.head_dim + d] = dv_acc;
}

// 16. Chunked cross-entropy forward + backward: one threadgroup (256 threads) per row
kernel void tv_mtl_chunked_ce_fwd_bwd_f32(
    device const float* logits [[buffer(0)]],
    device const int* targets [[buffer(1)]],
    device float* grad_logits [[buffer(2)]],
    device float* row_losses [[buffer(3)]],
    constant CeParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    int tgt = targets[tgid];
    device const float* row = logits + tgid * p.vocab;
    device float* grow = grad_logits + tgid * p.vocab;
    if (tgt < 0 || uint(tgt) >= p.vocab) {
        if (lid == 0u) row_losses[tgid] = 0.0f;
        for (uint v = lid; v < p.vocab; v += tg_size) {
            grow[v] = 0.0f;
        }
        return;
    }

    threadgroup float sh[256];
    float local_max = -1.0e30f;
    for (uint v = lid; v < p.vocab; v += tg_size) {
        local_max = max(local_max, row[v]);
    }
    sh[lid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh[lid] = max(sh[lid], sh[lid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_l = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint v = lid; v < p.vocab; v += tg_size) {
        local_sum += exp(row[v] - max_l);
    }
    sh[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            sh[lid] += sh[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_e = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sum = 1.0f / max(sum_e, 1.0e-30f);
    if (lid == 0u) {
        row_losses[tgid] = (max_l + log(max(sum_e, 1.0e-30f))) - row[uint(tgt)];
    }
    for (uint v = lid; v < p.vocab; v += tg_size) {
        float prob = exp(row[v] - max_l) * inv_sum;
        float d = (v == uint(tgt)) ? (prob - 1.0f) : prob;
        grow[v] = d * p.inv_sup;
    }
}

// 17. On-GPU FP32 AdamW step
kernel void tv_mtl_adamw_step_f32(
    device float* w [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant AdamWParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float grad = g[gid];
    float mt = p.beta1 * m[gid] + (1.0f - p.beta1) * grad;
    float vt = p.beta2 * v[gid] + (1.0f - p.beta2) * grad * grad;
    m[gid] = mt;
    v[gid] = vt;
    float m_hat = mt / p.bc1;
    float v_hat = vt / p.bc2;
    float cur = w[gid];
    if (p.wd > 0.0f) {
        cur -= p.lr * p.wd * cur;
    }
    w[gid] = cur - p.lr * m_hat / (sqrt(v_hat) + p.eps);
}
"#;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use super::MSL_TRAIN_BACKWARD_SOURCE;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, pipeline_from_library, read_shared_output_buffer,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MatmulParams {
        m: u32,
        k: u32,
        n: u32,
        accumulate: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ElemParams {
        n: u32,
        alpha: f32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BiasParams {
        rows: u32,
        cols: u32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsParams {
        rows: u32,
        hidden: u32,
        eps: f32,
        _p0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeParams {
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        rope_theta: f32,
        is_backward: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaParams {
        seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CeParams {
        rows: u32,
        vocab: u32,
        inv_sup: f32,
        _p0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdamWParams {
        n: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        bc1: f32,
        bc2: f32,
    }

    /// Apple GPU unified-memory buffer (`MTLResourceStorageModeShared`).
    pub struct MetalTrainBuffer {
        pub(crate) buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) byte_len: usize,
    }

    // SAFETY: Apple Metal specifies `MTLBuffer` is thread-safe; host access only occurs after `sync()`.
    unsafe impl Send for MetalTrainBuffer {}
    // SAFETY: See `Send` justification above.
    unsafe impl Sync for MetalTrainBuffer {}

    impl MetalTrainBuffer {
        #[must_use]
        pub const fn byte_len(&self) -> usize {
            self.byte_len
        }
    }

    /// Live Apple Silicon Metal GPU training session holding all 17 compiled FP32 MSL pipelines
    /// and a batched command buffer for minimal GPU synchronization overhead.
    pub struct MetalTrainBackwardSession {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        device_name: String,
        matmul_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_nt_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_tn_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        scale_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        vec_add_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        vec_add_inplace_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        bias_add_rows_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rmsnorm_fwd_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rmsnorm_bwd_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        swiglu_fwd_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        swiglu_bwd_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rope_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gqa_flash_fwd_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gqa_flash_bwd_dq_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gqa_flash_bwd_dkv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        chunked_ce_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        adamw_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        active_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
        active_enc: Option<Retained<AnyObject>>,
        sync_count: AtomicU64,
        live_alloc_bytes: AtomicUsize,
        peak_alloc_bytes: AtomicUsize,
    }

    // SAFETY: All Metal objects (`MTLDevice`, `MTLCommandQueue`, `MTLComputePipelineState`) are thread-safe.
    unsafe impl Send for MetalTrainBackwardSession {}

    impl Drop for MetalTrainBackwardSession {
        fn drop(&mut self) {
            let _ = self.sync();
        }
    }

    impl MetalTrainBackwardSession {
        pub fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let device_name = device.name().to_string();
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_TRAIN_BACKWARD_SOURCE)?;
            Ok(Self {
                matmul_pso: pipeline_from_library(&device, &lib, "tv_mtl_matmul_f32")?,
                matmul_nt_pso: pipeline_from_library(&device, &lib, "tv_mtl_matmul_nt_f32")?,
                matmul_tn_pso: pipeline_from_library(&device, &lib, "tv_mtl_matmul_tn_f32")?,
                scale_pso: pipeline_from_library(&device, &lib, "tv_mtl_scale_f32")?,
                vec_add_pso: pipeline_from_library(&device, &lib, "tv_mtl_vec_add_f32")?,
                vec_add_inplace_pso: pipeline_from_library(
                    &device,
                    &lib,
                    "tv_mtl_vec_add_inplace_f32",
                )?,
                bias_add_rows_pso: pipeline_from_library(
                    &device,
                    &lib,
                    "tv_mtl_bias_add_rows_f32",
                )?,
                rmsnorm_fwd_pso: pipeline_from_library(&device, &lib, "tv_mtl_rmsnorm_fwd_f32")?,
                rmsnorm_bwd_pso: pipeline_from_library(&device, &lib, "tv_mtl_rmsnorm_bwd_f32")?,
                swiglu_fwd_pso: pipeline_from_library(&device, &lib, "tv_mtl_swiglu_fwd_f32")?,
                swiglu_bwd_pso: pipeline_from_library(&device, &lib, "tv_mtl_swiglu_bwd_f32")?,
                rope_pso: pipeline_from_library(&device, &lib, "tv_mtl_rope_f32")?,
                gqa_flash_fwd_pso: pipeline_from_library(
                    &device,
                    &lib,
                    "tv_mtl_gqa_flash_fwd_f32",
                )?,
                gqa_flash_bwd_dq_pso: pipeline_from_library(
                    &device,
                    &lib,
                    "tv_mtl_gqa_flash_bwd_dq_f32",
                )?,
                gqa_flash_bwd_dkv_pso: pipeline_from_library(
                    &device,
                    &lib,
                    "tv_mtl_gqa_flash_bwd_dkv_f32",
                )?,
                chunked_ce_pso: pipeline_from_library(
                    &device,
                    &lib,
                    "tv_mtl_chunked_ce_fwd_bwd_f32",
                )?,
                adamw_pso: pipeline_from_library(&device, &lib, "tv_mtl_adamw_step_f32")?,
                device,
                queue,
                device_name,
                active_cmd: None,
                active_enc: None,
                sync_count: AtomicU64::new(0),
                live_alloc_bytes: AtomicUsize::new(0),
                peak_alloc_bytes: AtomicUsize::new(0),
            })
        }

        #[must_use]
        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        #[must_use]
        pub fn sync_count(&self) -> u64 {
            self.sync_count.load(Ordering::Relaxed)
        }

        #[must_use]
        pub fn peak_allocated_bytes(&self) -> usize {
            self.peak_alloc_bytes.load(Ordering::Relaxed)
        }

        fn record_alloc(&self, bytes: usize) {
            let live = self.live_alloc_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
            self.peak_alloc_bytes.fetch_max(live, Ordering::Relaxed);
        }

        #[must_use]
        pub(crate) fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
            &self.device
        }

        pub(crate) fn upload_bytes(&mut self, data: &[u8]) -> CoreResult<MetalTrainBuffer> {
            let bytes = data.len().max(4);
            let buf = alloc_shared_buffer(&self.device, bytes)?;
            if !data.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        buf.contents().as_ptr().cast::<u8>(),
                        data.len(),
                    );
                }
            }
            self.record_alloc(bytes);
            Ok(MetalTrainBuffer {
                buf,
                byte_len: bytes,
            })
        }

        pub(crate) fn with_encoder<F>(&mut self, f: F) -> CoreResult<()>
        where
            F: FnOnce(&AnyObject),
        {
            if self.active_enc.is_none() {
                let cmd = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "MTLCommandQueue::commandBuffer returned nil",
                })?;
                let enc: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd, computeCommandEncoder] };
                let enc = enc.ok_or(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
                })?;
                self.active_cmd = Some(cmd);
                self.active_enc = Some(enc);
            }
            if let Some(ref enc) = self.active_enc {
                f(enc);
            }
            Ok(())
        }

        /// Commits all queued Metal compute dispatches and waits for GPU completion.
        pub fn sync(&mut self) -> CoreResult<()> {
            if let Some(enc) = self.active_enc.take() {
                // SAFETY: `enc` is the active `MTLComputeCommandEncoder`.
                unsafe {
                    let _: () = msg_send![&*enc, endEncoding];
                }
            }
            if let Some(cmd) = self.active_cmd.take() {
                cmd.commit();
                cmd.waitUntilCompleted();
                self.sync_count.fetch_add(1, Ordering::Relaxed);
                check_command_buffer_status(&cmd)?;
            }
            Ok(())
        }

        pub fn alloc_f32(&self, count: usize) -> CoreResult<MetalTrainBuffer> {
            let bytes = count.max(1) * 4;
            let buf = alloc_shared_buffer(&self.device, bytes)?;
            // Zero-initialize so freshly allocated accumulators start clean.
            unsafe {
                core::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, bytes);
            }
            self.record_alloc(bytes);
            Ok(MetalTrainBuffer {
                buf,
                byte_len: bytes,
            })
        }

        pub fn upload_f32(&mut self, data: &[f32]) -> CoreResult<MetalTrainBuffer> {
            let bytes = data.len().max(1) * 4;
            let buf = create_shared_f32_buffer(&self.device, data)?;
            self.record_alloc(bytes);
            Ok(MetalTrainBuffer {
                buf,
                byte_len: bytes,
            })
        }

        pub fn upload_f32_into(&mut self, dst: &MetalTrainBuffer, data: &[f32]) -> CoreResult<()> {
            self.sync()?;
            let bytes = core::mem::size_of_val(data);
            if dst.buf.length() < bytes {
                return Err(CoreError::InvalidLayout(
                    "MetalTrainBuffer too small for upload_f32_into",
                ));
            }
            if !data.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        dst.buf.contents().as_ptr().cast::<f32>(),
                        data.len(),
                    );
                }
            }
            Ok(())
        }

        pub fn upload_i32_into(&mut self, dst: &MetalTrainBuffer, data: &[i32]) -> CoreResult<()> {
            self.sync()?;
            let bytes = core::mem::size_of_val(data);
            if dst.buf.length() < bytes {
                return Err(CoreError::InvalidLayout(
                    "MetalTrainBuffer too small for upload_i32_into",
                ));
            }
            if !data.is_empty() {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        dst.buf.contents().as_ptr().cast::<i32>(),
                        data.len(),
                    );
                }
            }
            Ok(())
        }

        pub fn alloc_i32(&self, count: usize) -> CoreResult<MetalTrainBuffer> {
            self.alloc_f32(count)
        }

        pub fn zero_f32(&mut self, dst: &MetalTrainBuffer, count: usize) -> CoreResult<()> {
            self.sync()?;
            let bytes = count * 4;
            if dst.buf.length() < bytes {
                return Err(CoreError::InvalidLayout(
                    "MetalTrainBuffer too small for zero_f32",
                ));
            }
            if bytes > 0 {
                unsafe {
                    core::ptr::write_bytes(dst.buf.contents().as_ptr().cast::<u8>(), 0, bytes);
                }
            }
            Ok(())
        }

        pub fn copy_f32(
            &mut self,
            dst: &MetalTrainBuffer,
            src: &MetalTrainBuffer,
            count: usize,
        ) -> CoreResult<()> {
            let p = ElemParams {
                n: count as u32,
                alpha: 1.0,
                _p0: 0,
                _p1: 0,
            };
            let pso = self.scale_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: count.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*src.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*dst.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<ElemParams>(), atIndex: 2_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        pub fn download_f32(
            &mut self,
            src: &MetalTrainBuffer,
            count: usize,
        ) -> CoreResult<Vec<f32>> {
            self.sync()?;
            read_shared_output_buffer(&src.buf, count)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_matmul(
            &mut self,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            c: &MetalTrainBuffer,
            m: usize,
            k: usize,
            n: usize,
            accumulate: bool,
        ) -> CoreResult<()> {
            let p = MatmulParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
                accumulate: u32::from(accumulate),
            };
            let pso = self.matmul_pso.clone();
            self.dispatch_mm(&pso, a, b, c, &p, m, n)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_matmul_nt(
            &mut self,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            c: &MetalTrainBuffer,
            m: usize,
            k: usize,
            n: usize,
            accumulate: bool,
        ) -> CoreResult<()> {
            let p = MatmulParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
                accumulate: u32::from(accumulate),
            };
            let pso = self.matmul_nt_pso.clone();
            self.dispatch_mm(&pso, a, b, c, &p, m, n)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_matmul_tn(
            &mut self,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            c: &MetalTrainBuffer,
            m: usize,
            k: usize,
            n: usize,
            accumulate: bool,
        ) -> CoreResult<()> {
            let p = MatmulParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
                accumulate: u32::from(accumulate),
            };
            let pso = self.matmul_tn_pso.clone();
            self.dispatch_mm(&pso, a, b, c, &p, m, n)
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_mm(
            &mut self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            c: &MetalTrainBuffer,
            p: &MatmulParams,
            m: usize,
            n: usize,
        ) -> CoreResult<()> {
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(16).max(1),
                    height: m.div_ceil(16).max(1),
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 16,
                    height: 16,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso];
                    let _: () = msg_send![enc, setBuffer: &*a.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*b.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*c.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<MatmulParams>(), atIndex: 3_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        pub fn launch_scale(
            &mut self,
            x: &MetalTrainBuffer,
            y: &MetalTrainBuffer,
            n: usize,
            alpha: f32,
        ) -> CoreResult<()> {
            let p = ElemParams {
                n: n as u32,
                alpha,
                _p0: 0,
                _p1: 0,
            };
            let pso = self.scale_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*x.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*y.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<ElemParams>(), atIndex: 2_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        /// Batched LoRA forward (`TV-14` reuse): `H = scaling*(X @ A)` once, `Y += H @ B`.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_lora_fwd_batched(
            &mut self,
            x: &MetalTrainBuffer,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            y: &MetalTrainBuffer,
            mid: &MetalTrainBuffer,
            rows: usize,
            in_f: usize,
            rank: usize,
            out_f: usize,
            scaling: f32,
        ) -> CoreResult<()> {
            self.launch_matmul(x, a, mid, rows, in_f, rank, false)?;
            self.launch_scale(mid, mid, rows * rank, scaling)?;
            self.launch_matmul(mid, b, y, rows, rank, out_f, true)
        }

        /// Batched LoRA backward (`TV-14` reuse): `H = scaling*(X @ A)`, `dB += H^T @ dY`,
        /// `dH = scaling*(dY @ B^T)`, `dA += X^T @ dH`, `dX += dH @ A^T`.
        #[allow(clippy::too_many_arguments)]
        pub fn launch_lora_bwd_batched(
            &mut self,
            x: &MetalTrainBuffer,
            dy: &MetalTrainBuffer,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            ga: &MetalTrainBuffer,
            gb: &MetalTrainBuffer,
            dx: &MetalTrainBuffer,
            mid: &MetalTrainBuffer,
            rows: usize,
            in_f: usize,
            rank: usize,
            out_f: usize,
            scaling: f32,
        ) -> CoreResult<()> {
            self.launch_matmul(x, a, mid, rows, in_f, rank, false)?;
            self.launch_scale(mid, mid, rows * rank, scaling)?;
            self.launch_matmul_tn(mid, dy, gb, rank, rows, out_f, true)?;
            self.launch_matmul_nt(dy, b, mid, rows, out_f, rank, false)?;
            self.launch_scale(mid, mid, rows * rank, scaling)?;
            self.launch_matmul_tn(x, mid, ga, in_f, rows, rank, true)?;
            self.launch_matmul_nt(mid, a, dx, rows, rank, in_f, true)
        }

        pub fn launch_vec_add(
            &mut self,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            y: &MetalTrainBuffer,
            n: usize,
        ) -> CoreResult<()> {
            let p = ElemParams {
                n: n as u32,
                alpha: 1.0,
                _p0: 0,
                _p1: 0,
            };
            let pso = self.vec_add_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*a.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*b.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*y.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<ElemParams>(), atIndex: 3_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        pub fn launch_vec_add_inplace(
            &mut self,
            x: &MetalTrainBuffer,
            y: &MetalTrainBuffer,
            n: usize,
        ) -> CoreResult<()> {
            let p = ElemParams {
                n: n as u32,
                alpha: 1.0,
                _p0: 0,
                _p1: 0,
            };
            let pso = self.vec_add_inplace_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*x.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*y.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<ElemParams>(), atIndex: 2_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        pub fn launch_bias_add_rows(
            &mut self,
            y: &MetalTrainBuffer,
            bias: &MetalTrainBuffer,
            rows: usize,
            cols: usize,
        ) -> CoreResult<()> {
            let total = rows * cols;
            let p = BiasParams {
                rows: rows as u32,
                cols: cols as u32,
                _p0: 0,
                _p1: 0,
            };
            let pso = self.bias_add_rows_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: total.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*y.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*bias.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<BiasParams>(), atIndex: 2_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_rmsnorm_fwd(
            &mut self,
            x: &MetalTrainBuffer,
            gamma: &MetalTrainBuffer,
            y: &MetalTrainBuffer,
            inv_rms: &MetalTrainBuffer,
            rows: usize,
            hidden: usize,
            eps: f32,
        ) -> CoreResult<()> {
            let p = RmsParams {
                rows: rows as u32,
                hidden: hidden as u32,
                eps,
                _p0: 0,
            };
            let pso = self.rmsnorm_fwd_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: rows.max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*x.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*gamma.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*y.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*inv_rms.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<RmsParams>(), atIndex: 4_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_rmsnorm_bwd(
            &mut self,
            x: &MetalTrainBuffer,
            gamma: &MetalTrainBuffer,
            inv_rms: &MetalTrainBuffer,
            dy: &MetalTrainBuffer,
            dx: &MetalTrainBuffer,
            rows: usize,
            hidden: usize,
        ) -> CoreResult<()> {
            let p = RmsParams {
                rows: rows as u32,
                hidden: hidden as u32,
                eps: 0.0,
                _p0: 0,
            };
            let pso = self.rmsnorm_bwd_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: rows.max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*x.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*gamma.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*inv_rms.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*dy.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*dx.buf, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<RmsParams>(), atIndex: 5_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        pub fn launch_swiglu_fwd(
            &mut self,
            gate: &MetalTrainBuffer,
            up: &MetalTrainBuffer,
            act: &MetalTrainBuffer,
            n: usize,
        ) -> CoreResult<()> {
            let p = ElemParams {
                n: n as u32,
                alpha: 1.0,
                _p0: 0,
                _p1: 0,
            };
            let pso = self.swiglu_fwd_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*gate.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*up.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*act.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<ElemParams>(), atIndex: 3_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_swiglu_bwd(
            &mut self,
            gate: &MetalTrainBuffer,
            up: &MetalTrainBuffer,
            d_act: &MetalTrainBuffer,
            d_gate: &MetalTrainBuffer,
            d_up: &MetalTrainBuffer,
            n: usize,
        ) -> CoreResult<()> {
            let p = ElemParams {
                n: n as u32,
                alpha: 1.0,
                _p0: 0,
                _p1: 0,
            };
            let pso = self.swiglu_bwd_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*gate.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*up.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_act.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_gate.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_up.buf, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<ElemParams>(), atIndex: 5_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_rope(
            &mut self,
            buf: &MetalTrainBuffer,
            seq_len: usize,
            num_heads: usize,
            head_dim: usize,
            rope_theta: f32,
            is_backward: bool,
        ) -> CoreResult<()> {
            let total = seq_len * num_heads * (head_dim / 2);
            if total == 0 {
                return Ok(());
            }
            let p = RopeParams {
                seq_len: seq_len as u32,
                num_heads: num_heads as u32,
                head_dim: head_dim as u32,
                rope_theta,
                is_backward: u32::from(is_backward),
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let pso = self.rope_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: total.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*buf.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<RopeParams>(), atIndex: 1_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_gqa_flash_fwd(
            &mut self,
            q: &MetalTrainBuffer,
            k: &MetalTrainBuffer,
            v: &MetalTrainBuffer,
            out: &MetalTrainBuffer,
            lse: &MetalTrainBuffer,
            seq_len: usize,
            num_q: usize,
            num_kv: usize,
            head_dim: usize,
        ) -> CoreResult<()> {
            let p = GqaParams {
                seq_len: seq_len as u32,
                num_q_heads: num_q as u32,
                num_kv_heads: num_kv as u32,
                head_dim: head_dim as u32,
                scale: 1.0_f32 / (head_dim as f32).sqrt(),
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let pso = self.gqa_flash_fwd_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: seq_len.max(1),
                    height: num_q.max(1),
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*q.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*k.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*v.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*out.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*lse.buf, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<GqaParams>(), atIndex: 5_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_gqa_flash_bwd(
            &mut self,
            q: &MetalTrainBuffer,
            k: &MetalTrainBuffer,
            v: &MetalTrainBuffer,
            o: &MetalTrainBuffer,
            d_o: &MetalTrainBuffer,
            lse: &MetalTrainBuffer,
            d_q: &MetalTrainBuffer,
            d_k: &MetalTrainBuffer,
            d_v: &MetalTrainBuffer,
            seq_len: usize,
            num_q: usize,
            num_kv: usize,
            head_dim: usize,
        ) -> CoreResult<()> {
            let p = GqaParams {
                seq_len: seq_len as u32,
                num_q_heads: num_q as u32,
                num_kv_heads: num_kv as u32,
                head_dim: head_dim as u32,
                scale: 1.0_f32 / (head_dim as f32).sqrt(),
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let dq_pso = self.gqa_flash_bwd_dq_pso.clone();
            let dkv_pso = self.gqa_flash_bwd_dkv_pso.clone();
            let total_q = num_q * seq_len * head_dim;
            let total_kv = num_kv * seq_len * head_dim;
            self.with_encoder(|enc| {
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                let tg_q = MtlSize {
                    width: total_q.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tg_kv = MtlSize {
                    width: total_kv.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*dq_pso];
                    let _: () = msg_send![enc, setBuffer: &*q.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*k.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*v.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*o.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_o.buf, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBuffer: &*lse.buf, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_q.buf, offset: 0_usize, atIndex: 6_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<GqaParams>(), atIndex: 7_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg_q, threadsPerThreadgroup: tptg];

                    let _: () = msg_send![enc, setComputePipelineState: &*dkv_pso];
                    let _: () = msg_send![enc, setBuffer: &*q.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*k.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*v.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*o.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_o.buf, offset: 0_usize, atIndex: 4_usize];
                    let _: () = msg_send![enc, setBuffer: &*lse.buf, offset: 0_usize, atIndex: 5_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_k.buf, offset: 0_usize, atIndex: 6_usize];
                    let _: () = msg_send![enc, setBuffer: &*d_v.buf, offset: 0_usize, atIndex: 7_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<GqaParams>(), atIndex: 8_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg_kv, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_chunked_ce_fwd_bwd(
            &mut self,
            logits: &MetalTrainBuffer,
            targets: &MetalTrainBuffer,
            grad_logits: &MetalTrainBuffer,
            row_losses: &MetalTrainBuffer,
            rows: usize,
            vocab: usize,
            inv_sup: f32,
        ) -> CoreResult<()> {
            let p = CeParams {
                rows: rows as u32,
                vocab: vocab as u32,
                inv_sup,
                _p0: 0,
            };
            let pso = self.chunked_ce_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: rows.max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*logits.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*targets.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*grad_logits.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*row_losses.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<CeParams>(), atIndex: 4_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_adamw_step(
            &mut self,
            w: &MetalTrainBuffer,
            g: &MetalTrainBuffer,
            m: &MetalTrainBuffer,
            v: &MetalTrainBuffer,
            n: usize,
            lr: f32,
            beta1: f32,
            beta2: f32,
            eps: f32,
            wd: f32,
            step_t: u64,
        ) -> CoreResult<()> {
            let t = step_t.max(1) as i32;
            let bc1 = 1.0_f32 - beta1.powi(t);
            let bc2 = 1.0_f32 - beta2.powi(t);
            let p = AdamWParams {
                n: n as u32,
                lr,
                beta1,
                beta2,
                eps,
                wd,
                bc1,
                bc2,
            };
            let pso = self.adamw_pso.clone();
            self.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(256).max(1),
                    height: 1,
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: &*pso];
                    let _: () = msg_send![enc, setBuffer: &*w.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*g.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*m.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*v.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<AdamWParams>(), atIndex: 4_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    pub struct MetalTrainBuffer;
    pub struct MetalTrainBackwardSession;

    impl MetalTrainBackwardSession {
        pub fn new() -> CoreResult<Self> {
            Err(CoreError::Unsupported(
                "native Metal training requires macOS/iOS built with --features metal",
            ))
        }
    }
}

pub use imp::{MetalTrainBackwardSession, MetalTrainBuffer};

/// Probes whether native Apple Silicon Metal FP32 training is live on this host.
pub fn ensure_live_metal_training_session() -> CoreResult<()> {
    let _sess = MetalTrainBackwardSession::new()?;
    Ok(())
}
