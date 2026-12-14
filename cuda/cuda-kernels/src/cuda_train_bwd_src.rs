//! Post-Training v2.1 PT-04 / PT-05 / PT-10: Header-free Volta SM70 through Blackwell SM120
//! pure-FP32 CUDA C++ training forward & backward kernel source.
//!
//! Strictly avoids `#include`, `bf16`, `cp.async`, and non-deterministic `atomicAdd` so every
//! kernel compiles cleanly via NVRTC on Volta V100 (`compute_70`) through Blackwell (`compute_120`)
//! with deterministic `TVCKPT17` resume parity.

/// Header-free SM70-SM120 CUDA C++ source for chunked CE, dense/LoRA matmuls & backward (`dA`,
/// `dB`, `dX`), RMSNorm forward/backward, SwiGLU forward/backward, RoPE forward/backward,
/// deterministic causal GQA forward/backward, DPO log-prob scaled backward, and FP32 AdamW.
pub const CUDA_TRAIN_BACKWARD_SM70_SOURCE: &str = r#"
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

// 1. Numerically stable chunked Cross-Entropy forward + backward (N01, N17, R22).
// targets[r] < 0 denotes a masked position (zero loss contribution, zero gradient).
extern "C" __global__ void tv_cuda_chunked_ce_fwd_bwd(
    const float* __restrict__ Logits,
    const int* __restrict__ Targets,
    float* __restrict__ GradLogits,
    float* __restrict__ RowLosses,
    uint32_t chunk_rows,
    uint32_t vocab_size,
    float inv_global_denom)
{
    uint32_t r = blockIdx.x;
    if (r >= chunk_rows) return;

    int tgt = Targets[r];
    const float* row = Logits + (uint64_t)r * (uint64_t)vocab_size;
    float* grow = GradLogits + (uint64_t)r * (uint64_t)vocab_size;

    if (tgt < 0 || (uint32_t)tgt >= vocab_size) {
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            grow[v] = 0.0f;
        }
        if (threadIdx.x == 0u) RowLosses[r] = 0.0f;
        return;
    }

    __shared__ float sh_buf[256];
    float local_max = -3.402823466e+38f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float val = row[v];
        if (val > local_max) local_max = val;
    }
    sh_buf[threadIdx.x] = local_max;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s && sh_buf[threadIdx.x + s] > sh_buf[threadIdx.x]) {
            sh_buf[threadIdx.x] = sh_buf[threadIdx.x + s];
        }
        __syncthreads();
    }
    float row_max = sh_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        local_sum += expf(row[v] - row_max);
    }
    sh_buf[threadIdx.x] = local_sum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
        __syncthreads();
    }
    float sum_exp = sh_buf[0];
    float inv_sum = 1.0f / sum_exp;

    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float p = expf(row[v] - row_max) * inv_sum;
        float g = (v == (uint32_t)tgt) ? (p - 1.0f) : p;
        grow[v] = g * inv_global_denom;
    }
    if (threadIdx.x == 0u) {
        float log_z = row_max + logf(sum_exp);
        RowLosses[r] = (log_z - row[(uint32_t)tgt]) * inv_global_denom;
    }
}

// 2. Plain LoRA forward Y = X W + s * (X A) B.
extern "C" __global__ void tv_cuda_lora_fwd(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Y,
    uint32_t m_rows,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scaling)
{
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    if (col >= out_dim || row >= m_rows) return;

    const float* x_row = X + (uint64_t)row * in_dim;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < in_dim; ++i) {
        acc = fmaf(x_row[i], W[(uint64_t)i * out_dim + col], acc);
    }
    for (uint32_t k = 0u; k < rank; ++k) {
        float xa = 0.0f;
        for (uint32_t i = 0u; i < in_dim; ++i) {
            xa = fmaf(x_row[i], A[(uint64_t)i * rank + k], xa);
        }
        acc = fmaf(scaling * xa, B[(uint64_t)k * out_dim + col], acc);
    }
    Y[(uint64_t)row * out_dim + col] = acc;
}

// 3. Plain LoRA backward for dB: GradB += s * (X A)^T G.
extern "C" __global__ void tv_cuda_lora_bwd_db(
    const float* __restrict__ X,
    const float* __restrict__ A,
    const float* __restrict__ G,
    float* __restrict__ GradB,
    uint32_t m_rows,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scaling)
{
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = blockIdx.y;
    if (col >= out_dim || k >= rank) return;

    float acc = 0.0f;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const float* x_row = X + (uint64_t)r * in_dim;
        float xa = 0.0f;
        for (uint32_t i = 0u; i < in_dim; ++i) {
            xa = fmaf(x_row[i], A[(uint64_t)i * rank + k], xa);
        }
        acc = fmaf(scaling * xa, G[(uint64_t)r * out_dim + col], acc);
    }
    GradB[(uint64_t)k * out_dim + col] += acc;
}

// 4. Plain LoRA backward for dA: GradA += s * X^T (G B^T).
extern "C" __global__ void tv_cuda_lora_bwd_da(
    const float* __restrict__ X,
    const float* __restrict__ B,
    const float* __restrict__ G,
    float* __restrict__ GradA,
    uint32_t m_rows,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scaling)
{
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t i = blockIdx.y;
    if (k >= rank || i >= in_dim) return;

    float acc = 0.0f;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const float* g_row = G + (uint64_t)r * out_dim;
        float gbt = 0.0f;
        for (uint32_t o = 0u; o < out_dim; ++o) {
            gbt = fmaf(g_row[o], B[(uint64_t)k * out_dim + o], gbt);
        }
        acc = fmaf(scaling * X[(uint64_t)r * in_dim + i], gbt, acc);
    }
    GradA[(uint64_t)i * rank + k] += acc;
}

// 5. Fused FP32 master-weight AdamW optimizer update with grad clip multiplier.
extern "C" __global__ void tv_cuda_adamw_step_f32(
    float* __restrict__ W,
    const float* __restrict__ G,
    float* __restrict__ M,
    float* __restrict__ V,
    uint32_t n_elems,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    float clip_scale)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;

    float g = G[i] * clip_scale;
    float m = beta1 * M[i] + (1.0f - beta1) * g;
    float v = beta2 * V[i] + (1.0f - beta2) * (g * g);
    M[i] = m;
    V[i] = v;

    float m_hat = m * inv_bc1;
    float v_hat = v * inv_bc2;
    float w = W[i];
    if (weight_decay > 0.0f) {
        w -= lr * weight_decay * w;
    }
    W[i] = w - lr * (m_hat / (sqrtf(v_hat) + eps));
}

// 6. 16x16 shared-memory tiled Dense MatMul forward:
// Y[M, N] = (accum ? Y : 0) + (Bias ? Bias[col] : 0) + X[M, K] @ W[K, N].
extern "C" __global__ void tv_cuda_matmul_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ Bias,
    float* __restrict__ Y,
    uint32_t m_rows,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t accum)
{
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t row = blockIdx.y * 16u + ty;
    uint32_t col = blockIdx.x * 16u + tx;

    float acc = 0.0f;
    for (uint32_t t = 0u; t < k_dim; t += 16u) {
        uint32_t a_col = t + tx;
        uint32_t b_row = t + ty;
        As[ty][tx] = (row < m_rows && a_col < k_dim)
            ? X[(uint64_t)row * k_dim + a_col]
            : 0.0f;
        Bs[ty][tx] = (b_row < k_dim && col < n_dim)
            ? W[(uint64_t)b_row * n_dim + col]
            : 0.0f;
        __syncthreads();
        for (uint32_t k = 0u; k < 16u; ++k) {
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        }
        __syncthreads();
    }
    if (row < m_rows && col < n_dim) {
        uint64_t idx = (uint64_t)row * n_dim + col;
        float base = (accum != 0u) ? Y[idx] : 0.0f;
        if (Bias != 0) {
            base += Bias[col];
        }
        Y[idx] = base + acc;
    }
}

// 7. 16x16 shared-memory tiled Dense MatMul NT backward:
// DX[M, K] = (accum ? DX : 0) + G[M, N] @ W[K, N]^T.
extern "C" __global__ void tv_cuda_matmul_nt_f32(
    const float* __restrict__ G,
    const float* __restrict__ W,
    float* __restrict__ DX,
    uint32_t m_rows,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t accum)
{
    __shared__ float Gs[16][17];
    __shared__ float Ws[16][17];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t row = blockIdx.y * 16u + ty;
    uint32_t col = blockIdx.x * 16u + tx;
    uint32_t w_row = blockIdx.x * 16u + ty;

    float acc = 0.0f;
    for (uint32_t t = 0u; t < n_dim; t += 16u) {
        uint32_t n_idx = t + tx;
        Gs[ty][tx] = (row < m_rows && n_idx < n_dim)
            ? G[(uint64_t)row * n_dim + n_idx]
            : 0.0f;
        Ws[ty][tx] = (w_row < k_dim && n_idx < n_dim)
            ? W[(uint64_t)w_row * n_dim + n_idx]
            : 0.0f;
        __syncthreads();
        for (uint32_t k = 0u; k < 16u; ++k) {
            acc = fmaf(Gs[ty][k], Ws[tx][k], acc);
        }
        __syncthreads();
    }
    if (row < m_rows && col < k_dim) {
        uint64_t idx = (uint64_t)row * k_dim + col;
        float base = (accum != 0u) ? DX[idx] : 0.0f;
        DX[idx] = base + acc;
    }
}

// 8. 16x16 shared-memory tiled Dense MatMul TN backward:
// DW[K, N] = (accum ? DW : 0) + X[M, K]^T @ G[M, N].
extern "C" __global__ void tv_cuda_matmul_tn_f32(
    const float* __restrict__ X,
    const float* __restrict__ G,
    float* __restrict__ DW,
    uint32_t m_rows,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t accum)
{
    __shared__ float Xs[16][17];
    __shared__ float Gs[16][17];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t row = blockIdx.y * 16u + ty;
    uint32_t col = blockIdx.x * 16u + tx;
    uint32_t x_col = blockIdx.y * 16u + tx;

    float acc = 0.0f;
    for (uint32_t t = 0u; t < m_rows; t += 16u) {
        uint32_t m_idx = t + ty;
        Xs[ty][tx] = (m_idx < m_rows && x_col < k_dim)
            ? X[(uint64_t)m_idx * k_dim + x_col]
            : 0.0f;
        Gs[ty][tx] = (m_idx < m_rows && col < n_dim)
            ? G[(uint64_t)m_idx * n_dim + col]
            : 0.0f;
        __syncthreads();
        for (uint32_t r = 0u; r < 16u; ++r) {
            acc = fmaf(Xs[r][ty], Gs[r][tx], acc);
        }
        __syncthreads();
    }
    if (row < k_dim && col < n_dim) {
        uint64_t idx = (uint64_t)row * n_dim + col;
        float base = (accum != 0u) ? DW[idx] : 0.0f;
        DW[idx] = base + acc;
    }
}

// 9. Exact LoRA chain-rule dX backward: DX = G W^T + scaling * (G B^T) A^T (Spec §4.1 / PT-04).
extern "C" __global__ void tv_cuda_lora_bwd_dx(
    const float* __restrict__ W,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ G,
    float* __restrict__ DX,
    uint32_t m_rows,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scaling)
{
    uint32_t row = blockIdx.y;
    if (row >= m_rows) return;
    const float* g_row = G + (uint64_t)row * out_dim;

    __shared__ float sh_gbt[128];
    if (rank <= 128u) {
        if (threadIdx.x < rank) {
            uint32_t k = threadIdx.x;
            const float* b_row = B + (uint64_t)k * out_dim;
            float gbt = 0.0f;
            for (uint32_t o = 0u; o < out_dim; ++o) {
                gbt = fmaf(g_row[o], b_row[o], gbt);
            }
            sh_gbt[k] = scaling * gbt;
        }
        __syncthreads();
    }

    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in_dim) return;

    const float* w_row = W + (uint64_t)i * out_dim;
    float acc = 0.0f;
    for (uint32_t o = 0u; o < out_dim; ++o) {
        acc = fmaf(g_row[o], w_row[o], acc);
    }
    const float* a_row = A + (uint64_t)i * rank;
    if (rank <= 128u) {
        for (uint32_t k = 0u; k < rank; ++k) {
            acc = fmaf(sh_gbt[k], a_row[k], acc);
        }
    } else {
        for (uint32_t k = 0u; k < rank; ++k) {
            const float* b_row = B + (uint64_t)k * out_dim;
            float gbt = 0.0f;
            for (uint32_t o = 0u; o < out_dim; ++o) {
                gbt = fmaf(g_row[o], b_row[o], gbt);
            }
            acc = fmaf(scaling * gbt, a_row[k], acc);
        }
    }
    DX[(uint64_t)row * in_dim + i] = acc;
}

// 10. RMSNorm forward: Out[r, i] = X[r, i] * inv_rms * Gamma[i], InvRms[r] = inv_rms.
extern "C" __global__ void tv_cuda_rmsnorm_fwd(
    const float* __restrict__ X,
    const float* __restrict__ Gamma,
    float* __restrict__ Out,
    float* __restrict__ InvRms,
    uint32_t m_rows,
    uint32_t hidden_dim,
    float eps)
{
    uint32_t r = blockIdx.x;
    if (r >= m_rows) return;
    const float* x_row = X + (uint64_t)r * hidden_dim;
    float* o_row = Out + (uint64_t)r * hidden_dim;

    __shared__ float sh_buf[256];
    float local_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float v = x_row[i];
        local_sq = fmaf(v, v, local_sq);
    }
    sh_buf[threadIdx.x] = local_sq;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(sh_buf[0] / (float)hidden_dim + eps);
    if (threadIdx.x == 0u) {
        InvRms[r] = inv_rms;
    }
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        o_row[i] = x_row[i] * inv_rms * Gamma[i];
    }
}

// 11. Exact RMSNorm backward: DX[r, i] = rr * (DOut[r, i] * Gamma[i] - scale * X[r, i]).
extern "C" __global__ void tv_cuda_rmsnorm_bwd(
    const float* __restrict__ X,
    const float* __restrict__ Gamma,
    const float* __restrict__ InvRms,
    const float* __restrict__ DOut,
    float* __restrict__ DX,
    uint32_t m_rows,
    uint32_t hidden_dim)
{
    uint32_t r = blockIdx.x;
    if (r >= m_rows) return;
    const float* x_row = X + (uint64_t)r * hidden_dim;
    const float* do_row = DOut + (uint64_t)r * hidden_dim;
    float* dx_row = DX + (uint64_t)r * hidden_dim;

    __shared__ float sh_buf[256];
    float local_dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        local_dot = fmaf(do_row[i] * Gamma[i], x_row[i], local_dot);
    }
    sh_buf[threadIdx.x] = local_dot;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
        __syncthreads();
    }
    float rr = InvRms[r];
    float scale = (sh_buf[0] / (float)hidden_dim) * rr * rr;
    for (uint32_t i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        dx_row[i] = rr * (do_row[i] * Gamma[i] - scale * x_row[i]);
    }
}

// 12. SwiGLU forward: Act[i] = silu(Gate[i]) * Up[i].
extern "C" __global__ void tv_cuda_swiglu_fwd(
    const float* __restrict__ Gate,
    const float* __restrict__ Up,
    float* __restrict__ Act,
    uint32_t n_elems)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float g = Gate[idx];
    float sig = 1.0f / (1.0f + expf(-g));
    Act[idx] = g * sig * Up[idx];
}

// 13. SwiGLU backward: DUp = DAct * silu(Gate), DGate = DAct * Up * silu'(Gate).
extern "C" __global__ void tv_cuda_swiglu_bwd(
    const float* __restrict__ Gate,
    const float* __restrict__ Up,
    const float* __restrict__ DAct,
    float* __restrict__ DGate,
    float* __restrict__ DUp,
    uint32_t n_elems)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float g = Gate[idx];
    float u = Up[idx];
    float da = DAct[idx];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float d_silu = sig * (1.0f + g * (1.0f - sig));
    DUp[idx] = da * silu;
    DGate[idx] = da * u * d_silu;
}

// 14. Elementwise residual add: Out[i] = A[i] + B[i] (safe in-place when Out == A).
extern "C" __global__ void tv_cuda_vec_add_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Out,
    uint32_t n_elems)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    Out[idx] = A[idx] + B[idx];
}

// 15. NeoX half-split RoPE forward (is_backward=0) and exact inverse-rotation backward (is_backward=1).
extern "C" __global__ void tv_cuda_rope_f32(
    const float* __restrict__ X,
    float* __restrict__ Out,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    float rope_theta,
    uint32_t is_backward)
{
    uint32_t half = head_dim >> 1u;
    uint32_t total = seq_len * num_heads * half;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    uint32_t i = idx % half;
    uint32_t tmp = idx / half;
    uint32_t h = tmp % num_heads;
    uint32_t t = tmp / num_heads;

    float freq = powf(rope_theta, -((float)(2u * i) / (float)head_dim));
    float angle = (float)t * freq;
    float s = sinf(angle);
    float c = cosf(angle);

    uint64_t base = ((uint64_t)t * num_heads + h) * head_dim;
    float x0 = X[base + i];
    float x1 = X[base + half + i];
    if (is_backward == 0u) {
        Out[base + i] = x0 * c - x1 * s;
        Out[base + half + i] = x1 * c + x0 * s;
    } else {
        Out[base + i] = x0 * c + x1 * s;
        Out[base + half + i] = x1 * c - x0 * s;
    }
}

// 16. Exact causal GQA attention forward.
// Probs layout: [num_q, seq_len, seq_len]. Out layout: [seq_len, num_q * head_dim].
extern "C" __global__ void tv_cuda_causal_gqa_fwd(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Probs,
    float* __restrict__ Out,
    uint32_t seq_len,
    uint32_t num_q,
    uint32_t num_kv,
    uint32_t head_dim,
    float scale)
{
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= seq_len || h >= num_q) return;

    uint32_t gqa_ratio = num_q / num_kv;
    uint32_t kvh = h / gqa_ratio;
    const float* q_vec = Q + ((uint64_t)t * num_q + h) * head_dim;
    float* p_row = Probs + ((uint64_t)h * seq_len + t) * seq_len;

    __shared__ float sh_buf[128];
    float local_max = -3.402823466e+38f;
    for (uint32_t s = threadIdx.x; s <= t; s += blockDim.x) {
        const float* k_vec = K + ((uint64_t)s * num_kv + kvh) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            dot = fmaf(q_vec[d], k_vec[d], dot);
        }
        float sc = dot * scale;
        p_row[s] = sc;
        if (sc > local_max) local_max = sc;
    }
    for (uint32_t s = t + 1u + threadIdx.x; s < seq_len; s += blockDim.x) {
        p_row[s] = 0.0f;
    }
    sh_buf[threadIdx.x] = local_max;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
        if (threadIdx.x < stride && sh_buf[threadIdx.x + stride] > sh_buf[threadIdx.x]) {
            sh_buf[threadIdx.x] = sh_buf[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float row_max = sh_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (uint32_t s = threadIdx.x; s <= t; s += blockDim.x) {
        float e = expf(p_row[s] - row_max);
        p_row[s] = e;
        local_sum += e;
    }
    sh_buf[threadIdx.x] = local_sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
        if (threadIdx.x < stride) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_sum = 1.0f / sh_buf[0];
    for (uint32_t s = threadIdx.x; s <= t; s += blockDim.x) {
        p_row[s] *= inv_sum;
    }
    __syncthreads();

    float* out_vec = Out + ((uint64_t)t * num_q + h) * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s <= t; ++s) {
            acc = fmaf(p_row[s], V[((uint64_t)s * num_kv + kvh) * head_dim + d], acc);
        }
        out_vec[d] = acc;
    }
}

// 17. Deterministic causal GQA backward pass 1: computes DScore[h, t, s] and DQ[t, h, d].
extern "C" __global__ void tv_cuda_causal_gqa_bwd_q(
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Probs,
    const float* __restrict__ DOut,
    float* __restrict__ DScore,
    float* __restrict__ DQ,
    uint32_t seq_len,
    uint32_t num_q,
    uint32_t num_kv,
    uint32_t head_dim,
    float scale)
{
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= seq_len || h >= num_q) return;

    uint32_t gqa_ratio = num_q / num_kv;
    uint32_t kvh = h / gqa_ratio;
    const float* do_vec = DOut + ((uint64_t)t * num_q + h) * head_dim;
    const float* p_row = Probs + ((uint64_t)h * seq_len + t) * seq_len;
    float* ds_row = DScore + ((uint64_t)h * seq_len + t) * seq_len;

    __shared__ float sh_buf[128];
    float local_dot = 0.0f;
    for (uint32_t s = threadIdx.x; s <= t; s += blockDim.x) {
        const float* v_vec = V + ((uint64_t)s * num_kv + kvh) * head_dim;
        float dp = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            dp = fmaf(do_vec[d], v_vec[d], dp);
        }
        ds_row[s] = dp;
        local_dot = fmaf(p_row[s], dp, local_dot);
    }
    for (uint32_t s = t + 1u + threadIdx.x; s < seq_len; s += blockDim.x) {
        ds_row[s] = 0.0f;
    }
    sh_buf[threadIdx.x] = local_dot;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
        if (threadIdx.x < stride) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + stride];
        __syncthreads();
    }
    float dot_p_dp = sh_buf[0];

    for (uint32_t s = threadIdx.x; s <= t; s += blockDim.x) {
        ds_row[s] = p_row[s] * (ds_row[s] - dot_p_dp) * scale;
    }
    __syncthreads();

    float* dq_vec = DQ + ((uint64_t)t * num_q + h) * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s <= t; ++s) {
            acc = fmaf(ds_row[s], K[((uint64_t)s * num_kv + kvh) * head_dim + d], acc);
        }
        dq_vec[d] = acc;
    }
}

// 18. Deterministic causal GQA backward pass 2: computes DK[s, kvh, d] and DV[s, kvh, d] with zero atomics.
extern "C" __global__ void tv_cuda_causal_gqa_bwd_kv(
    const float* __restrict__ Q,
    const float* __restrict__ Probs,
    const float* __restrict__ DOut,
    const float* __restrict__ DScore,
    float* __restrict__ DK,
    float* __restrict__ DV,
    uint32_t seq_len,
    uint32_t num_q,
    uint32_t num_kv,
    uint32_t head_dim)
{
    uint32_t s = blockIdx.x;
    uint32_t kvh = blockIdx.y;
    if (s >= seq_len || kvh >= num_kv) return;

    uint32_t gqa_ratio = num_q / num_kv;
    uint32_t h_start = kvh * gqa_ratio;
    uint32_t h_end = h_start + gqa_ratio;

    float* dk_vec = DK + ((uint64_t)s * num_kv + kvh) * head_dim;
    float* dv_vec = DV + ((uint64_t)s * num_kv + kvh) * head_dim;

    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float dk_acc = 0.0f;
        float dv_acc = 0.0f;
        for (uint32_t h = h_start; h < h_end; ++h) {
            for (uint32_t t = s; t < seq_len; ++t) {
                uint64_t mat_idx = ((uint64_t)h * seq_len + t) * seq_len + s;
                uint64_t q_idx = ((uint64_t)t * num_q + h) * head_dim + d;
                dk_acc = fmaf(DScore[mat_idx], Q[q_idx], dk_acc);
                dv_acc = fmaf(Probs[mat_idx], DOut[q_idx], dv_acc);
            }
        }
        dk_vec[d] = dk_acc;
        dv_vec[d] = dv_acc;
    }
}

// 19. Exact log-probability + scaled policy logit gradient (for CUDA DPO & GPU PolicyScorer).
// RowLogps[r] = Logits[r, tgt] - logsumexp(Logits[r]).
// When upstream_scale != 0 and GradLogits != 0: GradLogits[r, v] = (one_hot(tgt) - softmax(v)) * upstream_scale.
extern "C" __global__ void tv_cuda_logp_scaled_bwd(
    const float* __restrict__ Logits,
    const int* __restrict__ Targets,
    float* __restrict__ GradLogits,
    float* __restrict__ RowLogps,
    uint32_t n_rows,
    uint32_t vocab_size,
    float upstream_scale)
{
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;

    int tgt = Targets[r];
    const float* row = Logits + (uint64_t)r * (uint64_t)vocab_size;
    float* grow = (GradLogits != 0) ? (GradLogits + (uint64_t)r * (uint64_t)vocab_size) : 0;

    if (tgt < 0 || (uint32_t)tgt >= vocab_size) {
        if (grow != 0 && upstream_scale != 0.0f) {
            for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
                grow[v] = 0.0f;
            }
        }
        if (threadIdx.x == 0u) RowLogps[r] = 0.0f;
        return;
    }

    __shared__ float sh_buf[256];
    float local_max = -3.402823466e+38f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float val = row[v];
        if (val > local_max) local_max = val;
    }
    sh_buf[threadIdx.x] = local_max;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s && sh_buf[threadIdx.x + s] > sh_buf[threadIdx.x]) {
            sh_buf[threadIdx.x] = sh_buf[threadIdx.x + s];
        }
        __syncthreads();
    }
    float row_max = sh_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        local_sum += expf(row[v] - row_max);
    }
    sh_buf[threadIdx.x] = local_sum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
        __syncthreads();
    }
    float sum_exp = sh_buf[0];
    if (threadIdx.x == 0u) {
        RowLogps[r] = row[(uint32_t)tgt] - (row_max + logf(sum_exp));
    }
    if (grow != 0 && upstream_scale != 0.0f) {
        float inv_sum = 1.0f / sum_exp;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            float p = expf(row[v] - row_max) * inv_sum;
            float dl = (v == (uint32_t)tgt) ? (1.0f - p) : (-p);
            grow[v] = dl * upstream_scale;
        }
    }
}

// 20. Synchronous GRPO clipped surrogate + exact full-vocab reverse KL backward (PT-11, N03, N06).
// RowMetrics layout: [n_rows, 3] = {kl_val, obj_loss, is_clipped}.
extern "C" __global__ void tv_cuda_grpo_kl_bwd(
    const float* __restrict__ PolicyLogits,
    const float* __restrict__ RefLogits,
    const int* __restrict__ Targets,
    const float* __restrict__ OldLogps,
    const float* __restrict__ Advantages,
    float* __restrict__ GradLogits,
    float* __restrict__ RowMetrics,
    uint32_t n_rows,
    uint32_t vocab_size,
    float clip_delta,
    float beta_kl,
    float inv_valid_tokens)
{
    uint32_t r = blockIdx.x;
    if (r >= n_rows) return;

    int tgt = Targets[r];
    const float* prow = PolicyLogits + (uint64_t)r * (uint64_t)vocab_size;
    const float* qrow = RefLogits + (uint64_t)r * (uint64_t)vocab_size;
    float* grow = GradLogits + (uint64_t)r * (uint64_t)vocab_size;

    if (tgt < 0 || (uint32_t)tgt >= vocab_size) {
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            grow[v] = 0.0f;
        }
        if (threadIdx.x == 0u) {
            RowMetrics[(uint64_t)r * 3u + 0u] = 0.0f;
            RowMetrics[(uint64_t)r * 3u + 1u] = 0.0f;
            RowMetrics[(uint64_t)r * 3u + 2u] = 0.0f;
        }
        return;
    }

    __shared__ float sh_buf[256];
    // Policy logsumexp
    float lp_max = -3.402823466e+38f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float val = prow[v];
        if (val > lp_max) lp_max = val;
    }
    sh_buf[threadIdx.x] = lp_max;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s && sh_buf[threadIdx.x + s] > sh_buf[threadIdx.x]) {
            sh_buf[threadIdx.x] = sh_buf[threadIdx.x + s];
        }
        __syncthreads();
    }
    float max_p = sh_buf[0];
    __syncthreads();

    float sum_p_loc = 0.0f;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        sum_p_loc += expf(prow[v] - max_p);
    }
    sh_buf[threadIdx.x] = sum_p_loc;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
        __syncthreads();
    }
    float log_zp = max_p + logf(sh_buf[0]);
    __syncthreads();

    // Reference logsumexp + exact reverse KL(P || Q) when beta_kl > 0
    float log_zq = 0.0f;
    float kl_val = 0.0f;
    if (beta_kl > 0.0f) {
        float lq_max = -3.402823466e+38f;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            float val = qrow[v];
            if (val > lq_max) lq_max = val;
        }
        sh_buf[threadIdx.x] = lq_max;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s && sh_buf[threadIdx.x + s] > sh_buf[threadIdx.x]) {
                sh_buf[threadIdx.x] = sh_buf[threadIdx.x + s];
            }
            __syncthreads();
        }
        float max_q = sh_buf[0];
        __syncthreads();

        float sum_q_loc = 0.0f;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            sum_q_loc += expf(qrow[v] - max_q);
        }
        sh_buf[threadIdx.x] = sum_q_loc;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
            __syncthreads();
        }
        log_zq = max_q + logf(sh_buf[0]);
        __syncthreads();

        float kl_loc = 0.0f;
        for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
            float log_pv = prow[v] - log_zp;
            float log_qv = qrow[v] - log_zq;
            float pv = expf(log_pv);
            kl_loc = fmaf(pv, (log_pv - log_qv), kl_loc);
        }
        sh_buf[threadIdx.x] = kl_loc;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
            if (threadIdx.x < s) sh_buf[threadIdx.x] += sh_buf[threadIdx.x + s];
            __syncthreads();
        }
        kl_val = sh_buf[0];
    }

    float new_logp = prow[(uint32_t)tgt] - log_zp;
    float rho = expf(new_logp - OldLogps[r]);
    float adv = Advantages[r];
    float lo = 1.0f - clip_delta;
    float hi = 1.0f + clip_delta;
    float crho = (rho < lo) ? lo : ((rho > hi) ? hi : rho);
    float unclipped = rho * adv;
    float clipped = crho * adv;
    float surr = unclipped;
    float d_surr = adv;
    float is_clipped = 0.0f;
    if (unclipped > clipped) {
        surr = clipped;
        if (rho > lo && rho < hi) {
            d_surr = adv;
        } else {
            d_surr = 0.0f;
            is_clipped = 1.0f;
        }
    }

    float coeff = -d_surr * rho;
    for (uint32_t v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float log_pv = prow[v] - log_zp;
        float pv = expf(log_pv);
        float dlp = (v == (uint32_t)tgt) ? (1.0f - pv) : (-pv);
        float kl_g = 0.0f;
        if (beta_kl > 0.0f) {
            float log_qv = qrow[v] - log_zq;
            kl_g = pv * ((log_pv - log_qv) - kl_val);
        }
        grow[v] = (coeff * dlp + beta_kl * kl_g) * inv_valid_tokens;
    }

    if (threadIdx.x == 0u) {
        RowMetrics[(uint64_t)r * 3u + 0u] = kl_val;
        RowMetrics[(uint64_t)r * 3u + 1u] = -surr + beta_kl * kl_val;
        RowMetrics[(uint64_t)r * 3u + 2u] = is_clipped;
    }
}

// 21. FlashAttention-style O(H * S) tiled causal GQA forward (P1-1: eliminates O(H * S^2) Probs).
// Stores only Lse[num_q, seq_len] and Out[seq_len, num_q * head_dim]. Block dim MUST be 64.
extern "C" __global__ void tv_cuda_gqa_flash_fwd(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Out,
    float* __restrict__ Lse,
    uint32_t seq_len,
    uint32_t num_q,
    uint32_t num_kv,
    uint32_t head_dim,
    float scale)
{
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= seq_len || h >= num_q) return;

    uint32_t tid = threadIdx.x;
    uint32_t gqa_ratio = num_q / num_kv;
    uint32_t kvh = h / gqa_ratio;
    const float* q_vec = Q + ((uint64_t)t * num_q + h) * head_dim;
    float* out_vec = Out + ((uint64_t)t * num_q + h) * head_dim;

    __shared__ float sh_scores[64];
    __shared__ float sh_red[64];

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    for (uint32_t tile_start = 0u; tile_start <= t; tile_start += 64u) {
        uint32_t s = tile_start + tid;
        float sc = -3.402823466e+38f;
        if (s <= t) {
            const float* k_vec = K + ((uint64_t)s * num_kv + kvh) * head_dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                dot = fmaf(q_vec[d], k_vec[d], dot);
            }
            sc = dot * scale;
        }
        sh_scores[tid] = sc;
        sh_red[tid] = sc;
        __syncthreads();
        for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
            if (tid < stride && sh_red[tid + stride] > sh_red[tid]) {
                sh_red[tid] = sh_red[tid + stride];
            }
            __syncthreads();
        }
        float tile_max = sh_red[0];
        __syncthreads();
        float m_new = (tile_max > m_i) ? tile_max : m_i;
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;

        float p = (s <= t) ? expf(sh_scores[tid] - m_new) : 0.0f;
        sh_scores[tid] = p;
        sh_red[tid] = p;
        __syncthreads();
        for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
            if (tid < stride) sh_red[tid] += sh_red[tid + stride];
            __syncthreads();
        }
        float tile_sum = sh_red[0];
        __syncthreads();
        l_i = l_i * alpha + tile_sum;
        m_i = m_new;

        uint32_t tile_len = (t + 1u - tile_start < 64u) ? (t + 1u - tile_start) : 64u;
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            float acc = (tile_start == 0u) ? 0.0f : (out_vec[d] * alpha);
            for (uint32_t j = 0u; j < tile_len; ++j) {
                acc = fmaf(
                    sh_scores[j],
                    V[((uint64_t)(tile_start + j) * num_kv + kvh) * head_dim + d],
                    acc
                );
            }
            out_vec[d] = acc;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / l_i;
    for (uint32_t d = tid; d < head_dim; d += 64u) {
        out_vec[d] *= inv_l;
    }
    if (tid == 0u) {
        Lse[(uint64_t)h * seq_len + t] = m_i + logf(l_i);
    }
}

// 22. FlashAttention-style O(H * S) causal GQA backward pass 1:
// Computes Delta[h, t] = dot(DOut, Out) and DQ[t, h, d] by recomputing p_{t,s} on-the-fly from Lse.
// Block dim MUST be 64.
extern "C" __global__ void tv_cuda_gqa_flash_bwd_dq(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Out,
    const float* __restrict__ Lse,
    const float* __restrict__ DOut,
    float* __restrict__ DQ,
    float* __restrict__ Delta,
    uint32_t seq_len,
    uint32_t num_q,
    uint32_t num_kv,
    uint32_t head_dim,
    float scale)
{
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= seq_len || h >= num_q) return;

    uint32_t tid = threadIdx.x;
    uint32_t gqa_ratio = num_q / num_kv;
    uint32_t kvh = h / gqa_ratio;
    const float* q_vec = Q + ((uint64_t)t * num_q + h) * head_dim;
    const float* out_vec = Out + ((uint64_t)t * num_q + h) * head_dim;
    const float* do_vec = DOut + ((uint64_t)t * num_q + h) * head_dim;
    float* dq_vec = DQ + ((uint64_t)t * num_q + h) * head_dim;

    __shared__ float sh_ds[64];
    __shared__ float sh_red[64];

    float local_delta = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += 64u) {
        local_delta = fmaf(do_vec[d], out_vec[d], local_delta);
        dq_vec[d] = 0.0f;
    }
    sh_red[tid] = local_delta;
    __syncthreads();
    for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) sh_red[tid] += sh_red[tid + stride];
        __syncthreads();
    }
    float delta = sh_red[0];
    if (tid == 0u) {
        Delta[(uint64_t)h * seq_len + t] = delta;
    }

    float lse = Lse[(uint64_t)h * seq_len + t];
    for (uint32_t tile_start = 0u; tile_start <= t; tile_start += 64u) {
        uint32_t s = tile_start + tid;
        if (s <= t) {
            const float* k_vec = K + ((uint64_t)s * num_kv + kvh) * head_dim;
            const float* v_vec = V + ((uint64_t)s * num_kv + kvh) * head_dim;
            float qk = 0.0f;
            float dp = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                qk = fmaf(q_vec[d], k_vec[d], qk);
                dp = fmaf(do_vec[d], v_vec[d], dp);
            }
            float p = expf(qk * scale - lse);
            sh_ds[tid] = p * (dp - delta) * scale;
        } else {
            sh_ds[tid] = 0.0f;
        }
        __syncthreads();

        uint32_t tile_len = (t + 1u - tile_start < 64u) ? (t + 1u - tile_start) : 64u;
        for (uint32_t d = tid; d < head_dim; d += 64u) {
            float acc = dq_vec[d];
            for (uint32_t j = 0u; j < tile_len; ++j) {
                acc = fmaf(
                    sh_ds[j],
                    K[((uint64_t)(tile_start + j) * num_kv + kvh) * head_dim + d],
                    acc
                );
            }
            dq_vec[d] = acc;
        }
        __syncthreads();
    }
}

// 23. FlashAttention-style O(H * S) deterministic causal GQA backward pass 2 (zero atomics):
// Computes DK[s, kvh, d] and DV[s, kvh, d] by recomputing p_{t,s} and dS_{t,s} from Lse and Delta.
// Block dim MUST be 64.
extern "C" __global__ void tv_cuda_gqa_flash_bwd_dkv(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Lse,
    const float* __restrict__ Delta,
    const float* __restrict__ DOut,
    float* __restrict__ DK,
    float* __restrict__ DV,
    uint32_t seq_len,
    uint32_t num_q,
    uint32_t num_kv,
    uint32_t head_dim,
    float scale)
{
    uint32_t s = blockIdx.x;
    uint32_t kvh = blockIdx.y;
    if (s >= seq_len || kvh >= num_kv) return;

    uint32_t tid = threadIdx.x;
    uint32_t gqa_ratio = num_q / num_kv;
    uint32_t h_start = kvh * gqa_ratio;
    uint32_t h_end = h_start + gqa_ratio;

    const float* k_vec = K + ((uint64_t)s * num_kv + kvh) * head_dim;
    const float* v_vec = V + ((uint64_t)s * num_kv + kvh) * head_dim;
    float* dk_vec = DK + ((uint64_t)s * num_kv + kvh) * head_dim;
    float* dv_vec = DV + ((uint64_t)s * num_kv + kvh) * head_dim;

    __shared__ float sh_p[64];
    __shared__ float sh_ds[64];

    for (uint32_t d = tid; d < head_dim; d += 64u) {
        dk_vec[d] = 0.0f;
        dv_vec[d] = 0.0f;
    }

    for (uint32_t h = h_start; h < h_end; ++h) {
        for (uint32_t tile_start = s; tile_start < seq_len; tile_start += 64u) {
            uint32_t t = tile_start + tid;
            if (t < seq_len) {
                const float* q_vec = Q + ((uint64_t)t * num_q + h) * head_dim;
                const float* do_vec = DOut + ((uint64_t)t * num_q + h) * head_dim;
                float qk = 0.0f;
                float dp = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    qk = fmaf(q_vec[d], k_vec[d], qk);
                    dp = fmaf(do_vec[d], v_vec[d], dp);
                }
                float lse = Lse[(uint64_t)h * seq_len + t];
                float delta = Delta[(uint64_t)h * seq_len + t];
                float p = expf(qk * scale - lse);
                sh_p[tid] = p;
                sh_ds[tid] = p * (dp - delta) * scale;
            } else {
                sh_p[tid] = 0.0f;
                sh_ds[tid] = 0.0f;
            }
            __syncthreads();

            uint32_t tile_len = (seq_len - tile_start < 64u) ? (seq_len - tile_start) : 64u;
            for (uint32_t d = tid; d < head_dim; d += 64u) {
                float dk_acc = dk_vec[d];
                float dv_acc = dv_vec[d];
                for (uint32_t j = 0u; j < tile_len; ++j) {
                    uint64_t q_idx = ((uint64_t)(tile_start + j) * num_q + h) * head_dim + d;
                    dk_acc = fmaf(sh_ds[j], Q[q_idx], dk_acc);
                    dv_acc = fmaf(sh_p[j], DOut[q_idx], dv_acc);
                }
                dk_vec[d] = dk_acc;
                dv_vec[d] = dv_acc;
            }
            __syncthreads();
        }
    }
}

// 24. In-place FP32 scalar multiply (TV-14: enables batched XA / GB^T reuse across tiled GEMMs).
extern "C" __global__ void tv_cuda_scale_f32(
    float* __restrict__ X,
    float scale,
    uint32_t n_elems)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        X[idx] *= scale;
    }
}
"#;
