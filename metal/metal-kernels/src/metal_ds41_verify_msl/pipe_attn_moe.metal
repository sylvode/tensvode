// --- 6. Batched `M = 1..8` Pipe Support Kernels (HC, RMSNorm, RoPE, Causal SparseAttn, Dedup Gate, MoE) ---

kernel void tv_ds41_v_act_quant_fp8_ue8m0(
    device const float* X [[buffer(0)]],
    device float* Xq [[buffer(1)]],
    constant Ds41BatchActQuantParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.m_tokens) {
        return;
    }
    uint idx = tgid.x * 32u + lane;
    bool valid = idx < p.len;
    ulong off = ulong(m) * ulong(p.stride) + ulong(idx);
    float val = valid ? X[off] : 0.0f;
    float q = ds41_simd32_act_quant_fp8_ue8m0(val, valid);
    if (valid) {
        Xq[off] = q;
    }
}

kernel void tv_ds41_v_rmsnorm_bf16(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Ds41BatchRmsNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    device const float* xm = X + ulong(m) * ulong(p.stride);
    device float* ym = Y + ulong(m) * ulong(p.stride);
    float sq = 0.0f;
    for (uint i = tid; i < p.len; i += 256u) {
        float v = xm[i];
        sq = fma(v, v, sq);
    }
    float sg = simd_sum(sq);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float lv = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(lv);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(tot / float(p.len) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < p.len; i += 256u) {
        ym[i] = ds41_bf16_round(xm[i] * inv * W[i]);
    }
}

// Grid: `(25, M, 1)`, TG: `(256, 1, 1)`. Output `MOut[m * 32 + k]`.
kernel void tv_ds41_v_hc_dot24_and_rms(
    device const float* H4 [[buffer(0)]],
    device const float* FnW [[buffer(1)]],
    device float* MOut [[buffer(2)]],
    constant Ds41BatchHcDotParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid.y;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    device const float* hm = H4 + ulong(m) * ulong(p.flat_len);
    float local_sum = 0.0f;
    if (tgid.x < 24u) {
        device const float* w_row = FnW + ulong(tgid.x) * ulong(p.flat_len);
        uint n4 = p.flat_len >> 2u;
        device const float4* h4 = reinterpret_cast<device const float4*>(hm);
        device const float4* w4 = reinterpret_cast<device const float4*>(w_row);
        float4 acc4 = float4(0.0f);
        for (uint i = tid; i < n4; i += 256u) {
            acc4 = fma(h4[i], w4[i], acc4);
        }
        local_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        uint n4 = p.flat_len >> 2u;
        device const float4* h4 = reinterpret_cast<device const float4*>(hm);
        float4 acc4 = float4(0.0f);
        for (uint i = tid; i < n4; i += 256u) {
            acc4 = fma(h4[i], h4[i], acc4);
        }
        local_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    }
    float sg = simd_sum(local_sum);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float v = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(v);
        if (simd_lane == 0u) {
            ulong m_off = ulong(m) * 32ul;
            if (tgid.x < 24u) {
                MOut[m_off + tgid.x] = tot;
            } else {
                MOut[m_off + 24ul] = rsqrt(tot / float(p.flat_len) + 1e-20f);
            }
        }
    }
}

// Grid: `(M, 1, 1)`, TG: `(32, 1, 1)`. Reads `MIn[m * 32..]`, writes `CoeffsOut[m * 32..]`.
kernel void tv_ds41_v_hc_sinkhorn(
    device const float* MIn [[buffer(0)]],
    device float* CoeffsOut [[buffer(1)]],
    constant Ds41BatchHcSinkhornParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) {
        return;
    }
    device const float* mi = MIn + ulong(tgid) * 32ul;
    device float* co = CoeffsOut + ulong(tgid) * 32ul;
    const float eps = 1e-6f;
    float inv_rms = mi[24];
    float s0 = p.scale[0];
    float s1 = p.scale[1];
    float s2 = p.scale[2];
    for (uint j = 0u; j < 4u; ++j) {
        float x0 = mi[j] * inv_rms * s0 + p.base[j];
        float sig0 = (x0 >= 0.0f) ? (1.0f / (1.0f + exp(-x0))) : (exp(x0) / (1.0f + exp(x0)));
        co[j] = sig0 + eps;
        float x1 = mi[4u + j] * inv_rms * s1 + p.base[4u + j];
        float sig1 = (x1 >= 0.0f) ? (1.0f / (1.0f + exp(-x1))) : (exp(x1) / (1.0f + exp(x1)));
        co[4u + j] = 2.0f * sig1;
    }
    float c[4][4];
    for (uint r = 0u; r < 4u; ++r) {
        float row_max = -INFINITY;
        float raw[4];
        for (uint col = 0u; col < 4u; ++col) {
            uint idx = 8u + r * 4u + col;
            float v = mi[idx] * inv_rms * s2 + p.base[idx];
            raw[col] = v;
            row_max = max(row_max, v);
        }
        float esum = 0.0f;
        for (uint col = 0u; col < 4u; ++col) {
            float e = exp(raw[col] - row_max);
            c[r][col] = e;
            esum += e;
        }
        for (uint col = 0u; col < 4u; ++col) {
            c[r][col] = c[r][col] / esum + eps;
        }
    }
    for (uint col = 0u; col < 4u; ++col) {
        float denom = c[0][col] + c[1][col] + c[2][col] + c[3][col] + eps;
        for (uint r = 0u; r < 4u; ++r) {
            c[r][col] /= denom;
        }
    }
    for (uint round = 0u; round < 19u; ++round) {
        for (uint r = 0u; r < 4u; ++r) {
            float denom = c[r][0] + c[r][1] + c[r][2] + c[r][3] + eps;
            for (uint col = 0u; col < 4u; ++col) {
                c[r][col] /= denom;
            }
        }
        for (uint col = 0u; col < 4u; ++col) {
            float denom = c[0][col] + c[1][col] + c[2][col] + c[3][col] + eps;
            for (uint r = 0u; r < 4u; ++r) {
                c[r][col] /= denom;
            }
        }
    }
    for (uint r = 0u; r < 4u; ++r) {
        for (uint col = 0u; col < 4u; ++col) {
            co[8u + r * 4u + col] = c[r][col];
        }
    }
}

// Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`.
kernel void tv_ds41_v_hc_pre_and_rmsnorm(
    device const float* H4 [[buffer(0)]],
    device const float* PreMix [[buffer(1)]],
    device const float* NormW [[buffer(2)]],
    device float* NormedOut [[buffer(3)]],
    constant Ds41BatchHcPreNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    device const float* pm = PreMix + ulong(m) * ulong(p.pre_stride);
    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    ulong d_stride = ulong(p.dim);
    device const float* hm = H4 + ulong(m) * 4ul * d_stride;
    device float* ym = NormedOut + ulong(m) * d_stride;

    float local_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = p0 * hm[i] + p1 * hm[d_stride + i] + p2 * hm[2ul * d_stride + i] + p3 * hm[3ul * d_stride + i];
        local_sq = fma(v, v, local_sq);
    }
    float sg = simd_sum(local_sq);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float lv = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(lv);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(tot / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = p0 * hm[i] + p1 * hm[d_stride + i] + p2 * hm[2ul * d_stride + i] + p3 * hm[3ul * d_stride + i];
        ym[i] = ds41_bf16_round(v * inv * NormW[i]);
    }
}

// Grid: `(ceil(dim/256), M, 1)`, TG: `(256, 1, 1)`.
kernel void tv_ds41_v_hc_post_comb_bf16(
    device const float* H4In [[buffer(0)]],
    device const float* SubOut [[buffer(1)]],
    device const float* Coeffs [[buffer(2)]],
    device float* H4Out [[buffer(3)]],
    constant Ds41BatchHcPostParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint d_u = tgid.x * 256u + tid;
    if (m >= p.m_tokens || d_u >= p.dim) {
        return;
    }
    ulong d = ulong(d_u);
    ulong stride = ulong(p.dim);
    device const float* hin = H4In + ulong(m) * 4ul * stride;
    device float* hout = H4Out + ulong(m) * 4ul * stride;
    device const float* co = Coeffs + ulong(m) * 32ul;
    float h0 = hin[d];
    float h1 = hin[stride + d];
    float h2 = hin[2ul * stride + d];
    float h3 = hin[3ul * stride + d];
    float sub = SubOut[ulong(m) * stride + d];
    for (uint j = 0u; j < 4u; ++j) {
        float acc = co[8u + j] * h0
                  + co[12u + j] * h1
                  + co[16u + j] * h2
                  + co[20u + j] * h3
                  + co[4u + j] * sub;
        hout[ulong(j) * stride + d] = ds41_bf16_round(acc);
    }
}

// Grid: `(n_heads, M, 1)`, TG: `(32, 1, 1)`.
kernel void tv_ds41_v_rope_heads_inplace(
    device float* Q [[buffer(0)]],
    device const float2* SinCos [[buffer(1)]],
    constant Ds41BatchRopeParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_heads || m >= p.m_tokens) {
        return;
    }
    device const float2* sc_m = SinCos + ulong(m) * ulong(p.half_rd);
    uint rd = p.half_rd * 2u;
    ulong base = ulong(m) * ulong(p.q_stride) + ulong(h) * ulong(p.head_dim) + ulong(p.head_dim - rd);
    for (uint i = lane; i < p.half_rd; i += 32u) {
        float2 sc = sc_m[i];
        float x0 = Q[base + 2ul * ulong(i)];
        float x1 = Q[base + 2ul * ulong(i) + 1ul];
        Q[base + 2ul * ulong(i)] = ds41_bf16_round(x0 * sc.y - x1 * sc.x);
        Q[base + 2ul * ulong(i) + 1ul] = ds41_bf16_round(x0 * sc.x + x1 * sc.y);
    }
}

// Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`. Writes `NewKv[m * head_dim..]` WITHOUT clobbering `WindowKv`.
kernel void tv_ds41_v_kv_norm_rope_aq_batch(
    device const float* KvRaw [[buffer(0)]],
    device const float* KvNorm [[buffer(1)]],
    device const float2* SinCos [[buffer(2)]],
    device float* NewKv [[buffer(3)]],
    constant Ds41BatchKvWriteParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    threadgroup float smem[8];
    threadgroup float kv_buf[512];
    device const float* raw = KvRaw + ulong(m) * ulong(p.head_dim);
    float local_sq = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 256u) {
        float v = raw[i];
        local_sq = fma(v, v, local_sq);
    }
    float sg = simd_sum(local_sq);
    if (simd_lane == 0u) {
        smem[simd_gid] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float lv = (simd_lane < 8u) ? smem[simd_lane] : 0.0f;
        float tot = simd_sum(lv);
        if (simd_lane == 0u) {
            smem[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < p.head_dim; i += 256u) {
        kv_buf[i] = ds41_bf16_round(raw[i] * inv * KvNorm[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float2* sc_m = SinCos + ulong(m) * ulong(p.half_rd);
    uint rd = p.half_rd * 2u;
    uint tail_start = p.head_dim - rd;
    if (tid < p.half_rd) {
        float2 sc = sc_m[tid];
        float x0 = kv_buf[tail_start + 2u * tid];
        float x1 = kv_buf[tail_start + 2u * tid + 1u];
        kv_buf[tail_start + 2u * tid] = ds41_bf16_round(x0 * sc.y - x1 * sc.x);
        kv_buf[tail_start + 2u * tid + 1u] = ds41_bf16_round(x0 * sc.x + x1 * sc.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_blocks = (p.head_dim + 31u) >> 5u;
    device float* dst = NewKv + ulong(m) * ulong(p.head_dim);
    for (uint blk = simd_gid; blk < n_blocks; blk += 8u) {
        uint idx = blk * 32u + simd_lane;
        bool valid = idx < p.head_dim;
        float val = valid ? kv_buf[idx] : 0.0f;
        float q = ds41_simd32_act_quant_fp8_ue8m0(val, valid);
        if (valid) {
            dst[idx] = q;
        }
    }
}

// Grid: `(M, 1, 1)`, TG: `(256, 1, 1)`. Commits `NewKv[0..M]` into `WindowKv[(start_pos + m) % win]`.
kernel void tv_ds41_v_kv_commit_ring(
    device const float* NewKv [[buffer(0)]],
    device float* WindowKv [[buffer(1)]],
    constant Ds41BatchKvCommitParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint m = tgid;
    if (m >= p.m_tokens) {
        return;
    }
    uint slot = (p.start_pos + m) % p.win_size;
    device const float* src = NewKv + ulong(m) * ulong(p.head_dim);
    device float* dst = WindowKv + ulong(slot) * ulong(p.head_dim);
    for (uint i = tid; i < p.head_dim; i += 256u) {
        dst[i] = src[i];
    }
}

// Zero-barrier causal 64-head batched `M = 1..8` Sparse Attention (100% ring-wraparound exact to 1M!).
// Grid: `(n_heads, M, 1)`, TG: `(32, 1, 1)`.
kernel void tv_ds41_v_sparse_attn_64h(
    device const float* Q [[buffer(0)]],
    device const float* WindowKv [[buffer(1)]],
    device const float* NewKv [[buffer(2)]],
    device const uchar* CompPacked [[buffer(3)]],
    device const uchar* CompScales [[buffer(4)]],
    device const int* CompIdxs [[buffer(5)]],
    device const float* AttnSink [[buffer(6)]],
    device const float2* SinCos [[buffer(7)]],
    device float* OFlat [[buffer(8)]],
    constant Ds41BatchSparseAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_heads || m >= p.m_tokens) {
        return;
    }
    uint hd = p.head_dim;
    uint pos_m = p.start_pos + m;
    uint lo_pos = (p.bidir_mode != 0u)
        ? ((p.start_pos > p.win_size) ? (p.start_pos - p.win_size) : 0u)
        : ((pos_m + 1u > p.win_size) ? (pos_m + 1u - p.win_size) : 0u);
    uint new_kv_end = (p.bidir_mode != 0u) ? p.m_tokens : (m + 1u);
    ulong q_stride = ulong(p.n_heads) * ulong(hd);
    device const float2* sc_m = SinCos + ulong(m) * ulong(p.half_rd);
    device const int* comp_m = CompIdxs + ulong(m) * ulong(p.comp_stride);

    if (hd == 512u && p.half_rd == 32u) {
        device const float4* q4 = reinterpret_cast<device const float4*>(
            Q + ulong(m) * q_stride + ulong(h) * 512ul);
        float4 q0 = q4[lane];
        float4 q1 = q4[32u + lane];
        float4 q2 = q4[64u + lane];
        float4 q3 = q4[96u + lane];
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        float max_s = -1e30f;
        float sum_exp = 0.0f;

        // 1. Committed sliding-window positions `[lo_pos .. start_pos)` in `WindowKv[pos % win]`.
        for (uint pos = lo_pos; pos < p.start_pos; ++pos) {
            uint slot = pos % p.win_size;
            device const float4* kv4 = reinterpret_cast<device const float4*>(
                WindowKv + ulong(slot) * 512ul);
            float4 k0 = kv4[lane];
            float4 k1 = kv4[32u + lane];
            float4 k2 = kv4[64u + lane];
            float4 k3 = kv4[96u + lane];
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * p.scale;
            float new_max = max(max_s, score);
            float alpha = exp(max_s - new_max);
            float w = exp(score - new_max);
            a0 = fma(a0, alpha, w * k0);
            a1 = fma(a1, alpha, w * k1);
            a2 = fma(a2, alpha, w * k2);
            a3 = fma(a3, alpha, w * k3);
            sum_exp = fma(sum_exp, alpha, w);
            max_s = new_max;
        }

        // 2. Causal prefix `[0 ..= m]` or full bidirectional draft block `[0 .. m_tokens)` in `NewKv`.
        for (uint k_m = 0u; k_m < new_kv_end; ++k_m) {
            device const float4* kv4 = reinterpret_cast<device const float4*>(
                NewKv + ulong(k_m) * 512ul);
            float4 k0 = kv4[lane];
            float4 k1 = kv4[32u + lane];
            float4 k2 = kv4[64u + lane];
            float4 k3 = kv4[96u + lane];
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * p.scale;
            float new_max = max(max_s, score);
            float alpha = exp(max_s - new_max);
            float w = exp(score - new_max);
            a0 = fma(a0, alpha, w * k0);
            a1 = fma(a1, alpha, w * k1);
            a2 = fma(a2, alpha, w * k2);
            a3 = fma(a3, alpha, w * k3);
            sum_exp = fma(sum_exp, alpha, w);
            max_s = new_max;
        }

        // 3. Sparse selected 1M compressed KV slots (`FP4 E2M1 + E4M3(G=16)`).
        uint sc_sub = lane >> 2u;
        for (uint ci = 0u; ci < p.n_comp; ++ci) {
            int raw_idx = comp_m[ci];
            int slot = raw_idx - p.comp_offset;
            if (slot < 0 || uint(slot) >= p.comp_len) {
                continue;
            }
            device const uchar2* cp2 = reinterpret_cast<device const uchar2*>(
                CompPacked + ulong(slot) * 256ul);
            device const uchar* cs = CompScales + ulong(slot) * 32ul;

            float s0 = ds41_fp8_e4m3_to_f32(cs[sc_sub]);
            uchar2 b0 = cp2[lane];
            float4 k0 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b0.x & 0xFu] * s0),
                ds41_bf16_round(DS41_FP4_LUT[(b0.x >> 4u) & 0xFu] * s0),
                ds41_bf16_round(DS41_FP4_LUT[b0.y & 0xFu] * s0),
                ds41_bf16_round(DS41_FP4_LUT[(b0.y >> 4u) & 0xFu] * s0));

            float s1 = ds41_fp8_e4m3_to_f32(cs[8u + sc_sub]);
            uchar2 b1 = cp2[32u + lane];
            float4 k1 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b1.x & 0xFu] * s1),
                ds41_bf16_round(DS41_FP4_LUT[(b1.x >> 4u) & 0xFu] * s1),
                ds41_bf16_round(DS41_FP4_LUT[b1.y & 0xFu] * s1),
                ds41_bf16_round(DS41_FP4_LUT[(b1.y >> 4u) & 0xFu] * s1));

            float s2 = ds41_fp8_e4m3_to_f32(cs[16u + sc_sub]);
            uchar2 b2 = cp2[64u + lane];
            float4 k2 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b2.x & 0xFu] * s2),
                ds41_bf16_round(DS41_FP4_LUT[(b2.x >> 4u) & 0xFu] * s2),
                ds41_bf16_round(DS41_FP4_LUT[b2.y & 0xFu] * s2),
                ds41_bf16_round(DS41_FP4_LUT[(b2.y >> 4u) & 0xFu] * s2));

            float s3 = ds41_fp8_e4m3_to_f32(cs[24u + sc_sub]);
            uchar2 b3 = cp2[96u + lane];
            float4 k3 = float4(
                ds41_bf16_round(DS41_FP4_LUT[b3.x & 0xFu] * s3),
                ds41_bf16_round(DS41_FP4_LUT[(b3.x >> 4u) & 0xFu] * s3),
                ds41_bf16_round(DS41_FP4_LUT[b3.y & 0xFu] * s3),
                ds41_bf16_round(DS41_FP4_LUT[(b3.y >> 4u) & 0xFu] * s3));

            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3)) * p.scale;
            float new_max = max(max_s, score);
            float alpha = exp(max_s - new_max);
            float w = exp(score - new_max);
            a0 = fma(a0, alpha, w * k0);
            a1 = fma(a1, alpha, w * k1);
            a2 = fma(a2, alpha, w * k2);
            a3 = fma(a3, alpha, w * k3);
            sum_exp = fma(sum_exp, alpha, w);
            max_s = new_max;
        }

        sum_exp += exp(AttnSink[h] - max_s);
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        a0 = float4(ds41_bf16_round(a0.x * inv_sum), ds41_bf16_round(a0.y * inv_sum),
                    ds41_bf16_round(a0.z * inv_sum), ds41_bf16_round(a0.w * inv_sum));
        a1 = float4(ds41_bf16_round(a1.x * inv_sum), ds41_bf16_round(a1.y * inv_sum),
                    ds41_bf16_round(a1.z * inv_sum), ds41_bf16_round(a1.w * inv_sum));
        a2 = float4(ds41_bf16_round(a2.x * inv_sum), ds41_bf16_round(a2.y * inv_sum),
                    ds41_bf16_round(a2.z * inv_sum), ds41_bf16_round(a2.w * inv_sum));
        a3 = float4(ds41_bf16_round(a3.x * inv_sum), ds41_bf16_round(a3.y * inv_sum),
                    ds41_bf16_round(a3.z * inv_sum), ds41_bf16_round(a3.w * inv_sum));

        if (lane >= 16u) {
            uint r0 = (lane - 16u) * 2u;
            float2 sc0 = sc_m[r0];
            float2 sc1 = sc_m[r0 + 1u];
            a3 = float4(
                ds41_bf16_round(a3.x * sc0.y + a3.y * sc0.x),
                ds41_bf16_round(-a3.x * sc0.x + a3.y * sc0.y),
                ds41_bf16_round(a3.z * sc1.y + a3.w * sc1.x),
                ds41_bf16_round(-a3.z * sc1.x + a3.w * sc1.y));
        }

        device float4* o4 = reinterpret_cast<device float4*>(
            OFlat + ulong(m) * q_stride + ulong(h) * 512ul);
        o4[lane] = a0;
        o4[32u + lane] = a1;
        o4[64u + lane] = a2;
        o4[96u + lane] = a3;
        return;
    }

    // General fallback for non-512 `head_dim <= 512`.
    threadgroup float o_smem[512];
    device const float* q_h = Q + ulong(m) * q_stride + ulong(h) * ulong(hd);
    float qv[16], av[16];
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        qv[j] = (d < hd) ? q_h[d] : 0.0f;
        av[j] = 0.0f;
    }
    float max_s = -1e30f;
    float sum_exp = 0.0f;
    for (uint pos = lo_pos; pos < p.start_pos; ++pos) {
        device const float* kv = WindowKv + ulong(pos % p.win_size) * ulong(hd);
        float kv_l[16], partial = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uint d = j * 32u + lane;
            float k = (d < hd) ? kv[d] : 0.0f;
            kv_l[j] = k;
            partial = fma(qv[j], k, partial);
        }
        float score = simd_sum(partial) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        for (uint j = 0u; j < 16u; ++j) { av[j] = fma(av[j], alpha, w * kv_l[j]); }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    for (uint k_m = 0u; k_m < new_kv_end; ++k_m) {
        device const float* kv = NewKv + ulong(k_m) * ulong(hd);
        float kv_l[16], partial = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uint d = j * 32u + lane;
            float k = (d < hd) ? kv[d] : 0.0f;
            kv_l[j] = k;
            partial = fma(qv[j], k, partial);
        }
        float score = simd_sum(partial) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        for (uint j = 0u; j < 16u; ++j) { av[j] = fma(av[j], alpha, w * kv_l[j]); }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    uint packed_row = hd >> 1u;
    uint scale_row = (hd + 15u) >> 4u;
    for (uint ci = 0u; ci < p.n_comp; ++ci) {
        int raw_idx = comp_m[ci];
        int slot = raw_idx - p.comp_offset;
        if (slot < 0 || uint(slot) >= p.comp_len) { continue; }
        device const uchar* cp = CompPacked + ulong(slot) * ulong(packed_row);
        device const uchar* cs = CompScales + ulong(slot) * ulong(scale_row);
        float kv_l[16], partial = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uint d = j * 32u + lane;
            float k = 0.0f;
            if (d < hd) {
                float sc = ds41_fp8_e4m3_to_f32(cs[d >> 4u]);
                uchar pb = cp[d >> 1u];
                uint nib = ((d & 1u) == 0u) ? (pb & 0xFu) : ((pb >> 4u) & 0xFu);
                k = ds41_bf16_round(DS41_FP4_LUT[nib] * sc);
            }
            kv_l[j] = k;
            partial = fma(qv[j], k, partial);
        }
        float score = simd_sum(partial) * p.scale;
        float new_max = max(max_s, score);
        float alpha = exp(max_s - new_max);
        float w = exp(score - new_max);
        for (uint j = 0u; j < 16u; ++j) { av[j] = fma(av[j], alpha, w * kv_l[j]); }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    sum_exp += exp(AttnSink[h] - max_s);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        if (d < hd) { o_smem[d] = ds41_bf16_round(av[j] * inv_sum); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rd = p.half_rd * 2u;
    uint tail_start = hd - rd;
    for (uint i = lane; i < p.half_rd; i += 32u) {
        float2 sc = sc_m[i];
        float x0 = o_smem[tail_start + 2u * i];
        float x1 = o_smem[tail_start + 2u * i + 1u];
        o_smem[tail_start + 2u * i] = ds41_bf16_round(x0 * sc.y + x1 * sc.x);
        o_smem[tail_start + 2u * i + 1u] = ds41_bf16_round(-x0 * sc.x + x1 * sc.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o_dst = OFlat + ulong(m) * q_stride + ulong(h) * ulong(hd);
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        if (d < hd) { o_dst[d] = o_smem[d]; }
    }
}

// Fused Batched Router Top-K + Multi-Token GPU Expert Deduplication Planner (`M = 1..8`, `n <= 512`).
// Grid: `(1, 1, 1)`, TG: `(32, 8, 1)` (1 SIMD group per token `m`).
kernel void tv_ds41_v_gate_topk_dedup(
    device const float* RawScores [[buffer(0)]],
    device const float* GateBias [[buffer(1)]],
    device uint* UniqueCount [[buffer(2)]],
    device uint* UniqueExpId [[buffer(3)]],
    device uint* UniqueMask [[buffer(4)]],
    device float* UniqueWeight [[buffer(5)]],
    constant Ds41BatchGateDedupParams& p [[buffer(6)]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint m = tptg.y;
    uint tid = m * 32u + lane;

    threadgroup float scores[8][512];
    threadgroup uint picked[8][16];
    threadgroup float pweights[8][16];
    threadgroup uint exp_map[512];

    for (uint e = tid; e < 512u; e += 256u) {
        exp_map[e] = 0u;
    }

    uint n = min(p.n_experts, 512u);
    uint k = min(p.top_k, min(n, 16u));

    if (m < p.m_tokens) {
        device const float* raw_m = RawScores + ulong(m) * ulong(p.n_experts);
        float local_max = -INFINITY;
        for (uint i = lane; i < n; i += 32u) {
            float v = raw_m[i] * p.inv_temp;
            float sc;
            if (p.scoring_mode == 1u) {
                sc = 1.0f / (1.0f + exp(-v));
            } else {
                float sp = (v > 20.0f) ? v : ((v < -20.0f) ? exp(v) : log(1.0f + exp(v)));
                sc = sqrt(sp);
            }
            scores[m][i] = sc;
            local_max = max(local_max, sc);
        }
        if (p.scoring_mode == 2u) {
            float g_max = simd_max(local_max);
            float l_sum = 0.0f;
            for (uint i = lane; i < n; i += 32u) {
                float e = exp(scores[m][i] - g_max);
                scores[m][i] = e;
                l_sum += e;
            }
            float inv_s = 1.0f / simd_sum(l_sum);
            for (uint i = lane; i < n; i += 32u) {
                scores[m][i] *= inv_s;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float w_sum = 0.0f;
        for (uint r = 0u; r < k; ++r) {
            uint best_i = 0xFFFFFFFFu;
            float best_b = -INFINITY;
            for (uint i = lane; i < n; i += 32u) {
                bool used = false;
                for (uint pi = 0u; pi < r; ++pi) {
                    if (picked[m][pi] == i) {
                        used = true;
                        break;
                    }
                }
                if (used) {
                    continue;
                }
                float bv = scores[m][i] + GateBias[i];
                if (bv > best_b || (bv == best_b && i < best_i)) {
                    best_b = bv;
                    best_i = i;
                }
            }
            float g_max = simd_max(best_b);
            uint cand = (best_b == g_max) ? best_i : 0xFFFFFFFFu;
            uint win_i = simd_min(cand);
            if (lane == 0u) {
                picked[m][r] = win_i;
                float ws = scores[m][win_i];
                pweights[m][r] = ws;
                w_sum += ws;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float denom = (p.norm_topk_prob != 0u && k > 1u) ? (w_sum + 1e-20f) : 1.0f;
            for (uint r = 0u; r < k; ++r) {
                pweights[m][r] = (pweights[m][r] / denom) * p.routed_scaling;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint u_cnt = 0u;
        for (uint bm = 0u; bm < p.m_tokens; ++bm) {
            for (uint r = 0u; r < k; ++r) {
                uint eid = picked[bm][r];
                float wt = pweights[bm][r];
                uint u_idx = exp_map[eid];
                if (u_idx == 0u) {
                    uint u = u_cnt;
                    exp_map[eid] = u + 1u;
                    UniqueExpId[u] = eid;
                    UniqueMask[u] = (1u << bm);
                    for (uint j = 0u; j < 8u; ++j) {
                        UniqueWeight[u * 8u + j] = 0.0f;
                    }
                    UniqueWeight[u * 8u + bm] = wt;
                    u_cnt += 1u;
                } else {
                    uint u = u_idx - 1u;
                    UniqueMask[u] |= (1u << bm);
                    UniqueWeight[u * 8u + bm] = wt;
                }
            }
        }
        UniqueCount[0] = u_cnt;
    }
}

// Masked batched SwiGLU + optional FP8 UE8M0 act_quant: Grid `(ceil(len/32), M, 1)`, TG `(32, 1, 1)`.
kernel void tv_ds41_v_swiglu_actquant_masked(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ds41BatchSwiGluParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    if ((p.token_mask & (1u << m)) == 0u) {
        return;
    }
    uint idx = tgid.x * 32u + lane;
    bool valid = idx < p.len;
    float v = 0.0f;
    if (valid) {
        ulong off = ulong(m) * ulong(p.stride) + ulong(idx);
        float g = Gate[off];
        float u = Up[off];
        if (p.limit > 0.0f) {
            u = clamp(u, -p.limit, p.limit);
            g = min(g, p.limit);
        }
        float silu = g / (1.0f + exp(-g));
        v = ds41_bf16_round(silu * u * p.route_weights[m]);
    }
    float out_v = (p.do_act_quant != 0u) ? ds41_simd32_act_quant_fp8_ue8m0(v, valid) : v;
    if (valid) {
        Out[ulong(m) * ulong(p.stride) + ulong(idx)] = out_v;
    }
}

// Deduplicated batched MoE accumulate (`SharedOut[m]` + all unique experts matching `m`):
// Grid `(ceil(dim/256), M, 1)`, TG `(256, 1, 1)`.
// `ExpertOuts` layout: `[(n_unique + 1) * 8 * dim]` (`slot = n_unique` is shared expert!).
kernel void tv_ds41_v_moe_accum_dedup_bf16(
    device const float* ExpertOuts [[buffer(0)]],
    device const uint* UniqueMasks [[buffer(1)]],
    device float* MoeY [[buffer(2)]],
    constant Ds41BatchMoeAccumParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint m = tgid.y;
    uint d = tgid.x * 256u + tid;
    if (m >= p.m_tokens || d >= p.dim) {
        return;
    }
    ulong slot_stride = 8ul * ulong(p.dim);
    ulong tok_off = ulong(m) * ulong(p.dim) + ulong(d);
    float acc = 0.0f;
    uint bit = 1u << m;
    for (uint u = 0u; u < p.n_unique; ++u) {
        if ((UniqueMasks[u] & bit) != 0u) {
            acc += ExpertOuts[ulong(u) * slot_stride + tok_off];
        }
    }
    float shared_v = ExpertOuts[ulong(p.n_unique) * slot_stride + tok_off];
    MoeY[tok_off] = ds41_bf16_round(acc + shared_v);
}
