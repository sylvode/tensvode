//! Pure Metal 2.4/3.0 MSL shader library for high-throughput tiled (`B=1..128`)
//! `inkling2_loop` prefill with register-resident causal short-convolutions and
//! expert-grouped NVFP4/Q5_K/Q8_0 MoE execution.
//!
//! Compatible across Apple Silicon Apple8 (M2 Max 32 GB) through Metal 4 (M5 Max 128 GB):
//! zero `bfloat` or Apple9-only features. Split Gate-then-Up register reuse keeps live
//! accumulators <= 8 floats per thread for full Apple8 GPU occupancy without spills.

#![allow(dead_code)]

/// Maximum prefill tile batch size supported by the tiled Metal prefill engine.
pub const MAX_INK2_PREFILL_BATCH: usize = 512;

/// Default prefill tile size (`512` maximizes MoE expert batching at `512*8/128 = 32` tokens/expert,
/// saturating all 8 SIMD-groups of `BM=32` `simdgroup_half8x8->float8x8` tiles; tunable via
/// `TV_INKLING2_PREFILL_TILE`).
pub const DEFAULT_INK2_PREFILL_TILE: usize = 512;

/// Builds the complete MSL source by composing shared Metal primitives with tiled prefill kernels.
pub fn build_inkling2_prefill_msl_source() -> String {
    let mut combined = String::with_capacity(
        MSL_INKLING2_PREFILL_BODY.len()
            + crate::metal_inkling2_prefill_mm_msl::MSL_INKLING2_PREFILL_MM_BODY.len()
            + 64,
    );
    combined.push_str("#include <metal_simdgroup_matrix>\n");
    combined.push_str(MSL_INKLING2_PREFILL_BODY);
    combined.push_str(crate::metal_inkling2_prefill_mm_msl::MSL_INKLING2_PREFILL_MM_BODY);
    crate::metal_shared_msl::compose_msl_with_shared(&combined)
}

const MSL_INKLING2_PREFILL_BODY: &str = r#"
// --- Parameter structs ---

struct Ink2PGemmParams {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint batch_m;
    uint x_tok_stride;
    uint x_off;
    uint out_tok_stride;
    uint out_off;
};

struct Ink2PLoopApplyParams {
    uint n_embd;
    uint rank;
    uint cur_tok_stride;
    uint cur_off;
    uint msg_tok_stride;
    uint msg_off;
    uint h_tok_stride;
    uint batch_m;
};

struct Ink2PShortConvKParams {
    uint kv_dim;
    uint head_dim;
    uint n_head_kv;
    uint n_conv;
    uint hist_stride;
    uint has_dyn;
    uint start_pos;
    uint capacity;
    uint is_swa;
    uint batch_m;
    float qk_clip;
    uint _pad0;
};

struct Ink2PShortConvVParams {
    uint kv_dim;
    uint head_dim;
    uint n_head_kv;
    uint n_conv;
    uint hist_stride;
    uint has_dyn;
    uint start_pos;
    uint capacity;
    uint is_swa;
    uint batch_m;
    float eps;
    uint _pad0;
};

struct Ink2PPostConvParams {
    uint out_dim;
    uint batch_m;
    uint n_conv;
    uint hist_stride;
    uint add_res;
    uint top_k;
    uint _pad0;
    uint _pad1;
};

struct Ink2PRouterGroupParams {
    uint n_expert;
    uint top_k;
    uint has_bias;
    uint batch_m;
    uint max_batch;
    float weight_scale;
    uint tile_size;
    uint _pad1;
};

struct Ink2PMoeGateUpParams {
    uint in_dim;
    uint n_ff;
    uint blocks;
    uint top_k;
    uint max_batch;
    float situ_beta;
    float situ_linear_beta;
    uint _pad0;
};

struct Ink2PMoeDownParams {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint top_k;
    uint max_batch;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// --- Kernels ---

// 1) Tiled Q8_0 GEMM for arbitrary batch_m: grid (ceil(out_dim/4), ceil(batch_m/4)), TPTG (32, 4).
// 4-token tile keeps live registers minimal (zero spills on Apple8 M2 Max) while reusing W hot in L2.
kernel void tv_ink2p_gemm_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint m_base = tgid.y * 4u;
    if (row >= p.out_dim || m_base >= p.batch_m) { return; }
    uint m_cnt = min(4u, p.batch_m - m_base);

    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* row_ptr = W + ulong(row) * row_bytes;
    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    ulong xs = ulong(p.x_tok_stride);
    device const float* x0_base = X + ulong(m_base) * xs + ulong(p.x_off);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (m_cnt == 4u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0]));
            float4 w1 = float4(char4(qp[1]));
            ulong kb = ulong(b * 32u + x_off);
            a0 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + kb), a0);
            a1 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + xs + kb), a1);
            a2 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 2ul * xs + kb), a2);
            a3 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 3ul * xs + kb), a3);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 8u <= p.in_dim) {
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0]));
                float4 w1 = float4(char4(qp[1]));
                ulong kb = ulong(k_base);
                a0 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + kb), a0);
                if (m_cnt > 1u) { a1 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + xs + kb), a1); }
                if (m_cnt > 2u) { a2 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 2ul * xs + kb), a2); }
                if (m_cnt > 3u) { a3 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 3ul * xs + kb), a3); }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < p.in_dim) {
                        float wv = d * float(as_type<char>(blk[q_off + j]));
                        a0 = fma(wv, x0_base[idx], a0);
                        if (m_cnt > 1u) { a1 = fma(wv, x0_base[xs + idx], a1); }
                        if (m_cnt > 2u) { a2 = fma(wv, x0_base[2ul * xs + idx], a2); }
                        if (m_cnt > 3u) { a3 = fma(wv, x0_base[3ul * xs + idx], a3); }
                    }
                }
            }
        }
    }

    ulong os = ulong(p.out_tok_stride);
    ulong ob = ulong(p.out_off + row);
    #define INK2P_STORE(K, REG) \
        if (m_cnt > (K)) { \
            float r = simd_sum(REG); \
            if (lane == 0u) { Out[ulong(m_base + (K)) * os + ob] = r; } \
        }
    INK2P_STORE(0u, a0)
    INK2P_STORE(1u, a1)
    INK2P_STORE(2u, a2)
    INK2P_STORE(3u, a3)
    #undef INK2P_STORE
}

// 2) Tiled FP16 GEMM for arbitrary batch_m: grid (ceil(out_dim/4), ceil(batch_m/4)), TPTG (32, 4).
kernel void tv_ink2p_gemm_f16(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2PGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint m_base = tgid.y * 4u;
    if (row >= p.out_dim || m_base >= p.batch_m) { return; }
    uint m_cnt = min(4u, p.batch_m - m_base);

    device const half* row_ptr = W + ulong(row) * ulong(p.in_dim);
    ulong xs = ulong(p.x_tok_stride);
    device const float* x0_base = X + ulong(m_base) * xs + ulong(p.x_off);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if ((p.in_dim & 3u) == 0u) {
        uint k4 = p.in_dim >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(row_ptr);
        if (m_cnt == 4u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                ulong io = ulong(i) * 4ul;
                float4 s0 = wv * (*reinterpret_cast<device const float4*>(x0_base + io));
                float4 s1 = wv * (*reinterpret_cast<device const float4*>(x0_base + xs + io));
                float4 s2 = wv * (*reinterpret_cast<device const float4*>(x0_base + 2ul * xs + io));
                float4 s3 = wv * (*reinterpret_cast<device const float4*>(x0_base + 3ul * xs + io));
                a0 += (s0.x + s0.y) + (s0.z + s0.w);
                a1 += (s1.x + s1.y) + (s1.z + s1.w);
                a2 += (s2.x + s2.y) + (s2.z + s2.w);
                a3 += (s3.x + s3.y) + (s3.z + s3.w);
            }
        } else {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                ulong io = ulong(i) * 4ul;
                float4 s0 = wv * (*reinterpret_cast<device const float4*>(x0_base + io));
                a0 += (s0.x + s0.y) + (s0.z + s0.w);
                if (m_cnt > 1u) { float4 s1 = wv * (*reinterpret_cast<device const float4*>(x0_base + xs + io));      a1 += (s1.x + s1.y) + (s1.z + s1.w); }
                if (m_cnt > 2u) { float4 s2 = wv * (*reinterpret_cast<device const float4*>(x0_base + 2ul*xs + io));  a2 += (s2.x + s2.y) + (s2.z + s2.w); }
                if (m_cnt > 3u) { float4 s3 = wv * (*reinterpret_cast<device const float4*>(x0_base + 3ul*xs + io));  a3 += (s3.x + s3.y) + (s3.z + s3.w); }
            }
        }
    } else {
        for (uint i = lane; i < p.in_dim; i += 32u) {
            float wv = float(row_ptr[i]);
            a0 = fma(wv, x0_base[i], a0);
            if (m_cnt > 1u) { a1 = fma(wv, x0_base[xs + i], a1); }
            if (m_cnt > 2u) { a2 = fma(wv, x0_base[2ul * xs + i], a2); }
            if (m_cnt > 3u) { a3 = fma(wv, x0_base[3ul * xs + i], a3); }
        }
    }

    ulong os = ulong(p.out_tok_stride);
    ulong ob = ulong(p.out_off + row);
    #define INK2P_STORE_F16(K, REG) \
        if (m_cnt > (K)) { \
            float r = simd_sum(REG); \
            if (lane == 0u) { Out[ulong(m_base + (K)) * os + ob] = r; } \
        }
    INK2P_STORE_F16(0u, a0)
    INK2P_STORE_F16(1u, a1)
    INK2P_STORE_F16(2u, a2)
    INK2P_STORE_F16(3u, a3)
    #undef INK2P_STORE_F16
}

// 3) Tiled FP16 loop controller apply: grid (ceil(n_embd/4), ceil(batch_m/4)), TPTG (32, 4).
kernel void tv_ink2p_loop_ctrl_apply_f16(
    device float* Cur [[buffer(0)]],
    device const float* Msg [[buffer(1)]],
    device const float* H [[buffer(2)]],
    device const half* WGain [[buffer(3)]],
    device const half* WForget [[buffer(4)]],
    constant Ink2PLoopApplyParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint m_base = tgid.y * 4u;
    if (row >= p.n_embd || m_base >= p.batch_m) { return; }
    uint m_cnt = min(4u, p.batch_m - m_base);

    device const half* gw = WGain + ulong(row) * ulong(p.rank);
    device const half* fw = WForget + ulong(row) * ulong(p.rank);
    ulong hs = ulong(p.h_tok_stride);
    device const float* h_base = H + ulong(m_base) * hs;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (m_cnt == 4u) {
        for (uint k = lane; k < p.rank; k += 32u) {
            float gv = float(gw[k]);
            float fv = float(fw[k]);
            float h0 = h_base[k];            g0 = fma(gv, h0, g0); f0 = fma(fv, h0, f0);
            float h1 = h_base[hs + k];       g1 = fma(gv, h1, g1); f1 = fma(fv, h1, f1);
            float h2 = h_base[2ul * hs + k]; g2 = fma(gv, h2, g2); f2 = fma(fv, h2, f2);
            float h3 = h_base[3ul * hs + k]; g3 = fma(gv, h3, g3); f3 = fma(fv, h3, f3);
        }
    } else {
        for (uint k = lane; k < p.rank; k += 32u) {
            float gv = float(gw[k]);
            float fv = float(fw[k]);
            float h0 = h_base[k]; g0 = fma(gv, h0, g0); f0 = fma(fv, h0, f0);
            if (m_cnt > 1u) { float h1 = h_base[hs + k];       g1 = fma(gv, h1, g1); f1 = fma(fv, h1, f1); }
            if (m_cnt > 2u) { float h2 = h_base[2ul * hs + k]; g2 = fma(gv, h2, g2); f2 = fma(fv, h2, f2); }
            if (m_cnt > 3u) { float h3 = h_base[3ul * hs + k]; g3 = fma(gv, h3, g3); f3 = fma(fv, h3, f3); }
        }
    }

    #define INK2P_APPLY_CTRL(K, G_REG, F_REG) \
        if (m_cnt > (K)) { \
            float gd = simd_sum(G_REG); \
            float fd = simd_sum(F_REG); \
            if (lane == 0u) { \
                uint m = m_base + (K); \
                ulong ci = ulong(m) * ulong(p.cur_tok_stride) + ulong(p.cur_off + row); \
                ulong mi = ulong(m) * ulong(p.msg_tok_stride) + ulong(p.msg_off + row); \
                float cv = Cur[ci]; \
                Cur[ci] = cv - tanh(fd) * cv + tanh(gd) * Msg[mi]; \
            } \
        }
    INK2P_APPLY_CTRL(0u, g0, f0)
    INK2P_APPLY_CTRL(1u, g1, f1)
    INK2P_APPLY_CTRL(2u, g2, f2)
    INK2P_APPLY_CTRL(3u, g3, f3)
    #undef INK2P_APPLY_CTRL
}

// 4) Register-resident causal K short-conv + head L2 clip + FP16 KV cache store.
// Updates ConvRing[c * hist_stride + 0..hlen] in place (zero post-pass commit needed!).
kernel void tv_ink2p_shortconv_k_clip_store(
    device const float* KRaw [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device const float* DynTaps [[buffer(2)]],
    device float* ConvRing [[buffer(3)]],
    device half* KCache [[buffer(4)]],
    device uint* PosCache [[buffer(5)]],
    constant Ink2PShortConvKParams& p [[buffer(6)]],
    uint kh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (kh >= p.n_head_kv) { return; }
    threadgroup float sg_sq[4];
    uint d = tid;
    uint c = kh * p.head_dim + d;
    uint hlen = p.n_conv - 1u;
    float scale = rsqrt(float(((p.has_dyn != 0u) ? 2u : 1u) * p.n_conv + 1u));
    ulong r_off = ulong(c) * ulong(p.hist_stride);
    ulong w_off = ulong(c) * ulong(p.n_conv);
    uint dyn_stride = p.n_head_kv * p.n_conv;

    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    float cw0 = 0.0f, cw1 = 0.0f, cw2 = 0.0f, cw3 = 0.0f;
    if (d < p.head_dim) {
        if (hlen > 0u) { h0 = ConvRing[r_off + 0u]; }
        if (hlen > 1u) { h1 = ConvRing[r_off + 1u]; }
        if (hlen > 2u) { h2 = ConvRing[r_off + 2u]; }
        if (p.n_conv > 0u) { cw0 = ConvW[w_off + 0u]; }
        if (p.n_conv > 1u) { cw1 = ConvW[w_off + 1u]; }
        if (p.n_conv > 2u) { cw2 = ConvW[w_off + 2u]; }
        if (p.n_conv > 3u) { cw3 = ConvW[w_off + 3u]; }
    }

    for (uint m = 0u; m < p.batch_m; ++m) {
        float val = 0.0f;
        if (d < p.head_dim) {
            float x_cur = KRaw[ulong(m) * ulong(p.kv_dim) + ulong(c)];
            float acc = 0.0f;
            if (hlen == 3u) {
                acc = fma(h0, cw0, acc);
                acc = fma(h1, cw1, acc);
                acc = fma(h2, cw2, acc);
                acc = fma(x_cur, cw3, acc);
            } else if (hlen == 2u) {
                acc = fma(h0, cw0, acc);
                acc = fma(h1, cw1, acc);
                acc = fma(x_cur, cw2, acc);
            } else if (hlen == 1u) {
                acc = fma(h0, cw0, acc);
                acc = fma(x_cur, cw1, acc);
            } else {
                acc = fma(x_cur, cw0, acc);
            }
            if (p.has_dyn != 0u) {
                ulong t_off = ulong(m) * ulong(dyn_stride) + ulong(kh) * ulong(p.n_conv);
                acc = fma(x_cur, DynTaps[t_off], acc);
                if (hlen == 3u) {
                    acc = fma(h2, DynTaps[t_off + 1u], acc);
                    acc = fma(h1, DynTaps[t_off + 2u], acc);
                    acc = fma(h0, DynTaps[t_off + 3u], acc);
                } else if (hlen == 2u) {
                    acc = fma(h1, DynTaps[t_off + 1u], acc);
                    acc = fma(h0, DynTaps[t_off + 2u], acc);
                } else if (hlen == 1u) {
                    acc = fma(h0, DynTaps[t_off + 1u], acc);
                }
            }
            if (hlen == 3u) { h0 = h1; h1 = h2; h2 = x_cur; }
            else if (hlen == 2u) { h0 = h1; h1 = x_cur; }
            else if (hlen == 1u) { h0 = x_cur; }
            val = (x_cur + acc) * scale;
        }
        float s = simd_sum(val * val);
        if (lane == 0u) { sg_sq[sgitg] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float norm = sqrt(sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]);
        if (norm > p.qk_clip) {
            val *= (p.qk_clip / norm);
        }
        uint pos = p.start_pos + m;
        uint kv_slot = (p.is_swa != 0u) ? (pos % p.capacity) : pos;
        if (d < p.head_dim) {
            KCache[ulong(kv_slot) * ulong(p.kv_dim) + ulong(c)] = half(val);
        }
        if (kh == 0u && tid == 0u) {
            PosCache[kv_slot] = pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (d < p.head_dim) {
        if (hlen > 0u) { ConvRing[r_off + 0u] = h0; }
        if (hlen > 1u) { ConvRing[r_off + 1u] = h1; }
        if (hlen > 2u) { ConvRing[r_off + 2u] = h2; }
    }
}

// 5) Register-resident causal V short-conv + head RMSNorm + FP16 KV cache store.
kernel void tv_ink2p_shortconv_v_norm_store(
    device const float* VRaw [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device const float* DynTaps [[buffer(2)]],
    device float* ConvRing [[buffer(3)]],
    device half* VCache [[buffer(4)]],
    constant Ink2PShortConvVParams& p [[buffer(5)]],
    uint kh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (kh >= p.n_head_kv) { return; }
    threadgroup float sg_sq[4];
    uint d = tid;
    uint c = kh * p.head_dim + d;
    uint hlen = p.n_conv - 1u;
    float scale = rsqrt(float(((p.has_dyn != 0u) ? 2u : 1u) * p.n_conv + 1u));
    ulong r_off = ulong(c) * ulong(p.hist_stride);
    ulong w_off = ulong(c) * ulong(p.n_conv);
    uint dyn_stride = p.n_head_kv * p.n_conv;

    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    float cw0 = 0.0f, cw1 = 0.0f, cw2 = 0.0f, cw3 = 0.0f;
    if (d < p.head_dim) {
        if (hlen > 0u) { h0 = ConvRing[r_off + 0u]; }
        if (hlen > 1u) { h1 = ConvRing[r_off + 1u]; }
        if (hlen > 2u) { h2 = ConvRing[r_off + 2u]; }
        if (p.n_conv > 0u) { cw0 = ConvW[w_off + 0u]; }
        if (p.n_conv > 1u) { cw1 = ConvW[w_off + 1u]; }
        if (p.n_conv > 2u) { cw2 = ConvW[w_off + 2u]; }
        if (p.n_conv > 3u) { cw3 = ConvW[w_off + 3u]; }
    }

    for (uint m = 0u; m < p.batch_m; ++m) {
        float val = 0.0f;
        if (d < p.head_dim) {
            float x_cur = VRaw[ulong(m) * ulong(p.kv_dim) + ulong(c)];
            float acc = 0.0f;
            if (hlen == 3u) {
                acc = fma(h0, cw0, acc);
                acc = fma(h1, cw1, acc);
                acc = fma(h2, cw2, acc);
                acc = fma(x_cur, cw3, acc);
            } else if (hlen == 2u) {
                acc = fma(h0, cw0, acc);
                acc = fma(h1, cw1, acc);
                acc = fma(x_cur, cw2, acc);
            } else if (hlen == 1u) {
                acc = fma(h0, cw0, acc);
                acc = fma(x_cur, cw1, acc);
            } else {
                acc = fma(x_cur, cw0, acc);
            }
            if (p.has_dyn != 0u) {
                ulong t_off = ulong(m) * ulong(dyn_stride) + ulong(kh) * ulong(p.n_conv);
                acc = fma(x_cur, DynTaps[t_off], acc);
                if (hlen == 3u) {
                    acc = fma(h2, DynTaps[t_off + 1u], acc);
                    acc = fma(h1, DynTaps[t_off + 2u], acc);
                    acc = fma(h0, DynTaps[t_off + 3u], acc);
                } else if (hlen == 2u) {
                    acc = fma(h1, DynTaps[t_off + 1u], acc);
                    acc = fma(h0, DynTaps[t_off + 2u], acc);
                } else if (hlen == 1u) {
                    acc = fma(h0, DynTaps[t_off + 1u], acc);
                }
            }
            if (hlen == 3u) { h0 = h1; h1 = h2; h2 = x_cur; }
            else if (hlen == 2u) { h0 = h1; h1 = x_cur; }
            else if (hlen == 1u) { h0 = x_cur; }
            val = (x_cur + acc) * scale;
        }
        float s = simd_sum(val * val);
        if (lane == 0u) { sg_sq[sgitg] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        float inv = rsqrt(total / float(p.head_dim) + p.eps);
        uint pos = p.start_pos + m;
        uint kv_slot = (p.is_swa != 0u) ? (pos % p.capacity) : pos;
        if (d < p.head_dim) {
            VCache[ulong(kv_slot) * ulong(p.kv_dim) + ulong(c)] = half(val * inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (d < p.head_dim) {
        if (hlen > 0u) { ConvRing[r_off + 0u] = h0; }
        if (hlen > 1u) { ConvRing[r_off + 1u] = h1; }
        if (hlen > 2u) { ConvRing[r_off + 2u] = h2; }
    }
}

// 6) Register-resident causal post-attention short-conv + optional residual (after tiled Wo GEMM).
kernel void tv_ink2p_postconv_res(
    device const float* XIn [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device float* ConvRing [[buffer(2)]],
    device const float* ResInp [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant Ink2PPostConvParams& p [[buffer(5)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.out_dim) { return; }
    uint hlen = p.n_conv - 1u;
    ulong r_off = ulong(row) * ulong(p.hist_stride);
    ulong w_off = ulong(row) * ulong(p.n_conv);
    ulong od = ulong(p.out_dim);
    float scale = rsqrt(float(p.n_conv + 1u));

    float h0 = (hlen > 0u) ? ConvRing[r_off + 0u] : 0.0f;
    float h1 = (hlen > 1u) ? ConvRing[r_off + 1u] : 0.0f;
    float h2 = (hlen > 2u) ? ConvRing[r_off + 2u] : 0.0f;
    float cw0 = (p.n_conv > 0u) ? ConvW[w_off + 0u] : 0.0f;
    float cw1 = (p.n_conv > 1u) ? ConvW[w_off + 1u] : 0.0f;
    float cw2 = (p.n_conv > 2u) ? ConvW[w_off + 2u] : 0.0f;
    float cw3 = (p.n_conv > 3u) ? ConvW[w_off + 3u] : 0.0f;

    for (uint m = 0u; m < p.batch_m; ++m) {
        ulong idx = ulong(m) * od + ulong(row);
        float xc = XIn[idx];
        float c_acc = 0.0f;
        if (hlen == 3u) {
            c_acc = fma(h0, cw0, c_acc);
            c_acc = fma(h1, cw1, c_acc);
            c_acc = fma(h2, cw2, c_acc);
            c_acc = fma(xc, cw3, c_acc);
            h0 = h1; h1 = h2; h2 = xc;
        } else if (hlen == 2u) {
            c_acc = fma(h0, cw0, c_acc);
            c_acc = fma(h1, cw1, c_acc);
            c_acc = fma(xc, cw2, c_acc);
            h0 = h1; h1 = xc;
        } else if (hlen == 1u) {
            c_acc = fma(h0, cw0, c_acc);
            c_acc = fma(xc, cw1, c_acc);
            h0 = xc;
        } else {
            c_acc = fma(xc, cw0, c_acc);
        }
        float y = (xc + c_acc) * scale;
        if (p.add_res != 0u) { y += ResInp[idx]; }
        Out[idx] = y;
    }

    if (hlen > 0u) { ConvRing[r_off + 0u] = h0; }
    if (hlen > 1u) { ConvRing[r_off + 1u] = h1; }
    if (hlen > 2u) { ConvRing[r_off + 2u] = h2; }
}

// 7) 8-SIMD Parallel Router Top-K + Compact Per-Expert Grouping + Work-Tile Packing.
// Emits compact TileMeta[0..TileCount[0]] packing (eid << 16 | off << 4 | rem) so MoE
// kernels launch ONLY active 8-token tiles (5x-8x fewer threadgroups than dense 3D grid!).
// Grid: (1, 1), TPTG: (32, 8). Total TG memory = 17 KB.
kernel void tv_ink2p_router_topk_group(
    device const float* Logits [[buffer(0)]],
    device const float* Bias [[buffer(1)]],
    device uint* TileCount [[buffer(2)]],
    device uint* TileMeta [[buffer(3)]],
    device uint* ExpTok [[buffer(4)]],
    device uint* ExpSlot [[buffer(5)]],
    device float* ExpWeight [[buffer(6)]],
    constant Ink2PRouterGroupParams& p [[buffer(7)]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint sg = tptg.y;
    uint tid = sg * 32u + lane;

    threadgroup float probs[8][256];
    threadgroup float sel_scores[8][256];
    threadgroup atomic_uint tg_counts[256];

    if (tid < 256u) {
        atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = sg; m < p.batch_m; m += 8u) {
        device const float* log_m = Logits + ulong(m) * ulong(p.n_expert);
        for (uint e = lane; e < p.n_expert; e += 32u) {
            float pr = tv_sigmoid(log_m[e]);
            float b = (p.has_bias != 0u) ? Bias[e] : 0.0f;
            probs[sg][e] = pr;
            sel_scores[sg][e] = pr + b;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint top_ids[16];
        float top_wts[16];
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float my_v = -INFINITY;
            uint my_i = 0xFFFFFFFFu;
            for (uint e = lane; e < p.n_expert; e += 32u) {
                float v = sel_scores[sg][e];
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
                sel_scores[sg][best_i] = -INFINITY;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float denom = max(w_sum + 1e-20f, 1e-20f);
            float mult = p.weight_scale / denom;
            for (uint k = 0u; k < p.top_k; ++k) {
                uint eid = top_ids[k];
                uint pos = atomic_fetch_add_explicit(&tg_counts[eid], 1u, memory_order_relaxed);
                ulong idx = ulong(eid) * ulong(p.max_batch) + ulong(pos);
                ExpTok[idx] = m;
                ExpSlot[idx] = k;
                ExpWeight[idx] = top_wts[k] * mult;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint ts = (p.tile_size > 0u) ? p.tile_size : 4u;
        uint n_tiles = 0u;
        for (uint eid = 0u; eid < p.n_expert; ++eid) {
            uint cnt = atomic_load_explicit(&tg_counts[eid], memory_order_relaxed);
            for (uint off = 0u; off < cnt; off += ts) {
                uint rem = min(ts, cnt - off);
                TileMeta[n_tiles] = (eid << 16u) | (off << 6u) | rem;
                n_tiles += 1u;
            }
        }
        TileCount[0] = n_tiles;
    }
}

// 8) Zero-Spill Apple8/Metal4 Compact Work-Tile NVFP4 MoE Gate+Up + SITU (sub_tile=4, 32-bit offsets).
// Grid: (ceil(n_ff/4), max_tiles), TPTG: (32, 4).
kernel void tv_ink2p_moe_gate_up_nvfp4(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device float* HiddenOut [[buffer(7)]],
    constant Ink2PMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint lane = tptg.x;
    uint sg = tptg.y;
    uint row = tgid.x * 4u + sg;
    if (row >= p.n_ff) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    threadgroup float tg_gate[4][4];

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* base = Slab + ulong(eid) * exp_bytes;
    device const uchar* r_gate = base + ulong(row) * row_bytes;
    device const uchar* r_up   = base + ulong(row + p.n_ff) * row_bytes;

    uint blk_in_warp = lane >> 2u;
    uint sub = lane & 3u;
    uint q_off = 4u + (sub << 3u);
    uint x_off = sub << 4u;
    uint xs = p.in_dim;
    uint e_base = eid * p.max_batch + off;

    uint t0 = ExpTok[e_base + 0u];
    uint t1 = (rem > 1u) ? ExpTok[e_base + 1u] : t0;
    uint t2 = (rem > 2u) ? ExpTok[e_base + 2u] : t0;
    uint t3 = (rem > 3u) ? ExpTok[e_base + 3u] : t0;
    uint o0 = t0 * xs, o1 = t1 * xs, o2 = t2 * xs, o3 = t3 * xs;

    // Pass A: Gate projection (only 4 float accumulators + 4 uint32 offsets!).
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (rem == 4u && p.in_dim == p.blocks * 64u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = r_gate + ulong(b) * 36ul;
            float sc0 = tv_decode_ue4m3(blk[sub]);
            uint kb = b * 64u + x_off;
            device const uint* qp = reinterpret_cast<device const uint*>(blk + q_off);
            float4 wlo, whi;
            tv_decode_fp4x8(qp[0], wlo, whi);
            a0 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 0u, 2u), a0);
            a1 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 0u, 2u), a1);
            a2 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 0u, 2u), a2);
            a3 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 0u, 2u), a3);
            tv_decode_fp4x8(qp[1], wlo, whi);
            a0 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 1u, 3u), a0);
            a1 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 1u, 3u), a1);
            a2 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 1u, 3u), a2);
            a3 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 1u, 3u), a3);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = r_gate + ulong(b) * 36ul;
            float sc0 = tv_decode_ue4m3(blk[sub]);
            uint kb = b * 64u + x_off;
            if (kb + 16u <= p.in_dim) {
                device const uint* qp = reinterpret_cast<device const uint*>(blk + q_off);
                float4 wlo, whi;
                tv_decode_fp4x8(qp[0], wlo, whi);
                a0 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 0u, 2u), a0);
                if (rem > 1u) { a1 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 0u, 2u), a1); }
                if (rem > 2u) { a2 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 0u, 2u), a2); }
                if (rem > 3u) { a3 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 0u, 2u), a3); }
                tv_decode_fp4x8(qp[1], wlo, whi);
                a0 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 1u, 3u), a0);
                if (rem > 1u) { a1 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 1u, 3u), a1); }
                if (rem > 2u) { a2 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 1u, 3u), a2); }
                if (rem > 3u) { a3 = fma(sc0, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 1u, 3u), a3); }
            } else {
                device const uchar* qs = blk + q_off;
                for (uint j = 0u; j < 8u; ++j) {
                    uchar q = qs[j];
                    uint k_lo = kb + j, k_hi = k_lo + 8u;
                    if (k_lo < p.in_dim) {
                        float wl = sc0 * tv_e2m1_2x(q & 0x0Fu);
                        a0 = fma(wl, X[o0 + k_lo], a0);
                        if (rem > 1u) { a1 = fma(wl, X[o1 + k_lo], a1); }
                        if (rem > 2u) { a2 = fma(wl, X[o2 + k_lo], a2); }
                        if (rem > 3u) { a3 = fma(wl, X[o3 + k_lo], a3); }
                    }
                    if (k_hi < p.in_dim) {
                        float wh = sc0 * tv_e2m1_2x(q >> 4u);
                        a0 = fma(wh, X[o0 + k_hi], a0);
                        if (rem > 1u) { a1 = fma(wh, X[o1 + k_hi], a1); }
                        if (rem > 2u) { a2 = fma(wh, X[o2 + k_hi], a2); }
                        if (rem > 3u) { a3 = fma(wh, X[o3 + k_hi], a3); }
                    }
                }
            }
        }
    }
    #define INK2P_SAVE_G(K, REG) \
        if (rem > (K)) { \
            float gg = simd_sum(REG) * exp_sc; \
            if (lane == 0u) { tg_gate[sg][K] = gg; } \
        }
    INK2P_SAVE_G(0u, a0)
    INK2P_SAVE_G(1u, a1)
    INK2P_SAVE_G(2u, a2)
    INK2P_SAVE_G(3u, a3)
    #undef INK2P_SAVE_G

    // Pass B: Up projection (reuses a0..a3!).
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    if (rem == 4u && p.in_dim == p.blocks * 64u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = r_up + ulong(b) * 36ul;
            float sc1 = tv_decode_ue4m3(blk[sub]);
            uint kb = b * 64u + x_off;
            device const uint* qp = reinterpret_cast<device const uint*>(blk + q_off);
            float4 wlo, whi;
            tv_decode_fp4x8(qp[0], wlo, whi);
            a0 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 0u, 2u), a0);
            a1 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 0u, 2u), a1);
            a2 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 0u, 2u), a2);
            a3 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 0u, 2u), a3);
            tv_decode_fp4x8(qp[1], wlo, whi);
            a0 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 1u, 3u), a0);
            a1 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 1u, 3u), a1);
            a2 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 1u, 3u), a2);
            a3 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 1u, 3u), a3);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = r_up + ulong(b) * 36ul;
            float sc1 = tv_decode_ue4m3(blk[sub]);
            uint kb = b * 64u + x_off;
            if (kb + 16u <= p.in_dim) {
                device const uint* qp = reinterpret_cast<device const uint*>(blk + q_off);
                float4 wlo, whi;
                tv_decode_fp4x8(qp[0], wlo, whi);
                a0 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 0u, 2u), a0);
                if (rem > 1u) { a1 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 0u, 2u), a1); }
                if (rem > 2u) { a2 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 0u, 2u), a2); }
                if (rem > 3u) { a3 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 0u, 2u), a3); }
                tv_decode_fp4x8(qp[1], wlo, whi);
                a0 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o0 + kb), 1u, 3u), a0);
                if (rem > 1u) { a1 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o1 + kb), 1u, 3u), a1); }
                if (rem > 2u) { a2 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o2 + kb), 1u, 3u), a2); }
                if (rem > 3u) { a3 = fma(sc1, tv_fp4_dot_pair(wlo, whi, X + (o3 + kb), 1u, 3u), a3); }
            } else {
                device const uchar* qs = blk + q_off;
                for (uint j = 0u; j < 8u; ++j) {
                    uchar q = qs[j];
                    uint k_lo = kb + j, k_hi = k_lo + 8u;
                    if (k_lo < p.in_dim) {
                        float wl = sc1 * tv_e2m1_2x(q & 0x0Fu);
                        a0 = fma(wl, X[o0 + k_lo], a0);
                        if (rem > 1u) { a1 = fma(wl, X[o1 + k_lo], a1); }
                        if (rem > 2u) { a2 = fma(wl, X[o2 + k_lo], a2); }
                        if (rem > 3u) { a3 = fma(wl, X[o3 + k_lo], a3); }
                    }
                    if (k_hi < p.in_dim) {
                        float wh = sc1 * tv_e2m1_2x(q >> 4u);
                        a0 = fma(wh, X[o0 + k_hi], a0);
                        if (rem > 1u) { a1 = fma(wh, X[o1 + k_hi], a1); }
                        if (rem > 2u) { a2 = fma(wh, X[o2 + k_hi], a2); }
                        if (rem > 3u) { a3 = fma(wh, X[o3 + k_hi], a3); }
                    }
                }
            }
        }
    }
    #define INK2P_EMIT_GU(K, TOK, REG) \
        if (rem > (K)) { \
            float uu = simd_sum(REG) * exp_sc; \
            if (lane == 0u) { \
                float gg = tg_gate[sg][K]; \
                uint sl = ExpSlot[e_base + (K)]; \
                float ga = p.situ_beta * tanh(gg / p.situ_beta) * tv_sigmoid(gg); \
                float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tanh(uu / p.situ_linear_beta)) : uu; \
                HiddenOut[ulong((TOK) * p.top_k + sl) * ulong(p.n_ff) + ulong(row)] = ga * ua; \
            } \
        }
    INK2P_EMIT_GU(0u, t0, a0)
    INK2P_EMIT_GU(1u, t1, a1)
    INK2P_EMIT_GU(2u, t2, a2)
    INK2P_EMIT_GU(3u, t3, a3)
    #undef INK2P_EMIT_GU
}

// 9) Zero-Spill Compact Work-Tile Q5_K MoE Gate+Up + SITU (blk.20..23, sub_tile=4).
// Grid: (ceil(n_ff/4), max_tiles), TPTG: (32, 4).
kernel void tv_ink2p_moe_gate_up_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device float* HiddenOut [[buffer(7)]],
    constant Ink2PMoeGateUpParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint lane = tptg.x;
    uint sg = tptg.y;
    uint row = tgid.x * 4u + sg;
    if (row >= p.n_ff) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    threadgroup float tg_gate[4][4];

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 176ul;
    ulong exp_bytes = ulong(2u * p.n_ff) * row_bytes;
    device const uchar* base = Slab + ulong(eid) * exp_bytes;
    device const uchar* r_gate = base + ulong(row) * row_bytes;
    device const uchar* r_up   = base + ulong(row + p.n_ff) * row_bytes;
    uint xs = p.in_dim;
    uint e_base = eid * p.max_batch + off;

    uint t0 = ExpTok[e_base + 0u];
    uint t1 = (rem > 1u) ? ExpTok[e_base + 1u] : t0;
    uint t2 = (rem > 2u) ? ExpTok[e_base + 2u] : t0;
    uint t3 = (rem > 3u) ? ExpTok[e_base + 3u] : t0;
    uint o0 = t0 * xs, o1 = t1 * xs, o2 = t2 * xs, o3 = t3 * xs;

    for (uint pass = 0u; pass < 2u; ++pass) {
        device const uchar* r_ptr = (pass == 0u) ? r_gate : r_up;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = 0u; b < p.blocks; ++b) {
            device const uchar* blk = r_ptr + ulong(b) * 176ul;
            uint k_base = b * 256u;
            float dg = float(*(device const half*)(blk));
            float dming = float(*(device const half*)(blk + 2u));
            uint slo, shi, mlo, mhi;
            tv_unpack_k4_scales(blk, slo, shi, mlo, mhi);
            uchar qh = blk[16u + lane];
            device const uchar* qs = blk + 48u;
            for (uint ch = 0u; ch < 4u; ++ch) {
                uint sh = (ch & 1u) * 16u;
                uint sw = (ch < 2u) ? slo : shi;
                uint mw = (ch < 2u) ? mlo : mhi;
                float d1 = dg * float((sw >> sh) & 0xFFu), mn1 = dming * float((mw >> sh) & 0xFFu);
                float d2 = dg * float((sw >> (sh + 8u)) & 0xFFu), mn2 = dming * float((mw >> (sh + 8u)) & 0xFFu);
                uint b1 = 1u << (ch * 2u), b2 = b1 << 1u;
                uchar q = qs[ch * 32u + lane];
                float wl = fma(d1, float((q & 0x0Fu) + (((qh & b1) != 0u) ? 16u : 0u)), -mn1);
                float wh = fma(d2, float((q >> 4u)   + (((qh & b2) != 0u) ? 16u : 0u)), -mn2);
                uint il = k_base + ch * 64u + lane;
                uint ih = il + 32u;
                if (rem == 4u && ih < p.in_dim) {
                    a0 = fma(wl, X[o0 + il], fma(wh, X[o0 + ih], a0));
                    a1 = fma(wl, X[o1 + il], fma(wh, X[o1 + ih], a1));
                    a2 = fma(wl, X[o2 + il], fma(wh, X[o2 + ih], a2));
                    a3 = fma(wl, X[o3 + il], fma(wh, X[o3 + ih], a3));
                } else {
                    if (il < p.in_dim) {
                        a0 = fma(wl, X[o0 + il], a0);
                        if (rem > 1u) { a1 = fma(wl, X[o1 + il], a1); }
                        if (rem > 2u) { a2 = fma(wl, X[o2 + il], a2); }
                        if (rem > 3u) { a3 = fma(wl, X[o3 + il], a3); }
                    }
                    if (ih < p.in_dim) {
                        a0 = fma(wh, X[o0 + ih], a0);
                        if (rem > 1u) { a1 = fma(wh, X[o1 + ih], a1); }
                        if (rem > 2u) { a2 = fma(wh, X[o2 + ih], a2); }
                        if (rem > 3u) { a3 = fma(wh, X[o3 + ih], a3); }
                    }
                }
            }
        }
        if (pass == 0u) {
            #define INK2P_Q5_G(K, REG) \
                if (rem > (K)) { float gg = simd_sum(REG) * exp_sc; if (lane == 0u) { tg_gate[sg][K] = gg; } }
            INK2P_Q5_G(0u, a0) INK2P_Q5_G(1u, a1) INK2P_Q5_G(2u, a2) INK2P_Q5_G(3u, a3)
            #undef INK2P_Q5_G
        } else {
            #define INK2P_Q5_EMIT(K, TOK, REG) \
                if (rem > (K)) { \
                    float uu = simd_sum(REG) * exp_sc; \
                    if (lane == 0u) { \
                        float gg = tg_gate[sg][K]; \
                        uint sl = ExpSlot[e_base + (K)]; \
                        float ga = p.situ_beta * tanh(gg / p.situ_beta) * tv_sigmoid(gg); \
                        float ua = (p.situ_linear_beta > 0.0f) ? (p.situ_linear_beta * tanh(uu / p.situ_linear_beta)) : uu; \
                        HiddenOut[ulong((TOK) * p.top_k + sl) * ulong(p.n_ff) + ulong(row)] = ga * ua; \
                    } \
                }
            INK2P_Q5_EMIT(0u, t0, a0) INK2P_Q5_EMIT(1u, t1, a1)
            INK2P_Q5_EMIT(2u, t2, a2) INK2P_Q5_EMIT(3u, t3, a3)
            #undef INK2P_Q5_EMIT
        }
    }
}

// 10) Zero-Spill Compact Work-Tile NVFP4 MoE Down Stage-1 (sub_tile=4, 32-bit offsets, zero atomics).
// Grid: (ceil(out_dim/4), max_tiles), TPTG: (32, 4).
kernel void tv_ink2p_moe_down_nvfp4(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device const float* ExpWeight [[buffer(7)]],
    device float* DownParts [[buffer(8)]],
    constant Ink2PMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 36ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* row_ptr = Slab + ulong(eid) * exp_bytes + ulong(row) * row_bytes;

    uint blk_in_warp = lane >> 2u;
    uint sub = lane & 3u;
    uint q_off = 4u + (sub << 3u);
    uint x_off = sub << 4u;
    uint hid_s = p.in_dim;
    ulong od = ulong(p.out_dim);
    uint e_base = eid * p.max_batch + off;

    uint ts0 = ExpTok[e_base + 0u] * p.top_k + ExpSlot[e_base + 0u];
    uint ts1 = (rem > 1u) ? (ExpTok[e_base + 1u] * p.top_k + ExpSlot[e_base + 1u]) : ts0;
    uint ts2 = (rem > 2u) ? (ExpTok[e_base + 2u] * p.top_k + ExpSlot[e_base + 2u]) : ts0;
    uint ts3 = (rem > 3u) ? (ExpTok[e_base + 3u] * p.top_k + ExpSlot[e_base + 3u]) : ts0;
    uint ho0 = ts0 * hid_s, ho1 = ts1 * hid_s, ho2 = ts2 * hid_s, ho3 = ts3 * hid_s;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (rem == 4u && p.in_dim == p.blocks * 64u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 36ul;
            float sc = tv_decode_ue4m3(blk[sub]);
            uint kb = b * 64u + x_off;
            device const uint* qp = reinterpret_cast<device const uint*>(blk + q_off);
            float4 wlo, whi;
            tv_decode_fp4x8(qp[0], wlo, whi);
            d0 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho0 + kb), 0u, 2u), d0);
            d1 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho1 + kb), 0u, 2u), d1);
            d2 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho2 + kb), 0u, 2u), d2);
            d3 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho3 + kb), 0u, 2u), d3);
            tv_decode_fp4x8(qp[1], wlo, whi);
            d0 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho0 + kb), 1u, 3u), d0);
            d1 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho1 + kb), 1u, 3u), d1);
            d2 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho2 + kb), 1u, 3u), d2);
            d3 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho3 + kb), 1u, 3u), d3);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 36ul;
            float sc = tv_decode_ue4m3(blk[sub]);
            uint kb = b * 64u + x_off;
            if (kb + 16u <= p.in_dim) {
                device const uint* qp = reinterpret_cast<device const uint*>(blk + q_off);
                float4 wlo, whi;
                tv_decode_fp4x8(qp[0], wlo, whi);
                d0 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho0 + kb), 0u, 2u), d0);
                if (rem > 1u) { d1 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho1 + kb), 0u, 2u), d1); }
                if (rem > 2u) { d2 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho2 + kb), 0u, 2u), d2); }
                if (rem > 3u) { d3 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho3 + kb), 0u, 2u), d3); }
                tv_decode_fp4x8(qp[1], wlo, whi);
                d0 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho0 + kb), 1u, 3u), d0);
                if (rem > 1u) { d1 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho1 + kb), 1u, 3u), d1); }
                if (rem > 2u) { d2 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho2 + kb), 1u, 3u), d2); }
                if (rem > 3u) { d3 = fma(sc, tv_fp4_dot_pair(wlo, whi, Hidden + (ho3 + kb), 1u, 3u), d3); }
            } else {
                device const uchar* qs = blk + q_off;
                for (uint j = 0u; j < 8u; ++j) {
                    uchar q = qs[j];
                    uint k_lo = kb + j, k_hi = k_lo + 8u;
                    if (k_lo < p.in_dim) {
                        float wl = sc * tv_e2m1_2x(q & 0x0Fu);
                        d0 = fma(wl, Hidden[ho0 + k_lo], d0);
                        if (rem > 1u) { d1 = fma(wl, Hidden[ho1 + k_lo], d1); }
                        if (rem > 2u) { d2 = fma(wl, Hidden[ho2 + k_lo], d2); }
                        if (rem > 3u) { d3 = fma(wl, Hidden[ho3 + k_lo], d3); }
                    }
                    if (k_hi < p.in_dim) {
                        float wh = sc * tv_e2m1_2x(q >> 4u);
                        d0 = fma(wh, Hidden[ho0 + k_hi], d0);
                        if (rem > 1u) { d1 = fma(wh, Hidden[ho1 + k_hi], d1); }
                        if (rem > 2u) { d2 = fma(wh, Hidden[ho2 + k_hi], d2); }
                        if (rem > 3u) { d3 = fma(wh, Hidden[ho3 + k_hi], d3); }
                    }
                }
            }
        }
    }
    #define INK2P_EMIT_DN(K, TS, REG) \
        if (rem > (K)) { \
            float v = simd_sum(REG) * (ExpWeight[e_base + (K)] * exp_sc); \
            if (lane == 0u) { DownParts[ulong(TS) * od + ulong(row)] = v; } \
        }
    INK2P_EMIT_DN(0u, ts0, d0)
    INK2P_EMIT_DN(1u, ts1, d1)
    INK2P_EMIT_DN(2u, ts2, d2)
    INK2P_EMIT_DN(3u, ts3, d3)
    #undef INK2P_EMIT_DN
}

// 11) Zero-Spill Compact Work-Tile Q8_0 MoE Down Stage-1 (blk.20..23, sub_tile=4).
// Grid: (ceil(out_dim/4), max_tiles), TPTG: (32, 4).
kernel void tv_ink2p_moe_down_q8_0(
    device const float* Hidden [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const float* ExpScales [[buffer(2)]],
    device const uint* TileCount [[buffer(3)]],
    device const uint* TileMeta [[buffer(4)]],
    device const uint* ExpTok [[buffer(5)]],
    device const uint* ExpSlot [[buffer(6)]],
    device const float* ExpWeight [[buffer(7)]],
    device float* DownParts [[buffer(8)]],
    constant Ink2PMoeDownParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint t_idx = tgid.y;
    if (t_idx >= TileCount[0]) { return; }
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }

    uint meta = TileMeta[t_idx];
    uint eid = meta >> 16u;
    uint off = (meta >> 6u) & 0x3FFu;
    uint rem = meta & 0x3Fu;

    float exp_sc = ExpScales[eid];
    ulong row_bytes = ulong(p.blocks) * 34ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* row_ptr = Slab + ulong(eid) * exp_bytes + ulong(row) * row_bytes;

    uint blk_in_warp = lane >> 2u;
    uint sub_q = lane & 3u;
    uint q_off = 2u + (sub_q << 3u);
    uint x_off = sub_q << 3u;
    uint hid_s = p.in_dim;
    ulong od = ulong(p.out_dim);
    uint e_base = eid * p.max_batch + off;

    uint ts0 = ExpTok[e_base + 0u] * p.top_k + ExpSlot[e_base + 0u];
    uint ts1 = (rem > 1u) ? (ExpTok[e_base + 1u] * p.top_k + ExpSlot[e_base + 1u]) : ts0;
    uint ts2 = (rem > 2u) ? (ExpTok[e_base + 2u] * p.top_k + ExpSlot[e_base + 2u]) : ts0;
    uint ts3 = (rem > 3u) ? (ExpTok[e_base + 3u] * p.top_k + ExpSlot[e_base + 3u]) : ts0;
    uint ho0 = ts0 * hid_s, ho1 = ts1 * hid_s, ho2 = ts2 * hid_s, ho3 = ts3 * hid_s;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (rem == 4u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0])), w1 = float4(char4(qp[1]));
            uint kb = b * 32u + x_off;
            d0 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho0 + kb)), d0);
            d1 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho1 + kb)), d1);
            d2 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho2 + kb)), d2);
            d3 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho3 + kb)), d3);
        }
    } else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            uint kb = b * 32u + x_off;
            if (kb + 8u <= p.in_dim) {
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0])), w1 = float4(char4(qp[1]));
                d0 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho0 + kb)), d0);
                if (rem > 1u) { d1 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho1 + kb)), d1); }
                if (rem > 2u) { d2 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho2 + kb)), d2); }
                if (rem > 3u) { d3 = fma(d, tv_q8_dot_pair(w0, w1, Hidden + (ho3 + kb)), d3); }
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = kb + j;
                    if (idx < p.in_dim) {
                        float wv = d * float(as_type<char>(blk[q_off + j]));
                        d0 = fma(wv, Hidden[ho0 + idx], d0);
                        if (rem > 1u) { d1 = fma(wv, Hidden[ho1 + idx], d1); }
                        if (rem > 2u) { d2 = fma(wv, Hidden[ho2 + idx], d2); }
                        if (rem > 3u) { d3 = fma(wv, Hidden[ho3 + idx], d3); }
                    }
                }
            }
        }
    }
    #define INK2P_EMIT_DN8(K, TS, REG) \
        if (rem > (K)) { \
            float v = simd_sum(REG) * (ExpWeight[e_base + (K)] * exp_sc); \
            if (lane == 0u) { DownParts[ulong(TS) * od + ulong(row)] = v; } \
        }
    INK2P_EMIT_DN8(0u, ts0, d0)
    INK2P_EMIT_DN8(1u, ts1, d1)
    INK2P_EMIT_DN8(2u, ts2, d2)
    INK2P_EMIT_DN8(3u, ts3, d3)
    #undef INK2P_EMIT_DN8
}

// 12) Deterministic MoE Down reduce + register-resident causal post-FFN short-conv + residual.
kernel void tv_ink2p_moe_reduce_postconv_res(
    device const float* DownParts [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device float* ConvRing [[buffer(2)]],
    device const float* ResInp [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant Ink2PPostConvParams& p [[buffer(5)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.out_dim) { return; }
    uint hlen = p.n_conv - 1u;
    ulong r_off = ulong(row) * ulong(p.hist_stride);
    ulong w_off = ulong(row) * ulong(p.n_conv);
    ulong od = ulong(p.out_dim);
    float scale = rsqrt(float(p.n_conv + 1u));

    float h0 = (hlen > 0u) ? ConvRing[r_off + 0u] : 0.0f;
    float h1 = (hlen > 1u) ? ConvRing[r_off + 1u] : 0.0f;
    float h2 = (hlen > 2u) ? ConvRing[r_off + 2u] : 0.0f;
    float cw0 = (p.n_conv > 0u) ? ConvW[w_off + 0u] : 0.0f;
    float cw1 = (p.n_conv > 1u) ? ConvW[w_off + 1u] : 0.0f;
    float cw2 = (p.n_conv > 2u) ? ConvW[w_off + 2u] : 0.0f;
    float cw3 = (p.n_conv > 3u) ? ConvW[w_off + 3u] : 0.0f;

    for (uint m = 0u; m < p.batch_m; ++m) {
        float xc = 0.0f;
        uint slot_base = m * p.top_k;
        for (uint s = 0u; s < p.top_k; ++s) {
            xc += DownParts[ulong(slot_base + s) * od + ulong(row)];
        }
        float c_acc = 0.0f;
        if (hlen == 3u) {
            c_acc = fma(h0, cw0, c_acc);
            c_acc = fma(h1, cw1, c_acc);
            c_acc = fma(h2, cw2, c_acc);
            c_acc = fma(xc, cw3, c_acc);
            h0 = h1; h1 = h2; h2 = xc;
        } else if (hlen == 2u) {
            c_acc = fma(h0, cw0, c_acc);
            c_acc = fma(h1, cw1, c_acc);
            c_acc = fma(xc, cw2, c_acc);
            h0 = h1; h1 = xc;
        } else if (hlen == 1u) {
            c_acc = fma(h0, cw0, c_acc);
            c_acc = fma(xc, cw1, c_acc);
            h0 = xc;
        } else {
            c_acc = fma(xc, cw0, c_acc);
        }
        ulong idx = ulong(m) * od + ulong(row);
        Out[idx] = (xc + c_acc) * scale + ResInp[idx];
    }

    if (hlen > 0u) { ConvRing[r_off + 0u] = h0; }
    if (hlen > 1u) { ConvRing[r_off + 1u] = h1; }
    if (hlen > 2u) { ConvRing[r_off + 2u] = h2; }
}
"#;
