//! Pure Metal 2.4/3.0 MSL shader library for batched `M=1..8` `inkling2_loop`
//! target verification, prefill, GPU expert-deduplicated NVFP4/Q5_K/Q8_0 MoE,
//! target feature tap capture (`[5, 23, 41, 48]`), and lossless short-conv ring rollback.
//!
//! All multi-token accumulators use explicit scalar registers (`a0..a7`) to guarantee
//! zero thread-local stack spills on Apple Silicon GPUs.
//! Compatible across Apple Silicon Apple8 (M2 Max 32 GB) through Metal 4 (M5 Max 128 GB):
//! zero `bfloat` or Apple9-only features.

#![allow(dead_code)]

/// Maximum batch size supported by register-reused batched verification kernels.
pub const MAX_INK2_VERIFY_BATCH: usize = 8;

/// Builds the complete MSL source by composing shared Metal primitives with batched verification kernels.
pub fn build_inkling2_verify_msl_source() -> String {
    build_inkling2_verify_msl_source_for_mode(false)
}

/// Builds the low-register `M<=4` specialized MSL source (dead-code eliminates `a4..a7`
/// before register allocation so Apple8 M1/M2 GPUs achieve full 1024-thread occupancy).
pub fn build_inkling2_verify_msl_source_m4() -> String {
    build_inkling2_verify_msl_source_for_mode(true)
}

fn build_inkling2_verify_msl_source_for_mode(m4_only: bool) -> String {
    let mut body = String::with_capacity(
        MSL_INKLING2_VERIFY_BODY.len()
            + crate::metal_inkling2_verify_moe_msl::MSL_INKLING2_VERIFY_MOE_BODY.len()
            + 64,
    );
    body.push_str(if m4_only {
        "#define INK2V_M4_ONLY 1\n"
    } else {
        "#define INK2V_M4_ONLY 0\n"
    });
    body.push_str(MSL_INKLING2_VERIFY_BODY);
    body.push('\n');
    body.push_str(crate::metal_inkling2_verify_moe_msl::MSL_INKLING2_VERIFY_MOE_BODY);
    crate::metal_shared_msl::compose_msl_with_shared(&body)
}

const MSL_INKLING2_VERIFY_BODY: &str = r#"
// --- Parameter structs ---

struct Ink2VEmbdParams {
    uint n_embd;
    uint blocks;
    uint batch_m;
    float eps;
};

struct Ink2VCopyParams {
    uint src_stride;
    uint dst_stride;
    uint src_off;
    uint dst_off;
    uint count;
    uint batch_m;
    uint _pad0;
    uint _pad1;
};

struct Ink2VRmsNormParams {
    uint n_embd;
    uint src_stride;
    uint src_off;
    uint dst_stride;
    uint dst_off;
    uint batch_m;
    float eps;
    uint has_gamma;
};

struct Ink2VMixDepthParams {
    uint n_embd;
    uint n_blocks;
    uint n_queries;
    uint batch_m;
    uint blocks_tok_stride;
    uint out_tok_stride;
    uint gamma_stride;
    float eps;
};

struct Ink2VLoopPairParams {
    uint n_embd;
    uint n_branches;
    uint cur_tok_stride;
    uint cur_base;
    uint msg_tok_stride;
    uint msg_base;
    uint batch_m;
    uint _pad0;
};

struct Ink2VLoopApplyParams {
    uint n_embd;
    uint rank;
    uint cur_tok_stride;
    uint cur_off;
    uint msg_tok_stride;
    uint msg_off;
    uint h_tok_stride;
    uint batch_m;
};

struct Ink2VGemmParams {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint batch_m;
    uint x_tok_stride;
    uint x_off;
    uint out_tok_stride;
    uint out_off;
};

struct Ink2VWoPostParams {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint batch_m;
    uint n_conv;
    uint hist_stride;
    uint add_res;
    uint _pad0;
};

struct Ink2VShortConvKParams {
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

struct Ink2VShortConvVParams {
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

struct Ink2VQRClipParams {
    uint n_head;
    uint head_dim;
    uint d_rel;
    uint batch_m;
    uint start_pos;
    uint is_swa;
    float qk_clip;
    float rel_clip;
    float log_scale_alpha;
    float log_scale_floor;
    uint _pad0;
    uint _pad1;
};

struct Ink2VAttnParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint cache_len;
    uint start_pos;
    uint window_limit;
    uint batch_m;
    float qk_scale;
    uint _pad0;
    uint _pad1;
};

struct Ink2VRouterSelectParams {
    uint n_expert;
    uint top_k;
    uint has_bias;
    uint batch_m;
    float weight_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ink2VDedupPlanParams {
    uint batch_m;
    uint top_k;
    uint n_expert;
    uint _pad0;
};

struct Ink2VMoeGateUpParams {
    uint in_dim;
    uint n_ff;
    uint blocks;
    uint top_k;
    uint batch_m;
    float situ_beta;
    float situ_linear_beta;
    uint _pad0;
};

struct Ink2VMoeDownParams {
    uint in_dim;
    uint out_dim;
    uint blocks;
    uint top_k;
    uint batch_m;
    uint n_conv;
    uint hist_stride;
    uint _pad0;
};

struct Ink2VLmHeadParams {
    uint in_dim;
    uint vocab_size;
    uint blocks;
    uint batch_m;
    uint n_groups;
    float softcap;
    uint _pad0;
    uint _pad1;
};

struct Ink2VCommitConvParams {
    uint n_channels;
    uint hlen;
    uint hist_stride;
    uint accepted;
};

// --- Kernels ---

// 1) Batched Q8_0 token embedding + RMSNorm (grid: batch_m TGs of 256 threads).
kernel void tv_ink2v_embd_q8_0_norm(
    device const uint* TokenIds [[buffer(0)]],
    device const uchar* TokenEmbd [[buffer(1)]],
    device const float* NormW [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Ink2VEmbdParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (m >= p.batch_m) { return; }
    threadgroup float sg_sq[8];
    uint tok = TokenIds[m];
    ulong row_bytes = ulong(p.blocks) * 34ul;
    device const uchar* row_ptr = TokenEmbd + ulong(tok) * row_bytes;
    device float* dst = Out + ulong(m) * ulong(p.n_embd);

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
        dst[i] = dst[i] * inv * NormW[i];
    }
}

// 2) Batched strided float copy (also captures target taps [5, 23, 41, 48]).
kernel void tv_ink2v_copy_strided(
    device const float* Src [[buffer(0)]],
    device float* Dst [[buffer(1)]],
    constant Ink2VCopyParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint m = gid.y;
    if (i < p.count && m < p.batch_m) {
        Dst[ulong(m) * ulong(p.dst_stride) + ulong(p.dst_off + i)] =
            Src[ulong(m) * ulong(p.src_stride) + ulong(p.src_off + i)];
    }
}

// 3) Batched RMSNorm (grid: (1, batch_m), TPTG: (256, 1)).
kernel void tv_ink2v_rmsnorm(
    device const float* Src [[buffer(0)]],
    device const float* Gamma [[buffer(1)]],
    device float* Dst [[buffer(2)]],
    constant Ink2VRmsNormParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    if (m >= p.batch_m) { return; }
    uint tid = tid2.x;
    threadgroup float sg_sq[8];
    device const float* src = Src + ulong(m) * ulong(p.src_stride) + ulong(p.src_off);
    device float* dst = Dst + ulong(m) * ulong(p.dst_stride) + ulong(p.dst_off);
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
    if (p.has_gamma != 0u) {
        for (uint i = tid; i < p.n_embd; i += 256u) {
            dst[i] = src[i] * inv * Gamma[i];
        }
    } else {
        for (uint i = tid; i < p.n_embd; i += 256u) {
            dst[i] = src[i] * inv;
        }
    }
}

// 4) Batched depth attention residual mix (grid: (n_queries, batch_m), TPTG: (256, 1)).
kernel void tv_ink2v_mix_depth(
    device const float* BlocksNorm [[buffer(0)]],
    device const float* Cur [[buffer(1)]],
    device const float* Query [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant Ink2VMixDepthParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_idx = tgid.x;
    uint m = tgid.y;
    if (q_idx >= p.n_queries || m >= p.batch_m) { return; }
    uint tid = tid2.x;

    threadgroup float sg_red[17][8];
    threadgroup float weights[17];

    device const float* cur_m = Cur + ulong(m) * ulong(p.n_embd);
    device const float* blocks_m = BlocksNorm + ulong(m) * ulong(p.blocks_tok_stride);
    device const float* qv = Query + ulong(q_idx) * ulong(p.n_embd);

    float cur_sq = 0.0f;
    float cur_dot = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float cv = cur_m[i];
        cur_sq = fma(cv, cv, cur_sq);
        cur_dot = fma(cv, qv[i], cur_dot);
    }
    float s_sq = simd_sum(cur_sq);
    float s_cd = simd_sum(cur_dot);
    if (lane == 0u) {
        sg_red[16][sgitg] = s_sq;
        sg_red[p.n_blocks][sgitg] = s_cd;
    }
    for (uint st = 0u; st < p.n_blocks; ++st) {
        device const float* bv = blocks_m + ulong(st) * ulong(p.n_embd);
        float dot = 0.0f;
        for (uint i = tid; i < p.n_embd; i += 256u) {
            dot = fma(bv[i], qv[i], dot);
        }
        float ds = simd_sum(dot);
        if (lane == 0u) { sg_red[st][sgitg] = ds; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float cur_tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) { cur_tot += sg_red[16][g]; }
        float cur_inv = rsqrt(cur_tot / float(p.n_embd) + 1e-6f);
        float inv_sqrt = rsqrt(float(p.n_embd));
        uint n_states = p.n_blocks + 1u;
        float max_s = -INFINITY;
        for (uint st = 0u; st < n_states; ++st) {
            float tot = 0.0f;
            for (uint g = 0u; g < 8u; ++g) { tot += sg_red[st][g]; }
            float sc = (st == p.n_blocks) ? (tot * cur_inv * inv_sqrt) : (tot * inv_sqrt);
            weights[st] = sc;
            if (sc > max_s) { max_s = sc; }
        }
        float sum_e = 0.0f;
        for (uint st = 0u; st < n_states; ++st) {
            weights[st] = exp(weights[st] - max_s);
            sum_e += weights[st];
        }
        float inv_sum = 1.0f / sum_e;
        for (uint st = 0u; st < p.n_blocks; ++st) {
            weights[st] *= inv_sum;
        }
        weights[p.n_blocks] = (weights[p.n_blocks] * inv_sum) * cur_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = Out + ulong(m) * ulong(p.out_tok_stride) + ulong(q_idx) * ulong(p.n_embd);
    float w_cur = weights[p.n_blocks];
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float acc = cur_m[i] * w_cur;
        for (uint st = 0u; st < p.n_blocks; ++st) {
            acc = fma(weights[st], blocks_m[ulong(st) * ulong(p.n_embd) + i], acc);
        }
        dst[i] = acc;
    }
}

// 4b) Batched fused depth mix + RMSNorm (grid: (n_queries, batch_m), TPTG: (256, 1)).
kernel void tv_ink2v_mix_depth_rmsnorm(
    device const float* BlocksNorm [[buffer(0)]],
    device const float* Cur [[buffer(1)]],
    device const float* Query [[buffer(2)]],
    device const float* Gamma [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant Ink2VMixDepthParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_idx = tgid.x;
    uint m = tgid.y;
    if (q_idx >= p.n_queries || m >= p.batch_m) { return; }
    uint tid = tid2.x;

    threadgroup float sg_red[17][8];
    threadgroup float weights[17];

    device const float* cur_m = Cur + ulong(m) * ulong(p.n_embd);
    device const float* blocks_m = BlocksNorm + ulong(m) * ulong(p.blocks_tok_stride);
    device const float* qv = Query + ulong(q_idx) * ulong(p.n_embd);

    float cur_sq = 0.0f;
    float cur_dot = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float cv = cur_m[i];
        cur_sq = fma(cv, cv, cur_sq);
        cur_dot = fma(cv, qv[i], cur_dot);
    }
    float s_sq = simd_sum(cur_sq);
    float s_cd = simd_sum(cur_dot);
    if (lane == 0u) {
        sg_red[16][sgitg] = s_sq;
        sg_red[p.n_blocks][sgitg] = s_cd;
    }
    for (uint st = 0u; st < p.n_blocks; ++st) {
        device const float* bv = blocks_m + ulong(st) * ulong(p.n_embd);
        float dot = 0.0f;
        for (uint i = tid; i < p.n_embd; i += 256u) {
            dot = fma(bv[i], qv[i], dot);
        }
        float ds = simd_sum(dot);
        if (lane == 0u) { sg_red[st][sgitg] = ds; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float cur_tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) { cur_tot += sg_red[16][g]; }
        float cur_inv = rsqrt(cur_tot / float(p.n_embd) + 1e-6f);
        float inv_sqrt = rsqrt(float(p.n_embd));
        uint n_states = p.n_blocks + 1u;
        float max_s = -INFINITY;
        for (uint st = 0u; st < n_states; ++st) {
            float tot = 0.0f;
            for (uint g = 0u; g < 8u; ++g) { tot += sg_red[st][g]; }
            float sc = (st == p.n_blocks) ? (tot * cur_inv * inv_sqrt) : (tot * inv_sqrt);
            weights[st] = sc;
            if (sc > max_s) { max_s = sc; }
        }
        float sum_e = 0.0f;
        for (uint st = 0u; st < n_states; ++st) {
            weights[st] = exp(weights[st] - max_s);
            sum_e += weights[st];
        }
        float inv_sum = 1.0f / sum_e;
        for (uint st = 0u; st < p.n_blocks; ++st) {
            weights[st] *= inv_sum;
        }
        weights[p.n_blocks] = (weights[p.n_blocks] * inv_sum) * cur_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = Out + ulong(m) * ulong(p.out_tok_stride) + ulong(q_idx) * ulong(p.n_embd);
    float w_cur = weights[p.n_blocks];
    float out_sq = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        float acc = cur_m[i] * w_cur;
        for (uint st = 0u; st < p.n_blocks; ++st) {
            acc = fma(weights[st], blocks_m[ulong(st) * ulong(p.n_embd) + i], acc);
        }
        dst[i] = acc;
        out_sq = fma(acc, acc, out_sq);
    }
    float os = simd_sum(out_sq);
    if (lane == 0u) { sg_red[0][sgitg] = os; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o_tot = 0.0f;
    for (uint g = 0u; g < 8u; ++g) { o_tot += sg_red[0][g]; }
    float o_inv = rsqrt(o_tot / float(p.n_embd) + p.eps);
    device const float* gm = Gamma + ulong(q_idx) * ulong(p.gamma_stride);
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = dst[i] * o_inv * gm[i];
    }
}

// 5) Batched loop-controller pair RMSNorm: grid (2, n_branches * batch_m), TPTG (256, 1).
kernel void tv_ink2v_rmsnorm_pair_batch(
    device const float* Cur [[buffer(0)]],
    device const float* Msg [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2VLoopPairParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint which = tgid.x;
    uint bm = tgid.y;
    uint m = bm / p.n_branches;
    uint b = bm - m * p.n_branches;
    if (m >= p.batch_m) { return; }
    uint tid = tid2.x;
    threadgroup float sg_sq[8];

    device const float* src = (which == 0u)
        ? (Cur + ulong(m) * ulong(p.cur_tok_stride) + ulong(p.cur_base + b * p.n_embd))
        : (Msg + ulong(m) * ulong(p.msg_tok_stride) + ulong(p.msg_base + b * p.n_embd));
    device float* dst = Out + ulong(bm * 2u + which) * ulong(p.n_embd);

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
    float inv = rsqrt(total / float(p.n_embd) + 1e-6f);
    for (uint i = tid; i < p.n_embd; i += 256u) {
        dst[i] = src[i] * inv;
    }
}

// 6) Zero-spill batched FP16 loop controller apply (reads WGain/WForget ONCE across M tokens).
kernel void tv_ink2v_loop_ctrl_apply_f16(
    device float* Cur [[buffer(0)]],
    device const float* Msg [[buffer(1)]],
    device const float* H [[buffer(2)]],
    device const half* WGain [[buffer(3)]],
    device const half* WForget [[buffer(4)]],
    constant Ink2VLoopApplyParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.n_embd) { return; }
    device const half* gw = WGain + ulong(row) * ulong(p.rank);
    device const half* fw = WForget + ulong(row) * ulong(p.rank);
    ulong hs = ulong(p.h_tok_stride);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    if (p.batch_m == 4u) {
        for (uint k = lane; k < p.rank; k += 32u) {
            float gv = float(gw[k]);
            float fv = float(fw[k]);
            float h0 = H[k];            g0 = fma(gv, h0, g0); f0 = fma(fv, h0, f0);
            float h1 = H[hs + k];       g1 = fma(gv, h1, g1); f1 = fma(fv, h1, f1);
            float h2 = H[2ul*hs + k];   g2 = fma(gv, h2, g2); f2 = fma(fv, h2, f2);
            float h3 = H[3ul*hs + k];   g3 = fma(gv, h3, g3); f3 = fma(fv, h3, f3);
        }
    } else {
        for (uint k = lane; k < p.rank; k += 32u) {
            float gv = float(gw[k]);
            float fv = float(fw[k]);
            float h0 = H[k]; g0 = fma(gv, h0, g0); f0 = fma(fv, h0, f0);
            if (p.batch_m > 1u) { float h1 = H[hs + k];      g1 = fma(gv, h1, g1); f1 = fma(fv, h1, f1); }
            if (p.batch_m > 2u) { float h2 = H[2ul*hs + k];  g2 = fma(gv, h2, g2); f2 = fma(fv, h2, f2); }
            if (p.batch_m > 3u) { float h3 = H[3ul*hs + k];  g3 = fma(gv, h3, g3); f3 = fma(fv, h3, f3); }
            if (p.batch_m > 4u) { float h4 = H[4ul*hs + k];  g4 = fma(gv, h4, g4); f4 = fma(fv, h4, f4); }
            if (p.batch_m > 5u) { float h5 = H[5ul*hs + k];  g5 = fma(gv, h5, g5); f5 = fma(fv, h5, f5); }
            if (p.batch_m > 6u) { float h6 = H[6ul*hs + k];  g6 = fma(gv, h6, g6); f6 = fma(fv, h6, f6); }
            if (p.batch_m > 7u) { float h7 = H[7ul*hs + k];  g7 = fma(gv, h7, g7); f7 = fma(fv, h7, f7); }
        }
    }

    #define INK2V_APPLY_CTRL(M_IDX, G_REG, F_REG) \
        if (p.batch_m > (M_IDX)) { \
            float gd = simd_sum(G_REG); \
            float fd = simd_sum(F_REG); \
            if (lane == 0u) { \
                ulong ci = ulong(M_IDX) * ulong(p.cur_tok_stride) + ulong(p.cur_off + row); \
                ulong mi = ulong(M_IDX) * ulong(p.msg_tok_stride) + ulong(p.msg_off + row); \
                float cv = Cur[ci]; \
                Cur[ci] = cv - tv_safe_tanh(fd) * cv + tv_safe_tanh(gd) * Msg[mi]; \
            } \
        }
    INK2V_APPLY_CTRL(0u, g0, f0)
    INK2V_APPLY_CTRL(1u, g1, f1)
    INK2V_APPLY_CTRL(2u, g2, f2)
    INK2V_APPLY_CTRL(3u, g3, f3)
    INK2V_APPLY_CTRL(4u, g4, f4)
    INK2V_APPLY_CTRL(5u, g5, f5)
    INK2V_APPLY_CTRL(6u, g6, f6)
    INK2V_APPLY_CTRL(7u, g7, f7)
    #undef INK2V_APPLY_CTRL
}

// 7) Zero-spill batched Q8_0 GEMM (M<=8): reads W ONCE for all M tokens! 4 rows/TG.
kernel void tv_ink2v_gemm_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2VGemmParams& p [[buffer(3)]],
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
    device const float* x0_base = X + ulong(p.x_off);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if !INK2V_M4_ONLY
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#endif

    if (p.batch_m == 4u && p.in_dim == p.blocks * 32u) {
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
    }
#if !INK2V_M4_ONLY
    else if (p.batch_m == 8u && p.in_dim == p.blocks * 32u) {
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
            a4 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 4ul * xs + kb), a4);
            a5 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 5ul * xs + kb), a5);
            a6 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 6ul * xs + kb), a6);
            a7 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 7ul * xs + kb), a7);
        }
    }
#endif
    else {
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
                if (p.batch_m > 1u) { a1 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + xs + kb), a1); }
                if (p.batch_m > 2u) { a2 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 2ul * xs + kb), a2); }
                if (p.batch_m > 3u) { a3 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 3ul * xs + kb), a3); }
#if !INK2V_M4_ONLY
                if (p.batch_m > 4u) { a4 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 4ul * xs + kb), a4); }
                if (p.batch_m > 5u) { a5 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 5ul * xs + kb), a5); }
                if (p.batch_m > 6u) { a6 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 6ul * xs + kb), a6); }
                if (p.batch_m > 7u) { a7 = fma(d, tv_q8_dot_pair(w0, w1, x0_base + 7ul * xs + kb), a7); }
#endif
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < p.in_dim) {
                        float wv = d * float(as_type<char>(blk[q_off + j]));
                        a0 = fma(wv, x0_base[idx], a0);
                        if (p.batch_m > 1u) { a1 = fma(wv, x0_base[xs + idx], a1); }
                        if (p.batch_m > 2u) { a2 = fma(wv, x0_base[2ul * xs + idx], a2); }
                        if (p.batch_m > 3u) { a3 = fma(wv, x0_base[3ul * xs + idx], a3); }
#if !INK2V_M4_ONLY
                        if (p.batch_m > 4u) { a4 = fma(wv, x0_base[4ul * xs + idx], a4); }
                        if (p.batch_m > 5u) { a5 = fma(wv, x0_base[5ul * xs + idx], a5); }
                        if (p.batch_m > 6u) { a6 = fma(wv, x0_base[6ul * xs + idx], a6); }
                        if (p.batch_m > 7u) { a7 = fma(wv, x0_base[7ul * xs + idx], a7); }
#endif
                    }
                }
            }
        }
    }

    ulong os = ulong(p.out_tok_stride);
    ulong ob = ulong(p.out_off + row);
    #define INK2V_STORE_GEMM(M_IDX, REG) \
        if (p.batch_m > (M_IDX)) { \
            float r = simd_sum(REG); \
            if (lane == 0u) { Out[ulong(M_IDX) * os + ob] = r; } \
        }
    INK2V_STORE_GEMM(0u, a0)
    INK2V_STORE_GEMM(1u, a1)
    INK2V_STORE_GEMM(2u, a2)
    INK2V_STORE_GEMM(3u, a3)
#if !INK2V_M4_ONLY
    INK2V_STORE_GEMM(4u, a4)
    INK2V_STORE_GEMM(5u, a5)
    INK2V_STORE_GEMM(6u, a6)
    INK2V_STORE_GEMM(7u, a7)
#endif
    #undef INK2V_STORE_GEMM
}

// 7b) Zero-spill batched fused W_o Q8_0 GEMM + causal post-attn short-conv (ring-safe) + residual.
kernel void tv_ink2v_wo_q8_postconv_res(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const float* ConvW [[buffer(2)]],
    device float* ConvRing [[buffer(3)]],
    device const float* ResInp [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant Ink2VWoPostParams& p [[buffer(6)]],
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
    ulong xs = ulong(p.in_dim);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if !INK2V_M4_ONLY
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#endif

    if (p.batch_m == 4u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0]));
            float4 w1 = float4(char4(qp[1]));
            ulong kb = ulong(b * 32u + x_off);
            a0 = fma(d, tv_q8_dot_pair(w0, w1, X + kb), a0);
            a1 = fma(d, tv_q8_dot_pair(w0, w1, X + xs + kb), a1);
            a2 = fma(d, tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb), a2);
            a3 = fma(d, tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb), a3);
        }
    }
#if !INK2V_M4_ONLY
    else if (p.batch_m == 8u && p.in_dim == p.blocks * 32u) {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            float d = float(*(device const half*)(blk));
            device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
            float4 w0 = float4(char4(qp[0]));
            float4 w1 = float4(char4(qp[1]));
            ulong kb = ulong(b * 32u + x_off);
            a0 = fma(d, tv_q8_dot_pair(w0, w1, X + kb), a0);
            a1 = fma(d, tv_q8_dot_pair(w0, w1, X + xs + kb), a1);
            a2 = fma(d, tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb), a2);
            a3 = fma(d, tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb), a3);
            a4 = fma(d, tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb), a4);
            a5 = fma(d, tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb), a5);
            a6 = fma(d, tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb), a6);
            a7 = fma(d, tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb), a7);
        }
    }
#endif
    else {
        for (uint b = blk_in_warp; b < p.blocks; b += 8u) {
            device const uchar* blk = row_ptr + ulong(b) * 34ul;
            uint k_base = b * 32u + x_off;
            float d = float(*(device const half*)(blk));
            if (k_base + 8u <= p.in_dim) {
                device const packed_char4* qp = reinterpret_cast<device const packed_char4*>(blk + q_off);
                float4 w0 = float4(char4(qp[0]));
                float4 w1 = float4(char4(qp[1]));
                ulong kb = ulong(k_base);
                a0 = fma(d, tv_q8_dot_pair(w0, w1, X + kb), a0);
                if (p.batch_m > 1u) { a1 = fma(d, tv_q8_dot_pair(w0, w1, X + xs + kb), a1); }
                if (p.batch_m > 2u) { a2 = fma(d, tv_q8_dot_pair(w0, w1, X + 2ul * xs + kb), a2); }
                if (p.batch_m > 3u) { a3 = fma(d, tv_q8_dot_pair(w0, w1, X + 3ul * xs + kb), a3); }
#if !INK2V_M4_ONLY
                if (p.batch_m > 4u) { a4 = fma(d, tv_q8_dot_pair(w0, w1, X + 4ul * xs + kb), a4); }
                if (p.batch_m > 5u) { a5 = fma(d, tv_q8_dot_pair(w0, w1, X + 5ul * xs + kb), a5); }
                if (p.batch_m > 6u) { a6 = fma(d, tv_q8_dot_pair(w0, w1, X + 6ul * xs + kb), a6); }
                if (p.batch_m > 7u) { a7 = fma(d, tv_q8_dot_pair(w0, w1, X + 7ul * xs + kb), a7); }
#endif
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    uint idx = k_base + j;
                    if (idx < p.in_dim) {
                        float wv = d * float(as_type<char>(blk[q_off + j]));
                        a0 = fma(wv, X[idx], a0);
                        if (p.batch_m > 1u) { a1 = fma(wv, X[xs + idx], a1); }
                        if (p.batch_m > 2u) { a2 = fma(wv, X[2ul * xs + idx], a2); }
                        if (p.batch_m > 3u) { a3 = fma(wv, X[3ul * xs + idx], a3); }
#if !INK2V_M4_ONLY
                        if (p.batch_m > 4u) { a4 = fma(wv, X[4ul * xs + idx], a4); }
                        if (p.batch_m > 5u) { a5 = fma(wv, X[5ul * xs + idx], a5); }
                        if (p.batch_m > 6u) { a6 = fma(wv, X[6ul * xs + idx], a6); }
                        if (p.batch_m > 7u) { a7 = fma(wv, X[7ul * xs + idx], a7); }
#endif
                    }
                }
            }
        }
    }

    float v0 = simd_sum(a0);
    float v1 = (p.batch_m > 1u) ? simd_sum(a1) : 0.0f;
    float v2 = (p.batch_m > 2u) ? simd_sum(a2) : 0.0f;
    float v3 = (p.batch_m > 3u) ? simd_sum(a3) : 0.0f;
#if !INK2V_M4_ONLY
    float v4 = (p.batch_m > 4u) ? simd_sum(a4) : 0.0f;
    float v5 = (p.batch_m > 5u) ? simd_sum(a5) : 0.0f;
    float v6 = (p.batch_m > 6u) ? simd_sum(a6) : 0.0f;
    float v7 = (p.batch_m > 7u) ? simd_sum(a7) : 0.0f;
#endif

    if (lane == 0u) {
        uint hlen = p.n_conv - 1u;
        ulong r_off = ulong(row) * ulong(p.hist_stride);
        ulong w_off = ulong(row) * ulong(p.n_conv);
        float scale = rsqrt(float(p.n_conv + 1u));
        #define INK2V_POST_WO(M_IDX, X_CUR) \
            if (p.batch_m > (M_IDX)) { \
                float xc = (X_CUR); \
                ConvRing[r_off + hlen + (M_IDX)] = xc; \
                float c_acc = 0.0f; \
                for (uint k = 0u; k < hlen; ++k) { \
                    c_acc = fma(ConvRing[r_off + (M_IDX) + k], ConvW[w_off + k], c_acc); \
                } \
                c_acc = fma(xc, ConvW[w_off + hlen], c_acc); \
                float y = (xc + c_acc) * scale; \
                if (p.add_res != 0u) { y += ResInp[ulong(M_IDX) * ulong(p.out_dim) + ulong(row)]; } \
                Out[ulong(M_IDX) * ulong(p.out_dim) + ulong(row)] = y; \
            }
        INK2V_POST_WO(0u, v0)
        INK2V_POST_WO(1u, v1)
        INK2V_POST_WO(2u, v2)
        INK2V_POST_WO(3u, v3)
#if !INK2V_M4_ONLY
        INK2V_POST_WO(4u, v4)
        INK2V_POST_WO(5u, v5)
        INK2V_POST_WO(6u, v6)
        INK2V_POST_WO(7u, v7)
#endif
        #undef INK2V_POST_WO
    }
}

// 8) Zero-spill batched FP16 GEMM (M<=8): reads W ONCE for all M tokens! 4 rows/TG.
kernel void tv_ink2v_gemm_f16(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Ink2VGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }

    device const half* row_ptr = W + ulong(row) * ulong(p.in_dim);
    ulong xs = ulong(p.x_tok_stride);
    device const float* x0_base = X + ulong(p.x_off);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if ((p.in_dim & 3u) == 0u) {
        uint k4 = p.in_dim >> 2u;
        device const half4* w4 = reinterpret_cast<device const half4*>(row_ptr);
        if (p.batch_m == 4u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                ulong io = ulong(i) * 4ul;
                float4 s0 = wv * (*reinterpret_cast<device const float4*>(x0_base + io));
                float4 s1 = wv * (*reinterpret_cast<device const float4*>(x0_base + xs + io));
                float4 s2 = wv * (*reinterpret_cast<device const float4*>(x0_base + 2ul*xs + io));
                float4 s3 = wv * (*reinterpret_cast<device const float4*>(x0_base + 3ul*xs + io));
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
                if (p.batch_m > 1u) { float4 s1 = wv * (*reinterpret_cast<device const float4*>(x0_base + xs + io));     a1 += (s1.x + s1.y) + (s1.z + s1.w); }
                if (p.batch_m > 2u) { float4 s2 = wv * (*reinterpret_cast<device const float4*>(x0_base + 2ul*xs + io)); a2 += (s2.x + s2.y) + (s2.z + s2.w); }
                if (p.batch_m > 3u) { float4 s3 = wv * (*reinterpret_cast<device const float4*>(x0_base + 3ul*xs + io)); a3 += (s3.x + s3.y) + (s3.z + s3.w); }
                if (p.batch_m > 4u) { float4 s4 = wv * (*reinterpret_cast<device const float4*>(x0_base + 4ul*xs + io)); a4 += (s4.x + s4.y) + (s4.z + s4.w); }
                if (p.batch_m > 5u) { float4 s5 = wv * (*reinterpret_cast<device const float4*>(x0_base + 5ul*xs + io)); a5 += (s5.x + s5.y) + (s5.z + s5.w); }
                if (p.batch_m > 6u) { float4 s6 = wv * (*reinterpret_cast<device const float4*>(x0_base + 6ul*xs + io)); a6 += (s6.x + s6.y) + (s6.z + s6.w); }
                if (p.batch_m > 7u) { float4 s7 = wv * (*reinterpret_cast<device const float4*>(x0_base + 7ul*xs + io)); a7 += (s7.x + s7.y) + (s7.z + s7.w); }
            }
        }
    } else {
        for (uint i = lane; i < p.in_dim; i += 32u) {
            float wv = float(row_ptr[i]);
            a0 = fma(wv, x0_base[i], a0);
            if (p.batch_m > 1u) { a1 = fma(wv, x0_base[xs + i], a1); }
            if (p.batch_m > 2u) { a2 = fma(wv, x0_base[2ul*xs + i], a2); }
            if (p.batch_m > 3u) { a3 = fma(wv, x0_base[3ul*xs + i], a3); }
            if (p.batch_m > 4u) { a4 = fma(wv, x0_base[4ul*xs + i], a4); }
            if (p.batch_m > 5u) { a5 = fma(wv, x0_base[5ul*xs + i], a5); }
            if (p.batch_m > 6u) { a6 = fma(wv, x0_base[6ul*xs + i], a6); }
            if (p.batch_m > 7u) { a7 = fma(wv, x0_base[7ul*xs + i], a7); }
        }
    }

    ulong os = ulong(p.out_tok_stride);
    ulong ob = ulong(p.out_off + row);
    #define INK2V_STORE_F16(M_IDX, REG) \
        if (p.batch_m > (M_IDX)) { \
            float r = simd_sum(REG); \
            if (lane == 0u) { Out[ulong(M_IDX) * os + ob] = r; } \
        }
    INK2V_STORE_F16(0u, a0)
    INK2V_STORE_F16(1u, a1)
    INK2V_STORE_F16(2u, a2)
    INK2V_STORE_F16(3u, a3)
    INK2V_STORE_F16(4u, a4)
    INK2V_STORE_F16(5u, a5)
    INK2V_STORE_F16(6u, a6)
    INK2V_STORE_F16(7u, a7)
    #undef INK2V_STORE_F16
}

// 9) Batched causal K short-conv (ring-safe) + head L2 clip + FP16 KV cache store.
kernel void tv_ink2v_shortconv_k_clip_store(
    device const float* KRaw [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device const float* DynTaps [[buffer(2)]],
    device float* ConvRing [[buffer(3)]],
    device half* KCache [[buffer(4)]],
    device uint* PosCache [[buffer(5)]],
    constant Ink2VShortConvKParams& p [[buffer(6)]],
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

    for (uint m = 0u; m < p.batch_m; ++m) {
        float val = 0.0f;
        if (d < p.head_dim) {
            float x_cur = KRaw[ulong(m) * ulong(p.kv_dim) + ulong(c)];
            ConvRing[r_off + hlen + m] = x_cur;
            float acc = 0.0f;
            for (uint k = 0u; k < hlen; ++k) {
                acc = fma(ConvRing[r_off + m + k], ConvW[w_off + k], acc);
            }
            acc = fma(x_cur, ConvW[w_off + hlen], acc);
            if (p.has_dyn != 0u) {
                ulong t_off = ulong(m) * ulong(dyn_stride) + ulong(kh) * ulong(p.n_conv);
                acc = fma(x_cur, DynTaps[t_off], acc);
                for (uint lag = 1u; lag < p.n_conv; ++lag) {
                    acc = fma(ConvRing[r_off + m + (hlen - lag)], DynTaps[t_off + lag], acc);
                }
            }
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
}

// 10) Batched causal V short-conv (ring-safe) + head RMSNorm + FP16 KV cache store.
kernel void tv_ink2v_shortconv_v_norm_store(
    device const float* VRaw [[buffer(0)]],
    device const float* ConvW [[buffer(1)]],
    device const float* DynTaps [[buffer(2)]],
    device float* ConvRing [[buffer(3)]],
    device half* VCache [[buffer(4)]],
    constant Ink2VShortConvVParams& p [[buffer(5)]],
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

    for (uint m = 0u; m < p.batch_m; ++m) {
        float val = 0.0f;
        if (d < p.head_dim) {
            float x_cur = VRaw[ulong(m) * ulong(p.kv_dim) + ulong(c)];
            ConvRing[r_off + hlen + m] = x_cur;
            float acc = 0.0f;
            for (uint k = 0u; k < hlen; ++k) {
                acc = fma(ConvRing[r_off + m + k], ConvW[w_off + k], acc);
            }
            acc = fma(x_cur, ConvW[w_off + hlen], acc);
            if (p.has_dyn != 0u) {
                ulong t_off = ulong(m) * ulong(dyn_stride) + ulong(kh) * ulong(p.n_conv);
                acc = fma(x_cur, DynTaps[t_off], acc);
                for (uint lag = 1u; lag < p.n_conv; ++lag) {
                    acc = fma(ConvRing[r_off + m + (hlen - lag)], DynTaps[t_off + lag], acc);
                }
            }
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
}

// 11) Batched Q & R scale + L2 clip + per-position global tau.
kernel void tv_ink2v_q_r_clip_tau(
    device float* Q [[buffer(0)]],
    device const float* QClipW [[buffer(1)]],
    device float* R [[buffer(2)]],
    device const float* RClipW [[buffer(3)]],
    constant Ink2VQRClipParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_head || m >= p.batch_m) { return; }
    uint tid = tid2.x;
    threadgroup float sg_sq[4];

    uint pos = p.start_pos + m;
    float tau = 1.0f;
    if (p.is_swa == 0u) {
        float ratio = max(float(pos + 1u) / p.log_scale_floor, 1.0f);
        tau = 1.0f + p.log_scale_alpha * log(ratio);
    }

    uint q_dim = p.n_head * p.head_dim;
    uint r_dim = p.n_head * p.d_rel;
    float qv = 0.0f;
    uint q_local = h * p.head_dim + tid;
    ulong q_idx = ulong(m) * ulong(q_dim) + ulong(q_local);
    if (tid < p.head_dim) {
        qv = Q[q_idx] * QClipW[q_local];
    }
    float qs = simd_sum(qv * qv);
    if (lane == 0u) { sg_sq[sgitg] = qs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q_norm = sqrt(sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]);
    float q_mult = ((q_norm > p.qk_clip) ? (p.qk_clip / q_norm) : 1.0f) * tau;
    if (tid < p.head_dim) {
        Q[q_idx] = qv * q_mult;
    }

    if (sgitg == 0u) {
        float rv = 0.0f;
        uint r_local = h * p.d_rel + lane;
        ulong r_idx = ulong(m) * ulong(r_dim) + ulong(r_local);
        if (lane < p.d_rel) {
            rv = R[r_idx] * RClipW[r_local];
        }
        float r_norm = sqrt(simd_sum(rv * rv));
        float r_mult = ((r_norm > p.rel_clip) ? (p.rel_clip / r_norm) : 1.0f) * tau;
        if (lane < p.d_rel) {
            R[r_idx] = rv * r_mult;
        }
    }
}

// 12) Batched 8-SIMD-group causal SWA/Global GQA + relative bias + zero sink + sigmoid gate.
kernel void tv_ink2v_gqa_rel_sink_gate(
    device const float* Q [[buffer(0)]],
    device const float* R [[buffer(1)]],
    device const float* Sinks [[buffer(2)]],
    device const float* RelBias [[buffer(3)]],
    device const half* KCache [[buffer(4)]],
    device const half* VCache [[buffer(5)]],
    device const uint* PosCache [[buffer(6)]],
    device const float* GateLogits [[buffer(7)]],
    device float* Out [[buffer(8)]],
    constant Ink2VAttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint m = tgid.y;
    if (h >= p.n_head || m >= p.batch_m) { return; }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    threadgroup float4 sg_acc[8][32];

    uint group_size = p.n_head / p.n_head_kv;
    uint kh = h / group_size;
    uint kv_dim = p.n_head_kv * p.head_dim;
    uint q_dim = p.n_head * p.head_dim;
    uint r_dim = p.n_head * p.d_rel;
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
    float r_val = (lane < p.d_rel) ? R[ulong(m) * ulong(r_dim) + ulong(h * p.d_rel + lane)] : 0.0f;
    float sink_h = Sinks[ulong(m) * ulong(p.n_head) + ulong(h)];
    uint pos_m = p.start_pos + m;

    float m_max = (sgitg == 0u) ? 0.0f : -INFINITY;
    float l_sum = (sgitg == 0u) ? 1.0f : 0.0f;
    float4 acc4 = float4(0.0f);

    for (uint idx = sgitg; idx < p.cache_len; idx += 8u) {
        uint k_pos = PosCache[idx];
        if (k_pos > pos_m) { continue; }
        uint dist = pos_m - k_pos;
        if (dist >= p.window_limit) { continue; }

        ulong kv_base = ulong(idx) * ulong(kv_dim) + ulong(kh * p.head_dim);
        float4 k4 = float4(0.0f);
        if (full4) {
            k4 = float4(*reinterpret_cast<device const half4*>(KCache + kv_base + d4));
        } else {
            if (d4 < p.head_dim)      { k4.x = float(KCache[kv_base + d4]); }
            if (d4 + 1u < p.head_dim) { k4.y = float(KCache[kv_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { k4.z = float(KCache[kv_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { k4.w = float(KCache[kv_base + d4 + 3u]); }
        }
        float4 prod = q4 * k4;
        float dot = simd_sum((prod.x + prod.y) + (prod.z + prod.w));

        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            float rb = (lane < p.d_rel) ? RelBias[ulong(dist) * ulong(p.d_rel) + lane] : 0.0f;
            rel_b = simd_sum(r_val * rb);
        }

        float s = dot * p.qk_scale + rel_b - sink_h;
        float m_new = max(m_max, s);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float w = exp(s - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;

        float4 v4 = float4(0.0f);
        if (full4) {
            v4 = float4(*reinterpret_cast<device const half4*>(VCache + kv_base + d4));
        } else {
            if (d4 < p.head_dim)      { v4.x = float(VCache[kv_base + d4]); }
            if (d4 + 1u < p.head_dim) { v4.y = float(VCache[kv_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { v4.z = float(VCache[kv_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { v4.w = float(VCache[kv_base + d4 + 3u]); }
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
            float4 g4 = *reinterpret_cast<device const float4*>(GateLogits + q_base + d4);
            float4 sig4 = float4(
                tv_sigmoid(g4.x), tv_sigmoid(g4.y), tv_sigmoid(g4.z), tv_sigmoid(g4.w));
            *reinterpret_cast<device float4*>(Out + q_base + d4) = out4 * sig4;
        } else {
            if (d4 < p.head_dim)      { Out[q_base + d4]      = out4.x * tv_sigmoid(GateLogits[q_base + d4]); }
            if (d4 + 1u < p.head_dim) { Out[q_base + d4 + 1u] = out4.y * tv_sigmoid(GateLogits[q_base + d4 + 1u]); }
            if (d4 + 2u < p.head_dim) { Out[q_base + d4 + 2u] = out4.z * tv_sigmoid(GateLogits[q_base + d4 + 2u]); }
            if (d4 + 3u < p.head_dim) { Out[q_base + d4 + 3u] = out4.w * tv_sigmoid(GateLogits[q_base + d4 + 3u]); }
        }
    }
}

"#;
