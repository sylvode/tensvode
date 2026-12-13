//! Embedded pure Metal 2.4/3.0 MSL kernels for the Qwen4 10-layer sparse attention indexer.
//!
//! Covers Q/K projection (`[512, 2048]` and `[128, 2048]`), per-head RMSNorm with optional NeoX
//! RoPE, FP16 K-cache append (`[max_seq_len, 128]`), parallel multi-head ReLU-gated relevance
//! scoring across `0..=pos`, and deterministic GPU Radix-Select + prefix-sum Top-K compaction
//! with mandatory sink and local-window preservation.
//!
//! Pure Metal 2.4/3.0 only (no `bfloat`, no Apple9-only extensions) for Apple M2 Max and M5 Max.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) const QWEN4_INDEXER_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct IdxMatvecParams { uint out_rows; uint in_cols; };
struct IdxNormRopeParams {
    uint n_heads; uint head_dim; uint pos; uint rope_dim;
    float rms_eps; float rope_theta;
};
struct IdxScoreParams { uint seq_len; uint n_heads; uint head_dim; float inv_sqrt_head_dim; };
struct IdxRadixParams { uint cand_start; uint cand_len; uint shift; uint prefix_mask; };
struct IdxCompactParams {
    uint cand_start; uint cand_len; uint sink_end; uint rem_k;
    uint local_start; uint seq_len; uint num_blocks; uint _pad;
};

inline uint float_to_sortable_u32(float v) {
    float clean = isnan(v) ? 0.0f : v;
    uint bits = as_type<uint>(clean);
    uint mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

inline void apply_neox_rope(device float* vec, uint pos, uint rope_dim, float theta, uint tid, uint tg_size) {
    uint half_rot = rope_dim >> 1;
    for (uint i = tid; i < half_rot; i += tg_size) {
        float angle = float(pos) * pow(theta, -float(2u * i) / float(rope_dim));
        float cs = cos(angle), sn = sin(angle);
        float x0 = vec[i], x1 = vec[half_rot + i];
        vec[i] = x0 * cs - x1 * sn;
        vec[half_rot + i] = x1 * cs + x0 * sn;
    }
}

// 1 SIMD-group (32 threads) per output row: Y[row] = dot(W_f16[row, :], X_f32[:]).
kernel void qwen4_idx_matvec_f16(
    device const half* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant IdxMatvecParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid >= p.out_rows) { return; }
    device const half* w_row = W + ulong(tgid) * ulong(p.in_cols);
    float acc = 0.0f;
    uint vec4_end = p.in_cols & ~3u;
    for (uint c = lane * 4u; c < vec4_end; c += 128u) {
        half4 w4 = *reinterpret_cast<device const half4*>(w_row + c);
        float4 x4 = *reinterpret_cast<device const float4*>(X + c);
        acc += dot(float4(w4), x4);
    }
    for (uint c = vec4_end + lane; c < p.in_cols; c += 32u) {
        acc = fma(float(w_row[c]), X[c], acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) { Y[tgid] = total; }
}

// 1 threadgroup per query head: RMSNorm + optional NeoX half-split RoPE in-place.
kernel void qwen4_idx_q_norm_rope(
    device float* Q [[buffer(0)]],
    device const float* W [[buffer(1)]],
    constant IdxNormRopeParams& p [[buffer(2)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (head >= p.n_heads) { return; }
    device float* q_h = Q + ulong(head) * ulong(p.head_dim);
    float sq_part = 0.0f;
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        float v = q_h[d];
        sq_part = fma(v, v, sq_part);
    }
    float sg_sum = simd_sum(sq_part);
    threadgroup float sg_buf[8];
    if ((tid & 31u) == 0u) { sg_buf[tid >> 5] = sg_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = (tg_size + 31u) >> 5;
    float total_sq = 0.0f;
    for (uint i = 0u; i < num_sg; ++i) { total_sq += sg_buf[i]; }
    float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.rms_eps);
    for (uint d = tid; d < p.head_dim; d += tg_size) { q_h[d] = q_h[d] * inv_rms * W[d]; }
    if (p.rope_dim > 0u) {
        threadgroup_barrier(mem_flags::mem_device);
        apply_neox_rope(q_h, p.pos, p.rope_dim, p.rope_theta, tid, tg_size);
    }
}

// 1 threadgroup: RMSNorm + optional NeoX RoPE on K, then append FP16 to K_cache[pos].
kernel void qwen4_idx_k_norm_rope_append(
    device float* K_tmp [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device half* K_cache [[buffer(2)]],
    constant IdxNormRopeParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    float sq_part = 0.0f;
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        float v = K_tmp[d];
        sq_part = fma(v, v, sq_part);
    }
    float sg_sum = simd_sum(sq_part);
    threadgroup float sg_buf[8];
    if ((tid & 31u) == 0u) { sg_buf[tid >> 5] = sg_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = (tg_size + 31u) >> 5;
    float total_sq = 0.0f;
    for (uint i = 0u; i < num_sg; ++i) { total_sq += sg_buf[i]; }
    float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.rms_eps);
    for (uint d = tid; d < p.head_dim; d += tg_size) { K_tmp[d] = K_tmp[d] * inv_rms * W[d]; }
    threadgroup_barrier(mem_flags::mem_device);
    if (p.rope_dim > 0u) {
        apply_neox_rope(K_tmp, p.pos, p.rope_dim, p.rope_theta, tid, tg_size);
        threadgroup_barrier(mem_flags::mem_device);
    }
    device half* dst = K_cache + ulong(p.pos) * ulong(p.head_dim);
    for (uint d = tid; d < p.head_dim; d += tg_size) { dst[d] = half(K_tmp[d]); }
}

// 1 SIMD-group (32 threads) per token position t in 0..seq_len:
// score[t] = inv_sqrt_head_dim * sum_{h=0..n_heads-1} ReLU(dot(Q[h], K_cache[t])).
kernel void qwen4_idx_score_positions(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device float* Scores [[buffer(2)]],
    constant IdxScoreParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid >= p.seq_len) { return; }
    device const half* k_row = K_cache + ulong(tgid) * ulong(p.head_dim);
    uint vec4_end = p.head_dim & ~3u;
    float total_score = 0.0f;
    for (uint h = 0u; h < p.n_heads; ++h) {
        device const float* q_row = Q + ulong(h) * ulong(p.head_dim);
        float dot_part = 0.0f;
        for (uint d = lane * 4u; d < vec4_end; d += 128u) {
            half4 k4 = *reinterpret_cast<device const half4*>(k_row + d);
            float4 q4 = *reinterpret_cast<device const float4*>(q_row + d);
            dot_part += dot(q4, float4(k4));
        }
        for (uint d = vec4_end + lane; d < p.head_dim; d += 32u) {
            dot_part = fma(q_row[d], float(k_row[d]), dot_part);
        }
        total_score += max(simd_sum(dot_part), 0.0f);
    }
    if (lane == 0u) { Scores[tgid] = total_score * p.inv_sqrt_head_dim; }
}

kernel void qwen4_idx_radix_init(
    device uint* state [[buffer(0)]],
    device uint* hist [[buffer(1)]],
    constant uint& rem_k [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid < 256u) { hist[tid] = 0u; }
    if (tid == 0u) { state[0] = 0u; state[1] = rem_k; state[2] = 0u; state[3] = 0u; }
}

kernel void qwen4_idx_radix_hist(
    device const float* Scores [[buffer(0)]],
    device const uint* state [[buffer(1)]],
    device atomic_uint* global_hist [[buffer(2)]],
    constant IdxRadixParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
    threadgroup atomic_uint tg_hist[256];
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prefix = state[0];
    uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < p.cand_len; i += stride) {
        uint key = float_to_sortable_u32(Scores[p.cand_start + i]);
        if ((key & p.prefix_mask) == prefix) {
            atomic_fetch_add_explicit(&tg_hist[(key >> p.shift) & 0xFFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt = atomic_load_explicit(&tg_hist[tid], memory_order_relaxed);
    if (cnt > 0u) { atomic_fetch_add_explicit(&global_hist[tid], cnt, memory_order_relaxed); }
}

kernel void qwen4_idx_radix_pick(
    device uint* state [[buffer(0)]],
    device uint* hist [[buffer(1)]],
    constant uint& shift [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint local_hist[256];
    local_hist[tid] = hist[tid];
    hist[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint rem = state[1], chosen = 0u;
        for (int b = 255; b >= 0; --b) {
            uint c = local_hist[b];
            if (c >= rem) { chosen = uint(b); break; }
            rem -= c;
        }
        state[0] |= (chosen << shift);
        state[1] = rem;
        if (shift == 0u) { state[3] = rem; }
    }
}

kernel void qwen4_idx_compact_counts(
    device const float* Scores [[buffer(0)]],
    device const uint* state [[buffer(1)]],
    device uint* block_gt [[buffer(2)]],
    device uint* block_eq [[buffer(3)]],
    constant IdxCompactParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint idx = tgid * 256u + tid;
    uint thresh = state[0], is_gt = 0u, is_eq = 0u;
    if (idx < p.cand_len) {
        uint key = float_to_sortable_u32(Scores[p.cand_start + idx]);
        is_gt = (key > thresh) ? 1u : 0u;
        is_eq = (key == thresh) ? 1u : 0u;
    }
    uint sg_gt = simd_sum(is_gt), sg_eq = simd_sum(is_eq);
    threadgroup uint tg_gt[8], tg_eq[8];
    if ((tid & 31u) == 0u) { tg_gt[tid >> 5] = sg_gt; tg_eq[tid >> 5] = sg_eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint sum_gt = 0u, sum_eq = 0u;
        for (uint i = 0u; i < 8u; ++i) { sum_gt += tg_gt[i]; sum_eq += tg_eq[i]; }
        block_gt[tgid] = sum_gt;
        block_eq[tgid] = sum_eq;
    }
}

kernel void qwen4_idx_compact_scan(
    device uint* block_gt [[buffer(0)]],
    device uint* block_eq [[buffer(1)]],
    device uint* state [[buffer(2)]],
    constant IdxCompactParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint b = tid * 4u;
    uint g0 = (b + 0u < p.num_blocks) ? block_gt[b + 0u] : 0u;
    uint g1 = (b + 1u < p.num_blocks) ? block_gt[b + 1u] : 0u;
    uint g2 = (b + 2u < p.num_blocks) ? block_gt[b + 2u] : 0u;
    uint g3 = (b + 3u < p.num_blocks) ? block_gt[b + 3u] : 0u;
    uint lg = g0 + g1 + g2 + g3;
    uint e0 = (b + 0u < p.num_blocks) ? block_eq[b + 0u] : 0u;
    uint e1 = (b + 1u < p.num_blocks) ? block_eq[b + 1u] : 0u;
    uint e2 = (b + 2u < p.num_blocks) ? block_eq[b + 2u] : 0u;
    uint e3 = (b + 3u < p.num_blocks) ? block_eq[b + 3u] : 0u;
    uint le = e0 + e1 + e2 + e3;
    uint sg = tid >> 5;
    uint sg_ex_g = simd_prefix_exclusive_sum(lg), sg_tot_g = simd_sum(lg);
    uint sg_ex_e = simd_prefix_exclusive_sum(le), sg_tot_e = simd_sum(le);
    threadgroup uint tg_g[8], tg_e[8];
    if ((tid & 31u) == 0u) { tg_g[sg] = sg_tot_g; tg_e[sg] = sg_tot_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint og = sg_ex_g, oe = sg_ex_e;
    for (uint i = 0u; i < sg; ++i) { og += tg_g[i]; oe += tg_e[i]; }
    if (b + 0u < p.num_blocks) { block_gt[b + 0u] = og; block_eq[b + 0u] = oe; }
    if (b + 1u < p.num_blocks) { block_gt[b + 1u] = og + g0; block_eq[b + 1u] = oe + e0; }
    if (b + 2u < p.num_blocks) { block_gt[b + 2u] = og + g0 + g1; block_eq[b + 2u] = oe + e0 + e1; }
    if (b + 3u < p.num_blocks) { block_gt[b + 3u] = og + g0 + g1 + g2; block_eq[b + 3u] = oe + e0 + e1 + e2; }
    if (tid == 255u) { state[2] = og + lg; }
}

kernel void qwen4_idx_compact_scatter(
    device const float* Scores [[buffer(0)]],
    device const uint* state [[buffer(1)]],
    device const uint* block_gt_off [[buffer(2)]],
    device const uint* block_eq_off [[buffer(3)]],
    device uint* out_indices [[buffer(4)]],
    constant IdxCompactParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint idx = tgid * 256u + tid;
    uint thresh = state[0], total_gt = state[2];
    uint eq_budget = (p.rem_k > total_gt) ? (p.rem_k - total_gt) : 0u;
    uint is_gt = 0u, is_eq = 0u;
    if (idx < p.cand_len) {
        uint key = float_to_sortable_u32(Scores[p.cand_start + idx]);
        is_gt = (key > thresh) ? 1u : 0u;
        is_eq = (key == thresh) ? 1u : 0u;
    }
    uint sg = tid >> 5;
    uint sg_ex_g = simd_prefix_exclusive_sum(is_gt), sg_tot_g = simd_sum(is_gt);
    uint sg_ex_e = simd_prefix_exclusive_sum(is_eq), sg_tot_e = simd_sum(is_eq);
    threadgroup uint tg_g[8], tg_e[8];
    if ((tid & 31u) == 0u) { tg_g[sg] = sg_tot_g; tg_e[sg] = sg_tot_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ig = sg_ex_g, ie = sg_ex_e;
    for (uint i = 0u; i < sg; ++i) { ig += tg_g[i]; ie += tg_e[i]; }
    if (is_gt != 0u) {
        uint dst = block_gt_off[tgid] + ig;
        if (dst < p.rem_k) { out_indices[p.sink_end + dst] = p.cand_start + idx; }
    } else if (is_eq != 0u) {
        uint eq_rank = block_eq_off[tgid] + ie;
        if (eq_rank < eq_budget) { out_indices[p.sink_end + total_gt + eq_rank] = p.cand_start + idx; }
    }
}

kernel void qwen4_idx_write_mandatory(
    device uint* out_indices [[buffer(0)]],
    constant IdxCompactParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint local_len = p.seq_len - p.local_start;
    if (gid < p.sink_end) {
        out_indices[gid] = gid;
    } else if (gid < p.sink_end + local_len) {
        out_indices[p.sink_end + p.rem_k + (gid - p.sink_end)] = p.local_start + (gid - p.sink_end);
    }
}
"#;
