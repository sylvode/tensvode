#include <metal_stdlib>
using namespace metal;

struct Ink2Bf16GemvParams {
    uint rows;
    uint cols;
    uint _pad0;
    uint _pad1;
};

struct Ink2MoeW13Params {
    uint top_k;
    uint inter;
    uint h;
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

struct Ink2MoeW2Params {
    uint top_k;
    uint h;
    uint inter;
    uint expert_bits;
    uint exp_bytes_lo;
    uint exp_bytes_hi;
    uint exp_groups_lo;
    uint exp_groups_hi;
};

// 4 rows per threadgroup, 32-lane SIMD vectorized ushort4 BF16 GEMV (256 B/step coalesced).
kernel void tv_ink2_metal_bf16_gemv(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Ink2Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    device const ushort* w_row = W + ulong(row) * ulong(p.cols);
    float acc = 0.0f;
    if ((p.cols & 3u) == 0u) {
        uint col4 = p.cols >> 2u;
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        float4 acc4 = float4(0.0f);
        for (uint i = lane; i < col4; i += 32u) {
            float4 wf = as_type<float4>(uint4(w4[i]) << 16u);
            acc4 = fma(wf, x4[i], acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint col = lane; col < p.cols; col += 32u) {
            float wv = as_type<float>(uint(w_row[col]) << 16u);
            acc = fma(wv, X[col], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}

// Fused per-group-32 (Q4/Q2) w13 gate+up projection + SITU soft-capped activation.
// Grid: (ceil(inter / 4), top_k, 1), threadgroup: (32, 4, 1).
kernel void tv_ink2_metal_moe_g32_situ_w13(
    device const uchar* packed_w13 [[buffer(0)]],
    device const half* scales_w13 [[buffer(1)]],
    device const uint* exp_ids [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* mid [[buffer(4)]],
    constant Ink2MoeW13Params& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint j = tgid.x * 4u + tptg.y;
    uint slot = tgid.y;
    if (j >= p.inter || slot >= p.top_k) {
        return;
    }
    ulong exp_bytes = ulong(p.exp_bytes_lo) | (ulong(p.exp_bytes_hi) << 32u);
    ulong exp_groups = ulong(p.exp_groups_lo) | (ulong(p.exp_groups_hi) << 32u);
    uint eid = exp_ids[slot];
    device const uchar* base = packed_w13 + ulong(eid) * exp_bytes;
    device const half* s_base = scales_w13 + ulong(eid) * exp_groups;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (p.expert_bits == 4u && (p.h & 31u) == 0u) {
        uint n_groups = p.h >> 5u;
        ulong g_elem_base = ulong(j) * ulong(p.h);
        ulong u_elem_base = ulong(p.inter + j) * ulong(p.h);
        device const uchar* base_g = base + (g_elem_base >> 1u);
        device const uchar* base_u = base + (u_elem_base >> 1u);
        ulong g_grp_base = g_elem_base >> 5u;
        ulong u_grp_base = u_elem_base >> 5u;
        uint half_lane = lane >> 1u;
        uint odd_lane = lane & 1u;
        for (uint g = 0u; g < n_groups; ++g) {
            uint c = (g << 5u) + lane;
            float xv = X[c];
            uchar gb = base_g[(g << 4u) + half_lane];
            uchar ub = base_u[(g << 4u) + half_lane];
            uint gc = odd_lane ? ((uint(gb) >> 4u) & 0xFu) : (uint(gb) & 0xFu);
            uint uc = odd_lane ? ((uint(ub) >> 4u) & 0xFu) : (uint(ub) & 0xFu);
            float sg = float(s_base[g_grp_base + g]);
            float su = float(s_base[u_grp_base + g]);
            acc_g = fma((float(gc) - 7.5f) * sg, xv, acc_g);
            acc_u = fma((float(uc) - 7.5f) * su, xv, acc_u);
        }
    } else if (p.expert_bits == 4u) {
        ulong g_base = ulong(j) * ulong(p.h);
        ulong u_base = ulong(p.inter + j) * ulong(p.h);
        for (uint c = lane; c < p.h; c += 32u) {
            ulong gi = g_base + ulong(c);
            ulong ui = u_base + ulong(c);
            uint gc = (gi & 1ul) ? ((uint(base[gi >> 1u]) >> 4u) & 0xFu) : (uint(base[gi >> 1u]) & 0xFu);
            uint uc = (ui & 1ul) ? ((uint(base[ui >> 1u]) >> 4u) & 0xFu) : (uint(base[ui >> 1u]) & 0xFu);
            float sg = float(s_base[gi >> 5u]);
            float su = float(s_base[ui >> 5u]);
            float xv = X[c];
            acc_g = fma((float(gc) - 7.5f) * sg, xv, acc_g);
            acc_u = fma((float(uc) - 7.5f) * su, xv, acc_u);
        }
    } else {
        ulong g_base = ulong(j) * ulong(p.h);
        ulong u_base = ulong(p.inter + j) * ulong(p.h);
        for (uint c = lane; c < p.h; c += 32u) {
            ulong gi = g_base + ulong(c);
            ulong ui = u_base + ulong(c);
            uint gc = (uint(base[gi >> 2u]) >> ((gi & 3ul) << 1u)) & 3u;
            uint uc = (uint(base[ui >> 2u]) >> ((ui & 3ul) << 1u)) & 3u;
            float sg = float(s_base[gi >> 5u]);
            float su = float(s_base[ui >> 5u]);
            float xv = X[c];
            acc_g = fma((float(gc) - 1.5f) * sg, xv, acc_g);
            acc_u = fma((float(uc) - 1.5f) * su, xv, acc_u);
        }
    }

    float gv = simd_sum(acc_g);
    float uv = simd_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + exp(-gv));
        float g_act = p.beta * tanh(gv * p.inv_beta) * sig;
        float u_act = (p.lb > 0.0f) ? (p.lb * tanh(uv * p.inv_lb)) : uv;
        mid[ulong(slot) * ulong(p.inter) + ulong(j)] = g_act * u_act;
    }
}

// Fused per-group-32 (Q4/Q2) w2 down-projection + routing-weight accumulation across top_k experts.
// Grid: (ceil(h / 4), 1, 1), threadgroup: (32, 4, 1).
kernel void tv_ink2_metal_moe_g32_w2_accum(
    device const uchar* packed_w2 [[buffer(0)]],
    device const half* scales_w2 [[buffer(1)]],
    device const uint* exp_ids [[buffer(2)]],
    device const float* exp_weights [[buffer(3)]],
    device const float* mid [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Ink2MoeW2Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.h) {
        return;
    }
    ulong exp_bytes = ulong(p.exp_bytes_lo) | (ulong(p.exp_bytes_hi) << 32u);
    ulong exp_groups = ulong(p.exp_groups_lo) | (ulong(p.exp_groups_hi) << 32u);
    ulong r_elem_base = ulong(row) * ulong(p.inter);

    float total = 0.0f;
    if (p.expert_bits == 4u && (p.inter & 31u) == 0u) {
        uint n_groups = p.inter >> 5u;
        ulong r_byte_base = r_elem_base >> 1u;
        ulong r_grp_base = r_elem_base >> 5u;
        uint half_lane = lane >> 1u;
        uint odd_lane = lane & 1u;
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            uint eid = exp_ids[slot];
            float rw = exp_weights[slot];
            device const uchar* base_r = packed_w2 + ulong(eid) * exp_bytes + r_byte_base;
            device const half* s_base = scales_w2 + ulong(eid) * exp_groups + r_grp_base;
            device const float* m_slot = mid + ulong(slot) * ulong(p.inter);
            float acc = 0.0f;
            for (uint g = 0u; g < n_groups; ++g) {
                uint c = (g << 5u) + lane;
                uchar wb = base_r[(g << 4u) + half_lane];
                uint wc = odd_lane ? ((uint(wb) >> 4u) & 0xFu) : (uint(wb) & 0xFu);
                float sw = float(s_base[g]);
                acc = fma((float(wc) - 7.5f) * sw, m_slot[c], acc);
            }
            total = fma(rw, acc, total);
        }
    } else if (p.expert_bits == 4u) {
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            uint eid = exp_ids[slot];
            float rw = exp_weights[slot];
            device const uchar* base = packed_w2 + ulong(eid) * exp_bytes;
            device const half* s_base = scales_w2 + ulong(eid) * exp_groups;
            device const float* m_slot = mid + ulong(slot) * ulong(p.inter);
            float acc = 0.0f;
            for (uint c = lane; c < p.inter; c += 32u) {
                ulong wi = r_elem_base + ulong(c);
                uint wc = (wi & 1ul) ? ((uint(base[wi >> 1u]) >> 4u) & 0xFu) : (uint(base[wi >> 1u]) & 0xFu);
                float sw = float(s_base[wi >> 5u]);
                acc = fma((float(wc) - 7.5f) * sw, m_slot[c], acc);
            }
            total = fma(rw, acc, total);
        }
    } else {
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            uint eid = exp_ids[slot];
            float rw = exp_weights[slot];
            device const uchar* base = packed_w2 + ulong(eid) * exp_bytes;
            device const half* s_base = scales_w2 + ulong(eid) * exp_groups;
            device const float* m_slot = mid + ulong(slot) * ulong(p.inter);
            float acc = 0.0f;
            for (uint c = lane; c < p.inter; c += 32u) {
                ulong wi = r_elem_base + ulong(c);
                uint wc = (uint(base[wi >> 2u]) >> ((wi & 3ul) << 1u)) & 3u;
                float sw = float(s_base[wi >> 5u]);
                acc = fma((float(wc) - 1.5f) * sw, m_slot[c], acc);
            }
            total = fma(rw, acc, total);
        }
    }

    float sum = simd_sum(total);
    if (lane == 0u) {
        out[row] = sum;
    }
}
