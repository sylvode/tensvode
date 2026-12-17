//! Phase 2A + 2B Apple Silicon Metal Shading Language (`.metal`) kernels for DeepSeek-V4.1:
//! - `tv_ds41_ih4_swar_gemv` & `tv_ds41_wo_a_grouped_ih4_gemv`: coalesced zero-LUT 4D implicit
//!   lattice SWAR GEMV (`0.5..=4.5 bpw`, specialized 128B coalesced fast paths for `1.0/2.0/4.0`
//!   bpw + exact general bitplane path for `0.5/1.5/2.5/3.0/3.5/4.5 bpw`).
//! - Full-layer zero-sync GPU decode kernels (`HC`, `RoPE`, `KV write`, `SparseAttn64H` over
//!   packed 1M FP4 compressed KV, and `Gate + Top-K` routing) compiled into the same MTLLibrary
//!   as `MSL_DS41_REAL_GEMV_SOURCE`.

/// Supplemental MSL kernels appended to `MSL_DS41_REAL_GEMV_SOURCE` (shares helper inline funcs).
#[allow(dead_code)]
pub const MSL_DS41_PHASE2_KERNELS: &str = r#"
struct Ds41Ih4Params {
    uint rows;
    uint cols;
    uint group_size;
    uint bits_per_4;
    uint words_per_row;
    uint groups_per_row;
    uint round_bf16;
    uint _pad;
};

struct Ds41WoAIh4Params {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint group_size;
    uint bits_per_4;
    uint words_per_row;
    uint groups_per_row;
    uint _pad;
};

struct Ds41HcDotParams {
    uint flat_len;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ds41HcSinkhornParams {
    float base[24];
    float scale[3];
    float _pad;
};

struct Ds41HcPreNormParams {
    uint dim;
    float eps;
    uint pre_offset;
    uint _pad;
};

struct Ds41HcPostParams {
    uint dim;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Ds41RopeHeadsParams {
    uint n_heads;
    uint head_dim;
    uint half_rd;
    uint inverse;
};

struct Ds41KvWriteParams {
    uint head_dim;
    uint half_rd;
    uint slot_idx;
    float eps;
};

struct Ds41SparseAttnParams {
    uint n_heads;
    uint head_dim;
    uint win_valid;
    uint n_comp;
    int comp_offset;
    uint comp_len;
    uint half_rd;
    float scale;
};

struct Ds41GateTopkParams {
    uint n_experts;
    uint top_k;
    float inv_temp;
    float routed_scaling;
    uint scoring_mode; // 0 = sqrtsoftplus, 1 = sigmoid, 2 = softmax
    uint norm_topk_prob;
    uint _pad0;
    uint _pad1;
};

inline float ds41_ih4_quad_dot(uint code, uint b4, uint b_hi, uint b_lo, uint shift_lo,
                               uint mask_hi, uint mask_lo, int bias_hi, int bias_lo,
                               uint sh2, uint sh3, float half_s, float4 xv) {
    if (b4 == 2u) {
        float c0 = float(int(code & 1u) * 2 - 1);
        float c1 = float(int((code >> 1u) & 1u) * 2 - 1);
        float t0 = c0 + c1;
        float t1 = c0 - c1;
        return half_s * dot(float4(t0, t1, t0, t1), xv);
    }
    int q0 = int(code & mask_hi);
    int q1 = int((code >> b_hi) & mask_hi);
    int q2 = int((code >> sh2) & mask_lo);
    int q3 = int((code >> sh3) & mask_lo);
    float c0 = float((q0 * 2 + 1) - bias_hi);
    float c1 = float((q1 * 2 + 1) - bias_hi);
    int lo_scale = 1 << int(shift_lo);
    float c2 = float(((q2 * 2 + 1) - bias_lo) * lo_scale);
    float c3 = float(((q3 * 2 + 1) - bias_lo) * lo_scale);
    float t0 = c0 + c1;
    float t1 = c0 - c1;
    float t2 = c2 + c3;
    float t3 = c2 - c3;
    return half_s * dot(float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3), xv);
}

inline float ds41_ih4_b6_quad(uint code, float4 x) {
    float a0 = x.x + x.y;
    float a1 = x.x - x.y;
    float a2 = x.z + x.w;
    float a3 = x.z - x.w;
    float y0 = a0 + a2;
    float y1 = a1 + a3;
    float y2 = a0 - a2;
    float y3 = a1 - a3;
    float c0 = float(int(code & 3u) * 2 - 3);
    float c1 = float(int((code >> 2u) & 3u) * 2 - 3);
    float s23 = (((code & 16u) != 0u) ? y2 : -y2) + (((code & 32u) != 0u) ? y3 : -y3);
    return fma(c0, y0, fma(c1, y1, 2.0f * s23));
}

inline float ds41_ih4_b18_quad(uint code, float4 x) {
    float a0 = x.x + x.y;
    float a1 = x.x - x.y;
    float a2 = x.z + x.w;
    float a3 = x.z - x.w;
    float y0 = a0 + a2;
    float y1 = a1 + a3;
    float y2 = a0 - a2;
    float y3 = a1 - a3;
    float c0 = float(int(code & 31u) * 2 - 31);
    float c1 = float(int((code >> 5u) & 31u) * 2 - 31);
    float c2 = float((int((code >> 10u) & 15u) * 2 - 15) * 2);
    float c3 = float((int((code >> 14u) & 15u) * 2 - 15) * 2);
    return fma(c0, y0, fma(c1, y1, fma(c2, y2, c3 * y3)));
}

inline float ds41_ih4_row_dot(
    device const uint* row_words,
    device const half* row_scales,
    device const float* X,
    uint cols,
    uint group_size,
    uint b4,
    uint words_per_row,
    uint lane)
{
    device const float4* x4 = reinterpret_cast<device const float4*>(X);
    float acc = 0.0f;
    bool pow2_grp = (group_size >= 4u) && ((group_size & (group_size - 1u)) == 0u);

    // Fast 128-byte coalesced path: 1.0 bpw (b4 == 4 -> 8 quads = 32 weights per uint, ZERO multiplies!).
    if (b4 == 4u && (cols & 31u) == 0u && pow2_grp && group_size >= 32u) {
        uint w_shift = ctz(group_size >> 5u);
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            uint word = row_words[wi];
            float half_s = 0.5f * float(row_scales[wi >> w_shift]);
            uint q_base = wi << 3u;
            float local_sum = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint code = (word >> (k << 2u)) & 0xFu;
                float4 xv = x4[q_base + k];
                float a0 = xv.x + xv.y;
                float a1 = xv.x - xv.y;
                float a2 = xv.z + xv.w;
                float a3 = xv.z - xv.w;
                float y0 = a0 + a2;
                float y1 = a1 + a3;
                float y2 = a0 - a2;
                float y3 = a1 - a3;
                local_sum += (((code & 1u) != 0u) ? y0 : -y0)
                           + (((code & 2u) != 0u) ? y1 : -y1)
                           + (((code & 4u) != 0u) ? y2 : -y2)
                           + (((code & 8u) != 0u) ? y3 : -y3);
            }
            acc = fma(local_sum, half_s, acc);
        }
        return acc;
    }

    // Fast 128-byte coalesced path: 2.0 bpw (b4 == 8 -> 4 quads = 16 weights per uint).
    if (b4 == 8u && (cols & 15u) == 0u && pow2_grp && group_size >= 16u) {
        uint w_shift = ctz(group_size >> 4u);
        for (uint wi = lane; wi < words_per_row; wi += 32u) {
            uint word = row_words[wi];
            float half_s = 0.5f * float(row_scales[wi >> w_shift]);
            uint q_base = wi << 2u;
            float local_sum = 0.0f;
            for (uint k = 0u; k < 4u; ++k) {
                uint code = (word >> (k << 3u)) & 0xFFu;
                float4 xv = x4[q_base + k];
                float a0 = xv.x + xv.y;
                float a1 = xv.x - xv.y;
                float a2 = xv.z + xv.w;
                float a3 = xv.z - xv.w;
                float c0 = float(int(code & 3u) * 2 - 3);
                float c1 = float(int((code >> 2u) & 3u) * 2 - 3);
                float c2 = float(int((code >> 4u) & 3u) * 2 - 3);
                float c3 = float(int((code >> 6u) & 3u) * 2 - 3);
                local_sum += fma(c0, a0 + a2, fma(c1, a1 + a3, fma(c2, a0 - a2, c3 * (a1 - a3))));
            }
            acc = fma(local_sum, half_s, acc);
        }
        return acc;
    }

    // Fast 256-byte coalesced path: 4.0 bpw (b4 == 16 -> uint2 = 4 quads = 16 weights per step!).
    if (b4 == 16u && (cols & 15u) == 0u && pow2_grp && group_size >= 16u) {
        uint w2_shift = ctz(group_size >> 4u);
        uint n_pairs = words_per_row >> 1u;
        device const uint2* rw2 = reinterpret_cast<device const uint2*>(row_words);
        for (uint wi2 = lane; wi2 < n_pairs; wi2 += 32u) {
            uint2 ww = rw2[wi2];
            float half_s = 0.5f * float(row_scales[wi2 >> w2_shift]);
            uint q_base = wi2 << 2u;
            float local_sum = 0.0f;
            for (uint p_i = 0u; p_i < 2u; ++p_i) {
                uint word = (p_i == 0u) ? ww.x : ww.y;
                for (uint k = 0u; k < 2u; ++k) {
                    uint code = (word >> (k << 4u)) & 0xFFFFu;
                    float4 xv = x4[q_base + p_i * 2u + k];
                    float a0 = xv.x + xv.y;
                    float a1 = xv.x - xv.y;
                    float a2 = xv.z + xv.w;
                    float a3 = xv.z - xv.w;
                    float c0 = float(int(code & 0xFu) * 2 - 15);
                    float c1 = float(int((code >> 4u) & 0xFu) * 2 - 15);
                    float c2 = float(int((code >> 8u) & 0xFu) * 2 - 15);
                    float c3 = float(int((code >> 12u) & 0xFu) * 2 - 15);
                    local_sum += fma(c0, a0 + a2, fma(c1, a1 + a3, fma(c2, a0 - a2, c3 * (a1 - a3))));
                }
            }
            acc = fma(local_sum, half_s, acc);
        }
        return acc;
    }

    // Fast branchless 1.5 bpw path: b4 == 6 -> 16 quads = 64 weights packed in 3 consecutive uints!
    if (b4 == 6u && (cols & 63u) == 0u && pow2_grp && group_size >= 32u) {
        uint triples = cols >> 6u;
        uint q_shift = ctz(group_size >> 2u);
        for (uint tr = lane; tr < triples; tr += 32u) {
            uint base_w = tr * 3u;
            uint w0 = row_words[base_w];
            uint w1 = row_words[base_w + 1u];
            uint w2 = row_words[base_w + 2u];
            uint qb = tr << 4u;
            float hs0 = 0.5f * float(row_scales[qb >> q_shift]);
            float hs1 = 0.5f * float(row_scales[(qb + 8u) >> q_shift]);
            float s0 = ds41_ih4_b6_quad(w0 & 0x3Fu, x4[qb])
                     + ds41_ih4_b6_quad((w0 >> 6u) & 0x3Fu, x4[qb + 1u])
                     + ds41_ih4_b6_quad((w0 >> 12u) & 0x3Fu, x4[qb + 2u])
                     + ds41_ih4_b6_quad((w0 >> 18u) & 0x3Fu, x4[qb + 3u])
                     + ds41_ih4_b6_quad((w0 >> 24u) & 0x3Fu, x4[qb + 4u])
                     + ds41_ih4_b6_quad(((w0 >> 30u) | ((w1 & 0xFu) << 2u)) & 0x3Fu, x4[qb + 5u])
                     + ds41_ih4_b6_quad((w1 >> 4u) & 0x3Fu, x4[qb + 6u])
                     + ds41_ih4_b6_quad((w1 >> 10u) & 0x3Fu, x4[qb + 7u]);
            float s1 = ds41_ih4_b6_quad((w1 >> 16u) & 0x3Fu, x4[qb + 8u])
                     + ds41_ih4_b6_quad((w1 >> 22u) & 0x3Fu, x4[qb + 9u])
                     + ds41_ih4_b6_quad(((w1 >> 28u) | ((w2 & 0x3u) << 4u)) & 0x3Fu, x4[qb + 10u])
                     + ds41_ih4_b6_quad((w2 >> 2u) & 0x3Fu, x4[qb + 11u])
                     + ds41_ih4_b6_quad((w2 >> 8u) & 0x3Fu, x4[qb + 12u])
                     + ds41_ih4_b6_quad((w2 >> 14u) & 0x3Fu, x4[qb + 13u])
                     + ds41_ih4_b6_quad((w2 >> 20u) & 0x3Fu, x4[qb + 14u])
                     + ds41_ih4_b6_quad((w2 >> 26u) & 0x3Fu, x4[qb + 15u]);
            acc = fma(s0, hs0, fma(s1, hs1, acc));
        }
        return acc;
    }

    // Fast branchless 4.5 bpw path: b4 == 18 -> 16 quads = 64 weights packed in 9 consecutive uints!
    if (b4 == 18u && (cols & 63u) == 0u && pow2_grp && group_size >= 32u) {
        uint blocks = cols >> 6u;
        uint q_shift = ctz(group_size >> 2u);
        for (uint bl = lane; bl < blocks; bl += 32u) {
            uint bw = bl * 9u;
            uint w0 = row_words[bw];
            uint w1 = row_words[bw + 1u];
            uint w2 = row_words[bw + 2u];
            uint w3 = row_words[bw + 3u];
            uint w4 = row_words[bw + 4u];
            uint w5 = row_words[bw + 5u];
            uint w6 = row_words[bw + 6u];
            uint w7 = row_words[bw + 7u];
            uint w8 = row_words[bw + 8u];
            uint qb = bl << 4u;
            float hs0 = 0.5f * float(row_scales[qb >> q_shift]);
            float hs1 = 0.5f * float(row_scales[(qb + 8u) >> q_shift]);
            float s0 = ds41_ih4_b18_quad(w0 & 0x3FFFFu, x4[qb])
                     + ds41_ih4_b18_quad((w0 >> 18u) | ((w1 & 0xFu) << 14u), x4[qb + 1u])
                     + ds41_ih4_b18_quad((w1 >> 4u) & 0x3FFFFu, x4[qb + 2u])
                     + ds41_ih4_b18_quad((w1 >> 22u) | ((w2 & 0xFFu) << 10u), x4[qb + 3u])
                     + ds41_ih4_b18_quad((w2 >> 8u) & 0x3FFFFu, x4[qb + 4u])
                     + ds41_ih4_b18_quad((w2 >> 26u) | ((w3 & 0xFFFu) << 6u), x4[qb + 5u])
                     + ds41_ih4_b18_quad((w3 >> 12u) & 0x3FFFFu, x4[qb + 6u])
                     + ds41_ih4_b18_quad((w3 >> 30u) | ((w4 & 0xFFFFu) << 2u), x4[qb + 7u]);
            float s1 = ds41_ih4_b18_quad((w4 >> 16u) | ((w5 & 0x3u) << 16u), x4[qb + 8u])
                     + ds41_ih4_b18_quad((w5 >> 2u) & 0x3FFFFu, x4[qb + 9u])
                     + ds41_ih4_b18_quad((w5 >> 20u) | ((w6 & 0x3Fu) << 12u), x4[qb + 10u])
                     + ds41_ih4_b18_quad((w6 >> 6u) & 0x3FFFFu, x4[qb + 11u])
                     + ds41_ih4_b18_quad((w6 >> 24u) | ((w7 & 0x3FFu) << 8u), x4[qb + 12u])
                     + ds41_ih4_b18_quad((w7 >> 10u) & 0x3FFFFu, x4[qb + 13u])
                     + ds41_ih4_b18_quad((w7 >> 28u) | ((w8 & 0x3FFFu) << 4u), x4[qb + 14u])
                     + ds41_ih4_b18_quad(w8 >> 14u, x4[qb + 15u]);
            acc = fma(s0, hs0, fma(s1, hs1, acc));
        }
        return acc;
    }

    // Exact general bitplane path (`0.5, 2.5, 3.0, 3.5, 4.5 bpw` and non-aligned shapes).
    uint quads_per_row = cols >> 2u;
    uint quads_per_group = max(group_size >> 2u, 1u);
    uint code_mask = (1u << b4) - 1u;
    uint b_hi = (b4 + 2u) >> 2u;
    uint b_lo = b4 >> 2u;
    uint shift_lo = b_hi - b_lo;
    uint mask_hi = (1u << b_hi) - 1u;
    uint mask_lo = (1u << b_lo) - 1u;
    int bias_hi = 1 << int(b_hi);
    int bias_lo = 1 << int(b_lo);
    uint sh2 = b_hi * 2u;
    uint sh3 = sh2 + b_lo;
    for (uint q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
        uint bit_pos = q_idx * b4;
        uint word_idx = bit_pos >> 5u;
        uint bit_off = bit_pos & 31u;
        uint raw = row_words[word_idx] >> bit_off;
        if (bit_off + b4 > 32u) {
            raw |= row_words[word_idx + 1u] << (32u - bit_off);
        }
        uint code = raw & code_mask;
        float half_s = 0.5f * float(row_scales[q_idx / quads_per_group]);
        acc += ds41_ih4_quad_dot(
            code, b4, b_hi, b_lo, shift_lo, mask_hi, mask_lo, bias_hi, bias_lo, sh2, sh3,
            half_s, x4[q_idx]);
    }
    return acc;
}

kernel void tv_ds41_ih4_swar_gemv(
    device const uint* SwarWords [[buffer(0)]],
    device const half* Scales [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41Ih4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
    float acc = ds41_ih4_row_dot(
        row_words, row_scales, X, p.cols, p.group_size, p.bits_per_4, p.words_per_row, lane);
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = (p.round_bf16 != 0u) ? ds41_bf16_round(sum) : sum;
    }
}

kernel void tv_ds41_wo_a_grouped_ih4_gemv(
    device const uint* SwarWords [[buffer(0)]],
    device const half* Scales [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41WoAIh4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint total_rows = p.o_groups * p.o_rank;
    if (row >= total_rows) {
        return;
    }
    uint g = row / p.o_rank;
    device const float* x_g = X + ulong(g) * ulong(p.group_in);
    device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
    float acc = ds41_ih4_row_dot(
        row_words, row_scales, x_g, p.group_in, p.group_size, p.bits_per_4, p.words_per_row, lane);
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = ds41_bf16_round(sum);
    }
}

// --- Phase 2A: Full-Layer Zero-Sync GPU Decode Kernels ---

// 25 threadgroups x 256 threads: TG 0..23 compute dot(H4, FnW[k]); TG 24 computes inv_rms(H4).
kernel void tv_ds41_hc_dot24_and_rms(
    device const float* H4 [[buffer(0)]],
    device const float* FnW [[buffer(1)]],
    device float* MOut [[buffer(2)]],
    constant Ds41HcDotParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[8];
    float local_sum = 0.0f;
    if (tgid < 24u) {
        device const float* w_row = FnW + ulong(tgid) * ulong(p.flat_len);
        if ((p.flat_len & 3u) == 0u) {
            uint n4 = p.flat_len >> 2u;
            device const float4* h4 = reinterpret_cast<device const float4*>(H4);
            device const float4* w4 = reinterpret_cast<device const float4*>(w_row);
            float4 acc4 = float4(0.0f);
            for (uint i = tid; i < n4; i += 256u) {
                acc4 = fma(h4[i], w4[i], acc4);
            }
            local_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        } else {
            for (uint i = tid; i < p.flat_len; i += 256u) {
                local_sum = fma(H4[i], w_row[i], local_sum);
            }
        }
    } else {
        if ((p.flat_len & 3u) == 0u) {
            uint n4 = p.flat_len >> 2u;
            device const float4* h4 = reinterpret_cast<device const float4*>(H4);
            float4 acc4 = float4(0.0f);
            for (uint i = tid; i < n4; i += 256u) {
                acc4 = fma(h4[i], h4[i], acc4);
            }
            local_sum = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        } else {
            for (uint i = tid; i < p.flat_len; i += 256u) {
                local_sum = fma(H4[i], H4[i], local_sum);
            }
        }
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
            if (tgid < 24u) {
                MOut[tgid] = tot;
            } else {
                MOut[24] = rsqrt(tot / float(p.flat_len) + 1e-20f);
            }
        }
    }
}

// 1 threadgroup x 32 threads: computes exact 1 + 19 Sinkhorn rounds into CoeffsOut[24].
kernel void tv_ds41_hc_sinkhorn(
    device const float* MIn [[buffer(0)]],
    device float* CoeffsOut [[buffer(1)]],
    constant Ds41HcSinkhornParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u) {
        return;
    }
    const float eps = 1e-6f;
    float inv_rms = MIn[24];
    float s0 = p.scale[0];
    float s1 = p.scale[1];
    float s2 = p.scale[2];
    for (uint j = 0u; j < 4u; ++j) {
        float x0 = MIn[j] * inv_rms * s0 + p.base[j];
        float sig0 = (x0 >= 0.0f) ? (1.0f / (1.0f + exp(-x0))) : (exp(x0) / (1.0f + exp(x0)));
        CoeffsOut[j] = sig0 + eps;
        float x1 = MIn[4u + j] * inv_rms * s1 + p.base[4u + j];
        float sig1 = (x1 >= 0.0f) ? (1.0f / (1.0f + exp(-x1))) : (exp(x1) / (1.0f + exp(x1)));
        CoeffsOut[4u + j] = 2.0f * sig1;
    }
    float c[4][4];
    for (uint r = 0u; r < 4u; ++r) {
        float row_max = -INFINITY;
        float raw[4];
        for (uint col = 0u; col < 4u; ++col) {
            uint idx = 8u + r * 4u + col;
            float v = MIn[idx] * inv_rms * s2 + p.base[idx];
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
            CoeffsOut[8u + r * 4u + col] = c[r][col];
        }
    }
}

// 1 threadgroup x 256 threads: collapses 4 streams via `PreMix[pre_offset..+4]` + RMSNorm -> BF16.
kernel void tv_ds41_hc_pre_and_rmsnorm(
    device const float* H4 [[buffer(0)]],
    device const float* PreMix [[buffer(1)]],
    device const float* NormW [[buffer(2)]],
    device float* NormedOut [[buffer(3)]],
    constant Ds41HcPreNormParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[8];
    float p0 = PreMix[p.pre_offset];
    float p1 = PreMix[p.pre_offset + 1u];
    float p2 = PreMix[p.pre_offset + 2u];
    float p3 = PreMix[p.pre_offset + 3u];
    ulong d_stride = ulong(p.dim);

    float local_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = p0 * H4[i] + p1 * H4[d_stride + i] + p2 * H4[2ul * d_stride + i] + p3 * H4[3ul * d_stride + i];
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
        float v = p0 * H4[i] + p1 * H4[d_stride + i] + p2 * H4[2ul * d_stride + i] + p3 * H4[3ul * d_stride + i];
        NormedOut[i] = ds41_bf16_round(v * inv * NormW[i]);
    }
}

// Updates all 4 HC streams `H4Out[j, d] = bf16(sum_c comb[c,j]*H4In[c,d] + post[j]*SubOut[d])`.
kernel void tv_ds41_hc_post_comb_bf16(
    device const float* H4In [[buffer(0)]],
    device const float* SubOut [[buffer(1)]],
    device const float* Coeffs [[buffer(2)]],
    device float* H4Out [[buffer(3)]],
    constant Ds41HcPostParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.dim) {
        return;
    }
    ulong d = ulong(gid);
    ulong stride = ulong(p.dim);
    float h0 = H4In[d];
    float h1 = H4In[stride + d];
    float h2 = H4In[2ul * stride + d];
    float h3 = H4In[3ul * stride + d];
    float sub = SubOut[d];
    for (uint j = 0u; j < 4u; ++j) {
        float acc = Coeffs[8u + j] * h0
                  + Coeffs[12u + j] * h1
                  + Coeffs[16u + j] * h2
                  + Coeffs[20u + j] * h3
                  + Coeffs[4u + j] * sub;
        H4Out[ulong(j) * stride + d] = ds41_bf16_round(acc);
    }
}

// Applies exact FP64-precomputed `(sin, cos)` tail RoPE across `n_heads` in-place.
// Grid: `(n_heads, 1, 1)`, TG: `(32, 1, 1)`.
kernel void tv_ds41_rope_heads_inplace(
    device float* Q [[buffer(0)]],
    device const float2* SinCos [[buffer(1)]],
    constant Ds41RopeHeadsParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    if (tgid >= p.n_heads) {
        return;
    }
    uint rd = p.half_rd * 2u;
    uint base = tgid * p.head_dim + (p.head_dim - rd);
    for (uint i = lane; i < p.half_rd; i += 32u) {
        float2 sc = SinCos[i];
        float x0 = Q[base + 2u * i];
        float x1 = Q[base + 2u * i + 1u];
        float y0 = (p.inverse != 0u) ? (x0 * sc.y + x1 * sc.x) : (x0 * sc.y - x1 * sc.x);
        float y1 = (p.inverse != 0u) ? (-x0 * sc.x + x1 * sc.y) : (x0 * sc.x + x1 * sc.y);
        Q[base + 2u * i] = ds41_bf16_round(y0);
        Q[base + 2u * i + 1u] = ds41_bf16_round(y1);
    }
}

// 1 threadgroup x 256 threads: `kv_norm -> tail RoPE -> block-32 FP8 UE8M0 act_quant -> WindowKv[slot]`.
kernel void tv_ds41_kv_norm_rope_aq_write(
    device const float* KvRaw [[buffer(0)]],
    device const float* KvNorm [[buffer(1)]],
    device const float2* SinCos [[buffer(2)]],
    device float* WindowKv [[buffer(3)]],
    constant Ds41KvWriteParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smem[8];
    threadgroup float kv_buf[512];
    float local_sq = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 256u) {
        float v = KvRaw[i];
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
        kv_buf[i] = ds41_bf16_round(KvRaw[i] * inv * KvNorm[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rd = p.half_rd * 2u;
    uint tail_start = p.head_dim - rd;
    if (tid < p.half_rd) {
        float2 sc = SinCos[tid];
        float x0 = kv_buf[tail_start + 2u * tid];
        float x1 = kv_buf[tail_start + 2u * tid + 1u];
        kv_buf[tail_start + 2u * tid] = ds41_bf16_round(x0 * sc.y - x1 * sc.x);
        kv_buf[tail_start + 2u * tid + 1u] = ds41_bf16_round(x0 * sc.x + x1 * sc.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Block-32 FP8 UE8M0 act_quant across `head_dim` (each 32-lane SIMD group handles blocks `simd_gid + 8*k`).
    uint n_blocks = (p.head_dim + 31u) >> 5u;
    device float* dst = WindowKv + ulong(p.slot_idx) * ulong(p.head_dim);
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

// 64-head zero-barrier 1-SIMD-group-per-head online-softmax sparse attention directly over GPU
// `WindowKv` + packed 1M FP4+E4M3 `CompPacked`/`CompScales` + `AttnSink` + in-register inverse RoPE!
// Grid: `(n_heads, 1, 1)`, TG: `(32, 1, 1)` (canonical `head_dim == 512` uses ZERO TG barriers & ZERO TG mem!).
kernel void tv_ds41_sparse_attn_64h(
    device const float* Q [[buffer(0)]],
    device const float* WindowKv [[buffer(1)]],
    device const uchar* CompPacked [[buffer(2)]],
    device const uchar* CompScales [[buffer(3)]],
    device const int* CompIdxs [[buffer(4)]],
    device const float* AttnSink [[buffer(5)]],
    device const float2* SinCos [[buffer(6)]],
    device float* OFlat [[buffer(7)]],
    constant Ds41SparseAttnParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]])
{
    uint h = tgid;
    if (h >= p.n_heads) {
        return;
    }
    uint hd = p.head_dim;

    // Fast zero-barrier register-resident path for canonical DeepSeek-V4.1 `head_dim == 512, half_rd == 32`.
    if (hd == 512u && p.half_rd == 32u) {
        device const float4* q4 = reinterpret_cast<device const float4*>(Q + ulong(h) * 512ul);
        float4 q0 = q4[lane];
        float4 q1 = q4[32u + lane];
        float4 q2 = q4[64u + lane];
        float4 q3 = q4[96u + lane];
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        float4 a2 = float4(0.0f);
        float4 a3 = float4(0.0f);
        float max_s = -1e30f;
        float sum_exp = 0.0f;

        // 1. Sliding window slots `[0..win_valid)` — 100% coalesced 128B `float4` reads, ZERO barriers!
        for (uint s = 0u; s < p.win_valid; ++s) {
            device const float4* kv4 = reinterpret_cast<device const float4*>(WindowKv + ulong(s) * 512ul);
            float4 k0 = kv4[lane];
            float4 k1 = kv4[32u + lane];
            float4 k2 = kv4[64u + lane];
            float4 k3 = kv4[96u + lane];
            float partial = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
            float score = simd_sum(partial) * p.scale;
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

        // 2. Sparse selected 1M compressed KV slots (`FP4 E2M1 + E4M3(G=16)`) — ZERO barriers!
        uint sc_sub = lane >> 2u; // 4 lanes x 4 floats = 16 floats = 1 E4M3 scale group!
        for (uint ci = 0u; ci < p.n_comp; ++ci) {
            int raw_idx = CompIdxs[ci];
            int slot = raw_idx - p.comp_offset;
            if (slot < 0 || uint(slot) >= p.comp_len) {
                continue;
            }
            device const uchar2* cp2 = reinterpret_cast<device const uchar2*>(CompPacked + ulong(slot) * 256ul);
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

            float partial = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3);
            float score = simd_sum(partial) * p.scale;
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

        // In-register inverse RoPE on tail 64 dims (`d = 448..511`, owned by lanes 16..31 of `a3`!).
        if (lane >= 16u) {
            uint r0 = (lane - 16u) * 2u;
            float2 sc0 = SinCos[r0];
            float2 sc1 = SinCos[r0 + 1u];
            float rx0 = a3.x * sc0.y + a3.y * sc0.x;
            float ry0 = -a3.x * sc0.x + a3.y * sc0.y;
            float rx1 = a3.z * sc1.y + a3.w * sc1.x;
            float ry1 = -a3.z * sc1.x + a3.w * sc1.y;
            a3 = float4(ds41_bf16_round(rx0), ds41_bf16_round(ry0),
                        ds41_bf16_round(rx1), ds41_bf16_round(ry1));
        }

        device float4* o4 = reinterpret_cast<device float4*>(OFlat + ulong(h) * 512ul);
        o4[lane] = a0;
        o4[32u + lane] = a1;
        o4[64u + lane] = a2;
        o4[96u + lane] = a3;
        return;
    }

    // General fallback for non-512 `head_dim <= 512` (still 1 SIMD group, zero barriers in KV loop).
    threadgroup float o_smem[512];
    device const float* q_h = Q + ulong(h) * ulong(hd);
    float qv[16];
    float av[16];
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        qv[j] = (d < hd) ? q_h[d] : 0.0f;
        av[j] = 0.0f;
    }
    float max_s = -1e30f;
    float sum_exp = 0.0f;
    for (uint s = 0u; s < p.win_valid; ++s) {
        device const float* kv = WindowKv + ulong(s) * ulong(hd);
        float kv_l[16];
        float partial = 0.0f;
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
        for (uint j = 0u; j < 16u; ++j) {
            av[j] = fma(av[j], alpha, w * kv_l[j]);
        }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    uint packed_row = hd >> 1u;
    uint scale_row = (hd + 15u) >> 4u;
    for (uint ci = 0u; ci < p.n_comp; ++ci) {
        int raw_idx = CompIdxs[ci];
        int slot = raw_idx - p.comp_offset;
        if (slot < 0 || uint(slot) >= p.comp_len) {
            continue;
        }
        device const uchar* cp = CompPacked + ulong(slot) * ulong(packed_row);
        device const uchar* cs = CompScales + ulong(slot) * ulong(scale_row);
        float kv_l[16];
        float partial = 0.0f;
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
        for (uint j = 0u; j < 16u; ++j) {
            av[j] = fma(av[j], alpha, w * kv_l[j]);
        }
        sum_exp = fma(sum_exp, alpha, w);
        max_s = new_max;
    }
    sum_exp += exp(AttnSink[h] - max_s);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        if (d < hd) {
            o_smem[d] = ds41_bf16_round(av[j] * inv_sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rd = p.half_rd * 2u;
    uint tail_start = hd - rd;
    for (uint i = lane; i < p.half_rd; i += 32u) {
        float2 sc = SinCos[i];
        float x0 = o_smem[tail_start + 2u * i];
        float x1 = o_smem[tail_start + 2u * i + 1u];
        o_smem[tail_start + 2u * i] = ds41_bf16_round(x0 * sc.y + x1 * sc.x);
        o_smem[tail_start + 2u * i + 1u] = ds41_bf16_round(-x0 * sc.x + x1 * sc.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o_dst = OFlat + ulong(h) * ulong(hd);
    for (uint j = 0u; j < 16u; ++j) {
        uint d = j * 32u + lane;
        if (d < hd) {
            o_dst[d] = o_smem[d];
        }
    }
}

// 1 threadgroup x 32 SIMD lanes: parallel MoE router scoring + deterministic SIMD top-k selection.
kernel void tv_ds41_gate_topk_route(
    device const float* RawScores [[buffer(0)]],
    device const float* GateBias [[buffer(1)]],
    device uint* OutIds [[buffer(2)]],
    device float* OutWeights [[buffer(3)]],
    constant Ds41GateTopkParams& p [[buffer(4)]],
    uint lane [[thread_position_in_threadgroup]])
{
    threadgroup float scores[512];
    threadgroup uint picked[16];
    uint n = min(p.n_experts, 512u);
    float local_max = -INFINITY;
    for (uint i = lane; i < n; i += 32u) {
        float v = RawScores[i] * p.inv_temp;
        float sc;
        if (p.scoring_mode == 1u) {
            sc = 1.0f / (1.0f + exp(-v));
        } else {
            float sp = (v > 20.0f) ? v : ((v < -20.0f) ? exp(v) : log(1.0f + exp(v)));
            sc = sqrt(sp);
        }
        scores[i] = sc;
        local_max = max(local_max, sc);
    }
    if (p.scoring_mode == 2u) {
        float g_max = simd_max(local_max);
        float l_sum = 0.0f;
        for (uint i = lane; i < n; i += 32u) {
            float e = exp(scores[i] - g_max);
            scores[i] = e;
            l_sum += e;
        }
        float inv_s = 1.0f / simd_sum(l_sum);
        for (uint i = lane; i < n; i += 32u) {
            scores[i] *= inv_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k = min(p.top_k, min(n, 16u));
    float w_sum = 0.0f;
    for (uint r = 0u; r < k; ++r) {
        uint best_i = 0xFFFFFFFFu;
        float best_b = -INFINITY;
        for (uint i = lane; i < n; i += 32u) {
            bool used = false;
            for (uint p_i = 0u; p_i < r; ++p_i) {
                if (picked[p_i] == i) {
                    used = true;
                    break;
                }
            }
            if (used) {
                continue;
            }
            float bv = scores[i] + GateBias[i];
            if (bv > best_b || (bv == best_b && i < best_i)) {
                best_b = bv;
                best_i = i;
            }
        }
        float g_max = simd_max(best_b);
        uint cand = (best_b == g_max) ? best_i : 0xFFFFFFFFu;
        uint win_i = simd_min(cand);
        if (lane == 0u) {
            picked[r] = win_i;
            OutIds[r] = win_i;
            float ws = scores[win_i];
            OutWeights[r] = ws;
            w_sum += ws;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float denom = (p.norm_topk_prob != 0u && k > 1u) ? (w_sum + 1e-20f) : 1.0f;
        for (uint r = 0u; r < k; ++r) {
            OutWeights[r] = (OutWeights[r] / denom) * p.routed_scaling;
        }
    }
}
"#;
