//! Apple Silicon Metal GPU INT4 (g32 packed nibble, 3.55x compression vs FP16) & OCP FP8 E4M3
//! KV-cache quantization kernels, fused online-softmax GQA decode kernels, and single-dispatch
//! `B=1` fused `residual + RMSNorm + SwiGLU` mega-kernel (`P2-8`).

use tensvode_core_error::{CoreError, CoreResult};

/// Group size for INT4 KV cache quantization (32 elements -> 16 packed nibble bytes + 1 FP16 scale).
pub const KV_INT4_GROUP_ELEMS: usize = 32;
/// Wire bytes per 32-element INT4 KV group (`16` nibble bytes + `2` FP16 scale bytes = 18 B, 3.55x vs FP16).
pub const KV_INT4_GROUP_BYTES: usize = 18;

/// Embedded Metal Shading Language source for FP8 E4M3 KV, INT4 g32 KV, and fused `B=1` decode.
pub const MSL_QWEN4_KV_QUANT_AND_FUSED_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct KvQuantPackParams {
    uint n_kv_heads;
    uint seq_len;
    uint head_dim;
};

struct GqaQuantAttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint seq_len;
    uint head_dim;
    float scale;
};

struct FusedResNormSwiGluParams {
    uint hidden_dim;
    float eps;
};

// Exact OCP FP8 E4M3 (1 sign, 4 exp bias=7, 3 mantissa, max=448.0, no inf) encode/decode.
inline uchar float_to_fp8_e4m3(float x) {
    uint sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = fabs(x);
    if (ax >= 448.0f) {
        return uchar(sign | 0x7Eu);
    }
    if (ax < 0.001953125f) { // < 2^-9
        return uchar(sign);
    }
    if (ax < 0.015625f) { // subnormal (< 2^-6): step = 2^-9
        uint m = uint(rint(ax * 512.0f));
        m = min(m, 7u);
        return uchar(sign | m);
    }
    uint bits = as_type<uint>(ax);
    int exp_unbiased = int((bits >> 23u) & 0xFFu) - 127;
    int e4 = exp_unbiased + 7;
    uint mant3 = (bits >> 20u) & 0x7u;
    uint round_bit = (bits >> 19u) & 0x1u;
    mant3 += round_bit;
    if (mant3 >= 8u) {
        mant3 = 0u;
        e4 += 1;
    }
    if (e4 >= 15) {
        if (mant3 >= 7u) {
            return uchar(sign | 0x7Eu); // clamp max finite 448.0
        }
        e4 = 15;
    }
    if (e4 <= 0) {
        return uchar(sign);
    }
    return uchar(sign | (uint(e4) << 3u) | mant3);
}

inline float fp8_e4m3_to_float(uchar v) {
    uint s = (uint(v) >> 7u) & 1u;
    uint e = (uint(v) >> 3u) & 0xFu;
    uint m = uint(v) & 0x7u;
    float mag;
    if (e == 0u) {
        mag = float(m) * (1.0f / 512.0f);
    } else if (e == 15u && m == 7u) {
        mag = 448.0f;
    } else {
        mag = ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    }
    return s != 0u ? -mag : mag;
}

// 1) Pack FP32 [n_kv_heads, seq_len, head_dim] into per-(head, token) FP8 E4M3 + FP16 scale.
kernel void tv_msl_kv_quant_pack_fp8_e4m3(
    device const float* In [[buffer(0)]],
    device uchar* OutBytes [[buffer(1)]],
    device half* OutScales [[buffer(2)]],
    constant KvQuantPackParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint kvh = tgid.y;
    uint t = tgid.x;
    if (kvh >= p.n_kv_heads || t >= p.seq_len) return;
    uint row_idx = kvh * p.seq_len + t;
    uint base = row_idx * p.head_dim;

    float local_max = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        local_max = fmax(local_max, fabs(In[base + d]));
    }
    float row_max = simd_max(local_max);
    float scale = fmax(row_max / 448.0f, 1e-6f);
    float inv_scale = 1.0f / scale;
    if (lane == 0u) {
        OutScales[row_idx] = half(scale);
    }
    for (uint d = lane; d < p.head_dim; d += 32u) {
        OutBytes[base + d] = float_to_fp8_e4m3(In[base + d] * inv_scale);
    }
}

// 2) Online-softmax SIMD-group GQA decode reading OCP FP8 E4M3 K/V directly in registers.
kernel void tv_msl_gqa_attn_fp8_e4m3_kv(
    device const float* Q [[buffer(0)]],
    device const uchar* K_fp8 [[buffer(1)]],
    device const half* K_scales [[buffer(2)]],
    device const uchar* V_fp8 [[buffer(3)]],
    device const half* V_scales [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant GqaQuantAttnParams& p [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (head >= p.n_heads) return;
    uint group = p.n_heads / p.n_kv_heads;
    uint kvh = head / group;
    uint q_base = head * p.head_dim;
    uint elems_per_lane = (p.head_dim + 31u) / 32u;

    float q_reg[8];
    float o_reg[8];
    for (uint r = 0u; r < elems_per_lane; ++r) {
        uint d = r * 32u + lane;
        q_reg[r] = (d < p.head_dim) ? Q[q_base + d] : 0.0f;
        o_reg[r] = 0.0f;
    }

    float m_prev = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        uint row_idx = kvh * p.seq_len + t;
        uint kv_base = row_idx * p.head_dim;
        float ks = float(K_scales[row_idx]);
        float vs = float(V_scales[row_idx]);

        float dot = 0.0f;
        for (uint r = 0u; r < elems_per_lane; ++r) {
            uint d = r * 32u + lane;
            if (d < p.head_dim) {
                float kf = fp8_e4m3_to_float(K_fp8[kv_base + d]) * ks;
                dot = fma(q_reg[r], kf, dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = fmax(m_prev, score);
        float alpha = exp(m_prev - m_new);
        float w = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        for (uint r = 0u; r < elems_per_lane; ++r) {
            uint d = r * 32u + lane;
            if (d < p.head_dim) {
                float vf = fp8_e4m3_to_float(V_fp8[kv_base + d]) * vs;
                o_reg[r] = o_reg[r] * alpha + w * vf;
            }
        }
        m_prev = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint r = 0u; r < elems_per_lane; ++r) {
        uint d = r * 32u + lane;
        if (d < p.head_dim) {
            Out[q_base + d] = o_reg[r] * inv_l;
        }
    }
}

// 3) Pack FP32 [n_kv_heads, seq_len, head_dim] into g32 symmetric INT4 packed nibbles
//    (16 nibble bytes + 1 half scale per 32 elements -> 3.55x compression vs FP16).
kernel void tv_msl_kv_quant_pack_int4_g32(
    device const float* In [[buffer(0)]],
    device uchar* OutNibbles [[buffer(1)]],
    device half* OutScales [[buffer(2)]],
    constant KvQuantPackParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint groups_per_row = p.head_dim / 32u;
    uint g = tgid.x;
    uint t = tgid.y;
    uint kvh = tgid.z;
    if (kvh >= p.n_kv_heads || t >= p.seq_len || g >= groups_per_row) return;

    uint row_idx = kvh * p.seq_len + t;
    uint g_idx = row_idx * groups_per_row + g;
    uint in_base = row_idx * p.head_dim + g * 32u;

    float v = In[in_base + lane];
    float gmax = simd_max(fabs(v));
    float scale = fmax(gmax / 7.0f, 1e-6f);
    float inv_scale = 1.0f / scale;
    if (lane == 0u) {
        OutScales[g_idx] = half(scale);
    }

    int q = clamp(int(rint(v * inv_scale)), -7, 7) + 8; // 1..15
    int q_hi = simd_shuffle_down(q, 16u);
    if (lane < 16u) {
        OutNibbles[g_idx * 16u + lane] = uchar((q & 0xF) | ((q_hi & 0xF) << 4));
    }
}

// 4) Online-softmax SIMD-group GQA decode reading packed g32 INT4 K/V directly in registers.
kernel void tv_msl_gqa_attn_int4_kv(
    device const float* Q [[buffer(0)]],
    device const uchar* K_nib [[buffer(1)]],
    device const half* K_scales [[buffer(2)]],
    device const uchar* V_nib [[buffer(3)]],
    device const half* V_scales [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant GqaQuantAttnParams& p [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (head >= p.n_heads) return;
    uint group = p.n_heads / p.n_kv_heads;
    uint kvh = head / group;
    uint q_base = head * p.head_dim;
    uint groups_per_row = p.head_dim / 32u;
    uint lane_half = lane & 15u;
    uint is_hi = (lane >= 16u) ? 1u : 0u;

    float q_reg[8];
    float o_reg[8];
    for (uint g = 0u; g < groups_per_row; ++g) {
        q_reg[g] = Q[q_base + g * 32u + lane];
        o_reg[g] = 0.0f;
    }

    float m_prev = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        uint row_idx = kvh * p.seq_len + t;
        uint g_base = row_idx * groups_per_row;

        float dot = 0.0f;
        for (uint g = 0u; g < groups_per_row; ++g) {
            uint gi = g_base + g;
            float ks = float(K_scales[gi]);
            uchar packed = K_nib[gi * 16u + lane_half];
            int qk = int(is_hi != 0u ? (packed >> 4u) : (packed & 0xFu)) - 8;
            dot = fma(q_reg[g], float(qk) * ks, dot);
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = fmax(m_prev, score);
        float alpha = exp(m_prev - m_new);
        float w = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        for (uint g = 0u; g < groups_per_row; ++g) {
            uint gi = g_base + g;
            float vs = float(V_scales[gi]);
            uchar packed = V_nib[gi * 16u + lane_half];
            int qv = int(is_hi != 0u ? (packed >> 4u) : (packed & 0xFu)) - 8;
            o_reg[g] = o_reg[g] * alpha + w * (float(qv) * vs);
        }
        m_prev = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint g = 0u; g < groups_per_row; ++g) {
        Out[q_base + g * 32u + lane] = o_reg[g] * inv_l;
    }
}

// 5) Single-dispatch B=1 decode mega-kernel fusing residual_add + RMSNorm + SwiGLU(gate, up)
//    without writing intermediate normalized activations back to DRAM.
kernel void tv_msl_fused_residual_rmsnorm_swiglu(
    device const float* Residual [[buffer(0)]],
    device const float* Delta [[buffer(1)]],
    device const float* NormW [[buffer(2)]],
    device const float* GateIn [[buffer(3)]],
    device const float* UpIn [[buffer(4)]],
    device float* ResidualOut [[buffer(5)]],
    device float* NormOut [[buffer(6)]],
    device float* SwiGluOut [[buffer(7)]],
    constant FusedResNormSwiGluParams& p [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partial_sq[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;

    float sq = 0.0f;
    for (uint i = tid; i < p.hidden_dim; i += tg_size) {
        float h = Residual[i] + Delta[i];
        ResidualOut[i] = h;
        sq = fma(h, h, sq);
    }
    float sg_sum = simd_sum(sq);
    if (lane == 0u && sg < 8u) {
        partial_sq[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    uint num_sg = (tg_size + 31u) / 32u;
    for (uint s = 0u; s < num_sg; ++s) {
        total_sq += partial_sq[s];
    }
    float inv_rms = rsqrt(total_sq / float(p.hidden_dim) + p.eps);

    for (uint i = tid; i < p.hidden_dim; i += tg_size) {
        float n = ResidualOut[i] * inv_rms * NormW[i];
        NormOut[i] = n;
        float g = GateIn[i];
        float silu_g = g / (1.0f + exp(-g));
        SwiGluOut[i] = silu_g * UpIn[i];
    }
}

// ============================================================================
// Resident Qwen4 FullAttn Quantized KV Kernels (FP8 E4M3 / INT8 / INT4 g32)
// ============================================================================
struct Q4rQuantGqaParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos;
    uint max_seq_len;
    uint fused_q_gate;
    float eps;
    float rope_theta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float q4r_kv_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// 6) Resident QKNorm + Partial RoPE + QGate + FP8 E4M3 KV store at `pos`.
kernel void tv_q4r_gqa_qknorm_rope_kv_store_fp8(
    device const float* QFull [[buffer(0)]],
    device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]],
    device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]],
    device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]],
    device uchar* KCache [[buffer(7)]],
    device half* KScales [[buffer(8)]],
    device uchar* VCache [[buffer(9)]],
    device half* VScales [[buffer(10)]],
    constant Q4rQuantGqaParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_vec[256];
    threadgroup float tg_red[256];
    uint hd = p.head_dim;
    if (tgid < p.num_q_heads) {
        uint h = tgid, src_stride = (p.fused_q_gate != 0u) ? (2u * hd) : hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[h * src_stride + tid];
            tg_vec[tid] = v; sq = v * v;
            if (p.fused_q_gate != 0u) { QGate[h * hd + tid] = QFull[h * src_stride + hd + tid]; }
        }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            QRot[h * hd + tid] = out_val;
        }
    } else if (tgid < p.num_q_heads + p.num_kv_heads) {
        uint kvh = tgid - p.num_q_heads;
        float sq = 0.0f;
        if (tid < hd) { float v = KCur[kvh * hd + tid]; tg_vec[tid] = v; sq = v * v; }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_val = 0.0f;
        if (tid < hd) {
            k_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
        }
        tg_red[tid] = fabs(k_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] = fmax(tg_red[tid], tg_red[tid + s]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ks = fmax(tg_red[0] / 448.0f, 1e-6f);
        ulong row_idx = ulong(kvh) * ulong(p.max_seq_len) + ulong(p.pos);
        if (tid == 0u) { KScales[row_idx] = half(ks); }
        if (tid < hd) { KCache[row_idx * ulong(hd) + ulong(tid)] = float_to_fp8_e4m3(k_val / ks); }

        float v_val = (tid < hd) ? VCur[kvh * hd + tid] : 0.0f;
        tg_red[tid] = fabs(v_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] = fmax(tg_red[tid], tg_red[tid + s]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float vs = fmax(tg_red[0] / 448.0f, 1e-6f);
        if (tid == 0u) { VScales[row_idx] = half(vs); }
        if (tid < hd) { VCache[row_idx * ulong(hd) + ulong(tid)] = float_to_fp8_e4m3(v_val / vs); }
    }
}

// 7) Resident QKNorm + Partial RoPE + QGate + symmetric INT8 KV store at `pos`.
kernel void tv_q4r_gqa_qknorm_rope_kv_store_int8(
    device const float* QFull [[buffer(0)]],
    device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]],
    device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]],
    device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]],
    device char* KCache [[buffer(7)]],
    device half* KScales [[buffer(8)]],
    device char* VCache [[buffer(9)]],
    device half* VScales [[buffer(10)]],
    constant Q4rQuantGqaParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_vec[256];
    threadgroup float tg_red[256];
    uint hd = p.head_dim;
    if (tgid < p.num_q_heads) {
        uint h = tgid, src_stride = (p.fused_q_gate != 0u) ? (2u * hd) : hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[h * src_stride + tid];
            tg_vec[tid] = v; sq = v * v;
            if (p.fused_q_gate != 0u) { QGate[h * hd + tid] = QFull[h * src_stride + hd + tid]; }
        }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            QRot[h * hd + tid] = out_val;
        }
    } else if (tgid < p.num_q_heads + p.num_kv_heads) {
        uint kvh = tgid - p.num_q_heads;
        float sq = 0.0f;
        if (tid < hd) { float v = KCur[kvh * hd + tid]; tg_vec[tid] = v; sq = v * v; }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_val = 0.0f;
        if (tid < hd) {
            k_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
        }
        tg_red[tid] = fabs(k_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] = fmax(tg_red[tid], tg_red[tid + s]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ks = fmax(tg_red[0] / 127.0f, 1e-6f);
        ulong row_idx = ulong(kvh) * ulong(p.max_seq_len) + ulong(p.pos);
        if (tid == 0u) { KScales[row_idx] = half(ks); }
        if (tid < hd) { KCache[row_idx * ulong(hd) + ulong(tid)] = char(clamp(int(rint(k_val / ks)), -127, 127)); }

        float v_val = (tid < hd) ? VCur[kvh * hd + tid] : 0.0f;
        tg_red[tid] = fabs(v_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] = fmax(tg_red[tid], tg_red[tid + s]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float vs = fmax(tg_red[0] / 127.0f, 1e-6f);
        if (tid == 0u) { VScales[row_idx] = half(vs); }
        if (tid < hd) { VCache[row_idx * ulong(hd) + ulong(tid)] = char(clamp(int(rint(v_val / vs)), -127, 127)); }
    }
}

// 8) Resident QKNorm + Partial RoPE + QGate + g32 packed INT4 KV store at `pos` (hd % 32 == 0).
kernel void tv_q4r_gqa_qknorm_rope_kv_store_int4(
    device const float* QFull [[buffer(0)]],
    device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]],
    device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]],
    device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]],
    device uchar* KCache [[buffer(7)]],
    device half* KScales [[buffer(8)]],
    device uchar* VCache [[buffer(9)]],
    device half* VScales [[buffer(10)]],
    constant Q4rQuantGqaParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_vec[256];
    threadgroup float tg_red[256];
    uint hd = p.head_dim;
    if (tgid < p.num_q_heads) {
        uint h = tgid, src_stride = (p.fused_q_gate != 0u) ? (2u * hd) : hd;
        float sq = 0.0f;
        if (tid < hd) {
            float v = QFull[h * src_stride + tid];
            tg_vec[tid] = v; sq = v * v;
            if (p.fused_q_gate != 0u) { QGate[h * hd + tid] = QFull[h * src_stride + hd + tid]; }
        }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * QNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float out_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            QRot[h * hd + tid] = out_val;
        }
    } else if (tgid < p.num_q_heads + p.num_kv_heads) {
        uint kvh = tgid - p.num_q_heads;
        float sq = 0.0f;
        if (tid < hd) { float v = KCur[kvh * hd + tid]; tg_vec[tid] = v; sq = v * v; }
        tg_red[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_rms = rsqrt(tg_red[0] / float(hd) + p.eps);
        if (tid < hd) { tg_vec[tid] = tg_vec[tid] * inv_rms * KNorm[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float k_val = tg_vec[tid];
            if (tid < p.rotary_dim) {
                uint pair = tid & ~1u;
                float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
            }
            uint g = tid >> 5u;
            uint lane = tid & 31u;
            uint groups = hd >> 5u;
            ulong row_idx = ulong(kvh) * ulong(p.max_seq_len) + ulong(p.pos);
            ulong g_idx = row_idx * ulong(groups) + ulong(g);

            float kmax = simd_max(fabs(k_val));
            float ks = fmax(kmax / 7.0f, 1e-6f);
            if (lane == 0u) { KScales[g_idx] = half(ks); }
            int qk = clamp(int(rint(k_val / ks)), -7, 7) + 8;
            int qk_hi = simd_shuffle_down(qk, 16u);
            if (lane < 16u) {
                KCache[g_idx * 16ul + ulong(lane)] = uchar((qk & 0xF) | ((qk_hi & 0xF) << 4));
            }

            float v_val = VCur[kvh * hd + tid];
            float vmax = simd_max(fabs(v_val));
            float vs = fmax(vmax / 7.0f, 1e-6f);
            if (lane == 0u) { VScales[g_idx] = half(vs); }
            int qv = clamp(int(rint(v_val / vs)), -7, 7) + 8;
            int qv_hi = simd_shuffle_down(qv, 16u);
            if (lane < 16u) {
                VCache[g_idx * 16ul + ulong(lane)] = uchar((qv & 0xF) | ((qv_hi & 0xF) << 4));
            }
        }
    }
}

// 9) 4-SIMD-group online-softmax GQA decode reading FP8 E4M3 K/V + QGate sigmoid.
kernel void tv_q4r_gqa_decode_attn_fp8_gated(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const uchar* KCache [[buffer(2)]],
    device const half* KScales [[buffer(3)]],
    device const uchar* VCache [[buffer(4)]],
    device const half* VScales [[buffer(5)]],
    device float* AttnCtx [[buffer(6)]],
    constant Q4rQuantGqaParams& p [[buffer(7)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len = p.pos + 1u;
    float scale = rsqrt(float(hd));
    threadgroup float tg_q[256], tg_m[4], tg_l[4], tg_o[4 * 256];
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[qh * hd + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg = tid >> 5u, lane = tid & 31u, ob = sg * 256u;
    uint chunks = (hd + 31u) >> 5u;
    float q_reg[8], o_sg[8];
    for (uint c = 0u; c < 8u; ++c) {
        uint d = lane + c * 32u;
        q_reg[c] = (d < hd) ? tg_q[d] : 0.0f;
        o_sg[c] = 0.0f;
    }
    float m_sg = -INFINITY, l_sg = 0.0f;
    ulong kvh_row_base = ulong(kvh) * ulong(p.max_seq_len);
    for (uint t = sg; t < seq_len; t += 4u) {
        ulong row_idx = kvh_row_base + ulong(t);
        ulong row_off = row_idx * ulong(hd);
        float ks = float(KScales[row_idx]);
        float vs = float(VScales[row_idx]);
        float dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { dot = fma(q_reg[c], fp8_e4m3_to_float(KCache[row_off + ulong(d)]) * ks, dot); }
        }
        float score = simd_sum(dot) * scale;
        float m_new = max(m_sg, score);
        float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        float beta = exp(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) {
                float vf = fp8_e4m3_to_float(VCache[row_off + ulong(d)]) * vs;
                o_sg[c] = fma(beta, vf, o_sg[c] * alpha);
            }
        }
        m_sg = m_new;
    }
    if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        if (d < hd) { tg_o[ob + d] = o_sg[c]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_global = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) { m_global = max(m_global, tg_m[s]); } }
    float denom = 0.0f, w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = exp(tg_m[s] - m_global); denom += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w_s[s], tg_o[s * 256u + d], acc); }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) { val *= q4r_kv_sigmoid(QGate[qh * hd + d]); }
        AttnCtx[qh * hd + d] = val;
    }
}

// 10) 4-SIMD-group online-softmax GQA decode reading symmetric INT8 K/V + QGate sigmoid.
kernel void tv_q4r_gqa_decode_attn_int8_gated(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const char* KCache [[buffer(2)]],
    device const half* KScales [[buffer(3)]],
    device const char* VCache [[buffer(4)]],
    device const half* VScales [[buffer(5)]],
    device float* AttnCtx [[buffer(6)]],
    constant Q4rQuantGqaParams& p [[buffer(7)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len = p.pos + 1u;
    float scale = rsqrt(float(hd));
    threadgroup float tg_q[256], tg_m[4], tg_l[4], tg_o[4 * 256];
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[qh * hd + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg = tid >> 5u, lane = tid & 31u, ob = sg * 256u;
    uint chunks = (hd + 31u) >> 5u;
    float q_reg[8], o_sg[8];
    for (uint c = 0u; c < 8u; ++c) {
        uint d = lane + c * 32u;
        q_reg[c] = (d < hd) ? tg_q[d] : 0.0f;
        o_sg[c] = 0.0f;
    }
    float m_sg = -INFINITY, l_sg = 0.0f;
    ulong kvh_row_base = ulong(kvh) * ulong(p.max_seq_len);
    for (uint t = sg; t < seq_len; t += 4u) {
        ulong row_idx = kvh_row_base + ulong(t);
        ulong row_off = row_idx * ulong(hd);
        float ks = float(KScales[row_idx]);
        float vs = float(VScales[row_idx]);
        float dot = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { dot = fma(q_reg[c], float(KCache[row_off + ulong(d)]) * ks, dot); }
        }
        float score = simd_sum(dot) * scale;
        float m_new = max(m_sg, score);
        float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        float beta = exp(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) {
                float vf = float(VCache[row_off + ulong(d)]) * vs;
                o_sg[c] = fma(beta, vf, o_sg[c] * alpha);
            }
        }
        m_sg = m_new;
    }
    if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
    for (uint c = 0u; c < chunks; ++c) {
        uint d = lane + c * 32u;
        if (d < hd) { tg_o[ob + d] = o_sg[c]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_global = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) { m_global = max(m_global, tg_m[s]); } }
    float denom = 0.0f, w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = exp(tg_m[s] - m_global); denom += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w_s[s], tg_o[s * 256u + d], acc); }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) { val *= q4r_kv_sigmoid(QGate[qh * hd + d]); }
        AttnCtx[qh * hd + d] = val;
    }
}

// 11) 4-SIMD-group online-softmax GQA decode reading packed g32 INT4 K/V + QGate sigmoid.
kernel void tv_q4r_gqa_decode_attn_int4_gated(
    device const float* QRot [[buffer(0)]],
    device const float* QGate [[buffer(1)]],
    device const uchar* KCache [[buffer(2)]],
    device const half* KScales [[buffer(3)]],
    device const uchar* VCache [[buffer(4)]],
    device const half* VScales [[buffer(5)]],
    device float* AttnCtx [[buffer(6)]],
    constant Q4rQuantGqaParams& p [[buffer(7)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (qh >= p.num_q_heads) { return; }
    uint hd = p.head_dim;
    uint groups = hd >> 5u;
    uint kvh = min(qh / max(p.num_q_heads / p.num_kv_heads, 1u), p.num_kv_heads - 1u);
    uint seq_len = p.pos + 1u;
    float scale = rsqrt(float(hd));
    threadgroup float tg_q[256], tg_m[4], tg_l[4], tg_o[4 * 256];
    for (uint d = tid; d < hd; d += 128u) { tg_q[d] = QRot[qh * hd + d]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg = tid >> 5u, lane = tid & 31u, ob = sg * 256u;
    uint lane_half = lane & 15u;
    bool is_hi = (lane >= 16u);
    float q_reg[8], o_sg[8];
    for (uint g = 0u; g < groups; ++g) {
        q_reg[g] = tg_q[g * 32u + lane];
        o_sg[g] = 0.0f;
    }
    float m_sg = -INFINITY, l_sg = 0.0f;
    ulong kvh_row_base = ulong(kvh) * ulong(p.max_seq_len);
    for (uint t = sg; t < seq_len; t += 4u) {
        ulong g_base = (kvh_row_base + ulong(t)) * ulong(groups);
        float dot = 0.0f;
        for (uint g = 0u; g < groups; ++g) {
            ulong gi = g_base + ulong(g);
            float ks = float(KScales[gi]);
            uchar packed = KCache[gi * 16ul + ulong(lane_half)];
            int qk = int(is_hi ? (packed >> 4u) : (packed & 0xFu)) - 8;
            dot = fma(q_reg[g], float(qk) * ks, dot);
        }
        float score = simd_sum(dot) * scale;
        float m_new = max(m_sg, score);
        float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        float beta = exp(score - m_new);
        l_sg = l_sg * alpha + beta;
        for (uint g = 0u; g < groups; ++g) {
            ulong gi = g_base + ulong(g);
            float vs = float(VScales[gi]);
            uchar packed = VCache[gi * 16ul + ulong(lane_half)];
            int qv = int(is_hi ? (packed >> 4u) : (packed & 0xFu)) - 8;
            o_sg[g] = fma(beta, float(qv) * vs, o_sg[g] * alpha);
        }
        m_sg = m_new;
    }
    if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
    for (uint g = 0u; g < groups; ++g) {
        tg_o[ob + g * 32u + lane] = o_sg[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_global = -INFINITY;
    for (uint s = 0u; s < 4u; ++s) { if (tg_l[s] > 0.0f) { m_global = max(m_global, tg_m[s]); } }
    float denom = 0.0f, w_s[4];
    for (uint s = 0u; s < 4u; ++s) {
        if (tg_l[s] > 0.0f) { w_s[s] = exp(tg_m[s] - m_global); denom += w_s[s] * tg_l[s]; }
        else { w_s[s] = 0.0f; }
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) { acc = fma(w_s[s], tg_o[s * 256u + d], acc); }
        float val = acc * inv_denom;
        if (p.fused_q_gate != 0u) { val *= q4r_kv_sigmoid(QGate[qh * hd + d]); }
        AttnCtx[qh * hd + d] = val;
    }
}
"#;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use super::*;
    use core::ffi::c_void;
    use std::sync::OnceLock;

    use crate::metal_gpu_exec::imp::MtlSize;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue,
        MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
        MTLResourceOptions,
    };
    use tensvode_core_types::DeviceId;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KvQuantPackParams {
        n_kv_heads: u32,
        seq_len: u32,
        head_dim: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaQuantAttnParams {
        n_heads: u32,
        n_kv_heads: u32,
        seq_len: u32,
        head_dim: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FusedResNormSwiGluParams {
        hidden_dim: u32,
        eps: f32,
    }

    struct MetalKvQuantExecutor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pack_fp8_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        attn_fp8_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pack_int4_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        attn_int4_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        fused_res_norm_swiglu_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    // SAFETY: Metal device, command queue, and immutable PSOs are thread-safe per Apple docs.
    unsafe impl Send for MetalKvQuantExecutor {}
    // SAFETY: All commands allocate fresh command buffers from the thread-safe queue.
    unsafe impl Sync for MetalKvQuantExecutor {}

    static GLOBAL_KV_QUANT_EXEC: OnceLock<CoreResult<MetalKvQuantExecutor>> = OnceLock::new();

    fn compile_pso(
        device: &ProtocolObject<dyn MTLDevice>,
        lib: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let fn_name = NSString::from_str(name);
        let func = lib
            .newFunctionWithName(&fn_name)
            .ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Metal KV quant kernel function missing in compiled library",
            })?;
        device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "failed creating Metal KV quant compute PSO",
            })
    }

    fn alloc_shared(
        device: &ProtocolObject<dyn MTLDevice>,
        len: usize,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        device
            .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newBufferWithLength returned nil",
            })
    }

    fn upload_f32(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[f32],
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let bytes = core::mem::size_of_val(data);
        let buf = alloc_shared(device, bytes)?;
        if !data.is_empty() {
            let dst = buf.contents().as_ptr().cast::<f32>();
            // SAFETY: `buf` has at least `bytes` capacity in StorageModeShared.
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
        }
        Ok(buf)
    }

    fn read_f32(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; count];
        if count > 0 {
            let src = buf.contents().as_ptr().cast::<f32>();
            // SAFETY: Command buffer has completed and `buf` holds at least `count` f32 elements.
            unsafe {
                core::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), count);
            }
        }
        out
    }

    fn check_cmd(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> CoreResult<()> {
        if cmd.status() == MTLCommandBufferStatus::Error {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Metal KV quant command buffer execution failed",
            });
        }
        Ok(())
    }

    impl MetalKvQuantExecutor {
        fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let src = NSString::from_str(MSL_QWEN4_KV_QUANT_AND_FUSED_SOURCE);
            let lib = device
                .newLibraryWithSource_options_error(&src, None)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "failed compiling MSL_QWEN4_KV_QUANT_AND_FUSED_SOURCE",
                })?;
            Ok(Self {
                pack_fp8_pso: compile_pso(&device, &lib, "tv_msl_kv_quant_pack_fp8_e4m3")?,
                attn_fp8_pso: compile_pso(&device, &lib, "tv_msl_gqa_attn_fp8_e4m3_kv")?,
                pack_int4_pso: compile_pso(&device, &lib, "tv_msl_kv_quant_pack_int4_g32")?,
                attn_int4_pso: compile_pso(&device, &lib, "tv_msl_gqa_attn_int4_kv")?,
                fused_res_norm_swiglu_pso: compile_pso(
                    &device,
                    &lib,
                    "tv_msl_fused_residual_rmsnorm_swiglu",
                )?,
                device,
                queue,
            })
        }

        fn global() -> CoreResult<&'static Self> {
            match GLOBAL_KV_QUANT_EXEC.get_or_init(Self::new) {
                Ok(exec) => Ok(exec),
                Err(e) => Err(e.clone()),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_fp8_kv_attn(
        q: &[f32],
        k_fp32: &[f32],
        v_fp32: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> CoreResult<(Vec<f32>, usize)> {
        if head_dim == 0
            || head_dim > 256
            || n_heads == 0
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
        {
            return Err(CoreError::InvalidLayout(
                "invalid GQA dimensions for FP8 E4M3 KV attention",
            ));
        }
        let exec = MetalKvQuantExecutor::global()?;
        let buf_q = upload_f32(&exec.device, q)?;
        let buf_k_in = upload_f32(&exec.device, k_fp32)?;
        let buf_v_in = upload_f32(&exec.device, v_fp32)?;

        let kv_elems = n_kv_heads * seq_len * head_dim;
        let kv_rows = n_kv_heads * seq_len;
        let k_bytes = alloc_shared(&exec.device, kv_elems)?;
        let k_scales = alloc_shared(&exec.device, kv_rows * 2)?;
        let v_bytes = alloc_shared(&exec.device, kv_elems)?;
        let v_scales = alloc_shared(&exec.device, kv_rows * 2)?;
        let buf_out = alloc_shared(&exec.device, n_heads * head_dim * 4)?;

        let pack_params = KvQuantPackParams {
            n_kv_heads: n_kv_heads as u32,
            seq_len: seq_len as u32,
            head_dim: head_dim as u32,
        };
        let attn_params = GqaQuantAttnParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            seq_len: seq_len as u32,
            head_dim: head_dim as u32,
            scale: 1.0_f32 / (head_dim as f32).sqrt(),
        };

        let cmd = exec.queue.commandBuffer().ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "commandBuffer returned nil",
        })?;
        // SAFETY: Valid active Metal command buffer.
        let enc: Option<Retained<AnyObject>> = unsafe { msg_send![&*cmd, computeCommandEncoder] };
        let enc = enc.ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "computeCommandEncoder returned nil",
        })?;

        let pack_tg = MtlSize {
            width: seq_len,
            height: n_kv_heads,
            depth: 1,
        };
        let tptg32 = MtlSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        let attn_tg = MtlSize {
            width: n_heads,
            height: 1,
            depth: 1,
        };

        // SAFETY: All buffers and stack params remain live through waitUntilCompleted.
        unsafe {
            let _: () = msg_send![&*enc, setComputePipelineState: &*exec.pack_fp8_pso];
            let _: () = msg_send![&*enc, setBuffer: &*buf_k_in, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_bytes, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&pack_params).cast::<c_void>(), length: core::mem::size_of::<KvQuantPackParams>(), atIndex: 3_usize];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: pack_tg, threadsPerThreadgroup: tptg32];

            let _: () = msg_send![&*enc, setBuffer: &*buf_v_in, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_bytes, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: pack_tg, threadsPerThreadgroup: tptg32];

            let _: () = msg_send![&*enc, setComputePipelineState: &*exec.attn_fp8_pso];
            let _: () = msg_send![&*enc, setBuffer: &*buf_q, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_bytes, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_bytes, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_scales, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![&*enc, setBuffer: &*buf_out, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&attn_params).cast::<c_void>(), length: core::mem::size_of::<GqaQuantAttnParams>(), atIndex: 6_usize];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: attn_tg, threadsPerThreadgroup: tptg32];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd.commit();
        cmd.waitUntilCompleted();
        check_cmd(&cmd)?;

        let compressed_kv_bytes = (kv_elems + kv_rows * 2) * 2;
        Ok((read_f32(&buf_out, n_heads * head_dim), compressed_kv_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_int4_kv_attn(
        q: &[f32],
        k_fp32: &[f32],
        v_fp32: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> CoreResult<(Vec<f32>, usize)> {
        if head_dim == 0
            || head_dim > 256
            || head_dim % KV_INT4_GROUP_ELEMS != 0
            || n_heads == 0
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
        {
            return Err(CoreError::InvalidLayout(
                "invalid GQA dimensions for INT4 g32 KV attention (head_dim must be multiple of 32 <= 256)",
            ));
        }
        let exec = MetalKvQuantExecutor::global()?;
        let buf_q = upload_f32(&exec.device, q)?;
        let buf_k_in = upload_f32(&exec.device, k_fp32)?;
        let buf_v_in = upload_f32(&exec.device, v_fp32)?;

        let groups_per_row = head_dim / KV_INT4_GROUP_ELEMS;
        let total_groups = n_kv_heads * seq_len * groups_per_row;
        let k_nib = alloc_shared(&exec.device, total_groups * 16)?;
        let k_scales = alloc_shared(&exec.device, total_groups * 2)?;
        let v_nib = alloc_shared(&exec.device, total_groups * 16)?;
        let v_scales = alloc_shared(&exec.device, total_groups * 2)?;
        let buf_out = alloc_shared(&exec.device, n_heads * head_dim * 4)?;

        let pack_params = KvQuantPackParams {
            n_kv_heads: n_kv_heads as u32,
            seq_len: seq_len as u32,
            head_dim: head_dim as u32,
        };
        let attn_params = GqaQuantAttnParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            seq_len: seq_len as u32,
            head_dim: head_dim as u32,
            scale: 1.0_f32 / (head_dim as f32).sqrt(),
        };

        let cmd = exec.queue.commandBuffer().ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "commandBuffer returned nil",
        })?;
        // SAFETY: Valid active Metal command buffer.
        let enc: Option<Retained<AnyObject>> = unsafe { msg_send![&*cmd, computeCommandEncoder] };
        let enc = enc.ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "computeCommandEncoder returned nil",
        })?;

        let pack_tg = MtlSize {
            width: groups_per_row,
            height: seq_len,
            depth: n_kv_heads,
        };
        let tptg32 = MtlSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        let attn_tg = MtlSize {
            width: n_heads,
            height: 1,
            depth: 1,
        };

        // SAFETY: All buffers and stack params remain live through waitUntilCompleted.
        unsafe {
            let _: () = msg_send![&*enc, setComputePipelineState: &*exec.pack_int4_pso];
            let _: () = msg_send![&*enc, setBuffer: &*buf_k_in, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_nib, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&pack_params).cast::<c_void>(), length: core::mem::size_of::<KvQuantPackParams>(), atIndex: 3_usize];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: pack_tg, threadsPerThreadgroup: tptg32];

            let _: () = msg_send![&*enc, setBuffer: &*buf_v_in, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_nib, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: pack_tg, threadsPerThreadgroup: tptg32];

            let _: () = msg_send![&*enc, setComputePipelineState: &*exec.attn_int4_pso];
            let _: () = msg_send![&*enc, setBuffer: &*buf_q, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_nib, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![&*enc, setBuffer: &*k_scales, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_nib, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![&*enc, setBuffer: &*v_scales, offset: 0_usize, atIndex: 4_usize];
            let _: () = msg_send![&*enc, setBuffer: &*buf_out, offset: 0_usize, atIndex: 5_usize];
            let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&attn_params).cast::<c_void>(), length: core::mem::size_of::<GqaQuantAttnParams>(), atIndex: 6_usize];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: attn_tg, threadsPerThreadgroup: tptg32];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd.commit();
        cmd.waitUntilCompleted();
        check_cmd(&cmd)?;

        let compressed_kv_bytes = total_groups * KV_INT4_GROUP_BYTES * 2;
        Ok((read_f32(&buf_out, n_heads * head_dim), compressed_kv_bytes))
    }

    pub(super) fn exec_fused_residual_rmsnorm_swiglu(
        residual: &[f32],
        delta: &[f32],
        norm_w: &[f32],
        gate_in: &[f32],
        up_in: &[f32],
        eps: f32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let h = residual.len();
        if h == 0 || delta.len() != h || norm_w.len() != h || gate_in.len() != h || up_in.len() != h
        {
            return Err(CoreError::InvalidLayout(
                "fused residual+rmsnorm+swiglu vector length mismatch",
            ));
        }
        let exec = MetalKvQuantExecutor::global()?;
        let buf_res = upload_f32(&exec.device, residual)?;
        let buf_del = upload_f32(&exec.device, delta)?;
        let buf_nw = upload_f32(&exec.device, norm_w)?;
        let buf_g = upload_f32(&exec.device, gate_in)?;
        let buf_u = upload_f32(&exec.device, up_in)?;
        let buf_res_out = alloc_shared(&exec.device, h * 4)?;
        let buf_norm_out = alloc_shared(&exec.device, h * 4)?;
        let buf_swi_out = alloc_shared(&exec.device, h * 4)?;

        let params = FusedResNormSwiGluParams {
            hidden_dim: h as u32,
            eps,
        };
        let cmd = exec.queue.commandBuffer().ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "commandBuffer returned nil",
        })?;
        // SAFETY: Valid active Metal command buffer.
        let enc: Option<Retained<AnyObject>> = unsafe { msg_send![&*cmd, computeCommandEncoder] };
        let enc = enc.ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "computeCommandEncoder returned nil",
        })?;

        let tg = MtlSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        let tptg = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };

        // SAFETY: All buffers and stack params remain live through waitUntilCompleted.
        unsafe {
            let _: () = msg_send![&*enc, setComputePipelineState: &*exec.fused_res_norm_swiglu_pso];
            let _: () = msg_send![&*enc, setBuffer: &*buf_res, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![&*enc, setBuffer: &*buf_del, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![&*enc, setBuffer: &*buf_nw, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![&*enc, setBuffer: &*buf_g, offset: 0_usize, atIndex: 3_usize];
            let _: () = msg_send![&*enc, setBuffer: &*buf_u, offset: 0_usize, atIndex: 4_usize];
            let _: () =
                msg_send![&*enc, setBuffer: &*buf_res_out, offset: 0_usize, atIndex: 5_usize];
            let _: () =
                msg_send![&*enc, setBuffer: &*buf_norm_out, offset: 0_usize, atIndex: 6_usize];
            let _: () =
                msg_send![&*enc, setBuffer: &*buf_swi_out, offset: 0_usize, atIndex: 7_usize];
            let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&params).cast::<c_void>(), length: core::mem::size_of::<FusedResNormSwiGluParams>(), atIndex: 8_usize];
            let _: () = msg_send![&*enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd.commit();
        cmd.waitUntilCompleted();
        check_cmd(&cmd)?;

        Ok((
            read_f32(&buf_res_out, h),
            read_f32(&buf_norm_out, h),
            read_f32(&buf_swi_out, h),
        ))
    }
}

/// Packs K/V into OCP FP8 E4M3 on Apple Silicon GPU and executes register-fused GQA attention.
/// Returns `(attention_output, compressed_kv_bytes)`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_kv_quant_pack_and_attn_fp8_e4m3(
    q: &[f32],
    k_fp32: &[f32],
    v_fp32: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> CoreResult<(Vec<f32>, usize)> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_fp8_kv_attn(q, k_fp32, v_fp32, n_heads, n_kv_heads, seq_len, head_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (q, k_fp32, v_fp32, n_heads, n_kv_heads, seq_len, head_dim);
        Err(CoreError::Unsupported(
            "gpu_kv_quant_pack_and_attn_fp8_e4m3 requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Packs K/V into 32-element group symmetric INT4 nibbles (3.55x compression vs FP16) on
/// Apple Silicon GPU and executes register-fused GQA attention.
#[allow(clippy::too_many_arguments)]
pub fn gpu_kv_quant_pack_and_attn_int4(
    q: &[f32],
    k_fp32: &[f32],
    v_fp32: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> CoreResult<(Vec<f32>, usize)> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_int4_kv_attn(q, k_fp32, v_fp32, n_heads, n_kv_heads, seq_len, head_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (q, k_fp32, v_fp32, n_heads, n_kv_heads, seq_len, head_dim);
        Err(CoreError::Unsupported(
            "gpu_kv_quant_pack_and_attn_int4 requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes the single-dispatch `B=1` decode mega-kernel fusing `residual_add + RMSNorm + SwiGLU`
/// on Apple Silicon Metal GPU.
pub fn gpu_fused_residual_rmsnorm_swiglu(
    residual: &[f32],
    delta: &[f32],
    norm_w: &[f32],
    gate_in: &[f32],
    up_in: &[f32],
    eps: f32,
) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_fused_residual_rmsnorm_swiglu(residual, delta, norm_w, gate_in, up_in, eps)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (residual, delta, norm_w, gate_in, up_in, eps);
        Err(CoreError::Unsupported(
            "gpu_fused_residual_rmsnorm_swiglu requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used)]
mod gpu_tests {
    use super::*;

    fn cpu_fp64_gqa_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let group = n_heads / n_kv_heads;
        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        let mut out = vec![0.0_f32; n_heads * head_dim];
        for h in 0..n_heads {
            let kvh = h / group;
            let mut scores = vec![0.0_f64; seq_len];
            let mut max_s = f64::NEG_INFINITY;
            for (t, slot) in scores.iter_mut().enumerate() {
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += f64::from(q[h * head_dim + d])
                        * f64::from(k[(kvh * seq_len + t) * head_dim + d]);
                }
                *slot = dot * scale;
                max_s = max_s.max(*slot);
            }
            let mut sum = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            for d in 0..head_dim {
                let mut acc = 0.0_f64;
                for (t, &w) in scores.iter().enumerate() {
                    acc += (w / sum) * f64::from(v[(kvh * seq_len + t) * head_dim + d]);
                }
                out[h * head_dim + d] = acc as f32;
            }
        }
        out
    }

    #[test]
    fn live_apple_gpu_fp8_e4m3_and_int4_kv_cache_match_fp64_gqa_reference() {
        let (n_heads, n_kv_heads, seq_len, head_dim) = (8, 2, 32, 128);
        let make_vec = |len: usize, seed: f32| -> Vec<f32> {
            (0..len)
                .map(|i| (((i as f32) * 0.37 + seed).sin()) * 0.8)
                .collect()
        };
        let q = make_vec(n_heads * head_dim, 1.0);
        let k = make_vec(n_kv_heads * seq_len * head_dim, 2.0);
        let v = make_vec(n_kv_heads * seq_len * head_dim, 3.0);

        let ref_out = cpu_fp64_gqa_reference(&q, &k, &v, n_heads, n_kv_heads, seq_len, head_dim);
        let fp16_kv_bytes = n_kv_heads * seq_len * head_dim * 2 * 2;

        let (fp8_out, fp8_bytes) =
            gpu_kv_quant_pack_and_attn_fp8_e4m3(&q, &k, &v, n_heads, n_kv_heads, seq_len, head_dim)
                .unwrap();
        let fp8_err = fp8_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            fp8_bytes < fp16_kv_bytes * 55 / 100,
            "FP8 E4M3 KV bytes ({fp8_bytes}) should save ~50% vs FP16 ({fp16_kv_bytes})"
        );
        assert!(
            fp8_err <= 2e-2,
            "FP8 E4M3 GPU GQA attention diverged from FP64 ref: max_err={fp8_err}"
        );

        let (int4_out, int4_bytes) =
            gpu_kv_quant_pack_and_attn_int4(&q, &k, &v, n_heads, n_kv_heads, seq_len, head_dim)
                .unwrap();
        let int4_err = int4_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            int4_bytes * 3 <= fp16_kv_bytes,
            "INT4 g32 KV bytes ({int4_bytes}) should achieve >3x compression vs FP16 ({fp16_kv_bytes})"
        );
        assert!(
            int4_err <= 8e-2,
            "INT4 g32 GPU GQA attention diverged from FP64 ref: max_err={int4_err}"
        );
    }

    #[test]
    fn live_apple_gpu_fused_residual_rmsnorm_swiglu_matches_fp64_reference() {
        let h = 512;
        let eps = 1e-6_f32;
        let residual: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.11).sin()).collect();
        let delta: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
        let norm_w: Vec<f32> = (0..h).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
        let gate_in: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.23).sin() * 1.5).collect();
        let up_in: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.29).cos()).collect();

        let (res_out, norm_out, swi_out) =
            gpu_fused_residual_rmsnorm_swiglu(&residual, &delta, &norm_w, &gate_in, &up_in, eps)
                .unwrap();

        let sum_sq: f64 = residual
            .iter()
            .zip(delta.iter())
            .map(|(&r, &d)| {
                let v = f64::from(r) + f64::from(d);
                v * v
            })
            .sum();
        let inv_rms = 1.0_f64 / (sum_sq / (h as f64) + f64::from(eps)).sqrt();
        for i in 0..h {
            let exp_res = f64::from(residual[i]) + f64::from(delta[i]);
            let exp_norm = exp_res * inv_rms * f64::from(norm_w[i]);
            let g = f64::from(gate_in[i]);
            let exp_swi = (g / (1.0 + (-g).exp())) * f64::from(up_in[i]);
            assert!((f64::from(res_out[i]) - exp_res).abs() < 1e-4);
            assert!((f64::from(norm_out[i]) - exp_norm).abs() < 1e-4);
            assert!((f64::from(swi_out[i]) - exp_swi).abs() < 1e-4);
        }
    }

    fn build_hd64_resident_upload() -> crate::metal_qwen4_resident::Qwen4ModelUpload {
        use crate::metal_qwen4_resident::{
            Qwen4AttnUpload, Qwen4DeltaNetUpload, Qwen4ExpertTensorSpec, Qwen4FullAttnUpload,
            Qwen4HcUpload, Qwen4LayerUpload, Qwen4MoEUpload, Qwen4ModelUpload, Qwen4QuantKind,
            Qwen4QuantMatrixSpec, Qwen4ResidentConfig,
        };
        let det_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let x = (i as u64)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(seed.wrapping_mul(1442695040888963407));
                    let u = ((x >> 33) as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let f32_mat = |rows: usize, cols: usize, seed: u64, scale: f32| -> Qwen4QuantMatrixSpec {
            let vals = det_vec(rows * cols, seed, scale);
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Qwen4QuantMatrixSpec {
                rows,
                cols,
                kind: Qwen4QuantKind::F32,
                raw_bytes: raw,
            }
        };
        let f32_exps = |n_e: usize, rows: usize, cols: usize, seed: u64, scale: f32| {
            let vals = det_vec(n_e * rows * cols, seed, scale);
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Qwen4ExpertTensorSpec {
                num_experts: n_e,
                rows,
                cols,
                kind: Qwen4QuantKind::F32,
                raw_bytes: raw,
            }
        };
        let cfg = Qwen4ResidentConfig {
            num_layers: 2,
            hidden_size: 64,
            hc_count: 4,
            hc_low_rank: 16,
            vocab_size: 128,
            max_seq_len: 32,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_dim: 16,
            full_attn_heads: 4,
            full_attn_kv_heads: 2,
            full_attn_head_dim: 64,
            deltanet_num_k_heads: 2,
            deltanet_num_v_heads: 4,
            deltanet_k_dim: 16,
            deltanet_v_dim: 16,
            deltanet_conv_kernel: 4,
            num_experts: 8,
            expert_top_k: 2,
            expert_ffn_dim: 32,
            shared_ffn_dim: 32,
            ple_layer_idx: None,
            ple_conv_kernel: 0,
            ple_conv_dilation: 1,
        };
        let hc_dim = cfg.hc_count * cfg.hidden_size;
        let make_hc = |seed: u64, inject_rows: usize| Qwen4HcUpload {
            norm: vec![1.0_f32; hc_dim],
            down_inject: f32_mat(cfg.hc_low_rank + inject_rows, hc_dim, seed, 0.08),
            up: f32_mat(hc_dim, cfg.hc_low_rank, seed + 1, 0.08),
        };
        let make_moe = |seed: u64| Qwen4MoEUpload {
            router_w: det_vec(cfg.num_experts * cfg.hidden_size, seed, 0.1),
            shexp_gate_inp: det_vec(cfg.hidden_size, seed + 1, 0.1),
            gate_exps: f32_exps(
                cfg.num_experts,
                cfg.expert_ffn_dim,
                cfg.hidden_size,
                seed + 2,
                0.08,
            ),
            up_exps: f32_exps(
                cfg.num_experts,
                cfg.expert_ffn_dim,
                cfg.hidden_size,
                seed + 3,
                0.08,
            ),
            down_exps: f32_exps(
                cfg.num_experts,
                cfg.hidden_size,
                cfg.expert_ffn_dim,
                seed + 4,
                0.08,
            ),
            shexp_gate: f32_mat(cfg.shared_ffn_dim, cfg.hidden_size, seed + 5, 0.08),
            shexp_up: f32_mat(cfg.shared_ffn_dim, cfg.hidden_size, seed + 6, 0.08),
            shexp_down: f32_mat(cfg.hidden_size, cfg.shared_ffn_dim, seed + 7, 0.08),
        };
        let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
        let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let layer0 = Qwen4LayerUpload {
            hc_attn: make_hc(10, cfg.hc_count),
            ple: None,
            attn: Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
                qkv_gate: f32_mat(conv_ch + v_total, cfg.hidden_size, 20, 0.08),
                beta_alpha: f32_mat(2 * cfg.deltanet_num_v_heads, cfg.hidden_size, 21, 0.08),
                conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 22, 0.1),
                ssm_a: vec![-0.5_f32; cfg.deltanet_num_v_heads],
                dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
                ssm_norm: vec![1.0_f32; cfg.deltanet_v_dim],
                ssm_out: f32_mat(cfg.hidden_size, v_total, 23, 0.08),
            }),
            hc_ffn: make_hc(30, cfg.hc_count),
            moe: make_moe(40),
        };
        let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
        let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;
        let layer1 = Qwen4LayerUpload {
            hc_attn: make_hc(50, cfg.hc_count),
            ple: None,
            attn: Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                wq: f32_mat(2 * q_total, cfg.hidden_size, 70, 0.08),
                wk: f32_mat(kv_total, cfg.hidden_size, 71, 0.08),
                wv: f32_mat(kv_total, cfg.hidden_size, 72, 0.08),
                wo: f32_mat(cfg.hidden_size, q_total, 73, 0.08),
                q_norm: vec![1.0_f32; cfg.full_attn_head_dim],
                k_norm: vec![1.0_f32; cfg.full_attn_head_dim],
            }),
            hc_ffn: make_hc(80, cfg.hc_count),
            moe: make_moe(90),
        };
        Qwen4ModelUpload {
            config: cfg.clone(),
            layers: vec![layer0, layer1],
            output_hc: make_hc(100, 0),
            output_weight: f32_mat(cfg.vocab_size, cfg.hidden_size, 110, 0.15),
        }
    }

    #[test]
    fn live_apple_gpu_resident_session_fp16_fp8_int8_int4_kv_parity_and_vram_savings() {
        use crate::metal_qwen4_kv_sparse_wire::KvStorageMode;
        use crate::metal_qwen4_resident::MetalResidentQwen4Session;

        let upload = build_hd64_resident_upload();
        let hidden = upload.config.hidden_size;
        let prompt_embs: Vec<Vec<f32>> = (0..6)
            .map(|t| {
                (0..hidden)
                    .map(|d| (((t * 17 + d) as f32) * 0.21).sin() * 0.6)
                    .collect()
            })
            .collect();
        let prompt_refs: Vec<&[f32]> = prompt_embs.iter().map(Vec::as_slice).collect();
        let ples: Vec<Option<&[f32]>> = vec![None; prompt_refs.len()];
        let decode_emb: Vec<f32> = (0..hidden)
            .map(|d| (((d + 9) as f32) * 0.17).cos() * 0.5)
            .collect();

        let run_mode = |mode: KvStorageMode| -> (usize, Vec<f32>, u32) {
            let mut sess =
                MetalResidentQwen4Session::new_with_kv_mode(upload.clone(), mode).unwrap();
            assert_eq!(sess.kv_storage_mode(), mode);
            let kv_bytes = sess.total_kv_cache_bytes();
            sess.prefill_tokens_batch(&prompt_refs, &ples, 0).unwrap();
            let logits = sess
                .step_token_logits(&decode_emb, None, prompt_refs.len())
                .unwrap();
            let tok = sess
                .step_token_argmax(&decode_emb, None, prompt_refs.len() + 1)
                .unwrap();
            (kv_bytes, logits, tok)
        };

        let (fp16_bytes, fp16_logits, fp16_tok) = run_mode(KvStorageMode::Fp16);
        let (fp8_bytes, fp8_logits, fp8_tok) = run_mode(KvStorageMode::Fp8E4m3);
        let (int8_bytes, int8_logits, int8_tok) = run_mode(KvStorageMode::Int8);
        let (int4_bytes, int4_logits, int4_tok) = run_mode(KvStorageMode::Int4);

        // Exact VRAM checks: FP8/INT8 ~51.5% of FP16 at hd=64; INT4 = 18/64 = 28.125% (3.55x savings)
        assert_eq!(fp8_bytes, int8_bytes);
        assert!(
            fp8_bytes * 100 <= fp16_bytes * 53,
            "FP8 KV ({fp8_bytes}) should save ~48-50% vs FP16 ({fp16_bytes})"
        );
        assert_eq!(
            int4_bytes * 64,
            fp16_bytes * 18,
            "INT4 g32 KV ({int4_bytes}) should be exact 18/64 (3.556x smaller) vs FP16 ({fp16_bytes})"
        );

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };
        let fp8_diff = max_diff(&fp16_logits, &fp8_logits);
        let int8_diff = max_diff(&fp16_logits, &int8_logits);
        let int4_diff = max_diff(&fp16_logits, &int4_logits);
        assert!(fp8_diff < 5e-2, "FP8 resident logits diverged: {fp8_diff}");
        assert!(
            int8_diff < 5e-2,
            "INT8 resident logits diverged: {int8_diff}"
        );
        assert!(
            int4_diff < 1.5e-1,
            "INT4 resident logits diverged: {int4_diff}"
        );
        assert_eq!(fp8_tok, fp16_tok, "FP8 argmax diverged from FP16");
        assert_eq!(int8_tok, fp16_tok, "INT8 argmax diverged from FP16");
        assert_eq!(int4_tok, fp16_tok, "INT4 argmax diverged from FP16");
    }
}
