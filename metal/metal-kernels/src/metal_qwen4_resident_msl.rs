//! Embedded Metal Shading Language (MSL 2.4/3.0) kernels for the single-command-buffer
//! GPU-resident Qwen4 engine (`MetalResidentQwen4Session`).
//!
//! Pure Metal 2.4/3.0 MSL only (no `bfloat`, no Apple9-only features; compatible with both
//! Apple M2 Max / Apple8 and Apple M5 Max GPUs).

#![allow(dead_code)]

#[allow(unused_imports)]
pub(crate) use crate::metal_qwen4_resident_quant_msl::MSL_QWEN4_QUANT_KERNELS;

/// Qwen4 architectural MSL kernels: Hyper-Connections, Layer-1 PLE, Gated DeltaNet,
/// Partial-RoPE GQA with FP16 KV cache, GPU-routed Top-K MoE, Shared Expert, and 2-stage Argmax.
pub(crate) const MSL_QWEN4_ARCH_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q4a_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float q4a_silu(float x) { return x / (1.0f + exp(-x)); }

struct Q4aHcParams { uint hidden_size; uint hc_count; float eps; float inv_hc; };
struct Q4aHcScaleParams { uint n_lo; uint n_inj; float inv_hc; uint _pad; };

kernel void tv_q4r_broadcast_hc(
    device const float* TokenEmbd [[buffer(0)]],
    device float* ResHc [[buffer(1)]],
    constant Q4aHcParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.hc_count * p.hidden_size;
    if (gid >= total) { return; }
    uint d = gid % p.hidden_size;
    ResHc[gid] = TokenEmbd[d];
}

// Dispatched with hc_count threadgroups, 256 threads per threadgroup.
kernel void tv_q4r_hc_grouped_rmsnorm(
    device const float* ResHc [[buffer(0)]],
    device const float* NormW [[buffer(1)]],
    device float* HcXn [[buffer(2)]],
    constant Q4aHcParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tgid >= p.hc_count) { return; }
    uint base = tgid * p.hidden_size;
    float sq = 0.0f;
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(ResHc + base);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) { float4 v = r4[i]; s4 = fma(v, v, s4); }
        sq = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) { float v = ResHc[base + i]; sq = fma(v, v, sq); }
    }
    uint n_sg = (tg_size + 31u) >> 5u;
    sq = simd_sum(sq);
    threadgroup float tg_red[32];
    if (lane == 0u) { tg_red[sg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = simd_sum((tid < n_sg) ? tg_red[tid] : 0.0f);
    if (tid == 0u) { tg_red[0] = total_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(tg_red[0] / float(p.hidden_size) + p.eps);
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(ResHc + base);
        device const float4* w4 = reinterpret_cast<device const float4*>(NormW + base);
        device float4* o4 = reinterpret_cast<device float4*>(HcXn + base);
        for (uint i = tid; i < n4; i += tg_size) { o4[i] = r4[i] * inv_rms * w4[i]; }
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) { HcXn[base + i] = ResHc[base + i] * inv_rms * NormW[base + i]; }
    }
}

kernel void tv_q4r_hc_scale_silu(
    device const float* LoInject [[buffer(0)]],
    device float* LoSilu [[buffer(1)]],
    device float* Inject [[buffer(2)]],
    constant Q4aHcScaleParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n_lo) {
        float v = LoInject[gid] * p.inv_hc;
        LoSilu[gid] = q4a_silu(v);
    } else if (gid < p.n_lo + p.n_inj) {
        Inject[gid - p.n_lo] = LoInject[gid] * p.inv_hc;
    }
}

kernel void tv_q4r_hc_mix_reduce(
    device const float* HcXn [[buffer(0)]],
    device const float* HcGate [[buffer(1)]],
    device float* Cur [[buffer(2)]],
    constant Q4aHcParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.hidden_size) { return; }
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        uint idx = s * p.hidden_size + gid;
        acc = fma(HcXn[idx], q4a_sigmoid(HcGate[idx]), acc);
    }
    Cur[gid] = acc * p.inv_hc;
}

kernel void tv_q4r_hc_combine_add(
    device float* ResHc [[buffer(0)]],
    device const float* BlockOut [[buffer(1)]],
    device const float* Inject [[buffer(2)]],
    constant Q4aHcParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.hc_count * p.hidden_size;
    if (gid >= total) { return; }
    uint s = gid / p.hidden_size;
    uint d = gid - s * p.hidden_size;
    float w = 2.0f * q4a_sigmoid(Inject[s]);
    ResHc[gid] = fma(w, BlockOut[d], ResHc[gid]);
}

// 2) Per-Layer Embedding (PLE) kernels
struct Q4aPleConvParams {
    uint channels; uint kernel_size; uint dilation; uint hist_steps;
    uint step_idx; uint _pad0; uint _pad1; uint _pad2;
};

// Dispatched with hc_count threadgroups, 256 threads per threadgroup.
kernel void tv_q4r_ple_gate_and_norm(
    device const float* ResHc [[buffer(0)]], device const float* PleKeyOut [[buffer(1)]],
    device const float* PleValOut [[buffer(2)]], device const float* NormKey [[buffer(3)]],
    device const float* NormQuery [[buffer(4)]], device const float* NormConv [[buffer(5)]],
    device float* PleGated [[buffer(6)]], device float* PleNormed [[buffer(7)]],
    constant Q4aHcParams& p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= p.hc_count) { return; }
    uint n = p.hidden_size, base = tgid * n;
    threadgroup float tg_k[256];
    threadgroup float tg_q[256];
    float sq_k = 0.0f, sq_q = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        float kv = PleKeyOut[base + i], qv = ResHc[base + i];
        sq_k = fma(kv, kv, sq_k);
        sq_q = fma(qv, qv, sq_q);
    }
    tg_k[tid] = sq_k; tg_q[tid] = sq_q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_k[tid] += tg_k[tid + s]; tg_q[tid] += tg_q[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_k = rsqrt(tg_k[0] / float(n) + p.eps), inv_q = rsqrt(tg_q[0] / float(n) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot_acc = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        dot_acc = fma(PleKeyOut[base + i] * inv_k * NormKey[base + i], ResHc[base + i] * inv_q * NormQuery[base + i], dot_acc);
    }
    tg_k[tid] = dot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_k[tid] += tg_k[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s_val = tg_k[0] * rsqrt(float(n));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    float gate = q4a_sigmoid(sgn * sqrt(max(fabs(s_val), 1e-6f)));
    float sq_g = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        float g = PleValOut[i] * gate;
        PleGated[base + i] = g;
        sq_g = fma(g, g, sq_g);
    }
    tg_k[tid] = sq_g;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_k[tid] += tg_k[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_g = rsqrt(tg_k[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += tg_size) { PleNormed[base + i] = PleGated[base + i] * inv_g * NormConv[base + i]; }
}

kernel void tv_q4r_ple_dilated_conv_add(
    device float* ResHc [[buffer(0)]], device const float* PleGated [[buffer(1)]],
    device const float* PleNormed [[buffer(2)]], device const float* ConvW [[buffer(3)]],
    device float* ConvHist [[buffer(4)]], constant Q4aPleConvParams& p [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) { return; }
    uint k_max = p.kernel_size - 1u, w_base = c * p.kernel_size;
    float acc = 0.0f;
    if (p.hist_steps > 0u) {
        for (uint k = 0u; k < k_max; ++k) {
            uint lag = (k_max - k) * p.dilation;
            uint slot = (lag == p.hist_steps)
                ? (p.step_idx % p.hist_steps)
                : ((p.step_idx + p.hist_steps - (lag % p.hist_steps)) % p.hist_steps);
            acc = fma(ConvW[w_base + k], ConvHist[slot * p.channels + c], acc);
        }
    }
    float x_cur = PleNormed[c];
    acc = fma(ConvW[w_base + k_max], x_cur, acc);
    if (p.hist_steps > 0u) { ConvHist[(p.step_idx % p.hist_steps) * p.channels + c] = x_cur; }
    ResHc[c] += PleGated[c] + q4a_silu(acc);
}

// 3) Gated DeltaNet kernels (100% GPU-resident rolling conv1d + recurrent state)
kernel void tv_q4r_deltanet_conv1d_silu(
    device const float* QkvIn [[buffer(0)]], device const float* ConvW [[buffer(1)]],
    device float* ConvHist [[buffer(2)]], device float* QkvConvOut [[buffer(3)]],
    constant Q4aPleConvParams& p [[buffer(4)]], uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) { return; }
    uint k_max = p.kernel_size - 1u, w_base = c * p.kernel_size;
    float acc = 0.0f;
    if (p.hist_steps > 0u) {
        for (uint k = 0u; k < k_max; ++k) {
            uint lag = (k_max - k) * p.dilation;
            uint slot = (lag == p.hist_steps)
                ? (p.step_idx % p.hist_steps)
                : ((p.step_idx + p.hist_steps - (lag % p.hist_steps)) % p.hist_steps);
            acc = fma(ConvW[w_base + k], ConvHist[slot * p.channels + c], acc);
        }
    }
    float x_cur = QkvIn[c];
    acc = fma(ConvW[w_base + k_max], x_cur, acc);
    if (p.hist_steps > 0u) { ConvHist[(p.step_idx % p.hist_steps) * p.channels + c] = x_cur; }
    QkvConvOut[c] = q4a_silu(acc);
}

struct Q4aDeltaNetParams {
    uint num_k_heads; uint num_v_heads; uint k_dim; uint v_dim;
    uint conv_channels; float eps; uint _pad0; uint _pad1;
};

// Dispatched with num_v_heads threadgroups, tg_size = 128 (or 256 if v_dim > 128).
// Fuses L2-norm(q, k) + state decay/delta/update + RMSNorm + sigmoid(z) gate.
kernel void tv_q4r_deltanet_fused_step_norm_gate(
    device const float* QkvConv [[buffer(0)]],
    device const float* QkvZ [[buffer(1)]],
    device const float* Ba [[buffer(2)]],
    device const float* SsmA [[buffer(3)]],
    device const float* DtBias [[buffer(4)]],
    device const float* SsmNorm [[buffer(5)]],
    device float* State [[buffer(6)]],
    device float* DnOut [[buffer(7)]],
    constant Q4aDeltaNetParams& p [[buffer(8)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (vh >= p.num_v_heads) { return; }
    uint kh = vh % p.num_k_heads;
    uint k_total = p.num_k_heads * p.k_dim;
    uint q_base = kh * p.k_dim;
    uint k_base = k_total + kh * p.k_dim;
    uint v_base = 2u * k_total + vh * p.v_dim;
    uint z_base = p.conv_channels + vh * p.v_dim;

    threadgroup float tg_q[256];
    threadgroup float tg_k[256];
    threadgroup float tg_out[256];
    threadgroup float tg_red0[256];
    threadgroup float tg_red1[256];

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    for (uint i = tid; i < p.k_dim; i += tg_size) {
        float qv = QkvConv[q_base + i];
        float kv = QkvConv[k_base + i];
        tg_q[i] = qv;
        tg_k[i] = kv;
        sq_q = fma(qv, qv, sq_q);
        sq_k = fma(kv, kv, sq_k);
    }
    tg_red0[tid] = sq_q;
    tg_red1[tid] = sq_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            tg_red0[tid] += tg_red0[tid + s];
            tg_red1[tid] += tg_red1[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_q = rsqrt(tg_red0[0] + p.eps) * rsqrt(float(p.k_dim));
    float inv_k = rsqrt(tg_red1[0] + p.eps);
    for (uint i = tid; i < p.k_dim; i += tg_size) {
        tg_q[i] *= inv_q;
        tg_k[i] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float beta = q4a_sigmoid(Ba[vh]);
    float a_in = Ba[p.num_v_heads + vh] + DtBias[vh];
    float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
    float decay = exp(sp * SsmA[vh]);

    ulong s_base = ulong(vh) * ulong(p.k_dim) * ulong(p.v_dim);
    float sq_out = 0.0f;
    if (p.k_dim == 128u && p.v_dim == 128u && tg_size == 256u) {
        uint half_k = tid >> 7u;
        uint j = tid & 127u;
        uint i_start = half_k * 64u;
        ulong col_base = s_base + ulong(i_start) * 128ul + ulong(j);
        float s_local[64];
        float pred_part = 0.0f;
        for (uint ii = 0u; ii < 64u; ++ii) {
            float s_dec = State[col_base + ulong(ii) * 128ul] * decay;
            s_local[ii] = s_dec;
            pred_part = fma(s_dec, tg_k[i_start + ii], pred_part);
        }
        tg_red1[tid] = pred_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float pred = tg_red1[j] + tg_red1[j + 128u];
        float delta = beta * (QkvConv[v_base + j] - pred);
        float out_part = 0.0f;
        for (uint ii = 0u; ii < 64u; ++ii) {
            float s_new = fma(tg_k[i_start + ii], delta, s_local[ii]);
            State[col_base + ulong(ii) * 128ul] = s_new;
            out_part = fma(s_new, tg_q[i_start + ii], out_part);
        }
        tg_out[tid] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (half_k == 0u) {
            float out_val = tg_out[j] + tg_out[j + 128u];
            tg_out[j] = out_val;
            sq_out = out_val * out_val;
        }
    } else {
        for (uint j = tid; j < p.v_dim; j += tg_size) {
            float pred = 0.0f;
            for (uint i = 0u; i < p.k_dim; ++i) {
                ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                pred = fma(State[idx] * decay, tg_k[i], pred);
            }
            float delta = beta * (QkvConv[v_base + j] - pred);
            float out_acc = 0.0f;
            for (uint i = 0u; i < p.k_dim; ++i) {
                ulong idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
                float s_new = fma(tg_k[i], delta, State[idx] * decay);
                State[idx] = s_new;
                out_acc = fma(s_new, tg_q[i], out_acc);
            }
            tg_out[j] = out_acc;
            sq_out = fma(out_acc, out_acc, sq_out);
        }
    }

    tg_red0[tid] = sq_out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red0[tid] += tg_red0[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(tg_red0[0] / float(p.v_dim) + p.eps);
    for (uint j = tid; j < p.v_dim; j += tg_size) {
        float g = q4a_sigmoid(QkvZ[z_base + j]);
        DnOut[vh * p.v_dim + j] = tg_out[j] * inv_rms * SsmNorm[j] * g;
    }
}

// 4) Full Partial-RoPE GQA kernels (FP16 GPU KV cache)
struct Q4aGqaParams {
    uint num_q_heads; uint num_kv_heads; uint head_dim; uint rotary_dim;
    uint pos; uint max_seq_len; uint fused_q_gate; float eps;
    float rope_theta; uint _pad0; uint _pad1; uint _pad2;
};

// Dispatched with (num_q_heads + num_kv_heads) threadgroups, tg_size = next_pow2(head_dim) <= 256.
kernel void tv_q4r_gqa_qknorm_rope_kv_store(
    device const float* QFull [[buffer(0)]], device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]], device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]], device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]], device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]], constant Q4aGqaParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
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
            ulong kv_off = (ulong(kvh) * ulong(p.max_seq_len) + ulong(p.pos)) * ulong(hd) + ulong(tid);
            KCache[kv_off] = half(k_val);
            VCache[kv_off] = half(VCur[kvh * hd + tid]);
        }
    }
}

// Dispatched with num_q_heads threadgroups, 128 threads (4 SIMD-groups) per threadgroup.
kernel void tv_q4r_gqa_decode_attn_gated(
    device const float* QRot [[buffer(0)]], device const float* QGate [[buffer(1)]],
    device const half* KCache [[buffer(2)]], device const half* VCache [[buffer(3)]],
    device float* AttnCtx [[buffer(4)]], constant Q4aGqaParams& p [[buffer(5)]],
    uint qh [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]])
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
    float m_sg = -INFINITY, l_sg = 0.0f;
    ulong kv_head_base = ulong(kvh) * ulong(p.max_seq_len) * ulong(hd);
    if ((hd & 3u) == 0u && hd <= 256u) {
        uint hd4 = hd >> 2u, d0 = lane << 2u, d1 = (lane + 32u) << 2u;
        bool h0 = lane < hd4, h1 = (lane + 32u) < hd4;
        float4 q0 = h0 ? float4(tg_q[d0], tg_q[d0 + 1u], tg_q[d0 + 2u], tg_q[d0 + 3u]) : float4(0.0f);
        float4 q1 = h1 ? float4(tg_q[d1], tg_q[d1 + 1u], tg_q[d1 + 2u], tg_q[d1 + 3u]) : float4(0.0f);
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            device const half4* kp = (device const half4*)(KCache + row_off);
            device const half4* vp = (device const half4*)(VCache + row_off);
            float4 d4 = h0 ? (q0 * float4(kp[lane])) : float4(0.0f);
            if (h1) { d4 = fma(q1, float4(kp[lane + 32u]), d4); }
            float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w)) * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            if (h0) { o0 = fma(float4(beta), float4(vp[lane]), o0 * alpha); }
            if (h1) { o1 = fma(float4(beta), float4(vp[lane + 32u]), o1 * alpha); }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        if (h0) { tg_o[ob + d0] = o0.x; tg_o[ob + d0 + 1u] = o0.y; tg_o[ob + d0 + 2u] = o0.z; tg_o[ob + d0 + 3u] = o0.w; }
        if (h1) { tg_o[ob + d1] = o1.x; tg_o[ob + d1 + 1u] = o1.y; tg_o[ob + d1 + 2u] = o1.z; tg_o[ob + d1 + 3u] = o1.w; }
    } else {
        uint chunks = (hd + 31u) >> 5u;
        float o_sg[8];
        for (uint c = 0u; c < 8u; ++c) { o_sg[c] = 0.0f; }
        for (uint t = sg; t < seq_len; t += 4u) {
            ulong row_off = kv_head_base + ulong(t) * ulong(hd);
            float dot = 0.0f;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { dot = fma(tg_q[d], float(KCache[row_off + d]), dot); }
            }
            float score = simd_sum(dot) * scale;
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
            float beta = exp(score - m_new);
            l_sg = l_sg * alpha + beta;
            for (uint c = 0u; c < chunks; ++c) {
                uint d = lane + c * 32u;
                if (d < hd) { o_sg[c] = fma(beta, float(VCache[row_off + d]), o_sg[c] * alpha); }
            }
            m_sg = m_new;
        }
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        for (uint c = 0u; c < chunks; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) { tg_o[ob + d] = o_sg[c]; }
        }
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
        if (p.fused_q_gate != 0u) { val *= q4a_sigmoid(QGate[qh * hd + d]); }
        AttnCtx[qh * hd + d] = val;
    }
}

// 5) GPU-routed Top-K MoE Router + Shared Expert + SwiGLU helpers
struct Q4aRouterParams { uint hidden_size; uint num_experts; uint top_k; uint _pad; };

// Dispatched with 1 threadgroup of 256 threads over precomputed RouterLogits[num_experts].
// Also computes shared-expert gate scalar sigmoid(dot(ShexpGateInp, Cur)) -> TopWeights[top_k].
// Supports num_experts <= 512, top_k <= 32.
kernel void tv_q4r_moe_router_softmax_topk(
    device const float* RouterLogits [[buffer(0)]], device const float* Cur [[buffer(1)]],
    device const float* ShexpGateInp [[buffer(2)]], device uint* TopIds [[buffer(3)]],
    device float* TopWeights [[buffer(4)]], constant Q4aRouterParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]], uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_logits[512];
    threadgroup float tg_red[256];
    threadgroup float tg_red_val[8];
    threadgroup uint tg_red_idx[8];

    float local_max = -INFINITY;
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        float acc = RouterLogits[e];
        tg_logits[e] = acc;
        local_max = max(local_max, acc);
    }
    tg_red[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] = max(tg_red[tid], tg_red[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_val = tg_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        float ex = exp(tg_logits[e] - max_val);
        tg_logits[e] = ex;
        local_sum += ex;
    }
    tg_red[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (tg_red[0] > 0.0f) ? (1.0f / tg_red[0]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.num_experts; e += tg_size) { tg_logits[e] *= inv_sum; }

    float sh_dot = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_size) { sh_dot = fma(ShexpGateInp[i], Cur[i], sh_dot); }
    tg_red[tid] = sh_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint k = min(p.top_k, p.num_experts);
    uint sg = tid >> 5u, lane = tid & 31u, num_sgs = (tg_size + 31u) >> 5u;
    uint sel_ids[32];
    float sel_w[32];
    float top_sum = 0.0f;
    for (uint slot = 0u; slot < k; ++slot) {
        uint best_e = 0u;
        float best_p = -1.0f;
        for (uint e = tid; e < p.num_experts; e += tg_size) {
            float prob = tg_logits[e];
            if (prob > best_p) { best_p = prob; best_e = e; }
        }
        float sg_max = simd_max(best_p);
        uint win_e = simd_min((best_p == sg_max) ? best_e : 0xFFFFFFFFu);
        if (lane == 0u) { tg_red_val[sg] = sg_max; tg_red_idx[sg] = win_e; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < num_sgs) ? tg_red_val[lane] : -2.0f;
            uint idx = (lane < num_sgs) ? tg_red_idx[lane] : 0xFFFFFFFFu;
            float g_max = simd_max(v);
            uint g_e = simd_min((v == g_max) ? idx : 0xFFFFFFFFu);
            if (lane == 0u) {
                sel_ids[slot] = g_e;
                sel_w[slot] = max(g_max, 0.0f);
                top_sum += sel_w[slot];
                tg_logits[g_e] = -2.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / float(max(k, 1u)));
        for (uint slot = 0u; slot < k; ++slot) {
            TopIds[slot] = sel_ids[slot];
            TopWeights[slot] = sel_w[slot] * inv_top;
        }
        TopWeights[p.top_k] = q4a_sigmoid(tg_red[0]);
    }
}

struct Q4aVecParams { uint count; uint _pad0; uint _pad1; uint _pad2; };

kernel void tv_q4r_swiglu_mul(
    device const float* Gate [[buffer(0)]],
    device const float* Up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q4aVecParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Out[gid] = q4a_silu(Gate[gid]) * Up[gid];
}

// Dispatched with 1 threadgroup of 256 threads.
kernel void tv_q4r_shexp_gated_add(
    device const float* Cur [[buffer(0)]],
    device const float* ShexpGateInp [[buffer(1)]],
    device const float* ShexpOut [[buffer(2)]],
    device float* FfnOut [[buffer(3)]],
    constant Q4aVecParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_red[256];
    float dot = 0.0f;
    for (uint i = tid; i < p.count; i += tg_size) {
        dot = fma(ShexpGateInp[i], Cur[i], dot);
    }
    tg_red[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) { tg_red[tid] += tg_red[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = q4a_sigmoid(tg_red[0]);
    for (uint i = tid; i < p.count; i += tg_size) {
        FfnOut[i] = fma(scale, ShexpOut[i], FfnOut[i]);
    }
}

// 6) 2-Stage GPU Argmax over vocab_size logits
kernel void tv_q4r_argmax_stage1(
    device const float* Logits [[buffer(0)]],
    device float* Stage1Vals [[buffer(1)]],
    device uint* Stage1Idxs [[buffer(2)]],
    constant Q4aVecParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint total_threads = 256u * tg_size;
    uint gid = tgid * tg_size + tid;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = gid; i < p.count; i += total_threads) {
        float v = Logits[i];
        if (isfinite(v) && (v > best_v || (v == best_v && i < best_i))) { best_v = v; best_i = i; }
    }
    threadgroup float tg_v[256];
    threadgroup uint tg_i[256];
    tg_v[tid] = best_v;
    tg_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint oi = tg_i[tid + s], ci = tg_i[tid];
            if (ov > cv || (ov == cv && oi < ci)) { tg_v[tid] = ov; tg_i[tid] = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { Stage1Vals[tgid] = tg_v[0]; Stage1Idxs[tgid] = tg_i[0]; }
}

kernel void tv_q4r_argmax_stage2(
    device const float* Stage1Vals [[buffer(0)]],
    device const uint* Stage1Idxs [[buffer(1)]],
    device uint* ArgmaxOut [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_v[256];
    threadgroup uint tg_i[256];
    tg_v[tid] = Stage1Vals[tid];
    tg_i[tid] = Stage1Idxs[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = tg_v[tid + s], cv = tg_v[tid];
            uint oi = tg_i[tid + s], ci = tg_i[tid];
            if (ov > cv || (ov == cv && oi < ci)) { tg_v[tid] = ov; tg_i[tid] = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { ArgmaxOut[0] = tg_i[0]; }
}

// 7) Batched prompt prefill token loader (copies token slice -> ResHc + PleEmb)
struct Q4aBatchLoadParams {
    uint hidden_size; uint hc_count; uint ple_dim; uint token_idx;
    uint has_ple; uint _pad0; uint _pad1; uint _pad2;
};

kernel void tv_q4r_load_batch_token(
    device const float* BatchTokens [[buffer(0)]],
    device const float* BatchPle [[buffer(1)]],
    device float* ResHc [[buffer(2)]],
    device float* PleEmb [[buffer(3)]],
    constant Q4aBatchLoadParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint hc_total = p.hc_count * p.hidden_size;
    if (gid < hc_total) {
        uint d = gid % p.hidden_size;
        ResHc[gid] = BatchTokens[ulong(p.token_idx) * ulong(p.hidden_size) + ulong(d)];
    }
    if (p.has_ple != 0u && gid < p.ple_dim) {
        PleEmb[gid] = BatchPle[ulong(p.token_idx) * ulong(p.ple_dim) + ulong(gid)];
    }
}
"#;
