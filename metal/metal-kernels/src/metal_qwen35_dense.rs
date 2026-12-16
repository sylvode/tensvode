//! Single-stream dense-FFN Qwen3.5 (`general.architecture == "qwen35"`) Metal GPU resident
//! runtime attached to `MetalResidentQwen4Session`.
//!
//! Executes all hybrid Gated DeltaNet (split or fused QKV+gate, SiLU or Sigmoid output gate,
//! grouped or modulo K/V head mapping) + Partial-RoPE GQA (NeoX half-split or interleaved,
//! fused Q-gate, FP16 KV cache) + Dense SwiGLU FFN + final RMSNorm + LM head + 2-stage GPU
//! Argmax inside a single `MTLCommandBuffer` and concurrent `MTLComputeCommandEncoder`.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub(crate) mod imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice,
    };

    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        pipeline_from_library, read_shared_output_buffer, read_shared_u32_scalar,
    };
    use crate::metal_qwen4_2tok_msl::MSL_QWEN4_2TOK_KERNELS;
    use crate::metal_qwen4_kv_sparse_wire::KvStorageMode;
    use crate::metal_qwen4_mtp::metal_imp::Q4mGqaMTokParams;
    use crate::metal_qwen4_q4_msl::MSL_QWEN4_Q4_KERNELS;
    use crate::metal_qwen4_resident::imp::{
        GpuFullAttnLayer, GpuHcWeights, GpuQuantMatrix, MetalResidentQwen4Session, MtlBuf, MtlPso,
        QuantPsoTable, Qwen4Pipelines, Qwen4ScratchBuffers, alloc_zeroed_buf, encode_dispatch,
        memory_barrier, mtl_sz, upload_f32_vec, upload_matrix, write_shared_f32,
        write_shared_f32_at, zero_shared_buffer,
    };
    use crate::metal_qwen4_resident_msl::{MSL_QWEN4_ARCH_KERNELS, MSL_QWEN4_QUANT_KERNELS};
    use crate::metal_qwen4_resident_types::gpu_params::{
        Q4aGqaParams, Q4aPleConvParams, Q4aVecParams, Q4rGemvParams,
    };
    use crate::metal_qwen4_resident_types::{
        Qwen4QuantKind, Qwen4ResidentConfig, Qwen35AttnUpload, Qwen35DenseConfig,
        Qwen35DenseModelUpload, validate_qwen35_dense_upload,
    };
    use crate::metal_resident_1m::{initial_kv_capacity_for_1m, next_growing_kv_capacity};

    const MSL_QWEN35_DENSE_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q35_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float q35_silu(float x) { return x / (1.0f + exp(-x)); }

struct Q35RmsNormParams { uint hidden_size; float eps; uint _pad0; uint _pad1; };
struct Q35VecParams { uint count; uint _pad0; uint _pad1; uint _pad2; };
struct Q35BatchLoadParams { uint hidden_size; uint token_idx; uint _pad0; uint _pad1; };

struct Q35DeltaNetParams {
    uint num_k_heads; uint num_v_heads; uint k_dim; uint v_dim;
    uint z_offset; uint flags; float eps; uint _pad;
};

struct Q35GqaParams {
    uint num_q_heads; uint num_kv_heads; uint head_dim; uint rotary_dim;
    uint pos; uint max_seq_len; uint fused_q_gate; uint rope_neox;
    float eps; float rope_theta; uint _pad0; uint _pad1;
};

// Single-stream RMSNorm: grid = (1, 1, 1), tg = (256, 1, 1).
kernel void tv_q35_rmsnorm_f32(
    device const float* In [[buffer(0)]],
    device const float* NormW [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q35RmsNormParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    float sq = 0.0f;
    if ((p.hidden_size & 3u) == 0u) {
        uint n4 = p.hidden_size >> 2u;
        device const float4* r4 = reinterpret_cast<device const float4*>(In);
        float4 s4 = float4(0.0f);
        for (uint i = tid; i < n4; i += tg_size) { float4 v = r4[i]; s4 = fma(v, v, s4); }
        sq = (s4.x + s4.y) + (s4.z + s4.w);
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) { float v = In[i]; sq = fma(v, v, sq); }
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
        device const float4* r4 = reinterpret_cast<device const float4*>(In);
        device const float4* w4 = reinterpret_cast<device const float4*>(NormW);
        device float4* o4 = reinterpret_cast<device float4*>(Out);
        for (uint i = tid; i < n4; i += tg_size) { o4[i] = r4[i] * inv_rms * w4[i]; }
    } else {
        for (uint i = tid; i < p.hidden_size; i += tg_size) { Out[i] = In[i] * inv_rms * NormW[i]; }
    }
}

kernel void tv_q35_residual_add_f32(
    device float* Hidden [[buffer(0)]],
    device const float* Delta [[buffer(1)]],
    constant Q35VecParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    Hidden[gid] += Delta[gid];
}

kernel void tv_q35_load_batch_token(
    device const float* BatchTokens [[buffer(0)]],
    device float* Hidden [[buffer(1)]],
    constant Q35BatchLoadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.hidden_size) { return; }
    Hidden[gid] = BatchTokens[ulong(p.token_idx) * ulong(p.hidden_size) + ulong(gid)];
}

// Gated DeltaNet fused step supporting split Z buffer, SiLU/Sigmoid gate, and grouped/modulo K heads.
// grid = (num_v_heads, 1, 1), tg = (128 or 256, 1, 1).
kernel void tv_q35_deltanet_fused_step(
    device const float* QkvConv [[buffer(0)]],
    device const float* ZBuf [[buffer(1)]],
    device const float* Ba [[buffer(2)]],
    device const float* SsmA [[buffer(3)]],
    device const float* DtBias [[buffer(4)]],
    device const float* SsmNorm [[buffer(5)]],
    device float* State [[buffer(6)]],
    device float* DnOut [[buffer(7)]],
    constant Q35DeltaNetParams& p [[buffer(8)]],
    uint vh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (vh >= p.num_v_heads) { return; }
    uint ratio = max(p.num_v_heads / p.num_k_heads, 1u);
    uint kh = ((p.flags & 2u) != 0u) ? (vh / ratio) : (vh % p.num_k_heads);
    uint k_total = p.num_k_heads * p.k_dim;
    uint q_base = kh * p.k_dim;
    uint k_base = k_total + kh * p.k_dim;
    uint v_base = 2u * k_total + vh * p.v_dim;
    uint z_base = p.z_offset + vh * p.v_dim;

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

    float beta = q35_sigmoid(Ba[vh]);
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
    bool use_silu = (p.flags & 1u) != 0u;
    for (uint j = tid; j < p.v_dim; j += tg_size) {
        float zv = ZBuf[z_base + j];
        float g = use_silu ? q35_silu(zv) : q35_sigmoid(zv);
        DnOut[vh * p.v_dim + j] = tg_out[j] * inv_rms * SsmNorm[j] * g;
    }
}

// QK-RMSNorm + NeoX half-split (or interleaved) Partial-RoPE + FP16 KV cache store.
// grid = (num_q_heads + num_kv_heads, 1, 1), tg = (next_pow2(head_dim) <= 256, 1, 1).
kernel void tv_q35_gqa_qknorm_rope_kv_store(
    device const float* QFull [[buffer(0)]], device const float* KCur [[buffer(1)]],
    device const float* VCur [[buffer(2)]], device const float* QNorm [[buffer(3)]],
    device const float* KNorm [[buffer(4)]], device float* QRot [[buffer(5)]],
    device float* QGate [[buffer(6)]], device half* KCache [[buffer(7)]],
    device half* VCache [[buffer(8)]], constant Q35GqaParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tg_vec[256];
    threadgroup float tg_red[256];
    uint hd = p.head_dim;
    uint half_rot = p.rotary_dim >> 1u;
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
                if (p.rope_neox != 0u) {
                    uint d = (tid < half_rot) ? tid : (tid - half_rot);
                    float angle = float(p.pos) * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle);
                    float x0 = tg_vec[d], x1 = tg_vec[d + half_rot];
                    out_val = (tid < half_rot) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                } else {
                    uint pair = tid & ~1u;
                    float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                    out_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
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
                if (p.rope_neox != 0u) {
                    uint d = (tid < half_rot) ? tid : (tid - half_rot);
                    float angle = float(p.pos) * pow(p.rope_theta, -float(2u * d) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle);
                    float x0 = tg_vec[d], x1 = tg_vec[d + half_rot];
                    k_val = (tid < half_rot) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                } else {
                    uint pair = tid & ~1u;
                    float angle = float(p.pos) * pow(p.rope_theta, -float(pair) / float(p.rotary_dim));
                    float cs = cos(angle), sn = sin(angle), x0 = tg_vec[pair], x1 = tg_vec[pair + 1u];
                    k_val = ((tid & 1u) == 0u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
                }
            }
            ulong kv_off = (ulong(kvh) * ulong(p.max_seq_len) + ulong(p.pos)) * ulong(hd) + ulong(tid);
            KCache[kv_off] = half(k_val);
            VCache[kv_off] = half(VCur[kvh * hd + tid]);
        }
    }
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q35RmsNormParams {
        hidden_size: u32,
        eps: f32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q35VecParams {
        count: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q35BatchLoadParams {
        hidden_size: u32,
        token_idx: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q35DeltaNetParams {
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        z_offset: u32,
        flags: u32,
        eps: f32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q35GqaParams {
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos: u32,
        max_seq_len: u32,
        fused_q_gate: u32,
        rope_neox: u32,
        eps: f32,
        rope_theta: f32,
        _pad0: u32,
        _pad1: u32,
    }

    struct Qwen35Pipelines {
        gemv: QuantPsoTable,
        gemv_q4_0: MtlPso,
        rmsnorm: MtlPso,
        residual_add: MtlPso,
        load_batch_token: MtlPso,
        deltanet_conv1d_silu: MtlPso,
        deltanet_fused_step: MtlPso,
        gqa_qknorm_rope_kv: MtlPso,
        gqa_decode_attn: MtlPso,
        gqa_splitkv_stage1: MtlPso,
        gqa_splitkv_grouped_stage1: MtlPso,
        gqa_splitkv_reduce: MtlPso,
        swiglu_mul: MtlPso,
        argmax_stage1: MtlPso,
        argmax_stage2: MtlPso,
    }

    pub(crate) struct GpuQwen35DeltaNetLayer {
        qkv: GpuQuantMatrix,
        gate: Option<GpuQuantMatrix>,
        beta_alpha: GpuQuantMatrix,
        conv1d: MtlBuf,
        ssm_a: MtlBuf,
        dt_bias: MtlBuf,
        ssm_norm: MtlBuf,
        ssm_out: GpuQuantMatrix,
        pub(crate) conv_hist: MtlBuf,
        pub(crate) conv_hist_bytes: usize,
        pub(crate) state: MtlBuf,
        pub(crate) state_bytes: usize,
    }

    pub(crate) enum GpuQwen35AttnLayer {
        DeltaNet(GpuQwen35DeltaNetLayer),
        FullAttn(GpuFullAttnLayer),
    }

    struct GpuQwen35DenseFfn {
        gate: GpuQuantMatrix,
        up: GpuQuantMatrix,
        down: GpuQuantMatrix,
    }

    pub(crate) struct GpuQwen35Layer {
        attn_norm: MtlBuf,
        pub(crate) attn: GpuQwen35AttnLayer,
        ffn_norm: MtlBuf,
        ffn: GpuQwen35DenseFfn,
    }

    struct Qwen35Scratch {
        hidden: MtlBuf,
        cur: MtlBuf,
        block_out: MtlBuf,
        dn_qkv: MtlBuf,
        dn_z: MtlBuf,
        dn_qkv_conv: MtlBuf,
        dn_ba: MtlBuf,
        dn_out: MtlBuf,
        gqa_q_full: MtlBuf,
        gqa_k_cur: MtlBuf,
        gqa_v_cur: MtlBuf,
        gqa_q_rot: MtlBuf,
        gqa_q_gate: MtlBuf,
        gqa_ctx: MtlBuf,
        gqa_split_m: MtlBuf,
        gqa_split_l: MtlBuf,
        gqa_split_o: MtlBuf,
        ffn_gate_out: MtlBuf,
        ffn_up_out: MtlBuf,
        ffn_hidden: MtlBuf,
        logits: MtlBuf,
        argmax_s1_vals: MtlBuf,
        argmax_s1_idxs: MtlBuf,
        argmax_out: MtlBuf,
    }

    pub(crate) struct Qwen35DenseRuntime {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        config: Qwen35DenseConfig,
        psos: Qwen35Pipelines,
        pub(crate) layers: Vec<GpuQwen35Layer>,
        output_norm: MtlBuf,
        output_weight: GpuQuantMatrix,
        scratch: Qwen35Scratch,
        batch_staging: Option<(MtlBuf, usize)>,
        pub(crate) conv_step: usize,
        pub(crate) kv_cap: usize,
        pub(crate) kv_high_water_pos: usize,
    }

    impl Qwen35DenseRuntime {
        pub(crate) fn new(
            device: Retained<ProtocolObject<dyn MTLDevice>>,
            queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
            upload: Qwen35DenseModelUpload,
        ) -> Result<Self, String> {
            validate_qwen35_dense_upload(&upload)?;
            let config = upload.config;

            let quant_lib = compile_library(&device, MSL_QWEN4_QUANT_KERNELS)
                .map_err(|e| format!("compile Qwen35 quant MSL: {e}"))?;
            let q4_lib = compile_library(&device, MSL_QWEN4_Q4_KERNELS)
                .map_err(|e| format!("compile Qwen35 Q4_0 MSL: {e}"))?;
            let arch_lib = compile_library(&device, MSL_QWEN4_ARCH_KERNELS)
                .map_err(|e| format!("compile Qwen35 arch MSL: {e}"))?;
            let tok2_lib = compile_library(&device, MSL_QWEN4_2TOK_KERNELS)
                .map_err(|e| format!("compile Qwen35 2-tok MSL: {e}"))?;
            let q35_lib = compile_library(&device, MSL_QWEN35_DENSE_KERNELS)
                .map_err(|e| format!("compile Qwen35 dense MSL: {e}"))?;

            let p_lib = |lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>, name: &str| {
                pipeline_from_library(&device, lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };

            let psos = Qwen35Pipelines {
                gemv: QuantPsoTable::load(&device, &quant_lib, "tv_q4r_gemv")?,
                gemv_q4_0: p_lib(&q4_lib, "tv_q4r_gemv_q4_0")?,
                rmsnorm: p_lib(&q35_lib, "tv_q35_rmsnorm_f32")?,
                residual_add: p_lib(&q35_lib, "tv_q35_residual_add_f32")?,
                load_batch_token: p_lib(&q35_lib, "tv_q35_load_batch_token")?,
                deltanet_conv1d_silu: p_lib(&arch_lib, "tv_q4r_deltanet_conv1d_silu")?,
                deltanet_fused_step: p_lib(&q35_lib, "tv_q35_deltanet_fused_step")?,
                gqa_qknorm_rope_kv: p_lib(&q35_lib, "tv_q35_gqa_qknorm_rope_kv_store")?,
                gqa_decode_attn: p_lib(&arch_lib, "tv_q4r_gqa_decode_attn_gated")?,
                gqa_splitkv_stage1: p_lib(&tok2_lib, "tv_q4m_gqa_splitkv_stage1")?,
                gqa_splitkv_grouped_stage1: p_lib(&tok2_lib, "tv_q4m_gqa_splitkv_grouped_stage1")?,
                gqa_splitkv_reduce: p_lib(&tok2_lib, "tv_q4m_gqa_splitkv_reduce")?,
                swiglu_mul: p_lib(&arch_lib, "tv_q4r_swiglu_mul")?,
                argmax_stage1: p_lib(&arch_lib, "tv_q4r_argmax_stage1")?,
                argmax_stage2: p_lib(&arch_lib, "tv_q4r_argmax_stage2")?,
            };

            let kv_cap = initial_kv_capacity_for_1m(config.max_seq_len);
            let mut layers = Vec::with_capacity(config.num_layers);
            for layer in upload.layers {
                let attn_norm = upload_f32_vec(&device, layer.attn_norm)?;
                let attn = match layer.attn {
                    Qwen35AttnUpload::DeltaNet(dn) => {
                        let k_total = config.deltanet_num_k_heads * config.deltanet_k_dim;
                        let v_total = config.deltanet_num_v_heads * config.deltanet_v_dim;
                        let conv_ch = 2 * k_total + v_total;
                        let hist_steps = config.deltanet_conv_kernel.saturating_sub(1);
                        let conv_hist_bytes = hist_steps * conv_ch * core::mem::size_of::<f32>();
                        let state_bytes = config.deltanet_num_v_heads
                            * config.deltanet_k_dim
                            * config.deltanet_v_dim
                            * core::mem::size_of::<f32>();
                        let gate = match dn.gate {
                            Some(g) => Some(upload_matrix(&device, g)?),
                            None => None,
                        };
                        GpuQwen35AttnLayer::DeltaNet(GpuQwen35DeltaNetLayer {
                            qkv: upload_matrix(&device, dn.qkv)?,
                            gate,
                            beta_alpha: upload_matrix(&device, dn.beta_alpha)?,
                            conv1d: upload_f32_vec(&device, dn.conv1d)?,
                            ssm_a: upload_f32_vec(&device, dn.ssm_a)?,
                            dt_bias: upload_f32_vec(&device, dn.dt_bias)?,
                            ssm_norm: upload_f32_vec(&device, dn.ssm_norm)?,
                            ssm_out: upload_matrix(&device, dn.ssm_out)?,
                            conv_hist: alloc_zeroed_buf(&device, conv_hist_bytes)?,
                            conv_hist_bytes,
                            state: alloc_zeroed_buf(&device, state_bytes)?,
                            state_bytes,
                        })
                    }
                    Qwen35AttnUpload::FullAttn(fa) => {
                        let q_total = config.full_attn_heads * config.full_attn_head_dim;
                        let fused_q_gate = fa.wq.rows == 2 * q_total;
                        let kv_rows = config.full_attn_kv_heads * kv_cap;
                        let kv_cache_bytes =
                            kv_rows * config.full_attn_head_dim * core::mem::size_of::<u16>();
                        // Start compact and grow dynamically up to 1M (`config.max_seq_len`).
                        let k_cache = alloc_shared_buffer(&device, kv_cache_bytes.max(16))
                            .map_err(|e| format!("alloc Qwen35 k_cache: {e}"))?;
                        let v_cache = alloc_shared_buffer(&device, kv_cache_bytes.max(16))
                            .map_err(|e| format!("alloc Qwen35 v_cache: {e}"))?;
                        GpuQwen35AttnLayer::FullAttn(GpuFullAttnLayer {
                            wq: upload_matrix(&device, fa.wq)?,
                            wk: upload_matrix(&device, fa.wk)?,
                            wv: upload_matrix(&device, fa.wv)?,
                            wo: upload_matrix(&device, fa.wo)?,
                            q_norm: upload_f32_vec(&device, fa.q_norm)?,
                            k_norm: upload_f32_vec(&device, fa.k_norm)?,
                            k_cache,
                            v_cache,
                            k_scales: None,
                            v_scales: None,
                            kv_cache_bytes,
                            kv_scales_bytes: 0,
                            fused_q_gate,
                        })
                    }
                };
                let ffn_norm = upload_f32_vec(&device, layer.ffn_norm)?;
                let ffn = GpuQwen35DenseFfn {
                    gate: upload_matrix(&device, layer.ffn.gate)?,
                    up: upload_matrix(&device, layer.ffn.up)?,
                    down: upload_matrix(&device, layer.ffn.down)?,
                };
                layers.push(GpuQwen35Layer {
                    attn_norm,
                    attn,
                    ffn_norm,
                    ffn,
                });
            }

            let output_norm = upload_f32_vec(&device, upload.output_norm)?;
            let output_weight = upload_matrix(&device, upload.output_weight)?;

            let f32_sz = core::mem::size_of::<f32>();
            let k_total = config.deltanet_num_k_heads * config.deltanet_k_dim;
            let v_total = config.deltanet_num_v_heads * config.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;
            let q_total = config.full_attn_heads * config.full_attn_head_dim;
            let kv_total = config.full_attn_kv_heads * config.full_attn_head_dim;

            let scratch = Qwen35Scratch {
                hidden: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                cur: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                block_out: alloc_zeroed_buf(&device, config.hidden_size * f32_sz)?,
                dn_qkv: alloc_zeroed_buf(&device, (conv_ch + v_total).max(1) * f32_sz)?,
                dn_z: alloc_zeroed_buf(&device, v_total.max(1) * f32_sz)?,
                dn_qkv_conv: alloc_zeroed_buf(&device, conv_ch.max(1) * f32_sz)?,
                dn_ba: alloc_zeroed_buf(
                    &device,
                    (2 * config.deltanet_num_v_heads).max(1) * f32_sz,
                )?,
                dn_out: alloc_zeroed_buf(&device, v_total.max(1) * f32_sz)?,
                gqa_q_full: alloc_zeroed_buf(&device, (2 * q_total).max(1) * f32_sz)?,
                gqa_k_cur: alloc_zeroed_buf(&device, kv_total.max(1) * f32_sz)?,
                gqa_v_cur: alloc_zeroed_buf(&device, kv_total.max(1) * f32_sz)?,
                gqa_q_rot: alloc_zeroed_buf(&device, q_total.max(1) * f32_sz)?,
                gqa_q_gate: alloc_zeroed_buf(&device, q_total.max(1) * f32_sz)?,
                gqa_ctx: alloc_zeroed_buf(&device, q_total.max(1) * f32_sz)?,
                gqa_split_m: alloc_zeroed_buf(
                    &device,
                    config.full_attn_heads.max(1) * 16 * f32_sz,
                )?,
                gqa_split_l: alloc_zeroed_buf(
                    &device,
                    config.full_attn_heads.max(1) * 16 * f32_sz,
                )?,
                gqa_split_o: alloc_zeroed_buf(&device, q_total.max(1) * 16 * f32_sz)?,
                ffn_gate_out: alloc_zeroed_buf(&device, config.ffn_dim * f32_sz)?,
                ffn_up_out: alloc_zeroed_buf(&device, config.ffn_dim * f32_sz)?,
                ffn_hidden: alloc_zeroed_buf(&device, config.ffn_dim * f32_sz)?,
                logits: alloc_zeroed_buf(&device, config.vocab_size * f32_sz)?,
                argmax_s1_vals: alloc_zeroed_buf(&device, 256 * f32_sz)?,
                argmax_s1_idxs: alloc_zeroed_buf(&device, 256 * core::mem::size_of::<u32>())?,
                argmax_out: alloc_zeroed_buf(&device, core::mem::size_of::<u32>())?,
            };

            Ok(Self {
                device,
                queue,
                config,
                psos,
                layers,
                output_norm,
                output_weight,
                scratch,
                batch_staging: None,
                conv_step: 0,
                kv_cap,
                kv_high_water_pos: 0,
            })
        }

        pub(crate) fn ensure_kv_capacity(&mut self, needed: usize) -> Result<(), String> {
            if needed <= self.kv_cap {
                return Ok(());
            }
            let new_cap = next_growing_kv_capacity(self.kv_cap, needed, self.config.max_seq_len)
                .map_err(|e| format!("grow Qwen35 KV cache: {e}"))?;
            let old_cap = self.kv_cap;
            let n_kvh = self.config.full_attn_kv_heads;
            let hd = self.config.full_attn_head_dim;
            let new_bytes = n_kvh
                .checked_mul(new_cap)
                .and_then(|v| v.checked_mul(hd))
                .and_then(|v| v.checked_mul(core::mem::size_of::<u16>()))
                .ok_or_else(|| "grown Qwen35 KV cache byte size overflow".to_string())?;
            let mut replacements = Vec::new();
            for (idx, layer) in self.layers.iter().enumerate() {
                if matches!(layer.attn, GpuQwen35AttnLayer::FullAttn(_)) {
                    let nk = alloc_shared_buffer(&self.device, new_bytes.max(16))
                        .map_err(|e| format!("alloc grown Qwen35 k_cache: {e}"))?;
                    let nv = alloc_shared_buffer(&self.device, new_bytes.max(16))
                        .map_err(|e| format!("alloc grown Qwen35 v_cache: {e}"))?;
                    replacements.push((idx, nk, nv));
                }
            }
            let active = self.kv_high_water_pos.min(old_cap);
            if active > 0 && !replacements.is_empty() {
                let copy_bytes = active * hd * core::mem::size_of::<u16>();
                let cmd_buf = self
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
                // SAFETY: Valid MTLCommandBuffer returning autoreleased blit encoder.
                let blit: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
                let blit = blit.ok_or_else(|| "blitCommandEncoder returned nil".to_string())?;
                for (idx, nk, nv) in &replacements {
                    if let GpuQwen35AttnLayer::FullAttn(fa) = &self.layers[*idx].attn {
                        for kvh in 0..n_kvh {
                            let src_off = kvh * old_cap * hd * core::mem::size_of::<u16>();
                            let dst_off = kvh * new_cap * hd * core::mem::size_of::<u16>();
                            // SAFETY: Blit ranges are strictly within old/new KV buffers.
                            unsafe {
                                let _: () = msg_send![
                                    &*blit,
                                    copyFromBuffer: &*fa.k_cache,
                                    sourceOffset: src_off,
                                    toBuffer: &**nk,
                                    destinationOffset: dst_off,
                                    size: copy_bytes
                                ];
                                let _: () = msg_send![
                                    &*blit,
                                    copyFromBuffer: &*fa.v_cache,
                                    sourceOffset: src_off,
                                    toBuffer: &**nv,
                                    destinationOffset: dst_off,
                                    size: copy_bytes
                                ];
                            }
                        }
                    }
                }
                // SAFETY: Ends the active blit encoder.
                unsafe {
                    let _: () = msg_send![&*blit, endEncoding];
                }
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                check_command_buffer_status(&cmd_buf)
                    .map_err(|e| format!("Qwen35 KV growth blit failed: {e}"))?;
            }
            for (idx, nk, nv) in replacements {
                if let GpuQwen35AttnLayer::FullAttn(fa) = &mut self.layers[idx].attn {
                    fa.k_cache = nk;
                    fa.v_cache = nv;
                    fa.kv_cache_bytes = new_bytes;
                }
            }
            self.kv_cap = new_cap;
            Ok(())
        }

        pub(crate) fn total_kv_cache_bytes(&self) -> usize {
            self.layers
                .iter()
                .map(|l| match &l.attn {
                    GpuQwen35AttnLayer::FullAttn(fa) => 2 * fa.kv_cache_bytes,
                    GpuQwen35AttnLayer::DeltaNet(_) => 0,
                })
                .sum()
        }

        pub(crate) fn reset_state(&mut self) {
            let active_tokens = self.kv_high_water_pos.min(self.kv_cap);
            let head_stride_bytes =
                self.kv_cap * self.config.full_attn_head_dim * core::mem::size_of::<u16>();
            let active_head_bytes =
                active_tokens * self.config.full_attn_head_dim * core::mem::size_of::<u16>();

            for layer in &self.layers {
                match &layer.attn {
                    GpuQwen35AttnLayer::DeltaNet(dn) => {
                        zero_shared_buffer(&dn.conv_hist, dn.conv_hist_bytes);
                        zero_shared_buffer(&dn.state, dn.state_bytes);
                    }
                    GpuQwen35AttnLayer::FullAttn(fa) => {
                        if active_head_bytes > 0 {
                            for kvh in 0..self.config.full_attn_kv_heads {
                                let off = kvh * head_stride_bytes;
                                // SAFETY: `off + active_head_bytes <= fa.kv_cache_bytes`.
                                unsafe {
                                    core::ptr::write_bytes(
                                        fa.k_cache.contents().as_ptr().cast::<u8>().add(off),
                                        0,
                                        active_head_bytes,
                                    );
                                    core::ptr::write_bytes(
                                        fa.v_cache.contents().as_ptr().cast::<u8>().add(off),
                                        0,
                                        active_head_bytes,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            self.conv_step = 0;
            self.kv_high_water_pos = 0;
        }

        fn encode_quant_gemv(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &GpuQuantMatrix,
            out: &ProtocolObject<dyn MTLBuffer>,
        ) {
            let blocks = w.cols / w.kind.block_elems();
            let params = Q4rGemvParams {
                in_dim: w.cols as u32,
                out_dim: w.rows as u32,
                blocks_per_row: blocks as u32,
                _pad: 0,
            };
            let tg_h = match w.kind {
                Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0 | Qwen4QuantKind::Q5K => 2,
                _ => 4,
            };
            let pso = if w.kind == Qwen4QuantKind::Q4_0 {
                &self.psos.gemv_q4_0
            } else {
                self.psos.gemv.get(w.kind)
            };
            encode_dispatch(
                encoder,
                pso,
                &[x, &w.buf, out],
                Some((
                    core::ptr::from_ref(&params).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    3,
                )),
                mtl_sz(w.rows.div_ceil(4), 1),
                mtl_sz(32, tg_h),
            );
        }

        fn encode_rmsnorm(
            &self,
            encoder: &AnyObject,
            input: &ProtocolObject<dyn MTLBuffer>,
            weight: &ProtocolObject<dyn MTLBuffer>,
            out: &ProtocolObject<dyn MTLBuffer>,
        ) {
            let p = Q35RmsNormParams {
                hidden_size: self.config.hidden_size as u32,
                eps: self.config.rms_eps,
                _pad0: 0,
                _pad1: 0,
            };
            encode_dispatch(
                encoder,
                &self.psos.rmsnorm,
                &[input, weight, out],
                Some((
                    core::ptr::from_ref(&p).cast::<c_void>(),
                    core::mem::size_of::<Q35RmsNormParams>(),
                    3,
                )),
                mtl_sz(1, 1),
                mtl_sz(256, 1),
            );
        }

        fn encode_residual_add(
            &self,
            encoder: &AnyObject,
            hidden: &ProtocolObject<dyn MTLBuffer>,
            delta: &ProtocolObject<dyn MTLBuffer>,
        ) {
            let p = Q35VecParams {
                count: self.config.hidden_size as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                &self.psos.residual_add,
                &[hidden, delta],
                Some((
                    core::ptr::from_ref(&p).cast::<c_void>(),
                    core::mem::size_of::<Q35VecParams>(),
                    2,
                )),
                mtl_sz(self.config.hidden_size.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
        }

        fn encode_deltanet(
            &self,
            encoder: &AnyObject,
            dn: &GpuQwen35DeltaNetLayer,
            conv_step: usize,
        ) {
            let c = &self.config;
            let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
            let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;

            self.encode_quant_gemv(encoder, &self.scratch.cur, &dn.qkv, &self.scratch.dn_qkv);
            if let Some(gate) = &dn.gate {
                self.encode_quant_gemv(encoder, &self.scratch.cur, gate, &self.scratch.dn_z);
            }
            self.encode_quant_gemv(
                encoder,
                &self.scratch.cur,
                &dn.beta_alpha,
                &self.scratch.dn_ba,
            );
            memory_barrier(encoder);

            let hist_steps = c.deltanet_conv_kernel.saturating_sub(1);
            let conv_params = Q4aPleConvParams {
                channels: conv_ch as u32,
                kernel_size: c.deltanet_conv_kernel as u32,
                dilation: 1,
                hist_steps: hist_steps as u32,
                step_idx: conv_step as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                &self.psos.deltanet_conv1d_silu,
                &[
                    &self.scratch.dn_qkv,
                    &dn.conv1d,
                    &dn.conv_hist,
                    &self.scratch.dn_qkv_conv,
                ],
                Some((
                    core::ptr::from_ref(&conv_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aPleConvParams>(),
                    4,
                )),
                mtl_sz(conv_ch.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            let (z_buf, z_offset) = if dn.gate.is_some() {
                (&self.scratch.dn_z, 0_u32)
            } else {
                (&self.scratch.dn_qkv, conv_ch as u32)
            };
            let flags =
                u32::from(c.deltanet_silu_gate) | (u32::from(c.deltanet_grouped_k_heads) << 1);
            let dn_params = Q35DeltaNetParams {
                num_k_heads: c.deltanet_num_k_heads as u32,
                num_v_heads: c.deltanet_num_v_heads as u32,
                k_dim: c.deltanet_k_dim as u32,
                v_dim: c.deltanet_v_dim as u32,
                z_offset,
                flags,
                eps: c.rms_eps,
                _pad: 0,
            };
            let tg_width = if (c.deltanet_k_dim == 128 && c.deltanet_v_dim == 128)
                || c.deltanet_v_dim > 128
                || c.deltanet_k_dim > 128
            {
                256
            } else {
                128
            };
            encode_dispatch(
                encoder,
                &self.psos.deltanet_fused_step,
                &[
                    &self.scratch.dn_qkv_conv,
                    z_buf,
                    &self.scratch.dn_ba,
                    &dn.ssm_a,
                    &dn.dt_bias,
                    &dn.ssm_norm,
                    &dn.state,
                    &self.scratch.dn_out,
                ],
                Some((
                    core::ptr::from_ref(&dn_params).cast::<c_void>(),
                    core::mem::size_of::<Q35DeltaNetParams>(),
                    8,
                )),
                mtl_sz(c.deltanet_num_v_heads, 1),
                mtl_sz(tg_width, 1),
            );
            memory_barrier(encoder);

            self.encode_quant_gemv(
                encoder,
                &self.scratch.dn_out,
                &dn.ssm_out,
                &self.scratch.block_out,
            );
            memory_barrier(encoder);
            self.encode_residual_add(encoder, &self.scratch.hidden, &self.scratch.block_out);
            memory_barrier(encoder);
        }

        fn encode_full_attn(&self, encoder: &AnyObject, fa: &GpuFullAttnLayer, pos: usize) {
            let c = &self.config;
            self.encode_quant_gemv(encoder, &self.scratch.cur, &fa.wq, &self.scratch.gqa_q_full);
            self.encode_quant_gemv(encoder, &self.scratch.cur, &fa.wk, &self.scratch.gqa_k_cur);
            self.encode_quant_gemv(encoder, &self.scratch.cur, &fa.wv, &self.scratch.gqa_v_cur);
            memory_barrier(encoder);

            let q35_gqa_p = Q35GqaParams {
                num_q_heads: c.full_attn_heads as u32,
                num_kv_heads: c.full_attn_kv_heads as u32,
                head_dim: c.full_attn_head_dim as u32,
                rotary_dim: c.partial_rotary_dim as u32,
                pos: pos as u32,
                max_seq_len: self.kv_cap as u32,
                fused_q_gate: u32::from(fa.fused_q_gate),
                rope_neox: u32::from(c.rope_neox),
                eps: c.rms_eps,
                rope_theta: c.rope_theta,
                _pad0: 0,
                _pad1: 0,
            };
            let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256);
            encode_dispatch(
                encoder,
                &self.psos.gqa_qknorm_rope_kv,
                &[
                    &self.scratch.gqa_q_full,
                    &self.scratch.gqa_k_cur,
                    &self.scratch.gqa_v_cur,
                    &fa.q_norm,
                    &fa.k_norm,
                    &self.scratch.gqa_q_rot,
                    &self.scratch.gqa_q_gate,
                    &fa.k_cache,
                    &fa.v_cache,
                ],
                Some((
                    core::ptr::from_ref(&q35_gqa_p).cast::<c_void>(),
                    core::mem::size_of::<Q35GqaParams>(),
                    9,
                )),
                mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, 1),
                mtl_sz(qk_tg, 1),
            );
            memory_barrier(encoder);

            if pos >= 256 {
                let q_total = c.full_attn_heads * c.full_attn_head_dim;
                let sp_p = Q4mGqaMTokParams {
                    num_q_heads: c.full_attn_heads as u32,
                    num_kv_heads: c.full_attn_kv_heads as u32,
                    head_dim: c.full_attn_head_dim as u32,
                    rotary_dim: c.partial_rotary_dim as u32,
                    pos0: pos as u32,
                    max_seq_len: self.kv_cap as u32,
                    fused_q_gate: u32::from(fa.fused_q_gate),
                    eps: c.rms_eps,
                    rope_theta: c.rope_theta,
                    q_full_stride_elems: fa.wq.rows as u32,
                    kv_stride_elems: (c.full_attn_kv_heads * c.full_attn_head_dim) as u32,
                    q_stride_elems: q_total as u32,
                    m_tokens: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let sp_ptr = core::ptr::from_ref(&sp_p).cast::<c_void>();
                let sp_sz = core::mem::size_of::<Q4mGqaMTokParams>();
                let use_grouped = c.full_attn_kv_heads > 0
                    && c.full_attn_heads > c.full_attn_kv_heads
                    && c.full_attn_heads % c.full_attn_kv_heads == 0
                    && (c.full_attn_head_dim & 3) == 0
                    && c.full_attn_head_dim <= 256;
                let (s1_pso, s1_w, s1_tg) = if use_grouped {
                    let g = c.full_attn_heads / c.full_attn_kv_heads;
                    (
                        &self.psos.gqa_splitkv_grouped_stage1,
                        c.full_attn_kv_heads * g.div_ceil(8),
                        256,
                    )
                } else {
                    (&self.psos.gqa_splitkv_stage1, c.full_attn_heads, 128)
                };
                encode_dispatch(
                    encoder,
                    s1_pso,
                    &[
                        &self.scratch.gqa_q_rot,
                        &fa.k_cache,
                        &fa.v_cache,
                        &self.scratch.gqa_split_m,
                        &self.scratch.gqa_split_l,
                        &self.scratch.gqa_split_o,
                    ],
                    Some((sp_ptr, sp_sz, 6)),
                    MtlSize {
                        width: s1_w,
                        height: 16,
                        depth: 1,
                    },
                    mtl_sz(s1_tg, 1),
                );
                memory_barrier(encoder);
                encode_dispatch(
                    encoder,
                    &self.psos.gqa_splitkv_reduce,
                    &[
                        &self.scratch.gqa_split_m,
                        &self.scratch.gqa_split_l,
                        &self.scratch.gqa_split_o,
                        &self.scratch.gqa_q_gate,
                        &self.scratch.gqa_ctx,
                    ],
                    Some((sp_ptr, sp_sz, 5)),
                    mtl_sz(c.full_attn_heads, 1),
                    mtl_sz(128, 1),
                );
            } else {
                let gqa_p = Q4aGqaParams {
                    num_q_heads: c.full_attn_heads as u32,
                    num_kv_heads: c.full_attn_kv_heads as u32,
                    head_dim: c.full_attn_head_dim as u32,
                    rotary_dim: c.partial_rotary_dim as u32,
                    pos: pos as u32,
                    max_seq_len: self.kv_cap as u32,
                    fused_q_gate: u32::from(fa.fused_q_gate),
                    eps: c.rms_eps,
                    rope_theta: c.rope_theta,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                encode_dispatch(
                    encoder,
                    &self.psos.gqa_decode_attn,
                    &[
                        &self.scratch.gqa_q_rot,
                        &self.scratch.gqa_q_gate,
                        &fa.k_cache,
                        &fa.v_cache,
                        &self.scratch.gqa_ctx,
                    ],
                    Some((
                        core::ptr::from_ref(&gqa_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aGqaParams>(),
                        5,
                    )),
                    mtl_sz(c.full_attn_heads, 1),
                    mtl_sz(128, 1),
                );
            }
            memory_barrier(encoder);

            self.encode_quant_gemv(
                encoder,
                &self.scratch.gqa_ctx,
                &fa.wo,
                &self.scratch.block_out,
            );
            memory_barrier(encoder);
            self.encode_residual_add(encoder, &self.scratch.hidden, &self.scratch.block_out);
            memory_barrier(encoder);
        }

        fn encode_dense_ffn(&self, encoder: &AnyObject, ffn: &GpuQwen35DenseFfn) {
            let c = &self.config;
            self.encode_quant_gemv(
                encoder,
                &self.scratch.cur,
                &ffn.gate,
                &self.scratch.ffn_gate_out,
            );
            self.encode_quant_gemv(
                encoder,
                &self.scratch.cur,
                &ffn.up,
                &self.scratch.ffn_up_out,
            );
            memory_barrier(encoder);

            let vec_p = Q4aVecParams {
                count: c.ffn_dim as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                &self.psos.swiglu_mul,
                &[
                    &self.scratch.ffn_gate_out,
                    &self.scratch.ffn_up_out,
                    &self.scratch.ffn_hidden,
                ],
                Some((
                    core::ptr::from_ref(&vec_p).cast::<c_void>(),
                    core::mem::size_of::<Q4aVecParams>(),
                    3,
                )),
                mtl_sz(c.ffn_dim.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            self.encode_quant_gemv(
                encoder,
                &self.scratch.ffn_hidden,
                &ffn.down,
                &self.scratch.block_out,
            );
            memory_barrier(encoder);
            self.encode_residual_add(encoder, &self.scratch.hidden, &self.scratch.block_out);
            memory_barrier(encoder);
        }

        fn encode_decoder_layers(&self, encoder: &AnyObject, pos: usize, conv_step: usize) {
            for layer in &self.layers {
                self.encode_rmsnorm(
                    encoder,
                    &self.scratch.hidden,
                    &layer.attn_norm,
                    &self.scratch.cur,
                );
                memory_barrier(encoder);
                match &layer.attn {
                    GpuQwen35AttnLayer::DeltaNet(dn) => {
                        self.encode_deltanet(encoder, dn, conv_step);
                    }
                    GpuQwen35AttnLayer::FullAttn(fa) => {
                        self.encode_full_attn(encoder, fa, pos);
                    }
                }
                self.encode_rmsnorm(
                    encoder,
                    &self.scratch.hidden,
                    &layer.ffn_norm,
                    &self.scratch.cur,
                );
                memory_barrier(encoder);
                self.encode_dense_ffn(encoder, &layer.ffn);
            }
        }

        fn run_step(
            &mut self,
            token_embd: &[f32],
            pos: usize,
            prefill_only: bool,
            run_argmax: bool,
        ) -> Result<(), String> {
            let c = &self.config;
            if token_embd.len() != c.hidden_size {
                return Err(format!(
                    "token_embd len ({}) does not match hidden_size ({})",
                    token_embd.len(),
                    c.hidden_size
                ));
            }
            if pos >= c.max_seq_len {
                return Err(format!(
                    "pos ({pos}) exceeds max_seq_len ({})",
                    c.max_seq_len
                ));
            }
            self.ensure_kv_capacity(pos + 1)?;
            let c = &self.config;
            write_shared_f32(&self.scratch.hidden, token_embd);

            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: Concurrent compute encoder within a single command buffer.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1usize] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoderWithDispatchType returned nil".to_string()
            })?;

            self.encode_decoder_layers(&encoder, pos, self.conv_step);

            if !prefill_only {
                self.encode_rmsnorm(
                    &encoder,
                    &self.scratch.hidden,
                    &self.output_norm,
                    &self.scratch.cur,
                );
                memory_barrier(&encoder);
                self.encode_quant_gemv(
                    &encoder,
                    &self.scratch.cur,
                    &self.output_weight,
                    &self.scratch.logits,
                );
                if run_argmax {
                    memory_barrier(&encoder);
                    let vocab_p = Q4aVecParams {
                        count: c.vocab_size as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    encode_dispatch(
                        &encoder,
                        &self.psos.argmax_stage1,
                        &[
                            &self.scratch.logits,
                            &self.scratch.argmax_s1_vals,
                            &self.scratch.argmax_s1_idxs,
                        ],
                        Some((
                            core::ptr::from_ref(&vocab_p).cast::<c_void>(),
                            core::mem::size_of::<Q4aVecParams>(),
                            3,
                        )),
                        mtl_sz(256, 1),
                        mtl_sz(256, 1),
                    );
                    memory_barrier(&encoder);
                    encode_dispatch(
                        &encoder,
                        &self.psos.argmax_stage2,
                        &[
                            &self.scratch.argmax_s1_vals,
                            &self.scratch.argmax_s1_idxs,
                            &self.scratch.argmax_out,
                        ],
                        None,
                        mtl_sz(1, 1),
                        mtl_sz(256, 1),
                    );
                }
            }

            // SAFETY: Ends the single compute command encoder for this command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("Metal Qwen35 dense command buffer failed: {e}"))?;
            self.conv_step = self.conv_step.saturating_add(1);
            if pos + 1 > self.kv_high_water_pos {
                self.kv_high_water_pos = pos + 1;
            }
            Ok(())
        }

        pub(crate) fn step_token_argmax(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<u32, String> {
            self.run_step(token_embd, pos, false, true)?;
            read_shared_u32_scalar(&self.scratch.argmax_out)
                .map_err(|e| format!("read Qwen35 argmax scalar: {e}"))
        }

        pub(crate) fn step_token_logits(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<Vec<f32>, String> {
            self.run_step(token_embd, pos, false, false)?;
            read_shared_output_buffer(&self.scratch.logits, self.config.vocab_size)
                .map_err(|e| format!("read Qwen35 logits buffer: {e}"))
        }

        pub(crate) fn step_token_prefill_only(
            &mut self,
            token_embd: &[f32],
            pos: usize,
        ) -> Result<(), String> {
            self.run_step(token_embd, pos, true, false)
        }

        pub(crate) fn prefill_tokens_batch(
            &mut self,
            token_embds: &[&[f32]],
            start_pos: usize,
        ) -> Result<(), String> {
            const CHUNK: usize = 16;
            let n_tokens = token_embds.len();
            if n_tokens == 0 {
                return Ok(());
            }
            let hidden = self.config.hidden_size;
            if start_pos.saturating_add(n_tokens) > self.config.max_seq_len {
                return Err(format!(
                    "start_pos ({start_pos}) + n_tokens ({n_tokens}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            self.ensure_kv_capacity(start_pos + n_tokens)?;
            for (i, tok) in token_embds.iter().enumerate() {
                if tok.len() != hidden {
                    return Err(format!(
                        "token_embds[{i}] len ({}) != hidden_size ({hidden})",
                        tok.len()
                    ));
                }
            }
            let req_cap = n_tokens.min(CHUNK);
            let f32_sz = core::mem::size_of::<f32>();
            let need_realloc = match &self.batch_staging {
                Some((_, cap)) => *cap < req_cap,
                None => true,
            };
            if need_realloc {
                let buf = alloc_zeroed_buf(&self.device, req_cap * hidden * f32_sz)?;
                self.batch_staging = Some((buf, req_cap));
            }

            let mut offset = 0_usize;
            while offset < n_tokens {
                let chunk_len = (n_tokens - offset).min(CHUNK);
                let tok_buf = self
                    .batch_staging
                    .as_ref()
                    .ok_or_else(|| "missing Qwen35 batch_staging".to_string())?
                    .0
                    .clone();
                for t in 0..chunk_len {
                    write_shared_f32_at(&tok_buf, t * hidden, token_embds[offset + t]);
                }

                let cmd_buf = self
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
                // SAFETY: Concurrent compute encoder for this chunk command buffer.
                let encoder: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*cmd_buf, computeCommandEncoderWithDispatchType: 1usize] };
                let encoder = encoder.ok_or_else(|| {
                    "MTLCommandBuffer::computeCommandEncoderWithDispatchType returned nil"
                        .to_string()
                })?;

                for t in 0..chunk_len {
                    let lp = Q35BatchLoadParams {
                        hidden_size: hidden as u32,
                        token_idx: t as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    encode_dispatch(
                        &encoder,
                        &self.psos.load_batch_token,
                        &[&tok_buf, &self.scratch.hidden],
                        Some((
                            core::ptr::from_ref(&lp).cast::<c_void>(),
                            core::mem::size_of::<Q35BatchLoadParams>(),
                            2,
                        )),
                        mtl_sz(hidden.div_ceil(256), 1),
                        mtl_sz(256, 1),
                    );
                    memory_barrier(&encoder);
                    self.encode_decoder_layers(
                        &encoder,
                        start_pos + offset + t,
                        self.conv_step + t,
                    );
                }

                // SAFETY: Ends the compute encoder for this chunk.
                unsafe {
                    let _: () = msg_send![&*encoder, endEncoding];
                }
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();
                check_command_buffer_status(&cmd_buf)
                    .map_err(|e| format!("Metal Qwen35 batch prefill failed: {e}"))?;
                self.conv_step = self.conv_step.saturating_add(chunk_len);
                let end_pos = start_pos + offset + chunk_len;
                if end_pos > self.kv_high_water_pos {
                    self.kv_high_water_pos = end_pos;
                }
                offset += chunk_len;
            }
            Ok(())
        }
    }

    fn alloc_dummy_mat(device: &ProtocolObject<dyn MTLDevice>) -> Result<GpuQuantMatrix, String> {
        Ok(GpuQuantMatrix {
            buf: alloc_zeroed_buf(device, 16)?,
            rows: 1,
            cols: 1,
            kind: Qwen4QuantKind::F32,
        })
    }

    fn alloc_dummy_scratch(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Qwen4ScratchBuffers, String> {
        let b = || alloc_zeroed_buf(device, 16);
        Ok(Qwen4ScratchBuffers {
            token_embd: b()?,
            ple_emb: b()?,
            res_hc: b()?,
            hc_xn: b()?,
            hc_lo_inject: b()?,
            hc_lo_silu: b()?,
            hc_inject: b()?,
            hc_gate: b()?,
            cur: b()?,
            block_out: b()?,
            ple_key_out: b()?,
            ple_val_out: b()?,
            ple_gated: b()?,
            ple_normed: b()?,
            dn_qkv_z: b()?,
            dn_qkv_conv: b()?,
            dn_ba: b()?,
            dn_out: b()?,
            gqa_q_full: b()?,
            gqa_k_cur: b()?,
            gqa_v_cur: b()?,
            gqa_q_rot: b()?,
            gqa_q_gate: b()?,
            gqa_ctx: b()?,
            gqa_split_m: b()?,
            gqa_split_l: b()?,
            gqa_split_o: b()?,
            moe_router_logits: b()?,
            moe_top_ids: b()?,
            moe_top_weights: b()?,
            moe_hidden: b()?,
            moe_up_tmp: b()?,
            shexp_gate_out: b()?,
            shexp_up_out: b()?,
            shexp_hidden: b()?,
            shexp_out: b()?,
            logits: b()?,
            argmax_s1_vals: b()?,
            argmax_s1_idxs: b()?,
            argmax_out: b()?,
        })
    }

    fn compile_dummy_base_psos(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Qwen4Pipelines, String> {
        let quant_lib = compile_library(device, MSL_QWEN4_QUANT_KERNELS)
            .map_err(|e| format!("compile Qwen4 quant MSL: {e}"))?;
        let q4_lib = compile_library(device, MSL_QWEN4_Q4_KERNELS)
            .map_err(|e| format!("compile Qwen4 Q4_0 MSL: {e}"))?;
        let arch_lib = compile_library(device, MSL_QWEN4_ARCH_KERNELS)
            .map_err(|e| format!("compile Qwen4 arch MSL: {e}"))?;
        let tok2_lib = compile_library(device, MSL_QWEN4_2TOK_KERNELS)
            .map_err(|e| format!("compile Qwen4 2-tok MSL: {e}"))?;
        let p = |lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>, name: &str| {
            pipeline_from_library(device, lib, name).map_err(|e| format!("compile PSO {name}: {e}"))
        };
        Ok(Qwen4Pipelines {
            gemv: QuantPsoTable::load(device, &quant_lib, "tv_q4r_gemv")?,
            gemv_q4_0: p(&q4_lib, "tv_q4r_gemv_q4_0")?,
            shexp_gate_up_q8_0: p(&quant_lib, "tv_q4r_shexp_gate_up_swiglu_q8_0")?,
            shexp_gate_up_q4_0: p(&q4_lib, "tv_q4r_shexp_gate_up_swiglu_q4_0")?,
            hc_down_silu_q8_0: p(&quant_lib, "tv_q4r_hc_down_inject_silu_q8_0")?,
            hc_down_silu_q4_0: p(&q4_lib, "tv_q4r_hc_down_inject_silu_q4_0")?,
            hc_up_mix_q8_0: p(&quant_lib, "tv_q4r_hc_up_mix_reduce_q8_0")?,
            hc_up_mix_q4_0: p(&q4_lib, "tv_q4r_hc_up_mix_reduce_q4_0")?,
            gemv_q8_0_hc_combine: p(&quant_lib, "tv_q4r_gemv_q8_0_hc_combine")?,
            gemv_q4_0_hc_combine: p(&q4_lib, "tv_q4r_gemv_q4_0_hc_combine")?,
            shexp_down_ffn_combine_q8_0: p(&quant_lib, "tv_q4r_shexp_down_ffn_combine_q8_0")?,
            shexp_down_ffn_combine_q4_0: p(&q4_lib, "tv_q4r_shexp_down_ffn_combine_q4_0")?,
            moe_gate_up: QuantPsoTable::load(device, &quant_lib, "tv_q4r_moe_gate_up_swiglu")?,
            moe_proj: QuantPsoTable::load(device, &quant_lib, "tv_q4r_moe_proj")?,
            moe_down: QuantPsoTable::load(device, &quant_lib, "tv_q4r_moe_down_sum")?,
            broadcast_hc: p(&arch_lib, "tv_q4r_broadcast_hc")?,
            load_batch_token: p(&arch_lib, "tv_q4r_load_batch_token")?,
            hc_grouped_rmsnorm: p(&arch_lib, "tv_q4r_hc_grouped_rmsnorm")?,
            hc_scale_silu: p(&arch_lib, "tv_q4r_hc_scale_silu")?,
            hc_mix_reduce: p(&arch_lib, "tv_q4r_hc_mix_reduce")?,
            hc_combine_add: p(&arch_lib, "tv_q4r_hc_combine_add")?,
            ple_gate_and_norm: p(&arch_lib, "tv_q4r_ple_gate_and_norm")?,
            ple_dilated_conv_add: p(&arch_lib, "tv_q4r_ple_dilated_conv_add")?,
            deltanet_conv1d_silu: p(&arch_lib, "tv_q4r_deltanet_conv1d_silu")?,
            deltanet_fused_step: p(&arch_lib, "tv_q4r_deltanet_fused_step_norm_gate")?,
            gqa_qknorm_rope_kv: p(&arch_lib, "tv_q4r_gqa_qknorm_rope_kv_store")?,
            gqa_decode_attn: p(&arch_lib, "tv_q4r_gqa_decode_attn_gated")?,
            gqa_splitkv_stage1: p(&tok2_lib, "tv_q4m_gqa_splitkv_stage1")?,
            gqa_splitkv_grouped_stage1: p(&tok2_lib, "tv_q4m_gqa_splitkv_grouped_stage1")?,
            gqa_splitkv_reduce: p(&tok2_lib, "tv_q4m_gqa_splitkv_reduce")?,
            moe_router_topk: p(&arch_lib, "tv_q4r_moe_router_softmax_topk")?,
            swiglu_mul: p(&arch_lib, "tv_q4r_swiglu_mul")?,
            shexp_gated_add: p(&arch_lib, "tv_q4r_shexp_gated_add")?,
            argmax_stage1: p(&arch_lib, "tv_q4r_argmax_stage1")?,
            argmax_stage2: p(&arch_lib, "tv_q4r_argmax_stage2")?,
        })
    }

    impl MetalResidentQwen4Session {
        /// Uploads a single-stream dense-FFN Qwen3.5 hybrid model directly into Apple Silicon
        /// unified memory inside `MetalResidentQwen4Session`.
        pub fn new_qwen35_dense(upload: Qwen35DenseModelUpload) -> Result<Self, String> {
            let dc = upload.config.clone();
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let runtime = Qwen35DenseRuntime::new(device.clone(), queue.clone(), upload)?;
            let psos = compile_dummy_base_psos(&device)?;
            let output_hc = GpuHcWeights {
                norm: alloc_zeroed_buf(&device, 16)?,
                down_inject: alloc_dummy_mat(&device)?,
                up: alloc_dummy_mat(&device)?,
            };
            let output_weight = alloc_dummy_mat(&device)?;
            let scratch = alloc_dummy_scratch(&device)?;
            let config = Qwen4ResidentConfig {
                num_layers: dc.num_layers,
                hidden_size: dc.hidden_size,
                hc_count: 1,
                hc_low_rank: 0,
                vocab_size: dc.vocab_size,
                max_seq_len: dc.max_seq_len,
                rms_eps: dc.rms_eps,
                rope_theta: dc.rope_theta,
                partial_rotary_dim: dc.partial_rotary_dim,
                full_attn_heads: dc.full_attn_heads,
                full_attn_kv_heads: dc.full_attn_kv_heads,
                full_attn_head_dim: dc.full_attn_head_dim,
                deltanet_num_k_heads: dc.deltanet_num_k_heads,
                deltanet_num_v_heads: dc.deltanet_num_v_heads,
                deltanet_k_dim: dc.deltanet_k_dim,
                deltanet_v_dim: dc.deltanet_v_dim,
                deltanet_conv_kernel: dc.deltanet_conv_kernel,
                num_experts: 0,
                expert_top_k: 0,
                expert_ffn_dim: 0,
                shared_ffn_dim: dc.ffn_dim,
                ple_layer_idx: None,
                ple_conv_kernel: 0,
                ple_conv_dilation: 1,
            };
            Ok(Self {
                device,
                queue,
                config,
                ple_in_dim: 0,
                psos,
                kv_mode: KvStorageMode::Fp16,
                quant_kv_psos: None,
                layers: Vec::new(),
                output_hc,
                output_weight,
                scratch,
                batch_token_staging: None,
                batch_ple_staging: None,
                conv_step: 0,
                mtp: None,
                prefill16: None,
                qwen35_dense: Some(runtime),
            })
        }

        /// Returns `true` when this session runs in single-stream dense-FFN Qwen3.5 mode.
        #[must_use]
        pub const fn is_qwen35_dense(&self) -> bool {
            self.qwen35_dense.is_some()
        }

        /// Batched prefill for single-stream dense-FFN Qwen3.5 sessions (chunks of 16 tokens
        /// per `MTLCommandBuffer`).
        pub fn prefill_tokens_qwen35_dense(
            &mut self,
            token_embds: &[&[f32]],
            start_pos: usize,
        ) -> Result<(), String> {
            let rt = self
                .qwen35_dense
                .as_mut()
                .ok_or_else(|| "session is not in qwen35 dense mode".to_string())?;
            rt.prefill_tokens_batch(token_embds, start_pos)
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
pub(crate) mod imp {
    use crate::metal_qwen4_resident::imp::MetalResidentQwen4Session;
    use crate::metal_qwen4_resident_types::{Qwen35DenseModelUpload, validate_qwen35_dense_upload};

    impl MetalResidentQwen4Session {
        pub fn new_qwen35_dense(upload: Qwen35DenseModelUpload) -> Result<Self, String> {
            validate_qwen35_dense_upload(&upload)?;
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }

        #[must_use]
        pub const fn is_qwen35_dense(&self) -> bool {
            false
        }

        pub fn prefill_tokens_qwen35_dense(
            &mut self,
            _token_embds: &[&[f32]],
            _start_pos: usize,
        ) -> Result<(), String> {
            Err("Metal resident Qwen35 dense requires macOS with metal feature".to_string())
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use crate::metal_qwen4_resident::*;
    use crate::metal_qwen4_resident_types::validate_qwen35_dense_upload;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = ((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn pack_f32_mat(rows: usize, cols: usize, seed: u64, scale: f32) -> Qwen4QuantMatrixSpec {
        let vals = det_vec(rows * cols, seed, scale);
        let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Qwen4QuantMatrixSpec {
            rows,
            cols,
            kind: Qwen4QuantKind::F32,
            raw_bytes,
        }
    }

    fn build_tiny_qwen35_dense_upload() -> Qwen35DenseModelUpload {
        let cfg = Qwen35DenseConfig {
            num_layers: 2,
            hidden_size: 64,
            ffn_dim: 96,
            vocab_size: 128,
            max_seq_len: 32,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_dim: 8,
            rope_neox: true,
            full_attn_heads: 4,
            full_attn_kv_heads: 2,
            full_attn_head_dim: 16,
            deltanet_num_k_heads: 2,
            deltanet_num_v_heads: 4,
            deltanet_k_dim: 16,
            deltanet_v_dim: 16,
            deltanet_conv_kernel: 4,
            deltanet_silu_gate: true,
            deltanet_grouped_k_heads: true,
        };
        let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
        let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
        let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;

        let make_ffn = |seed: u64| Qwen35DenseFfnUpload {
            gate: pack_f32_mat(cfg.ffn_dim, cfg.hidden_size, seed, 0.08),
            up: pack_f32_mat(cfg.ffn_dim, cfg.hidden_size, seed + 1, 0.08),
            down: pack_f32_mat(cfg.hidden_size, cfg.ffn_dim, seed + 2, 0.08),
        };

        let layer0 = Qwen35DenseLayerUpload {
            attn_norm: vec![1.0_f32; cfg.hidden_size],
            attn: Qwen35AttnUpload::DeltaNet(Qwen35DeltaNetUpload {
                qkv: pack_f32_mat(conv_ch, cfg.hidden_size, 10, 0.08),
                gate: Some(pack_f32_mat(v_total, cfg.hidden_size, 11, 0.08)),
                beta_alpha: pack_f32_mat(2 * cfg.deltanet_num_v_heads, cfg.hidden_size, 12, 0.08),
                conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 13, 0.1),
                ssm_a: vec![-0.05_f32; cfg.deltanet_num_v_heads],
                dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
                ssm_norm: vec![0.9_f32; cfg.deltanet_v_dim],
                ssm_out: pack_f32_mat(cfg.hidden_size, v_total, 14, 0.08),
            }),
            ffn_norm: vec![1.0_f32; cfg.hidden_size],
            ffn: make_ffn(20),
        };
        let layer1 = Qwen35DenseLayerUpload {
            attn_norm: vec![1.0_f32; cfg.hidden_size],
            attn: Qwen35AttnUpload::FullAttn(Qwen4FullAttnUpload {
                wq: pack_f32_mat(2 * q_total, cfg.hidden_size, 30, 0.08),
                wk: pack_f32_mat(kv_total, cfg.hidden_size, 31, 0.08),
                wv: pack_f32_mat(kv_total, cfg.hidden_size, 32, 0.08),
                wo: pack_f32_mat(cfg.hidden_size, q_total, 33, 0.08),
                q_norm: vec![1.1_f32; cfg.full_attn_head_dim],
                k_norm: vec![1.1_f32; cfg.full_attn_head_dim],
            }),
            ffn_norm: vec![1.0_f32; cfg.hidden_size],
            ffn: make_ffn(40),
        };
        Qwen35DenseModelUpload {
            config: cfg.clone(),
            layers: vec![layer0, layer1],
            output_norm: vec![1.2_f32; cfg.hidden_size],
            output_weight: pack_f32_mat(cfg.vocab_size, cfg.hidden_size, 50, 0.12),
        }
    }

    #[test]
    fn tiny_qwen35_dense_upload_validates() {
        let upload = build_tiny_qwen35_dense_upload();
        validate_qwen35_dense_upload(&upload).unwrap();
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn tiny_2layer_qwen35_dense_metal_logits_argmax_and_batch_prefill_parity() {
        let upload = build_tiny_qwen35_dense_upload();
        let mut session = MetalResidentQwen4Session::new_qwen35_dense(upload).unwrap();
        assert!(session.is_qwen35_dense());
        assert!(session.total_kv_cache_bytes() > 0);

        let embs: Vec<Vec<f32>> = (0..4).map(|t| det_vec(64, 500 + t as u64, 0.5)).collect();
        let mut expected_ids = Vec::with_capacity(4);
        for (pos, emb) in embs.iter().enumerate() {
            let logits = session.step_token_logits(emb, None, pos).unwrap();
            assert_eq!(logits.len(), 128);
            assert!(logits.iter().all(|v| v.is_finite()));
            let (best, _) = logits.iter().enumerate().fold(
                (0_usize, f32::NEG_INFINITY),
                |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                },
            );
            expected_ids.push(best as u32);
        }

        session.reset_state();
        for (pos, emb) in embs.iter().enumerate() {
            let gpu_id = session.step_token_argmax(emb, None, pos).unwrap();
            assert_eq!(gpu_id, expected_ids[pos], "argmax mismatch at pos {pos}");
        }

        session.reset_state();
        let refs: Vec<&[f32]> = embs[..3].iter().map(Vec::as_slice).collect();
        session.prefill_tokens_qwen35_dense(&refs, 0).unwrap();
        let final_id = session.step_token_argmax(&embs[3], None, 3).unwrap();
        assert_eq!(final_id, expected_ids[3], "batch prefill parity mismatch");

        // Verify GPU blit prefix snapshot capture + restore exact parity for Qwen3.5 dense.
        session.reset_state();
        let prefix_refs: Vec<&[f32]> = embs[..2].iter().map(Vec::as_slice).collect();
        session
            .prefill_tokens_qwen35_dense(&prefix_refs, 0)
            .unwrap();
        let snap = session.capture_prefix_snapshot(2, 7).unwrap();
        assert!(snap.approx_bytes() > 0);
        // Corrupt live state with unrelated steps, then restore snapshot and check exact match.
        session.reset_state();
        let _ = session.step_token_argmax(&embs[3], None, 0).unwrap();
        session.restore_prefix_snapshot(&snap, 7).unwrap();
        session.step_token_prefill_only(&embs[2], None, 2).unwrap();
        let restored_id = session.step_token_argmax(&embs[3], None, 3).unwrap();
        assert_eq!(
            restored_id, expected_ids[3],
            "qwen35 dense prefix snapshot restore parity mismatch"
        );
    }
}
