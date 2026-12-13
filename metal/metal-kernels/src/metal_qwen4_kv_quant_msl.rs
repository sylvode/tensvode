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
}
