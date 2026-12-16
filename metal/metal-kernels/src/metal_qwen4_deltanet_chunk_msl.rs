//! Chunkwise `C = 32` vectorized `float4` register-blocked Gated DeltaNet prefill MSL kernels.
//!
//! Dispatches `grid = (32, num_v_heads, 1)` (`1,024` threadgroups for 32 value heads) with
//! `tg = (32, 1, 1)` (one lockstep simdgroup per threadgroup). Each threadgroup owns `4` columns
//! `c0..c0+3` of the `128x128` state matrix `S`, with each lane holding `4` rows as `float4`
//! registers (`s0..s3`, zero register spill, zero inner-loop threadgroup barriers), followed by
//! an in-place lockstep `float4` post-RMSNorm and `sigmoid(z)` gate kernel.

#![allow(dead_code)]

/// Embedded MSL source for the `C = 32` vectorized Gated DeltaNet prefill kernels.
#[cfg(feature = "metal")]
pub(crate) const MSL_QWEN4_DELTANET_CHUNK_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4pDeltaNet16Params {
    uint num_k_heads;
    uint num_v_heads;
    uint k_dim;
    uint v_dim;
    uint conv_channels;
    float eps;
    uint m_tokens;
    uint qkv_z_stride_elems;
    uint ba_stride_elems;
    uint out_stride_elems;
    uint _pad0;
    uint _pad1;
};

inline float q4p_dn_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Dispatched with grid = (32, num_v_heads, 1), tg = (32, 1, 1) for k_dim == 128 && v_dim == 128.
// Writes pre-RMSNorm recurrent outputs `y_t[vh, 0..128]` into `DnOut` and updates `State` in place.
kernel void tv_q4p_deltanet_chunk32(
    device const float* QkvConv [[buffer(0)]],
    device const float* Ba [[buffer(1)]],
    device const float* SsmA [[buffer(2)]],
    device const float* DtBias [[buffer(3)]],
    device float* State [[buffer(4)]],
    device float* DnOut [[buffer(5)]],
    constant Q4pDeltaNet16Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint col_tile = tgid.x;
    uint vh = tgid.y;
    uint lane = tid2.x;
    if (vh >= p.num_v_heads || col_tile >= 32u || lane >= 32u || p.k_dim != 128u || p.v_dim != 128u) {
        return;
    }

    uint c0 = col_tile * 4u;
    uint kh = vh % p.num_k_heads;
    uint k_total = p.num_k_heads * 128u;
    uint q_base = kh * 128u;
    uint k_base = k_total + kh * 128u;
    uint v_base = 2u * k_total + vh * 128u;
    float ssm_a_vh = SsmA[vh];
    float dt_bias_vh = DtBias[vh];
    ulong s_base = ulong(vh) * (128ul * 128ul);

    uint r0 = lane * 4u;
    ulong row_off0 = s_base + ulong(r0) * 128ul + ulong(c0);
    float4 s0 = *((device const float4*)(State + row_off0));
    float4 s1 = *((device const float4*)(State + row_off0 + 128ul));
    float4 s2 = *((device const float4*)(State + row_off0 + 256ul));
    float4 s3 = *((device const float4*)(State + row_off0 + 384ul));

    threadgroup float4 tg_v[32];
    threadgroup float tg_beta[32];
    threadgroup float tg_decay[32];

    const float inv_sqrt_128 = rsqrt(128.0f);

    for (uint t0 = 0u; t0 < p.m_tokens; t0 += 32u) {
        uint chunk_len = min(32u, p.m_tokens - t0);
        if (lane < chunk_len) {
            uint t_load = t0 + lane;
            device const float* conv_l = QkvConv + ulong(t_load) * ulong(p.conv_channels);
            device const float* ba_l = Ba + ulong(t_load) * ulong(p.ba_stride_elems);
            tg_v[lane] = *((device const float4*)(conv_l + v_base + c0));
            tg_beta[lane] = q4p_dn_sigmoid(ba_l[vh]);
            float a_in = ba_l[p.num_v_heads + vh] + dt_bias_vh;
            float sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            tg_decay[lane] = exp(sp * ssm_a_vh);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dt = 0u; dt < chunk_len; ++dt) {
            uint t = t0 + dt;
            device const float* conv_t = QkvConv + ulong(t) * ulong(p.conv_channels);
            device float* out_t = DnOut + ulong(t) * ulong(p.out_stride_elems);

            float4 q_raw = *((device const float4*)(conv_t + q_base + r0));
            float4 k_raw = *((device const float4*)(conv_t + k_base + r0));
            float sq_q = simd_sum(dot(q_raw, q_raw));
            float sq_k = simd_sum(dot(k_raw, k_raw));
            float4 qn = q_raw * (rsqrt(sq_q + p.eps) * inv_sqrt_128);
            float4 kn = k_raw * rsqrt(sq_k + p.eps);

            float decay = tg_decay[dt];
            float beta = tg_beta[dt];
            float4 v4 = tg_v[dt];

            s0 *= decay;
            s1 *= decay;
            s2 *= decay;
            s3 *= decay;

            float4 pred_part = fma(s0, float4(kn.x),
                               fma(s1, float4(kn.y),
                               fma(s2, float4(kn.z), s3 * kn.w)));
            float4 pred = float4(
                simd_sum(pred_part.x),
                simd_sum(pred_part.y),
                simd_sum(pred_part.z),
                simd_sum(pred_part.w));

            float4 delta = beta * (v4 - pred);

            s0 = fma(float4(kn.x), delta, s0);
            s1 = fma(float4(kn.y), delta, s1);
            s2 = fma(float4(kn.z), delta, s2);
            s3 = fma(float4(kn.w), delta, s3);

            float4 y_part = fma(s0, float4(qn.x),
                            fma(s1, float4(qn.y),
                            fma(s2, float4(qn.z), s3 * qn.w)));
            float4 y = float4(
                simd_sum(y_part.x),
                simd_sum(y_part.y),
                simd_sum(y_part.z),
                simd_sum(y_part.w));

            if (lane == 0u) {
                *((device float4*)(out_t + ulong(vh) * 128ul + ulong(c0))) = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    *((device float4*)(State + row_off0)) = s0;
    *((device float4*)(State + row_off0 + 128ul)) = s1;
    *((device float4*)(State + row_off0 + 256ul)) = s2;
    *((device float4*)(State + row_off0 + 384ul)) = s3;
}

// Dispatched with grid = (num_v_heads, m_tokens, 1), tg = (32, 1, 1) for v_dim == 128.
// Applies in-place post-RMSNorm * SsmNorm * sigmoid(z) to `DnOut`.
kernel void tv_q4p_deltanet_rmsnorm_gate(
    device const float* QkvZ [[buffer(0)]],
    device const float* SsmNorm [[buffer(1)]],
    device float* DnOut [[buffer(2)]],
    constant Q4pDeltaNet16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]])
{
    uint vh = tgid.x;
    uint t = tgid.y;
    uint lane = tid2.x;
    if (vh >= p.num_v_heads || t >= p.m_tokens || lane >= 32u || p.v_dim != 128u) {
        return;
    }

    device float* out_ptr = DnOut + ulong(t) * ulong(p.out_stride_elems) + ulong(vh) * 128ul;
    device const float* z_ptr = QkvZ + ulong(t) * ulong(p.qkv_z_stride_elems)
        + ulong(p.conv_channels) + ulong(vh) * 128ul;

    uint off = lane * 4u;
    float4 y = *((device const float4*)(out_ptr + off));
    float sq = simd_sum(dot(y, y));
    float inv_rms = rsqrt(sq * (1.0f / 128.0f) + p.eps);
    float4 norm = *((device const float4*)(SsmNorm + off));
    float4 z = *((device const float4*)(z_ptr + off));
    float4 gate = float4(
        q4p_dn_sigmoid(z.x),
        q4p_dn_sigmoid(z.y),
        q4p_dn_sigmoid(z.z),
        q4p_dn_sigmoid(z.w));
    *((device float4*)(out_ptr + off)) = y * inv_rms * norm * gate;
}
"#;

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code, clippy::unwrap_used)]
mod tests {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
    };

    use crate::metal_gpu_exec::imp::{
        MtlSize, check_command_buffer_status, compile_library, pipeline_from_library,
    };
    use crate::metal_qwen4_prefill16_msl::msl_qwen4_prefill16_kernels;

    use super::MSL_QWEN4_DELTANET_CHUNK_KERNELS;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DeltaNet16Params {
        num_k_heads: u32,
        num_v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        conv_channels: u32,
        eps: f32,
        m_tokens: u32,
        qkv_z_stride_elems: u32,
        ba_stride_elems: u32,
        out_stride_elems: u32,
        _pad0: u32,
        _pad1: u32,
    }

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                (((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn make_buf_f32(
        dev: &ProtocolObject<dyn MTLDevice>,
        data: &[f32],
    ) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let byte_len = core::mem::size_of_val(data);
        let buf = dev
            .newBufferWithLength_options(byte_len.max(16), MTLResourceOptions::StorageModeShared)
            .unwrap();
        // SAFETY: `buf` is StorageModeShared with capacity >= `byte_len`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                buf.contents().as_ptr().cast::<u8>(),
                byte_len,
            );
        }
        buf
    }

    fn read_buf_f32(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; len];
        // SAFETY: `buf` is StorageModeShared with capacity >= `len * 4`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                buf.contents().as_ptr().cast::<f32>(),
                out.as_mut_ptr(),
                len,
            );
        }
        out
    }

    fn run_kernel(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        bufs: &[&ProtocolObject<dyn MTLBuffer>],
        params: (*const c_void, usize),
        grid: MtlSize,
        tg: MtlSize,
    ) {
        let cb = queue.commandBuffer().unwrap();
        // SAFETY: Standard Metal compute encoder dispatch on valid command buffer and PSO.
        unsafe {
            let enc: Retained<AnyObject> = msg_send![&*cb, computeCommandEncoder];
            let _: () = msg_send![&*enc, setComputePipelineState: pso];
            for (i, b) in bufs.iter().enumerate() {
                let _: () = msg_send![&*enc, setBuffer: *b, offset: 0usize, atIndex: i];
            }
            let _: () = msg_send![&*enc, setBytes: params.0, length: params.1, atIndex: bufs.len()];
            let _: () = msg_send![&*enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cb.commit();
        cb.waitUntilCompleted();
        check_command_buffer_status(&cb).unwrap();
    }

    fn assert_deltanet_chunk32_parity(m: usize) {
        let dev = MTLCreateSystemDefaultDevice().unwrap();
        let queue = dev.newCommandQueue().unwrap();
        let lib_ref = compile_library(&dev, msl_qwen4_prefill16_kernels()).unwrap();
        let lib_chk = compile_library(&dev, MSL_QWEN4_DELTANET_CHUNK_KERNELS).unwrap();
        let pso_ref = pipeline_from_library(&dev, &lib_ref, "tv_q4p_deltanet_fused_16tok").unwrap();
        let pso_chk = pipeline_from_library(&dev, &lib_chk, "tv_q4p_deltanet_chunk32").unwrap();
        let pso_nrm =
            pipeline_from_library(&dev, &lib_chk, "tv_q4p_deltanet_rmsnorm_gate").unwrap();

        let (num_k, num_v, k_dim, v_dim) = (16usize, 32usize, 128usize, 128usize);
        let k_total = num_k * k_dim;
        let v_total = num_v * v_dim;
        let conv_ch = 2 * k_total + v_total;
        let qkv_z_stride = conv_ch + v_total;
        let ba_stride = 2 * num_v;

        let qkv_conv = det_f32(m * conv_ch, 101, 0.5);
        let qkv_z = det_f32(m * qkv_z_stride, 202, 0.7);
        let ba = det_f32(m * ba_stride, 303, 0.6);
        let ssm_a: Vec<f32> = det_f32(num_v, 404, 0.5)
            .into_iter()
            .map(|x| -0.05 - x.abs())
            .collect();
        let dt_bias = det_f32(num_v, 505, 0.4);
        let ssm_norm: Vec<f32> = det_f32(v_dim, 606, 0.25)
            .into_iter()
            .map(|x| 1.0 + x)
            .collect();
        let init_state = det_f32(num_v * k_dim * v_dim, 707, 0.1);

        let b_conv = make_buf_f32(&dev, &qkv_conv);
        let b_z = make_buf_f32(&dev, &qkv_z);
        let b_ba = make_buf_f32(&dev, &ba);
        let b_a = make_buf_f32(&dev, &ssm_a);
        let b_dt = make_buf_f32(&dev, &dt_bias);
        let b_norm = make_buf_f32(&dev, &ssm_norm);
        let b_state_ref = make_buf_f32(&dev, &init_state);
        let b_state_chk = make_buf_f32(&dev, &init_state);
        let b_out_ref = make_buf_f32(&dev, &vec![0.0_f32; m * v_total]);
        let b_out_chk = make_buf_f32(&dev, &vec![0.0_f32; m * v_total]);

        let params = DeltaNet16Params {
            num_k_heads: num_k as u32,
            num_v_heads: num_v as u32,
            k_dim: k_dim as u32,
            v_dim: v_dim as u32,
            conv_channels: conv_ch as u32,
            eps: 1e-6,
            m_tokens: m as u32,
            qkv_z_stride_elems: qkv_z_stride as u32,
            ba_stride_elems: ba_stride as u32,
            out_stride_elems: v_total as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let p_arg = (
            core::ptr::from_ref(&params).cast::<c_void>(),
            core::mem::size_of::<DeltaNet16Params>(),
        );

        run_kernel(
            &queue,
            &pso_ref,
            &[
                &b_conv,
                &b_z,
                &b_ba,
                &b_a,
                &b_dt,
                &b_norm,
                &b_state_ref,
                &b_out_ref,
            ],
            p_arg,
            MtlSize {
                width: num_v,
                height: 1,
                depth: 1,
            },
            MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        run_kernel(
            &queue,
            &pso_chk,
            &[&b_conv, &b_ba, &b_a, &b_dt, &b_state_chk, &b_out_chk],
            p_arg,
            MtlSize {
                width: 32,
                height: num_v,
                depth: 1,
            },
            MtlSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        run_kernel(
            &queue,
            &pso_nrm,
            &[&b_z, &b_norm, &b_out_chk],
            p_arg,
            MtlSize {
                width: num_v,
                height: m,
                depth: 1,
            },
            MtlSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );

        let y_ref = read_buf_f32(&b_out_ref, m * v_total);
        let y_chk = read_buf_f32(&b_out_chk, m * v_total);
        let max_out_diff = y_ref
            .iter()
            .zip(&y_chk)
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_out_diff <= 1e-4,
            "deltanet_chunk32 vs fused_16tok (m={m}) out max_diff={max_out_diff}"
        );

        let s_ref = read_buf_f32(&b_state_ref, init_state.len());
        let s_chk = read_buf_f32(&b_state_chk, init_state.len());
        let max_state_diff = s_ref
            .iter()
            .zip(&s_chk)
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_state_diff <= 1e-4,
            "deltanet_chunk32 vs fused_16tok (m={m}) state max_diff={max_state_diff}"
        );
    }

    #[test]
    fn gpu_deltanet_chunk32_parity_m256() {
        assert_deltanet_chunk32_parity(256);
        assert_deltanet_chunk32_parity(77);
    }
}
