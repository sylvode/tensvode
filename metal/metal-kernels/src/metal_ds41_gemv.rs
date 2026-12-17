//! Cached-PSO Apple Silicon Metal GPU GEMV kernels for real DeepSeek-V4.1-Flash-1214 inference:
//! - `tv_ds41_fp8_32x32_gemv`: 2D `32x32` `FP8 E4M3FN` + `UE8M0` direct-multiply GEMV
//! - `tv_ds41_mxfp4_gemv`: `MXFP4` (`I8` packed LSB=even, MSB=odd) + `1x32 UE8M0` GEMV
//! - `tv_ds41_bf16_gemv`: `BF16` GEMV (for `lm_head` `[129280, 5120]`, router gate, and `wo_a`)
//!
//! Compiles the MSL library once per thread into cached `MTLComputePipelineState` handles so
//! 40-layer forward passes incur zero shader recompilation overhead.

/// Combined Metal Shading Language source for cached DeepSeek-V4.1 inference GEMV kernels.
pub const MSL_DS41_REAL_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Ds41Fp8Params {
    uint rows;
    uint cols;
    uint scale_cols;
    uint _pad;
};

struct Ds41Mxfp4Params {
    uint rows;
    uint cols;
    uint packed_cols;
    uint scale_cols;
};

struct Ds41Bf16Params {
    uint rows;
    uint cols;
};

inline float ds41_ue8m0_to_f32(uchar u) {
    if (u == 255u) {
        return as_type<float>(0x7FC00000u);
    }
    if (u == 0u) {
        return as_type<float>(0x00400000u);
    }
    return as_type<float>(uint(u) << 23u);
}

inline float ds41_fp8_e4m3_to_f32(uchar bits) {
    uint sign = uint(bits >> 7u) << 31u;
    uint exp = uint((bits >> 3u) & 0x0Fu);
    uint mant = uint(bits & 0x07u);
    if (exp == 0u) {
        if (mant == 0u) {
            return as_type<float>(sign);
        }
        float v = float(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return as_type<float>(0x7FC00000u);
    }
    uint f32_exp = (exp + 120u) << 23u;
    uint f32_mant = mant << 20u;
    return as_type<float>(sign | f32_exp | f32_mant);
}

inline float ds41_fp4_e2m1_to_f32(uint nib) {
    uint mag = nib & 0x07u;
    float v = (mag <= 4u) ? (float(mag) * 0.5f)
            : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

// 4 rows per threadgroup, 32-lane SIMD reduction over K.
kernel void tv_ds41_fp8_32x32_gemv(
    device const uchar* W [[buffer(0)]],
    device const uchar* S [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41Fp8Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    device const uchar* w_row = W + ulong(row) * ulong(p.cols);
    device const uchar* s_row = S + ulong(row >> 5u) * ulong(p.scale_cols);
    float acc = 0.0f;
    for (uint col = lane; col < p.cols; col += 32u) {
        float sc = ds41_ue8m0_to_f32(s_row[col >> 5u]);
        float wv = ds41_fp8_e4m3_to_f32(w_row[col]) * sc;
        acc = fma(wv, X[col], acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}

kernel void tv_ds41_mxfp4_gemv(
    device const uchar* WPacked [[buffer(0)]],
    device const uchar* WScales [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant Ds41Mxfp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }
    device const uchar* w_row = WPacked + ulong(row) * ulong(p.packed_cols);
    device const uchar* s_row = WScales + ulong(row) * ulong(p.scale_cols);
    float acc = 0.0f;
    for (uint j = lane; j < p.packed_cols; j += 32u) {
        uint col_even = j << 1u;
        float sc = ds41_ue8m0_to_f32(s_row[col_even >> 5u]);
        uchar packed = w_row[j];
        float w0 = ds41_fp4_e2m1_to_f32(uint(packed & 0x0Fu)) * sc;
        float w1 = ds41_fp4_e2m1_to_f32(uint((packed >> 4u) & 0x0Fu)) * sc;
        acc = fma(w0, X[col_even], acc);
        acc = fma(w1, X[col_even + 1u], acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}

kernel void tv_ds41_bf16_gemv(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Ds41Bf16Params& p [[buffer(3)]],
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
    for (uint col = lane; col < p.cols; col += 32u) {
        float wv = as_type<float>(uint(w_row[col]) << 16u);
        acc = fma(wv, X[col], acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::MSL_DS41_REAL_GEMV_SOURCE;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, create_shared_u16_buffer,
        pipeline_from_library, read_shared_output_buffer,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41Fp8Params {
        rows: u32,
        cols: u32,
        scale_cols: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41Mxfp4Params {
        rows: u32,
        cols: u32,
        packed_cols: u32,
        scale_cols: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ds41Bf16Params {
        rows: u32,
        cols: u32,
    }

    struct CachedDs41MetalState {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pso_fp8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_mxfp4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    thread_local! {
        static DS41_METAL_STATE: std::cell::RefCell<Option<CachedDs41MetalState>> =
            const { std::cell::RefCell::new(None) };
    }

    fn with_ds41_state<T>(f: impl FnOnce(&CachedDs41MetalState) -> CoreResult<T>) -> CoreResult<T> {
        DS41_METAL_STATE.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_none() {
                let device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::KernelUnsupported,
                        "gpu_ds41_metal",
                        "no Apple Metal GPU device available",
                    )
                })?;
                let queue = device.newCommandQueue().ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::KernelUnsupported,
                        "gpu_ds41_metal",
                        "failed creating MTLCommandQueue",
                    )
                })?;
                let lib = compile_library(&device, MSL_DS41_REAL_GEMV_SOURCE)?;
                let pso_fp8 = pipeline_from_library(&device, &lib, "tv_ds41_fp8_32x32_gemv")?;
                let pso_mxfp4 = pipeline_from_library(&device, &lib, "tv_ds41_mxfp4_gemv")?;
                let pso_bf16 = pipeline_from_library(&device, &lib, "tv_ds41_bf16_gemv")?;
                *slot = Some(CachedDs41MetalState {
                    device,
                    queue,
                    pso_fp8,
                    pso_mxfp4,
                    pso_bf16,
                });
            }
            let st = slot.as_ref().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "gpu_ds41_metal",
                    "uninitialized DS4.1 Metal state",
                )
            })?;
            f(st)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_compute(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[&ProtocolObject<dyn MTLBuffer>],
        params_ptr: *const c_void,
        params_len: usize,
        params_index: usize,
        rows: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
    ) -> CoreResult<Vec<f32>> {
        let cmd_buf = queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gpu_ds41_metal",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        // SAFETY: Valid Objective-C compute command encoder dispatch against shared MTLBuffers.
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
            let pso_obj: &AnyObject = &*(core::ptr::from_ref(pso).cast::<AnyObject>());
            let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
            for (idx, buf) in buffers.iter().enumerate() {
                let b_obj: &AnyObject = &*(core::ptr::from_ref(*buf).cast::<AnyObject>());
                let _: () = msg_send![&*enc, setBuffer: b_obj, offset: 0usize, atIndex: idx];
            }
            let _: () =
                msg_send![&*enc, setBytes: params_ptr, length: params_len, atIndex: params_index];
            let grid = MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            let _: () = msg_send![&*enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;
        read_shared_output_buffer(out_buf, rows)
    }

    pub fn gpu_ds41_fp8_32x32_gemv(
        weights: &[u8],
        scales: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<Vec<f32>> {
        let scale_cols = cols.div_ceil(32);
        let scale_rows = rows.div_ceil(32);
        if rows == 0
            || cols == 0
            || x.len() != cols
            || weights.len() != rows.saturating_mul(cols)
            || scales.len() != scale_rows.saturating_mul(scale_cols)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_fp8_32x32_gemv",
                "FP8 32x32 GEMV shape mismatch",
            ));
        }
        with_ds41_state(|st| {
            let bw = create_shared_u8_buffer(&st.device, weights)?;
            let bs = create_shared_u8_buffer(&st.device, scales)?;
            let bx = create_shared_f32_buffer(&st.device, x)?;
            let by = alloc_shared_buffer(&st.device, rows * core::mem::size_of::<f32>())?;
            let params = Ds41Fp8Params {
                rows: rows as u32,
                cols: cols as u32,
                scale_cols: scale_cols as u32,
                _pad: 0,
            };
            run_compute(
                &st.queue,
                &st.pso_fp8,
                &[&*bw, &*bs, &*bx, &*by],
                core::ptr::from_ref(&params).cast::<c_void>(),
                core::mem::size_of::<Ds41Fp8Params>(),
                4,
                rows,
                &by,
            )
        })
    }

    pub fn gpu_ds41_mxfp4_gemv(
        w_packed: &[u8],
        w_scales: &[u8],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<Vec<f32>> {
        let packed_cols = cols / 2;
        let scale_cols = cols.div_ceil(32);
        if rows == 0
            || cols == 0
            || !cols.is_multiple_of(2)
            || x.len() != cols
            || w_packed.len() != rows.saturating_mul(packed_cols)
            || w_scales.len() != rows.saturating_mul(scale_cols)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_mxfp4_gemv",
                "MXFP4 GEMV shape mismatch",
            ));
        }
        with_ds41_state(|st| {
            let bw = create_shared_u8_buffer(&st.device, w_packed)?;
            let bs = create_shared_u8_buffer(&st.device, w_scales)?;
            let bx = create_shared_f32_buffer(&st.device, x)?;
            let by = alloc_shared_buffer(&st.device, rows * core::mem::size_of::<f32>())?;
            let params = Ds41Mxfp4Params {
                rows: rows as u32,
                cols: cols as u32,
                packed_cols: packed_cols as u32,
                scale_cols: scale_cols as u32,
            };
            run_compute(
                &st.queue,
                &st.pso_mxfp4,
                &[&*bw, &*bs, &*bx, &*by],
                core::ptr::from_ref(&params).cast::<c_void>(),
                core::mem::size_of::<Ds41Mxfp4Params>(),
                4,
                rows,
                &by,
            )
        })
    }

    pub fn gpu_ds41_bf16_gemv(
        w_bf16: &[u16],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> CoreResult<Vec<f32>> {
        if rows == 0 || cols == 0 || x.len() != cols || w_bf16.len() != rows.saturating_mul(cols) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gpu_ds41_bf16_gemv",
                "BF16 GEMV shape mismatch",
            ));
        }
        with_ds41_state(|st| {
            let bw = create_shared_u16_buffer(&st.device, w_bf16)?;
            let bx = create_shared_f32_buffer(&st.device, x)?;
            let by = alloc_shared_buffer(&st.device, rows * core::mem::size_of::<f32>())?;
            let params = Ds41Bf16Params {
                rows: rows as u32,
                cols: cols as u32,
            };
            run_compute(
                &st.queue,
                &st.pso_bf16,
                &[&*bw, &*bx, &*by],
                core::ptr::from_ref(&params).cast::<c_void>(),
                core::mem::size_of::<Ds41Bf16Params>(),
                3,
                rows,
                &by,
            )
        })
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    fn unsupported(ctx: &'static str) -> CoreError {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            ctx,
            "live DS4.1 Metal GPU GEMV requires macOS/iOS with feature = \"metal\"",
        )
    }

    pub fn gpu_ds41_fp8_32x32_gemv(
        _weights: &[u8],
        _scales: &[u8],
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_fp8_32x32_gemv"))
    }

    pub fn gpu_ds41_mxfp4_gemv(
        _w_packed: &[u8],
        _w_scales: &[u8],
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_mxfp4_gemv"))
    }

    pub fn gpu_ds41_bf16_gemv(
        _w_bf16: &[u16],
        _x: &[f32],
        _rows: usize,
        _cols: usize,
    ) -> CoreResult<Vec<f32>> {
        Err(unsupported("gpu_ds41_bf16_gemv"))
    }
}

pub use imp::{gpu_ds41_bf16_gemv, gpu_ds41_fp8_32x32_gemv, gpu_ds41_mxfp4_gemv};

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use tensvode_core_dtype::{
        bf16_to_f32, f32_to_bf16, fp4_e2m1_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32,
    };

    #[test]
    fn metal_ds41_fp8_mxfp4_bf16_gemv_match_cpu_reference() {
        let rows = 512_usize;
        let cols = 1024_usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();

        // 1. FP8 32x32 + UE8M0
        let fp8_pool: [u8; 8] = [0x00, 0x30, 0x38, 0x3C, 0x40, 0xB0, 0xB8, 0xBC];
        let mut w_fp8 = vec![0_u8; rows * cols];
        for (i, b) in w_fp8.iter_mut().enumerate() {
            *b = fp8_pool[(i * 7 + 1) & 7];
        }
        let s_rows = rows.div_ceil(32);
        let s_cols = cols.div_ceil(32);
        let mut s_fp8 = vec![127_u8; s_rows * s_cols];
        for (i, s) in s_fp8.iter_mut().enumerate() {
            *s = 124 + (i % 5) as u8;
        }
        let y_gpu = gpu_ds41_fp8_32x32_gemv(&w_fp8, &s_fp8, &x, rows, cols).unwrap();
        let mut max_err_fp8 = 0.0_f32;
        for r in 0..rows {
            let mut acc = 0.0_f64;
            for c in 0..cols {
                let sc = ue8m0_to_f32(s_fp8[(r / 32) * s_cols + (c / 32)]);
                acc += f64::from(fp8_e4m3_to_f32(w_fp8[r * cols + c]) * sc) * f64::from(x[c]);
            }
            max_err_fp8 = max_err_fp8.max((y_gpu[r] - acc as f32).abs());
        }
        assert!(
            max_err_fp8 < 1e-3,
            "FP8 32x32 Metal vs CPU err {max_err_fp8}"
        );

        // 2. MXFP4 I8 + UE8M0
        let packed_cols = cols / 2;
        let mut w_fp4 = vec![0_u8; rows * packed_cols];
        for (i, b) in w_fp4.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let mut s_fp4 = vec![126_u8; rows * s_cols];
        for (i, s) in s_fp4.iter_mut().enumerate() {
            *s = 123 + (i % 6) as u8;
        }
        let y_fp4 = gpu_ds41_mxfp4_gemv(&w_fp4, &s_fp4, &x, rows, cols).unwrap();
        let mut max_err_fp4 = 0.0_f32;
        for r in 0..rows {
            let mut acc = 0.0_f64;
            for j in 0..packed_cols {
                let c0 = j * 2;
                let sc = ue8m0_to_f32(s_fp4[r * s_cols + (c0 / 32)]);
                let p = w_fp4[r * packed_cols + j];
                acc += f64::from(fp4_e2m1_to_f32(p & 0x0F) * sc) * f64::from(x[c0]);
                acc += f64::from(fp4_e2m1_to_f32((p >> 4) & 0x0F) * sc) * f64::from(x[c0 + 1]);
            }
            max_err_fp4 = max_err_fp4.max((y_fp4[r] - acc as f32).abs());
        }
        assert!(max_err_fp4 < 1e-3, "MXFP4 Metal vs CPU err {max_err_fp4}");

        // 3. BF16
        let w_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_bf16((((i * 13 + 5) % 23) as f32 - 11.0) * 0.04))
            .collect();
        let y_bf16 = gpu_ds41_bf16_gemv(&w_bf16, &x, rows, cols).unwrap();
        let mut max_err_bf16 = 0.0_f32;
        for r in 0..rows {
            let mut acc = 0.0_f64;
            for c in 0..cols {
                acc += f64::from(bf16_to_f32(w_bf16[r * cols + c])) * f64::from(x[c]);
            }
            max_err_bf16 = max_err_bf16.max((y_bf16[r] - acc as f32).abs());
        }
        assert!(max_err_bf16 < 1e-3, "BF16 Metal vs CPU err {max_err_bf16}");
    }
}
