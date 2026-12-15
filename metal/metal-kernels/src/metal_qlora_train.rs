//! Native Apple Silicon Metal Mixed-Precision (FP16 / BF16) and GPU-Native 4-Bit Double-Quantized
//! NF4 QLoRA Training Kernels (`MetalTrainPrecision`, `MetalBaseMatrix`, `MetalTrainQloraExt`).
//!
//! All 6 compute kernels run inside the shared batched `MTLCommandBuffer` of
//! `MetalTrainBackwardSession` with strict `threadgroup_barrier(mem_flags::mem_threadgroup)`
//! synchronization and FP32 accumulation.

use tensvode_core_error::{CoreError, CoreResult};

/// Base-weight storage precision for Apple Silicon Metal LoRA / QLoRA training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalTrainPrecision {
    Fp32,
    Fp16,
    Bf16,
    Nf4,
}

impl MetalTrainPrecision {
    pub fn parse_str(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Self::Fp32),
            "fp16" | "f16" => Ok(Self::Fp16),
            "bf16" => Ok(Self::Bf16),
            "nf4" | "qlora" | "4bit" => Ok(Self::Nf4),
            _ => Err(CoreError::Config(
                "invalid --precision (expected fp32 | fp16 | bf16 | nf4)",
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
            Self::Nf4 => "nf4",
        }
    }
}

/// Round-to-nearest-even FP32 -> IEEE-754 FP16 (`u16` bits).
#[must_use]
pub fn metal_f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | u16::from(mant != 0);
    }
    let h_exp = exp - 112;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - h_exp);
        return sign | (m as u16);
    }
    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if rounded >= 0x0080_0000 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((h_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Round-to-nearest-even FP32 -> BF16 (`u16` bits).
#[must_use]
pub fn metal_f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Embedded MSL source for Apple Silicon mixed-precision (FP16/BF16) and 4-bit NF4 QLoRA matmuls.
pub const MSL_TRAIN_QLORA_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant float TV_NF4_LUT[16] = {
    -1.0f,
    -0.6961928f,
    -0.52507305f,
    -0.3949175f,
    -0.28444138f,
    -0.18477343f,
    -0.09105004f,
    0.0f,
    0.0795803f,
    0.1609302f,
    0.2461123f,
    0.33791524f,
    0.44070983f,
    0.562617f,
    0.72295684f,
    1.0f
};

struct QloraMmParams {
    uint m;
    uint k;
    uint n;
    uint accumulate;
    float super_scale;
    uint block_size;
    uint _p0;
    uint _p1;
};

inline float tv_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

inline float tv_nf4_dequant_at(
    device const uchar* packed,
    device const uchar* q_scales,
    float super_scale,
    uint block_size,
    ulong idx)
{
    uchar byte_val = packed[idx >> 1];
    uint nib = ((idx & 1ul) == 0ul) ? (byte_val & 0x0Fu) : (byte_val >> 4);
    ulong b_idx = idx / ulong(block_size);
    float absmax = float(q_scales[b_idx]) * super_scale;
    return TV_NF4_LUT[nib] * absmax;
}

// 1. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_f16[n,k]^T
kernel void tv_mtl_matmul_nt_f16(
    device const float* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QloraMmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint a_col = t * 16u + lid.x;
        uint b_col = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && a_col < p.k) ? A[row * p.k + a_col] : 0.0f;
        bs_tile[lid.y][lid.x] = (col < p.n && b_col < p.k) ? float(B[ulong(col) * ulong(p.k) + ulong(b_col)]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = p.accumulate ? (C[idx] + acc) : acc;
    }
}

// 2. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_f16[k,n]
kernel void tv_mtl_matmul_nn_f16(
    device const float* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QloraMmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint a_col = t * 16u + lid.x;
        uint b_row = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && a_col < p.k) ? A[row * p.k + a_col] : 0.0f;
        bs_tile[lid.y][lid.x] = (b_row < p.k && col < p.n) ? float(B[ulong(b_row) * ulong(p.n) + ulong(col)]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = p.accumulate ? (C[idx] + acc) : acc;
    }
}

// 3. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_bf16[n,k]^T
kernel void tv_mtl_matmul_nt_bf16(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QloraMmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint a_col = t * 16u + lid.x;
        uint b_col = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && a_col < p.k) ? A[row * p.k + a_col] : 0.0f;
        bs_tile[lid.y][lid.x] = (col < p.n && b_col < p.k) ? tv_bf16_to_f32(B[ulong(col) * ulong(p.k) + ulong(b_col)]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = p.accumulate ? (C[idx] + acc) : acc;
    }
}

// 4. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ B_bf16[k,n]
kernel void tv_mtl_matmul_nn_bf16(
    device const float* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant QloraMmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint a_col = t * 16u + lid.x;
        uint b_row = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && a_col < p.k) ? A[row * p.k + a_col] : 0.0f;
        bs_tile[lid.y][lid.x] = (b_row < p.k && col < p.n) ? tv_bf16_to_f32(B[ulong(b_row) * ulong(p.n) + ulong(col)]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = p.accumulate ? (C[idx] + acc) : acc;
    }
}

// 5. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ dequant_nf4(B[n,k])^T
kernel void tv_mtl_matmul_nt_nf4(
    device const float* A [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const uchar* q_scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant QloraMmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint a_col = t * 16u + lid.x;
        uint b_col = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && a_col < p.k) ? A[row * p.k + a_col] : 0.0f;
        if (col < p.n && b_col < p.k) {
            ulong w_idx = ulong(col) * ulong(p.k) + ulong(b_col);
            bs_tile[lid.y][lid.x] = tv_nf4_dequant_at(packed, q_scales, p.super_scale, p.block_size, w_idx);
        } else {
            bs_tile[lid.y][lid.x] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = p.accumulate ? (C[idx] + acc) : acc;
    }
}

// 6. C[m,n] = (accumulate ? C : 0) + A_f32[m,k] @ dequant_nf4(B[k,n])
kernel void tv_mtl_matmul_nn_nf4(
    device const float* A [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const uchar* q_scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant QloraMmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float as_tile[16][16];
    threadgroup float bs_tile[16][16];
    uint row = tgid.y * 16u + lid.y;
    uint col = tgid.x * 16u + lid.x;
    float acc = 0.0f;
    uint tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < tiles; ++t) {
        uint a_col = t * 16u + lid.x;
        uint b_row = t * 16u + lid.y;
        as_tile[lid.y][lid.x] = (row < p.m && a_col < p.k) ? A[row * p.k + a_col] : 0.0f;
        if (b_row < p.k && col < p.n) {
            ulong w_idx = ulong(b_row) * ulong(p.n) + ulong(col);
            bs_tile[lid.y][lid.x] = tv_nf4_dequant_at(packed, q_scales, p.super_scale, p.block_size, w_idx);
        } else {
            bs_tile[lid.y][lid.x] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(as_tile[lid.y][i], bs_tile[i][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        uint idx = row * p.n + col;
        C[idx] = p.accumulate ? (C[idx] + acc) : acc;
    }
}
"#;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod apple_impl {
    #![allow(unsafe_code)]

    use core::ffi::c_void;
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2::{Encode, Encoding, msg_send};
    use objc2_foundation::NSString;
    use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use super::{
        MSL_TRAIN_QLORA_SOURCE, MetalTrainPrecision, metal_f32_to_bf16_bits, metal_f32_to_f16_bits,
    };
    use crate::metal_lora_train::{MetalTrainBackwardSession, MetalTrainBuffer};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MtlSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    unsafe impl Encode for MtlSize {
        const ENCODING: Encoding =
            Encoding::Struct("?", &[usize::ENCODING, usize::ENCODING, usize::ENCODING]);
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QloraMmParams {
        m: u32,
        k: u32,
        n: u32,
        accumulate: u32,
        super_scale: f32,
        block_size: u32,
        _p0: u32,
        _p1: u32,
    }

    /// Unified-memory resident frozen base weight matrix (`[out_features, in_features]`).
    pub enum MetalBaseMatrix {
        Fp32(MetalTrainBuffer),
        Fp16(MetalTrainBuffer),
        Bf16(MetalTrainBuffer),
        Nf4 {
            packed: MetalTrainBuffer,
            scales: MetalTrainBuffer,
            super_scale: f32,
            block_size: u32,
        },
    }

    impl MetalBaseMatrix {
        #[must_use]
        pub fn byte_len(&self) -> usize {
            match self {
                Self::Fp32(b) | Self::Fp16(b) | Self::Bf16(b) => b.byte_len(),
                Self::Nf4 { packed, scales, .. } => packed.byte_len() + scales.byte_len() + 4,
            }
        }
    }

    /// Compiled MSL pipelines for FP16 / BF16 / NF4 base-weight matmuls sharing a
    /// `MetalTrainBackwardSession`'s batched command encoder.
    pub struct MetalTrainQloraExt {
        nt_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        nn_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        nt_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        nn_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        nt_nf4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        nn_nf4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    unsafe impl Send for MetalTrainQloraExt {}

    fn compile_qlora_lib(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let src = NSString::from_str(MSL_TRAIN_QLORA_SOURCE);
        device
            .newLibraryWithSource_options_error(&src, None)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MSL QLoRA training library compilation failed",
            })
    }

    fn pso_from(
        device: &ProtocolObject<dyn MTLDevice>,
        lib: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let ns = NSString::from_str(name);
        let func = lib.newFunctionWithName(&ns).ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "missing MSL QLoRA kernel entry point",
        })?;
        device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "failed to compile MSL QLoRA compute pipeline",
            })
    }

    impl MetalTrainQloraExt {
        pub fn new(sess: &MetalTrainBackwardSession) -> CoreResult<Self> {
            let dev = sess.device();
            let lib = compile_qlora_lib(dev)?;
            Ok(Self {
                nt_f16: pso_from(dev, &lib, "tv_mtl_matmul_nt_f16")?,
                nn_f16: pso_from(dev, &lib, "tv_mtl_matmul_nn_f16")?,
                nt_bf16: pso_from(dev, &lib, "tv_mtl_matmul_nt_bf16")?,
                nn_bf16: pso_from(dev, &lib, "tv_mtl_matmul_nn_bf16")?,
                nt_nf4: pso_from(dev, &lib, "tv_mtl_matmul_nt_nf4")?,
                nn_nf4: pso_from(dev, &lib, "tv_mtl_matmul_nn_nf4")?,
            })
        }

        pub fn upload_dense_base_matrix(
            sess: &mut MetalTrainBackwardSession,
            weights_f32: &[f32],
            precision: MetalTrainPrecision,
        ) -> CoreResult<MetalBaseMatrix> {
            match precision {
                MetalTrainPrecision::Fp32 => {
                    Ok(MetalBaseMatrix::Fp32(sess.upload_f32(weights_f32)?))
                }
                MetalTrainPrecision::Fp16 => {
                    let mut bytes = Vec::with_capacity(weights_f32.len() * 2);
                    for &w in weights_f32 {
                        bytes.extend_from_slice(&metal_f32_to_f16_bits(w).to_le_bytes());
                    }
                    Ok(MetalBaseMatrix::Fp16(sess.upload_bytes(&bytes)?))
                }
                MetalTrainPrecision::Bf16 => {
                    let mut bytes = Vec::with_capacity(weights_f32.len() * 2);
                    for &w in weights_f32 {
                        bytes.extend_from_slice(&metal_f32_to_bf16_bits(w).to_le_bytes());
                    }
                    Ok(MetalBaseMatrix::Bf16(sess.upload_bytes(&bytes)?))
                }
                MetalTrainPrecision::Nf4 => Err(CoreError::Config(
                    "use upload_nf4_base_matrix for 4-bit NF4 storage",
                )),
            }
        }

        pub fn upload_nf4_base_matrix(
            sess: &mut MetalTrainBackwardSession,
            packed_nibbles: &[u8],
            quant_block_scales: &[u8],
            super_scale: f32,
            block_size: usize,
        ) -> CoreResult<MetalBaseMatrix> {
            let packed = sess.upload_bytes(packed_nibbles)?;
            let scales = sess.upload_bytes(quant_block_scales)?;
            Ok(MetalBaseMatrix::Nf4 {
                packed,
                scales,
                super_scale,
                block_size: block_size as u32,
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_base_matmul_nt(
            &self,
            sess: &mut MetalTrainBackwardSession,
            x: &MetalTrainBuffer,
            w: &MetalBaseMatrix,
            y: &MetalTrainBuffer,
            m: usize,
            k: usize,
            n: usize,
            accumulate: bool,
        ) -> CoreResult<()> {
            match w {
                MetalBaseMatrix::Fp32(b) => sess.launch_matmul_nt(x, b, y, m, k, n, accumulate),
                MetalBaseMatrix::Fp16(b) => {
                    self.dispatch_half(sess, &self.nt_f16, x, b, y, m, k, n, accumulate)
                }
                MetalBaseMatrix::Bf16(b) => {
                    self.dispatch_half(sess, &self.nt_bf16, x, b, y, m, k, n, accumulate)
                }
                MetalBaseMatrix::Nf4 {
                    packed,
                    scales,
                    super_scale,
                    block_size,
                } => self.dispatch_nf4(
                    sess,
                    &self.nt_nf4,
                    x,
                    packed,
                    scales,
                    *super_scale,
                    *block_size,
                    y,
                    m,
                    k,
                    n,
                    accumulate,
                ),
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_base_matmul_nn(
            &self,
            sess: &mut MetalTrainBackwardSession,
            dy: &MetalTrainBuffer,
            w: &MetalBaseMatrix,
            dx: &MetalTrainBuffer,
            m: usize,
            k: usize,
            n: usize,
            accumulate: bool,
        ) -> CoreResult<()> {
            match w {
                MetalBaseMatrix::Fp32(b) => sess.launch_matmul(dy, b, dx, m, k, n, accumulate),
                MetalBaseMatrix::Fp16(b) => {
                    self.dispatch_half(sess, &self.nn_f16, dy, b, dx, m, k, n, accumulate)
                }
                MetalBaseMatrix::Bf16(b) => {
                    self.dispatch_half(sess, &self.nn_bf16, dy, b, dx, m, k, n, accumulate)
                }
                MetalBaseMatrix::Nf4 {
                    packed,
                    scales,
                    super_scale,
                    block_size,
                } => self.dispatch_nf4(
                    sess,
                    &self.nn_nf4,
                    dy,
                    packed,
                    scales,
                    *super_scale,
                    *block_size,
                    dx,
                    m,
                    k,
                    n,
                    accumulate,
                ),
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_half(
            &self,
            sess: &mut MetalTrainBackwardSession,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            a: &MetalTrainBuffer,
            b: &MetalTrainBuffer,
            c: &MetalTrainBuffer,
            m: usize,
            k: usize,
            n: usize,
            accumulate: bool,
        ) -> CoreResult<()> {
            let p = QloraMmParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
                accumulate: u32::from(accumulate),
                super_scale: 1.0,
                block_size: 32,
                _p0: 0,
                _p1: 0,
            };
            sess.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(16).max(1),
                    height: m.div_ceil(16).max(1),
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 16,
                    height: 16,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso];
                    let _: () = msg_send![enc, setBuffer: &*a.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*b.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*c.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<QloraMmParams>(), atIndex: 3_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_nf4(
            &self,
            sess: &mut MetalTrainBackwardSession,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            a: &MetalTrainBuffer,
            packed: &MetalTrainBuffer,
            scales: &MetalTrainBuffer,
            super_scale: f32,
            block_size: u32,
            c: &MetalTrainBuffer,
            m: usize,
            k: usize,
            n: usize,
            accumulate: bool,
        ) -> CoreResult<()> {
            let p = QloraMmParams {
                m: m as u32,
                k: k as u32,
                n: n as u32,
                accumulate: u32::from(accumulate),
                super_scale,
                block_size,
                _p0: 0,
                _p1: 0,
            };
            sess.with_encoder(|enc| {
                let tg = MtlSize {
                    width: n.div_ceil(16).max(1),
                    height: m.div_ceil(16).max(1),
                    depth: 1,
                };
                let tptg = MtlSize {
                    width: 16,
                    height: 16,
                    depth: 1,
                };
                let ptr = core::ptr::from_ref(&p).cast::<c_void>();
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso];
                    let _: () = msg_send![enc, setBuffer: &*a.buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![enc, setBuffer: &*packed.buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![enc, setBuffer: &*scales.buf, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![enc, setBuffer: &*c.buf, offset: 0_usize, atIndex: 3_usize];
                    let _: () = msg_send![enc, setBytes: ptr, length: core::mem::size_of::<QloraMmParams>(), atIndex: 4_usize];
                    let _: () = msg_send![enc, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
            })
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod apple_impl {
    use tensvode_core_error::{CoreError, CoreResult};

    use super::MetalTrainPrecision;
    use crate::metal_lora_train::{MetalTrainBackwardSession, MetalTrainBuffer};

    pub enum MetalBaseMatrix {
        Unavailable,
    }

    impl MetalBaseMatrix {
        #[must_use]
        pub fn byte_len(&self) -> usize {
            0
        }
    }

    pub struct MetalTrainQloraExt;

    impl MetalTrainQloraExt {
        pub fn new(_sess: &MetalTrainBackwardSession) -> CoreResult<Self> {
            Err(CoreError::Unsupported(
                "Metal QLoRA training requires macOS/iOS with --features metal",
            ))
        }

        pub fn upload_dense_base_matrix(
            _sess: &mut MetalTrainBackwardSession,
            _weights_f32: &[f32],
            _precision: MetalTrainPrecision,
        ) -> CoreResult<MetalBaseMatrix> {
            Err(CoreError::Unsupported(
                "Metal QLoRA training requires macOS/iOS with --features metal",
            ))
        }

        pub fn upload_nf4_base_matrix(
            _sess: &mut MetalTrainBackwardSession,
            _packed_nibbles: &[u8],
            _quant_block_scales: &[u8],
            _super_scale: f32,
            _block_size: usize,
        ) -> CoreResult<MetalBaseMatrix> {
            Err(CoreError::Unsupported(
                "Metal QLoRA training requires macOS/iOS with --features metal",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_base_matmul_nt(
            &self,
            _sess: &mut MetalTrainBackwardSession,
            _x: &MetalTrainBuffer,
            _w: &MetalBaseMatrix,
            _y: &MetalTrainBuffer,
            _m: usize,
            _k: usize,
            _n: usize,
            _accumulate: bool,
        ) -> CoreResult<()> {
            Err(CoreError::Unsupported("Metal QLoRA unavailable"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn launch_base_matmul_nn(
            &self,
            _sess: &mut MetalTrainBackwardSession,
            _dy: &MetalTrainBuffer,
            _w: &MetalBaseMatrix,
            _dx: &MetalTrainBuffer,
            _m: usize,
            _k: usize,
            _n: usize,
            _accumulate: bool,
        ) -> CoreResult<()> {
            Err(CoreError::Unsupported("Metal QLoRA unavailable"))
        }
    }
}

pub use apple_impl::{MetalBaseMatrix, MetalTrainQloraExt};
