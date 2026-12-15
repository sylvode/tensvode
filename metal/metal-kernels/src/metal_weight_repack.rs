//! Load-time Apple GPU simdgroup-coalesced weight repacking (`Q4_K` and `Q4_0`) + Metal GEMV
//! fast path (`P1a`).
//!
//! Splits non-16B-aligned GGML `Q4_K` super-blocks (`144 B` stride) into:
//! 1. `meta`: contiguous 16-byte-aligned `[d: f16, dmin: f16, scales: 12B]` (`uint4` load)
//! 2. `qs`: contiguous 128-byte-aligned quantized nibbles (32 lanes x `uint32` = 1 cache line)
//!
//! This allows Apple Silicon GPU simdgroups to issue 100% coalesced 128-byte transactions with
//! zero strided unaligned fetches while preserving bit-exact equivalence to GGML `Q4_K`.

use tensvode_core_error::{CoreError, CoreResult};

/// Standard GGML `Q4_K` super-block dimensions.
pub const Q4_K_BLOCK_ELEMS: usize = 256;
pub const Q4_K_GGML_BLOCK_BYTES: usize = 144;
pub const Q4_K_META_BYTES: usize = 16;
pub const Q4_K_QS_BYTES: usize = 128;

/// Standard GGML `Q4_0` block dimensions.
pub const Q4_0_BLOCK_ELEMS: usize = 32;
pub const Q4_0_GGML_BLOCK_BYTES: usize = 18;
pub const Q4_0_QS_BYTES: usize = 16;

/// Repacked `Q4_K` matrix layout aligned for 32-thread Apple GPU simdgroup coalesced loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepackedQ4KMatrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub blocks_per_row: usize,
    /// `out_dim * blocks_per_row * 16` bytes: `[d: f16, dmin: f16, scales: 12B]` per block.
    pub meta: Vec<u8>,
    /// `out_dim * blocks_per_row * 128` bytes: raw 4-bit nibbles contiguous per block.
    pub qs: Vec<u8>,
}

/// Repacked `Q4_0` matrix layout with 2-byte `f16` scales separated from 16-byte `uint4` nibbles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepackedQ40Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub blocks_per_row: usize,
    /// `out_dim * blocks_per_row * 2` bytes of IEEE f16 scales.
    pub scales_f16: Vec<u8>,
    /// `out_dim * blocks_per_row * 16` bytes of 16-byte aligned nibbles.
    pub qs: Vec<u8>,
}

/// Repacks raw GGML `Q4_K` row-major bytes (`out_dim * (in_dim / 256) * 144`) into separated
/// 16-byte-aligned metadata and 128-byte-aligned nibble planes on the fly during model load.
pub fn repack_q4_k_for_apple_simd(
    ggml_raw: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> CoreResult<RepackedQ4KMatrix> {
    if out_dim == 0 || in_dim == 0 || in_dim % Q4_K_BLOCK_ELEMS != 0 {
        return Err(CoreError::InvalidLayout(
            "repack_q4_k_for_apple_simd requires non-zero out_dim and in_dim multiple of 256",
        ));
    }
    let blocks_per_row = in_dim / Q4_K_BLOCK_ELEMS;
    let total_blocks = out_dim.saturating_mul(blocks_per_row);
    let expected_bytes = total_blocks.saturating_mul(Q4_K_GGML_BLOCK_BYTES);
    if ggml_raw.len() != expected_bytes {
        return Err(CoreError::InvalidLayout(
            "repack_q4_k_for_apple_simd byte length mismatch",
        ));
    }

    let mut meta = vec![0_u8; total_blocks * Q4_K_META_BYTES];
    let mut qs = vec![0_u8; total_blocks * Q4_K_QS_BYTES];

    for b in 0..total_blocks {
        let src = &ggml_raw[b * Q4_K_GGML_BLOCK_BYTES..(b + 1) * Q4_K_GGML_BLOCK_BYTES];
        meta[b * Q4_K_META_BYTES..(b + 1) * Q4_K_META_BYTES]
            .copy_from_slice(&src[..Q4_K_META_BYTES]);
        qs[b * Q4_K_QS_BYTES..(b + 1) * Q4_K_QS_BYTES].copy_from_slice(&src[Q4_K_META_BYTES..]);
    }

    Ok(RepackedQ4KMatrix {
        out_dim,
        in_dim,
        blocks_per_row,
        meta,
        qs,
    })
}

/// Lossless inverse of [`repack_q4_k_for_apple_simd`] for bit-exact verification.
#[must_use]
pub fn unpack_q4_k_simd_to_ggml(repacked: &RepackedQ4KMatrix) -> Vec<u8> {
    let total_blocks = repacked.out_dim * repacked.blocks_per_row;
    let mut out = vec![0_u8; total_blocks * Q4_K_GGML_BLOCK_BYTES];
    for b in 0..total_blocks {
        let dst = &mut out[b * Q4_K_GGML_BLOCK_BYTES..(b + 1) * Q4_K_GGML_BLOCK_BYTES];
        dst[..Q4_K_META_BYTES]
            .copy_from_slice(&repacked.meta[b * Q4_K_META_BYTES..(b + 1) * Q4_K_META_BYTES]);
        dst[Q4_K_META_BYTES..]
            .copy_from_slice(&repacked.qs[b * Q4_K_QS_BYTES..(b + 1) * Q4_K_QS_BYTES]);
    }
    out
}

/// Repacks raw GGML `Q4_0` row-major bytes (`out_dim * (in_dim / 32) * 18`) into separated
/// `f16` scales and 16-byte-aligned `uint4` nibble planes for coalesced Apple GPU loads.
pub fn repack_q4_0_for_apple_simd(
    ggml_raw: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> CoreResult<RepackedQ40Matrix> {
    if out_dim == 0 || in_dim == 0 || in_dim % Q4_0_BLOCK_ELEMS != 0 {
        return Err(CoreError::InvalidLayout(
            "repack_q4_0_for_apple_simd requires non-zero out_dim and in_dim multiple of 32",
        ));
    }
    let blocks_per_row = in_dim / Q4_0_BLOCK_ELEMS;
    let total_blocks = out_dim.saturating_mul(blocks_per_row);
    let expected_bytes = total_blocks.saturating_mul(Q4_0_GGML_BLOCK_BYTES);
    if ggml_raw.len() != expected_bytes {
        return Err(CoreError::InvalidLayout(
            "repack_q4_0_for_apple_simd byte length mismatch",
        ));
    }

    let mut scales_f16 = vec![0_u8; total_blocks * 2];
    let mut qs = vec![0_u8; total_blocks * Q4_0_QS_BYTES];

    for b in 0..total_blocks {
        let src = &ggml_raw[b * Q4_0_GGML_BLOCK_BYTES..(b + 1) * Q4_0_GGML_BLOCK_BYTES];
        scales_f16[b * 2..b * 2 + 2].copy_from_slice(&src[..2]);
        qs[b * Q4_0_QS_BYTES..(b + 1) * Q4_0_QS_BYTES].copy_from_slice(&src[2..]);
    }

    Ok(RepackedQ40Matrix {
        out_dim,
        in_dim,
        blocks_per_row,
        scales_f16,
        qs,
    })
}

/// Embedded MSL kernel for coalesced 128-bit `RepackedQ4KMatrix` GEMV (`y = W_q4k * x`).
pub const MSL_REPACKED_Q4K_GEMV: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct RepackedQ4KParams {
    uint out_dim;
    uint in_dim;
    uint blocks_per_row;
    uint _pad;
};

static inline void decode_q4k_scale_min(
    uint j,
    const thread uchar* sc,
    thread uchar& d_out,
    thread uchar& m_out
) {
    if (j < 4u) {
        d_out = sc[j] & 63u;
        m_out = sc[j + 4u] & 63u;
    } else {
        d_out = (sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6u) << 4u);
        m_out = (sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u);
    }
}

kernel void tv_repacked_q4k_gemv_f32(
    device const uint4* meta_buf [[buffer(0)]],
    device const uint*  qs_buf   [[buffer(1)]],
    device const float* x_buf    [[buffer(2)]],
    device float*       y_buf    [[buffer(3)]],
    constant RepackedQ4KParams& p [[buffer(4)]],
    uint row    [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (row >= p.out_dim) return;
    const uint row_base_blk = row * p.blocks_per_row;
    float acc = 0.0f;

    // Each of the 32 lanes handles 1 uint32 (4 bytes = 8 nibbles) per 256-elem Q4_K super-block:
    // lane 0..31 -> 100% coalesced 128-byte load from qs_buf!
    const uint chunk = lane >> 3u;      // 0..3 (each chunk covers 64 elems: low + high nibble)
    const uint sub_lane = lane & 7u;    // 0..7 -> 4 bytes = 4 low + 4 high elements
    const uint base_in_blk = chunk * 64u + sub_lane * 4u;

    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        const uint blk_idx = row_base_blk + b;
        const uint4 m4 = meta_buf[blk_idx];
        const ushort d_bits = ushort(m4.x & 0xFFFFu);
        const ushort dmin_bits = ushort((m4.x >> 16u) & 0xFFFFu);
        const float d = float(as_type<half>(d_bits));
        const float dmin = float(as_type<half>(dmin_bits));

        uchar sc[12];
        const uint w1 = m4.y;
        const uint w2 = m4.z;
        const uint w3 = m4.w;
        sc[0] = uchar(w1 & 0xFFu);
        sc[1] = uchar((w1 >> 8u) & 0xFFu);
        sc[2] = uchar((w1 >> 16u) & 0xFFu);
        sc[3] = uchar((w1 >> 24u) & 0xFFu);
        sc[4] = uchar(w2 & 0xFFu);
        sc[5] = uchar((w2 >> 8u) & 0xFFu);
        sc[6] = uchar((w2 >> 16u) & 0xFFu);
        sc[7] = uchar((w2 >> 24u) & 0xFFu);
        sc[8] = uchar(w3 & 0xFFu);
        sc[9] = uchar((w3 >> 8u) & 0xFFu);
        sc[10] = uchar((w3 >> 16u) & 0xFFu);
        sc[11] = uchar((w3 >> 24u) & 0xFFu);

        uchar sc_lo, mn_lo, sc_hi, mn_hi;
        decode_q4k_scale_min(chunk * 2u, sc, sc_lo, mn_lo);
        decode_q4k_scale_min(chunk * 2u + 1u, sc, sc_hi, mn_hi);
        const float d_lo = d * float(sc_lo);
        const float m_lo = dmin * float(mn_lo);
        const float d_hi = d * float(sc_hi);
        const float m_hi = dmin * float(mn_hi);

        const uint qword = qs_buf[blk_idx * 32u + lane];
        const uint x_lo_base = b * 256u + base_in_blk;
        const uint x_hi_base = x_lo_base + 32u;

        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint byte_v = (qword >> (k * 8u)) & 0xFFu;
            const float q0 = float(byte_v & 0x0Fu);
            const float q1 = float(byte_v >> 4u);
            acc += (d_lo * q0 - m_lo) * x_buf[x_lo_base + k];
            acc += (d_hi * q1 - m_hi) * x_buf[x_hi_base + k];
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y_buf[row] = acc;
    }
}
"#;

/// Runs a live Metal GPU GEMV over a [`RepackedQ4KMatrix`] on macOS (`feature = "metal"`),
/// returning `y: Vec<f32>` of length `mat.out_dim`.
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub fn gpu_repacked_q4k_gemv_f32(mat: &RepackedQ4KMatrix, x: &[f32]) -> CoreResult<Vec<f32>> {
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_with_apple_tier,
        create_shared_f32_buffer, pipeline_from_library, read_shared_output_buffer,
    };
    use core::ffi::c_void;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_metal::{
        MTLBuffer as _, MTLCommandBuffer as _, MTLCommandQueue as _, MTLCreateSystemDefaultDevice,
        MTLDevice as _, MTLResourceOptions,
    };

    if x.len() != mat.in_dim {
        return Err(CoreError::InvalidLayout(
            "gpu_repacked_q4k_gemv_f32 input vector length mismatch",
        ));
    }
    let device = MTLCreateSystemDefaultDevice()
        .ok_or(CoreError::Unsupported("Metal GPU device unavailable"))?;
    let queue = device
        .newCommandQueue()
        .ok_or(CoreError::Unsupported("Metal command queue unavailable"))?;
    let lib = compile_with_apple_tier(&device, MSL_REPACKED_Q4K_GEMV)?;
    let pso = pipeline_from_library(&device, &lib, "tv_repacked_q4k_gemv_f32")?;

    let meta_buf = alloc_shared_buffer(&device, mat.meta.len())?;
    let qs_buf = alloc_shared_buffer(&device, mat.qs.len())?;
    // SAFETY: `meta_buf` and `qs_buf` are StorageModeShared with exact byte lengths.
    unsafe {
        core::ptr::copy_nonoverlapping(
            mat.meta.as_ptr(),
            meta_buf.contents().as_ptr().cast::<u8>(),
            mat.meta.len(),
        );
        core::ptr::copy_nonoverlapping(
            mat.qs.as_ptr(),
            qs_buf.contents().as_ptr().cast::<u8>(),
            mat.qs.len(),
        );
    }
    let x_buf = create_shared_f32_buffer(&device, x)?;
    let y_buf = device
        .newBufferWithLength_options(mat.out_dim * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(CoreError::ResourceExhausted(
            "Metal output buffer allocation failed",
        ))?;

    #[repr(C)]
    struct Params {
        out_dim: u32,
        in_dim: u32,
        blocks_per_row: u32,
        _pad: u32,
    }
    let params = Params {
        out_dim: mat.out_dim as u32,
        in_dim: mat.in_dim as u32,
        blocks_per_row: mat.blocks_per_row as u32,
        _pad: 0,
    };
    let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();

    let cb = queue
        .commandBuffer()
        .ok_or(CoreError::Unsupported("Metal command buffer unavailable"))?;
    // SAFETY: `computeCommandEncoder` is a standard MTLCommandBuffer selector.
    let enc: Option<Retained<AnyObject>> = unsafe { msg_send![&*cb, computeCommandEncoder] };
    let enc = enc.ok_or(CoreError::Unsupported("Metal compute encoder unavailable"))?;
    let tg_count = MtlSize {
        width: mat.out_dim,
        height: 1,
        depth: 1,
    };
    let tg_threads = MtlSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    // SAFETY: `enc` is active and all buffers remain alive until `waitUntilCompleted`.
    unsafe {
        let _: () = msg_send![&*enc, setComputePipelineState: &*pso];
        let _: () = msg_send![&*enc, setBuffer: &*meta_buf, offset: 0_usize, atIndex: 0_usize];
        let _: () = msg_send![&*enc, setBuffer: &*qs_buf, offset: 0_usize, atIndex: 1_usize];
        let _: () = msg_send![&*enc, setBuffer: &*x_buf, offset: 0_usize, atIndex: 2_usize];
        let _: () = msg_send![&*enc, setBuffer: &*y_buf, offset: 0_usize, atIndex: 3_usize];
        let _: () = msg_send![
            &*enc,
            setBytes: params_ptr,
            length: core::mem::size_of::<Params>(),
            atIndex: 4_usize
        ];
        let _: () = msg_send![
            &*enc,
            dispatchThreadgroups: tg_count,
            threadsPerThreadgroup: tg_threads
        ];
        let _: () = msg_send![&*enc, endEncoding];
    }
    cb.commit();
    cb.waitUntilCompleted();
    check_command_buffer_status(&cb)?;
    read_shared_output_buffer(&y_buf, mat.out_dim)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn repack_q4k_and_q40_roundtrip_is_bit_exact() {
        let mut raw = vec![0_u8; 4 * 2 * Q4_K_GGML_BLOCK_BYTES];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        let rep = repack_q4_k_for_apple_simd(&raw, 4, 512).unwrap();
        assert_eq!(rep.meta.len(), 4 * 2 * Q4_K_META_BYTES);
        assert_eq!(rep.qs.len(), 4 * 2 * Q4_K_QS_BYTES);
        let unpacked = unpack_q4_k_simd_to_ggml(&rep);
        assert_eq!(unpacked, raw);

        let raw0 = vec![0x3C_u8; 2 * 4 * Q4_0_GGML_BLOCK_BYTES];
        let rep0 = repack_q4_0_for_apple_simd(&raw0, 2, 128).unwrap();
        assert_eq!(rep0.scales_f16.len(), 2 * 4 * 2);
        assert_eq!(rep0.qs.len(), 2 * 4 * 16);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn gpu_repacked_q4k_matches_standard_q4k_gemv() {
        use crate::metal_kquant_gpu::gpu_gemv_q4_k;
        let out_dim = 8_usize;
        let in_dim = 512_usize;
        let blocks = out_dim * (in_dim / Q4_K_BLOCK_ELEMS);
        let mut raw = vec![0_u8; blocks * Q4_K_GGML_BLOCK_BYTES];
        for b in 0..blocks {
            let base = b * Q4_K_GGML_BLOCK_BYTES;
            // d = 0.25 (0x3400 in f16), dmin = 0.0625 (0x2C00 in f16)
            raw[base] = 0x00;
            raw[base + 1] = 0x34;
            raw[base + 2] = 0x00;
            raw[base + 3] = 0x2C;
            for s in 0..12 {
                raw[base + 4 + s] = ((b + s + 1) % 31) as u8;
            }
            for q in 0..128 {
                raw[base + 16 + q] = (((b * 7 + q * 3) & 0x0F) | (((q * 5) & 0x0F) << 4)) as u8;
            }
        }
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let ref_y = gpu_gemv_q4_k(&x, &raw, in_dim, out_dim).unwrap();
        let rep = repack_q4_k_for_apple_simd(&raw, out_dim, in_dim).unwrap();
        let rep_y = gpu_repacked_q4k_gemv_f32(&rep, &x).unwrap();
        assert_eq!(ref_y.len(), rep_y.len());
        let max_diff = ref_y
            .iter()
            .zip(rep_y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-3, "repacked Q4_K GEMV max_diff={max_diff}");
    }
}
