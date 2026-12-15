//! Native Apple Silicon Metal GPU kernel execution via `objc2-metal` and `objc2`.
//!
//! When compiled on macOS or iOS with `feature = "metal"`, this module compiles embedded
//! SIMD-group vectorized FP16/Q4_0/FP32 MSL compute shaders into cached
//! `MTLComputePipelineState` objects, maintains a bounded LRU GPU-resident FP16 weight cache
//! (`[N, K]` row-major layout for coalesced `half4` loads), and executes directly on the system
//! default Apple GPU. On all other targets or when the feature is disabled, zero Apple
//! frameworks are linked and all execution entry points deterministically return
//! `CoreError::Unsupported`.

/// Converts an IEEE-754 `f32` value to IEEE-754 binary16 (`half`) raw bits using
/// round-to-nearest-even.
#[must_use]
#[allow(dead_code)]
pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_mant = ((mant >> 13) as u16).max(1);
        return sign | 0x7C00 | nan_mant;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant_with_hidden = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1_u32 << (shift - 1);
        let mut sub = mant_with_hidden >> shift;
        let rem = mant_with_hidden & ((1_u32 << shift) - 1);
        if rem > half_bit || (rem == half_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let half_bit = 0x0000_1000_u32;
    let rem = mant & 0x0000_1FFF;
    let mut rounded_mant = mant >> 13;
    if rem > half_bit || (rem == half_bit && (rounded_mant & 1) != 0) {
        rounded_mant += 1;
        if rounded_mant == 0x0400 {
            let inc_exp = (new_exp + 1) as u16;
            if inc_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | (inc_exp << 10);
        }
    }
    sign | ((new_exp as u16) << 10) | (rounded_mant as u16)
}

/// Converts IEEE-754 binary16 (`half`) raw bits to `f32`.
#[cfg(test)]
#[must_use]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14_i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Transposes a row-major `[K, N]` `f32` matrix into a row-major `[N, K]` IEEE-754 FP16 (`u16`)
/// matrix so each output column `col` is contiguous across `K` for coalesced `half4` GPU loads.
#[must_use]
#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) fn transpose_f32_kn_to_f16_nk(b: &[f32], k: usize, n: usize) -> Vec<u16> {
    let mut out = vec![0_u16; n.saturating_mul(k)];
    for p in 0..k {
        let src_row = &b[p * n..(p + 1) * n];
        for (col, &val) in src_row.iter().enumerate() {
            out[col * k + p] = f32_to_f16_bits(val);
        }
    }
    out
}

/// Converts a slice of `f32` values into IEEE-754 FP16 (`u16`) bits without transposing.
#[must_use]
#[allow(dead_code)]
#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) fn convert_f32_to_f16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16_bits(v)).collect()
}

/// Computes a fast 64-bit content fingerprint over the first, quarter, middle, three-quarter,
/// and last `f32` elements of a slice to guard resident pointer caches against stale aliasing.
#[must_use]
#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) fn fingerprint_f32_slice(data: &[f32]) -> u64 {
    let len = data.len();
    let mut h = 0xCBF2_9CE4_8422_2325_u64 ^ (len as u64);
    if len == 0 {
        return h;
    }
    let indices = [0, len / 4, len / 2, (len * 3) / 4, len - 1];
    for idx in indices {
        h ^= u64::from(data[idx].to_bits());
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

/// Computes a fast 64-bit content fingerprint over sampled bytes of a raw quantized weight slice.
#[must_use]
#[allow(dead_code)]
#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) fn fingerprint_u8_slice(data: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01B3;
    let len = data.len();
    let mut h = FNV_OFFSET ^ (len as u64);
    if len == 0 {
        return h;
    }
    if len <= 65_536 {
        // Hash every 8-byte word + tail for <= 64 KiB slabs (eliminates heap-reuse & block-aligned collisions).
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h ^= w;
            h = h.wrapping_mul(FNV_PRIME);
        }
        for &b in chunks.remainder() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        return h;
    }
    // For larger slabs (> 64 KiB), sample 64 coprime-offset 64-byte windows (4 KiB total) so
    // power-of-two / GGML block headers (34/136/144/176/210 B) can never alias all sample points.
    let windows = 64_usize;
    let span = len - 64;
    for w_idx in 0..windows {
        let base = ((w_idx.wrapping_mul(span)) / (windows - 1))
            .saturating_add((w_idx.wrapping_mul(13)) % 31)
            .min(span);
        let slice = &data[base..base + 64];
        for c in slice.chunks_exact(8) {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h ^= w;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub(crate) mod imp {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    use objc2::encode::{Encode, Encoding};
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue,
        MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
        MTLResourceOptions,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use super::{fingerprint_f32_slice, fingerprint_u8_slice, transpose_f32_kn_to_f16_nk};
    use crate::MSL_RMSNORM_F32_SOURCE;

    /// Maximum number of resident FP16 weight matrices kept in the executor LRU cache.
    const MAX_RESIDENT_WEIGHT_ENTRIES: usize = 1024;
    /// Maximum number of resident Q4_0 weight buffers kept in the executor LRU cache.
    const MAX_RESIDENT_Q4_ENTRIES: usize = 256;
    /// Q4_0 block element count (32 weights per block).
    const Q4_0_BLOCK_ELEMS: usize = 32;
    /// Q4_0 block byte size (2-byte FP16 scale + 16 packed 4-bit nibble bytes).
    const Q4_0_BLOCK_BYTES: usize = 18;

    const MSL_SIMD_GEMV_GEMM_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct GemvF16Params {
    uint k;
    uint n;
    uint _pad0;
    uint _pad1;
};

struct GemmF16Params {
    uint m;
    uint k;
    uint n;
    uint _pad;
};

struct GemvQ4Params {
    uint k;
    uint n;
    uint blocks_per_row;
    uint _pad;
};

// High-bandwidth SIMD-group FP16 GEMV for m == 1 decode.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
// Weight matrix W is resident in [N, K] row-major FP16 for coalesced 128-bit half4 loads.
kernel void tv_msl_gemv_f16_simd(
    device const float* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemvF16Params& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4 + tptg.y;
    if (col >= params.n) {
        return;
    }
    device const half* w_row = W + col * params.k;
    float acc = 0.0f;
    if ((params.k & 3u) == 0u) {
        uint k4 = params.k >> 2;
        device const half4* w4 = reinterpret_cast<device const half4*>(w_row);
        device const float4* x4 = reinterpret_cast<device const float4*>(X);
        float4 acc4 = float4(0.0f);
        for (uint i = lane; i < k4; i += 32u) {
            acc4 = fma(float4(w4[i]), x4[i], acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint i = lane; i < params.k; i += 32u) {
            acc = fma(float(w_row[i]), X[i], acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[col] = sum;
    }
}

// Vectorized half4 FP16 GEMM for m > 1 prefill over resident [N, K] FP16 weights.
kernel void tv_msl_gemm_f16_tiled(
    device const float* A [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmF16Params& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= params.m || col >= params.n) {
        return;
    }
    device const float* a_row = A + row * params.k;
    device const half* w_row = W + col * params.k;
    float acc = 0.0f;
    if ((params.k & 3u) == 0u) {
        uint k4 = params.k >> 2;
        device const float4* a4 = reinterpret_cast<device const float4*>(a_row);
        device const half4* w4 = reinterpret_cast<device const half4*>(w_row);
        float4 acc4 = float4(0.0f);
        for (uint i = 0u; i < k4; ++i) {
            acc4 = fma(a4[i], float4(w4[i]), acc4);
        }
        acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (uint i = 0u; i < params.k; ++i) {
            acc = fma(a_row[i], float(w_row[i]), acc);
        }
    }
    C[row * params.n + col] = acc;
}

// High-bandwidth SIMD-group Q4_0 fused dequantization + GEMV directly in registers.
// Block format (18 bytes per 32 weights): 2-byte IEEE-754 half scale `d` + 16 packed bytes `qs`,
// where low nibble (qs[j] & 0x0F) - 8 maps to weight j and high nibble (qs[j] >> 4) - 8 maps to j + 16.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_msl_gemv_q4_0_simd(
    device const float* X [[buffer(0)]],
    device const uchar* Q4 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemvQ4Params& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4 + tptg.y;
    if (col >= params.n) {
        return;
    }
    uint blocks = params.blocks_per_row;
    uint row_byte_off = col * blocks * 18u;
    float acc = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
        device const uchar* blk = Q4 + row_byte_off + b * 18u;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d = float(as_type<half>(d_bits));
        device const float* xb = X + b * 32u;
        float sub = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            uchar q = blk[2u + j];
            float w_lo = float(int(q & 0x0Fu) - 8);
            float w_hi = float(int(q >> 4u) - 8);
            sub = fma(w_lo, xb[j], sub);
            sub = fma(w_hi, xb[j + 16u], sub);
        }
        acc = fma(d, sub, acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[col] = sum;
    }
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MtlSize {
        pub(crate) width: usize,
        pub(crate) height: usize,
        pub(crate) depth: usize,
    }

    // SAFETY: Matches Apple's Objective-C `MTLSize { NSUInteger width; NSUInteger height; NSUInteger depth; }` ABI.
    unsafe impl Encode for MtlSize {
        const ENCODING: Encoding =
            Encoding::Struct("?", &[usize::ENCODING, usize::ENCODING, usize::ENCODING]);
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvF16Params {
        k: u32,
        n: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemmF16Params {
        m: u32,
        k: u32,
        n: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvQ4Params {
        k: u32,
        n: u32,
        blocks_per_row: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParams {
        rows: u32,
        hidden: u32,
        eps: f32,
        _pad: u32,
    }

    type WeightCacheKey = (usize, usize, u64);

    struct CachedBufferEntry {
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        last_used: u64,
    }

    struct BoundedBufferCache {
        entries: HashMap<WeightCacheKey, CachedBufferEntry>,
        tick: u64,
        max_entries: usize,
    }

    impl BoundedBufferCache {
        fn new(max_entries: usize) -> Self {
            Self {
                entries: HashMap::new(),
                tick: 0,
                max_entries,
            }
        }

        fn get(&mut self, key: WeightCacheKey) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
            self.tick = self.tick.wrapping_add(1);
            let tick = self.tick;
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.last_used = tick;
                return Some(entry.buffer.clone());
            }
            None
        }

        fn insert(&mut self, key: WeightCacheKey, buffer: Retained<ProtocolObject<dyn MTLBuffer>>) {
            if self.entries.len() >= self.max_entries {
                if let Some((&evict_key, _)) =
                    self.entries.iter().min_by_key(|(_, entry)| entry.last_used)
                {
                    self.entries.remove(&evict_key);
                }
            }
            self.tick = self.tick.wrapping_add(1);
            self.entries.insert(
                key,
                CachedBufferEntry {
                    buffer,
                    last_used: self.tick,
                },
            );
        }

        fn len(&self) -> usize {
            self.entries.len()
        }
    }

    /// Cached Apple Silicon Metal GPU compute executor holding the default `MTLDevice`,
    /// `MTLCommandQueue`, compiled SIMD-group FP16/Q4_0/FP32 pipelines, and a bounded LRU
    /// resident GPU weight cache.
    pub struct MetalGpuExecutor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        gemv_f16_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemm_f16_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gemv_q4_0_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rmsnorm_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        fp16_weight_cache: Mutex<BoundedBufferCache>,
        q4_weight_cache: Mutex<BoundedBufferCache>,
    }

    // SAFETY: Apple Metal specifies that `MTLDevice`, `MTLCommandQueue`, `MTLBuffer`, and
    // `MTLComputePipelineState` are thread-safe. Mutable cache state is guarded by `Mutex`.
    unsafe impl Send for MetalGpuExecutor {}
    // SAFETY: See `Send` justification above; all shared mutable state is synchronized via `Mutex`.
    unsafe impl Sync for MetalGpuExecutor {}

    impl core::fmt::Debug for MetalGpuExecutor {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            let cached_fp16 = self.fp16_weight_cache.lock().map(|c| c.len()).unwrap_or(0);
            f.debug_struct("MetalGpuExecutor")
                .field("device", &self.device.name().to_string())
                .field("cached_fp16_weights", &cached_fp16)
                .finish()
        }
    }

    static GLOBAL_EXECUTOR: OnceLock<Result<MetalGpuExecutor, CoreError>> = OnceLock::new();

    impl MetalGpuExecutor {
        /// Initializes a fresh Metal GPU executor by acquiring the default Apple GPU,
        /// compiling the embedded SIMD-group MSL shaders, and creating the compute queue.
        pub fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let simd_lib = compile_library(&device, MSL_SIMD_GEMV_GEMM_SOURCE)?;
            let gemv_f16_pso = pipeline_from_library(&device, &simd_lib, "tv_msl_gemv_f16_simd")?;
            let gemm_f16_pso = pipeline_from_library(&device, &simd_lib, "tv_msl_gemm_f16_tiled")?;
            let gemv_q4_0_pso = pipeline_from_library(&device, &simd_lib, "tv_msl_gemv_q4_0_simd")?;
            let norm_lib = compile_library(&device, MSL_RMSNORM_F32_SOURCE)?;
            let rmsnorm_pso = pipeline_from_library(&device, &norm_lib, "tv_msl_rmsnorm_f32")?;
            Ok(Self {
                device,
                queue,
                gemv_f16_pso,
                gemm_f16_pso,
                gemv_q4_0_pso,
                rmsnorm_pso,
                fp16_weight_cache: Mutex::new(BoundedBufferCache::new(MAX_RESIDENT_WEIGHT_ENTRIES)),
                q4_weight_cache: Mutex::new(BoundedBufferCache::new(MAX_RESIDENT_Q4_ENTRIES)),
            })
        }

        /// Returns a reference to the lazily initialized process-wide Metal GPU executor.
        pub fn global() -> CoreResult<&'static Self> {
            match GLOBAL_EXECUTOR.get_or_init(Self::new) {
                Ok(exec) => Ok(exec),
                Err(err) => Err(err.clone()),
            }
        }

        /// Returns the number of resident FP16 weight matrices currently cached on GPU.
        #[must_use]
        pub fn cached_fp16_weight_count(&self) -> usize {
            self.fp16_weight_cache.lock().map(|c| c.len()).unwrap_or(0)
        }

        fn get_or_upload_fp16_weight_nk(
            &self,
            b: &[f32],
            k: usize,
            n: usize,
        ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
            let key = (b.as_ptr() as usize, b.len(), fingerprint_f32_slice(b));
            if let Ok(mut cache) = self.fp16_weight_cache.lock() {
                if let Some(buf) = cache.get(key) {
                    return Ok(buf);
                }
            }
            let transposed_f16 = transpose_f32_kn_to_f16_nk(b, k, n);
            let buf = create_shared_u16_buffer(&self.device, &transposed_f16)?;
            if let Ok(mut cache) = self.fp16_weight_cache.lock() {
                cache.insert(key, buf.clone());
            }
            Ok(buf)
        }

        fn get_or_upload_q4_weight(
            &self,
            q4_blocks: &[u8],
        ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
            let key = (
                q4_blocks.as_ptr() as usize,
                q4_blocks.len(),
                fingerprint_u8_slice(q4_blocks),
            );
            if let Ok(mut cache) = self.q4_weight_cache.lock() {
                if let Some(buf) = cache.get(key) {
                    return Ok(buf);
                }
            }
            let buf = create_shared_u8_buffer(&self.device, q4_blocks)?;
            if let Ok(mut cache) = self.q4_weight_cache.lock() {
                cache.insert(key, buf.clone());
            }
            Ok(buf)
        }

        /// Executes matrix multiplication `C[m, n] = A[m, k] * B[k, n]` on the Apple GPU using
        /// GPU-resident transposed FP16 weights and SIMD-group vectorized kernels (`m == 1` GEMV
        /// or `m > 1` tiled GEMM) with FP32 accumulation.
        pub fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
        ) -> CoreResult<Vec<f32>> {
            let expected_a = m
                .checked_mul(k)
                .ok_or(CoreError::InvalidLayout("matmul A dimensions overflow"))?;
            let expected_b = k
                .checked_mul(n)
                .ok_or(CoreError::InvalidLayout("matmul B dimensions overflow"))?;
            let out_len = m
                .checked_mul(n)
                .ok_or(CoreError::InvalidLayout("matmul C dimensions overflow"))?;
            if a.len() != expected_a || b.len() != expected_b {
                return Err(CoreError::InvalidLayout(
                    "gpu_matmul_f32 input slice length mismatch",
                ));
            }
            if m == 0 || n == 0 {
                return Ok(Vec::new());
            }
            if k == 0 {
                return Ok(vec![0.0_f32; out_len]);
            }
            let m_u32 = u32::try_from(m)
                .map_err(|_| CoreError::InvalidLayout("matmul m exceeds u32::MAX"))?;
            let k_u32 = u32::try_from(k)
                .map_err(|_| CoreError::InvalidLayout("matmul k exceeds u32::MAX"))?;
            let n_u32 = u32::try_from(n)
                .map_err(|_| CoreError::InvalidLayout("matmul n exceeds u32::MAX"))?;

            let buf_a = create_shared_f32_buffer(&self.device, a)?;
            let buf_w = self.get_or_upload_fp16_weight_nk(b, k, n)?;
            let out_bytes = out_len
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CoreError::InvalidLayout("matmul output byte size overflow"))?;
            let buf_c = alloc_shared_buffer(&self.device, out_bytes)?;

            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `computeCommandEncoder` returns
            // an autoreleased `id<MTLComputeCommandEncoder>` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            if m == 1 {
                let params = GemvF16Params {
                    k: k_u32,
                    n: n_u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let threadgroups = MtlSize {
                    width: n.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let threads_per_tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };
                let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();
                // SAFETY: `encoder` is an active `MTLComputeCommandEncoder` from `cmd_buf`.
                // All buffers and pipeline states remain alive past `waitUntilCompleted()`.
                unsafe {
                    let _: () = msg_send![&*encoder, setComputePipelineState: &*self.gemv_f16_pso];
                    let _: () =
                        msg_send![&*encoder, setBuffer: &*buf_a, offset: 0_usize, atIndex: 0_usize];
                    let _: () =
                        msg_send![&*encoder, setBuffer: &*buf_w, offset: 0_usize, atIndex: 1_usize];
                    let _: () =
                        msg_send![&*encoder, setBuffer: &*buf_c, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: params_ptr,
                        length: core::mem::size_of::<GemvF16Params>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![
                        &*encoder,
                        dispatchThreadgroups: threadgroups,
                        threadsPerThreadgroup: threads_per_tg
                    ];
                    let _: () = msg_send![&*encoder, endEncoding];
                }
            } else {
                let params = GemmF16Params {
                    m: m_u32,
                    k: k_u32,
                    n: n_u32,
                    _pad: 0,
                };
                let tg_x = n.clamp(1, 16);
                let tg_y = m.clamp(1, 16);
                let threadgroups = MtlSize {
                    width: n.div_ceil(tg_x),
                    height: m.div_ceil(tg_y),
                    depth: 1,
                };
                let threads_per_tg = MtlSize {
                    width: tg_x,
                    height: tg_y,
                    depth: 1,
                };
                let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();
                // SAFETY: `encoder` is an active `MTLComputeCommandEncoder` from `cmd_buf`.
                // All buffers and pipeline states remain alive past `waitUntilCompleted()`.
                unsafe {
                    let _: () = msg_send![&*encoder, setComputePipelineState: &*self.gemm_f16_pso];
                    let _: () =
                        msg_send![&*encoder, setBuffer: &*buf_a, offset: 0_usize, atIndex: 0_usize];
                    let _: () =
                        msg_send![&*encoder, setBuffer: &*buf_w, offset: 0_usize, atIndex: 1_usize];
                    let _: () =
                        msg_send![&*encoder, setBuffer: &*buf_c, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: params_ptr,
                        length: core::mem::size_of::<GemmF16Params>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![
                        &*encoder,
                        dispatchThreadgroups: threadgroups,
                        threadsPerThreadgroup: threads_per_tg
                    ];
                    let _: () = msg_send![&*encoder, endEncoding];
                }
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;

            read_shared_output_buffer(&buf_c, out_len)
        }

        /// Executes quantized Q4_0 GEMV `Y[n] = W_q4[n, k] * X[k]` on the Apple GPU using
        /// SIMD-group fused in-register dequantization.
        ///
        /// Each 32-weight Q4_0 block occupies 18 bytes: a 2-byte little-endian IEEE-754 `half`
        /// scale followed by 16 packed nibble bytes where low nibble (`q & 0x0F`) minus 8 maps
        /// to element `j` and high nibble (`q >> 4`) minus 8 maps to element `j + 16`.
        pub fn gemv_q4_0(
            &self,
            x: &[f32],
            q4_blocks: &[u8],
            k: usize,
            n: usize,
        ) -> CoreResult<Vec<f32>> {
            let (out, _) = self.gemv_q4_0_inner(x, q4_blocks, k, n, 1, false)?;
            Ok(out)
        }

        /// Benchmarks resident GPU Q4_0 GEMV bandwidth in GB/s over `iters` dispatches encoded
        /// into a single command buffer after resident buffer upload and warmup.
        pub fn benchmark_gemv_q4_0_gbps(
            &self,
            x: &[f32],
            q4_blocks: &[u8],
            k: usize,
            n: usize,
            iters: usize,
        ) -> CoreResult<(Vec<f32>, f64)> {
            if iters == 0 {
                return Err(CoreError::InvalidLayout(
                    "benchmark_gemv_q4_0_gbps requires iters > 0",
                ));
            }
            self.gemv_q4_0_inner(x, q4_blocks, k, n, iters, true)
        }

        fn gemv_q4_0_inner(
            &self,
            x: &[f32],
            q4_blocks: &[u8],
            k: usize,
            n: usize,
            iters: usize,
            warmup: bool,
        ) -> CoreResult<(Vec<f32>, f64)> {
            if k == 0 || k % Q4_0_BLOCK_ELEMS != 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_gemv_q4_0 requires k > 0 and k % 32 == 0",
                ));
            }
            if n == 0 {
                return Ok((Vec::new(), 0.0));
            }
            let blocks_per_row = k / Q4_0_BLOCK_ELEMS;
            let expected_bytes = n
                .checked_mul(blocks_per_row)
                .and_then(|b| b.checked_mul(Q4_0_BLOCK_BYTES))
                .ok_or(CoreError::InvalidLayout("q4_0 buffer byte size overflow"))?;
            if x.len() != k || q4_blocks.len() != expected_bytes {
                return Err(CoreError::InvalidLayout(
                    "gpu_gemv_q4_0 input slice length mismatch",
                ));
            }
            let k_u32 = u32::try_from(k)
                .map_err(|_| CoreError::InvalidLayout("q4_0 k exceeds u32::MAX"))?;
            let n_u32 = u32::try_from(n)
                .map_err(|_| CoreError::InvalidLayout("q4_0 n exceeds u32::MAX"))?;
            let blocks_u32 = u32::try_from(blocks_per_row)
                .map_err(|_| CoreError::InvalidLayout("q4_0 blocks_per_row exceeds u32::MAX"))?;

            let buf_x = create_shared_f32_buffer(&self.device, x)?;
            let buf_q4 = self.get_or_upload_q4_weight(q4_blocks)?;
            let out_bytes = n
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CoreError::InvalidLayout("q4_0 output byte size overflow"))?;
            let buf_y = alloc_shared_buffer(&self.device, out_bytes)?;

            let params = GemvQ4Params {
                k: k_u32,
                n: n_u32,
                blocks_per_row: blocks_u32,
                _pad: 0,
            };
            let threadgroups = MtlSize {
                width: n.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let threads_per_tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();

            if warmup {
                let warm_cmd = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "MTLCommandQueue::commandBuffer returned nil",
                })?;
                // SAFETY: Valid `MTLCommandBuffer` returning an autoreleased compute encoder.
                let enc: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*warm_cmd, computeCommandEncoder] };
                let enc = enc.ok_or(CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
                })?;
                // SAFETY: Encoder, PSO, and buffers remain alive until after `waitUntilCompleted()`.
                unsafe {
                    let _: () = msg_send![&*enc, setComputePipelineState: &*self.gemv_q4_0_pso];
                    let _: () =
                        msg_send![&*enc, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: &*buf_q4, offset: 0_usize, atIndex: 1_usize];
                    let _: () =
                        msg_send![&*enc, setBuffer: &*buf_y, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*enc,
                        setBytes: params_ptr,
                        length: core::mem::size_of::<GemvQ4Params>(),
                        atIndex: 3_usize
                    ];
                    let _: () = msg_send![
                        &*enc,
                        dispatchThreadgroups: threadgroups,
                        threadsPerThreadgroup: threads_per_tg
                    ];
                    let _: () = msg_send![&*enc, endEncoding];
                }
                warm_cmd.commit();
                warm_cmd.waitUntilCompleted();
                check_command_buffer_status(&warm_cmd)?;
            }

            let start = Instant::now();
            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            // SAFETY: Valid `MTLCommandBuffer` returning an autoreleased compute encoder.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            // SAFETY: `encoder` is active; PSO and all buffers remain valid past `waitUntilCompleted()`.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.gemv_q4_0_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_q4, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_y, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<GemvQ4Params>(),
                    atIndex: 3_usize
                ];
                for _ in 0..iters {
                    let _: () = msg_send![
                        &*encoder,
                        dispatchThreadgroups: threadgroups,
                        threadsPerThreadgroup: threads_per_tg
                    ];
                }
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            let elapsed_secs = start.elapsed().as_secs_f64().max(1e-9);
            check_command_buffer_status(&cmd_buf)?;

            let bytes_per_iter = q4_blocks.len() + core::mem::size_of_val(x) + out_bytes;
            let gbps = ((bytes_per_iter as f64) * (iters as f64)) / elapsed_secs / 1e9;
            let out = read_shared_output_buffer(&buf_y, n)?;
            Ok((out, gbps))
        }

        /// Executes FP32 RMSNorm over `[rows, hidden]` on the Apple GPU.
        pub fn rmsnorm_f32(
            &self,
            x: &[f32],
            weight: &[f32],
            eps: f32,
            hidden: usize,
        ) -> CoreResult<Vec<f32>> {
            if hidden == 0 || x.len() % hidden != 0 || weight.len() != hidden {
                return Err(CoreError::InvalidLayout(
                    "gpu_rmsnorm_f32 dimension mismatch",
                ));
            }
            if x.is_empty() {
                return Ok(Vec::new());
            }
            let rows = x.len() / hidden;
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| CoreError::InvalidLayout("rmsnorm rows exceeds u32::MAX"))?;
            let hidden_u32 = u32::try_from(hidden)
                .map_err(|_| CoreError::InvalidLayout("rmsnorm hidden exceeds u32::MAX"))?;

            let buf_x = create_shared_f32_buffer(&self.device, x)?;
            let buf_w = create_shared_f32_buffer(&self.device, weight)?;
            let out_bytes = x.len().checked_mul(core::mem::size_of::<f32>()).ok_or(
                CoreError::InvalidLayout("rmsnorm output byte size overflow"),
            )?;
            let buf_y = alloc_shared_buffer(&self.device, out_bytes)?;

            let params = RmsNormParams {
                rows: rows_u32,
                hidden: hidden_u32,
                eps,
                _pad: 0,
            };

            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `computeCommandEncoder` returns
            // an autoreleased `id<MTLComputeCommandEncoder>` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            let max_tg = self.rmsnorm_pso.maxTotalThreadsPerThreadgroup().max(1);
            let tg_x = hidden.clamp(1, max_tg.min(64));
            let threadgroups = MtlSize {
                width: hidden.div_ceil(tg_x),
                height: rows,
                depth: 1,
            };
            let threads_per_tg = MtlSize {
                width: tg_x,
                height: 1,
                depth: 1,
            };
            let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();

            // SAFETY: `encoder` is an active `MTLComputeCommandEncoder` from `cmd_buf`.
            // All buffers and pipeline state remain valid past `waitUntilCompleted()`.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.rmsnorm_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_w, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_y, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<RmsNormParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![
                    &*encoder,
                    dispatchThreadgroups: threadgroups,
                    threadsPerThreadgroup: threads_per_tg
                ];
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;

            read_shared_output_buffer(&buf_y, x.len())
        }
    }

    pub(crate) fn supports_metal4_nax(device: &ProtocolObject<dyn MTLDevice>) -> bool {
        if std::env::var("TV_METAL4_NAX").ok().as_deref() == Some("0") {
            return false;
        }
        // MTLGPUFamilyApple10 = 1010, MTLGPUFamilyMetal4 = 5002 (Apple M5+ on macOS 26+).
        // SAFETY: `supportsFamily:` is a standard read-only MTLDevice selector.
        unsafe {
            let apple10: bool = msg_send![device, supportsFamily: 1010_isize];
            let metal4: bool = msg_send![device, supportsFamily: 5002_isize];
            apple10 && metal4
        }
    }

    pub(crate) fn compile_library(
        device: &ProtocolObject<dyn MTLDevice>,
        msl_source: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let caps = crate::metal_apple_plan::AppleHardwareCapabilities::from_metal_device(device);
        // On Apple9 (M3/M4) and Apple10+Metal4 (M5+ / macOS 26+), compile using the highest
        // supported Metal language version first so the GPU compiler emits Apple9/10 dynamic
        // caching & native bfloat codegen, seamlessly falling back to default options on M1/M2.
        if caps.supports_metal4 && std::env::var("TV_METAL4_CODEGEN").ok().as_deref() != Some("0") {
            if let Ok(lib) = compile_library_metal4(device, msl_source) {
                return Ok(lib);
            }
        } else if caps.supports_native_bfloat {
            let ns_src = NSString::from_str(msl_source);
            let opts = objc2_metal::MTLCompileOptions::new();
            // MTLLanguageVersion3_1 = (3 << 16) | 1 = 0x30001.
            // SAFETY: `setLanguageVersion:` is a standard MTLCompileOptions setter.
            unsafe {
                let _: () = msg_send![&*opts, setLanguageVersion: 0x30001_usize];
            }
            if let Ok(lib) = device.newLibraryWithSource_options_error(&ns_src, Some(&opts)) {
                return Ok(lib);
            }
        }
        let ns_src = NSString::from_str(msl_source);
        device
            .newLibraryWithSource_options_error(&ns_src, None)
            .map_err(|err| {
                if std::env::var_os("TV_METAL_DEBUG").is_some() {
                    eprintln!("[tv-metal] MSL compile error: {err:?}");
                }
                CoreError::ArtifactCorrupted("MTLLibrary MSL source compilation failed")
            })
    }

    /// Compiles `msl_source` with tier-aware Apple Silicon defines (`TV_APPLE_TIER`,
    /// `TV_USE_APPLE9_BFLOAT`, and optional Metal 4 language version on Apple10/M5+),
    /// automatically falling back to standard MSL on M1/M2.
    pub(crate) fn compile_with_apple_tier(
        device: &ProtocolObject<dyn MTLDevice>,
        msl_source: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let caps = crate::metal_apple_plan::AppleHardwareCapabilities::from_metal_device(device);
        if caps.supports_metal4_nax {
            let mut m4 = String::with_capacity(msl_source.len() + 96);
            m4.push_str("#define TV_APPLE_TIER 10\n#define TV_USE_APPLE9_BFLOAT 1\n");
            m4.push_str(msl_source);
            if let Ok(lib) = compile_library_metal4(device, &m4) {
                return Ok(lib);
            }
        } else if caps.supports_native_bfloat {
            let mut m3 = String::with_capacity(msl_source.len() + 96);
            m3.push_str("#define TV_APPLE_TIER 9\n#define TV_USE_APPLE9_BFLOAT 1\n");
            m3.push_str(msl_source);
            if let Ok(lib) = compile_library(device, &m3) {
                return Ok(lib);
            }
        }
        compile_library(device, msl_source)
    }

    pub(crate) fn compile_library_metal4(
        device: &ProtocolObject<dyn MTLDevice>,
        msl_source: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let ns_src = NSString::from_str(msl_source);
        let opts = objc2_metal::MTLCompileOptions::new();
        // MTLLanguageVersion4_0 = (4 << 16) | 0 = 0x40000.
        // SAFETY: `setLanguageVersion:` is a standard MTLCompileOptions setter.
        unsafe {
            let _: () = msg_send![&*opts, setLanguageVersion: 0x40000_usize];
        }
        device
            .newLibraryWithSource_options_error(&ns_src, Some(&opts))
            .map_err(|err| {
                if std::env::var_os("TV_METAL_DEBUG").is_some() {
                    eprintln!("[tv-metal] Metal 4 MSL compile error: {err:?}");
                }
                CoreError::ArtifactCorrupted("Metal 4 MTLLibrary MSL source compilation failed")
            })
    }

    /// Compiles `msl_source` with Metal 4 NAX (`#define TV_USE_METAL4_NAX 1` + MPP tensor headers)
    /// on Apple10/Metal4 devices, automatically falling back to standard MSL on M1..M4.
    pub(crate) fn compile_with_optional_metal4_nax(
        device: &ProtocolObject<dyn MTLDevice>,
        msl_source: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLLibrary>>> {
        if supports_metal4_nax(device) {
            let mut m4 = String::with_capacity(msl_source.len() + 160);
            m4.push_str("#include <metal_tensor>\n");
            m4.push_str("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n");
            m4.push_str("#define TV_USE_METAL4_NAX 1\n");
            m4.push_str(msl_source);
            if let Ok(lib) = compile_library_metal4(device, &m4) {
                return Ok(lib);
            }
        }
        compile_library(device, msl_source)
    }

    pub(crate) fn pipeline_from_library(
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        entry_point: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let ns_fn = NSString::from_str(entry_point);
        let func = library
            .newFunctionWithName(&ns_fn)
            .ok_or(CoreError::ArtifactCorrupted(
                "MTLFunction entry_point missing in MTLLibrary",
            ))?;
        device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|_| CoreError::ArtifactCorrupted("MTLComputePipelineState creation failed"))
    }

    pub(crate) fn alloc_shared_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        byte_len: usize,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let len = byte_len.max(4);
        device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or(CoreError::ResourceExhausted(
                "Metal failed to allocate shared MTLBuffer",
            ))
    }

    pub(crate) fn create_shared_f32_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[f32],
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let byte_len = core::mem::size_of_val(data);
        if byte_len == 0 {
            return alloc_shared_buffer(device, 4);
        }
        let Some(ptr) = NonNull::new(data.as_ptr().cast_mut().cast::<c_void>()) else {
            return Err(CoreError::InvalidLayout(
                "null pointer encountered for Metal f32 input slice",
            ));
        };
        // SAFETY: `ptr` points to `data`, a valid initialized slice of `byte_len` bytes.
        // Metal copies the bytes into the newly allocated shared `MTLBuffer` during this call.
        unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                byte_len,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or(CoreError::ResourceExhausted(
            "Metal failed to allocate shared f32 input buffer",
        ))
    }

    pub(crate) fn create_shared_u16_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[u16],
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let byte_len = core::mem::size_of_val(data);
        if byte_len == 0 {
            return alloc_shared_buffer(device, 4);
        }
        let Some(ptr) = NonNull::new(data.as_ptr().cast_mut().cast::<c_void>()) else {
            return Err(CoreError::InvalidLayout(
                "null pointer encountered for Metal u16 input slice",
            ));
        };
        // SAFETY: `ptr` points to `data`, a valid initialized slice of `byte_len` bytes.
        // Metal copies the bytes into the newly allocated shared `MTLBuffer` during this call.
        unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                byte_len,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or(CoreError::ResourceExhausted(
            "Metal failed to allocate shared FP16 buffer",
        ))
    }

    pub(crate) fn create_shared_u8_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[u8],
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let byte_len = data.len();
        if byte_len == 0 {
            return alloc_shared_buffer(device, 4);
        }
        let Some(ptr) = NonNull::new(data.as_ptr().cast_mut().cast::<c_void>()) else {
            return Err(CoreError::InvalidLayout(
                "null pointer encountered for Metal u8 input slice",
            ));
        };
        // SAFETY: `ptr` points to `data`, a valid initialized slice of `byte_len` bytes.
        // Metal copies the bytes into the newly allocated shared `MTLBuffer` during this call.
        unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                byte_len,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or(CoreError::ResourceExhausted(
            "Metal failed to allocate shared u8 buffer",
        ))
    }

    pub(crate) fn check_command_buffer_status(
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> CoreResult<()> {
        if cmd_buf.status() == MTLCommandBufferStatus::Completed {
            Ok(())
        } else {
            Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Metal command buffer did not reach Completed status",
            })
        }
    }

    pub(crate) fn read_shared_output_buffer(
        buffer: &ProtocolObject<dyn MTLBuffer>,
        elem_count: usize,
    ) -> CoreResult<Vec<f32>> {
        let required_bytes = elem_count
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or(CoreError::InvalidLayout("output buffer byte size overflow"))?;
        if buffer.length() < required_bytes {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Metal output buffer shorter than expected result length",
            });
        }
        let mut out = vec![0.0_f32; elem_count];
        if elem_count > 0 {
            let src_ptr = buffer.contents().as_ptr().cast::<f32>();
            // SAFETY: The GPU command buffer has completed (`waitUntilCompleted()`), the buffer
            // uses `StorageModeShared`, `buffer.length() >= required_bytes`, and `src_ptr` is
            // page-aligned (exceeding `align_of::<f32>()`).
            let src_slice = unsafe { core::slice::from_raw_parts(src_ptr, elem_count) };
            out.copy_from_slice(src_slice);
        }
        Ok(out)
    }

    pub(crate) fn read_shared_u32_scalar(
        buffer: &ProtocolObject<dyn MTLBuffer>,
    ) -> CoreResult<u32> {
        if buffer.length() < core::mem::size_of::<u32>() {
            return Err(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Metal u32 output buffer shorter than 4 bytes",
            });
        }
        let src_ptr = buffer.contents().as_ptr().cast::<u32>();
        // SAFETY: Command buffer has completed, buffer uses `StorageModeShared`,
        // `buffer.length() >= 4`, and `src_ptr` is page-aligned.
        Ok(unsafe { *src_ptr })
    }

    /// Executes matrix multiplication `C[m, n] = A[m, k] * B[k, n]` on the Apple Silicon GPU
    /// using resident FP16 weights and SIMD-group vectorized kernels.
    pub fn gpu_matmul_f32(
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> CoreResult<Vec<f32>> {
        MetalGpuExecutor::global()?.matmul_f32(a, b, m, k, n)
    }

    /// Executes FP32 RMSNorm over `[rows, hidden]` on the Apple Silicon GPU.
    pub fn gpu_rmsnorm_f32(
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
    ) -> CoreResult<Vec<f32>> {
        MetalGpuExecutor::global()?.rmsnorm_f32(x, weight, eps, hidden)
    }

    /// Executes quantized Q4_0 GEMV `Y[n] = W_q4[n, k] * X[k]` on the Apple Silicon GPU.
    pub fn gpu_gemv_q4_0(x: &[f32], q4_blocks: &[u8], k: usize, n: usize) -> CoreResult<Vec<f32>> {
        MetalGpuExecutor::global()?.gemv_q4_0(x, q4_blocks, k, n)
    }

    /// Benchmarks resident GPU Q4_0 GEMV throughput in GB/s over `iters` dispatches.
    pub fn benchmark_gpu_gemv_q4_0_gbps(
        x: &[f32],
        q4_blocks: &[u8],
        k: usize,
        n: usize,
        iters: usize,
    ) -> CoreResult<(Vec<f32>, f64)> {
        MetalGpuExecutor::global()?.benchmark_gemv_q4_0_gbps(x, q4_blocks, k, n, iters)
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    /// Stub Metal GPU executor compiled when Apple Metal support is disabled.
    #[derive(Debug)]
    pub struct MetalGpuExecutor;

    impl MetalGpuExecutor {
        pub fn new() -> CoreResult<Self> {
            Err(CoreError::Unsupported(
                "Metal GPU execution requires macOS/iOS with feature = \"metal\"",
            ))
        }

        pub fn global() -> CoreResult<&'static Self> {
            Err(CoreError::Unsupported(
                "Metal GPU execution requires macOS/iOS with feature = \"metal\"",
            ))
        }

        #[must_use]
        pub const fn cached_fp16_weight_count(&self) -> usize {
            0
        }
    }

    /// Returns `CoreError::Unsupported` when compiled without macOS/iOS `feature = "metal"`.
    pub fn gpu_matmul_f32(
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> CoreResult<Vec<f32>> {
        let _ = (a, b, m, k, n);
        Err(CoreError::Unsupported(
            "Metal GPU matmul requires macOS/iOS with feature = \"metal\"",
        ))
    }

    /// Returns `CoreError::Unsupported` when compiled without macOS/iOS `feature = "metal"`.
    pub fn gpu_rmsnorm_f32(
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
    ) -> CoreResult<Vec<f32>> {
        let _ = (x, weight, eps, hidden);
        Err(CoreError::Unsupported(
            "Metal GPU rmsnorm requires macOS/iOS with feature = \"metal\"",
        ))
    }

    /// Returns `CoreError::Unsupported` when compiled without macOS/iOS `feature = "metal"`.
    pub fn gpu_gemv_q4_0(x: &[f32], q4_blocks: &[u8], k: usize, n: usize) -> CoreResult<Vec<f32>> {
        let _ = (x, q4_blocks, k, n);
        Err(CoreError::Unsupported(
            "Metal GPU Q4_0 GEMV requires macOS/iOS with feature = \"metal\"",
        ))
    }

    /// Returns `CoreError::Unsupported` when compiled without macOS/iOS `feature = "metal"`.
    pub fn benchmark_gpu_gemv_q4_0_gbps(
        x: &[f32],
        q4_blocks: &[u8],
        k: usize,
        n: usize,
        iters: usize,
    ) -> CoreResult<(Vec<f32>, f64)> {
        let _ = (x, q4_blocks, k, n, iters);
        Err(CoreError::Unsupported(
            "Metal GPU Q4_0 benchmark requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

pub use imp::{
    MetalGpuExecutor, benchmark_gpu_gemv_q4_0_gbps, gpu_gemv_q4_0, gpu_matmul_f32, gpu_rmsnorm_f32,
};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn f32_f16_roundtrip_and_transpose_helpers_are_exact() {
        for val in [0.0_f32, -0.0, 1.0, -2.0, 0.5, 0.03125, -1.375, 65504.0] {
            let bits = f32_to_f16_bits(val);
            let back = f16_bits_to_f32(bits);
            assert_eq!(back.to_bits(), val.to_bits());
        }
        let mat = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [K=2, N=3]
        let nk = transpose_f32_kn_to_f16_nk(&mat, 2, 3);
        let decoded: Vec<f32> = nk.into_iter().map(f16_bits_to_f32).collect();
        assert_eq!(decoded, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_ne!(fingerprint_f32_slice(&mat), fingerprint_f32_slice(&decoded));
    }
}
