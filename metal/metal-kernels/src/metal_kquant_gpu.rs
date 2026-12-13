//! Native Apple Silicon Metal GPU compute kernels for GGML K-Quant & Q8_0 GEMV and
//! zero-dequant `Q5_K` sparse Top-K MoE GEMV:
//! - `tv_msl_gemv_q8_0_simd`: 34 B / 32 weights (`half d` + 32 `int8_t qs`)
//! - `tv_msl_gemv_q4_k_simd`: 144 B / 256 weights (`block_q4_K`)
//! - `tv_msl_gemv_q5_k_simd`: 176 B / 256 weights (`block_q5_K`)
//! - `tv_msl_gemv_q6_k_simd`: 210 B / 256 weights (`block_q6_K`)
//! - `tv_msl_moe_top_k_gemv_q5_k`: sparse Top-K MoE GEMV over `[num_experts, out_dim, blocks * 176]`
//!
//! When compiled without macOS/iOS `feature = "metal"`, all entry points compile with zero
//! Apple SDK dependencies and deterministically return `CoreError::Unsupported`.

use tensvode_core_error::CoreResult;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
use tensvode_core_error::CoreError;

/// GGML `Q8_0` block element count.
pub const Q8_0_BLOCK_ELEMS: usize = 32;
/// GGML `Q8_0` block byte size (`half d` + 32 `int8_t qs`).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// GGML K-Quant super-block element count (`Q4_K`, `Q5_K`, `Q6_K`).
pub const QK_K_BLOCK_ELEMS: usize = 256;
/// GGML `Q4_K` super-block byte size (`half d`, `half dmin`, `uint8_t scales[12]`, `uint8_t qs[128]`).
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// GGML `Q5_K` super-block byte size (`half d`, `half dmin`, `uint8_t scales[12]`, `uint8_t qh[32]`, `uint8_t qs[128]`).
pub const Q5_K_BLOCK_BYTES: usize = 176;
/// GGML `Q6_K` super-block byte size (`uint8_t ql[128]`, `uint8_t qh[64]`, `int8_t scales[16]`, `half d`).
pub const Q6_K_BLOCK_BYTES: usize = 210;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
pub(crate) mod imp {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use crate::metal_gpu_exec::fingerprint_u8_slice;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
        read_shared_output_buffer,
    };

    use super::{
        Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
        QK_K_BLOCK_ELEMS,
    };

    const MAX_RESIDENT_SLAB_ENTRIES: usize = 1024;

    const MSL_KQUANT_GPU_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct KQuantGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint _pad;
};

struct MoeQ5KGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
};

inline float read_f16_le(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

inline void get_scale_min_k4(uint j, device const uchar* scales, thread uchar& sc, thread uchar& m) {
    if (j < 4u) {
        sc = scales[j] & 63u;
        m  = scales[j + 4u] & 63u;
    } else {
        sc = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6u) << 4u);
        m  = (scales[j + 4u] >> 4u)   | ((scales[j]      >> 6u) << 4u);
    }
}

// 1) Q8_0 SIMD-group GEMV: 34 bytes per 32 weights (half d + 32 int8_t qs).
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_msl_gemv_q8_0_simd(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KQuantGemvParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_off = ulong(col) * ulong(blocks) * 34ul;
    float acc = 0.0f;

    for (uint b = lane; b < blocks; b += 32u) {
        device const uchar* blk = W + row_off + ulong(b) * 34ul;
        float d = read_f16_le(blk);
        uint k_base = b * 32u;
        float sub = 0.0f;
        if (k_base + 32u <= params.in_dim) {
            device const float* xb = X + k_base;
            for (uint j = 0u; j < 32u; ++j) {
                float q = float(as_type<char>(blk[2u + j]));
                sub = fma(q, xb[j], sub);
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                uint idx = k_base + j;
                if (idx < params.in_dim) {
                    float q = float(as_type<char>(blk[2u + j]));
                    sub = fma(q, X[idx], sub);
                }
            }
        }
        acc = fma(d, sub, acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        Out[col] = sum;
    }
}

// 2) Q4_K SIMD-group GEMV: 144 bytes per 256 weights.
// All 32 lanes cooperate on every super-block for coalesced loads and 100% lane utilization.
kernel void tv_msl_gemv_q4_k_simd(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KQuantGemvParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_off = ulong(col) * ulong(blocks) * 144ul;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = W + row_off + ulong(b) * 144ul;
        float d = read_f16_le(blk);
        float dmin = read_f16_le(blk + 2u);
        device const uchar* scales = blk + 4u;
        device const uchar* qs = blk + 16u;
        uint k_base = b * 256u;

        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(chunk * 2u, scales, sc0, m0);
            get_scale_min_k4(chunk * 2u + 1u, scales, sc1, m1);
            float d1 = d * float(sc0);
            float min1 = dmin * float(m0);
            float d2 = d * float(sc1);
            float min2 = dmin * float(m1);

            uchar q = qs[chunk * 32u + lane];
            uint idx_lo = k_base + chunk * 64u + lane;
            uint idx_hi = idx_lo + 32u;

            if (idx_lo < params.in_dim) {
                float w_lo = fma(d1, float(q & 0x0Fu), -min1);
                acc = fma(w_lo, X[idx_lo], acc);
            }
            if (idx_hi < params.in_dim) {
                float w_hi = fma(d2, float(q >> 4u), -min2);
                acc = fma(w_hi, X[idx_hi], acc);
            }
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        Out[col] = sum;
    }
}

inline float q5_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        float d = read_f16_le(blk);
        float dmin = read_f16_le(blk + 2u);
        device const uchar* scales = blk + 4u;
        uchar qh_byte = blk[16u + lane];
        device const uchar* qs = blk + 48u;
        uint k_base = b * 256u;

        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uchar sc0, m0, sc1, m1;
            get_scale_min_k4(chunk * 2u, scales, sc0, m0);
            get_scale_min_k4(chunk * 2u + 1u, scales, sc1, m1);
            float d1 = d * float(sc0), min1 = dmin * float(m0);
            float d2 = d * float(sc1), min2 = dmin * float(m1);

            uchar q = qs[chunk * 32u + lane];
            uint u1 = 1u << (chunk * 2u);
            uint u2 = u1 << 1u;
            float q_lo = float((q & 0x0Fu) + (((qh_byte & u1) != 0u) ? 16u : 0u));
            float q_hi = float((q >> 4u)   + (((qh_byte & u2) != 0u) ? 16u : 0u));

            uint idx_lo = k_base + chunk * 64u + lane;
            uint idx_hi = idx_lo + 32u;
            if (idx_lo < in_dim) {
                acc = fma(fma(d1, q_lo, -min1), X[idx_lo], acc);
            }
            if (idx_hi < in_dim) {
                acc = fma(fma(d2, q_hi, -min2), X[idx_hi], acc);
            }
        }
    }
    return simd_sum(acc);
}

// 3) Q5_K SIMD-group GEMV: 176 bytes per 256 weights.
kernel void tv_msl_gemv_q5_k_simd(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KQuantGemvParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }
    ulong row_off = ulong(col) * ulong(params.blocks_per_row) * 176ul;
    float sum = q5_k_row_dot(X, W + row_off, params.blocks_per_row, params.in_dim, lane);
    if (lane == 0u) {
        Out[col] = sum;
    }
}

// 4) Q6_K SIMD-group GEMV: 210 bytes per 256 weights.
// Layout: ql[128], qh[64], int8_t scales[16], half d.
kernel void tv_msl_gemv_q6_k_simd(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant KQuantGemvParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_off = ulong(col) * ulong(blocks) * 210ul;
    uint is = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = W + row_off + ulong(b) * 210ul;
        device const uchar* ql_all = blk;
        device const uchar* qh_all = blk + 128u;
        device const uchar* sc_all = blk + 192u;
        float d = read_f16_le(blk + 208u);
        uint k_base = b * 256u;

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            device const uchar* ql = ql_all + half_idx * 64u;
            device const uchar* qh = qh_all + half_idx * 32u;
            device const uchar* sc = sc_all + half_idx * 8u;
            uint h_base = k_base + half_idx * 128u;

            uchar ql_lo = ql[lane];
            uchar ql_hi = ql[lane + 32u];
            uchar qh_b = qh[lane];

            int q1 = int((ql_lo & 0x0Fu) | (((qh_b >> 0u) & 3u) << 4u)) - 32;
            int q2 = int((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32;
            int q3 = int((ql_lo >> 4u)   | (((qh_b >> 4u) & 3u) << 4u)) - 32;
            int q4 = int((ql_hi >> 4u)   | (((qh_b >> 6u) & 3u) << 4u)) - 32;

            float s0 = float(as_type<char>(sc[is + 0u]));
            float s2 = float(as_type<char>(sc[is + 2u]));
            float s4 = float(as_type<char>(sc[is + 4u]));
            float s6 = float(as_type<char>(sc[is + 6u]));

            uint i0 = h_base + lane;
            uint i1 = i0 + 32u;
            uint i2 = i0 + 64u;
            uint i3 = i0 + 96u;

            float sub = 0.0f;
            if (i0 < params.in_dim) {
                sub = fma(s0 * float(q1), X[i0], sub);
            }
            if (i1 < params.in_dim) {
                sub = fma(s2 * float(q2), X[i1], sub);
            }
            if (i2 < params.in_dim) {
                sub = fma(s4 * float(q3), X[i2], sub);
            }
            if (i3 < params.in_dim) {
                sub = fma(s6 * float(q4), X[i3], sub);
            }
            acc = fma(d, sub, acc);
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        Out[col] = sum;
    }
}

// 5) Sparse Top-K MoE Q5_K GEMV directly over a contiguous [num_experts, out_dim, blocks * 176] slab.
kernel void tv_msl_moe_top_k_gemv_q5_k(
    device const float* X [[buffer(0)]],
    device const uchar* Q5KSlab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertWeights [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant MoeQ5KGemvParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_bytes = ulong(blocks) * 176ul;
    ulong expert_bytes = ulong(params.out_dim) * row_bytes;
    float total = 0.0f;

    for (uint e = 0u; e < params.top_k; ++e) {
        uint eid = ExpertIds[e];
        float weight = ExpertWeights[e];
        ulong row_off = ulong(eid) * expert_bytes + ulong(col) * row_bytes;
        float expert_dot = q5_k_row_dot(X, Q5KSlab + row_off, blocks, params.in_dim, lane);
        if (lane == 0u) {
            total = fma(weight, expert_dot, total);
        }
    }

    if (lane == 0u) {
        Out[col] = total;
    }
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KQuantGemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MoeQ5KGemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
    }

    type SlabCacheKey = (usize, usize, u64);

    struct CachedSlabEntry {
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        last_used: u64,
    }

    struct BoundedSlabCache {
        entries: HashMap<SlabCacheKey, CachedSlabEntry>,
        tick: u64,
        max_entries: usize,
    }

    impl BoundedSlabCache {
        fn new(max_entries: usize) -> Self {
            Self {
                entries: HashMap::new(),
                tick: 0,
                max_entries,
            }
        }

        fn get(&mut self, key: SlabCacheKey) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
            self.tick = self.tick.wrapping_add(1);
            let tick = self.tick;
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.last_used = tick;
                return Some(entry.buffer.clone());
            }
            None
        }

        fn insert(&mut self, key: SlabCacheKey, buffer: Retained<ProtocolObject<dyn MTLBuffer>>) {
            if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
                if let Some((&evict_key, _)) =
                    self.entries.iter().min_by_key(|(_, entry)| entry.last_used)
                {
                    self.entries.remove(&evict_key);
                }
            }
            self.tick = self.tick.wrapping_add(1);
            self.entries.insert(
                key,
                CachedSlabEntry {
                    buffer,
                    last_used: self.tick,
                },
            );
        }
    }

    struct KQuantGpuExecutor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        q8_0_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q4_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q5_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q6_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_q5_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        slab_cache: Mutex<BoundedSlabCache>,
    }

    // SAFETY: Apple Metal `MTLDevice`, `MTLCommandQueue`, `MTLBuffer`, and
    // `MTLComputePipelineState` are thread-safe. Mutable slab cache state is guarded by `Mutex`.
    unsafe impl Send for KQuantGpuExecutor {}
    // SAFETY: See `Send` justification above; all mutable state is synchronized via `Mutex`.
    unsafe impl Sync for KQuantGpuExecutor {}

    static GLOBAL_KQUANT_EXECUTOR: OnceLock<Result<KQuantGpuExecutor, CoreError>> = OnceLock::new();

    fn create_shared_u32_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[u32],
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let byte_len = core::mem::size_of_val(data);
        if byte_len == 0 {
            return alloc_shared_buffer(device, 4);
        }
        let Some(ptr) = NonNull::new(data.as_ptr().cast_mut().cast::<c_void>()) else {
            return Err(CoreError::InvalidLayout(
                "null pointer encountered for Metal u32 input slice",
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
            "Metal failed to allocate shared u32 input buffer",
        ))
    }

    impl KQuantGpuExecutor {
        fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_KQUANT_GPU_SOURCE)?;
            let q8_0_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_q8_0_simd")?;
            let q4_k_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_q4_k_simd")?;
            let q5_k_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_q5_k_simd")?;
            let q6_k_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_q6_k_simd")?;
            let moe_q5_k_pso = pipeline_from_library(&device, &lib, "tv_msl_moe_top_k_gemv_q5_k")?;

            Ok(Self {
                device,
                queue,
                q8_0_pso,
                q4_k_pso,
                q5_k_pso,
                q6_k_pso,
                moe_q5_k_pso,
                slab_cache: Mutex::new(BoundedSlabCache::new(MAX_RESIDENT_SLAB_ENTRIES)),
            })
        }

        fn global() -> CoreResult<&'static Self> {
            match GLOBAL_KQUANT_EXECUTOR.get_or_init(Self::new) {
                Ok(exec) => Ok(exec),
                Err(err) => Err(err.clone()),
            }
        }

        fn get_or_upload_slab(
            &self,
            slab: &[u8],
        ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
            let key = (
                slab.as_ptr() as usize,
                slab.len(),
                fingerprint_u8_slice(slab),
            );
            if let Ok(mut cache) = self.slab_cache.lock() {
                if let Some(buf) = cache.get(key) {
                    return Ok(buf);
                }
            }
            let buf = create_shared_u8_buffer(&self.device, slab)?;
            if let Ok(mut cache) = self.slab_cache.lock() {
                cache.insert(key, buf.clone());
            }
            Ok(buf)
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_gemv(
            &self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            x: &[f32],
            weight_bytes: &[u8],
            in_dim: usize,
            out_dim: usize,
            block_elems: usize,
            block_bytes: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 {
                return Err(CoreError::InvalidLayout(
                    "K-Quant GPU GEMV dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim {
                return Err(CoreError::InvalidLayout(
                    "K-Quant GPU GEMV input vector length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(block_elems);
            let expected_bytes = out_dim
                .checked_mul(blocks_per_row)
                .and_then(|v| v.checked_mul(block_bytes))
                .ok_or(CoreError::InvalidLayout(
                    "K-Quant GPU GEMV weight byte size overflow",
                ))?;
            if weight_bytes.len() != expected_bytes {
                return Err(CoreError::InvalidLayout(
                    "K-Quant GPU GEMV weight buffer length mismatch",
                ));
            }

            let in_dim_u32 = u32::try_from(in_dim)
                .map_err(|_| CoreError::InvalidLayout("in_dim exceeds u32::MAX"))?;
            let out_dim_u32 = u32::try_from(out_dim)
                .map_err(|_| CoreError::InvalidLayout("out_dim exceeds u32::MAX"))?;
            let blocks_u32 = u32::try_from(blocks_per_row)
                .map_err(|_| CoreError::InvalidLayout("blocks_per_row exceeds u32::MAX"))?;

            let buf_x = create_shared_f32_buffer(&self.device, x)?;
            let buf_w = self.get_or_upload_slab(weight_bytes)?;
            let out_bytes = out_dim
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CoreError::InvalidLayout("GEMV output byte size overflow"))?;
            let buf_out = alloc_shared_buffer(&self.device, out_bytes)?;

            let params = KQuantGemvParams {
                in_dim: in_dim_u32,
                out_dim: out_dim_u32,
                blocks_per_row: blocks_u32,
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

            let threadgroups = MtlSize {
                width: out_dim.div_ceil(4),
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
            // All buffers and pipeline state remain alive past `waitUntilCompleted()`.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_w, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_out, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<KQuantGemvParams>(),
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

            read_shared_output_buffer(&buf_out, out_dim)
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn moe_top_k_gemv_q5_k(
            &self,
            x: &[f32],
            q5k_expert_slab: &[u8],
            num_experts: usize,
            expert_ids: &[u32],
            expert_weights: &[f32],
            in_dim: usize,
            out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 || num_experts == 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim || expert_ids.len() != expert_weights.len() {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k input length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let expected_slab_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(Q5_K_BLOCK_BYTES))
                .ok_or(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k slab byte size overflow",
                ))?;
            if q5k_expert_slab.len() != expected_slab_bytes {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k Q5_K slab length mismatch",
                ));
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(CoreError::InvalidLayout(
                        "gpu_moe_top_k_gemv_q5_k expert_id out of range",
                    ));
                }
            }
            if expert_ids.is_empty() {
                return Ok(vec![0.0_f32; out_dim]);
            }

            let buf_slab = self.get_or_upload_slab(q5k_expert_slab)?;
            self.moe_top_k_gemv_q5_k_on_buffer(
                x,
                &buf_slab,
                q5k_expert_slab.len(),
                num_experts,
                expert_ids,
                expert_weights,
                in_dim,
                out_dim,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn moe_top_k_gemv_q5_k_on_buffer(
            &self,
            x: &[f32],
            buf_slab: &ProtocolObject<dyn MTLBuffer>,
            slab_byte_len: usize,
            num_experts: usize,
            expert_ids: &[u32],
            expert_weights: &[f32],
            in_dim: usize,
            out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 || num_experts == 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim || expert_ids.len() != expert_weights.len() {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k input length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let expected_slab_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(Q5_K_BLOCK_BYTES))
                .ok_or(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k slab byte size overflow",
                ))?;
            if slab_byte_len < expected_slab_bytes {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q5_k Q5_K slab length mismatch",
                ));
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(CoreError::InvalidLayout(
                        "gpu_moe_top_k_gemv_q5_k expert_id out of range",
                    ));
                }
            }
            if expert_ids.is_empty() {
                return Ok(vec![0.0_f32; out_dim]);
            }

            let in_dim_u32 = u32::try_from(in_dim)
                .map_err(|_| CoreError::InvalidLayout("in_dim exceeds u32::MAX"))?;
            let out_dim_u32 = u32::try_from(out_dim)
                .map_err(|_| CoreError::InvalidLayout("out_dim exceeds u32::MAX"))?;
            let blocks_u32 = u32::try_from(blocks_per_row)
                .map_err(|_| CoreError::InvalidLayout("blocks_per_row exceeds u32::MAX"))?;
            let top_k_u32 = u32::try_from(expert_ids.len())
                .map_err(|_| CoreError::InvalidLayout("top_k exceeds u32::MAX"))?;

            let buf_x = create_shared_f32_buffer(&self.device, x)?;
            let buf_ids = create_shared_u32_buffer(&self.device, expert_ids)?;
            let buf_weights = create_shared_f32_buffer(&self.device, expert_weights)?;
            let out_bytes = out_dim
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CoreError::InvalidLayout("MoE output byte size overflow"))?;
            let buf_out = alloc_shared_buffer(&self.device, out_bytes)?;

            let params = MoeQ5KGemvParams {
                in_dim: in_dim_u32,
                out_dim: out_dim_u32,
                blocks_per_row: blocks_u32,
                top_k: top_k_u32,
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

            let threadgroups = MtlSize {
                width: out_dim.div_ceil(4),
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
            // All buffers and pipeline state remain alive past `waitUntilCompleted()`.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.moe_q5_k_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: buf_slab, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_ids, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBuffer: &*buf_weights,
                    offset: 0_usize,
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_out, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<MoeQ5KGemvParams>(),
                    atIndex: 5_usize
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

            read_shared_output_buffer(&buf_out, out_dim)
        }
    }

    #[derive(Clone, Copy)]
    pub(super) enum KQuantKind {
        Q8_0,
        Q4K,
        Q5K,
        Q6K,
    }

    pub(super) fn exec_gemv(
        kind: KQuantKind,
        x: &[f32],
        weight_bytes: &[u8],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let exec = KQuantGpuExecutor::global()?;
        let (pso, block_elems, block_bytes) = match kind {
            KQuantKind::Q8_0 => (&exec.q8_0_pso, Q8_0_BLOCK_ELEMS, Q8_0_BLOCK_BYTES),
            KQuantKind::Q4K => (&exec.q4_k_pso, QK_K_BLOCK_ELEMS, Q4_K_BLOCK_BYTES),
            KQuantKind::Q5K => (&exec.q5_k_pso, QK_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES),
            KQuantKind::Q6K => (&exec.q6_k_pso, QK_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES),
        };
        exec.dispatch_gemv(
            pso,
            x,
            weight_bytes,
            in_dim,
            out_dim,
            block_elems,
            block_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_moe_top_k_gemv_q5_k_on_buffer(
        x: &[f32],
        slab: &crate::metal_iq4_gpu::imp::SharedMetalSlabBuffer,
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        KQuantGpuExecutor::global()?.moe_top_k_gemv_q5_k_on_buffer(
            x,
            slab.as_mtl_buffer(),
            slab.byte_len(),
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_moe_top_k_gemv_q5_k(
        x: &[f32],
        q5k_expert_slab: &[u8],
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        KQuantGpuExecutor::global()?.moe_top_k_gemv_q5_k(
            x,
            q5k_expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        )
    }
}

/// Executes GGML `Q8_0` (34 B / 32 weights) SIMD-group GEMV on Apple Silicon GPU.
pub fn gpu_gemv_q8_0(
    x: &[f32],
    q8_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_gemv(imp::KQuantKind::Q8_0, x, q8_bytes, in_dim, out_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (x, q8_bytes, in_dim, out_dim);
        Err(CoreError::Unsupported(
            "gpu_gemv_q8_0 requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes GGML `Q4_K` (144 B / 256 weights) SIMD-group GEMV on Apple Silicon GPU.
pub fn gpu_gemv_q4_k(
    x: &[f32],
    q4k_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_gemv(imp::KQuantKind::Q4K, x, q4k_bytes, in_dim, out_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (x, q4k_bytes, in_dim, out_dim);
        Err(CoreError::Unsupported(
            "gpu_gemv_q4_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes GGML `Q5_K` (176 B / 256 weights) SIMD-group GEMV on Apple Silicon GPU.
pub fn gpu_gemv_q5_k(
    x: &[f32],
    q5k_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_gemv(imp::KQuantKind::Q5K, x, q5k_bytes, in_dim, out_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (x, q5k_bytes, in_dim, out_dim);
        Err(CoreError::Unsupported(
            "gpu_gemv_q5_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes GGML `Q6_K` (210 B / 256 weights) SIMD-group GEMV on Apple Silicon GPU.
pub fn gpu_gemv_q6_k(
    x: &[f32],
    q6k_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_gemv(imp::KQuantKind::Q6K, x, q6k_bytes, in_dim, out_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (x, q6k_bytes, in_dim, out_dim);
        Err(CoreError::Unsupported(
            "gpu_gemv_q6_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes sparse Top-K MoE GEMV on Apple Silicon GPU directly over a contiguous
/// `[num_experts, out_dim, num_blocks * 176]` GGML `Q5_K` expert slab without host dequantization.
#[allow(clippy::too_many_arguments)]
pub fn gpu_moe_top_k_gemv_q5_k(
    x: &[f32],
    q5k_expert_slab: &[u8],
    num_experts: usize,
    expert_ids: &[u32],
    expert_weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_moe_top_k_gemv_q5_k(
            x,
            q5k_expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        )
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (
            x,
            q5k_expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_moe_top_k_gemv_q5_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}
