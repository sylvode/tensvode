//! Native Apple Silicon Metal 2.4/3.0 GPU compute kernels (Apple7/Apple8 M1/M2 compatible,
//! zero `bfloat` or Apple9-only instructions) for GGML 2-bit and 3-bit K-Quant (`Q2_K` and
//! `Q3_K`) SIMD-group GEMV and sparse Top-K MoE GEMV:
//! - `tv_msl_gemv_q2_k_simd`: 84 B / 256 weights (`block_q2_K`)
//! - `tv_msl_gemv_q3_k_simd`: 110 B / 256 weights (`block_q3_K`)
//! - `tv_msl_moe_top_k_gemv_q2_k`: sparse Top-K MoE GEMV over `[num_experts, out_dim, blocks * 84]`
//! - `tv_msl_moe_top_k_gemv_q3_k`: sparse Top-K MoE GEMV over `[num_experts, out_dim, blocks * 110]`
//!
//! When compiled without macOS/iOS `feature = "metal"`, all entry points compile with zero
//! Apple SDK dependencies and deterministically return `CoreError::Unsupported`.

use tensvode_core_error::CoreResult;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
use tensvode_core_error::CoreError;

/// GGML K-Quant super-block element count (`Q2_K`, `Q3_K`).
pub const QK_K_BLOCK_ELEMS: usize = 256;
/// GGML `Q2_K` super-block byte size (`uint8_t scales[16]`, `uint8_t qs[64]`, `half d`, `half dmin`).
pub const Q2_K_BLOCK_BYTES: usize = 84;
/// GGML `Q3_K` super-block byte size (`uint8_t hmask[32]`, `uint8_t qs[64]`, `uint8_t scales[12]`, `half d`).
pub const Q3_K_BLOCK_BYTES: usize = 110;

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

    use super::{Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES, QK_K_BLOCK_ELEMS};

    const MAX_RESIDENT_SLAB_ENTRIES: usize = 1024;

    const MSL_Q2K_Q3K_GPU_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q23KGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint _pad;
};

struct MoeQ23KGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
};

inline float read_f16_le(device const uchar* p) {
    ushort bits = ushort(p[0u]) | (ushort(p[1u]) << 8u);
    return float(as_type<half>(bits));
}

inline uint read_u32_le(device const uchar* p) {
    return uint(p[0u])
        | (uint(p[1u]) << 8u)
        | (uint(p[2u]) << 16u)
        | (uint(p[3u]) << 24u);
}

// Q2_K row dot product: 84 bytes per 256 weights.
// Layout: uint8_t scales[16] (0..16), uint8_t qs[64] (16..80), half d (80..82), half dmin (82..84).
inline float q2_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint sub = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 84ul;
        device const uchar* scales = blk;
        device const uchar* qs = blk + 16u;
        float d = read_f16_le(blk + 80u);
        float dmin = read_f16_le(blk + 82u);
        uint k_base = b * 256u;

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uchar q_byte = qs[half_idx * 32u + lane];
            uint h_base = k_base + half_idx * 128u;
            for (uint j = 0u; j < 4u; ++j) {
                uchar sc = scales[half_idx * 8u + j * 2u + sub];
                float dl = d * float(sc & 0x0Fu);
                float ml = dmin * float(sc >> 4u);
                uint q_val = (uint(q_byte) >> (j * 2u)) & 0x03u;
                uint idx = h_base + j * 32u + lane;
                if (idx < in_dim) {
                    acc = fma(fma(dl, float(q_val), -ml), X[idx], acc);
                }
            }
        }
    }
    return simd_sum(acc);
}

// Q3_K row dot product: 110 bytes per 256 weights.
// Layout: uint8_t hmask[32] (0..32), uint8_t qs[64] (32..96), uint8_t scales[12] (96..108), half d (108..110).
inline float q3_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    const uint kmask1 = 0x03030303u;
    const uint kmask2 = 0x0F0F0F0Fu;
    uint sub = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 110ul;
        uchar hm_byte = blk[lane];
        device const uchar* qs = blk + 32u;
        device const uchar* sc_raw = blk + 96u;
        float d_all = read_f16_le(blk + 108u);

        uint aux0_raw = read_u32_le(sc_raw);
        uint aux1_raw = read_u32_le(sc_raw + 4u);
        uint tmp = read_u32_le(sc_raw + 8u);

        uint aux[4];
        aux[0] = (aux0_raw & kmask2) | ((tmp & kmask1) << 4u);
        aux[1] = (aux1_raw & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
        aux[2] = ((aux0_raw >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
        aux[3] = ((aux1_raw >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

        uint k_base = b * 256u;
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uchar q_byte = qs[half_idx * 32u + lane];
            uint h_base = k_base + half_idx * 128u;
            for (uint j = 0u; j < 4u; ++j) {
                uint is = half_idx * 8u + j * 2u + sub;
                uint sc_u = (aux[is >> 2u] >> ((is & 3u) * 8u)) & 0xFFu;
                float dl = d_all * float(int(sc_u) - 32);
                uint m = 1u << (half_idx * 4u + j);
                int q_val = int((uint(q_byte) >> (j * 2u)) & 0x03u)
                    - (((hm_byte & m) != 0u) ? 0 : 4);
                uint idx = h_base + j * 32u + lane;
                if (idx < in_dim) {
                    acc = fma(dl * float(q_val), X[idx], acc);
                }
            }
        }
    }
    return simd_sum(acc);
}

// 1) Q2_K SIMD-group GEMV: 84 bytes per 256 weights.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_msl_gemv_q2_k_simd(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q23KGemvParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }
    ulong row_off = ulong(col) * ulong(params.blocks_per_row) * 84ul;
    float sum = q2_k_row_dot(X, W + row_off, params.blocks_per_row, params.in_dim, lane);
    if (lane == 0u) {
        Out[col] = sum;
    }
}

// 2) Q3_K SIMD-group GEMV: 110 bytes per 256 weights.
kernel void tv_msl_gemv_q3_k_simd(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q23KGemvParams& params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }
    ulong row_off = ulong(col) * ulong(params.blocks_per_row) * 110ul;
    float sum = q3_k_row_dot(X, W + row_off, params.blocks_per_row, params.in_dim, lane);
    if (lane == 0u) {
        Out[col] = sum;
    }
}

// 3) Sparse Top-K MoE Q2_K GEMV over a contiguous [num_experts, out_dim, blocks * 84] slab.
kernel void tv_msl_moe_top_k_gemv_q2_k(
    device const float* X [[buffer(0)]],
    device const uchar* Q2KSlab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertWeights [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant MoeQ23KGemvParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_bytes = ulong(blocks) * 84ul;
    ulong expert_bytes = ulong(params.out_dim) * row_bytes;
    float total = 0.0f;

    for (uint e = 0u; e < params.top_k; ++e) {
        uint eid = ExpertIds[e];
        float weight = ExpertWeights[e];
        ulong row_off = ulong(eid) * expert_bytes + ulong(col) * row_bytes;
        float expert_dot = q2_k_row_dot(X, Q2KSlab + row_off, blocks, params.in_dim, lane);
        if (lane == 0u) {
            total = fma(weight, expert_dot, total);
        }
    }

    if (lane == 0u) {
        Out[col] = total;
    }
}

// 4) Sparse Top-K MoE Q3_K GEMV over a contiguous [num_experts, out_dim, blocks * 110] slab.
kernel void tv_msl_moe_top_k_gemv_q3_k(
    device const float* X [[buffer(0)]],
    device const uchar* Q3KSlab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertWeights [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant MoeQ23KGemvParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_bytes = ulong(blocks) * 110ul;
    ulong expert_bytes = ulong(params.out_dim) * row_bytes;
    float total = 0.0f;

    for (uint e = 0u; e < params.top_k; ++e) {
        uint eid = ExpertIds[e];
        float weight = ExpertWeights[e];
        ulong row_off = ulong(eid) * expert_bytes + ulong(col) * row_bytes;
        float expert_dot = q3_k_row_dot(X, Q3KSlab + row_off, blocks, params.in_dim, lane);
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
    struct Q23KGemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MoeQ23KGemvParams {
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

    struct Q23KGpuExecutor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        q2_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q3_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_q2_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_q3_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        slab_cache: Mutex<BoundedSlabCache>,
    }

    // SAFETY: Apple Metal `MTLDevice`, `MTLCommandQueue`, `MTLBuffer`, and
    // `MTLComputePipelineState` are thread-safe. Mutable slab cache state is guarded by `Mutex`.
    unsafe impl Send for Q23KGpuExecutor {}
    // SAFETY: See `Send` justification above; all mutable state is synchronized via `Mutex`.
    unsafe impl Sync for Q23KGpuExecutor {}

    static GLOBAL_Q23K_EXECUTOR: OnceLock<Result<Q23KGpuExecutor, CoreError>> = OnceLock::new();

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

    impl Q23KGpuExecutor {
        fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_Q2K_Q3K_GPU_SOURCE)?;
            let q2_k_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_q2_k_simd")?;
            let q3_k_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_q3_k_simd")?;
            let moe_q2_k_pso = pipeline_from_library(&device, &lib, "tv_msl_moe_top_k_gemv_q2_k")?;
            let moe_q3_k_pso = pipeline_from_library(&device, &lib, "tv_msl_moe_top_k_gemv_q3_k")?;

            Ok(Self {
                device,
                queue,
                q2_k_pso,
                q3_k_pso,
                moe_q2_k_pso,
                moe_q3_k_pso,
                slab_cache: Mutex::new(BoundedSlabCache::new(MAX_RESIDENT_SLAB_ENTRIES)),
            })
        }

        fn global() -> CoreResult<&'static Self> {
            match GLOBAL_Q23K_EXECUTOR.get_or_init(Self::new) {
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
            block_bytes: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 {
                return Err(CoreError::InvalidLayout(
                    "Q2_K/Q3_K GPU GEMV dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim {
                return Err(CoreError::InvalidLayout(
                    "Q2_K/Q3_K GPU GEMV input vector length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let expected_bytes = out_dim
                .checked_mul(blocks_per_row)
                .and_then(|v| v.checked_mul(block_bytes))
                .ok_or(CoreError::InvalidLayout(
                    "Q2_K/Q3_K GPU GEMV weight byte size overflow",
                ))?;
            if weight_bytes.len() != expected_bytes {
                return Err(CoreError::InvalidLayout(
                    "Q2_K/Q3_K GPU GEMV weight buffer length mismatch",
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

            let params = Q23KGemvParams {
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
                    length: core::mem::size_of::<Q23KGemvParams>(),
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
        fn dispatch_moe_top_k_gemv(
            &self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            x: &[f32],
            expert_slab: &[u8],
            num_experts: usize,
            expert_ids: &[u32],
            expert_weights: &[f32],
            in_dim: usize,
            out_dim: usize,
            block_bytes: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 || num_experts == 0 {
                return Err(CoreError::InvalidLayout(
                    "Q2_K/Q3_K MoE GPU GEMV dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim || expert_ids.len() != expert_weights.len() {
                return Err(CoreError::InvalidLayout(
                    "Q2_K/Q3_K MoE GPU GEMV input length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let expected_slab_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(block_bytes))
                .ok_or(CoreError::InvalidLayout(
                    "Q2_K/Q3_K MoE GPU GEMV slab byte size overflow",
                ))?;
            if expert_slab.len() != expected_slab_bytes {
                return Err(CoreError::InvalidLayout(
                    "Q2_K/Q3_K MoE GPU GEMV slab length mismatch",
                ));
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(CoreError::InvalidLayout(
                        "Q2_K/Q3_K MoE GPU GEMV expert_id out of range",
                    ));
                }
            }
            if expert_ids.is_empty() {
                return Ok(vec![0.0_f32; out_dim]);
            }

            let buf_slab = self.get_or_upload_slab(expert_slab)?;
            self.dispatch_moe_top_k_gemv_on_buffer(
                pso,
                x,
                &buf_slab,
                expert_slab.len(),
                num_experts,
                expert_ids,
                expert_weights,
                in_dim,
                out_dim,
                block_bytes,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_moe_top_k_gemv_on_buffer(
            &self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            x: &[f32],
            buf_slab: &ProtocolObject<dyn MTLBuffer>,
            slab_byte_len: usize,
            num_experts: usize,
            expert_ids: &[u32],
            expert_weights: &[f32],
            in_dim: usize,
            out_dim: usize,
            block_bytes: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 || num_experts == 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q23k dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim || expert_ids.len() != expert_weights.len() {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q23k input length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let expected_slab_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(block_bytes))
                .ok_or(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q23k slab byte size overflow",
                ))?;
            if slab_byte_len < expected_slab_bytes {
                return Err(CoreError::InvalidLayout(
                    "gpu_moe_top_k_gemv_q23k slab length mismatch",
                ));
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(CoreError::InvalidLayout(
                        "gpu_moe_top_k_gemv_q23k expert_id out of range",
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

            let params = MoeQ23KGemvParams {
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
                let _: () = msg_send![&*encoder, setComputePipelineState: pso];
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
                    length: core::mem::size_of::<MoeQ23KGemvParams>(),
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
    pub(crate) enum Q23KKind {
        Q2K,
        Q3K,
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_moe_top_k_gemv_on_buffer(
        kind: Q23KKind,
        x: &[f32],
        slab: &crate::metal_iq4_gpu::imp::SharedMetalSlabBuffer,
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let exec = Q23KGpuExecutor::global()?;
        let (pso, block_bytes) = match kind {
            Q23KKind::Q2K => (&exec.moe_q2_k_pso, Q2_K_BLOCK_BYTES),
            Q23KKind::Q3K => (&exec.moe_q3_k_pso, Q3_K_BLOCK_BYTES),
        };
        exec.dispatch_moe_top_k_gemv_on_buffer(
            pso,
            x,
            slab.as_mtl_buffer(),
            slab.byte_len(),
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
            block_bytes,
        )
    }

    pub(super) fn exec_gemv(
        kind: Q23KKind,
        x: &[f32],
        weight_bytes: &[u8],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let exec = Q23KGpuExecutor::global()?;
        let (pso, block_bytes) = match kind {
            Q23KKind::Q2K => (&exec.q2_k_pso, Q2_K_BLOCK_BYTES),
            Q23KKind::Q3K => (&exec.q3_k_pso, Q3_K_BLOCK_BYTES),
        };
        exec.dispatch_gemv(pso, x, weight_bytes, in_dim, out_dim, block_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_moe_top_k_gemv(
        kind: Q23KKind,
        x: &[f32],
        expert_slab: &[u8],
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let exec = Q23KGpuExecutor::global()?;
        let (pso, block_bytes) = match kind {
            Q23KKind::Q2K => (&exec.moe_q2_k_pso, Q2_K_BLOCK_BYTES),
            Q23KKind::Q3K => (&exec.moe_q3_k_pso, Q3_K_BLOCK_BYTES),
        };
        exec.dispatch_moe_top_k_gemv(
            pso,
            x,
            expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
            block_bytes,
        )
    }
}

/// Executes GGML `Q2_K` (84 B / 256 weights) SIMD-group GEMV on Apple Silicon GPU.
pub fn gpu_gemv_q2_k(
    x: &[f32],
    q2k_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_gemv(imp::Q23KKind::Q2K, x, q2k_bytes, in_dim, out_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (x, q2k_bytes, in_dim, out_dim);
        Err(CoreError::Unsupported(
            "gpu_gemv_q2_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes GGML `Q3_K` (110 B / 256 weights) SIMD-group GEMV on Apple Silicon GPU.
pub fn gpu_gemv_q3_k(
    x: &[f32],
    q3k_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_gemv(imp::Q23KKind::Q3K, x, q3k_bytes, in_dim, out_dim)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (x, q3k_bytes, in_dim, out_dim);
        Err(CoreError::Unsupported(
            "gpu_gemv_q3_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes sparse Top-K MoE GEMV on Apple Silicon GPU directly over a contiguous
/// `[num_experts, out_dim, num_blocks * 84]` GGML `Q2_K` expert slab without host dequantization.
#[allow(clippy::too_many_arguments)]
pub fn gpu_moe_top_k_gemv_q2_k(
    x: &[f32],
    q2k_expert_slab: &[u8],
    num_experts: usize,
    expert_ids: &[u32],
    expert_weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_moe_top_k_gemv(
            imp::Q23KKind::Q2K,
            x,
            q2k_expert_slab,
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
            q2k_expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_moe_top_k_gemv_q2_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes sparse Top-K MoE GEMV on Apple Silicon GPU directly over a contiguous
/// `[num_experts, out_dim, num_blocks * 110]` GGML `Q3_K` expert slab without host dequantization.
#[allow(clippy::too_many_arguments)]
pub fn gpu_moe_top_k_gemv_q3_k(
    x: &[f32],
    q3k_expert_slab: &[u8],
    num_experts: usize,
    expert_ids: &[u32],
    expert_weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_moe_top_k_gemv(
            imp::Q23KKind::Q3K,
            x,
            q3k_expert_slab,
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
            q3k_expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_moe_top_k_gemv_q3_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    #[test]
    fn non_metal_stubs_return_unsupported() {
        let x = vec![0.0_f32; 256];
        let q2 = vec![0_u8; Q2_K_BLOCK_BYTES];
        let q3 = vec![0_u8; Q3_K_BLOCK_BYTES];
        assert!(matches!(
            gpu_gemv_q2_k(&x, &q2, 256, 1),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            gpu_gemv_q3_k(&x, &q3, 256, 1),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            gpu_moe_top_k_gemv_q2_k(&x, &q2, 1, &[0], &[1.0], 256, 1),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            gpu_moe_top_k_gemv_q3_k(&x, &q3, 1, &[0], &[1.0], 256, 1),
            Err(CoreError::Unsupported(_))
        ));
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    mod gpu_tests {
        use super::*;

        fn f16_bits_to_f64(bits: u16) -> f64 {
            let sign = u32::from(bits >> 15) << 31;
            let exp = u32::from((bits >> 10) & 0x1f);
            let mant = u32::from(bits & 0x03ff);
            let f32_bits = if exp == 0 {
                if mant == 0 {
                    sign
                } else {
                    let mut m = mant;
                    let mut e: i32 = -14;
                    while (m & 0x0400) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    m &= 0x03ff;
                    sign | (((e + 127) as u32) << 23) | (m << 13)
                }
            } else if exp == 31 {
                sign | (0xff_u32 << 23) | (mant << 13)
            } else {
                sign | ((exp + 112) << 23) | (mant << 13)
            };
            f64::from(f32::from_bits(f32_bits))
        }

        fn next_u32(state: &mut u64) -> u32 {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*state >> 32) as u32
        }

        fn random_f16_small_bits(state: &mut u64) -> u16 {
            // Finite positive/negative f16 values in roughly [-0.25, 0.25] (exponent 9..13).
            let r = next_u32(state);
            let sign = ((r >> 31) & 1) as u16;
            let exp = (9 + ((r >> 10) % 5)) as u16;
            let mant = (r & 0x03ff) as u16;
            (sign << 15) | (exp << 10) | mant
        }

        fn fill_q2_k_block(dst: &mut [u8], state: &mut u64) {
            for b in &mut dst[0..80] {
                *b = (next_u32(state) & 0xff) as u8;
            }
            let d = random_f16_small_bits(state);
            let dmin = random_f16_small_bits(state);
            dst[80..82].copy_from_slice(&d.to_le_bytes());
            dst[82..84].copy_from_slice(&dmin.to_le_bytes());
        }

        fn fill_q3_k_block(dst: &mut [u8], state: &mut u64) {
            for b in &mut dst[0..108] {
                *b = (next_u32(state) & 0xff) as u8;
            }
            let d = random_f16_small_bits(state);
            dst[108..110].copy_from_slice(&d.to_le_bytes());
        }

        fn ref_q2_k_row_dot_f64(x: &[f32], row: &[u8], in_dim: usize) -> f64 {
            let blocks = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let mut acc = 0.0_f64;
            for b in 0..blocks {
                let blk = &row[b * Q2_K_BLOCK_BYTES..(b + 1) * Q2_K_BLOCK_BYTES];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_bits_to_f64(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = f16_bits_to_f64(u16::from_le_bytes([blk[82], blk[83]]));
                let mut is = 0_usize;
                let mut k = b * QK_K_BLOCK_ELEMS;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = d * f64::from(sc0 & 0x0f);
                        let ml0 = dmin * f64::from(sc0 >> 4);
                        for &qb in &q[0..16] {
                            if k < in_dim {
                                let w = dl0 * f64::from((qb >> shift) & 0x03) - ml0;
                                acc += w * f64::from(x[k]);
                            }
                            k += 1;
                        }
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * f64::from(sc1 & 0x0f);
                        let ml1 = dmin * f64::from(sc1 >> 4);
                        for &qb in &q[16..32] {
                            if k < in_dim {
                                let w = dl1 * f64::from((qb >> shift) & 0x03) - ml1;
                                acc += w * f64::from(x[k]);
                            }
                            k += 1;
                        }
                    }
                }
            }
            acc
        }

        fn ref_q3_k_row_dot_f64(x: &[f32], row: &[u8], in_dim: usize) -> f64 {
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            let blocks = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let mut acc = 0.0_f64;
            for b in 0..blocks {
                let blk = &row[b * Q3_K_BLOCK_BYTES..(b + 1) * Q3_K_BLOCK_BYTES];
                let hm = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = f16_bits_to_f64(u16::from_le_bytes([blk[108], blk[109]]));

                let aux0_raw = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
                let aux1_raw = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
                let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
                let aux0 = (aux0_raw & KMASK2) | ((tmp & KMASK1) << 4);
                let aux1 = (aux1_raw & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
                let aux2 = ((aux0_raw >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
                let aux3 = ((aux1_raw >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
                let mut scales = [0_u8; 16];
                scales[0..4].copy_from_slice(&aux0.to_le_bytes());
                scales[4..8].copy_from_slice(&aux1.to_le_bytes());
                scales[8..12].copy_from_slice(&aux2.to_le_bytes());
                scales[12..16].copy_from_slice(&aux3.to_le_bytes());

                let mut is = 0_usize;
                let mut m = 1_u8;
                let mut k = b * QK_K_BLOCK_ELEMS;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for j in 0..4 {
                        let shift = j * 2;
                        let dl0 = d_all * f64::from(i32::from(scales[is]) - 32);
                        is += 1;
                        for l in 0..16 {
                            if k < in_dim {
                                let qv = i32::from((q[l] >> shift) & 0x03)
                                    - if (hm[l] & m) != 0 { 0 } else { 4 };
                                acc += (dl0 * f64::from(qv)) * f64::from(x[k]);
                            }
                            k += 1;
                        }
                        let dl1 = d_all * f64::from(i32::from(scales[is]) - 32);
                        is += 1;
                        for l in 0..16 {
                            if k < in_dim {
                                let qv = i32::from((q[l + 16] >> shift) & 0x03)
                                    - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                                acc += (dl1 * f64::from(qv)) * f64::from(x[k]);
                            }
                            k += 1;
                        }
                        m = m.wrapping_shl(1);
                    }
                }
            }
            acc
        }

        #[test]
        fn live_apple_gpu_q2_k_and_q3_k_gemv_and_moe_match_fp64_reference() {
            let in_dim = 512_usize;
            let out_dim = 128_usize;
            let num_experts = 16_usize;
            let blocks_per_row = in_dim / QK_K_BLOCK_ELEMS;
            let expert_ids: [u32; 4] = [2, 7, 11, 15];
            let expert_weights: [f32; 4] = [0.42, 0.28, 0.19, 0.11];

            let mut rng = 0x51A7_2026_CAFE_BEEF_u64;
            let x: Vec<f32> = (0..in_dim)
                .map(|_| ((next_u32(&mut rng) as f32) / (u32::MAX as f32)) * 2.0 - 1.0)
                .collect();

            // 1) Dense Q2_K GEMV
            let q2_row_bytes = blocks_per_row * Q2_K_BLOCK_BYTES;
            let mut q2_weights = vec![0_u8; out_dim * q2_row_bytes];
            for blk in q2_weights.chunks_exact_mut(Q2_K_BLOCK_BYTES) {
                fill_q2_k_block(blk, &mut rng);
            }
            let gpu_q2 = gpu_gemv_q2_k(&x, &q2_weights, in_dim, out_dim).unwrap();
            let mut max_err_q2 = 0.0_f64;
            for (row_idx, &got) in gpu_q2.iter().enumerate() {
                let row = &q2_weights[row_idx * q2_row_bytes..(row_idx + 1) * q2_row_bytes];
                let ref_val = ref_q2_k_row_dot_f64(&x, row, in_dim);
                max_err_q2 = max_err_q2.max((f64::from(got) - ref_val).abs());
            }
            assert!(
                max_err_q2 < 1e-3,
                "gpu_gemv_q2_k max_abs_err={max_err_q2} exceeds 1e-3"
            );

            // 2) Dense Q3_K GEMV
            let q3_row_bytes = blocks_per_row * Q3_K_BLOCK_BYTES;
            let mut q3_weights = vec![0_u8; out_dim * q3_row_bytes];
            for blk in q3_weights.chunks_exact_mut(Q3_K_BLOCK_BYTES) {
                fill_q3_k_block(blk, &mut rng);
            }
            let gpu_q3 = gpu_gemv_q3_k(&x, &q3_weights, in_dim, out_dim).unwrap();
            let mut max_err_q3 = 0.0_f64;
            for (row_idx, &got) in gpu_q3.iter().enumerate() {
                let row = &q3_weights[row_idx * q3_row_bytes..(row_idx + 1) * q3_row_bytes];
                let ref_val = ref_q3_k_row_dot_f64(&x, row, in_dim);
                max_err_q3 = max_err_q3.max((f64::from(got) - ref_val).abs());
            }
            assert!(
                max_err_q3 < 1e-3,
                "gpu_gemv_q3_k max_abs_err={max_err_q3} exceeds 1e-3"
            );

            // 3) 16-expert Top-4 MoE Q2_K GEMV
            let q2_expert_bytes = out_dim * q2_row_bytes;
            let mut q2_slab = vec![0_u8; num_experts * q2_expert_bytes];
            for blk in q2_slab.chunks_exact_mut(Q2_K_BLOCK_BYTES) {
                fill_q2_k_block(blk, &mut rng);
            }
            let gpu_moe_q2 = gpu_moe_top_k_gemv_q2_k(
                &x,
                &q2_slab,
                num_experts,
                &expert_ids,
                &expert_weights,
                in_dim,
                out_dim,
            )
            .unwrap();
            let mut max_err_moe_q2 = 0.0_f64;
            for (row_idx, &got) in gpu_moe_q2.iter().enumerate() {
                let mut ref_val = 0.0_f64;
                for (&eid, &ew) in expert_ids.iter().zip(expert_weights.iter()) {
                    let base = (eid as usize) * q2_expert_bytes + row_idx * q2_row_bytes;
                    let row = &q2_slab[base..base + q2_row_bytes];
                    ref_val += f64::from(ew) * ref_q2_k_row_dot_f64(&x, row, in_dim);
                }
                max_err_moe_q2 = max_err_moe_q2.max((f64::from(got) - ref_val).abs());
            }
            assert!(
                max_err_moe_q2 < 1e-3,
                "gpu_moe_top_k_gemv_q2_k max_abs_err={max_err_moe_q2} exceeds 1e-3"
            );

            // 4) 16-expert Top-4 MoE Q3_K GEMV
            let q3_expert_bytes = out_dim * q3_row_bytes;
            let mut q3_slab = vec![0_u8; num_experts * q3_expert_bytes];
            for blk in q3_slab.chunks_exact_mut(Q3_K_BLOCK_BYTES) {
                fill_q3_k_block(blk, &mut rng);
            }
            let gpu_moe_q3 = gpu_moe_top_k_gemv_q3_k(
                &x,
                &q3_slab,
                num_experts,
                &expert_ids,
                &expert_weights,
                in_dim,
                out_dim,
            )
            .unwrap();
            let mut max_err_moe_q3 = 0.0_f64;
            for (row_idx, &got) in gpu_moe_q3.iter().enumerate() {
                let mut ref_val = 0.0_f64;
                for (&eid, &ew) in expert_ids.iter().zip(expert_weights.iter()) {
                    let base = (eid as usize) * q3_expert_bytes + row_idx * q3_row_bytes;
                    let row = &q3_slab[base..base + q3_row_bytes];
                    ref_val += f64::from(ew) * ref_q3_k_row_dot_f64(&x, row, in_dim);
                }
                max_err_moe_q3 = max_err_moe_q3.max((f64::from(got) - ref_val).abs());
            }
            assert!(
                max_err_moe_q3 < 1e-3,
                "gpu_moe_top_k_gemv_q3_k max_abs_err={max_err_moe_q3} exceeds 1e-3"
            );
        }
    }
}
