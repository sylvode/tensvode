//! Metal 2.4/3.0 GPU resident `GGML_TYPE_NVFP4` (type 40: `QK_NVFP4=64`, 36 bytes/block)
//! GEMV and Top-K sparse MoE executor for Apple Silicon (Apple8 M2 Max through M5 Max).
//!
//! Each 36-byte `block_nvfp4` stores `d[0..4]` (four UE4M3 scales, one per 16-element sub-block)
//! and `qs[4..36]` (four 8-byte packed FP4 E2M1 sub-blocks; low nibble -> `j`, high -> `j + 8`).

/// GGML `NVFP4` block element count (`QK_NVFP4`).
pub const QK_NVFP4: usize = 64;
/// GGML `NVFP4` block byte size (`4` UE4M3 scale bytes + `32` packed nibble bytes).
pub const NVFP4_BLOCK_BYTES: usize = 36;
/// Exact GGML `NVFP4` 4-bit E2M1 integer lookup table (scaled by `0.5` via `decode_ue4m3_scale`).
pub const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Decodes one GGML `NVFP4` UE4M3 scale byte and folds in the `0.5` factor for `KVALUES_FP4`.
#[must_use]
pub fn decode_ue4m3_scale(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0_f32;
    }
    let exp = i32::from((x >> 3) & 0x0F);
    let man = f32::from(x & 0x07);
    let raw = if exp == 0 {
        man * 2.0_f32.powi(-9)
    } else {
        (1.0_f32 + man * 0.125_f32) * 2.0_f32.powi(exp - 7)
    };
    raw * 0.5_f32
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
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

    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
        read_shared_output_buffer,
    };

    use super::{NVFP4_BLOCK_BYTES, QK_NVFP4};

    const MAX_RESIDENT_SLAB_ENTRIES: usize = 1024;

    const MSL_NVFP4_GPU_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Nvfp4GemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    float scale_scalar;
};

struct Nvfp4MoeTopkParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
    uint single_x;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q8GemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint _pad0;
};

inline float q8_0_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d = float(as_type<half>(d_bits));
        char q = as_type<char>(blk[2u + lane]);
        uint k = b * 32u + lane;
        if (k < in_dim) {
            acc = fma(d * float(q), X[k], acc);
        }
    }
    return simd_sum(acc);
}

kernel void tv_msl_gemv_q8_0_batch(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Q8GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    device const uchar* row_ptr = W + ulong(row) * row_bytes;
    float sum = q8_0_row_dot(X, row_ptr, p.blocks_per_row, p.in_dim, lane);
    if (lane == 0u) {
        Out[row] = sum;
    }
}

kernel void tv_msl_moe_topk_q8_0(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertScales [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant Nvfp4MoeTopkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint slot = tgid.y;
    if (row >= p.out_dim || slot >= p.top_k) { return; }
    uint eid = ExpertIds[slot];
    ulong row_bytes = ulong(p.blocks_per_row) * 34ul;
    ulong exp_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* row_ptr = W + ulong(eid) * exp_bytes + ulong(row) * row_bytes;
    device const float* x_ptr = (p.single_x != 0u) ? X : (X + ulong(slot) * ulong(p.in_dim));
    float sum = q8_0_row_dot(x_ptr, row_ptr, p.blocks_per_row, p.in_dim, lane);
    if (lane == 0u) {
        Out[ulong(slot) * ulong(p.out_dim) + ulong(row)] = sum * ExpertScales[slot];
    }
}

constant char KVALUES_FP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline float decode_ue4m3_scale(uchar x) {
    if (x == 0u || x == 0x7Fu) { return 0.0f; }
    int exp = int((x >> 3u) & 0x0Fu);
    float man = float(x & 0x07u);
    float raw = (exp == 0) ? ldexp(man, -9) : ldexp(1.0f + man * 0.125f, exp - 7);
    return raw * 0.5f;
}

// 32-lane SIMD-group row dot product over GGML block_nvfp4 (36 B / 64 elems).
// Lane mapping: sub = lane >> 3 (0..3), j = lane & 7 (0..7) -> 1 byte (2 weights) / lane / block.
inline float nvfp4_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint sub = lane >> 3u;
    uint j = lane & 7u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 36ul;
        float sc = decode_ue4m3_scale(blk[sub]);
        uchar q = blk[4u + lane];
        float w_lo = float(KVALUES_FP4[q & 0x0Fu]);
        float w_hi = float(KVALUES_FP4[q >> 4u]);

        uint k_lo = b * 64u + sub * 16u + j;
        uint k_hi = k_lo + 8u;
        float sub_dot = 0.0f;
        if (k_lo < in_dim) { sub_dot = fma(w_lo, X[k_lo], sub_dot); }
        if (k_hi < in_dim) { sub_dot = fma(w_hi, X[k_hi], sub_dot); }
        acc = fma(sc, sub_dot, acc);
    }
    return simd_sum(acc);
}

kernel void tv_msl_gemv_nvfp4(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant Nvfp4GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.out_dim) { return; }

    ulong row_bytes = ulong(p.blocks_per_row) * 36ul;
    float dot = nvfp4_row_dot(X, W + ulong(row) * row_bytes, p.blocks_per_row, p.in_dim, lane);
    if (lane == 0u) { Out[row] = dot * p.scale_scalar; }
}

kernel void tv_msl_moe_topk_nvfp4(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertScales [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant Nvfp4MoeTopkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    uint slot = tgid.y;
    if (row >= p.out_dim || slot >= p.top_k) { return; }

    uint eid = ExpertIds[slot];
    ulong row_bytes = ulong(p.blocks_per_row) * 36ul;
    ulong expert_bytes = ulong(p.out_dim) * row_bytes;
    device const uchar* row_ptr = Slab + ulong(eid) * expert_bytes + ulong(row) * row_bytes;
    device const float* x_ptr = (p.single_x != 0u) ? X : (X + ulong(slot) * ulong(p.in_dim));

    float dot = nvfp4_row_dot(x_ptr, row_ptr, p.blocks_per_row, p.in_dim, lane);
    if (lane == 0u) {
        Out[ulong(slot) * ulong(p.out_dim) + ulong(row)] = dot * ExpertScales[slot];
    }
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Nvfp4GemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        scale_scalar: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Nvfp4MoeTopkParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
        single_x: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;

    struct CachedSlabEntry {
        buffer: MtlBuf,
        byte_len: usize,
        last_used: u64,
    }

    struct BoundedSlabCache {
        entries: HashMap<u64, CachedSlabEntry>,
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

        fn get(&mut self, key: u64, expected_bytes: usize) -> Option<MtlBuf> {
            self.tick = self.tick.wrapping_add(1);
            let tick = self.tick;
            let entry = self.entries.get_mut(&key)?;
            if entry.byte_len != expected_bytes {
                return None;
            }
            entry.last_used = tick;
            Some(entry.buffer.clone())
        }

        fn insert(&mut self, key: u64, buffer: MtlBuf, byte_len: usize) {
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
                    byte_len,
                    last_used: self.tick,
                },
            );
        }
    }

    fn create_shared_u32_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[u32],
    ) -> Result<MtlBuf, String> {
        let byte_len = core::mem::size_of_val(data);
        if byte_len == 0 {
            return alloc_shared_buffer(device, 4).map_err(|e| format!("{e:?}"));
        }
        let Some(ptr) = NonNull::new(data.as_ptr().cast_mut().cast::<c_void>()) else {
            return Err("null pointer encountered for Metal u32 input slice".to_string());
        };
        // SAFETY: `ptr` points to valid initialized `data` of `byte_len` bytes; Metal copies it.
        unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                byte_len,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| "Metal failed to allocate shared u32 input buffer".to_string())
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q8GemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        _pad0: u32,
    }

    /// Apple Silicon Metal GPU executor for resident `GGML_TYPE_NVFP4` GEMV and Top-K MoE slabs.
    pub struct MetalGpuNvfp4Executor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        gemv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_topk_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q8_gemv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        q8_moe_topk_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        slab_cache: Mutex<BoundedSlabCache>,
    }

    // SAFETY: Apple Metal device, queue, buffers, and PSOs are thread-safe; cache uses `Mutex`.
    unsafe impl Send for MetalGpuNvfp4Executor {}
    // SAFETY: See `Send` justification above; all mutable state is synchronized via `Mutex`.
    unsafe impl Sync for MetalGpuNvfp4Executor {}

    static GLOBAL_NVFP4_EXECUTOR: OnceLock<Result<MetalGpuNvfp4Executor, String>> = OnceLock::new();

    impl MetalGpuNvfp4Executor {
        /// Creates a new `MetalGpuNvfp4Executor` with its own 1,024-entry resident slab cache.
        pub fn new() -> Result<Self, String> {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let lib =
                compile_library(&device, MSL_NVFP4_GPU_SOURCE).map_err(|e| format!("{e:?}"))?;
            let gemv_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_nvfp4")
                .map_err(|e| format!("{e:?}"))?;
            let moe_topk_pso = pipeline_from_library(&device, &lib, "tv_msl_moe_topk_nvfp4")
                .map_err(|e| format!("{e:?}"))?;
            let q8_gemv_pso = pipeline_from_library(&device, &lib, "tv_msl_gemv_q8_0_batch")
                .map_err(|e| format!("{e:?}"))?;
            let q8_moe_topk_pso = pipeline_from_library(&device, &lib, "tv_msl_moe_topk_q8_0")
                .map_err(|e| format!("{e:?}"))?;
            Ok(Self {
                device,
                queue,
                gemv_pso,
                moe_topk_pso,
                q8_gemv_pso,
                q8_moe_topk_pso,
                slab_cache: Mutex::new(BoundedSlabCache::new(MAX_RESIDENT_SLAB_ENTRIES)),
            })
        }

        /// Returns a process-wide singleton `MetalGpuNvfp4Executor` sharing the resident slab cache.
        pub fn global() -> Result<&'static Self, String> {
            match GLOBAL_NVFP4_EXECUTOR.get_or_init(Self::new) {
                Ok(exec) => Ok(exec),
                Err(err) => Err(err.clone()),
            }
        }

        /// Returns the number of GPU-resident slabs currently stored in the LRU cache.
        #[must_use]
        pub fn cached_slab_count(&self) -> usize {
            self.slab_cache.lock().map(|c| c.entries.len()).unwrap_or(0)
        }

        fn get_or_upload_slab(
            &self,
            cache_key: u64,
            raw_bytes: &[u8],
            expected_bytes: usize,
        ) -> Result<MtlBuf, String> {
            if let Ok(mut cache) = self.slab_cache.lock() {
                if let Some(buf) = cache.get(cache_key, expected_bytes) {
                    return Ok(buf);
                }
            }
            if raw_bytes.len() != expected_bytes {
                return Err(format!(
                    "NVFP4 slab byte length mismatch: got {}, expected {expected_bytes}",
                    raw_bytes.len()
                ));
            }
            let buf =
                create_shared_u8_buffer(&self.device, raw_bytes).map_err(|e| format!("{e:?}"))?;
            if let Ok(mut cache) = self.slab_cache.lock() {
                cache.insert(cache_key, buf.clone(), expected_bytes);
            }
            Ok(buf)
        }

        /// Executes dense `GGML_TYPE_NVFP4` GEMV using a GPU-resident cached weight buffer.
        pub fn gemv_nvfp4_cached(
            &self,
            cache_key: u64,
            raw_bytes: &[u8],
            out_dim: usize,
            in_dim: usize,
            x: &[f32],
            scale_scalar: f32,
        ) -> Result<Vec<f32>, String> {
            if out_dim == 0 || in_dim == 0 {
                return Err("gemv_nvfp4_cached dimensions must be non-zero".to_string());
            }
            if x.len() != in_dim {
                return Err(format!(
                    "gemv_nvfp4_cached x length {} != in_dim {in_dim}",
                    x.len()
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_NVFP4);
            let expected_bytes = out_dim
                .checked_mul(blocks_per_row)
                .and_then(|v| v.checked_mul(NVFP4_BLOCK_BYTES))
                .ok_or_else(|| "gemv_nvfp4_cached weight byte size overflow".to_string())?;
            let out_bytes = out_dim
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or_else(|| "gemv_nvfp4_cached output byte size overflow".to_string())?;

            let buf_x = create_shared_f32_buffer(&self.device, x).map_err(|e| format!("{e:?}"))?;
            let buf_w = self.get_or_upload_slab(cache_key, raw_bytes, expected_bytes)?;
            let buf_out =
                alloc_shared_buffer(&self.device, out_bytes).map_err(|e| format!("{e:?}"))?;

            let params = Nvfp4GemvParams {
                in_dim: u32::try_from(in_dim).map_err(|_| "in_dim exceeds u32::MAX".to_string())?,
                out_dim: u32::try_from(out_dim)
                    .map_err(|_| "out_dim exceeds u32::MAX".to_string())?,
                blocks_per_row: u32::try_from(blocks_per_row)
                    .map_err(|_| "blocks_per_row exceeds u32::MAX".to_string())?,
                scale_scalar,
            };
            let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; `computeCommandEncoder` returns an autoreleased encoder.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
            })?;

            let tg = MtlSize {
                width: out_dim.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: `encoder` is active; all buffers and PSO remain alive past completion.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.gemv_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_w, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_out, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<Nvfp4GemvParams>(),
                    atIndex: 3_usize
                ];
                let _: () =
                    msg_send![&*encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            read_shared_output_buffer(&buf_out, out_dim).map_err(|e| format!("{e:?}"))
        }

        /// Executes Top-K sparse MoE `GGML_TYPE_NVFP4` GEMV over a GPU-resident expert slab
        /// `[num_experts, out_dim, blocks_per_row * 36]`, returning `[top_k * out_dim]` (`[slot, row]`).
        ///
        /// When `single_x` is `true`, `x_per_slot` has length `in_dim` (shared across slots);
        /// when `false`, `x_per_slot` has length `top_k * in_dim` (distinct vector per slot).
        #[allow(clippy::too_many_arguments)]
        pub fn moe_topk_nvfp4_cached(
            &self,
            cache_key: u64,
            raw_bytes: &[u8],
            num_experts: usize,
            out_dim: usize,
            in_dim: usize,
            expert_ids: &[u32],
            expert_scales: &[f32],
            x_per_slot: &[f32],
            single_x: bool,
        ) -> Result<Vec<f32>, String> {
            if num_experts == 0 || out_dim == 0 || in_dim == 0 {
                return Err("moe_topk_nvfp4_cached dimensions must be non-zero".to_string());
            }
            let top_k = expert_ids.len();
            if expert_scales.len() != top_k {
                return Err(format!(
                    "moe_topk_nvfp4_cached expert_scales len {} != top_k {top_k}",
                    expert_scales.len()
                ));
            }
            if top_k == 0 {
                return Ok(Vec::new());
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(format!("expert_id {eid} >= num_experts {num_experts}"));
                }
            }
            let expected_x = if single_x {
                in_dim
            } else {
                top_k
                    .checked_mul(in_dim)
                    .ok_or_else(|| "x length overflow".to_string())?
            };
            if x_per_slot.len() != expected_x {
                return Err(format!(
                    "moe_topk_nvfp4_cached x length {} != expected {expected_x}",
                    x_per_slot.len()
                ));
            }

            let blocks_per_row = in_dim.div_ceil(QK_NVFP4);
            let expected_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(NVFP4_BLOCK_BYTES))
                .ok_or_else(|| "moe_topk_nvfp4_cached slab byte size overflow".to_string())?;
            let total_out = top_k
                .checked_mul(out_dim)
                .ok_or_else(|| "output overflow".to_string())?;
            let out_bytes = total_out
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or_else(|| "output byte size overflow".to_string())?;

            let buf_x =
                create_shared_f32_buffer(&self.device, x_per_slot).map_err(|e| format!("{e:?}"))?;
            let buf_slab = self.get_or_upload_slab(cache_key, raw_bytes, expected_bytes)?;
            let buf_ids = create_shared_u32_buffer(&self.device, expert_ids)?;
            let buf_scales = create_shared_f32_buffer(&self.device, expert_scales)
                .map_err(|e| format!("{e:?}"))?;
            let buf_out =
                alloc_shared_buffer(&self.device, out_bytes).map_err(|e| format!("{e:?}"))?;

            let params = Nvfp4MoeTopkParams {
                in_dim: u32::try_from(in_dim).map_err(|_| "in_dim exceeds u32::MAX".to_string())?,
                out_dim: u32::try_from(out_dim)
                    .map_err(|_| "out_dim exceeds u32::MAX".to_string())?,
                blocks_per_row: u32::try_from(blocks_per_row)
                    .map_err(|_| "blocks_per_row exceeds u32::MAX".to_string())?,
                top_k: u32::try_from(top_k).map_err(|_| "top_k exceeds u32::MAX".to_string())?,
                single_x: u32::from(single_x),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; `computeCommandEncoder` returns an autoreleased encoder.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
            })?;

            let tg = MtlSize {
                width: out_dim.div_ceil(4),
                height: top_k,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: `encoder` is active; all buffers and PSO remain alive past completion.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.moe_topk_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_slab, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_ids, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*buf_scales, offset: 0_usize, atIndex: 3_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_out, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<Nvfp4MoeTopkParams>(),
                    atIndex: 5_usize
                ];
                let _: () =
                    msg_send![&*encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            read_shared_output_buffer(&buf_out, total_out).map_err(|e| format!("{e:?}"))
        }

        /// Dispatches multiple resident `Q8_0` GEMV projections in a single `MTLCommandBuffer`
        /// to eliminate per-projection GPU synchronization overhead.
        ///
        /// Each job tuple is `(cache_key, raw_bytes, out_dim, in_dim, x)`.
        #[allow(clippy::type_complexity)]
        pub fn batch_gemv_q8_0_cached(
            &self,
            jobs: &[(u64, &[u8], usize, usize, &[f32])],
        ) -> Result<Vec<Vec<f32>>, String> {
            if jobs.is_empty() {
                return Ok(Vec::new());
            }
            let mut prepared = Vec::with_capacity(jobs.len());
            for &(cache_key, raw_bytes, out_dim, in_dim, x) in jobs {
                if out_dim == 0 || in_dim == 0 || x.len() != in_dim {
                    return Err("batch_gemv_q8_0_cached invalid job dimensions".to_string());
                }
                let blocks_per_row = in_dim.div_ceil(32);
                let expected_bytes = out_dim
                    .checked_mul(blocks_per_row)
                    .and_then(|v| v.checked_mul(34))
                    .ok_or_else(|| "batch_gemv_q8_0_cached byte overflow".to_string())?;
                let buf_w = self.get_or_upload_slab(cache_key, raw_bytes, expected_bytes)?;
                let buf_x =
                    create_shared_f32_buffer(&self.device, x).map_err(|e| format!("{e:?}"))?;
                let buf_out =
                    alloc_shared_buffer(&self.device, out_dim * core::mem::size_of::<f32>())
                        .map_err(|e| format!("{e:?}"))?;
                let params = Q8GemvParams {
                    in_dim: in_dim as u32,
                    out_dim: out_dim as u32,
                    blocks_per_row: blocks_per_row as u32,
                    _pad0: 0,
                };
                prepared.push((buf_x, buf_w, buf_out, params, out_dim));
            }

            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; `computeCommandEncoder` returns an autoreleased encoder.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
            })?;

            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: `encoder` is active; all prepared buffers remain alive until after completion.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.q8_gemv_pso];
                for (buf_x, buf_w, buf_out, params, out_dim) in &prepared {
                    let params_ptr = core::ptr::from_ref(params).cast::<c_void>();
                    let tg = MtlSize {
                        width: out_dim.div_ceil(4),
                        height: 1,
                        depth: 1,
                    };
                    let _: () = msg_send![&*encoder, setBuffer: &**buf_x, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &**buf_w, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![&*encoder, setBuffer: &**buf_out, offset: 0_usize, atIndex: 2_usize];
                    let _: () = msg_send![
                        &*encoder,
                        setBytes: params_ptr,
                        length: core::mem::size_of::<Q8GemvParams>(),
                        atIndex: 3_usize
                    ];
                    let _: () =
                        msg_send![&*encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                }
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;

            let mut outputs = Vec::with_capacity(prepared.len());
            for (_, _, buf_out, _, out_dim) in &prepared {
                outputs.push(
                    read_shared_output_buffer(buf_out, *out_dim).map_err(|e| format!("{e:?}"))?,
                );
            }
            Ok(outputs)
        }

        /// Executes Top-K sparse `Q8_0` MoE GEMV in a single `MTLCommandBuffer` using a
        /// GPU-resident cached 3D expert slab.
        #[allow(clippy::too_many_arguments)]
        pub fn moe_topk_q8_0_cached(
            &self,
            cache_key: u64,
            raw_bytes: &[u8],
            num_experts: usize,
            out_dim: usize,
            in_dim: usize,
            expert_ids: &[u32],
            expert_scales: &[f32],
            x_per_slot: &[f32],
            single_x: bool,
        ) -> Result<Vec<f32>, String> {
            let top_k = expert_ids.len();
            if num_experts == 0 || out_dim == 0 || in_dim == 0 || top_k == 0 {
                return Err(
                    "moe_topk_q8_0_cached dimensions and top_k must be non-zero".to_string()
                );
            }
            if expert_scales.len() != top_k {
                return Err("moe_topk_q8_0_cached expert_scales length mismatch".to_string());
            }
            let expected_x = if single_x { in_dim } else { top_k * in_dim };
            if x_per_slot.len() != expected_x {
                return Err("moe_topk_q8_0_cached input x length mismatch".to_string());
            }
            let blocks_per_row = in_dim.div_ceil(32);
            let expected_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(34))
                .ok_or_else(|| "moe_topk_q8_0_cached byte size overflow".to_string())?;
            let buf_slab = self.get_or_upload_slab(cache_key, raw_bytes, expected_bytes)?;
            let buf_x =
                create_shared_f32_buffer(&self.device, x_per_slot).map_err(|e| format!("{e:?}"))?;
            let buf_ids = create_shared_u32_buffer(&self.device, expert_ids)?;
            let buf_scales = create_shared_f32_buffer(&self.device, expert_scales)
                .map_err(|e| format!("{e:?}"))?;
            let total_out = top_k * out_dim;
            let buf_out =
                alloc_shared_buffer(&self.device, total_out * core::mem::size_of::<f32>())
                    .map_err(|e| format!("{e:?}"))?;

            let params = Nvfp4MoeTopkParams {
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                blocks_per_row: blocks_per_row as u32,
                top_k: top_k as u32,
                single_x: u32::from(single_x),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is valid; `computeCommandEncoder` returns an autoreleased encoder.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
            })?;

            let tg = MtlSize {
                width: out_dim.div_ceil(4),
                height: top_k,
                depth: 1,
            };
            let tptg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            // SAFETY: `encoder` is active; all buffers and PSO remain alive past completion.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.q8_moe_topk_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_slab, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_ids, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*buf_scales, offset: 0_usize, atIndex: 3_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_out, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<Nvfp4MoeTopkParams>(),
                    atIndex: 5_usize
                ];
                let _: () =
                    msg_send![&*encoder, dispatchThreadgroups: tg, threadsPerThreadgroup: tptg];
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf).map_err(|e| format!("{e:?}"))?;
            read_shared_output_buffer(&buf_out, total_out).map_err(|e| format!("{e:?}"))
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    /// Stub `MetalGpuNvfp4Executor` when compiled without macOS/iOS `feature = "metal"`.
    pub struct MetalGpuNvfp4Executor;

    impl MetalGpuNvfp4Executor {
        pub fn new() -> Result<Self, String> {
            Err("MetalGpuNvfp4Executor requires macOS/iOS with feature = \"metal\"".to_string())
        }
        pub fn global() -> Result<&'static Self, String> {
            Err("MetalGpuNvfp4Executor requires macOS/iOS with feature = \"metal\"".to_string())
        }
        #[must_use]
        pub fn cached_slab_count(&self) -> usize {
            0
        }
        pub fn gemv_nvfp4_cached(
            &self,
            _cache_key: u64,
            _raw_bytes: &[u8],
            _out_dim: usize,
            _in_dim: usize,
            _x: &[f32],
            _scale_scalar: f32,
        ) -> Result<Vec<f32>, String> {
            Err("gemv_nvfp4_cached requires macOS/iOS with feature = \"metal\"".to_string())
        }
        #[allow(clippy::too_many_arguments)]
        pub fn moe_topk_nvfp4_cached(
            &self,
            _cache_key: u64,
            _raw_bytes: &[u8],
            _num_experts: usize,
            _out_dim: usize,
            _in_dim: usize,
            _expert_ids: &[u32],
            _expert_scales: &[f32],
            _x_per_slot: &[f32],
            _single_x: bool,
        ) -> Result<Vec<f32>, String> {
            Err("moe_topk_nvfp4_cached requires macOS/iOS with feature = \"metal\"".to_string())
        }
        #[allow(clippy::type_complexity)]
        pub fn batch_gemv_q8_0_cached(
            &self,
            _jobs: &[(u64, &[u8], usize, usize, &[f32])],
        ) -> Result<Vec<Vec<f32>>, String> {
            Err("batch_gemv_q8_0_cached requires macOS/iOS with feature = \"metal\"".to_string())
        }
        #[allow(clippy::too_many_arguments)]
        pub fn moe_topk_q8_0_cached(
            &self,
            _cache_key: u64,
            _raw_bytes: &[u8],
            _num_experts: usize,
            _out_dim: usize,
            _in_dim: usize,
            _expert_ids: &[u32],
            _expert_scales: &[f32],
            _x_per_slot: &[f32],
            _single_x: bool,
        ) -> Result<Vec<f32>, String> {
            Err("moe_topk_q8_0_cached requires macOS/iOS with feature = \"metal\"".to_string())
        }
    }
}

pub use imp::MetalGpuNvfp4Executor;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ue4m3_scale_handles_zero_nan_subnormal_and_normal() {
        assert_eq!(decode_ue4m3_scale(0x00), 0.0_f32);
        assert_eq!(decode_ue4m3_scale(0x7F), 0.0_f32);
        assert!((decode_ue4m3_scale(0x04) - 2.0_f32.powi(-8)).abs() < 1e-10);
        assert!((decode_ue4m3_scale(7 << 3) - 0.5_f32).abs() < 1e-10);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn decode_ue4m3_scale_f64(x: u8) -> f64 {
        if x == 0 || x == 0x7F {
            return 0.0_f64;
        }
        let exp = i32::from((x >> 3) & 0x0F);
        let man = f64::from(x & 0x07);
        let raw = if exp == 0 {
            man * 2.0_f64.powi(-9)
        } else {
            (1.0_f64 + man * 0.125_f64) * 2.0_f64.powi(exp - 7)
        };
        raw * 0.5_f64
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn cpu_nvfp4_row_dot_f64(row_bytes: &[u8], x: &[f32], in_dim: usize) -> f64 {
        let blocks = in_dim.div_ceil(QK_NVFP4);
        let mut acc = 0.0_f64;
        for b in 0..blocks {
            let blk = &row_bytes[b * NVFP4_BLOCK_BYTES..(b + 1) * NVFP4_BLOCK_BYTES];
            let k_base = b * QK_NVFP4;
            for sub in 0..4 {
                let sc = decode_ue4m3_scale_f64(blk[sub]);
                let qs = &blk[4 + sub * 8..4 + (sub + 1) * 8];
                let mut sub_dot = 0.0_f64;
                for (j, &q) in qs.iter().enumerate() {
                    let w_lo = f64::from(KVALUES_FP4[usize::from(q & 0x0F)]);
                    let w_hi = f64::from(KVALUES_FP4[usize::from(q >> 4)]);
                    let k_lo = k_base + sub * 16 + j;
                    let k_hi = k_lo + 8;
                    if k_lo < in_dim {
                        sub_dot += w_lo * f64::from(x[k_lo]);
                    }
                    if k_hi < in_dim {
                        sub_dot += w_hi * f64::from(x[k_hi]);
                    }
                }
                acc += sc * sub_dot;
            }
        }
        acc
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn make_deterministic_nvfp4_bytes(num_blocks: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let mut out = vec![0_u8; num_blocks * NVFP4_BLOCK_BYTES];
        for b in 0..num_blocks {
            let off = b * NVFP4_BLOCK_BYTES;
            for s in 0..4 {
                let v = next_u8() & 0x7F;
                out[off + s] = if (b + s) % 19 == 0 {
                    0x00
                } else if (b + s) % 23 == 0 {
                    0x7F
                } else if (b + s) % 17 == 0 {
                    (v & 0x07).max(1)
                } else {
                    let exp = 3 + ((v >> 3) % 7);
                    (exp << 3) | (v & 0x07)
                };
            }
            for q in 0..32 {
                out[off + 4 + q] = next_u8();
            }
        }
        out
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn gpu_gemv_and_moe_topk_nvfp4_match_fp64_cpu_reference() {
        let exec = MetalGpuNvfp4Executor::new().unwrap();

        // 1) Dense GEMV parity + resident cache hit verification.
        let (out_dim, in_dim) = (37_usize, 192_usize);
        let blocks = in_dim.div_ceil(QK_NVFP4);
        let row_bytes = blocks * NVFP4_BLOCK_BYTES;
        let raw_w = make_deterministic_nvfp4_bytes(out_dim * blocks, 0x51A0_1001);
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i as f32) * 0.137).sin() * 0.5)
            .collect();
        let scale_scalar = 0.375_f32;

        let gpu_y1 = exec
            .gemv_nvfp4_cached(0xCAFE_0001, &raw_w, out_dim, in_dim, &x, scale_scalar)
            .unwrap();
        assert_eq!(exec.cached_slab_count(), 1);
        let gpu_y2 = exec
            .gemv_nvfp4_cached(0xCAFE_0001, &[], out_dim, in_dim, &x, scale_scalar)
            .unwrap();
        assert_eq!(gpu_y1, gpu_y2);

        let max_gemv_err = (0..out_dim)
            .map(|r| {
                let ref_v =
                    cpu_nvfp4_row_dot_f64(&raw_w[r * row_bytes..(r + 1) * row_bytes], &x, in_dim)
                        * f64::from(scale_scalar);
                (f64::from(gpu_y1[r]) - ref_v).abs()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_gemv_err <= 1e-4,
            "NVFP4 GPU GEMV max abs error {max_gemv_err} > 1e-4"
        );

        // 2) Top-K MoE parity: single_x = true (gate_up) and single_x = false (down).
        let (num_experts, moe_out, moe_in) = (8_usize, 29_usize, 128_usize);
        let moe_blocks = moe_in.div_ceil(QK_NVFP4);
        let moe_row_bytes = moe_blocks * NVFP4_BLOCK_BYTES;
        let moe_exp_bytes = moe_out * moe_row_bytes;
        let slab = make_deterministic_nvfp4_bytes(num_experts * moe_out * moe_blocks, 0x51A0_2002);
        let expert_ids = [5_u32, 1_u32, 7_u32, 2_u32];
        let expert_scales = [0.25_f32, 0.42_f32, 0.19_f32, 0.61_f32];
        let x_single: Vec<f32> = (0..moe_in)
            .map(|i| ((i as f32) * 0.211).cos() * 0.4)
            .collect();

        let gpu_single = exec
            .moe_topk_nvfp4_cached(
                0xCAFE_0002,
                &slab,
                num_experts,
                moe_out,
                moe_in,
                &expert_ids,
                &expert_scales,
                &x_single,
                true,
            )
            .unwrap();
        assert_eq!(exec.cached_slab_count(), 2);

        let mut max_single_err = 0.0_f64;
        for (slot, (&eid, &sc)) in expert_ids.iter().zip(expert_scales.iter()).enumerate() {
            let exp_off = (eid as usize) * moe_exp_bytes;
            for r in 0..moe_out {
                let off = exp_off + r * moe_row_bytes;
                let ref_v =
                    cpu_nvfp4_row_dot_f64(&slab[off..off + moe_row_bytes], &x_single, moe_in)
                        * f64::from(sc);
                max_single_err =
                    max_single_err.max((f64::from(gpu_single[slot * moe_out + r]) - ref_v).abs());
            }
        }
        assert!(
            max_single_err <= 1e-4,
            "NVFP4 MoE single_x max err {max_single_err} > 1e-4"
        );

        let x_multi: Vec<f32> = (0..expert_ids.len() * moe_in)
            .map(|i| ((i as f32) * 0.173).sin() * 0.35)
            .collect();
        let gpu_multi = exec
            .moe_topk_nvfp4_cached(
                0xCAFE_0002,
                &[],
                num_experts,
                moe_out,
                moe_in,
                &expert_ids,
                &expert_scales,
                &x_multi,
                false,
            )
            .unwrap();

        let mut max_multi_err = 0.0_f64;
        for (slot, (&eid, &sc)) in expert_ids.iter().zip(expert_scales.iter()).enumerate() {
            let exp_off = (eid as usize) * moe_exp_bytes;
            let x_slot = &x_multi[slot * moe_in..(slot + 1) * moe_in];
            for r in 0..moe_out {
                let off = exp_off + r * moe_row_bytes;
                let ref_v = cpu_nvfp4_row_dot_f64(&slab[off..off + moe_row_bytes], x_slot, moe_in)
                    * f64::from(sc);
                max_multi_err =
                    max_multi_err.max((f64::from(gpu_multi[slot * moe_out + r]) - ref_v).abs());
            }
        }
        assert!(
            max_multi_err <= 1e-4,
            "NVFP4 MoE multi_x max err {max_multi_err} > 1e-4"
        );
    }
}
