//! Native Apple Silicon Metal GPU compute kernels for Qwen4-35B-A3B inference:
//! - Zero-dequant direct Q4_0 resident expert slab upload & Top-K sparse MoE GEMV
//! - Partial RoPE (NeoX half-split and interleaved modes)
//! - Gated DeltaNet FP32 matrix state recurrence
//!
//! When compiled without macOS/iOS `feature = "metal"`, all entry points compile with zero
//! Apple SDK dependencies and deterministically return `CoreError::Unsupported`.

use tensvode_core_error::CoreResult;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
use tensvode_core_error::CoreError;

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
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use crate::metal_gpu_exec::fingerprint_u8_slice;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
        read_shared_output_buffer,
    };
    use crate::metal_resident_quant::{Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMS};

    const MAX_RESIDENT_SLAB_ENTRIES: usize = 1024;

    const MSL_QWEN4_GPU_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MoeQ4GemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
};

struct PartialRopeParams {
    uint num_rows;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    uint interleaved;
    uint _pad0;
    uint _pad1;
};

struct GatedDeltaNetParams {
    uint num_k_heads;
    uint num_v_heads;
    uint group_size;
    uint k_dim;
    uint v_dim;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// SIMD-group 32-thread sparse Top-K Q4_0 MoE GEMV over a contiguous raw Q4_0 expert slab.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output coordinates per threadgroup.
kernel void tv_msl_q4_0_moe_top_k_gemv(
    device const float* X [[buffer(0)]],
    device const uchar* Q4Slab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertWeights [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant MoeQ4GemvParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_bytes = ulong(blocks) * 18ul;
    ulong expert_bytes = ulong(params.out_dim) * row_bytes;
    float total = 0.0f;

    for (uint e = 0u; e < params.top_k; ++e) {
        uint eid = ExpertIds[e];
        float weight = ExpertWeights[e];
        ulong row_off = ulong(eid) * expert_bytes + ulong(col) * row_bytes;
        float acc = 0.0f;

        for (uint b = lane; b < blocks; b += 32u) {
            device const uchar* blk = Q4Slab + row_off + ulong(b) * 18ul;
            ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
            float d = float(as_type<half>(d_bits));
            uint k_base = b * 32u;
            float sub = 0.0f;
            if (k_base + 32u <= params.in_dim) {
                device const float* xb = X + k_base;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = blk[2u + j];
                    float w_lo = float(int(q & 0x0Fu) - 8);
                    float w_hi = float(int(q >> 4u) - 8);
                    sub = fma(w_lo, xb[j], sub);
                    sub = fma(w_hi, xb[j + 16u], sub);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    uchar q = blk[2u + j];
                    uint idx_lo = k_base + j;
                    uint idx_hi = k_base + j + 16u;
                    if (idx_lo < params.in_dim) {
                        float w_lo = float(int(q & 0x0Fu) - 8);
                        sub = fma(w_lo, X[idx_lo], sub);
                    }
                    if (idx_hi < params.in_dim) {
                        float w_hi = float(int(q >> 4u) - 8);
                        sub = fma(w_hi, X[idx_hi], sub);
                    }
                }
            }
            acc = fma(d, sub, acc);
        }

        float expert_dot = simd_sum(acc);
        if (lane == 0u) {
            total = fma(weight, expert_dot, total);
        }
    }

    if (lane == 0u) {
        Out[col] = total;
    }
}

// Partial RoPE supporting both NeoX half-split and interleaved rotary layouts.
// Rotates dims [0, rotary_dim) and copies [rotary_dim, head_dim) untouched.
kernel void tv_msl_partial_rope_f32(
    device const float* X [[buffer(0)]],
    device const uint* Positions [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant PartialRopeParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint row = gid.y;
    if (row >= params.num_rows || d >= params.head_dim) {
        return;
    }

    uint base = row * params.head_dim;
    if (d >= params.rotary_dim) {
        Out[base + d] = X[base + d];
        return;
    }

    uint token_idx = row / params.num_heads;
    float pos = float(Positions[token_idx]);
    float inv_rotary = 1.0f / float(params.rotary_dim);

    if (params.interleaved == 0u) {
        uint half_rot = params.rotary_dim >> 1u;
        if (d < half_rot) {
            float inv_freq = pow(params.rope_theta, -float(2u * d) * inv_rotary);
            float angle = pos * inv_freq;
            float cs = cos(angle);
            float sn = sin(angle);
            float x0 = X[base + d];
            float x1 = X[base + half_rot + d];
            Out[base + d] = x0 * cs - x1 * sn;
            Out[base + half_rot + d] = x1 * cs + x0 * sn;
        }
    } else {
        if ((d & 1u) == 0u) {
            uint pair = d >> 1u;
            float inv_freq = pow(params.rope_theta, -float(2u * pair) * inv_rotary);
            float angle = pos * inv_freq;
            float cs = cos(angle);
            float sn = sin(angle);
            float x0 = X[base + d];
            float x1 = X[base + d + 1u];
            Out[base + d] = x0 * cs - x1 * sn;
            Out[base + d + 1u] = x0 * sn + x1 * cs;
        }
    }
}

// Parallel per-(value_head, v_dim) Gated DeltaNet FP32 matrix recurrence step.
// Updates S[h, i, j] in-place and writes Y[h, j].
kernel void tv_msl_gated_deltanet_step_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device const float* Alpha [[buffer(4)]],
    device const float* Beta [[buffer(5)]],
    device float* State [[buffer(6)]],
    device float* Y [[buffer(7)]],
    constant GatedDeltaNetParams& params [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint h = gid.y;
    if (h >= params.num_v_heads || j >= params.v_dim) {
        return;
    }

    uint kh = h / params.group_size;
    device const float* q_h = Q + kh * params.k_dim;
    device const float* k_h = K + kh * params.k_dim;
    device float* s_h = State + h * params.k_dim * params.v_dim;

    float pred = 0.0f;
    for (uint i = 0u; i < params.k_dim; ++i) {
        pred = fma(s_h[i * params.v_dim + j], k_h[i], pred);
    }

    uint vj_idx = h * params.v_dim + j;
    float a = Alpha[h];
    float delta = Beta[h] * (V[vj_idx] - pred);

    float out_acc = 0.0f;
    for (uint i = 0u; i < params.k_dim; ++i) {
        uint s_idx = i * params.v_dim + j;
        float s_new = fma(a, s_h[s_idx], delta * k_h[i]);
        s_h[s_idx] = s_new;
        out_acc = fma(s_new, q_h[i], out_acc);
    }

    float gate = 1.0f / (1.0f + exp(-G[vj_idx]));
    Y[vj_idx] = gate * out_acc;
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MoeQ4GemvParams {
        in_dim: u32,
        out_dim: u32,
        blocks_per_row: u32,
        top_k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PartialRopeParams {
        num_rows: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        rope_theta: f32,
        interleaved: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GatedDeltaNetParams {
        num_k_heads: u32,
        num_v_heads: u32,
        group_size: u32,
        k_dim: u32,
        v_dim: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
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

    struct Qwen4GpuExecutor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        moe_q4_gemv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        partial_rope_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gated_deltanet_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        slab_cache: Mutex<BoundedSlabCache>,
    }

    // SAFETY: Apple Metal `MTLDevice`, `MTLCommandQueue`, `MTLBuffer`, and
    // `MTLComputePipelineState` are thread-safe. Mutable slab cache state is guarded by `Mutex`.
    unsafe impl Send for Qwen4GpuExecutor {}
    // SAFETY: See `Send` justification above; all mutable state is synchronized via `Mutex`.
    unsafe impl Sync for Qwen4GpuExecutor {}

    static GLOBAL_QWEN4_EXECUTOR: OnceLock<Result<Qwen4GpuExecutor, CoreError>> = OnceLock::new();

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

    impl Qwen4GpuExecutor {
        fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_QWEN4_GPU_SOURCE)?;
            let moe_q4_gemv_pso =
                pipeline_from_library(&device, &lib, "tv_msl_q4_0_moe_top_k_gemv")?;
            let partial_rope_pso = pipeline_from_library(&device, &lib, "tv_msl_partial_rope_f32")?;
            let gated_deltanet_pso =
                pipeline_from_library(&device, &lib, "tv_msl_gated_deltanet_step_f32")?;

            Ok(Self {
                device,
                queue,
                moe_q4_gemv_pso,
                partial_rope_pso,
                gated_deltanet_pso,
                slab_cache: Mutex::new(BoundedSlabCache::new(MAX_RESIDENT_SLAB_ENTRIES)),
            })
        }

        fn global() -> CoreResult<&'static Self> {
            match GLOBAL_QWEN4_EXECUTOR.get_or_init(Self::new) {
                Ok(exec) => Ok(exec),
                Err(err) => Err(err.clone()),
            }
        }

        fn get_or_upload_q4_slab(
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
        pub(super) fn q4_0_moe_top_k_gemv(
            &self,
            x: &[f32],
            q4_expert_slab: &[u8],
            num_experts: usize,
            expert_ids: &[u32],
            expert_weights: &[f32],
            in_dim: usize,
            out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 || num_experts == 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_q4_0_moe_top_k_gemv dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim || expert_ids.len() != expert_weights.len() {
                return Err(CoreError::InvalidLayout(
                    "gpu_q4_0_moe_top_k_gemv input length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(Q4_0_BLOCK_ELEMS);
            let expected_slab_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(Q4_0_BLOCK_BYTES))
                .ok_or(CoreError::InvalidLayout(
                    "gpu_q4_0_moe_top_k_gemv slab byte size overflow",
                ))?;
            if q4_expert_slab.len() != expected_slab_bytes {
                return Err(CoreError::InvalidLayout(
                    "gpu_q4_0_moe_top_k_gemv Q4_0 slab length mismatch",
                ));
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(CoreError::InvalidLayout(
                        "gpu_q4_0_moe_top_k_gemv expert_id out of range",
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
            let buf_slab = self.get_or_upload_q4_slab(q4_expert_slab)?;
            let buf_ids = create_shared_u32_buffer(&self.device, expert_ids)?;
            let buf_weights = create_shared_f32_buffer(&self.device, expert_weights)?;
            let out_bytes = out_dim
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CoreError::InvalidLayout("MoE output byte size overflow"))?;
            let buf_out = alloc_shared_buffer(&self.device, out_bytes)?;

            let params = MoeQ4GemvParams {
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
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.moe_q4_gemv_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_slab, offset: 0_usize, atIndex: 1_usize];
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
                    length: core::mem::size_of::<MoeQ4GemvParams>(),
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

        #[allow(clippy::too_many_arguments)]
        pub(super) fn partial_rope_f32(
            &self,
            x: &[f32],
            positions: &[u32],
            num_heads: usize,
            head_dim: usize,
            rope_theta: f32,
            partial_rotary_factor: f32,
            interleaved: bool,
        ) -> CoreResult<Vec<f32>> {
            if num_heads == 0 || head_dim == 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_partial_rope_f32 num_heads and head_dim must be non-zero",
                ));
            }
            if !rope_theta.is_finite() || rope_theta <= 0.0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_partial_rope_f32 rope_theta must be positive and finite",
                ));
            }
            if !partial_rotary_factor.is_finite()
                || !(0.0_f32..=1.0_f32).contains(&partial_rotary_factor)
            {
                return Err(CoreError::InvalidLayout(
                    "gpu_partial_rope_f32 partial_rotary_factor must be in [0.0, 1.0]",
                ));
            }
            let num_rows = positions
                .len()
                .checked_mul(num_heads)
                .ok_or(CoreError::InvalidLayout("partial RoPE row count overflow"))?;
            let expected_elems = num_rows
                .checked_mul(head_dim)
                .ok_or(CoreError::InvalidLayout(
                    "partial RoPE element count overflow",
                ))?;
            if x.len() != expected_elems {
                return Err(CoreError::InvalidLayout(
                    "gpu_partial_rope_f32 input slice length mismatch",
                ));
            }
            if x.is_empty() {
                return Ok(Vec::new());
            }

            let raw_rotary = ((head_dim as f32) * partial_rotary_factor).floor() as usize;
            let rotary_dim = raw_rotary.min(head_dim) & !1_usize;

            let num_rows_u32 = u32::try_from(num_rows)
                .map_err(|_| CoreError::InvalidLayout("num_rows exceeds u32::MAX"))?;
            let num_heads_u32 = u32::try_from(num_heads)
                .map_err(|_| CoreError::InvalidLayout("num_heads exceeds u32::MAX"))?;
            let head_dim_u32 = u32::try_from(head_dim)
                .map_err(|_| CoreError::InvalidLayout("head_dim exceeds u32::MAX"))?;
            let rotary_dim_u32 = u32::try_from(rotary_dim)
                .map_err(|_| CoreError::InvalidLayout("rotary_dim exceeds u32::MAX"))?;

            let buf_x = create_shared_f32_buffer(&self.device, x)?;
            let buf_pos = create_shared_u32_buffer(&self.device, positions)?;
            let out_bytes = x.len().checked_mul(core::mem::size_of::<f32>()).ok_or(
                CoreError::InvalidLayout("partial RoPE output byte overflow"),
            )?;
            let buf_out = alloc_shared_buffer(&self.device, out_bytes)?;

            let params = PartialRopeParams {
                num_rows: num_rows_u32,
                num_heads: num_heads_u32,
                head_dim: head_dim_u32,
                rotary_dim: rotary_dim_u32,
                rope_theta,
                interleaved: u32::from(interleaved),
                _pad0: 0,
                _pad1: 0,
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

            let max_tg = self.partial_rope_pso.maxTotalThreadsPerThreadgroup().max(1);
            let tg_x = head_dim.clamp(1, max_tg.min(64));
            let threadgroups = MtlSize {
                width: head_dim.div_ceil(tg_x),
                height: num_rows,
                depth: 1,
            };
            let threads_per_tg = MtlSize {
                width: tg_x,
                height: 1,
                depth: 1,
            };
            let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();

            // SAFETY: `encoder` is an active `MTLComputeCommandEncoder` from `cmd_buf`.
            // All buffers and pipeline state remain alive past `waitUntilCompleted()`.
            unsafe {
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.partial_rope_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_x, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_pos, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_out, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<PartialRopeParams>(),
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

            read_shared_output_buffer(&buf_out, x.len())
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn gated_deltanet_step_f32(
            &self,
            q: &[f32],
            k: &[f32],
            v: &[f32],
            g: &[f32],
            alpha: &[f32],
            beta: &[f32],
            state: &mut [f32],
            num_k_heads: usize,
            num_v_heads: usize,
            k_dim: usize,
            v_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            if num_k_heads == 0 || num_v_heads == 0 || k_dim == 0 || v_dim == 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_gated_deltanet_step_f32 dimensions must be non-zero",
                ));
            }
            if num_v_heads % num_k_heads != 0 {
                return Err(CoreError::InvalidLayout(
                    "gpu_gated_deltanet_step_f32 num_v_heads must be divisible by num_k_heads",
                ));
            }
            let group_size = num_v_heads / num_k_heads;
            let qk_len = num_k_heads
                .checked_mul(k_dim)
                .ok_or(CoreError::InvalidLayout("deltanet q/k length overflow"))?;
            let vg_len = num_v_heads
                .checked_mul(v_dim)
                .ok_or(CoreError::InvalidLayout("deltanet v/g length overflow"))?;
            let state_len = num_v_heads
                .checked_mul(k_dim)
                .and_then(|n| n.checked_mul(v_dim))
                .ok_or(CoreError::InvalidLayout("deltanet state length overflow"))?;

            if q.len() != qk_len
                || k.len() != qk_len
                || v.len() != vg_len
                || g.len() != vg_len
                || alpha.len() != num_v_heads
                || beta.len() != num_v_heads
                || state.len() != state_len
            {
                return Err(CoreError::InvalidLayout(
                    "gpu_gated_deltanet_step_f32 tensor length mismatch",
                ));
            }

            let num_k_heads_u32 = u32::try_from(num_k_heads)
                .map_err(|_| CoreError::InvalidLayout("num_k_heads exceeds u32::MAX"))?;
            let num_v_heads_u32 = u32::try_from(num_v_heads)
                .map_err(|_| CoreError::InvalidLayout("num_v_heads exceeds u32::MAX"))?;
            let group_size_u32 = u32::try_from(group_size)
                .map_err(|_| CoreError::InvalidLayout("group_size exceeds u32::MAX"))?;
            let k_dim_u32 = u32::try_from(k_dim)
                .map_err(|_| CoreError::InvalidLayout("k_dim exceeds u32::MAX"))?;
            let v_dim_u32 = u32::try_from(v_dim)
                .map_err(|_| CoreError::InvalidLayout("v_dim exceeds u32::MAX"))?;

            let buf_q = create_shared_f32_buffer(&self.device, q)?;
            let buf_k = create_shared_f32_buffer(&self.device, k)?;
            let buf_v = create_shared_f32_buffer(&self.device, v)?;
            let buf_g = create_shared_f32_buffer(&self.device, g)?;
            let buf_alpha = create_shared_f32_buffer(&self.device, alpha)?;
            let buf_beta = create_shared_f32_buffer(&self.device, beta)?;
            let buf_state = create_shared_f32_buffer(&self.device, state)?;
            let y_bytes =
                vg_len
                    .checked_mul(core::mem::size_of::<f32>())
                    .ok_or(CoreError::InvalidLayout(
                        "deltanet output byte size overflow",
                    ))?;
            let buf_y = alloc_shared_buffer(&self.device, y_bytes)?;

            let params = GatedDeltaNetParams {
                num_k_heads: num_k_heads_u32,
                num_v_heads: num_v_heads_u32,
                group_size: group_size_u32,
                k_dim: k_dim_u32,
                v_dim: v_dim_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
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

            let max_tg = self
                .gated_deltanet_pso
                .maxTotalThreadsPerThreadgroup()
                .max(1);
            let tg_x = v_dim.clamp(1, max_tg.min(64));
            let threadgroups = MtlSize {
                width: v_dim.div_ceil(tg_x),
                height: num_v_heads,
                depth: 1,
            };
            let threads_per_tg = MtlSize {
                width: tg_x,
                height: 1,
                depth: 1,
            };
            let params_ptr = core::ptr::from_ref(&params).cast::<c_void>();

            // SAFETY: `encoder` is an active `MTLComputeCommandEncoder` from `cmd_buf`.
            // All buffers and pipeline state remain alive past `waitUntilCompleted()`.
            unsafe {
                let _: () =
                    msg_send![&*encoder, setComputePipelineState: &*self.gated_deltanet_pso];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_q, offset: 0_usize, atIndex: 0_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_k, offset: 0_usize, atIndex: 1_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_v, offset: 0_usize, atIndex: 2_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_g, offset: 0_usize, atIndex: 3_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_alpha, offset: 0_usize, atIndex: 4_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_beta, offset: 0_usize, atIndex: 5_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_state, offset: 0_usize, atIndex: 6_usize];
                let _: () =
                    msg_send![&*encoder, setBuffer: &*buf_y, offset: 0_usize, atIndex: 7_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: params_ptr,
                    length: core::mem::size_of::<GatedDeltaNetParams>(),
                    atIndex: 8_usize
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

            let updated_state = read_shared_output_buffer(&buf_state, state_len)?;
            state.copy_from_slice(&updated_state);
            read_shared_output_buffer(&buf_y, vg_len)
        }
    }

    pub(super) fn exec_q4_0_moe_top_k_gemv(
        x: &[f32],
        q4_expert_slab: &[u8],
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        Qwen4GpuExecutor::global()?.q4_0_moe_top_k_gemv(
            x,
            q4_expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        )
    }

    pub(super) fn exec_partial_rope_f32(
        x: &[f32],
        positions: &[u32],
        num_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        partial_rotary_factor: f32,
        interleaved: bool,
    ) -> CoreResult<Vec<f32>> {
        Qwen4GpuExecutor::global()?.partial_rope_f32(
            x,
            positions,
            num_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            interleaved,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_gated_deltanet_step_f32(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        alpha: &[f32],
        beta: &[f32],
        state: &mut [f32],
        num_k_heads: usize,
        num_v_heads: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        Qwen4GpuExecutor::global()?.gated_deltanet_step_f32(
            q,
            k,
            v,
            g,
            alpha,
            beta,
            state,
            num_k_heads,
            num_v_heads,
            k_dim,
            v_dim,
        )
    }
}

/// Executes sparse Top-K Q4_0 MoE GEMV on Apple Silicon GPU over a contiguous pre-packed
/// `[num_experts, out_dim, num_blocks * 18]` Q4_0 expert slab uploaded without host dequantization.
pub fn gpu_q4_0_moe_top_k_gemv(
    x: &[f32],
    q4_expert_slab: &[u8],
    num_experts: usize,
    expert_ids: &[u32],
    expert_weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_q4_0_moe_top_k_gemv(
            x,
            q4_expert_slab,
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
            q4_expert_slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_q4_0_moe_top_k_gemv requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes Partial RoPE (`rotary_dim = ((head_dim * partial_rotary_factor) & !1)`) on Apple Silicon GPU,
/// supporting both NeoX half-split (`interleaved = false`) and interleaved (`interleaved = true`) modes.
pub fn gpu_partial_rope_f32(
    x: &[f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    partial_rotary_factor: f32,
    interleaved: bool,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_partial_rope_f32(
            x,
            positions,
            num_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            interleaved,
        )
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (
            x,
            positions,
            num_heads,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            interleaved,
        );
        Err(CoreError::Unsupported(
            "gpu_partial_rope_f32 requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes a single Gated DeltaNet FP32 matrix recurrence step on Apple Silicon GPU,
/// updating `state` (`[num_v_heads, k_dim, v_dim]`) in-place and returning `y` (`[num_v_heads, v_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_gated_deltanet_step_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    alpha: &[f32],
    beta: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    k_dim: usize,
    v_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_gated_deltanet_step_f32(
            q,
            k,
            v,
            g,
            alpha,
            beta,
            state,
            num_k_heads,
            num_v_heads,
            k_dim,
            v_dim,
        )
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (
            q,
            k,
            v,
            g,
            alpha,
            beta,
            state,
            num_k_heads,
            num_v_heads,
            k_dim,
            v_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_gated_deltanet_step_f32 requires macOS/iOS with feature = \"metal\"",
        ))
    }
}
