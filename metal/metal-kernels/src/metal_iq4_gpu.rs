//! Native Apple Silicon Metal GPU compute kernels for sparse Top-K MoE GEMV over
//! GGML `IQ4_XS`, `Q4_K`, and `Q6_K` quantized expert slabs, plus pure-Rust host-streaming
//! `IQ4_NL` per-layer token embedding (PLE) row lookup:
//! - `tv_msl_moe_top_k_gemv_iq4_xs`: 136 B / 256 weights (`block_iq4_xs`)
//! - `tv_msl_moe_top_k_gemv_q4_k`: 144 B / 256 weights (`block_q4_K`)
//! - `tv_msl_moe_top_k_gemv_q6_k`: 210 B / 256 weights (`block_q6_K`)
//! - `iq4_nl_lookup_row_f32`: 18 B / 32 weights (`block_iq4_nl`, pure Safe Rust on all targets)
//!
//! When compiled without macOS/iOS `feature = "metal"`, the GPU entry points compile with zero
//! Apple SDK dependencies and deterministically return `CoreError::Unsupported`.

use tensvode_core_error::{CoreError, CoreResult};

/// GGML `IQ4_NL` block element count.
pub const IQ4_NL_BLOCK_ELEMS: usize = 32;
/// GGML `IQ4_NL` block byte size (`half d` + 16 packed nibble bytes).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// GGML super-block element count (`IQ4_XS`, `Q4_K`, `Q6_K`).
pub const QK_K_BLOCK_ELEMS: usize = 256;
/// GGML `IQ4_XS` super-block byte size (`half d`, `uint16_t scales_h`, `uint8_t scales_l[4]`, `uint8_t qs[128]`).
pub const IQ4_XS_BLOCK_BYTES: usize = 136;
/// GGML `Q4_K` super-block byte size (`half d`, `half dmin`, `uint8_t scales[12]`, `uint8_t qs[128]`).
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// GGML `Q6_K` super-block byte size (`uint8_t ql[128]`, `uint8_t qh[64]`, `int8_t scales[16]`, `half d`).
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Exact GGML non-linear 4-bit lookup table shared by `IQ4_NL` and `IQ4_XS`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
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
    f32::from_bits(f32_bits)
}

/// Decodes one GGML `IQ4_NL` row (18 bytes per 32 weights) into `f32`, suitable for
/// host-streaming per-layer token embedding (PLE) n-gram lookups on all platforms.
pub fn iq4_nl_lookup_row_f32(iq4_nl_row_bytes: &[u8], dim: usize) -> CoreResult<Vec<f32>> {
    if dim == 0 || dim % IQ4_NL_BLOCK_ELEMS != 0 {
        return Err(CoreError::InvalidLayout(
            "iq4_nl_lookup_row_f32 dim must be non-zero and divisible by 32",
        ));
    }
    let blocks = dim / IQ4_NL_BLOCK_ELEMS;
    let expected_bytes = blocks
        .checked_mul(IQ4_NL_BLOCK_BYTES)
        .ok_or(CoreError::InvalidLayout(
            "iq4_nl_lookup_row_f32 byte length overflow",
        ))?;
    if iq4_nl_row_bytes.len() != expected_bytes {
        return Err(CoreError::InvalidLayout(
            "iq4_nl_lookup_row_f32 input slice length mismatch",
        ));
    }

    let mut out = vec![0.0_f32; dim];
    for (b, blk) in iq4_nl_row_bytes
        .chunks_exact(IQ4_NL_BLOCK_BYTES)
        .enumerate()
    {
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let base = b * IQ4_NL_BLOCK_ELEMS;
        for j in 0..16 {
            let lo = usize::from(qs[j] & 0x0f);
            let hi = usize::from(qs[j] >> 4);
            out[base + j] = d * f32::from(KVALUES_IQ4NL[lo]);
            out[base + j + 16] = d * f32::from(KVALUES_IQ4NL[hi]);
        }
    }
    Ok(out)
}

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

    use super::{IQ4_XS_BLOCK_BYTES, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K_BLOCK_ELEMS};

    const MAX_RESIDENT_SLAB_ENTRIES: usize = 1024;

    const MSL_IQ4_MOE_GPU_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MoeQuantGemvParams {
    uint in_dim;
    uint out_dim;
    uint blocks_per_row;
    uint top_k;
};

constant char KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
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

// IQ4_XS row dot product: 136 bytes per 256 weights.
// Layout: half d (0..2), uint16_t scales_h (2..4), uint8_t scales_l[4] (4..8), uint8_t qs[128] (8..136).
inline float iq4_xs_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint half_lane = lane & 15u;
    uint sub_off = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 136ul;
        float d = read_f16_le(blk);
        uint scales_h = uint(blk[2u]) | (uint(blk[3u]) << 8u);
        device const uchar* scales_l = blk + 4u;
        device const uchar* qs = blk + 8u;
        uint k_base = b * 256u;

        for (uint pair = 0u; pair < 4u; ++pair) {
            uint ib = pair * 2u + sub_off;
            uint ls_lo = (uint(scales_l[pair]) >> (4u * sub_off)) & 0x0Fu;
            uint ls_hi = ((scales_h >> (2u * ib)) & 0x03u) << 4u;
            int ls = int(ls_lo | ls_hi) - 32;
            float dl = d * float(ls);

            uchar q = qs[ib * 16u + half_lane];
            float w_lo = float(KVALUES_IQ4NL[q & 0x0Fu]);
            float w_hi = float(KVALUES_IQ4NL[q >> 4u]);

            uint idx_lo = k_base + ib * 32u + half_lane;
            uint idx_hi = idx_lo + 16u;

            float sub = 0.0f;
            if (idx_lo < in_dim) {
                sub = fma(w_lo, X[idx_lo], sub);
            }
            if (idx_hi < in_dim) {
                sub = fma(w_hi, X[idx_hi], sub);
            }
            acc = fma(dl, sub, acc);
        }
    }
    return simd_sum(acc);
}

// Q4_K row dot product: 144 bytes per 256 weights.
// Layout: half d (0..2), half dmin (2..4), uint8_t scales[12] (4..16), uint8_t qs[128] (16..144).
inline float q4_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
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

            if (idx_lo < in_dim) {
                float w_lo = fma(d1, float(q & 0x0Fu), -min1);
                acc = fma(w_lo, X[idx_lo], acc);
            }
            if (idx_hi < in_dim) {
                float w_hi = fma(d2, float(q >> 4u), -min2);
                acc = fma(w_hi, X[idx_hi], acc);
            }
        }
    }
    return simd_sum(acc);
}

// Q6_K row dot product: 210 bytes per 256 weights.
// Layout: uint8_t ql[128] (0..128), uint8_t qh[64] (128..192), int8_t scales[16] (192..208), half d (208..210).
inline float q6_k_row_dot(
    device const float* X,
    device const uchar* row_ptr,
    uint blocks,
    uint in_dim,
    uint lane)
{
    uint is = lane >> 4u;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 210ul;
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
            if (i0 < in_dim) {
                sub = fma(s0 * float(q1), X[i0], sub);
            }
            if (i1 < in_dim) {
                sub = fma(s2 * float(q2), X[i1], sub);
            }
            if (i2 < in_dim) {
                sub = fma(s4 * float(q3), X[i2], sub);
            }
            if (i3 < in_dim) {
                sub = fma(s6 * float(q4), X[i3], sub);
            }
            acc = fma(d, sub, acc);
        }
    }
    return simd_sum(acc);
}

// 1) Sparse Top-K MoE IQ4_XS GEMV over [num_experts, out_dim, blocks * 136].
kernel void tv_msl_moe_top_k_gemv_iq4_xs(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertWeights [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant MoeQuantGemvParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_bytes = ulong(blocks) * 136ul;
    ulong expert_bytes = ulong(params.out_dim) * row_bytes;
    float total = 0.0f;

    for (uint e = 0u; e < params.top_k; ++e) {
        uint eid = ExpertIds[e];
        float weight = ExpertWeights[e];
        ulong row_off = ulong(eid) * expert_bytes + ulong(col) * row_bytes;
        float expert_dot = iq4_xs_row_dot(X, Slab + row_off, blocks, params.in_dim, lane);
        if (lane == 0u) {
            total = fma(weight, expert_dot, total);
        }
    }

    if (lane == 0u) {
        Out[col] = total;
    }
}

// 2) Sparse Top-K MoE Q4_K GEMV over [num_experts, out_dim, blocks * 144].
kernel void tv_msl_moe_top_k_gemv_q4_k(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertWeights [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant MoeQuantGemvParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_bytes = ulong(blocks) * 144ul;
    ulong expert_bytes = ulong(params.out_dim) * row_bytes;
    float total = 0.0f;

    for (uint e = 0u; e < params.top_k; ++e) {
        uint eid = ExpertIds[e];
        float weight = ExpertWeights[e];
        ulong row_off = ulong(eid) * expert_bytes + ulong(col) * row_bytes;
        float expert_dot = q4_k_row_dot(X, Slab + row_off, blocks, params.in_dim, lane);
        if (lane == 0u) {
            total = fma(weight, expert_dot, total);
        }
    }

    if (lane == 0u) {
        Out[col] = total;
    }
}

// 3) Sparse Top-K MoE Q6_K GEMV over [num_experts, out_dim, blocks * 210].
kernel void tv_msl_moe_top_k_gemv_q6_k(
    device const float* X [[buffer(0)]],
    device const uchar* Slab [[buffer(1)]],
    device const uint* ExpertIds [[buffer(2)]],
    device const float* ExpertWeights [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant MoeQuantGemvParams& params [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint col = tgid.x * 4u + tptg.y;
    if (col >= params.out_dim) {
        return;
    }

    uint blocks = params.blocks_per_row;
    ulong row_bytes = ulong(blocks) * 210ul;
    ulong expert_bytes = ulong(params.out_dim) * row_bytes;
    float total = 0.0f;

    for (uint e = 0u; e < params.top_k; ++e) {
        uint eid = ExpertIds[e];
        float weight = ExpertWeights[e];
        ulong row_off = ulong(eid) * expert_bytes + ulong(col) * row_bytes;
        float expert_dot = q6_k_row_dot(X, Slab + row_off, blocks, params.in_dim, lane);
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
    struct MoeQuantGemvParams {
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

    struct Iq4MoeGpuExecutor {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        moe_iq4_xs_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_q4_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_q6_k_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        slab_cache: Mutex<BoundedSlabCache>,
    }

    // SAFETY: Apple Metal `MTLDevice`, `MTLCommandQueue`, `MTLBuffer`, and
    // `MTLComputePipelineState` are thread-safe. Mutable slab cache state is guarded by `Mutex`.
    unsafe impl Send for Iq4MoeGpuExecutor {}
    // SAFETY: See `Send` justification above; all mutable state is synchronized via `Mutex`.
    unsafe impl Sync for Iq4MoeGpuExecutor {}

    static GLOBAL_IQ4_MOE_EXECUTOR: OnceLock<Result<Iq4MoeGpuExecutor, CoreError>> =
        OnceLock::new();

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

    impl Iq4MoeGpuExecutor {
        fn new() -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLDevice::newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_IQ4_MOE_GPU_SOURCE)?;
            let moe_iq4_xs_pso =
                pipeline_from_library(&device, &lib, "tv_msl_moe_top_k_gemv_iq4_xs")?;
            let moe_q4_k_pso = pipeline_from_library(&device, &lib, "tv_msl_moe_top_k_gemv_q4_k")?;
            let moe_q6_k_pso = pipeline_from_library(&device, &lib, "tv_msl_moe_top_k_gemv_q6_k")?;

            Ok(Self {
                device,
                queue,
                moe_iq4_xs_pso,
                moe_q4_k_pso,
                moe_q6_k_pso,
                slab_cache: Mutex::new(BoundedSlabCache::new(MAX_RESIDENT_SLAB_ENTRIES)),
            })
        }

        fn global() -> CoreResult<&'static Self> {
            match GLOBAL_IQ4_MOE_EXECUTOR.get_or_init(Self::new) {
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
        fn dispatch_moe_gemv(
            &self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            block_bytes: usize,
            x: &[f32],
            slab: &[u8],
            num_experts: usize,
            expert_ids: &[u32],
            expert_weights: &[f32],
            in_dim: usize,
            out_dim: usize,
        ) -> CoreResult<Vec<f32>> {
            if in_dim == 0 || out_dim == 0 || num_experts == 0 {
                return Err(CoreError::InvalidLayout(
                    "MoE quantized GPU GEMV dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim || expert_ids.len() != expert_weights.len() {
                return Err(CoreError::InvalidLayout(
                    "MoE quantized GPU GEMV input length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let expected_slab_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(block_bytes))
                .ok_or(CoreError::InvalidLayout(
                    "MoE quantized GPU GEMV slab byte size overflow",
                ))?;
            if slab.len() != expected_slab_bytes {
                return Err(CoreError::InvalidLayout(
                    "MoE quantized GPU GEMV slab length mismatch",
                ));
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(CoreError::InvalidLayout(
                        "MoE quantized GPU GEMV expert_id out of range",
                    ));
                }
            }
            if expert_ids.is_empty() {
                return Ok(vec![0.0_f32; out_dim]);
            }

            let buf_slab = self.get_or_upload_slab(slab)?;
            self.dispatch_moe_gemv_on_buffer(
                pso,
                block_bytes,
                x,
                &buf_slab,
                slab.len(),
                num_experts,
                expert_ids,
                expert_weights,
                in_dim,
                out_dim,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_moe_gemv_on_buffer(
            &self,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            block_bytes: usize,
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
                    "MoE quantized GPU GEMV dimensions must be non-zero",
                ));
            }
            if x.len() != in_dim || expert_ids.len() != expert_weights.len() {
                return Err(CoreError::InvalidLayout(
                    "MoE quantized GPU GEMV input length mismatch",
                ));
            }
            let blocks_per_row = in_dim.div_ceil(QK_K_BLOCK_ELEMS);
            let expected_slab_bytes = num_experts
                .checked_mul(out_dim)
                .and_then(|v| v.checked_mul(blocks_per_row))
                .and_then(|v| v.checked_mul(block_bytes))
                .ok_or(CoreError::InvalidLayout(
                    "MoE quantized GPU GEMV slab byte size overflow",
                ))?;
            if slab_byte_len < expected_slab_bytes {
                return Err(CoreError::InvalidLayout(
                    "MoE quantized GPU GEMV slab length mismatch",
                ));
            }
            for &eid in expert_ids {
                if (eid as usize) >= num_experts {
                    return Err(CoreError::InvalidLayout(
                        "MoE quantized GPU GEMV expert_id out of range",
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

            let params = MoeQuantGemvParams {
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
                    length: core::mem::size_of::<MoeQuantGemvParams>(),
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

    /// Persistent unified-memory `MTLBuffer` backing a bounded `DeviceExpertMap` slab.
    pub(crate) struct SharedMetalSlabBuffer {
        buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        byte_len: usize,
    }

    // SAFETY: Apple Silicon `StorageModeShared` `MTLBuffer` is safe to transfer and access across
    // threads under external `&mut` synchronization in `DeviceExpertMap`.
    unsafe impl Send for SharedMetalSlabBuffer {}
    // SAFETY: Shared references only inspect immutable metadata or are synchronized by callers.
    unsafe impl Sync for SharedMetalSlabBuffer {}

    impl SharedMetalSlabBuffer {
        pub(crate) fn alloc(byte_len: usize) -> CoreResult<Self> {
            let exec = Iq4MoeGpuExecutor::global()?;
            let buf = alloc_shared_buffer(&exec.device, byte_len)?;
            Ok(Self { buf, byte_len })
        }

        pub(crate) fn write_at(&mut self, offset: usize, src: &[u8]) -> CoreResult<()> {
            let end = offset
                .checked_add(src.len())
                .ok_or(CoreError::InvalidLayout(
                    "SharedMetalSlabBuffer write offset overflow",
                ))?;
            if end > self.byte_len {
                return Err(CoreError::InvalidLayout(
                    "SharedMetalSlabBuffer write extends past allocated slab",
                ));
            }
            if src.is_empty() {
                return Ok(());
            }
            let dst_base = self.buf.contents().as_ptr().cast::<u8>();
            // SAFETY: `self.buf` is a `StorageModeShared` allocation of `self.byte_len` bytes,
            // `end <= self.byte_len` is verified above, and `&mut self` guarantees exclusive write access.
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), dst_base.add(offset), src.len());
            }
            Ok(())
        }

        pub(crate) fn zero_range(&mut self, offset: usize, len: usize) {
            let Some(end) = offset.checked_add(len) else {
                return;
            };
            if end > self.byte_len || len == 0 {
                return;
            }
            let dst_base = self.buf.contents().as_ptr().cast::<u8>();
            // SAFETY: `end <= self.byte_len` verified above and `&mut self` guarantees exclusive access.
            unsafe {
                core::ptr::write_bytes(dst_base.add(offset), 0, len);
            }
        }

        pub(crate) fn as_mtl_buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
            &self.buf
        }

        pub(crate) const fn byte_len(&self) -> usize {
            self.byte_len
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) enum MoeQuantKind {
        Iq4Xs,
        Q4K,
        Q6K,
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_moe_top_k_gemv_on_buffer(
        kind: MoeQuantKind,
        x: &[f32],
        slab: &SharedMetalSlabBuffer,
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let exec = Iq4MoeGpuExecutor::global()?;
        let (pso, block_bytes) = match kind {
            MoeQuantKind::Iq4Xs => (&exec.moe_iq4_xs_pso, IQ4_XS_BLOCK_BYTES),
            MoeQuantKind::Q4K => (&exec.moe_q4_k_pso, Q4_K_BLOCK_BYTES),
            MoeQuantKind::Q6K => (&exec.moe_q6_k_pso, Q6_K_BLOCK_BYTES),
        };
        exec.dispatch_moe_gemv_on_buffer(
            pso,
            block_bytes,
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
    pub(super) fn exec_moe_top_k_gemv(
        kind: MoeQuantKind,
        x: &[f32],
        slab: &[u8],
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let exec = Iq4MoeGpuExecutor::global()?;
        let (pso, block_bytes) = match kind {
            MoeQuantKind::Iq4Xs => (&exec.moe_iq4_xs_pso, IQ4_XS_BLOCK_BYTES),
            MoeQuantKind::Q4K => (&exec.moe_q4_k_pso, Q4_K_BLOCK_BYTES),
            MoeQuantKind::Q6K => (&exec.moe_q6_k_pso, Q6_K_BLOCK_BYTES),
        };
        exec.dispatch_moe_gemv(
            pso,
            block_bytes,
            x,
            slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        )
    }
}

/// Executes sparse Top-K MoE GEMV on Apple Silicon GPU directly over a contiguous
/// `[num_experts, out_dim, num_blocks * 136]` GGML `IQ4_XS` expert slab without host dequantization.
#[allow(clippy::too_many_arguments)]
pub fn gpu_moe_top_k_gemv_iq4_xs(
    x: &[f32],
    slab: &[u8],
    num_experts: usize,
    expert_ids: &[u32],
    expert_weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_moe_top_k_gemv(
            imp::MoeQuantKind::Iq4Xs,
            x,
            slab,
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
            slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_moe_top_k_gemv_iq4_xs requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes sparse Top-K MoE GEMV on Apple Silicon GPU directly over a contiguous
/// `[num_experts, out_dim, num_blocks * 144]` GGML `Q4_K` expert slab without host dequantization.
#[allow(clippy::too_many_arguments)]
pub fn gpu_moe_top_k_gemv_q4_k(
    x: &[f32],
    slab: &[u8],
    num_experts: usize,
    expert_ids: &[u32],
    expert_weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_moe_top_k_gemv(
            imp::MoeQuantKind::Q4K,
            x,
            slab,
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
            slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_moe_top_k_gemv_q4_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

/// Executes sparse Top-K MoE GEMV on Apple Silicon GPU directly over a contiguous
/// `[num_experts, out_dim, num_blocks * 210]` GGML `Q6_K` expert slab without host dequantization.
#[allow(clippy::too_many_arguments)]
pub fn gpu_moe_top_k_gemv_q6_k(
    x: &[f32],
    slab: &[u8],
    num_experts: usize,
    expert_ids: &[u32],
    expert_weights: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> CoreResult<Vec<f32>> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        imp::exec_moe_top_k_gemv(
            imp::MoeQuantKind::Q6K,
            x,
            slab,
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
            slab,
            num_experts,
            expert_ids,
            expert_weights,
            in_dim,
            out_dim,
        );
        Err(CoreError::Unsupported(
            "gpu_moe_top_k_gemv_q6_k requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn iq4_nl_lookup_row_f32_decodes_exact_ggml_table() {
        // 1 block of 32 weights = 18 bytes; d = 0.5 (f16 bits = 0x3800)
        let mut raw = vec![0_u8; 72]; // dim = 128 -> 4 blocks
        let d_bits: u16 = 0x3800; // 0.5_f16
        for b in 0..4 {
            let off = b * 18;
            raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for j in 0..16 {
                let lo = ((b * 3 + j) & 0x0f) as u8;
                let hi = ((b * 5 + j + 7) & 0x0f) as u8;
                raw[off + 2 + j] = lo | (hi << 4);
            }
        }
        let decoded = iq4_nl_lookup_row_f32(&raw, 128).unwrap();
        assert_eq!(decoded.len(), 128);
        for b in 0..4 {
            for j in 0..16 {
                let lo = (b * 3 + j) & 0x0f;
                let hi = (b * 5 + j + 7) & 0x0f;
                let exp_lo = 0.5_f32 * f32::from(KVALUES_IQ4NL[lo]);
                let exp_hi = 0.5_f32 * f32::from(KVALUES_IQ4NL[hi]);
                assert!((decoded[b * 32 + j] - exp_lo).abs() < 1e-6);
                assert!((decoded[b * 32 + j + 16] - exp_hi).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn iq4_nl_lookup_row_f32_rejects_invalid_layout() {
        assert!(iq4_nl_lookup_row_f32(&[], 0).is_err());
        assert!(iq4_nl_lookup_row_f32(&[0_u8; 18], 31).is_err());
        assert!(iq4_nl_lookup_row_f32(&[0_u8; 17], 32).is_err());
    }
}
