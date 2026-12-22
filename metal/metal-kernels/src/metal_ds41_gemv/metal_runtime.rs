#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLResourceOptions,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::super::{Ds41ResidentLinearRef, MSL_DS41_REAL_GEMV_SOURCE};
use crate::metal_ds41_pipe_msl::MSL_DS41_PHASE2_KERNELS;
use crate::metal_gpu_exec::imp::{
    MtlSize, alloc_shared_buffer, compile_library, pipeline_from_library,
};

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41Fp8Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) scale_cols: u32,
    pub(super) round_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41Mxfp4Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) packed_cols: u32,
    pub(super) scale_cols: u32,
    pub(super) round_bf16: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41Bf16Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) round_bf16: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41WoAFp8Params {
    pub(super) o_groups: u32,
    pub(super) o_rank: u32,
    pub(super) group_in: u32,
    pub(super) scale_cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41WoABf16Params {
    pub(super) o_groups: u32,
    pub(super) o_rank: u32,
    pub(super) group_in: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41ActQuantParams {
    pub(super) len: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41SwiGluParams {
    pub(super) len: u32,
    pub(super) limit: f32,
    pub(super) route_weight: f32,
    pub(super) do_act_quant: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41MoeAccumParams {
    pub(super) dim: u32,
    pub(super) n_routed: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41RmsNormParams {
    pub(super) len: u32,
    pub(super) eps: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41IndexerParams {
    pub(super) avail_k: u32,
    pub(super) q_comp_len: u32,
    pub(super) n_ih: u32,
    pub(super) ihd: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41Ih4Params {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) group_size: u32,
    pub(super) bits_per_4: u32,
    pub(super) words_per_row: u32,
    pub(super) groups_per_row: u32,
    pub(super) round_bf16: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41WoAIh4Params {
    pub(super) o_groups: u32,
    pub(super) o_rank: u32,
    pub(super) group_in: u32,
    pub(super) group_size: u32,
    pub(super) bits_per_4: u32,
    pub(super) words_per_row: u32,
    pub(super) groups_per_row: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41HcDotParams {
    pub(super) flat_len: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41HcSinkhornParams {
    pub(super) base: [f32; 24],
    pub(super) scale: [f32; 3],
    pub(super) _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41HcPreNormParams {
    pub(super) dim: u32,
    pub(super) eps: f32,
    pub(super) pre_offset: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41HcPostParams {
    pub(super) dim: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
    pub(super) _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41RopeHeadsParams {
    pub(super) n_heads: u32,
    pub(super) head_dim: u32,
    pub(super) half_rd: u32,
    pub(super) inverse: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41KvWriteParams {
    pub(super) head_dim: u32,
    pub(super) half_rd: u32,
    pub(super) slot_idx: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41SparseAttnParams {
    pub(super) n_heads: u32,
    pub(super) head_dim: u32,
    pub(super) win_valid: u32,
    pub(super) n_comp: u32,
    pub(super) comp_offset: i32,
    pub(super) comp_len: u32,
    pub(super) half_rd: u32,
    pub(super) scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Ds41GateTopkParams {
    pub(super) n_experts: u32,
    pub(super) top_k: u32,
    pub(super) inv_temp: f32,
    pub(super) routed_scaling: f32,
    pub(super) scoring_mode: u32,
    pub(super) norm_topk_prob: u32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

pub(super) struct ScratchSlot {
    pub(super) buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) cap_bytes: usize,
}

impl ScratchSlot {
    pub(super) fn ensure(
        slot: &mut Option<Self>,
        device: &ProtocolObject<dyn MTLDevice>,
        needed_bytes: usize,
    ) -> CoreResult<()> {
        let need = needed_bytes.max(16);
        let realloc = slot.as_ref().is_none_or(|s| s.cap_bytes < need);
        if realloc {
            let cap = need.next_power_of_two().max(4096);
            let buf = alloc_shared_buffer(device, cap)?;
            *slot = Some(Self {
                buf,
                cap_bytes: cap,
            });
        }
        Ok(())
    }
}

pub(super) struct Ds41MetalScratch {
    pub(super) x: Option<ScratchSlot>,
    pub(super) x_q: Option<ScratchSlot>,
    pub(super) y: Option<ScratchSlot>,
    pub(super) y2: Option<ScratchSlot>,
    pub(super) mid: Option<ScratchSlot>,
    pub(super) mid_q: Option<ScratchSlot>,
    pub(super) q_norm_w: Option<ScratchSlot>,
    pub(super) q_out: Option<ScratchSlot>,
    pub(super) moe_gate: Option<ScratchSlot>,
    pub(super) moe_up: Option<ScratchSlot>,
    pub(super) moe_act: Option<ScratchSlot>,
    pub(super) moe_outs: Option<ScratchSlot>,
    pub(super) idx_q: Option<ScratchSlot>,
    pub(super) idx_w: Option<ScratchSlot>,
    pub(super) idx_scores: Option<ScratchSlot>,
    pub(super) pipe_h4_a: Option<ScratchSlot>,
    pub(super) pipe_h4_b: Option<ScratchSlot>,
    pub(super) pipe_m: Option<ScratchSlot>,
    pub(super) pipe_attn_coeffs: Option<ScratchSlot>,
    pub(super) pipe_ffn_coeffs: Option<ScratchSlot>,
    pub(super) pipe_sincos: Option<ScratchSlot>,
    pub(super) pipe_comp_idxs: Option<ScratchSlot>,
    pub(super) pipe_o_flat: Option<ScratchSlot>,
    pub(super) pipe_o_flat_q: Option<ScratchSlot>,
    pub(super) pipe_gate_raw: Option<ScratchSlot>,
    pub(super) pipe_route_ids: Option<ScratchSlot>,
    pub(super) pipe_route_w: Option<ScratchSlot>,
    pub(super) pipe_dummy: Option<ScratchSlot>,
}

impl Ds41MetalScratch {
    const fn new() -> Self {
        Self {
            x: None,
            x_q: None,
            y: None,
            y2: None,
            mid: None,
            mid_q: None,
            q_norm_w: None,
            q_out: None,
            moe_gate: None,
            moe_up: None,
            moe_act: None,
            moe_outs: None,
            idx_q: None,
            idx_w: None,
            idx_scores: None,
            pipe_h4_a: None,
            pipe_h4_b: None,
            pipe_m: None,
            pipe_attn_coeffs: None,
            pipe_ffn_coeffs: None,
            pipe_sincos: None,
            pipe_comp_idxs: None,
            pipe_o_flat: None,
            pipe_o_flat_q: None,
            pipe_gate_raw: None,
            pipe_route_ids: None,
            pipe_route_w: None,
            pipe_dummy: None,
        }
    }
}

pub(super) struct Ds41MetalRuntime {
    pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(super) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub(super) pso_fp8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_mxfp4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_ih4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_wo_a_fp8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_wo_a_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_wo_a_ih4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_act_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_swiglu_aq: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_moe_accum: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_rmsnorm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_indexer: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_dot: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_sinkhorn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_pre_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_hc_post: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_rope_heads: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_sparse_attn: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) pso_gate_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) scratch: Mutex<Ds41MetalScratch>,
}

// SAFETY: Apple Metal `MTLDevice`, `MTLCommandQueue`, and immutable `MTLComputePipelineState`
// objects are thread-safe by Apple Metal specification; mutable scratch buffers are guarded
// by `Mutex<Ds41MetalScratch>`.
unsafe impl Send for Ds41MetalRuntime {}
unsafe impl Sync for Ds41MetalRuntime {}

pub(super) static DS41_METAL_RUNTIME: OnceLock<Result<Ds41MetalRuntime, String>> = OnceLock::new();

pub(super) fn ds41_runtime() -> CoreResult<&'static Ds41MetalRuntime> {
    let res = DS41_METAL_RUNTIME.get_or_init(|| {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| "no Apple Metal GPU device available".to_string())?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| "failed creating MTLCommandQueue".to_string())?;
        let full_src = format!("{MSL_DS41_REAL_GEMV_SOURCE}\n{MSL_DS41_PHASE2_KERNELS}");
        let lib = compile_library(&device, &full_src).map_err(|e| e.to_string())?;
        let pso_fp8 = pipeline_from_library(&device, &lib, "tv_ds41_fp8_32x32_gemv")
            .map_err(|e| e.to_string())?;
        let pso_mxfp4 = pipeline_from_library(&device, &lib, "tv_ds41_mxfp4_gemv")
            .map_err(|e| e.to_string())?;
        let pso_bf16 =
            pipeline_from_library(&device, &lib, "tv_ds41_bf16_gemv").map_err(|e| e.to_string())?;
        let pso_ih4 = pipeline_from_library(&device, &lib, "tv_ds41_ih4_swar_gemv")
            .map_err(|e| e.to_string())?;
        let pso_wo_a_fp8 = pipeline_from_library(&device, &lib, "tv_ds41_wo_a_grouped_fp8_gemv")
            .map_err(|e| e.to_string())?;
        let pso_wo_a_bf16 = pipeline_from_library(&device, &lib, "tv_ds41_wo_a_grouped_bf16_gemv")
            .map_err(|e| e.to_string())?;
        let pso_wo_a_ih4 = pipeline_from_library(&device, &lib, "tv_ds41_wo_a_grouped_ih4_gemv")
            .map_err(|e| e.to_string())?;
        let pso_act_quant = pipeline_from_library(&device, &lib, "tv_ds41_act_quant_fp8_ue8m0")
            .map_err(|e| e.to_string())?;
        let pso_swiglu_aq = pipeline_from_library(&device, &lib, "tv_ds41_swiglu_actquant_fused")
            .map_err(|e| e.to_string())?;
        let pso_moe_accum = pipeline_from_library(&device, &lib, "tv_ds41_moe_accum_bf16")
            .map_err(|e| e.to_string())?;
        let pso_rmsnorm = pipeline_from_library(&device, &lib, "tv_ds41_rmsnorm_bf16")
            .map_err(|e| e.to_string())?;
        let pso_indexer = pipeline_from_library(&device, &lib, "tv_ds41_indexer_score_fp4")
            .map_err(|e| e.to_string())?;
        let pso_hc_dot = pipeline_from_library(&device, &lib, "tv_ds41_hc_dot24_and_rms")
            .map_err(|e| e.to_string())?;
        let pso_hc_sinkhorn = pipeline_from_library(&device, &lib, "tv_ds41_hc_sinkhorn")
            .map_err(|e| e.to_string())?;
        let pso_hc_pre_norm = pipeline_from_library(&device, &lib, "tv_ds41_hc_pre_and_rmsnorm")
            .map_err(|e| e.to_string())?;
        let pso_hc_post = pipeline_from_library(&device, &lib, "tv_ds41_hc_post_comb_bf16")
            .map_err(|e| e.to_string())?;
        let pso_rope_heads = pipeline_from_library(&device, &lib, "tv_ds41_rope_heads_inplace")
            .map_err(|e| e.to_string())?;
        let pso_kv_write = pipeline_from_library(&device, &lib, "tv_ds41_kv_norm_rope_aq_write")
            .map_err(|e| e.to_string())?;
        let pso_sparse_attn = pipeline_from_library(&device, &lib, "tv_ds41_sparse_attn_64h")
            .map_err(|e| e.to_string())?;
        let pso_gate_topk = pipeline_from_library(&device, &lib, "tv_ds41_gate_topk_route")
            .map_err(|e| e.to_string())?;
        Ok(Ds41MetalRuntime {
            device,
            queue,
            pso_fp8,
            pso_mxfp4,
            pso_bf16,
            pso_ih4,
            pso_wo_a_fp8,
            pso_wo_a_bf16,
            pso_wo_a_ih4,
            pso_act_quant,
            pso_swiglu_aq,
            pso_moe_accum,
            pso_rmsnorm,
            pso_indexer,
            pso_hc_dot,
            pso_hc_sinkhorn,
            pso_hc_pre_norm,
            pso_hc_post,
            pso_rope_heads,
            pso_kv_write,
            pso_sparse_attn,
            pso_gate_topk,
            scratch: Mutex::new(Ds41MetalScratch::new()),
        })
    });
    res.as_ref().map_err(|msg| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "ds41_metal_runtime",
            msg.clone(),
        )
    })
}

/// Zero-copy UMA shared weight buffer backed by a single `MTLBuffer` on Apple Metal.
pub struct Ds41SharedBuffer {
    pub(super) buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) byte_len: usize,
}

// SAFETY: `MTLBuffer` (`StorageModeShared`) is reference-counted and safe to share read-only
// across CPU threads and GPU command queues; mutation requires `&mut self`.
unsafe impl Send for Ds41SharedBuffer {}
unsafe impl Sync for Ds41SharedBuffer {}

impl core::fmt::Debug for Ds41SharedBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Ds41SharedBuffer")
            .field("byte_len", &self.byte_len)
            .field("metal", &true)
            .finish()
    }
}

impl Clone for Ds41SharedBuffer {
    fn clone(&self) -> Self {
        Self::from_bytes(self.as_bytes()).unwrap_or_else(|_| {
            let rt = ds41_runtime().ok();
            if let Some(rt) = rt
                && let Ok(buf) = alloc_shared_buffer(&rt.device, self.byte_len.max(16))
            {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        self.as_bytes().as_ptr(),
                        buf.contents().as_ptr().cast::<u8>(),
                        self.byte_len,
                    );
                }
                return Self {
                    buf,
                    byte_len: self.byte_len,
                };
            }
            Self {
                buf: self.buf.clone(),
                byte_len: self.byte_len,
            }
        })
    }
}

impl Ds41SharedBuffer {
    /// Allocates a single zeroed page-aligned UMA `MTLBuffer` of `byte_len` bytes.
    pub fn alloc_zeroed(byte_len: usize) -> CoreResult<Self> {
        let rt = ds41_runtime()?;
        let alloc_len = byte_len.max(16);
        let buf = rt
            .device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "Ds41SharedBuffer::alloc_zeroed",
                    format!("failed allocating shared MTLBuffer of {alloc_len} bytes"),
                )
            })?;
        Ok(Self { buf, byte_len })
    }

    /// Allocates a UMA `MTLBuffer` and copies `bytes` into it once.
    pub fn from_bytes(bytes: &[u8]) -> CoreResult<Self> {
        let mut sb = Self::alloc_zeroed(bytes.len())?;
        if !bytes.is_empty() {
            sb.as_bytes_mut().copy_from_slice(bytes);
        }
        Ok(sb)
    }

    /// Allocates a UMA `MTLBuffer` from a `u16` slice (native little-endian BF16/FP16).
    pub fn from_u16_slice(data: &[u16]) -> CoreResult<Self> {
        let byte_len = data.len().saturating_mul(2);
        #[allow(unused_mut)]
        let mut sb = Self::alloc_zeroed(byte_len)?;
        if !data.is_empty() {
            #[cfg(target_endian = "little")]
            unsafe {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    sb.buf.contents().as_ptr().cast::<u8>(),
                    byte_len,
                );
            }
            #[cfg(not(target_endian = "little"))]
            {
                let dst = sb.as_bytes_mut();
                for (i, &w) in data.iter().enumerate() {
                    let le = w.to_le_bytes();
                    dst[i * 2] = le[0];
                    dst[i * 2 + 1] = le[1];
                }
            }
        }
        Ok(sb)
    }

    /// Allocates a UMA `MTLBuffer` from a `u32` slice (native little-endian SWAR words).
    pub fn from_u32_slice(data: &[u32]) -> CoreResult<Self> {
        let byte_len = data.len().saturating_mul(4);
        let sb = Self::alloc_zeroed(byte_len)?;
        if !data.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    sb.buf.contents().as_ptr().cast::<u32>(),
                    data.len(),
                );
            }
        }
        Ok(sb)
    }

    /// Allocates a UMA `MTLBuffer` from an `f32` slice (norms, biases, HC weights, KV).
    pub fn from_f32_slice(data: &[f32]) -> CoreResult<Self> {
        let byte_len = data.len().saturating_mul(4);
        let sb = Self::alloc_zeroed(byte_len)?;
        if !data.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    sb.buf.contents().as_ptr().cast::<f32>(),
                    data.len(),
                );
            }
        }
        Ok(sb)
    }

    #[must_use]
    pub fn as_f32_slice(&self) -> &[f32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &[];
        }
        // SAFETY: `MTLBuffer::contents()` is page-aligned (>= 4096 B, hence 4-byte aligned).
        unsafe { core::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<f32>(), n) }
    }

    #[must_use]
    pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &mut [];
        }
        // SAFETY: Page-aligned `MTLBuffer`, exclusive `&mut self`.
        unsafe { core::slice::from_raw_parts_mut(self.buf.contents().as_ptr().cast::<f32>(), n) }
    }

    #[must_use]
    pub fn as_u32_slice(&self) -> &[u32] {
        let n = self.byte_len / 4;
        if n == 0 {
            return &[];
        }
        // SAFETY: Page-aligned `MTLBuffer`.
        unsafe { core::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<u32>(), n) }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    #[must_use]
    pub const fn is_metal_backed(&self) -> bool {
        true
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        if self.byte_len == 0 {
            return &[];
        }
        // SAFETY: `self.buf` was allocated with `>= self.byte_len` bytes in StorageModeShared.
        unsafe {
            core::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<u8>(), self.byte_len)
        }
    }

    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.byte_len == 0 {
            return &mut [];
        }
        // SAFETY: Exclusive `&mut self` guarantees no concurrent CPU or GPU reader.
        unsafe {
            core::slice::from_raw_parts_mut(
                self.buf.contents().as_ptr().cast::<u8>(),
                self.byte_len,
            )
        }
    }

    #[must_use]
    pub fn as_u16_slice(&self) -> &[u16] {
        let n = self.byte_len / 2;
        if n == 0 {
            return &[];
        }
        // SAFETY: `MTLBuffer::contents()` is page-aligned (>= 4096 B, hence 2-byte aligned)
        // and Apple Silicon is little-endian.
        unsafe { core::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<u16>(), n) }
    }

    #[inline]
    pub(crate) fn mtl_buf(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buf
    }
}

#[inline]
pub(super) unsafe fn write_f32_to_buf(buf: &ProtocolObject<dyn MTLBuffer>, src: &[f32]) {
    if !src.is_empty() {
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                buf.contents().as_ptr().cast::<f32>(),
                src.len(),
            );
        }
    }
}

#[inline]
pub(super) unsafe fn read_f32_from_buf(
    buf: &ProtocolObject<dyn MTLBuffer>,
    len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; len];
    if len > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(
                buf.contents().as_ptr().cast::<f32>(),
                out.as_mut_ptr(),
                len,
            );
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_linear_dispatch(
    enc: &AnyObject,
    rt: &Ds41MetalRuntime,
    w: Ds41ResidentLinearRef<'_>,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    y_buf: &ProtocolObject<dyn MTLBuffer>,
    y_off: usize,
    round_bf16: bool,
) {
    let rb = u32::from(round_bf16);
    let x_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(x_buf).cast::<AnyObject>()) };
    let y_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(y_buf).cast::<AnyObject>()) };
    match w {
        Ds41ResidentLinearRef::Fp8Block32 {
            weights,
            scales,
            rows,
            cols,
        } => {
            let pso_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(&*rt.pso_fp8).cast::<AnyObject>()) };
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41Fp8Params {
                rows: rows as u32,
                cols: cols as u32,
                scale_cols: cols.div_ceil(32) as u32,
                round_bf16: rb,
            };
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
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41Fp8Params>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
        Ds41ResidentLinearRef::Mxfp4 {
            packed,
            scales,
            rows,
            cols,
        } => {
            let pso_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(&*rt.pso_mxfp4).cast::<AnyObject>()) };
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(packed.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41Mxfp4Params {
                rows: rows as u32,
                cols: cols as u32,
                packed_cols: (cols / 2) as u32,
                scale_cols: cols.div_ceil(32) as u32,
                round_bf16: rb,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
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
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41Mxfp4Params>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
        Ds41ResidentLinearRef::Bf16 { data, rows, cols } => {
            let pso_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(&*rt.pso_bf16).cast::<AnyObject>()) };
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41Bf16Params {
                rows: rows as u32,
                cols: cols as u32,
                round_bf16: rb,
                _pad: 0,
            };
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
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41Bf16Params>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
        Ds41ResidentLinearRef::Ih4Swar {
            swar_words,
            scales,
            rows,
            cols,
            group_size,
            bits_per_4,
        } => {
            let pso_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(&*rt.pso_ih4).cast::<AnyObject>()) };
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let quads = cols / 4;
            let words_per_row = (quads * usize::from(bits_per_4)).div_ceil(32);
            let groups_per_row = cols.div_ceil(group_size.max(4));
            let params = Ds41Ih4Params {
                rows: rows as u32,
                cols: cols as u32,
                group_size: group_size as u32,
                bits_per_4: u32::from(bits_per_4),
                words_per_row: words_per_row as u32,
                groups_per_row: groups_per_row as u32,
                round_bf16: rb,
                _pad: 0,
            };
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
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41Ih4Params>(),
                    atIndex: 4usize
                ];
                let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
    }
}

pub(super) unsafe fn encode_act_quant_dispatch(
    enc: &AnyObject,
    rt: &Ds41MetalRuntime,
    in_buf: &ProtocolObject<dyn MTLBuffer>,
    in_off: usize,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    out_off: usize,
    len: usize,
) {
    let pso_obj: &AnyObject =
        unsafe { &*(core::ptr::from_ref(&*rt.pso_act_quant).cast::<AnyObject>()) };
    let in_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(in_buf).cast::<AnyObject>()) };
    let out_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(out_buf).cast::<AnyObject>()) };
    let params = Ds41ActQuantParams {
        len: len as u32,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let grid = MtlSize {
        width: len.div_ceil(32),
        height: 1,
        depth: 1,
    };
    let tg = MtlSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    unsafe {
        let _: () = msg_send![enc, setComputePipelineState: pso_obj];
        let _: () = msg_send![enc, setBuffer: in_obj, offset: in_off, atIndex: 0usize];
        let _: () = msg_send![enc, setBuffer: out_obj, offset: out_off, atIndex: 1usize];
        let _: () = msg_send![
            enc,
            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
            length: core::mem::size_of::<Ds41ActQuantParams>(),
            atIndex: 2usize
        ];
        let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
    }
}
