//! GPU-resident NVIDIA CUDA autoregressive Transformer decode session (SM70 Volta V100 through
//! SM120 Blackwell), compiled zero-SDK at runtime via `DynamicNvrtc` (or `nvcc --ptx` fallback).
//!
//! Uploads all Transformer weights once as transposed `[out_features, in_features]` FP16 or
//! 128B-coalesced split-array `Q4_0` device buffers, pre-allocates all activation scratch buffers
//! and per-layer FP16 KV caches, and captures the entire multi-layer decode forward pass into
//! replayable CUDA Graphs (`cuGraphLaunch`) so each generated token executes in a single GPU launch.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_resident_prefill::CudaPrefillState;
use crate::cuda_resident_quant::{
    CUDA_NVFP4_BLOCK_ELEMS, pack_f32_transposed_to_fp8_e4m3, pack_f32_transposed_to_nvfp4_split,
};
use crate::cuda_resident_quant_src::CUDA_RESIDENT_QUANT_EXT_SOURCE;
use crate::cuda_resident_src::CUDA_RESIDENT_SM70_SOURCE;

/// Number of weights per Q4_0 block.
pub const CUDA_Q4_0_BLOCK_ELEMS: usize = 32;
/// Byte size of one packed Q4_0 block (2-byte FP16 scale + 16 packed nibble bytes).
pub const CUDA_Q4_0_BLOCK_BYTES: usize = 18;

/// Weight storage precision for resident CUDA linear projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CudaResidentPrecision {
    #[default]
    Fp16,
    Q4_0,
    /// Split-array `Q4_0` weights with on-the-fly `Q8_1` activation quantization and `dp4a.s32.s32`.
    Q4_0Dp4a,
    /// `FP8 E4M3FN` weights (1 byte/weight, `uint4` 16-weight loads) with per-row FP32 scales.
    Fp8E4M3,
    /// Blackwell `NVFP4` (`E2M1` 4-bit weights + 16-element `FP8 E4M3` micro-block scales).
    Nvfp4,
}

/// Architecture specification for [`CudaResidentDecodeSession`].
#[derive(Clone, Debug, PartialEq)]
pub struct CudaResidentSpec {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl CudaResidentSpec {
    pub fn validate(&self) -> CoreResult<()> {
        if self.vocab_size == 0
            || self.hidden_dim == 0
            || self.num_layers == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.ffn_dim == 0
            || self.max_seq_len == 0
        {
            return Err(CoreError::InvalidLayout(
                "CudaResidentSpec dimensions must all be non-zero",
            ));
        }
        if self.head_dim % 2 != 0 || self.head_dim > 256 {
            return Err(CoreError::InvalidLayout(
                "CudaResidentSpec requires even head_dim <= 256",
            ));
        }
        if self.num_q_heads % self.num_kv_heads != 0 {
            return Err(CoreError::InvalidLayout(
                "CudaResidentSpec requires num_q_heads divisible by num_kv_heads",
            ));
        }
        if self.rope_theta <= 0.0 || !self.rope_theta.is_finite() {
            return Err(CoreError::Config(
                "CudaResidentSpec requires finite positive rope_theta",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

/// Borrowed host FP32 weight slices for one Transformer layer (`[in, out]` row-major projections).
#[derive(Clone, Copy, Debug)]
pub struct CudaResidentLayerWeightsRef<'a> {
    pub attn_norm: &'a [f32],
    pub q_w: &'a [f32],
    pub k_w: &'a [f32],
    pub v_w: &'a [f32],
    pub o_w: &'a [f32],
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub gate_w: &'a [f32],
    pub up_w: &'a [f32],
    pub down_w: &'a [f32],
}

/// IEEE-754 binary32 -> binary16 bit conversion (round-to-nearest-even).
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        return sign | (mant as u16);
    }
    let rounded = (frac + 0x0000_0FFF + ((frac >> 13) & 1)) >> 13;
    if rounded == 0x400 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | (rounded as u16)
}

/// Converts a host FP32 slice directly to little-endian FP16 bytes (no transpose).
#[must_use]
pub fn pack_f32_to_f16_le(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len().saturating_mul(2));
    for &v in src {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

/// Multi-threaded cache-blocked transpose of `[in_features, out_features]` FP32 weights into
/// `[out_features, in_features]` little-endian FP16 bytes.
#[must_use]
pub fn pack_f32_transposed_to_f16_le(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
) -> Vec<u8> {
    let total = in_features.saturating_mul(out_features);
    let mut bytes = vec![0_u8; total.saturating_mul(2)];
    if total == 0 {
        return bytes;
    }
    let row_bytes = in_features.saturating_mul(2);
    let threads = if total >= 262_144 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
            .min(out_features.max(1))
    } else {
        1
    };
    let cols_per_thread = out_features.div_ceil(threads);
    std::thread::scope(|s| {
        for (tid, chunk) in bytes.chunks_mut(cols_per_thread * row_bytes).enumerate() {
            let c_start = tid * cols_per_thread;
            let c_count = chunk.len() / row_bytes;
            s.spawn(move || {
                const TILE: usize = 32;
                let mut r0 = 0_usize;
                while r0 < in_features {
                    let r_end = (r0 + TILE).min(in_features);
                    let mut lc0 = 0_usize;
                    while lc0 < c_count {
                        let lc_end = (lc0 + TILE).min(c_count);
                        for r in r0..r_end {
                            let src_row = &weight_in_out[r * out_features + c_start..];
                            for (lc, &val) in src_row.iter().enumerate().take(lc_end).skip(lc0) {
                                let bits = f32_to_f16_bits(val).to_le_bytes();
                                let off = lc * row_bytes + r * 2;
                                chunk[off] = bits[0];
                                chunk[off + 1] = bits[1];
                            }
                        }
                        lc0 += TILE;
                    }
                    r0 += TILE;
                }
            });
        }
    });
    bytes
}

/// Multi-threaded transpose of `[in_features, out_features]` FP32 weights into 128B-coalesced
/// split-array `Q4_0`:
/// - `scales_bytes`: `[out_features, blocks_per_row]` little-endian FP16 scales
/// - `qs_bytes`: `[out_features, blocks_per_row * 16]` packed nibble bytes (4-byte aligned words)
#[must_use]
pub fn pack_f32_transposed_to_q4_0_split(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
) -> (Vec<u8>, Vec<u8>) {
    if in_features == 0 || out_features == 0 {
        return (Vec::new(), Vec::new());
    }
    let blocks_per_row = in_features.div_ceil(CUDA_Q4_0_BLOCK_ELEMS);
    let sc_row_bytes = blocks_per_row.saturating_mul(2);
    let qs_row_bytes = blocks_per_row.saturating_mul(16);
    let mut scales_bytes = vec![0_u8; out_features.saturating_mul(sc_row_bytes)];
    let mut qs_bytes = vec![0_u8; out_features.saturating_mul(qs_row_bytes)];

    let total = in_features.saturating_mul(out_features);
    let threads = if total >= 262_144 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
            .min(out_features.max(1))
    } else {
        1
    };
    let cols_per_thread = out_features.div_ceil(threads);
    std::thread::scope(|s| {
        for (tid, (sc_chunk, qs_chunk)) in scales_bytes
            .chunks_mut(cols_per_thread * sc_row_bytes)
            .zip(qs_bytes.chunks_mut(cols_per_thread * qs_row_bytes))
            .enumerate()
        {
            let c_start = tid * cols_per_thread;
            let c_count = sc_chunk.len() / sc_row_bytes;
            s.spawn(move || {
                let mut tile_vals = vec![0.0_f32; CUDA_Q4_0_BLOCK_ELEMS * 64];
                for b in 0..blocks_per_row {
                    let k_base = b * CUDA_Q4_0_BLOCK_ELEMS;
                    let k_len = (in_features - k_base).min(CUDA_Q4_0_BLOCK_ELEMS);
                    let mut lc0 = 0_usize;
                    while lc0 < c_count {
                        let c_len = (c_count - lc0).min(64);
                        for j in 0..k_len {
                            let src = &weight_in_out[(k_base + j) * out_features + c_start + lc0..];
                            for ci in 0..c_len {
                                tile_vals[ci * CUDA_Q4_0_BLOCK_ELEMS + j] = src[ci];
                            }
                        }
                        if k_len < CUDA_Q4_0_BLOCK_ELEMS {
                            for ci in 0..c_len {
                                for j in k_len..CUDA_Q4_0_BLOCK_ELEMS {
                                    tile_vals[ci * CUDA_Q4_0_BLOCK_ELEMS + j] = 0.0;
                                }
                            }
                        }
                        for ci in 0..c_len {
                            let lc = lc0 + ci;
                            let vals = &tile_vals
                                [ci * CUDA_Q4_0_BLOCK_ELEMS..(ci + 1) * CUDA_Q4_0_BLOCK_ELEMS];
                            let mut max_abs = 0.0_f32;
                            for &v in vals {
                                let a = v.abs();
                                if a > max_abs {
                                    max_abs = a;
                                }
                            }
                            let d = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
                            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                            let d_le = f32_to_f16_bits(d).to_le_bytes();
                            let sc_off = lc * sc_row_bytes + b * 2;
                            sc_chunk[sc_off] = d_le[0];
                            sc_chunk[sc_off + 1] = d_le[1];
                            let qs_dst = &mut qs_chunk[lc * qs_row_bytes + b * 16..];
                            for j in 0..16 {
                                let q_lo =
                                    ((vals[j] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                                let q_hi = ((vals[j + 16] * inv_d).round().clamp(-8.0, 7.0) as i32
                                    + 8) as u8;
                                qs_dst[j] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
                            }
                        }
                        lc0 += c_len;
                    }
                }
            });
        }
    });
    (scales_bytes, qs_bytes)
}

fn f32_slice_to_le_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len().saturating_mul(4));
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(crate) struct ResidentCudaFuncs {
    embed_f16: usize,
    pub(crate) rmsnorm_1row: usize,
    add_rmsnorm_1row: usize,
    gemv_f16_bias: usize,
    gemv_swiglu_f16: usize,
    gemv_q4_0_bias: usize,
    gemv_swiglu_q4_0: usize,
    quantize_x_q8_1: usize,
    gemv_q4_0_dp4a_bias: usize,
    gemv_swiglu_q4_0_dp4a: usize,
    gemv_fp8_bias: usize,
    gemv_swiglu_fp8: usize,
    gemv_nvfp4_bias: usize,
    gemv_swiglu_nvfp4: usize,
    rope_kv_write_f16: usize,
    gqa_decode_f16kv: usize,
    gqa_splitkv_part1: usize,
    gqa_splitkv_reduce: usize,
    argmax_f32: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct DeviceWeightMatrix {
    /// For FP16: weight buffer. For Q4_0: FP16 scales buffer.
    pub(crate) primary: u64,
    /// For FP16: 0. For Q4_0: 4-byte-aligned packed nibble `qs` buffer.
    pub(crate) aux: u64,
}

pub(crate) struct DeviceLayerBuffers {
    pub(crate) attn_norm: u64,
    /// Fused `[q_dim + 2 * kv_dim, hidden_dim]` projection.
    pub(crate) qkv_w: DeviceWeightMatrix,
    /// Optional fused `[q_dim + 2 * kv_dim]` bias (`0` if Q, K, V all have no bias).
    pub(crate) qkv_bias: u64,
    pub(crate) o_w: DeviceWeightMatrix,
    pub(crate) ffn_norm: u64,
    pub(crate) gate_w: DeviceWeightMatrix,
    pub(crate) up_w: DeviceWeightMatrix,
    pub(crate) down_w: DeviceWeightMatrix,
    pub(crate) k_cache: u64,
    pub(crate) v_cache: u64,
}

/// Persistent GPU-resident CUDA decode session holding all weights, KV cache, scratch buffers,
/// and single-launch captured CUDA Graphs on a live NVIDIA GPU (`SM70` V100 through `SM120`).
pub struct CudaResidentDecodeSession {
    pub(crate) driver: Arc<DynamicCudaDriver>,
    pub(crate) primary_ctx: usize,
    pub(crate) sm: SmVersion,
    pub(crate) precision: CudaResidentPrecision,
    pub(crate) spec: CudaResidentSpec,
    pub(crate) kv_capacity: usize,
    pub(crate) stream: usize,
    module: usize,
    pub(crate) funcs: ResidentCudaFuncs,
    compiler_used: String,
    vram_bytes: usize,
    allocations: Vec<u64>,
    pub(crate) d_embed: u64,
    pub(crate) d_final_norm: u64,
    pub(crate) d_lm_head: DeviceWeightMatrix,
    pub(crate) d_inv_freqs: u64,
    pub(crate) d_zero_bias: u64,
    d_step_state: u64,
    pub(crate) layers: Vec<DeviceLayerBuffers>,
    d_hidden: u64,
    pub(crate) d_normed: u64,
    d_qkv: u64,
    d_attn_out: u64,
    d_o_out: u64,
    d_gate: u64,
    d_logits: u64,
    d_argmax: u64,
    d_xq_qs: u64,
    d_xq_d: u64,
    d_xq_sub_sum: u64,
    d_split_m: u64,
    d_split_l: u64,
    d_split_acc: u64,
    split_kv_splits: u32,
    graph_exec_logits: usize,
    graph_exec_argmax: usize,
    pub(crate) prefill_state: Option<CudaPrefillState>,
}

// SAFETY: Every GPU pointer/stream/module/graph handle belongs exclusively to this session, and
// every mutable method re-binds `primary_ctx` to the calling OS thread before CUDA Driver calls.
unsafe impl Send for CudaResidentDecodeSession {}

impl Drop for CudaResidentDecodeSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
        if let Some(mut pf) = self.prefill_state.take() {
            pf.destroy(&self.driver);
        }
        self.driver.graph_exec_destroy(self.graph_exec_argmax);
        self.driver.graph_exec_destroy(self.graph_exec_logits);
        for &dptr in &self.allocations {
            let _ = self.driver.free_device_bytes(dptr);
        }
        self.driver.unload_module(self.module);
        self.driver.destroy_stream(self.stream);
    }
}

struct AllocTracker<'a> {
    driver: &'a DynamicCudaDriver,
    stream: usize,
    ptrs: Vec<u64>,
    total_bytes: usize,
}

impl<'a> AllocTracker<'a> {
    fn new(driver: &'a DynamicCudaDriver, stream: usize) -> Self {
        Self {
            driver,
            stream,
            ptrs: Vec::new(),
            total_bytes: 0,
        }
    }

    fn alloc_zeroed(&mut self, byte_len: usize) -> CoreResult<u64> {
        let sz = byte_len.max(256);
        let dptr = self.driver.alloc_device_bytes(sz)?;
        self.ptrs.push(dptr);
        self.total_bytes = self.total_bytes.saturating_add(sz);
        self.driver.memset_d8_async(dptr, 0, sz, self.stream)?;
        Ok(dptr)
    }

    fn upload_bytes(&mut self, bytes: &[u8]) -> CoreResult<u64> {
        let sz = bytes.len().max(256);
        let dptr = self.driver.alloc_device_bytes(sz)?;
        self.ptrs.push(dptr);
        self.total_bytes = self.total_bytes.saturating_add(sz);
        if !bytes.is_empty() {
            self.driver.memcpy_htod_async(dptr, bytes, self.stream)?;
        }
        Ok(dptr)
    }

    fn upload_f32(&mut self, vals: &[f32]) -> CoreResult<u64> {
        self.upload_bytes(&f32_slice_to_le_bytes(vals))
    }

    fn upload_linear(
        &mut self,
        w_in_out: &[f32],
        in_dim: usize,
        out_dim: usize,
        precision: CudaResidentPrecision,
    ) -> CoreResult<DeviceWeightMatrix> {
        match precision {
            CudaResidentPrecision::Fp16 => {
                let encoded = pack_f32_transposed_to_f16_le(w_in_out, in_dim, out_dim);
                let primary = self.upload_bytes(&encoded)?;
                Ok(DeviceWeightMatrix { primary, aux: 0 })
            }
            CudaResidentPrecision::Q4_0 | CudaResidentPrecision::Q4_0Dp4a => {
                let (scales, qs) = pack_f32_transposed_to_q4_0_split(w_in_out, in_dim, out_dim);
                let primary = self.upload_bytes(&scales)?;
                let aux = self.upload_bytes(&qs)?;
                Ok(DeviceWeightMatrix { primary, aux })
            }
            CudaResidentPrecision::Fp8E4M3 => {
                let (fp8, scales) = pack_f32_transposed_to_fp8_e4m3(w_in_out, in_dim, out_dim);
                let primary = self.upload_bytes(&fp8)?;
                let aux = self.upload_bytes(&scales)?;
                Ok(DeviceWeightMatrix { primary, aux })
            }
            CudaResidentPrecision::Nvfp4 => {
                let (scales, qs) = pack_f32_transposed_to_nvfp4_split(w_in_out, in_dim, out_dim);
                let primary = self.upload_bytes(&scales)?;
                let aux = self.upload_bytes(&qs)?;
                Ok(DeviceWeightMatrix { primary, aux })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_fused_qkv(
        &mut self,
        q_w: &[f32],
        k_w: &[f32],
        v_w: &[f32],
        in_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        precision: CudaResidentPrecision,
    ) -> CoreResult<DeviceWeightMatrix> {
        match precision {
            CudaResidentPrecision::Fp16 => {
                let mut combined = pack_f32_transposed_to_f16_le(q_w, in_dim, q_dim);
                combined.extend_from_slice(&pack_f32_transposed_to_f16_le(k_w, in_dim, kv_dim));
                combined.extend_from_slice(&pack_f32_transposed_to_f16_le(v_w, in_dim, kv_dim));
                let primary = self.upload_bytes(&combined)?;
                Ok(DeviceWeightMatrix { primary, aux: 0 })
            }
            CudaResidentPrecision::Q4_0 | CudaResidentPrecision::Q4_0Dp4a => {
                let (mut sc, mut qs) = pack_f32_transposed_to_q4_0_split(q_w, in_dim, q_dim);
                let (sc_k, qs_k) = pack_f32_transposed_to_q4_0_split(k_w, in_dim, kv_dim);
                let (sc_v, qs_v) = pack_f32_transposed_to_q4_0_split(v_w, in_dim, kv_dim);
                sc.extend_from_slice(&sc_k);
                sc.extend_from_slice(&sc_v);
                qs.extend_from_slice(&qs_k);
                qs.extend_from_slice(&qs_v);
                let primary = self.upload_bytes(&sc)?;
                let aux = self.upload_bytes(&qs)?;
                Ok(DeviceWeightMatrix { primary, aux })
            }
            CudaResidentPrecision::Fp8E4M3 => {
                let (mut fp8, mut sc) = pack_f32_transposed_to_fp8_e4m3(q_w, in_dim, q_dim);
                let (fp8_k, sc_k) = pack_f32_transposed_to_fp8_e4m3(k_w, in_dim, kv_dim);
                let (fp8_v, sc_v) = pack_f32_transposed_to_fp8_e4m3(v_w, in_dim, kv_dim);
                fp8.extend_from_slice(&fp8_k);
                fp8.extend_from_slice(&fp8_v);
                sc.extend_from_slice(&sc_k);
                sc.extend_from_slice(&sc_v);
                let primary = self.upload_bytes(&fp8)?;
                let aux = self.upload_bytes(&sc)?;
                Ok(DeviceWeightMatrix { primary, aux })
            }
            CudaResidentPrecision::Nvfp4 => {
                let (mut sc, mut qs) = pack_f32_transposed_to_nvfp4_split(q_w, in_dim, q_dim);
                let (sc_k, qs_k) = pack_f32_transposed_to_nvfp4_split(k_w, in_dim, kv_dim);
                let (sc_v, qs_v) = pack_f32_transposed_to_nvfp4_split(v_w, in_dim, kv_dim);
                sc.extend_from_slice(&sc_k);
                sc.extend_from_slice(&sc_v);
                qs.extend_from_slice(&qs_k);
                qs.extend_from_slice(&qs_v);
                let primary = self.upload_bytes(&sc)?;
                let aux = self.upload_bytes(&qs)?;
                Ok(DeviceWeightMatrix { primary, aux })
            }
        }
    }

    fn free_all(self) {
        for dptr in self.ptrs {
            let _ = self.driver.free_device_bytes(dptr);
        }
    }
}

struct UploadedSessionBuffers {
    d_embed: u64,
    d_final_norm: u64,
    d_lm_head: DeviceWeightMatrix,
    d_inv_freqs: u64,
    d_zero_bias: u64,
    d_step_state: u64,
    dev_layers: Vec<DeviceLayerBuffers>,
    scratch: [u64; 14],
}

impl CudaResidentDecodeSession {
    /// Creates a live GPU-resident CUDA decode session on `driver` / `primary_ctx`, capturing
    /// single-launch CUDA Graphs automatically unless `TV_CUDA_GRAPH=0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
        spec: CudaResidentSpec,
        embed_table: &[f32],
        layers: &[CudaResidentLayerWeightsRef<'_>],
        final_norm: &[f32],
        lm_head_w: &[f32],
        precision: CudaResidentPrecision,
    ) -> CoreResult<Self> {
        validate_inputs(&spec, embed_table, layers, final_norm, lm_head_w)?;
        driver.set_current_context(primary_ctx)?;

        let full_src = format!("{CUDA_RESIDENT_SM70_SOURCE}\n{CUDA_RESIDENT_QUANT_EXT_SOURCE}");
        let compiled =
            compile_cuda_source_to_ptx(&full_src, "tv_cuda_resident_sm70_v4_quant_splitkv", sm)?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let funcs = match resolve_resident_funcs(&driver, module) {
            Ok(f) => f,
            Err(e) => {
                driver.unload_module(module);
                return Err(e);
            }
        };
        let stream = match driver.create_stream() {
            Ok(s) => s,
            Err(e) => {
                driver.unload_module(module);
                return Err(e);
            }
        };

        let mut alloc = AllocTracker::new(&driver, stream);
        let init_res = (|| -> CoreResult<UploadedSessionBuffers> {
            let d_embed = alloc.upload_bytes(&pack_f32_to_f16_le(embed_table))?;
            let d_final_norm = alloc.upload_f32(final_norm)?;
            let d_lm_head =
                alloc.upload_linear(lm_head_w, spec.hidden_dim, spec.vocab_size, precision)?;

            let inv_freqs = crate::cuda_resident_1m::compute_cuda_yarn_inv_freqs_f32(
                spec.head_dim,
                spec.rope_theta,
                spec.max_seq_len,
            );
            let d_inv_freqs = alloc.upload_f32(&inv_freqs)?;
            let d_zero_bias = alloc.alloc_zeroed(256)?;
            let d_step_state = alloc.alloc_zeroed(16)?;

            let q_dim = spec.q_dim();
            let kv_dim = spec.kv_dim();
            let init_kv_cap =
                crate::cuda_resident_1m::initial_cuda_kv_capacity_for_1m(spec.max_seq_len);
            let kv_cache_bytes = init_kv_cap.saturating_mul(kv_dim).saturating_mul(2);

            let mut dev_layers = Vec::with_capacity(layers.len());
            for layer in layers {
                let attn_norm = alloc.upload_f32(layer.attn_norm)?;
                let qkv_w = alloc.upload_fused_qkv(
                    layer.q_w,
                    layer.k_w,
                    layer.v_w,
                    spec.hidden_dim,
                    q_dim,
                    kv_dim,
                    precision,
                )?;
                let qkv_bias =
                    if layer.q_bias.is_some() || layer.k_bias.is_some() || layer.v_bias.is_some() {
                        let mut fused_b = vec![0.0_f32; q_dim + 2 * kv_dim];
                        if let Some(qb) = layer.q_bias {
                            fused_b[..q_dim].copy_from_slice(qb);
                        }
                        if let Some(kb) = layer.k_bias {
                            fused_b[q_dim..q_dim + kv_dim].copy_from_slice(kb);
                        }
                        if let Some(vb) = layer.v_bias {
                            fused_b[q_dim + kv_dim..].copy_from_slice(vb);
                        }
                        alloc.upload_f32(&fused_b)?
                    } else {
                        0
                    };
                let o_w = alloc.upload_linear(layer.o_w, q_dim, spec.hidden_dim, precision)?;
                let ffn_norm = alloc.upload_f32(layer.ffn_norm)?;
                let gate_w =
                    alloc.upload_linear(layer.gate_w, spec.hidden_dim, spec.ffn_dim, precision)?;
                let up_w =
                    alloc.upload_linear(layer.up_w, spec.hidden_dim, spec.ffn_dim, precision)?;
                let down_w =
                    alloc.upload_linear(layer.down_w, spec.ffn_dim, spec.hidden_dim, precision)?;
                let k_cache = alloc.alloc_zeroed(kv_cache_bytes)?;
                let v_cache = alloc.alloc_zeroed(kv_cache_bytes)?;
                dev_layers.push(DeviceLayerBuffers {
                    attn_norm,
                    qkv_w,
                    qkv_bias,
                    o_w,
                    ffn_norm,
                    gate_w,
                    up_w,
                    down_w,
                    k_cache,
                    v_cache,
                });
            }

            let split_kv_splits = resolve_split_kv_splits(spec.max_seq_len);
            let max_k_blocks = spec
                .hidden_dim
                .max(spec.ffn_dim)
                .max(q_dim)
                .div_ceil(CUDA_Q4_0_BLOCK_ELEMS);
            let split_slots = spec.num_q_heads.saturating_mul(split_kv_splits as usize);
            let scratch = [
                alloc.alloc_zeroed(spec.hidden_dim * 4)?,
                alloc.alloc_zeroed(spec.hidden_dim * 4)?,
                alloc.alloc_zeroed((q_dim + 2 * kv_dim) * 4)?,
                alloc.alloc_zeroed(q_dim * 4)?,
                alloc.alloc_zeroed(spec.hidden_dim * 4)?,
                alloc.alloc_zeroed(spec.ffn_dim * 4)?,
                alloc.alloc_zeroed(spec.vocab_size * 4)?,
                alloc.alloc_zeroed(16)?,
                alloc.alloc_zeroed(max_k_blocks * 32)?,
                alloc.alloc_zeroed(max_k_blocks * 4)?,
                alloc.alloc_zeroed(max_k_blocks * 16)?,
                alloc.alloc_zeroed(split_slots * 4)?,
                alloc.alloc_zeroed(split_slots * 4)?,
                alloc.alloc_zeroed(split_slots * spec.head_dim * 4)?,
            ];
            driver.synchronize_stream(stream)?;
            Ok(UploadedSessionBuffers {
                d_embed,
                d_final_norm,
                d_lm_head,
                d_inv_freqs,
                d_zero_bias,
                d_step_state,
                dev_layers,
                scratch,
            })
        })();

        let mut session = match init_res {
            Ok(UploadedSessionBuffers {
                d_embed,
                d_final_norm,
                d_lm_head,
                d_inv_freqs,
                d_zero_bias,
                d_step_state,
                dev_layers,
                scratch: s,
            }) => {
                let vram_bytes = alloc.total_bytes;
                let allocations = alloc.ptrs;
                let kv_capacity =
                    crate::cuda_resident_1m::initial_cuda_kv_capacity_for_1m(spec.max_seq_len);
                let split_kv_splits = resolve_split_kv_splits(spec.max_seq_len);
                Self {
                    driver,
                    primary_ctx,
                    sm,
                    precision,
                    spec,
                    kv_capacity,
                    stream,
                    module,
                    funcs,
                    compiler_used: compiled.compiler_used,
                    vram_bytes,
                    allocations,
                    d_embed,
                    d_final_norm,
                    d_lm_head,
                    d_inv_freqs,
                    d_zero_bias,
                    d_step_state,
                    layers: dev_layers,
                    d_hidden: s[0],
                    d_normed: s[1],
                    d_qkv: s[2],
                    d_attn_out: s[3],
                    d_o_out: s[4],
                    d_gate: s[5],
                    d_logits: s[6],
                    d_argmax: s[7],
                    d_xq_qs: s[8],
                    d_xq_d: s[9],
                    d_xq_sub_sum: s[10],
                    d_split_m: s[11],
                    d_split_l: s[12],
                    d_split_acc: s[13],
                    split_kv_splits,
                    graph_exec_logits: 0,
                    graph_exec_argmax: 0,
                    prefill_state: None,
                }
            }
            Err(e) => {
                alloc.free_all();
                driver.unload_module(module);
                driver.destroy_stream(stream);
                return Err(e);
            }
        };

        let disable_graph = matches!(
            std::env::var("TV_CUDA_GRAPH")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "no"
        );
        if !disable_graph {
            session.try_capture_decode_graphs();
        }
        Ok(session)
    }

    fn try_capture_decode_graphs(&mut self) {
        if let Ok(exec) = self.capture_graph(false) {
            self.graph_exec_logits = exec;
        }
        if let Ok(exec) = self.capture_graph(true) {
            self.graph_exec_argmax = exec;
        }
    }

    fn capture_graph(&self, include_argmax: bool) -> CoreResult<usize> {
        self.driver.synchronize_stream(self.stream)?;
        self.driver.stream_begin_capture(self.stream)?;
        let enq = self.enqueue_forward_to_logits().and_then(|()| {
            if include_argmax {
                self.enqueue_argmax()
            } else {
                Ok(())
            }
        });
        let graph = self.driver.stream_end_capture(self.stream)?;
        if let Err(err) = enq {
            self.driver.graph_destroy(graph);
            return Err(err);
        }
        let exec = self.driver.graph_instantiate(graph);
        self.driver.graph_destroy(graph);
        exec
    }

    #[must_use]
    pub const fn sm_version(&self) -> SmVersion {
        self.sm
    }

    #[must_use]
    pub const fn precision(&self) -> CudaResidentPrecision {
        self.precision
    }

    #[must_use]
    pub const fn allocated_vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[must_use]
    pub fn compiler_used(&self) -> &str {
        &self.compiler_used
    }

    #[must_use]
    pub const fn cuda_graph_active(&self) -> bool {
        self.graph_exec_argmax != 0 && self.graph_exec_logits != 0
    }

    pub fn reset_kv(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_linear(
        &self,
        d_x: u64,
        w: DeviceWeightMatrix,
        d_bias: u64,
        d_y: u64,
        k: usize,
        n: usize,
        add_res: bool,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut w_pri = w.primary;
        let mut b = if d_bias != 0 {
            d_bias
        } else {
            self.d_zero_bias
        };
        let mut y = d_y;
        let mut ku = k as u32;
        let mut nu = n as u32;
        let mut has_b = u32::from(d_bias != 0);
        let mut add_r = u32::from(add_res);
        let grid = [(n.div_ceil(8)) as u32, 1, 1];
        let block = [32, 8, 1];

        match self.precision {
            CudaResidentPrecision::Fp16 => {
                let mut params: [*mut c_void; 8] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_f16_bias,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0 => {
                let mut w_qs = w.aux;
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 10] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut w_qs).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_q4_0_bias,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0Dp4a => {
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                self.enqueue_quantize_x_q8_1(d_x, ku, bpr)?;
                let mut xq_qs = self.d_xq_qs;
                let mut xq_d = self.d_xq_d;
                let mut xq_sub = self.d_xq_sub_sum;
                let mut w_qs = w.aux;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut xq_qs).cast(),
                    (&raw mut xq_d).cast(),
                    (&raw mut xq_sub).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut w_qs).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_q4_0_dp4a_bias,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Fp8E4M3 => {
                let mut w_sc = w.aux;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut w_sc).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_fp8_bias,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Nvfp4 => {
                let mut w_qs = w.aux;
                let mut bpr = k.div_ceil(CUDA_NVFP4_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 10] = [
                    (&raw mut x).cast(),
                    (&raw mut w_pri).cast(),
                    (&raw mut w_qs).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_nvfp4_bias,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
        }
    }

    fn enqueue_fused_swiglu(
        &self,
        d_x: u64,
        w_gate: DeviceWeightMatrix,
        w_up: DeviceWeightMatrix,
        d_y: u64,
        k: usize,
        n: usize,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut y = d_y;
        let mut ku = k as u32;
        let mut nu = n as u32;
        let grid = [(n.div_ceil(8)) as u32, 1, 1];
        let block = [32, 8, 1];

        match self.precision {
            CudaResidentPrecision::Fp16 => {
                let mut wg = w_gate.primary;
                let mut wu = w_up.primary;
                let mut params: [*mut c_void; 6] = [
                    (&raw mut x).cast(),
                    (&raw mut wg).cast(),
                    (&raw mut wu).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_swiglu_f16,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0 => {
                let mut wg_s = w_gate.primary;
                let mut wg_q = w_gate.aux;
                let mut wu_s = w_up.primary;
                let mut wu_q = w_up.aux;
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut x).cast(),
                    (&raw mut wg_s).cast(),
                    (&raw mut wg_q).cast(),
                    (&raw mut wu_s).cast(),
                    (&raw mut wu_q).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_swiglu_q4_0,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0Dp4a => {
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                self.enqueue_quantize_x_q8_1(d_x, ku, bpr)?;
                let mut xq_qs = self.d_xq_qs;
                let mut xq_d = self.d_xq_d;
                let mut xq_sub = self.d_xq_sub_sum;
                let mut wg_s = w_gate.primary;
                let mut wg_q = w_gate.aux;
                let mut wu_s = w_up.primary;
                let mut wu_q = w_up.aux;
                let mut params: [*mut c_void; 10] = [
                    (&raw mut xq_qs).cast(),
                    (&raw mut xq_d).cast(),
                    (&raw mut xq_sub).cast(),
                    (&raw mut wg_s).cast(),
                    (&raw mut wg_q).cast(),
                    (&raw mut wu_s).cast(),
                    (&raw mut wu_q).cast(),
                    (&raw mut y).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_swiglu_q4_0_dp4a,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Fp8E4M3 => {
                let mut wg_p = w_gate.primary;
                let mut wg_s = w_gate.aux;
                let mut wu_p = w_up.primary;
                let mut wu_s = w_up.aux;
                let mut params: [*mut c_void; 8] = [
                    (&raw mut x).cast(),
                    (&raw mut wg_p).cast(),
                    (&raw mut wg_s).cast(),
                    (&raw mut wu_p).cast(),
                    (&raw mut wu_s).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_swiglu_fp8,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Nvfp4 => {
                let mut wg_s = w_gate.primary;
                let mut wg_q = w_gate.aux;
                let mut wu_s = w_up.primary;
                let mut wu_q = w_up.aux;
                let mut bpr = k.div_ceil(CUDA_NVFP4_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut x).cast(),
                    (&raw mut wg_s).cast(),
                    (&raw mut wg_q).cast(),
                    (&raw mut wu_s).cast(),
                    (&raw mut wu_q).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gemv_swiglu_nvfp4,
                        grid,
                        block,
                        0,
                        self.stream,
                        &mut params,
                    )
                }
            }
        }
    }

    fn enqueue_quantize_x_q8_1(
        &self,
        d_x: u64,
        mut ku: u32,
        mut num_blocks: u32,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut xq_qs = self.d_xq_qs;
        let mut xq_d = self.d_xq_d;
        let mut xq_sub = self.d_xq_sub_sum;
        let mut params: [*mut c_void; 6] = [
            (&raw mut x).cast(),
            (&raw mut xq_qs).cast(),
            (&raw mut xq_d).cast(),
            (&raw mut xq_sub).cast(),
            (&raw mut ku).cast(),
            (&raw mut num_blocks).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.quantize_x_q8_1,
                [num_blocks.max(1), 1, 1],
                [32, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn enqueue_forward_to_logits(&self) -> CoreResult<()> {
        let h = self.spec.hidden_dim as u32;
        let q_dim = self.spec.q_dim();
        let kv_dim = self.spec.kv_dim();
        let mut vocab = self.spec.vocab_size as u32;
        let mut hidden_u = h;
        let mut eps = self.spec.rms_eps;
        let mut step_state = self.d_step_state;

        // 1. Embedding lookup reading `token_id = StepState[0]`.
        {
            let mut emb = self.d_embed;
            let mut dst = self.d_hidden;
            let mut params: [*mut c_void; 5] = [
                (&raw mut emb).cast(),
                (&raw mut dst).cast(),
                (&raw mut step_state).cast(),
                (&raw mut vocab).cast(),
                (&raw mut hidden_u).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.embed_f16,
                    [(self.spec.hidden_dim.div_ceil(256)) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }

        let half_dim = self.spec.head_dim / 2;
        let gqa_ratio = (self.spec.num_q_heads / self.spec.num_kv_heads) as u32;
        let num_q_u = self.spec.num_q_heads as u32;
        let num_kv_u = self.spec.num_kv_heads as u32;
        let head_dim_u = self.spec.head_dim as u32;
        let kv_dim_u = kv_dim as u32;
        let qkv_dim = q_dim + 2 * kv_dim;
        let d_q = self.d_qkv;
        let d_k = self.d_qkv + (q_dim as u64) * 4;
        let d_v = self.d_qkv + ((q_dim + kv_dim) as u64) * 4;

        // 2. Transformer layers (8 fused GPU kernels per layer!).
        for layer in &self.layers {
            {
                let mut x = self.d_hidden;
                let mut w = layer.attn_norm;
                let mut y = self.d_normed;
                let mut params: [*mut c_void; 5] = [
                    (&raw mut x).cast(),
                    (&raw mut w).cast(),
                    (&raw mut y).cast(),
                    (&raw mut hidden_u).cast(),
                    (&raw mut eps).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.rmsnorm_1row,
                        [1, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            self.enqueue_linear(
                self.d_normed,
                layer.qkv_w,
                layer.qkv_bias,
                self.d_qkv,
                self.spec.hidden_dim,
                qkv_dim,
                false,
            )?;

            {
                let mut q = d_q;
                let mut k = d_k;
                let mut v = d_v;
                let mut inv = self.d_inv_freqs;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut ss = self.d_step_state;
                let mut hd_u = head_dim_u;
                let mut nq_u = num_q_u;
                let mut nkv_u = num_kv_u;
                let mut kvd_u = kv_dim_u;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut q).cast(),
                    (&raw mut k).cast(),
                    (&raw mut v).cast(),
                    (&raw mut inv).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut ss).cast(),
                    (&raw mut hd_u).cast(),
                    (&raw mut nq_u).cast(),
                    (&raw mut nkv_u).cast(),
                    (&raw mut kvd_u).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.rope_kv_write_f16,
                        [(half_dim.div_ceil(32)) as u32, num_q_u, 1],
                        [32, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            if self.split_kv_splits > 1 {
                let mut q = d_q;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut sm = self.d_split_m;
                let mut sl = self.d_split_l;
                let mut sa = self.d_split_acc;
                let mut ss = self.d_step_state;
                let mut nq_u = num_q_u;
                let mut gr_u = gqa_ratio;
                let mut hd_u = head_dim_u;
                let mut kvd_u = kv_dim_u;
                let mut ns_u = self.split_kv_splits;
                let mut params1: [*mut c_void; 12] = [
                    (&raw mut q).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut sm).cast(),
                    (&raw mut sl).cast(),
                    (&raw mut sa).cast(),
                    (&raw mut ss).cast(),
                    (&raw mut nq_u).cast(),
                    (&raw mut gr_u).cast(),
                    (&raw mut hd_u).cast(),
                    (&raw mut kvd_u).cast(),
                    (&raw mut ns_u).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gqa_splitkv_part1,
                        [num_q_u, self.split_kv_splits, 1],
                        [128, 1, 1],
                        0,
                        self.stream,
                        &mut params1,
                    )?;
                }
                let mut out = self.d_attn_out;
                let mut params2: [*mut c_void; 7] = [
                    (&raw mut sm).cast(),
                    (&raw mut sl).cast(),
                    (&raw mut sa).cast(),
                    (&raw mut out).cast(),
                    (&raw mut nq_u).cast(),
                    (&raw mut hd_u).cast(),
                    (&raw mut ns_u).cast(),
                ];
                let red_threads = (head_dim_u.div_ceil(32) * 32).clamp(32, 256);
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gqa_splitkv_reduce,
                        [num_q_u, 1, 1],
                        [red_threads, 1, 1],
                        0,
                        self.stream,
                        &mut params2,
                    )?;
                }
            } else {
                let mut q = d_q;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut out = self.d_attn_out;
                let mut ss = self.d_step_state;
                let mut nq_u = num_q_u;
                let mut gr_u = gqa_ratio;
                let mut hd_u = head_dim_u;
                let mut kvd_u = kv_dim_u;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut q).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut out).cast(),
                    (&raw mut ss).cast(),
                    (&raw mut nq_u).cast(),
                    (&raw mut gr_u).cast(),
                    (&raw mut hd_u).cast(),
                    (&raw mut kvd_u).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gqa_decode_f16kv,
                        [num_q_u, 1, 1],
                        [128, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            self.enqueue_linear(
                self.d_attn_out,
                layer.o_w,
                0,
                self.d_o_out,
                q_dim,
                self.spec.hidden_dim,
                false,
            )?;

            {
                let mut hid = self.d_hidden;
                let mut delta = self.d_o_out;
                let mut w = layer.ffn_norm;
                let mut y = self.d_normed;
                let mut params: [*mut c_void; 6] = [
                    (&raw mut hid).cast(),
                    (&raw mut delta).cast(),
                    (&raw mut w).cast(),
                    (&raw mut y).cast(),
                    (&raw mut hidden_u).cast(),
                    (&raw mut eps).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.add_rmsnorm_1row,
                        [1, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            self.enqueue_fused_swiglu(
                self.d_normed,
                layer.gate_w,
                layer.up_w,
                self.d_gate,
                self.spec.hidden_dim,
                self.spec.ffn_dim,
            )?;

            self.enqueue_linear(
                self.d_gate,
                layer.down_w,
                0,
                self.d_hidden,
                self.spec.ffn_dim,
                self.spec.hidden_dim,
                true,
            )?;
        }

        // 3. Final RMSNorm + LM Head.
        {
            let mut x = self.d_hidden;
            let mut w = self.d_final_norm;
            let mut y = self.d_normed;
            let mut params: [*mut c_void; 5] = [
                (&raw mut x).cast(),
                (&raw mut w).cast(),
                (&raw mut y).cast(),
                (&raw mut hidden_u).cast(),
                (&raw mut eps).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.rmsnorm_1row,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }
        self.enqueue_linear(
            self.d_normed,
            self.d_lm_head,
            0,
            self.d_logits,
            self.spec.hidden_dim,
            self.spec.vocab_size,
            false,
        )
    }

    fn enqueue_argmax(&self) -> CoreResult<()> {
        let mut logits = self.d_logits;
        let mut out_tok = self.d_argmax;
        let mut vocab = self.spec.vocab_size as u32;
        let mut params: [*mut c_void; 3] = [
            (&raw mut logits).cast(),
            (&raw mut out_tok).cast(),
            (&raw mut vocab).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.argmax_f32,
                [1, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn upload_step_state(&self, token_id: u32, pos: usize) -> CoreResult<()> {
        if pos >= self.spec.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaResidentDecodeSession position exceeds max_seq_len",
            ));
        }
        let mut buf = [0_u8; 8];
        buf[0..4].copy_from_slice(&token_id.to_le_bytes());
        buf[4..8].copy_from_slice(&(pos as u32).to_le_bytes());
        self.driver
            .memcpy_htod_async(self.d_step_state, &buf, self.stream)
    }

    /// Dynamically grows GPU KV buffers (`4096 -> 8192 -> ... -> max_seq_len`) on demand via
    /// device-to-device copy (`cuMemcpyDtoDAsync`), preserving all existing KV entries bit-exact
    /// and invalidating stale captured CUDA Graphs whenever buffer addresses change.
    pub(crate) fn ensure_kv_capacity(&mut self, needed_tokens: usize) -> CoreResult<()> {
        if needed_tokens <= self.kv_capacity {
            return Ok(());
        }
        let new_cap = crate::cuda_resident_1m::next_growing_cuda_kv_capacity(
            self.kv_capacity,
            needed_tokens,
            self.spec.max_seq_len,
        )?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver.synchronize_stream(self.stream)?;
        let row_bytes = self.spec.kv_dim().saturating_mul(2);
        let old_bytes = self.kv_capacity.saturating_mul(row_bytes);
        let new_bytes = new_cap.saturating_mul(row_bytes);
        let mut new_kvs = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let nk = self.driver.alloc_device_bytes(new_bytes.max(256))?;
            let nv = match self.driver.alloc_device_bytes(new_bytes.max(256)) {
                Ok(v) => v,
                Err(e) => {
                    let _ = self.driver.free_device_bytes(nk);
                    for (ak, av) in new_kvs {
                        let _ = self.driver.free_device_bytes(ak);
                        let _ = self.driver.free_device_bytes(av);
                    }
                    return Err(e);
                }
            };
            if old_bytes > 0 {
                self.driver
                    .memcpy_dtod_async(nk, layer.k_cache, old_bytes, self.stream)?;
                self.driver
                    .memcpy_dtod_async(nv, layer.v_cache, old_bytes, self.stream)?;
            }
            new_kvs.push((nk, nv));
        }
        self.driver.synchronize_stream(self.stream)?;
        for (layer, (nk, nv)) in self.layers.iter_mut().zip(new_kvs) {
            let old_k = layer.k_cache;
            let old_v = layer.v_cache;
            layer.k_cache = nk;
            layer.v_cache = nv;
            self.allocations.retain(|&p| p != old_k && p != old_v);
            self.allocations.push(nk);
            self.allocations.push(nv);
            let _ = self.driver.free_device_bytes(old_k);
            let _ = self.driver.free_device_bytes(old_v);
        }
        let delta = new_bytes.saturating_sub(old_bytes) * 2 * self.layers.len();
        self.vram_bytes = self.vram_bytes.saturating_add(delta);
        self.kv_capacity = new_cap;
        if self.graph_exec_argmax != 0 {
            self.driver.graph_exec_destroy(self.graph_exec_argmax);
            self.graph_exec_argmax = 0;
        }
        if self.graph_exec_logits != 0 {
            self.driver.graph_exec_destroy(self.graph_exec_logits);
            self.graph_exec_logits = 0;
        }
        Ok(())
    }

    /// Returns the currently allocated physical KV capacity in tokens (grows dynamically up to `spec.max_seq_len`).
    #[must_use]
    pub const fn kv_capacity(&self) -> usize {
        self.kv_capacity
    }

    /// Runs one autoregressive token step on GPU and copies back the full `[vocab_size]` FP32 logits.
    pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.ensure_kv_capacity(pos + 1)?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.upload_step_state(token_id, pos)?;
        if self.graph_exec_logits != 0 {
            self.driver
                .launch_graph_exec(self.graph_exec_logits, self.stream)?;
        } else {
            self.enqueue_forward_to_logits()?;
        }
        let mut host_bytes = vec![0_u8; self.spec.vocab_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut host_bytes, self.d_logits, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(le_bytes_to_f32_vec(&host_bytes))
    }

    /// Runs one autoregressive token step + GPU argmax in a single CUDA Graph launch, copying back
    /// only 4 bytes (`u32` token ID).
    pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.ensure_kv_capacity(pos + 1)?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.upload_step_state(token_id, pos)?;
        if self.graph_exec_argmax != 0 {
            self.driver
                .launch_graph_exec(self.graph_exec_argmax, self.stream)?;
        } else {
            self.enqueue_forward_to_logits()?;
            self.enqueue_argmax()?;
        }
        let mut tok_bytes = [0_u8; 4];
        self.driver
            .memcpy_dtoh_async(&mut tok_bytes, self.d_argmax, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(u32::from_le_bytes(tok_bytes))
    }
}

fn resolve_split_kv_splits(max_seq_len: usize) -> u32 {
    if let Ok(raw) = std::env::var("TV_CUDA_SPLIT_KV") {
        let s = raw.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "0" | "false" | "off" | "no" | "1") {
            return 1;
        }
        if let Ok(v) = s.parse::<u32>() {
            return v.clamp(1, 64);
        }
    }
    if max_seq_len >= 4096 { 32 } else { 16 }
}

fn resolve_resident_funcs(
    driver: &DynamicCudaDriver,
    module: usize,
) -> CoreResult<ResidentCudaFuncs> {
    Ok(ResidentCudaFuncs {
        embed_f16: driver.get_function(module, b"tv_cuda_embed_f16\0")?,
        rmsnorm_1row: driver.get_function(module, b"tv_cuda_rmsnorm_1row\0")?,
        add_rmsnorm_1row: driver.get_function(module, b"tv_cuda_add_rmsnorm_1row\0")?,
        gemv_f16_bias: driver.get_function(module, b"tv_cuda_gemv_f16_bias\0")?,
        gemv_swiglu_f16: driver.get_function(module, b"tv_cuda_gemv_swiglu_f16\0")?,
        gemv_q4_0_bias: driver.get_function(module, b"tv_cuda_gemv_q4_0_bias\0")?,
        gemv_swiglu_q4_0: driver.get_function(module, b"tv_cuda_gemv_swiglu_q4_0\0")?,
        quantize_x_q8_1: driver.get_function(module, b"tv_cuda_quantize_x_q8_1\0")?,
        gemv_q4_0_dp4a_bias: driver.get_function(module, b"tv_cuda_gemv_q4_0_dp4a_bias\0")?,
        gemv_swiglu_q4_0_dp4a: driver.get_function(module, b"tv_cuda_gemv_swiglu_q4_0_dp4a\0")?,
        gemv_fp8_bias: driver.get_function(module, b"tv_cuda_gemv_fp8_bias\0")?,
        gemv_swiglu_fp8: driver.get_function(module, b"tv_cuda_gemv_swiglu_fp8\0")?,
        gemv_nvfp4_bias: driver.get_function(module, b"tv_cuda_gemv_nvfp4_bias\0")?,
        gemv_swiglu_nvfp4: driver.get_function(module, b"tv_cuda_gemv_swiglu_nvfp4\0")?,
        rope_kv_write_f16: driver.get_function(module, b"tv_cuda_rope_kv_write_f16\0")?,
        gqa_decode_f16kv: driver.get_function(module, b"tv_cuda_gqa_decode_f16kv\0")?,
        gqa_splitkv_part1: driver.get_function(module, b"tv_cuda_gqa_splitkv_part1\0")?,
        gqa_splitkv_reduce: driver.get_function(module, b"tv_cuda_gqa_splitkv_reduce\0")?,
        argmax_f32: driver.get_function(module, b"tv_cuda_argmax_f32\0")?,
    })
}

fn validate_inputs(
    spec: &CudaResidentSpec,
    embed_table: &[f32],
    layers: &[CudaResidentLayerWeightsRef<'_>],
    final_norm: &[f32],
    lm_head_w: &[f32],
) -> CoreResult<()> {
    spec.validate()?;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    if embed_table.len() != spec.vocab_size.saturating_mul(spec.hidden_dim) {
        return Err(CoreError::InvalidLayout(
            "embed_table length does not match vocab_size * hidden_dim",
        ));
    }
    if layers.len() != spec.num_layers {
        return Err(CoreError::InvalidLayout(
            "layers slice length does not match spec.num_layers",
        ));
    }
    if final_norm.len() != spec.hidden_dim {
        return Err(CoreError::InvalidLayout(
            "final_norm length does not match hidden_dim",
        ));
    }
    if lm_head_w.len() != spec.hidden_dim.saturating_mul(spec.vocab_size) {
        return Err(CoreError::InvalidLayout(
            "lm_head_w length does not match hidden_dim * vocab_size",
        ));
    }
    for layer in layers {
        if layer.attn_norm.len() != spec.hidden_dim
            || layer.ffn_norm.len() != spec.hidden_dim
            || layer.q_w.len() != spec.hidden_dim.saturating_mul(q_dim)
            || layer.k_w.len() != spec.hidden_dim.saturating_mul(kv_dim)
            || layer.v_w.len() != spec.hidden_dim.saturating_mul(kv_dim)
            || layer.o_w.len() != q_dim.saturating_mul(spec.hidden_dim)
            || layer.gate_w.len() != spec.hidden_dim.saturating_mul(spec.ffn_dim)
            || layer.up_w.len() != spec.hidden_dim.saturating_mul(spec.ffn_dim)
            || layer.down_w.len() != spec.ffn_dim.saturating_mul(spec.hidden_dim)
        {
            return Err(CoreError::InvalidLayout(
                "layer weight slice length does not match CudaResidentSpec",
            ));
        }
        if let Some(qb) = layer.q_bias {
            if qb.len() != q_dim {
                return Err(CoreError::InvalidLayout("q_bias length mismatch"));
            }
        }
        if let Some(kb) = layer.k_bias {
            if kb.len() != kv_dim {
                return Err(CoreError::InvalidLayout("k_bias length mismatch"));
            }
        }
        if let Some(vb) = layer.v_bias {
            if vb.len() != kv_dim {
                return Err(CoreError::InvalidLayout("v_bias length mismatch"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let frac = u32::from(bits & 0x3FF);
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let val = (frac as f32) * 2.0_f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
        }
        let f_exp = (exp + 127 - 15) << 23;
        f32::from_bits(sign | f_exp | (frac << 13))
    }

    #[test]
    fn f16_and_split_q4_0_transposed_packing_roundtrip_accurately() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);

        let in_dim = 64;
        let out_dim = 5;
        let mut w = vec![0.0_f32; in_dim * out_dim];
        for r in 0..in_dim {
            for c in 0..out_dim {
                w[r * out_dim + c] = ((r as f32 - 32.0) / 32.0) * (0.25 * (c as f32 + 1.0));
            }
        }

        let packed_f16 = pack_f32_transposed_to_f16_le(&w, in_dim, out_dim);
        assert_eq!(packed_f16.len(), in_dim * out_dim * 2);
        for c in 0..out_dim {
            for r in 0..in_dim {
                let idx = (c * in_dim + r) * 2;
                let h = u16::from_le_bytes([packed_f16[idx], packed_f16[idx + 1]]);
                let dec = f16_bits_to_f32(h);
                assert!((dec - w[r * out_dim + c]).abs() < 1e-3);
            }
        }

        let (scales, qs) = pack_f32_transposed_to_q4_0_split(&w, in_dim, out_dim);
        let bpr = in_dim / 32;
        assert_eq!(scales.len(), out_dim * bpr * 2);
        assert_eq!(qs.len(), out_dim * bpr * 16);
        for c in 0..out_dim {
            for b in 0..bpr {
                let s_idx = (c * bpr + b) * 2;
                let d = f16_bits_to_f32(u16::from_le_bytes([scales[s_idx], scales[s_idx + 1]]));
                let q_blk = &qs[(c * bpr + b) * 16..(c * bpr + b + 1) * 16];
                for j in 0..16 {
                    let p = q_blk[j];
                    let v0 = d * (((p & 0x0F) as i32 - 8) as f32);
                    let v1 = d * (((p >> 4) as i32 - 8) as f32);
                    let tol = d * 0.55 + 1e-3;
                    assert!((v0 - w[(b * 32 + j) * out_dim + c]).abs() <= tol);
                    assert!((v1 - w[(b * 32 + j + 16) * out_dim + c]).abs() <= tol);
                }
            }
        }
    }

    #[test]
    fn sm70_resident_cuda_source_is_header_free_and_declares_all_ten_kernels() {
        assert!(!CUDA_RESIDENT_SM70_SOURCE.contains("#include"));
        assert!(!CUDA_RESIDENT_SM70_SOURCE.contains("cp.async"));
        assert!(!CUDA_RESIDENT_SM70_SOURCE.contains("__nv_bfloat16"));
        for sym in [
            "tv_cuda_embed_f16",
            "tv_cuda_rmsnorm_1row",
            "tv_cuda_add_rmsnorm_1row",
            "tv_cuda_gemv_f16_bias",
            "tv_cuda_gemv_swiglu_f16",
            "tv_cuda_gemv_q4_0_bias",
            "tv_cuda_gemv_swiglu_q4_0",
            "tv_cuda_rope_kv_write_f16",
            "tv_cuda_gqa_decode_f16kv",
            "tv_cuda_argmax_f32",
        ] {
            assert!(
                CUDA_RESIDENT_SM70_SOURCE.contains(sym),
                "missing CUDA kernel symbol {sym}"
            );
        }
    }
}
