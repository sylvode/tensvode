//! GPU-resident NVIDIA CUDA autoregressive Transformer decode session (SM70 Volta V100 through
//! SM120 Blackwell), compiled zero-SDK at runtime via `DynamicNvrtc` (or `nvcc --ptx` fallback).
//!
//! Uploads all Transformer weights once as transposed `[out_features, in_features]` FP16 or Q4_0
//! device buffers, pre-allocates all activation scratch buffers and per-layer FP16 KV caches, and
//! executes all layers + final RMSNorm + LM head on a single non-blocking CUDA stream per token
//! with zero per-token allocation and zero intermediate CPU round-trips.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_resident_src::CUDA_RESIDENT_SM70_SOURCE;

/// Number of weights per Q4_0 block.
pub const CUDA_Q4_0_BLOCK_ELEMS: usize = 32;
/// Byte size of one Q4_0 block (2-byte FP16 scale + 16 packed nibble bytes).
pub const CUDA_Q4_0_BLOCK_BYTES: usize = 18;

/// Weight storage precision for resident CUDA linear projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CudaResidentPrecision {
    #[default]
    Fp16,
    Q4_0,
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

/// Transposes `[in_features, out_features]` FP32 weights into `[out_features, in_features]` FP16 bytes.
#[must_use]
pub fn pack_f32_transposed_to_f16_le(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(in_features.saturating_mul(out_features).saturating_mul(2));
    for col in 0..out_features {
        for row in 0..in_features {
            let v = weight_in_out[row * out_features + col];
            out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
    }
    out
}

/// Transposes `[in_features, out_features]` FP32 weights into `[out_features, in_features]` Q4_0 blocks.
#[must_use]
pub fn pack_f32_transposed_to_q4_0(
    weight_in_out: &[f32],
    in_features: usize,
    out_features: usize,
) -> Vec<u8> {
    if in_features == 0 || out_features == 0 {
        return Vec::new();
    }
    let blocks_per_row = in_features.div_ceil(CUDA_Q4_0_BLOCK_ELEMS);
    let mut out = Vec::with_capacity(
        out_features
            .saturating_mul(blocks_per_row)
            .saturating_mul(CUDA_Q4_0_BLOCK_BYTES),
    );
    let mut vals = [0.0_f32; CUDA_Q4_0_BLOCK_ELEMS];

    for col in 0..out_features {
        for b in 0..blocks_per_row {
            let k_base = b * CUDA_Q4_0_BLOCK_ELEMS;
            let mut max_abs = 0.0_f32;
            for (j, slot) in vals.iter_mut().enumerate() {
                let k = k_base + j;
                let v = if k < in_features {
                    weight_in_out[k * out_features + col]
                } else {
                    0.0
                };
                *slot = v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let d = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for j in 0..16 {
                let q_lo = ((vals[j] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                let q_hi = ((vals[j + 16] * inv_d).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                out.push((q_lo & 0x0F) | ((q_hi & 0x0F) << 4));
            }
        }
    }
    out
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

struct ResidentCudaFuncs {
    embed_f16: usize,
    rmsnorm_1row: usize,
    add_rmsnorm_1row: usize,
    add_vec_f32: usize,
    gemv_f16_bias: usize,
    gemv_q4_0_bias: usize,
    rope_kv_write_f16: usize,
    gqa_decode_f16kv: usize,
    silu_mul_f32: usize,
    argmax_f32: usize,
}

struct DeviceLayerBuffers {
    attn_norm: u64,
    q_w: u64,
    k_w: u64,
    v_w: u64,
    o_w: u64,
    q_bias: u64,
    k_bias: u64,
    v_bias: u64,
    ffn_norm: u64,
    gate_w: u64,
    up_w: u64,
    down_w: u64,
    k_cache: u64,
    v_cache: u64,
}

/// Persistent GPU-resident CUDA decode session holding all weights, KV cache, and scratch buffers
/// on a live NVIDIA GPU (`SM70` V100 through `SM120` Blackwell).
pub struct CudaResidentDecodeSession {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    sm: SmVersion,
    precision: CudaResidentPrecision,
    spec: CudaResidentSpec,
    stream: usize,
    module: usize,
    funcs: ResidentCudaFuncs,
    compiler_used: String,
    vram_bytes: usize,
    allocations: Vec<u64>,
    d_embed: u64,
    d_final_norm: u64,
    d_lm_head: u64,
    d_inv_freqs: u64,
    d_zero_bias: u64,
    layers: Vec<DeviceLayerBuffers>,
    // Pre-allocated activation scratch buffers (zero per-token cuMemAlloc!).
    d_hidden: u64,
    d_normed: u64,
    d_q: u64,
    d_k: u64,
    d_v: u64,
    d_attn_out: u64,
    d_o_out: u64,
    d_gate: u64,
    d_up: u64,
    d_ffn_out: u64,
    d_logits: u64,
    d_argmax: u64,
}

// SAFETY: Every GPU pointer/stream/module handle belongs exclusively to this session, and every
// mutable method re-binds `primary_ctx` to the calling OS thread before issuing CUDA Driver calls.
unsafe impl Send for CudaResidentDecodeSession {}

impl Drop for CudaResidentDecodeSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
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
    ) -> CoreResult<u64> {
        let encoded = match precision {
            CudaResidentPrecision::Fp16 => pack_f32_transposed_to_f16_le(w_in_out, in_dim, out_dim),
            CudaResidentPrecision::Q4_0 => pack_f32_transposed_to_q4_0(w_in_out, in_dim, out_dim),
        };
        self.upload_bytes(&encoded)
    }

    fn free_all(self) {
        for dptr in self.ptrs {
            let _ = self.driver.free_device_bytes(dptr);
        }
    }
}

impl CudaResidentDecodeSession {
    /// Creates a live GPU-resident CUDA decode session on `driver` / `primary_ctx`.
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

        let compiled =
            compile_cuda_source_to_ptx(CUDA_RESIDENT_SM70_SOURCE, "tv_cuda_resident_sm70", sm)?;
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

        struct UploadedSessionBuffers {
            d_embed: u64,
            d_final_norm: u64,
            d_lm_head: u64,
            d_inv_freqs: u64,
            d_zero_bias: u64,
            dev_layers: Vec<DeviceLayerBuffers>,
            scratch: [u64; 12],
        }

        let mut alloc = AllocTracker::new(&driver, stream);
        let init_res = (|| -> CoreResult<UploadedSessionBuffers> {
            let d_embed = alloc.upload_bytes(&pack_f32_to_f16_le(embed_table))?;
            let d_final_norm = alloc.upload_f32(final_norm)?;
            let d_lm_head =
                alloc.upload_linear(lm_head_w, spec.hidden_dim, spec.vocab_size, precision)?;

            let half_dim = spec.head_dim / 2;
            let inv_freqs: Vec<f32> = (0..half_dim)
                .map(|i| 1.0_f32 / spec.rope_theta.powf((2 * i) as f32 / spec.head_dim as f32))
                .collect();
            let d_inv_freqs = alloc.upload_f32(&inv_freqs)?;
            let d_zero_bias = alloc.alloc_zeroed(256)?;

            let q_dim = spec.q_dim();
            let kv_dim = spec.kv_dim();
            let kv_cache_bytes = spec.max_seq_len.saturating_mul(kv_dim).saturating_mul(2);

            let mut dev_layers = Vec::with_capacity(layers.len());
            for layer in layers {
                let attn_norm = alloc.upload_f32(layer.attn_norm)?;
                let q_w = alloc.upload_linear(layer.q_w, spec.hidden_dim, q_dim, precision)?;
                let k_w = alloc.upload_linear(layer.k_w, spec.hidden_dim, kv_dim, precision)?;
                let v_w = alloc.upload_linear(layer.v_w, spec.hidden_dim, kv_dim, precision)?;
                let o_w = alloc.upload_linear(layer.o_w, q_dim, spec.hidden_dim, precision)?;
                let q_bias = match layer.q_bias {
                    Some(b) => alloc.upload_f32(b)?,
                    None => 0,
                };
                let k_bias = match layer.k_bias {
                    Some(b) => alloc.upload_f32(b)?,
                    None => 0,
                };
                let v_bias = match layer.v_bias {
                    Some(b) => alloc.upload_f32(b)?,
                    None => 0,
                };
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
                    q_w,
                    k_w,
                    v_w,
                    o_w,
                    q_bias,
                    k_bias,
                    v_bias,
                    ffn_norm,
                    gate_w,
                    up_w,
                    down_w,
                    k_cache,
                    v_cache,
                });
            }

            let scratch = [
                alloc.alloc_zeroed(spec.hidden_dim * 4)?,
                alloc.alloc_zeroed(spec.hidden_dim * 4)?,
                alloc.alloc_zeroed(q_dim * 4)?,
                alloc.alloc_zeroed(kv_dim * 4)?,
                alloc.alloc_zeroed(kv_dim * 4)?,
                alloc.alloc_zeroed(q_dim * 4)?,
                alloc.alloc_zeroed(spec.hidden_dim * 4)?,
                alloc.alloc_zeroed(spec.ffn_dim * 4)?,
                alloc.alloc_zeroed(spec.ffn_dim * 4)?,
                alloc.alloc_zeroed(spec.hidden_dim * 4)?,
                alloc.alloc_zeroed(spec.vocab_size * 4)?,
                alloc.alloc_zeroed(16)?,
            ];
            driver.synchronize_stream(stream)?;
            Ok(UploadedSessionBuffers {
                d_embed,
                d_final_norm,
                d_lm_head,
                d_inv_freqs,
                d_zero_bias,
                dev_layers,
                scratch,
            })
        })();

        match init_res {
            Ok(UploadedSessionBuffers {
                d_embed,
                d_final_norm,
                d_lm_head,
                d_inv_freqs,
                d_zero_bias,
                dev_layers,
                scratch: s,
            }) => {
                let vram_bytes = alloc.total_bytes;
                let allocations = alloc.ptrs;
                Ok(Self {
                    driver,
                    primary_ctx,
                    sm,
                    precision,
                    spec,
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
                    layers: dev_layers,
                    d_hidden: s[0],
                    d_normed: s[1],
                    d_q: s[2],
                    d_k: s[3],
                    d_v: s[4],
                    d_attn_out: s[5],
                    d_o_out: s[6],
                    d_gate: s[7],
                    d_up: s[8],
                    d_ffn_out: s[9],
                    d_logits: s[10],
                    d_argmax: s[11],
                })
            }
            Err(e) => {
                alloc.free_all();
                driver.unload_module(module);
                driver.destroy_stream(stream);
                Err(e)
            }
        }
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

    pub fn reset_kv(&mut self) {
        // KV attention reads strictly `0..=pos`, so resetting logical sequence position needs no memset.
        let _ = self.driver.set_current_context(self.primary_ctx);
    }

    fn enqueue_linear(
        &self,
        d_x: u64,
        d_w: u64,
        d_bias: u64,
        d_y: u64,
        k: usize,
        n: usize,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut w = d_w;
        let mut b = if d_bias != 0 {
            d_bias
        } else {
            self.d_zero_bias
        };
        let mut y = d_y;
        let mut ku = k as u32;
        let mut nu = n as u32;
        let mut has_b = u32::from(d_bias != 0);
        let grid = [(n.div_ceil(4)) as u32, 1, 1];
        let block = [32, 4, 1];

        match self.precision {
            CudaResidentPrecision::Fp16 => {
                let mut params: [*mut c_void; 7] = [
                    (&raw mut x).cast(),
                    (&raw mut w).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut has_b).cast(),
                ];
                // SAFETY: Parameter pointers match `tv_cuda_gemv_f16_bias` signature.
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
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 8] = [
                    (&raw mut x).cast(),
                    (&raw mut w).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                ];
                // SAFETY: Parameter pointers match `tv_cuda_gemv_q4_0_bias` signature.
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
        }
    }

    fn enqueue_forward_to_logits(&self, token_id: u32, pos: usize) -> CoreResult<()> {
        if pos >= self.spec.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaResidentDecodeSession position exceeds max_seq_len",
            ));
        }
        let h = self.spec.hidden_dim as u32;
        let q_dim = self.spec.q_dim();
        let kv_dim = self.spec.kv_dim();
        let mut vocab = self.spec.vocab_size as u32;
        let mut tok = token_id;
        let mut hidden_u = h;
        let mut eps = self.spec.rms_eps;

        // 1. Embedding lookup.
        {
            let mut emb = self.d_embed;
            let mut dst = self.d_hidden;
            let mut params: [*mut c_void; 5] = [
                (&raw mut emb).cast(),
                (&raw mut dst).cast(),
                (&raw mut tok).cast(),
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
        let pos_u = pos as u32;
        let ffn_u = self.spec.ffn_dim as u32;

        // 2. Transformer layers.
        for layer in &self.layers {
            // Pre-attention RMSNorm.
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

            // Q, K, V projections.
            self.enqueue_linear(
                self.d_normed,
                layer.q_w,
                layer.q_bias,
                self.d_q,
                self.spec.hidden_dim,
                q_dim,
            )?;
            self.enqueue_linear(
                self.d_normed,
                layer.k_w,
                layer.k_bias,
                self.d_k,
                self.spec.hidden_dim,
                kv_dim,
            )?;
            self.enqueue_linear(
                self.d_normed,
                layer.v_w,
                layer.v_bias,
                self.d_v,
                self.spec.hidden_dim,
                kv_dim,
            )?;

            // RoPE + KV cache write.
            {
                let mut q = self.d_q;
                let mut k = self.d_k;
                let mut v = self.d_v;
                let mut inv = self.d_inv_freqs;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut p_u = pos_u;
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
                    (&raw mut p_u).cast(),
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

            // Split-KV online-softmax Flash-Decoding GQA.
            {
                let mut q = self.d_q;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut out = self.d_attn_out;
                let mut nq_u = num_q_u;
                let mut gr_u = gqa_ratio;
                let mut hd_u = head_dim_u;
                let mut kvd_u = kv_dim_u;
                let mut p_u = pos_u;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut q).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut out).cast(),
                    (&raw mut nq_u).cast(),
                    (&raw mut gr_u).cast(),
                    (&raw mut hd_u).cast(),
                    (&raw mut kvd_u).cast(),
                    (&raw mut p_u).cast(),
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

            // O projection.
            self.enqueue_linear(
                self.d_attn_out,
                layer.o_w,
                0,
                self.d_o_out,
                q_dim,
                self.spec.hidden_dim,
            )?;

            // Fused residual add + pre-FFN RMSNorm.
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

            // SwiGLU Gate + Up + fused SiLU*Mul + Down.
            self.enqueue_linear(
                self.d_normed,
                layer.gate_w,
                0,
                self.d_gate,
                self.spec.hidden_dim,
                self.spec.ffn_dim,
            )?;
            self.enqueue_linear(
                self.d_normed,
                layer.up_w,
                0,
                self.d_up,
                self.spec.hidden_dim,
                self.spec.ffn_dim,
            )?;
            {
                let mut g = self.d_gate;
                let mut u = self.d_up;
                let mut n_u = ffn_u;
                let mut params: [*mut c_void; 3] = [
                    (&raw mut g).cast(),
                    (&raw mut u).cast(),
                    (&raw mut n_u).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.silu_mul_f32,
                        [(self.spec.ffn_dim.div_ceil(256)) as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
            self.enqueue_linear(
                self.d_gate,
                layer.down_w,
                0,
                self.d_ffn_out,
                self.spec.ffn_dim,
                self.spec.hidden_dim,
            )?;

            // Post-FFN residual add.
            {
                let mut dst = self.d_hidden;
                let mut src = self.d_ffn_out;
                let mut n_u = hidden_u;
                let mut params: [*mut c_void; 3] = [
                    (&raw mut dst).cast(),
                    (&raw mut src).cast(),
                    (&raw mut n_u).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.add_vec_f32,
                        [(self.spec.hidden_dim.div_ceil(256)) as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }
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
        )
    }

    /// Runs one autoregressive token step on GPU and copies back the full `[vocab_size]` FP32 logits.
    pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_forward_to_logits(token_id, pos)?;
        let mut host_bytes = vec![0_u8; self.spec.vocab_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut host_bytes, self.d_logits, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(le_bytes_to_f32_vec(&host_bytes))
    }

    /// Runs one autoregressive token step + GPU argmax, copying back only 4 bytes (`u32` token ID).
    pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_forward_to_logits(token_id, pos)?;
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
            )?;
        }
        let mut tok_bytes = [0_u8; 4];
        self.driver
            .memcpy_dtoh_async(&mut tok_bytes, self.d_argmax, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(u32::from_le_bytes(tok_bytes))
    }
}

fn resolve_resident_funcs(
    driver: &DynamicCudaDriver,
    module: usize,
) -> CoreResult<ResidentCudaFuncs> {
    Ok(ResidentCudaFuncs {
        embed_f16: driver.get_function(module, b"tv_cuda_embed_f16\0")?,
        rmsnorm_1row: driver.get_function(module, b"tv_cuda_rmsnorm_1row\0")?,
        add_rmsnorm_1row: driver.get_function(module, b"tv_cuda_add_rmsnorm_1row\0")?,
        add_vec_f32: driver.get_function(module, b"tv_cuda_add_vec_f32\0")?,
        gemv_f16_bias: driver.get_function(module, b"tv_cuda_gemv_f16_bias\0")?,
        gemv_q4_0_bias: driver.get_function(module, b"tv_cuda_gemv_q4_0_bias\0")?,
        rope_kv_write_f16: driver.get_function(module, b"tv_cuda_rope_kv_write_f16\0")?,
        gqa_decode_f16kv: driver.get_function(module, b"tv_cuda_gqa_decode_f16kv\0")?,
        silu_mul_f32: driver.get_function(module, b"tv_cuda_silu_mul_f32\0")?,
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
    fn f16_and_q4_0_transposed_packing_roundtrip_accurately() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);

        let in_dim = 32;
        let out_dim = 4;
        let mut w = vec![0.0_f32; in_dim * out_dim];
        for r in 0..in_dim {
            for c in 0..out_dim {
                w[r * out_dim + c] = ((r as f32 - 16.0) / 16.0) * (0.25 * (c as f32 + 1.0));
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

        let packed_q4 = pack_f32_transposed_to_q4_0(&w, in_dim, out_dim);
        assert_eq!(packed_q4.len(), out_dim * CUDA_Q4_0_BLOCK_BYTES);
        for c in 0..out_dim {
            let blk = &packed_q4[c * 18..(c + 1) * 18];
            let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..16 {
                let p = blk[2 + j];
                let v0 = d * (((p & 0x0F) as i32 - 8) as f32);
                let v1 = d * (((p >> 4) as i32 - 8) as f32);
                let tol = d * 0.55 + 1e-3;
                assert!((v0 - w[j * out_dim + c]).abs() <= tol);
                assert!((v1 - w[(j + 16) * out_dim + c]).abs() <= tol);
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
            "tv_cuda_add_vec_f32",
            "tv_cuda_gemv_f16_bias",
            "tv_cuda_gemv_q4_0_bias",
            "tv_cuda_rope_kv_write_f16",
            "tv_cuda_gqa_decode_f16kv",
            "tv_cuda_silu_mul_f32",
            "tv_cuda_argmax_f32",
        ] {
            assert!(
                CUDA_RESIDENT_SM70_SOURCE.contains(sym),
                "missing CUDA kernel symbol {sym}"
            );
        }
    }
}
