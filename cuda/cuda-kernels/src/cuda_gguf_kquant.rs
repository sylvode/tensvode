//! GPU-resident native GGML K-Quant & Sparse Top-K MoE CUDA executor (`CudaGgufSlabExecutor`)
//! plus zero-FP32-inflation direct-GGUF CUDA Graph resident Transformer session
//! (`CudaGgufResidentSession`).
//!
//! Compiles zero-SDK at runtime via `DynamicNvrtc` (SM70 V100 through SM120 Blackwell) and
//! supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, and
//! `GGML_TYPE_NVFP4` (type 40) directly in GPU VRAM.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_gguf_batch::CudaMultiSlotPool;
use crate::cuda_gguf_dp4a_src::CUDA_GGUF_DP4A_EXT_SOURCE;
use crate::cuda_gguf_kquant_src::CUDA_GGUF_KQUANT_SOURCE;
use crate::cuda_gguf_prefill::GgufPrefillState;
use crate::cuda_resident_quant_src::CUDA_RESIDENT_QUANT_EXT_SOURCE;
use crate::cuda_resident_src::CUDA_RESIDENT_SM70_SOURCE;

/// GGML type constants matching `tensvode-loader-gguf`.
pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q4_0: u32 = 2;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_Q5_K: u32 = 13;
pub const GGML_Q6_K: u32 = 14;
pub const GGML_IQ4_XS: u32 = 23;
pub const GGML_BF16: u32 = 30;
pub const GGML_NVFP4: u32 = 40;

/// Returns `(block_elems, block_bytes)` for supported direct-GPU GGML quantization formats.
#[must_use]
pub const fn ggml_cuda_block_layout(ggml_type: u32) -> Option<(usize, usize)> {
    match ggml_type {
        GGML_F32 => Some((1, 4)),
        GGML_F16 | GGML_BF16 => Some((1, 2)),
        GGML_Q4_0 => Some((32, 18)),
        GGML_Q8_0 => Some((32, 34)),
        GGML_Q4_K => Some((256, 144)),
        GGML_Q5_K => Some((256, 176)),
        GGML_Q6_K => Some((256, 210)),
        GGML_IQ4_XS => Some((256, 136)),
        GGML_NVFP4 => Some((64, 36)),
        _ => None,
    }
}

/// Computes `(blocks_per_row, row_bytes)` for a supported GGML matrix with `in_dim` columns.
pub fn ggml_cuda_row_layout(ggml_type: u32, in_dim: usize) -> CoreResult<(usize, usize)> {
    let (be, bb) = ggml_cuda_block_layout(ggml_type).ok_or(CoreError::Unsupported(
        "unsupported GGML quantization type for direct CUDA K-Quant kernel",
    ))?;
    if in_dim == 0 || in_dim % be != 0 {
        return Err(CoreError::InvalidLayout(
            "GGML matrix in_dim is not divisible by quantization block size",
        ));
    }
    let blocks = in_dim / be;
    let row_bytes = blocks
        .checked_mul(bb)
        .ok_or(CoreError::InvalidLayout("GGML row byte size overflow"))?;
    Ok((blocks, row_bytes))
}

fn fingerprint_slab(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (len as u64);
    let sample_offsets = [0, len / 4, len / 2, (len * 3) / 4, len.saturating_sub(32)];
    for off in sample_offsets {
        let end = (off + 32).min(len);
        if off < end {
            for &b in &bytes[off..end] {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

fn f32_slice_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_to_le(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct SlabCacheEntry {
    d_ptr: u64,
    byte_len: usize,
}

struct SlabExecutorInner {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    stream: usize,
    module: usize,
    fn_gemv: usize,
    fn_moe_weighted: usize,
    fn_moe_slots: usize,
    d_zero_bias: u64,
    d_x: u64,
    d_x_cap: usize,
    d_out: u64,
    d_out_cap: usize,
    d_ids: u64,
    d_weights: u64,
    slabs: HashMap<u64, SlabCacheEntry>,
    cached_bytes: usize,
    vram_budget_bytes: usize,
}

unsafe impl Send for SlabExecutorInner {}

impl Drop for SlabExecutorInner {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
        for entry in self.slabs.values() {
            let _ = self.driver.free_device_bytes(entry.d_ptr);
        }
        for p in [
            self.d_zero_bias,
            self.d_x,
            self.d_out,
            self.d_ids,
            self.d_weights,
        ] {
            if p != 0 {
                let _ = self.driver.free_device_bytes(p);
            }
        }
        self.driver.unload_module(self.module);
        self.driver.destroy_stream(self.stream);
    }
}

impl SlabExecutorInner {
    fn ensure_scratch(&mut self, x_bytes: usize, out_bytes: usize) -> CoreResult<()> {
        if x_bytes > self.d_x_cap {
            if self.d_x != 0 {
                let _ = self.driver.free_device_bytes(self.d_x);
            }
            let cap = x_bytes.next_power_of_two().max(65_536);
            self.d_x = self.driver.alloc_device_bytes(cap)?;
            self.d_x_cap = cap;
        }
        if out_bytes > self.d_out_cap {
            if self.d_out != 0 {
                let _ = self.driver.free_device_bytes(self.d_out);
            }
            let cap = out_bytes.next_power_of_two().max(65_536);
            self.d_out = self.driver.alloc_device_bytes(cap)?;
            self.d_out_cap = cap;
        }
        Ok(())
    }

    fn get_or_upload_slab(&mut self, key: u64, raw: &[u8]) -> CoreResult<u64> {
        if let Some(entry) = self.slabs.get(&key) {
            if entry.byte_len == raw.len() {
                return Ok(entry.d_ptr);
            }
        }
        // Evict cache cleanly if adding this slab would exceed the VRAM budget.
        if self.cached_bytes.saturating_add(raw.len()) > self.vram_budget_bytes
            && !self.slabs.is_empty()
        {
            self.driver.synchronize_stream(self.stream)?;
            for entry in self.slabs.values() {
                let _ = self.driver.free_device_bytes(entry.d_ptr);
            }
            self.slabs.clear();
            self.cached_bytes = 0;
        }
        let d_ptr = self.driver.alloc_device_bytes(raw.len().max(256))?;
        if let Err(e) = self.driver.memcpy_htod_async(d_ptr, raw, self.stream) {
            let _ = self.driver.free_device_bytes(d_ptr);
            return Err(e);
        }
        self.cached_bytes = self.cached_bytes.saturating_add(raw.len());
        self.slabs.insert(
            key,
            SlabCacheEntry {
                d_ptr,
                byte_len: raw.len(),
            },
        );
        Ok(d_ptr)
    }
}

/// Process-global GPU-resident CUDA slab executor for `Inkling2GgufEngine` and
/// `Qwen4ExpGgufEngine` on NVIDIA GPUs (SM70 V100 through SM120 Blackwell).
pub struct CudaGgufSlabExecutor {
    inner: Mutex<SlabExecutorInner>,
}

static GLOBAL_CUDA_SLAB_EXEC: OnceLock<Result<CudaGgufSlabExecutor, &'static str>> =
    OnceLock::new();

impl CudaGgufSlabExecutor {
    /// Returns the process-global CUDA K-Quant / MoE slab executor if a live NVIDIA GPU is present.
    pub fn global() -> CoreResult<&'static Self> {
        let res = GLOBAL_CUDA_SLAB_EXEC.get_or_init(|| {
            if matches!(
                std::env::var("TV_DISABLE_CUDA")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "1" | "true" | "yes"
            ) {
                return Err("CUDA disabled by TV_DISABLE_CUDA");
            }
            Self::try_init().map_err(|_| "CUDA slab executor unavailable on this host")
        });
        match res {
            Ok(exec) => Ok(exec),
            Err(msg) => Err(CoreError::Unsupported(msg)),
        }
    }

    fn try_init() -> CoreResult<Self> {
        let driver = Arc::new(DynamicCudaDriver::open_system_or_env()?);
        let profiles = driver.enumerate_device_profiles()?;
        let prof = profiles
            .first()
            .ok_or(CoreError::Unsupported("no NVIDIA CUDA devices detected"))?;
        let primary_ctx = driver.retain_and_set_primary_context(0)?;
        let compiled = compile_cuda_source_to_ptx(
            CUDA_GGUF_KQUANT_SOURCE,
            "tv_cuda_gguf_kquant_v2_vec128",
            prof.sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let fn_gemv = driver.get_function(module, b"tv_cuda_ggml_gemv\0")?;
        let fn_moe_weighted = driver.get_function(module, b"tv_cuda_ggml_moe_topk_weighted\0")?;
        let fn_moe_slots = driver.get_function(module, b"tv_cuda_ggml_moe_topk_slots\0")?;
        let stream = driver.create_stream()?;
        let d_zero_bias = driver.alloc_device_bytes(256)?;
        driver.memset_d8_async(d_zero_bias, 0, 256, stream)?;
        let d_ids = driver.alloc_device_bytes(1024)?;
        let d_weights = driver.alloc_device_bytes(1024)?;
        driver.synchronize_stream(stream)?;

        let total_vram_bytes = driver
            .mem_info()
            .map(|(free, _)| free)
            .unwrap_or(prof.descriptor.total_memory.0);
        // Reserve 10% headroom for activations, KV cache, and CUDA runtime overhead.
        let vram_budget_bytes = (total_vram_bytes * 9) / 10;

        eprintln!(
            "[tv-cuda-moe] slab executor active: {} budget={:.1} GiB compiler={}",
            prof.descriptor.name,
            vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            compiled.compiler_used,
        );

        Ok(Self {
            inner: Mutex::new(SlabExecutorInner {
                driver,
                primary_ctx,
                stream,
                module,
                fn_gemv,
                fn_moe_weighted,
                fn_moe_slots,
                d_zero_bias,
                d_x: 0,
                d_x_cap: 0,
                d_out: 0,
                d_out_cap: 0,
                d_ids,
                d_weights,
                slabs: HashMap::new(),
                cached_bytes: 0,
                vram_budget_bytes,
            }),
        })
    }

    /// Executes `y = W * x` directly over a cached GPU-resident GGML quantized matrix.
    pub fn gemv_ggml(
        &self,
        ggml_type: u32,
        x: &[f32],
        raw_bytes: &[u8],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let (blocks, row_bytes) = ggml_cuda_row_layout(ggml_type, in_dim)?;
        if x.len() != in_dim || raw_bytes.len() != out_dim.saturating_mul(row_bytes) {
            return Err(CoreError::InvalidLayout(
                "CudaGgufSlabExecutor::gemv_ggml dimension mismatch",
            ));
        }
        let key = fingerprint_slab(raw_bytes) ^ ((raw_bytes.as_ptr() as u64).rotate_left(13));
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("CUDA slab executor mutex poisoned"))?;
        guard.driver.set_current_context(guard.primary_ctx)?;
        guard.ensure_scratch(x.len() * 4, out_dim * 4)?;
        let d_w = guard.get_or_upload_slab(key, raw_bytes)?;

        let x_le = f32_slice_to_le(x);
        guard
            .driver
            .memcpy_htod_async(guard.d_x, &x_le, guard.stream)?;

        let mut dx = guard.d_x;
        let mut dw = d_w;
        let mut db = guard.d_zero_bias;
        let mut dout = guard.d_out;
        let mut gtype = ggml_type;
        let mut in_u = in_dim as u32;
        let mut out_u = out_dim as u32;
        let mut bpr = blocks as u32;
        let mut rb = row_bytes as u32;
        let mut has_b = 0_u32;
        let mut add_r = 0_u32;
        let mut params: [*mut c_void; 11] = [
            (&raw mut dx).cast(),
            (&raw mut dw).cast(),
            (&raw mut db).cast(),
            (&raw mut dout).cast(),
            (&raw mut gtype).cast(),
            (&raw mut in_u).cast(),
            (&raw mut out_u).cast(),
            (&raw mut bpr).cast(),
            (&raw mut rb).cast(),
            (&raw mut has_b).cast(),
            (&raw mut add_r).cast(),
        ];
        unsafe {
            guard.driver.launch_kernel_raw(
                guard.fn_gemv,
                [(out_dim.div_ceil(8)) as u32, 1, 1],
                [32, 8, 1],
                0,
                guard.stream,
                &mut params,
            )?;
        }
        let mut out_bytes = vec![0_u8; out_dim * 4];
        guard
            .driver
            .memcpy_dtoh_async(&mut out_bytes, guard.d_out, guard.stream)?;
        guard.driver.synchronize_stream(guard.stream)?;
        Ok(le_to_f32_vec(&out_bytes))
    }

    /// Executes sparse Top-K weighted-sum MoE GEMV over a cached GPU-resident 3D GGML slab.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_weighted(
        &self,
        ggml_type: u32,
        x: &[f32],
        slab_bytes: &[u8],
        num_experts: usize,
        expert_ids: &[u32],
        expert_weights: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<Vec<f32>> {
        let (blocks, row_bytes) = ggml_cuda_row_layout(ggml_type, in_dim)?;
        let expected = num_experts
            .checked_mul(out_dim)
            .and_then(|v| v.checked_mul(row_bytes))
            .ok_or(CoreError::InvalidLayout("MoE slab byte overflow"))?;
        if x.len() != in_dim
            || slab_bytes.len() != expected
            || expert_ids.len() != expert_weights.len()
            || expert_ids.len() > 256
        {
            return Err(CoreError::InvalidLayout(
                "CudaGgufSlabExecutor::moe_topk_weighted invalid input",
            ));
        }
        let key = fingerprint_slab(slab_bytes) ^ ((slab_bytes.as_ptr() as u64).rotate_left(17));
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("CUDA slab executor mutex poisoned"))?;
        guard.driver.set_current_context(guard.primary_ctx)?;
        guard.ensure_scratch(x.len() * 4, out_dim * 4)?;
        let d_slab = guard.get_or_upload_slab(key, slab_bytes)?;

        guard
            .driver
            .memcpy_htod_async(guard.d_x, &f32_slice_to_le(x), guard.stream)?;
        guard
            .driver
            .memcpy_htod_async(guard.d_ids, &u32_slice_to_le(expert_ids), guard.stream)?;
        guard.driver.memcpy_htod_async(
            guard.d_weights,
            &f32_slice_to_le(expert_weights),
            guard.stream,
        )?;

        let mut dx = guard.d_x;
        let mut ds = d_slab;
        let mut did = guard.d_ids;
        let mut dw = guard.d_weights;
        let mut dout = guard.d_out;
        let mut gtype = ggml_type;
        let mut in_u = in_dim as u32;
        let mut out_u = out_dim as u32;
        let mut bpr = blocks as u32;
        let mut rb = row_bytes as u32;
        let mut tk = expert_ids.len() as u32;
        let mut params: [*mut c_void; 11] = [
            (&raw mut dx).cast(),
            (&raw mut ds).cast(),
            (&raw mut did).cast(),
            (&raw mut dw).cast(),
            (&raw mut dout).cast(),
            (&raw mut gtype).cast(),
            (&raw mut in_u).cast(),
            (&raw mut out_u).cast(),
            (&raw mut bpr).cast(),
            (&raw mut rb).cast(),
            (&raw mut tk).cast(),
        ];
        unsafe {
            guard.driver.launch_kernel_raw(
                guard.fn_moe_weighted,
                [(out_dim.div_ceil(8)) as u32, 1, 1],
                [32, 8, 1],
                0,
                guard.stream,
                &mut params,
            )?;
        }
        let mut out_bytes = vec![0_u8; out_dim * 4];
        guard
            .driver
            .memcpy_dtoh_async(&mut out_bytes, guard.d_out, guard.stream)?;
        guard.driver.synchronize_stream(guard.stream)?;
        Ok(le_to_f32_vec(&out_bytes))
    }

    /// Executes sparse Top-K per-slot MoE GEMV (used by `Inkling2GgufEngine` `NVFP4`/`Q5_K`/`Q8_0` slabs).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_slots(
        &self,
        cache_key: u64,
        ggml_type: u32,
        slab_bytes: &[u8],
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        expert_ids: &[u32],
        expert_scales: &[f32],
        x: &[f32],
        single_x: bool,
    ) -> CoreResult<Vec<f32>> {
        let (blocks, row_bytes) = ggml_cuda_row_layout(ggml_type, in_dim)?;
        let expected_slab = num_experts
            .checked_mul(out_dim)
            .and_then(|v| v.checked_mul(row_bytes))
            .ok_or(CoreError::InvalidLayout("MoE slot slab byte overflow"))?;
        let top_k = expert_ids.len();
        let expected_x = if single_x { in_dim } else { top_k * in_dim };
        if slab_bytes.len() != expected_slab
            || x.len() != expected_x
            || expert_scales.len() != top_k
            || top_k == 0
            || top_k > 256
        {
            return Err(CoreError::InvalidLayout(
                "CudaGgufSlabExecutor::moe_topk_slots invalid input",
            ));
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("CUDA slab executor mutex poisoned"))?;
        guard.driver.set_current_context(guard.primary_ctx)?;
        guard.ensure_scratch(x.len() * 4, top_k * out_dim * 4)?;
        let d_slab = guard.get_or_upload_slab(cache_key, slab_bytes)?;

        guard
            .driver
            .memcpy_htod_async(guard.d_x, &f32_slice_to_le(x), guard.stream)?;
        guard
            .driver
            .memcpy_htod_async(guard.d_ids, &u32_slice_to_le(expert_ids), guard.stream)?;
        guard.driver.memcpy_htod_async(
            guard.d_weights,
            &f32_slice_to_le(expert_scales),
            guard.stream,
        )?;

        let mut dx = guard.d_x;
        let mut ds = d_slab;
        let mut did = guard.d_ids;
        let mut dsc = guard.d_weights;
        let mut dout = guard.d_out;
        let mut gtype = ggml_type;
        let mut in_u = in_dim as u32;
        let mut out_u = out_dim as u32;
        let mut bpr = blocks as u32;
        let mut rb = row_bytes as u32;
        let mut tk = top_k as u32;
        let mut sx = u32::from(single_x);
        let mut params: [*mut c_void; 12] = [
            (&raw mut dx).cast(),
            (&raw mut ds).cast(),
            (&raw mut did).cast(),
            (&raw mut dsc).cast(),
            (&raw mut dout).cast(),
            (&raw mut gtype).cast(),
            (&raw mut in_u).cast(),
            (&raw mut out_u).cast(),
            (&raw mut bpr).cast(),
            (&raw mut rb).cast(),
            (&raw mut tk).cast(),
            (&raw mut sx).cast(),
        ];
        unsafe {
            guard.driver.launch_kernel_raw(
                guard.fn_moe_slots,
                [(out_dim.div_ceil(8)) as u32, tk, 1],
                [32, 8, 1],
                0,
                guard.stream,
                &mut params,
            )?;
        }
        let mut out_bytes = vec![0_u8; top_k * out_dim * 4];
        guard
            .driver
            .memcpy_dtoh_async(&mut out_bytes, guard.d_out, guard.stream)?;
        guard.driver.synchronize_stream(guard.stream)?;
        Ok(le_to_f32_vec(&out_bytes))
    }
}

/// Borrowed raw GGML matrix payload (zero FP32 host inflation).
#[derive(Clone, Copy, Debug)]
pub struct CudaGgufMatrixRef<'a> {
    pub ggml_type: u32,
    pub in_dim: usize,
    pub out_dim: usize,
    pub raw_bytes: &'a [u8],
}

/// Borrowed raw GGML weights for one dense Transformer layer.
#[derive(Clone, Copy, Debug)]
pub struct CudaGgufLayerRef<'a> {
    pub attn_norm: &'a [f32],
    pub q_w: CudaGgufMatrixRef<'a>,
    pub k_w: CudaGgufMatrixRef<'a>,
    pub v_w: CudaGgufMatrixRef<'a>,
    pub o_w: CudaGgufMatrixRef<'a>,
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub gate_w: CudaGgufMatrixRef<'a>,
    pub up_w: CudaGgufMatrixRef<'a>,
    pub down_w: CudaGgufMatrixRef<'a>,
}

/// Architecture spec for [`CudaGgufResidentSession`].
#[derive(Clone, Debug)]
pub struct CudaGgufResidentSpec {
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

#[derive(Clone, Copy)]
pub(crate) struct DevGgmlMat {
    pub(crate) d_ptr: u64,
    pub(crate) ggml_type: u32,
    pub(crate) in_dim: u32,
    pub(crate) out_dim: u32,
    pub(crate) blocks_per_row: u32,
    pub(crate) row_bytes: u32,
}

pub(crate) struct DevGgufLayer {
    pub(crate) attn_norm: u64,
    pub(crate) q_w: DevGgmlMat,
    pub(crate) k_w: DevGgmlMat,
    pub(crate) v_w: DevGgmlMat,
    pub(crate) o_w: DevGgmlMat,
    pub(crate) q_bias: u64,
    pub(crate) k_bias: u64,
    pub(crate) v_bias: u64,
    pub(crate) ffn_norm: u64,
    pub(crate) gate_w: DevGgmlMat,
    pub(crate) up_w: DevGgmlMat,
    pub(crate) down_w: DevGgmlMat,
    pub(crate) k_cache: u64,
    pub(crate) v_cache: u64,
}

pub(crate) struct GgufResidentFuncs {
    pub(crate) embed_lookup: usize,
    pub(crate) rmsnorm_1row: usize,
    pub(crate) add_rmsnorm_1row: usize,
    pub(crate) ggml_gemv: usize,
    pub(crate) quantize_x_q8_1: usize,
    pub(crate) ggml_gemv_dp4a: usize,
    pub(crate) ggml_dequant_to_f16: usize,
    pub(crate) ggml_embed_batch: usize,
    pub(crate) pack_qkv_batch: usize,
    pub(crate) swiglu_1row: usize,
    pub(crate) rope_kv_write_f16: usize,
    pub(crate) gqa_splitkv_part1: usize,
    pub(crate) gqa_splitkv_reduce: usize,
    pub(crate) argmax_f32: usize,
}

/// Zero-FP32-inflation GPU-resident direct-GGUF CUDA Graph Transformer session supporting
/// arbitrary per-tensor mixed GGML quantizations (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `F16`,
/// `BF16`, `F32`) + `dp4a` `Q8_1` K-Quant GEMV + cuBLAS Tensor Core prefill + Split-KV Flash-Decoding.
pub struct CudaGgufResidentSession {
    pub(crate) driver: Arc<DynamicCudaDriver>,
    pub(crate) primary_ctx: usize,
    pub(crate) sm: SmVersion,
    pub(crate) spec: CudaGgufResidentSpec,
    pub(crate) stream: usize,
    module: usize,
    pub(crate) funcs: GgufResidentFuncs,
    compiler_used: String,
    vram_bytes: usize,
    allocations: Vec<u64>,
    pub(crate) d_embed: DevGgmlMat,
    pub(crate) d_final_norm: u64,
    pub(crate) d_lm_head: DevGgmlMat,
    pub(crate) d_inv_freqs: u64,
    pub(crate) d_zero_bias: u64,
    d_step_state: u64,
    pub(crate) layers: Vec<DevGgufLayer>,
    d_hidden: u64,
    d_normed: u64,
    d_xq_qs: u64,
    d_xq_d: u64,
    d_xq_s: u64,
    d_q: u64,
    d_k: u64,
    d_v: u64,
    d_attn_out: u64,
    d_o_out: u64,
    d_gate: u64,
    d_up: u64,
    d_logits: u64,
    d_argmax: u64,
    d_split_m: u64,
    d_split_l: u64,
    d_split_acc: u64,
    split_kv_splits: u32,
    use_dp4a: bool,
    graph_exec_logits: usize,
    graph_exec_argmax: usize,
    pub(crate) prefill_state: Option<GgufPrefillState>,
    pub(crate) batch_pool: Option<CudaMultiSlotPool>,
}

unsafe impl Send for CudaGgufResidentSession {}

impl Drop for CudaGgufResidentSession {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
        if let Some(mut bp) = self.batch_pool.take() {
            bp.destroy(&self.driver);
        }
        if let Some(mut pf) = self.prefill_state.take() {
            pf.destroy(&self.driver);
        }
        self.driver.graph_exec_destroy(self.graph_exec_argmax);
        self.driver.graph_exec_destroy(self.graph_exec_logits);
        for &p in &self.allocations {
            let _ = self.driver.free_device_bytes(p);
        }
        self.driver.unload_module(self.module);
        self.driver.destroy_stream(self.stream);
    }
}

impl CudaGgufResidentSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
        spec: CudaGgufResidentSpec,
        embed_w: CudaGgufMatrixRef<'_>,
        layers: &[CudaGgufLayerRef<'_>],
        final_norm: &[f32],
        lm_head_w: CudaGgufMatrixRef<'_>,
    ) -> CoreResult<Self> {
        driver.set_current_context(primary_ctx)?;
        let combined_src = format!(
            "{CUDA_RESIDENT_SM70_SOURCE}\n{CUDA_RESIDENT_QUANT_EXT_SOURCE}\n{CUDA_GGUF_KQUANT_SOURCE}\n{CUDA_GGUF_DP4A_EXT_SOURCE}"
        );
        let compiled =
            compile_cuda_source_to_ptx(&combined_src, "tv_cuda_gguf_resident_v4_fastdq", sm)?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let funcs = GgufResidentFuncs {
            embed_lookup: driver.get_function(module, b"tv_cuda_ggml_embed_lookup\0")?,
            rmsnorm_1row: driver.get_function(module, b"tv_cuda_rmsnorm_1row\0")?,
            add_rmsnorm_1row: driver.get_function(module, b"tv_cuda_add_rmsnorm_1row\0")?,
            ggml_gemv: driver.get_function(module, b"tv_cuda_ggml_gemv\0")?,
            quantize_x_q8_1: driver.get_function(module, b"tv_cuda_quantize_x_q8_1_ggml\0")?,
            ggml_gemv_dp4a: driver.get_function(module, b"tv_cuda_ggml_gemv_dp4a\0")?,
            ggml_dequant_to_f16: driver.get_function(module, b"tv_cuda_ggml_dequant_to_f16\0")?,
            ggml_embed_batch: driver.get_function(module, b"tv_cuda_ggml_embed_batch\0")?,
            pack_qkv_batch: driver.get_function(module, b"tv_cuda_pack_qkv_batch\0")?,
            swiglu_1row: driver.get_function(module, b"tv_cuda_swiglu_1row\0")?,
            rope_kv_write_f16: driver.get_function(module, b"tv_cuda_rope_kv_write_f16\0")?,
            gqa_splitkv_part1: driver.get_function(module, b"tv_cuda_gqa_splitkv_part1\0")?,
            gqa_splitkv_reduce: driver.get_function(module, b"tv_cuda_gqa_splitkv_reduce\0")?,
            argmax_f32: driver.get_function(module, b"tv_cuda_argmax_f32\0")?,
        };
        let stream = driver.create_stream()?;

        let mut allocations = Vec::new();
        let mut vram_bytes = 0_usize;
        let alloc_zeroed =
            |allocs: &mut Vec<u64>, total: &mut usize, len: usize| -> CoreResult<u64> {
                let sz = len.max(256);
                let p = driver.alloc_device_bytes(sz)?;
                allocs.push(p);
                *total = total.saturating_add(sz);
                driver.memset_d8_async(p, 0, sz, stream)?;
                Ok(p)
            };
        let upload_bytes =
            |allocs: &mut Vec<u64>, total: &mut usize, bytes: &[u8]| -> CoreResult<u64> {
                let sz = bytes.len().max(256);
                let p = driver.alloc_device_bytes(sz)?;
                allocs.push(p);
                *total = total.saturating_add(sz);
                if !bytes.is_empty() {
                    driver.memcpy_htod_async(p, bytes, stream)?;
                }
                Ok(p)
            };
        let upload_ggml = |allocs: &mut Vec<u64>,
                           total: &mut usize,
                           m: CudaGgufMatrixRef<'_>|
         -> CoreResult<DevGgmlMat> {
            let (blocks, row_bytes) = ggml_cuda_row_layout(m.ggml_type, m.in_dim)?;
            let expected = m.out_dim.saturating_mul(row_bytes);
            if m.raw_bytes.len() != expected {
                return Err(CoreError::ArtifactCorrupted(
                    "CudaGgufResidentSession tensor byte length mismatch",
                ));
            }
            let d_ptr = upload_bytes(allocs, total, m.raw_bytes)?;
            Ok(DevGgmlMat {
                d_ptr,
                ggml_type: m.ggml_type,
                in_dim: m.in_dim as u32,
                out_dim: m.out_dim as u32,
                blocks_per_row: blocks as u32,
                row_bytes: row_bytes as u32,
            })
        };

        let d_embed = upload_ggml(&mut allocations, &mut vram_bytes, embed_w)?;
        let d_final_norm = upload_bytes(
            &mut allocations,
            &mut vram_bytes,
            &f32_slice_to_le(final_norm),
        )?;
        let d_lm_head = if lm_head_w.raw_bytes.as_ptr() == embed_w.raw_bytes.as_ptr()
            && lm_head_w.raw_bytes.len() == embed_w.raw_bytes.len()
        {
            d_embed
        } else {
            upload_ggml(&mut allocations, &mut vram_bytes, lm_head_w)?
        };

        let half_dim = spec.head_dim / 2;
        let inv_freqs: Vec<f32> = (0..half_dim)
            .map(|i| 1.0_f32 / spec.rope_theta.powf((2 * i) as f32 / spec.head_dim as f32))
            .collect();
        let d_inv_freqs = upload_bytes(
            &mut allocations,
            &mut vram_bytes,
            &f32_slice_to_le(&inv_freqs),
        )?;
        let d_zero_bias = alloc_zeroed(&mut allocations, &mut vram_bytes, 256)?;
        let d_step_state = alloc_zeroed(&mut allocations, &mut vram_bytes, 16)?;

        let q_dim = spec.num_q_heads * spec.head_dim;
        let kv_dim = spec.num_kv_heads * spec.head_dim;
        let kv_cache_bytes = spec.max_seq_len.saturating_mul(kv_dim).saturating_mul(2);

        let mut dev_layers = Vec::with_capacity(layers.len());
        for l in layers {
            let attn_norm = upload_bytes(
                &mut allocations,
                &mut vram_bytes,
                &f32_slice_to_le(l.attn_norm),
            )?;
            let q_w = upload_ggml(&mut allocations, &mut vram_bytes, l.q_w)?;
            let k_w = upload_ggml(&mut allocations, &mut vram_bytes, l.k_w)?;
            let v_w = upload_ggml(&mut allocations, &mut vram_bytes, l.v_w)?;
            let o_w = upload_ggml(&mut allocations, &mut vram_bytes, l.o_w)?;
            let q_bias = match l.q_bias {
                Some(b) => upload_bytes(&mut allocations, &mut vram_bytes, &f32_slice_to_le(b))?,
                None => 0,
            };
            let k_bias = match l.k_bias {
                Some(b) => upload_bytes(&mut allocations, &mut vram_bytes, &f32_slice_to_le(b))?,
                None => 0,
            };
            let v_bias = match l.v_bias {
                Some(b) => upload_bytes(&mut allocations, &mut vram_bytes, &f32_slice_to_le(b))?,
                None => 0,
            };
            let ffn_norm = upload_bytes(
                &mut allocations,
                &mut vram_bytes,
                &f32_slice_to_le(l.ffn_norm),
            )?;
            let gate_w = upload_ggml(&mut allocations, &mut vram_bytes, l.gate_w)?;
            let up_w = upload_ggml(&mut allocations, &mut vram_bytes, l.up_w)?;
            let down_w = upload_ggml(&mut allocations, &mut vram_bytes, l.down_w)?;
            let k_cache = alloc_zeroed(&mut allocations, &mut vram_bytes, kv_cache_bytes)?;
            let v_cache = alloc_zeroed(&mut allocations, &mut vram_bytes, kv_cache_bytes)?;
            dev_layers.push(DevGgufLayer {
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

        let split_kv_splits: u32 = if spec.max_seq_len >= 4096 { 32 } else { 16 };
        let split_slots = spec.num_q_heads.saturating_mul(split_kv_splits as usize);
        let max_q8_blocks = spec.hidden_dim.max(q_dim).max(spec.ffn_dim).div_ceil(32);
        let d_hidden = alloc_zeroed(&mut allocations, &mut vram_bytes, spec.hidden_dim * 4)?;
        let d_normed = alloc_zeroed(&mut allocations, &mut vram_bytes, spec.hidden_dim * 4)?;
        let d_xq_qs = alloc_zeroed(&mut allocations, &mut vram_bytes, max_q8_blocks * 32)?;
        let d_xq_d = alloc_zeroed(&mut allocations, &mut vram_bytes, max_q8_blocks * 4)?;
        let d_xq_s = alloc_zeroed(&mut allocations, &mut vram_bytes, max_q8_blocks * 4)?;
        let d_q = alloc_zeroed(&mut allocations, &mut vram_bytes, q_dim * 4)?;
        let d_k = alloc_zeroed(&mut allocations, &mut vram_bytes, kv_dim * 4)?;
        let d_v = alloc_zeroed(&mut allocations, &mut vram_bytes, kv_dim * 4)?;
        let d_attn_out = alloc_zeroed(&mut allocations, &mut vram_bytes, q_dim * 4)?;
        let d_o_out = alloc_zeroed(&mut allocations, &mut vram_bytes, spec.hidden_dim * 4)?;
        let d_gate = alloc_zeroed(&mut allocations, &mut vram_bytes, spec.ffn_dim * 4)?;
        let d_up = alloc_zeroed(&mut allocations, &mut vram_bytes, spec.ffn_dim * 4)?;
        let d_logits = alloc_zeroed(&mut allocations, &mut vram_bytes, spec.vocab_size * 4)?;
        let d_argmax = alloc_zeroed(&mut allocations, &mut vram_bytes, 16)?;
        let d_split_m = alloc_zeroed(&mut allocations, &mut vram_bytes, split_slots * 4)?;
        let d_split_l = alloc_zeroed(&mut allocations, &mut vram_bytes, split_slots * 4)?;
        let d_split_acc = alloc_zeroed(
            &mut allocations,
            &mut vram_bytes,
            split_slots * spec.head_dim * 4,
        )?;
        driver.synchronize_stream(stream)?;

        let use_dp4a = matches!(
            std::env::var("TV_CUDA_KQUANT_DP4A")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "on" | "yes"
        );

        let mut session = Self {
            driver,
            primary_ctx,
            sm,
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
            d_step_state,
            layers: dev_layers,
            d_hidden,
            d_normed,
            d_xq_qs,
            d_xq_d,
            d_xq_s,
            d_q,
            d_k,
            d_v,
            d_attn_out,
            d_o_out,
            d_gate,
            d_up,
            d_logits,
            d_argmax,
            d_split_m,
            d_split_l,
            d_split_acc,
            split_kv_splits,
            use_dp4a,
            graph_exec_logits: 0,
            graph_exec_argmax: 0,
            prefill_state: None,
            batch_pool: None,
        };
        if !matches!(
            std::env::var("TV_CUDA_BATCH_PREFILL")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "off" | "no"
        ) {
            if let Ok(st) = crate::cuda_gguf_prefill::GgufPrefillState::new(
                &session.driver,
                session.stream,
                session.sm,
                session.spec.hidden_dim,
                q_dim,
                kv_dim,
                session.spec.ffn_dim,
            ) {
                session.prefill_state = Some(st);
            }
        }
        if !matches!(
            std::env::var("TV_CUDA_GRAPH").unwrap_or_default().trim(),
            "0" | "false"
        ) {
            if let Ok(exec) = session.capture_graph(false) {
                session.graph_exec_logits = exec;
            }
            if let Ok(exec) = session.capture_graph(true) {
                session.graph_exec_argmax = exec;
            }
        }
        Ok(session)
    }

    #[must_use]
    pub const fn allocated_vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[must_use]
    pub const fn cuda_graph_active(&self) -> bool {
        self.graph_exec_argmax != 0 && self.graph_exec_logits != 0
    }

    #[must_use]
    pub fn compiler_used(&self) -> &str {
        &self.compiler_used
    }

    fn capture_graph(&self, include_argmax: bool) -> CoreResult<usize> {
        self.driver.synchronize_stream(self.stream)?;
        self.driver.stream_begin_capture(self.stream)?;
        let enq = self.enqueue_forward().and_then(|()| {
            if include_argmax {
                self.enqueue_argmax()
            } else {
                Ok(())
            }
        });
        let graph = self.driver.stream_end_capture(self.stream)?;
        if let Err(e) = enq {
            self.driver.graph_destroy(graph);
            return Err(e);
        }
        let exec = self.driver.graph_instantiate(graph);
        self.driver.graph_destroy(graph);
        exec
    }

    fn enqueue_quantize_x_q8_1(&self, d_x: u64, k: u32) -> CoreResult<()> {
        if !self.use_dp4a {
            return Ok(());
        }
        let mut x = d_x;
        let mut xq_qs = self.d_xq_qs;
        let mut xq_d = self.d_xq_d;
        let mut xq_s = self.d_xq_s;
        let mut ku = k;
        let mut nb = k.div_ceil(32);
        let mut params: [*mut c_void; 6] = [
            (&raw mut x).cast(),
            (&raw mut xq_qs).cast(),
            (&raw mut xq_d).cast(),
            (&raw mut xq_s).cast(),
            (&raw mut ku).cast(),
            (&raw mut nb).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.quantize_x_q8_1,
                [nb, 1, 1],
                [32, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn enqueue_ggml_gemv(
        &self,
        d_x: u64,
        w: DevGgmlMat,
        d_bias: u64,
        d_y: u64,
        add_res: bool,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut wp = w.d_ptr;
        let mut b = if d_bias != 0 {
            d_bias
        } else {
            self.d_zero_bias
        };
        let mut y = d_y;
        let mut gt = w.ggml_type;
        let mut in_u = w.in_dim;
        let mut out_u = w.out_dim;
        let mut bpr = w.blocks_per_row;
        let mut rb = w.row_bytes;
        let mut has_b = u32::from(d_bias != 0);
        let mut add_r = u32::from(add_res);
        if self.use_dp4a {
            let mut xq_qs = self.d_xq_qs;
            let mut xq_d = self.d_xq_d;
            let mut xq_s = self.d_xq_s;
            let mut params: [*mut c_void; 14] = [
                (&raw mut x).cast(),
                (&raw mut xq_qs).cast(),
                (&raw mut xq_d).cast(),
                (&raw mut xq_s).cast(),
                (&raw mut wp).cast(),
                (&raw mut b).cast(),
                (&raw mut y).cast(),
                (&raw mut gt).cast(),
                (&raw mut in_u).cast(),
                (&raw mut out_u).cast(),
                (&raw mut bpr).cast(),
                (&raw mut rb).cast(),
                (&raw mut has_b).cast(),
                (&raw mut add_r).cast(),
            ];
            return unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.ggml_gemv_dp4a,
                    [w.out_dim.div_ceil(4), 1, 1],
                    [32, 4, 1],
                    0,
                    self.stream,
                    &mut params,
                )
            };
        }
        let mut params: [*mut c_void; 11] = [
            (&raw mut x).cast(),
            (&raw mut wp).cast(),
            (&raw mut b).cast(),
            (&raw mut y).cast(),
            (&raw mut gt).cast(),
            (&raw mut in_u).cast(),
            (&raw mut out_u).cast(),
            (&raw mut bpr).cast(),
            (&raw mut rb).cast(),
            (&raw mut has_b).cast(),
            (&raw mut add_r).cast(),
        ];
        // Adaptive warp-per-block occupancy so small projections (K/V out=512, Q/O/Down out=3584)
        // saturate all 132-170 SMs on H100 and RTX 5090 instead of idling half the GPU.
        let warps: u32 = if w.out_dim <= 1024 {
            1
        } else if w.out_dim <= 4096 {
            2
        } else {
            4
        };
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.ggml_gemv,
                [w.out_dim.div_ceil(warps), 1, 1],
                [32, warps, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    fn enqueue_forward(&self) -> CoreResult<()> {
        let mut hidden_u = self.spec.hidden_dim as u32;
        let mut eps = self.spec.rms_eps;
        let mut vocab_u = self.spec.vocab_size as u32;
        let mut emb_ptr = self.d_embed.d_ptr;
        let mut emb_gt = self.d_embed.ggml_type;
        let mut emb_rb = self.d_embed.row_bytes;
        let mut hid = self.d_hidden;
        let mut ss = self.d_step_state;

        {
            let mut params: [*mut c_void; 7] = [
                (&raw mut emb_ptr).cast(),
                (&raw mut hid).cast(),
                (&raw mut ss).cast(),
                (&raw mut emb_gt).cast(),
                (&raw mut vocab_u).cast(),
                (&raw mut hidden_u).cast(),
                (&raw mut emb_rb).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.embed_lookup,
                    [hidden_u.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut params,
                )?;
            }
        }

        let half_dim = (self.spec.head_dim / 2) as u32;
        let num_q_u = self.spec.num_q_heads as u32;
        let num_kv_u = self.spec.num_kv_heads as u32;
        let gqa_ratio = (self.spec.num_q_heads / self.spec.num_kv_heads) as u32;
        let head_dim_u = self.spec.head_dim as u32;
        let kv_dim_u = (self.spec.num_kv_heads * self.spec.head_dim) as u32;
        let ffn_u = self.spec.ffn_dim as u32;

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

            self.enqueue_quantize_x_q8_1(self.d_normed, hidden_u)?;
            self.enqueue_ggml_gemv(self.d_normed, layer.q_w, layer.q_bias, self.d_q, false)?;
            self.enqueue_ggml_gemv(self.d_normed, layer.k_w, layer.k_bias, self.d_k, false)?;
            self.enqueue_ggml_gemv(self.d_normed, layer.v_w, layer.v_bias, self.d_v, false)?;

            {
                let mut q = self.d_q;
                let mut k = self.d_k;
                let mut v = self.d_v;
                let mut inv = self.d_inv_freqs;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut hd = head_dim_u;
                let mut nq = num_q_u;
                let mut nkv = num_kv_u;
                let mut kvd = kv_dim_u;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut q).cast(),
                    (&raw mut k).cast(),
                    (&raw mut v).cast(),
                    (&raw mut inv).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut ss).cast(),
                    (&raw mut hd).cast(),
                    (&raw mut nq).cast(),
                    (&raw mut nkv).cast(),
                    (&raw mut kvd).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.rope_kv_write_f16,
                        [half_dim.div_ceil(32), num_q_u, 1],
                        [32, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            {
                let mut q = self.d_q;
                let mut kc = layer.k_cache;
                let mut vc = layer.v_cache;
                let mut sm = self.d_split_m;
                let mut sl = self.d_split_l;
                let mut sa = self.d_split_acc;
                let mut nq = num_q_u;
                let mut gr = gqa_ratio;
                let mut hd = head_dim_u;
                let mut kvd = kv_dim_u;
                let mut ns = self.split_kv_splits;
                let mut p1: [*mut c_void; 12] = [
                    (&raw mut q).cast(),
                    (&raw mut kc).cast(),
                    (&raw mut vc).cast(),
                    (&raw mut sm).cast(),
                    (&raw mut sl).cast(),
                    (&raw mut sa).cast(),
                    (&raw mut ss).cast(),
                    (&raw mut nq).cast(),
                    (&raw mut gr).cast(),
                    (&raw mut hd).cast(),
                    (&raw mut kvd).cast(),
                    (&raw mut ns).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gqa_splitkv_part1,
                        [num_q_u, self.split_kv_splits, 1],
                        [128, 1, 1],
                        0,
                        self.stream,
                        &mut p1,
                    )?;
                }
                let mut out = self.d_attn_out;
                let mut p2: [*mut c_void; 7] = [
                    (&raw mut sm).cast(),
                    (&raw mut sl).cast(),
                    (&raw mut sa).cast(),
                    (&raw mut out).cast(),
                    (&raw mut nq).cast(),
                    (&raw mut hd).cast(),
                    (&raw mut ns).cast(),
                ];
                let red_threads = (head_dim_u.div_ceil(32) * 32).clamp(32, 256);
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.gqa_splitkv_reduce,
                        [num_q_u, 1, 1],
                        [red_threads, 1, 1],
                        0,
                        self.stream,
                        &mut p2,
                    )?;
                }
            }

            self.enqueue_quantize_x_q8_1(self.d_attn_out, layer.o_w.in_dim)?;
            self.enqueue_ggml_gemv(self.d_attn_out, layer.o_w, 0, self.d_o_out, false)?;

            {
                let mut h_ptr = self.d_hidden;
                let mut delta = self.d_o_out;
                let mut w = layer.ffn_norm;
                let mut y = self.d_normed;
                let mut params: [*mut c_void; 6] = [
                    (&raw mut h_ptr).cast(),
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

            self.enqueue_quantize_x_q8_1(self.d_normed, hidden_u)?;
            self.enqueue_ggml_gemv(self.d_normed, layer.gate_w, 0, self.d_gate, false)?;
            self.enqueue_ggml_gemv(self.d_normed, layer.up_w, 0, self.d_up, false)?;

            {
                let mut g = self.d_gate;
                let mut u = self.d_up;
                let mut n = ffn_u;
                let mut params: [*mut c_void; 3] = [
                    (&raw mut g).cast(),
                    (&raw mut u).cast(),
                    (&raw mut n).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        self.funcs.swiglu_1row,
                        [ffn_u.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        self.stream,
                        &mut params,
                    )?;
                }
            }

            self.enqueue_quantize_x_q8_1(self.d_gate, ffn_u)?;
            self.enqueue_ggml_gemv(self.d_gate, layer.down_w, 0, self.d_hidden, true)?;
        }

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
        self.enqueue_quantize_x_q8_1(self.d_normed, hidden_u)?;
        self.enqueue_ggml_gemv(self.d_normed, self.d_lm_head, 0, self.d_logits, false)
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

    fn upload_step(&self, token_id: u32, pos: usize) -> CoreResult<()> {
        if pos >= self.spec.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaGgufResidentSession position exceeds max_seq_len",
            ));
        }
        let mut buf = [0_u8; 8];
        buf[0..4].copy_from_slice(&token_id.to_le_bytes());
        buf[4..8].copy_from_slice(&(pos as u32).to_le_bytes());
        self.driver
            .memcpy_htod_async(self.d_step_state, &buf, self.stream)
    }

    pub fn reset_kv(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
    }

    pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.upload_step(token_id, pos)?;
        if self.graph_exec_logits != 0 {
            self.driver
                .launch_graph_exec(self.graph_exec_logits, self.stream)?;
        } else {
            self.enqueue_forward()?;
        }
        let mut out = vec![0_u8; self.spec.vocab_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.d_logits, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(le_to_f32_vec(&out))
    }

    pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.upload_step(token_id, pos)?;
        if self.graph_exec_argmax != 0 {
            self.driver
                .launch_graph_exec(self.graph_exec_argmax, self.stream)?;
        } else {
            self.enqueue_forward()?;
            self.enqueue_argmax()?;
        }
        let mut out = [0_u8; 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.d_argmax, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(u32::from_le_bytes(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_kquant_source_is_header_free_and_declares_all_entry_points() {
        assert!(!CUDA_GGUF_KQUANT_SOURCE.contains("#include"));
        for sym in [
            "tv_cuda_ggml_gemv",
            "tv_cuda_ggml_moe_topk_weighted",
            "tv_cuda_ggml_moe_topk_slots",
            "tv_cuda_ggml_embed_lookup",
            "tv_cuda_swiglu_1row",
        ] {
            assert!(
                CUDA_GGUF_KQUANT_SOURCE.contains(sym),
                "missing GGUF K-Quant CUDA kernel {sym}"
            );
        }
        assert_eq!(ggml_cuda_block_layout(GGML_Q4_K), Some((256, 144)));
        assert_eq!(ggml_cuda_block_layout(GGML_Q5_K), Some((256, 176)));
        assert_eq!(ggml_cuda_block_layout(GGML_Q6_K), Some((256, 210)));
        assert_eq!(ggml_cuda_block_layout(GGML_IQ4_XS), Some((256, 136)));
        assert_eq!(ggml_cuda_block_layout(GGML_NVFP4), Some((64, 36)));
    }
}
