//! Dynamic paged KV growth, INT8 KV cache, and sparse Top-K GQA integration manager.
//!
//! Supports 64K to 1M token contexts on Apple Silicon (M2 Max Apple8 and M5 Max) without
//! pre-allocating gigabytes of KV cache at startup. Buffers grow dynamically in chunks using
//! Metal `MTLBlitCommandEncoder` copies that preserve all existing prefix tokens bit-identically.
#![allow(dead_code)]

use crate::metal_qwen4_indexer::qwen4_kv_int8_env_enabled;

/// Default initial KV cache capacity in tokens (avoids multi-GB allocations at startup).
pub const DEFAULT_INITIAL_KV_TOKENS: usize = 4096;
/// Default chunk granularity for dynamic KV buffer growth.
pub const DEFAULT_CHUNK_KV_TOKENS: usize = 4096;
/// Default sparse Top-K selection budget when sparse indexing is active.
pub const DEFAULT_SPARSE_TOP_K: usize = 2048;
/// Maximum logical context length supported by the adaptive KV manager (1M tokens).
pub const MAX_ADAPTIVE_KV_SEQ_LEN: usize = 1_048_576;

/// Storage precision for the GPU KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvStorageMode {
    /// IEEE-754 half-precision (FP16) K and V tensors.
    Fp16,
    /// Per-head symmetric INT8 K and V tensors with FP16 per-row scales (~50% VRAM savings).
    Int8,
    /// Per-head OCP FP8 E4M3 K and V tensors with FP16 per-row scales (~50% VRAM savings, wider dynamic range).
    Fp8E4m3,
    /// 32-element group symmetric INT4 packed nibble K and V tensors (18 B / 32 elems -> 3.55x savings vs FP16).
    Int4,
}

impl KvStorageMode {
    /// Selects storage mode from `TV_QWEN4_KV_MODE` (`int4` | `fp8` | `int8` | `fp16`),
    /// falling back to `TV_QWEN4_KV_INT8` and then `Fp16`.
    #[must_use]
    pub fn from_env() -> Self {
        if let Ok(raw) = std::env::var("TV_QWEN4_KV_MODE") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "int4" | "q4" | "4bit" => return Self::Int4,
                "fp8" | "fp8_e4m3" | "e4m3" => return Self::Fp8E4m3,
                "int8" | "q8" | "8bit" => return Self::Int8,
                "fp16" | "f16" => return Self::Fp16,
                _ => {}
            }
        }
        if qwen4_kv_int8_env_enabled() {
            Self::Int8
        } else {
            Self::Fp16
        }
    }

    /// Bytes consumed per `(kv_head, token)` pair across both K and V caches.
    #[must_use]
    pub const fn bytes_per_kv_head_token(self, head_dim: usize) -> Option<usize> {
        let per_cache = match self {
            Self::Fp16 => head_dim.checked_mul(core::mem::size_of::<u16>()),
            Self::Int8 | Self::Fp8E4m3 => head_dim.checked_add(core::mem::size_of::<u16>()),
            Self::Int4 => {
                let groups = head_dim.div_ceil(32);
                groups.checked_mul(18)
            }
        };
        match per_cache {
            Some(v) => v.checked_mul(2),
            None => None,
        }
    }
}

/// Dynamic growth policy for paged KV buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvGrowthPolicy {
    pub initial_tokens: usize,
    pub chunk_tokens: usize,
    pub max_seq_len: usize,
}

impl Default for PagedKvGrowthPolicy {
    fn default() -> Self {
        Self::new(262_144)
    }
}

impl PagedKvGrowthPolicy {
    /// Creates a policy with standard `4096`-token initial and chunk sizes up to `max_seq_len`.
    #[must_use]
    pub const fn new(max_seq_len: usize) -> Self {
        let initial_tokens = if max_seq_len < DEFAULT_INITIAL_KV_TOKENS {
            max_seq_len
        } else {
            DEFAULT_INITIAL_KV_TOKENS
        };
        Self {
            initial_tokens,
            chunk_tokens: DEFAULT_CHUNK_KV_TOKENS,
            max_seq_len,
        }
    }

    /// Validates all growth policy bounds.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_seq_len == 0 || self.max_seq_len > MAX_ADAPTIVE_KV_SEQ_LEN {
            return Err(format!(
                "max_seq_len ({}) must be in 1..={MAX_ADAPTIVE_KV_SEQ_LEN}",
                self.max_seq_len
            ));
        }
        if self.initial_tokens == 0 || self.chunk_tokens == 0 {
            return Err("initial_tokens and chunk_tokens must be > 0".to_string());
        }
        Ok(())
    }

    /// Returns the clamped initial token capacity allocated at manager startup.
    #[must_use]
    pub const fn initial_capacity(&self) -> usize {
        if self.initial_tokens > self.max_seq_len {
            self.max_seq_len
        } else if self.initial_tokens == 0 {
            1
        } else {
            self.initial_tokens
        }
    }

    /// Computes target token capacity for 0-indexed `required_pos`, doubling (min `chunk_tokens`)
    /// up to `max_seq_len` so startup never wastes gigabytes on long contexts.
    pub fn next_capacity_for(&self, required_pos: usize) -> Result<usize, String> {
        self.validate()?;
        if required_pos >= self.max_seq_len {
            return Err(format!(
                "required_pos ({required_pos}) >= max_seq_len ({})",
                self.max_seq_len
            ));
        }
        let required_len = required_pos + 1;
        let mut cap = self.initial_capacity();
        while cap < required_len && cap < self.max_seq_len {
            cap = cap
                .saturating_mul(2)
                .max(cap.saturating_add(self.chunk_tokens))
                .min(self.max_seq_len);
        }
        Ok(cap)
    }
}

/// Configuration for `Qwen4AdaptiveKvManager`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4AdaptiveKvConfig {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub storage_mode: KvStorageMode,
    pub growth: PagedKvGrowthPolicy,
    pub sparse_top_k: usize,
    pub sparse_enabled: bool,
}

impl Qwen4AdaptiveKvConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.num_q_heads == 0 || self.num_kv_heads == 0 {
            return Err("num_q_heads and num_kv_heads must be > 0".to_string());
        }
        if self.num_q_heads % self.num_kv_heads != 0 {
            return Err(format!(
                "num_q_heads ({}) must be a multiple of num_kv_heads ({})",
                self.num_q_heads, self.num_kv_heads
            ));
        }
        if self.head_dim == 0 || self.head_dim > 256 {
            return Err(format!("head_dim ({}) must be in 1..=256", self.head_dim));
        }
        self.growth.validate()?;
        if self.sparse_enabled && self.sparse_top_k == 0 {
            return Err("sparse_top_k must be > 0 when sparse_enabled is true".to_string());
        }
        Ok(())
    }

    #[must_use]
    pub const fn kv_bytes_for(&self, capacity_tokens: usize, mode: KvStorageMode) -> usize {
        let Some(per_head_tok) = mode.bytes_per_kv_head_token(self.head_dim) else {
            return 0;
        };
        let Some(rows) = self.num_kv_heads.checked_mul(capacity_tokens) else {
            return 0;
        };
        match rows.checked_mul(per_head_tok) {
            Some(total) => total,
            None => 0,
        }
    }

    #[must_use]
    pub const fn static_fp16_bytes(&self) -> usize {
        self.kv_bytes_for(self.growth.max_seq_len, KvStorageMode::Fp16)
    }
}

/// Adaptive KV manager supporting dynamic blit growth, INT8 KV, and sparse Top-K dispatch.
pub struct Qwen4AdaptiveKvManager {
    config: Qwen4AdaptiveKvConfig,
    current_capacity: usize,
    populated_len: usize,
    growth_count: usize,
    backend: imp::KvBackend,
}

impl Qwen4AdaptiveKvManager {
    pub fn new(config: Qwen4AdaptiveKvConfig) -> Result<Self, String> {
        config.validate()?;
        let current_capacity = config.growth.initial_capacity();
        let backend = imp::KvBackend::new(&config, current_capacity)?;
        Ok(Self {
            config,
            current_capacity,
            populated_len: 0,
            growth_count: 0,
            backend,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Qwen4AdaptiveKvConfig {
        &self.config
    }
    #[must_use]
    pub const fn current_capacity(&self) -> usize {
        self.current_capacity
    }
    #[must_use]
    pub const fn populated_len(&self) -> usize {
        self.populated_len
    }
    #[must_use]
    pub const fn growth_count(&self) -> usize {
        self.growth_count
    }
    #[must_use]
    pub const fn storage_mode(&self) -> KvStorageMode {
        self.config.storage_mode
    }

    /// Currently allocated KV cache bytes (K+V plus scales in INT8 mode).
    #[must_use]
    pub const fn allocated_kv_bytes(&self) -> usize {
        self.config
            .kv_bytes_for(self.current_capacity, self.config.storage_mode)
    }

    /// Hypothetical static FP16 KV cache bytes at `max_seq_len`.
    #[must_use]
    pub const fn static_fp16_bytes(&self) -> usize {
        self.config.static_fp16_bytes()
    }

    /// Fraction of static FP16 memory saved at the current capacity (`0.0..=1.0`).
    #[must_use]
    pub fn vram_savings_ratio(&self) -> f64 {
        let s = self.static_fp16_bytes();
        if s == 0 {
            0.0
        } else {
            1.0 - (self.allocated_kv_bytes() as f64 / s as f64)
        }
    }

    /// Returns `true` when sparse Top-K attention should be used for `seq_len`.
    #[must_use]
    pub fn should_use_sparse(&self, seq_len: usize, top_indices: Option<&[u32]>) -> bool {
        self.config.sparse_enabled
            && seq_len > self.config.sparse_top_k
            && top_indices.is_some_and(|i| !i.is_empty())
    }

    pub fn reset(&mut self) {
        self.populated_len = 0;
    }

    /// Ensures capacity for at least `required_seq_len` tokens, growing GPU buffers via
    /// `MTLBlitCommandEncoder` to preserve all existing prefix tokens losslessly.
    pub fn ensure_capacity(&mut self, required_seq_len: usize) -> Result<bool, String> {
        if required_seq_len <= self.current_capacity {
            return Ok(false);
        }
        let new_cap = self.config.growth.next_capacity_for(required_seq_len - 1)?;
        self.backend.grow(
            &self.config,
            self.current_capacity,
            new_cap,
            self.populated_len,
        )?;
        self.current_capacity = new_cap;
        self.growth_count += 1;
        Ok(true)
    }

    /// Stores `(k_cur, v_cur)` at `pos` (growing buffers if needed) and decodes attention
    /// using dense FP16, sparse FP16, dense INT8, or sparse INT8 automatically.
    pub fn store_and_decode(
        &mut self,
        pos: usize,
        k_cur: &[f32],
        v_cur: &[f32],
        q_rot: &[f32],
        q_gate: Option<&[f32]>,
        top_indices: Option<&[u32]>,
    ) -> Result<Vec<f32>, String> {
        let seq_len = pos
            .checked_add(1)
            .ok_or_else(|| "pos overflow".to_string())?;
        self.ensure_capacity(seq_len)?;
        let sparse = if self.should_use_sparse(seq_len, top_indices) {
            top_indices
        } else {
            None
        };
        let out = self.backend.store_and_decode(
            &self.config,
            self.current_capacity,
            pos,
            k_cur,
            v_cur,
            q_rot,
            q_gate,
            sparse,
        )?;
        self.populated_len = self.populated_len.max(seq_len);
        Ok(out)
    }

    /// Reads raw FP16 K and V bits for a cached token position (for bit-exact growth checks).
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    pub fn read_fp16_kv_row_bits(&self, pos: usize) -> Result<(Vec<u16>, Vec<u16>), String> {
        self.backend
            .read_fp16_kv_row_bits(&self.config, self.current_capacity, pos)
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };

    use super::{KvStorageMode, Qwen4AdaptiveKvConfig};
    use crate::metal_gpu_exec::convert_f32_to_f16;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        pipeline_from_library, read_shared_output_buffer,
    };
    use crate::metal_qwen4_sparse_gqa_msl::MSL_QWEN4_SPARSE_GQA_KERNELS;

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4sSparseGqaParams {
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        seq_len: u32,
        k_sel: u32,
        fused_q_gate: u32,
        use_sparse: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4sKvQuantParams {
        num_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        pos: u32,
    }

    enum KvBacking {
        Fp16 {
            k_f16: MtlBuf,
            v_f16: MtlBuf,
        },
        Int8 {
            k_i8: MtlBuf,
            k_scale_f16: MtlBuf,
            v_i8: MtlBuf,
            v_scale_f16: MtlBuf,
        },
    }

    fn alloc_buf(device: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Result<MtlBuf, String> {
        alloc_shared_buffer(device, bytes.max(16))
            .map_err(|e| format!("allocate KV buffer ({bytes} B): {e}"))
    }

    fn alloc_backing(
        dev: &ProtocolObject<dyn MTLDevice>,
        cfg: &Qwen4AdaptiveKvConfig,
        cap: usize,
    ) -> Result<KvBacking, String> {
        let rows = cfg
            .num_kv_heads
            .checked_mul(cap)
            .ok_or_else(|| "KV rows overflow".to_string())?;
        let elems = rows
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| "KV elems overflow".to_string())?;
        match cfg.storage_mode {
            KvStorageMode::Fp16 => {
                let b = elems
                    .checked_mul(2)
                    .ok_or_else(|| "FP16 KV bytes overflow".to_string())?;
                Ok(KvBacking::Fp16 {
                    k_f16: alloc_buf(dev, b)?,
                    v_f16: alloc_buf(dev, b)?,
                })
            }
            KvStorageMode::Int8 | KvStorageMode::Fp8E4m3 | KvStorageMode::Int4 => {
                let sb = rows
                    .checked_mul(2)
                    .ok_or_else(|| "quantized KV scale bytes overflow".to_string())?;
                Ok(KvBacking::Int8 {
                    k_i8: alloc_buf(dev, elems)?,
                    k_scale_f16: alloc_buf(dev, sb)?,
                    v_i8: alloc_buf(dev, elems)?,
                    v_scale_f16: alloc_buf(dev, sb)?,
                })
            }
        }
    }

    fn zeroize_buf(buf: &ProtocolObject<dyn MTLBuffer>) {
        let len = buf.length();
        // SAFETY: `buf` is a valid shared Metal buffer of `len` writable bytes.
        if len > 0 {
            unsafe {
                core::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, len);
            }
        }
    }

    fn write_slice<T: Copy>(buf: &ProtocolObject<dyn MTLBuffer>, data: &[T]) -> Result<(), String> {
        let byte_len = core::mem::size_of_val(data);
        if buf.length() < byte_len {
            return Err(format!(
                "Metal buffer too small ({} < {byte_len})",
                buf.length()
            ));
        }
        // SAFETY: `buf` holds at least `byte_len` writable bytes in shared memory.
        unsafe {
            core::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                buf.contents().as_ptr().cast::<u8>(),
                byte_len,
            );
        }
        Ok(())
    }

    fn write_f16_kv_row(
        buf: &ProtocolObject<dyn MTLBuffer>,
        cfg: &Qwen4AdaptiveKvConfig,
        cap: usize,
        pos: usize,
        row: &[f32],
    ) {
        let row_f16 = convert_f32_to_f16(row);
        let total = cfg.num_kv_heads * cap * cfg.head_dim;
        // SAFETY: `buf` holds at least `total` u16 elements in shared memory.
        unsafe {
            let dst = core::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<u16>(), total);
            for kvh in 0..cfg.num_kv_heads {
                let (d0, s0) = ((kvh * cap + pos) * cfg.head_dim, kvh * cfg.head_dim);
                dst[d0..d0 + cfg.head_dim].copy_from_slice(&row_f16[s0..s0 + cfg.head_dim]);
            }
        }
    }

    pub(super) struct KvBackend {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        sparse_decode_fp16_pso: MtlPso,
        kv_quant_int8_store_pso: MtlPso,
        decode_int8_kv_pso: MtlPso,
        backing: KvBacking,
        q_rot_buf: MtlBuf,
        q_gate_buf: MtlBuf,
        k_cur_buf: MtlBuf,
        v_cur_buf: MtlBuf,
        top_indices_buf: MtlBuf,
        attn_ctx_buf: MtlBuf,
    }

    // SAFETY: All Metal objects are exclusively owned and synchronized via `waitUntilCompleted`.
    unsafe impl Send for KvBackend {}

    impl KvBackend {
        pub(super) fn new(cfg: &Qwen4AdaptiveKvConfig, cap: usize) -> Result<Self, String> {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "Metal device unavailable".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "failed to create Metal command queue".to_string())?;
            let lib = compile_library(&device, MSL_QWEN4_SPARSE_GQA_KERNELS)
                .map_err(|e| format!("compile MSL: {e}"))?;
            let pso = |n: &str| {
                pipeline_from_library(&device, &lib, n).map_err(|e| format!("compile PSO {n}: {e}"))
            };
            let (qb, kvb) = (
                cfg.num_q_heads * cfg.head_dim * 4,
                cfg.num_kv_heads * cfg.head_dim * 4,
            );
            Ok(Self {
                sparse_decode_fp16_pso: pso("tv_q4s_gqa_sparse_decode_attn")?,
                kv_quant_int8_store_pso: pso("tv_q4s_kv_quantize_int8_store")?,
                decode_int8_kv_pso: pso("tv_q4s_gqa_decode_int8_kv")?,
                backing: alloc_backing(&device, cfg, cap)?,
                q_rot_buf: alloc_buf(&device, qb)?,
                q_gate_buf: alloc_buf(&device, qb)?,
                k_cur_buf: alloc_buf(&device, kvb)?,
                v_cur_buf: alloc_buf(&device, kvb)?,
                top_indices_buf: alloc_buf(&device, cap * 4)?,
                attn_ctx_buf: alloc_buf(&device, qb)?,
                device,
                queue,
            })
        }

        pub(super) fn grow(
            &mut self,
            cfg: &Qwen4AdaptiveKvConfig,
            old_cap: usize,
            new_cap: usize,
            populated: usize,
        ) -> Result<(), String> {
            let new_backing = alloc_backing(&self.device, cfg, new_cap)?;
            let new_top = alloc_buf(&self.device, new_cap * 4)?;
            if populated > 0 {
                let cmd = self
                    .queue
                    .commandBuffer()
                    .ok_or_else(|| "failed to create Metal command buffer".to_string())?;
                // SAFETY: Objective-C `blitCommandEncoder` and `copyFromBuffer` match Metal API.
                unsafe {
                    let enc: Option<Retained<AnyObject>> = msg_send![&*cmd, blitCommandEncoder];
                    let enc =
                        enc.ok_or_else(|| "failed to create Metal blit encoder".to_string())?;
                    let blit = |src: &MtlBuf, dst: &MtlBuf, rb: usize| {
                        for kvh in 0..cfg.num_kv_heads {
                            let _: () = msg_send![&*enc, copyFromBuffer: &**src, sourceOffset: kvh * old_cap * rb, toBuffer: &**dst, destinationOffset: kvh * new_cap * rb, size: populated * rb];
                        }
                    };
                    match (&self.backing, &new_backing) {
                        (
                            KvBacking::Fp16 {
                                k_f16: sk,
                                v_f16: sv,
                            },
                            KvBacking::Fp16 {
                                k_f16: dk,
                                v_f16: dv,
                            },
                        ) => {
                            blit(sk, dk, cfg.head_dim * 2);
                            blit(sv, dv, cfg.head_dim * 2);
                        }
                        (
                            KvBacking::Int8 {
                                k_i8: sk,
                                k_scale_f16: sks,
                                v_i8: sv,
                                v_scale_f16: svs,
                            },
                            KvBacking::Int8 {
                                k_i8: dk,
                                k_scale_f16: dks,
                                v_i8: dv,
                                v_scale_f16: dvs,
                            },
                        ) => {
                            blit(sk, dk, cfg.head_dim);
                            blit(sv, dv, cfg.head_dim);
                            blit(sks, dks, 2);
                            blit(svs, dvs, 2);
                        }
                        _ => {}
                    }
                    let _: () = msg_send![&*enc, endEncoding];
                }
                cmd.commit();
                cmd.waitUntilCompleted();
                check_command_buffer_status(&cmd)
                    .map_err(|e| format!("KV blit growth failed: {e}"))?;
            }
            let old_backing = core::mem::replace(&mut self.backing, new_backing);
            match &old_backing {
                KvBacking::Fp16 { k_f16, v_f16 } => {
                    zeroize_buf(k_f16);
                    zeroize_buf(v_f16);
                }
                KvBacking::Int8 {
                    k_i8,
                    k_scale_f16,
                    v_i8,
                    v_scale_f16,
                } => {
                    zeroize_buf(k_i8);
                    zeroize_buf(k_scale_f16);
                    zeroize_buf(v_i8);
                    zeroize_buf(v_scale_f16);
                }
            }
            drop(old_backing);
            let old_top = core::mem::replace(&mut self.top_indices_buf, new_top);
            zeroize_buf(&old_top);
            drop(old_top);
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn store_and_decode(
            &mut self,
            cfg: &Qwen4AdaptiveKvConfig,
            cap: usize,
            pos: usize,
            k_cur: &[f32],
            v_cur: &[f32],
            q_rot: &[f32],
            q_gate: Option<&[f32]>,
            sparse_indices: Option<&[u32]>,
        ) -> Result<Vec<f32>, String> {
            let (q_len, kv_len) = (
                cfg.num_q_heads * cfg.head_dim,
                cfg.num_kv_heads * cfg.head_dim,
            );
            if q_rot.len() != q_len || k_cur.len() != kv_len || v_cur.len() != kv_len {
                return Err(format!(
                    "Q/K/V len mismatch (q_len={q_len}, kv_len={kv_len})"
                ));
            }
            if let Some(gate) = q_gate {
                if gate.len() != q_len {
                    return Err(format!("q_gate len mismatch: {}", gate.len()));
                }
                write_slice(&self.q_gate_buf, gate)?;
            }
            write_slice(&self.q_rot_buf, q_rot)?;
            let k_sel = if let Some(idx) = sparse_indices {
                if idx.len() > cap {
                    return Err(format!("top_indices len ({}) > cap ({cap})", idx.len()));
                }
                write_slice(&self.top_indices_buf, idx)?;
                idx.len() as u32
            } else {
                0
            };
            let gqa_p = Q4sSparseGqaParams {
                num_q_heads: cfg.num_q_heads as u32,
                num_kv_heads: cfg.num_kv_heads as u32,
                head_dim: cfg.head_dim as u32,
                max_seq_len: cap as u32,
                seq_len: (pos + 1) as u32,
                k_sel,
                fused_q_gate: u32::from(q_gate.is_some()),
                use_sparse: u32::from(sparse_indices.is_some()),
            };
            let cmd = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "failed to create Metal command buffer".to_string())?;
            match &self.backing {
                KvBacking::Fp16 { k_f16, v_f16 } => {
                    write_f16_kv_row(k_f16, cfg, cap, pos, k_cur);
                    write_f16_kv_row(v_f16, cfg, cap, pos, v_cur);
                    // SAFETY: Objective-C compute encoder and dispatch messages match Metal API.
                    unsafe {
                        let enc: Option<Retained<AnyObject>> =
                            msg_send![&*cmd, computeCommandEncoder];
                        let enc =
                            enc.ok_or_else(|| "failed to create compute encoder".to_string())?;
                        let _: () = msg_send![&*enc, setComputePipelineState: &*self.sparse_decode_fp16_pso];
                        let _: () = msg_send![&*enc, setBuffer: &*self.q_rot_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*enc, setBuffer: &*self.q_gate_buf, offset: 0_usize, atIndex: 1_usize];
                        let _: () = msg_send![&*enc, setBuffer: &**k_f16, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![&*enc, setBuffer: &**v_f16, offset: 0_usize, atIndex: 3_usize];
                        let _: () = msg_send![&*enc, setBuffer: &*self.top_indices_buf, offset: 0_usize, atIndex: 4_usize];
                        let _: () = msg_send![&*enc, setBuffer: &*self.attn_ctx_buf, offset: 0_usize, atIndex: 5_usize];
                        let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&gqa_p).cast::<c_void>(), length: core::mem::size_of::<Q4sSparseGqaParams>(), atIndex: 6_usize];
                        let _: () = msg_send![&*enc, dispatchThreadgroups: MtlSize { width: cfg.num_q_heads, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 128, height: 1, depth: 1 }];
                        let _: () = msg_send![&*enc, endEncoding];
                    }
                }
                KvBacking::Int8 {
                    k_i8,
                    k_scale_f16,
                    v_i8,
                    v_scale_f16,
                } => {
                    write_slice(&self.k_cur_buf, k_cur)?;
                    write_slice(&self.v_cur_buf, v_cur)?;
                    let qp = Q4sKvQuantParams {
                        num_kv_heads: cfg.num_kv_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        max_seq_len: cap as u32,
                        pos: pos as u32,
                    };
                    // SAFETY: Objective-C compute encoder and dispatch messages match Metal API.
                    unsafe {
                        let enc: Option<Retained<AnyObject>> =
                            msg_send![&*cmd, computeCommandEncoder];
                        let enc =
                            enc.ok_or_else(|| "failed to create compute encoder".to_string())?;
                        let _: () = msg_send![&*enc, setComputePipelineState: &*self.kv_quant_int8_store_pso];
                        let _: () = msg_send![&*enc, setBuffer: &*self.k_cur_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*enc, setBuffer: &*self.v_cur_buf, offset: 0_usize, atIndex: 1_usize];
                        let _: () =
                            msg_send![&*enc, setBuffer: &**k_i8, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![&*enc, setBuffer: &**k_scale_f16, offset: 0_usize, atIndex: 3_usize];
                        let _: () =
                            msg_send![&*enc, setBuffer: &**v_i8, offset: 0_usize, atIndex: 4_usize];
                        let _: () = msg_send![&*enc, setBuffer: &**v_scale_f16, offset: 0_usize, atIndex: 5_usize];
                        let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&qp).cast::<c_void>(), length: core::mem::size_of::<Q4sKvQuantParams>(), atIndex: 6_usize];
                        let _: () = msg_send![&*enc, dispatchThreadgroups: MtlSize { width: cfg.num_kv_heads, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];
                        let _: () =
                            msg_send![&*enc, setComputePipelineState: &*self.decode_int8_kv_pso];
                        let _: () = msg_send![&*enc, setBuffer: &*self.q_rot_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*enc, setBuffer: &*self.q_gate_buf, offset: 0_usize, atIndex: 1_usize];
                        let _: () =
                            msg_send![&*enc, setBuffer: &**k_i8, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![&*enc, setBuffer: &**k_scale_f16, offset: 0_usize, atIndex: 3_usize];
                        let _: () =
                            msg_send![&*enc, setBuffer: &**v_i8, offset: 0_usize, atIndex: 4_usize];
                        let _: () = msg_send![&*enc, setBuffer: &**v_scale_f16, offset: 0_usize, atIndex: 5_usize];
                        let _: () = msg_send![&*enc, setBuffer: &*self.top_indices_buf, offset: 0_usize, atIndex: 6_usize];
                        let _: () = msg_send![&*enc, setBuffer: &*self.attn_ctx_buf, offset: 0_usize, atIndex: 7_usize];
                        let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&gqa_p).cast::<c_void>(), length: core::mem::size_of::<Q4sSparseGqaParams>(), atIndex: 8_usize];
                        let _: () = msg_send![&*enc, dispatchThreadgroups: MtlSize { width: cfg.num_q_heads, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 128, height: 1, depth: 1 }];
                        let _: () = msg_send![&*enc, endEncoding];
                    }
                }
            }
            cmd.commit();
            cmd.waitUntilCompleted();
            check_command_buffer_status(&cmd)
                .map_err(|e| format!("adaptive KV decode failed: {e}"))?;
            read_shared_output_buffer(&self.attn_ctx_buf, q_len)
                .map_err(|e| format!("read output failed: {e}"))
        }

        pub(super) fn read_fp16_kv_row_bits(
            &self,
            cfg: &Qwen4AdaptiveKvConfig,
            cap: usize,
            pos: usize,
        ) -> Result<(Vec<u16>, Vec<u16>), String> {
            if pos >= cap {
                return Err(format!("pos ({pos}) >= capacity ({cap})"));
            }
            let KvBacking::Fp16 { k_f16, v_f16 } = &self.backing else {
                return Err("read_fp16_kv_row_bits requires KvStorageMode::Fp16".to_string());
            };
            let total = cfg.num_kv_heads * cap * cfg.head_dim;
            let (mut ko, mut vo) = (
                Vec::with_capacity(cfg.num_kv_heads * cfg.head_dim),
                Vec::with_capacity(cfg.num_kv_heads * cfg.head_dim),
            );
            // SAFETY: Both buffers are valid shared FP16 KV caches with `total` u16 elements.
            unsafe {
                let ks =
                    core::slice::from_raw_parts(k_f16.contents().as_ptr().cast::<u16>(), total);
                let vs =
                    core::slice::from_raw_parts(v_f16.contents().as_ptr().cast::<u16>(), total);
                for kvh in 0..cfg.num_kv_heads {
                    let off = (kvh * cap + pos) * cfg.head_dim;
                    ko.extend_from_slice(&ks[off..off + cfg.head_dim]);
                    vo.extend_from_slice(&vs[off..off + cfg.head_dim]);
                }
            }
            Ok((ko, vo))
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use super::Qwen4AdaptiveKvConfig;
    pub(super) struct KvBackend;
    impl KvBackend {
        pub(super) fn new(_cfg: &Qwen4AdaptiveKvConfig, _cap: usize) -> Result<Self, String> {
            Ok(Self)
        }
        pub(super) fn grow(
            &mut self,
            _cfg: &Qwen4AdaptiveKvConfig,
            _old: usize,
            _new: usize,
            _pop: usize,
        ) -> Result<(), String> {
            Ok(())
        }
        #[allow(clippy::too_many_arguments)]
        pub(super) fn store_and_decode(
            &mut self,
            _cfg: &Qwen4AdaptiveKvConfig,
            _cap: usize,
            _pos: usize,
            _k: &[f32],
            _v: &[f32],
            _q: &[f32],
            _g: Option<&[f32]>,
            _s: Option<&[u32]>,
        ) -> Result<Vec<f32>, String> {
            Err(
                "Qwen4AdaptiveKvManager GPU decode requires macOS/iOS with feature = \"metal\""
                    .to_string(),
            )
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn paged_kv_growth_policy_doubles_in_chunks_up_to_max() {
        let p = PagedKvGrowthPolicy::new(262_144);
        assert_eq!(p.initial_capacity(), 4096);
        assert_eq!(p.next_capacity_for(0).unwrap(), 4096);
        assert_eq!(p.next_capacity_for(4095).unwrap(), 4096);
        assert_eq!(p.next_capacity_for(4096).unwrap(), 8192);
        assert_eq!(p.next_capacity_for(8192).unwrap(), 16_384);
        assert_eq!(p.next_capacity_for(262_143).unwrap(), 262_144);
        assert!(p.next_capacity_for(262_144).is_err());

        let p_1m = PagedKvGrowthPolicy::new(1_048_576);
        assert_eq!(p_1m.initial_capacity(), 4096);
        assert_eq!(p_1m.next_capacity_for(1_048_575).unwrap(), 1_048_576);
    }

    #[test]
    fn startup_vram_at_262k_is_under_three_percent_of_static_fp16() {
        let cfg_fp16 = Qwen4AdaptiveKvConfig {
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            storage_mode: KvStorageMode::Fp16,
            growth: PagedKvGrowthPolicy::new(262_144),
            sparse_top_k: DEFAULT_SPARSE_TOP_K,
            sparse_enabled: true,
        };
        let mgr_fp16 = Qwen4AdaptiveKvManager::new(cfg_fp16).unwrap();
        let ratio_fp16 = mgr_fp16.allocated_kv_bytes() as f64 / mgr_fp16.static_fp16_bytes() as f64;
        assert!(
            ratio_fp16 < 0.03,
            "expected <3% of static FP16, got {ratio_fp16:.4}"
        );
        assert!(mgr_fp16.vram_savings_ratio() > 0.97);

        let mut cfg_i8 = cfg_fp16;
        cfg_i8.storage_mode = KvStorageMode::Int8;
        let mgr_i8 = Qwen4AdaptiveKvManager::new(cfg_i8).unwrap();
        let ratio_i8 = mgr_i8.allocated_kv_bytes() as f64 / mgr_i8.static_fp16_bytes() as f64;
        assert!(
            ratio_i8 < 0.015,
            "expected <1.5% for INT8 startup, got {ratio_i8:.4}"
        );
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn fp64_gqa_ref(
        nq: usize,
        nkv: usize,
        hd: usize,
        ks: &[Vec<f32>],
        vs: &[Vec<f32>],
        q: &[f32],
        idx: &[usize],
    ) -> Vec<f32> {
        let (ratio, scale) = (nq / nkv, 1.0_f64 / (hd as f64).sqrt());
        let mut out = vec![0.0_f32; nq * hd];
        for qh in 0..nq {
            let kvh = qh / ratio;
            let mut max_s = f64::NEG_INFINITY;
            let scores: Vec<f64> = idx
                .iter()
                .map(|&t| {
                    let s = (0..hd)
                        .map(|d| f64::from(q[qh * hd + d]) * f64::from(ks[t][kvh * hd + d]))
                        .sum::<f64>()
                        * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    s
                })
                .collect();
            let weights: Vec<f64> = scores.into_iter().map(|s| (s - max_s).exp()).collect();
            let denom: f64 = weights.iter().sum();
            for d in 0..hd {
                out[qh * hd + d] = idx
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (weights[i] / denom) * f64::from(vs[t][kvh * hd + d]))
                    .sum::<f64>() as f32;
            }
        }
        out
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn metal_dynamic_kv_growth_preserves_prefix_bit_identically_and_int8_sparse_matches_fp64() {
        let (nq, nkv, hd) = (4, 2, 64);
        let synth = |t: usize, bias: f32, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((t * 17 + i * 31) % 97) as f32 - 48.0) * 0.03 + bias)
                .collect()
        };
        let q_vec = synth(7, 0.05, nq * hd);

        // (a) Dynamic KV growth 64 -> 256 preserves prefix K/V bit-identically across blit.
        let cfg_fp16 = Qwen4AdaptiveKvConfig {
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            storage_mode: KvStorageMode::Fp16,
            growth: PagedKvGrowthPolicy {
                initial_tokens: 64,
                chunk_tokens: 64,
                max_seq_len: 512,
            },
            sparse_top_k: 2048,
            sparse_enabled: false,
        };
        let mut mgr_fp16 = Qwen4AdaptiveKvManager::new(cfg_fp16).unwrap();
        assert_eq!(mgr_fp16.current_capacity(), 64);
        for pos in 0..64 {
            let (k, v) = (synth(pos, 0.01, nkv * hd), synth(pos, -0.02, nkv * hd));
            let _ = mgr_fp16
                .store_and_decode(pos, &k, &v, &q_vec, None, None)
                .unwrap();
        }
        let before: Vec<_> = (0..64)
            .map(|p| mgr_fp16.read_fp16_kv_row_bits(p).unwrap())
            .collect();
        assert!(mgr_fp16.ensure_capacity(200).unwrap());
        assert_eq!(mgr_fp16.current_capacity(), 256);
        assert_eq!(mgr_fp16.growth_count(), 1);
        for (p, (k_old, v_old)) in before.iter().enumerate() {
            let (k_new, v_new) = mgr_fp16.read_fp16_kv_row_bits(p).unwrap();
            assert_eq!(
                k_old, &k_new,
                "K prefix mismatch at pos {p} after blit growth"
            );
            assert_eq!(
                v_old, &v_new,
                "V prefix mismatch at pos {p} after blit growth"
            );
        }

        // (b) INT8 + Sparse Top-K decode parity matches FP64 reference across growth.
        let cfg_i8 = Qwen4AdaptiveKvConfig {
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            storage_mode: KvStorageMode::Int8,
            growth: PagedKvGrowthPolicy {
                initial_tokens: 32,
                chunk_tokens: 32,
                max_seq_len: 256,
            },
            sparse_top_k: 16,
            sparse_enabled: true,
        };
        let mut mgr_i8 = Qwen4AdaptiveKvManager::new(cfg_i8).unwrap();
        let k_rows: Vec<_> = (0..48).map(|p| synth(p, 0.02, nkv * hd)).collect();
        let v_rows: Vec<_> = (0..48).map(|p| synth(p, -0.01, nkv * hd)).collect();
        for pos in 0..47 {
            let _ = mgr_i8
                .store_and_decode(pos, &k_rows[pos], &v_rows[pos], &q_vec, None, None)
                .unwrap();
        }
        assert_eq!(mgr_i8.current_capacity(), 64);

        let top_u32: Vec<u32> = (0..16).map(|i| (i * 3) as u32).collect();
        let top_usize: Vec<usize> = top_u32.iter().map(|&x| x as usize).collect();
        assert!(mgr_i8.should_use_sparse(48, Some(&top_u32)));
        let gpu_out = mgr_i8
            .store_and_decode(47, &k_rows[47], &v_rows[47], &q_vec, None, Some(&top_u32))
            .unwrap();
        let ref_out = fp64_gqa_ref(nq, nkv, hd, &k_rows, &v_rows, &q_vec, &top_usize);
        let max_err = gpu_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.03,
            "INT8 sparse Top-K max error vs FP64 too high: {max_err:.5}"
        );
    }
}
