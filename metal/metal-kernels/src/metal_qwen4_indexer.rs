//! Metal GPU 10-layer sparse attention indexer (`blk.{i}.indexer.{q_proj,k_proj,q_norm,k_norm}`)
//! for long-context Qwen4 inference (32K to 262K tokens) on Apple M2 Max (Apple8) and M5 Max.
//!
//! Stores per-layer indexer keys in compact FP16 caches (`[max_seq_len, indexer_head_dim]`,
//! 64 MiB per layer at 262,144 tokens) and executes Q/K projection, per-head RMSNorm with
//! optional NeoX RoPE, FP16 K-cache append, parallel multi-head ReLU-gated relevance scoring
//! across `0..=pos`, and deterministic GPU Radix-Select Top-K compaction inside a single
//! `MTLCommandBuffer` per step.

/// Maximum sequence length supported by the single-pass 1024-block prefix-sum compaction.
pub const MAX_INDEXER_SEQ_LEN: usize = 262_144;

/// Configuration for the multi-layer Qwen4 sparse attention indexer on Metal GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4SparseIndexerConfig {
    /// Number of sparse indexer layers (10 for Qwen4 full-attention layers).
    pub num_layers: usize,
    /// Model hidden dimension (`2048` for Qwen4).
    pub hidden_size: usize,
    /// Number of indexer query heads (`4` for Qwen4).
    pub indexer_heads: usize,
    /// Per-head query/key dimension (`128` for Qwen4).
    pub indexer_head_dim: usize,
    /// Maximum cached sequence length (up to `262_144`).
    pub max_seq_len: usize,
    /// Number of initial attention sink tokens always preserved in Top-K output.
    pub sink_tokens: usize,
    /// Number of most recent local window tokens always preserved in Top-K output.
    pub local_window: usize,
    /// RMSNorm epsilon for `q_norm` and `k_norm`.
    pub rms_eps: f32,
    /// Optional NeoX RoPE rotary dimension (`0` disables RoPE; must be even and `<= indexer_head_dim`).
    pub rope_dim: usize,
    /// Base RoPE frequency (`rope_theta`, e.g., `1_000_000.0`).
    pub rope_theta: f32,
}

impl Qwen4SparseIndexerConfig {
    /// Standard 10-layer Qwen4 sparse indexer configuration (`hidden=2048`, `4x128` heads).
    #[must_use]
    pub const fn qwen4_default(max_seq_len: usize) -> Self {
        Self {
            num_layers: 10,
            hidden_size: 2048,
            indexer_heads: 4,
            indexer_head_dim: 128,
            max_seq_len,
            sink_tokens: 4,
            local_window: 64,
            rms_eps: 1e-6,
            rope_dim: 0,
            rope_theta: 1_000_000.0,
        }
    }

    /// Validates all indexer dimensions and numerical parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 {
            return Err("indexer num_layers must be > 0".to_string());
        }
        if self.hidden_size == 0 {
            return Err("indexer hidden_size must be > 0".to_string());
        }
        if self.indexer_heads == 0 {
            return Err("indexer indexer_heads must be > 0".to_string());
        }
        if self.indexer_head_dim == 0 || self.indexer_head_dim > 1024 {
            return Err(format!(
                "indexer indexer_head_dim ({}) must be in 1..=1024",
                self.indexer_head_dim
            ));
        }
        if self.max_seq_len == 0 || self.max_seq_len > MAX_INDEXER_SEQ_LEN {
            return Err(format!(
                "indexer max_seq_len ({}) must be in 1..={MAX_INDEXER_SEQ_LEN}",
                self.max_seq_len
            ));
        }
        if !self.rms_eps.is_finite() || self.rms_eps < 0.0 {
            return Err("indexer rms_eps must be finite and >= 0".to_string());
        }
        if self.rope_dim > self.indexer_head_dim || (self.rope_dim & 1) != 0 {
            return Err(format!(
                "indexer rope_dim ({}) must be even and <= indexer_head_dim ({})",
                self.rope_dim, self.indexer_head_dim
            ));
        }
        if self.rope_dim > 0 && (!self.rope_theta.is_finite() || self.rope_theta <= 0.0) {
            return Err("indexer rope_theta must be finite and > 0 when rope_dim > 0".to_string());
        }
        Ok(())
    }

    /// Returns the FP16 K-cache size in bytes for a single indexer layer.
    #[must_use]
    pub const fn idx_k_cache_bytes_per_layer(&self) -> Option<usize> {
        let Some(elems) = self.max_seq_len.checked_mul(self.indexer_head_dim) else {
            return None;
        };
        elems.checked_mul(core::mem::size_of::<u16>())
    }

    /// Returns the total FP16 K-cache size in bytes across all indexer layers.
    #[must_use]
    pub const fn idx_k_cache_total_bytes(&self) -> Option<usize> {
        let Some(per_layer) = self.idx_k_cache_bytes_per_layer() else {
            return None;
        };
        per_layer.checked_mul(self.num_layers)
    }
}

/// Per-layer sparse indexer weights (`blk.{i}.indexer.{q_proj,k_proj,q_norm,k_norm}`).
#[derive(Clone, Debug)]
pub struct Qwen4SparseIndexerLayerUpload {
    /// Query projection weights `[indexer_heads * indexer_head_dim, hidden_size]` row-major.
    pub q_proj: Vec<f32>,
    /// Key projection weights `[indexer_head_dim, hidden_size]` row-major.
    pub k_proj: Vec<f32>,
    /// Per-head query RMSNorm weights `[indexer_head_dim]`.
    pub q_norm: Vec<f32>,
    /// Per-head key RMSNorm weights `[indexer_head_dim]`.
    pub k_norm: Vec<f32>,
}

/// Validates layer weight uploads against `config`.
pub fn validate_indexer_layers(
    config: &Qwen4SparseIndexerConfig,
    layers: &[Qwen4SparseIndexerLayerUpload],
) -> Result<(), String> {
    config.validate()?;
    if layers.len() != config.num_layers {
        return Err(format!(
            "indexer layer count mismatch: got {}, expected {}",
            layers.len(),
            config.num_layers
        ));
    }
    let expected_q = config
        .indexer_heads
        .checked_mul(config.indexer_head_dim)
        .and_then(|v| v.checked_mul(config.hidden_size))
        .ok_or_else(|| "overflow computing q_proj size".to_string())?;
    let expected_k = config
        .indexer_head_dim
        .checked_mul(config.hidden_size)
        .ok_or_else(|| "overflow computing k_proj size".to_string())?;
    for (idx, layer) in layers.iter().enumerate() {
        if layer.q_proj.len() != expected_q {
            return Err(format!(
                "layer {idx} q_proj len mismatch: got {}, expected {expected_q}",
                layer.q_proj.len()
            ));
        }
        if layer.k_proj.len() != expected_k {
            return Err(format!(
                "layer {idx} k_proj len mismatch: got {}, expected {expected_k}",
                layer.k_proj.len()
            ));
        }
        if layer.q_norm.len() != config.indexer_head_dim {
            return Err(format!(
                "layer {idx} q_norm len mismatch: got {}, expected {}",
                layer.q_norm.len(),
                config.indexer_head_dim
            ));
        }
        if layer.k_norm.len() != config.indexer_head_dim {
            return Err(format!(
                "layer {idx} k_norm len mismatch: got {}, expected {}",
                layer.k_norm.len(),
                config.indexer_head_dim
            ));
        }
    }
    Ok(())
}

/// Configuration for sparse Top-K gather GQA decode and INT8 KV cache execution on Metal GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4SparseGqaConfig {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
}

impl Qwen4SparseGqaConfig {
    /// Validates all GQA and KV cache dimensions.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_q_heads == 0 || self.num_kv_heads == 0 {
            return Err("sparse GQA num_q_heads and num_kv_heads must be > 0".to_string());
        }
        if self.num_q_heads % self.num_kv_heads != 0 {
            return Err(format!(
                "sparse GQA num_q_heads ({}) must be a multiple of num_kv_heads ({})",
                self.num_q_heads, self.num_kv_heads
            ));
        }
        if self.head_dim == 0 || self.head_dim > 256 {
            return Err(format!(
                "sparse GQA head_dim ({}) must be in 1..=256",
                self.head_dim
            ));
        }
        if self.max_seq_len == 0 || self.max_seq_len > MAX_INDEXER_SEQ_LEN {
            return Err(format!(
                "sparse GQA max_seq_len ({}) must be in 1..={MAX_INDEXER_SEQ_LEN}",
                self.max_seq_len
            ));
        }
        Ok(())
    }

    /// Total K+V cache bytes for FP16 storage (`[num_kv_heads, max_seq_len, head_dim]`).
    #[must_use]
    pub const fn fp16_kv_bytes(&self) -> Option<usize> {
        let Some(rows) = self.num_kv_heads.checked_mul(self.max_seq_len) else {
            return None;
        };
        let Some(elems) = rows.checked_mul(self.head_dim) else {
            return None;
        };
        let Some(per_cache) = elems.checked_mul(core::mem::size_of::<u16>()) else {
            return None;
        };
        per_cache.checked_mul(2)
    }

    /// Total K+V cache bytes for per-head symmetric INT8 storage plus FP16 scales.
    #[must_use]
    pub const fn int8_kv_bytes(&self) -> Option<usize> {
        let Some(rows) = self.num_kv_heads.checked_mul(self.max_seq_len) else {
            return None;
        };
        let Some(data) = rows.checked_mul(self.head_dim) else {
            return None;
        };
        let Some(scales) = rows.checked_mul(core::mem::size_of::<u16>()) else {
            return None;
        };
        let Some(per_cache) = data.checked_add(scales) else {
            return None;
        };
        per_cache.checked_mul(2)
    }
}

/// Returns `true` when `TV_QWEN4_KV_INT8` is enabled in the process environment.
#[must_use]
pub fn qwen4_kv_int8_env_enabled() -> bool {
    std::env::var("TV_QWEN4_KV_INT8").is_ok_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
    })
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

    use super::{
        Qwen4SparseGqaConfig, Qwen4SparseIndexerConfig, Qwen4SparseIndexerLayerUpload,
        validate_indexer_layers,
    };
    use crate::metal_gpu_exec::convert_f32_to_f16;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u16_buffer, pipeline_from_library,
        read_shared_output_buffer,
    };
    use crate::metal_qwen4_indexer_msl::QWEN4_INDEXER_MSL;
    use crate::metal_qwen4_sparse_gqa_msl::MSL_QWEN4_SPARSE_GQA_KERNELS;

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IdxMatvecParams {
        out_rows: u32,
        in_cols: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IdxNormRopeParams {
        n_heads: u32,
        head_dim: u32,
        pos: u32,
        rope_dim: u32,
        rms_eps: f32,
        rope_theta: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IdxScoreParams {
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        inv_sqrt_head_dim: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IdxRadixParams {
        cand_start: u32,
        cand_len: u32,
        shift: u32,
        prefix_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IdxCompactParams {
        cand_start: u32,
        cand_len: u32,
        sink_end: u32,
        rem_k: u32,
        local_start: u32,
        seq_len: u32,
        num_blocks: u32,
        _pad: u32,
    }

    struct GpuIndexerLayer {
        q_proj_f16: MtlBuf,
        k_proj_f16: MtlBuf,
        q_norm_f32: MtlBuf,
        k_norm_f32: MtlBuf,
        idx_k_cache_f16: MtlBuf,
        k_cache_bytes: usize,
    }

    struct IndexerPipelines {
        matvec_f16: MtlPso,
        q_norm_rope: MtlPso,
        k_norm_rope_append: MtlPso,
        score_positions: MtlPso,
        radix_init: MtlPso,
        radix_hist: MtlPso,
        radix_pick: MtlPso,
        compact_counts: MtlPso,
        compact_scan: MtlPso,
        compact_scatter: MtlPso,
        write_mandatory: MtlPso,
    }

    /// GPU-resident multi-layer Qwen4 sparse attention indexer session.
    pub struct Qwen4SparseIndexerGpu {
        config: Qwen4SparseIndexerConfig,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        psos: IndexerPipelines,
        layers: Vec<GpuIndexerLayer>,
        cur_hidden_buf: MtlBuf,
        q_buf: MtlBuf,
        k_buf: MtlBuf,
        scores_buf: MtlBuf,
        radix_state_buf: MtlBuf,
        radix_hist_buf: MtlBuf,
        block_gt_buf: MtlBuf,
        block_eq_buf: MtlBuf,
        out_indices_buf: MtlBuf,
    }

    // SAFETY: All owned `MTLBuffer`, `MTLCommandQueue`, and `MTLComputePipelineState` handles are
    // exclusively owned by this session and synchronized via `waitUntilCompleted()`.
    unsafe impl Send for Qwen4SparseIndexerGpu {}

    fn zero_shared_buffer(buf: &ProtocolObject<dyn MTLBuffer>, bytes: usize) {
        if bytes == 0 {
            return;
        }
        // SAFETY: `buf` is a StorageModeShared MTLBuffer of at least `bytes` length and no GPU
        // command buffer is currently accessing it.
        unsafe {
            core::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, bytes);
        }
    }

    fn write_f32_shared_buffer(
        buf: &ProtocolObject<dyn MTLBuffer>,
        data: &[f32],
    ) -> Result<(), String> {
        let bytes = core::mem::size_of_val(data);
        if buf.length() < bytes {
            return Err("shared f32 buffer shorter than input slice".to_string());
        }
        if !data.is_empty() {
            // SAFETY: `buf` is StorageModeShared, page-aligned, has length >= `bytes`, and is not
            // in flight on the GPU.
            unsafe {
                let dst = core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr().cast::<f32>(),
                    data.len(),
                );
                dst.copy_from_slice(data);
            }
        }
        Ok(())
    }

    fn read_u32_shared_buffer(
        buf: &ProtocolObject<dyn MTLBuffer>,
        count: usize,
    ) -> Result<Vec<u32>, String> {
        let bytes = count
            .checked_mul(core::mem::size_of::<u32>())
            .ok_or_else(|| "overflow computing u32 readback size".to_string())?;
        if buf.length() < bytes {
            return Err("shared u32 buffer shorter than requested readback".to_string());
        }
        let mut out = vec![0_u32; count];
        if count > 0 {
            // SAFETY: Command buffer has completed, `buf` is StorageModeShared, page-aligned, and
            // has length >= `bytes`.
            let src = unsafe {
                core::slice::from_raw_parts(buf.contents().as_ptr().cast::<u32>(), count)
            };
            out.copy_from_slice(src);
        }
        Ok(out)
    }

    fn compile_pipelines(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<IndexerPipelines, String> {
        let lib = compile_library(device, QWEN4_INDEXER_MSL)
            .map_err(|e| format!("compile Qwen4 indexer MSL library: {e}"))?;
        let pso = |name: &str| {
            pipeline_from_library(device, &lib, name)
                .map_err(|e| format!("compile Qwen4 indexer PSO `{name}`: {e}"))
        };
        Ok(IndexerPipelines {
            matvec_f16: pso("qwen4_idx_matvec_f16")?,
            q_norm_rope: pso("qwen4_idx_q_norm_rope")?,
            k_norm_rope_append: pso("qwen4_idx_k_norm_rope_append")?,
            score_positions: pso("qwen4_idx_score_positions")?,
            radix_init: pso("qwen4_idx_radix_init")?,
            radix_hist: pso("qwen4_idx_radix_hist")?,
            radix_pick: pso("qwen4_idx_radix_pick")?,
            compact_counts: pso("qwen4_idx_compact_counts")?,
            compact_scan: pso("qwen4_idx_compact_scan")?,
            compact_scatter: pso("qwen4_idx_compact_scatter")?,
            write_mandatory: pso("qwen4_idx_write_mandatory")?,
        })
    }

    impl Qwen4SparseIndexerGpu {
        /// Uploads all indexer layer weights to Metal unified memory and allocates per-layer FP16
        /// `idx_k_cache` buffers.
        pub fn new(
            config: Qwen4SparseIndexerConfig,
            layer_uploads: &[Qwen4SparseIndexerLayerUpload],
        ) -> Result<Self, String> {
            validate_indexer_layers(&config, layer_uploads)?;
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let psos = compile_pipelines(&device)?;

            let k_cache_bytes = config
                .idx_k_cache_bytes_per_layer()
                .ok_or_else(|| "overflow computing idx_k_cache size".to_string())?;

            let mut layers = Vec::with_capacity(layer_uploads.len());
            for (idx, up) in layer_uploads.iter().enumerate() {
                let q_f16 = convert_f32_to_f16(&up.q_proj);
                let k_f16 = convert_f32_to_f16(&up.k_proj);
                let q_proj_f16 = create_shared_u16_buffer(&device, &q_f16)
                    .map_err(|e| format!("layer {idx} q_proj upload: {e}"))?;
                let k_proj_f16 = create_shared_u16_buffer(&device, &k_f16)
                    .map_err(|e| format!("layer {idx} k_proj upload: {e}"))?;
                let q_norm_f32 = create_shared_f32_buffer(&device, &up.q_norm)
                    .map_err(|e| format!("layer {idx} q_norm upload: {e}"))?;
                let k_norm_f32 = create_shared_f32_buffer(&device, &up.k_norm)
                    .map_err(|e| format!("layer {idx} k_norm upload: {e}"))?;
                let idx_k_cache_f16 = alloc_shared_buffer(&device, k_cache_bytes)
                    .map_err(|e| format!("layer {idx} idx_k_cache alloc: {e}"))?;
                zero_shared_buffer(&idx_k_cache_f16, k_cache_bytes);
                layers.push(GpuIndexerLayer {
                    q_proj_f16,
                    k_proj_f16,
                    q_norm_f32,
                    k_norm_f32,
                    idx_k_cache_f16,
                    k_cache_bytes,
                });
            }

            let q_bytes = config.indexer_heads * config.indexer_head_dim * 4;
            let k_bytes = config.indexer_head_dim * 4;
            let hidden_bytes = config.hidden_size * 4;
            let seq_f32_bytes = config.max_seq_len * 4;

            let cur_hidden_buf = alloc_shared_buffer(&device, hidden_bytes)
                .map_err(|e| format!("alloc cur_hidden_buf: {e}"))?;
            let q_buf =
                alloc_shared_buffer(&device, q_bytes).map_err(|e| format!("alloc q_buf: {e}"))?;
            let k_buf =
                alloc_shared_buffer(&device, k_bytes).map_err(|e| format!("alloc k_buf: {e}"))?;
            let scores_buf = alloc_shared_buffer(&device, seq_f32_bytes)
                .map_err(|e| format!("alloc scores_buf: {e}"))?;
            let radix_state_buf = alloc_shared_buffer(&device, 16)
                .map_err(|e| format!("alloc radix_state_buf: {e}"))?;
            let radix_hist_buf = alloc_shared_buffer(&device, 256 * 4)
                .map_err(|e| format!("alloc radix_hist_buf: {e}"))?;
            let block_gt_buf = alloc_shared_buffer(&device, 1024 * 4)
                .map_err(|e| format!("alloc block_gt_buf: {e}"))?;
            let block_eq_buf = alloc_shared_buffer(&device, 1024 * 4)
                .map_err(|e| format!("alloc block_eq_buf: {e}"))?;
            let out_indices_buf = alloc_shared_buffer(&device, seq_f32_bytes)
                .map_err(|e| format!("alloc out_indices_buf: {e}"))?;

            Ok(Self {
                config,
                queue,
                psos,
                layers,
                cur_hidden_buf,
                q_buf,
                k_buf,
                scores_buf,
                radix_state_buf,
                radix_hist_buf,
                block_gt_buf,
                block_eq_buf,
                out_indices_buf,
            })
        }

        /// Returns the immutable indexer configuration.
        #[must_use]
        pub const fn config(&self) -> &Qwen4SparseIndexerConfig {
            &self.config
        }

        /// Returns the number of GPU-resident sparse indexer layers.
        #[must_use]
        pub fn num_layers(&self) -> usize {
            self.layers.len()
        }

        /// Returns the approximate total FP16 `idx_k_cache` footprint in bytes across all layers.
        #[must_use]
        pub fn approx_cache_bytes(&self) -> usize {
            self.layers.iter().map(|layer| layer.k_cache_bytes).sum()
        }

        /// Zeroes all per-layer FP16 `idx_k_cache` buffers for a fresh sequence.
        pub fn reset(&mut self) {
            for layer in &self.layers {
                zero_shared_buffer(&layer.idx_k_cache_f16, layer.k_cache_bytes);
            }
        }

        /// Resets all per-layer sparse indexer cache state for a fresh sequence.
        pub fn reset_state(&mut self) {
            self.reset();
        }

        /// Reads back the raw FP32 relevance scores `[0..len]` computed by the most recent
        /// `step_and_select_topk` invocation.
        pub fn last_scores(&self, len: usize) -> Result<Vec<f32>, String> {
            if len > self.config.max_seq_len {
                return Err(format!(
                    "requested score len ({len}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            read_shared_output_buffer(&self.scores_buf, len)
                .map_err(|e| format!("readback indexer scores: {e}"))
        }

        /// Executes one sparse indexer step for `layer_idx` at token position `pos`:
        /// projects `q` and `k`, applies per-head RMSNorm (and optional RoPE), appends FP16 `k`
        /// at `pos`, scores all `t in 0..=pos` in parallel on Metal GPU, and selects the top
        /// `k_pool` most salient token positions (always preserving sink tokens and recent local
        /// window), returned sorted in ascending token-position order.
        pub fn step_and_select_topk(
            &mut self,
            layer_idx: usize,
            cur_hidden: &[f32],
            pos: usize,
            k_pool: usize,
        ) -> Result<Vec<u32>, String> {
            let layer = self.layers.get(layer_idx).ok_or_else(|| {
                format!(
                    "layer_idx ({layer_idx}) out of bounds (num_layers={})",
                    self.layers.len()
                )
            })?;
            if cur_hidden.len() != self.config.hidden_size {
                return Err(format!(
                    "cur_hidden len mismatch: got {}, expected {}",
                    cur_hidden.len(),
                    self.config.hidden_size
                ));
            }
            if pos >= self.config.max_seq_len {
                return Err(format!(
                    "pos ({pos}) out of bounds for max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            if k_pool == 0 {
                return Err("k_pool must be > 0".to_string());
            }

            write_f32_shared_buffer(&self.cur_hidden_buf, cur_hidden)?;

            let seq_len = pos + 1;
            let q_rows = self.config.indexer_heads * self.config.indexer_head_dim;
            let k_rows = self.config.indexer_head_dim;
            let norm_tg = self
                .config
                .indexer_head_dim
                .clamp(32, 256)
                .next_power_of_two()
                .min(256);

            let q_mv_params = IdxMatvecParams {
                out_rows: q_rows as u32,
                in_cols: self.config.hidden_size as u32,
            };
            let k_mv_params = IdxMatvecParams {
                out_rows: k_rows as u32,
                in_cols: self.config.hidden_size as u32,
            };
            let norm_params = IdxNormRopeParams {
                n_heads: self.config.indexer_heads as u32,
                head_dim: self.config.indexer_head_dim as u32,
                pos: pos as u32,
                rope_dim: self.config.rope_dim as u32,
                rms_eps: self.config.rms_eps,
                rope_theta: self.config.rope_theta,
            };
            let score_params = IdxScoreParams {
                seq_len: seq_len as u32,
                n_heads: self.config.indexer_heads as u32,
                head_dim: self.config.indexer_head_dim as u32,
                inv_sqrt_head_dim: 1.0_f32 / (self.config.indexer_head_dim as f32).sqrt(),
            };

            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "MTLCommandQueue::commandBuffer returned nil".to_string())?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `computeCommandEncoder` returns
            // an autoreleased `MTLComputeCommandEncoder` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or_else(|| {
                "MTLCommandBuffer::computeCommandEncoder returned nil".to_string()
            })?;

            // SAFETY: `encoder` is an active compute encoder from `cmd_buf`. All referenced
            // buffers and PSOs belong to `self` and stay alive past `waitUntilCompleted()`.
            unsafe {
                // 1. q = q_proj(cur_hidden)
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.matvec_f16];
                let _: () = msg_send![&*encoder, setBuffer: &*layer.q_proj_f16, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.cur_hidden_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&q_mv_params).cast::<c_void>(),
                    length: core::mem::size_of::<IdxMatvecParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![
                    &*encoder,
                    dispatchThreadgroups: MtlSize { width: q_rows, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                // 2. k = k_proj(cur_hidden)
                let _: () = msg_send![&*encoder, setBuffer: &*layer.k_proj_f16, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.cur_hidden_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.k_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&k_mv_params).cast::<c_void>(),
                    length: core::mem::size_of::<IdxMatvecParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![
                    &*encoder,
                    dispatchThreadgroups: MtlSize { width: k_rows, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                // 3. Per-head RMSNorm + optional RoPE on Q
                let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.q_norm_rope];
                let _: () = msg_send![&*encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*layer.q_norm_f32, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&norm_params).cast::<c_void>(),
                    length: core::mem::size_of::<IdxNormRopeParams>(),
                    atIndex: 2_usize
                ];
                let _: () = msg_send![
                    &*encoder,
                    dispatchThreadgroups: MtlSize { width: self.config.indexer_heads, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: norm_tg, height: 1, depth: 1 }
                ];

                // 4. RMSNorm + optional RoPE on K + FP16 append into idx_k_cache[pos]
                let _: () =
                    msg_send![&*encoder, setComputePipelineState: &*self.psos.k_norm_rope_append];
                let _: () = msg_send![&*encoder, setBuffer: &*self.k_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*layer.k_norm_f32, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*layer.idx_k_cache_f16, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&norm_params).cast::<c_void>(),
                    length: core::mem::size_of::<IdxNormRopeParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![
                    &*encoder,
                    dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: norm_tg, height: 1, depth: 1 }
                ];

                // 5. Parallel multi-head ReLU-gated relevance scoring over 0..=pos
                let _: () =
                    msg_send![&*encoder, setComputePipelineState: &*self.psos.score_positions];
                let _: () = msg_send![&*encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*layer.idx_k_cache_f16, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*encoder, setBuffer: &*self.scores_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![
                    &*encoder,
                    setBytes: core::ptr::from_ref(&score_params).cast::<c_void>(),
                    length: core::mem::size_of::<IdxScoreParams>(),
                    atIndex: 3_usize
                ];
                let _: () = msg_send![
                    &*encoder,
                    dispatchThreadgroups: MtlSize { width: seq_len, height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];

                // 6. GPU Radix-Select + deterministic prefix-sum Top-K compaction when seq_len > k_pool
                if seq_len > k_pool {
                    let sink_end = self.config.sink_tokens.min(k_pool).min(seq_len);
                    let local_len = self
                        .config
                        .local_window
                        .min(k_pool.saturating_sub(sink_end))
                        .min(seq_len.saturating_sub(sink_end));
                    let local_start = seq_len - local_len;
                    let rem_k = k_pool - sink_end - local_len;
                    let cand_len = local_start - sink_end;
                    let num_blocks = cand_len.div_ceil(256);

                    let compact_params = IdxCompactParams {
                        cand_start: sink_end as u32,
                        cand_len: cand_len as u32,
                        sink_end: sink_end as u32,
                        rem_k: rem_k as u32,
                        local_start: local_start as u32,
                        seq_len: seq_len as u32,
                        num_blocks: num_blocks as u32,
                        _pad: 0,
                    };

                    if rem_k > 0 {
                        let rem_k_u32 = rem_k as u32;
                        let _: () =
                            msg_send![&*encoder, setComputePipelineState: &*self.psos.radix_init];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.radix_state_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.radix_hist_buf, offset: 0_usize, atIndex: 1_usize];
                        let _: () = msg_send![
                            &*encoder,
                            setBytes: core::ptr::from_ref(&rem_k_u32).cast::<c_void>(),
                            length: core::mem::size_of::<u32>(),
                            atIndex: 2_usize
                        ];
                        let _: () = msg_send![
                            &*encoder,
                            dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                            threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                        ];

                        let hist_tgs = num_blocks.clamp(1, 256);
                        for pass in 0_u32..4_u32 {
                            let shift = 24 - pass * 8;
                            let prefix_mask = if pass == 0 {
                                0_u32
                            } else {
                                !((1_u32 << (shift + 8)) - 1)
                            };
                            let rp = IdxRadixParams {
                                cand_start: sink_end as u32,
                                cand_len: cand_len as u32,
                                shift,
                                prefix_mask,
                            };
                            let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.radix_hist];
                            let _: () = msg_send![&*encoder, setBuffer: &*self.scores_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![&*encoder, setBuffer: &*self.radix_state_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![&*encoder, setBuffer: &*self.radix_hist_buf, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![
                                &*encoder,
                                setBytes: core::ptr::from_ref(&rp).cast::<c_void>(),
                                length: core::mem::size_of::<IdxRadixParams>(),
                                atIndex: 3_usize
                            ];
                            let _: () = msg_send![
                                &*encoder,
                                dispatchThreadgroups: MtlSize { width: hist_tgs, height: 1, depth: 1 },
                                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                            ];

                            let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.radix_pick];
                            let _: () = msg_send![&*encoder, setBuffer: &*self.radix_state_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![&*encoder, setBuffer: &*self.radix_hist_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![
                                &*encoder,
                                setBytes: core::ptr::from_ref(&shift).cast::<c_void>(),
                                length: core::mem::size_of::<u32>(),
                                atIndex: 2_usize
                            ];
                            let _: () = msg_send![
                                &*encoder,
                                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                            ];
                        }

                        // Deterministic 3-stage block compaction
                        let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.compact_counts];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.scores_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.radix_state_buf, offset: 0_usize, atIndex: 1_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.block_gt_buf, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.block_eq_buf, offset: 0_usize, atIndex: 3_usize];
                        let _: () = msg_send![
                            &*encoder,
                            setBytes: core::ptr::from_ref(&compact_params).cast::<c_void>(),
                            length: core::mem::size_of::<IdxCompactParams>(),
                            atIndex: 4_usize
                        ];
                        let _: () = msg_send![
                            &*encoder,
                            dispatchThreadgroups: MtlSize { width: num_blocks, height: 1, depth: 1 },
                            threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                        ];

                        let _: () =
                            msg_send![&*encoder, setComputePipelineState: &*self.psos.compact_scan];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.block_gt_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.block_eq_buf, offset: 0_usize, atIndex: 1_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.radix_state_buf, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![
                            &*encoder,
                            setBytes: core::ptr::from_ref(&compact_params).cast::<c_void>(),
                            length: core::mem::size_of::<IdxCompactParams>(),
                            atIndex: 3_usize
                        ];
                        let _: () = msg_send![
                            &*encoder,
                            dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                            threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                        ];

                        let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.compact_scatter];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.scores_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.radix_state_buf, offset: 0_usize, atIndex: 1_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.block_gt_buf, offset: 0_usize, atIndex: 2_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.block_eq_buf, offset: 0_usize, atIndex: 3_usize];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.out_indices_buf, offset: 0_usize, atIndex: 4_usize];
                        let _: () = msg_send![
                            &*encoder,
                            setBytes: core::ptr::from_ref(&compact_params).cast::<c_void>(),
                            length: core::mem::size_of::<IdxCompactParams>(),
                            atIndex: 5_usize
                        ];
                        let _: () = msg_send![
                            &*encoder,
                            dispatchThreadgroups: MtlSize { width: num_blocks, height: 1, depth: 1 },
                            threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                        ];
                    }

                    let mandatory_total = sink_end + local_len;
                    if mandatory_total > 0 {
                        let _: () = msg_send![&*encoder, setComputePipelineState: &*self.psos.write_mandatory];
                        let _: () = msg_send![&*encoder, setBuffer: &*self.out_indices_buf, offset: 0_usize, atIndex: 0_usize];
                        let _: () = msg_send![
                            &*encoder,
                            setBytes: core::ptr::from_ref(&compact_params).cast::<c_void>(),
                            length: core::mem::size_of::<IdxCompactParams>(),
                            atIndex: 1_usize
                        ];
                        let _: () = msg_send![
                            &*encoder,
                            dispatchThreadgroups: MtlSize { width: mandatory_total.div_ceil(256), height: 1, depth: 1 },
                            threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
                        ];
                    }
                }

                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("indexer Metal command buffer failed: {e}"))?;

            if seq_len <= k_pool {
                return Ok((0..seq_len as u32).collect());
            }
            let mut selected = read_u32_shared_buffer(&self.out_indices_buf, k_pool)?;
            selected.sort_unstable();
            Ok(selected)
        }
    }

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

    fn write_u32_shared_buffer(
        buf: &ProtocolObject<dyn MTLBuffer>,
        data: &[u32],
    ) -> Result<(), String> {
        let bytes = core::mem::size_of_val(data);
        if buf.length() < bytes {
            return Err("shared u32 buffer shorter than input slice".to_string());
        }
        if !data.is_empty() {
            // SAFETY: `buf` is StorageModeShared, page-aligned, >= `bytes`, and not in GPU flight.
            unsafe {
                core::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<u32>(), data.len())
                    .copy_from_slice(data);
            }
        }
        Ok(())
    }

    fn write_f16_kv_row_shared_buffer(
        buf: &ProtocolObject<dyn MTLBuffer>,
        cfg: &Qwen4SparseGqaConfig,
        pos: usize,
        row_f32: &[f32],
    ) -> Result<(), String> {
        let expected = cfg.num_kv_heads * cfg.head_dim;
        if row_f32.len() != expected {
            return Err(format!(
                "KV row length mismatch: got {}, expected {expected}",
                row_f32.len()
            ));
        }
        if pos >= cfg.max_seq_len {
            return Err(format!("pos ({pos}) >= max_seq_len ({})", cfg.max_seq_len));
        }
        let total_elems = cfg.num_kv_heads * cfg.max_seq_len * cfg.head_dim;
        if buf.length() < total_elems * core::mem::size_of::<u16>() {
            return Err("shared FP16 KV buffer shorter than configured layout".to_string());
        }
        let row_f16 = convert_f32_to_f16(row_f32);
        // SAFETY: `buf` is StorageModeShared, page-aligned, has sufficient length, and is idle.
        unsafe {
            let dst =
                core::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<u16>(), total_elems);
            for kvh in 0..cfg.num_kv_heads {
                let d0 = (kvh * cfg.max_seq_len + pos) * cfg.head_dim;
                let s0 = kvh * cfg.head_dim;
                dst[d0..d0 + cfg.head_dim].copy_from_slice(&row_f16[s0..s0 + cfg.head_dim]);
            }
        }
        Ok(())
    }

    /// Metal GPU executor for sparse Top-K gather GQA decode and per-head symmetric INT8 KV cache.
    pub struct Qwen4SparseGqaExecutor {
        config: Qwen4SparseGqaConfig,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        sparse_decode_fp16_pso: MtlPso,
        kv_quant_int8_store_pso: MtlPso,
        decode_int8_kv_pso: MtlPso,
        q_rot_buf: MtlBuf,
        q_gate_buf: MtlBuf,
        k_cur_buf: MtlBuf,
        v_cur_buf: MtlBuf,
        k_cache_f16_buf: MtlBuf,
        v_cache_f16_buf: MtlBuf,
        k_cache_i8_buf: MtlBuf,
        k_scale_f16_buf: MtlBuf,
        v_cache_i8_buf: MtlBuf,
        v_scale_f16_buf: MtlBuf,
        top_indices_buf: MtlBuf,
        attn_ctx_buf: MtlBuf,
    }

    // SAFETY: All Metal buffers, pipelines, and queue handles are exclusively owned and synchronized.
    unsafe impl Send for Qwen4SparseGqaExecutor {}

    impl Qwen4SparseGqaExecutor {
        /// Compiles `MSL_QWEN4_SPARSE_GQA_KERNELS` and allocates FP16 + INT8 KV cache buffers.
        pub fn new(config: Qwen4SparseGqaConfig) -> Result<Self, String> {
            config.validate()?;
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "Metal device unavailable for Qwen4SparseGqaExecutor".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "failed to create Metal command queue".to_string())?;
            let lib = compile_library(&device, MSL_QWEN4_SPARSE_GQA_KERNELS)
                .map_err(|e| format!("compile Qwen4 sparse GQA MSL library: {e}"))?;
            let pso = |name: &str| {
                pipeline_from_library(&device, &lib, name)
                    .map_err(|e| format!("compile PSO {name}: {e}"))
            };
            let q_bytes = config.num_q_heads * config.head_dim * core::mem::size_of::<f32>();
            let kv_cur_bytes = config.num_kv_heads * config.head_dim * core::mem::size_of::<f32>();
            let kv_rows = config.num_kv_heads * config.max_seq_len;
            let kv_elems = kv_rows * config.head_dim;
            let kv_f16_bytes = kv_elems * core::mem::size_of::<u16>();
            let kv_scale_bytes = kv_rows * core::mem::size_of::<u16>();
            let top_idx_bytes = config.max_seq_len * core::mem::size_of::<u32>();
            let alloc = |bytes: usize| -> Result<MtlBuf, String> {
                alloc_shared_buffer(&device, bytes.max(16))
                    .map_err(|e| format!("allocate sparse GQA buffer ({bytes} B): {e}"))
            };
            Ok(Self {
                config,
                queue,
                sparse_decode_fp16_pso: pso("tv_q4s_gqa_sparse_decode_attn")?,
                kv_quant_int8_store_pso: pso("tv_q4s_kv_quantize_int8_store")?,
                decode_int8_kv_pso: pso("tv_q4s_gqa_decode_int8_kv")?,
                q_rot_buf: alloc(q_bytes)?,
                q_gate_buf: alloc(q_bytes)?,
                k_cur_buf: alloc(kv_cur_bytes)?,
                v_cur_buf: alloc(kv_cur_bytes)?,
                k_cache_f16_buf: alloc(kv_f16_bytes)?,
                v_cache_f16_buf: alloc(kv_f16_bytes)?,
                k_cache_i8_buf: alloc(kv_elems)?,
                k_scale_f16_buf: alloc(kv_scale_bytes)?,
                v_cache_i8_buf: alloc(kv_elems)?,
                v_scale_f16_buf: alloc(kv_scale_bytes)?,
                top_indices_buf: alloc(top_idx_bytes)?,
                attn_ctx_buf: alloc(q_bytes)?,
            })
        }

        #[must_use]
        pub const fn config(&self) -> &Qwen4SparseGqaConfig {
            &self.config
        }

        /// Stores one token's K and V rows into the GPU FP16 KV cache at position `pos`.
        pub fn store_fp16_kv_row(
            &mut self,
            pos: usize,
            k_cur: &[f32],
            v_cur: &[f32],
        ) -> Result<(), String> {
            write_f16_kv_row_shared_buffer(&self.k_cache_f16_buf, &self.config, pos, k_cur)?;
            write_f16_kv_row_shared_buffer(&self.v_cache_f16_buf, &self.config, pos, v_cur)
        }

        /// Executes sparse Top-K gather GQA decode over the FP16 KV cache on Metal GPU.
        pub fn sparse_gqa_decode_fp16(
            &mut self,
            q_rot: &[f32],
            q_gate: Option<&[f32]>,
            top_indices: &[u32],
        ) -> Result<Vec<f32>, String> {
            let q_len = self.config.num_q_heads * self.config.head_dim;
            if q_rot.len() != q_len {
                return Err(format!(
                    "q_rot length mismatch: got {}, expected {q_len}",
                    q_rot.len()
                ));
            }
            if let Some(gate) = q_gate {
                if gate.len() != q_len {
                    return Err(format!(
                        "q_gate length mismatch: got {}, expected {q_len}",
                        gate.len()
                    ));
                }
                write_f32_shared_buffer(&self.q_gate_buf, gate)?;
            }
            if top_indices.is_empty() || top_indices.len() > self.config.max_seq_len {
                return Err(format!(
                    "top_indices len ({}) out of range 1..={}",
                    top_indices.len(),
                    self.config.max_seq_len
                ));
            }
            write_f32_shared_buffer(&self.q_rot_buf, q_rot)?;
            write_u32_shared_buffer(&self.top_indices_buf, top_indices)?;

            let params = Q4sSparseGqaParams {
                num_q_heads: self.config.num_q_heads as u32,
                num_kv_heads: self.config.num_kv_heads as u32,
                head_dim: self.config.head_dim as u32,
                max_seq_len: self.config.max_seq_len as u32,
                seq_len: top_indices.len() as u32,
                k_sel: top_indices.len() as u32,
                fused_q_gate: u32::from(q_gate.is_some()),
                use_sparse: 1,
            };
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "failed to create Metal command buffer".to_string())?;
            // SAFETY: Objective-C `computeCommandEncoder` and dispatch messages match Metal API.
            unsafe {
                let enc: Option<Retained<AnyObject>> = msg_send![&*cmd_buf, computeCommandEncoder];
                let enc = enc
                    .ok_or_else(|| "failed to create Metal compute command encoder".to_string())?;
                let _: () =
                    msg_send![&*enc, setComputePipelineState: &*self.sparse_decode_fp16_pso];
                let _: () = msg_send![&*enc, setBuffer: &*self.q_rot_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.q_gate_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.k_cache_f16_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.v_cache_f16_buf, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.top_indices_buf, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.attn_ctx_buf, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&params).cast::<c_void>(), length: core::mem::size_of::<Q4sSparseGqaParams>(), atIndex: 6_usize];
                let _: () = msg_send![&*enc, dispatchThreadgroups: MtlSize { width: self.config.num_q_heads, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 128, height: 1, depth: 1 }];
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("sparse GQA FP16 decode command buffer failed: {e}"))?;
            read_shared_output_buffer(&self.attn_ctx_buf, q_len)
                .map_err(|e| format!("read sparse GQA FP16 output failed: {e}"))
        }

        /// Quantizes and stores `(k_cur, v_cur)` at `pos` into the symmetric INT8 KV cache, then
        /// decodes GQA attention (sparse over `top_indices` when `Some`, or dense over `0..=pos`
        /// when `None`) in a single `MTLCommandBuffer`.
        pub fn int8_kv_store_and_decode(
            &mut self,
            pos: usize,
            k_cur: &[f32],
            v_cur: &[f32],
            q_rot: &[f32],
            q_gate: Option<&[f32]>,
            top_indices: Option<&[u32]>,
        ) -> Result<Vec<f32>, String> {
            if pos >= self.config.max_seq_len {
                return Err(format!(
                    "pos ({pos}) >= max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            let kv_len = self.config.num_kv_heads * self.config.head_dim;
            let q_len = self.config.num_q_heads * self.config.head_dim;
            if k_cur.len() != kv_len || v_cur.len() != kv_len || q_rot.len() != q_len {
                return Err("int8_kv_store_and_decode input slice length mismatch".to_string());
            }
            if let Some(gate) = q_gate {
                if gate.len() != q_len {
                    return Err(format!(
                        "q_gate length mismatch: got {}, expected {q_len}",
                        gate.len()
                    ));
                }
                write_f32_shared_buffer(&self.q_gate_buf, gate)?;
            }
            let (use_sparse, k_sel) = if let Some(indices) = top_indices {
                if indices.is_empty() || indices.len() > self.config.max_seq_len {
                    return Err(format!(
                        "top_indices len ({}) out of range 1..={}",
                        indices.len(),
                        self.config.max_seq_len
                    ));
                }
                write_u32_shared_buffer(&self.top_indices_buf, indices)?;
                (1_u32, indices.len() as u32)
            } else {
                (0_u32, 0_u32)
            };
            write_f32_shared_buffer(&self.k_cur_buf, k_cur)?;
            write_f32_shared_buffer(&self.v_cur_buf, v_cur)?;
            write_f32_shared_buffer(&self.q_rot_buf, q_rot)?;

            let q_params = Q4sKvQuantParams {
                num_kv_heads: self.config.num_kv_heads as u32,
                head_dim: self.config.head_dim as u32,
                max_seq_len: self.config.max_seq_len as u32,
                pos: pos as u32,
            };
            let gqa_params = Q4sSparseGqaParams {
                num_q_heads: self.config.num_q_heads as u32,
                num_kv_heads: self.config.num_kv_heads as u32,
                head_dim: self.config.head_dim as u32,
                max_seq_len: self.config.max_seq_len as u32,
                seq_len: (pos + 1) as u32,
                k_sel,
                fused_q_gate: u32::from(q_gate.is_some()),
                use_sparse,
            };
            let cmd_buf = self
                .queue
                .commandBuffer()
                .ok_or_else(|| "failed to create Metal command buffer".to_string())?;
            // SAFETY: Objective-C `computeCommandEncoder` and dispatch messages match Metal API.
            unsafe {
                let enc: Option<Retained<AnyObject>> = msg_send![&*cmd_buf, computeCommandEncoder];
                let enc = enc
                    .ok_or_else(|| "failed to create Metal compute command encoder".to_string())?;
                let _: () =
                    msg_send![&*enc, setComputePipelineState: &*self.kv_quant_int8_store_pso];
                let _: () = msg_send![&*enc, setBuffer: &*self.k_cur_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.v_cur_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.k_cache_i8_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.k_scale_f16_buf, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.v_cache_i8_buf, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.v_scale_f16_buf, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&q_params).cast::<c_void>(), length: core::mem::size_of::<Q4sKvQuantParams>(), atIndex: 6_usize];
                let _: () = msg_send![&*enc, dispatchThreadgroups: MtlSize { width: self.config.num_kv_heads, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

                let _: () = msg_send![&*enc, setComputePipelineState: &*self.decode_int8_kv_pso];
                let _: () = msg_send![&*enc, setBuffer: &*self.q_rot_buf, offset: 0_usize, atIndex: 0_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.q_gate_buf, offset: 0_usize, atIndex: 1_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.k_cache_i8_buf, offset: 0_usize, atIndex: 2_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.k_scale_f16_buf, offset: 0_usize, atIndex: 3_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.v_cache_i8_buf, offset: 0_usize, atIndex: 4_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.v_scale_f16_buf, offset: 0_usize, atIndex: 5_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.top_indices_buf, offset: 0_usize, atIndex: 6_usize];
                let _: () = msg_send![&*enc, setBuffer: &*self.attn_ctx_buf, offset: 0_usize, atIndex: 7_usize];
                let _: () = msg_send![&*enc, setBytes: core::ptr::from_ref(&gqa_params).cast::<c_void>(), length: core::mem::size_of::<Q4sSparseGqaParams>(), atIndex: 8_usize];
                let _: () = msg_send![&*enc, dispatchThreadgroups: MtlSize { width: self.config.num_q_heads, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 128, height: 1, depth: 1 }];
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)
                .map_err(|e| format!("INT8 KV store+decode command buffer failed: {e}"))?;
            read_shared_output_buffer(&self.attn_ctx_buf, q_len)
                .map_err(|e| format!("read INT8 KV decode output failed: {e}"))
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use super::{
        Qwen4SparseGqaConfig, Qwen4SparseIndexerConfig, Qwen4SparseIndexerLayerUpload,
        validate_indexer_layers,
    };

    /// Stub for non-Metal builds (`--no-default-features` or non-Apple platforms).
    pub struct Qwen4SparseIndexerGpu {
        config: Qwen4SparseIndexerConfig,
    }

    impl Qwen4SparseIndexerGpu {
        pub fn new(
            config: Qwen4SparseIndexerConfig,
            layers: &[Qwen4SparseIndexerLayerUpload],
        ) -> Result<Self, String> {
            validate_indexer_layers(&config, layers)?;
            Err("Qwen4SparseIndexerGpu requires macOS/iOS with feature = \"metal\"".to_string())
        }

        #[must_use]
        pub const fn config(&self) -> &Qwen4SparseIndexerConfig {
            &self.config
        }

        #[must_use]
        pub fn num_layers(&self) -> usize {
            self.config.num_layers
        }

        #[must_use]
        pub fn approx_cache_bytes(&self) -> usize {
            self.config.idx_k_cache_total_bytes().unwrap_or(0)
        }

        pub fn reset(&mut self) {}

        pub fn reset_state(&mut self) {
            self.reset();
        }

        pub fn last_scores(&self, _len: usize) -> Result<Vec<f32>, String> {
            Err("Qwen4SparseIndexerGpu requires macOS/iOS with feature = \"metal\"".to_string())
        }

        pub fn step_and_select_topk(
            &mut self,
            _layer_idx: usize,
            _cur_hidden: &[f32],
            _pos: usize,
            _k_pool: usize,
        ) -> Result<Vec<u32>, String> {
            Err("Qwen4SparseIndexerGpu requires macOS/iOS with feature = \"metal\"".to_string())
        }
    }

    /// Stub for non-Metal builds (`--no-default-features` or non-Apple platforms).
    pub struct Qwen4SparseGqaExecutor {
        config: Qwen4SparseGqaConfig,
    }

    impl Qwen4SparseGqaExecutor {
        pub fn new(config: Qwen4SparseGqaConfig) -> Result<Self, String> {
            config.validate()?;
            Err("Qwen4SparseGqaExecutor requires macOS/iOS with feature = \"metal\"".to_string())
        }
        #[must_use]
        pub const fn config(&self) -> &Qwen4SparseGqaConfig {
            &self.config
        }
        pub fn store_fp16_kv_row(
            &mut self,
            _pos: usize,
            _k_cur: &[f32],
            _v_cur: &[f32],
        ) -> Result<(), String> {
            Err("Qwen4SparseGqaExecutor requires macOS/iOS with feature = \"metal\"".to_string())
        }
        pub fn sparse_gqa_decode_fp16(
            &mut self,
            _q_rot: &[f32],
            _q_gate: Option<&[f32]>,
            _top_indices: &[u32],
        ) -> Result<Vec<f32>, String> {
            Err("Qwen4SparseGqaExecutor requires macOS/iOS with feature = \"metal\"".to_string())
        }
        pub fn int8_kv_store_and_decode(
            &mut self,
            _pos: usize,
            _k_cur: &[f32],
            _v_cur: &[f32],
            _q_rot: &[f32],
            _q_gate: Option<&[f32]>,
            _top_indices: Option<&[u32]>,
        ) -> Result<Vec<f32>, String> {
            Err("Qwen4SparseGqaExecutor requires macOS/iOS with feature = \"metal\"".to_string())
        }
    }
}

pub use imp::{Qwen4SparseGqaExecutor, Qwen4SparseIndexerGpu};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_indexer_config_defaults_and_262k_cache_footprint() {
        let cfg = Qwen4SparseIndexerConfig::qwen4_default(262_144);
        cfg.validate().unwrap();
        assert_eq!(cfg.num_layers, 10);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.indexer_heads, 4);
        assert_eq!(cfg.indexer_head_dim, 128);
        // 262_144 * 128 * 2 bytes (FP16) = 67,108,864 bytes (64 MiB) per layer.
        assert_eq!(cfg.idx_k_cache_bytes_per_layer(), Some(64 * 1024 * 1024));
        assert_eq!(cfg.idx_k_cache_total_bytes(), Some(640 * 1024 * 1024));
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_sparse_indexer_matches_fp64_cpu_reference_seq64_kpool16() {
        use crate::metal_gpu_exec::{f16_bits_to_f32, f32_to_f16_bits};

        fn synth_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let x =
                        ((i.wrapping_mul(37) + seed.wrapping_mul(101) + 13) % 199) as f32 - 99.0;
                    x * scale
                })
                .collect()
        }

        fn cpu_rmsnorm_f64(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
            let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
            let inv_rms = 1.0_f64 / (mean_sq + f64::from(eps)).sqrt();
            x.iter()
                .zip(w.iter())
                .map(|(&xv, &wv)| xv * inv_rms * f64::from(wv))
                .collect()
        }

        fn cpu_neox_rope_f64(vec: &mut [f64], pos: usize, rope_dim: usize, rope_theta: f32) {
            if rope_dim == 0 {
                return;
            }
            let half = rope_dim / 2;
            for i in 0..half {
                let inv_freq = f64::from(rope_theta).powf(-((2 * i) as f64) / (rope_dim as f64));
                let angle = (pos as f64) * inv_freq;
                let cs = angle.cos();
                let sn = angle.sin();
                let x0 = vec[i];
                let x1 = vec[half + i];
                vec[i] = x0 * cs - x1 * sn;
                vec[half + i] = x1 * cs + x0 * sn;
            }
        }

        fn cpu_select_topk(
            scores: &[f64],
            seq_len: usize,
            k_pool: usize,
            sink_tokens: usize,
            local_window: usize,
        ) -> Vec<u32> {
            if seq_len <= k_pool {
                return (0..seq_len as u32).collect();
            }
            let sink_end = sink_tokens.min(k_pool).min(seq_len);
            let local_len = local_window
                .min(k_pool.saturating_sub(sink_end))
                .min(seq_len.saturating_sub(sink_end));
            let local_start = seq_len - local_len;
            let rem_k = k_pool - sink_end - local_len;

            let mut selected: Vec<u32> = Vec::with_capacity(k_pool);
            for t in 0..sink_end {
                selected.push(t as u32);
            }
            let mut cands: Vec<(usize, f64)> =
                (sink_end..local_start).map(|t| (t, scores[t])).collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(t, _) in cands.iter().take(rem_k) {
                selected.push(t as u32);
            }
            for t in local_start..seq_len {
                selected.push(t as u32);
            }
            selected.sort_unstable();
            selected
        }

        for rope_dim in [0_usize, 64_usize] {
            let seq_len = 64_usize;
            let k_pool = 16_usize;
            let cfg = Qwen4SparseIndexerConfig {
                num_layers: 2,
                hidden_size: 256,
                indexer_heads: 4,
                indexer_head_dim: 128,
                max_seq_len: 128,
                sink_tokens: 2,
                local_window: 4,
                rms_eps: 1e-6,
                rope_dim,
                rope_theta: 1_000_000.0,
            };

            let layers: Vec<Qwen4SparseIndexerLayerUpload> = (0..cfg.num_layers)
                .map(|l| Qwen4SparseIndexerLayerUpload {
                    q_proj: synth_vec(
                        cfg.indexer_heads * cfg.indexer_head_dim * cfg.hidden_size,
                        10 + l * 7,
                        0.008,
                    ),
                    k_proj: synth_vec(cfg.indexer_head_dim * cfg.hidden_size, 20 + l * 7, 0.008),
                    q_norm: (0..cfg.indexer_head_dim)
                        .map(|d| 0.8 + ((d * 13 + l * 5) % 23) as f32 * 0.02)
                        .collect(),
                    k_norm: (0..cfg.indexer_head_dim)
                        .map(|d| 0.75 + ((d * 17 + l * 3) % 19) as f32 * 0.02)
                        .collect(),
                })
                .collect();

            let mut gpu = Qwen4SparseIndexerGpu::new(cfg.clone(), &layers).unwrap();
            let mut cpu_k_caches: Vec<Vec<Vec<f64>>> = vec![Vec::new(); cfg.num_layers];
            let inv_sqrt_d = 1.0_f64 / (cfg.indexer_head_dim as f64).sqrt();

            for pos in 0..seq_len {
                for (layer_idx, layer) in layers.iter().enumerate() {
                    let cur = synth_vec(cfg.hidden_size, 500 + pos * 31 + layer_idx * 13, 0.02);
                    let gpu_sel = gpu
                        .step_and_select_topk(layer_idx, &cur, pos, k_pool)
                        .unwrap();
                    let gpu_scores = gpu.last_scores(pos + 1).unwrap();

                    // FP64 CPU reference (with FP16-quantized weights & k-cache matching GPU storage)
                    let mut q_heads = Vec::with_capacity(cfg.indexer_heads);
                    for h in 0..cfg.indexer_heads {
                        let mut q_raw = vec![0.0_f64; cfg.indexer_head_dim];
                        for (d, slot) in q_raw.iter_mut().enumerate() {
                            let row = h * cfg.indexer_head_dim + d;
                            let mut acc = 0.0_f64;
                            for (c, &x) in cur.iter().enumerate() {
                                let w_f16 = f16_bits_to_f32(f32_to_f16_bits(
                                    layer.q_proj[row * cfg.hidden_size + c],
                                ));
                                acc += f64::from(w_f16) * f64::from(x);
                            }
                            *slot = acc;
                        }
                        let mut q_normed = cpu_rmsnorm_f64(&q_raw, &layer.q_norm, cfg.rms_eps);
                        cpu_neox_rope_f64(&mut q_normed, pos, cfg.rope_dim, cfg.rope_theta);
                        q_heads.push(q_normed);
                    }

                    let mut k_raw = vec![0.0_f64; cfg.indexer_head_dim];
                    for (d, slot) in k_raw.iter_mut().enumerate() {
                        let mut acc = 0.0_f64;
                        for (c, &x) in cur.iter().enumerate() {
                            let w_f16 = f16_bits_to_f32(f32_to_f16_bits(
                                layer.k_proj[d * cfg.hidden_size + c],
                            ));
                            acc += f64::from(w_f16) * f64::from(x);
                        }
                        *slot = acc;
                    }
                    let mut k_normed = cpu_rmsnorm_f64(&k_raw, &layer.k_norm, cfg.rms_eps);
                    cpu_neox_rope_f64(&mut k_normed, pos, cfg.rope_dim, cfg.rope_theta);
                    let k_cached_f16: Vec<f64> = k_normed
                        .iter()
                        .map(|&v| f64::from(f16_bits_to_f32(f32_to_f16_bits(v as f32))))
                        .collect();
                    cpu_k_caches[layer_idx].push(k_cached_f16);

                    let mut cpu_scores = vec![0.0_f64; pos + 1];
                    for (t, score_slot) in cpu_scores.iter_mut().enumerate() {
                        let kt = &cpu_k_caches[layer_idx][t];
                        let mut sum_relu = 0.0_f64;
                        for qh in &q_heads {
                            let dot: f64 = qh.iter().zip(kt.iter()).map(|(&qv, &kv)| qv * kv).sum();
                            sum_relu += dot.max(0.0);
                        }
                        *score_slot = sum_relu * inv_sqrt_d;
                    }

                    let max_score_err = gpu_scores
                        .iter()
                        .zip(cpu_scores.iter())
                        .map(|(&g, &c)| (f64::from(g) - c).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        max_score_err < 1e-3,
                        "rope_dim={rope_dim} layer={layer_idx} pos={pos}: max_score_err={max_score_err}"
                    );

                    let expected_sel = cpu_select_topk(
                        &cpu_scores,
                        pos + 1,
                        k_pool,
                        cfg.sink_tokens,
                        cfg.local_window,
                    );
                    assert_eq!(
                        gpu_sel, expected_sel,
                        "rope_dim={rope_dim} layer={layer_idx} pos={pos}: Top-K selection mismatch"
                    );
                    // Verify mandatory sink and recent local tokens are always preserved.
                    for s in 0..cfg.sink_tokens.min(pos + 1) {
                        assert!(gpu_sel.contains(&(s as u32)));
                    }
                    let local_start = (pos + 1).saturating_sub(cfg.local_window);
                    for l in local_start..=pos {
                        assert!(gpu_sel.contains(&(l as u32)));
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_gqa_config_int8_kv_footprint_is_half_of_fp16() {
        let cfg = Qwen4SparseGqaConfig {
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            max_seq_len: 262_144,
        };
        cfg.validate().unwrap();
        let fp16_bytes = cfg.fp16_kv_bytes().unwrap();
        let int8_bytes = cfg.int8_kv_bytes().unwrap();
        assert_eq!(fp16_bytes, 512 * 1024 * 1024);
        assert!(int8_bytes * 2 <= fp16_bytes + 4 * 1024 * 1024);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_sparse_gqa_fp16_and_int8_kv_parity() {
        use crate::metal_gpu_exec::{f16_bits_to_f32, f32_to_f16_bits};
        let synth = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    (((i.wrapping_mul(41) + seed.wrapping_mul(97) + 17) % 199) as f32 - 99.0)
                        * scale
                })
                .collect()
        };
        let cpu_sparse_gqa_f64 = |cfg: &Qwen4SparseGqaConfig,
                                  q_rot: &[f32],
                                  q_gate: Option<&[f32]>,
                                  k_rows: &[Vec<f64>],
                                  v_rows: &[Vec<f64>],
                                  indices: &[u32]|
         -> Vec<f64> {
            let (hd, group, scale) = (
                cfg.head_dim,
                cfg.num_q_heads / cfg.num_kv_heads,
                1.0_f64 / (cfg.head_dim as f64).sqrt(),
            );
            let mut out = vec![0.0_f64; cfg.num_q_heads * hd];
            for qh in 0..cfg.num_q_heads {
                let (kvh, q) = (qh / group, &q_rot[qh * hd..(qh + 1) * hd]);
                let mut scores = Vec::with_capacity(indices.len());
                let mut max_s = f64::NEG_INFINITY;
                for &idx in indices {
                    let k = &k_rows[idx as usize][kvh * hd..(kvh + 1) * hd];
                    let s = q
                        .iter()
                        .zip(k.iter())
                        .map(|(&qv, &kv)| f64::from(qv) * kv)
                        .sum::<f64>()
                        * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let (mut denom, mut acc) = (0.0_f64, vec![0.0_f64; hd]);
                for (&idx, &s) in indices.iter().zip(scores.iter()) {
                    let w = (s - max_s).exp();
                    denom += w;
                    for (a, &vv) in acc
                        .iter_mut()
                        .zip(v_rows[idx as usize][kvh * hd..(kvh + 1) * hd].iter())
                    {
                        *a += w * vv;
                    }
                }
                for d in 0..hd {
                    let mut val = acc[d] / denom;
                    if let Some(gate) = q_gate {
                        val *= 1.0_f64 / (1.0_f64 + (-f64::from(gate[qh * hd + d])).exp());
                    }
                    out[qh * hd + d] = val;
                }
            }
            out
        };

        let cfg = Qwen4SparseGqaConfig {
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            max_seq_len: 128,
        };
        let mut exec = Qwen4SparseGqaExecutor::new(cfg.clone()).unwrap();
        let (seq_len, q_rot, q_gate) = (
            64_usize,
            synth(cfg.num_q_heads * cfg.head_dim, 777, 0.015),
            synth(cfg.num_q_heads * cfg.head_dim, 888, 0.02),
        );
        let (mut k_rows_f16, mut v_rows_f16, mut last_int8_dense) = (
            Vec::with_capacity(seq_len),
            Vec::with_capacity(seq_len),
            Vec::new(),
        );
        for pos in 0..seq_len {
            let k_cur = synth(cfg.num_kv_heads * cfg.head_dim, 100 + pos * 7, 0.012);
            let v_cur = synth(cfg.num_kv_heads * cfg.head_dim, 300 + pos * 11, 0.014);
            exec.store_fp16_kv_row(pos, &k_cur, &v_cur).unwrap();
            k_rows_f16.push(
                k_cur
                    .iter()
                    .map(|&x| f64::from(f16_bits_to_f32(f32_to_f16_bits(x))))
                    .collect(),
            );
            v_rows_f16.push(
                v_cur
                    .iter()
                    .map(|&x| f64::from(f16_bits_to_f32(f32_to_f16_bits(x))))
                    .collect(),
            );
            last_int8_dense = exec
                .int8_kv_store_and_decode(pos, &k_cur, &v_cur, &q_rot, Some(&q_gate), None)
                .unwrap();
        }

        // (1) Sparse Top-K gather GQA over FP16 KV vs FP64 CPU reference (<= 1e-4).
        let top_indices: Vec<u32> = vec![
            0, 1, 2, 3, 7, 11, 15, 19, 23, 29, 31, 37, 41, 47, 53, 56, 57, 58, 59, 60, 61, 62, 63,
        ];
        for gate_opt in [None, Some(q_gate.as_slice())] {
            let gpu_sparse = exec
                .sparse_gqa_decode_fp16(&q_rot, gate_opt, &top_indices)
                .unwrap();
            let cpu_sparse = cpu_sparse_gqa_f64(
                &cfg,
                &q_rot,
                gate_opt,
                &k_rows_f16,
                &v_rows_f16,
                &top_indices,
            );
            let max_err = gpu_sparse
                .iter()
                .zip(cpu_sparse.iter())
                .map(|(&g, &c)| (f64::from(g) - c).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err <= 1e-4,
                "sparse FP16 GQA (gated={}) max_err={max_err} > 1e-4",
                gate_opt.is_some()
            );
        }

        // (2) INT8 KV store + decode (dense AND sparse) vs FP16 KV (<= 2e-2).
        let dense_indices: Vec<u32> = (0..seq_len as u32).collect();
        let fp16_dense = exec
            .sparse_gqa_decode_fp16(&q_rot, Some(&q_gate), &dense_indices)
            .unwrap();
        let dense_i8_err = last_int8_dense
            .iter()
            .zip(fp16_dense.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            dense_i8_err <= 2e-2,
            "INT8 KV dense decode max_err={dense_i8_err} > 2e-2"
        );

        let last_k = synth(
            cfg.num_kv_heads * cfg.head_dim,
            100 + (seq_len - 1) * 7,
            0.012,
        );
        let last_v = synth(
            cfg.num_kv_heads * cfg.head_dim,
            300 + (seq_len - 1) * 11,
            0.014,
        );
        let int8_sparse = exec
            .int8_kv_store_and_decode(
                seq_len - 1,
                &last_k,
                &last_v,
                &q_rot,
                Some(&q_gate),
                Some(&top_indices),
            )
            .unwrap();
        let fp16_sparse = exec
            .sparse_gqa_decode_fp16(&q_rot, Some(&q_gate), &top_indices)
            .unwrap();
        let sparse_i8_err = int8_sparse
            .iter()
            .zip(fp16_sparse.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            sparse_i8_err <= 2e-2,
            "INT8 KV sparse decode max_err={sparse_i8_err} > 2e-2"
        );
    }
}
