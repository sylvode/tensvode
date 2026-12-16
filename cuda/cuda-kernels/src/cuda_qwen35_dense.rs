//! Full GPU-resident single-stream NVIDIA CUDA executor for dense Qwen3.5 models
//! (`general.architecture == "qwen35"`, e.g., `Qwen3.5-4B` / `Qwen3.5-9B`):
//! single-stream RMSNorm, Gated DeltaNet with causal depthwise Conv1d + SiLU +
//! register-resident recurrence, Partial-RoPE Full GQA with dynamic growing FP16 KV cache
//! (`512 -> 1,048,576` tokens), Dense SwiGLU FFN, batched quantized prefill, VRAM-to-VRAM
//! `cuMemcpyDtoD` prefix snapshots, and 2-stage deterministic GPU argmax.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_qwen35_src::CUDA_QWEN35_DENSE_SOURCE;

/// Default initial physical FP16 KV token capacity per FullAttn layer (`512` -> `1_048_576`).
pub const DEFAULT_CUDA_QWEN35_INITIAL_KV_TOKENS: usize = 512;

/// Maximum tokens processed per batched prefill launch.
pub const CUDA_QWEN35_PREFILL_CHUNK: usize = 64;

/// Number of Split-KV partitions for long-context M=1 decode (`pos >= 256`).
const CUDA_QWEN35_SPLITKV_SPLITS: usize = 16;

macro_rules! kparams {
    ($($x:ident),* $(,)?) => {
        [$(core::ptr::addr_of_mut!($x).cast::<c_void>()),*]
    };
}

/// Returns `(block_elems, block_bytes)` for supported dense Qwen3.5 GGML quant types.
#[must_use]
pub const fn qwen35_cuda_block_layout(ggml_type: u32) -> Option<(usize, usize)> {
    match ggml_type {
        0 => Some((1, 4)),      // F32
        1 | 30 => Some((1, 2)), // F16 / BF16
        2 => Some((32, 18)),    // Q4_0
        8 => Some((32, 34)),    // Q8_0
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        23 => Some((256, 136)), // IQ4_XS
        _ => None,
    }
}

/// Initial physical FP16 KV token capacity (`512` default or `TV_INITIAL_KV_TOKENS`).
#[must_use]
pub fn initial_qwen35_cuda_kv_capacity(max_seq_len: usize) -> usize {
    let init = std::env::var("TV_INITIAL_KV_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_CUDA_QWEN35_INITIAL_KV_TOKENS);
    max_seq_len.min(init).max(1)
}

/// Returns the next doubled KV capacity >= `needed_tokens`, capped at `max_seq_len`.
pub fn next_growing_qwen35_cuda_kv_capacity(
    current_cap: usize,
    needed_tokens: usize,
    max_seq_len: usize,
) -> CoreResult<usize> {
    if needed_tokens > max_seq_len {
        return Err(CoreError::ResourceExhausted(
            "requested sequence length exceeds CudaQwen35Config.max_seq_len",
        ));
    }
    let mut cap = current_cap.max(1);
    while cap < needed_tokens {
        cap = cap.saturating_mul(2).min(max_seq_len);
    }
    Ok(cap)
}

#[derive(Clone, Debug)]
pub struct CudaQwen35Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_dim: usize,
    pub rope_neox: bool,
    pub full_attn_heads: usize,
    pub full_attn_kv_heads: usize,
    pub full_attn_head_dim: usize,
    pub deltanet_num_k_heads: usize,
    pub deltanet_num_v_heads: usize,
    pub deltanet_k_dim: usize,
    pub deltanet_v_dim: usize,
    pub deltanet_conv_kernel: usize,
    pub deltanet_silu_gate: bool,
    pub deltanet_grouped_k_heads: bool,
}

#[derive(Clone, Debug)]
pub struct CudaQwen35MatrixUpload {
    pub ggml_type: u32,
    pub rows: usize,
    pub cols: usize,
    pub raw_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct CudaQwen35DeltaNetUpload {
    pub qkv: CudaQwen35MatrixUpload,
    pub gate: Option<CudaQwen35MatrixUpload>,
    pub beta_alpha: CudaQwen35MatrixUpload,
    pub conv1d: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub ssm_norm: Vec<f32>,
    pub ssm_out: CudaQwen35MatrixUpload,
}

#[derive(Clone, Debug)]
pub struct CudaQwen35FullAttnUpload {
    pub wq: CudaQwen35MatrixUpload,
    pub wk: CudaQwen35MatrixUpload,
    pub wv: CudaQwen35MatrixUpload,
    pub wo: CudaQwen35MatrixUpload,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum CudaQwen35AttnUpload {
    DeltaNet(CudaQwen35DeltaNetUpload),
    FullAttn(CudaQwen35FullAttnUpload),
}

#[derive(Clone, Debug)]
pub struct CudaQwen35DenseFfnUpload {
    pub gate: CudaQwen35MatrixUpload,
    pub up: CudaQwen35MatrixUpload,
    pub down: CudaQwen35MatrixUpload,
}

#[derive(Clone, Debug)]
pub struct CudaQwen35LayerUpload {
    pub attn_norm: Vec<f32>,
    pub attn: CudaQwen35AttnUpload,
    pub ffn_norm: Vec<f32>,
    pub ffn: CudaQwen35DenseFfnUpload,
}

#[derive(Clone, Debug)]
pub struct CudaQwen35ModelUpload {
    pub config: CudaQwen35Config,
    pub layers: Vec<CudaQwen35LayerUpload>,
    pub output_norm: Vec<f32>,
    pub output_weight: CudaQwen35MatrixUpload,
}

fn validate_mat(
    mat: &CudaQwen35MatrixUpload,
    rows: usize,
    cols: usize,
    msg: &'static str,
) -> CoreResult<()> {
    if mat.rows != rows || mat.cols != cols || mat.cols == 0 {
        return Err(CoreError::InvalidLayout(msg));
    }
    let (be, bb) = qwen35_cuda_block_layout(mat.ggml_type).ok_or(CoreError::Unsupported(
        "unsupported Qwen3.5 CUDA quant type",
    ))?;
    if mat.cols % be != 0 {
        return Err(CoreError::InvalidLayout(msg));
    }
    let exp = (mat.cols / be)
        .checked_mul(bb)
        .and_then(|rb| rb.checked_mul(mat.rows))
        .ok_or(CoreError::InvalidLayout(msg))?;
    if mat.raw_bytes.len() != exp {
        return Err(CoreError::InvalidLayout(msg));
    }
    Ok(())
}

/// Validates config invariants and all layer/matrix shapes prior to VRAM allocation.
pub fn validate_cuda_qwen35_upload(upload: &CudaQwen35ModelUpload) -> CoreResult<()> {
    let c = &upload.config;
    if c.num_layers == 0
        || upload.layers.len() != c.num_layers
        || c.hidden_size == 0
        || c.ffn_dim == 0
        || c.vocab_size == 0
        || c.max_seq_len == 0
        || !c.rms_eps.is_finite()
        || c.rms_eps < 0.0
    {
        return Err(CoreError::InvalidLayout(
            "invalid CudaQwen35Config dimensions",
        ));
    }
    if upload.output_norm.len() != c.hidden_size {
        return Err(CoreError::InvalidLayout("Qwen3.5 output_norm mismatch"));
    }
    let vmat = |m: &CudaQwen35MatrixUpload, r: usize, k: usize| {
        validate_mat(m, r, k, "Qwen3.5 CUDA matrix layout mismatch")
    };
    vmat(&upload.output_weight, c.vocab_size, c.hidden_size)?;

    let k_tot = c.deltanet_num_k_heads.saturating_mul(c.deltanet_k_dim);
    let v_tot = c.deltanet_num_v_heads.saturating_mul(c.deltanet_v_dim);
    let conv_ch = k_tot.saturating_mul(2).saturating_add(v_tot);
    let q_tot = c.full_attn_heads.saturating_mul(c.full_attn_head_dim);
    let kv_tot = c.full_attn_kv_heads.saturating_mul(c.full_attn_head_dim);

    for layer in &upload.layers {
        if layer.attn_norm.len() != c.hidden_size || layer.ffn_norm.len() != c.hidden_size {
            return Err(CoreError::InvalidLayout("Qwen3.5 layer norm mismatch"));
        }
        vmat(&layer.ffn.gate, c.ffn_dim, c.hidden_size)?;
        vmat(&layer.ffn.up, c.ffn_dim, c.hidden_size)?;
        vmat(&layer.ffn.down, c.hidden_size, c.ffn_dim)?;
        match &layer.attn {
            CudaQwen35AttnUpload::DeltaNet(dn) => {
                if c.deltanet_num_k_heads == 0
                    || c.deltanet_num_v_heads == 0
                    || c.deltanet_k_dim == 0
                    || c.deltanet_v_dim == 0
                    || c.deltanet_k_dim > 256
                    || c.deltanet_v_dim > 256
                    || c.deltanet_conv_kernel == 0
                {
                    return Err(CoreError::InvalidLayout("invalid DeltaNet config"));
                }
                if let Some(gate) = &dn.gate {
                    vmat(&dn.qkv, conv_ch, c.hidden_size)?;
                    vmat(gate, v_tot, c.hidden_size)?;
                } else {
                    vmat(&dn.qkv, conv_ch + v_tot, c.hidden_size)?;
                }
                vmat(&dn.beta_alpha, 2 * c.deltanet_num_v_heads, c.hidden_size)?;
                if dn.conv1d.len() != conv_ch * c.deltanet_conv_kernel
                    || dn.ssm_a.len() != c.deltanet_num_v_heads
                    || dn.dt_bias.len() != c.deltanet_num_v_heads
                    || dn.ssm_norm.len() != c.deltanet_v_dim
                {
                    return Err(CoreError::InvalidLayout("DeltaNet vector length mismatch"));
                }
                vmat(&dn.ssm_out, c.hidden_size, v_tot)?;
            }
            CudaQwen35AttnUpload::FullAttn(fa) => {
                if c.full_attn_heads == 0
                    || c.full_attn_kv_heads == 0
                    || c.full_attn_head_dim == 0
                    || c.full_attn_head_dim > 256
                    || c.full_attn_heads % c.full_attn_kv_heads != 0
                    || c.partial_rotary_dim > c.full_attn_head_dim
                    || c.partial_rotary_dim % 2 != 0
                    || !c.rope_theta.is_finite()
                    || c.rope_theta <= 0.0
                {
                    return Err(CoreError::InvalidLayout("invalid FullAttn config"));
                }
                let wq_r = if fa.wq.rows == 2 * q_tot {
                    2 * q_tot
                } else {
                    q_tot
                };
                vmat(&fa.wq, wq_r, c.hidden_size)?;
                vmat(&fa.wk, kv_tot, c.hidden_size)?;
                vmat(&fa.wv, kv_tot, c.hidden_size)?;
                vmat(&fa.wo, c.hidden_size, q_tot)?;
                if fa.q_norm.len() != c.full_attn_head_dim
                    || fa.k_norm.len() != c.full_attn_head_dim
                {
                    return Err(CoreError::InvalidLayout("FullAttn q_norm/k_norm mismatch"));
                }
            }
        }
    }
    Ok(())
}

/// GPU-resident VRAM-to-VRAM (`cuMemcpyDtoD`) prefix snapshot for `CudaResidentQwen35Session`.
pub struct CudaQwen35PrefixSnapshot {
    pub prefix_len: usize,
    pub conv_step: u32,
    pub domain_id: u64,
    driver: Option<Arc<DynamicCudaDriver>>,
    primary_ctx: usize,
    layer_count: usize,
    dn_layer_count: usize,
    fa_layer_count: usize,
    dn_state_bytes: usize,
    dn_conv_hist_bytes: usize,
    fa_kv_prefix_bytes: usize,
    dn_states_ptr: u64,
    dn_conv_hists_ptr: u64,
    fa_k_prefixes_ptr: u64,
    fa_v_prefixes_ptr: u64,
    zeroized: bool,
}

unsafe impl Send for CudaQwen35PrefixSnapshot {}

impl core::fmt::Debug for CudaQwen35PrefixSnapshot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaQwen35PrefixSnapshot")
            .field("prefix_len", &self.prefix_len)
            .field("conv_step", &self.conv_step)
            .field("domain_id", &self.domain_id)
            .field("layer_count", &self.layer_count)
            .field("approx_bytes", &self.approx_bytes())
            .field("zeroized", &self.zeroized)
            .finish()
    }
}

impl CudaQwen35PrefixSnapshot {
    #[must_use]
    pub const fn approx_bytes(&self) -> usize {
        let dn = self
            .dn_layer_count
            .saturating_mul(self.dn_state_bytes.saturating_add(self.dn_conv_hist_bytes));
        let fa = self
            .fa_layer_count
            .saturating_mul(self.fa_kv_prefix_bytes.saturating_mul(2));
        dn.saturating_add(fa)
    }

    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layer_count
    }

    pub fn validate_domain_and_active(&self, expected_domain_id: u64) -> CoreResult<()> {
        if self.domain_id != expected_domain_id {
            return Err(CoreError::ArtifactVerify(
                "cross-domain Qwen3.5 CUDA prefix snapshot restore denied",
            ));
        }
        if self.zeroized {
            return Err(CoreError::InvalidLayout(
                "cannot restore zeroized Qwen3.5 CUDA prefix snapshot",
            ));
        }
        Ok(())
    }

    pub fn zeroize_now(&mut self) {
        if self.zeroized {
            return;
        }
        if let Some(drv) = self.driver.as_ref() {
            let _ = drv.set_current_context(self.primary_ctx);
            let pairs = [
                (
                    self.dn_states_ptr,
                    self.dn_layer_count.saturating_mul(self.dn_state_bytes),
                ),
                (
                    self.dn_conv_hists_ptr,
                    self.dn_layer_count.saturating_mul(self.dn_conv_hist_bytes),
                ),
                (
                    self.fa_k_prefixes_ptr,
                    self.fa_layer_count.saturating_mul(self.fa_kv_prefix_bytes),
                ),
                (
                    self.fa_v_prefixes_ptr,
                    self.fa_layer_count.saturating_mul(self.fa_kv_prefix_bytes),
                ),
            ];
            for (ptr, len) in pairs {
                if ptr != 0 && len > 0 {
                    let _ = drv.memset_d8_async(ptr, 0, len, 0);
                }
            }
            let _ = drv.synchronize_stream(0);
            for (ptr, _) in pairs {
                if ptr != 0 {
                    let _ = drv.free_device_bytes(ptr);
                }
            }
        }
        self.dn_states_ptr = 0;
        self.dn_conv_hists_ptr = 0;
        self.fa_k_prefixes_ptr = 0;
        self.fa_v_prefixes_ptr = 0;
        self.zeroized = true;
    }
}

impl Drop for CudaQwen35PrefixSnapshot {
    fn drop(&mut self) {
        self.zeroize_now();
    }
}

fn f32_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
struct DevQ35Mat {
    d_ptr: u64,
    ggml_type: u32,
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    row_bytes: u32,
}

struct DevQ35DeltaNet {
    qkv: DevQ35Mat,
    gate: Option<DevQ35Mat>,
    beta_alpha: DevQ35Mat,
    conv1d: u64,
    ssm_a: u64,
    dt_bias: u64,
    ssm_norm: u64,
    ssm_out: DevQ35Mat,
    conv_hist: u64,
    conv_hist_bytes: usize,
    state: u64,
    state_bytes: usize,
}

struct DevQ35FullAttn {
    wq: DevQ35Mat,
    wk: DevQ35Mat,
    wv: DevQ35Mat,
    wo: DevQ35Mat,
    q_norm: u64,
    k_norm: u64,
    k_cache: u64,
    v_cache: u64,
    kv_cache_bytes: usize,
    fused_q_gate: bool,
}

enum DevQ35Attn {
    DeltaNet(DevQ35DeltaNet),
    FullAttn(DevQ35FullAttn),
}

struct DevQ35DenseFfn {
    gate: DevQ35Mat,
    up: DevQ35Mat,
    down: DevQ35Mat,
}

struct DevQ35Layer {
    attn_norm: u64,
    attn: DevQ35Attn,
    ffn_norm: u64,
    ffn: DevQ35DenseFfn,
}

struct Q35CudaFuncs {
    gemv: usize,
    gemm_m: usize,
    ffn_gate_up_swiglu: usize,
    rmsnorm_m: usize,
    res_add_next_norm_m: usize,
    residual_add_m: usize,
    swiglu_mul_m: usize,
    conv1d_silu_m: usize,
    deltanet_fused_m: usize,
    gqa_qknorm_rope_kv_m: usize,
    gqa_attn_m: usize,
    gqa_splitkv_s1: usize,
    gqa_splitkv_reduce: usize,
    argmax_stage1: usize,
    argmax_stage2: usize,
}

struct Q35CudaScratch {
    hidden: u64,
    cur: u64,
    block_out: u64,
    dn_qkv: u64,
    dn_z: u64,
    dn_qkv_conv: u64,
    dn_ba: u64,
    dn_out: u64,
    gqa_q_full: u64,
    gqa_k_cur: u64,
    gqa_v_cur: u64,
    gqa_q_rot: u64,
    gqa_q_gate: u64,
    gqa_ctx: u64,
    gqa_split_m: u64,
    gqa_split_l: u64,
    gqa_split_o: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_hidden: u64,
    logits: u64,
    argmax_s1_vals: u64,
    argmax_s1_idxs: u64,
    argmax_out: u64,
}

struct InitGuard<'a> {
    drv: &'a DynamicCudaDriver,
    module: usize,
    stream: usize,
    allocs: Vec<u64>,
    kv_allocs: Vec<u64>,
    vram_bytes: usize,
    owns_ctx: bool,
    ordinal: usize,
    armed: bool,
}

impl<'a> InitGuard<'a> {
    fn new(drv: &'a DynamicCudaDriver, owns_ctx: bool, ordinal: usize) -> Self {
        Self {
            drv,
            module: 0,
            stream: 0,
            allocs: Vec::new(),
            kv_allocs: Vec::new(),
            vram_bytes: 0,
            owns_ctx,
            ordinal,
            armed: true,
        }
    }

    fn alloc_zero(&mut self, sz: usize, is_kv: bool) -> CoreResult<u64> {
        let n = sz.max(256);
        let p = self.drv.alloc_device_bytes(n)?;
        if is_kv {
            self.kv_allocs.push(p);
        } else {
            self.allocs.push(p);
        }
        self.vram_bytes = self.vram_bytes.saturating_add(n);
        self.drv.memset_d8_async(p, 0, n, self.stream)?;
        Ok(p)
    }

    fn up_bytes(&mut self, data: &[u8]) -> CoreResult<u64> {
        let n = data.len().max(256);
        let p = self.drv.alloc_device_bytes(n)?;
        self.allocs.push(p);
        self.vram_bytes = self.vram_bytes.saturating_add(n);
        if !data.is_empty() {
            self.drv.memcpy_htod_async(p, data, self.stream)?;
        }
        Ok(p)
    }

    fn up_f32(&mut self, data: &[f32]) -> CoreResult<u64> {
        self.up_bytes(&f32_to_le(data))
    }

    fn up_mat(&mut self, m: CudaQwen35MatrixUpload) -> CoreResult<DevQ35Mat> {
        let (be, bb) = qwen35_cuda_block_layout(m.ggml_type).ok_or(CoreError::Unsupported(
            "unsupported Qwen3.5 CUDA quant type",
        ))?;
        if m.cols == 0 || m.cols % be != 0 {
            return Err(CoreError::InvalidLayout(
                "Qwen3.5 CUDA matrix cols misaligned",
            ));
        }
        let bpr = m.cols / be;
        let rb = bpr * bb;
        let d_ptr = self.up_bytes(&m.raw_bytes)?;
        drop(m.raw_bytes);
        Ok(DevQ35Mat {
            d_ptr,
            ggml_type: m.ggml_type,
            rows: m.rows as u32,
            cols: m.cols as u32,
            blocks_per_row: bpr as u32,
            row_bytes: rb as u32,
        })
    }

    fn disarm(mut self) -> (Vec<u64>, usize) {
        self.armed = false;
        (core::mem::take(&mut self.allocs), self.vram_bytes)
    }
}

impl Drop for InitGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if self.stream != 0 {
            let _ = self.drv.synchronize_stream(self.stream);
        }
        for &p in self.kv_allocs.iter().chain(self.allocs.iter()) {
            if p != 0 {
                let _ = self.drv.free_device_bytes(p);
            }
        }
        if self.module != 0 {
            self.drv.unload_module(self.module);
        }
        if self.stream != 0 {
            self.drv.destroy_stream(self.stream);
        }
        if self.owns_ctx {
            self.drv.release_primary_context(self.ordinal);
        }
    }
}

/// Full GPU-resident single-stream NVIDIA CUDA session for dense Qwen3.5 (`arch == "qwen35"`).
pub struct CudaResidentQwen35Session {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    owns_primary_ctx: bool,
    device_ordinal: usize,
    sm: SmVersion,
    stream: usize,
    module: usize,
    cfg: CudaQwen35Config,
    funcs: Q35CudaFuncs,
    compiler_used: String,
    vram_bytes: usize,
    allocations: Vec<u64>,
    layers: Vec<DevQ35Layer>,
    output_norm: u64,
    output_weight: DevQ35Mat,
    scratch: Q35CudaScratch,
    conv_step: usize,
    kv_cap: usize,
    kv_high_water_pos: usize,
    host_emb_staging: Vec<u8>,
}

unsafe impl Send for CudaResidentQwen35Session {}

impl Drop for CudaResidentQwen35Session {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
        for layer in &mut self.layers {
            if let DevQ35Attn::FullAttn(fa) = &mut layer.attn {
                for p in [&mut fa.k_cache, &mut fa.v_cache] {
                    if *p != 0 {
                        let _ = self.driver.free_device_bytes(*p);
                        *p = 0;
                    }
                }
            }
        }
        for &p in &self.allocations {
            if p != 0 {
                let _ = self.driver.free_device_bytes(p);
            }
        }
        self.driver.unload_module(self.module);
        self.driver.destroy_stream(self.stream);
        if self.owns_primary_ctx {
            self.driver.release_primary_context(self.device_ordinal);
        }
    }
}

impl CudaResidentQwen35Session {
    /// Opens `DynamicCudaDriver::open_system_or_env()`, compiles `CUDA_QWEN35_DENSE_SOURCE`,
    /// uploads weights to VRAM, and initializes dynamic FP16 KV caches (`512` -> `1M`).
    pub fn new(upload: CudaQwen35ModelUpload) -> CoreResult<Self> {
        validate_cuda_qwen35_upload(&upload)?;
        let driver = Arc::new(DynamicCudaDriver::open_system_or_env()?);
        let profiles = driver.enumerate_device_profiles()?;
        let profile = profiles
            .first()
            .ok_or(CoreError::Unsupported("no NVIDIA CUDA devices detected"))?;
        let sm = profile.sm;
        let primary_ctx = driver.retain_and_set_primary_context(0)?;
        Self::build_internal(driver, primary_ctx, true, 0, sm, upload)
    }

    /// Creates a session bound to an existing `DynamicCudaDriver` and retained primary `CUcontext`.
    pub fn from_driver_and_ctx(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
        upload: CudaQwen35ModelUpload,
    ) -> CoreResult<Self> {
        validate_cuda_qwen35_upload(&upload)?;
        Self::build_internal(driver, primary_ctx, false, 0, sm, upload)
    }

    fn build_internal(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        owns_primary_ctx: bool,
        device_ordinal: usize,
        sm: SmVersion,
        upload: CudaQwen35ModelUpload,
    ) -> CoreResult<Self> {
        let mut g = InitGuard::new(&driver, owns_primary_ctx, device_ordinal);
        driver.set_current_context(primary_ctx)?;
        let cfg = upload.config;
        let compiled =
            compile_cuda_source_to_ptx(CUDA_QWEN35_DENSE_SOURCE, "tv_cuda_qwen35_dense_v1", sm)?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        g.module = module;

        let funcs = Q35CudaFuncs {
            gemv: driver.get_function(module, b"tv_q35c_gemv\0")?,
            gemm_m: driver.get_function(module, b"tv_q35c_gemm_m\0")?,
            ffn_gate_up_swiglu: driver.get_function(module, b"tv_q35c_ffn_gate_up_swiglu\0")?,
            rmsnorm_m: driver.get_function(module, b"tv_q35c_rmsnorm_m_f32\0")?,
            res_add_next_norm_m: driver
                .get_function(module, b"tv_q35c_res_add_next_norm_m_f32\0")?,
            residual_add_m: driver.get_function(module, b"tv_q35c_residual_add_m_f32\0")?,
            swiglu_mul_m: driver.get_function(module, b"tv_q35c_swiglu_mul_m_f32\0")?,
            conv1d_silu_m: driver.get_function(module, b"tv_q35c_conv1d_silu_m_tok\0")?,
            deltanet_fused_m: driver.get_function(module, b"tv_q35c_deltanet_fused_m_tok\0")?,
            gqa_qknorm_rope_kv_m: driver
                .get_function(module, b"tv_q35c_gqa_qknorm_rope_kv_m_tok\0")?,
            gqa_attn_m: driver.get_function(module, b"tv_q35c_gqa_attn_m_tok\0")?,
            gqa_splitkv_s1: driver.get_function(module, b"tv_q35c_gqa_splitkv_s1\0")?,
            gqa_splitkv_reduce: driver.get_function(module, b"tv_q35c_gqa_splitkv_reduce\0")?,
            argmax_stage1: driver.get_function(module, b"tv_q35c_argmax_stage1\0")?,
            argmax_stage2: driver.get_function(module, b"tv_q35c_argmax_stage2\0")?,
        };
        let stream = driver.create_stream()?;
        g.stream = stream;

        let kv_cap = initial_qwen35_cuda_kv_capacity(cfg.max_seq_len);
        let k_tot = cfg.deltanet_num_k_heads.saturating_mul(cfg.deltanet_k_dim);
        let v_tot = cfg.deltanet_num_v_heads.saturating_mul(cfg.deltanet_v_dim);
        let conv_ch = k_tot.saturating_mul(2).saturating_add(v_tot);
        let q_tot = cfg.full_attn_heads.saturating_mul(cfg.full_attn_head_dim);
        let kv_tot = cfg
            .full_attn_kv_heads
            .saturating_mul(cfg.full_attn_head_dim);

        let mut layers = Vec::with_capacity(upload.layers.len());
        for layer in upload.layers {
            let attn_norm = g.up_f32(&layer.attn_norm)?;
            let attn = match layer.attn {
                CudaQwen35AttnUpload::DeltaNet(dn) => {
                    let hist_steps = cfg.deltanet_conv_kernel.saturating_sub(1);
                    let conv_hist_bytes = hist_steps.saturating_mul(conv_ch).saturating_mul(4);
                    let state_bytes = cfg
                        .deltanet_num_v_heads
                        .saturating_mul(cfg.deltanet_k_dim)
                        .saturating_mul(cfg.deltanet_v_dim)
                        .saturating_mul(4);
                    let gate = match dn.gate {
                        Some(gt) => Some(g.up_mat(gt)?),
                        None => None,
                    };
                    DevQ35Attn::DeltaNet(DevQ35DeltaNet {
                        qkv: g.up_mat(dn.qkv)?,
                        gate,
                        beta_alpha: g.up_mat(dn.beta_alpha)?,
                        conv1d: g.up_f32(&dn.conv1d)?,
                        ssm_a: g.up_f32(&dn.ssm_a)?,
                        dt_bias: g.up_f32(&dn.dt_bias)?,
                        ssm_norm: g.up_f32(&dn.ssm_norm)?,
                        ssm_out: g.up_mat(dn.ssm_out)?,
                        conv_hist: g.alloc_zero(conv_hist_bytes, false)?,
                        conv_hist_bytes,
                        state: g.alloc_zero(state_bytes, false)?,
                        state_bytes,
                    })
                }
                CudaQwen35AttnUpload::FullAttn(fa) => {
                    let fused_q_gate = fa.wq.rows == 2 * q_tot;
                    let kv_cache_bytes = cfg
                        .full_attn_kv_heads
                        .saturating_mul(kv_cap)
                        .saturating_mul(cfg.full_attn_head_dim)
                        .saturating_mul(2);
                    DevQ35Attn::FullAttn(DevQ35FullAttn {
                        wq: g.up_mat(fa.wq)?,
                        wk: g.up_mat(fa.wk)?,
                        wv: g.up_mat(fa.wv)?,
                        wo: g.up_mat(fa.wo)?,
                        q_norm: g.up_f32(&fa.q_norm)?,
                        k_norm: g.up_f32(&fa.k_norm)?,
                        k_cache: g.alloc_zero(kv_cache_bytes, true)?,
                        v_cache: g.alloc_zero(kv_cache_bytes, true)?,
                        kv_cache_bytes,
                        fused_q_gate,
                    })
                }
            };
            let ffn_norm = g.up_f32(&layer.ffn_norm)?;
            let ffn = DevQ35DenseFfn {
                gate: g.up_mat(layer.ffn.gate)?,
                up: g.up_mat(layer.ffn.up)?,
                down: g.up_mat(layer.ffn.down)?,
            };
            layers.push(DevQ35Layer {
                attn_norm,
                attn,
                ffn_norm,
                ffn,
            });
            driver.synchronize_stream(stream)?;
        }

        let output_norm = g.up_f32(&upload.output_norm)?;
        let output_weight = g.up_mat(upload.output_weight)?;

        let m_max = CUDA_QWEN35_PREFILL_CHUNK;
        let split_slots = cfg
            .full_attn_heads
            .saturating_mul(CUDA_QWEN35_SPLITKV_SPLITS)
            .max(1);
        let scratch = Q35CudaScratch {
            hidden: g.alloc_zero(m_max * cfg.hidden_size * 4, false)?,
            cur: g.alloc_zero(m_max * cfg.hidden_size * 4, false)?,
            block_out: g.alloc_zero(m_max * cfg.hidden_size * 4, false)?,
            dn_qkv: g.alloc_zero(m_max * (conv_ch + v_tot).max(1) * 4, false)?,
            dn_z: g.alloc_zero(m_max * v_tot.max(1) * 4, false)?,
            dn_qkv_conv: g.alloc_zero(m_max * conv_ch.max(1) * 4, false)?,
            dn_ba: g.alloc_zero(m_max * (2 * cfg.deltanet_num_v_heads).max(1) * 4, false)?,
            dn_out: g.alloc_zero(m_max * v_tot.max(1) * 4, false)?,
            gqa_q_full: g.alloc_zero(m_max * (2 * q_tot).max(1) * 4, false)?,
            gqa_k_cur: g.alloc_zero(m_max * kv_tot.max(1) * 4, false)?,
            gqa_v_cur: g.alloc_zero(m_max * kv_tot.max(1) * 4, false)?,
            gqa_q_rot: g.alloc_zero(m_max * q_tot.max(1) * 4, false)?,
            gqa_q_gate: g.alloc_zero(m_max * q_tot.max(1) * 4, false)?,
            gqa_ctx: g.alloc_zero(m_max * q_tot.max(1) * 4, false)?,
            gqa_split_m: g.alloc_zero(split_slots * 4, false)?,
            gqa_split_l: g.alloc_zero(split_slots * 4, false)?,
            gqa_split_o: g.alloc_zero(split_slots * cfg.full_attn_head_dim.max(1) * 4, false)?,
            ffn_gate: g.alloc_zero(m_max * cfg.ffn_dim * 4, false)?,
            ffn_up: g.alloc_zero(m_max * cfg.ffn_dim * 4, false)?,
            ffn_hidden: g.alloc_zero(m_max * cfg.ffn_dim * 4, false)?,
            logits: g.alloc_zero(cfg.vocab_size * 4, false)?,
            argmax_s1_vals: g.alloc_zero(256 * 4, false)?,
            argmax_s1_idxs: g.alloc_zero(256 * 4, false)?,
            argmax_out: g.alloc_zero(16, false)?,
        };
        driver.synchronize_stream(stream)?;
        let (allocations, vram_bytes) = g.disarm();
        let staging_cap = m_max * cfg.hidden_size * 4;

        Ok(Self {
            driver,
            primary_ctx,
            owns_primary_ctx,
            device_ordinal,
            sm,
            stream,
            module,
            cfg,
            funcs,
            compiler_used: compiled.compiler_used,
            vram_bytes,
            allocations,
            layers,
            output_norm,
            output_weight,
            scratch,
            conv_step: 0,
            kv_cap,
            kv_high_water_pos: 0,
            host_emb_staging: Vec::with_capacity(staging_cap),
        })
    }

    #[must_use]
    pub const fn resident_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[must_use]
    pub const fn sm_arch(&self) -> (u8, u8) {
        (self.sm.major, self.sm.minor)
    }

    #[must_use]
    pub fn compiler_used(&self) -> &str {
        &self.compiler_used
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }

    #[must_use]
    pub const fn kv_capacity(&self) -> usize {
        self.kv_cap
    }

    #[must_use]
    pub const fn config(&self) -> &CudaQwen35Config {
        &self.cfg
    }

    fn launch(
        &self,
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        params: &mut [*mut c_void],
    ) -> CoreResult<()> {
        unsafe {
            self.driver
                .launch_kernel_raw(func, grid, block, 0, self.stream, params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_kv_heads_async(
        &self,
        dst_k: u64,
        dst_v: u64,
        dst_stride: u64,
        src_k: u64,
        src_v: u64,
        src_stride: u64,
        copy_bytes: usize,
    ) -> CoreResult<()> {
        if copy_bytes == 0 {
            return Ok(());
        }
        for kvh in 0..self.cfg.full_attn_kv_heads {
            let so = (kvh as u64).saturating_mul(src_stride);
            let doff = (kvh as u64).saturating_mul(dst_stride);
            self.driver
                .memcpy_dtod_async(dst_k + doff, src_k + so, copy_bytes, self.stream)?;
            self.driver
                .memcpy_dtod_async(dst_v + doff, src_v + so, copy_bytes, self.stream)?;
        }
        Ok(())
    }

    fn ensure_kv_capacity(&mut self, needed: usize) -> CoreResult<()> {
        if needed <= self.kv_cap {
            return Ok(());
        }
        self.driver.set_current_context(self.primary_ctx)?;
        let new_cap =
            next_growing_qwen35_cuda_kv_capacity(self.kv_cap, needed, self.cfg.max_seq_len)?;
        let old_cap = self.kv_cap;
        let hd = self.cfg.full_attn_head_dim;
        let new_bytes = self
            .cfg
            .full_attn_kv_heads
            .checked_mul(new_cap)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(2))
            .ok_or(CoreError::InvalidLayout(
                "grown Qwen3.5 CUDA KV byte overflow",
            ))?;
        let alloc_bytes = new_bytes.max(256);

        let free_pairs = |drv: &DynamicCudaDriver, pairs: &[(usize, u64, u64)]| {
            for &(_, rk, rv) in pairs {
                let _ = drv.free_device_bytes(rk);
                let _ = drv.free_device_bytes(rv);
            }
        };

        let mut replacements: Vec<(usize, u64, u64)> = Vec::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            if matches!(layer.attn, DevQ35Attn::FullAttn(_)) {
                let nk = match self.driver.alloc_device_bytes(alloc_bytes) {
                    Ok(p) => p,
                    Err(err) => {
                        free_pairs(&self.driver, &replacements);
                        return Err(err);
                    }
                };
                let nv = match self.driver.alloc_device_bytes(alloc_bytes) {
                    Ok(p) => p,
                    Err(err) => {
                        let _ = self.driver.free_device_bytes(nk);
                        free_pairs(&self.driver, &replacements);
                        return Err(err);
                    }
                };
                replacements.push((idx, nk, nv));
            }
        }

        let active = self.kv_high_water_pos.min(old_cap);
        if active > 0 && !replacements.is_empty() {
            let copy_bytes = active.saturating_mul(hd).saturating_mul(2);
            let old_stride = (old_cap.saturating_mul(hd).saturating_mul(2)) as u64;
            let new_stride = (new_cap.saturating_mul(hd).saturating_mul(2)) as u64;
            let mut copy_res: CoreResult<()> = Ok(());
            for &(idx, nk, nv) in &replacements {
                if let DevQ35Attn::FullAttn(fa) = &self.layers[idx].attn {
                    if let Err(e) = self.copy_kv_heads_async(
                        nk, nv, new_stride, fa.k_cache, fa.v_cache, old_stride, copy_bytes,
                    ) {
                        copy_res = Err(e);
                        break;
                    }
                }
            }
            if copy_res.is_ok() {
                copy_res = self.driver.synchronize_stream(self.stream);
            }
            if let Err(err) = copy_res {
                free_pairs(&self.driver, &replacements);
                return Err(err);
            }
        }

        for (idx, nk, nv) in replacements {
            if let DevQ35Attn::FullAttn(fa) = &mut self.layers[idx].attn {
                let old_alloc = fa.kv_cache_bytes.max(256);
                let _ = self.driver.free_device_bytes(fa.k_cache);
                let _ = self.driver.free_device_bytes(fa.v_cache);
                self.vram_bytes = self
                    .vram_bytes
                    .saturating_sub(old_alloc.saturating_mul(2))
                    .saturating_add(alloc_bytes.saturating_mul(2));
                fa.k_cache = nk;
                fa.v_cache = nv;
                fa.kv_cache_bytes = new_bytes;
            }
        }
        self.kv_cap = new_cap;
        Ok(())
    }

    /// Resets all DeltaNet states/Conv1d histories and active FullAttn KV slices to zero.
    pub fn reset_state(&mut self) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        let active_tokens = self.kv_high_water_pos.min(self.kv_cap);
        let hd = self.cfg.full_attn_head_dim;
        let head_stride = (self.kv_cap.saturating_mul(hd).saturating_mul(2)) as u64;
        let active_bytes = active_tokens.saturating_mul(hd).saturating_mul(2);

        for layer in &self.layers {
            match &layer.attn {
                DevQ35Attn::DeltaNet(dn) => {
                    if dn.conv_hist_bytes > 0 {
                        self.driver.memset_d8_async(
                            dn.conv_hist,
                            0,
                            dn.conv_hist_bytes,
                            self.stream,
                        )?;
                    }
                    if dn.state_bytes > 0 {
                        self.driver
                            .memset_d8_async(dn.state, 0, dn.state_bytes, self.stream)?;
                    }
                }
                DevQ35Attn::FullAttn(fa) => {
                    if active_bytes > 0 {
                        for kvh in 0..self.cfg.full_attn_kv_heads {
                            let off = (kvh as u64).saturating_mul(head_stride);
                            self.driver.memset_d8_async(
                                fa.k_cache + off,
                                0,
                                active_bytes,
                                self.stream,
                            )?;
                            self.driver.memset_d8_async(
                                fa.v_cache + off,
                                0,
                                active_bytes,
                                self.stream,
                            )?;
                        }
                    }
                }
            }
        }
        self.conv_step = 0;
        self.kv_high_water_pos = 0;
        self.driver.synchronize_stream(self.stream)
    }

    fn launch_mat(&self, x: u64, w: DevQ35Mat, out: u64, m: usize) -> CoreResult<()> {
        let (mut px, mut pw, mut po) = (x, w.d_ptr, out);
        let (mut ty, mut ind, mut outd, mut bpr, mut rb) =
            (w.ggml_type, w.cols, w.rows, w.blocks_per_row, w.row_bytes);
        if m == 1 {
            let mut p = kparams!(px, pw, po, ty, ind, outd, bpr, rb);
            self.launch(
                self.funcs.gemv,
                [w.rows.div_ceil(4), 1, 1],
                [32, 4, 1],
                &mut p,
            )
        } else {
            let mut mt = m as u32;
            let mut p = kparams!(px, pw, po, ty, ind, outd, bpr, rb, mt);
            let grid = [w.rows.div_ceil(4), mt.div_ceil(4), 1];
            self.launch(self.funcs.gemm_m, grid, [32, 4, 1], &mut p)
        }
    }

    fn launch_rmsnorm(&self, input: u64, weight: u64, out: u64, m: usize) -> CoreResult<()> {
        let (mut p_in, mut p_w, mut p_o) = (input, weight, out);
        let (mut h, mut mt, mut eps) = (self.cfg.hidden_size as u32, m as u32, self.cfg.rms_eps);
        let mut p = kparams!(p_in, p_w, p_o, h, mt, eps);
        self.launch(self.funcs.rmsnorm_m, [mt, 1, 1], [256, 1, 1], &mut p)
    }

    fn launch_res_add_next_norm(&self, next_w: u64, m: usize) -> CoreResult<()> {
        let (mut p_hid, mut p_del, mut p_nw, mut p_cur) = (
            self.scratch.hidden,
            self.scratch.block_out,
            next_w,
            self.scratch.cur,
        );
        let (mut h, mut mt, mut eps) = (self.cfg.hidden_size as u32, m as u32, self.cfg.rms_eps);
        let mut p = kparams!(p_hid, p_del, p_nw, p_cur, h, mt, eps);
        self.launch(
            self.funcs.res_add_next_norm_m,
            [mt, 1, 1],
            [256, 1, 1],
            &mut p,
        )
    }

    fn launch_residual_add(&self, m: usize) -> CoreResult<()> {
        let (mut p_hid, mut p_del) = (self.scratch.hidden, self.scratch.block_out);
        let mut count = (m * self.cfg.hidden_size) as u32;
        let mut p = kparams!(p_hid, p_del, count);
        self.launch(
            self.funcs.residual_add_m,
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            &mut p,
        )
    }

    fn launch_deltanet(&self, dn: &DevQ35DeltaNet, conv_step: usize, m: usize) -> CoreResult<()> {
        let (c, s, f) = (&self.cfg, &self.scratch, &self.funcs);
        let k_tot = c.deltanet_num_k_heads * c.deltanet_k_dim;
        let v_tot = c.deltanet_num_v_heads * c.deltanet_v_dim;
        let conv_ch = 2 * k_tot + v_tot;

        self.launch_mat(s.cur, dn.qkv, s.dn_qkv, m)?;
        if let Some(gate) = dn.gate {
            self.launch_mat(s.cur, gate, s.dn_z, m)?;
        }
        self.launch_mat(s.cur, dn.beta_alpha, s.dn_ba, m)?;

        let (mut pin, mut pcw, mut pch, mut pco) =
            (s.dn_qkv, dn.conv1d, dn.conv_hist, s.dn_qkv_conv);
        let (mut ch, mut ins, mut ks) =
            (conv_ch as u32, dn.qkv.rows, c.deltanet_conv_kernel as u32);
        let (mut hs, mut si, mut mt) = (ks.saturating_sub(1), conv_step as u32, m as u32);
        let mut cp = kparams!(pin, pcw, pch, pco, ch, ins, ks, hs, si, mt);
        self.launch(
            f.conv1d_silu_m,
            [ch.div_ceil(256), 1, 1],
            [256, 1, 1],
            &mut cp,
        )?;

        let (mut pz, mut zs, mut zo) = if dn.gate.is_some() {
            (s.dn_z, v_tot as u32, 0_u32)
        } else {
            (s.dn_qkv, dn.qkv.rows, conv_ch as u32)
        };
        let (mut pq, mut pb, mut psa, mut pdb) = (s.dn_qkv_conv, s.dn_ba, dn.ssm_a, dn.dt_bias);
        let (mut psn, mut pst, mut pdo) = (dn.ssm_norm, dn.state, s.dn_out);
        let (mut nkh, mut nvh) = (c.deltanet_num_k_heads as u32, c.deltanet_num_v_heads as u32);
        let (mut kd, mut vd) = (c.deltanet_k_dim as u32, c.deltanet_v_dim as u32);
        let mut fl = u32::from(c.deltanet_silu_gate) | (u32::from(c.deltanet_grouped_k_heads) << 1);
        let mut eps = c.rms_eps;
        let tg = if (kd == 128 && vd == 128) || kd > 128 || vd > 128 {
            256
        } else {
            128
        };
        let mut dp = kparams!(
            pq, pz, pb, psa, pdb, psn, pst, pdo, nkh, nvh, kd, vd, zs, zo, fl, mt, eps
        );
        self.launch(f.deltanet_fused_m, [nvh, 1, 1], [tg, 1, 1], &mut dp)?;
        self.launch_mat(s.dn_out, dn.ssm_out, s.block_out, m)
    }

    fn launch_full_attn(&self, fa: &DevQ35FullAttn, pos0: usize, m: usize) -> CoreResult<()> {
        let (c, s, f) = (&self.cfg, &self.scratch, &self.funcs);
        self.launch_mat(s.cur, fa.wq, s.gqa_q_full, m)?;
        self.launch_mat(s.cur, fa.wk, s.gqa_k_cur, m)?;
        self.launch_mat(s.cur, fa.wv, s.gqa_v_cur, m)?;

        let (mut pqf, mut pkc, mut pvc) = (s.gqa_q_full, s.gqa_k_cur, s.gqa_v_cur);
        let (mut pqn, mut pkn) = (fa.q_norm, fa.k_norm);
        let (mut pqr, mut pqg, mut pk, mut pv) =
            (s.gqa_q_rot, s.gqa_q_gate, fa.k_cache, fa.v_cache);
        let (mut nqh, mut nkvh) = (c.full_attn_heads as u32, c.full_attn_kv_heads as u32);
        let (mut hd, mut rd) = (c.full_attn_head_dim as u32, c.partial_rotary_dim as u32);
        let (mut p0, mut kvc, mut fqg) =
            (pos0 as u32, self.kv_cap as u32, u32::from(fa.fused_q_gate));
        let (mut neox, mut mt, mut eps, mut th) =
            (u32::from(c.rope_neox), m as u32, c.rms_eps, c.rope_theta);
        let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256) as u32;
        let mut qkp = kparams!(
            pqf, pkc, pvc, pqn, pkn, pqr, pqg, pk, pv, nqh, nkvh, hd, rd, p0, kvc, fqg, neox, mt,
            eps, th
        );
        self.launch(
            f.gqa_qknorm_rope_kv_m,
            [nqh + nkvh, mt, 1],
            [qk_tg, 1, 1],
            &mut qkp,
        )?;

        let mut pctx = s.gqa_ctx;
        if m == 1 && pos0 >= 256 {
            let (mut psm, mut psl, mut pso) = (s.gqa_split_m, s.gqa_split_l, s.gqa_split_o);
            let mut s1 = kparams!(pqr, pk, pv, psm, psl, pso, nqh, nkvh, hd, p0, kvc);
            let g1 = [nqh, CUDA_QWEN35_SPLITKV_SPLITS as u32, 1];
            self.launch(f.gqa_splitkv_s1, g1, [128, 1, 1], &mut s1)?;
            let mut s2 = kparams!(psm, psl, pso, pqg, pctx, nqh, hd, fqg);
            self.launch(f.gqa_splitkv_reduce, [nqh, 1, 1], [128, 1, 1], &mut s2)?;
        } else {
            let mut ap = kparams!(pqr, pqg, pk, pv, pctx, nqh, nkvh, hd, p0, kvc, fqg, mt);
            self.launch(f.gqa_attn_m, [nqh, mt, 1], [128, 1, 1], &mut ap)?;
        }
        self.launch_mat(s.gqa_ctx, fa.wo, s.block_out, m)
    }

    fn launch_dense_ffn(&self, ffn: &DevQ35DenseFfn, m: usize) -> CoreResult<()> {
        let (c, s, f) = (&self.cfg, &self.scratch, &self.funcs);
        if m == 1 {
            let (mut px, mut pg, mut pu, mut po) =
                (s.cur, ffn.gate.d_ptr, ffn.up.d_ptr, s.ffn_hidden);
            let (mut gt, mut gb, mut gr) = (
                ffn.gate.ggml_type,
                ffn.gate.blocks_per_row,
                ffn.gate.row_bytes,
            );
            let (mut ut, mut ub, mut ur) =
                (ffn.up.ggml_type, ffn.up.blocks_per_row, ffn.up.row_bytes);
            let (mut ind, mut fd) = (c.hidden_size as u32, c.ffn_dim as u32);
            let mut p = kparams!(px, pg, pu, po, gt, gb, gr, ut, ub, ur, ind, fd);
            self.launch(
                f.ffn_gate_up_swiglu,
                [fd.div_ceil(2), 1, 1],
                [32, 2, 1],
                &mut p,
            )?;
        } else {
            self.launch_mat(s.cur, ffn.gate, s.ffn_gate, m)?;
            self.launch_mat(s.cur, ffn.up, s.ffn_up, m)?;
            let (mut pg, mut pu, mut po, mut cnt) =
                (s.ffn_gate, s.ffn_up, s.ffn_hidden, (m * c.ffn_dim) as u32);
            let mut p = kparams!(pg, pu, po, cnt);
            self.launch(
                f.swiglu_mul_m,
                [cnt.div_ceil(256), 1, 1],
                [256, 1, 1],
                &mut p,
            )?;
        }
        self.launch_mat(s.ffn_hidden, ffn.down, s.block_out, m)
    }

    fn forward_chunk(
        &mut self,
        pos0: usize,
        m: usize,
        prefill_only: bool,
        run_argmax: bool,
    ) -> CoreResult<()> {
        let conv_step_start = self.conv_step;
        let num_layers = self.layers.len();
        self.launch_rmsnorm(
            self.scratch.hidden,
            self.layers[0].attn_norm,
            self.scratch.cur,
            m,
        )?;

        for idx in 0..num_layers {
            let layer = &self.layers[idx];
            match &layer.attn {
                DevQ35Attn::DeltaNet(dn) => self.launch_deltanet(dn, conv_step_start, m)?,
                DevQ35Attn::FullAttn(fa) => self.launch_full_attn(fa, pos0, m)?,
            }
            self.launch_res_add_next_norm(layer.ffn_norm, m)?;
            self.launch_dense_ffn(&layer.ffn, m)?;

            if idx + 1 < num_layers {
                self.launch_res_add_next_norm(self.layers[idx + 1].attn_norm, m)?;
            } else if !prefill_only {
                self.launch_res_add_next_norm(self.output_norm, m)?;
            } else {
                self.launch_residual_add(m)?;
            }
        }

        self.conv_step = conv_step_start.saturating_add(m);
        self.kv_high_water_pos = self.kv_high_water_pos.max(pos0.saturating_add(m));

        if !prefill_only {
            let last_off = ((m.saturating_sub(1)) * self.cfg.hidden_size * 4) as u64;
            self.launch_mat(
                self.scratch.cur + last_off,
                self.output_weight,
                self.scratch.logits,
                1,
            )?;
            if run_argmax {
                let (mut p_log, mut p_s1v, mut p_s1i) = (
                    self.scratch.logits,
                    self.scratch.argmax_s1_vals,
                    self.scratch.argmax_s1_idxs,
                );
                let mut vc = self.cfg.vocab_size as u32;
                let mut s1p = kparams!(p_log, p_s1v, p_s1i, vc);
                self.launch(self.funcs.argmax_stage1, [256, 1, 1], [256, 1, 1], &mut s1p)?;
                let mut p_out = self.scratch.argmax_out;
                let mut s2p = kparams!(p_s1v, p_s1i, p_out);
                self.launch(self.funcs.argmax_stage2, [1, 1, 1], [256, 1, 1], &mut s2p)?;
            }
        }
        Ok(())
    }

    fn prepare_single_token(&mut self, token_embd: &[f32], pos: usize) -> CoreResult<()> {
        if token_embd.len() != self.cfg.hidden_size {
            return Err(CoreError::InvalidLayout("Qwen3.5 CUDA token_embd mismatch"));
        }
        let needed = pos
            .checked_add(1)
            .ok_or(CoreError::InvalidLayout("step position overflow"))?;
        self.ensure_kv_capacity(needed)?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.host_emb_staging.clear();
        for &v in token_embd {
            self.host_emb_staging.extend_from_slice(&v.to_le_bytes());
        }
        self.driver
            .memcpy_htod_async(self.scratch.hidden, &self.host_emb_staging, self.stream)
    }

    /// Batched prefill updating DeltaNet states and FullAttn KV caches without running LM head.
    pub fn prefill_tokens(&mut self, token_embds: &[&[f32]], start_pos: usize) -> CoreResult<()> {
        if token_embds.is_empty() {
            return Ok(());
        }
        let end_pos = start_pos
            .checked_add(token_embds.len())
            .ok_or(CoreError::InvalidLayout("prefill position overflow"))?;
        self.ensure_kv_capacity(end_pos)?;
        self.driver.set_current_context(self.primary_ctx)?;

        let hidden = self.cfg.hidden_size;
        let mut offset = 0_usize;
        while offset < token_embds.len() {
            let chunk = (token_embds.len() - offset).min(CUDA_QWEN35_PREFILL_CHUNK);
            self.host_emb_staging.clear();
            self.host_emb_staging.reserve(chunk * hidden * 4);
            for &emb in &token_embds[offset..offset + chunk] {
                if emb.len() != hidden {
                    return Err(CoreError::InvalidLayout("Qwen3.5 CUDA token_embd mismatch"));
                }
                for &v in emb {
                    self.host_emb_staging.extend_from_slice(&v.to_le_bytes());
                }
            }
            self.driver.memcpy_htod_async(
                self.scratch.hidden,
                &self.host_emb_staging,
                self.stream,
            )?;
            self.forward_chunk(start_pos + offset, chunk, true, false)?;
            offset += chunk;
        }
        self.driver.synchronize_stream(self.stream)
    }

    pub fn step_token_prefill_only(&mut self, token_embd: &[f32], pos: usize) -> CoreResult<()> {
        self.prefill_tokens(&[token_embd], pos)
    }

    /// Runs a single decode token through all layers + LM head + 2-stage GPU argmax.
    pub fn step_token_argmax(&mut self, token_embd: &[f32], pos: usize) -> CoreResult<u32> {
        self.prepare_single_token(token_embd, pos)?;
        self.forward_chunk(pos, 1, false, true)?;
        let mut out_bytes = [0_u8; 4];
        self.driver
            .memcpy_dtoh_async(&mut out_bytes, self.scratch.argmax_out, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Runs a single decode token through all layers + LM head and returns FP32 logits.
    pub fn step_token_logits(&mut self, token_embd: &[f32], pos: usize) -> CoreResult<Vec<f32>> {
        self.prepare_single_token(token_embd, pos)?;
        self.forward_chunk(pos, 1, false, false)?;
        let mut raw = vec![0_u8; self.cfg.vocab_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut raw, self.scratch.logits, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        let mut logits = Vec::with_capacity(self.cfg.vocab_size);
        for c in raw.chunks_exact(4) {
            logits.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(logits)
    }

    /// Captures a VRAM-to-VRAM (`cuMemcpyDtoDAsync`) prefix snapshot tagged with `domain_id`.
    pub fn capture_prefix_snapshot(
        &self,
        prefix_len: usize,
        domain_id: u64,
    ) -> CoreResult<CudaQwen35PrefixSnapshot> {
        if prefix_len == 0 || prefix_len > self.kv_cap {
            return Err(CoreError::InvalidLayout(
                "invalid prefix_len for Qwen3.5 CUDA snapshot capture",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver.synchronize_stream(self.stream)?;

        let (mut dn_n, mut fa_n, mut dn_sb, mut dn_cb) = (0_usize, 0_usize, 0_usize, 0_usize);
        for layer in &self.layers {
            match &layer.attn {
                DevQ35Attn::DeltaNet(dn) => {
                    dn_n += 1;
                    dn_sb = dn.state_bytes;
                    dn_cb = dn.conv_hist_bytes;
                }
                DevQ35Attn::FullAttn(_) => fa_n += 1,
            }
        }
        let hd = self.cfg.full_attn_head_dim;
        let head_pfx = prefix_len.saturating_mul(hd).saturating_mul(2);
        let fa_pfx = self.cfg.full_attn_kv_heads.saturating_mul(head_pfx);
        let kv_stride = (self.kv_cap.saturating_mul(hd).saturating_mul(2)) as u64;

        let mut snap = CudaQwen35PrefixSnapshot {
            prefix_len,
            conv_step: self.conv_step as u32,
            domain_id,
            driver: Some(Arc::clone(&self.driver)),
            primary_ctx: self.primary_ctx,
            layer_count: self.layers.len(),
            dn_layer_count: dn_n,
            fa_layer_count: fa_n,
            dn_state_bytes: dn_sb,
            dn_conv_hist_bytes: dn_cb,
            fa_kv_prefix_bytes: fa_pfx,
            dn_states_ptr: 0,
            dn_conv_hists_ptr: 0,
            fa_k_prefixes_ptr: 0,
            fa_v_prefixes_ptr: 0,
            zeroized: false,
        };
        if dn_n * dn_sb > 0 {
            snap.dn_states_ptr = self.driver.alloc_device_bytes(dn_n * dn_sb)?;
        }
        if dn_n * dn_cb > 0 {
            snap.dn_conv_hists_ptr = self.driver.alloc_device_bytes(dn_n * dn_cb)?;
        }
        if fa_n * fa_pfx > 0 {
            snap.fa_k_prefixes_ptr = self.driver.alloc_device_bytes(fa_n * fa_pfx)?;
            snap.fa_v_prefixes_ptr = self.driver.alloc_device_bytes(fa_n * fa_pfx)?;
        }

        let (d, st) = (&self.driver, self.stream);
        let (mut di, mut fi) = (0_usize, 0_usize);
        for layer in &self.layers {
            match &layer.attn {
                DevQ35Attn::DeltaNet(dn) => {
                    if dn_sb > 0 {
                        d.memcpy_dtod_async(
                            snap.dn_states_ptr + (di * dn_sb) as u64,
                            dn.state,
                            dn_sb,
                            st,
                        )?;
                    }
                    if dn_cb > 0 {
                        d.memcpy_dtod_async(
                            snap.dn_conv_hists_ptr + (di * dn_cb) as u64,
                            dn.conv_hist,
                            dn_cb,
                            st,
                        )?;
                    }
                    di += 1;
                }
                DevQ35Attn::FullAttn(fa) => {
                    let base = (fi * fa_pfx) as u64;
                    let (dk, dv) = (snap.fa_k_prefixes_ptr + base, snap.fa_v_prefixes_ptr + base);
                    self.copy_kv_heads_async(
                        dk,
                        dv,
                        head_pfx as u64,
                        fa.k_cache,
                        fa.v_cache,
                        kv_stride,
                        head_pfx,
                    )?;
                    fi += 1;
                }
            }
        }
        d.synchronize_stream(st)?;
        Ok(snap)
    }

    /// Restores a VRAM-to-VRAM prefix snapshot under `domain_id` and returns `snap.prefix_len`.
    pub fn restore_prefix_snapshot(
        &mut self,
        snap: &CudaQwen35PrefixSnapshot,
        domain_id: u64,
    ) -> CoreResult<usize> {
        snap.validate_domain_and_active(domain_id)?;
        if snap.layer_count != self.layers.len() || snap.prefix_len == 0 {
            return Err(CoreError::InvalidLayout(
                "Qwen3.5 CUDA snapshot layer/length mismatch",
            ));
        }
        self.ensure_kv_capacity(snap.prefix_len)?;
        self.driver.set_current_context(self.primary_ctx)?;

        let hd = self.cfg.full_attn_head_dim;
        let head_pfx = snap.prefix_len.saturating_mul(hd).saturating_mul(2);
        let kv_stride = (self.kv_cap.saturating_mul(hd).saturating_mul(2)) as u64;
        if snap.fa_layer_count > 0
            && snap.fa_kv_prefix_bytes != self.cfg.full_attn_kv_heads.saturating_mul(head_pfx)
        {
            return Err(CoreError::InvalidLayout(
                "Qwen3.5 CUDA snapshot KV mismatch",
            ));
        }

        let (d, st) = (&self.driver, self.stream);
        let (mut di, mut fi) = (0_usize, 0_usize);
        for layer in &self.layers {
            match &layer.attn {
                DevQ35Attn::DeltaNet(dn) => {
                    if dn.state_bytes != snap.dn_state_bytes
                        || dn.conv_hist_bytes != snap.dn_conv_hist_bytes
                    {
                        return Err(CoreError::InvalidLayout(
                            "Qwen3.5 CUDA snapshot DeltaNet mismatch",
                        ));
                    }
                    if dn.state_bytes > 0 {
                        let s = snap.dn_states_ptr + (di * snap.dn_state_bytes) as u64;
                        d.memcpy_dtod_async(dn.state, s, dn.state_bytes, st)?;
                    }
                    if dn.conv_hist_bytes > 0 {
                        let s = snap.dn_conv_hists_ptr + (di * snap.dn_conv_hist_bytes) as u64;
                        d.memcpy_dtod_async(dn.conv_hist, s, dn.conv_hist_bytes, st)?;
                    }
                    di += 1;
                }
                DevQ35Attn::FullAttn(fa) => {
                    let base = (fi * snap.fa_kv_prefix_bytes) as u64;
                    let (sk, sv) = (snap.fa_k_prefixes_ptr + base, snap.fa_v_prefixes_ptr + base);
                    self.copy_kv_heads_async(
                        fa.k_cache,
                        fa.v_cache,
                        kv_stride,
                        sk,
                        sv,
                        head_pfx as u64,
                        head_pfx,
                    )?;
                    fi += 1;
                }
            }
        }
        self.conv_step = snap.conv_step as usize;
        self.kv_high_water_pos = self.kv_high_water_pos.max(snap.prefix_len);
        d.synchronize_stream(st)?;
        Ok(snap.prefix_len)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn zero_mat(ggml_type: u32, rows: usize, cols: usize) -> CudaQwen35MatrixUpload {
        let (be, bb) = qwen35_cuda_block_layout(ggml_type).unwrap();
        CudaQwen35MatrixUpload {
            ggml_type,
            rows,
            cols,
            raw_bytes: vec![0_u8; (cols / be) * bb * rows],
        }
    }

    fn minimal_upload(fused_qkv: bool, fused_qg: bool) -> CudaQwen35ModelUpload {
        let (h, ffn, v) = (256, 512, 128);
        let (nkh, nvh, kd, vd, ck) = (2, 4, 64, 64, 4);
        let (conv_ch, v_tot) = (2 * nkh * kd + nvh * vd, nvh * vd);
        let (nqh, nkvh, hd) = (4, 2, 64);
        let (q_tot, kv_tot) = (nqh * hd, nkvh * hd);
        let dn = CudaQwen35LayerUpload {
            attn_norm: vec![1.0; h],
            attn: CudaQwen35AttnUpload::DeltaNet(CudaQwen35DeltaNetUpload {
                qkv: zero_mat(12, if fused_qkv { conv_ch + v_tot } else { conv_ch }, h),
                gate: if fused_qkv {
                    None
                } else {
                    Some(zero_mat(12, v_tot, h))
                },
                beta_alpha: zero_mat(8, 2 * nvh, h),
                conv1d: vec![0.0; conv_ch * ck],
                ssm_a: vec![-1.0; nvh],
                dt_bias: vec![0.0; nvh],
                ssm_norm: vec![1.0; vd],
                ssm_out: zero_mat(14, h, v_tot),
            }),
            ffn_norm: vec![1.0; h],
            ffn: CudaQwen35DenseFfnUpload {
                gate: zero_mat(12, ffn, h),
                up: zero_mat(13, ffn, h),
                down: zero_mat(14, h, ffn),
            },
        };
        let fa = CudaQwen35LayerUpload {
            attn_norm: vec![1.0; h],
            attn: CudaQwen35AttnUpload::FullAttn(CudaQwen35FullAttnUpload {
                wq: zero_mat(12, if fused_qg { 2 * q_tot } else { q_tot }, h),
                wk: zero_mat(8, kv_tot, h),
                wv: zero_mat(2, kv_tot, h),
                wo: zero_mat(1, h, q_tot),
                q_norm: vec![1.0; hd],
                k_norm: vec![1.0; hd],
            }),
            ffn_norm: vec![1.0; h],
            ffn: CudaQwen35DenseFfnUpload {
                gate: zero_mat(0, ffn, h),
                up: zero_mat(1, ffn, h),
                down: zero_mat(8, h, ffn),
            },
        };
        CudaQwen35ModelUpload {
            config: CudaQwen35Config {
                num_layers: 2,
                hidden_size: h,
                ffn_dim: ffn,
                vocab_size: v,
                max_seq_len: 1_048_576,
                rms_eps: 1e-6,
                rope_theta: 10_000_000.0,
                partial_rotary_dim: 32,
                rope_neox: true,
                full_attn_heads: nqh,
                full_attn_kv_heads: nkvh,
                full_attn_head_dim: hd,
                deltanet_num_k_heads: nkh,
                deltanet_num_v_heads: nvh,
                deltanet_k_dim: kd,
                deltanet_v_dim: vd,
                deltanet_conv_kernel: ck,
                deltanet_silu_gate: true,
                deltanet_grouped_k_heads: false,
            },
            layers: vec![dn, fa],
            output_norm: vec![1.0; h],
            output_weight: zero_mat(14, v, h),
        }
    }

    #[test]
    fn block_layout_matches_ggml_spec() {
        for (ty, exp) in [
            (0, Some((1, 4))),
            (1, Some((1, 2))),
            (2, Some((32, 18))),
            (8, Some((32, 34))),
            (10, Some((256, 84))),
            (11, Some((256, 110))),
            (12, Some((256, 144))),
            (13, Some((256, 176))),
            (14, Some((256, 210))),
            (23, Some((256, 136))),
            (30, Some((1, 2))),
            (99, None),
        ] {
            assert_eq!(qwen35_cuda_block_layout(ty), exp);
        }
    }

    #[test]
    fn upload_validation_and_kv_growth_work_to_1m() {
        assert!(validate_cuda_qwen35_upload(&minimal_upload(false, true)).is_ok());
        assert!(validate_cuda_qwen35_upload(&minimal_upload(true, false)).is_ok());
        let mut bad = minimal_upload(false, true);
        bad.config.partial_rotary_dim = 33;
        assert!(validate_cuda_qwen35_upload(&bad).is_err());
        let mut bad_bytes = minimal_upload(false, true);
        bad_bytes.output_weight.raw_bytes.pop();
        assert!(validate_cuda_qwen35_upload(&bad_bytes).is_err());

        assert_eq!(
            next_growing_qwen35_cuda_kv_capacity(512, 513, 1_048_576).unwrap(),
            1024
        );
        assert_eq!(
            next_growing_qwen35_cuda_kv_capacity(512, 524_289, 1_048_576).unwrap(),
            1_048_576
        );
        assert!(next_growing_qwen35_cuda_kv_capacity(512, 1_048_577, 1_048_576).is_err());
    }

    #[test]
    fn prefix_snapshot_domain_guard_and_source_sanity() {
        let mut snap = CudaQwen35PrefixSnapshot {
            prefix_len: 128,
            conv_step: 128,
            domain_id: 42,
            driver: None,
            primary_ctx: 0,
            layer_count: 32,
            dn_layer_count: 24,
            fa_layer_count: 8,
            dn_state_bytes: 65_536,
            dn_conv_hist_bytes: 12_288,
            fa_kv_prefix_bytes: 262_144,
            dn_states_ptr: 0,
            dn_conv_hists_ptr: 0,
            fa_k_prefixes_ptr: 0,
            fa_v_prefixes_ptr: 0,
            zeroized: false,
        };
        assert_eq!(snap.layer_count(), 32);
        assert_eq!(
            snap.approx_bytes(),
            24 * (65_536 + 12_288) + 8 * 2 * 262_144
        );
        assert!(snap.validate_domain_and_active(42).is_ok());
        assert!(snap.validate_domain_and_active(99).is_err());
        snap.zeroize_now();
        assert!(snap.validate_domain_and_active(42).is_err());

        assert!(CUDA_QWEN35_DENSE_SOURCE.is_ascii());
        assert!(!CUDA_QWEN35_DENSE_SOURCE.contains("#include"));
        for sym in [
            "tv_q35c_gemv",
            "tv_q35c_gemm_m",
            "tv_q35c_ffn_gate_up_swiglu",
            "tv_q35c_rmsnorm_m_f32",
            "tv_q35c_res_add_next_norm_m_f32",
            "tv_q35c_residual_add_m_f32",
            "tv_q35c_swiglu_mul_m_f32",
            "tv_q35c_conv1d_silu_m_tok",
            "tv_q35c_deltanet_fused_m_tok",
            "tv_q35c_gqa_qknorm_rope_kv_m_tok",
            "tv_q35c_gqa_attn_m_tok",
            "tv_q35c_gqa_splitkv_s1",
            "tv_q35c_gqa_splitkv_reduce",
            "tv_q35c_argmax_stage1",
            "tv_q35c_argmax_stage2",
        ] {
            assert!(CUDA_QWEN35_DENSE_SOURCE.contains(sym), "missing {sym}");
        }
    }
}
