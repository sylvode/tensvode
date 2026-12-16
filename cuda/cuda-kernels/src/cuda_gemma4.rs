//! Native NVIDIA CUDA GPU-resident execution session for dense GQA GGUF models
//! (`Gemma 4 E2B/E4B`, `Gemma 3 / TranslateGemma`, `Qwen3-4B/8B`, `HY-MT1.5-1.8B/7B`).
//!
//! Compiles header-free CUDA C++ kernels at runtime via dynamic `libnvrtc.so` (or `nvcc --ptx`)
//! over zero-SDK `DynamicCudaDriver` (`SM70` Volta through `SM121` Blackwell), executes direct
//! quantized GGML weights (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) without FP32
//! weight inflation, supports SWA ring-buffer + Global dynamic-growth 1M KV caches, PLE,
//! Split-KV long-context attention, 2-stage GPU argmax, and fast VRAM `cuMemcpyDtoD` prefix
//! snapshots.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_gemma4_src::{
    CUDA_GEMMA4_KERNEL_NAMES, CUDA_GEMMA4_RESIDENT_SOURCE, FN_ARGMAX1, FN_ARGMAX2, FN_ATTN_DECODE,
    FN_EMBED, FN_FFN_ACT_GEMV, FN_FFN_ACT_MUL, FN_GEGLU_MUL_PLE, FN_GEMM_M, FN_GEMV,
    FN_PLE_NORM_ADD, FN_QKV_ROPE_KV, FN_RES_ADD_SCALE, FN_RMSNORM, FN_SOFTCAP, FN_SPLITKV_RED,
    FN_SPLITKV_S1,
};
use crate::cuda_resident_1m::{
    compute_cuda_yarn_inv_freqs_f32, initial_cuda_kv_capacity_for_1m, next_growing_cuda_kv_capacity,
};

/// Maximum prompt tokens processed in one CUDA prefill launch (`<= 128` for fast cancellation).
pub const CUDA_GEMMA4_MAX_PREFILL_BATCH: usize = 128;

const TARGET_INIT_GLOBAL_KV_BYTES: usize = 64 * 1024 * 1024;
const SPLITKV_THRESHOLD: usize = 256;
const SPLITKV_MAX_SPLITS: usize = 64;

macro_rules! launch {
    (@step $s:expr, $f:expr, $g:expr, $b:expr, [$($p:expr),*] ;) => {
        $s.launch_raw($f, $g, $b, &mut [$($p),*])
    };
    (@step $s:expr, $f:expr, $g:expr, $b:expr, [$($p:expr),*] ; $v:expr $(, $r:expr)*) => {{
        let mut a = $v;
        launch!(@step $s, $f, $g, $b, [$($p,)* (&raw mut a).cast::<c_void>()] ; $($r),*)
    }};
    ($s:expr, $f:expr, $g:expr, $b:expr ; $($v:expr),+ $(,)?) => {
        launch!(@step $s, $f, $g, $b, [] ; $($v),+)
    };
}

fn check_layout(cond: bool, msg: &'static str) -> CoreResult<()> {
    if cond {
        Ok(())
    } else {
        Err(CoreError::InvalidLayout(msg))
    }
}

fn kv_bytes_checked(n_kvh: usize, cap: usize, hd: usize) -> CoreResult<usize> {
    n_kvh
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(hd))
        .and_then(|v| v.checked_mul(2))
        .ok_or(CoreError::InvalidLayout("CudaGemma4 KV byte overflow"))
}

/// Supported GGML quantization / dense storage kinds for `CudaResidentGemma4Session`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaGemma4QuantKind {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 3,
    Q4K = 4,
    Q5K = 5,
    Q6K = 6,
}

impl CudaGemma4QuantKind {
    #[must_use]
    pub const fn from_ggml_type(ggml_type: u32) -> Option<Self> {
        match ggml_type {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            _ => None,
        }
    }

    #[must_use]
    pub const fn ggml_type(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
        }
    }

    #[must_use]
    pub const fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    #[must_use]
    pub const fn block_elems(self) -> usize {
        self.block_layout().0
    }

    #[must_use]
    pub const fn block_bytes(self) -> usize {
        self.block_layout().1
    }

    #[must_use]
    pub const fn blocks_per_row(self, in_dim: usize) -> usize {
        in_dim.div_ceil(self.block_elems())
    }

    #[must_use]
    pub fn row_bytes(self, in_dim: usize) -> Option<usize> {
        let (be, bb) = self.block_layout();
        if be > 1 && in_dim % be != 0 {
            return None;
        }
        self.blocks_per_row(in_dim).checked_mul(bb)
    }

    #[must_use]
    pub fn expected_bytes(self, in_dim: usize, out_dim: usize) -> Option<usize> {
        self.row_bytes(in_dim)?.checked_mul(out_dim)
    }
}

/// Architecture-specific math toggles allowing `CudaResidentGemma4Session` to execute
/// Gemma 4, Gemma 3 / TranslateGemma, Qwen 3, and HunYuanDenseV1 / HY-MT1.5 with exact parity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaGemma4ArchParams {
    pub embed_scale: f32,
    pub attn_scale: f32,
    pub use_v_norm: bool,
    pub qk_norm_after_rope: bool,
    pub use_post_norms: bool,
    pub use_swiglu: bool,
    pub rope_scaling_factor_global: f32,
}

impl Default for CudaGemma4ArchParams {
    fn default() -> Self {
        Self::gemma4()
    }
}

impl CudaGemma4ArchParams {
    #[must_use]
    pub const fn gemma4() -> Self {
        Self {
            embed_scale: 0.0,
            attn_scale: 1.0,
            use_v_norm: true,
            qk_norm_after_rope: false,
            use_post_norms: true,
            use_swiglu: false,
            rope_scaling_factor_global: 1.0,
        }
    }

    #[must_use]
    pub fn gemma3(query_pre_attn_scalar: f32, rope_scaling_factor_global: f32) -> Self {
        let q = query_pre_attn_scalar;
        let attn_scale = if q.is_finite() && q > 0.0 {
            1.0 / q.sqrt()
        } else {
            1.0 / 16.0
        };
        let rf = rope_scaling_factor_global;
        let rf = if rf.is_finite() && rf > 0.0 { rf } else { 1.0 };
        Self {
            attn_scale,
            use_v_norm: false,
            rope_scaling_factor_global: rf,
            ..Self::gemma4()
        }
    }

    #[must_use]
    pub fn qwen3(head_dim: usize) -> Self {
        let s = if head_dim > 0 {
            1.0 / (head_dim as f32).sqrt()
        } else {
            1.0
        };
        Self {
            embed_scale: 1.0,
            attn_scale: s,
            use_v_norm: false,
            use_post_norms: false,
            use_swiglu: true,
            ..Self::gemma4()
        }
    }

    #[must_use]
    pub fn hunyuan_dense(head_dim: usize) -> Self {
        Self {
            qk_norm_after_rope: true,
            ..Self::qwen3(head_dim)
        }
    }

    #[must_use]
    pub fn effective_embed_scale(self, hidden_dim: usize) -> f32 {
        let s = self.embed_scale;
        if s > 0.0 && s.is_finite() {
            s
        } else {
            (hidden_dim as f32).sqrt()
        }
    }

    #[must_use]
    pub const fn qkv_rope_flags(self) -> u32 {
        (self.use_v_norm as u32) | ((self.qk_norm_after_rope as u32) << 1)
    }
}

/// Compact 2D quantized weight matrix uploaded directly in its GGML wire bytes (`[out_dim, in_dim]`).
#[derive(Clone, Debug)]
pub struct CudaGemma4QuantMatrixUpload {
    pub in_dim: usize,
    pub out_dim: usize,
    pub kind: CudaGemma4QuantKind,
    pub raw_bytes: Vec<u8>,
}

/// Model configuration for `CudaResidentGemma4Session`.
#[derive(Clone, Debug)]
pub struct CudaGemma4Config {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_layers: usize,
    pub n_layer_kv: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim_swa: usize,
    pub head_dim_global: usize,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    pub kv_source: Vec<usize>,
    pub ple_dim: usize,
    pub rms_eps: f32,
    pub rope_freq_base_swa: f32,
    pub rope_freq_base_global: f32,
    pub final_logit_softcapping: f32,
    pub max_seq_len: usize,
    pub rope_freqs_global: Option<Vec<f32>>,
    pub arch_params: CudaGemma4ArchParams,
}

/// Per-layer quantized weight upload for `CudaResidentGemma4Session`.
#[derive(Clone, Debug)]
pub struct CudaGemma4LayerUpload {
    pub attn_norm: Vec<f32>,
    pub wq: CudaGemma4QuantMatrixUpload,
    pub wk: Option<CudaGemma4QuantMatrixUpload>,
    pub wv: Option<CudaGemma4QuantMatrixUpload>,
    pub wo: CudaGemma4QuantMatrixUpload,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub post_attention_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: CudaGemma4QuantMatrixUpload,
    pub ffn_up: CudaGemma4QuantMatrixUpload,
    pub ffn_down: CudaGemma4QuantMatrixUpload,
    pub post_ffw_norm: Vec<f32>,
    pub inp_gate: Option<CudaGemma4QuantMatrixUpload>,
    pub proj: Option<CudaGemma4QuantMatrixUpload>,
    pub post_norm: Option<Vec<f32>>,
    pub layer_output_scale: f32,
}

/// Full dense GQA model upload payload consumed by `CudaResidentGemma4Session::new`.
#[derive(Clone, Debug)]
pub struct CudaGemma4ModelUpload {
    pub config: CudaGemma4Config,
    pub token_embd: CudaGemma4QuantMatrixUpload,
    pub output_head: Option<CudaGemma4QuantMatrixUpload>,
    pub output_norm: Vec<f32>,
    pub per_layer_model_proj: Option<CudaGemma4QuantMatrixUpload>,
    pub per_layer_proj_norm: Option<Vec<f32>>,
    pub layers: Vec<CudaGemma4LayerUpload>,
}

/// Computes tightened initial Global KV token capacity (`<= 64 MiB` target, min `512` tokens,
/// capped by `initial_cuda_kv_capacity_for_1m(max_seq_len)`), growing dynamically to 1M on demand.
#[must_use]
pub fn initial_gemma4_global_kv_cap(
    max_seq_len: usize,
    num_global_kv_layers: usize,
    num_kv_heads: usize,
    head_dim_global: usize,
) -> usize {
    let max_init_kv = initial_cuda_kv_capacity_for_1m(max_seq_len);
    let bytes_per_tok = num_global_kv_layers
        .saturating_mul(num_kv_heads)
        .saturating_mul(head_dim_global)
        .saturating_mul(4);
    match TARGET_INIT_GLOBAL_KV_BYTES.checked_div(bytes_per_tok) {
        Some(raw_cap) => {
            let pow2_cap = if raw_cap == 0 {
                512
            } else {
                1_usize << (usize::BITS - 1 - raw_cap.leading_zeros())
            };
            pow2_cap.clamp(512.min(max_init_kv), max_init_kv)
        }
        None => max_init_kv,
    }
}

/// Computes precomputed NEOX RoPE inverse frequencies for SWA or Global attention layers.
#[must_use]
pub fn compute_cuda_gemma4_inv_freqs_f32(
    head_dim: usize,
    rope_freq_base: f32,
    max_seq_len: usize,
    rope_freqs_divisors: Option<&[f32]>,
    allow_yarn_env: bool,
) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv = if allow_yarn_env {
        compute_cuda_yarn_inv_freqs_f32(head_dim, rope_freq_base, max_seq_len)
    } else {
        let (base, hd) = (f64::from(rope_freq_base), head_dim as f64);
        (0..half)
            .map(|i| (1.0_f64 / base.powf((2 * i) as f64 / hd)) as f32)
            .collect()
    };
    if let Some(divs) = rope_freqs_divisors {
        for (dst, &div) in inv.iter_mut().zip(divs.iter()) {
            if div.is_finite() && div > 0.0 {
                *dst = (f64::from(*dst) / f64::from(div)) as f32;
            }
        }
    }
    inv
}

fn validate_mat(m: &CudaGemma4QuantMatrixUpload, in_dim: usize, out_dim: usize) -> CoreResult<()> {
    check_layout(
        m.in_dim == in_dim && m.out_dim == out_dim,
        "CudaGemma4 matrix shape mismatch",
    )?;
    let exp = m
        .kind
        .expected_bytes(in_dim, out_dim)
        .ok_or(CoreError::InvalidLayout(
            "CudaGemma4 matrix alignment invalid",
        ))?;
    if m.raw_bytes.len() != exp {
        return Err(CoreError::ArtifactCorrupted(
            "CudaGemma4 matrix byte length mismatch",
        ));
    }
    Ok(())
}

fn val_opt(m: Option<&CudaGemma4QuantMatrixUpload>, i: usize, o: usize) -> CoreResult<()> {
    if let Some(mat) = m {
        validate_mat(mat, i, o)?;
    }
    Ok(())
}

fn val_req(
    m: Option<&CudaGemma4QuantMatrixUpload>,
    i: usize,
    o: usize,
    msg: &'static str,
) -> CoreResult<()> {
    validate_mat(m.ok_or(CoreError::ArtifactCorrupted(msg))?, i, o)
}

/// Validates structural invariants of a `CudaGemma4ModelUpload` before GPU VRAM allocation.
pub fn validate_cuda_gemma4_upload(upload: &CudaGemma4ModelUpload) -> CoreResult<()> {
    let c = &upload.config;
    let ok_hd = |hd: usize| hd > 0 && hd % 2 == 0 && hd <= 512;
    let (h, v, f, p) = (c.hidden_dim, c.vocab_size, c.ffn_dim, c.ple_dim);
    check_layout(
        v > 0
            && h > 0
            && f > 0
            && c.num_layers > 0
            && c.n_layer_kv > 0
            && c.n_layer_kv <= c.num_layers
            && c.max_seq_len > 0
            && c.num_q_heads > 0
            && c.num_kv_heads > 0
            && c.num_q_heads % c.num_kv_heads == 0,
        "CudaGemma4 config dimensions or GQA heads invalid",
    )?;
    check_layout(
        ok_hd(c.head_dim_swa) && ok_hd(c.head_dim_global),
        "CudaGemma4 head_dim invalid",
    )?;
    check_layout(
        c.is_swa.len() == c.num_layers
            && c.kv_source.len() == c.num_layers
            && upload.layers.len() == c.num_layers
            && (!c.is_swa.contains(&true) || c.sliding_window > 0),
        "CudaGemma4 layer metadata or sliding_window invalid",
    )?;
    validate_mat(&upload.token_embd, h, v)?;
    val_opt(upload.output_head.as_ref(), h, v)?;
    check_layout(
        upload.output_norm.len() == h,
        "CudaGemma4 output_norm mismatch",
    )?;
    if p > 0 {
        val_req(
            upload.per_layer_model_proj.as_ref(),
            h,
            c.num_layers * p,
            "missing ple proj",
        )?;
        check_layout(
            upload
                .per_layer_proj_norm
                .as_ref()
                .is_some_and(|n| n.len() == p),
            "CudaGemma4 per_layer_proj_norm mismatch",
        )?;
    }
    check_layout(
        c.rope_freqs_global
            .as_ref()
            .is_none_or(|rf| rf.len() == c.head_dim_global / 2),
        "CudaGemma4 rope_freqs_global mismatch",
    )?;
    let post = c.arch_params.use_post_norms;
    for (l, ly) in upload.layers.iter().enumerate() {
        let swa = c.is_swa[l];
        let hd = if swa {
            c.head_dim_swa
        } else {
            c.head_dim_global
        };
        let (qd, kvd, lf) = (c.num_q_heads * hd, c.num_kv_heads * hd, ly.ffn_gate.out_dim);
        check_layout(
            ly.attn_norm.len() == h
                && (!post || ly.post_attention_norm.len() == h)
                && ly.ffn_norm.len() == h
                && (!post || ly.post_ffw_norm.len() == h)
                && ly.attn_q_norm.len() == hd
                && lf > 0
                && lf <= f,
            "CudaGemma4 layer norm or ffn_dim mismatch",
        )?;
        for (m, i, o) in [
            (&ly.wq, h, qd),
            (&ly.wo, qd, h),
            (&ly.ffn_gate, h, lf),
            (&ly.ffn_up, h, lf),
            (&ly.ffn_down, lf, h),
        ] {
            validate_mat(m, i, o)?;
        }
        if l < c.n_layer_kv {
            val_req(ly.wk.as_ref(), h, kvd, "CudaGemma4 missing attn_k")?;
            val_opt(ly.wv.as_ref(), h, kvd)?;
            check_layout(
                ly.attn_k_norm.as_ref().is_some_and(|n| n.len() == hd),
                "attn_k_norm",
            )?;
        } else {
            let src = c.kv_source[l];
            check_layout(
                src < c.n_layer_kv && c.is_swa[src] == swa,
                "invalid kv_source",
            )?;
        }
        if p > 0 {
            val_req(ly.inp_gate.as_ref(), h, p, "missing PLE inp_gate")?;
            val_req(ly.proj.as_ref(), p, h, "missing PLE proj")?;
            check_layout(
                ly.post_norm.as_ref().is_some_and(|n| n.len() == h),
                "PLE post_norm",
            )?;
        }
    }
    Ok(())
}

struct CudaPrimaryCtxGuard {
    driver: Arc<DynamicCudaDriver>,
    ordinal: usize,
    raw_ctx: usize,
}

impl Drop for CudaPrimaryCtxGuard {
    fn drop(&mut self) {
        self.driver.release_primary_context(self.ordinal);
    }
}

/// Compact GPU-VRAM snapshot of a dense GQA prefix covering only the `n_layer_kv` KV layers,
/// transferred via fast device-to-device `cuMemcpyDtoDAsync_v2`.
pub struct CudaGemma4PrefixSnapshot {
    ctx: Option<Arc<CudaPrimaryCtxGuard>>,
    prefix_len: usize,
    domain_id: u64,
    swa_slots: usize,
    layout: [usize; 5],
    bufs: [u64; 4],
    bytes: [usize; 2],
    zeroized: bool,
}

unsafe impl Send for CudaGemma4PrefixSnapshot {}

impl core::fmt::Debug for CudaGemma4PrefixSnapshot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaGemma4PrefixSnapshot")
            .field("prefix_len", &self.prefix_len)
            .field("domain_id", &self.domain_id)
            .field("approx_bytes", &self.approx_bytes())
            .field("zeroized", &self.zeroized)
            .finish()
    }
}

impl CudaGemma4PrefixSnapshot {
    #[must_use]
    pub const fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    #[must_use]
    pub const fn domain_id(&self) -> u64 {
        self.domain_id
    }

    #[must_use]
    pub const fn approx_bytes(&self) -> usize {
        self.bytes[0]
            .saturating_mul(2)
            .saturating_add(self.bytes[1].saturating_mul(2))
    }

    #[must_use]
    pub const fn can_partial_restore(&self, target_len: usize, swa_kv_cap: usize) -> bool {
        !self.zeroized
            && target_len > 0
            && target_len <= self.prefix_len
            && (target_len == self.prefix_len || swa_kv_cap == 0 || self.prefix_len <= swa_kv_cap)
    }

    /// Zeroizes and frees all GPU VRAM allocations owned by this snapshot immediately.
    pub fn zeroize_now(&mut self) {
        if self.zeroized {
            return;
        }
        if let Some(ref ctx) = self.ctx {
            if ctx.driver.set_current_context(ctx.raw_ctx).is_ok() {
                let st = ctx.driver.create_stream().ok();
                let s = st.unwrap_or(0);
                for (i, ptr) in self.bufs.iter_mut().enumerate() {
                    let p = *ptr;
                    if p != 0 {
                        if self.bytes[i / 2] > 0 {
                            let _ = ctx.driver.memset_d8_async(p, 0, self.bytes[i / 2], s);
                        }
                        *ptr = 0;
                        let _ = ctx.driver.synchronize_stream(s);
                        let _ = ctx.driver.free_device_bytes(p);
                    }
                }
                if let Some(stream) = st {
                    ctx.driver.destroy_stream(stream);
                }
            }
        }
        self.zeroized = true;
    }
}

impl Drop for CudaGemma4PrefixSnapshot {
    fn drop(&mut self) {
        self.zeroize_now();
    }
}

fn f32_to_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_to_le(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[derive(Clone, Copy)]
struct DevG4Mat {
    d_ptr: u64,
    ggml_type: u32,
    in_dim: u32,
    out_dim: u32,
    blocks_per_row: u32,
    row_bytes: u32,
}

struct DevG4Kv {
    k: u64,
    v: u64,
    is_swa: bool,
    head_dim: usize,
    kv_bytes: usize,
}

struct DevG4Layer {
    is_swa: bool,
    head_dim: usize,
    kv_source: usize,
    norms: [u64; 4],   // [attn, post_attn, ffn, post_ffw]
    qk_norm: [u64; 2], // [q, k]
    wq: DevG4Mat,
    wk: Option<DevG4Mat>,
    wv: Option<DevG4Mat>,
    wo: DevG4Mat,
    ffn: [DevG4Mat; 3],                     // [gate, up, down]
    ple: Option<(DevG4Mat, DevG4Mat, u64)>, // (inp_gate, proj, post_norm)
    layer_output_scale: f32,
}

struct G4CudaScratch {
    token_ids: u64,
    act: [u64; 3], // [h, x_norm, branch]
    qkv: [u64; 5], // [q_cur, k_cur, v_cur, q_rot, attn_ctx]
    ffn: [u64; 2], // [ffn_mid, ffn_up_tmp]
    ple: [u64; 4], // [ple_proj, ple_tok, inp_ple, ple_gate]
    split: [u64; 3],
    logits: u64,
    argmax: [u64; 3],
}

struct DeviceModelState {
    token_embd: DevG4Mat,
    output_head: Option<DevG4Mat>,
    output_norm: u64,
    per_layer_model_proj: Option<DevG4Mat>,
    per_layer_proj_norm: Option<u64>,
    inv_freqs: [u64; 2], // [swa, global]
    layers: Vec<DevG4Layer>,
    scratch: G4CudaScratch,
    kv_cap: [usize; 2], // [swa, global]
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

    fn alloc_zero(&mut self, byte_len: usize) -> CoreResult<u64> {
        let sz = byte_len.max(256);
        let p = self.driver.alloc_device_bytes(sz)?;
        self.ptrs.push(p);
        self.total_bytes = self.total_bytes.saturating_add(sz);
        self.driver.memset_d8_async(p, 0, sz, self.stream)?;
        Ok(p)
    }

    fn alloc_zeros<const N: usize>(&mut self, sizes: [usize; N]) -> CoreResult<[u64; N]> {
        let mut out = [0_u64; N];
        for (dst, sz) in out.iter_mut().zip(sizes) {
            *dst = self.alloc_zero(sz)?;
        }
        Ok(out)
    }

    fn up_u8(&mut self, data: &[u8]) -> CoreResult<u64> {
        let sz = data.len().max(256);
        let p = self.driver.alloc_device_bytes(sz)?;
        self.ptrs.push(p);
        self.total_bytes = self.total_bytes.saturating_add(sz);
        if !data.is_empty() {
            self.driver.memcpy_htod_async(p, data, self.stream)?;
        }
        Ok(p)
    }

    fn up_f32(&mut self, data: &[f32], dummy: u64) -> CoreResult<u64> {
        if data.is_empty() {
            Ok(dummy)
        } else {
            self.up_u8(&f32_to_le(data))
        }
    }

    fn up_f32_opt(&mut self, data: Option<&Vec<f32>>, dummy: u64) -> CoreResult<Option<u64>> {
        data.map(|v| self.up_f32(v, dummy)).transpose()
    }

    fn up_mat(&mut self, m: &CudaGemma4QuantMatrixUpload) -> CoreResult<DevG4Mat> {
        let rb = m
            .kind
            .row_bytes(m.in_dim)
            .ok_or(CoreError::InvalidLayout("row misaligned"))?;
        Ok(DevG4Mat {
            d_ptr: self.up_u8(&m.raw_bytes)?,
            ggml_type: m.kind.ggml_type(),
            in_dim: m.in_dim as u32,
            out_dim: m.out_dim as u32,
            blocks_per_row: m.kind.blocks_per_row(m.in_dim) as u32,
            row_bytes: rb as u32,
        })
    }

    fn up_mat_opt(
        &mut self,
        m: Option<&CudaGemma4QuantMatrixUpload>,
    ) -> CoreResult<Option<DevG4Mat>> {
        m.map(|mat| self.up_mat(mat)).transpose()
    }

    fn free_all(self) {
        for p in self.ptrs {
            let _ = self.driver.free_device_bytes(p);
        }
    }
}

fn resolve_cuda_device_ordinal(count: usize) -> CoreResult<usize> {
    let ord = std::env::var("TV_CUDA_DEVICE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    if ord >= count {
        return Err(CoreError::Unsupported(
            "TV_CUDA_DEVICE ordinal out of range",
        ));
    }
    Ok(ord)
}

fn load_g4_funcs(driver: &DynamicCudaDriver, module: usize) -> CoreResult<[usize; 16]> {
    let mut out = [0_usize; 16];
    let mut sym = Vec::with_capacity(40);
    for (dst, name) in out.iter_mut().zip(CUDA_GEMMA4_KERNEL_NAMES.iter()) {
        sym.clear();
        sym.extend_from_slice(name.as_bytes());
        sym.push(0);
        *dst = driver.get_function(module, &sym)?;
    }
    Ok(out)
}

fn alloc_kv_pair(driver: &DynamicCudaDriver, stream: usize, sz: usize) -> CoreResult<(u64, u64)> {
    let k = driver.alloc_device_bytes(sz)?;
    let v = match driver.alloc_device_bytes(sz) {
        Ok(v) => v,
        Err(e) => {
            let _ = driver.free_device_bytes(k);
            return Err(e);
        }
    };
    driver.memset_d8_async(k, 0, sz, stream)?;
    driver.memset_d8_async(v, 0, sz, stream)?;
    Ok((k, v))
}

/// GPU-resident single-stream NVIDIA CUDA execution session for dense GQA GGUF models
/// (`Gemma 4`, `Gemma 3`, `Qwen 3`, `HY-MT1.5`), scaling dynamically to 1M context.
pub struct CudaResidentGemma4Session {
    ctx: Arc<CudaPrimaryCtxGuard>,
    sm: SmVersion,
    stream: usize,
    module: usize,
    funcs: [usize; 16],
    compiler_used: String,
    config: CudaGemma4Config,
    dev: DeviceModelState,
    static_allocations: Vec<u64>,
    static_vram_bytes: usize,
    kv_caches: Vec<DevG4Kv>,
    kv_bytes_total: usize,
    seq_pos: usize,
}

unsafe impl Send for CudaResidentGemma4Session {}

impl Drop for CudaResidentGemma4Session {
    fn drop(&mut self) {
        let d = &self.ctx.driver;
        let _ = d.set_current_context(self.ctx.raw_ctx);
        let _ = d.synchronize_stream(self.stream);
        for kv in &self.kv_caches {
            let _ = d.free_device_bytes(kv.k);
            let _ = d.free_device_bytes(kv.v);
        }
        for &p in &self.static_allocations {
            let _ = d.free_device_bytes(p);
        }
        d.unload_module(self.module);
        d.destroy_stream(self.stream);
    }
}

impl CudaResidentGemma4Session {
    /// Non-destructive probe checking whether a live NVIDIA CUDA driver and GPU are reachable.
    #[must_use]
    pub fn is_available() -> bool {
        let Ok(drv) = DynamicCudaDriver::open_system_or_env() else {
            return false;
        };
        let Ok(profiles) = drv.enumerate_device_profiles() else {
            return false;
        };
        !profiles.is_empty() && resolve_cuda_device_ordinal(profiles.len()).is_ok()
    }

    /// Probes the NVIDIA driver/SM, compiles the Gemma 4 CUDA PTX module, uploads all model
    /// weights once to VRAM, and allocates tightened SWA + dynamic-growth 1M Global KV caches.
    pub fn new(upload: CudaGemma4ModelUpload) -> CoreResult<Self> {
        validate_cuda_gemma4_upload(&upload)?;
        let driver = Arc::new(DynamicCudaDriver::open_system_or_env()?);
        let profiles = driver.enumerate_device_profiles()?;
        let ordinal = resolve_cuda_device_ordinal(profiles.len())?;
        let sm = profiles[ordinal].sm;
        let raw_ctx = driver.retain_and_set_primary_context(ordinal)?;
        let ctx = Arc::new(CudaPrimaryCtxGuard {
            driver: Arc::clone(&driver),
            ordinal,
            raw_ctx,
        });

        let compiled = compile_cuda_source_to_ptx(
            CUDA_GEMMA4_RESIDENT_SOURCE,
            "tv_cuda_gemma4_resident_v1",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let (funcs, stream) = match load_g4_funcs(&driver, module)
            .and_then(|f| driver.create_stream().map(|s| (f, s)))
        {
            Ok(pair) => pair,
            Err(e) => {
                driver.unload_module(module);
                return Err(e);
            }
        };

        let c = upload.config;
        let mut alloc = AllocTracker::new(&driver, stream);
        let mut kv_caches: Vec<DevG4Kv> = Vec::with_capacity(c.n_layer_kv);
        let mut kv_bytes_total = 0_usize;

        let init_res = (|| -> CoreResult<DeviceModelState> {
            let dummy = alloc.alloc_zero(256)?;
            let token_embd = alloc.up_mat(&upload.token_embd)?;
            let output_head = alloc.up_mat_opt(upload.output_head.as_ref())?;
            let output_norm = alloc.up_f32(&upload.output_norm, dummy)?;
            let per_layer_model_proj = alloc.up_mat_opt(upload.per_layer_model_proj.as_ref())?;
            let per_layer_proj_norm =
                alloc.up_f32_opt(upload.per_layer_proj_norm.as_ref(), dummy)?;

            let inv_swa = compute_cuda_gemma4_inv_freqs_f32(
                c.head_dim_swa,
                c.rope_freq_base_swa,
                c.max_seq_len,
                None,
                false,
            );
            let mut inv_glob = compute_cuda_gemma4_inv_freqs_f32(
                c.head_dim_global,
                c.rope_freq_base_global,
                c.max_seq_len,
                c.rope_freqs_global.as_deref(),
                true,
            );
            let rf = c.arch_params.rope_scaling_factor_global;
            if rf.is_finite() && rf > 0.0 && (rf - 1.0).abs() > f32::EPSILON {
                inv_glob
                    .iter_mut()
                    .for_each(|v| *v = (f64::from(*v) / f64::from(rf)) as f32);
            }
            let inv_freqs = [
                alloc.up_f32(&inv_swa, dummy)?,
                alloc.up_f32(&inv_glob, dummy)?,
            ];

            let mut layers = Vec::with_capacity(c.num_layers);
            for (l, lu) in upload.layers.iter().enumerate() {
                let is_swa = c.is_swa[l];
                let qn = alloc.up_f32(&lu.attn_q_norm, dummy)?;
                let kn = alloc
                    .up_f32_opt(lu.attn_k_norm.as_ref(), dummy)?
                    .unwrap_or(qn);
                let ple = match (&lu.inp_gate, &lu.proj, &lu.post_norm) {
                    (Some(ig), Some(pr), Some(pn)) => Some((
                        alloc.up_mat(ig)?,
                        alloc.up_mat(pr)?,
                        alloc.up_f32(pn, dummy)?,
                    )),
                    _ => None,
                };
                let head_dim = if is_swa {
                    c.head_dim_swa
                } else {
                    c.head_dim_global
                };
                layers.push(DevG4Layer {
                    is_swa,
                    head_dim,
                    kv_source: c.kv_source[l],
                    norms: [
                        alloc.up_f32(&lu.attn_norm, dummy)?,
                        alloc.up_f32(&lu.post_attention_norm, dummy)?,
                        alloc.up_f32(&lu.ffn_norm, dummy)?,
                        alloc.up_f32(&lu.post_ffw_norm, dummy)?,
                    ],
                    qk_norm: [qn, kn],
                    wq: alloc.up_mat(&lu.wq)?,
                    wk: alloc.up_mat_opt(lu.wk.as_ref())?,
                    wv: alloc.up_mat_opt(lu.wv.as_ref())?,
                    wo: alloc.up_mat(&lu.wo)?,
                    ffn: [
                        alloc.up_mat(&lu.ffn_gate)?,
                        alloc.up_mat(&lu.ffn_up)?,
                        alloc.up_mat(&lu.ffn_down)?,
                    ],
                    ple,
                    layer_output_scale: lu.layer_output_scale,
                });
            }

            let swa_cap = if c.is_swa[..c.n_layer_kv].contains(&true) && c.sliding_window > 0 {
                c.sliding_window
                    .saturating_add(CUDA_GEMMA4_MAX_PREFILL_BATCH)
            } else {
                0
            };
            let n_glob = c.is_swa[..c.n_layer_kv].iter().filter(|&&s| !s).count();
            let glob_cap = initial_gemma4_global_kv_cap(
                c.max_seq_len,
                n_glob,
                c.num_kv_heads,
                c.head_dim_global,
            );
            for &is_swa in &c.is_swa[..c.n_layer_kv] {
                let hd = if is_swa {
                    c.head_dim_swa
                } else {
                    c.head_dim_global
                };
                let cap = if is_swa { swa_cap } else { glob_cap };
                let kv_bytes = kv_bytes_checked(c.num_kv_heads, cap, hd)?;
                let sz = kv_bytes.max(256);
                let (k, v) = alloc_kv_pair(&driver, stream, sz)?;
                kv_caches.push(DevG4Kv {
                    k,
                    v,
                    is_swa,
                    head_dim: hd,
                    kv_bytes,
                });
                kv_bytes_total = kv_bytes_total.saturating_add(sz.saturating_mul(2));
            }

            let b = CUDA_GEMMA4_MAX_PREFILL_BATCH;
            let max_hd = c.head_dim_swa.max(c.head_dim_global);
            let (h4, f4) = (b * c.hidden_dim * 4, b * c.ffn_dim * 4);
            let (q4, kv4) = (
                b * c.num_q_heads * max_hd * 4,
                b * c.num_kv_heads * max_hd * 4,
            );
            let ple_t4 = b * c.num_layers.saturating_mul(c.ple_dim).max(1) * 4;
            let sp = c.num_q_heads.saturating_mul(SPLITKV_MAX_SPLITS);
            let scratch = G4CudaScratch {
                token_ids: alloc.alloc_zero(b * 4)?,
                act: alloc.alloc_zeros([h4, h4, h4])?,
                qkv: alloc.alloc_zeros([q4, kv4, kv4, q4, q4])?,
                ffn: alloc.alloc_zeros([f4, f4])?,
                ple: alloc.alloc_zeros([ple_t4, ple_t4, ple_t4, b * c.ple_dim.max(1) * 4])?,
                split: alloc.alloc_zeros([sp * 4, sp * 4, sp * max_hd * 4])?,
                logits: alloc.alloc_zero(c.vocab_size * 4)?,
                argmax: alloc.alloc_zeros([1024, 1024, 16])?,
            };
            driver.synchronize_stream(stream)?;
            Ok(DeviceModelState {
                token_embd,
                output_head,
                output_norm,
                per_layer_model_proj,
                per_layer_proj_norm,
                inv_freqs,
                layers,
                scratch,
                kv_cap: [swa_cap, glob_cap],
            })
        })();

        match init_res {
            Ok(dev) => Ok(Self {
                ctx,
                sm,
                stream,
                module,
                funcs,
                compiler_used: compiled.compiler_used,
                config: c,
                dev,
                static_allocations: alloc.ptrs,
                static_vram_bytes: alloc.total_bytes,
                kv_caches,
                kv_bytes_total,
                seq_pos: 0,
            }),
            Err(e) => {
                let _ = driver.synchronize_stream(stream);
                for kv in kv_caches {
                    let _ = driver.free_device_bytes(kv.k);
                    let _ = driver.free_device_bytes(kv.v);
                }
                alloc.free_all();
                driver.unload_module(module);
                driver.destroy_stream(stream);
                Err(e)
            }
        }
    }

    fn set_ctx(&self) -> CoreResult<()> {
        self.ctx.driver.set_current_context(self.ctx.raw_ctx)
    }

    fn sync(&self) -> CoreResult<()> {
        self.ctx.driver.synchronize_stream(self.stream)
    }

    fn htod(&self, dst: u64, bytes: &[u8]) -> CoreResult<()> {
        self.ctx.driver.memcpy_htod_async(dst, bytes, self.stream)
    }

    fn dtod(&self, dst: u64, src: u64, len: usize) -> CoreResult<()> {
        self.ctx
            .driver
            .memcpy_dtod_async(dst, src, len, self.stream)
    }

    fn launch_raw(
        &self,
        func: usize,
        grid: [u32; 3],
        block: [u32; 3],
        params: &mut [*mut c_void],
    ) -> CoreResult<()> {
        unsafe {
            self.ctx
                .driver
                .launch_kernel_raw(func, grid, block, 0, self.stream, params)
        }
    }

    pub fn reset_state(&mut self) {
        if self.set_ctx().is_ok() {
            for kv in &self.kv_caches {
                let sz = kv.kv_bytes.max(256);
                let _ = self.ctx.driver.memset_d8_async(kv.k, 0, sz, self.stream);
                let _ = self.ctx.driver.memset_d8_async(kv.v, 0, sz, self.stream);
            }
            let _ = self.sync();
        }
        self.seq_pos = 0;
    }

    #[must_use]
    pub const fn seq_pos(&self) -> usize {
        self.seq_pos
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.config.max_seq_len
    }

    #[must_use]
    pub const fn swa_kv_cap(&self) -> usize {
        self.dev.kv_cap[0]
    }

    #[must_use]
    pub const fn current_global_kv_cap(&self) -> usize {
        self.dev.kv_cap[1]
    }

    #[must_use]
    pub const fn resident_bytes(&self) -> usize {
        self.static_vram_bytes.saturating_add(self.kv_bytes_total)
    }

    #[must_use]
    pub const fn sm_arch(&self) -> (u8, u8) {
        (self.sm.major, self.sm.minor)
    }

    #[must_use]
    pub fn compiler_used(&self) -> &str {
        &self.compiler_used
    }

    fn kv_layout(&self) -> [usize; 5] {
        let n_swa = self.kv_caches.iter().filter(|k| k.is_swa).count();
        let c = &self.config;
        [
            n_swa,
            self.kv_caches.len() - n_swa,
            c.num_kv_heads,
            c.head_dim_swa,
            c.head_dim_global,
        ]
    }

    fn ensure_global_kv_capacity(&mut self, needed: usize) -> CoreResult<()> {
        let old_cap = self.dev.kv_cap[1];
        if needed <= old_cap {
            return Ok(());
        }
        let (n_kvh, hd, max_seq) = (
            self.config.num_kv_heads,
            self.config.head_dim_global,
            self.config.max_seq_len,
        );
        let new_cap = next_growing_cuda_kv_capacity(old_cap, needed, max_seq)?;
        let new_bytes = kv_bytes_checked(n_kvh, new_cap, hd)?;
        let alloc_sz = new_bytes.max(256);
        self.set_ctx()?;

        let mut reps: Vec<(usize, u64, u64)> = Vec::new();
        let res = (|| -> CoreResult<()> {
            for (l, kv) in self
                .kv_caches
                .iter()
                .enumerate()
                .filter(|(_, kv)| !kv.is_swa)
            {
                let (nk, nv) = alloc_kv_pair(&self.ctx.driver, self.stream, alloc_sz)?;
                reps.push((l, nk, nv));
                if self.seq_pos > 0 {
                    let cb = self.seq_pos * hd * 2;
                    for kvh in 0..n_kvh {
                        let so = (kvh * old_cap * hd * 2) as u64;
                        let do_ = (kvh * new_cap * hd * 2) as u64;
                        self.dtod(nk + do_, kv.k + so, cb)?;
                        self.dtod(nv + do_, kv.v + so, cb)?;
                    }
                }
            }
            self.sync()
        })();
        if let Err(e) = res {
            let _ = self.sync();
            for (_, nk, nv) in reps {
                let _ = self.ctx.driver.free_device_bytes(nk);
                let _ = self.ctx.driver.free_device_bytes(nv);
            }
            return Err(e);
        }
        for (l, nk, nv) in reps {
            let kv = &mut self.kv_caches[l];
            let old_alloc = kv.kv_bytes.max(256);
            let _ = self.ctx.driver.free_device_bytes(kv.k);
            let _ = self.ctx.driver.free_device_bytes(kv.v);
            (kv.k, kv.v, kv.kv_bytes) = (nk, nv, new_bytes);
            self.kv_bytes_total = self
                .kv_bytes_total
                .saturating_sub(old_alloc * 2)
                .saturating_add(alloc_sz * 2);
        }
        self.dev.kv_cap[1] = new_cap;
        Ok(())
    }

    fn enqueue_linear(
        &self,
        d_x: u64,
        w: DevG4Mat,
        d_out: u64,
        out_rows_override: Option<usize>,
        m: usize,
    ) -> CoreResult<()> {
        let od = out_rows_override.unwrap_or(w.out_dim as usize) as u32;
        if od == 0 || m == 0 {
            return Ok(());
        }
        if m == 1 {
            return launch!(
                self, self.funcs[FN_GEMV], [od.div_ceil(4), 1, 1], [32, 4, 1];
                d_x, w.d_ptr, d_out, w.ggml_type, w.in_dim, od, w.blocks_per_row, w.row_bytes
            );
        }
        let mut mo = 0_usize;
        while mo < m {
            let cm = (m - mo).min(8);
            launch!(
                self, self.funcs[FN_GEMM_M], [od.div_ceil(4), 1, 1], [32, 4, 1];
                d_x + (mo as u64) * (w.in_dim as u64) * 4,
                w.d_ptr,
                d_out + (mo as u64) * (od as u64) * 4,
                w.ggml_type, w.in_dim, od, w.blocks_per_row, w.row_bytes, cm as u32
            )?;
            mo += cm;
        }
        Ok(())
    }

    fn enqueue_rmsnorm(&self, d_x: u64, d_w: u64, d_out: u64, m: usize) -> CoreResult<()> {
        launch!(
            self, self.funcs[FN_RMSNORM], [m as u32, 1, 1], [256, 1, 1];
            d_x, d_w, d_out, self.config.hidden_dim as u32, m as u32, self.config.rms_eps
        )
    }

    fn enqueue_res_add_scale(
        &self,
        d_w: u64,
        m: usize,
        out_scale: f32,
        use_norm: bool,
    ) -> CoreResult<()> {
        let eps = if use_norm {
            self.config.rms_eps
        } else {
            -1.0_f32
        };
        launch!(
            self, self.funcs[FN_RES_ADD_SCALE], [m as u32, 1, 1], [256, 1, 1];
            self.dev.scratch.act[0], self.dev.scratch.act[2], d_w,
            self.config.hidden_dim as u32, m as u32, eps, out_scale
        )
    }

    fn enqueue_ffn_act(
        &self,
        d_x: u64,
        gate: DevG4Mat,
        up: DevG4Mat,
        d_out: u64,
        m: usize,
    ) -> CoreResult<()> {
        let sw = u32::from(self.config.arch_params.use_swiglu);
        if m == 1 {
            return launch!(
                self, self.funcs[FN_FFN_ACT_GEMV], [gate.out_dim.div_ceil(4), 1, 1], [32, 4, 1];
                d_x, gate.d_ptr, up.d_ptr, d_out,
                gate.ggml_type, gate.blocks_per_row, gate.row_bytes,
                up.ggml_type, up.blocks_per_row, up.row_bytes,
                gate.in_dim, gate.out_dim, sw
            );
        }
        self.enqueue_linear(d_x, gate, d_out, None, m)?;
        self.enqueue_linear(d_x, up, self.dev.scratch.ffn[1], None, m)?;
        let cnt = (m * (gate.out_dim as usize)) as u32;
        launch!(
            self, self.funcs[FN_FFN_ACT_MUL], [cnt.div_ceil(256), 1, 1], [256, 1, 1];
            d_out, self.dev.scratch.ffn[1], cnt, sw
        )
    }

    fn enqueue_forward_layers(
        &self,
        start_pos: usize,
        m: usize,
        active_layers: usize,
        compute_final_norm: bool,
    ) -> CoreResult<()> {
        let (c, d, s) = (&self.config, &self.dev, &self.dev.scratch);
        let (hd_u, m_u) = (c.hidden_dim as u32, m as u32);
        let (h_buf, x_norm, branch) = (s.act[0], s.act[1], s.act[2]);
        let (q_cur, k_cur, v_cur, q_rot, attn_ctx) =
            (s.qkv[0], s.qkv[1], s.qkv[2], s.qkv[3], s.qkv[4]);

        launch!(
            self, self.funcs[FN_EMBED], [hd_u.div_ceil(256), m_u, 1], [256, 1, 1];
            d.token_embd.d_ptr, s.token_ids, h_buf, d.token_embd.ggml_type,
            hd_u, d.token_embd.row_bytes, m_u, c.arch_params.effective_embed_scale(c.hidden_dim)
        )?;

        if c.ple_dim > 0 && (compute_final_norm || active_layers > 1) {
            if let (Some(proj), Some(pn)) = (d.per_layer_model_proj, d.per_layer_proj_norm) {
                self.enqueue_linear(h_buf, proj, s.ple[0], Some(active_layers * c.ple_dim), m)?;
                let is2 = core::f32::consts::FRAC_1_SQRT_2;
                launch!(
                    self, self.funcs[FN_PLE_NORM_ADD], [active_layers as u32, m_u, 1], [256, 1, 1];
                    s.ple[0], s.ple[1], pn, s.ple[2], active_layers as u32, c.ple_dim as u32,
                    m_u, c.rms_eps * (c.hidden_dim as f32), is2, (c.ple_dim as f32).sqrt() * is2
                )?;
            }
        }

        let use_post = c.arch_params.use_post_norms;
        let base_flags = c.arch_params.qkv_rope_flags();
        let win_u = c.sliding_window.max(1) as u32;

        for l in 0..active_layers {
            let ly = &d.layers[l];
            let owns_kv = l < c.n_layer_kv;
            let last_prefill_kv_only = !compute_final_norm && (l + 1 == active_layers);
            let kv = &self.kv_caches[if owns_kv { l } else { ly.kv_source }];
            let mode = usize::from(!ly.is_swa);
            let (kv_cap, inv_f) = (d.kv_cap[mode], d.inv_freqs[mode]);

            self.enqueue_rmsnorm(h_buf, ly.norms[0], x_norm, m)?;
            if !last_prefill_kv_only {
                self.enqueue_linear(x_norm, ly.wq, q_cur, None, m)?;
            }
            if owns_kv {
                if let Some(wk) = ly.wk {
                    self.enqueue_linear(x_norm, wk, k_cur, None, m)?;
                }
                if let Some(wv) = ly.wv {
                    self.enqueue_linear(x_norm, wv, v_cur, None, m)?;
                }
            }

            let heads_grid = match (last_prefill_kv_only, owns_kv) {
                (true, true) => c.num_kv_heads as u32,
                (true, false) => 0,
                (false, true) => (c.num_q_heads + c.num_kv_heads) as u32,
                (false, false) => c.num_q_heads as u32,
            };
            if heads_grid > 0 {
                let vc = if ly.wv.is_some() { v_cur } else { k_cur };
                let fl = base_flags | if last_prefill_kv_only { 4 } else { 0 };
                launch!(
                    self, self.funcs[FN_QKV_ROPE_KV], [heads_grid, m_u, 1], [256, 1, 1];
                    q_cur, k_cur, vc, ly.qk_norm[0], ly.qk_norm[1], inv_f, q_rot, kv.k, kv.v,
                    c.num_q_heads as u32, c.num_kv_heads as u32, ly.head_dim as u32,
                    start_pos as u32, kv_cap as u32, u32::from(ly.is_swa), u32::from(owns_kv),
                    m_u, c.rms_eps, fl
                )?;
            }
            if last_prefill_kv_only {
                break;
            }

            let seq_count = if ly.is_swa {
                (start_pos + 1).min(c.sliding_window)
            } else {
                start_pos + 1
            };
            if m == 1 && seq_count >= SPLITKV_THRESHOLD {
                let n_sp = (seq_count / 128).clamp(2, SPLITKV_MAX_SPLITS) as u32;
                launch!(
                    self, self.funcs[FN_SPLITKV_S1], [c.num_q_heads as u32, n_sp, 1], [128, 1, 1];
                    q_rot, kv.k, kv.v, s.split[0], s.split[1], s.split[2], c.num_q_heads as u32,
                    c.num_kv_heads as u32, ly.head_dim as u32, start_pos as u32, kv_cap as u32,
                    u32::from(ly.is_swa), win_u, n_sp, c.arch_params.attn_scale
                )?;
                launch!(
                    self, self.funcs[FN_SPLITKV_RED], [c.num_q_heads as u32, 1, 1], [256, 1, 1];
                    s.split[0], s.split[1], s.split[2], attn_ctx, c.num_q_heads as u32,
                    ly.head_dim as u32, n_sp
                )?;
            } else {
                launch!(
                    self, self.funcs[FN_ATTN_DECODE], [c.num_q_heads as u32, m_u, 1], [128, 1, 1];
                    q_rot, kv.k, kv.v, attn_ctx, c.num_q_heads as u32, c.num_kv_heads as u32,
                    ly.head_dim as u32, start_pos as u32, kv_cap as u32, u32::from(ly.is_swa),
                    win_u, m_u, c.arch_params.attn_scale
                )?;
            }

            self.enqueue_linear(attn_ctx, ly.wo, branch, None, m)?;
            self.enqueue_res_add_scale(ly.norms[1], m, 1.0, use_post)?;
            self.enqueue_rmsnorm(h_buf, ly.norms[2], x_norm, m)?;
            self.enqueue_ffn_act(x_norm, ly.ffn[0], ly.ffn[1], s.ffn[0], m)?;
            self.enqueue_linear(s.ffn[0], ly.ffn[2], branch, None, m)?;

            if let Some((ig, pr, pn)) = ly.ple.filter(|_| c.ple_dim > 0) {
                self.enqueue_res_add_scale(ly.norms[3], m, 1.0, use_post)?;
                self.enqueue_linear(h_buf, ig, s.ple[3], None, m)?;
                launch!(
                    self, self.funcs[FN_GEGLU_MUL_PLE],
                    [(c.ple_dim as u32).div_ceil(256), m_u, 1], [256, 1, 1];
                    s.ple[3], s.ple[2], c.ple_dim as u32, active_layers as u32, l as u32, m_u
                )?;
                self.enqueue_linear(s.ple[3], pr, branch, None, m)?;
                self.enqueue_res_add_scale(pn, m, ly.layer_output_scale, true)?;
            } else {
                self.enqueue_res_add_scale(ly.norms[3], m, ly.layer_output_scale, use_post)?;
            }
        }

        if compute_final_norm {
            self.enqueue_rmsnorm(h_buf, d.output_norm, x_norm, m)?;
        }
        Ok(())
    }

    /// Prefills a prompt segment (`token_ids`), internally chunked into `<= 128`-token GPU launches.
    pub fn prefill_tokens(
        &mut self,
        token_ids: &[u32],
        ple_tok_rows: Option<&[f32]>,
    ) -> CoreResult<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let vocab = self.config.vocab_size as u32;
        check_layout(
            !token_ids.iter().any(|&t| t >= vocab),
            "prefill token_id >= vocab_size",
        )?;
        let (n, active, ple_dim) = (token_ids.len(), self.config.n_layer_kv, self.config.ple_dim);
        let needed = self.seq_pos.saturating_add(n);
        self.ensure_global_kv_capacity(needed)?;

        let (full_s, act_s) = (self.config.num_layers * ple_dim, active * ple_dim);
        let ple_stride = if ple_dim == 0 {
            0
        } else {
            let len = ple_tok_rows
                .ok_or(CoreError::InvalidLayout("missing ple_tok_rows"))?
                .len();
            check_layout(
                len == n * full_s || len == n * act_s,
                "ple_tok_rows length mismatch",
            )?;
            len / n
        };
        self.set_ctx()?;
        let mut packed = Vec::new();
        let mut off = 0_usize;
        while off < n {
            let cm = (n - off).min(CUDA_GEMMA4_MAX_PREFILL_BATCH);
            self.htod(
                self.dev.scratch.token_ids,
                &u32_to_le(&token_ids[off..off + cm]),
            )?;
            if let Some(rows) = ple_tok_rows.filter(|_| ple_dim > 0) {
                let slice = if ple_stride == act_s {
                    &rows[off * act_s..(off + cm) * act_s]
                } else {
                    packed.clear();
                    for i in 0..cm {
                        packed.extend_from_slice(
                            &rows[(off + i) * full_s..(off + i) * full_s + act_s],
                        );
                    }
                    &packed
                };
                self.htod(self.dev.scratch.ple[1], &f32_to_le(slice))?;
            }
            self.enqueue_forward_layers(self.seq_pos + off, cm, active, false)?;
            off += cm;
        }
        self.sync()?;
        self.seq_pos = needed;
        Ok(())
    }

    fn enqueue_step_logits(
        &mut self,
        token_id: u32,
        ple_tok_row: Option<&[f32]>,
    ) -> CoreResult<usize> {
        let vocab = self.config.vocab_size as u32;
        check_layout(token_id < vocab, "CudaGemma4 step token_id >= vocab_size")?;
        let needed = self.seq_pos.saturating_add(1);
        self.ensure_global_kv_capacity(needed)?;
        self.set_ctx()?;
        self.htod(self.dev.scratch.token_ids, &token_id.to_le_bytes())?;
        if self.config.ple_dim > 0 {
            let row = ple_tok_row.ok_or(CoreError::InvalidLayout("missing ple_tok_row"))?;
            check_layout(
                row.len() == self.config.num_layers * self.config.ple_dim,
                "ple row len",
            )?;
            self.htod(self.dev.scratch.ple[1], &f32_to_le(row))?;
        }
        self.enqueue_forward_layers(self.seq_pos, 1, self.config.num_layers, true)?;
        let head = self.dev.output_head.unwrap_or(self.dev.token_embd);
        self.enqueue_linear(
            self.dev.scratch.act[1],
            head,
            self.dev.scratch.logits,
            None,
            1,
        )?;
        if self.config.final_logit_softcapping > 0.0 {
            launch!(
                self, self.funcs[FN_SOFTCAP], [vocab.div_ceil(256), 1, 1], [256, 1, 1];
                self.dev.scratch.logits, vocab, self.config.final_logit_softcapping
            )?;
        }
        Ok(needed)
    }

    pub fn step_token_argmax(
        &mut self,
        token_id: u32,
        ple_tok_row: Option<&[f32]>,
    ) -> CoreResult<u32> {
        let needed = self.enqueue_step_logits(token_id, ple_tok_row)?;
        let am = self.dev.scratch.argmax;
        launch!(
            self, self.funcs[FN_ARGMAX1], [256, 1, 1], [256, 1, 1];
            self.dev.scratch.logits, am[0], am[1], self.config.vocab_size as u32
        )?;
        launch!(self, self.funcs[FN_ARGMAX2], [1, 1, 1], [256, 1, 1]; am[0], am[1], am[2])?;
        let mut out = [0_u8; 4];
        self.ctx
            .driver
            .memcpy_dtoh_async(&mut out, am[2], self.stream)?;
        self.sync()?;
        self.seq_pos = needed;
        Ok(u32::from_le_bytes(out))
    }

    pub fn step_token_logits(
        &mut self,
        token_id: u32,
        ple_tok_row: Option<&[f32]>,
    ) -> CoreResult<Vec<f32>> {
        let needed = self.enqueue_step_logits(token_id, ple_tok_row)?;
        let mut raw = vec![0_u8; self.config.vocab_size * 4];
        self.ctx
            .driver
            .memcpy_dtoh_async(&mut raw, self.dev.scratch.logits, self.stream)?;
        self.sync()?;
        self.seq_pos = needed;
        Ok(raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    fn dtod_kv_snapshot(
        &self,
        bufs: &[u64; 4],
        copy_hb: [usize; 2],
        snap_stride: [usize; 2],
        to_snap: bool,
    ) -> CoreResult<()> {
        self.set_ctx()?;
        let mut off = [0_usize; 2];
        for kv in &self.kv_caches {
            let i = usize::from(!kv.is_swa);
            let (sk, sv, cb) = (bufs[i * 2], bufs[i * 2 + 1], copy_hb[i]);
            if sk == 0 || sv == 0 || cb == 0 {
                continue;
            }
            let cap_s = self.dev.kv_cap[i] * kv.head_dim * 2;
            for kvh in 0..self.config.num_kv_heads {
                let (lo, so) = ((kvh * cap_s) as u64, off[i] as u64);
                let (dk, sk_, dv, sv_) = if to_snap {
                    (sk + so, kv.k + lo, sv + so, kv.v + lo)
                } else {
                    (kv.k + lo, sk + so, kv.v + lo, sv + so)
                };
                self.dtod(dk, sk_, cb)?;
                self.dtod(dv, sv_, cb)?;
                off[i] += snap_stride[i];
            }
        }
        self.sync()
    }

    /// Captures a compact VRAM-resident prefix snapshot via fast `cuMemcpyDtoDAsync_v2`.
    pub fn snapshot_prefix(
        &self,
        prefix_len: usize,
        domain_id: u64,
    ) -> CoreResult<CudaGemma4PrefixSnapshot> {
        let swa_cap = self.dev.kv_cap[0];
        check_layout(
            prefix_len > 0
                && prefix_len <= self.seq_pos
                && !(swa_cap > 0 && prefix_len < self.seq_pos && self.seq_pos > swa_cap),
            "CudaGemma4 invalid prefix_len or SWA ring already wrapped",
        )?;
        let layout = self.kv_layout();
        let swa_slots = if swa_cap > 0 {
            prefix_len.min(swa_cap)
        } else {
            0
        };
        let hb = [swa_slots * layout[3] * 2, prefix_len * layout[4] * 2];
        let bytes = [layout[0] * layout[2] * hb[0], layout[1] * layout[2] * hb[1]];
        self.set_ctx()?;
        let mut bufs = [0_u64; 4];
        let res = (|| -> CoreResult<()> {
            for (i, dst) in bufs.iter_mut().enumerate() {
                if bytes[i / 2] > 0 {
                    *dst = self.ctx.driver.alloc_device_bytes(bytes[i / 2])?;
                }
            }
            self.dtod_kv_snapshot(&bufs, hb, hb, true)
        })();
        if let Err(e) = res {
            let _ = self.sync();
            for p in bufs.into_iter().filter(|&p| p != 0) {
                let _ = self.ctx.driver.free_device_bytes(p);
            }
            return Err(e);
        }
        Ok(CudaGemma4PrefixSnapshot {
            ctx: Some(Arc::clone(&self.ctx)),
            prefix_len,
            domain_id,
            swa_slots,
            layout,
            bufs,
            bytes,
            zeroized: false,
        })
    }

    /// Restores the first `target_len` tokens from `snap` into live KV VRAM via `cuMemcpyDtoDAsync_v2`.
    pub fn restore_prefix_len(
        &mut self,
        snap: &CudaGemma4PrefixSnapshot,
        target_len: usize,
        domain_id: u64,
    ) -> CoreResult<usize> {
        if snap.domain_id != domain_id {
            return Err(CoreError::ArtifactVerify("cross-domain snapshot denied"));
        }
        let swa_cap = self.dev.kv_cap[0];
        check_layout(
            !snap.zeroized
                && snap.layout == self.kv_layout()
                && snap.can_partial_restore(target_len, swa_cap),
            "CudaGemma4PrefixSnapshot invalid or SWA ring wrapped",
        )?;
        self.seq_pos = 0;
        self.ensure_global_kv_capacity(target_len)?;
        let (hd_s, hd_g) = (
            self.config.head_dim_swa * 2,
            self.config.head_dim_global * 2,
        );
        let swa_copy = if swa_cap > 0 {
            target_len.min(swa_cap)
        } else {
            0
        };
        self.dtod_kv_snapshot(
            &snap.bufs,
            [swa_copy * hd_s, target_len * hd_g],
            [snap.swa_slots * hd_s, snap.prefix_len * hd_g],
            false,
        )?;
        self.seq_pos = target_len;
        Ok(target_len)
    }

    /// Restores the full prefix captured in `snap`.
    pub fn restore_prefix(
        &mut self,
        snap: &CudaGemma4PrefixSnapshot,
        domain_id: u64,
    ) -> CoreResult<usize> {
        self.restore_prefix_len(snap, snap.prefix_len, domain_id)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn quant_kind_expected_bytes_and_ggml_roundtrip() {
        type K = CudaGemma4QuantKind;
        for (c, k, be, bb) in [
            (0_u32, K::F32, 1_usize, 4_usize),
            (1, K::F16, 1, 2),
            (2, K::Q4_0, 32, 18),
            (8, K::Q8_0, 32, 34),
            (12, K::Q4K, 256, 144),
            (13, K::Q5K, 256, 176),
            (14, K::Q6K, 256, 210),
        ] {
            assert_eq!((K::from_ggml_type(c), k.ggml_type()), (Some(k), c));
            assert_eq!((k.block_elems(), k.block_bytes()), (be, bb));
            assert_eq!(k.expected_bytes(512, 10), Some((512 / be) * bb * 10));
        }
        assert_eq!(K::from_ggml_type(99), None);
        for (k, bad) in [
            (K::Q4_0, 30),
            (K::Q8_0, 33),
            (K::Q4K, 128),
            (K::Q5K, 128),
            (K::Q6K, 128),
        ] {
            assert_eq!(k.expected_bytes(bad, 4), None);
        }
        assert_eq!(K::F32.expected_bytes(30, 4), Some(480));
        assert_eq!(K::F16.expected_bytes(30, 4), Some(240));
        assert_eq!(K::F32.expected_bytes(usize::MAX, 2), None);
    }

    #[test]
    fn initial_global_kv_cap_tightening_and_1m_growth_math() {
        let m1 = 1_048_576_usize;
        let g4 = initial_gemma4_global_kv_cap(m1, 4, 2, 512);
        let hy = initial_gemma4_global_kv_cap(m1, 32, 4, 128);
        assert_eq!((g4, hy), (4096, 1024));
        assert!(g4 * 4 * 2 * 512 * 4 <= 64 * 1024 * 1024);
        assert!(hy * 32 * 4 * 128 * 4 <= 64 * 1024 * 1024);
        assert_eq!(initial_gemma4_global_kv_cap(m1, 36, 8, 128), 512);
        assert_eq!(initial_gemma4_global_kv_cap(256, 36, 8, 128), 256);
        assert_eq!(initial_gemma4_global_kv_cap(m1, 0, 2, 512), 4096);
        assert_eq!(next_growing_cuda_kv_capacity(512, 513, m1).unwrap(), 1024);
        assert_eq!(next_growing_cuda_kv_capacity(512, 524_289, m1).unwrap(), m1);
        assert!(next_growing_cuda_kv_capacity(512, m1 + 1, m1).is_err());
    }

    #[test]
    fn prefix_snapshot_can_partial_restore_safety_rules() {
        let mk = |prefix_len, swa_b, glob_b| CudaGemma4PrefixSnapshot {
            ctx: None,
            prefix_len,
            domain_id: 7,
            swa_slots: prefix_len,
            layout: [1, 1, 2, 16, 16],
            bufs: [0; 4],
            bytes: [swa_b, glob_b],
            zeroized: false,
        };
        let mut snap = mk(40, 1024, 2048);
        assert_eq!(
            (snap.prefix_len(), snap.domain_id(), snap.approx_bytes()),
            (40, 7, 6144)
        );
        assert!(!snap.can_partial_restore(0, 64));
        assert!(snap.can_partial_restore(20, 64) && snap.can_partial_restore(40, 64));
        assert!(!snap.can_partial_restore(41, 64));

        let wrapped = mk(80, 1024, 4096);
        assert!(!wrapped.can_partial_restore(20, 64) && !wrapped.can_partial_restore(64, 64));
        assert!(wrapped.can_partial_restore(80, 64));
        assert!(wrapped.can_partial_restore(20, 0) && wrapped.can_partial_restore(80, 0));

        snap.zeroize_now();
        assert!(!snap.can_partial_restore(20, 64) && !snap.can_partial_restore(40, 64));
    }

    #[test]
    fn cuda_gemma4_source_structural_sanity() {
        let src = CUDA_GEMMA4_RESIDENT_SOURCE;
        assert!(src.is_ascii(), "CUDA source must be pure ASCII");
        assert!(!src.contains('\r'), "CUDA source must use LF line endings");
        assert!(
            !src.contains("#include"),
            "CUDA source must be header-free for NVRTC"
        );
        for name in CUDA_GEMMA4_KERNEL_NAMES {
            let decl = format!("extern \"C\" __global__ void {name}(");
            assert!(
                src.contains(&decl),
                "missing expected CUDA kernel declaration: {decl}"
            );
        }
    }
}
