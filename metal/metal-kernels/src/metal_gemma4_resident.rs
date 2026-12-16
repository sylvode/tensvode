//! Single-`MTLCommandBuffer` GPU-resident Gemma 4 inference session on Apple Silicon Metal.
//!
//! Direct quantized weight execution (`Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F16`, `F32`)
//! with zero FP32 host inflation, SWA ring-buffer + Global dynamic-growth 1M KV cache,
//! batched `M <= 8` 24-layer prefill, and sub-millisecond blit prefix snapshots.

use crate::metal_resident_1m::compute_yarn_inv_freqs_f32;

/// Maximum prompt tokens processed in one batched GEMM prefill chunk.
pub const GEMMA4_MAX_PREFILL_BATCH: usize = 8;

/// Supported GGML quantization / dense storage kinds for Gemma 4 Metal resident matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4QuantKind {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 3,
    Q4K = 4,
    Q5K = 5,
    Q6K = 6,
}

impl Gemma4QuantKind {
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
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    #[must_use]
    pub const fn blocks_per_row(self, in_dim: usize) -> usize {
        in_dim.div_ceil(self.block_elems())
    }

    #[must_use]
    pub fn expected_bytes(self, in_dim: usize, out_dim: usize) -> Option<usize> {
        let be = self.block_elems();
        if be > 1 && in_dim % be != 0 {
            return None;
        }
        let row = self
            .blocks_per_row(in_dim)
            .checked_mul(self.block_bytes())?;
        row.checked_mul(out_dim)
    }
}

/// Compact 2D weight matrix uploaded directly in its GGML wire bytes (`[out_dim, in_dim]`).
#[derive(Clone, Debug)]
pub struct Gemma4QuantMatrixUpload {
    pub in_dim: usize,
    pub out_dim: usize,
    pub kind: Gemma4QuantKind,
    pub raw_bytes: Vec<u8>,
}

/// Model configuration for `MetalResidentGemma4Session`.
#[derive(Clone, Debug)]
pub struct Gemma4ResidentConfig {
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
}

/// Per-layer quantized weight upload for `MetalResidentGemma4Session`.
#[derive(Clone, Debug)]
pub struct Gemma4LayerUpload {
    pub attn_norm: Vec<f32>,
    pub wq: Gemma4QuantMatrixUpload,
    pub wk: Option<Gemma4QuantMatrixUpload>,
    pub wv: Option<Gemma4QuantMatrixUpload>,
    pub wo: Gemma4QuantMatrixUpload,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub post_attention_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Gemma4QuantMatrixUpload,
    pub ffn_up: Gemma4QuantMatrixUpload,
    pub ffn_down: Gemma4QuantMatrixUpload,
    pub post_ffw_norm: Vec<f32>,
    pub inp_gate: Option<Gemma4QuantMatrixUpload>,
    pub proj: Option<Gemma4QuantMatrixUpload>,
    pub post_norm: Option<Vec<f32>>,
    pub layer_output_scale: f32,
}

/// Full Gemma 4 model upload payload consumed by `MetalResidentGemma4Session::new`.
#[derive(Clone, Debug)]
pub struct Gemma4ModelUpload {
    pub config: Gemma4ResidentConfig,
    pub token_embd: Gemma4QuantMatrixUpload,
    pub output_head: Option<Gemma4QuantMatrixUpload>,
    pub output_norm: Vec<f32>,
    pub per_layer_model_proj: Option<Gemma4QuantMatrixUpload>,
    pub per_layer_proj_norm: Option<Vec<f32>>,
    pub layers: Vec<Gemma4LayerUpload>,
}

fn validate_mat(
    name: &str,
    m: &Gemma4QuantMatrixUpload,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), String> {
    if m.in_dim != in_dim || m.out_dim != out_dim {
        return Err(format!(
            "{name} shape [{},{}] != [{in_dim},{out_dim}]",
            m.in_dim, m.out_dim
        ));
    }
    let exp = m
        .kind
        .expected_bytes(in_dim, out_dim)
        .ok_or_else(|| format!("{name} invalid block alignment"))?;
    if m.raw_bytes.len() != exp {
        return Err(format!("{name} bytes {} != {exp}", m.raw_bytes.len()));
    }
    Ok(())
}

/// Validates structural invariants of a `Gemma4ModelUpload` before GPU allocation.
pub fn validate_gemma4_upload(upload: &Gemma4ModelUpload) -> Result<(), String> {
    let c = &upload.config;
    let ok_hd = |hd: usize| hd > 0 && hd % 2 == 0 && hd <= 512;
    if c.vocab_size == 0
        || c.hidden_dim == 0
        || c.ffn_dim == 0
        || c.num_layers == 0
        || c.n_layer_kv == 0
        || c.n_layer_kv > c.num_layers
        || c.max_seq_len == 0
    {
        return Err("Gemma4 dimensions, n_layer_kv, or max_seq_len invalid".to_string());
    }
    if c.num_q_heads == 0 || c.num_kv_heads == 0 || c.num_q_heads % c.num_kv_heads != 0 {
        return Err("Gemma4 num_q_heads must be divisible by num_kv_heads".to_string());
    }
    if !ok_hd(c.head_dim_swa) || !ok_hd(c.head_dim_global) {
        return Err("Gemma4 head_dim must be even in 2..=512".to_string());
    }
    if c.is_swa.len() != c.num_layers
        || c.kv_source.len() != c.num_layers
        || upload.layers.len() != c.num_layers
    {
        return Err("Gemma4 layer metadata length mismatch".to_string());
    }
    if c.is_swa.iter().any(|&s| s) && c.sliding_window == 0 {
        return Err("Gemma4 sliding_window must be > 0".to_string());
    }
    let (h, v, f, p) = (c.hidden_dim, c.vocab_size, c.ffn_dim, c.ple_dim);
    validate_mat("token_embd", &upload.token_embd, h, v)?;
    if let Some(ref oh) = upload.output_head {
        validate_mat("output_head", oh, h, v)?;
    }
    if upload.output_norm.len() != h {
        return Err("Gemma4 output_norm length mismatch".to_string());
    }
    if p > 0 {
        let mp = upload
            .per_layer_model_proj
            .as_ref()
            .ok_or("missing per_layer_model_proj")?;
        validate_mat("per_layer_model_proj", mp, h, c.num_layers * p)?;
        if upload
            .per_layer_proj_norm
            .as_ref()
            .is_none_or(|n| n.len() != p)
        {
            return Err("Gemma4 per_layer_proj_norm missing or length mismatch".to_string());
        }
    }
    if c.rope_freqs_global
        .as_ref()
        .is_some_and(|rf| rf.len() != c.head_dim_global / 2)
    {
        return Err("Gemma4 rope_freqs_global len != head_dim_global / 2".to_string());
    }
    for (l, ly) in upload.layers.iter().enumerate() {
        let swa = c.is_swa[l];
        let hd = if swa {
            c.head_dim_swa
        } else {
            c.head_dim_global
        };
        let (qd, kvd) = (c.num_q_heads * hd, c.num_kv_heads * hd);
        if ly.attn_norm.len() != h
            || ly.post_attention_norm.len() != h
            || ly.ffn_norm.len() != h
            || ly.post_ffw_norm.len() != h
            || ly.attn_q_norm.len() != hd
        {
            return Err(format!("Gemma4 layer {l} norm length mismatch"));
        }
        validate_mat("attn_q", &ly.wq, h, qd)?;
        validate_mat("attn_output", &ly.wo, qd, h)?;
        let lf = ly.ffn_gate.out_dim;
        if lf == 0 || lf > f {
            return Err(format!("Gemma4 layer {l} ffn_dim {lf} out of 1..={f}"));
        }
        validate_mat("ffn_gate", &ly.ffn_gate, h, lf)?;
        validate_mat("ffn_up", &ly.ffn_up, h, lf)?;
        validate_mat("ffn_down", &ly.ffn_down, lf, h)?;
        if l < c.n_layer_kv {
            let wk = ly.wk.as_ref().ok_or("missing attn_k")?;
            validate_mat("attn_k", wk, h, kvd)?;
            if let Some(ref wv) = ly.wv {
                validate_mat("attn_v", wv, h, kvd)?;
            }
            if ly.attn_k_norm.as_ref().is_none_or(|kn| kn.len() != hd) {
                return Err(format!("layer {l} attn_k_norm mismatch"));
            }
        } else if c.kv_source[l] >= c.n_layer_kv || c.is_swa[c.kv_source[l]] != swa {
            return Err(format!(
                "shared-KV layer {l} invalid kv_source {}",
                c.kv_source[l]
            ));
        }
        if p > 0 {
            let ig = ly.inp_gate.as_ref().ok_or("missing inp_gate")?;
            let pr = ly.proj.as_ref().ok_or("missing proj")?;
            validate_mat("inp_gate", ig, h, p)?;
            validate_mat("proj", pr, p, h)?;
            if ly.post_norm.as_ref().is_none_or(|pn| pn.len() != h) {
                return Err(format!("layer {l} post_norm mismatch"));
            }
        }
    }
    Ok(())
}

/// Computes precomputed NEOX RoPE inverse frequencies for SWA or Global Gemma 4 layers.
#[must_use]
pub fn compute_gemma4_inv_freqs_f32(
    head_dim: usize,
    rope_freq_base: f32,
    max_seq_len: usize,
    rope_freqs_divisors: Option<&[f32]>,
    allow_yarn_env: bool,
) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv = if allow_yarn_env {
        compute_yarn_inv_freqs_f32(head_dim, rope_freq_base, max_seq_len)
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

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;
    use core::sync::atomic::{Ordering, compiler_fence};

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };

    use crate::metal_gemma4_resident_msl::MSL_GEMMA4_KERNELS;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, pipeline_from_library,
        read_shared_output_buffer, read_shared_u32_scalar,
    };
    use crate::metal_resident_1m::{initial_kv_capacity_for_1m, next_growing_kv_capacity};

    use super::{
        GEMMA4_MAX_PREFILL_BATCH, Gemma4ModelUpload, Gemma4QuantKind, Gemma4QuantMatrixUpload,
        Gemma4ResidentConfig, compute_gemma4_inv_freqs_f32, validate_gemma4_upload,
    };

    type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
    type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
    type Buf<'a> = &'a ProtocolObject<dyn MTLBuffer>;

    const SPLITKV_THRESHOLD: usize = 1024;
    const SPLITKV_MAX_SPLITS: usize = 32;
    const QUANT_SUFFIXES: [&str; 7] = ["f32", "f16", "q4_0", "q8_0", "q4_k", "q5_k", "q6_k"];

    const fn sz(width: usize, height: usize) -> MtlSize {
        MtlSize {
            width,
            height,
            depth: 1,
        }
    }

    fn load_quant_psos(
        device: &ProtocolObject<dyn MTLDevice>,
        lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>,
        prefix: &str,
    ) -> Result<Vec<MtlPso>, String> {
        QUANT_SUFFIXES
            .iter()
            .map(|s| {
                pipeline_from_library(device, lib, &format!("{prefix}_{s}"))
                    .map_err(|e| format!("compile {prefix}_{s}: {e}"))
            })
            .collect()
    }

    struct Gemma4Pipelines {
        gemv: Vec<MtlPso>,
        gemm_m: Vec<MtlPso>,
        ffn_geglu: Vec<MtlPso>,
        embed: Vec<MtlPso>,
        ffn_geglu_m_q4_0: MtlPso,
        ple_norm_add: MtlPso,
        rmsnorm: MtlPso,
        rmsnorm_residual_add_scale: MtlPso,
        geglu_mul_ple: MtlPso,
        geglu_mul: MtlPso,
        qkv_norm_rope_kv_store: MtlPso,
        attn_decode: MtlPso,
        attn_splitkv_stage1: MtlPso,
        attn_splitkv_reduce: MtlPso,
        softcap: MtlPso,
        argmax_stage1: MtlPso,
        argmax_stage2: MtlPso,
    }

    struct GpuMat {
        buf: MtlBuf,
        in_dim: usize,
        out_dim: usize,
        kind: Gemma4QuantKind,
        byte_len: usize,
    }

    struct GpuKv {
        k: MtlBuf,
        v: MtlBuf,
        is_swa: bool,
        head_dim: usize,
        kv_bytes: usize,
    }

    struct GpuLayer {
        is_swa: bool,
        head_dim: usize,
        kv_source: usize,
        attn_norm: MtlBuf,
        wq: GpuMat,
        wk: Option<GpuMat>,
        wv: Option<GpuMat>,
        wo: GpuMat,
        attn_q_norm: MtlBuf,
        attn_k_norm: Option<MtlBuf>,
        post_attention_norm: MtlBuf,
        ffn_norm: MtlBuf,
        ffn_gate: GpuMat,
        ffn_up: GpuMat,
        ffn_down: GpuMat,
        post_ffw_norm: MtlBuf,
        inp_gate: Option<GpuMat>,
        proj: Option<GpuMat>,
        post_norm: Option<MtlBuf>,
        layer_output_scale: f32,
    }

    struct ScratchBufs {
        token_ids: MtlBuf,
        h: MtlBuf,
        x_norm: MtlBuf,
        branch: MtlBuf,
        q_cur: MtlBuf,
        k_cur: MtlBuf,
        v_cur: MtlBuf,
        q_rot: MtlBuf,
        attn_ctx: MtlBuf,
        ffn_mid: MtlBuf,
        ffn_up_tmp: MtlBuf,
        ple_proj: MtlBuf,
        ple_tok: MtlBuf,
        inp_ple: MtlBuf,
        ple_gate: MtlBuf,
        split_m: MtlBuf,
        split_l: MtlBuf,
        split_o: MtlBuf,
        logits: MtlBuf,
        argmax_s1_vals: MtlBuf,
        argmax_s1_idxs: MtlBuf,
        argmax_out: MtlBuf,
    }

    fn zero_buf(buf: &ProtocolObject<dyn MTLBuffer>, bytes: usize) {
        if bytes == 0 {
            return;
        }
        // SAFETY: `buf` is StorageModeShared with length >= `bytes`.
        unsafe {
            let ptr = buf.contents().as_ptr().cast::<u8>();
            core::ptr::write_bytes(ptr, 0, bytes);
            core::hint::black_box(ptr);
        }
        compiler_fence(Ordering::SeqCst);
    }

    fn alloc_zeroed(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
    ) -> Result<MtlBuf, String> {
        let len = bytes.max(16);
        let b = alloc_shared_buffer(device, len).map_err(|e| format!("alloc ({len} B): {e}"))?;
        zero_buf(&b, len);
        Ok(b)
    }

    fn up_mat(
        device: &ProtocolObject<dyn MTLDevice>,
        m: &Gemma4QuantMatrixUpload,
    ) -> Result<GpuMat, String> {
        let buf = create_shared_u8_buffer(device, &m.raw_bytes)
            .map_err(|e| format!("upload mat ({} B): {e}", m.raw_bytes.len()))?;
        Ok(GpuMat {
            buf,
            in_dim: m.in_dim,
            out_dim: m.out_dim,
            kind: m.kind,
            byte_len: m.raw_bytes.len(),
        })
    }

    fn up_f32(device: &ProtocolObject<dyn MTLDevice>, data: &[f32]) -> Result<MtlBuf, String> {
        create_shared_f32_buffer(device, data).map_err(|e| format!("upload f32: {e}"))
    }

    fn up_mat_opt(
        device: &ProtocolObject<dyn MTLDevice>,
        m: Option<&Gemma4QuantMatrixUpload>,
        total: &mut usize,
    ) -> Result<Option<GpuMat>, String> {
        let Some(m) = m else { return Ok(None) };
        let g = up_mat(device, m)?;
        *total += g.byte_len;
        Ok(Some(g))
    }

    fn up_f32_opt(
        device: &ProtocolObject<dyn MTLDevice>,
        v: Option<&Vec<f32>>,
    ) -> Result<Option<MtlBuf>, String> {
        v.map(|d| up_f32(device, d)).transpose()
    }

    fn write_slice<T: Copy>(buf: &ProtocolObject<dyn MTLBuffer>, dst_off: usize, src: &[T]) {
        if src.is_empty() {
            return;
        }
        // SAFETY: `buf` is StorageModeShared with sufficient capacity and GPU is idle.
        unsafe {
            let dst = buf.contents().as_ptr().cast::<T>().add(dst_off);
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
        }
    }

    fn blit_copy(
        blit: &AnyObject,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        len: usize,
    ) {
        if len == 0 {
            return;
        }
        // SAFETY: `blit` is an active MTLBlitCommandEncoder; ranges are validated in bounds.
        unsafe {
            let _: () = msg_send![
                blit,
                copyFromBuffer: src,
                sourceOffset: src_off,
                toBuffer: dst,
                destinationOffset: dst_off,
                size: len
            ];
        }
    }

    fn k1<T: Copy>(
        enc: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        bufs: &[Buf<'_>],
        p: &T,
        g: (usize, usize),
        tw: usize,
    ) {
        dispatch(enc, pso, bufs, Some(p), sz(g.0, g.1), sz(tw, 1));
    }

    fn dispatch<T: Copy>(
        enc: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        bufs: &[&ProtocolObject<dyn MTLBuffer>],
        params: Option<&T>,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: `enc` is an active MTLComputeCommandEncoder; all buffers/PSOs outlive commit.
        unsafe {
            let _: () = msg_send![enc, setComputePipelineState: pso];
            for (i, b) in bufs.iter().enumerate() {
                let _: () = msg_send![enc, setBuffer: *b, offset: 0_usize, atIndex: i];
            }
            if let Some(p) = params {
                let ptr = core::ptr::from_ref(p).cast::<c_void>();
                let _: () = msg_send![
                    enc, setBytes: ptr, length: core::mem::size_of::<T>(), atIndex: bufs.len()
                ];
            }
            let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        }
    }

    /// Compact GPU snapshot of a Gemma 4 prefix covering ONLY the `n_layer_kv` KV layers.
    pub struct Gemma4PrefixSnapshot {
        prefix_len: usize,
        domain_id: u64,
        swa_slots: usize,
        layout: [usize; 5],        // [num_swa, num_glob, num_kvh, hd_swa, hd_glob]
        bufs: [Option<MtlBuf>; 4], // [swa_k, swa_v, glob_k, glob_v]
        bytes: [usize; 2],         // [swa_bytes, glob_bytes]
        zeroized: bool,
    }

    // SAFETY: All MTLBuffers inside Gemma4PrefixSnapshot are exclusively owned.
    unsafe impl Send for Gemma4PrefixSnapshot {}

    impl core::fmt::Debug for Gemma4PrefixSnapshot {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("Gemma4PrefixSnapshot")
                .field("prefix_len", &self.prefix_len)
                .field("domain_id", &self.domain_id)
                .field("approx_bytes", &self.approx_bytes())
                .field("zeroized", &self.zeroized)
                .finish()
        }
    }

    impl Gemma4PrefixSnapshot {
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
                && (target_len == self.prefix_len
                    || swa_kv_cap == 0
                    || self.prefix_len <= swa_kv_cap)
        }
        pub fn zeroize_now(&mut self) {
            if self.zeroized {
                return;
            }
            for (idx, b) in self.bufs.iter().enumerate() {
                if let Some(buf) = b {
                    zero_buf(buf, self.bytes[idx / 2]);
                }
            }
            self.zeroized = true;
        }
    }

    impl Drop for Gemma4PrefixSnapshot {
        fn drop(&mut self) {
            self.zeroize_now();
        }
    }

    /// Single-command-buffer GPU-resident Gemma 4 inference session on Apple Silicon Metal.
    pub struct MetalResidentGemma4Session {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        psos: Gemma4Pipelines,
        config: Gemma4ResidentConfig,
        token_embd: GpuMat,
        output_head: Option<GpuMat>,
        output_norm: MtlBuf,
        per_layer_model_proj: Option<GpuMat>,
        per_layer_proj_norm: Option<MtlBuf>,
        inv_freqs_swa: MtlBuf,
        inv_freqs_global: MtlBuf,
        layers: Vec<GpuLayer>,
        kv_caches: Vec<GpuKv>,
        scratch: ScratchBufs,
        swa_kv_cap: usize,
        global_kv_cap: usize,
        seq_pos: usize,
        resident_bytes: usize,
    }

    // SAFETY: Session is accessed under exclusive `&mut self`.
    unsafe impl Send for MetalResidentGemma4Session {}

    fn build_psos(
        dev: &ProtocolObject<dyn MTLDevice>,
        lib: &ProtocolObject<dyn objc2_metal::MTLLibrary>,
    ) -> Result<Gemma4Pipelines, String> {
        let p = |n: &str| pipeline_from_library(dev, lib, n).map_err(|e| format!("PSO {n}: {e}"));
        Ok(Gemma4Pipelines {
            gemv: load_quant_psos(dev, lib, "tv_g4_gemv")?,
            gemm_m: load_quant_psos(dev, lib, "tv_g4_gemm_m")?,
            ffn_geglu: load_quant_psos(dev, lib, "tv_g4_ffn_geglu")?,
            embed: load_quant_psos(dev, lib, "tv_g4_embed")?,
            ffn_geglu_m_q4_0: p("tv_g4_ffn_geglu_m_q4_0")?,
            ple_norm_add: p("tv_g4_ple_norm_add")?,
            rmsnorm: p("tv_g4_rmsnorm")?,
            rmsnorm_residual_add_scale: p("tv_g4_rmsnorm_residual_add_scale")?,
            geglu_mul_ple: p("tv_g4_geglu_mul_ple")?,
            geglu_mul: p("tv_g4_geglu_mul")?,
            qkv_norm_rope_kv_store: p("tv_g4_qkv_norm_rope_kv_store")?,
            attn_decode: p("tv_g4_attn_decode")?,
            attn_splitkv_stage1: p("tv_g4_attn_splitkv_stage1")?,
            attn_splitkv_reduce: p("tv_g4_attn_splitkv_reduce")?,
            softcap: p("tv_g4_softcap")?,
            argmax_stage1: p("tv_g4_argmax_stage1")?,
            argmax_stage2: p("tv_g4_argmax_stage2")?,
        })
    }

    impl MetalResidentGemma4Session {
        pub fn new(upload: Gemma4ModelUpload) -> Result<Self, String> {
            validate_gemma4_upload(&upload)?;
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "MTLCreateSystemDefaultDevice returned nil".to_string())?;
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "MTLDevice::newCommandQueue returned nil".to_string())?;
            let lib = compile_library(&device, MSL_GEMMA4_KERNELS)
                .map_err(|e| format!("compile Gemma4 MSL: {e}"))?;
            let psos = build_psos(&device, &lib)?;

            let c = upload.config;
            let mut total_bytes = 0_usize;
            let token_embd = up_mat(&device, &upload.token_embd)?;
            total_bytes += token_embd.byte_len;
            let output_head = up_mat_opt(&device, upload.output_head.as_ref(), &mut total_bytes)?;
            let output_norm = up_f32(&device, &upload.output_norm)?;
            let per_layer_model_proj = up_mat_opt(
                &device,
                upload.per_layer_model_proj.as_ref(),
                &mut total_bytes,
            )?;
            let per_layer_proj_norm = up_f32_opt(&device, upload.per_layer_proj_norm.as_ref())?;

            let inv_swa = compute_gemma4_inv_freqs_f32(
                c.head_dim_swa,
                c.rope_freq_base_swa,
                c.max_seq_len,
                None,
                false,
            );
            let inv_glob = compute_gemma4_inv_freqs_f32(
                c.head_dim_global,
                c.rope_freq_base_global,
                c.max_seq_len,
                c.rope_freqs_global.as_deref(),
                true,
            );
            let (inv_freqs_swa, inv_freqs_global) =
                (up_f32(&device, &inv_swa)?, up_f32(&device, &inv_glob)?);

            let mut layers = Vec::with_capacity(c.num_layers);
            for (l, lu) in upload.layers.iter().enumerate() {
                let is_swa = c.is_swa[l];
                let head_dim = if is_swa {
                    c.head_dim_swa
                } else {
                    c.head_dim_global
                };
                let mut up_m = |m: &Gemma4QuantMatrixUpload| -> Result<GpuMat, String> {
                    let g = up_mat(&device, m)?;
                    total_bytes += g.byte_len;
                    Ok(g)
                };
                let (wq, wo) = (up_m(&lu.wq)?, up_m(&lu.wo)?);
                let (ffn_gate, ffn_up, ffn_down) =
                    (up_m(&lu.ffn_gate)?, up_m(&lu.ffn_up)?, up_m(&lu.ffn_down)?);
                layers.push(GpuLayer {
                    is_swa,
                    head_dim,
                    kv_source: c.kv_source[l],
                    attn_norm: up_f32(&device, &lu.attn_norm)?,
                    wq,
                    wk: up_mat_opt(&device, lu.wk.as_ref(), &mut total_bytes)?,
                    wv: up_mat_opt(&device, lu.wv.as_ref(), &mut total_bytes)?,
                    wo,
                    attn_q_norm: up_f32(&device, &lu.attn_q_norm)?,
                    attn_k_norm: up_f32_opt(&device, lu.attn_k_norm.as_ref())?,
                    post_attention_norm: up_f32(&device, &lu.post_attention_norm)?,
                    ffn_norm: up_f32(&device, &lu.ffn_norm)?,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    post_ffw_norm: up_f32(&device, &lu.post_ffw_norm)?,
                    inp_gate: up_mat_opt(&device, lu.inp_gate.as_ref(), &mut total_bytes)?,
                    proj: up_mat_opt(&device, lu.proj.as_ref(), &mut total_bytes)?,
                    post_norm: up_f32_opt(&device, lu.post_norm.as_ref())?,
                    layer_output_scale: lu.layer_output_scale,
                });
            }

            let swa_kv_cap = if c.sliding_window > 0 {
                c.sliding_window + GEMMA4_MAX_PREFILL_BATCH
            } else {
                0
            };
            let global_kv_cap = initial_kv_capacity_for_1m(c.max_seq_len);
            let mut kv_caches = Vec::with_capacity(c.n_layer_kv);
            for &is_swa in &c.is_swa[..c.n_layer_kv] {
                let hd = if is_swa {
                    c.head_dim_swa
                } else {
                    c.head_dim_global
                };
                let cap = if is_swa { swa_kv_cap } else { global_kv_cap };
                let kv_bytes = c
                    .num_kv_heads
                    .checked_mul(cap)
                    .and_then(|v| v.checked_mul(hd * 2))
                    .ok_or_else(|| "KV cache byte size overflow".to_string())?;
                total_bytes += kv_bytes * 2;
                kv_caches.push(GpuKv {
                    k: alloc_zeroed(&device, kv_bytes)?,
                    v: alloc_zeroed(&device, kv_bytes)?,
                    is_swa,
                    head_dim: hd,
                    kv_bytes,
                });
            }

            let mk_s = |elems: usize| alloc_zeroed(&device, elems * 4);
            let max_hd = c.head_dim_swa.max(c.head_dim_global);
            let (max_q, max_kv, b) = (
                c.num_q_heads * max_hd,
                c.num_kv_heads * max_hd,
                GEMMA4_MAX_PREFILL_BATCH,
            );
            let ple_t = c.num_layers.saturating_mul(c.ple_dim).max(1);
            let scratch = ScratchBufs {
                token_ids: mk_s(b)?,
                h: mk_s(b * c.hidden_dim)?,
                x_norm: mk_s(b * c.hidden_dim)?,
                branch: mk_s(b * c.hidden_dim)?,
                q_cur: mk_s(b * max_q)?,
                k_cur: mk_s(b * max_kv)?,
                v_cur: mk_s(b * max_kv)?,
                q_rot: mk_s(b * max_q)?,
                attn_ctx: mk_s(b * max_q)?,
                ffn_mid: mk_s(b * c.ffn_dim)?,
                ffn_up_tmp: mk_s(b * c.ffn_dim)?,
                ple_proj: mk_s(b * ple_t)?,
                ple_tok: mk_s(b * ple_t)?,
                inp_ple: mk_s(b * ple_t)?,
                ple_gate: mk_s(b * c.ple_dim.max(1))?,
                split_m: mk_s(c.num_q_heads * SPLITKV_MAX_SPLITS)?,
                split_l: mk_s(c.num_q_heads * SPLITKV_MAX_SPLITS)?,
                split_o: mk_s(c.num_q_heads * SPLITKV_MAX_SPLITS * max_hd)?,
                logits: mk_s(c.vocab_size)?,
                argmax_s1_vals: mk_s(256)?,
                argmax_s1_idxs: mk_s(256)?,
                argmax_out: mk_s(4)?,
            };

            Ok(Self {
                device,
                queue,
                psos,
                config: c,
                token_embd,
                output_head,
                output_norm,
                per_layer_model_proj,
                per_layer_proj_norm,
                inv_freqs_swa,
                inv_freqs_global,
                layers,
                kv_caches,
                scratch,
                swa_kv_cap,
                global_kv_cap,
                seq_pos: 0,
                resident_bytes: total_bytes,
            })
        }

        pub fn reset_state(&mut self) {
            for kv in &self.kv_caches {
                zero_buf(&kv.k, kv.kv_bytes);
                zero_buf(&kv.v, kv.kv_bytes);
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
        pub const fn current_global_kv_cap(&self) -> usize {
            self.global_kv_cap
        }
        #[must_use]
        pub const fn resident_bytes(&self) -> usize {
            self.resident_bytes
        }
        #[must_use]
        pub const fn swa_kv_cap(&self) -> usize {
            self.swa_kv_cap
        }

        fn run_enc<F: FnOnce(&AnyObject)>(
            &self,
            label: &str,
            is_blit: bool,
            f: F,
        ) -> Result<(), String> {
            let cmd = self
                .queue
                .commandBuffer()
                .ok_or_else(|| format!("commandBuffer nil during {label}"))?;
            // SAFETY: Valid MTLCommandBuffer returning autoreleased compute/blit encoder.
            let enc: Option<Retained<AnyObject>> = unsafe {
                if is_blit {
                    msg_send![&*cmd, blitCommandEncoder]
                } else {
                    msg_send![&*cmd, computeCommandEncoder]
                }
            };
            let enc = enc.ok_or_else(|| format!("commandEncoder nil during {label}"))?;
            f(&enc);
            // SAFETY: `enc` is an active MTLCommandEncoder.
            unsafe {
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd.commit();
            cmd.waitUntilCompleted();
            check_command_buffer_status(&cmd).map_err(|e| format!("{label}: {e}"))
        }

        fn ensure_global_kv_capacity(&mut self, needed: usize) -> Result<(), String> {
            if needed <= self.global_kv_cap {
                return Ok(());
            }
            let new_cap =
                next_growing_kv_capacity(self.global_kv_cap, needed, self.config.max_seq_len)
                    .map_err(|e| format!("grow Global KV: {e}"))?;
            let (old_cap, n_kvh, hd) = (
                self.global_kv_cap,
                self.config.num_kv_heads,
                self.config.head_dim_global,
            );
            let new_bytes = n_kvh
                .checked_mul(new_cap)
                .and_then(|v| v.checked_mul(hd))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| "grown Global KV overflow".to_string())?;
            let mut reps = Vec::new();
            for (l, kv) in self.kv_caches.iter().enumerate() {
                if !kv.is_swa {
                    reps.push((
                        l,
                        alloc_zeroed(&self.device, new_bytes)?,
                        alloc_zeroed(&self.device, new_bytes)?,
                    ));
                }
            }
            if self.seq_pos > 0 && !reps.is_empty() {
                let copy_bytes = self.seq_pos * hd * 2;
                let kvs = &self.kv_caches;
                self.run_enc("KV growth", true, |blit| {
                    for (l, nk, nv) in &reps {
                        for kvh in 0..n_kvh {
                            let (so, do_) = (kvh * old_cap * hd * 2, kvh * new_cap * hd * 2);
                            blit_copy(blit, &kvs[*l].k, so, nk, do_, copy_bytes);
                            blit_copy(blit, &kvs[*l].v, so, nv, do_, copy_bytes);
                        }
                    }
                })?;
            }
            for (l, nk, nv) in reps {
                let old_bytes = self.kv_caches[l].kv_bytes;
                self.resident_bytes = self
                    .resident_bytes
                    .saturating_sub(old_bytes * 2)
                    .saturating_add(new_bytes * 2);
                self.kv_caches[l].k = nk;
                self.kv_caches[l].v = nv;
                self.kv_caches[l].kv_bytes = new_bytes;
            }
            self.global_kv_cap = new_cap;
            Ok(())
        }

        fn enc_gemv(
            &self,
            enc: &AnyObject,
            x: Buf<'_>,
            mat: &GpuMat,
            out: Buf<'_>,
            od: Option<usize>,
            m: usize,
        ) {
            let od = od.unwrap_or(mat.out_dim);
            let p = [
                mat.in_dim as u32,
                od as u32,
                mat.kind.blocks_per_row(mat.in_dim) as u32,
                m as u32,
            ];
            let (pso, gw) = if m == 1 {
                (&self.psos.gemv[mat.kind as usize], od.div_ceil(4))
            } else {
                (&self.psos.gemm_m[mat.kind as usize], od.div_ceil(2))
            };
            dispatch(
                enc,
                pso,
                &[x, &*mat.buf, out],
                Some(&p),
                sz(gw, 1),
                sz(32, 2),
            );
        }

        fn enc_ffn_geglu(
            &self,
            enc: &AnyObject,
            x: Buf<'_>,
            gate: &GpuMat,
            up: &GpuMat,
            out: Buf<'_>,
            m: usize,
        ) {
            let p = [
                gate.in_dim as u32,
                gate.out_dim as u32,
                gate.kind.blocks_per_row(gate.in_dim) as u32,
                m as u32,
            ];
            let g = sz(gate.out_dim.div_ceil(2), 1);
            if m == 1 && gate.kind == up.kind {
                let pso = &self.psos.ffn_geglu[gate.kind as usize];
                dispatch(
                    enc,
                    pso,
                    &[x, &*gate.buf, &*up.buf, out],
                    Some(&p),
                    g,
                    sz(32, 2),
                );
            } else if m > 1
                && gate.kind == Gemma4QuantKind::Q4_0
                && up.kind == Gemma4QuantKind::Q4_0
            {
                let pso = &self.psos.ffn_geglu_m_q4_0;
                dispatch(
                    enc,
                    pso,
                    &[x, &*gate.buf, &*up.buf, out],
                    Some(&p),
                    g,
                    sz(32, 2),
                );
            } else {
                self.enc_gemv(enc, x, gate, out, None, m);
                self.enc_gemv(enc, x, up, &self.scratch.ffn_up_tmp, None, m);
                let total = m * gate.out_dim;
                let vp = [total as u32, 0, 0, 0];
                let bufs: [Buf<'_>; 2] = [out, &*self.scratch.ffn_up_tmp];
                k1(
                    enc,
                    &self.psos.geglu_mul,
                    &bufs,
                    &vp,
                    (total.div_ceil(256), 1),
                    256,
                );
            }
        }

        fn enc_norm(&self, enc: &AnyObject, x: Buf<'_>, w: Buf<'_>, out: Buf<'_>, m: usize) {
            let p = [
                self.config.hidden_dim as u32,
                m as u32,
                self.config.rms_eps.to_bits(),
                1.0_f32.to_bits(),
            ];
            k1(enc, &self.psos.rmsnorm, &[x, w, out], &p, (m, 1), 256);
        }

        fn enc_res_add(&self, enc: &AnyObject, w: Buf<'_>, m: usize, sc: f32) {
            let p = [
                self.config.hidden_dim as u32,
                m as u32,
                self.config.rms_eps.to_bits(),
                sc.to_bits(),
            ];
            let bufs: [Buf<'_>; 3] = [&*self.scratch.h, &*self.scratch.branch, w];
            k1(
                enc,
                &self.psos.rmsnorm_residual_add_scale,
                &bufs,
                &p,
                (m, 1),
                256,
            );
        }

        fn encode_forward_layers(
            &self,
            enc: &AnyObject,
            start_pos: usize,
            m: usize,
            active_layers: usize,
        ) {
            let (c, s, p) = (&self.config, &self.scratch, &self.psos);
            let emb_p = [
                c.hidden_dim as u32,
                self.token_embd.kind.blocks_per_row(c.hidden_dim) as u32,
                m as u32,
                (c.hidden_dim as f32).sqrt().to_bits(),
            ];
            let b_emb: [Buf<'_>; 3] = [&*self.token_embd.buf, &*s.token_ids, &*s.h];
            let g_emb = (c.hidden_dim.div_ceil(256), m);
            k1(
                enc,
                &p.embed[self.token_embd.kind as usize],
                &b_emb,
                &emb_p,
                g_emb,
                256,
            );

            if c.ple_dim > 0 {
                if let (Some(proj), Some(pn)) =
                    (&self.per_layer_model_proj, &self.per_layer_proj_norm)
                {
                    let act_ple = active_layers * c.ple_dim;
                    self.enc_gemv(enc, &s.h, proj, &s.ple_proj, Some(act_ple), m);
                    let is2 = core::f32::consts::FRAC_1_SQRT_2;
                    let ple_p = [
                        active_layers as u32,
                        c.ple_dim as u32,
                        m as u32,
                        (c.rms_eps * c.hidden_dim as f32).to_bits(),
                        is2.to_bits(),
                        ((c.ple_dim as f32).sqrt() * is2).to_bits(),
                        0,
                        0,
                    ];
                    let bp: [Buf<'_>; 4] = [&*s.ple_proj, &*s.ple_tok, &**pn, &*s.inp_ple];
                    k1(enc, &p.ple_norm_add, &bp, &ple_p, (active_layers, m), 256);
                }
            }

            for l in 0..active_layers {
                let ly = &self.layers[l];
                let owns_kv = l < c.n_layer_kv;
                let kv = &self.kv_caches[if owns_kv { l } else { ly.kv_source }];
                let kv_cap = if ly.is_swa {
                    self.swa_kv_cap
                } else {
                    self.global_kv_cap
                };
                let inv_f: Buf<'_> = if ly.is_swa {
                    &*self.inv_freqs_swa
                } else {
                    &*self.inv_freqs_global
                };

                self.enc_norm(enc, &s.h, &ly.attn_norm, &s.x_norm, m);
                self.enc_gemv(enc, &s.x_norm, &ly.wq, &s.q_cur, None, m);
                if owns_kv {
                    if let Some(ref wk) = ly.wk {
                        self.enc_gemv(enc, &s.x_norm, wk, &s.k_cur, None, m);
                    }
                    if let Some(ref wv) = ly.wv {
                        self.enc_gemv(enc, &s.x_norm, wv, &s.v_cur, None, m);
                    }
                }
                let v_in: Buf<'_> = if ly.wv.is_some() {
                    &*s.v_cur
                } else {
                    &*s.k_cur
                };
                let kn: Buf<'_> = ly.attn_k_norm.as_deref().unwrap_or(&*ly.attn_q_norm);
                let win = c.sliding_window.max(1) as u32;
                let qkv_p = [
                    c.num_q_heads as u32,
                    c.num_kv_heads as u32,
                    ly.head_dim as u32,
                    start_pos as u32,
                    kv_cap as u32,
                    u32::from(ly.is_swa),
                    win,
                    u32::from(owns_kv),
                    m as u32,
                    c.rms_eps.to_bits(),
                    0,
                    0,
                ];
                let tg_h = c.num_q_heads + if owns_kv { c.num_kv_heads } else { 0 };
                let bq: [Buf<'_>; 9] = [
                    &*s.q_cur,
                    &*s.k_cur,
                    v_in,
                    &*ly.attn_q_norm,
                    kn,
                    inv_f,
                    &*s.q_rot,
                    &*kv.k,
                    &*kv.v,
                ];
                k1(enc, &p.qkv_norm_rope_kv_store, &bq, &qkv_p, (tg_h, m), 256);

                let splitkv = m == 1
                    && !ly.is_swa
                    && start_pos >= SPLITKV_THRESHOLD
                    && (ly.head_dim & 3) == 0
                    && ly.head_dim <= 512;
                let n_sp = if splitkv {
                    ((start_pos + 1) / 256).clamp(4, SPLITKV_MAX_SPLITS)
                } else {
                    1
                };
                let mut ap = qkv_p;
                ap[7] = m as u32;
                ap[8] = n_sp as u32;
                ap[9] = 0;
                if splitkv {
                    let b1: [Buf<'_>; 6] = [
                        &*s.q_rot,
                        &*kv.k,
                        &*kv.v,
                        &*s.split_m,
                        &*s.split_l,
                        &*s.split_o,
                    ];
                    k1(
                        enc,
                        &p.attn_splitkv_stage1,
                        &b1,
                        &ap,
                        (c.num_q_heads, n_sp),
                        128,
                    );
                    let b2: [Buf<'_>; 4] = [&*s.split_m, &*s.split_l, &*s.split_o, &*s.attn_ctx];
                    k1(
                        enc,
                        &p.attn_splitkv_reduce,
                        &b2,
                        &ap,
                        (c.num_q_heads, 1),
                        256,
                    );
                } else {
                    let ba: [Buf<'_>; 4] = [&*s.q_rot, &*kv.k, &*kv.v, &*s.attn_ctx];
                    k1(enc, &p.attn_decode, &ba, &ap, (c.num_q_heads, m), 128);
                }

                self.enc_gemv(enc, &s.attn_ctx, &ly.wo, &s.branch, None, m);
                self.enc_res_add(enc, &ly.post_attention_norm, m, 1.0);
                self.enc_norm(enc, &s.h, &ly.ffn_norm, &s.x_norm, m);
                self.enc_ffn_geglu(enc, &s.x_norm, &ly.ffn_gate, &ly.ffn_up, &s.ffn_mid, m);
                self.enc_gemv(enc, &s.ffn_mid, &ly.ffn_down, &s.branch, None, m);
                let has_ple = c.ple_dim > 0
                    && ly.inp_gate.is_some()
                    && ly.proj.is_some()
                    && ly.post_norm.is_some();
                let ffw_sc = if has_ple { 1.0 } else { ly.layer_output_scale };
                self.enc_res_add(enc, &ly.post_ffw_norm, m, ffw_sc);

                if has_ple {
                    if let (Some(ig), Some(pr), Some(pn)) = (&ly.inp_gate, &ly.proj, &ly.post_norm)
                    {
                        self.enc_gemv(enc, &s.h, ig, &s.ple_gate, None, m);
                        let pg_p = [c.ple_dim as u32, active_layers as u32, l as u32, m as u32];
                        let bp: [Buf<'_>; 2] = [&*s.ple_gate, &*s.inp_ple];
                        k1(
                            enc,
                            &p.geglu_mul_ple,
                            &bp,
                            &pg_p,
                            (c.ple_dim.div_ceil(256), m),
                            256,
                        );
                        self.enc_gemv(enc, &s.ple_gate, pr, &s.branch, None, m);
                        self.enc_res_add(enc, pn, m, ly.layer_output_scale);
                    }
                }
            }
        }

        pub fn prefill_tokens_batch(
            &mut self,
            token_ids: &[u32],
            ple_tok_rows: Option<&[f32]>,
        ) -> Result<(), String> {
            if token_ids.is_empty() {
                return Ok(());
            }
            if token_ids.len() > GEMMA4_MAX_PREFILL_BATCH {
                return Err(format!(
                    "prefill chunk {} > {GEMMA4_MAX_PREFILL_BATCH}",
                    token_ids.len()
                ));
            }
            let m = token_ids.len();
            let vocab = self.config.vocab_size as u32;
            if let Some(&bad) = token_ids.iter().find(|&&t| t >= vocab) {
                return Err(format!("token_id {bad} >= vocab_size {vocab}"));
            }
            let needed = self.seq_pos + m;
            self.ensure_global_kv_capacity(needed)?;
            write_slice(&self.scratch.token_ids, 0, token_ids);

            let active = self.config.n_layer_kv;
            if self.config.ple_dim > 0 {
                let (full_s, act_s) = (
                    self.config.num_layers * self.config.ple_dim,
                    active * self.config.ple_dim,
                );
                let rows =
                    ple_tok_rows.ok_or_else(|| "prefill requires ple_tok_rows".to_string())?;
                if rows.len() == m * full_s {
                    for i in 0..m {
                        write_slice(
                            &self.scratch.ple_tok,
                            i * act_s,
                            &rows[i * full_s..i * full_s + act_s],
                        );
                    }
                } else if rows.len() == m * act_s {
                    write_slice(&self.scratch.ple_tok, 0, rows);
                } else {
                    return Err(format!("ple_tok_rows len {} mismatch", rows.len()));
                }
            }
            self.run_enc("prefill batch", false, |enc| {
                self.encode_forward_layers(enc, self.seq_pos, m, active);
            })?;
            self.seq_pos = needed;
            Ok(())
        }

        fn step_token_inner(
            &mut self,
            token_id: u32,
            ple_tok_row: Option<&[f32]>,
            want_logits: bool,
        ) -> Result<(u32, Option<Vec<f32>>), String> {
            let vocab = self.config.vocab_size as u32;
            if token_id >= vocab {
                return Err(format!("token_id {token_id} >= vocab_size {vocab}"));
            }
            let needed = self.seq_pos + 1;
            self.ensure_global_kv_capacity(needed)?;
            write_slice(&self.scratch.token_ids, 0, &[token_id]);
            if self.config.ple_dim > 0 {
                let exp = self.config.num_layers * self.config.ple_dim;
                let row =
                    ple_tok_row.ok_or_else(|| "step_token requires ple_tok_row".to_string())?;
                if row.len() != exp {
                    return Err(format!("ple_tok_row len {} != {exp}", row.len()));
                }
                write_slice(&self.scratch.ple_tok, 0, row);
            }
            let pos = self.seq_pos;
            self.run_enc("step token", false, |enc| {
                let s = &self.scratch;
                self.encode_forward_layers(enc, pos, 1, self.config.num_layers);
                self.enc_norm(enc, &s.h, &self.output_norm, &s.x_norm, 1);
                let head = self.output_head.as_ref().unwrap_or(&self.token_embd);
                self.enc_gemv(enc, &s.x_norm, head, &s.logits, None, 1);
                if want_logits && self.config.final_logit_softcapping > 0.0 {
                    let sp = [vocab, self.config.final_logit_softcapping.to_bits(), 0, 0];
                    let gs = (self.config.vocab_size.div_ceil(256), 1);
                    k1(enc, &self.psos.softcap, &[&*s.logits], &sp, gs, 256);
                }
                if !want_logits {
                    let vp = [vocab, 0, 0, 0];
                    let b1: [Buf<'_>; 3] = [&*s.logits, &*s.argmax_s1_vals, &*s.argmax_s1_idxs];
                    k1(enc, &self.psos.argmax_stage1, &b1, &vp, (256, 1), 256);
                    let b2: [Buf<'_>; 3] = [&*s.argmax_s1_vals, &*s.argmax_s1_idxs, &*s.argmax_out];
                    dispatch::<[u32; 4]>(
                        enc,
                        &self.psos.argmax_stage2,
                        &b2,
                        None,
                        sz(1, 1),
                        sz(256, 1),
                    );
                }
            })?;
            self.seq_pos = needed;
            if want_logits {
                let logits =
                    read_shared_output_buffer(&self.scratch.logits, self.config.vocab_size)
                        .map_err(|e| format!("read logits: {e}"))?;
                Ok((0, Some(logits)))
            } else {
                let id = read_shared_u32_scalar(&self.scratch.argmax_out)
                    .map_err(|e| format!("read argmax: {e}"))?;
                Ok((id, None))
            }
        }

        pub fn step_token_argmax(
            &mut self,
            token_id: u32,
            ple_tok_row: Option<&[f32]>,
        ) -> Result<u32, String> {
            Ok(self.step_token_inner(token_id, ple_tok_row, false)?.0)
        }

        pub fn step_token_logits(
            &mut self,
            token_id: u32,
            ple_tok_row: Option<&[f32]>,
        ) -> Result<Vec<f32>, String> {
            self.step_token_inner(token_id, ple_tok_row, true)?
                .1
                .ok_or_else(|| "step_token_logits returned no logits".to_string())
        }

        fn blit_kv_snapshot(
            &self,
            label: &str,
            bufs: &[Option<MtlBuf>; 4],
            copy_hb: [usize; 2],
            snap_stride: [usize; 2],
            to_snapshot: bool,
        ) -> Result<(), String> {
            let (swa_cap, glob_cap, n_kvh) = (
                self.swa_kv_cap,
                self.global_kv_cap,
                self.config.num_kv_heads,
            );
            let kvs = &self.kv_caches;
            self.run_enc(label, true, |blit| {
                let mut off = [0_usize; 2];
                for kv in kvs {
                    let (idx, cap) = if kv.is_swa {
                        (0, swa_cap)
                    } else {
                        (1, glob_cap)
                    };
                    if let (Some(sk), Some(sv)) = (&bufs[idx * 2], &bufs[idx * 2 + 1]) {
                        let cap_stride = cap * kv.head_dim * 2;
                        for kvh in 0..n_kvh {
                            let live_off = kvh * cap_stride;
                            if to_snapshot {
                                blit_copy(blit, &kv.k, live_off, sk, off[idx], copy_hb[idx]);
                                blit_copy(blit, &kv.v, live_off, sv, off[idx], copy_hb[idx]);
                            } else {
                                blit_copy(blit, sk, off[idx], &kv.k, live_off, copy_hb[idx]);
                                blit_copy(blit, sv, off[idx], &kv.v, live_off, copy_hb[idx]);
                            }
                            off[idx] += snap_stride[idx];
                        }
                    }
                }
            })
        }

        fn kv_layout(&self) -> [usize; 5] {
            let n_swa = self.kv_caches.iter().filter(|k| k.is_swa).count();
            [
                n_swa,
                self.kv_caches.len() - n_swa,
                self.config.num_kv_heads,
                self.config.head_dim_swa,
                self.config.head_dim_global,
            ]
        }

        pub fn snapshot_prefix(
            &self,
            prefix_len: usize,
            domain_id: u64,
        ) -> Result<Gemma4PrefixSnapshot, String> {
            if prefix_len == 0 || prefix_len > self.seq_pos {
                return Err(format!(
                    "invalid prefix_len {prefix_len} for seq_pos {}",
                    self.seq_pos
                ));
            }
            if self.swa_kv_cap > 0 && prefix_len < self.seq_pos && self.seq_pos > self.swa_kv_cap {
                return Err(
                    "cannot snapshot earlier prefix after SWA ring wrap; snapshot at boundary"
                        .to_string(),
                );
            }
            let layout = self.kv_layout();
            let swa_slots = if self.swa_kv_cap > 0 {
                prefix_len.min(self.swa_kv_cap)
            } else {
                0
            };
            let hb = [swa_slots * layout[3] * 2, prefix_len * layout[4] * 2];
            let bytes = [layout[0] * layout[2] * hb[0], layout[1] * layout[2] * hb[1]];
            let mk = |len: usize| {
                (len > 0)
                    .then(|| alloc_zeroed(&self.device, len))
                    .transpose()
            };
            let bufs = [mk(bytes[0])?, mk(bytes[0])?, mk(bytes[1])?, mk(bytes[1])?];
            self.blit_kv_snapshot("prefix snapshot", &bufs, hb, hb, true)?;
            Ok(Gemma4PrefixSnapshot {
                prefix_len,
                domain_id,
                swa_slots,
                layout,
                bufs,
                bytes,
                zeroized: false,
            })
        }

        pub fn restore_prefix_len(
            &mut self,
            snap: &Gemma4PrefixSnapshot,
            target_len: usize,
            expected_domain_id: u64,
        ) -> Result<usize, String> {
            if snap.zeroized {
                return Err("cannot restore zeroized Gemma4PrefixSnapshot".to_string());
            }
            if snap.domain_id != expected_domain_id {
                return Err(format!(
                    "cross-domain restore denied: {} != {expected_domain_id}",
                    snap.domain_id
                ));
            }
            if snap.layout != self.kv_layout() {
                return Err("Gemma4PrefixSnapshot layout mismatch".to_string());
            }
            if !snap.can_partial_restore(target_len, self.swa_kv_cap) {
                return Err(format!(
                    "cannot restore prefix len {target_len} from snapshot len {} (swa_cap {})",
                    snap.prefix_len, self.swa_kv_cap
                ));
            }
            self.seq_pos = 0;
            self.ensure_global_kv_capacity(target_len)?;
            let swa_copy = if self.swa_kv_cap > 0 {
                target_len.min(self.swa_kv_cap)
            } else {
                0
            };
            let copy_hb = [
                swa_copy * self.config.head_dim_swa * 2,
                target_len * self.config.head_dim_global * 2,
            ];
            let snap_stride = [
                snap.swa_slots * self.config.head_dim_swa * 2,
                snap.prefix_len * self.config.head_dim_global * 2,
            ];
            self.blit_kv_snapshot("prefix restore", &snap.bufs, copy_hb, snap_stride, false)?;
            self.seq_pos = target_len;
            Ok(target_len)
        }

        pub fn restore_prefix(
            &mut self,
            snap: &Gemma4PrefixSnapshot,
            expected_domain_id: u64,
        ) -> Result<usize, String> {
            self.restore_prefix_len(snap, snap.prefix_len, expected_domain_id)
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use super::{Gemma4ModelUpload, validate_gemma4_upload};
    const STUB_ERR: &str = "MetalResidentGemma4Session requires macOS/iOS with feature = \"metal\"";

    #[derive(Debug)]
    pub struct Gemma4PrefixSnapshot;
    impl Gemma4PrefixSnapshot {
        #[must_use]
        pub const fn prefix_len(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn domain_id(&self) -> u64 {
            0
        }
        #[must_use]
        pub const fn approx_bytes(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn can_partial_restore(&self, _: usize, _: usize) -> bool {
            false
        }
        pub fn zeroize_now(&mut self) {}
    }

    pub struct MetalResidentGemma4Session;
    impl MetalResidentGemma4Session {
        pub fn new(upload: Gemma4ModelUpload) -> Result<Self, String> {
            validate_gemma4_upload(&upload)?;
            Err(STUB_ERR.to_string())
        }
        pub fn reset_state(&mut self) {}
        #[must_use]
        pub const fn seq_pos(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn max_seq_len(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn current_global_kv_cap(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn resident_bytes(&self) -> usize {
            0
        }
        #[must_use]
        pub const fn swa_kv_cap(&self) -> usize {
            0
        }
        pub fn prefill_tokens_batch(&mut self, _: &[u32], _: Option<&[f32]>) -> Result<(), String> {
            Err(STUB_ERR.to_string())
        }
        pub fn step_token_argmax(&mut self, _: u32, _: Option<&[f32]>) -> Result<u32, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn step_token_logits(&mut self, _: u32, _: Option<&[f32]>) -> Result<Vec<f32>, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn snapshot_prefix(&self, _: usize, _: u64) -> Result<Gemma4PrefixSnapshot, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn restore_prefix_len(
            &mut self,
            _: &Gemma4PrefixSnapshot,
            _: usize,
            _: u64,
        ) -> Result<usize, String> {
            Err(STUB_ERR.to_string())
        }
        pub fn restore_prefix(
            &mut self,
            _: &Gemma4PrefixSnapshot,
            _: u64,
        ) -> Result<usize, String> {
            Err(STUB_ERR.to_string())
        }
    }
}

pub use imp::{Gemma4PrefixSnapshot, MetalResidentGemma4Session};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_inv_freqs_applies_proportional_rope_divisors() {
        let mut divs = vec![1.0_f32; 256];
        divs[64..].fill(1e30_f32);
        let inv = compute_gemma4_inv_freqs_f32(512, 1_000_000.0, 131_072, Some(&divs), false);
        assert_eq!(inv.len(), 256);
        assert!(
            (inv[0] - 1.0).abs() < 1e-6 && inv[63] > 1e-3 && inv[64] < 1e-25 && inv[255] < 1e-25
        );
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn mat_f32(in_dim: usize, out_dim: usize, seed: usize, sc: f32) -> Gemma4QuantMatrixUpload {
        let mut raw = Vec::with_capacity(out_dim * in_dim * 4);
        for i in 0..(out_dim * in_dim) {
            let v = (((i * 37 + seed * 19 + 7) % 97) as f32 - 48.0) * sc;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind: Gemma4QuantKind::F32,
            raw_bytes: raw,
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
        let ms: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, &a)| (f64::from(a) * inv * w.map_or(1.0, |ww| f64::from(ww[i]))) as f32)
            .collect()
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn mv(x: &[f32], m: &Gemma4QuantMatrixUpload) -> Vec<f32> {
        let w: Vec<f32> = m
            .raw_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        (0..m.out_dim)
            .map(|r| {
                let row = &w[r * m.in_dim..(r + 1) * m.in_dim];
                row.iter()
                    .zip(x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>() as f32
            })
            .collect()
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn norm_rope(
        buf: &mut [f32],
        n_h: usize,
        hd: usize,
        w: Option<&[f32]>,
        eps: f32,
        pos: usize,
        inv: Option<&[f32]>,
    ) {
        for hi in 0..n_h {
            let sl = &mut buf[hi * hd..(hi + 1) * hd];
            sl.copy_from_slice(&rms(sl, w, eps));
            if let Some(iv) = inv {
                let half = hd / 2;
                for i in 0..half {
                    let (sn, cs) = ((pos as f64) * f64::from(iv[i])).sin_cos();
                    let (x0, x1) = (f64::from(sl[i]), f64::from(sl[i + half]));
                    sl[i] = (x0 * cs - x1 * sn) as f32;
                    sl[i + half] = (x0 * sn + x1 * cs) as f32;
                }
            }
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn gelu(x: f32) -> f32 {
        let xf = f64::from(x);
        (0.5 * xf * (1.0 + (0.797_884_560_802_865_4_f64 * (xf + 0.044715 * xf.powi(3))).tanh()))
            as f32
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn add_sc(dst: &mut [f32], src: &[f32], sc: f32) {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = (*d + s) * sc;
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn max_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn cpu_ref(u: &Gemma4ModelUpload, toks: &[u32], ple: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let c = &u.config;
        let inv_s = compute_gemma4_inv_freqs_f32(
            c.head_dim_swa,
            c.rope_freq_base_swa,
            c.max_seq_len,
            None,
            false,
        );
        let inv_g = compute_gemma4_inv_freqs_f32(
            c.head_dim_global,
            c.rope_freq_base_global,
            c.max_seq_len,
            c.rope_freqs_global.as_deref(),
            false,
        );
        let emb: Vec<f32> = u
            .token_embd
            .raw_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let (mut ck, mut cv) = (
            vec![Vec::<Vec<f32>>::new(); c.n_layer_kv],
            vec![Vec::<Vec<f32>>::new(); c.n_layer_kv],
        );
        let (is2, mut out) = (core::f32::consts::FRAC_1_SQRT_2, Vec::new());
        for (pos, &tok) in toks.iter().enumerate() {
            let t0 = (tok as usize) * c.hidden_dim;
            let mut h: Vec<f32> = emb[t0..t0 + c.hidden_dim]
                .iter()
                .map(|&v| v * (c.hidden_dim as f32).sqrt())
                .collect();
            let rp = mv(&h, u.per_layer_model_proj.as_ref().unwrap());
            let mut inp_ple = vec![0.0_f32; c.num_layers * c.ple_dim];
            for l in 0..c.num_layers {
                let pn = rms(
                    &rp[l * c.ple_dim..(l + 1) * c.ple_dim],
                    u.per_layer_proj_norm.as_deref(),
                    c.rms_eps * c.hidden_dim as f32,
                );
                for i in 0..c.ple_dim {
                    inp_ple[l * c.ple_dim + i] =
                        pn[i] * is2 + ple[pos][l * c.ple_dim + i] * (c.ple_dim as f32).sqrt() * is2;
                }
            }
            for (l, ly) in u.layers.iter().enumerate() {
                let swa = c.is_swa[l];
                let (hd, iv) = if swa {
                    (c.head_dim_swa, &inv_s)
                } else {
                    (c.head_dim_global, &inv_g)
                };
                let x = rms(&h, Some(&ly.attn_norm), c.rms_eps);
                let mut q = mv(&x, &ly.wq);
                norm_rope(
                    &mut q,
                    c.num_q_heads,
                    hd,
                    Some(&ly.attn_q_norm),
                    c.rms_eps,
                    pos,
                    Some(iv),
                );
                if l < c.n_layer_kv {
                    let mut k = mv(&x, ly.wk.as_ref().unwrap());
                    let mut v = mv(&x, ly.wv.as_ref().unwrap());
                    norm_rope(
                        &mut k,
                        c.num_kv_heads,
                        hd,
                        ly.attn_k_norm.as_deref(),
                        c.rms_eps,
                        pos,
                        Some(iv),
                    );
                    norm_rope(&mut v, c.num_kv_heads, hd, None, c.rms_eps, pos, None);
                    ck[l].push(k);
                    cv[l].push(v);
                }
                let src = c.kv_source[l];
                let st = if swa {
                    pos.saturating_sub(c.sliding_window - 1)
                } else {
                    0
                };
                let mut ctx = vec![0.0_f32; c.num_q_heads * hd];
                for qh in 0..c.num_q_heads {
                    let kh = qh / (c.num_q_heads / c.num_kv_heads);
                    let qsl = &q[qh * hd..(qh + 1) * hd];
                    let mut sc = Vec::with_capacity(pos + 1 - st);
                    for k_row in &ck[src][st..=pos] {
                        let ksl = &k_row[kh * hd..(kh + 1) * hd];
                        sc.push(
                            qsl.iter()
                                .zip(ksl)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum::<f64>(),
                        );
                    }
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|&v| (v - mx).exp()).collect();
                    let den: f64 = ex.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for (i, &e) in ex.iter().enumerate() {
                            acc += (e / den) * f64::from(cv[src][st + i][kh * hd + d]);
                        }
                        ctx[qh * hd + d] = acc as f32;
                    }
                }
                add_sc(
                    &mut h,
                    &rms(&mv(&ctx, &ly.wo), Some(&ly.post_attention_norm), c.rms_eps),
                    1.0,
                );
                let fi = rms(&h, Some(&ly.ffn_norm), c.rms_eps);
                let mid: Vec<f32> = mv(&fi, &ly.ffn_gate)
                    .into_iter()
                    .zip(mv(&fi, &ly.ffn_up))
                    .map(|(g, v)| gelu(g) * v)
                    .collect();
                add_sc(
                    &mut h,
                    &rms(&mv(&mid, &ly.ffn_down), Some(&ly.post_ffw_norm), c.rms_eps),
                    1.0,
                );
                let ig = mv(&h, ly.inp_gate.as_ref().unwrap());
                let pm: Vec<f32> = ig
                    .into_iter()
                    .enumerate()
                    .map(|(i, g)| gelu(g) * inp_ple[l * c.ple_dim + i])
                    .collect();
                let pr = mv(&pm, ly.proj.as_ref().unwrap());
                add_sc(
                    &mut h,
                    &rms(&pr, ly.post_norm.as_deref(), c.rms_eps),
                    ly.layer_output_scale,
                );
            }
            let mut lg = mv(&rms(&h, Some(&u.output_norm), c.rms_eps), &u.token_embd);
            for v in &mut lg {
                *v = c.final_logit_softcapping * (*v / c.final_logit_softcapping).tanh();
            }
            out.push(lg);
        }
        out
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn metal_gemma4_session_matches_cpu_fp64_reference_with_shared_kv_ple_swa_and_prefix_cache() {
        let (vocab, hidden, ffn, num_layers, n_layer_kv) = (32, 32, 64, 4, 2);
        let (n_qh, n_kvh, hd_swa, hd_glob, window, ple_dim) = (4, 2, 16, 32, 4, 16);
        let (is_swa, kv_source) = (vec![true, false, true, false], vec![0, 1, 0, 1]);
        let mut rf = vec![1.0_f32; hd_glob / 2];
        rf[4..].fill(1e30_f32);
        let vp = |n: usize, sd: usize, b: f32, st: f32| -> Vec<f32> {
            (0..n).map(|i| b + ((i + sd) % 7) as f32 * st).collect()
        };
        let layers: Vec<Gemma4LayerUpload> = is_swa
            .iter()
            .enumerate()
            .map(|(l, &swa)| {
                let hd = if swa { hd_swa } else { hd_glob };
                let (qd, kvd, has_kv) = (n_qh * hd, n_kvh * hd, l < n_layer_kv);
                Gemma4LayerUpload {
                    attn_norm: vp(hidden, l, 0.85, 0.03),
                    wq: mat_f32(hidden, qd, 10 + l * 20, 0.015),
                    wk: has_kv.then(|| mat_f32(hidden, kvd, 11 + l * 20, 0.015)),
                    wv: has_kv.then(|| mat_f32(hidden, kvd, 12 + l * 20, 0.015)),
                    wo: mat_f32(qd, hidden, 13 + l * 20, 0.015),
                    attn_q_norm: vp(hd, l, 0.9, 0.05),
                    attn_k_norm: has_kv.then(|| vp(hd, l + 1, 0.95, 0.04)),
                    post_attention_norm: vp(hidden, l * 3, 0.75, 0.04),
                    ffn_norm: vp(hidden, l * 2, 0.9, 0.03),
                    ffn_gate: mat_f32(hidden, ffn, 14 + l * 20, 0.015),
                    ffn_up: mat_f32(hidden, ffn, 15 + l * 20, 0.015),
                    ffn_down: mat_f32(ffn, hidden, 16 + l * 20, 0.015),
                    post_ffw_norm: vp(hidden, l * 5, 0.8, 0.03),
                    inp_gate: Some(mat_f32(hidden, ple_dim, 17 + l * 20, 0.015)),
                    proj: Some(mat_f32(ple_dim, hidden, 18 + l * 20, 0.015)),
                    post_norm: Some(vp(hidden, l + 2, 0.8, 0.025)),
                    layer_output_scale: 0.6 + 0.1 * l as f32,
                }
            })
            .collect();
        let u = Gemma4ModelUpload {
            config: Gemma4ResidentConfig {
                vocab_size: vocab,
                hidden_dim: hidden,
                ffn_dim: ffn,
                num_layers,
                n_layer_kv,
                num_q_heads: n_qh,
                num_kv_heads: n_kvh,
                head_dim_swa: hd_swa,
                head_dim_global: hd_glob,
                sliding_window: window,
                is_swa,
                kv_source,
                ple_dim,
                rms_eps: 1e-6,
                rope_freq_base_swa: 10_000.0,
                rope_freq_base_global: 1_000_000.0,
                final_logit_softcapping: 30.0,
                max_seq_len: 32,
                rope_freqs_global: Some(rf),
            },
            token_embd: mat_f32(hidden, vocab, 1, 0.02),
            output_head: None,
            output_norm: vp(hidden, 0, 0.8, 0.05),
            per_layer_model_proj: Some(mat_f32(hidden, num_layers * ple_dim, 2, 0.015)),
            per_layer_proj_norm: Some(vp(ple_dim, 0, 0.7, 0.06)),
            layers,
        };
        let toks = [3_u32, 7, 11, 15, 2, 19, 25];
        let ple: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| {
                (0..(num_layers * ple_dim))
                    .map(|i| (((i * 23 + t as usize * 13 + 5) % 83) as f32 - 41.0) * 0.02)
                    .collect()
            })
            .collect();
        let cpu = cpu_ref(&u, &toks, &ple);
        let mut s = MetalResidentGemma4Session::new(u).unwrap();
        for pos in 0..toks.len() {
            let gpu = s.step_token_logits(toks[pos], Some(&ple[pos])).unwrap();
            assert!(max_err(&cpu[pos], &gpu) < 1.5e-2, "mismatch at pos={pos}");
        }
        s.reset_state();
        let flat: Vec<f32> = ple[..6].iter().flatten().copied().collect();
        s.prefill_tokens_batch(&toks[..6], Some(&flat)).unwrap();
        let snap = s.snapshot_prefix(6, 42).unwrap();
        let bl = s.step_token_logits(toks[6], Some(&ple[6])).unwrap();
        assert!(max_err(&cpu[6], &bl) < 1.5e-2);
        s.reset_state();
        assert!(s.restore_prefix(&snap, 99).is_err());
        assert_eq!(s.restore_prefix(&snap, 42).unwrap(), 6);
        assert!(max_err(&bl, &s.step_token_logits(toks[6], Some(&ple[6])).unwrap()) < 1e-6);
        s.reset_state();
        assert_eq!(s.restore_prefix(&snap, 42).unwrap(), 6);
        let gam = s.step_token_argmax(toks[6], Some(&ple[6])).unwrap();
        let cam = cpu[6]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(gam, cam);
    }
}
