//! Configuration, quantization layout, and upload validation types for
//! `MetalResidentGemma4Session` (supporting Gemma 4, Gemma 3 / TranslateGemma, and
//! HunYuanDenseV1 / HY-MT1.5 dense GQA Metal 4 sessions).

use crate::metal_resident_1m::compute_yarn_inv_freqs_f32;

/// Maximum prompt tokens processed in one batched GEMM prefill chunk (`256` tokens saturates all
/// GPU cores on `BM=32/64` NAX / simdgroup GEMMs while staying well under the 50 ms cancel SLA).
pub const GEMMA4_MAX_PREFILL_BATCH: usize = 256;

/// Supported GGML quantization / dense storage kinds for Gemma 4 / Gemma 3 / HunYuanDense
/// Metal resident matrices.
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

/// Architecture-specific math toggles allowing `MetalResidentGemma4Session` to execute
/// Gemma 4, Gemma 3 (`translategemma-4b-it`), and HunYuanDenseV1 (`HY-MT1.5-1.8B`) with
/// exact numerical parity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gemma4ArchParams {
    /// Multiplier applied to token embeddings (`<= 0.0` uses `sqrt(hidden_dim)`).
    pub embed_scale: f32,
    /// Attention QK dot-product scale (`1.0` for Gemma 4, `1/sqrt(scalar)` for Gemma 3 / HunYuan).
    pub attn_scale: f32,
    /// Whether parameterless RMSNorm is applied to V before KV store (`true` only for Gemma 4).
    pub use_v_norm: bool,
    /// Order of Q/K per-head RMSNorm relative to NEOX RoPE (`false`: Norm->RoPE; `true`: RoPE->Norm).
    pub qk_norm_after_rope: bool,
    /// Whether `post_attention_norm` and `post_ffw_norm` are applied before residual add.
    pub use_post_norms: bool,
    /// FFN gating activation (`false`: GeGLU tanh-GELU; `true`: SwiGLU SiLU).
    pub use_swiglu: bool,
    /// Linear RoPE frequency divisor on Global attention layers (`8.0` for Gemma 3 4B, `1.0` else).
    pub rope_scaling_factor_global: f32,
}

impl Default for Gemma4ArchParams {
    fn default() -> Self {
        Self::gemma4()
    }
}

impl Gemma4ArchParams {
    /// Canonical Google Gemma 4 profile (`sqrt(h)` embed, scale-1.0 attn, V-norm, Norm->RoPE, GeGLU).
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

    /// Canonical Google Gemma 3 / TranslateGemma profile (`sqrt(h)` embed, `1/sqrt(scalar)` attn,
    /// no V-norm, Norm->RoPE, post-norms, GeGLU, linear global RoPE scaling factor).
    #[must_use]
    pub fn gemma3(query_pre_attn_scalar: f32, rope_scaling_factor_global: f32) -> Self {
        let s = if query_pre_attn_scalar.is_finite() && query_pre_attn_scalar > 0.0 {
            1.0 / query_pre_attn_scalar.sqrt()
        } else {
            1.0 / 16.0
        };
        let rf = if rope_scaling_factor_global.is_finite() && rope_scaling_factor_global > 0.0 {
            rope_scaling_factor_global
        } else {
            1.0
        };
        Self {
            embed_scale: 0.0,
            attn_scale: s,
            use_v_norm: false,
            qk_norm_after_rope: false,
            use_post_norms: true,
            use_swiglu: false,
            rope_scaling_factor_global: rf,
        }
    }

    /// Canonical Tencent HunYuanDenseV1 / HY-MT1.5 profile (`1.0` embed, `1/sqrt(head_dim)` attn,
    /// no V-norm, RoPE->QK-Norm, pre-norm residual add, SwiGLU).
    #[must_use]
    pub fn hunyuan_dense(head_dim: usize) -> Self {
        let s = if head_dim > 0 {
            1.0 / (head_dim as f32).sqrt()
        } else {
            1.0
        };
        Self {
            embed_scale: 1.0,
            attn_scale: s,
            use_v_norm: false,
            qk_norm_after_rope: true,
            use_post_norms: false,
            use_swiglu: true,
            rope_scaling_factor_global: 1.0,
        }
    }

    /// Canonical Alibaba Qwen 3 Dense profile (`1.0` embed, `1/sqrt(head_dim)` attn,
    /// no V-norm, pre-RoPE QK-Norm, pre-norm residual add, SwiGLU).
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
            qk_norm_after_rope: false,
            use_post_norms: false,
            use_swiglu: true,
            rope_scaling_factor_global: 1.0,
        }
    }

    /// Resolves effective embedding scale for `hidden_dim`.
    #[must_use]
    pub fn effective_embed_scale(self, hidden_dim: usize) -> f32 {
        if self.embed_scale > 0.0 && self.embed_scale.is_finite() {
            self.embed_scale
        } else {
            (hidden_dim as f32).sqrt()
        }
    }

    /// Bitmask packed into `G4QkvRopeParams.flags` (`bit 0 = use_v_norm`, `bit 1 = qk_norm_after_rope`).
    #[must_use]
    pub const fn qkv_rope_flags(self) -> u32 {
        (self.use_v_norm as u32) | ((self.qk_norm_after_rope as u32) << 1)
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
    pub arch_params: Gemma4ArchParams,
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

/// Full dense GQA model upload payload consumed by `MetalResidentGemma4Session::new`.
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
    let use_post = c.arch_params.use_post_norms;
    for (l, ly) in upload.layers.iter().enumerate() {
        let swa = c.is_swa[l];
        let hd = if swa {
            c.head_dim_swa
        } else {
            c.head_dim_global
        };
        let (qd, kvd) = (c.num_q_heads * hd, c.num_kv_heads * hd);
        if ly.attn_norm.len() != h
            || (use_post && ly.post_attention_norm.len() != h)
            || ly.ffn_norm.len() != h
            || (use_post && ly.post_ffw_norm.len() != h)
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

/// Per-slot input for a single lock-step batched decode step (`step_batch_decode`).
#[derive(Clone, Debug)]
pub struct Gemma4BatchDecodeInput<'a> {
    pub token_id: u32,
    pub ple_tok_row: Option<&'a [f32]>,
    pub want_logits: bool,
}

/// Per-slot output returned by `step_batch_decode`.
#[derive(Clone, Debug)]
pub enum Gemma4BatchDecodeOutput {
    Argmax(u32),
    Logits(Vec<f32>),
}

/// Per-slot prompt slice for coalesced multi-slot batched prefill (`prefill_batch_segments`).
#[derive(Clone, Debug)]
pub struct Gemma4BatchPrefillItem<'a> {
    pub token_ids: &'a [u32],
    pub ple_tok_rows: Option<&'a [f32]>,
}

/// Computes precomputed NEOX RoPE inverse frequencies for SWA or Global layers.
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
