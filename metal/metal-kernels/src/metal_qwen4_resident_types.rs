//! Single-`MTLCommandBuffer` GPU-resident Qwen4 Metal engine (`MetalResidentQwen4Session`).
//!
//! Uploads all quantized and F32 layer weights once into Apple Silicon unified-memory
//! `MTLBuffer`s (`StorageModeShared`), keeps all DeltaNet recurrent states, conv1d rolling
//! histories, PLE dilated conv1d histories, and FullAttn FP16 KV caches resident on GPU,
//! and executes all layers plus final `output_hc`, LM head, and 2-stage GPU argmax inside
//! a single `MTLCommandBuffer` and `MTLComputeCommandEncoder` per token step.

/// Supported quantized or dense weight formats for `MetalResidentQwen4Session`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4QuantKind {
    F32,
    Q8_0,
    Q4_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Q3K,
    Q2K,
}

impl Qwen4QuantKind {
    /// Returns the number of weights per quantization block.
    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::Q8_0 | Self::Q4_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs | Self::Q3K | Self::Q2K => 256,
        }
    }

    /// Returns the encoded byte size of one quantization block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
            Self::Q3K => 110,
            Self::Q2K => 84,
        }
    }

    /// Returns the expected encoded byte length for a 2D `[rows, cols]` matrix.
    #[must_use]
    pub const fn expected_matrix_bytes(self, rows: usize, cols: usize) -> Option<usize> {
        let be = self.block_elems();
        if cols % be != 0 {
            return None;
        }
        let blocks = cols / be;
        let Some(row_bytes) = blocks.checked_mul(self.block_bytes()) else {
            return None;
        };
        rows.checked_mul(row_bytes)
    }

    /// Returns the expected encoded byte length for a 3D `[num_experts, rows, cols]` slab.
    #[must_use]
    pub const fn expected_expert_bytes(
        self,
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Option<usize> {
        let Some(per_expert) = self.expected_matrix_bytes(rows, cols) else {
            return None;
        };
        num_experts.checked_mul(per_expert)
    }
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0_f32 / 16_777_216.0_f32);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let f32_mant = if mant == 0 { 0 } else { (mant << 13) | 1 };
        return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[inline]
fn repack_q8_0_rows_to_q4_0(src: &[u8], dst: &mut [u8], blocks_per_row: usize) {
    let total_blocks = dst.len() / 18;
    debug_assert_eq!(src.len(), total_blocks * 34);
    let _ = blocks_per_row;
    for b in 0..total_blocks {
        let sb = &src[b * 34..(b + 1) * 34];
        let db = &mut dst[b * 18..(b + 1) * 18];
        let d8 = f16_bits_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        let qs = &sb[2..34];
        let mut max_abs: i32 = 0;
        for &byte in qs {
            let a = i32::from(byte as i8).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0 || d8 == 0.0 || !d8.is_finite() {
            db[0] = 0;
            db[1] = 0;
            db[2..18].fill(0x88);
            continue;
        }
        let d4 = d8 * (max_abs as f32) / 7.5_f32;
        let d4_bits = crate::metal_gpu_exec::f32_to_f16_bits(d4).to_le_bytes();
        db[0] = d4_bits[0];
        db[1] = d4_bits[1];
        let inv = 7.5_f32 / (max_abs as f32);
        for j in 0..16 {
            let q_lo = ((f32::from(qs[j] as i8) * inv).round() as i32 + 8).clamp(0, 15) as u8;
            let q_hi = ((f32::from(qs[j + 16] as i8) * inv).round() as i32 + 8).clamp(0, 15) as u8;
            db[2 + j] = q_lo | (q_hi << 4);
        }
    }
}

/// Repacks a row-major GGML `Q8_0` matrix (`[rows, cols]`, 34 bytes / 32 weights) directly into
/// standard GGML `Q4_0` (`[rows, cols]`, 18 bytes / 32 weights, 1.89x smaller) using multi-core
/// CPU parallelism when `rows >= 256`.
///
/// # Errors
/// Returns an error if `cols` is not divisible by 32 or `q8_bytes.len()` does not match the
/// expected `Q8_0` byte size for `[rows, cols]`.
pub fn repack_q8_0_to_q4_0(q8_bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if cols % 32 != 0 {
        return Err(format!(
            "repack_q8_0_to_q4_0: cols ({cols}) must be divisible by 32"
        ));
    }
    let expected_q8 = Qwen4QuantKind::Q8_0
        .expected_matrix_bytes(rows, cols)
        .ok_or_else(|| {
            format!("repack_q8_0_to_q4_0: Q8_0 byte size overflow for [{rows}, {cols}]")
        })?;
    if q8_bytes.len() != expected_q8 {
        return Err(format!(
            "repack_q8_0_to_q4_0: q8_bytes len ({}) != expected ({expected_q8})",
            q8_bytes.len()
        ));
    }
    let expected_q4 = Qwen4QuantKind::Q4_0
        .expected_matrix_bytes(rows, cols)
        .ok_or_else(|| {
            format!("repack_q8_0_to_q4_0: Q4_0 byte size overflow for [{rows}, {cols}]")
        })?;
    let mut out = vec![0_u8; expected_q4];
    if rows == 0 || cols == 0 {
        return Ok(out);
    }
    let blocks_per_row = cols / 32;
    let q8_row_bytes = blocks_per_row * 34;
    let q4_row_bytes = blocks_per_row * 18;
    let threads = if rows >= 256 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(rows)
    } else {
        1
    };
    if threads <= 1 {
        repack_q8_0_rows_to_q4_0(q8_bytes, &mut out, blocks_per_row);
    } else {
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            for (chunk_idx, dst_chunk) in out.chunks_mut(chunk_rows * q4_row_bytes).enumerate() {
                let row_start = chunk_idx * chunk_rows;
                let row_count = dst_chunk.len() / q4_row_bytes;
                let src_start = row_start * q8_row_bytes;
                let src_chunk = &q8_bytes[src_start..src_start + row_count * q8_row_bytes];
                s.spawn(move || {
                    repack_q8_0_rows_to_q4_0(src_chunk, dst_chunk, blocks_per_row);
                });
            }
        });
    }
    Ok(out)
}

/// Owned quantized 2D weight matrix `[rows, cols]` in GGML row-major block layout.
#[derive(Clone, Debug)]
pub struct Qwen4QuantMatrixSpec {
    pub rows: usize,
    pub cols: usize,
    pub kind: Qwen4QuantKind,
    pub raw_bytes: Vec<u8>,
}

/// Owned quantized 3D MoE expert slab `[num_experts, rows, cols]` in GGML block layout.
#[derive(Clone, Debug)]
pub struct Qwen4ExpertTensorSpec {
    pub num_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub kind: Qwen4QuantKind,
    pub raw_bytes: Vec<u8>,
}

/// Architectural configuration for `MetalResidentQwen4Session`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ResidentConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_dim: usize,
    pub full_attn_heads: usize,
    pub full_attn_kv_heads: usize,
    pub full_attn_head_dim: usize,
    pub deltanet_num_k_heads: usize,
    pub deltanet_num_v_heads: usize,
    pub deltanet_k_dim: usize,
    pub deltanet_v_dim: usize,
    pub deltanet_conv_kernel: usize,
    pub num_experts: usize,
    pub expert_top_k: usize,
    pub expert_ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub ple_layer_idx: Option<usize>,
    pub ple_conv_kernel: usize,
    pub ple_conv_dilation: usize,
}

/// Hyper-Connections weights for an attention, FFN, or final output head block.
#[derive(Clone, Debug)]
pub struct Qwen4HcUpload {
    pub norm: Vec<f32>,
    pub down_inject: Qwen4QuantMatrixSpec,
    pub up: Qwen4QuantMatrixSpec,
}

/// Per-Layer Embedding (PLE) weights (stored as F32).
#[derive(Clone, Debug)]
pub struct Qwen4PleUpload {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d: Vec<f32>,
}

/// Gated DeltaNet attention weights for a single layer.
#[derive(Clone, Debug)]
pub struct Qwen4DeltaNetUpload {
    pub qkv_gate: Qwen4QuantMatrixSpec,
    pub beta_alpha: Qwen4QuantMatrixSpec,
    pub conv1d: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub ssm_norm: Vec<f32>,
    pub ssm_out: Qwen4QuantMatrixSpec,
}

/// Partial-RoPE GQA full attention weights for a single layer.
#[derive(Clone, Debug)]
pub struct Qwen4FullAttnUpload {
    pub wq: Qwen4QuantMatrixSpec,
    pub wk: Qwen4QuantMatrixSpec,
    pub wv: Qwen4QuantMatrixSpec,
    pub wo: Qwen4QuantMatrixSpec,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// Attention block upload variant (Gated DeltaNet or Full Partial-RoPE GQA).
#[derive(Clone, Debug)]
pub enum Qwen4AttnUpload {
    DeltaNet(Qwen4DeltaNetUpload),
    FullAttn(Qwen4FullAttnUpload),
}

/// Sparse Top-K MoE + Shared Expert weights for a single layer.
#[derive(Clone, Debug)]
pub struct Qwen4MoEUpload {
    pub router_w: Vec<f32>,
    pub shexp_gate_inp: Vec<f32>,
    pub gate_exps: Qwen4ExpertTensorSpec,
    pub up_exps: Qwen4ExpertTensorSpec,
    pub down_exps: Qwen4ExpertTensorSpec,
    pub shexp_gate: Qwen4QuantMatrixSpec,
    pub shexp_up: Qwen4QuantMatrixSpec,
    pub shexp_down: Qwen4QuantMatrixSpec,
}

/// Complete weight upload for one Qwen4 decoder layer.
#[derive(Clone, Debug)]
pub struct Qwen4LayerUpload {
    pub hc_attn: Qwen4HcUpload,
    pub ple: Option<Qwen4PleUpload>,
    pub attn: Qwen4AttnUpload,
    pub hc_ffn: Qwen4HcUpload,
    pub moe: Qwen4MoEUpload,
}

/// Complete model upload consumed by `MetalResidentQwen4Session::new`.
#[derive(Clone, Debug)]
pub struct Qwen4ModelUpload {
    pub config: Qwen4ResidentConfig,
    pub layers: Vec<Qwen4LayerUpload>,
    pub output_hc: Qwen4HcUpload,
    pub output_weight: Qwen4QuantMatrixSpec,
}

fn validate_matrix(
    name: &str,
    spec: &Qwen4QuantMatrixSpec,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), String> {
    if spec.rows != expected_rows || spec.cols != expected_cols {
        return Err(format!(
            "{name} shape mismatch: got [{}, {}], expected [{expected_rows}, {expected_cols}]",
            spec.rows, spec.cols
        ));
    }
    let expected_bytes = spec
        .kind
        .expected_matrix_bytes(spec.rows, spec.cols)
        .ok_or_else(|| {
            format!(
                "{name} cols ({}) not divisible by {:?} block size ({})",
                spec.cols,
                spec.kind,
                spec.kind.block_elems()
            )
        })?;
    if spec.raw_bytes.len() != expected_bytes {
        return Err(format!(
            "{name} raw_bytes len mismatch: got {}, expected {expected_bytes}",
            spec.raw_bytes.len()
        ));
    }
    Ok(())
}

fn validate_expert_slab(
    name: &str,
    spec: &Qwen4ExpertTensorSpec,
    expected_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), String> {
    if spec.kind == Qwen4QuantKind::Q4_0 {
        return Err(format!(
            "{name}: Q4_0 is not supported for MoE expert slabs"
        ));
    }
    if spec.num_experts != expected_experts
        || spec.rows != expected_rows
        || spec.cols != expected_cols
    {
        return Err(format!(
            "{name} shape mismatch: got [{}, {}, {}], expected [{expected_experts}, {expected_rows}, {expected_cols}]",
            spec.num_experts, spec.rows, spec.cols
        ));
    }
    let expected_bytes = spec
        .kind
        .expected_expert_bytes(spec.num_experts, spec.rows, spec.cols)
        .ok_or_else(|| {
            format!(
                "{name} cols ({}) not divisible by {:?} block size ({})",
                spec.cols,
                spec.kind,
                spec.kind.block_elems()
            )
        })?;
    if spec.raw_bytes.len() != expected_bytes {
        return Err(format!(
            "{name} raw_bytes len mismatch: got {}, expected {expected_bytes}",
            spec.raw_bytes.len()
        ));
    }
    Ok(())
}

fn validate_hc(
    name: &str,
    hc: &Qwen4HcUpload,
    hc_dim: usize,
    hc_low_rank: usize,
    inject_rows: usize,
) -> Result<(), String> {
    if hc.norm.len() != hc_dim {
        return Err(format!(
            "{name}.norm len mismatch: got {}, expected {hc_dim}",
            hc.norm.len()
        ));
    }
    validate_matrix(
        &format!("{name}.down_inject"),
        &hc.down_inject,
        hc_low_rank + inject_rows,
        hc_dim,
    )?;
    validate_matrix(&format!("{name}.up"), &hc.up, hc_dim, hc_low_rank)?;
    Ok(())
}

pub(crate) fn validate_upload(upload: &Qwen4ModelUpload) -> Result<usize, String> {
    let c = &upload.config;
    if c.num_layers == 0
        || c.hidden_size == 0
        || c.hc_count == 0
        || c.hc_low_rank == 0
        || c.vocab_size == 0
        || c.max_seq_len == 0
        || c.num_experts == 0
        || c.expert_top_k == 0
        || c.expert_ffn_dim == 0
        || c.shared_ffn_dim == 0
    {
        return Err("Qwen4ResidentConfig core dimensions must all be non-zero".to_string());
    }
    if c.num_experts > 512 {
        return Err(format!(
            "num_experts ({}) exceeds maximum supported 512",
            c.num_experts
        ));
    }
    if c.expert_top_k > 32 || c.expert_top_k > c.num_experts {
        return Err(format!(
            "expert_top_k ({}) must be in 1..=min(32, num_experts)",
            c.expert_top_k
        ));
    }
    if c.deltanet_k_dim > 256 || c.deltanet_v_dim > 256 || c.full_attn_head_dim > 256 {
        return Err(
            "head dimensions (k_dim, v_dim, full_attn_head_dim) must be <= 256".to_string(),
        );
    }
    if upload.layers.len() != c.num_layers {
        return Err(format!(
            "layers.len() ({}) does not match config.num_layers ({})",
            upload.layers.len(),
            c.num_layers
        ));
    }

    let hc_dim = c.hc_count * c.hidden_size;
    let mut ple_in_dim = 0_usize;

    for (idx, layer) in upload.layers.iter().enumerate() {
        validate_hc(
            &format!("layer[{idx}].hc_attn"),
            &layer.hc_attn,
            hc_dim,
            c.hc_low_rank,
            c.hc_count,
        )?;
        validate_hc(
            &format!("layer[{idx}].hc_ffn"),
            &layer.hc_ffn,
            hc_dim,
            c.hc_low_rank,
            c.hc_count,
        )?;

        if let Some(ple) = &layer.ple {
            if c.ple_conv_kernel == 0 {
                return Err("ple_conv_kernel must be >= 1 when PLE is present".to_string());
            }
            if ple.value.is_empty() || ple.value.len() % c.hidden_size != 0 {
                return Err(format!(
                    "layer[{idx}].ple.value len ({}) must be non-zero and divisible by hidden_size ({})",
                    ple.value.len(),
                    c.hidden_size
                ));
            }
            let in_dim = ple.value.len() / c.hidden_size;
            if ple_in_dim == 0 {
                ple_in_dim = in_dim;
            } else if ple_in_dim != in_dim {
                return Err("inconsistent PLE input dimensions across layers".to_string());
            }
            if ple.key.len() != hc_dim * in_dim {
                return Err(format!(
                    "layer[{idx}].ple.key len mismatch: got {}, expected {}",
                    ple.key.len(),
                    hc_dim * in_dim
                ));
            }
            if ple.norm_key.len() != hc_dim
                || ple.norm_query.len() != hc_dim
                || ple.norm_conv.len() != hc_dim
            {
                return Err(format!(
                    "layer[{idx}].ple norm lengths must match hc_dim ({hc_dim})"
                ));
            }
            if ple.conv1d.len() != hc_dim * c.ple_conv_kernel {
                return Err(format!(
                    "layer[{idx}].ple.conv1d len mismatch: got {}, expected {}",
                    ple.conv1d.len(),
                    hc_dim * c.ple_conv_kernel
                ));
            }
        }

        match &layer.attn {
            Qwen4AttnUpload::DeltaNet(dn) => {
                if c.deltanet_num_k_heads == 0
                    || c.deltanet_num_v_heads == 0
                    || c.deltanet_k_dim == 0
                    || c.deltanet_v_dim == 0
                    || c.deltanet_conv_kernel == 0
                {
                    return Err("DeltaNet config dimensions must all be non-zero".to_string());
                }
                let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
                let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
                let conv_ch = 2 * k_total + v_total;
                validate_matrix(
                    &format!("layer[{idx}].deltanet.qkv_gate"),
                    &dn.qkv_gate,
                    conv_ch + v_total,
                    c.hidden_size,
                )?;
                validate_matrix(
                    &format!("layer[{idx}].deltanet.beta_alpha"),
                    &dn.beta_alpha,
                    2 * c.deltanet_num_v_heads,
                    c.hidden_size,
                )?;
                if dn.conv1d.len() != conv_ch * c.deltanet_conv_kernel {
                    return Err(format!(
                        "layer[{idx}].deltanet.conv1d len mismatch: got {}, expected {}",
                        dn.conv1d.len(),
                        conv_ch * c.deltanet_conv_kernel
                    ));
                }
                if dn.ssm_a.len() != c.deltanet_num_v_heads
                    || dn.dt_bias.len() != c.deltanet_num_v_heads
                {
                    return Err(format!(
                        "layer[{idx}].deltanet ssm_a/dt_bias len must match deltanet_num_v_heads ({})",
                        c.deltanet_num_v_heads
                    ));
                }
                if dn.ssm_norm.len() != c.deltanet_v_dim {
                    return Err(format!(
                        "layer[{idx}].deltanet.ssm_norm len mismatch: got {}, expected {}",
                        dn.ssm_norm.len(),
                        c.deltanet_v_dim
                    ));
                }
                validate_matrix(
                    &format!("layer[{idx}].deltanet.ssm_out"),
                    &dn.ssm_out,
                    c.hidden_size,
                    v_total,
                )?;
            }
            Qwen4AttnUpload::FullAttn(fa) => {
                if c.full_attn_heads == 0
                    || c.full_attn_kv_heads == 0
                    || c.full_attn_head_dim == 0
                    || c.full_attn_heads % c.full_attn_kv_heads != 0
                {
                    return Err("FullAttn head counts/dims invalid".to_string());
                }
                let q_total = c.full_attn_heads * c.full_attn_head_dim;
                let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
                let wq_rows = if fa.wq.rows == 2 * q_total {
                    2 * q_total
                } else {
                    q_total
                };
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wq"),
                    &fa.wq,
                    wq_rows,
                    c.hidden_size,
                )?;
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wk"),
                    &fa.wk,
                    kv_total,
                    c.hidden_size,
                )?;
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wv"),
                    &fa.wv,
                    kv_total,
                    c.hidden_size,
                )?;
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wo"),
                    &fa.wo,
                    c.hidden_size,
                    q_total,
                )?;
                if fa.q_norm.len() != c.full_attn_head_dim
                    || fa.k_norm.len() != c.full_attn_head_dim
                {
                    return Err(format!(
                        "layer[{idx}].full_attn q_norm/k_norm len must match full_attn_head_dim ({})",
                        c.full_attn_head_dim
                    ));
                }
            }
        }

        let moe = &layer.moe;
        if moe.router_w.len() != c.num_experts * c.hidden_size {
            return Err(format!(
                "layer[{idx}].moe.router_w len mismatch: got {}, expected {}",
                moe.router_w.len(),
                c.num_experts * c.hidden_size
            ));
        }
        if moe.shexp_gate_inp.len() != c.hidden_size {
            return Err(format!(
                "layer[{idx}].moe.shexp_gate_inp len mismatch: got {}, expected {}",
                moe.shexp_gate_inp.len(),
                c.hidden_size
            ));
        }
        validate_expert_slab(
            &format!("layer[{idx}].moe.gate_exps"),
            &moe.gate_exps,
            c.num_experts,
            c.expert_ffn_dim,
            c.hidden_size,
        )?;
        validate_expert_slab(
            &format!("layer[{idx}].moe.up_exps"),
            &moe.up_exps,
            c.num_experts,
            c.expert_ffn_dim,
            c.hidden_size,
        )?;
        validate_expert_slab(
            &format!("layer[{idx}].moe.down_exps"),
            &moe.down_exps,
            c.num_experts,
            c.hidden_size,
            c.expert_ffn_dim,
        )?;
        validate_matrix(
            &format!("layer[{idx}].moe.shexp_gate"),
            &moe.shexp_gate,
            c.shared_ffn_dim,
            c.hidden_size,
        )?;
        validate_matrix(
            &format!("layer[{idx}].moe.shexp_up"),
            &moe.shexp_up,
            c.shared_ffn_dim,
            c.hidden_size,
        )?;
        validate_matrix(
            &format!("layer[{idx}].moe.shexp_down"),
            &moe.shexp_down,
            c.hidden_size,
            c.shared_ffn_dim,
        )?;
    }

    validate_hc("output_hc", &upload.output_hc, hc_dim, c.hc_low_rank, 0)?;
    validate_matrix(
        "output_weight",
        &upload.output_weight,
        c.vocab_size,
        c.hidden_size,
    )?;

    Ok(ple_in_dim)
}

/// Architectural configuration for single-stream dense-FFN Qwen3.5 hybrid models
/// (`general.architecture == "qwen35"`: Gated DeltaNet + Partial-RoPE GQA + Dense SwiGLU).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35DenseConfig {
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

/// Gated DeltaNet weights for one Qwen3.5 dense layer (supports split `qkv` + `gate` without
/// F32 expansion when `attn_qkv.weight` and `attn_gate.weight` use different quant formats).
#[derive(Clone, Debug)]
pub struct Qwen35DeltaNetUpload {
    pub qkv: Qwen4QuantMatrixSpec,
    pub gate: Option<Qwen4QuantMatrixSpec>,
    pub beta_alpha: Qwen4QuantMatrixSpec,
    pub conv1d: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub ssm_norm: Vec<f32>,
    pub ssm_out: Qwen4QuantMatrixSpec,
}

/// Mixer upload variant for one Qwen3.5 dense layer.
#[derive(Clone, Debug)]
pub enum Qwen35AttnUpload {
    DeltaNet(Qwen35DeltaNetUpload),
    FullAttn(Qwen4FullAttnUpload),
}

/// Dense SwiGLU FFN weights for one Qwen3.5 layer.
#[derive(Clone, Debug)]
pub struct Qwen35DenseFfnUpload {
    pub gate: Qwen4QuantMatrixSpec,
    pub up: Qwen4QuantMatrixSpec,
    pub down: Qwen4QuantMatrixSpec,
}

/// Complete weight upload for one Qwen3.5 single-stream dense decoder layer.
#[derive(Clone, Debug)]
pub struct Qwen35DenseLayerUpload {
    pub attn_norm: Vec<f32>,
    pub attn: Qwen35AttnUpload,
    pub ffn_norm: Vec<f32>,
    pub ffn: Qwen35DenseFfnUpload,
}

/// Per-slot output returned by batched decode on dense Qwen3.5 Metal resident sessions.
#[derive(Clone, Debug)]
pub enum Qwen35BatchDecodeOutput {
    Argmax(u32),
    Logits(Vec<f32>),
}

/// Complete model upload consumed by `MetalResidentQwen4Session::new_qwen35_dense`.
#[derive(Clone, Debug)]
pub struct Qwen35DenseModelUpload {
    pub config: Qwen35DenseConfig,
    pub layers: Vec<Qwen35DenseLayerUpload>,
    pub output_norm: Vec<f32>,
    pub output_weight: Qwen4QuantMatrixSpec,
}

pub(crate) fn validate_qwen35_dense_upload(upload: &Qwen35DenseModelUpload) -> Result<(), String> {
    let c = &upload.config;
    if c.num_layers == 0
        || c.hidden_size == 0
        || c.ffn_dim == 0
        || c.vocab_size == 0
        || c.max_seq_len == 0
    {
        return Err("Qwen35DenseConfig core dimensions must all be non-zero".to_string());
    }
    if c.deltanet_k_dim > 256 || c.deltanet_v_dim > 256 || c.full_attn_head_dim > 256 {
        return Err(
            "Qwen35 head dimensions (k_dim, v_dim, full_attn_head_dim) must be <= 256".to_string(),
        );
    }
    if upload.layers.len() != c.num_layers {
        return Err(format!(
            "layers.len() ({}) does not match config.num_layers ({})",
            upload.layers.len(),
            c.num_layers
        ));
    }
    if upload.output_norm.len() != c.hidden_size {
        return Err(format!(
            "output_norm len mismatch: got {}, expected {}",
            upload.output_norm.len(),
            c.hidden_size
        ));
    }
    validate_matrix(
        "output_weight",
        &upload.output_weight,
        c.vocab_size,
        c.hidden_size,
    )?;

    for (idx, layer) in upload.layers.iter().enumerate() {
        if layer.attn_norm.len() != c.hidden_size || layer.ffn_norm.len() != c.hidden_size {
            return Err(format!(
                "layer[{idx}] attn_norm/ffn_norm len must match hidden_size ({})",
                c.hidden_size
            ));
        }
        match &layer.attn {
            Qwen35AttnUpload::DeltaNet(dn) => {
                if c.deltanet_num_k_heads == 0
                    || c.deltanet_num_v_heads == 0
                    || c.deltanet_k_dim == 0
                    || c.deltanet_v_dim == 0
                    || c.deltanet_conv_kernel == 0
                {
                    return Err("Qwen35 DeltaNet config dimensions must be non-zero".to_string());
                }
                let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
                let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
                let conv_ch = 2 * k_total + v_total;
                if let Some(gate) = &dn.gate {
                    validate_matrix(
                        &format!("layer[{idx}].deltanet.qkv"),
                        &dn.qkv,
                        conv_ch,
                        c.hidden_size,
                    )?;
                    validate_matrix(
                        &format!("layer[{idx}].deltanet.gate"),
                        gate,
                        v_total,
                        c.hidden_size,
                    )?;
                } else {
                    validate_matrix(
                        &format!("layer[{idx}].deltanet.qkv_gate"),
                        &dn.qkv,
                        conv_ch + v_total,
                        c.hidden_size,
                    )?;
                }
                validate_matrix(
                    &format!("layer[{idx}].deltanet.beta_alpha"),
                    &dn.beta_alpha,
                    2 * c.deltanet_num_v_heads,
                    c.hidden_size,
                )?;
                if dn.conv1d.len() != conv_ch * c.deltanet_conv_kernel {
                    return Err(format!(
                        "layer[{idx}].deltanet.conv1d len mismatch: got {}, expected {}",
                        dn.conv1d.len(),
                        conv_ch * c.deltanet_conv_kernel
                    ));
                }
                if dn.ssm_a.len() != c.deltanet_num_v_heads
                    || dn.dt_bias.len() != c.deltanet_num_v_heads
                {
                    return Err(format!(
                        "layer[{idx}].deltanet ssm_a/dt_bias len must match {}",
                        c.deltanet_num_v_heads
                    ));
                }
                if dn.ssm_norm.len() != c.deltanet_v_dim {
                    return Err(format!(
                        "layer[{idx}].deltanet.ssm_norm len mismatch: got {}, expected {}",
                        dn.ssm_norm.len(),
                        c.deltanet_v_dim
                    ));
                }
                validate_matrix(
                    &format!("layer[{idx}].deltanet.ssm_out"),
                    &dn.ssm_out,
                    c.hidden_size,
                    v_total,
                )?;
            }
            Qwen35AttnUpload::FullAttn(fa) => {
                if c.full_attn_heads == 0
                    || c.full_attn_kv_heads == 0
                    || c.full_attn_head_dim == 0
                    || c.full_attn_heads % c.full_attn_kv_heads != 0
                {
                    return Err("Qwen35 FullAttn head counts/dims invalid".to_string());
                }
                let q_total = c.full_attn_heads * c.full_attn_head_dim;
                let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
                let wq_rows = if fa.wq.rows == 2 * q_total {
                    2 * q_total
                } else {
                    q_total
                };
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wq"),
                    &fa.wq,
                    wq_rows,
                    c.hidden_size,
                )?;
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wk"),
                    &fa.wk,
                    kv_total,
                    c.hidden_size,
                )?;
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wv"),
                    &fa.wv,
                    kv_total,
                    c.hidden_size,
                )?;
                validate_matrix(
                    &format!("layer[{idx}].full_attn.wo"),
                    &fa.wo,
                    c.hidden_size,
                    q_total,
                )?;
                if fa.q_norm.len() != c.full_attn_head_dim
                    || fa.k_norm.len() != c.full_attn_head_dim
                {
                    return Err(format!(
                        "layer[{idx}].full_attn q_norm/k_norm len must match {}",
                        c.full_attn_head_dim
                    ));
                }
            }
        }
        validate_matrix(
            &format!("layer[{idx}].ffn.gate"),
            &layer.ffn.gate,
            c.ffn_dim,
            c.hidden_size,
        )?;
        validate_matrix(
            &format!("layer[{idx}].ffn.up"),
            &layer.ffn.up,
            c.ffn_dim,
            c.hidden_size,
        )?;
        validate_matrix(
            &format!("layer[{idx}].ffn.down"),
            &layer.ffn.down,
            c.hidden_size,
            c.ffn_dim,
        )?;
    }

    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) mod gpu_params {
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4rGemvParams {
        pub(crate) in_dim: u32,
        pub(crate) out_dim: u32,
        pub(crate) blocks_per_row: u32,
        pub(crate) _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4rMoeGateUpParams {
        pub(crate) in_dim: u32,
        pub(crate) ffn_dim: u32,
        pub(crate) blocks_per_row: u32,
        pub(crate) top_k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4rMoeDownParams {
        pub(crate) in_dim: u32,
        pub(crate) out_dim: u32,
        pub(crate) blocks_per_row: u32,
        pub(crate) top_k: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4rHcDownSiluParams {
        pub(crate) in_dim: u32,
        pub(crate) n_lo: u32,
        pub(crate) n_inj: u32,
        pub(crate) blocks_per_row: u32,
        pub(crate) inv_hc: f32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4rHcUpMixParams {
        pub(crate) in_dim: u32,
        pub(crate) hidden_size: u32,
        pub(crate) hc_count: u32,
        pub(crate) blocks_per_row: u32,
        pub(crate) inv_hc: f32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4rGemvHcParams {
        pub(crate) in_dim: u32,
        pub(crate) out_dim: u32,
        pub(crate) blocks_per_row: u32,
        pub(crate) hc_count: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4rShexpDownHcParams {
        pub(crate) in_dim: u32,
        pub(crate) out_dim: u32,
        pub(crate) blocks_per_row: u32,
        pub(crate) hc_count: u32,
        pub(crate) top_k: u32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aBatchLoadParams {
        pub(crate) hidden_size: u32,
        pub(crate) hc_count: u32,
        pub(crate) ple_dim: u32,
        pub(crate) token_idx: u32,
        pub(crate) has_ple: u32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aHcParams {
        pub(crate) hidden_size: u32,
        pub(crate) hc_count: u32,
        pub(crate) eps: f32,
        pub(crate) inv_hc: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aHcScaleParams {
        pub(crate) n_lo: u32,
        pub(crate) n_inj: u32,
        pub(crate) inv_hc: f32,
        pub(crate) _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aPleConvParams {
        pub(crate) channels: u32,
        pub(crate) kernel_size: u32,
        pub(crate) dilation: u32,
        pub(crate) hist_steps: u32,
        pub(crate) step_idx: u32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aDeltaNetParams {
        pub(crate) num_k_heads: u32,
        pub(crate) num_v_heads: u32,
        pub(crate) k_dim: u32,
        pub(crate) v_dim: u32,
        pub(crate) conv_channels: u32,
        pub(crate) eps: f32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aGqaParams {
        pub(crate) num_q_heads: u32,
        pub(crate) num_kv_heads: u32,
        pub(crate) head_dim: u32,
        pub(crate) rotary_dim: u32,
        pub(crate) pos: u32,
        pub(crate) max_seq_len: u32,
        pub(crate) fused_q_gate: u32,
        pub(crate) eps: f32,
        pub(crate) rope_theta: f32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aRouterParams {
        pub(crate) hidden_size: u32,
        pub(crate) num_experts: u32,
        pub(crate) top_k: u32,
        pub(crate) _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Q4aVecParams {
        pub(crate) count: u32,
        pub(crate) _pad0: u32,
        pub(crate) _pad1: u32,
        pub(crate) _pad2: u32,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use crate::metal_qwen4_resident::*;
    use crate::metal_qwen4_resident_types::validate_upload;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = ((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03ff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    fn pack_f32_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Qwen4QuantMatrixSpec {
        let vals = det_vec(rows * cols, seed, scale);
        let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Qwen4QuantMatrixSpec {
            rows,
            cols,
            kind: Qwen4QuantKind::F32,
            raw_bytes,
        }
    }

    fn pack_q8_0_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Qwen4QuantMatrixSpec {
        assert_eq!(cols % 32, 0);
        let vals = det_vec(rows * cols, seed, scale);
        let blocks_per_row = cols / 32;
        let mut raw_bytes = Vec::with_capacity(rows * blocks_per_row * 34);
        for blk in vals.chunks_exact(32) {
            let max_abs = blk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            raw_bytes.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            for &v in blk {
                let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                raw_bytes.push(q as u8);
            }
        }
        Qwen4QuantMatrixSpec {
            rows,
            cols,
            kind: Qwen4QuantKind::Q8_0,
            raw_bytes,
        }
    }

    fn pack_f32_experts(
        num_experts: usize,
        rows: usize,
        cols: usize,
        seed: u64,
        scale: f32,
    ) -> Qwen4ExpertTensorSpec {
        let vals = det_vec(num_experts * rows * cols, seed, scale);
        let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        Qwen4ExpertTensorSpec {
            num_experts,
            rows,
            cols,
            kind: Qwen4QuantKind::F32,
            raw_bytes,
        }
    }

    fn build_tiny_qwen4_upload() -> Qwen4ModelUpload {
        let cfg = Qwen4ResidentConfig {
            num_layers: 2,
            hidden_size: 64,
            hc_count: 4,
            hc_low_rank: 16,
            vocab_size: 128,
            max_seq_len: 16,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_dim: 8,
            full_attn_heads: 4,
            full_attn_kv_heads: 2,
            full_attn_head_dim: 16,
            deltanet_num_k_heads: 2,
            deltanet_num_v_heads: 4,
            deltanet_k_dim: 16,
            deltanet_v_dim: 16,
            deltanet_conv_kernel: 4,
            num_experts: 16,
            expert_top_k: 4,
            expert_ffn_dim: 32,
            shared_ffn_dim: 32,
            ple_layer_idx: Some(1),
            ple_conv_kernel: 4,
            ple_conv_dilation: 3,
        };
        let hc_dim = cfg.hc_count * cfg.hidden_size;

        let make_hc = |seed: u64, inject_rows: usize| Qwen4HcUpload {
            norm: vec![1.0_f32; hc_dim],
            down_inject: pack_q8_0_matrix(cfg.hc_low_rank + inject_rows, hc_dim, seed, 0.1),
            up: pack_f32_matrix(hc_dim, cfg.hc_low_rank, seed + 1, 0.1),
        };

        let make_moe = |seed: u64| Qwen4MoEUpload {
            router_w: det_vec(cfg.num_experts * cfg.hidden_size, seed, 0.1),
            shexp_gate_inp: det_vec(cfg.hidden_size, seed + 1, 0.1),
            gate_exps: pack_f32_experts(
                cfg.num_experts,
                cfg.expert_ffn_dim,
                cfg.hidden_size,
                seed + 2,
                0.08,
            ),
            up_exps: pack_f32_experts(
                cfg.num_experts,
                cfg.expert_ffn_dim,
                cfg.hidden_size,
                seed + 3,
                0.08,
            ),
            down_exps: pack_f32_experts(
                cfg.num_experts,
                cfg.hidden_size,
                cfg.expert_ffn_dim,
                seed + 4,
                0.08,
            ),
            shexp_gate: pack_q8_0_matrix(cfg.shared_ffn_dim, cfg.hidden_size, seed + 5, 0.08),
            shexp_up: pack_q8_0_matrix(cfg.shared_ffn_dim, cfg.hidden_size, seed + 6, 0.08),
            shexp_down: pack_q8_0_matrix(cfg.hidden_size, cfg.shared_ffn_dim, seed + 7, 0.08),
        };

        let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
        let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let layer0 = Qwen4LayerUpload {
            hc_attn: make_hc(10, cfg.hc_count),
            ple: None,
            attn: Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
                qkv_gate: pack_q8_0_matrix(conv_ch + v_total, cfg.hidden_size, 20, 0.08),
                beta_alpha: pack_q8_0_matrix(
                    2 * cfg.deltanet_num_v_heads,
                    cfg.hidden_size,
                    21,
                    0.08,
                ),
                conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 22, 0.1),
                ssm_a: vec![-0.5_f32; cfg.deltanet_num_v_heads],
                dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
                ssm_norm: vec![1.0_f32; cfg.deltanet_v_dim],
                ssm_out: pack_q8_0_matrix(cfg.hidden_size, v_total, 23, 0.08),
            }),
            hc_ffn: make_hc(30, cfg.hc_count),
            moe: make_moe(40),
        };

        let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
        let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;
        let ple_in_dim = 64_usize;
        let layer1 = Qwen4LayerUpload {
            hc_attn: make_hc(50, cfg.hc_count),
            ple: Some(Qwen4PleUpload {
                key: det_vec(hc_dim * ple_in_dim, 60, 0.08),
                value: det_vec(cfg.hidden_size * ple_in_dim, 61, 0.08),
                norm_key: vec![1.0_f32; hc_dim],
                norm_query: vec![1.0_f32; hc_dim],
                norm_conv: vec![1.0_f32; hc_dim],
                conv1d: det_vec(hc_dim * cfg.ple_conv_kernel, 62, 0.1),
            }),
            attn: Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                wq: pack_q8_0_matrix(2 * q_total, cfg.hidden_size, 70, 0.08),
                wk: pack_q8_0_matrix(kv_total, cfg.hidden_size, 71, 0.08),
                wv: pack_q8_0_matrix(kv_total, cfg.hidden_size, 72, 0.08),
                wo: pack_q8_0_matrix(cfg.hidden_size, q_total, 73, 0.08),
                q_norm: vec![1.0_f32; cfg.full_attn_head_dim],
                k_norm: vec![1.0_f32; cfg.full_attn_head_dim],
            }),
            hc_ffn: make_hc(80, cfg.hc_count),
            moe: make_moe(90),
        };

        Qwen4ModelUpload {
            config: cfg.clone(),
            layers: vec![layer0, layer1],
            output_hc: make_hc(100, 0),
            output_weight: pack_q8_0_matrix(cfg.vocab_size, cfg.hidden_size, 110, 0.15),
        }
    }

    #[test]
    fn tiny_qwen4_upload_validates() {
        let upload = build_tiny_qwen4_upload();
        assert_eq!(validate_upload(&upload).unwrap(), 64);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn tiny_2layer_qwen4_single_cmdbuf_logits_argmax_and_prefill_parity() {
        let upload = build_tiny_qwen4_upload();
        let mut session = MetalResidentQwen4Session::new(upload).unwrap();

        let tok_embs: Vec<Vec<f32>> = (0..3).map(|t| det_vec(64, 500 + t as u64, 0.5)).collect();
        let ple_embs: Vec<Vec<f32>> = (0..3).map(|t| det_vec(64, 700 + t as u64, 0.4)).collect();

        // 1) Run 3 sequential tokens with full logits and compute reference CPU argmax.
        let mut expected_ids = Vec::with_capacity(3);
        for pos in 0..3 {
            let logits = session
                .step_token_logits(&tok_embs[pos], Some(&ple_embs[pos]), pos)
                .unwrap();
            assert_eq!(logits.len(), 128);
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite logit at pos {pos}"
            );
            let (best_idx, _) =
                logits
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                        if v > bv { (i, v) } else { (bi, bv) }
                    });
            expected_ids.push(best_idx as u32);
        }

        // 2) Reset state and verify step_token_argmax produces exact token ID parity.
        session.reset_state();
        for pos in 0..3 {
            let gpu_id = session
                .step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos)
                .unwrap();
            assert_eq!(
                gpu_id, expected_ids[pos],
                "argmax mismatch at pos {pos}: gpu={gpu_id} cpu={}",
                expected_ids[pos]
            );
        }

        // 3) Reset state, run prefill_only on tokens 0..2, then argmax on token 2.
        session.reset_state();
        session
            .step_token_prefill_only(&tok_embs[0], Some(&ple_embs[0]), 0)
            .unwrap();
        session
            .step_token_prefill_only(&tok_embs[1], Some(&ple_embs[1]), 1)
            .unwrap();
        let final_id = session
            .step_token_argmax(&tok_embs[2], Some(&ple_embs[2]), 2)
            .unwrap();
        assert_eq!(
            final_id, expected_ids[2],
            "prefill_only + argmax mismatch at pos 2"
        );
    }
}
