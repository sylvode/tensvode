//! Resident Metal eligibility checks and GGUF-to-GPU upload conversion for Qwen4.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q2_K: u32 = 10;
const GGML_TYPE_Q3_K: u32 = 11;
use super::ResidentBuildParams;
use crate::qwen4_gguf::{
    QuantizedGgmlMatrix, QuantizedGgmlMoeSlab, Qwen4LayerWeights, Qwen4MixerWeights,
};
use crate::qwen4_math::{HcModuleWeights, PleLayerWeights};
use tensvode_metal_core::{
    Qwen4AttnUpload, Qwen4DeltaNetUpload, Qwen4ExpertTensorSpec, Qwen4FullAttnUpload,
    Qwen4HcUpload, Qwen4LayerUpload, Qwen4MoEUpload, Qwen4ModelUpload, Qwen4PleUpload,
    Qwen4QuantKind, Qwen4QuantMatrixSpec, Qwen4ResidentConfig, Qwen35AttnUpload,
    Qwen35DeltaNetUpload, Qwen35DenseConfig, Qwen35DenseFfnUpload, Qwen35DenseLayerUpload,
    Qwen35DenseModelUpload, repack_q8_0_to_q4_0,
};

fn map_direct_quant_kind(ggml_type: u32) -> Option<Qwen4QuantKind> {
    match ggml_type {
        GGML_TYPE_F32 => Some(Qwen4QuantKind::F32),
        GGML_TYPE_Q8_0 => Some(Qwen4QuantKind::Q8_0),
        GGML_TYPE_Q4_K => Some(Qwen4QuantKind::Q4K),
        GGML_TYPE_Q5_K => Some(Qwen4QuantKind::Q5K),
        GGML_TYPE_Q6_K => Some(Qwen4QuantKind::Q6K),
        GGML_TYPE_IQ4_XS => Some(Qwen4QuantKind::Iq4Xs),
        GGML_TYPE_Q3_K => Some(Qwen4QuantKind::Q3K),
        GGML_TYPE_Q2_K => Some(Qwen4QuantKind::Q2K),
        _ => None,
    }
}

fn matrix_is_compatible(
    mat: &QuantizedGgmlMatrix,
    expected_rows: usize,
    expected_cols: usize,
) -> bool {
    if mat.out_dim != expected_rows || mat.in_dim != expected_cols {
        return false;
    }
    if let Some(kind) = map_direct_quant_kind(mat.ggml_type) {
        return kind.expected_matrix_bytes(mat.out_dim, mat.in_dim) == Some(mat.raw_bytes.len());
    }
    matches!(mat.ggml_type, GGML_TYPE_F16 | GGML_TYPE_BF16)
}

fn slab_is_compatible(
    slab: &QuantizedGgmlMoeSlab,
    expected_experts: usize,
    expected_rows: usize,
    expected_cols: usize,
) -> bool {
    if slab.num_experts != expected_experts
        || slab.out_dim != expected_rows
        || slab.in_dim != expected_cols
    {
        return false;
    }
    let Some(kind) = map_direct_quant_kind(slab.ggml_type) else {
        return false;
    };
    kind.expected_expert_bytes(slab.num_experts, slab.out_dim, slab.in_dim)
        == Some(slab.raw_bytes.len())
}

fn hc_is_compatible(
    hc: &HcModuleWeights,
    hc_dim: usize,
    hc_low_rank: usize,
    inject_rows: usize,
) -> bool {
    if hc.norm.len() != hc_dim {
        return false;
    }
    if !matrix_is_compatible(&hc.up, hc_dim, hc_low_rank) {
        return false;
    }
    if inject_rows == 0 {
        if let Some(d) = &hc.down {
            return matrix_is_compatible(d, hc_low_rank, hc_dim);
        }
        if let Some(di) = &hc.down_inject {
            return matrix_is_compatible(di, hc_low_rank, hc_dim);
        }
        return false;
    }
    if let Some(di) = &hc.down_inject {
        return matrix_is_compatible(di, hc_low_rank + inject_rows, hc_dim);
    }
    if let (Some(d), Some(inj)) = (&hc.down, &hc.inject) {
        return matrix_is_compatible(d, hc_low_rank, hc_dim)
            && matrix_is_compatible(inj, inject_rows, hc_dim);
    }
    false
}

pub(super) fn resolve_max_seq_len(context_length: usize) -> usize {
    super::resolve_effective_max_seq_len(context_length)
}

pub(crate) fn check_resident_eligibility(
    params: &ResidentBuildParams<'_>,
    layers: &[Qwen4LayerWeights],
    output_hc_module: Option<&HcModuleWeights>,
    output_head: Option<&QuantizedGgmlMatrix>,
) -> Option<Qwen4ResidentConfig> {
    if layers.is_empty()
        || params.hidden_size_zero_or_invalid()
        || params.vocab_size == 0
        || params.top_k == 0
    {
        return None;
    }

    let out_hc = output_hc_module?;
    let out_head = output_head?;
    let hc_dim = params.hc_streams.checked_mul(params.hidden_dim)?;
    let hc_low_rank = out_hc.up.in_dim;
    if hc_low_rank == 0 {
        return None;
    }

    if !hc_is_compatible(out_hc, hc_dim, hc_low_rank, 0) {
        return None;
    }
    if !matrix_is_compatible(out_head, params.vocab_size, params.hidden_dim) {
        return None;
    }

    let moe_spec = crate::qwen4_pool_parity::validate_qwen4_layer_weights_moe_uniformity(
        layers,
        params.hidden_dim,
        params.top_k,
    )
    .ok()?;
    let mut dn_dims: Option<(usize, usize, usize, usize, usize)> = None;
    let mut ple_layer_idx: Option<usize> = None;
    let mut ple_conv_kernel = 0_usize;
    let mut ple_conv_dilation = 1_usize;
    let mut ple_in_dim_expected: Option<usize> = None;

    for (idx, layer) in layers.iter().enumerate() {
        let hc_attn = layer.hc_attn.as_ref()?;
        let hc_ffn = layer.hc_ffn.as_ref()?;
        if !hc_is_compatible(hc_attn, hc_dim, hc_low_rank, params.hc_streams)
            || !hc_is_compatible(hc_ffn, hc_dim, hc_low_rank, params.hc_streams)
        {
            return None;
        }

        if let Some(ple) = &layer.ple {
            if params.ple_embd.is_none() || params.ple_config.is_none() {
                return None;
            }
            if ple.conv_kernel == 0
                || ple.ngram_size == 0
                || ple.value.out_dim != params.hidden_dim
                || ple.value.in_dim == 0
                || ple.key.out_dim != hc_dim
                || ple.key.in_dim != ple.value.in_dim
                || ple.norm_key.len() != hc_dim
                || ple.norm_query.len() != hc_dim
                || ple.norm_conv.len() != hc_dim
                || ple.conv1d.len() != hc_dim * ple.conv_kernel
            {
                return None;
            }
            if let Some(prev_in) = ple_in_dim_expected {
                if prev_in != ple.value.in_dim {
                    return None;
                }
            } else {
                ple_in_dim_expected = Some(ple.value.in_dim);
                ple_layer_idx = Some(idx);
                ple_conv_kernel = ple.conv_kernel;
                ple_conv_dilation = ple.ngram_size;
            }
        }

        match &layer.mixer {
            Qwen4MixerWeights::GatedDeltaNet(dn) => {
                if dn.num_k_heads == 0
                    || dn.num_v_heads == 0
                    || dn.k_dim == 0
                    || dn.v_dim == 0
                    || dn.k_dim > 256
                    || dn.v_dim > 256
                    || dn.ssm_conv_kernel == 0
                {
                    return None;
                }
                let cur = (
                    dn.num_k_heads,
                    dn.num_v_heads,
                    dn.k_dim,
                    dn.v_dim,
                    dn.ssm_conv_kernel,
                );
                if let Some(prev) = dn_dims {
                    if prev != cur {
                        return None;
                    }
                } else {
                    dn_dims = Some(cur);
                }

                let k_total = dn.num_k_heads * dn.k_dim;
                let v_total = dn.num_v_heads * dn.v_dim;
                let conv_ch = 2 * k_total + v_total;

                let qkv_ok = if dn.fused_qkv_gate {
                    matrix_is_compatible(&dn.qkv_proj, conv_ch + v_total, params.hidden_dim)
                } else if let Some(gp) = &dn.gate_proj {
                    matrix_is_compatible(&dn.qkv_proj, conv_ch, params.hidden_dim)
                        && matrix_is_compatible(gp, v_total, params.hidden_dim)
                } else {
                    false
                };
                if !qkv_ok {
                    return None;
                }

                let ba_ok = if let Some(ba) = &dn.beta_alpha_proj {
                    matrix_is_compatible(ba, 2 * dn.num_v_heads, params.hidden_dim)
                } else if let (Some(b), Some(a)) = (&dn.beta_proj, &dn.alpha_proj) {
                    matrix_is_compatible(b, dn.num_v_heads, params.hidden_dim)
                        && matrix_is_compatible(a, dn.num_v_heads, params.hidden_dim)
                } else {
                    false
                };
                if !ba_ok {
                    return None;
                }

                if dn.ssm_conv1d.as_ref()?.len() != conv_ch * dn.ssm_conv_kernel
                    || dn.ssm_a.as_ref()?.len() != dn.num_v_heads
                    || dn.ssm_dt_bias.as_ref()?.len() != dn.num_v_heads
                    || dn.ssm_norm.as_ref()?.len() != dn.v_dim
                    || !matrix_is_compatible(&dn.ssm_out, params.hidden_dim, v_total)
                {
                    return None;
                }
            }
            Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                if params.num_q_heads == 0
                    || params.num_kv_heads == 0
                    || params.head_dim == 0
                    || params.head_dim > 256
                    || params.num_q_heads % params.num_kv_heads != 0
                    || gqa.gate_proj.is_some()
                {
                    return None;
                }
                let q_total = params.num_q_heads * params.head_dim;
                let kv_total = params.num_kv_heads * params.head_dim;
                let wq_rows = if gqa.fused_q_gate {
                    2 * q_total
                } else {
                    q_total
                };
                if !matrix_is_compatible(&gqa.q_proj, wq_rows, params.hidden_dim)
                    || !matrix_is_compatible(&gqa.k_proj, kv_total, params.hidden_dim)
                    || !matrix_is_compatible(&gqa.v_proj, kv_total, params.hidden_dim)
                    || !matrix_is_compatible(&gqa.o_proj, params.hidden_dim, q_total)
                    || gqa.q_norm.as_ref()?.len() != params.head_dim
                    || gqa.k_norm.as_ref()?.len() != params.head_dim
                {
                    return None;
                }
            }
            Qwen4MixerWeights::MoeOnlyBypass => return None,
        }

        let moe = &layer.moe;
        let (gate_s, up_s, down_s) = moe.resident_slabs()?;
        let sg = moe.shared_gate.as_ref()?;
        let su = moe.shared_up.as_ref()?;
        let sd = moe.shared_down.as_ref()?;

        if !slab_is_compatible(
            gate_s,
            moe_spec.num_experts,
            moe_spec.expert_ffn_dim,
            params.hidden_dim,
        ) || !slab_is_compatible(
            up_s,
            moe_spec.num_experts,
            moe_spec.expert_ffn_dim,
            params.hidden_dim,
        ) || !slab_is_compatible(
            down_s,
            moe_spec.num_experts,
            params.hidden_dim,
            moe_spec.expert_ffn_dim,
        ) || !matrix_is_compatible(sg, moe_spec.shared_ffn_dim, params.hidden_dim)
            || !matrix_is_compatible(su, moe_spec.shared_ffn_dim, params.hidden_dim)
            || !matrix_is_compatible(sd, params.hidden_dim, moe_spec.shared_ffn_dim)
        {
            return None;
        }
    }

    let (num_experts, expert_ffn_dim, shared_ffn_dim) = (
        moe_spec.num_experts,
        moe_spec.expert_ffn_dim,
        moe_spec.shared_ffn_dim,
    );
    let (dn_kh, dn_vh, dn_kd, dn_vd, dn_ck) = dn_dims.unwrap_or((0, 0, 0, 0, 0));

    Some(Qwen4ResidentConfig {
        num_layers: layers.len(),
        hidden_size: params.hidden_dim,
        hc_count: params.hc_streams,
        hc_low_rank,
        vocab_size: params.vocab_size,
        max_seq_len: resolve_max_seq_len(params.context_length),
        rms_eps: params.rms_eps,
        rope_theta: params.rope_theta,
        partial_rotary_dim: params.rotary_dim,
        full_attn_heads: params.num_q_heads,
        full_attn_kv_heads: params.num_kv_heads,
        full_attn_head_dim: params.head_dim,
        deltanet_num_k_heads: dn_kh,
        deltanet_num_v_heads: dn_vh,
        deltanet_k_dim: dn_kd,
        deltanet_v_dim: dn_vd,
        deltanet_conv_kernel: dn_ck,
        num_experts,
        expert_top_k: params.top_k,
        expert_ffn_dim,
        shared_ffn_dim,
        ple_layer_idx,
        ple_conv_kernel,
        ple_conv_dilation,
    })
}

pub(crate) fn matrix_to_f32_vec(mat: QuantizedGgmlMatrix) -> CoreResult<Vec<f32>> {
    if mat.ggml_type == GGML_TYPE_F32 {
        let mut out = Vec::with_capacity(mat.out_dim * mat.in_dim);
        for chunk in mat.raw_bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        return Ok(out);
    }
    let row_bytes = ggml_tensor_byte_len(mat.ggml_type, mat.in_dim)?;
    let mut out = Vec::with_capacity(mat.out_dim * mat.in_dim);
    for row_idx in 0..mat.out_dim {
        let row = &mat.raw_bytes[row_idx * row_bytes..(row_idx + 1) * row_bytes];
        let decoded = decode_ggml_bytes_to_f32(mat.ggml_type, row, mat.in_dim)?;
        out.extend_from_slice(&decoded);
    }
    Ok(out)
}

pub(super) fn q4_fast_mode() -> u8 {
    match std::env::var("TV_QWEN4_Q4_FAST").as_deref() {
        Ok("2") => 2,
        Ok("1") => 1,
        _ => 0,
    }
}

fn matrix_to_quant_spec_with_q4(
    mat: QuantizedGgmlMatrix,
    allow_q4: bool,
) -> CoreResult<Qwen4QuantMatrixSpec> {
    if let Some(kind) = map_direct_quant_kind(mat.ggml_type) {
        if allow_q4 && kind == Qwen4QuantKind::Q8_0 && mat.in_dim % 32 == 0 {
            let raw_bytes = repack_q8_0_to_q4_0(&mat.raw_bytes, mat.out_dim, mat.in_dim)
                .map_err(|e| CoreError::IoError(format!("repack_q8_0_to_q4_0 failed: {e}")))?;
            return Ok(Qwen4QuantMatrixSpec {
                rows: mat.out_dim,
                cols: mat.in_dim,
                kind: Qwen4QuantKind::Q4_0,
                raw_bytes,
            });
        }
        return Ok(Qwen4QuantMatrixSpec {
            rows: mat.out_dim,
            cols: mat.in_dim,
            kind,
            raw_bytes: mat.raw_bytes,
        });
    }
    let (rows, cols) = (mat.out_dim, mat.in_dim);
    let vals = matrix_to_f32_vec(mat)?;
    let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(Qwen4QuantMatrixSpec {
        rows,
        cols,
        kind: Qwen4QuantKind::F32,
        raw_bytes,
    })
}

pub(crate) fn matrix_to_quant_spec(mat: QuantizedGgmlMatrix) -> CoreResult<Qwen4QuantMatrixSpec> {
    matrix_to_quant_spec_with_q4(mat, q4_fast_mode() >= 1)
}

fn concat_matrix_specs(
    a: QuantizedGgmlMatrix,
    b: QuantizedGgmlMatrix,
    allow_q4: bool,
) -> CoreResult<Qwen4QuantMatrixSpec> {
    let sa = matrix_to_quant_spec_with_q4(a, allow_q4)?;
    let sb = matrix_to_quant_spec_with_q4(b, allow_q4)?;
    if sa.kind == sb.kind {
        let mut raw_bytes = sa.raw_bytes;
        raw_bytes.extend_from_slice(&sb.raw_bytes);
        return Ok(Qwen4QuantMatrixSpec {
            rows: sa.rows + sb.rows,
            cols: sa.cols,
            kind: sa.kind,
            raw_bytes,
        });
    }
    // Mixed quant types on small stacked matrices: convert both to F32.
    let mut raw = Vec::with_capacity((sa.rows + sb.rows) * sa.cols * 4);
    for spec in [sa, sb] {
        if spec.kind == Qwen4QuantKind::F32 {
            raw.extend_from_slice(&spec.raw_bytes);
        } else {
            let ggml_t = quant_kind_to_ggml(spec.kind);
            let row_bytes = ggml_tensor_byte_len(ggml_t, spec.cols)?;
            for r in 0..spec.rows {
                let slice = &spec.raw_bytes[r * row_bytes..(r + 1) * row_bytes];
                let dec = decode_ggml_bytes_to_f32(ggml_t, slice, spec.cols)?;
                for v in dec {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    Ok(Qwen4QuantMatrixSpec {
        rows: raw.len() / 4,
        cols: 0,
        kind: Qwen4QuantKind::F32,
        raw_bytes: raw,
    })
}

fn concat_matrix_specs_checked(
    a: QuantizedGgmlMatrix,
    b: QuantizedGgmlMatrix,
    allow_q4: bool,
) -> CoreResult<Qwen4QuantMatrixSpec> {
    let rows = a.out_dim + b.out_dim;
    let cols = a.in_dim;
    let mut spec = concat_matrix_specs(a, b, allow_q4)?;
    spec.rows = rows;
    spec.cols = cols;
    Ok(spec)
}

const fn quant_kind_to_ggml(kind: Qwen4QuantKind) -> u32 {
    match kind {
        Qwen4QuantKind::F32 => GGML_TYPE_F32,
        Qwen4QuantKind::Q4_0 => GGML_TYPE_Q4_0,
        Qwen4QuantKind::Q8_0 => GGML_TYPE_Q8_0,
        Qwen4QuantKind::Q4K => GGML_TYPE_Q4_K,
        Qwen4QuantKind::Q5K => GGML_TYPE_Q5_K,
        Qwen4QuantKind::Q6K => GGML_TYPE_Q6_K,
        Qwen4QuantKind::Iq4Xs => GGML_TYPE_IQ4_XS,
        Qwen4QuantKind::Q3K => GGML_TYPE_Q3_K,
        Qwen4QuantKind::Q2K => GGML_TYPE_Q2_K,
    }
}

pub(crate) fn slab_to_expert_spec(slab: QuantizedGgmlMoeSlab) -> CoreResult<Qwen4ExpertTensorSpec> {
    let kind = map_direct_quant_kind(slab.ggml_type).ok_or(CoreError::InvalidLayout(
        "unsupported MoE expert slab quantization format for MetalResidentQwen4Session",
    ))?;
    Ok(Qwen4ExpertTensorSpec {
        num_experts: slab.num_experts,
        rows: slab.out_dim,
        cols: slab.in_dim,
        kind,
        raw_bytes: slab.raw_bytes,
    })
}

pub(crate) fn convert_hc(
    hc: HcModuleWeights,
    inject_rows: usize,
) -> CoreResult<(Qwen4HcUpload, usize)> {
    let allow_q4 = q4_fast_mode() >= 2;
    let down_inject = if inject_rows == 0 {
        let m = hc
            .down
            .or(hc.down_inject)
            .ok_or(CoreError::InvalidLayout("output_hc missing down matrix"))?;
        matrix_to_quant_spec_with_q4(m, allow_q4)?
    } else if let Some(di) = hc.down_inject {
        matrix_to_quant_spec_with_q4(di, allow_q4)?
    } else {
        let d = hc
            .down
            .ok_or(CoreError::InvalidLayout("hc missing down matrix"))?;
        let inj = hc
            .inject
            .ok_or(CoreError::InvalidLayout("hc missing inject matrix"))?;
        concat_matrix_specs_checked(d, inj, allow_q4)?
    };
    let up = matrix_to_quant_spec_with_q4(hc.up, allow_q4)?;
    let bytes = hc
        .norm
        .len()
        .saturating_mul(4)
        .saturating_add(down_inject.raw_bytes.len())
        .saturating_add(up.raw_bytes.len());
    Ok((
        Qwen4HcUpload {
            norm: hc.norm,
            down_inject,
            up,
        },
        bytes,
    ))
}

fn convert_ple(ple: PleLayerWeights) -> CoreResult<(Qwen4PleUpload, usize)> {
    let key = matrix_to_f32_vec(ple.key)?;
    let value = matrix_to_f32_vec(ple.value)?;
    let bytes = (key.len()
        + value.len()
        + ple.norm_key.len()
        + ple.norm_query.len()
        + ple.norm_conv.len()
        + ple.conv1d.len())
    .saturating_mul(4);
    Ok((
        Qwen4PleUpload {
            key,
            value,
            norm_key: ple.norm_key,
            norm_query: ple.norm_query,
            norm_conv: ple.norm_conv,
            conv1d: ple.conv1d,
        },
        bytes,
    ))
}

pub(crate) fn build_model_upload(
    config: Qwen4ResidentConfig,
    owned_layers: Vec<Qwen4LayerWeights>,
    owned_out_hc: HcModuleWeights,
    owned_out_head: QuantizedGgmlMatrix,
) -> CoreResult<(Qwen4ModelUpload, usize)> {
    let q4_mode = q4_fast_mode();
    let allow_body_q4 = q4_mode >= 1;
    let allow_head_q4 = q4_mode >= 2;
    let mut total_bytes = 0_usize;
    let mut gpu_layers = Vec::with_capacity(owned_layers.len());

    for layer in owned_layers {
        let hc_attn_src = layer
            .hc_attn
            .ok_or(CoreError::InvalidLayout("layer missing hc_attn"))?;
        let (hc_attn, b) = convert_hc(hc_attn_src, config.hc_count)?;
        total_bytes = total_bytes.saturating_add(b);

        let ple = match layer.ple {
            Some(p) => {
                let (up, pb) = convert_ple(p)?;
                total_bytes = total_bytes.saturating_add(pb);
                Some(up)
            }
            None => None,
        };

        let attn = match layer.mixer {
            Qwen4MixerWeights::GatedDeltaNet(dn) => {
                let qkv_gate = if dn.fused_qkv_gate {
                    matrix_to_quant_spec_with_q4(dn.qkv_proj, allow_body_q4)?
                } else {
                    let gp = dn
                        .gate_proj
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing gate_proj"))?;
                    concat_matrix_specs_checked(dn.qkv_proj, gp, allow_body_q4)?
                };
                let beta_alpha = if let Some(ba) = dn.beta_alpha_proj {
                    matrix_to_quant_spec_with_q4(ba, allow_body_q4)?
                } else {
                    let b_m = dn
                        .beta_proj
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing beta_proj"))?;
                    let a_m = dn
                        .alpha_proj
                        .ok_or(CoreError::InvalidLayout("DeltaNet missing alpha_proj"))?;
                    concat_matrix_specs_checked(b_m, a_m, allow_body_q4)?
                };
                let conv1d = dn
                    .ssm_conv1d
                    .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_conv1d"))?;
                let ssm_a = dn
                    .ssm_a
                    .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_a"))?;
                let dt_bias = dn
                    .ssm_dt_bias
                    .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_dt_bias"))?;
                let ssm_norm = dn
                    .ssm_norm
                    .ok_or(CoreError::InvalidLayout("DeltaNet missing ssm_norm"))?;
                let ssm_out = matrix_to_quant_spec_with_q4(dn.ssm_out, allow_body_q4)?;
                total_bytes = total_bytes
                    .saturating_add(qkv_gate.raw_bytes.len())
                    .saturating_add(beta_alpha.raw_bytes.len())
                    .saturating_add(
                        (conv1d.len() + ssm_a.len() + dt_bias.len() + ssm_norm.len())
                            .saturating_mul(4),
                    )
                    .saturating_add(ssm_out.raw_bytes.len());
                Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
                    qkv_gate,
                    beta_alpha,
                    conv1d,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    ssm_out,
                })
            }
            Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                let wq = matrix_to_quant_spec_with_q4(gqa.q_proj, allow_body_q4)?;
                let wk = matrix_to_quant_spec_with_q4(gqa.k_proj, allow_body_q4)?;
                let wv = matrix_to_quant_spec_with_q4(gqa.v_proj, allow_body_q4)?;
                let wo = matrix_to_quant_spec_with_q4(gqa.o_proj, allow_body_q4)?;
                let q_norm = gqa
                    .q_norm
                    .ok_or(CoreError::InvalidLayout("FullAttn missing q_norm"))?;
                let k_norm = gqa
                    .k_norm
                    .ok_or(CoreError::InvalidLayout("FullAttn missing k_norm"))?;
                total_bytes = total_bytes
                    .saturating_add(wq.raw_bytes.len())
                    .saturating_add(wk.raw_bytes.len())
                    .saturating_add(wv.raw_bytes.len())
                    .saturating_add(wo.raw_bytes.len())
                    .saturating_add((q_norm.len() + k_norm.len()).saturating_mul(4));
                Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                })
            }
            Qwen4MixerWeights::MoeOnlyBypass => {
                return Err(CoreError::InvalidLayout(
                    "MoeOnlyBypass layer cannot upload to full hybrid GPU driver",
                ));
            }
        };

        let hc_ffn_src = layer
            .hc_ffn
            .ok_or(CoreError::InvalidLayout("layer missing hc_ffn"))?;
        let (hc_ffn, fb) = convert_hc(hc_ffn_src, config.hc_count)?;
        total_bytes = total_bytes.saturating_add(fb);

        let (router, shexp_gate_inp_opt, gate_s, up_s, down_s, sg_opt, su_opt, sd_opt) = layer
            .moe
            .into_resident_parts()
            .ok_or(CoreError::InvalidLayout("MoE slabs not resident"))?;
        let router_w = matrix_to_f32_vec(router)?;
        let shexp_gate_inp =
            shexp_gate_inp_opt.ok_or(CoreError::InvalidLayout("MoE missing shared_gate_inp"))?;
        let gate_exps = slab_to_expert_spec(gate_s)?;
        let up_exps = slab_to_expert_spec(up_s)?;
        let down_exps = slab_to_expert_spec(down_s)?;
        let shexp_gate = matrix_to_quant_spec_with_q4(
            sg_opt.ok_or(CoreError::InvalidLayout("MoE missing shared_gate"))?,
            allow_body_q4,
        )?;
        let shexp_up = matrix_to_quant_spec_with_q4(
            su_opt.ok_or(CoreError::InvalidLayout("MoE missing shared_up"))?,
            allow_body_q4,
        )?;
        let shexp_down = matrix_to_quant_spec_with_q4(
            sd_opt.ok_or(CoreError::InvalidLayout("MoE missing shared_down"))?,
            allow_body_q4,
        )?;

        total_bytes = total_bytes
            .saturating_add((router_w.len() + shexp_gate_inp.len()).saturating_mul(4))
            .saturating_add(gate_exps.raw_bytes.len())
            .saturating_add(up_exps.raw_bytes.len())
            .saturating_add(down_exps.raw_bytes.len())
            .saturating_add(shexp_gate.raw_bytes.len())
            .saturating_add(shexp_up.raw_bytes.len())
            .saturating_add(shexp_down.raw_bytes.len());

        gpu_layers.push(Qwen4LayerUpload {
            hc_attn,
            ple,
            attn,
            hc_ffn,
            moe: Qwen4MoEUpload {
                router_w,
                shexp_gate_inp,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            },
        });
    }

    let (output_hc, ohb) = convert_hc(owned_out_hc, 0)?;
    let output_weight = matrix_to_quant_spec_with_q4(owned_out_head, allow_head_q4)?;
    total_bytes = total_bytes
        .saturating_add(ohb)
        .saturating_add(output_weight.raw_bytes.len());

    Ok((
        Qwen4ModelUpload {
            config,
            layers: gpu_layers,
            output_hc,
            output_weight,
        },
        total_bytes,
    ))
}

pub(crate) fn check_qwen35_dense_eligibility(
    params: &ResidentBuildParams<'_>,
    layers: &[Qwen4LayerWeights],
    output_head: Option<&QuantizedGgmlMatrix>,
) -> Option<Qwen35DenseConfig> {
    if layers.is_empty()
        || params.hidden_dim == 0
        || params.hc_streams != 1
        || params.vocab_size == 0
        || params.output_norm.len() != params.hidden_dim
    {
        return None;
    }
    let out_head = output_head?;
    if !matrix_is_compatible(out_head, params.vocab_size, params.hidden_dim) {
        return None;
    }

    let mut ffn_dim_opt: Option<usize> = None;
    let mut dn_dims: Option<(usize, usize, usize, usize, usize)> = None;

    for layer in layers {
        if layer.hc_attn.is_some()
            || layer.hc_ffn.is_some()
            || layer.ple.is_some()
            || layer.attn_norm.len() != params.hidden_dim
            || layer.ffn_norm.len() != params.hidden_dim
        {
            return None;
        }
        let dense = layer.dense_ffn.as_ref()?;
        let ffn_dim = dense.gate_proj.out_dim;
        if ffn_dim == 0 {
            return None;
        }
        if let Some(prev) = ffn_dim_opt {
            if prev != ffn_dim {
                return None;
            }
        } else {
            ffn_dim_opt = Some(ffn_dim);
        }
        if !matrix_is_compatible(&dense.gate_proj, ffn_dim, params.hidden_dim)
            || !matrix_is_compatible(&dense.up_proj, ffn_dim, params.hidden_dim)
            || !matrix_is_compatible(&dense.down_proj, params.hidden_dim, ffn_dim)
        {
            return None;
        }

        match &layer.mixer {
            Qwen4MixerWeights::GatedDeltaNet(dn) => {
                if dn.num_k_heads == 0
                    || dn.num_v_heads == 0
                    || dn.k_dim == 0
                    || dn.v_dim == 0
                    || dn.k_dim > 256
                    || dn.v_dim > 256
                    || dn.ssm_conv_kernel == 0
                {
                    return None;
                }
                let cur = (
                    dn.num_k_heads,
                    dn.num_v_heads,
                    dn.k_dim,
                    dn.v_dim,
                    dn.ssm_conv_kernel,
                );
                if let Some(prev) = dn_dims {
                    if prev != cur {
                        return None;
                    }
                } else {
                    dn_dims = Some(cur);
                }
                let k_total = dn.num_k_heads * dn.k_dim;
                let v_total = dn.num_v_heads * dn.v_dim;
                let conv_ch = 2 * k_total + v_total;
                let qkv_ok = if dn.fused_qkv_gate {
                    matrix_is_compatible(&dn.qkv_proj, conv_ch + v_total, params.hidden_dim)
                } else if let Some(gp) = &dn.gate_proj {
                    matrix_is_compatible(&dn.qkv_proj, conv_ch, params.hidden_dim)
                        && matrix_is_compatible(gp, v_total, params.hidden_dim)
                } else {
                    false
                };
                if !qkv_ok {
                    return None;
                }
                let ba_ok = if let Some(ba) = &dn.beta_alpha_proj {
                    matrix_is_compatible(ba, 2 * dn.num_v_heads, params.hidden_dim)
                } else if let (Some(b), Some(a)) = (&dn.beta_proj, &dn.alpha_proj) {
                    matrix_is_compatible(b, dn.num_v_heads, params.hidden_dim)
                        && matrix_is_compatible(a, dn.num_v_heads, params.hidden_dim)
                } else {
                    false
                };
                if !ba_ok
                    || dn.ssm_conv1d.as_ref()?.len() != conv_ch * dn.ssm_conv_kernel
                    || dn.ssm_a.as_ref()?.len() != dn.num_v_heads
                    || dn.ssm_dt_bias.as_ref()?.len() != dn.num_v_heads
                    || dn.ssm_norm.as_ref()?.len() != dn.v_dim
                    || !matrix_is_compatible(&dn.ssm_out, params.hidden_dim, v_total)
                {
                    return None;
                }
            }
            Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                if params.num_q_heads == 0
                    || params.num_kv_heads == 0
                    || params.head_dim == 0
                    || params.head_dim > 256
                    || params.num_q_heads % params.num_kv_heads != 0
                    || gqa.gate_proj.is_some()
                {
                    return None;
                }
                let q_total = params.num_q_heads * params.head_dim;
                let kv_total = params.num_kv_heads * params.head_dim;
                let wq_rows = if gqa.fused_q_gate {
                    2 * q_total
                } else {
                    q_total
                };
                if !matrix_is_compatible(&gqa.q_proj, wq_rows, params.hidden_dim)
                    || !matrix_is_compatible(&gqa.k_proj, kv_total, params.hidden_dim)
                    || !matrix_is_compatible(&gqa.v_proj, kv_total, params.hidden_dim)
                    || !matrix_is_compatible(&gqa.o_proj, params.hidden_dim, q_total)
                    || gqa.q_norm.as_ref()?.len() != params.head_dim
                    || gqa.k_norm.as_ref()?.len() != params.head_dim
                {
                    return None;
                }
            }
            Qwen4MixerWeights::MoeOnlyBypass => return None,
        }
    }

    let ffn_dim = ffn_dim_opt?;
    let (dn_kh, dn_vh, dn_kd, dn_vd, dn_ck) = dn_dims.unwrap_or((0, 0, 0, 0, 0));
    Some(Qwen35DenseConfig {
        num_layers: layers.len(),
        hidden_size: params.hidden_dim,
        ffn_dim,
        vocab_size: params.vocab_size,
        max_seq_len: resolve_max_seq_len(params.context_length),
        rms_eps: params.rms_eps,
        rope_theta: params.rope_theta,
        partial_rotary_dim: params.rotary_dim,
        rope_neox: params.rope_neox,
        full_attn_heads: params.num_q_heads,
        full_attn_kv_heads: params.num_kv_heads,
        full_attn_head_dim: params.head_dim,
        deltanet_num_k_heads: dn_kh,
        deltanet_num_v_heads: dn_vh,
        deltanet_k_dim: dn_kd,
        deltanet_v_dim: dn_vd,
        deltanet_conv_kernel: dn_ck,
        deltanet_silu_gate: params.deltanet_silu_gate,
        deltanet_grouped_k_heads: params.deltanet_grouped_k_heads,
    })
}

pub(crate) fn build_qwen35_dense_upload(
    config: Qwen35DenseConfig,
    owned_layers: Vec<Qwen4LayerWeights>,
    output_norm: Vec<f32>,
    owned_out_head: QuantizedGgmlMatrix,
) -> CoreResult<(Qwen35DenseModelUpload, usize)> {
    let q4_mode = q4_fast_mode();
    let allow_body_q4 = q4_mode >= 1;
    let allow_head_q4 = q4_mode >= 2;
    let mut total_bytes = 0_usize;
    let mut gpu_layers = Vec::with_capacity(owned_layers.len());

    for layer in owned_layers {
        let attn_norm = layer.attn_norm;
        let ffn_norm = layer.ffn_norm;
        total_bytes = total_bytes
            .saturating_add(attn_norm.len().saturating_mul(4))
            .saturating_add(ffn_norm.len().saturating_mul(4));

        let attn = match layer.mixer {
            Qwen4MixerWeights::GatedDeltaNet(dn) => {
                let (qkv, gate) = if dn.fused_qkv_gate {
                    (
                        matrix_to_quant_spec_with_q4(dn.qkv_proj, allow_body_q4)?,
                        None,
                    )
                } else {
                    let gp = dn.gate_proj.ok_or(CoreError::InvalidLayout(
                        "Qwen35 DeltaNet missing gate_proj",
                    ))?;
                    (
                        matrix_to_quant_spec_with_q4(dn.qkv_proj, allow_body_q4)?,
                        Some(matrix_to_quant_spec_with_q4(gp, allow_body_q4)?),
                    )
                };
                let beta_alpha = if let Some(ba) = dn.beta_alpha_proj {
                    matrix_to_quant_spec_with_q4(ba, allow_body_q4)?
                } else {
                    let b_m = dn.beta_proj.ok_or(CoreError::InvalidLayout(
                        "Qwen35 DeltaNet missing beta_proj",
                    ))?;
                    let a_m = dn.alpha_proj.ok_or(CoreError::InvalidLayout(
                        "Qwen35 DeltaNet missing alpha_proj",
                    ))?;
                    concat_matrix_specs_checked(b_m, a_m, allow_body_q4)?
                };
                let conv1d = dn.ssm_conv1d.ok_or(CoreError::InvalidLayout(
                    "Qwen35 DeltaNet missing ssm_conv1d",
                ))?;
                let ssm_a = dn
                    .ssm_a
                    .ok_or(CoreError::InvalidLayout("Qwen35 DeltaNet missing ssm_a"))?;
                let dt_bias = dn.ssm_dt_bias.ok_or(CoreError::InvalidLayout(
                    "Qwen35 DeltaNet missing ssm_dt_bias",
                ))?;
                let ssm_norm = dn
                    .ssm_norm
                    .ok_or(CoreError::InvalidLayout("Qwen35 DeltaNet missing ssm_norm"))?;
                let ssm_out = matrix_to_quant_spec_with_q4(dn.ssm_out, allow_body_q4)?;
                total_bytes = total_bytes
                    .saturating_add(qkv.raw_bytes.len())
                    .saturating_add(gate.as_ref().map_or(0, |g| g.raw_bytes.len()))
                    .saturating_add(beta_alpha.raw_bytes.len())
                    .saturating_add(
                        (conv1d.len() + ssm_a.len() + dt_bias.len() + ssm_norm.len())
                            .saturating_mul(4),
                    )
                    .saturating_add(ssm_out.raw_bytes.len());
                Qwen35AttnUpload::DeltaNet(Qwen35DeltaNetUpload {
                    qkv,
                    gate,
                    beta_alpha,
                    conv1d,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    ssm_out,
                })
            }
            Qwen4MixerWeights::PartialRopeGqa(gqa) => {
                let wq = matrix_to_quant_spec_with_q4(gqa.q_proj, allow_body_q4)?;
                let wk = matrix_to_quant_spec_with_q4(gqa.k_proj, allow_body_q4)?;
                let wv = matrix_to_quant_spec_with_q4(gqa.v_proj, allow_body_q4)?;
                let wo = matrix_to_quant_spec_with_q4(gqa.o_proj, allow_body_q4)?;
                let q_norm = gqa
                    .q_norm
                    .ok_or(CoreError::InvalidLayout("Qwen35 FullAttn missing q_norm"))?;
                let k_norm = gqa
                    .k_norm
                    .ok_or(CoreError::InvalidLayout("Qwen35 FullAttn missing k_norm"))?;
                total_bytes = total_bytes
                    .saturating_add(wq.raw_bytes.len())
                    .saturating_add(wk.raw_bytes.len())
                    .saturating_add(wv.raw_bytes.len())
                    .saturating_add(wo.raw_bytes.len())
                    .saturating_add((q_norm.len() + k_norm.len()).saturating_mul(4));
                Qwen35AttnUpload::FullAttn(Qwen4FullAttnUpload {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                })
            }
            Qwen4MixerWeights::MoeOnlyBypass => {
                return Err(CoreError::InvalidLayout(
                    "MoeOnlyBypass layer cannot upload to Qwen35 dense GPU driver",
                ));
            }
        };

        let dense = layer
            .dense_ffn
            .ok_or(CoreError::InvalidLayout("Qwen35 layer missing dense_ffn"))?;
        let gate = matrix_to_quant_spec_with_q4(dense.gate_proj, allow_body_q4)?;
        let up = matrix_to_quant_spec_with_q4(dense.up_proj, allow_body_q4)?;
        let down = matrix_to_quant_spec_with_q4(dense.down_proj, allow_body_q4)?;
        total_bytes = total_bytes
            .saturating_add(gate.raw_bytes.len())
            .saturating_add(up.raw_bytes.len())
            .saturating_add(down.raw_bytes.len());

        gpu_layers.push(Qwen35DenseLayerUpload {
            attn_norm,
            attn,
            ffn_norm,
            ffn: Qwen35DenseFfnUpload { gate, up, down },
        });
    }

    let output_weight = matrix_to_quant_spec_with_q4(owned_out_head, allow_head_q4)?;
    total_bytes = total_bytes
        .saturating_add(output_norm.len().saturating_mul(4))
        .saturating_add(output_weight.raw_bytes.len());

    Ok((
        Qwen35DenseModelUpload {
            config,
            layers: gpu_layers,
            output_norm,
            output_weight,
        },
        total_bytes,
    ))
}
