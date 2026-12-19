//! Extended concrete reference dispatchers for the 64-op `.v1` catalog (`A1-C1`),
//! eliminating silent identity-copy fallbacks and toy placeholders across codecs, VQ, MoE,
//! KV, Engram, Merkle integrity, calibration stats, and QAT STE.

use crate::act_quant::{ActScales, QuantizedActivation, activation_dequantize};
use crate::ds_hc_engram::{DS41_HC_STREAMS, engram_inject};
use crate::kv::{
    KvRebindRequest, KvRole, KvSlotLease, KvStateProtocol, SealedKvPage, SlotRebindOutcome,
    kv_decode, kv_slot_rebind,
};
use crate::linear::{
    ActQuantMode, AliasProjectInput, AliasProjectMode, alias_project, correction_apply,
    correction_factor_digest,
};
use crate::moe::{
    ActClampSpec, ExpertWeights, MoeActivation, MoeDownOutput, RouteWeightSite, TokenRoute,
    moe_bucket, moe_down, moe_gate_up, moe_reduce,
};
use crate::moe_route::channel_select;
use crate::registry::{HostQuantCall, OpRunStats};
use crate::weights::QuantWeightMatrix;
use sha2::{Digest as Sha2Digest, Sha256};
use std::collections::BTreeMap;
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_quant_codec::{
    AffineBiasBlockTensor, AffineZpBlockTensor, BlackwellNvfp4Tensor, decode_affine_bias,
    decode_affine_zp, decode_blackwell_nvfp4_g16, decode_ggml_nvfp4_g64,
};
use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, DType, Digest, OpId, QuantDomain, QuantErrorCode,
};
use tensvode_quant_ir::{
    Binding, CorrectionDescriptor, ExpertOrigin, ParamKey, ParamRole, QuantSpec, ResidencyKind,
};
use tensvode_quant_transform::{
    ChannelScalePairSpec, EvidenceSteerConfig, LoopSafetyMode, OrthoProjectSpec,
    apply_channel_scale_pair, apply_evidence_steer, apply_residual_ortho_project,
    fit_cayley_rotation,
};
use tensvode_quant_vector::{
    VqCodebook, decode_out_pair, train_out_pair_matrix, vq_assign, vq_gather, vq_train,
};

pub(crate) fn write_f32_checked(
    outputs: &mut [&mut [f32]],
    out_idx: usize,
    src: &[f32],
    op_name: &'static str,
    stats: &mut OpRunStats,
) -> CoreResult<()> {
    let Some(dst) = outputs.get_mut(out_idx) else {
        return Ok(());
    };
    if dst.len() < src.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            op_name,
            format!(
                "output f32 buffer[{out_idx}] len {} < required {}",
                dst.len(),
                src.len()
            ),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    stats.bytes_written += (src.len() * 4) as u64;
    Ok(())
}

pub(crate) fn write_bytes_checked(
    outputs: &mut [&mut [u8]],
    out_idx: usize,
    src: &[u8],
    op_name: &'static str,
    stats: &mut OpRunStats,
) -> CoreResult<()> {
    let Some(dst) = outputs.get_mut(out_idx) else {
        return Ok(());
    };
    if dst.len() < src.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            op_name,
            format!(
                "output byte buffer[{out_idx}] len {} < required {}",
                dst.len(),
                src.len()
            ),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    stats.bytes_written += src.len() as u64;
    Ok(())
}

pub(crate) fn parse_u32_le_exact(raw: &[u8], op_name: &'static str) -> CoreResult<Vec<u32>> {
    if !raw.len().is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            op_name,
            format!(
                "byte slice length {} is not a multiple of 4 for u32 LE",
                raw.len()
            ),
        ));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

pub(crate) fn parse_u16_le_exact(raw: &[u8], op_name: &'static str) -> CoreResult<Vec<u16>> {
    if !raw.len().is_multiple_of(2) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            op_name,
            format!(
                "byte slice length {} is not a multiple of 2 for u16 LE",
                raw.len()
            ),
        ));
    }
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect())
}

pub(crate) fn parse_kv_protocol(raw: Option<&str>) -> CoreResult<KvStateProtocol> {
    match raw.unwrap_or("fp8_g32_ue8m0.v1") {
        "fp8_g32_ue8m0.v1" | "fp8" => Ok(KvStateProtocol::Fp8G32Ue8m0V1),
        "fp4_g16_e4m3.v1" | "fp4_g16" => Ok(KvStateProtocol::Fp4G16E4m3V1),
        "fp4_g32_ue8m0.v1" | "fp4_g32" => Ok(KvStateProtocol::Fp4G32Ue8m0V1),
        "int8_f16_scale.v1" | "int8" => Ok(KvStateProtocol::Int8F16ScaleV1),
        other => Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "kv.protocol",
            format!("unknown KV state protocol `{other}`"),
        )),
    }
}

pub(crate) fn parse_kv_role(raw: Option<&str>) -> CoreResult<KvRole> {
    match raw.unwrap_or("k") {
        "k" | "K" => Ok(KvRole::K),
        "v" | "V" => Ok(KvRole::V),
        other => Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "kv.role",
            format!("unknown KV role `{other}`"),
        )),
    }
}

pub(crate) fn dispatch_extended_op(
    id: OpId,
    call: &mut HostQuantCall<'_>,
    cancel: &CancelToken,
    stats: &mut OpRunStats,
) -> CoreResult<()> {
    match id {
        OpId::LayoutRepackV1 => {
            let raw = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "layout.repack.v1 requires input bytes",
                )
            })?;
            let rows = call.shape.attrs.get_u64("rows").unwrap_or(1) as usize;
            let row_bytes = call
                .shape
                .attrs
                .get_u64("row_bytes")
                .unwrap_or(raw.len() as u64) as usize;
            let align = call.shape.attrs.get_u64("align_bytes").unwrap_or(16) as usize;
            if rows == 0 || row_bytes == 0 || align == 0 || raw.len() != rows * row_bytes {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "layout.repack.v1 invalid rows/row_bytes/align geometry",
                ));
            }
            let padded_row = row_bytes.div_ceil(align) * align;
            let mut repacked = vec![0_u8; rows * padded_row];
            for r in 0..rows {
                repacked[r * padded_row..r * padded_row + row_bytes]
                    .copy_from_slice(&raw[r * row_bytes..(r + 1) * row_bytes]);
            }
            write_bytes_checked(&mut call.outputs_bytes, 0, &repacked, id.as_str(), stats)?;
            stats.bytes_read = raw.len() as u64;
            stats.elements_processed = repacked.len() as u64;
        }
        OpId::Nvfp4MicroScaleV1 => {
            let mode = call
                .shape
                .attrs
                .get_str("format_id")
                .unwrap_or("ggml.nvfp4.g64_ue4m3_v1");
            let n = call.shape.attrs.get_u64("num_elements").unwrap_or(64) as usize;
            let raw = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "nvfp4.micro_scale.v1 requires raw weight bytes",
                )
            })?;
            let dec = if mode == "tv.nvfp4.g16_e4m3_global_v1" {
                let global_scale = call.shape.attrs.get_f64("global_scale").unwrap_or(1.0) as f32;
                let t = BlackwellNvfp4Tensor {
                    num_elements: n,
                    global_scale,
                    raw_blocks: raw.to_vec(),
                };
                decode_blackwell_nvfp4_g16(&t)?
            } else {
                decode_ggml_nvfp4_g64(raw, n)?
            };
            write_f32_checked(&mut call.outputs_f32, 0, &dec, id.as_str(), stats)?;
            stats.bytes_read = raw.len() as u64;
            stats.elements_processed = dec.len() as u64;
        }
        OpId::AffineDecodeV1 => {
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
            let n = call.shape.attrs.get_u64("num_elements").unwrap_or(32) as usize;
            let variant = call.shape.attrs.get_str("variant").unwrap_or("zp");
            let packed = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing packed codes",
                )
            })?;
            let scales = call.inputs_bytes.get(1).copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing scales_f16_le",
                )
            })?;
            let zp_or_bias = call.inputs_bytes.get(2).copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing zp/bias bytes",
                )
            })?;
            let dec = if variant == "bias" {
                let t = AffineBiasBlockTensor {
                    bits,
                    group_size: gs,
                    num_elements: n,
                    packed_codes: packed.to_vec(),
                    scales_f16_le: scales.to_vec(),
                    biases_f16_le: zp_or_bias.to_vec(),
                };
                decode_affine_bias(&t)?
            } else {
                let t = AffineZpBlockTensor {
                    bits,
                    group_size: gs,
                    num_elements: n,
                    packed_codes: packed.to_vec(),
                    scales_f16_le: scales.to_vec(),
                    zero_points: zp_or_bias.to_vec(),
                };
                decode_affine_zp(&t)?
            };
            write_f32_checked(&mut call.outputs_f32, 0, &dec, id.as_str(), stats)?;
            stats.elements_processed = dec.len() as u64;
        }
        OpId::ActivationDequantizeV1 => {
            let rows = call.shape.attrs.get_u64("rows").unwrap_or(1) as usize;
            let cols = call.shape.attrs.get_u64("cols").unwrap_or(32) as usize;
            let codes = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing activation codes",
                )
            })?;
            let scales_raw = call.inputs_bytes.get(1).copied().unwrap_or(&[]);
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
            let (mode, scales) = match call.shape.attrs.get_str("mode").unwrap_or("fp8_ue8m0") {
                "int8_row" => {
                    let s_f32: Vec<f32> = parse_u32_le_exact(scales_raw, id.as_str())?
                        .into_iter()
                        .map(f32::from_bits)
                        .collect();
                    (ActQuantMode::Int8PerRow, ActScales::F32(s_f32))
                }
                "int8_group" | "int8_f16" => {
                    let s_f32: Vec<f32> = parse_u32_le_exact(scales_raw, id.as_str())?
                        .into_iter()
                        .map(f32::from_bits)
                        .collect();
                    (ActQuantMode::Int8PerGroup(gs), ActScales::F32(s_f32))
                }
                "fp4_ue8m0" => (
                    ActQuantMode::Fp4E2M1G32Ue8m0,
                    ActScales::Ue8m0(scales_raw.to_vec()),
                ),
                "fp4_e4m3" => (
                    ActQuantMode::Fp4E2M1G16E4M3,
                    ActScales::E4m3WithGlobal {
                        micro_scales: scales_raw.to_vec(),
                        global_scale: call.shape.attrs.get_f64("global_scale").unwrap_or(1.0)
                            as f32,
                    },
                ),
                _ => (
                    ActQuantMode::Fp8E4M3G32Ue8m0,
                    ActScales::Ue8m0(scales_raw.to_vec()),
                ),
            };
            let aq = QuantizedActivation {
                mode,
                rows,
                cols,
                group_size: gs,
                codes: codes.to_vec(),
                scales,
            };
            let dec = activation_dequantize(&aq, cancel)?;
            write_f32_checked(&mut call.outputs_f32, 0, &dec, id.as_str(), stats)?;
            stats.elements_processed = dec.len() as u64;
        }
        OpId::ChannelScalePairV1 => {
            if call.inputs_f32.len() < 3 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "channel.scale_pair.v1 requires inputs_f32 = [weights, acts, scales]",
                ));
            }
            let rows_n = call.shape.attrs.get_u64("rows_n").unwrap_or(1) as usize;
            let rows_m = call.shape.attrs.get_u64("rows_m").unwrap_or(1) as usize;
            let cols_k = call.inputs_f32[2].len();
            let spec = ChannelScalePairSpec::new(call.inputs_f32[2].to_vec())?;
            let (w_scaled, a_scaled) = apply_channel_scale_pair(
                call.inputs_f32[0],
                call.inputs_f32[1],
                rows_n,
                rows_m,
                cols_k,
                &spec,
            )?;
            write_f32_checked(&mut call.outputs_f32, 0, &w_scaled, id.as_str(), stats)?;
            write_f32_checked(&mut call.outputs_f32, 1, &a_scaled, id.as_str(), stats)?;
            stats.elements_processed = (w_scaled.len() + a_scaled.len()) as u64;
        }
        OpId::VqTrainV1 => {
            let samples = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing VQ samples",
                )
            })?;
            let dim = call.shape.attrs.get_u64("dim").unwrap_or(2) as usize;
            let k = call.shape.attrs.get_u64("codebook_size").unwrap_or(4) as usize;
            let seed = call.shape.attrs.get_u64("seed").unwrap_or(7);
            let iters = call.shape.attrs.get_u64("max_iters").unwrap_or(16) as usize;
            let cb = vq_train(samples, dim, k, seed, iters, 1e-5, None, cancel)?;
            let centroids_f32: Vec<f32> = cb.centroids_f16.iter().map(|&b| f16_to_f32(b)).collect();
            write_f32_checked(&mut call.outputs_f32, 0, &centroids_f32, id.as_str(), stats)?;
            stats.elements_processed = centroids_f32.len() as u64;
        }
        OpId::VqAssignV1 => {
            if call.inputs_f32.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "vq.assign.v1 requires [subvectors, centroids]",
                ));
            }
            let dim = call.shape.attrs.get_u64("dim").unwrap_or(2) as usize;
            let k = call.inputs_f32[1].len() / dim.max(1);
            let centroids_f16: Vec<u16> =
                call.inputs_f32[1].iter().map(|&v| f32_to_f16(v)).collect();
            let cb = VqCodebook::new(dim, k, centroids_f16, None, 0)?;
            let idx = vq_assign(call.inputs_f32[0], &cb, None)?;
            let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
            write_bytes_checked(&mut call.outputs_bytes, 0, &bytes, id.as_str(), stats)?;
            stats.elements_processed = idx.len() as u64;
        }
        OpId::VqGatherV1 => {
            let raw_idx = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing u16 LE indices",
                )
            })?;
            let centroids = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing centroids",
                )
            })?;
            let dim = call.shape.attrs.get_u64("dim").unwrap_or(2) as usize;
            let k = centroids.len() / dim.max(1);
            let idx = parse_u16_le_exact(raw_idx, id.as_str())?;
            let centroids_f16: Vec<u16> = centroids.iter().map(|&v| f32_to_f16(v)).collect();
            let cb = VqCodebook::new(dim, k, centroids_f16, None, 0)?;
            let gathered = vq_gather(&idx, &cb, None)?;
            write_f32_checked(&mut call.outputs_f32, 0, &gathered, id.as_str(), stats)?;
            stats.elements_processed = gathered.len() as u64;
        }
        OpId::VqPairPackV1 => {
            let w = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing weight matrix",
                )
            })?;
            let rows = call.shape.attrs.get_u64("rows").unwrap_or(2) as usize;
            let cols = call
                .shape
                .attrs
                .get_u64("cols")
                .unwrap_or((w.len() / rows.max(1)) as u64) as usize;
            let b = call.shape.attrs.get_u64("bits_per_pair").unwrap_or(4) as u8;
            let seed = call.shape.attrs.get_u64("seed").unwrap_or(1);
            let mat = train_out_pair_matrix(w, rows, cols, b, seed, 8, cancel)?;
            let dec = decode_out_pair(&mat)?;
            write_bytes_checked(
                &mut call.outputs_bytes,
                0,
                &mat.packed_indices,
                id.as_str(),
                stats,
            )?;
            write_f32_checked(&mut call.outputs_f32, 0, &dec, id.as_str(), stats)?;
            stats.elements_processed = dec.len() as u64;
        }
        OpId::AliasProjectV1 => {
            if call.inputs_f32.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "alias.project.v1 requires [x_or_ids, weight_f32]",
                ));
            }
            let rows = call.shape.attrs.get_u64("vocab_size").unwrap_or(1) as usize;
            let cols = call
                .shape
                .attrs
                .get_u64("hidden_dim")
                .unwrap_or((call.inputs_f32[1].len() / rows.max(1)) as u64)
                as usize;
            let w = QuantWeightMatrix::dense_f32(rows, cols, call.inputs_f32[1].to_vec())?;
            let binding = Binding {
                param_key: ParamKey {
                    source_model_rev: "ref".to_string(),
                    source_content_sha256: Digest::hash_domain("alias_ref", b"src"),
                    logical_node_id: "shared.embed".to_string(),
                    layer_idx: None,
                    role: ParamRole::Embed,
                    expert_origin: ExpertOrigin::None,
                    row_range: None,
                    col_range: None,
                    alias_group: Some("tied_embed_lm_head".to_string()),
                },
                variant_id: Digest::hash_domain("alias_ref", b"embed"),
                spec: QuantSpec {
                    format_id: "tv.dense_f32_v1".to_string(),
                    domain: QuantDomain::Weight,
                    group_size: 1,
                    bits_x100: 3200,
                    transform: None,
                    correction: None,
                    residual_stages: 0,
                    codebook_digest: None,
                },
                residency: ResidencyKind::Resident,
            };
            let out = if let Some(&ids_raw) = call.inputs_bytes.first() {
                let ids = parse_u32_le_exact(ids_raw, id.as_str())?;
                alias_project(
                    &binding,
                    &w,
                    AliasProjectMode::EmbedGather,
                    AliasProjectInput::TokenIds(&ids),
                    cancel,
                )?
            } else {
                let m = call.inputs_f32[0].len() / cols.max(1);
                alias_project(
                    &binding,
                    &w,
                    AliasProjectMode::LmHeadGemm,
                    AliasProjectInput::HiddenStates {
                        data: call.inputs_f32[0],
                        batch_tokens: m,
                    },
                    cancel,
                )?
            };
            write_f32_checked(&mut call.outputs_f32, 0, &out, id.as_str(), stats)?;
            stats.elements_processed = out.len() as u64;
        }
        OpId::CorrectionApplyV1 => {
            if call.inputs_f32.len() < 3 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "correction.apply.v1 requires inputs_f32 = [x_rot, a_mat, b_mat]",
                ));
            }
            let m = call.shape.attrs.get_u64("m").unwrap_or(1) as usize;
            let k_rot = call
                .shape
                .attrs
                .get_u64("k_rot")
                .unwrap_or((call.inputs_f32[0].len() / m.max(1)) as u64)
                as usize;
            let rank = call.shape.attrs.get_u64("rank").unwrap_or(1) as usize;
            let n_out = call
                .shape
                .attrs
                .get_u64("n_out")
                .unwrap_or((call.inputs_f32[1].len() / rank.max(1)) as u64)
                as usize;
            let prefix_dig = Digest::hash_domain("corr_prefix", b"ref");
            let coord_dig = Digest::hash_domain("corr_coord", b"ref");
            let desc = CorrectionDescriptor::new(
                prefix_dig,
                rank as u32,
                coord_dig,
                correction_factor_digest(n_out, rank, call.inputs_f32[1])?,
                correction_factor_digest(rank, k_rot, call.inputs_f32[2])?,
            )?;
            let delta = correction_apply(
                call.inputs_f32[0],
                m,
                k_rot,
                n_out,
                &desc,
                prefix_dig,
                coord_dig,
                call.inputs_f32[1],
                call.inputs_f32[2],
                None,
                cancel,
            )?;
            write_f32_checked(&mut call.outputs_f32, 0, &delta, id.as_str(), stats)?;
            stats.elements_processed = delta.len() as u64;
        }
        OpId::MoeBucketV1 => {
            let ids_raw = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing route expert_ids u32 LE",
                )
            })?;
            let weights = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing route weights f32",
                )
            })?;
            let orig_ids = parse_u32_le_exact(ids_raw, id.as_str())?;
            if orig_ids.len() != weights.len() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "expert_ids and route weights length mismatch",
                ));
            }
            let mut routes = Vec::with_capacity(orig_ids.len());
            let mut experts = BTreeMap::new();
            for (tok, (&eid, &w)) in orig_ids.iter().zip(weights.iter()).enumerate() {
                routes.push(TokenRoute {
                    token_idx: tok,
                    expert_orig_id: eid,
                    weight: w,
                });
                experts.entry(eid).or_insert_with(|| {
                    let mat = QuantWeightMatrix::DenseF32 {
                        rows: 1,
                        cols: 1,
                        data: vec![1.0],
                    };
                    ExpertWeights {
                        origin_id: eid,
                        gate: Some(mat.clone()),
                        up: mat.clone(),
                        down: mat,
                    }
                });
            }
            let plan = moe_bucket(orig_ids.len(), &routes, &experts, cancel)?;
            let bucket_eids: Vec<u8> = plan
                .buckets
                .iter()
                .flat_map(|b| b.expert_orig_id.to_le_bytes())
                .collect();
            write_bytes_checked(&mut call.outputs_bytes, 0, &bucket_eids, id.as_str(), stats)?;
            stats.elements_processed = plan.buckets.len() as u64;
        }
        OpId::MoeGateUpV1 => {
            if call.inputs_f32.len() < 3 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "moe.gate_up.v1 requires inputs_f32 = [x_bucket, up_w, gate_w_or_empty]",
                ));
            }
            let m = call.shape.attrs.get_u64("m").unwrap_or(1) as usize;
            let k = call.inputs_f32[0].len() / m.max(1);
            let inter = call.inputs_f32[1].len() / k.max(1);
            let up = QuantWeightMatrix::dense_f32(inter, k, call.inputs_f32[1].to_vec())?;
            let (act, gate) = if call.inputs_f32[2].is_empty() {
                (MoeActivation::ReLu2TwoProj, None)
            } else {
                (
                    MoeActivation::SiLuGated,
                    Some(QuantWeightMatrix::dense_f32(
                        inter,
                        k,
                        call.inputs_f32[2].to_vec(),
                    )?),
                )
            };
            let expert = ExpertWeights {
                origin_id: 0,
                gate,
                up,
                down: QuantWeightMatrix::dense_f32(k, inter, vec![0.0; k * inter])?,
            };
            let h = moe_gate_up(
                call.inputs_f32[0],
                m,
                &expert,
                act,
                ActClampSpec::None,
                None,
                cancel,
            )?;
            write_f32_checked(&mut call.outputs_f32, 0, &h, id.as_str(), stats)?;
            stats.elements_processed = h.len() as u64;
        }
        OpId::MoeDownV1 => {
            if call.inputs_f32.len() < 3 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "moe.down.v1 requires inputs_f32 = [h_bucket, down_w, route_weights]",
                ));
            }
            let m = call.inputs_f32[2].len();
            let inter = call.inputs_f32[0].len() / m.max(1);
            let hidden = call.inputs_f32[1].len() / inter.max(1);
            let down = QuantWeightMatrix::dense_f32(hidden, inter, call.inputs_f32[1].to_vec())?;
            let out = moe_down(
                call.inputs_f32[0],
                m,
                call.inputs_f32[2],
                RouteWeightSite::BeforeDownCast,
                DType::FP32,
                None,
                &down,
                cancel,
            )?;
            write_f32_checked(&mut call.outputs_f32, 0, &out.y_bucket, id.as_str(), stats)?;
            stats.elements_processed = out.y_bucket.len() as u64;
        }
        OpId::MoeReduceV1 => {
            if call.inputs_f32.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "moe.reduce.v1 requires bucket_output in inputs_f32[0]",
                ));
            }
            let num_tokens = call.shape.attrs.get_u64("num_tokens").unwrap_or(1) as usize;
            let hidden = call.inputs_f32[0].len() / num_tokens.max(1);
            let routes: Vec<TokenRoute> = (0..num_tokens)
                .map(|t| TokenRoute {
                    token_idx: t,
                    expert_orig_id: 0,
                    weight: 1.0,
                })
                .collect();
            let mat = QuantWeightMatrix::dense_f32(1, 1, vec![1.0])?;
            let mut experts = BTreeMap::new();
            experts.insert(
                0,
                ExpertWeights {
                    origin_id: 0,
                    gate: Some(mat.clone()),
                    up: mat.clone(),
                    down: mat,
                },
            );
            let plan = moe_bucket(num_tokens, &routes, &experts, cancel)?;
            let down_out = MoeDownOutput {
                y_bucket: call.inputs_f32[0].to_vec(),
                weight_applied: true,
            };
            let shared = call.inputs_f32.get(1).copied();
            let reduced = moe_reduce(num_tokens, hidden, &plan, &[down_out], shared, cancel)?;
            write_f32_checked(&mut call.outputs_f32, 0, &reduced, id.as_str(), stats)?;
            stats.elements_processed = reduced.len() as u64;
        }
        OpId::ChannelSelectV1 => {
            if call.inputs_f32.len() < 2 || call.inputs_bytes.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "channel.select.v1 requires inputs_f32=[up_w, down_w(, gate_w)] and inputs_bytes=[kept_u32_le]",
                ));
            }
            let hidden = call.shape.attrs.get_u64("hidden_dim").unwrap_or(2) as usize;
            let inter = call.inputs_f32[0].len() / hidden.max(1);
            let kept: Vec<usize> = parse_u32_le_exact(call.inputs_bytes[0], id.as_str())?
                .into_iter()
                .map(|v| v as usize)
                .collect();
            let up = QuantWeightMatrix::dense_f32(inter, hidden, call.inputs_f32[0].to_vec())?;
            let down = QuantWeightMatrix::dense_f32(hidden, inter, call.inputs_f32[1].to_vec())?;
            let (act, gate, kept_gate) = if let Some(&g_w) = call.inputs_f32.get(2) {
                (
                    MoeActivation::SiLuGated,
                    Some(QuantWeightMatrix::dense_f32(inter, hidden, g_w.to_vec())?),
                    Some(kept.as_slice()),
                )
            } else {
                (MoeActivation::ReLu2TwoProj, None, None)
            };
            let expert = ExpertWeights {
                origin_id: 0,
                gate,
                up,
                down,
            };
            let allow_req = call
                .shape
                .attrs
                .get_bool("allow_requantize")
                .unwrap_or(false);
            let sel = channel_select(kept_gate, &kept, &kept, &expert, act, allow_req, cancel)?;
            if let QuantWeightMatrix::DenseF32 { data, .. } = &sel.expert.up {
                write_f32_checked(&mut call.outputs_f32, 0, data, id.as_str(), stats)?;
                stats.elements_processed = data.len() as u64;
            }
        }
        OpId::KvDecodeV1 => {
            let payload = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing sealed KV payload",
                )
            })?;
            let scales = call.inputs_bytes.get(1).copied().unwrap_or(&[]);
            let protocol = parse_kv_protocol(call.shape.attrs.get_str("protocol"))?;
            let role = parse_kv_role(call.shape.attrs.get_str("role"))?;
            let valid_len = call.shape.attrs.get_u64("valid_len").unwrap_or(1) as u32;
            let head_dim = call.shape.attrs.get_u64("head_dim").unwrap_or(32) as u32;
            let mut page = SealedKvPage {
                protocol,
                role,
                layer_id: call.shape.attrs.get_u64("layer_id").unwrap_or(0) as u32,
                start_pos: call.shape.attrs.get_u64("start_pos").unwrap_or(0),
                valid_len,
                head_dim,
                payload: payload.to_vec(),
                scales: scales.to_vec(),
                page_digest: Digest([0_u8; 32]),
            };
            page.page_digest = match call.inputs_bytes.get(2) {
                Some(&dig) if dig.len() == 32 => {
                    let mut arr = [0_u8; 32];
                    arr.copy_from_slice(dig);
                    Digest(arr)
                }
                _ => page.compute_digest(),
            };
            let dec = kv_decode(&page, protocol, cancel)?;
            write_f32_checked(&mut call.outputs_f32, 0, &dec, id.as_str(), stats)?;
            stats.elements_processed = dec.len() as u64;
        }
        OpId::KvSlotRebindV1 => {
            let dom = call
                .shape
                .attrs
                .get_str("isolation_domain")
                .unwrap_or("tenant_default")
                .to_string();
            let req_dom = call
                .shape
                .attrs
                .get_str("requested_domain")
                .unwrap_or(&dom)
                .to_string();
            let slot_id = call.shape.attrs.get_u64("slot_id").unwrap_or(0) as u32;
            let generation = call.shape.attrs.get_u64("generation").unwrap_or(1);
            let target_gen = call
                .shape
                .attrs
                .get_u64("target_generation")
                .unwrap_or(generation);
            let protocol = parse_kv_protocol(call.shape.attrs.get_str("protocol"))?;
            let snap = Digest::hash_domain("kv_snap", &slot_id.to_le_bytes());
            let prefix = match call.inputs_bytes.first() {
                Some(&b) => parse_u32_le_exact(b, id.as_str())?,
                None => vec![1],
            };
            let lease = KvSlotLease {
                slot_id,
                generation,
                isolation_domain: dom,
                binding_id: snap,
                state_id: snap,
                kv_protocol: protocol,
                token_prefix: prefix.clone(),
                in_flight_refs: call.shape.attrs.get_u64("in_flight_refs").unwrap_or(0) as u32,
            };
            let req = KvRebindRequest {
                target_generation: target_gen,
                isolation_domain: req_dom,
                binding_id: snap,
                state_id: snap,
                kv_protocol: protocol,
                token_prefix: prefix,
            };
            let out = kv_slot_rebind(&lease, &req, cancel)?;
            let encoded = match out {
                SlotRebindOutcome::Reuse { lcp_key_digest, .. } => lcp_key_digest.0.to_vec(),
                SlotRebindOutcome::Invalidate { reason, .. } => format!("{reason:?}").into_bytes(),
            };
            write_bytes_checked(&mut call.outputs_bytes, 0, &encoded, id.as_str(), stats)?;
            stats.elements_processed = 1;
        }
        OpId::EngramInjectV1 => {
            if call.inputs_bytes.len() < 2 || call.inputs_f32.len() < 4 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "engram.inject.v1 requires inputs_bytes=[fp8,scales(,mask)] and inputs_f32=[wkv,q_w,k_w,h_streams]",
                ));
            }
            let num_tokens = call.shape.attrs.get_u64("num_tokens").unwrap_or(1) as usize;
            let row_dim = call.shape.attrs.get_u64("table_cols").unwrap_or(256) as usize;
            let hidden_dim = call.inputs_f32[1].len() / DS41_HC_STREAMS;
            let mask: Vec<bool> = match call.inputs_bytes.get(2) {
                Some(&m) => m.iter().map(|&b| b != 0).collect(),
                None => vec![true; num_tokens],
            };
            let wkv =
                QuantWeightMatrix::dense_f32(5 * hidden_dim, row_dim, call.inputs_f32[0].to_vec())?;
            let mut h = call.inputs_f32[3].to_vec();
            let res = engram_inject(
                call.inputs_bytes[0],
                call.inputs_bytes[1],
                num_tokens,
                row_dim,
                &wkv,
                call.inputs_f32[1],
                call.inputs_f32[2],
                &mask,
                &mut h,
                cancel,
            )?;
            write_f32_checked(&mut call.outputs_f32, 0, &h, id.as_str(), stats)?;
            let flat_gates: Vec<f32> = res.gates.iter().flat_map(|g| *g).collect();
            write_f32_checked(&mut call.outputs_f32, 1, &flat_gates, id.as_str(), stats)?;
            stats.elements_processed = h.len() as u64;
        }
        OpId::PackageSealV1
        | OpId::PackageVerifyV1
        | OpId::PackageStreamVerifyV1
        | OpId::EngramVerifyPagesV1 => {
            let payload = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing payload bytes",
                )
            })?;
            let shard_id = call.shape.attrs.get_u64("shard_id").unwrap_or(0);
            let leaf_idx = call.shape.attrs.get_u64("leaf_idx").unwrap_or(0);
            let mut hasher = Sha256::new();
            if id == OpId::EngramVerifyPagesV1 {
                let layer_id = call.shape.attrs.get_u64("layer_id").unwrap_or(1);
                let valid_rows = call.shape.attrs.get_u64("valid_rows").unwrap_or(1);
                hasher.update([0x20_u8]);
                hasher.update(shard_id.to_le_bytes());
                hasher.update(layer_id.to_le_bytes());
                hasher.update(leaf_idx.to_le_bytes());
                hasher.update(valid_rows.to_le_bytes());
                hasher.update((payload.len() as u64).to_le_bytes());
                hasher.update(payload);
            } else {
                hasher.update([0x00_u8]);
                hasher.update(shard_id.to_le_bytes());
                hasher.update(leaf_idx.to_le_bytes());
                hasher.update((payload.len() as u64).to_le_bytes());
                hasher.update(payload);
            }
            let digest = hasher.finalize();
            if id != OpId::PackageSealV1
                && let Some(&expected) = call.inputs_bytes.get(1)
            {
                if expected.len() != 32 || expected != digest.as_slice() {
                    return Err(CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        id.as_str(),
                        "domain-separated Merkle leaf digest verification failed",
                    ));
                }
            }
            write_bytes_checked(&mut call.outputs_bytes, 0, &digest, id.as_str(), stats)?;
            stats.bytes_read = payload.len() as u64;
            stats.elements_processed = 1;
        }
        OpId::StatsObserveV1 => {
            let vals = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing activation slice",
                )
            })?;
            if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    id.as_str(),
                    "stats.observe.v1 requires non-empty finite values",
                ));
            }
            let n = vals.len() as f64;
            let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
            let var = vals
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let max_abs = vals.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            write_f32_checked(
                &mut call.outputs_f32,
                0,
                &[mean as f32, var.sqrt() as f32, max_abs],
                id.as_str(),
                stats,
            )?;
            stats.elements_processed = vals.len() as u64;
        }
        OpId::StatsScoreV1 | OpId::RecoveryCompareV1 => {
            if call.inputs_f32.len() < 2 || call.inputs_f32[0].len() != call.inputs_f32[1].len() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "requires two equal-length f32 tensors [baseline, candidate]",
                ));
            }
            let (base, cand) = (call.inputs_f32[0], call.inputs_f32[1]);
            let mut sq_err = 0.0_f64;
            let mut sq_ref = 0.0_f64;
            let mut max_abs_err = 0.0_f32;
            for (&a, &b) in base.iter().zip(cand.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        id.as_str(),
                        "non-finite value in comparison tensors",
                    ));
                }
                let d = f64::from(a) - f64::from(b);
                sq_err += d * d;
                sq_ref += f64::from(a) * f64::from(a);
                max_abs_err = max_abs_err.max((a - b).abs());
            }
            let mse = (sq_err / (base.len().max(1) as f64)) as f32;
            let rel_l2 = (sq_err / sq_ref.max(1e-20)).sqrt() as f32;
            write_f32_checked(
                &mut call.outputs_f32,
                0,
                &[mse, rel_l2, max_abs_err],
                id.as_str(),
                stats,
            )?;
            stats.elements_processed = base.len() as u64;
        }
        OpId::QatFakeQuantV1 | OpId::QatSteV1 => {
            let vals = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "missing weights slice",
                )
            })?;
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            if !(2..=8).contains(&bits) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    format!("QAT bits {bits} outside 2..=8"),
                ));
            }
            let qmax = f64::from((1_i32 << (bits - 1)) - 1);
            let s_in = call.shape.attrs.get_f64("scale").unwrap_or_else(|| {
                let amax = vals
                    .iter()
                    .map(|v| f64::from(v.abs()))
                    .fold(0.0_f64, f64::max);
                if amax == 0.0 { 1.0 } else { amax / qmax }
            });
            let s_f16 = f32_to_f16(s_in as f32);
            let s_eff = f64::from(f16_to_f32(s_f16));
            if !s_eff.is_finite() || s_eff <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    id.as_str(),
                    "QAT FP16 scale underflow/non-positive",
                ));
            }
            let mut fq = Vec::with_capacity(vals.len());
            for &v in vals {
                if !v.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        id.as_str(),
                        "non-finite QAT weight",
                    ));
                }
                let q = (f64::from(v) / s_eff).round_ties_even().clamp(-qmax, qmax);
                fq.push((q * s_eff) as f32);
            }
            write_f32_checked(&mut call.outputs_f32, 0, &fq, id.as_str(), stats)?;
            if id == OpId::QatSteV1
                && let Some(&dy) = call.inputs_f32.get(1)
            {
                if dy.len() != vals.len() {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        id.as_str(),
                        "QAT STE d_out length mismatch",
                    ));
                }
                let mut dw = Vec::with_capacity(vals.len());
                let mut ds = 0.0_f64;
                let norm = 1.0 / ((vals.len() as f64) * qmax).sqrt();
                for (&w, &g) in vals.iter().zip(dy.iter()) {
                    let scaled = f64::from(w) / s_eff;
                    let gf = f64::from(g);
                    if scaled < -qmax {
                        dw.push(0.0);
                        ds += gf * (-qmax);
                    } else if scaled > qmax {
                        dw.push(0.0);
                        ds += gf * qmax;
                    } else {
                        dw.push(g);
                        ds += gf * (scaled.round_ties_even() - scaled);
                    }
                }
                write_f32_checked(&mut call.outputs_f32, 1, &dw, id.as_str(), stats)?;
                write_f32_checked(
                    &mut call.outputs_f32,
                    2,
                    &[(ds * norm) as f32],
                    id.as_str(),
                    stats,
                )?;
            }
            stats.elements_processed = vals.len() as u64;
        }
        OpId::ResidualOrthoProjectV1 => {
            if call.inputs_f32.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "residual.ortho_project.v1 requires inputs_f32 = [weights, refusal_basis, (optional protected_basis)]",
                ));
            }
            let w = call.inputs_f32[0];
            let r_flat = call.inputs_f32[1];
            let rows = call.shape.attrs.get_u64("rows").unwrap_or(1) as usize;
            let cols = call
                .shape
                .attrs
                .get_u64("cols")
                .map(|v| v as usize)
                .unwrap_or_else(|| w.len() / rows.max(1));
            if cols == 0 || !r_flat.len().is_multiple_of(cols) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "refusal_basis length not divisible by cols",
                ));
            }
            let refusal_basis: Vec<Vec<f32>> =
                r_flat.chunks_exact(cols).map(<[f32]>::to_vec).collect();
            let protected_basis: Vec<Vec<f32>> = call
                .inputs_f32
                .get(2)
                .map(|p| p.chunks_exact(cols).map(<[f32]>::to_vec).collect())
                .unwrap_or_default();
            let loop_passes = call.shape.attrs.get_u64("loop_passes").unwrap_or(1) as usize;
            let safety = if loop_passes > 1 {
                LoopSafetyMode::ScaledPerLoop { loop_passes }
            } else {
                LoopSafetyMode::FullProjection
            };
            let target_name = call
                .shape
                .attrs
                .get_str("target_name")
                .unwrap_or("residual.write");
            let spec = OrthoProjectSpec::new(refusal_basis, protected_basis, safety);
            let res = apply_residual_ortho_project(target_name, w, rows, cols, &spec, cancel)?;
            write_f32_checked(
                &mut call.outputs_f32,
                0,
                &res.projected_weights,
                id.as_str(),
                stats,
            )?;
            stats.bytes_read = (w.len() * 4) as u64;
            stats.elements_processed = w.len() as u64;
        }
        OpId::ResidualEvidenceSteerV1 => {
            if call.inputs_f32.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "residual.evidence_steer.v1 requires inputs_f32 = [hidden, steer_vec]",
                ));
            }
            let mut hidden = call.inputs_f32[0].to_vec();
            let steer_vec = call.inputs_f32[1];
            let v_truth = call.shape.attrs.get_f64("v_truthfulness").unwrap_or(1.0) as f32;
            let threshold = call.shape.attrs.get_f64("threshold").unwrap_or(0.65) as f32;
            let beta_max = call.shape.attrs.get_f64("beta_max").unwrap_or(0.25) as f32;
            let cfg = EvidenceSteerConfig {
                threshold,
                beta_max,
                preserve_norm: true,
            };
            let _ = apply_evidence_steer(&mut hidden, steer_vec, v_truth, &cfg)?;
            write_f32_checked(&mut call.outputs_f32, 0, &hidden, id.as_str(), stats)?;
            stats.bytes_read = ((hidden.len() + steer_vec.len()) * 4) as u64;
            stats.elements_processed = hidden.len() as u64;
        }
        OpId::RotationCayleyFitV1 => {
            let w = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "rotation.cayley_fit.v1 requires weights in inputs_f32[0]",
                )
            })?;
            let rows = call.shape.attrs.get_u64("rows").unwrap_or(1) as usize;
            let cols = call
                .shape
                .attrs
                .get_u64("cols")
                .map(|v| v as usize)
                .unwrap_or_else(|| w.len() / rows.max(1));
            let block_size = call
                .shape
                .attrs
                .get_u64("block_size")
                .unwrap_or(cols as u64) as usize;
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let group_size = call
                .shape
                .attrs
                .get_u64("group_size")
                .unwrap_or(block_size as u64) as usize;
            let steps = call.shape.attrs.get_u64("steps").unwrap_or(4) as usize;
            let fit = fit_cayley_rotation(
                w, rows, cols, block_size, bits, group_size, steps, 0.3, cancel,
            )?;
            write_f32_checked(
                &mut call.outputs_f32,
                0,
                &fit.spec.rotation_r,
                id.as_str(),
                stats,
            )?;
            stats.bytes_read = (w.len() * 4) as u64;
            stats.elements_processed = fit.spec.rotation_r.len() as u64;
        }
        OpId::PlanSelectV1
        | OpId::PlanLowerV1
        | OpId::BenchReplayV1
        | OpId::GptqFitBlockV1
        | OpId::CorrectionFitV1
        | OpId::ExpertResolveSlotsV1
        | OpId::ExpertReplayTraceV1
        | OpId::DraftVerifyCommitV1
        | OpId::DsAttendV1
        | OpId::LdlqFitPairsV1
        | OpId::AttnSinkCalibrateV1 => {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                id.as_str(),
                format!(
                    "operator `{}` is owned by a higher-layer crate; bind its concrete ReferenceOp via OpCatalog::register_or_replace",
                    id.as_str()
                ),
            ));
        }
        _ => {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                id.as_str(),
                format!(
                    "unhandled operator `{}` in extended dispatcher",
                    id.as_str()
                ),
            ));
        }
    }
    Ok(())
}
