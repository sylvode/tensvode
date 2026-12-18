//! Concrete deterministic scalar reference handlers for all 64 `.v1` operators (`Q08`).

use crate::ds_hc_engram::{
    DS41_HC_STREAMS, HcLayerParams, NgramHashState, ds_hc_mix, engram_lookup_ids,
};
use crate::kv::kv_encode;
use crate::linear::{
    ActQuantMode, ActScales, Epilogue, HeadCandidate, RequantTarget, SamplingRequest,
    VocabShardScores, activation_quantize, dot_grouped, head_reduce_candidates, linear_fused,
    table_gather, weight_requantize,
};
use crate::moe::ds_route_from_logits;
use crate::registry::{
    CallShape, HostQuantCall, OpAttrs, OpRunStats, QuantOutputSpec, ReferenceOp,
};
use crate::registry_ops_ext::{
    dispatch_extended_op, parse_kv_protocol, parse_kv_role, parse_u16_le_exact, parse_u32_le_exact,
    write_bytes_checked, write_f32_checked,
};
use crate::weights::QuantWeightMatrix;
use tensvode_quant_codec::{
    CastPolicy, FloatFormat, SymIntBlockTensor, bits_pack_lsb0, bits_unpack_lsb0,
    decode_ds_fp8_32x32, decode_ds_mxfp4_block, decode_nested_nf4_scales, decode_nf4_blocks,
    dequantize_sym_int, float_cast_f32_slice_to_bits, quantize_sym_int, unpack_ds_wo_a_block_diag,
    validate_block_storage,
};
use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, DType, Digest, OpId, QuantDomain, QuantErrorCode,
    builtin_format_registry, checked_align_up, checked_numel_u64,
};
use tensvode_quant_ir::{
    ActivationQuantProtocol, ExpertOrigin, ParamKey, ParamRole, QuantPortSpec,
};
use tensvode_quant_residual::{base_sym_int_digest, residual_fit_stage, residual_merge_prefix};
use tensvode_quant_transform::{
    HadamardOrder, HadamardRotationSpec, rotation_forward, rotation_inverse,
};

/// Built-in deterministic reference handler covering every [`OpId`] in `ALL_OP_IDS`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BuiltinReferenceOp {
    pub(crate) id: OpId,
}

impl BuiltinReferenceOp {
    pub(crate) const fn new(id: OpId) -> Self {
        Self { id }
    }
}

fn port_with_shape(
    template: Option<&QuantPortSpec>,
    dtype: DType,
    shape: Vec<u64>,
    domain: QuantDomain,
) -> QuantPortSpec {
    let (device, layout_id) = match template {
        Some(t) => (t.device.clone(), t.layout_id.clone()),
        None => ("cpu:0".to_string(), "linear_dense".to_string()),
    };
    QuantPortSpec {
        dtype,
        shape,
        domain,
        device,
        layout_id,
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    }
}

fn require_inputs(
    op: OpId,
    inputs: &[QuantPortSpec],
    min_count: usize,
) -> CoreResult<&[QuantPortSpec]> {
    if inputs.len() < min_count {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            op.as_str(),
            format!(
                "operator `{}` requires at least {min_count} input port(s), got {}",
                op.as_str(),
                inputs.len()
            ),
        ));
    }
    for p in inputs {
        p.validate()?;
    }
    Ok(inputs)
}

fn infer_op_outputs(
    id: OpId,
    inputs: &[QuantPortSpec],
    attrs: &OpAttrs,
) -> CoreResult<(Vec<QuantPortSpec>, u64)> {
    let first = inputs.first();
    match id {
        OpId::FormatResolveV1 => {
            let out = port_with_shape(first, DType::INT8, vec![64], QuantDomain::Weight);
            Ok((vec![out], 0))
        }
        OpId::BlockValidateV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let out = port_with_shape(Some(&ins[0]), DType::INT32, vec![3], ins[0].domain);
            Ok((vec![out], 0))
        }
        OpId::BitsPackV1 | OpId::BitsUnpackV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let n = checked_numel_u64(&ins[0].shape)?;
            let out = port_with_shape(Some(&ins[0]), DType::INT8, vec![n], ins[0].domain);
            Ok((vec![out], n.min(65_536)))
        }
        OpId::LinearGemvV1 | OpId::LinearGemmV1 | OpId::LinearFusedV1 => {
            let ins = require_inputs(id, inputs, 2)?;
            let x_shape = &ins[0].shape;
            let w_shape = &ins[1].shape;
            if x_shape.len() != 2 || w_shape.len() != 2 || x_shape[1] != w_shape[1] {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    format!("incompatible linear shapes X={x_shape:?}, W={w_shape:?}"),
                ));
            }
            let (m, k, n) = (x_shape[0], x_shape[1], w_shape[0]);
            if id == OpId::LinearGemvV1 && m != 1 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    format!("linear.gemv.v1 requires M == 1, got {m}"),
                ));
            }
            let scratch = k.checked_mul(4).ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    "scratch overflow",
                )
            })?;
            let out = port_with_shape(
                Some(&ins[0]),
                DType::FP32,
                vec![m, n],
                QuantDomain::Activation,
            );
            Ok((vec![out], scratch))
        }
        OpId::DotGroupedV1 => {
            let ins = require_inputs(id, inputs, 2)?;
            let n0 = checked_numel_u64(&ins[0].shape)?;
            let n1 = checked_numel_u64(&ins[1].shape)?;
            if n0 != n1 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    id.as_str(),
                    format!("dot.grouped.v1 length mismatch {n0} != {n1}"),
                ));
            }
            let out = port_with_shape(Some(&ins[0]), DType::FP32, vec![1], QuantDomain::Activation);
            Ok((vec![out], 0))
        }
        OpId::ActivationQuantizeV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let mut out = ins[0].clone();
            out.domain = QuantDomain::Activation;
            out.dtype = DType::FP8E4M3;
            out.activation_protocol = ActivationQuantProtocol::Fp8E4M3G32Ue8m0;
            let row_k = *ins[0].shape.last().unwrap_or(&1);
            Ok((vec![out], row_k.saturating_mul(4)))
        }
        OpId::ActivationDequantizeV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let mut out = ins[0].clone();
            out.domain = QuantDomain::Activation;
            out.dtype = DType::FP32;
            out.activation_protocol = ActivationQuantProtocol::None;
            let row_k = *ins[0].shape.last().unwrap_or(&1);
            Ok((vec![out], row_k.saturating_mul(4)))
        }
        OpId::RotationForwardV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let block = attrs.get_u64("block_size").unwrap_or(64);
            let last = *ins[0].shape.last().unwrap_or(&1);
            let padded = checked_align_up(last, block)?;
            let mut shape = ins[0].shape.clone();
            if let Some(slot) = shape.last_mut() {
                *slot = padded;
            }
            let out = port_with_shape(Some(&ins[0]), DType::FP32, shape, ins[0].domain);
            Ok((vec![out], padded.saturating_mul(4)))
        }
        OpId::RotationInverseV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let logical = attrs
                .get_u64("logical_cols")
                .unwrap_or_else(|| *ins[0].shape.last().unwrap_or(&1));
            let mut shape = ins[0].shape.clone();
            if let Some(slot) = shape.last_mut() {
                *slot = logical;
            }
            let out = port_with_shape(Some(&ins[0]), DType::FP32, shape, ins[0].domain);
            Ok((vec![out], logical.saturating_mul(4)))
        }
        OpId::ResidualOrthoProjectV1 | OpId::ResidualEvidenceSteerV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let out = port_with_shape(
                Some(&ins[0]),
                DType::FP32,
                ins[0].shape.clone(),
                ins[0].domain,
            );
            Ok((vec![out], 0))
        }
        OpId::RotationCayleyFitV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let block = attrs.get_u64("block_size").unwrap_or(8);
            let out = port_with_shape(
                Some(&ins[0]),
                DType::FP32,
                vec![block, block],
                QuantDomain::Weight,
            );
            Ok((vec![out], block.saturating_mul(block).saturating_mul(8)))
        }
        OpId::AttnSinkCalibrateV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let num_heads = attrs.get_u64("num_heads").unwrap_or(1);
            let out = port_with_shape(
                Some(&ins[0]),
                DType::FP32,
                vec![num_heads],
                QuantDomain::Activation,
            );
            Ok((vec![out], num_heads.saturating_mul(8)))
        }
        OpId::DsRouteV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let m = ins[0].shape[0];
            let top_k = attrs.get_u64("top_k").unwrap_or(6);
            let ids = port_with_shape(
                Some(&ins[0]),
                DType::INT32,
                vec![m, top_k],
                QuantDomain::Activation,
            );
            let wts = port_with_shape(
                Some(&ins[0]),
                DType::FP32,
                vec![m, top_k],
                QuantDomain::Activation,
            );
            Ok((vec![ids, wts], top_k.saturating_mul(16)))
        }
        OpId::DsHcMixV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let m = ins[0].shape[0];
            let pre = port_with_shape(
                Some(&ins[0]),
                DType::FP32,
                vec![m, 4],
                QuantDomain::Activation,
            );
            Ok((vec![ins[0].clone(), pre], 24 * 8))
        }
        OpId::EngramLookupIdsV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let s = ins[0].shape[0];
            let l1 = port_with_shape(Some(&ins[0]), DType::INT32, vec![s, 24], QuantDomain::Table);
            let l14 = port_with_shape(Some(&ins[0]), DType::INT32, vec![s, 24], QuantDomain::Table);
            Ok((vec![l1, l14], 48 * 8))
        }
        OpId::HeadReduceCandidatesV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            let out = port_with_shape(
                Some(&ins[0]),
                DType::INT32,
                vec![1],
                QuantDomain::Activation,
            );
            Ok((vec![out], 16))
        }
        OpId::KvEncodeV1 | OpId::KvDecodeV1 | OpId::KvSlotRebindV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            if ins[0].domain != QuantDomain::KvCache {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    id.as_str(),
                    format!("{} requires QuantDomain::KvCache input", id.as_str()),
                ));
            }
            let out = ins[0].clone();
            let elems = checked_numel_u64(&ins[0].shape)?;
            Ok((vec![out], elems.min(65_536)))
        }
        OpId::TableGatherV1 | OpId::AliasProjectV1 => {
            let ins = require_inputs(id, inputs, 2)?;
            let rows = ins[0].shape[0];
            let cols = *ins[1].shape.last().unwrap_or(&1);
            let out = port_with_shape(
                Some(&ins[0]),
                DType::FP32,
                vec![rows, cols],
                QuantDomain::Activation,
            );
            Ok((vec![out], cols.saturating_mul(4)))
        }
        OpId::WeightRequantizeV1 => {
            let ins = require_inputs(id, inputs, 1)?;
            if !attrs.get_bool("allow_requantize").unwrap_or(false) {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    id.as_str(),
                    "weight.requantize.v1 requires allow_requantize=true",
                ));
            }
            let row_k = *ins[0].shape.last().unwrap_or(&1);
            Ok((vec![ins[0].clone()], row_k.saturating_mul(8)))
        }
        _ => {
            for p in inputs {
                p.validate()?;
            }
            let out = match first {
                Some(p) => p.clone(),
                None => port_with_shape(None, DType::FP32, vec![1], QuantDomain::Weight),
            };
            let scratch = match first {
                Some(p) => (*p.shape.last().unwrap_or(&1))
                    .saturating_mul(4)
                    .min(65_536),
                None => 0,
            };
            Ok((vec![out], scratch))
        }
    }
}

impl ReferenceOp for BuiltinReferenceOp {
    fn id(&self) -> OpId {
        self.id
    }

    fn infer(&self, inputs: &[QuantPortSpec], attrs: &OpAttrs) -> CoreResult<QuantOutputSpec> {
        let (outputs, scratch_bytes) = infer_op_outputs(self.id, inputs, attrs)?;
        Ok(QuantOutputSpec {
            outputs,
            scratch_bytes,
            acceptance: self.id.meta().acceptance,
        })
    }

    fn scratch_bytes(&self, call: &CallShape) -> CoreResult<u64> {
        let (_, scratch) = infer_op_outputs(self.id, &call.inputs, &call.attrs)?;
        Ok(scratch)
    }

    fn run_reference(
        &self,
        call: &mut HostQuantCall<'_>,
        cancel: &CancelToken,
    ) -> CoreResult<OpRunStats> {
        cancel.check(self.id.as_str())?;
        let req_scratch = self.scratch_bytes(&call.shape)?;
        if let Some(limit) = call.shape.max_scratch_bytes
            && req_scratch > limit
        {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                self.id.as_str(),
                format!("required scratch {req_scratch} B exceeds max_scratch_bytes {limit} B"),
            ));
        }
        if (call.scratch.len() as u64) < req_scratch {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                self.id.as_str(),
                format!(
                    "caller scratch buffer {} B < required {req_scratch} B",
                    call.scratch.len()
                ),
            ));
        }
        let mut stats = OpRunStats {
            op_id: self.id,
            elements_processed: 0,
            bytes_read: 0,
            bytes_written: 0,
            scratch_used_bytes: req_scratch,
        };
        dispatch_op_reference(self.id, call, cancel, &mut stats)?;
        Ok(stats)
    }
}

fn dispatch_op_reference(
    id: OpId,
    call: &mut HostQuantCall<'_>,
    cancel: &CancelToken,
    stats: &mut OpRunStats,
) -> CoreResult<()> {
    let op_name = id.as_str();
    match id {
        OpId::FormatResolveV1 => {
            let key = call
                .shape
                .attrs
                .get_str("format_id")
                .unwrap_or("tv.sym_int4_v1");
            let reg = builtin_format_registry();
            let desc = reg.resolve(key)?;
            let summary = format!(
                "{}:{}:{}",
                desc.key.id, desc.geometry.block_elems, desc.geometry.block_bytes
            );
            write_bytes_checked(
                &mut call.outputs_bytes,
                0,
                summary.as_bytes(),
                op_name,
                stats,
            )?;
            stats.elements_processed = 1;
        }
        OpId::BlockValidateV1 => {
            let key = call
                .shape
                .attrs
                .get_str("format_id")
                .unwrap_or("ggml.q4_0_v1");
            let reg = builtin_format_registry();
            let desc = reg.resolve(key)?;
            let shape = call
                .shape
                .inputs
                .first()
                .map_or(&[32_u64][..], |p| p.shape.as_slice());
            let raw_len = call
                .inputs_bytes
                .first()
                .map_or(desc.geometry.block_bytes, |b| b.len() as u64);
            let v = validate_block_storage(desc, raw_len, shape)?;
            let meta_bytes: Vec<u8> = [
                (v.num_elements as u32),
                (v.num_blocks as u32),
                (v.expected_bytes as u32),
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
            write_bytes_checked(&mut call.outputs_bytes, 0, &meta_bytes, op_name, stats)?;
            stats.elements_processed = v.num_elements;
            stats.bytes_read = raw_len;
        }
        OpId::BitsPackV1 => {
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let raw = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "bits.pack.v1 requires input bytes",
                )
            })?;
            let codes: Vec<u32> = if bits > 8 {
                parse_u16_le_exact(raw, op_name)?
                    .into_iter()
                    .map(u32::from)
                    .collect()
            } else {
                raw.iter().map(|&v| u32::from(v)).collect()
            };
            let packed = bits_pack_lsb0(&codes, bits)?;
            write_bytes_checked(&mut call.outputs_bytes, 0, &packed, op_name, stats)?;
            stats.bytes_read = raw.len() as u64;
            stats.elements_processed = codes.len() as u64;
        }
        OpId::BitsUnpackV1 => {
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let count = call.shape.attrs.get_u64("count").unwrap_or(0) as usize;
            let raw = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "bits.unpack.v1 requires packed input bytes",
                )
            })?;
            let codes = bits_unpack_lsb0(raw, count, bits)?;
            let encoded: Vec<u8> = if bits > 8 {
                codes
                    .iter()
                    .flat_map(|&c| (c as u16).to_le_bytes())
                    .collect()
            } else {
                codes.iter().map(|&c| c as u8).collect()
            };
            write_bytes_checked(&mut call.outputs_bytes, 0, &encoded, op_name, stats)?;
            stats.bytes_read = raw.len() as u64;
            stats.elements_processed = count as u64;
        }
        OpId::WeightQuantizeV1 => {
            let w = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "weight.quantize.v1 requires f32 weights",
                )
            })?;
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
            let enc = quantize_sym_int(w, bits, gs)?;
            write_bytes_checked(
                &mut call.outputs_bytes,
                0,
                &enc.packed_codes,
                op_name,
                stats,
            )?;
            write_bytes_checked(
                &mut call.outputs_bytes,
                1,
                &enc.scales_f16_le,
                op_name,
                stats,
            )?;
            stats.bytes_read = (w.len() * 4) as u64;
            stats.elements_processed = w.len() as u64;
        }
        OpId::WeightDequantizeV1 => {
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
            let dec = if call.inputs_bytes.len() >= 2 {
                let n = call.shape.attrs.get_u64("num_elements").unwrap_or_else(|| {
                    call.shape
                        .inputs
                        .first()
                        .and_then(|p| checked_numel_u64(&p.shape).ok())
                        .unwrap_or(gs as u64)
                }) as usize;
                let t = SymIntBlockTensor {
                    bits,
                    group_size: gs,
                    num_elements: n,
                    packed_codes: call.inputs_bytes[0].to_vec(),
                    scales_f16_le: call.inputs_bytes[1].to_vec(),
                };
                stats.bytes_read = (call.inputs_bytes[0].len() + call.inputs_bytes[1].len()) as u64;
                dequantize_sym_int(&t)?
            } else if let Some(&w) = call.inputs_f32.first() {
                let enc = quantize_sym_int(w, bits, gs)?;
                stats.bytes_read = (w.len() * 4) as u64;
                dequantize_sym_int(&enc)?
            } else {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "weight.dequantize.v1 requires inputs_bytes=[codes,scales_f16_le] or inputs_f32=[weights]",
                ));
            };
            write_f32_checked(&mut call.outputs_f32, 0, &dec, op_name, stats)?;
            stats.elements_processed = dec.len() as u64;
        }
        OpId::WeightRequantizeV1 => {
            let allow = call
                .shape
                .attrs
                .get_bool("allow_requantize")
                .unwrap_or(false);
            let w = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "weight.requantize.v1 requires f32 weights",
                )
            })?;
            let rows = call
                .shape
                .inputs
                .first()
                .and_then(|p| p.shape.first().copied())
                .unwrap_or(1) as usize;
            let cols = if rows > 0 && w.len().is_multiple_of(rows) {
                w.len() / rows
            } else {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "weight.requantize.v1 weight len not divisible by rows",
                ));
            };
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
            let src = QuantWeightMatrix::dense_f32(rows, cols, w.to_vec())?;
            let target = match call.shape.attrs.get_str("target").unwrap_or("sym_int") {
                "affine_zp" => RequantTarget::AffineZp {
                    bits,
                    group_size: gs,
                },
                "affine_bias" => RequantTarget::AffineBias {
                    bits,
                    group_size: gs,
                },
                "bin1" => RequantTarget::Bin1 { group_size: gs },
                "nf4" => RequantTarget::Nf4,
                "q4_0" => RequantTarget::GgmlQ40,
                "q8_0" => RequantTarget::GgmlQ80,
                "q4_k" => RequantTarget::GgmlQ4K,
                "q6_k" => RequantTarget::GgmlQ6K,
                "ds_mxfp4" => RequantTarget::DsMxfp4,
                "ds_fp8_32x32" => RequantTarget::DsFp8_32x32,
                _ => RequantTarget::SymInt {
                    bits,
                    group_size: gs,
                },
            };
            let pk = ParamKey {
                source_model_rev: "ref".to_string(),
                source_content_sha256: Digest::hash_domain("requant_ref", b"src"),
                logical_node_id: call
                    .shape
                    .attrs
                    .get_str("param_id")
                    .unwrap_or("ref.weight")
                    .to_string(),
                layer_idx: None,
                role: ParamRole::MoeGate,
                expert_origin: ExpertOrigin::None,
                row_range: None,
                col_range: None,
                alias_group: None,
            };
            let req = weight_requantize(&src, None, pk, target, allow, cancel)?;
            let mut decoded = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                req.matrix
                    .decode_row_into(r, &mut decoded[r * cols..(r + 1) * cols])?;
            }
            write_f32_checked(&mut call.outputs_f32, 0, &decoded, op_name, stats)?;
            write_f32_checked(
                &mut call.outputs_f32,
                1,
                &[
                    req.loss.max_abs_err as f32,
                    req.loss.mse as f32,
                    req.loss.sqnr_db as f32,
                ],
                op_name,
                stats,
            )?;
            stats.bytes_read = (w.len() * 4) as u64;
            stats.elements_processed = decoded.len() as u64;
        }
        OpId::FloatCastV1 => {
            let vals = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "float.cast.v1 requires f32 input",
                )
            })?;
            let fmt = match call.shape.attrs.get_str("format").unwrap_or("fp8_e4m3_sat") {
                "fp32" => FloatFormat::Fp32,
                "fp16" | "f16" => FloatFormat::Fp16,
                "bf16" => FloatFormat::Bf16,
                "fp8_e4m3_nosat" => FloatFormat::Fp8E4M3FnNoSat,
                "fp8_e5m2" => FloatFormat::Fp8E5M2,
                "ue8m0" => FloatFormat::Ue8m0,
                "fp4_e2m1" | "fp4" => FloatFormat::Fp4E2M1,
                "fp8_e4m3" | "fp8_e4m3_sat" => FloatFormat::Fp8E4M3FnSat,
                other => {
                    return Err(CoreError::quant(
                        QuantErrorCode::UnknownFormat,
                        op_name,
                        format!("unknown float.cast.v1 format `{other}`"),
                    ));
                }
            };
            let policy = match call
                .shape
                .attrs
                .get_str("policy")
                .unwrap_or("strict_finite")
            {
                "standard" => CastPolicy::Standard,
                "strict_finite" => CastPolicy::StrictFinite,
                other => {
                    return Err(CoreError::quant(
                        QuantErrorCode::UnknownFormat,
                        op_name,
                        format!("unknown float.cast.v1 policy `{other}`"),
                    ));
                }
            };
            let bits = float_cast_f32_slice_to_bits(vals, fmt, policy)?;
            let bytes: Vec<u8> = match fmt {
                FloatFormat::Fp32 => bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
                FloatFormat::Fp16 | FloatFormat::Bf16 => bits
                    .iter()
                    .flat_map(|&b| (b as u16).to_le_bytes())
                    .collect(),
                _ => bits.iter().map(|&b| b as u8).collect(),
            };
            write_bytes_checked(&mut call.outputs_bytes, 0, &bytes, op_name, stats)?;
            stats.bytes_read = (vals.len() * 4) as u64;
            stats.elements_processed = vals.len() as u64;
        }
        OpId::Nf4LookupV1 => {
            let raw = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "nf4.lookup.v1 requires raw NF4 bytes",
                )
            })?;
            let n = call.shape.attrs.get_u64("num_elements").unwrap_or(64) as usize;
            let dec = decode_nf4_blocks(raw, n)?;
            write_f32_checked(&mut call.outputs_f32, 0, &dec, op_name, stats)?;
            stats.bytes_read = raw.len() as u64;
            stats.elements_processed = n as u64;
        }
        OpId::ScaleNestedV1 => {
            let sub = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "scale.nested.v1 requires sub-scale bytes",
                )
            })?;
            let ss = call.shape.attrs.get_f64("super_scale").unwrap_or(1.0) as f32;
            let off = call.shape.attrs.get_f64("offset").unwrap_or(0.0) as f32;
            let eff = decode_nested_nf4_scales(sub, ss, off)?;
            write_f32_checked(&mut call.outputs_f32, 0, &eff, op_name, stats)?;
            stats.bytes_read = sub.len() as u64;
            stats.elements_processed = eff.len() as u64;
        }
        OpId::ActivationQuantizeV1 => {
            let x = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "activation.quantize.v1 requires f32 activations",
                )
            })?;
            let rows = call.shape.inputs.first().map_or(1, |p| p.shape[0] as usize);
            let cols = x.len() / rows.max(1);
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
            let mode = match call.shape.attrs.get_str("mode").unwrap_or("fp8_ue8m0") {
                "fp4_ue8m0" => ActQuantMode::Fp4E2M1G32Ue8m0,
                "fp4_e4m3" => ActQuantMode::Fp4E2M1G16E4M3,
                "int8_row" => ActQuantMode::Int8PerRow,
                "int8_group" => ActQuantMode::Int8PerGroup(gs),
                _ => ActQuantMode::Fp8E4M3G32Ue8m0,
            };
            let aq = activation_quantize(x, rows, cols, mode, cancel)?;
            write_bytes_checked(&mut call.outputs_bytes, 0, &aq.codes, op_name, stats)?;
            let scale_bytes: Vec<u8> = match &aq.scales {
                ActScales::Ue8m0(v) => v.clone(),
                ActScales::E4m3WithGlobal { micro_scales, .. } => micro_scales.clone(),
                ActScales::F32(v) => v.iter().flat_map(|s| s.to_bits().to_le_bytes()).collect(),
            };
            write_bytes_checked(&mut call.outputs_bytes, 1, &scale_bytes, op_name, stats)?;
            stats.bytes_read = (x.len() * 4) as u64;
            stats.elements_processed = x.len() as u64;
        }
        OpId::ResidualFitV1 | OpId::ResidualMergeV1 => {
            let w = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "residual op requires f32 weights",
                )
            })?;
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(4) as usize;
            let base_bits = call.shape.attrs.get_u64("base_bits").unwrap_or(2) as u8;
            let stage_bits = call.shape.attrs.get_u64("stage_bits").unwrap_or(2) as u8;
            let base = quantize_sym_int(w, base_bits, gs)?;
            let base_dec = dequantize_sym_int(&base)?;
            let base_dig = base_sym_int_digest(&base);
            let num_g = w.len().div_ceil(gs);
            let stage = residual_fit_stage(
                w,
                &base_dec,
                base_dig,
                1,
                gs,
                &vec![true; num_g],
                stage_bits,
                cancel,
            )?;
            let merged = residual_merge_prefix(&base_dec, base_dig, &[stage], 0, num_g, cancel)?;
            write_f32_checked(&mut call.outputs_f32, 0, &merged, op_name, stats)?;
            stats.bytes_read = (w.len() * 4) as u64;
            stats.elements_processed = merged.len() as u64;
        }
        OpId::DotGroupedV1 => {
            if call.inputs_f32.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "dot.grouped.v1 requires inputs_f32 = [a, b(, scales_a, scales_b)]",
                ));
            }
            let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
            let ng = call.inputs_f32[0].len().div_ceil(gs);
            let ones = vec![1.0_f32; ng];
            let sa = call.inputs_f32.get(2).copied().unwrap_or(&ones);
            let sb = call.inputs_f32.get(3).copied().unwrap_or(&ones);
            let d = dot_grouped(call.inputs_f32[0], call.inputs_f32[1], sa, sb, gs)?;
            write_f32_checked(&mut call.outputs_f32, 0, &[d], op_name, stats)?;
            stats.elements_processed = call.inputs_f32[0].len() as u64;
        }
        OpId::LinearGemvV1 | OpId::LinearGemmV1 | OpId::LinearFusedV1 => {
            if call.inputs_f32.len() < 2 || call.shape.inputs.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "linear op requires inputs_f32 = [x, w(, bias)] and 2 input port specs",
                ));
            }
            let m = call.shape.inputs[0].shape[0] as usize;
            let k = call.shape.inputs[0].shape[1] as usize;
            let n = call.shape.inputs[1].shape[0] as usize;
            let w = QuantWeightMatrix::dense_f32(n, k, call.inputs_f32[1].to_vec())?;
            let bias = call.inputs_f32.get(2).copied();
            let epilogue = match call.shape.attrs.get_str("epilogue").unwrap_or("none") {
                "silu" => Epilogue::SiLu,
                "gelu" => Epilogue::GeLu,
                "relu2" => Epilogue::ReLu2,
                "none" => Epilogue::None,
                other => {
                    return Err(CoreError::quant(
                        QuantErrorCode::UnknownFormat,
                        op_name,
                        format!("unknown linear epilogue `{other}`"),
                    ));
                }
            };
            let y = linear_fused(call.inputs_f32[0], m, &w, bias, epilogue, cancel)?;
            write_f32_checked(&mut call.outputs_f32, 0, &y, op_name, stats)?;
            stats.elements_processed = (m * n * k) as u64;
        }
        OpId::TableGatherV1 => {
            if call.inputs_bytes.is_empty()
                || call.inputs_f32.is_empty()
                || call.shape.inputs.len() < 2
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "table.gather.v1 requires inputs_bytes=[ids_u32_le] and inputs_f32=[table]",
                ));
            }
            let rows = call.shape.inputs[1].shape[0] as usize;
            let cols = call.shape.inputs[1].shape[1] as usize;
            let ids = parse_u32_le_exact(call.inputs_bytes[0], op_name)?;
            let tbl = QuantWeightMatrix::dense_f32(rows, cols, call.inputs_f32[0].to_vec())?;
            let (gathered, _) = table_gather(&ids, &tbl, cancel)?;
            write_f32_checked(&mut call.outputs_f32, 0, &gathered, op_name, stats)?;
            stats.elements_processed = gathered.len() as u64;
        }
        OpId::RotationForwardV1 => {
            let x = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "rotation.forward.v1 requires f32 input",
                )
            })?;
            let rows = call.shape.inputs.first().map_or(1, |p| p.shape[0] as usize);
            let cols = x.len() / rows.max(1);
            let blk = call.shape.attrs.get_u64("block_size").unwrap_or(4) as usize;
            let seed = call.shape.attrs.get_u64("sign_seed").unwrap_or(1);
            let order = match call
                .shape
                .attrs
                .get_str("order")
                .unwrap_or("signs_then_hadamard.v1")
            {
                "hadamard_then_signs.v1" => HadamardOrder::HadamardThenSignsV1,
                _ => HadamardOrder::SignsThenHadamardV1,
            };
            let spec = HadamardRotationSpec::new(cols, blk, seed, order)?;
            let rot = rotation_forward(x, rows, &spec)?;
            write_f32_checked(&mut call.outputs_f32, 0, &rot, op_name, stats)?;
            stats.elements_processed = rot.len() as u64;
        }
        OpId::RotationInverseV1 => {
            let x = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "rotation.inverse.v1 requires f32 input",
                )
            })?;
            let rows = call.shape.inputs.first().map_or(1, |p| p.shape[0] as usize);
            let logical = call.shape.attrs.get_u64("logical_cols").unwrap_or(4) as usize;
            let blk = call.shape.attrs.get_u64("block_size").unwrap_or(4) as usize;
            let seed = call.shape.attrs.get_u64("sign_seed").unwrap_or(1);
            let order = match call
                .shape
                .attrs
                .get_str("order")
                .unwrap_or("signs_then_hadamard.v1")
            {
                "hadamard_then_signs.v1" => HadamardOrder::HadamardThenSignsV1,
                _ => HadamardOrder::SignsThenHadamardV1,
            };
            let spec = HadamardRotationSpec::new(logical, blk, seed, order)?;
            let inv = rotation_inverse(x, rows, &spec)?;
            write_f32_checked(&mut call.outputs_f32, 0, &inv, op_name, stats)?;
            stats.elements_processed = inv.len() as u64;
        }
        OpId::HeadReduceCandidatesV1 => {
            let scores = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "head.reduce_candidates.v1 requires score slice",
                )
            })?;
            let ids: Vec<u32> = match call.inputs_bytes.first() {
                Some(&raw) => parse_u32_le_exact(raw, op_name)?,
                None => (0..scores.len() as u32).collect(),
            };
            let shard = VocabShardScores {
                global_token_ids: &ids,
                scores,
            };
            let req = SamplingRequest {
                temperature: call.shape.attrs.get_f64("temperature").unwrap_or(0.0) as f32,
                top_p: call.shape.attrs.get_f64("top_p").unwrap_or(1.0) as f32,
                request_logprobs: call
                    .shape
                    .attrs
                    .get_bool("request_logprobs")
                    .unwrap_or(false),
            };
            let HeadCandidate { token_id, score } = head_reduce_candidates(&[shard], &req, cancel)?;
            write_f32_checked(&mut call.outputs_f32, 0, &[score], op_name, stats)?;
            write_bytes_checked(
                &mut call.outputs_bytes,
                0,
                &token_id.to_le_bytes(),
                op_name,
                stats,
            )?;
            stats.elements_processed = scores.len() as u64;
        }
        OpId::DsRouteV1 => {
            let logits = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "ds.route.v1 requires logits in inputs_f32[0]",
                )
            })?;
            let p = call.shape.inputs.first().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "ds.route.v1 requires input port spec",
                )
            })?;
            if p.shape.len() != 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "ds.route.v1 input must be 2D [M, E]",
                ));
            }
            let m = p.shape[0] as usize;
            let e = p.shape[1] as usize;
            let top_k = call.shape.attrs.get_u64("top_k").unwrap_or(1) as usize;
            let zero_bias = vec![0.0_f32; e];
            let bias = call.inputs_f32.get(1).copied().unwrap_or(&zero_bias);
            let bias_vl = call.inputs_f32.get(2).copied();
            let img_mask: Option<Vec<bool>> = call
                .inputs_bytes
                .first()
                .map(|b| b.iter().map(|&v| v != 0).collect());
            let surv_mask: Option<Vec<bool>> = call
                .inputs_bytes
                .get(1)
                .map(|b| b.iter().map(|&v| v != 0).collect());
            let routed = ds_route_from_logits(
                logits,
                m,
                e,
                bias,
                bias_vl,
                img_mask.as_deref(),
                surv_mask.as_deref(),
                top_k,
                cancel,
            )?;
            write_f32_checked(&mut call.outputs_f32, 0, &routed.weights, op_name, stats)?;
            let ids_bytes: Vec<u8> = routed
                .topk_orig_ids
                .iter()
                .flat_map(|&v| v.to_le_bytes())
                .collect();
            write_bytes_checked(&mut call.outputs_bytes, 0, &ids_bytes, op_name, stats)?;
            stats.elements_processed = logits.len() as u64;
        }
        OpId::DsHcMixV1 => {
            if call.inputs_f32.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "ds.hc_mix.v1 requires inputs_f32 = [h_streams, sub_out(, fn_w, base, scale)]",
                ));
            }
            let h = call.inputs_f32[0];
            let sub = call.inputs_f32[1];
            let m = call.shape.attrs.get_u64("num_tokens").unwrap_or(1) as usize;
            if m == 0 || !sub.len().is_multiple_of(m) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "ds.hc_mix.v1 sub_out len not divisible by num_tokens",
                ));
            }
            let d = sub.len() / m;
            if d == 0 || h.len() != m * DS41_HC_STREAMS * d {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "ds.hc_mix.v1 stream buffer shape mismatch",
                ));
            }
            let fn_w = match call.inputs_f32.get(2) {
                Some(&w) => w.to_vec(),
                None => vec![0.0_f32; 24 * DS41_HC_STREAMS * d],
            };
            let mut base = [0.0_f32; 24];
            if let Some(&b) = call.inputs_f32.get(3) {
                if b.len() != 24 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        op_name,
                        "ds.hc_mix.v1 base slice must have 24 elements",
                    ));
                }
                base.copy_from_slice(b);
            }
            let mut scale = [1.0_f32; 3];
            if let Some(&s) = call.inputs_f32.get(4) {
                if s.len() != 3 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        op_name,
                        "ds.hc_mix.v1 scale slice must have 3 elements",
                    ));
                }
                scale.copy_from_slice(s);
            }
            let params = HcLayerParams {
                fn_w,
                hidden_dim: d,
                base,
                scale,
            };
            let out = ds_hc_mix(h, sub, m, &params, cancel)?;
            write_f32_checked(
                &mut call.outputs_f32,
                0,
                &out.updated_streams,
                op_name,
                stats,
            )?;
            let flat_pre: Vec<f32> = out.next_pre_mix.iter().flat_map(|r| *r).collect();
            write_f32_checked(&mut call.outputs_f32, 1, &flat_pre, op_name, stats)?;
            stats.elements_processed = h.len() as u64;
        }
        OpId::EngramLookupIdsV1 => {
            let tok_raw = call.inputs_bytes.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "engram.lookup_ids.v1 requires token_ids u32 LE in inputs_bytes[0]",
                )
            })?;
            let tokens = parse_u32_le_exact(tok_raw, op_name)?;
            let mask: Vec<bool> = match call.inputs_bytes.get(1) {
                Some(&m) => m.iter().map(|&b| b != 0).collect(),
                None => vec![true; tokens.len()],
            };
            let vocab_map: Vec<u32> = match call.inputs_bytes.get(2) {
                Some(&vm) => parse_u32_le_exact(vm, op_name)?,
                None => {
                    let max_id = tokens.iter().copied().max().unwrap_or(0) as usize;
                    (0..=max_id).map(|v| v as u32).collect()
                }
            };
            let start_pos = call.shape.attrs.get_u64("start_pos").unwrap_or(0) as u32;
            let mut st = NgramHashState::new(start_pos);
            let res = engram_lookup_ids(&tokens, &mask, &vocab_map, &mut st, cancel)?;
            let l1_bytes: Vec<u8> = res
                .layer1_row_ids
                .iter()
                .flat_map(|r| r.iter().flat_map(|&v| v.to_le_bytes()))
                .collect();
            let l14_bytes: Vec<u8> = res
                .layer14_row_ids
                .iter()
                .flat_map(|r| r.iter().flat_map(|&v| v.to_le_bytes()))
                .collect();
            write_bytes_checked(&mut call.outputs_bytes, 0, &l1_bytes, op_name, stats)?;
            write_bytes_checked(&mut call.outputs_bytes, 1, &l14_bytes, op_name, stats)?;
            stats.bytes_read = tok_raw.len() as u64;
            stats.elements_processed = (res.layer1_row_ids.len() * 48) as u64;
        }
        OpId::KvEncodeV1 => {
            let kv = call.inputs_f32.first().copied().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "kv.encode.v1 requires f32 kv slice",
                )
            })?;
            let protocol = parse_kv_protocol(call.shape.attrs.get_str("protocol"))?;
            let role = parse_kv_role(call.shape.attrs.get_str("role"))?;
            let layer_id = call.shape.attrs.get_u64("layer_id").unwrap_or(0) as u32;
            let start_pos = call.shape.attrs.get_u64("start_pos").unwrap_or(0);
            let valid_len = call.shape.attrs.get_u64("valid_len").unwrap_or(1) as u32;
            let head_dim = call
                .shape
                .attrs
                .get_u64("head_dim")
                .unwrap_or((kv.len() / (valid_len.max(1) as usize)) as u64)
                as u32;
            let page = kv_encode(
                kv, protocol, role, layer_id, start_pos, valid_len, head_dim, cancel,
            )?;
            write_bytes_checked(&mut call.outputs_bytes, 0, &page.payload, op_name, stats)?;
            write_bytes_checked(&mut call.outputs_bytes, 1, &page.scales, op_name, stats)?;
            write_bytes_checked(
                &mut call.outputs_bytes,
                2,
                &page.page_digest.0,
                op_name,
                stats,
            )?;
            stats.bytes_read = (kv.len() * 4) as u64;
            stats.elements_processed = kv.len() as u64;
        }
        OpId::DsDecodeSourceV1 => {
            if call.inputs_bytes.len() < 2 {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    op_name,
                    "ds.decode_source.v1 requires inputs_bytes = [payload, scales]",
                ));
            }
            let variant = call.shape.attrs.get_str("variant").unwrap_or("mxfp4");
            match variant {
                "fp8_32x32" => {
                    let rows = call.shape.attrs.get_u64("rows").unwrap_or(1) as usize;
                    let cols = call.shape.attrs.get_u64("cols").unwrap_or(1) as usize;
                    let dec = decode_ds_fp8_32x32(
                        call.inputs_bytes[0],
                        call.inputs_bytes[1],
                        rows,
                        cols,
                    )?;
                    write_f32_checked(&mut call.outputs_f32, 0, &dec, op_name, stats)?;
                    stats.elements_processed = dec.len() as u64;
                }
                "wo_a" => {
                    let groups = call.shape.attrs.get_u64("groups").unwrap_or(1) as usize;
                    let rank = call.shape.attrs.get_u64("rank_per_group").unwrap_or(1) as usize;
                    let cols = call.shape.attrs.get_u64("cols").unwrap_or(1) as usize;
                    let bf16 = unpack_ds_wo_a_block_diag(
                        call.inputs_bytes[0],
                        call.inputs_bytes[1],
                        groups,
                        rank,
                        cols,
                    )?;
                    let bytes: Vec<u8> = bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
                    write_bytes_checked(&mut call.outputs_bytes, 0, &bytes, op_name, stats)?;
                    stats.elements_processed = bf16.len() as u64;
                }
                _ => {
                    let rows = call.shape.attrs.get_u64("rows").unwrap_or(1) as usize;
                    let cols = call.shape.attrs.get_u64("cols").unwrap_or(2) as usize;
                    let dec = decode_ds_mxfp4_block(
                        call.inputs_bytes[0],
                        call.inputs_bytes[1],
                        rows,
                        cols,
                    )?;
                    write_f32_checked(&mut call.outputs_f32, 0, &dec, op_name, stats)?;
                    stats.elements_processed = dec.len() as u64;
                }
            }
            stats.bytes_read = (call.inputs_bytes[0].len() + call.inputs_bytes[1].len()) as u64;
        }
        other => dispatch_extended_op(other, call, cancel, stats)?,
    }
    Ok(())
}
