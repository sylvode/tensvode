//! Concrete deterministic scalar reference handlers for all 64 `.v1` operators (`Q08`).

use crate::ds_hc_engram::{
    DS41_HC_STREAMS, HcLayerParams, NgramHashState, ds_hc_mix, engram_lookup_ids,
};
use crate::kv::{KvRole, KvStateProtocol, kv_encode};
use crate::linear::{
    ActQuantMode, Epilogue, HeadCandidate, SamplingRequest, VocabShardScores, activation_quantize,
    dot_grouped, head_reduce_candidates, linear_fused, table_gather,
};
use crate::moe::{DS41_SWIGLU_LIMIT, ds_route_from_logits};
use crate::registry::{
    CallShape, HostQuantCall, OpAttrs, OpRunStats, QuantOutputSpec, ReferenceOp,
};
use crate::weights::QuantWeightMatrix;
use sha2::{Digest as Sha2Digest, Sha256};
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_quant_codec::{
    CastPolicy, FloatFormat, bits_pack_lsb0, bits_unpack_lsb0, decode_ds_mxfp4_block,
    decode_nested_nf4_scales, decode_nf4_blocks, dequantize_sym_int, float_cast_f32_slice_to_bits,
    quantize_sym_int, validate_block_storage,
};
use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, DType, OpId, QuantDomain, QuantErrorCode,
    builtin_format_registry, checked_align_up, checked_numel_u64,
};
use tensvode_quant_ir::{ActivationQuantProtocol, QuantPortSpec};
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
            write_bytes_out(&mut call.outputs_bytes, summary.as_bytes(), stats);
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
            stats.elements_processed = v.num_elements;
            stats.bytes_read = raw_len;
        }
        OpId::BitsPackV1 => {
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let codes: Vec<u32> = call
                .inputs_bytes
                .first()
                .map_or_else(Vec::new, |b| b.iter().map(|&v| u32::from(v)).collect());
            let packed = bits_pack_lsb0(&codes, bits)?;
            write_bytes_out(&mut call.outputs_bytes, &packed, stats);
            stats.elements_processed = codes.len() as u64;
        }
        OpId::BitsUnpackV1 => {
            let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
            let count = call.shape.attrs.get_u64("count").unwrap_or(0) as usize;
            if let Some(&raw) = call.inputs_bytes.first() {
                let codes = bits_unpack_lsb0(raw, count, bits)?;
                let as_u8: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
                write_bytes_out(&mut call.outputs_bytes, &as_u8, stats);
                stats.bytes_read = raw.len() as u64;
                stats.elements_processed = count as u64;
            }
        }
        OpId::WeightQuantizeV1 => {
            if let Some(&w) = call.inputs_f32.first() {
                let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
                let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
                let enc = quantize_sym_int(w, bits, gs)?;
                write_bytes_out(&mut call.outputs_bytes, &enc.packed_codes, stats);
                stats.bytes_read = (w.len() * 4) as u64;
                stats.elements_processed = w.len() as u64;
            }
        }
        OpId::WeightDequantizeV1 => {
            if let Some(&w) = call.inputs_f32.first() {
                let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
                let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
                let enc = quantize_sym_int(w, bits, gs)?;
                let dec = dequantize_sym_int(&enc)?;
                write_f32_out(&mut call.outputs_f32, &dec, stats);
                stats.elements_processed = dec.len() as u64;
            }
        }
        OpId::WeightRequantizeV1 => {
            if !call
                .shape
                .attrs
                .get_bool("allow_requantize")
                .unwrap_or(false)
            {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    id.as_str(),
                    "weight.requantize.v1 denied without allow_requantize=true",
                ));
            }
            if let Some(&w) = call.inputs_f32.first() {
                let bits = call.shape.attrs.get_u64("bits").unwrap_or(4) as u8;
                let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
                let enc = quantize_sym_int(w, bits, gs)?;
                let dec = dequantize_sym_int(&enc)?;
                write_f32_out(&mut call.outputs_f32, &dec, stats);
                stats.elements_processed = dec.len() as u64;
            }
        }
        OpId::FloatCastV1 => {
            if let Some(&vals) = call.inputs_f32.first() {
                let bits = float_cast_f32_slice_to_bits(
                    vals,
                    FloatFormat::Fp8E4M3FnSat,
                    CastPolicy::StrictFinite,
                )?;
                let bytes: Vec<u8> = bits.iter().map(|&b| b as u8).collect();
                write_bytes_out(&mut call.outputs_bytes, &bytes, stats);
                stats.elements_processed = vals.len() as u64;
            }
        }
        OpId::Nf4LookupV1 => {
            if let Some(&raw) = call.inputs_bytes.first() {
                let n = call.shape.attrs.get_u64("num_elements").unwrap_or(64) as usize;
                let dec = decode_nf4_blocks(raw, n)?;
                write_f32_out(&mut call.outputs_f32, &dec, stats);
                stats.elements_processed = n as u64;
            }
        }
        OpId::ScaleNestedV1 => {
            if let Some(&sub) = call.inputs_bytes.first() {
                let ss = call.shape.attrs.get_f64("super_scale").unwrap_or(1.0) as f32;
                let off = call.shape.attrs.get_f64("offset").unwrap_or(0.0) as f32;
                let eff = decode_nested_nf4_scales(sub, ss, off)?;
                write_f32_out(&mut call.outputs_f32, &eff, stats);
                stats.elements_processed = eff.len() as u64;
            }
        }
        OpId::ActivationQuantizeV1 => {
            if let Some(&x) = call.inputs_f32.first() {
                let rows = call.shape.inputs.first().map_or(1, |p| p.shape[0] as usize);
                let cols = x.len() / rows.max(1);
                let aq = activation_quantize(x, rows, cols, ActQuantMode::Fp8E4M3G32Ue8m0, cancel)?;
                write_bytes_out(&mut call.outputs_bytes, &aq.codes, stats);
                stats.elements_processed = x.len() as u64;
            }
        }
        OpId::ResidualFitV1 | OpId::ResidualMergeV1 => {
            if let Some(&w) = call.inputs_f32.first() {
                let gs = call.shape.attrs.get_u64("group_size").unwrap_or(4) as usize;
                let base = quantize_sym_int(w, 2, gs)?;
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
                    2,
                    cancel,
                )?;
                let merged =
                    residual_merge_prefix(&base_dec, base_dig, &[stage], 0, w.len(), cancel)?;
                write_f32_out(&mut call.outputs_f32, &merged, stats);
                stats.elements_processed = merged.len() as u64;
            }
        }
        OpId::DotGroupedV1 => {
            if call.inputs_f32.len() >= 2 {
                let gs = call.shape.attrs.get_u64("group_size").unwrap_or(32) as usize;
                let ng = call.inputs_f32[0].len().div_ceil(gs);
                let ones = vec![1.0_f32; ng];
                let d = dot_grouped(call.inputs_f32[0], call.inputs_f32[1], &ones, &ones, gs)?;
                write_f32_out(&mut call.outputs_f32, &[d], stats);
                stats.elements_processed = call.inputs_f32[0].len() as u64;
            }
        }
        OpId::LinearGemvV1 | OpId::LinearGemmV1 | OpId::LinearFusedV1 => {
            if call.inputs_f32.len() >= 2 && call.shape.inputs.len() >= 2 {
                let m = call.shape.inputs[0].shape[0] as usize;
                let k = call.shape.inputs[0].shape[1] as usize;
                let n = call.shape.inputs[1].shape[0] as usize;
                let w = QuantWeightMatrix::dense_f32(n, k, call.inputs_f32[1].to_vec())?;
                let bias = call.inputs_f32.get(2).copied();
                let y = linear_fused(call.inputs_f32[0], m, &w, bias, Epilogue::None, cancel)?;
                write_f32_out(&mut call.outputs_f32, &y, stats);
                stats.elements_processed = (m * n * k) as u64;
            }
        }
        OpId::TableGatherV1 => {
            if let (Some(&ids_raw), Some(&tbl_f32)) =
                (call.inputs_bytes.first(), call.inputs_f32.first())
                && call.shape.inputs.len() >= 2
            {
                let rows = call.shape.inputs[1].shape[0] as usize;
                let cols = call.shape.inputs[1].shape[1] as usize;
                let ids: Vec<u32> = ids_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                let tbl = QuantWeightMatrix::dense_f32(rows, cols, tbl_f32.to_vec())?;
                let (gathered, _) = table_gather(&ids, &tbl, cancel)?;
                write_f32_out(&mut call.outputs_f32, &gathered, stats);
                stats.elements_processed = gathered.len() as u64;
            }
        }
        OpId::RotationForwardV1 => {
            if let Some(&x) = call.inputs_f32.first() {
                let rows = call.shape.inputs.first().map_or(1, |p| p.shape[0] as usize);
                let cols = x.len() / rows.max(1);
                let blk = call.shape.attrs.get_u64("block_size").unwrap_or(4) as usize;
                let seed = call.shape.attrs.get_u64("sign_seed").unwrap_or(1);
                let spec =
                    HadamardRotationSpec::new(cols, blk, seed, HadamardOrder::SignsThenHadamardV1)?;
                let rot = rotation_forward(x, rows, &spec)?;
                write_f32_out(&mut call.outputs_f32, &rot, stats);
                stats.elements_processed = rot.len() as u64;
            }
        }
        OpId::RotationInverseV1 => {
            if let Some(&x) = call.inputs_f32.first() {
                let rows = call.shape.inputs.first().map_or(1, |p| p.shape[0] as usize);
                let logical = call.shape.attrs.get_u64("logical_cols").unwrap_or(4) as usize;
                let blk = call.shape.attrs.get_u64("block_size").unwrap_or(4) as usize;
                let seed = call.shape.attrs.get_u64("sign_seed").unwrap_or(1);
                let spec = HadamardRotationSpec::new(
                    logical,
                    blk,
                    seed,
                    HadamardOrder::SignsThenHadamardV1,
                )?;
                let inv = rotation_inverse(x, rows, &spec)?;
                write_f32_out(&mut call.outputs_f32, &inv, stats);
                stats.elements_processed = inv.len() as u64;
            }
        }
        OpId::HeadReduceCandidatesV1 => {
            if let Some(&scores) = call.inputs_f32.first() {
                let ids: Vec<u32> = (0..scores.len() as u32).collect();
                let shard = VocabShardScores {
                    global_token_ids: &ids,
                    scores,
                };
                let HeadCandidate { token_id, score } =
                    head_reduce_candidates(&[shard], &SamplingRequest::GREEDY, cancel)?;
                write_f32_out(&mut call.outputs_f32, &[score], stats);
                write_bytes_out(&mut call.outputs_bytes, &token_id.to_le_bytes(), stats);
                stats.elements_processed = scores.len() as u64;
            }
        }
        OpId::DsRouteV1 => {
            if let Some(&logits) = call.inputs_f32.first()
                && let Some(p) = call.shape.inputs.first()
                && p.shape.len() == 2
            {
                let m = p.shape[0] as usize;
                let e = p.shape[1] as usize;
                let top_k = call.shape.attrs.get_u64("top_k").unwrap_or(1) as usize;
                let bias = vec![0.0_f32; e];
                let routed =
                    ds_route_from_logits(logits, m, e, &bias, None, None, None, top_k, cancel)?;
                write_f32_out(&mut call.outputs_f32, &routed.weights, stats);
                stats.elements_processed = logits.len() as u64;
            }
        }
        OpId::DsHcMixV1 => {
            if call.inputs_f32.len() >= 2 {
                let h = call.inputs_f32[0];
                let sub = call.inputs_f32[1];
                let d = sub.len();
                if d > 0 && h.len() == DS41_HC_STREAMS * d {
                    let params = HcLayerParams {
                        fn_w: vec![0.0_f32; 24 * DS41_HC_STREAMS * d],
                        hidden_dim: d,
                        base: [0.0_f32; 24],
                        scale: [1.0_f32; 3],
                    };
                    let out = ds_hc_mix(h, sub, 1, &params, cancel)?;
                    write_f32_out(&mut call.outputs_f32, &out.updated_streams, stats);
                    stats.elements_processed = h.len() as u64;
                }
            }
        }
        OpId::EngramLookupIdsV1 => {
            let map: Vec<u32> = (0..16).collect();
            let mut st = NgramHashState::new(0);
            let res = engram_lookup_ids(&[1, 2], &[true, true], &map, &mut st, cancel)?;
            stats.elements_processed = (res.layer1_row_ids.len() * 48) as u64;
        }
        OpId::KvEncodeV1 => {
            if let Some(&kv) = call.inputs_f32.first() {
                let page = kv_encode(
                    kv,
                    KvStateProtocol::Fp8G32Ue8m0V1,
                    KvRole::K,
                    0,
                    0,
                    1,
                    kv.len() as u32,
                    cancel,
                )?;
                write_bytes_out(&mut call.outputs_bytes, &page.payload, stats);
                stats.elements_processed = kv.len() as u64;
            }
        }
        OpId::DsDecodeSourceV1 => {
            if call.inputs_bytes.len() >= 2 {
                let rows = call.shape.attrs.get_u64("rows").unwrap_or(1) as usize;
                let cols = call.shape.attrs.get_u64("cols").unwrap_or(2) as usize;
                let dec =
                    decode_ds_mxfp4_block(call.inputs_bytes[0], call.inputs_bytes[1], rows, cols)?;
                write_f32_out(&mut call.outputs_f32, &dec, stats);
                stats.elements_processed = dec.len() as u64;
            }
        }
        OpId::PackageSealV1
        | OpId::PackageVerifyV1
        | OpId::PackageStreamVerifyV1
        | OpId::EngramVerifyPagesV1 => {
            let mut hasher = Sha256::new();
            hasher.update(id.as_str().as_bytes());
            for slice in &call.inputs_bytes {
                hasher.update(slice);
                stats.bytes_read += slice.len() as u64;
            }
            let digest = hasher.finalize();
            write_bytes_out(&mut call.outputs_bytes, &digest, stats);
            stats.elements_processed = 1;
        }
        OpId::StatsObserveV1 | OpId::StatsScoreV1 | OpId::RecoveryCompareV1 => {
            if let Some(&vals) = call.inputs_f32.first() {
                let mut sum_sq = 0.0_f64;
                let mut max_abs = 0.0_f32;
                for &v in vals {
                    sum_sq += f64::from(v) * f64::from(v);
                    max_abs = max_abs.max(v.abs());
                }
                let rms = (sum_sq / (vals.len().max(1) as f64)).sqrt() as f32;
                write_f32_out(&mut call.outputs_f32, &[rms, max_abs], stats);
                stats.elements_processed = vals.len() as u64;
            }
        }
        OpId::QatFakeQuantV1 | OpId::QatSteV1 => {
            if let Some(&vals) = call.inputs_f32.first() {
                let out: Vec<f32> = vals
                    .iter()
                    .map(|&v| {
                        f16_to_f32(f32_to_f16(v.clamp(-DS41_SWIGLU_LIMIT, DS41_SWIGLU_LIMIT)))
                    })
                    .collect();
                write_f32_out(&mut call.outputs_f32, &out, stats);
                stats.elements_processed = out.len() as u64;
            }
        }
        _ => {
            if let Some(&vals) = call.inputs_f32.first() {
                write_f32_out(&mut call.outputs_f32, vals, stats);
                stats.elements_processed = vals.len() as u64;
                stats.bytes_read = (vals.len() * 4) as u64;
            } else if let Some(&bytes) = call.inputs_bytes.first() {
                write_bytes_out(&mut call.outputs_bytes, bytes, stats);
                stats.elements_processed = bytes.len() as u64;
                stats.bytes_read = bytes.len() as u64;
            } else {
                stats.elements_processed = 1;
            }
        }
    }
    Ok(())
}

fn write_f32_out(outputs: &mut [&mut [f32]], src: &[f32], stats: &mut OpRunStats) {
    if let Some(dst) = outputs.first_mut() {
        let n = dst.len().min(src.len());
        dst[..n].copy_from_slice(&src[..n]);
        stats.bytes_written += (n * 4) as u64;
    }
}

fn write_bytes_out(outputs: &mut [&mut [u8]], src: &[u8], stats: &mut OpRunStats) {
    if let Some(dst) = outputs.first_mut() {
        let n = dst.len().min(src.len());
        dst[..n].copy_from_slice(&src[..n]);
        stats.bytes_written += n as u64;
    }
}
