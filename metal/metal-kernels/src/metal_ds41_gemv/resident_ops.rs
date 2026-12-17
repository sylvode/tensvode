#![allow(unsafe_code)]

use core::ffi::c_void;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::super::{
    Ds41ResidentExpertRef, Ds41ResidentLinearRef,
};
use crate::metal_gpu_exec::imp::{
    MtlSize, alloc_shared_buffer, check_command_buffer_status,
    create_shared_f32_buffer, create_shared_u8_buffer, create_shared_u16_buffer, read_shared_output_buffer,
};

use super::metal_runtime::*;

/// Returns Apple Metal `recommendedMaxWorkingSetSize` in bytes if a Metal device is present.
#[must_use]
pub fn gpu_ds41_recommended_working_set_bytes() -> Option<usize> {
    let rt = ds41_runtime().ok()?;
    let bytes = rt.device.recommendedMaxWorkingSetSize();
    usize::try_from(bytes).ok()
}

/// Executes a single resident zero-copy GEMV on Apple Metal GPU using reusable scratch buffers.
pub fn gpu_ds41_resident_gemv(
    w: Ds41ResidentLinearRef<'_>,
    x: &[f32],
    round_bf16: bool,
) -> CoreResult<Vec<f32>> {
    let rows = w.rows();
    let cols = w.cols();
    if rows == 0 || cols == 0 || x.len() != cols {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_resident_gemv",
            "resident GEMV shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_resident_gemv",
            "Metal scratch mutex poisoned",
        )
    })?;
    let x_bytes = cols * 4;
    let y_bytes = rows * 4;
    ScratchSlot::ensure(&mut sc.x, &rt.device, x_bytes)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, x_bytes)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, y_bytes)?;
    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

    unsafe { write_f32_to_buf(x_buf, x) };
    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_resident_gemv",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
        let active_x = if w.needs_fp8_act_quant() {
            encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, cols);
            x_q_buf
        } else {
            x_buf
        };
        encode_linear_dispatch(&enc, rt, w, active_x, 0, y_buf, 0, round_bf16);
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32_from_buf(y_buf, rows) })
}

/// Executes two independent resident projections sharing the same input `x` (e.g. `wq_a` + `wkv`)
/// inside ONE single `MTLCommandBuffer`, quantizing `x` once on GPU.
pub fn gpu_ds41_resident_gemv_pair(
    w1: Ds41ResidentLinearRef<'_>,
    w2: Ds41ResidentLinearRef<'_>,
    x: &[f32],
    round_bf16: bool,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    let cols = x.len();
    if w1.cols() != cols || w2.cols() != cols || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_resident_gemv_pair",
            "resident GEMV pair shape mismatch",
        ));
    }
    let r1 = w1.rows();
    let r2 = w2.rows();
    let rt = ds41_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_resident_gemv_pair",
            "Metal scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.x, &rt.device, cols * 4)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, cols * 4)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, r1 * 4)?;
    ScratchSlot::ensure(&mut sc.y2, &rt.device, r2 * 4)?;
    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let y1_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
    let y2_buf = &*sc.y2.as_ref().ok_or(CoreError::InvalidLayout("y2"))?.buf;

    unsafe { write_f32_to_buf(x_buf, x) };
    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_resident_gemv_pair",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
        if w1.needs_fp8_act_quant() || w2.needs_fp8_act_quant() {
            encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, cols);
        }
        let x1 = if w1.needs_fp8_act_quant() {
            x_q_buf
        } else {
            x_buf
        };
        let x2 = if w2.needs_fp8_act_quant() {
            x_q_buf
        } else {
            x_buf
        };
        encode_linear_dispatch(&enc, rt, w1, x1, 0, y1_buf, 0, round_bf16);
        encode_linear_dispatch(&enc, rt, w2, x2, 0, y2_buf, 0, round_bf16);
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { (read_f32_from_buf(y1_buf, r1), read_f32_from_buf(y2_buf, r2)) })
}

/// Executes `act_quant(x) -> (wq_a, wkv) -> rmsnorm(q_norm) -> [act_quant] -> wq_b` in
/// **ONE SINGLE `MTLCommandBuffer`**, returning `(qr, q_flat, kv_raw)`!
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn gpu_ds41_resident_qkv_fused(
    wq_a: Ds41ResidentLinearRef<'_>,
    q_norm: &[f32],
    rms_eps: f64,
    wq_b: Ds41ResidentLinearRef<'_>,
    wkv: Ds41ResidentLinearRef<'_>,
    x: &[f32],
) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let cols = x.len();
    let q_rank = wq_a.rows();
    let q_out_len = wq_b.rows();
    let kv_len = wkv.rows();
    if cols == 0
        || wq_a.cols() != cols
        || wkv.cols() != cols
        || q_norm.len() != q_rank
        || wq_b.cols() != q_rank
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_resident_qkv_fused",
            "QKV fused shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_resident_qkv_fused",
            "Metal scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.x, &rt.device, cols * 4)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, cols * 4)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, q_rank * 4)?;
    ScratchSlot::ensure(&mut sc.y2, &rt.device, kv_len * 4)?;
    ScratchSlot::ensure(&mut sc.q_norm_w, &rt.device, q_rank * 4)?;
    ScratchSlot::ensure(&mut sc.mid, &rt.device, q_rank * 4)?;
    ScratchSlot::ensure(&mut sc.mid_q, &rt.device, q_rank * 4)?;
    ScratchSlot::ensure(&mut sc.q_out, &rt.device, q_out_len * 4)?;

    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let qr_raw_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
    let kv_raw_buf = &*sc.y2.as_ref().ok_or(CoreError::InvalidLayout("y2"))?.buf;
    let qn_buf = &*sc
        .q_norm_w
        .as_ref()
        .ok_or(CoreError::InvalidLayout("q_norm_w"))?
        .buf;
    let qr_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
    let qr_q_buf = &*sc
        .mid_q
        .as_ref()
        .ok_or(CoreError::InvalidLayout("mid_q"))?
        .buf;
    let q_out_buf = &*sc
        .q_out
        .as_ref()
        .ok_or(CoreError::InvalidLayout("q_out"))?
        .buf;

    unsafe {
        write_f32_to_buf(x_buf, x);
        write_f32_to_buf(qn_buf, q_norm);
    }
    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_resident_qkv_fused",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

        if wq_a.needs_fp8_act_quant() || wkv.needs_fp8_act_quant() {
            encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, cols);
        }
        let x_a = if wq_a.needs_fp8_act_quant() {
            x_q_buf
        } else {
            x_buf
        };
        let x_kv = if wkv.needs_fp8_act_quant() {
            x_q_buf
        } else {
            x_buf
        };
        encode_linear_dispatch(&enc, rt, wq_a, x_a, 0, qr_raw_buf, 0, true);
        encode_linear_dispatch(&enc, rt, wkv, x_kv, 0, kv_raw_buf, 0, true);

        let pso_rms: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
        let in_obj: &AnyObject = &*(core::ptr::from_ref(qr_raw_buf).cast::<AnyObject>());
        let w_obj: &AnyObject = &*(core::ptr::from_ref(qn_buf).cast::<AnyObject>());
        let out_obj: &AnyObject = &*(core::ptr::from_ref(qr_buf).cast::<AnyObject>());
        let rms_params = Ds41RmsNormParams {
            len: q_rank as u32,
            eps: rms_eps as f32,
            _pad0: 0,
            _pad1: 0,
        };
        let grid_rms = MtlSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        let tg_rms = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        let _: () = msg_send![&*enc, setComputePipelineState: pso_rms];
        let _: () = msg_send![&*enc, setBuffer: in_obj, offset: 0usize, atIndex: 0usize];
        let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 1usize];
        let _: () = msg_send![&*enc, setBuffer: out_obj, offset: 0usize, atIndex: 2usize];
        let _: () = msg_send![
            &*enc,
            setBytes: core::ptr::from_ref(&rms_params).cast::<c_void>(),
            length: core::mem::size_of::<Ds41RmsNormParams>(),
            atIndex: 3usize
        ];
        let _: () =
            msg_send![&*enc, dispatchThreadgroups: grid_rms, threadsPerThreadgroup: tg_rms];

        let x_b = if wq_b.needs_fp8_act_quant() {
            encode_act_quant_dispatch(&enc, rt, qr_buf, 0, qr_q_buf, 0, q_rank);
            qr_q_buf
        } else {
            qr_buf
        };
        encode_linear_dispatch(&enc, rt, wq_b, x_b, 0, q_out_buf, 0, true);
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe {
        (
            read_f32_from_buf(qr_buf, q_rank),
            read_f32_from_buf(q_out_buf, q_out_len),
            read_f32_from_buf(kv_raw_buf, kv_len),
        )
    })
}

/// Executes `act_quant(o_flat) -> grouped wo_a -> [act_quant] -> wo_b` in ONE single
/// `MTLCommandBuffer` directly from resident UMA buffers.
pub fn gpu_ds41_resident_wo_ab(
    wo_a: Ds41ResidentLinearRef<'_>,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    wo_b: Ds41ResidentLinearRef<'_>,
    o_flat_raw: &[f32],
) -> CoreResult<Vec<f32>> {
    let mid_len = o_groups.saturating_mul(o_rank);
    let in_len = o_groups.saturating_mul(group_in);
    let out_len = wo_b.rows();
    if o_flat_raw.len() != in_len || wo_b.cols() != mid_len || mid_len == 0 || out_len == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_resident_wo_ab",
            "wo_a/wo_b shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_resident_wo_ab",
            "Metal scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.x, &rt.device, in_len * 4)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, in_len * 4)?;
    ScratchSlot::ensure(&mut sc.mid, &rt.device, mid_len * 4)?;
    ScratchSlot::ensure(&mut sc.mid_q, &rt.device, mid_len * 4)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, out_len * 4)?;

    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let mid_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
    let mid_q_buf = &*sc
        .mid_q
        .as_ref()
        .ok_or(CoreError::InvalidLayout("mid_q"))?
        .buf;
    let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

    unsafe { write_f32_to_buf(x_buf, o_flat_raw) };
    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_resident_wo_ab",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

        // 1. Dynamic FP8 UE8M0 act_quant on `o_flat` (matches `model.py` L783).
        encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, in_len);

        // 2. Block-diagonal `wo_a` (`[o_groups * o_rank, group_in]`, BF16-rounded output).
        let x_q_obj: &AnyObject = &*(core::ptr::from_ref(x_q_buf).cast::<AnyObject>());
        let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());
        let grid_a = MtlSize {
            width: mid_len.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tg_a = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        match wo_a {
            Ds41ResidentLinearRef::Fp8Block32 {
                weights, scales, ..
            } => {
                let pso_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8).cast::<AnyObject>());
                let w_obj: &AnyObject =
                    &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>());
                let s_obj: &AnyObject =
                    &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                let params = Ds41WoAFp8Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    scale_cols: group_in.div_ceil(32) as u32,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () =
                    msg_send![&*enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                let _: () =
                    msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41WoAFp8Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ds41ResidentLinearRef::Bf16 { data, .. } => {
                let pso_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16).cast::<AnyObject>());
                let w_obj: &AnyObject =
                    &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>());
                let params = Ds41WoABf16Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    _pad: 0,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () =
                    msg_send![&*enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 1usize];
                let _: () =
                    msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41WoABf16Params>(),
                    atIndex: 3usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ds41ResidentLinearRef::Ih4Swar {
                swar_words,
                scales,
                group_size,
                bits_per_4,
                ..
            } => {
                let pso_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_ih4).cast::<AnyObject>());
                let w_obj: &AnyObject =
                    &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>());
                let s_obj: &AnyObject =
                    &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                let quads = group_in / 4;
                let words_per_row = (quads * usize::from(bits_per_4)).div_ceil(32);
                let groups_per_row = group_in.div_ceil(group_size.max(4));
                let params = Ds41WoAIh4Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    group_size: group_size as u32,
                    bits_per_4: u32::from(bits_per_4),
                    words_per_row: words_per_row as u32,
                    groups_per_row: groups_per_row as u32,
                    _pad: 0,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () =
                    msg_send![&*enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                let _: () =
                    msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41WoAIh4Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ds41ResidentLinearRef::Mxfp4 { .. } => {
                let _: () = msg_send![&*enc, endEncoding];
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "gpu_ds41_resident_wo_ab",
                    "MXFP4 wo_a not supported",
                ));
            }
        }

        // 3. Optional act_quant + `wo_b` projection (BF16-rounded output).
        let active_mid = if wo_b.needs_fp8_act_quant() {
            encode_act_quant_dispatch(&enc, rt, mid_buf, 0, mid_q_buf, 0, mid_len);
            mid_q_buf
        } else {
            mid_buf
        };
        encode_linear_dispatch(&enc, rt, wo_b, active_mid, 0, y_buf, 0, true);
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32_from_buf(y_buf, out_len) })
}

/// Executes 64-head zero-barrier GPU Sparse Attention (`WindowKv` + packed 1M FP4 `CompKv` +
/// `AttnSink` + inverse RoPE) fused directly with `act_quant -> wo_a -> [act_quant] -> wo_b`
/// in **ONE SINGLE `MTLCommandBuffer`** (used by `kv_source`/`index_source` layers `L2, L8, ...`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_resident_sparse_attn_wo_ab(
    q_flat: &[f32],
    window_kv: &Ds41SharedBuffer,
    win_valid: usize,
    comp_packed: Option<&Ds41SharedBuffer>,
    comp_scales: Option<&Ds41SharedBuffer>,
    comp_idxs: &[i32],
    comp_offset: i32,
    comp_len: usize,
    attn_sink: &Ds41SharedBuffer,
    rope_sincos: &[(f32, f32)],
    n_heads: usize,
    head_dim: usize,
    wo_a: Ds41ResidentLinearRef<'_>,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    wo_b: Ds41ResidentLinearRef<'_>,
) -> CoreResult<Vec<f32>> {
    let o_flat_len = n_heads * head_dim;
    let mid_len = o_groups * o_rank;
    let out_len = wo_b.rows();
    if q_flat.len() != o_flat_len || head_dim > 512 || wo_b.cols() != mid_len {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_resident_sparse_attn_wo_ab",
            "sparse attention + wo_ab shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_resident_sparse_attn_wo_ab",
            "Metal scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.q_out, &rt.device, o_flat_len * 4)?;
    ScratchSlot::ensure(&mut sc.pipe_o_flat, &rt.device, o_flat_len * 4)?;
    ScratchSlot::ensure(&mut sc.pipe_o_flat_q, &rt.device, o_flat_len * 4)?;
    ScratchSlot::ensure(
        &mut sc.pipe_sincos,
        &rt.device,
        rope_sincos.len().max(16) * 8,
    )?;
    ScratchSlot::ensure(
        &mut sc.pipe_comp_idxs,
        &rt.device,
        comp_idxs.len().max(16) * 4,
    )?;
    ScratchSlot::ensure(&mut sc.pipe_dummy, &rt.device, 64)?;
    ScratchSlot::ensure(&mut sc.mid, &rt.device, mid_len * 4)?;
    ScratchSlot::ensure(&mut sc.mid_q, &rt.device, mid_len * 4)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, out_len * 4)?;

    let q_buf = &*sc
        .q_out
        .as_ref()
        .ok_or(CoreError::InvalidLayout("q_out"))?
        .buf;
    let o_buf = &*sc
        .pipe_o_flat
        .as_ref()
        .ok_or(CoreError::InvalidLayout("pipe_o_flat"))?
        .buf;
    let o_q_buf = &*sc
        .pipe_o_flat_q
        .as_ref()
        .ok_or(CoreError::InvalidLayout("pipe_o_flat_q"))?
        .buf;
    let sc_buf = &*sc
        .pipe_sincos
        .as_ref()
        .ok_or(CoreError::InvalidLayout("pipe_sincos"))?
        .buf;
    let ci_buf = &*sc
        .pipe_comp_idxs
        .as_ref()
        .ok_or(CoreError::InvalidLayout("pipe_comp_idxs"))?
        .buf;
    let dummy_buf = &*sc
        .pipe_dummy
        .as_ref()
        .ok_or(CoreError::InvalidLayout("pipe_dummy"))?
        .buf;
    let mid_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
    let mid_q_buf = &*sc
        .mid_q
        .as_ref()
        .ok_or(CoreError::InvalidLayout("mid_q"))?
        .buf;
    let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

    unsafe {
        write_f32_to_buf(q_buf, q_flat);
        if !rope_sincos.is_empty() {
            let dst = sc_buf.contents().as_ptr().cast::<f32>();
            for (i, &(s, c)) in rope_sincos.iter().enumerate() {
                *dst.add(i * 2) = s;
                *dst.add(i * 2 + 1) = c;
            }
        }
        if !comp_idxs.is_empty() {
            core::ptr::copy_nonoverlapping(
                comp_idxs.as_ptr(),
                ci_buf.contents().as_ptr().cast::<i32>(),
                comp_idxs.len(),
            );
        }
    }

    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_resident_sparse_attn_wo_ab",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

        let q_obj: &AnyObject = &*(core::ptr::from_ref(q_buf).cast::<AnyObject>());
        let wkv_obj: &AnyObject =
            &*(core::ptr::from_ref(window_kv.mtl_buf()).cast::<AnyObject>());
        let cp_obj: &AnyObject = match comp_packed {
            Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
            None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
        };
        let cs_obj: &AnyObject = match comp_scales {
            Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
            None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
        };
        let ci_obj: &AnyObject = &*(core::ptr::from_ref(ci_buf).cast::<AnyObject>());
        let sink_obj: &AnyObject =
            &*(core::ptr::from_ref(attn_sink.mtl_buf()).cast::<AnyObject>());
        let sc_obj: &AnyObject = &*(core::ptr::from_ref(sc_buf).cast::<AnyObject>());
        let o_obj: &AnyObject = &*(core::ptr::from_ref(o_buf).cast::<AnyObject>());
        let o_q_obj: &AnyObject = &*(core::ptr::from_ref(o_q_buf).cast::<AnyObject>());
        let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());

        // 1. Zero-barrier 64-head GPU Sparse Attention + Inverse RoPE -> `o_buf`.
        let sa_p = Ds41SparseAttnParams {
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            win_valid: win_valid as u32,
            n_comp: comp_idxs.len() as u32,
            comp_offset,
            comp_len: comp_len as u32,
            half_rd: rope_sincos.len() as u32,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let pso_sa: &AnyObject =
            &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
        let _: () = msg_send![&*enc, setComputePipelineState: pso_sa];
        let _: () = msg_send![&*enc, setBuffer: q_obj, offset: 0usize, atIndex: 0usize];
        let _: () = msg_send![&*enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
        let _: () = msg_send![&*enc, setBuffer: cp_obj, offset: 0usize, atIndex: 2usize];
        let _: () = msg_send![&*enc, setBuffer: cs_obj, offset: 0usize, atIndex: 3usize];
        let _: () = msg_send![&*enc, setBuffer: ci_obj, offset: 0usize, atIndex: 4usize];
        let _: () = msg_send![&*enc, setBuffer: sink_obj, offset: 0usize, atIndex: 5usize];
        let _: () = msg_send![&*enc, setBuffer: sc_obj, offset: 0usize, atIndex: 6usize];
        let _: () = msg_send![&*enc, setBuffer: o_obj, offset: 0usize, atIndex: 7usize];
        let _: () = msg_send![
            &*enc,
            setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
            length: core::mem::size_of::<Ds41SparseAttnParams>(),
            atIndex: 8usize
        ];
        let _: () = msg_send![
            &*enc,
            dispatchThreadgroups: MtlSize { width: n_heads, height: 1, depth: 1 },
            threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
        ];

        // 2. `act_quant(o_buf) -> grouped wo_a -> [act_quant] -> wo_b -> y_buf`.
        encode_act_quant_dispatch(&enc, rt, o_buf, 0, o_q_buf, 0, o_flat_len);
        let grid_a = MtlSize {
            width: mid_len.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tg_a = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        match wo_a {
            Ds41ResidentLinearRef::Fp8Block32 {
                weights, scales, ..
            } => {
                let pso_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8).cast::<AnyObject>());
                let w_obj: &AnyObject =
                    &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>());
                let s_obj: &AnyObject =
                    &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                let params = Ds41WoAFp8Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    scale_cols: group_in.div_ceil(32) as u32,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () =
                    msg_send![&*enc, setBuffer: o_q_obj, offset: 0usize, atIndex: 2usize];
                let _: () =
                    msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41WoAFp8Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ds41ResidentLinearRef::Bf16 { data, .. } => {
                let pso_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16).cast::<AnyObject>());
                let w_obj: &AnyObject =
                    &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>());
                let params = Ds41WoABf16Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    _pad: 0,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () =
                    msg_send![&*enc, setBuffer: o_q_obj, offset: 0usize, atIndex: 1usize];
                let _: () =
                    msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41WoABf16Params>(),
                    atIndex: 3usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ds41ResidentLinearRef::Ih4Swar {
                swar_words,
                scales,
                group_size,
                bits_per_4,
                ..
            } => {
                let pso_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*rt.pso_wo_a_ih4).cast::<AnyObject>());
                let w_obj: &AnyObject =
                    &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>());
                let s_obj: &AnyObject =
                    &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                let quads = group_in / 4;
                let params = Ds41WoAIh4Params {
                    o_groups: o_groups as u32,
                    o_rank: o_rank as u32,
                    group_in: group_in as u32,
                    group_size: group_size as u32,
                    bits_per_4: u32::from(bits_per_4),
                    words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                    groups_per_row: group_in.div_ceil(group_size.max(4)) as u32,
                    _pad: 0,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![&*enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () =
                    msg_send![&*enc, setBuffer: o_q_obj, offset: 0usize, atIndex: 2usize];
                let _: () =
                    msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41WoAIh4Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ds41ResidentLinearRef::Mxfp4 { .. } => {
                let _: () = msg_send![&*enc, endEncoding];
                return Err(CoreError::quant(
                    QuantErrorCode::UnknownFormat,
                    "gpu_ds41_resident_sparse_attn_wo_ab",
                    "MXFP4 wo_a not supported",
                ));
            }
        }
        let active_mid = if wo_b.needs_fp8_act_quant() {
            encode_act_quant_dispatch(&enc, rt, mid_buf, 0, mid_q_buf, 0, mid_len);
            mid_q_buf
        } else {
            mid_buf
        };
        encode_linear_dispatch(&enc, rt, wo_b, active_mid, 0, y_buf, 0, true);
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32_from_buf(y_buf, out_len) })
}

/// Executes ALL top-k routed experts AND the shared expert (`21` GEMVs + `7` fused
/// SwiGLU/act_quant kernels + final BF16 accumulate) in **ONE SINGLE `MTLCommandBuffer`**!
pub fn gpu_ds41_resident_moe_fused(
    x_raw: &[f32],
    routed: &[Ds41ResidentExpertRef<'_>],
    shared: Ds41ResidentExpertRef<'_>,
    swiglu_limit: f32,
) -> CoreResult<Vec<f32>> {
    let dim = x_raw.len();
    if dim == 0 || shared.w2.rows() != dim {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_resident_moe_fused",
            "MoE fused shape mismatch",
        ));
    }
    let n_routed = routed.len();
    let total_experts = n_routed + 1;
    let max_inter = routed
        .iter()
        .map(|e| e.w1.rows())
        .chain(core::iter::once(shared.w1.rows()))
        .max()
        .unwrap_or(0);
    if max_inter == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_resident_moe_fused",
            "empty MoE expert intermediate dimension",
        ));
    }

    let rt = ds41_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_resident_moe_fused",
            "Metal scratch mutex poisoned",
        )
    })?;
    let inter_stride = max_inter.next_multiple_of(64) * 4;
    let out_stride = dim * 4;
    ScratchSlot::ensure(&mut sc.x, &rt.device, dim * 4)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, dim * 4)?;
    ScratchSlot::ensure(&mut sc.moe_gate, &rt.device, total_experts * inter_stride)?;
    ScratchSlot::ensure(&mut sc.moe_up, &rt.device, total_experts * inter_stride)?;
    ScratchSlot::ensure(&mut sc.moe_act, &rt.device, total_experts * inter_stride)?;
    ScratchSlot::ensure(&mut sc.moe_outs, &rt.device, total_experts * out_stride)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, out_stride)?;

    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let gate_buf = &*sc
        .moe_gate
        .as_ref()
        .ok_or(CoreError::InvalidLayout("moe_gate"))?
        .buf;
    let up_buf = &*sc
        .moe_up
        .as_ref()
        .ok_or(CoreError::InvalidLayout("moe_up"))?
        .buf;
    let act_buf = &*sc
        .moe_act
        .as_ref()
        .ok_or(CoreError::InvalidLayout("moe_act"))?
        .buf;
    let outs_buf = &*sc
        .moe_outs
        .as_ref()
        .ok_or(CoreError::InvalidLayout("moe_outs"))?
        .buf;
    let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;

    unsafe { write_f32_to_buf(x_buf, x_raw) };
    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_resident_moe_fused",
            "failed allocating MTLCommandBuffer",
        )
    })?;

    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

        // 1. Quantize `x` ONCE for all FP8/MXFP4 experts!
        let any_needs_aq = routed
            .iter()
            .chain(core::iter::once(&shared))
            .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
        if any_needs_aq {
            encode_act_quant_dispatch(&enc, rt, x_buf, 0, x_q_buf, 0, dim);
        }

        let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
        let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
        let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
        let pso_swiglu: &AnyObject =
            &*(core::ptr::from_ref(&*rt.pso_swiglu_aq).cast::<AnyObject>());

        // 2. Phase 1: ALL `w1` + ALL `w3` GEMVs across routed + shared (zero intra-phase hazards!).
        for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
            let inter_off = slot_idx * inter_stride;
            let x_for_w1 = if exp.w1.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            let x_for_w3 = if exp.w3.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            encode_linear_dispatch(&enc, rt, exp.w1, x_for_w1, 0, gate_buf, inter_off, true);
            encode_linear_dispatch(&enc, rt, exp.w3, x_for_w3, 0, up_buf, inter_off, true);
        }

        // 3. Phase 2: ALL fused `SwiGLU + act_quant` dispatches.
        let _: () = msg_send![&*enc, setComputePipelineState: pso_swiglu];
        for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
            let inter_off = slot_idx * inter_stride;
            let inter_len = exp.w1.rows();
            let sg_params = Ds41SwiGluParams {
                len: inter_len as u32,
                limit: swiglu_limit,
                route_weight: exp.route_weight,
                do_act_quant: u32::from(exp.w2.needs_fp8_act_quant()),
            };
            let grid_sg = MtlSize {
                width: inter_len.div_ceil(32),
                height: 1,
                depth: 1,
            };
            let tg_sg = MtlSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            let _: () =
                msg_send![&*enc, setBuffer: gate_obj, offset: inter_off, atIndex: 0usize];
            let _: () = msg_send![&*enc, setBuffer: up_obj, offset: inter_off, atIndex: 1usize];
            let _: () =
                msg_send![&*enc, setBuffer: act_obj, offset: inter_off, atIndex: 2usize];
            let _: () = msg_send![
                &*enc,
                setBytes: core::ptr::from_ref(&sg_params).cast::<c_void>(),
                length: core::mem::size_of::<Ds41SwiGluParams>(),
                atIndex: 3usize
            ];
            let _: () =
                msg_send![&*enc, dispatchThreadgroups: grid_sg, threadsPerThreadgroup: tg_sg];
        }

        // 4. Phase 3: ALL `w2` GEMVs across routed + shared (zero intra-phase hazards!).
        for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
            let inter_off = slot_idx * inter_stride;
            let out_off = slot_idx * out_stride;
            encode_linear_dispatch(
                &enc, rt, exp.w2, act_buf, inter_off, outs_buf, out_off, true,
            );
        }

        // 3. Final accumulate (`sum(routed) + shared`, rounded to BF16).
        let pso_acc: &AnyObject =
            &*(core::ptr::from_ref(&*rt.pso_moe_accum).cast::<AnyObject>());
        let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
        let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());
        let acc_params = Ds41MoeAccumParams {
            dim: dim as u32,
            n_routed: n_routed as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let grid_acc = MtlSize {
            width: dim.div_ceil(256),
            height: 1,
            depth: 1,
        };
        let tg_acc = MtlSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        let _: () = msg_send![&*enc, setComputePipelineState: pso_acc];
        let _: () = msg_send![&*enc, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
        let _: () = msg_send![&*enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
        let _: () = msg_send![
            &*enc,
            setBytes: core::ptr::from_ref(&acc_params).cast::<c_void>(),
            length: core::mem::size_of::<Ds41MoeAccumParams>(),
            atIndex: 2usize
        ];
        let _: () =
            msg_send![&*enc, dispatchThreadgroups: grid_acc, threadsPerThreadgroup: tg_acc];

        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32_from_buf(y_buf, dim) })
}

/// 1M-context Metal GPU Indexer scorer reading packed FP4+UE8M0 `K` buffers directly.
#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_indexer_score_fp4(
    k_packed: &Ds41SharedBuffer,
    k_scales: &Ds41SharedBuffer,
    q: &[f32],
    w_proj: &[f32],
    avail_k: usize,
    q_comp_len: usize,
    n_ih: usize,
    ihd: usize,
) -> CoreResult<Vec<f32>> {
    if avail_k == 0 || n_ih == 0 || ihd == 0 || q.len() != n_ih * ihd || w_proj.len() != n_ih {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_indexer_score_fp4",
            "indexer score shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_indexer_score_fp4",
            "Metal scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.idx_q, &rt.device, q.len() * 4)?;
    ScratchSlot::ensure(&mut sc.idx_w, &rt.device, w_proj.len() * 4)?;
    ScratchSlot::ensure(&mut sc.idx_scores, &rt.device, avail_k * 4)?;

    let q_buf = &*sc
        .idx_q
        .as_ref()
        .ok_or(CoreError::InvalidLayout("idx_q"))?
        .buf;
    let w_buf = &*sc
        .idx_w
        .as_ref()
        .ok_or(CoreError::InvalidLayout("idx_w"))?
        .buf;
    let s_buf = &*sc
        .idx_scores
        .as_ref()
        .ok_or(CoreError::InvalidLayout("idx_scores"))?
        .buf;

    unsafe {
        write_f32_to_buf(q_buf, q);
        write_f32_to_buf(w_buf, w_proj);
    }
    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_indexer_score_fp4",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    let params = Ds41IndexerParams {
        avail_k: avail_k as u32,
        q_comp_len: q_comp_len as u32,
        n_ih: n_ih as u32,
        ihd: ihd as u32,
    };
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
        let pso_obj: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_indexer).cast::<AnyObject>());
        let kp_obj: &AnyObject =
            &*(core::ptr::from_ref(k_packed.mtl_buf()).cast::<AnyObject>());
        let ks_obj: &AnyObject =
            &*(core::ptr::from_ref(k_scales.mtl_buf()).cast::<AnyObject>());
        let q_obj: &AnyObject = &*(core::ptr::from_ref(q_buf).cast::<AnyObject>());
        let w_obj: &AnyObject = &*(core::ptr::from_ref(w_buf).cast::<AnyObject>());
        let sc_obj: &AnyObject = &*(core::ptr::from_ref(s_buf).cast::<AnyObject>());
        let grid = MtlSize {
            width: avail_k.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tg = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
        let _: () = msg_send![&*enc, setBuffer: kp_obj, offset: 0usize, atIndex: 0usize];
        let _: () = msg_send![&*enc, setBuffer: ks_obj, offset: 0usize, atIndex: 1usize];
        let _: () = msg_send![&*enc, setBuffer: q_obj, offset: 0usize, atIndex: 2usize];
        let _: () = msg_send![&*enc, setBuffer: w_obj, offset: 0usize, atIndex: 3usize];
        let _: () = msg_send![&*enc, setBuffer: sc_obj, offset: 0usize, atIndex: 4usize];
        let _: () = msg_send![
            &*enc,
            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
            length: core::mem::size_of::<Ds41IndexerParams>(),
            atIndex: 5usize
        ];
        let _: () = msg_send![&*enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32_from_buf(s_buf, avail_k) })
}

// --- Legacy slice-based wrappers retained for backward compatibility & unit tests ---

#[allow(clippy::too_many_arguments)]
fn run_compute(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    buffers: &[&ProtocolObject<dyn MTLBuffer>],
    params_ptr: *const c_void,
    params_len: usize,
    params_index: usize,
    rows: usize,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
) -> CoreResult<Vec<f32>> {
    let cmd_buf = queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_metal",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
        let pso_obj: &AnyObject = &*(core::ptr::from_ref(pso).cast::<AnyObject>());
        let _: () = msg_send![&*enc, setComputePipelineState: pso_obj];
        for (idx, buf) in buffers.iter().enumerate() {
            let b_obj: &AnyObject = &*(core::ptr::from_ref(*buf).cast::<AnyObject>());
            let _: () = msg_send![&*enc, setBuffer: b_obj, offset: 0usize, atIndex: idx];
        }
        let _: () =
            msg_send![&*enc, setBytes: params_ptr, length: params_len, atIndex: params_index];
        let grid = MtlSize {
            width: rows.div_ceil(4),
            height: 1,
            depth: 1,
        };
        let tg = MtlSize {
            width: 32,
            height: 4,
            depth: 1,
        };
        let _: () = msg_send![&*enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    read_shared_output_buffer(out_buf, rows)
}

pub fn gpu_ds41_fp8_32x32_gemv(
    weights: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    let scale_cols = cols.div_ceil(32);
    let scale_rows = rows.div_ceil(32);
    if rows == 0
        || cols == 0
        || x.len() != cols
        || weights.len() != rows.saturating_mul(cols)
        || scales.len() != scale_rows.saturating_mul(scale_cols)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_fp8_32x32_gemv",
            "FP8 32x32 GEMV shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let bw = create_shared_u8_buffer(&rt.device, weights)?;
    let bs = create_shared_u8_buffer(&rt.device, scales)?;
    let bx = create_shared_f32_buffer(&rt.device, x)?;
    let by = alloc_shared_buffer(&rt.device, rows * core::mem::size_of::<f32>())?;
    let params = Ds41Fp8Params {
        rows: rows as u32,
        cols: cols as u32,
        scale_cols: scale_cols as u32,
        round_bf16: 0,
    };
    run_compute(
        &rt.queue,
        &rt.pso_fp8,
        &[&*bw, &*bs, &*bx, &*by],
        core::ptr::from_ref(&params).cast::<c_void>(),
        core::mem::size_of::<Ds41Fp8Params>(),
        4,
        rows,
        &by,
    )
}

pub fn gpu_ds41_mxfp4_gemv(
    w_packed: &[u8],
    w_scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    let packed_cols = cols / 2;
    let scale_cols = cols.div_ceil(32);
    if rows == 0
        || cols == 0
        || !cols.is_multiple_of(2)
        || x.len() != cols
        || w_packed.len() != rows.saturating_mul(packed_cols)
        || w_scales.len() != rows.saturating_mul(scale_cols)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_mxfp4_gemv",
            "MXFP4 GEMV shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let bw = create_shared_u8_buffer(&rt.device, w_packed)?;
    let bs = create_shared_u8_buffer(&rt.device, w_scales)?;
    let bx = create_shared_f32_buffer(&rt.device, x)?;
    let by = alloc_shared_buffer(&rt.device, rows * core::mem::size_of::<f32>())?;
    let params = Ds41Mxfp4Params {
        rows: rows as u32,
        cols: cols as u32,
        packed_cols: packed_cols as u32,
        scale_cols: scale_cols as u32,
        round_bf16: 0,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    run_compute(
        &rt.queue,
        &rt.pso_mxfp4,
        &[&*bw, &*bs, &*bx, &*by],
        core::ptr::from_ref(&params).cast::<c_void>(),
        core::mem::size_of::<Ds41Mxfp4Params>(),
        4,
        rows,
        &by,
    )
}

pub fn gpu_ds41_bf16_gemv(
    w_bf16: &[u16],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    if rows == 0 || cols == 0 || x.len() != cols || w_bf16.len() != rows.saturating_mul(cols) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_bf16_gemv",
            "BF16 GEMV shape mismatch",
        ));
    }
    let rt = ds41_runtime()?;
    let bw = create_shared_u16_buffer(&rt.device, w_bf16)?;
    let bx = create_shared_f32_buffer(&rt.device, x)?;
    let by = alloc_shared_buffer(&rt.device, rows * core::mem::size_of::<f32>())?;
    let params = Ds41Bf16Params {
        rows: rows as u32,
        cols: cols as u32,
        round_bf16: 0,
        _pad: 0,
    };
    run_compute(
        &rt.queue,
        &rt.pso_bf16,
        &[&*bw, &*bx, &*by],
        core::ptr::from_ref(&params).cast::<c_void>(),
        core::mem::size_of::<Ds41Bf16Params>(),
        3,
        rows,
        &by,
    )
}
