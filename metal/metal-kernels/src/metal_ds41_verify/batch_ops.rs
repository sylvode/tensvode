#![allow(unsafe_code)]

use core::ffi::c_void;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::super::{
    DS41_VERIFY_MAX_BATCH, Ds41DedupExpertDispatch,
    Ds41ResidentExpertRef, Ds41ResidentLinearRef, Ds41SharedBuffer,
};
use crate::metal_gpu_exec::imp::{
    MtlSize, check_command_buffer_status,
};

use super::encode_kernels::*;
use super::metal_runtime::*;

/// Standalone batched `M = 1..8` resident Metal 4 NAX / IH-4 SWAR GEMM (`X[M, K] -> Y[M, N]`).
pub fn gpu_ds41_batch_gemm(
    w: Ds41ResidentLinearRef<'_>,
    x_flat: &[f32],
    m_tokens: usize,
    round_bf16: bool,
) -> CoreResult<Vec<f32>> {
    let rows = w.rows();
    let cols = w.cols();
    if m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH || x_flat.len() != m_tokens * cols {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_batch_gemm",
            "batched GEMM shape mismatch",
        ));
    }
    let rt = verify_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_batch_gemm",
            "verify scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * cols * 4)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * cols * 4)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * rows * 4)?;
    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
    unsafe { write_f32(x_buf, x_flat) };

    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_batch_gemm",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    let full_mask = if m_tokens >= 8 {
        0xFF_u32
    } else {
        (1_u32 << m_tokens) - 1
    };
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
        let active_x = if w.needs_fp8_act_quant() {
            encode_batch_act_quant(&enc, rt, x_buf, 0, x_q_buf, 0, cols, cols, m_tokens);
            x_q_buf
        } else {
            x_buf
        };
        encode_batch_linear(
            &enc, rt, w, active_x, 0, cols, y_buf, 0, rows, m_tokens, full_mask, round_bf16,
        );
        let _: () = msg_send![&*enc, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32(y_buf, m_tokens * rows) })
}

/// Executes multiple batched `M = 1..8` linear projections sharing the SAME input `x_flat`
/// concurrently in ONE single Metal command buffer (`1` upload, `1` optional `act_quant`,
/// `MTLDispatchTypeConcurrent`, `1` sync — eliminates 4–5 GPU roundtrips on `L2/L8/...`!).
pub fn gpu_ds41_batch_gemm_group(
    ws: &[(Ds41ResidentLinearRef<'_>, bool)],
    x_flat: &[f32],
    m_tokens: usize,
) -> CoreResult<Vec<Vec<f32>>> {
    if ws.is_empty() {
        return Ok(Vec::new());
    }
    let cols = ws[0].0.cols();
    if m_tokens == 0
        || m_tokens > DS41_VERIFY_MAX_BATCH
        || x_flat.len() != m_tokens * cols
        || ws.iter().any(|(w, _)| w.cols() != cols)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_batch_gemm_group",
            "batched GEMM group shape mismatch",
        ));
    }
    let mut offsets_floats = Vec::with_capacity(ws.len());
    let mut total_floats = 0_usize;
    for (w, _) in ws {
        let aligned = total_floats.next_multiple_of(64);
        offsets_floats.push(aligned);
        total_floats = aligned + m_tokens * w.rows();
    }
    let rt = verify_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_batch_gemm_group",
            "verify scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * cols * 4)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * cols * 4)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, total_floats.max(64) * 4)?;
    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
    unsafe { write_f32(x_buf, x_flat) };

    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_batch_gemm_group",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    let full_mask = if m_tokens >= 8 {
        0xFF_u32
    } else {
        (1_u32 << m_tokens) - 1
    };
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> =
            msg_send![cmd_obj, computeCommandEncoderWithDispatchType: 1_usize];
        let enc_ref: &AnyObject = &enc;
        let any_aq = ws.iter().any(|(w, _)| w.needs_fp8_act_quant());
        if any_aq {
            encode_batch_act_quant(enc_ref, rt, x_buf, 0, x_q_buf, 0, cols, cols, m_tokens);
            let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];
        }
        for (&(w, round_bf16), &off_f) in ws.iter().zip(offsets_floats.iter()) {
            let active_x = if w.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            encode_batch_linear(
                enc_ref,
                rt,
                w,
                active_x,
                0,
                cols,
                y_buf,
                off_f * 4,
                w.rows(),
                m_tokens,
                full_mask,
                round_bf16,
            );
        }
        let _: () = msg_send![enc_ref, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;

    let all_y = unsafe { read_f32(y_buf, total_floats) };
    let mut outs = Vec::with_capacity(ws.len());
    for (&(w, _), &off_f) in ws.iter().zip(offsets_floats.iter()) {
        outs.push(all_y[off_f..off_f + m_tokens * w.rows()].to_vec());
    }
    Ok(outs)
}

/// Standalone batched `M = 1..8` bidirectional DSpark draft block attention + grouped `wo_a` +
/// `wo_b` fused in ONE Metal 4 command buffer (`bidir_mode = 1`, zero CPU 64-head attention).
#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_batch_bidir_attn_wo_ab(
    q_flat: &[f32],
    draft_kv_flat: &[f32],
    window_kv: &Ds41SharedBuffer,
    win_size: usize,
    main_valid_len: usize,
    m_tokens: usize,
    attn_sink: &Ds41SharedBuffer,
    rope_sincos_flat: &[(f32, f32)],
    half_rd: usize,
    n_heads: usize,
    head_dim: usize,
    wo_a: Ds41ResidentLinearRef<'_>,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    wo_b: Ds41ResidentLinearRef<'_>,
) -> CoreResult<Vec<f32>> {
    gpu_ds41_batch_sparse_attn_wo_ab_impl(
        q_flat,
        draft_kv_flat,
        window_kv,
        win_size,
        main_valid_len,
        m_tokens,
        false,
        true,
        None,
        None,
        &[],
        0,
        0,
        0,
        0,
        attn_sink,
        rope_sincos_flat,
        half_rd,
        n_heads,
        head_dim,
        wo_a,
        o_groups,
        o_rank,
        group_in,
        wo_b,
    )
}

/// Standalone batched `M = 1..8` causal 64-head sparse attention + optional `WindowKv` ring
/// commit + grouped `wo_a` + `wo_b` (used by `index_source` / `kv_source` layers `L2/L8/...`).
#[allow(clippy::too_many_arguments)]
pub fn gpu_ds41_batch_sparse_attn_wo_ab(
    q_flat: &[f32],
    new_kv_flat: &[f32],
    window_kv: &Ds41SharedBuffer,
    win_size: usize,
    start_pos: usize,
    m_tokens: usize,
    commit_new_kv: bool,
    comp_packed: Option<&Ds41SharedBuffer>,
    comp_scales: Option<&Ds41SharedBuffer>,
    comp_idxs_flat: &[i32],
    comp_stride: usize,
    n_comp: usize,
    comp_offset: i32,
    comp_len: usize,
    attn_sink: &Ds41SharedBuffer,
    rope_sincos_flat: &[(f32, f32)],
    half_rd: usize,
    n_heads: usize,
    head_dim: usize,
    wo_a: Ds41ResidentLinearRef<'_>,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    wo_b: Ds41ResidentLinearRef<'_>,
) -> CoreResult<Vec<f32>> {
    gpu_ds41_batch_sparse_attn_wo_ab_impl(
        q_flat,
        new_kv_flat,
        window_kv,
        win_size,
        start_pos,
        m_tokens,
        commit_new_kv,
        false,
        comp_packed,
        comp_scales,
        comp_idxs_flat,
        comp_stride,
        n_comp,
        comp_offset,
        comp_len,
        attn_sink,
        rope_sincos_flat,
        half_rd,
        n_heads,
        head_dim,
        wo_a,
        o_groups,
        o_rank,
        group_in,
        wo_b,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_ds41_batch_sparse_attn_wo_ab_impl(
    q_flat: &[f32],
    new_kv_flat: &[f32],
    window_kv: &Ds41SharedBuffer,
    win_size: usize,
    start_pos: usize,
    m_tokens: usize,
    commit_new_kv: bool,
    bidir_mode: bool,
    comp_packed: Option<&Ds41SharedBuffer>,
    comp_scales: Option<&Ds41SharedBuffer>,
    comp_idxs_flat: &[i32],
    comp_stride: usize,
    n_comp: usize,
    comp_offset: i32,
    comp_len: usize,
    attn_sink: &Ds41SharedBuffer,
    rope_sincos_flat: &[(f32, f32)],
    half_rd: usize,
    n_heads: usize,
    head_dim: usize,
    wo_a: Ds41ResidentLinearRef<'_>,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    wo_b: Ds41ResidentLinearRef<'_>,
) -> CoreResult<Vec<f32>> {
    let o_flat_len = n_heads * head_dim;
    let o_mid_len = o_groups * o_rank;
    let dim = wo_b.rows();
    if m_tokens == 0
        || m_tokens > DS41_VERIFY_MAX_BATCH
        || q_flat.len() != m_tokens * o_flat_len
        || new_kv_flat.len() != m_tokens * head_dim
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_batch_sparse_attn_wo_ab",
            "batched sparse attention shape mismatch",
        ));
    }
    let rt = verify_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_batch_sparse_attn_wo_ab",
            "verify scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.q_out, &rt.device, m_tokens * o_flat_len * 4)?;
    ScratchSlot::ensure(&mut sc.new_kv, &rt.device, m_tokens * head_dim * 4)?;
    ScratchSlot::ensure(&mut sc.sincos, &rt.device, m_tokens * half_rd.max(32) * 8)?;
    ScratchSlot::ensure(
        &mut sc.comp_idxs,
        &rt.device,
        m_tokens * comp_stride.max(16) * 4,
    )?;
    ScratchSlot::ensure(&mut sc.o_flat, &rt.device, m_tokens * o_flat_len * 4)?;
    ScratchSlot::ensure(&mut sc.o_flat_q, &rt.device, m_tokens * o_flat_len * 4)?;
    ScratchSlot::ensure(&mut sc.mid, &rt.device, m_tokens * o_mid_len * 4)?;
    ScratchSlot::ensure(&mut sc.mid_q, &rt.device, m_tokens * o_mid_len * 4)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * dim * 4)?;
    ScratchSlot::ensure(&mut sc.dummy, &rt.device, 64)?;

    let q_out_buf = &*sc
        .q_out
        .as_ref()
        .ok_or(CoreError::InvalidLayout("q_out"))?
        .buf;
    let new_kv_buf = &*sc
        .new_kv
        .as_ref()
        .ok_or(CoreError::InvalidLayout("new_kv"))?
        .buf;
    let sincos_buf = &*sc
        .sincos
        .as_ref()
        .ok_or(CoreError::InvalidLayout("sincos"))?
        .buf;
    let comp_idxs_buf = &*sc
        .comp_idxs
        .as_ref()
        .ok_or(CoreError::InvalidLayout("comp_idxs"))?
        .buf;
    let o_flat_buf = &*sc
        .o_flat
        .as_ref()
        .ok_or(CoreError::InvalidLayout("o_flat"))?
        .buf;
    let o_flat_q_buf = &*sc
        .o_flat_q
        .as_ref()
        .ok_or(CoreError::InvalidLayout("o_flat_q"))?
        .buf;
    let mid_buf = &*sc.mid.as_ref().ok_or(CoreError::InvalidLayout("mid"))?.buf;
    let mid_q_buf = &*sc
        .mid_q
        .as_ref()
        .ok_or(CoreError::InvalidLayout("mid_q"))?
        .buf;
    let y_buf = &*sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
    let dummy_buf = &*sc
        .dummy
        .as_ref()
        .ok_or(CoreError::InvalidLayout("dummy"))?
        .buf;

    unsafe {
        write_f32(q_out_buf, q_flat);
        write_f32(new_kv_buf, new_kv_flat);
        if !rope_sincos_flat.is_empty() {
            let dst = sincos_buf.contents().as_ptr().cast::<f32>();
            for (i, &(s, c)) in rope_sincos_flat.iter().enumerate() {
                *dst.add(i * 2) = s;
                *dst.add(i * 2 + 1) = c;
            }
        }
        if !comp_idxs_flat.is_empty() {
            core::ptr::copy_nonoverlapping(
                comp_idxs_flat.as_ptr(),
                comp_idxs_buf.contents().as_ptr().cast::<i32>(),
                comp_idxs_flat.len(),
            );
        }
    }

    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_batch_sparse_attn_wo_ab",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    let full_mask = if m_tokens >= 8 {
        0xFF_u32
    } else {
        (1_u32 << m_tokens) - 1
    };
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
        let enc_ref: &AnyObject = &enc;

        let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
        let wkv_obj: &AnyObject =
            &*(core::ptr::from_ref(window_kv.mtl_buf()).cast::<AnyObject>());
        let new_kv_obj: &AnyObject = &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
        let cp_obj: &AnyObject = match comp_packed {
            Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
            None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
        };
        let cs_obj: &AnyObject = match comp_scales {
            Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
            None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
        };
        let ci_obj: &AnyObject = &*(core::ptr::from_ref(comp_idxs_buf).cast::<AnyObject>());
        let sink_obj: &AnyObject =
            &*(core::ptr::from_ref(attn_sink.mtl_buf()).cast::<AnyObject>());
        let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
        let oflat_obj: &AnyObject = &*(core::ptr::from_ref(o_flat_buf).cast::<AnyObject>());

        let sa_p = Ds41BatchSparseAttnParams {
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            win_size: win_size as u32,
            start_pos: start_pos as u32,
            m_tokens: m_tokens as u32,
            n_comp: n_comp as u32,
            comp_stride: comp_stride as u32,
            comp_offset,
            comp_len: comp_len as u32,
            half_rd: half_rd as u32,
            scale: (head_dim as f32).sqrt().recip(),
            bidir_mode: u32::from(bidir_mode),
        };
        let pso_sa: &AnyObject =
            &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
        let _: () = msg_send![enc_ref, setComputePipelineState: pso_sa];
        let _: () = msg_send![enc_ref, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
        let _: () = msg_send![enc_ref, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
        let _: () = msg_send![enc_ref, setBuffer: new_kv_obj, offset: 0usize, atIndex: 2usize];
        let _: () = msg_send![enc_ref, setBuffer: cp_obj, offset: 0usize, atIndex: 3usize];
        let _: () = msg_send![enc_ref, setBuffer: cs_obj, offset: 0usize, atIndex: 4usize];
        let _: () = msg_send![enc_ref, setBuffer: ci_obj, offset: 0usize, atIndex: 5usize];
        let _: () = msg_send![enc_ref, setBuffer: sink_obj, offset: 0usize, atIndex: 6usize];
        let _: () = msg_send![enc_ref, setBuffer: sc_obj, offset: 0usize, atIndex: 7usize];
        let _: () = msg_send![enc_ref, setBuffer: oflat_obj, offset: 0usize, atIndex: 8usize];
        let _: () = msg_send![
            enc_ref,
            setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
            length: core::mem::size_of::<Ds41BatchSparseAttnParams>(),
            atIndex: 9usize
        ];
        let _: () = msg_send![
            enc_ref,
            dispatchThreadgroups: MtlSize { width: n_heads, height: m_tokens, depth: 1 },
            threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
        ];

        if commit_new_kv {
            let kvc_p = Ds41BatchKvCommitParams {
                head_dim: head_dim as u32,
                win_size: win_size as u32,
                start_pos: start_pos as u32,
                m_tokens: m_tokens as u32,
            };
            let pso_kvc: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_kv_commit).cast::<AnyObject>());
            let _: () = msg_send![enc_ref, setComputePipelineState: pso_kvc];
            let _: () =
                msg_send![enc_ref, setBuffer: new_kv_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc_ref, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                enc_ref,
                setBytes: core::ptr::from_ref(&kvc_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchKvCommitParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc_ref,
                dispatchThreadgroups: MtlSize { width: m_tokens, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];
        }

        encode_batch_act_quant(
            enc_ref,
            rt,
            o_flat_buf,
            0,
            o_flat_q_buf,
            0,
            o_flat_len,
            o_flat_len,
            m_tokens,
        );
        encode_batch_wo_a(
            enc_ref,
            rt,
            wo_a,
            o_groups,
            o_rank,
            group_in,
            m_tokens,
            o_flat_len,
            o_mid_len,
            o_flat_q_buf,
            mid_buf,
        )?;
        let active_mid = if wo_b.needs_fp8_act_quant() {
            encode_batch_act_quant(
                enc_ref, rt, mid_buf, 0, mid_q_buf, 0, o_mid_len, o_mid_len, m_tokens,
            );
            mid_q_buf
        } else {
            mid_buf
        };
        encode_batch_linear(
            enc_ref, rt, wo_b, active_mid, 0, o_mid_len, y_buf, 0, dim, m_tokens, full_mask,
            true,
        );
        let _: () = msg_send![enc_ref, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32(y_buf, m_tokens * dim) })
}

/// Standalone batched `M = 1..8` expert-deduplicated GPU MoE (`unique_routed` + `shared`),
/// reading each unique expert ONCE across all active tokens in `token_mask` (used by non-pipe
/// `index_source` layers `L2/L8/...` AND the 3-layer DSpark `mtp.0..2` drafter).
pub fn gpu_ds41_batch_moe_dedup(
    x_flat: &[f32],
    m_tokens: usize,
    unique_routed: &[Ds41DedupExpertDispatch<'_>],
    shared: Ds41ResidentExpertRef<'_>,
    swiglu_limit: f32,
) -> CoreResult<Vec<f32>> {
    let dim = shared.w1.cols();
    if m_tokens == 0 || m_tokens > DS41_VERIFY_MAX_BATCH || x_flat.len() != m_tokens * dim {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gpu_ds41_batch_moe_dedup",
            "batched MoE shape mismatch",
        ));
    }
    let max_inter = unique_routed
        .iter()
        .map(|e| e.w1.rows())
        .fold(shared.w1.rows(), usize::max);
    let inter_stride = max_inter.next_multiple_of(64);
    let n_unique = unique_routed.len();
    let slots = n_unique + 1;
    let inter_slot_bytes = 8 * inter_stride * 4;
    let out_slot_bytes = 8 * dim * 4;

    let rt = verify_runtime()?;
    let mut sc = rt.scratch.lock().map_err(|_| {
        CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "gpu_ds41_batch_moe_dedup",
            "verify scratch mutex poisoned",
        )
    })?;
    ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * dim * 4)?;
    ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * dim * 4)?;
    ScratchSlot::ensure(&mut sc.u_mask, &rt.device, slots * 4)?;
    ScratchSlot::ensure(&mut sc.moe_gate, &rt.device, slots * inter_slot_bytes)?;
    ScratchSlot::ensure(&mut sc.moe_up, &rt.device, slots * inter_slot_bytes)?;
    ScratchSlot::ensure(&mut sc.moe_act, &rt.device, slots * inter_slot_bytes)?;
    ScratchSlot::ensure(&mut sc.moe_outs, &rt.device, slots * out_slot_bytes)?;
    ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * dim * 4)?;

    let x_buf = &*sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
    let x_q_buf = &*sc.x_q.as_ref().ok_or(CoreError::InvalidLayout("x_q"))?.buf;
    let u_mask_buf = &*sc
        .u_mask
        .as_ref()
        .ok_or(CoreError::InvalidLayout("u_mask"))?
        .buf;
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

    unsafe {
        write_f32(x_buf, x_flat);
        let dst_m = u_mask_buf.contents().as_ptr().cast::<u32>();
        for (u, exp) in unique_routed.iter().enumerate() {
            *dst_m.add(u) = exp.token_mask;
        }
    }

    let cmd_buf = rt.queue.commandBuffer().ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "gpu_ds41_batch_moe_dedup",
            "failed allocating MTLCommandBuffer",
        )
    })?;
    let full_mask = if m_tokens >= 8 {
        0xFF_u32
    } else {
        (1_u32 << m_tokens) - 1
    };
    unsafe {
        let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
        // MTLDispatchTypeConcurrent (1): run all 20+1 unique experts concurrently across all GPU cores!
        let enc: Retained<AnyObject> =
            msg_send![cmd_obj, computeCommandEncoderWithDispatchType: 1_usize];
        let enc_ref: &AnyObject = &enc;

        let any_needs_aq = shared.w1.needs_fp8_act_quant()
            || shared.w3.needs_fp8_act_quant()
            || unique_routed
                .iter()
                .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
        if any_needs_aq {
            encode_batch_act_quant(enc_ref, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tokens);
            let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];
        }

        for (slot, exp) in unique_routed.iter().enumerate() {
            let off = slot * inter_slot_bytes;
            let x1 = if exp.w1.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            let x3 = if exp.w3.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            encode_batch_linear(
                enc_ref,
                rt,
                exp.w1,
                x1,
                0,
                dim,
                gate_buf,
                off,
                inter_stride,
                m_tokens,
                exp.token_mask,
                true,
            );
            encode_batch_linear(
                enc_ref,
                rt,
                exp.w3,
                x3,
                0,
                dim,
                up_buf,
                off,
                inter_stride,
                m_tokens,
                exp.token_mask,
                true,
            );
        }
        {
            let off = n_unique * inter_slot_bytes;
            let x1 = if shared.w1.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            let x3 = if shared.w3.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            encode_batch_linear(
                enc_ref,
                rt,
                shared.w1,
                x1,
                0,
                dim,
                gate_buf,
                off,
                inter_stride,
                m_tokens,
                full_mask,
                true,
            );
            encode_batch_linear(
                enc_ref,
                rt,
                shared.w3,
                x3,
                0,
                dim,
                up_buf,
                off,
                inter_stride,
                m_tokens,
                full_mask,
                true,
            );
        }
        let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];

        let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
        let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
        let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
        let pso_sg: &AnyObject =
            &*(core::ptr::from_ref(&*rt.pso_swiglu_masked).cast::<AnyObject>());
        let _: () = msg_send![enc_ref, setComputePipelineState: pso_sg];
        for (slot, exp) in unique_routed.iter().enumerate() {
            let off = slot * inter_slot_bytes;
            let ilen = exp.w1.rows();
            let sg_p = Ds41BatchSwiGluParams {
                len: ilen as u32,
                stride: inter_stride as u32,
                token_mask: exp.token_mask,
                limit: swiglu_limit,
                do_act_quant: u32::from(exp.w2.needs_fp8_act_quant()),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                route_weights: exp.route_weights,
            };
            let _: () = msg_send![enc_ref, setBuffer: gate_obj, offset: off, atIndex: 0usize];
            let _: () = msg_send![enc_ref, setBuffer: up_obj, offset: off, atIndex: 1usize];
            let _: () = msg_send![enc_ref, setBuffer: act_obj, offset: off, atIndex: 2usize];
            let _: () = msg_send![
                enc_ref,
                setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc_ref,
                dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tokens, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];
        }
        {
            let off = n_unique * inter_slot_bytes;
            let ilen = shared.w1.rows();
            let sg_p = Ds41BatchSwiGluParams {
                len: ilen as u32,
                stride: inter_stride as u32,
                token_mask: full_mask,
                limit: swiglu_limit,
                do_act_quant: u32::from(shared.w2.needs_fp8_act_quant()),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
                route_weights: [1.0; 8],
            };
            let _: () = msg_send![enc_ref, setBuffer: gate_obj, offset: off, atIndex: 0usize];
            let _: () = msg_send![enc_ref, setBuffer: up_obj, offset: off, atIndex: 1usize];
            let _: () = msg_send![enc_ref, setBuffer: act_obj, offset: off, atIndex: 2usize];
            let _: () = msg_send![
                enc_ref,
                setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc_ref,
                dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tokens, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];
        }
        let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];

        for (slot, exp) in unique_routed.iter().enumerate() {
            let act_off = slot * inter_slot_bytes;
            let out_off = slot * out_slot_bytes;
            encode_batch_linear(
                enc_ref,
                rt,
                exp.w2,
                act_buf,
                act_off,
                inter_stride,
                outs_buf,
                out_off,
                dim,
                m_tokens,
                exp.token_mask,
                true,
            );
        }
        {
            let act_off = n_unique * inter_slot_bytes;
            let out_off = n_unique * out_slot_bytes;
            encode_batch_linear(
                enc_ref,
                rt,
                shared.w2,
                act_buf,
                act_off,
                inter_stride,
                outs_buf,
                out_off,
                dim,
                m_tokens,
                full_mask,
                true,
            );
        }
        let _: () = msg_send![enc_ref, memoryBarrierWithScope: 1_usize];

        let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
        let um_obj: &AnyObject = &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
        let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());
        let acc_p = Ds41BatchMoeAccumParams {
            dim: dim as u32,
            n_unique: n_unique as u32,
            m_tokens: m_tokens as u32,
            _pad: 0,
        };
        let pso_acc: &AnyObject =
            &*(core::ptr::from_ref(&*rt.pso_moe_accum_dedup).cast::<AnyObject>());
        let _: () = msg_send![enc_ref, setComputePipelineState: pso_acc];
        let _: () = msg_send![enc_ref, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
        let _: () = msg_send![enc_ref, setBuffer: um_obj, offset: 0usize, atIndex: 1usize];
        let _: () = msg_send![enc_ref, setBuffer: y_obj, offset: 0usize, atIndex: 2usize];
        let _: () = msg_send![
            enc_ref,
            setBytes: core::ptr::from_ref(&acc_p).cast::<c_void>(),
            length: core::mem::size_of::<Ds41BatchMoeAccumParams>(),
            atIndex: 3usize
        ];
        let _: () = msg_send![
            enc_ref,
            dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tokens, depth: 1 },
            threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
        ];
        let _: () = msg_send![enc_ref, endEncoding];
    }
    cmd_buf.commit();
    cmd_buf.waitUntilCompleted();
    check_command_buffer_status(&cmd_buf)?;
    Ok(unsafe { read_f32(y_buf, m_tokens * dim) })
}

