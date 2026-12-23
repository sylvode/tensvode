//! Command-buffer encoding and single-sync execution methods (`run_chunk_pass0` and
//! `run_chunk_remaining_passes`) for [`crate::metal_inkling2_causal_prefill::MetalInk2BatchedCausalGraph`].

#![allow(unsafe_code)]

use core::ffi::c_void;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use crate::metal_gpu_exec::imp::{MtlSize, check_command_buffer_status};
use crate::metal_inkling2_causal_prefill::imp::{
    GpuLoopLayerStatic, MOE_WORK_TILE_M, MetalInk2BatchedCausalGraph,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PBf16MmParams {
    rows: u32,
    cols: u32,
    batch_m: u32,
    x_tok_stride: u32,
    x_off: u32,
    out_tok_stride: u32,
    out_off: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PRmsNormBatchParams {
    dim: u32,
    batch_m: u32,
    src_stride: u32,
    src_off: u32,
    dst_stride: u32,
    dst_off: u32,
    eps: f32,
    has_gamma: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PStridedOpParams {
    count: u32,
    batch_m: u32,
    src_stride: u32,
    src_off: u32,
    dst_stride: u32,
    dst_off: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PMixDepthBatchParams {
    h: u32,
    n_blocks: u32,
    n_queries: u32,
    batch_m: u32,
    blocks_tok_stride: u32,
    out_tok_stride: u32,
    broadcast_3: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PLoopPrepParams {
    h: u32,
    n_branches: u32,
    batch_m: u32,
    cur_tok_stride: u32,
    cur_base: u32,
    msg_tok_stride: u32,
    msg_base: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PLoopApplyBatchParams {
    h: u32,
    batch_m: u32,
    cur_tok_stride: u32,
    cur_off: u32,
    msg_tok_stride: u32,
    msg_off: u32,
    gf_tok_stride: u32,
    gf_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PShortConvBatchParams {
    channels: u32,
    batch_m: u32,
    n_conv: u32,
    has_dyn: u32,
    n_head_kv: u32,
    head_dim: u32,
    add_res: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PQkrvPrepParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    d_rel: u32,
    batch_m: u32,
    prev_len: u32,
    start_pos: u32,
    is_swa: u32,
    has_rel: u32,
    qk_clip: f32,
    rel_clip: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PCausalAttnParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    batch_m: u32,
    prev_len: u32,
    start_pos: u32,
    is_swa: u32,
    window_size: u32,
    has_rel: u32,
    has_gate: u32,
    qk_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PSwaCompactParams {
    kv_dim: u32,
    window_size: u32,
    excess: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PRouterBinParams {
    n_exp: u32,
    top_k: u32,
    batch_m: u32,
    max_batch: u32,
    route_scale: f32,
    tile_m: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PMoeGroupedW13Params {
    inter: u32,
    h: u32,
    top_k: u32,
    max_batch: u32,
    expert_bits: u32,
    exp_bytes_lo: u32,
    exp_bytes_hi: u32,
    exp_groups_lo: u32,
    exp_groups_hi: u32,
    beta: f32,
    inv_beta: f32,
    lb: f32,
    inv_lb: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PMoeGroupedW2Params {
    h: u32,
    inter: u32,
    top_k: u32,
    max_batch: u32,
    expert_bits: u32,
    exp_bytes_lo: u32,
    exp_bytes_hi: u32,
    exp_groups_lo: u32,
    exp_groups_hi: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2PMoeReduceParams {
    h: u32,
    top_k: u32,
    batch_m: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2SingleMoeW13Params {
    top_k: u32,
    inter: u32,
    h: u32,
    expert_bits: u32,
    exp_bytes_lo: u32,
    exp_bytes_hi: u32,
    exp_groups_lo: u32,
    exp_groups_hi: u32,
    beta: f32,
    inv_beta: f32,
    lb: f32,
    inv_lb: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ink2SingleMoeW2Params {
    top_k: u32,
    h: u32,
    inter: u32,
    expert_bits: u32,
    exp_bytes_lo: u32,
    exp_bytes_hi: u32,
    exp_groups_lo: u32,
    exp_groups_hi: u32,
}

#[inline]
const fn sz(width: usize, height: usize) -> MtlSize {
    MtlSize {
        width,
        height,
        depth: 1,
    }
}

#[inline]
unsafe fn set_pso(enc: &AnyObject, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
    unsafe {
        let _: () = msg_send![enc, setComputePipelineState: pso];
    }
}

#[inline]
unsafe fn set_buf(enc: &AnyObject, buf: &ProtocolObject<dyn MTLBuffer>, idx: usize) {
    unsafe {
        let _: () = msg_send![enc, setBuffer: buf, offset: 0usize, atIndex: idx];
    }
}

#[inline]
unsafe fn set_val<T>(enc: &AnyObject, val: &T, idx: usize) {
    unsafe {
        let _: () = msg_send![
            enc,
            setBytes: core::ptr::from_ref(val).cast::<c_void>(),
            length: core::mem::size_of::<T>(),
            atIndex: idx
        ];
    }
}

#[inline]
unsafe fn dispatch(enc: &AnyObject, grid: MtlSize, tg: MtlSize) {
    unsafe {
        let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
    }
}

impl MetalInk2BatchedCausalGraph {
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_bf16_mm(
        &self,
        enc: &AnyObject,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_tok_stride: usize,
        x_off: usize,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        out_tok_stride: usize,
        out_off: usize,
        rows: usize,
        cols: usize,
        batch_m: usize,
    ) {
        let p = Ink2PBf16MmParams {
            rows: rows as u32,
            cols: cols as u32,
            batch_m: batch_m as u32,
            x_tok_stride: x_tok_stride as u32,
            x_off: x_off as u32,
            out_tok_stride: out_tok_stride as u32,
            out_off: out_off as u32,
            _pad0: 0,
        };
        let (pso, grid, tg) = if batch_m <= 4 {
            (&self.psos.bf16_gemv4, sz(rows.div_ceil(4), 1), sz(32, 4))
        } else {
            (
                &self.psos.bf16_gemm32,
                sz(rows.div_ceil(32), batch_m.div_ceil(32)),
                sz(128, 1),
            )
        };
        unsafe {
            set_pso(enc, pso);
            set_buf(enc, w_buf, 0);
            set_buf(enc, x_buf, 1);
            set_buf(enc, out_buf, 2);
            set_val(enc, &p, 3);
            dispatch(enc, grid, tg);
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_f32_mm_small(
        &self,
        enc: &AnyObject,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        out_buf: &ProtocolObject<dyn MTLBuffer>,
        rows: usize,
        cols: usize,
        batch_m: usize,
    ) {
        let p = Ink2PBf16MmParams {
            rows: rows as u32,
            cols: cols as u32,
            batch_m: batch_m as u32,
            x_tok_stride: cols as u32,
            x_off: 0,
            out_tok_stride: rows as u32,
            out_off: 0,
            _pad0: 0,
        };
        unsafe {
            set_pso(enc, &self.psos.f32_gemm_small);
            set_buf(enc, w_buf, 0);
            set_buf(enc, x_buf, 1);
            set_buf(enc, out_buf, 2);
            set_val(enc, &p, 3);
            dispatch(enc, sz(rows.div_ceil(4), batch_m.div_ceil(4)), sz(32, 4));
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_copy(
        &self,
        enc: &AnyObject,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_stride: usize,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_stride: usize,
        dst_off: usize,
        count: usize,
        batch_m: usize,
    ) {
        if count == 0 || batch_m == 0 {
            return;
        }
        let p = Ink2PStridedOpParams {
            count: count as u32,
            batch_m: batch_m as u32,
            src_stride: src_stride as u32,
            src_off: src_off as u32,
            dst_stride: dst_stride as u32,
            dst_off: dst_off as u32,
            _pad0: 0,
            _pad1: 0,
        };
        unsafe {
            set_pso(enc, &self.psos.copy_strided);
            set_buf(enc, src, 0);
            set_buf(enc, dst, 1);
            set_val(enc, &p, 2);
            dispatch(enc, sz(count.div_ceil(256), batch_m), sz(256, 1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_rmsnorm(
        &self,
        enc: &AnyObject,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_stride: usize,
        src_off: usize,
        gamma: Option<&ProtocolObject<dyn MTLBuffer>>,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_stride: usize,
        dst_off: usize,
        dim: usize,
        batch_m: usize,
        eps: f32,
    ) {
        let p = Ink2PRmsNormBatchParams {
            dim: dim as u32,
            batch_m: batch_m as u32,
            src_stride: src_stride as u32,
            src_off: src_off as u32,
            dst_stride: dst_stride as u32,
            dst_off: dst_off as u32,
            eps,
            has_gamma: u32::from(gamma.is_some()),
        };
        unsafe {
            set_pso(enc, &self.psos.rmsnorm);
            set_buf(enc, src, 0);
            set_buf(enc, gamma.unwrap_or(&self.sc.dummy), 1);
            set_buf(enc, dst, 2);
            set_val(enc, &p, 3);
            dispatch(enc, sz(1, batch_m), sz(256, 1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_mix_depth(
        &self,
        enc: &AnyObject,
        blocks_norm: &ProtocolObject<dyn MTLBuffer>,
        n_blocks: usize,
        cur: &ProtocolObject<dyn MTLBuffer>,
        query: &ProtocolObject<dyn MTLBuffer>,
        n_queries: usize,
        out: &ProtocolObject<dyn MTLBuffer>,
        out_tok_stride: usize,
        broadcast_3: bool,
        batch_m: usize,
    ) {
        let h = self.cfg.hidden_size;
        let p = Ink2PMixDepthBatchParams {
            h: h as u32,
            n_blocks: n_blocks as u32,
            n_queries: n_queries as u32,
            batch_m: batch_m as u32,
            blocks_tok_stride: (self.sc.max_blocks * h) as u32,
            out_tok_stride: out_tok_stride as u32,
            broadcast_3: u32::from(broadcast_3),
            _pad0: 0,
        };
        unsafe {
            set_pso(enc, &self.psos.mix_depth);
            set_buf(enc, blocks_norm, 0);
            set_buf(enc, cur, 1);
            set_buf(enc, query, 2);
            set_buf(enc, out, 3);
            set_val(enc, &p, 4);
            dispatch(enc, sz(n_queries, batch_m), sz(256, 1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_loop_ctrl_branches(
        &self,
        enc: &AnyObject,
        ll: &GpuLoopLayerStatic,
        cur_buf: &ProtocolObject<dyn MTLBuffer>,
        cur_tok_stride: usize,
        cur_base_slot: usize,
        ctrl_start: usize,
        n_branches: usize,
        batch_m: usize,
    ) {
        let h = self.cfg.hidden_size;
        let rank = self.cfg.gate_rank;
        let prep = Ink2PLoopPrepParams {
            h: h as u32,
            n_branches: n_branches as u32,
            batch_m: batch_m as u32,
            cur_tok_stride: cur_tok_stride as u32,
            cur_base: cur_base_slot as u32,
            msg_tok_stride: (4 * h) as u32,
            msg_base: ctrl_start as u32,
            _pad0: 0,
        };
        unsafe {
            set_pso(enc, &self.psos.loop_prep);
            set_buf(enc, cur_buf, 0);
            set_buf(enc, &self.sc.loop_msgs, 1);
            set_buf(enc, &self.sc.gate_in, 2);
            set_val(enc, &prep, 3);
            dispatch(enc, sz(n_branches, batch_m), sz(256, 1));

            let gate_stride = n_branches * 2 * h;
            for b in 0..n_branches {
                let (ref down, ref gain, ref forget) = ll.ctrls[ctrl_start + b];
                self.encode_bf16_mm(
                    enc,
                    down.mtl_buf(),
                    &self.sc.gate_in,
                    gate_stride,
                    b * 2 * h,
                    &self.sc.ctrl_mid,
                    rank,
                    0,
                    rank,
                    2 * h,
                    batch_m,
                );
                self.encode_bf16_mm(
                    enc,
                    gain.mtl_buf(),
                    &self.sc.ctrl_mid,
                    rank,
                    0,
                    &self.sc.ctrl_gain,
                    h,
                    0,
                    h,
                    rank,
                    batch_m,
                );
                self.encode_bf16_mm(
                    enc,
                    forget.mtl_buf(),
                    &self.sc.ctrl_mid,
                    rank,
                    0,
                    &self.sc.ctrl_forget,
                    h,
                    0,
                    h,
                    rank,
                    batch_m,
                );
                let app = Ink2PLoopApplyBatchParams {
                    h: h as u32,
                    batch_m: batch_m as u32,
                    cur_tok_stride: cur_tok_stride as u32,
                    cur_off: ((cur_base_slot + b) * h) as u32,
                    msg_tok_stride: (4 * h) as u32,
                    msg_off: ((ctrl_start + b) * h) as u32,
                    gf_tok_stride: h as u32,
                    gf_off: 0,
                };
                set_pso(enc, &self.psos.loop_apply);
                set_buf(enc, cur_buf, 0);
                set_buf(enc, &self.sc.loop_msgs, 1);
                set_buf(enc, &self.sc.ctrl_gain, 2);
                set_buf(enc, &self.sc.ctrl_forget, 3);
                set_val(enc, &app, 4);
                dispatch(enc, sz(h.div_ceil(256), batch_m), sz(256, 1));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_shortconv_and_commit(
        &self,
        enc: &AnyObject,
        x_raw: &ProtocolObject<dyn MTLBuffer>,
        weight: &ProtocolObject<dyn MTLBuffer>,
        dyn_taps: Option<&ProtocolObject<dyn MTLBuffer>>,
        hist: &ProtocolObject<dyn MTLBuffer>,
        res: Option<&ProtocolObject<dyn MTLBuffer>>,
        out: &ProtocolObject<dyn MTLBuffer>,
        channels: usize,
        batch_m: usize,
    ) {
        let p = Ink2PShortConvBatchParams {
            channels: channels as u32,
            batch_m: batch_m as u32,
            n_conv: self.cfg.sconv_kernel_size.max(1) as u32,
            has_dyn: u32::from(dyn_taps.is_some()),
            n_head_kv: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            add_res: u32::from(res.is_some()),
            _pad0: 0,
        };
        unsafe {
            set_pso(enc, &self.psos.shortconv);
            set_buf(enc, x_raw, 0);
            set_buf(enc, weight, 1);
            set_buf(enc, dyn_taps.unwrap_or(&self.sc.dummy), 2);
            set_buf(enc, hist, 3);
            set_buf(enc, res.unwrap_or(&self.sc.dummy), 4);
            set_buf(enc, out, 5);
            set_val(enc, &p, 6);
            dispatch(enc, sz(channels.div_ceil(256), batch_m), sz(256, 1));

            if self.cfg.sconv_kernel_size > 1 {
                set_pso(enc, &self.psos.shortconv_commit);
                set_buf(enc, x_raw, 0);
                set_buf(enc, hist, 1);
                set_val(enc, &p, 2);
                dispatch(enc, sz(channels.div_ceil(256), 1), sz(256, 1));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_layer(
        &self,
        enc: &AnyObject,
        ip: usize,
        slot_idx: usize,
        start_pos: usize,
        batch_m: usize,
        n_blocks: &mut usize,
        core_loop_idx: Option<(usize, usize)>,
    ) {
        let l = &self.layers[ip];
        let slot = &self.slots[slot_idx];
        let h = self.cfg.hidden_size;
        let n_head = self.cfg.num_attention_heads;
        let n_head_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = n_head * hd;
        let kv_dim = n_head_kv * hd;
        let d_rel = self.cfg.d_rel.max(1);
        let n_conv = self.cfg.sconv_kernel_size.max(1);
        let eps = self.cfg.rms_norm_eps;
        let prev_len = slot.cached_len;

        unsafe {
            let ll_opt = core_loop_idx.and_then(|(ci, _)| self.loop_layers.get(ci));
            if let (Some(ll), Some((_, n_bank))) = (ll_opt, core_loop_idx) {
                self.encode_mix_depth(
                    enc,
                    &self.sc.bank_norm,
                    n_bank,
                    &self.sc.bank_out,
                    &ll.msg_query,
                    4,
                    &self.sc.loop_msgs,
                    4 * h,
                    false,
                    batch_m,
                );
            }

            if let Some((ref rq_buf, n_q)) = l.attn_res_query {
                let (nq, bcast) = if n_q >= 3 { (3, false) } else { (1, true) };
                self.encode_mix_depth(
                    enc,
                    &self.sc.blocks_norm,
                    *n_blocks,
                    &self.sc.cur,
                    rq_buf,
                    nq,
                    &self.sc.attn_inputs,
                    3 * h,
                    bcast,
                    batch_m,
                );
            } else {
                for b in 0..3 {
                    self.encode_copy(
                        enc,
                        &self.sc.cur,
                        h,
                        0,
                        &self.sc.attn_inputs,
                        3 * h,
                        b * h,
                        h,
                        batch_m,
                    );
                }
            }

            if let Some(ll) = ll_opt {
                self.encode_loop_ctrl_branches(
                    enc,
                    ll,
                    &self.sc.attn_inputs,
                    3 * h,
                    0,
                    0,
                    3,
                    batch_m,
                );
            }

            self.encode_rmsnorm(
                enc,
                &self.sc.attn_inputs,
                3 * h,
                0,
                Some(&l.q_norm),
                &self.sc.q_in,
                h,
                0,
                h,
                batch_m,
                eps,
            );
            self.encode_rmsnorm(
                enc,
                &self.sc.attn_inputs,
                3 * h,
                h,
                Some(&l.k_norm),
                &self.sc.k_in,
                h,
                0,
                h,
                batch_m,
                eps,
            );
            self.encode_rmsnorm(
                enc,
                &self.sc.attn_inputs,
                3 * h,
                2 * h,
                Some(&l.v_norm),
                &self.sc.v_in,
                h,
                0,
                h,
                batch_m,
                eps,
            );

            self.encode_bf16_mm(
                enc,
                l.wq.mtl_buf(),
                &self.sc.q_in,
                h,
                0,
                &self.sc.q_buf,
                q_dim,
                0,
                q_dim,
                h,
                batch_m,
            );
            self.encode_bf16_mm(
                enc,
                l.wk.mtl_buf(),
                &self.sc.k_in,
                h,
                0,
                &self.sc.k_raw,
                kv_dim,
                0,
                kv_dim,
                h,
                batch_m,
            );
            self.encode_bf16_mm(
                enc,
                l.wv.mtl_buf(),
                &self.sc.v_in,
                h,
                0,
                &self.sc.v_raw,
                kv_dim,
                0,
                kv_dim,
                h,
                batch_m,
            );
            self.encode_bf16_mm(
                enc,
                l.sink.mtl_buf(),
                &self.sc.q_in,
                h,
                0,
                &self.sc.sinks,
                n_head,
                0,
                n_head,
                h,
                batch_m,
            );
            if let Some(ref rel_w) = l.rel {
                self.encode_bf16_mm(
                    enc,
                    rel_w.mtl_buf(),
                    &self.sc.q_in,
                    h,
                    0,
                    &self.sc.r_buf,
                    n_head * d_rel,
                    0,
                    n_head * d_rel,
                    h,
                    batch_m,
                );
            }
            if let Some(ref gate_w) = l.gate {
                self.encode_bf16_mm(
                    enc,
                    gate_w.mtl_buf(),
                    &self.sc.q_in,
                    h,
                    0,
                    &self.sc.gate_buf,
                    q_dim,
                    0,
                    q_dim,
                    h,
                    batch_m,
                );
            }
            if let Some(ref kcp) = l.k_conv_proj {
                self.encode_f32_mm_small(
                    enc,
                    kcp,
                    &self.sc.k_in,
                    &self.sc.k_dyn,
                    n_head_kv * n_conv,
                    h,
                    batch_m,
                );
            }
            if let Some(ref vcp) = l.v_conv_proj {
                self.encode_f32_mm_small(
                    enc,
                    vcp,
                    &self.sc.v_in,
                    &self.sc.v_dyn,
                    n_head_kv * n_conv,
                    h,
                    batch_m,
                );
            }

            self.encode_shortconv_and_commit(
                enc,
                &self.sc.k_raw,
                &l.k_conv_w,
                l.k_conv_proj.as_ref().map(|_| &*self.sc.k_dyn),
                &slot.k_conv_hist,
                None,
                &self.sc.k_conv_out,
                kv_dim,
                batch_m,
            );
            self.encode_shortconv_and_commit(
                enc,
                &self.sc.v_raw,
                &l.v_conv_w,
                l.v_conv_proj.as_ref().map(|_| &*self.sc.v_dyn),
                &slot.v_conv_hist,
                None,
                &self.sc.v_conv_out,
                kv_dim,
                batch_m,
            );

            let prep_p = Ink2PQkrvPrepParams {
                n_head: n_head as u32,
                n_head_kv: n_head_kv as u32,
                head_dim: hd as u32,
                d_rel: d_rel as u32,
                batch_m: batch_m as u32,
                prev_len: prev_len as u32,
                start_pos: start_pos as u32,
                is_swa: u32::from(l.is_swa),
                has_rel: u32::from(l.rel.is_some()),
                qk_clip: self.cfg.qk_clip,
                rel_clip: self.cfg.relative_clip,
                eps,
            };
            set_pso(enc, &self.psos.qr_clip_tau);
            set_buf(enc, &self.sc.q_buf, 0);
            set_buf(enc, &self.sc.r_buf, 1);
            set_buf(enc, &l.q_clip, 2);
            set_buf(enc, &l.rel_clip, 3);
            set_buf(enc, &self.sc.tau, 4);
            set_val(enc, &prep_p, 5);
            dispatch(enc, sz(n_head.div_ceil(4), batch_m), sz(32, 4));

            set_pso(enc, &self.psos.kv_clip_norm_store);
            set_buf(enc, &self.sc.k_conv_out, 0);
            set_buf(enc, &self.sc.v_conv_out, 1);
            set_buf(enc, &slot.k_cache, 2);
            set_buf(enc, &slot.v_cache, 3);
            set_buf(enc, &slot.pos_cache, 4);
            set_val(enc, &prep_p, 5);
            dispatch(enc, sz(n_head_kv.div_ceil(4), batch_m), sz(32, 4));

            let attn_p = Ink2PCausalAttnParams {
                n_head: n_head as u32,
                n_head_kv: n_head_kv as u32,
                head_dim: hd as u32,
                d_rel: d_rel as u32,
                rel_extent: l.rel_extent as u32,
                batch_m: batch_m as u32,
                prev_len: prev_len as u32,
                start_pos: start_pos as u32,
                is_swa: u32::from(l.is_swa),
                window_size: slot.window_size as u32,
                has_rel: u32::from(l.rel.is_some()),
                has_gate: u32::from(l.gate.is_some()),
                qk_scale: 1.0_f32 / (hd.max(1) as f32).sqrt(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            set_pso(enc, &self.psos.causal_attn);
            set_buf(enc, &self.sc.q_buf, 0);
            set_buf(enc, &slot.k_cache, 1);
            set_buf(enc, &slot.v_cache, 2);
            set_buf(enc, &slot.pos_cache, 3);
            set_buf(enc, &self.sc.sinks, 4);
            set_buf(enc, &self.sc.r_buf, 5);
            set_buf(enc, &l.rel_bias, 6);
            set_buf(enc, &self.sc.gate_buf, 7);
            set_buf(enc, &self.sc.attn_out, 8);
            set_val(enc, &attn_p, 9);
            dispatch(enc, sz(n_head.div_ceil(4), batch_m), sz(32, 4));

            if slot.is_swa && prev_len + batch_m > slot.window_size {
                let cmp_p = Ink2PSwaCompactParams {
                    kv_dim: kv_dim as u32,
                    window_size: slot.window_size as u32,
                    excess: (prev_len + batch_m - slot.window_size) as u32,
                    _pad0: 0,
                };
                set_pso(enc, &self.psos.swa_compact);
                set_buf(enc, &slot.k_cache, 0);
                set_buf(enc, &slot.v_cache, 1);
                set_buf(enc, &slot.pos_cache, 2);
                set_val(enc, &cmp_p, 3);
                dispatch(enc, sz(kv_dim.div_ceil(256), 1), sz(256, 1));
            }

            self.encode_bf16_mm(
                enc,
                l.wo.mtl_buf(),
                &self.sc.attn_out,
                q_dim,
                0,
                &self.sc.wo_out,
                h,
                0,
                h,
                q_dim,
                batch_m,
            );
            let block = self.cfg.attn_res_block_size.max(1);
            if ip % block == 0 {
                let b_idx = *n_blocks;
                self.encode_rmsnorm(
                    enc,
                    &self.sc.cur,
                    h,
                    0,
                    None,
                    &self.sc.blocks_norm,
                    self.sc.max_blocks * h,
                    b_idx * h,
                    h,
                    batch_m,
                    1e-6_f32,
                );
                *n_blocks += 1;
                self.encode_shortconv_and_commit(
                    enc,
                    &self.sc.wo_out,
                    &l.attn_post_conv_w,
                    None,
                    &slot.attn_post_hist,
                    None,
                    &self.sc.ffn_inp,
                    h,
                    batch_m,
                );
            } else {
                self.encode_shortconv_and_commit(
                    enc,
                    &self.sc.wo_out,
                    &l.attn_post_conv_w,
                    None,
                    &slot.attn_post_hist,
                    Some(&self.sc.cur),
                    &self.sc.ffn_inp,
                    h,
                    batch_m,
                );
            }

            self.encode_mix_depth(
                enc,
                &self.sc.blocks_norm,
                *n_blocks,
                &self.sc.ffn_inp,
                &l.ffn_res_query,
                1,
                &self.sc.ffn_in,
                h,
                false,
                batch_m,
            );
            if let Some(ll) = ll_opt {
                self.encode_loop_ctrl_branches(enc, ll, &self.sc.ffn_in, h, 0, 3, 1, batch_m);
            }
            self.encode_rmsnorm(
                enc,
                &self.sc.ffn_in,
                h,
                0,
                Some(&l.mlp_norm),
                &self.sc.ffn_normed,
                h,
                0,
                h,
                batch_m,
                eps,
            );

            self.encode_moe_ffn(enc, ip, batch_m);
            self.encode_shortconv_and_commit(
                enc,
                &self.sc.moe_out,
                &l.ffn_post_conv_w,
                None,
                &slot.ffn_post_hist,
                Some(&self.sc.ffn_inp),
                &self.sc.cur,
                h,
                batch_m,
            );
        }
    }

    unsafe fn encode_moe_ffn(&self, enc: &AnyObject, ip: usize, batch_m: usize) {
        let l = &self.layers[ip];
        let h = self.cfg.hidden_size;
        let n_exp = self.cfg.n_routed_experts;
        let top_k = self.cfg.num_experts_per_tok.min(n_exp).max(1);
        let inter = self.cfg.intermediate_size;

        unsafe {
            self.encode_bf16_mm(
                enc,
                l.router.mtl_buf(),
                &self.sc.ffn_normed,
                h,
                0,
                &self.sc.router_logits,
                n_exp,
                0,
                n_exp,
                h,
                batch_m,
            );
            let rt_p = Ink2PRouterBinParams {
                n_exp: n_exp as u32,
                top_k: top_k as u32,
                batch_m: batch_m as u32,
                max_batch: self.sc.max_m as u32,
                route_scale: self.cfg.route_scale,
                tile_m: MOE_WORK_TILE_M as u32,
                _pad0: 0,
                _pad1: 0,
            };
            set_pso(enc, &self.psos.router_topk);
            set_buf(enc, &self.sc.router_logits, 0);
            set_buf(enc, &l.router_bias, 1);
            set_buf(enc, &self.sc.exp_counts, 2);
            set_buf(enc, &self.sc.exp_tok, 3);
            set_buf(enc, &self.sc.exp_slot, 4);
            set_buf(enc, &self.sc.exp_weight, 5);
            set_buf(enc, &self.sc.direct_ids, 6);
            set_buf(enc, &self.sc.direct_weights, 7);
            set_val(enc, &rt_p, 8);
            dispatch(enc, sz(batch_m.div_ceil(4), 1), sz(32, 4));

            let inv_beta = 1.0_f32 / self.cfg.situ_beta.max(1e-6);
            let inv_lb = if self.cfg.situ_linear_beta > 0.0 {
                1.0_f32 / self.cfg.situ_linear_beta
            } else {
                0.0
            };

            if batch_m == 1 {
                let p13 = Ink2SingleMoeW13Params {
                    top_k: top_k as u32,
                    inter: inter as u32,
                    h: h as u32,
                    expert_bits: l.expert_bits,
                    exp_bytes_lo: l.w13_exp_bytes as u32,
                    exp_bytes_hi: (l.w13_exp_bytes >> 32) as u32,
                    exp_groups_lo: l.w13_exp_groups as u32,
                    exp_groups_hi: (l.w13_exp_groups >> 32) as u32,
                    beta: self.cfg.situ_beta,
                    inv_beta,
                    lb: self.cfg.situ_linear_beta,
                    inv_lb,
                };
                set_pso(enc, &self.psos.moe_w13_single);
                set_buf(enc, l.w13_packed.mtl_buf(), 0);
                set_buf(enc, l.w13_scales.mtl_buf(), 1);
                set_buf(enc, &self.sc.direct_ids, 2);
                set_buf(enc, &self.sc.ffn_normed, 3);
                set_buf(enc, &self.sc.moe_mid, 4);
                set_val(enc, &p13, 5);
                dispatch(enc, sz(inter.div_ceil(4), top_k), sz(32, 4));

                let p2 = Ink2SingleMoeW2Params {
                    top_k: top_k as u32,
                    h: h as u32,
                    inter: inter as u32,
                    expert_bits: l.expert_bits,
                    exp_bytes_lo: l.w2_exp_bytes as u32,
                    exp_bytes_hi: (l.w2_exp_bytes >> 32) as u32,
                    exp_groups_lo: l.w2_exp_groups as u32,
                    exp_groups_hi: (l.w2_exp_groups >> 32) as u32,
                };
                set_pso(enc, &self.psos.moe_w2_single);
                set_buf(enc, l.w2_packed.mtl_buf(), 0);
                set_buf(enc, l.w2_scales.mtl_buf(), 1);
                set_buf(enc, &self.sc.direct_ids, 2);
                set_buf(enc, &self.sc.direct_weights, 3);
                set_buf(enc, &self.sc.moe_mid, 4);
                set_buf(enc, &self.sc.moe_out, 5);
                set_val(enc, &p2, 6);
                dispatch(enc, sz(h.div_ceil(4), 1), sz(32, 4));
            } else {
                set_pso(enc, &self.psos.router_pack);
                set_buf(enc, &self.sc.exp_counts, 0);
                set_buf(enc, &self.sc.tile_count, 1);
                set_buf(enc, &self.sc.tiles, 2);
                set_val(enc, &rt_p, 3);
                dispatch(enc, sz(1, 1), sz(256, 1));

                let max_tiles = (batch_m * top_k)
                    .min((batch_m * top_k) / MOE_WORK_TILE_M + n_exp)
                    .max(1);
                let gw13 = Ink2PMoeGroupedW13Params {
                    inter: inter as u32,
                    h: h as u32,
                    top_k: top_k as u32,
                    max_batch: self.sc.max_m as u32,
                    expert_bits: l.expert_bits,
                    exp_bytes_lo: l.w13_exp_bytes as u32,
                    exp_bytes_hi: (l.w13_exp_bytes >> 32) as u32,
                    exp_groups_lo: l.w13_exp_groups as u32,
                    exp_groups_hi: (l.w13_exp_groups >> 32) as u32,
                    beta: self.cfg.situ_beta,
                    inv_beta,
                    lb: self.cfg.situ_linear_beta,
                    inv_lb,
                };
                set_pso(enc, &self.psos.moe_w13_grouped);
                set_buf(enc, l.w13_packed.mtl_buf(), 0);
                set_buf(enc, l.w13_scales.mtl_buf(), 1);
                set_buf(enc, &self.sc.tile_count, 2);
                set_buf(enc, &self.sc.tiles, 3);
                set_buf(enc, &self.sc.exp_tok, 4);
                set_buf(enc, &self.sc.exp_slot, 5);
                set_buf(enc, &self.sc.ffn_normed, 6);
                set_buf(enc, &self.sc.moe_mid, 7);
                set_val(enc, &gw13, 8);
                dispatch(enc, sz(inter.div_ceil(32), max_tiles), sz(128, 1));

                let gw2 = Ink2PMoeGroupedW2Params {
                    h: h as u32,
                    inter: inter as u32,
                    top_k: top_k as u32,
                    max_batch: self.sc.max_m as u32,
                    expert_bits: l.expert_bits,
                    exp_bytes_lo: l.w2_exp_bytes as u32,
                    exp_bytes_hi: (l.w2_exp_bytes >> 32) as u32,
                    exp_groups_lo: l.w2_exp_groups as u32,
                    exp_groups_hi: (l.w2_exp_groups >> 32) as u32,
                    _pad0: 0,
                };
                set_pso(enc, &self.psos.moe_w2_grouped);
                set_buf(enc, l.w2_packed.mtl_buf(), 0);
                set_buf(enc, l.w2_scales.mtl_buf(), 1);
                set_buf(enc, &self.sc.tile_count, 2);
                set_buf(enc, &self.sc.tiles, 3);
                set_buf(enc, &self.sc.exp_tok, 4);
                set_buf(enc, &self.sc.exp_slot, 5);
                set_buf(enc, &self.sc.exp_weight, 6);
                set_buf(enc, &self.sc.moe_mid, 7);
                set_buf(enc, &self.sc.moe_slot_out, 8);
                set_val(enc, &gw2, 9);
                dispatch(enc, sz(h.div_ceil(32), max_tiles), sz(128, 1));

                let red_p = Ink2PMoeReduceParams {
                    h: h as u32,
                    top_k: top_k as u32,
                    batch_m: batch_m as u32,
                    _pad0: 0,
                };
                set_pso(enc, &self.psos.moe_reduce);
                set_buf(enc, &self.sc.moe_slot_out, 0);
                set_buf(enc, &self.sc.moe_out, 1);
                set_val(enc, &red_p, 2);
                dispatch(enc, sz(h.div_ceil(256), batch_m), sz(256, 1));
            }
        }
    }

    /// Executes Prelude (`0..loop_start`) + Loop Pass 1 (`loop_start..loop_end`) for `batch_m`
    /// tokens (`norm_emb_batch` has length `batch_m * hidden_size`) in ONE single
    /// `MTLCommandBuffer`, returning `loop1_hidden` (`batch_m * hidden_size` FP32 values).
    pub fn run_chunk_pass0(
        &mut self,
        start_pos: usize,
        norm_emb_batch: &[f32],
        batch_m: usize,
        loop1_only: bool,
    ) -> CoreResult<Vec<f32>> {
        let h = self.cfg.hidden_size;
        if batch_m == 0 || batch_m > self.sc.max_m || norm_emb_batch.len() != batch_m * h {
            return Err(CoreError::InvalidLayout(
                "MetalInk2BatchedCausalGraph::run_chunk_pass0 invalid batch_m or embedding len",
            ));
        }
        if start_pos + batch_m > self.cfg.context_limit {
            return Err(CoreError::ResourceExhausted(
                "Inkling2 Metal batched prefill exceeded context_limit",
            ));
        }
        let n_phys = self.layers.len();
        let start = self.cfg.loop_start.min(n_phys);
        let end = self.cfg.loop_end.min(n_phys);
        let check_end = if loop1_only { end } else { self.slots.len() };
        for s in self.slots.iter_mut().take(check_end) {
            let needed = if s.is_swa {
                s.cached_len + batch_m + 2
            } else {
                s.cached_len + batch_m
            };
            s.ensure_capacity(&self.device, needed, self.cfg.context_limit)?;
        }

        let floor = self.cfg.log_scale_floor.max(1) as f32;
        let alpha = self.cfg.log_scale_alpha;
        unsafe {
            core::ptr::copy_nonoverlapping(
                norm_emb_batch.as_ptr(),
                self.sc.cur.contents().as_ptr().cast::<f32>(),
                norm_emb_batch.len(),
            );
            let tau_dst = self.sc.tau.contents().as_ptr().cast::<f32>();
            for m in 0..batch_m {
                let pos = start_pos + m;
                let t = 1.0_f32 + alpha * (((pos + 1) as f32) / floor).max(1.0_f32).ln();
                *tau_dst.add(m) = t;
            }
        }

        let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "MetalInk2BatchedCausalGraph::run_chunk_pass0",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        let mut n_blocks = 0_usize;
        let prelude_blocks_len;
        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

            for ip in 0..start {
                self.encode_layer(&enc, ip, ip, start_pos, batch_m, &mut n_blocks, None);
            }
            prelude_blocks_len = n_blocks;
            if !loop1_only && self.cfg.num_passes > 1 {
                self.encode_copy(&enc, &self.sc.cur, h, 0, &self.sc.prelude, h, 0, h, batch_m);
                if prelude_blocks_len > 0 {
                    let bstride = self.sc.max_blocks * h;
                    self.encode_copy(
                        &enc,
                        &self.sc.blocks_norm,
                        bstride,
                        0,
                        &self.sc.prelude_blocks,
                        bstride,
                        0,
                        prelude_blocks_len * h,
                        batch_m,
                    );
                }
            }
            for ip in start..end {
                self.encode_layer(&enc, ip, ip, start_pos, batch_m, &mut n_blocks, None);
            }
            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;

        for s in self.slots.iter_mut().take(end) {
            s.cached_len = if s.is_swa {
                (s.cached_len + batch_m).min(s.window_size)
            } else {
                s.cached_len + batch_m
            };
        }
        self.saved_prelude_blocks = prelude_blocks_len;
        self.saved_n_blocks = n_blocks;

        let mut loop1_out = vec![0.0_f32; batch_m * h];
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.sc.cur.contents().as_ptr().cast::<f32>(),
                loop1_out.as_mut_ptr(),
                batch_m * h,
            );
        }
        Ok(loop1_out)
    }

    /// Executes remaining loop passes (`1..num_passes`) + optional gated writeback delta +
    /// Postlude (`loop_end..num_hidden_layers`) + optional last-token Epilogue (`lm_head`)
    /// in ONE single `MTLCommandBuffer`.
    pub fn run_chunk_remaining_passes(
        &mut self,
        start_pos: usize,
        batch_m: usize,
        writeback_site: Option<(usize, usize)>,
        writeback_deltas: Option<&[f32]>,
        compute_last_logits: bool,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let h = self.cfg.hidden_size;
        if batch_m == 0 || batch_m > self.sc.max_m {
            return Err(CoreError::InvalidLayout(
                "MetalInk2BatchedCausalGraph::run_chunk_remaining_passes invalid batch_m",
            ));
        }
        if let Some(wb) = writeback_deltas {
            if wb.len() != batch_m * h {
                return Err(CoreError::InvalidLayout(
                    "MetalInk2BatchedCausalGraph writeback_deltas shape mismatch",
                ));
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    wb.as_ptr(),
                    self.sc.wb_delta.contents().as_ptr().cast::<f32>(),
                    wb.len(),
                );
            }
        }

        let n_phys = self.layers.len();
        let start = self.cfg.loop_start.min(n_phys);
        let end = self.cfg.loop_end.min(n_phys);
        let core_len = end.saturating_sub(start);
        let passes = self.cfg.num_passes.max(1);
        let prelude_blocks_len = self.saved_prelude_blocks;
        let mut n_blocks = self.saved_n_blocks;
        let bstride = self.sc.max_blocks * h;

        let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "MetalInk2BatchedCausalGraph::run_chunk_remaining_passes",
                "failed allocating MTLCommandBuffer",
            )
        })?;

        unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];

            for pass_0based in 1..passes {
                let pass_1based = pass_0based + 1;
                let split_at = (prelude_blocks_len + 1).min(n_blocks);
                let n_bank = n_blocks.saturating_sub(split_at);
                self.encode_copy(
                    &enc,
                    &self.sc.cur,
                    h,
                    0,
                    &self.sc.bank_out,
                    h,
                    0,
                    h,
                    batch_m,
                );
                if n_bank > 0 {
                    self.encode_copy(
                        &enc,
                        &self.sc.blocks_norm,
                        bstride,
                        split_at * h,
                        &self.sc.bank_norm,
                        bstride,
                        0,
                        n_bank * h,
                        batch_m,
                    );
                }
                self.encode_copy(&enc, &self.sc.prelude, h, 0, &self.sc.cur, h, 0, h, batch_m);
                if prelude_blocks_len > 0 {
                    self.encode_copy(
                        &enc,
                        &self.sc.prelude_blocks,
                        bstride,
                        0,
                        &self.sc.blocks_norm,
                        bstride,
                        0,
                        prelude_blocks_len * h,
                        batch_m,
                    );
                }
                n_blocks = prelude_blocks_len;

                for ip in start..end {
                    let slot_idx = n_phys + (pass_0based - 1) * core_len + (ip - start);
                    let core_idx = ip - start;
                    self.encode_layer(
                        &enc,
                        ip,
                        slot_idx,
                        start_pos,
                        batch_m,
                        &mut n_blocks,
                        Some((core_idx, n_bank)),
                    );
                    if writeback_deltas.is_some() && writeback_site == Some((ip, pass_1based)) {
                        let add_p = Ink2PStridedOpParams {
                            count: h as u32,
                            batch_m: batch_m as u32,
                            src_stride: h as u32,
                            src_off: 0,
                            dst_stride: h as u32,
                            dst_off: 0,
                            _pad0: 0,
                            _pad1: 0,
                        };
                        set_pso(&enc, &self.psos.add_inplace);
                        set_buf(&enc, &self.sc.wb_delta, 0);
                        set_buf(&enc, &self.sc.cur, 1);
                        set_val(&enc, &add_p, 2);
                        dispatch(&enc, sz(h.div_ceil(256), batch_m), sz(256, 1));
                    }
                }
            }

            for ip in end..n_phys {
                self.encode_layer(&enc, ip, ip, start_pos, batch_m, &mut n_blocks, None);
            }

            if compute_last_logits {
                let last_m = batch_m - 1;
                self.encode_copy(
                    &enc,
                    &self.sc.cur,
                    h,
                    last_m * h,
                    &self.sc.last_cur,
                    h,
                    0,
                    h,
                    1,
                );
                if n_blocks > 0 {
                    self.encode_copy(
                        &enc,
                        &self.sc.blocks_norm,
                        bstride,
                        last_m * bstride,
                        &self.sc.last_blocks,
                        bstride,
                        0,
                        n_blocks * h,
                        1,
                    );
                }
                self.encode_mix_depth(
                    &enc,
                    &self.sc.last_blocks,
                    n_blocks,
                    &self.sc.last_cur,
                    &self.output_res_query,
                    1,
                    &self.sc.last_mixed,
                    h,
                    false,
                    1,
                );
                self.encode_rmsnorm(
                    &enc,
                    &self.sc.last_mixed,
                    h,
                    0,
                    Some(&self.final_norm),
                    &self.sc.last_final,
                    h,
                    0,
                    h,
                    1,
                    self.cfg.rms_norm_eps,
                );
                self.encode_bf16_mm(
                    &enc,
                    self.lm_head.mtl_buf(),
                    &self.sc.last_final,
                    h,
                    0,
                    &self.sc.last_logits,
                    self.cfg.vocab_size,
                    0,
                    self.cfg.vocab_size,
                    h,
                    1,
                );
            }

            let _: () = msg_send![&*enc, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf)?;

        for s in self.slots.iter_mut().skip(end).take(n_phys - end) {
            s.cached_len = if s.is_swa {
                (s.cached_len + batch_m).min(s.window_size)
            } else {
                s.cached_len + batch_m
            };
        }
        for s in self.slots.iter_mut().skip(n_phys) {
            s.cached_len = if s.is_swa {
                (s.cached_len + batch_m).min(s.window_size)
            } else {
                s.cached_len + batch_m
            };
        }

        if !compute_last_logits {
            return Ok((Vec::new(), Vec::new()));
        }
        let vocab = self.cfg.vocab_size;
        let mut final_h = vec![0.0_f32; h];
        let mut logits = vec![0.0_f32; vocab];
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.sc.last_final.contents().as_ptr().cast::<f32>(),
                final_h.as_mut_ptr(),
                h,
            );
            core::ptr::copy_nonoverlapping(
                self.sc.last_logits.contents().as_ptr().cast::<f32>(),
                logits.as_mut_ptr(),
                vocab,
            );
        }
        if self.cfg.final_logit_softcapping > 0.0_f32 {
            let cap = self.cfg.final_logit_softcapping;
            let inv_cap = 1.0_f32 / cap;
            for v in &mut logits {
                *v = cap * (*v * inv_cap).tanh();
            }
        }
        let unpadded = self.cfg.unpadded_vocab_size.min(vocab);
        if unpadded < logits.len() {
            for v in &mut logits[unpadded..] {
                *v = f32::NEG_INFINITY;
            }
        }
        Ok((final_h, logits))
    }
}
