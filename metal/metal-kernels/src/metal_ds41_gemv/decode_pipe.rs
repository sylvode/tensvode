#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::MutexGuard;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::super::{
    Ds41PipeLayerAttnArgs, Ds41ResidentExpertRef, Ds41ResidentLinearRef,
};
use crate::metal_gpu_exec::imp::{
    MtlSize, check_command_buffer_status,
};

use super::metal_runtime::*;

/// Pipelined zero-sync Apple Metal decode executor: keeps 4-stream `h4` and `pre_mix` resident
/// on GPU across layers, overlapping Layer `L`'s `MoE + HC_post` with Layer `L+1`'s
/// `HC_attn -> QKV -> RoPE -> SparseAttn64H -> wo_ab -> HC_post -> HC_ffn -> Gate+TopK` inside
/// ONE single `MTLCommandBuffer` (1 GPU sync per layer instead of 4, and 0 syncs for `lm_head`).
pub struct Ds41MetalDecodePipe {
    rt: &'static Ds41MetalRuntime,
    sc: MutexGuard<'static, Ds41MetalScratch>,
    active_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    active_enc: Option<Retained<AnyObject>>,
    h4_flip: bool,
    dim: usize,
    inter_stride: usize,
    max_comp_idxs: usize,
}

impl Drop for Ds41MetalDecodePipe {
    fn drop(&mut self) {
        if let Some(enc) = self.active_enc.take() {
            unsafe {
                let _: () = msg_send![&*enc, endEncoding];
            }
        }
        self.active_cmd = None;
    }
}

impl Ds41MetalDecodePipe {
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        h4_init: &[f32],
        pre_mix_init: &[f32; 4],
        dim: usize,
        max_q_out: usize,
        max_o_flat: usize,
        max_mid: usize,
        max_inter: usize,
        max_routed_plus_shared: usize,
        max_experts: usize,
        max_comp_idxs: usize,
        max_vocab: usize,
    ) -> CoreResult<Self> {
        let rt = ds41_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "Ds41MetalDecodePipe::begin",
                "Metal scratch mutex poisoned",
            )
        })?;
        let flat_len = dim * 4;
        let inter_stride = max_inter.next_multiple_of(64) * 4;
        let max_y = dim.max(max_vocab).max(max_o_flat).max(max_q_out);

        ScratchSlot::ensure(&mut sc.x, &rt.device, dim.max(max_o_flat) * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, dim.max(max_o_flat) * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, max_y * 4)?;
        ScratchSlot::ensure(&mut sc.y2, &rt.device, dim.max(max_q_out) * 4)?;
        ScratchSlot::ensure(&mut sc.mid, &rt.device, max_mid.max(dim) * 4)?;
        ScratchSlot::ensure(&mut sc.mid_q, &rt.device, max_mid.max(dim) * 4)?;
        ScratchSlot::ensure(&mut sc.q_out, &rt.device, max_q_out * 4)?;
        ScratchSlot::ensure(
            &mut sc.moe_gate,
            &rt.device,
            max_routed_plus_shared * inter_stride,
        )?;
        ScratchSlot::ensure(
            &mut sc.moe_up,
            &rt.device,
            max_routed_plus_shared * inter_stride,
        )?;
        ScratchSlot::ensure(
            &mut sc.moe_act,
            &rt.device,
            max_routed_plus_shared * inter_stride,
        )?;
        ScratchSlot::ensure(
            &mut sc.moe_outs,
            &rt.device,
            max_routed_plus_shared * dim * 4,
        )?;

        ScratchSlot::ensure(&mut sc.pipe_h4_a, &rt.device, flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_h4_b, &rt.device, flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_m, &rt.device, 32 * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_attn_coeffs, &rt.device, 32 * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_ffn_coeffs, &rt.device, 32 * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_sincos, &rt.device, 256 * 8)?;
        ScratchSlot::ensure(
            &mut sc.pipe_comp_idxs,
            &rt.device,
            max_comp_idxs.max(16) * 4,
        )?;
        ScratchSlot::ensure(&mut sc.pipe_o_flat, &rt.device, max_o_flat * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_o_flat_q, &rt.device, max_o_flat * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_gate_raw, &rt.device, max_experts.max(16) * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_route_ids, &rt.device, 32 * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_route_w, &rt.device, 32 * 4)?;
        ScratchSlot::ensure(&mut sc.pipe_dummy, &rt.device, 64)?;

        let h4_a = &*sc
            .pipe_h4_a
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
            .buf;
        let ffn_c = &*sc
            .pipe_ffn_coeffs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
            .buf;
        unsafe {
            write_f32_to_buf(h4_a, h4_init);
            write_f32_to_buf(ffn_c, pre_mix_init);
        }

        Ok(Self {
            rt,
            sc,
            active_cmd: None,
            active_enc: None,
            h4_flip: false,
            dim,
            inter_stride,
            max_comp_idxs: max_comp_idxs.max(16),
        })
    }

    fn ensure_open_encoder(&mut self) -> CoreResult<()> {
        if self.active_enc.is_some() {
            return Ok(());
        }
        let cmd_buf = self.rt.queue.commandBuffer().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "Ds41MetalDecodePipe",
                "failed allocating MTLCommandBuffer",
            )
        })?;
        let enc: Retained<AnyObject> = unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
            msg_send![cmd_obj, computeCommandEncoder]
        };
        self.active_cmd = Some(cmd_buf);
        self.active_enc = Some(enc);
        Ok(())
    }

    fn commit_and_wait(&mut self) -> CoreResult<()> {
        if let Some(enc) = self.active_enc.take() {
            unsafe {
                let _: () = msg_send![&*enc, endEncoding];
            }
        }
        if let Some(cmd) = self.active_cmd.take() {
            cmd.commit();
            cmd.waitUntilCompleted();
            check_command_buffer_status(&cmd)?;
        }
        Ok(())
    }

    /// Encodes a full layer from `HC_attn` through `Gate + Top-K` onto the current open
    /// command buffer (overlapping the previous layer's `MoE + HC_post`), commits ONCE, and
    /// returns `(expert_ids, route_weights)`.
    pub fn run_layer_attn_through_gate(
        &mut self,
        args: &Ds41PipeLayerAttnArgs<'_>,
    ) -> CoreResult<(Vec<usize>, Vec<f32>)> {
        let dim = self.dim;
        let flat_len = dim * 4;
        let q_rank = args.wq_a.rows();
        let o_mid_len = args.o_groups * args.o_rank;
        let o_flat_len = args.n_heads * args.head_dim;
        if args.comp_idxs.len() > self.max_comp_idxs {
            self.commit_and_wait()?;
            ScratchSlot::ensure(
                &mut self.sc.pipe_comp_idxs,
                &self.rt.device,
                args.comp_idxs.len() * 4,
            )?;
            self.max_comp_idxs = args.comp_idxs.len();
        }

        // Write `sincos` & `comp_idxs` before encoding (idle while previous layer's MoE runs).
        {
            let sc_buf = &*self
                .sc
                .pipe_sincos
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_sincos"))?
                .buf;
            if !args.rope_sincos.is_empty() {
                unsafe {
                    let dst = sc_buf.contents().as_ptr().cast::<f32>();
                    for (i, &(s, c)) in args.rope_sincos.iter().enumerate() {
                        *dst.add(i * 2) = s;
                        *dst.add(i * 2 + 1) = c;
                    }
                }
            }
            if !args.comp_idxs.is_empty() {
                let ci_buf = &*self
                    .sc
                    .pipe_comp_idxs
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("pipe_comp_idxs"))?
                    .buf;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        args.comp_idxs.as_ptr(),
                        ci_buf.contents().as_ptr().cast::<i32>(),
                        args.comp_idxs.len(),
                    );
                }
            }
        }

        self.ensure_open_encoder()?;
        let rt = self.rt;
        let h4_a = &*self
            .sc
            .pipe_h4_a
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
            .buf;
        let h4_b = &*self
            .sc
            .pipe_h4_b
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
            .buf;
        let (h4_cur, h4_next) = if self.h4_flip {
            (h4_b, h4_a)
        } else {
            (h4_a, h4_b)
        };
        let m_buf = &*self
            .sc
            .pipe_m
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_m"))?
            .buf;
        let attn_c = &*self
            .sc
            .pipe_attn_coeffs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_attn_coeffs"))?
            .buf;
        let ffn_c = &*self
            .sc
            .pipe_ffn_coeffs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
            .buf;
        let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*self
            .sc
            .x_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("x_q"))?
            .buf;
        let qr_raw_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let kv_raw_buf = &*self
            .sc
            .y2
            .as_ref()
            .ok_or(CoreError::InvalidLayout("y2"))?
            .buf;
        let mid_buf = &*self
            .sc
            .mid
            .as_ref()
            .ok_or(CoreError::InvalidLayout("mid"))?
            .buf;
        let mid_q_buf = &*self
            .sc
            .mid_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("mid_q"))?
            .buf;
        let q_out_buf = &*self
            .sc
            .q_out
            .as_ref()
            .ok_or(CoreError::InvalidLayout("q_out"))?
            .buf;
        let sincos_buf = &*self
            .sc
            .pipe_sincos
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_sincos"))?
            .buf;
        let comp_idxs_buf = &*self
            .sc
            .pipe_comp_idxs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_comp_idxs"))?
            .buf;
        let o_flat_buf = &*self
            .sc
            .pipe_o_flat
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_o_flat"))?
            .buf;
        let o_flat_q_buf = &*self
            .sc
            .pipe_o_flat_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_o_flat_q"))?
            .buf;
        let gate_raw_buf = &*self
            .sc
            .pipe_gate_raw
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_gate_raw"))?
            .buf;
        let route_ids_buf = &*self
            .sc
            .pipe_route_ids
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_route_ids"))?
            .buf;
        let route_w_buf = &*self
            .sc
            .pipe_route_w
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_route_w"))?
            .buf;
        let dummy_buf = &*self
            .sc
            .pipe_dummy
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_dummy"))?
            .buf;
        let enc: &AnyObject = self
            .active_enc
            .as_deref()
            .ok_or(CoreError::InvalidLayout("active_enc"))?;

        unsafe {
            let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
            let h4_next_obj: &AnyObject = &*(core::ptr::from_ref(h4_next).cast::<AnyObject>());
            let m_obj: &AnyObject = &*(core::ptr::from_ref(m_buf).cast::<AnyObject>());
            let attn_c_obj: &AnyObject = &*(core::ptr::from_ref(attn_c).cast::<AnyObject>());
            let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
            let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());

            // 1. Attention HC coeffs (`dot24 + rms` -> `sinkhorn` -> `attn_c`) + collapse & attn_norm (`ffn_c[0..4]` -> `x_buf`).
            let hc_dot_p = Ds41HcDotParams {
                flat_len: flat_len as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let pso_hc_dot: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_dot).cast::<AnyObject>());
            let fn_attn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.hc_attn_fn_w.mtl_buf()).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
            let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: fn_attn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcDotParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 25, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            let sk_attn_p = Ds41HcSinkhornParams {
                base: args.hc_attn_base,
                scale: args.hc_attn_scale,
                _pad: 0.0,
            };
            let pso_sk: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_sinkhorn).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_sk];
            let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&sk_attn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcSinkhornParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            let pre_attn_p = Ds41HcPreNormParams {
                dim: dim as u32,
                eps: args.rms_eps as f32,
                pre_offset: 0,
                _pad: 0,
            };
            let pso_pre: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
            let anorm_obj: &AnyObject =
                &*(core::ptr::from_ref(args.attn_norm.mtl_buf()).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_pre];
            let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: anorm_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&pre_attn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcPreNormParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 2. QKV projections (`wq_a`, `wkv`, `q_norm`, `wq_b`).
            if args.wq_a.needs_fp8_act_quant() || args.wkv.needs_fp8_act_quant() {
                encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
            }
            let x_a = if args.wq_a.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            let x_kv = if args.wkv.needs_fp8_act_quant() {
                x_q_buf
            } else {
                x_buf
            };
            encode_linear_dispatch(enc, rt, args.wq_a, x_a, 0, qr_raw_buf, 0, true);
            encode_linear_dispatch(enc, rt, args.wkv, x_kv, 0, kv_raw_buf, 0, true);

            let pso_rms: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
            let qr_raw_obj: &AnyObject =
                &*(core::ptr::from_ref(qr_raw_buf).cast::<AnyObject>());
            let qn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.q_norm.mtl_buf()).cast::<AnyObject>());
            let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());
            let rms_q_p = Ds41RmsNormParams {
                len: q_rank as u32,
                eps: args.rms_eps as f32,
                _pad0: 0,
                _pad1: 0,
            };
            let _: () = msg_send![enc, setComputePipelineState: pso_rms];
            let _: () = msg_send![enc, setBuffer: qr_raw_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: qn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&rms_q_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41RmsNormParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            let x_b = if args.wq_b.needs_fp8_act_quant() {
                encode_act_quant_dispatch(enc, rt, mid_buf, 0, mid_q_buf, 0, q_rank);
                mid_q_buf
            } else {
                mid_buf
            };
            encode_linear_dispatch(enc, rt, args.wq_b, x_b, 0, q_out_buf, 0, true);

            // 3. RoPE on `q_out` + `kv_norm -> RoPE -> act_quant -> window_kv[slot]`.
            let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
            let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
            let rope_p = Ds41RopeHeadsParams {
                n_heads: args.n_heads as u32,
                head_dim: args.head_dim as u32,
                half_rd: args.rope_sincos.len() as u32,
                inverse: 0,
            };
            let pso_rope: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_rope_heads).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_rope];
            let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&rope_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41RopeHeadsParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: args.n_heads, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            let kv_raw_obj: &AnyObject =
                &*(core::ptr::from_ref(kv_raw_buf).cast::<AnyObject>());
            let kvn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.kv_norm.mtl_buf()).cast::<AnyObject>());
            let wkv_obj: &AnyObject =
                &*(core::ptr::from_ref(args.window_kv.mtl_buf()).cast::<AnyObject>());
            let kvw_p = Ds41KvWriteParams {
                head_dim: args.head_dim as u32,
                half_rd: args.rope_sincos.len() as u32,
                slot_idx: args.window_slot as u32,
                eps: args.rms_eps as f32,
            };
            let pso_kvw: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_kv_write).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_kvw];
            let _: () = msg_send![enc, setBuffer: kv_raw_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: kvn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&kvw_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41KvWriteParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 4. 64-head online-softmax sparse attention directly over GPU `window_kv` + packed 1M FP4 KV!
            let cp_obj: &AnyObject = match args.comp_packed {
                Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
            };
            let cs_obj: &AnyObject = match args.comp_scales {
                Some(b) => &*(core::ptr::from_ref(b.mtl_buf()).cast::<AnyObject>()),
                None => &*(core::ptr::from_ref(dummy_buf).cast::<AnyObject>()),
            };
            let ci_obj: &AnyObject = &*(core::ptr::from_ref(comp_idxs_buf).cast::<AnyObject>());
            let sink_obj: &AnyObject =
                &*(core::ptr::from_ref(args.attn_sink.mtl_buf()).cast::<AnyObject>());
            let oflat_obj: &AnyObject = &*(core::ptr::from_ref(o_flat_buf).cast::<AnyObject>());
            let sa_p = Ds41SparseAttnParams {
                n_heads: args.n_heads as u32,
                head_dim: args.head_dim as u32,
                win_valid: args.win_valid as u32,
                n_comp: args.comp_idxs.len() as u32,
                comp_offset: args.comp_offset,
                comp_len: args.comp_len as u32,
                half_rd: args.rope_sincos.len() as u32,
                scale: (args.head_dim as f32).sqrt().recip(),
            };
            let pso_sa: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_sa];
            let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: cp_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: cs_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![enc, setBuffer: ci_obj, offset: 0usize, atIndex: 4usize];
            let _: () = msg_send![enc, setBuffer: sink_obj, offset: 0usize, atIndex: 5usize];
            let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 6usize];
            let _: () = msg_send![enc, setBuffer: oflat_obj, offset: 0usize, atIndex: 7usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41SparseAttnParams>(),
                atIndex: 8usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: args.n_heads, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            // 5. `act_quant(o_flat) -> wo_a -> [act_quant] -> wo_b -> y_buf`.
            encode_act_quant_dispatch(enc, rt, o_flat_buf, 0, o_flat_q_buf, 0, o_flat_len);
            let oflat_q_obj: &AnyObject =
                &*(core::ptr::from_ref(o_flat_q_buf).cast::<AnyObject>());
            let grid_a = MtlSize {
                width: o_mid_len.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg_a = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            match args.wo_a {
                Ds41ResidentLinearRef::Fp8Block32 {
                    weights, scales, ..
                } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>());
                    let s_obj: &AnyObject =
                        &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>());
                    let p = Ds41WoAFp8Params {
                        o_groups: args.o_groups as u32,
                        o_rank: args.o_rank as u32,
                        group_in: args.group_in as u32,
                        scale_cols: args.group_in.div_ceil(32) as u32,
                    };
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: oflat_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () =
                        msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoAFp8Params>(),
                        atIndex: 4usize
                    ];
                    let _: () = msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Bf16 { data, .. } => {
                    let pso_obj: &AnyObject =
                        &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16).cast::<AnyObject>());
                    let w_obj: &AnyObject =
                        &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>());
                    let p = Ds41WoABf16Params {
                        o_groups: args.o_groups as u32,
                        o_rank: args.o_rank as u32,
                        group_in: args.group_in as u32,
                        _pad: 0,
                    };
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: oflat_q_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoABf16Params>(),
                        atIndex: 3usize
                    ];
                    let _: () = msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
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
                    let quads = args.group_in / 4;
                    let p = Ds41WoAIh4Params {
                        o_groups: args.o_groups as u32,
                        o_rank: args.o_rank as u32,
                        group_in: args.group_in as u32,
                        group_size: group_size as u32,
                        bits_per_4: u32::from(bits_per_4),
                        words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                        groups_per_row: args.group_in.div_ceil(group_size.max(4)) as u32,
                        _pad: 0,
                    };
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: oflat_q_obj, offset: 0usize, atIndex: 2usize];
                    let _: () =
                        msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&p).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41WoAIh4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () = msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
                }
                Ds41ResidentLinearRef::Mxfp4 { .. } => {
                    return Err(CoreError::quant(
                        QuantErrorCode::UnknownFormat,
                        "Ds41MetalDecodePipe",
                        "MXFP4 wo_a unsupported",
                    ));
                }
            }
            let active_mid = if args.wo_b.needs_fp8_act_quant() {
                encode_act_quant_dispatch(enc, rt, mid_buf, 0, mid_q_buf, 0, o_mid_len);
                mid_q_buf
            } else {
                mid_buf
            };
            encode_linear_dispatch(enc, rt, args.wo_b, active_mid, 0, qr_raw_buf, 0, true);

            // 6. `hc_post_comb_bf16(h4_cur, attn_out=qr_raw_buf, attn_c -> h4_next)`.
            let hc_post_p = Ds41HcPostParams {
                dim: dim as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let pso_post: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_post];
            let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: qr_raw_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcPostParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 7. FFN HC coeffs (`h4_next` -> `ffn_c`) + collapse (`attn_c[0..4]`) & `ffn_norm` -> `x_buf`.
            let fn_ffn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.hc_ffn_fn_w.mtl_buf()).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: fn_ffn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcDotParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 25, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            let sk_ffn_p = Ds41HcSinkhornParams {
                base: args.hc_ffn_base,
                scale: args.hc_ffn_scale,
                _pad: 0.0,
            };
            let _: () = msg_send![enc, setComputePipelineState: pso_sk];
            let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&sk_ffn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcSinkhornParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            let fnorm_obj: &AnyObject =
                &*(core::ptr::from_ref(args.ffn_norm.mtl_buf()).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_pre];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: fnorm_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&pre_attn_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcPreNormParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 8. Router gate GEMV + Top-K selection (`out_ids`, `out_weights`).
            let x_g = if args.gate_weight.needs_fp8_act_quant() {
                encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
                x_q_buf
            } else {
                x_buf
            };
            encode_linear_dispatch(enc, rt, args.gate_weight, x_g, 0, gate_raw_buf, 0, false);

            let gate_raw_obj: &AnyObject =
                &*(core::ptr::from_ref(gate_raw_buf).cast::<AnyObject>());
            let gbias_obj: &AnyObject =
                &*(core::ptr::from_ref(args.gate_bias.mtl_buf()).cast::<AnyObject>());
            let rids_obj: &AnyObject =
                &*(core::ptr::from_ref(route_ids_buf).cast::<AnyObject>());
            let rw_obj: &AnyObject = &*(core::ptr::from_ref(route_w_buf).cast::<AnyObject>());
            let gt_p = Ds41GateTopkParams {
                n_experts: args.n_experts as u32,
                top_k: args.top_k as u32,
                inv_temp: args.gate_inv_temp,
                routed_scaling: args.routed_scaling,
                scoring_mode: args.scoring_mode,
                norm_topk_prob: u32::from(args.norm_topk_prob),
                _pad0: 0,
                _pad1: 0,
            };
            let pso_gt: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_gate_topk).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_gt];
            let _: () =
                msg_send![enc, setBuffer: gate_raw_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: gbias_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: rids_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: rw_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&gt_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41GateTopkParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];
        }

        // Flip ping-pong: `h4_next` is now the active post-attention `h4`!
        self.h4_flip = !self.h4_flip;
        // Single sync per layer: commits previous layer's MoE + this layer's Attn..Gate!
        self.commit_and_wait()?;

        let k = args.top_k;
        let mut ids = Vec::with_capacity(k);
        let mut ws = Vec::with_capacity(k);
        let rids_buf = &*self
            .sc
            .pipe_route_ids
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_route_ids"))?
            .buf;
        let rw_buf = &*self
            .sc
            .pipe_route_w
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_route_w"))?
            .buf;
        unsafe {
            let id_ptr = rids_buf.contents().as_ptr().cast::<u32>();
            let w_ptr = rw_buf.contents().as_ptr().cast::<f32>();
            for i in 0..k {
                ids.push(*id_ptr.add(i) as usize);
                ws.push(*w_ptr.add(i));
            }
        }
        Ok((ids, ws))
    }

    /// Encodes 3-phase fused MoE (`routed` + `shared`) + `hc_post_comb_bf16` onto a fresh open
    /// command buffer **WITHOUT waiting**, so Layer `L+1`'s attention appends right onto it!
    pub fn encode_layer_moe_and_hc_post(
        &mut self,
        routed: &[Ds41ResidentExpertRef<'_>],
        shared: Ds41ResidentExpertRef<'_>,
        swiglu_limit: f32,
    ) -> CoreResult<()> {
        self.ensure_open_encoder()?;
        let rt = self.rt;
        let dim = self.dim;
        let inter_stride = self.inter_stride;
        let out_stride = dim * 4;
        let n_routed = routed.len();

        let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*self
            .sc
            .x_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("x_q"))?
            .buf;
        let gate_buf = &*self
            .sc
            .moe_gate
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_gate"))?
            .buf;
        let up_buf = &*self
            .sc
            .moe_up
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_up"))?
            .buf;
        let act_buf = &*self
            .sc
            .moe_act
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_act"))?
            .buf;
        let outs_buf = &*self
            .sc
            .moe_outs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("moe_outs"))?
            .buf;
        let moe_y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let ffn_c = &*self
            .sc
            .pipe_ffn_coeffs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
            .buf;
        let h4_a = &*self
            .sc
            .pipe_h4_a
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
            .buf;
        let h4_b = &*self
            .sc
            .pipe_h4_b
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
            .buf;
        let (h4_cur, h4_next) = if self.h4_flip {
            (h4_b, h4_a)
        } else {
            (h4_a, h4_b)
        };
        let enc: &AnyObject = self
            .active_enc
            .as_deref()
            .ok_or(CoreError::InvalidLayout("active_enc"))?;

        unsafe {
            let any_needs_aq = routed
                .iter()
                .chain(core::iter::once(&shared))
                .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
            if any_needs_aq {
                encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
            }

            // Phase 1: ALL `w1` + `w3` GEMVs.
            for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                let inter_off = slot_idx * inter_stride;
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
                encode_linear_dispatch(enc, rt, exp.w1, x1, 0, gate_buf, inter_off, true);
                encode_linear_dispatch(enc, rt, exp.w3, x3, 0, up_buf, inter_off, true);
            }

            // Phase 2: ALL fused `SwiGLU + act_quant`.
            let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
            let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
            let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
            let pso_sg: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_swiglu_aq).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_sg];
            for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                let inter_off = slot_idx * inter_stride;
                let inter_len = exp.w1.rows();
                let sg_p = Ds41SwiGluParams {
                    len: inter_len as u32,
                    limit: swiglu_limit,
                    route_weight: exp.route_weight,
                    do_act_quant: u32::from(exp.w2.needs_fp8_act_quant()),
                };
                let _: () =
                    msg_send![enc, setBuffer: gate_obj, offset: inter_off, atIndex: 0usize];
                let _: () =
                    msg_send![enc, setBuffer: up_obj, offset: inter_off, atIndex: 1usize];
                let _: () =
                    msg_send![enc, setBuffer: act_obj, offset: inter_off, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41SwiGluParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: inter_len.div_ceil(32), height: 1, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];
            }

            // Phase 3: ALL `w2` GEMVs.
            for (slot_idx, exp) in routed.iter().chain(core::iter::once(&shared)).enumerate() {
                let inter_off = slot_idx * inter_stride;
                let out_off = slot_idx * out_stride;
                encode_linear_dispatch(
                    enc, rt, exp.w2, act_buf, inter_off, outs_buf, out_off, true,
                );
            }

            // Phase 4: MoE accumulate -> `moe_y_buf`.
            let pso_acc: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_moe_accum).cast::<AnyObject>());
            let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
            let y_obj: &AnyObject = &*(core::ptr::from_ref(moe_y_buf).cast::<AnyObject>());
            let acc_p = Ds41MoeAccumParams {
                dim: dim as u32,
                n_routed: n_routed as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let _: () = msg_send![enc, setComputePipelineState: pso_acc];
            let _: () = msg_send![enc, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&acc_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41MoeAccumParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // Phase 5: `hc_post_comb_bf16(h4_cur, moe_y_buf, ffn_c -> h4_next)`.
            let hc_post_p = Ds41HcPostParams {
                dim: dim as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let pso_post: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
            let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
            let h4_next_obj: &AnyObject = &*(core::ptr::from_ref(h4_next).cast::<AnyObject>());
            let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_post];
            let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcPostParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];
        }

        self.h4_flip = !self.h4_flip;
        Ok(())
    }

    /// Reads the post-FFN-normed `x_buf` back to host (used only if a routed expert is a
    /// non-GPU `TVRQ` fallback variant).
    pub fn read_normed_x(&mut self) -> CoreResult<Vec<f32>> {
        self.commit_and_wait()?;
        let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        Ok(unsafe { read_f32_from_buf(x_buf, self.dim) })
    }

    /// Commits any pending GPU work and returns the current `(h4_streams, pre_mix)`.
    pub fn sync_read_state(&mut self) -> CoreResult<(Vec<f32>, [f32; 4])> {
        self.commit_and_wait()?;
        let h4_cur = if self.h4_flip {
            &*self
                .sc
                .pipe_h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
                .buf
        } else {
            &*self
                .sc
                .pipe_h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                .buf
        };
        let ffn_c = &*self
            .sc
            .pipe_ffn_coeffs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
            .buf;
        let h4 = unsafe { read_f32_from_buf(h4_cur, self.dim * 4) };
        let mut pre = [0.0_f32; 4];
        unsafe {
            core::ptr::copy_nonoverlapping(
                ffn_c.contents().as_ptr().cast::<f32>(),
                pre.as_mut_ptr(),
                4,
            );
        }
        Ok((h4, pre))
    }

    /// Uploads host `(h4_streams, pre_mix)` back into the GPU pipe after a host-side layer
    /// (e.g. Engram injection or compressor/indexer layer).
    pub fn upload_state(&mut self, h4: &[f32], pre_mix: &[f32; 4]) -> CoreResult<()> {
        self.commit_and_wait()?;
        self.h4_flip = false;
        let h4_a = &*self
            .sc
            .pipe_h4_a
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
            .buf;
        let ffn_c = &*self
            .sc
            .pipe_ffn_coeffs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
            .buf;
        unsafe {
            write_f32_to_buf(h4_a, h4);
            write_f32_to_buf(ffn_c, pre_mix);
        }
        Ok(())
    }

    /// Appends final 4-stream collapse + `final_norm` + `lm_head` directly onto the last
    /// layer's open command buffer (ZERO extra GPU sync!) and returns `[vocab_size]` logits.
    pub fn finish_with_final_norm_and_lm_head(
        mut self,
        final_norm: &Ds41SharedBuffer,
        rms_eps: f64,
        lm_head: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<f32>> {
        let vocab = lm_head.rows();
        self.ensure_open_encoder()?;
        let rt = self.rt;
        let dim = self.dim;
        let h4_cur = if self.h4_flip {
            &*self
                .sc
                .pipe_h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_b"))?
                .buf
        } else {
            &*self
                .sc
                .pipe_h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("pipe_h4_a"))?
                .buf
        };
        let ffn_c = &*self
            .sc
            .pipe_ffn_coeffs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("pipe_ffn_coeffs"))?
            .buf;
        let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*self
            .sc
            .x_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("x_q"))?
            .buf;
        let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let enc: &AnyObject = self
            .active_enc
            .as_deref()
            .ok_or(CoreError::InvalidLayout("active_enc"))?;

        unsafe {
            let pso_pre: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
            let h4_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
            let pre_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
            let fn_obj: &AnyObject =
                &*(core::ptr::from_ref(final_norm.mtl_buf()).cast::<AnyObject>());
            let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());
            let pre_p = Ds41HcPreNormParams {
                dim: dim as u32,
                eps: rms_eps as f32,
                pre_offset: 0,
                _pad: 0,
            };
            let _: () = msg_send![enc, setComputePipelineState: pso_pre];
            let _: () = msg_send![enc, setBuffer: h4_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: pre_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: fn_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41HcPreNormParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            let x_lm = if lm_head.needs_fp8_act_quant() {
                encode_act_quant_dispatch(enc, rt, x_buf, 0, x_q_buf, 0, dim);
                x_q_buf
            } else {
                x_buf
            };
            encode_linear_dispatch(enc, rt, lm_head, x_lm, 0, y_buf, 0, false);
        }

        self.commit_and_wait()?;
        let y_out = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        Ok(unsafe { read_f32_from_buf(y_out, vocab) })
    }
}

