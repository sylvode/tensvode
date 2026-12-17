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
    DS41_VERIFY_MAX_BATCH, Ds41DedupRoutingBatch, Ds41VerifyLayerAttnArgs,
};
use crate::metal_gpu_exec::imp::{
    MtlSize, check_command_buffer_status,
};

use super::encode_kernels::*;
use super::metal_runtime::*;

/// Pipelined batched `M = 1..8` Metal 4 NAX + Expert-Deduplicated verification executor.
pub struct Ds41MetalVerifyPipe {
    pub(super) rt: &'static Ds41VerifyRuntime,
    pub(super) sc: MutexGuard<'static, Ds41VerifyScratch>,
    pub(super) active_cmd: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pub(super) active_enc: Option<Retained<AnyObject>>,
    pub(super) h4_flip: bool,
    pub(super) m_tokens: usize,
    pub(super) dim: usize,
    pub(super) inter_stride: usize,
    pub(super) max_comp_slots: usize,
}

impl Drop for Ds41MetalVerifyPipe {
    fn drop(&mut self) {
        if let Some(enc) = self.active_enc.take() {
            unsafe {
                let _: () = msg_send![&*enc, endEncoding];
            }
        }
        self.active_cmd = None;
    }
}

impl Ds41MetalVerifyPipe {
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        h4_init_flat: &[f32],
        pre_mix_init: &[[f32; 4]],
        m_tokens: usize,
        dim: usize,
        max_q_out: usize,
        max_mid: usize,
        max_inter: usize,
        max_experts: usize,
        max_comp_slots: usize,
        max_vocab: usize,
    ) -> CoreResult<Self> {
        if m_tokens == 0
            || m_tokens > DS41_VERIFY_MAX_BATCH
            || h4_init_flat.len() != m_tokens * 4 * dim
            || pre_mix_init.len() != m_tokens
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41MetalVerifyPipe::begin",
                "verify pipe input shape mismatch",
            ));
        }
        let rt = verify_runtime()?;
        let mut sc = rt.scratch.lock().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "Ds41MetalVerifyPipe::begin",
                "verify scratch mutex poisoned",
            )
        })?;
        let flat_len = dim * 4;
        let inter_stride = max_inter.next_multiple_of(64);
        let max_slots = (m_tokens * 8).max(48) + 1;
        let max_y = dim.max(max_vocab).max(max_q_out);

        ScratchSlot::ensure(&mut sc.h4_a, &rt.device, m_tokens * flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.h4_b, &rt.device, m_tokens * flat_len * 4)?;
        ScratchSlot::ensure(&mut sc.m_buf, &rt.device, m_tokens * 32 * 4)?;
        ScratchSlot::ensure(&mut sc.attn_c, &rt.device, m_tokens * 32 * 4)?;
        ScratchSlot::ensure(&mut sc.ffn_c, &rt.device, m_tokens * 32 * 4)?;
        ScratchSlot::ensure(&mut sc.x, &rt.device, m_tokens * dim.max(max_q_out) * 4)?;
        ScratchSlot::ensure(&mut sc.x_q, &rt.device, m_tokens * dim.max(max_q_out) * 4)?;
        ScratchSlot::ensure(&mut sc.y, &rt.device, m_tokens * max_y * 4)?;
        ScratchSlot::ensure(&mut sc.kv_raw, &rt.device, m_tokens * 512 * 4)?;
        ScratchSlot::ensure(&mut sc.new_kv, &rt.device, m_tokens * 512 * 4)?;
        ScratchSlot::ensure(&mut sc.mid, &rt.device, m_tokens * max_mid.max(dim) * 4)?;
        ScratchSlot::ensure(&mut sc.mid_q, &rt.device, m_tokens * max_mid.max(dim) * 4)?;
        ScratchSlot::ensure(&mut sc.q_out, &rt.device, m_tokens * max_q_out * 4)?;
        ScratchSlot::ensure(&mut sc.o_flat, &rt.device, m_tokens * max_q_out * 4)?;
        ScratchSlot::ensure(&mut sc.o_flat_q, &rt.device, m_tokens * max_q_out * 4)?;
        ScratchSlot::ensure(&mut sc.sincos, &rt.device, m_tokens * 128 * 8)?;
        ScratchSlot::ensure(
            &mut sc.comp_idxs,
            &rt.device,
            m_tokens * max_comp_slots.max(16) * 4,
        )?;
        ScratchSlot::ensure(
            &mut sc.gate_raw,
            &rt.device,
            m_tokens * max_experts.max(16) * 4,
        )?;
        ScratchSlot::ensure(&mut sc.u_count, &rt.device, 16)?;
        ScratchSlot::ensure(&mut sc.u_eid, &rt.device, max_slots * 4)?;
        ScratchSlot::ensure(&mut sc.u_mask, &rt.device, max_slots * 4)?;
        ScratchSlot::ensure(&mut sc.u_weight, &rt.device, max_slots * 8 * 4)?;
        ScratchSlot::ensure(
            &mut sc.moe_gate,
            &rt.device,
            max_slots * 8 * inter_stride * 4,
        )?;
        ScratchSlot::ensure(&mut sc.moe_up, &rt.device, max_slots * 8 * inter_stride * 4)?;
        ScratchSlot::ensure(
            &mut sc.moe_act,
            &rt.device,
            max_slots * 8 * inter_stride * 4,
        )?;
        ScratchSlot::ensure(&mut sc.moe_outs, &rt.device, max_slots * 8 * dim * 4)?;
        ScratchSlot::ensure(&mut sc.dummy, &rt.device, 64)?;

        let h4_a = &*sc
            .h4_a
            .as_ref()
            .ok_or(CoreError::InvalidLayout("h4_a"))?
            .buf;
        let ffn_c = &*sc
            .ffn_c
            .as_ref()
            .ok_or(CoreError::InvalidLayout("ffn_c"))?
            .buf;
        let mut pre_padded = vec![0.0_f32; m_tokens * 32];
        for (m, pm) in pre_mix_init.iter().enumerate() {
            pre_padded[m * 32..m * 32 + 4].copy_from_slice(pm);
        }
        unsafe {
            write_f32(h4_a, h4_init_flat);
            write_f32(ffn_c, &pre_padded);
        }

        Ok(Self {
            rt,
            sc,
            active_cmd: None,
            active_enc: None,
            h4_flip: false,
            m_tokens,
            dim,
            inter_stride,
            max_comp_slots: max_comp_slots.max(16),
        })
    }

    pub(super) fn ensure_open_cmd(&mut self) -> CoreResult<()> {
        if self.active_cmd.is_none() {
            let cmd_buf = self.rt.queue.commandBuffer().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "Ds41MetalVerifyPipe",
                    "failed allocating MTLCommandBuffer",
                )
            })?;
            self.active_cmd = Some(cmd_buf);
        }
        Ok(())
    }

    pub(super) fn ensure_open_encoder(&mut self) -> CoreResult<()> {
        if self.active_enc.is_some() {
            return Ok(());
        }
        self.ensure_open_cmd()?;
        let cmd_buf = self
            .active_cmd
            .as_ref()
            .ok_or(CoreError::InvalidLayout("active_cmd"))?;
        let enc: Retained<AnyObject> = unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&**cmd_buf).cast::<AnyObject>());
            msg_send![cmd_obj, computeCommandEncoder]
        };
        self.active_enc = Some(enc);
        Ok(())
    }

    pub(super) fn open_concurrent_encoder(&mut self) -> CoreResult<Retained<AnyObject>> {
        if let Some(prev) = self.active_enc.take() {
            unsafe {
                let _: () = msg_send![&*prev, endEncoding];
            }
        }
        self.ensure_open_cmd()?;
        let cmd_buf = self
            .active_cmd
            .as_ref()
            .ok_or(CoreError::InvalidLayout("active_cmd"))?;
        let enc: Retained<AnyObject> = unsafe {
            let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&**cmd_buf).cast::<AnyObject>());
            msg_send![cmd_obj, computeCommandEncoderWithDispatchType: 1_usize]
        };
        Ok(enc)
    }

    pub(super) fn commit_and_wait(&mut self) -> CoreResult<()> {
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

    /// Executes one full batched `M`-token layer from `HC_attn` through `Gate + TopK + Dedup`
    /// (overlapping the previous layer's deduplicated MoE), commits ONCE, and returns the
    /// GPU-deduplicated expert routing plan!
    #[allow(clippy::too_many_lines)]
    pub fn run_layer_attn_through_gate_dedup(
        &mut self,
        args: &Ds41VerifyLayerAttnArgs<'_>,
    ) -> CoreResult<Ds41DedupRoutingBatch> {
        let m_tok = self.m_tokens;
        let dim = self.dim;
        let flat_len = dim * 4;
        let q_rank = args.wq_a.rows();
        let o_mid_len = args.o_groups * args.o_rank;
        let o_flat_len = args.n_heads * args.head_dim;
        let full_mask = if m_tok >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tok) - 1
        };

        if args.comp_stride > self.max_comp_slots {
            self.commit_and_wait()?;
            ScratchSlot::ensure(
                &mut self.sc.comp_idxs,
                &self.rt.device,
                m_tok * args.comp_stride * 4,
            )?;
            self.max_comp_slots = args.comp_stride;
        }

        {
            let sc_buf = &*self
                .sc
                .sincos
                .as_ref()
                .ok_or(CoreError::InvalidLayout("sincos"))?
                .buf;
            if !args.rope_sincos_flat.is_empty() {
                unsafe {
                    let dst = sc_buf.contents().as_ptr().cast::<f32>();
                    for (i, &(s, c)) in args.rope_sincos_flat.iter().enumerate() {
                        *dst.add(i * 2) = s;
                        *dst.add(i * 2 + 1) = c;
                    }
                }
            }
            if !args.comp_idxs_flat.is_empty() {
                let ci_buf = &*self
                    .sc
                    .comp_idxs
                    .as_ref()
                    .ok_or(CoreError::InvalidLayout("comp_idxs"))?
                    .buf;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        args.comp_idxs_flat.as_ptr(),
                        ci_buf.contents().as_ptr().cast::<i32>(),
                        args.comp_idxs_flat.len(),
                    );
                }
            }
        }

        self.ensure_open_encoder()?;
        let rt = self.rt;
        let h4_a = &*self
            .sc
            .h4_a
            .as_ref()
            .ok_or(CoreError::InvalidLayout("h4_a"))?
            .buf;
        let h4_b = &*self
            .sc
            .h4_b
            .as_ref()
            .ok_or(CoreError::InvalidLayout("h4_b"))?
            .buf;
        let (h4_cur, h4_next) = if self.h4_flip {
            (h4_b, h4_a)
        } else {
            (h4_a, h4_b)
        };
        let m_buf = &*self
            .sc
            .m_buf
            .as_ref()
            .ok_or(CoreError::InvalidLayout("m_buf"))?
            .buf;
        let attn_c = &*self
            .sc
            .attn_c
            .as_ref()
            .ok_or(CoreError::InvalidLayout("attn_c"))?
            .buf;
        let ffn_c = &*self
            .sc
            .ffn_c
            .as_ref()
            .ok_or(CoreError::InvalidLayout("ffn_c"))?
            .buf;
        let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let x_q_buf = &*self
            .sc
            .x_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("x_q"))?
            .buf;
        let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let kv_raw_buf = &*self
            .sc
            .kv_raw
            .as_ref()
            .ok_or(CoreError::InvalidLayout("kv_raw"))?
            .buf;
        let new_kv_buf = &*self
            .sc
            .new_kv
            .as_ref()
            .ok_or(CoreError::InvalidLayout("new_kv"))?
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
        let o_flat_buf = &*self
            .sc
            .o_flat
            .as_ref()
            .ok_or(CoreError::InvalidLayout("o_flat"))?
            .buf;
        let o_flat_q_buf = &*self
            .sc
            .o_flat_q
            .as_ref()
            .ok_or(CoreError::InvalidLayout("o_flat_q"))?
            .buf;
        let sincos_buf = &*self
            .sc
            .sincos
            .as_ref()
            .ok_or(CoreError::InvalidLayout("sincos"))?
            .buf;
        let comp_idxs_buf = &*self
            .sc
            .comp_idxs
            .as_ref()
            .ok_or(CoreError::InvalidLayout("comp_idxs"))?
            .buf;
        let gate_raw_buf = &*self
            .sc
            .gate_raw
            .as_ref()
            .ok_or(CoreError::InvalidLayout("gate_raw"))?
            .buf;
        let u_cnt_buf = &*self
            .sc
            .u_count
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_count"))?
            .buf;
        let u_eid_buf = &*self
            .sc
            .u_eid
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_eid"))?
            .buf;
        let u_mask_buf = &*self
            .sc
            .u_mask
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_mask"))?
            .buf;
        let u_w_buf = &*self
            .sc
            .u_weight
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_weight"))?
            .buf;
        let dummy_buf = &*self
            .sc
            .dummy
            .as_ref()
            .ok_or(CoreError::InvalidLayout("dummy"))?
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
            let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());

            // 1. Attention HC (`dot24 + sinkhorn` -> `attn_c`) + collapse & `attn_norm` -> `x_buf`.
            let hc_dot_p = Ds41BatchHcDotParams {
                flat_len: flat_len as u32,
                m_tokens: m_tok as u32,
                _pad0: 0,
                _pad1: 0,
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
                length: core::mem::size_of::<Ds41BatchHcDotParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            let sk_attn_p = Ds41BatchHcSinkhornParams {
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
                length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            let pre_p = Ds41BatchHcPreNormParams {
                dim: dim as u32,
                eps: args.rms_eps as f32,
                pre_stride: 32,
                m_tokens: m_tok as u32,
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
                setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchHcPreNormParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 2. Batched QKV projections (`wq_a`, `wkv`, `q_norm`, `wq_b` — Metal 4 NAX accelerated!).
            if args.wq_a.needs_fp8_act_quant() || args.wkv.needs_fp8_act_quant() {
                encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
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
            encode_batch_linear(
                enc, rt, args.wq_a, x_a, 0, dim, y_buf, 0, q_rank, m_tok, full_mask, true,
            );
            encode_batch_linear(
                enc,
                rt,
                args.wkv,
                x_kv,
                0,
                dim,
                kv_raw_buf,
                0,
                args.head_dim,
                m_tok,
                full_mask,
                true,
            );

            let pso_rms: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
            let qn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.q_norm.mtl_buf()).cast::<AnyObject>());
            let mid_obj: &AnyObject = &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>());
            let rms_p = Ds41BatchRmsNormParams {
                len: q_rank as u32,
                stride: q_rank as u32,
                eps: args.rms_eps as f32,
                m_tokens: m_tok as u32,
            };
            let _: () = msg_send![enc, setComputePipelineState: pso_rms];
            let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: qn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&rms_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchRmsNormParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            let x_b = if args.wq_b.needs_fp8_act_quant() {
                encode_batch_act_quant(
                    enc, rt, mid_buf, 0, mid_q_buf, 0, q_rank, q_rank, m_tok,
                );
                mid_q_buf
            } else {
                mid_buf
            };
            encode_batch_linear(
                enc, rt, args.wq_b, x_b, 0, q_rank, q_out_buf, 0, o_flat_len, m_tok, full_mask,
                true,
            );

            // 3. Batched RoPE on `q_out` + `kv_norm -> RoPE -> act_quant -> new_kv[M, hd]`.
            let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
            let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
            let rope_p = Ds41BatchRopeParams {
                n_heads: args.n_heads as u32,
                head_dim: args.head_dim as u32,
                half_rd: args.half_rd as u32,
                q_stride: o_flat_len as u32,
                m_tokens: m_tok as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let pso_rope: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_rope_heads).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_rope];
            let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&rope_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchRopeParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            let kv_raw_obj: &AnyObject =
                &*(core::ptr::from_ref(kv_raw_buf).cast::<AnyObject>());
            let kvn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.kv_norm.mtl_buf()).cast::<AnyObject>());
            let new_kv_obj: &AnyObject =
                &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
            let kvw_p = Ds41BatchKvWriteParams {
                head_dim: args.head_dim as u32,
                half_rd: args.half_rd as u32,
                m_tokens: m_tok as u32,
                eps: args.rms_eps as f32,
            };
            let pso_kvw: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_kv_write).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_kvw];
            let _: () = msg_send![enc, setBuffer: kv_raw_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: kvn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&kvw_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchKvWriteParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 4. Zero-barrier causal batched 64-head Sparse Attention over `WindowKv` + `NewKv` + 1M FP4 `CompKv`!
            let wkv_obj: &AnyObject =
                &*(core::ptr::from_ref(args.window_kv.mtl_buf()).cast::<AnyObject>());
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
            let sa_p = Ds41BatchSparseAttnParams {
                n_heads: args.n_heads as u32,
                head_dim: args.head_dim as u32,
                win_size: args.win_size as u32,
                start_pos: args.start_pos as u32,
                m_tokens: m_tok as u32,
                n_comp: args.n_comp as u32,
                comp_stride: args.comp_stride as u32,
                comp_offset: args.comp_offset,
                comp_len: args.comp_len as u32,
                half_rd: args.half_rd as u32,
                scale: (args.head_dim as f32).sqrt().recip(),
                bidir_mode: 0,
            };
            let pso_sa: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_sparse_attn).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_sa];
            let _: () = msg_send![enc, setBuffer: q_out_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: cp_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![enc, setBuffer: cs_obj, offset: 0usize, atIndex: 4usize];
            let _: () = msg_send![enc, setBuffer: ci_obj, offset: 0usize, atIndex: 5usize];
            let _: () = msg_send![enc, setBuffer: sink_obj, offset: 0usize, atIndex: 6usize];
            let _: () = msg_send![enc, setBuffer: sc_obj, offset: 0usize, atIndex: 7usize];
            let _: () = msg_send![enc, setBuffer: oflat_obj, offset: 0usize, atIndex: 8usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchSparseAttnParams>(),
                atIndex: 9usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
            ];

            // 5. Commit `NewKv[0..M]` into `WindowKv[(start_pos + m) % win]` AFTER causal attention!
            let kvc_p = Ds41BatchKvCommitParams {
                head_dim: args.head_dim as u32,
                win_size: args.win_size as u32,
                start_pos: args.start_pos as u32,
                m_tokens: m_tok as u32,
            };
            let pso_kvc: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_kv_commit).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_kvc];
            let _: () = msg_send![enc, setBuffer: new_kv_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: wkv_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&kvc_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchKvCommitParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 6. `act_quant(o_flat) -> grouped wo_a -> [act_quant] -> wo_b -> y_buf`.
            encode_batch_act_quant(
                enc,
                rt,
                o_flat_buf,
                0,
                o_flat_q_buf,
                0,
                o_flat_len,
                o_flat_len,
                m_tok,
            );
            encode_batch_wo_a(
                enc,
                rt,
                args.wo_a,
                args.o_groups,
                args.o_rank,
                args.group_in,
                m_tok,
                o_flat_len,
                o_mid_len,
                o_flat_q_buf,
                mid_buf,
            )?;
            let active_mid = if args.wo_b.needs_fp8_act_quant() {
                encode_batch_act_quant(
                    enc, rt, mid_buf, 0, mid_q_buf, 0, o_mid_len, o_mid_len, m_tok,
                );
                mid_q_buf
            } else {
                mid_buf
            };
            encode_batch_linear(
                enc, rt, args.wo_b, active_mid, 0, o_mid_len, y_buf, 0, dim, m_tok, full_mask,
                true,
            );

            // 7. `hc_post_comb_bf16(h4_cur, y_buf, attn_c -> h4_next)`.
            let hc_post_p = Ds41BatchHcPostParams {
                dim: dim as u32,
                m_tokens: m_tok as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let pso_post: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_post).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_post];
            let _: () = msg_send![enc, setBuffer: h4_cur_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchHcPostParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 8. FFN HC (`h4_next` -> `ffn_c`) + collapse (`attn_c`) & `ffn_norm` -> `x_buf`.
            let fn_ffn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.hc_ffn_fn_w.mtl_buf()).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: fn_ffn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchHcDotParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            let sk_ffn_p = Ds41BatchHcSinkhornParams {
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
                length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(),
                atIndex: 2usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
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
                setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchHcPreNormParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];

            // 9. Batched router gate GEMM + GPU Multi-Token Top-K Expert Deduplication!
            let x_g = if args.gate_weight.needs_fp8_act_quant() {
                encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                x_q_buf
            } else {
                x_buf
            };
            encode_batch_linear(
                enc,
                rt,
                args.gate_weight,
                x_g,
                0,
                dim,
                gate_raw_buf,
                0,
                args.n_experts,
                m_tok,
                full_mask,
                false,
            );

            let gate_raw_obj: &AnyObject =
                &*(core::ptr::from_ref(gate_raw_buf).cast::<AnyObject>());
            let gbias_obj: &AnyObject =
                &*(core::ptr::from_ref(args.gate_bias.mtl_buf()).cast::<AnyObject>());
            let u_cnt_obj: &AnyObject = &*(core::ptr::from_ref(u_cnt_buf).cast::<AnyObject>());
            let u_eid_obj: &AnyObject = &*(core::ptr::from_ref(u_eid_buf).cast::<AnyObject>());
            let u_mask_obj: &AnyObject =
                &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
            let u_w_obj: &AnyObject = &*(core::ptr::from_ref(u_w_buf).cast::<AnyObject>());
            let gd_p = Ds41BatchGateDedupParams {
                n_experts: args.n_experts as u32,
                top_k: args.top_k as u32,
                m_tokens: m_tok as u32,
                inv_temp: args.gate_inv_temp,
                routed_scaling: args.routed_scaling,
                scoring_mode: args.scoring_mode,
                norm_topk_prob: u32::from(args.norm_topk_prob),
                _pad: 0,
            };
            let pso_gd: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_gate_dedup).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_gd];
            let _: () =
                msg_send![enc, setBuffer: gate_raw_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: gbias_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: u_cnt_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: u_eid_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![enc, setBuffer: u_mask_obj, offset: 0usize, atIndex: 4usize];
            let _: () = msg_send![enc, setBuffer: u_w_obj, offset: 0usize, atIndex: 5usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&gd_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchGateDedupParams>(),
                atIndex: 6usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 32, height: 8, depth: 1 }
            ];
        }

        self.h4_flip = !self.h4_flip;
        self.commit_and_wait()?;

        let u_cnt_buf = &*self
            .sc
            .u_count
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_count"))?
            .buf;
        let u_eid_buf = &*self
            .sc
            .u_eid
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_eid"))?
            .buf;
        let u_mask_buf = &*self
            .sc
            .u_mask
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_mask"))?
            .buf;
        let u_w_buf = &*self
            .sc
            .u_weight
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_weight"))?
            .buf;
        let u_cnt = unsafe { *u_cnt_buf.contents().as_ptr().cast::<u32>() } as usize;
        let mut unique_expert_ids = Vec::with_capacity(u_cnt);
        let mut unique_masks = Vec::with_capacity(u_cnt);
        let mut unique_weights = Vec::with_capacity(u_cnt);
        unsafe {
            let eid_p = u_eid_buf.contents().as_ptr().cast::<u32>();
            let mask_p = u_mask_buf.contents().as_ptr().cast::<u32>();
            let w_p = u_w_buf.contents().as_ptr().cast::<f32>();
            for u in 0..u_cnt {
                unique_expert_ids.push(*eid_p.add(u) as usize);
                unique_masks.push(*mask_p.add(u));
                let mut w8 = [0.0_f32; 8];
                core::ptr::copy_nonoverlapping(w_p.add(u * 8), w8.as_mut_ptr(), 8);
                unique_weights.push(w8);
            }
        }
        Ok(Ds41DedupRoutingBatch {
            unique_expert_ids,
            unique_masks,
            unique_weights,
        })
    }

}
