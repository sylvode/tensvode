#![allow(unsafe_code)]

use core::ffi::c_void;

use objc2::msg_send;
use objc2::runtime::AnyObject;
use objc2_metal::MTLBuffer;
use tensvode_core_error::{CoreError, CoreResult};

use super::super::{
    Ds41DedupExpertDispatch, Ds41DedupRoutingBatch, Ds41ResidentExpertRef, Ds41ResidentLinearRef,
    Ds41SharedBuffer, Ds41VerifyLayerAttnArgs, Ds41VerifySourcePrecompArgs,
    Ds41VerifySourcePrecompOut,
};
use crate::metal_gpu_exec::imp::MtlSize;

use super::encode_kernels::*;
use super::metal_runtime::*;
use super::pipe_attn::Ds41MetalVerifyPipe;

impl Ds41MetalVerifyPipe {
    /// Phase 2E Stage 1 for `kv_source`/`index_source` layers (`L2, L8, L14, L20, L24, L28, L32, L36`):
    /// Runs `HC_attn -> QKV -> RoPE -> kv_norm_rope_aq` PLUS optional compressor & indexer linear
    /// projections inside the ALREADY-OPEN command buffer overlapped with Layer `L-1`'s MoE!
    /// Keeps `h4`, `attn_c`, `q_out`, `new_kv`, and `sincos` 100% resident on GPU for Stage 2.
    #[allow(clippy::too_many_lines)]
    pub fn run_layer_source_qkv_and_precomp(
        &mut self,
        args: &Ds41VerifyLayerAttnArgs<'_>,
        pre: &Ds41VerifySourcePrecompArgs<'_>,
    ) -> CoreResult<Ds41VerifySourcePrecompOut> {
        let m_tok = self.m_tokens;
        let dim = self.dim;
        let flat_len = dim * 4;
        let q_rank = args.wq_a.rows();
        let o_flat_len = args.n_heads * args.head_dim;
        let full_mask = if m_tok >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tok) - 1
        };

        // Compute non-overlapping float offsets inside `y_buf` for optional compressor/indexer projections.
        let mut total_y = (m_tok * q_rank).max(64);
        let mut cursor = 0_usize;
        let off_comp_kv = pre.comp_wkv.map(|(w, _)| {
            let off = cursor;
            cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
            (off, w.rows())
        });
        let off_comp_gate = pre.comp_wgate.map(|(w, _)| {
            let off = cursor;
            cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
            (off, w.rows())
        });
        let off_idx_w = pre.idx_weights_proj.map(|(w, _)| {
            let off = cursor;
            cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
            (off, w.rows())
        });
        let off_idx_q = pre.idx_wq_b.map(|(w, _)| {
            let off = cursor;
            cursor = (cursor + m_tok * w.rows()).next_multiple_of(64);
            (off, w.rows())
        });
        total_y = total_y.max(cursor.max(64));

        ScratchSlot::ensure(
            &mut self.sc.sincos,
            &self.rt.device,
            args.rope_sincos_flat.len().max(1) * 8,
        )?;
        ScratchSlot::ensure(&mut self.sc.y, &self.rt.device, total_y * 4)?;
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
        let h4_cur = if self.h4_flip { h4_b } else { h4_a };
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
        let sincos_buf = &*self
            .sc
            .sincos
            .as_ref()
            .ok_or(CoreError::InvalidLayout("sincos"))?
            .buf;
        let enc: &AnyObject = self
            .active_enc
            .as_deref()
            .ok_or(CoreError::InvalidLayout("active_enc"))?;

        unsafe {
            let h4_cur_obj: &AnyObject = &*(core::ptr::from_ref(h4_cur).cast::<AnyObject>());
            let m_obj: &AnyObject = &*(core::ptr::from_ref(m_buf).cast::<AnyObject>());
            let attn_c_obj: &AnyObject = &*(core::ptr::from_ref(attn_c).cast::<AnyObject>());
            let ffn_c_obj: &AnyObject = &*(core::ptr::from_ref(ffn_c).cast::<AnyObject>());
            let x_obj: &AnyObject = &*(core::ptr::from_ref(x_buf).cast::<AnyObject>());
            let y_obj: &AnyObject = &*(core::ptr::from_ref(y_buf).cast::<AnyObject>());

            // 1. Attention HC + collapse & attn_norm -> x_buf.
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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcDotParams>(), atIndex: 3usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&sk_attn_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(), atIndex: 2usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcPreNormParams>(), atIndex: 4usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

            // 2. QKV projections (`wq_a`, `wkv`, `q_norm`, `wq_b`) + RoPE + `kv_norm_rope_aq`.
            let need_x_aq = args.wq_a.needs_fp8_act_quant()
                || args.wkv.needs_fp8_act_quant()
                || pre.comp_wkv.is_some_and(|(w, _)| w.needs_fp8_act_quant())
                || pre.comp_wgate.is_some_and(|(w, _)| w.needs_fp8_act_quant())
                || pre
                    .idx_weights_proj
                    .is_some_and(|(w, _)| w.needs_fp8_act_quant());
            if need_x_aq {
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

            let pso_rms: &AnyObject = &*(core::ptr::from_ref(&*rt.pso_rmsnorm).cast::<AnyObject>());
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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&rms_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchRmsNormParams>(), atIndex: 3usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

            let need_mid_aq = args.wq_b.needs_fp8_act_quant()
                || pre.idx_wq_b.is_some_and(|(w, _)| w.needs_fp8_act_quant());
            if need_mid_aq {
                encode_batch_act_quant(enc, rt, mid_buf, 0, mid_q_buf, 0, q_rank, q_rank, m_tok);
            }
            let x_b = if args.wq_b.needs_fp8_act_quant() {
                mid_q_buf
            } else {
                mid_buf
            };
            encode_batch_linear(
                enc, rt, args.wq_b, x_b, 0, q_rank, q_out_buf, 0, o_flat_len, m_tok, full_mask,
                true,
            );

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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&rope_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchRopeParams>(), atIndex: 2usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

            let kv_raw_obj: &AnyObject = &*(core::ptr::from_ref(kv_raw_buf).cast::<AnyObject>());
            let kvn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.kv_norm.mtl_buf()).cast::<AnyObject>());
            let new_kv_obj: &AnyObject = &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&kvw_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchKvWriteParams>(), atIndex: 4usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

            // 3. Fused optional compressor & indexer linear projections into `y_buf` (after `q_norm`!).
            if let (Some((w, rb)), Some((off, rows))) = (pre.comp_wkv, off_comp_kv) {
                let src = if w.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc,
                    rt,
                    w,
                    src,
                    0,
                    dim,
                    y_buf,
                    off * 4,
                    rows,
                    m_tok,
                    full_mask,
                    rb,
                );
            }
            if let (Some((w, rb)), Some((off, rows))) = (pre.comp_wgate, off_comp_gate) {
                let src = if w.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc,
                    rt,
                    w,
                    src,
                    0,
                    dim,
                    y_buf,
                    off * 4,
                    rows,
                    m_tok,
                    full_mask,
                    rb,
                );
            }
            if let (Some((w, rb)), Some((off, rows))) = (pre.idx_weights_proj, off_idx_w) {
                let src = if w.needs_fp8_act_quant() {
                    x_q_buf
                } else {
                    x_buf
                };
                encode_batch_linear(
                    enc,
                    rt,
                    w,
                    src,
                    0,
                    dim,
                    y_buf,
                    off * 4,
                    rows,
                    m_tok,
                    full_mask,
                    rb,
                );
            }
            if let (Some((w, rb)), Some((off, rows))) = (pre.idx_wq_b, off_idx_q) {
                let src = if w.needs_fp8_act_quant() {
                    mid_q_buf
                } else {
                    mid_buf
                };
                encode_batch_linear(
                    enc,
                    rt,
                    w,
                    src,
                    0,
                    q_rank,
                    y_buf,
                    off * 4,
                    rows,
                    m_tok,
                    full_mask,
                    rb,
                );
            }
        }

        self.commit_and_wait()?;
        let x_buf = &*self.sc.x.as_ref().ok_or(CoreError::InvalidLayout("x"))?.buf;
        let mid_buf = &*self
            .sc
            .mid
            .as_ref()
            .ok_or(CoreError::InvalidLayout("mid"))?
            .buf;
        let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let raw_x = unsafe { read_f32(x_buf, m_tok * dim) };
        let raw_qr = unsafe { read_f32(mid_buf, m_tok * q_rank) };
        let raw_y = if cursor > 0 {
            unsafe { read_f32(y_buf, cursor) }
        } else {
            Vec::new()
        };
        let split_rows = |src: &[f32], stride: usize| -> Vec<Vec<f32>> {
            (0..m_tok)
                .map(|m| src[m * stride..(m + 1) * stride].to_vec())
                .collect()
        };
        Ok(Ds41VerifySourcePrecompOut {
            xs: split_rows(&raw_x, dim),
            qrs: split_rows(&raw_qr, q_rank),
            comp_kvs: off_comp_kv
                .map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
            comp_gates: off_comp_gate
                .map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
            idx_w_proj: off_idx_w
                .map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
            idx_q: off_idx_q.map(|(off, rows)| split_rows(&raw_y[off..off + m_tok * rows], rows)),
        })
    }

    /// Phase 2E Stage 2 for `kv_source`/`index_source` layers: resumes directly from GPU-resident
    /// `q_out`, `new_kv`, `h4_cur`, `attn_c` -> runs `SparseAttn64H -> KV Commit -> wo_ab ->
    /// HC_post -> HC_ffn -> Gate+TopK+Dedup`, ready for overlapped `encode_layer_moe_dedup_and_hc_post`!
    #[allow(clippy::too_many_lines)]
    pub fn run_layer_post_qkv_through_gate_dedup(
        &mut self,
        args: &Ds41VerifyLayerAttnArgs<'_>,
    ) -> CoreResult<Ds41DedupRoutingBatch> {
        let m_tok = self.m_tokens;
        let dim = self.dim;
        let flat_len = dim * 4;
        let o_flat_len = args.n_heads * args.head_dim;
        let o_mid_len = args.o_groups * args.o_rank;
        let full_mask = if m_tok >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tok) - 1
        };

        ScratchSlot::ensure(
            &mut self.sc.comp_idxs,
            &self.rt.device,
            args.comp_idxs_flat.len().max(16) * 4,
        )?;
        {
            let ci_buf = &*self
                .sc
                .comp_idxs
                .as_ref()
                .ok_or(CoreError::InvalidLayout("comp_idxs"))?
                .buf;
            if !args.comp_idxs_flat.is_empty() {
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
        let new_kv_buf = &*self
            .sc
            .new_kv
            .as_ref()
            .ok_or(CoreError::InvalidLayout("new_kv"))?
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
            let q_out_obj: &AnyObject = &*(core::ptr::from_ref(q_out_buf).cast::<AnyObject>());
            let new_kv_obj: &AnyObject = &*(core::ptr::from_ref(new_kv_buf).cast::<AnyObject>());
            let sc_obj: &AnyObject = &*(core::ptr::from_ref(sincos_buf).cast::<AnyObject>());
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

            // 4. Causal 64-head Sparse Attention over WindowKv + NewKv + 1M FP4 CompKv.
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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&sa_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchSparseAttnParams>(), atIndex: 9usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: args.n_heads, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

            // 5. Commit NewKv into WindowKv ring.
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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&kvc_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchKvCommitParams>(), atIndex: 2usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

            // 6. act_quant(o_flat) -> wo_a -> wo_b -> y_buf.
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
                enc, rt, args.wo_b, active_mid, 0, o_mid_len, y_buf, 0, dim, m_tok, full_mask, true,
            );

            // 7. hc_post_comb_bf16(h4_cur, y_buf, attn_c -> h4_next).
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
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&hc_post_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcPostParams>(), atIndex: 4usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

            // 8. FFN HC + collapse & ffn_norm -> x_buf.
            let hc_dot_p = Ds41BatchHcDotParams {
                flat_len: flat_len as u32,
                m_tokens: m_tok as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let pso_hc_dot: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_dot).cast::<AnyObject>());
            let fn_ffn_obj: &AnyObject =
                &*(core::ptr::from_ref(args.hc_ffn_fn_w.mtl_buf()).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_hc_dot];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: fn_ffn_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&hc_dot_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcDotParams>(), atIndex: 3usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: 25, height: m_tok, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

            let sk_ffn_p = Ds41BatchHcSinkhornParams {
                base: args.hc_ffn_base,
                scale: args.hc_ffn_scale,
                _pad: 0.0,
            };
            let pso_sk: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_sinkhorn).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_sk];
            let _: () = msg_send![enc, setBuffer: m_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: ffn_c_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&sk_ffn_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcSinkhornParams>(), atIndex: 2usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }];

            let pre_p = Ds41BatchHcPreNormParams {
                dim: dim as u32,
                eps: args.rms_eps as f32,
                pre_stride: 32,
                m_tokens: m_tok as u32,
            };
            let pso_pre: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_hc_pre_norm).cast::<AnyObject>());
            let fnorm_obj: &AnyObject =
                &*(core::ptr::from_ref(args.ffn_norm.mtl_buf()).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_pre];
            let _: () = msg_send![enc, setBuffer: h4_next_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: attn_c_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: fnorm_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&pre_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchHcPreNormParams>(), atIndex: 4usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: m_tok, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }];

            // 9. Gate GEMM + GPU Multi-Token Top-K Expert Deduplication!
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
            let u_mask_obj: &AnyObject = &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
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
            let _: () = msg_send![enc, setBuffer: gate_raw_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: gbias_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: u_cnt_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![enc, setBuffer: u_eid_obj, offset: 0usize, atIndex: 3usize];
            let _: () = msg_send![enc, setBuffer: u_mask_obj, offset: 0usize, atIndex: 4usize];
            let _: () = msg_send![enc, setBuffer: u_w_obj, offset: 0usize, atIndex: 5usize];
            let _: () = msg_send![enc, setBytes: core::ptr::from_ref(&gd_p).cast::<c_void>(), length: core::mem::size_of::<Ds41BatchGateDedupParams>(), atIndex: 6usize];
            let _: () = msg_send![enc, dispatchThreadgroups: MtlSize { width: 1, height: 1, depth: 1 }, threadsPerThreadgroup: MtlSize { width: 32, height: 8, depth: 1 }];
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

    /// Encodes deduplicated multi-token MoE (`unique_routed` + `shared`) + `hc_post_comb_bf16`
    /// onto an open command buffer **WITHOUT waiting**, overlapping with Layer `L+1`!
    pub fn encode_layer_moe_dedup_and_hc_post(
        &mut self,
        unique_routed: &[Ds41DedupExpertDispatch<'_>],
        shared: Ds41ResidentExpertRef<'_>,
        swiglu_limit: f32,
    ) -> CoreResult<()> {
        let conc_enc = self.open_concurrent_encoder()?;
        let rt = self.rt;
        let m_tok = self.m_tokens;
        let dim = self.dim;
        let inter_stride = self.inter_stride;
        let n_unique = unique_routed.len();
        let full_mask = if m_tok >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tok) - 1
        };
        let inter_slot_bytes = 8 * inter_stride * 4;
        let out_slot_bytes = 8 * dim * 4;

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
        let u_mask_buf = &*self
            .sc
            .u_mask
            .as_ref()
            .ok_or(CoreError::InvalidLayout("u_mask"))?
            .buf;
        let moe_y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let ffn_c = &*self
            .sc
            .ffn_c
            .as_ref()
            .ok_or(CoreError::InvalidLayout("ffn_c"))?
            .buf;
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
        let enc: &AnyObject = &conc_enc;

        unsafe {
            let any_needs_aq = shared.w1.needs_fp8_act_quant()
                || shared.w3.needs_fp8_act_quant()
                || unique_routed
                    .iter()
                    .any(|e| e.w1.needs_fp8_act_quant() || e.w3.needs_fp8_act_quant());
            if any_needs_aq {
                encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];
            }

            // Phase 1: ALL 20+1 unique `w1` + `w3` GEMMs execute CONCURRENTLY across all 40 GPU cores!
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
                    enc,
                    rt,
                    exp.w1,
                    x1,
                    0,
                    dim,
                    gate_buf,
                    off,
                    inter_stride,
                    m_tok,
                    exp.token_mask,
                    true,
                );
                encode_batch_linear(
                    enc,
                    rt,
                    exp.w3,
                    x3,
                    0,
                    dim,
                    up_buf,
                    off,
                    inter_stride,
                    m_tok,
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
                    enc,
                    rt,
                    shared.w1,
                    x1,
                    0,
                    dim,
                    gate_buf,
                    off,
                    inter_stride,
                    m_tok,
                    full_mask,
                    true,
                );
                encode_batch_linear(
                    enc,
                    rt,
                    shared.w3,
                    x3,
                    0,
                    dim,
                    up_buf,
                    off,
                    inter_stride,
                    m_tok,
                    full_mask,
                    true,
                );
            }
            let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

            // Phase 2: ALL 20+1 masked SwiGLU + optional FP8 act_quant execute CONCURRENTLY!
            let gate_obj: &AnyObject = &*(core::ptr::from_ref(gate_buf).cast::<AnyObject>());
            let up_obj: &AnyObject = &*(core::ptr::from_ref(up_buf).cast::<AnyObject>());
            let act_obj: &AnyObject = &*(core::ptr::from_ref(act_buf).cast::<AnyObject>());
            let pso_sg: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_swiglu_masked).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_sg];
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
                let _: () = msg_send![enc, setBuffer: gate_obj, offset: off, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: up_obj, offset: off, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: act_obj, offset: off, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tok, depth: 1 },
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
                let _: () = msg_send![enc, setBuffer: gate_obj, offset: off, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: up_obj, offset: off, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: act_obj, offset: off, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&sg_p).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchSwiGluParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![
                    enc,
                    dispatchThreadgroups: MtlSize { width: ilen.div_ceil(32), height: m_tok, depth: 1 },
                    threadsPerThreadgroup: MtlSize { width: 32, height: 1, depth: 1 }
                ];
            }
            let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

            // Phase 3: ALL 20+1 unique `w2` GEMMs execute CONCURRENTLY!
            for (slot, exp) in unique_routed.iter().enumerate() {
                let act_off = slot * inter_slot_bytes;
                let out_off = slot * out_slot_bytes;
                encode_batch_linear(
                    enc,
                    rt,
                    exp.w2,
                    act_buf,
                    act_off,
                    inter_stride,
                    outs_buf,
                    out_off,
                    dim,
                    m_tok,
                    exp.token_mask,
                    true,
                );
            }
            {
                let act_off = n_unique * inter_slot_bytes;
                let out_off = n_unique * out_slot_bytes;
                encode_batch_linear(
                    enc,
                    rt,
                    shared.w2,
                    act_buf,
                    act_off,
                    inter_stride,
                    outs_buf,
                    out_off,
                    dim,
                    m_tok,
                    full_mask,
                    true,
                );
            }
            let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

            // Phase 4: Deduplicated MoE accumulate -> `moe_y_buf[M, dim]`.
            let outs_obj: &AnyObject = &*(core::ptr::from_ref(outs_buf).cast::<AnyObject>());
            let um_obj: &AnyObject = &*(core::ptr::from_ref(u_mask_buf).cast::<AnyObject>());
            let y_obj: &AnyObject = &*(core::ptr::from_ref(moe_y_buf).cast::<AnyObject>());
            let acc_p = Ds41BatchMoeAccumParams {
                dim: dim as u32,
                n_unique: n_unique as u32,
                m_tokens: m_tok as u32,
                _pad: 0,
            };
            let pso_acc: &AnyObject =
                &*(core::ptr::from_ref(&*rt.pso_moe_accum_dedup).cast::<AnyObject>());
            let _: () = msg_send![enc, setComputePipelineState: pso_acc];
            let _: () = msg_send![enc, setBuffer: outs_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: um_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 2usize];
            let _: () = msg_send![
                enc,
                setBytes: core::ptr::from_ref(&acc_p).cast::<c_void>(),
                length: core::mem::size_of::<Ds41BatchMoeAccumParams>(),
                atIndex: 3usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];
            let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];

            // Phase 5: `hc_post_comb_bf16(h4_cur, moe_y_buf, ffn_c -> h4_next)`.
            let hc_post_p = Ds41BatchHcPostParams {
                dim: dim as u32,
                m_tokens: m_tok as u32,
                _pad0: 0,
                _pad1: 0,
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
                length: core::mem::size_of::<Ds41BatchHcPostParams>(),
                atIndex: 4usize
            ];
            let _: () = msg_send![
                enc,
                dispatchThreadgroups: MtlSize { width: dim.div_ceil(256), height: m_tok, depth: 1 },
                threadsPerThreadgroup: MtlSize { width: 256, height: 1, depth: 1 }
            ];
            // End the concurrent encoder while keeping `active_cmd` open so Layer L+1 appends cleanly!
            let _: () = msg_send![enc, endEncoding];
        }

        self.h4_flip = !self.h4_flip;
        Ok(())
    }

    /// Commits pending GPU work and reads back `(h_streams[M][4*D], pre_mixes[M])`.
    #[allow(clippy::type_complexity)]
    pub fn sync_read_state(&mut self) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
        self.commit_and_wait()?;
        let h4_cur = if self.h4_flip {
            &*self
                .sc
                .h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_b"))?
                .buf
        } else {
            &*self
                .sc
                .h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_a"))?
                .buf
        };
        let ffn_c = &*self
            .sc
            .ffn_c
            .as_ref()
            .ok_or(CoreError::InvalidLayout("ffn_c"))?
            .buf;
        let flat_len = self.dim * 4;
        let raw_h4 = unsafe { read_f32(h4_cur, self.m_tokens * flat_len) };
        let raw_pm = unsafe { read_f32(ffn_c, self.m_tokens * 32) };
        let mut h_out = Vec::with_capacity(self.m_tokens);
        let mut pm_out = Vec::with_capacity(self.m_tokens);
        for m in 0..self.m_tokens {
            h_out.push(raw_h4[m * flat_len..(m + 1) * flat_len].to_vec());
            let mut pm = [0.0_f32; 4];
            pm.copy_from_slice(&raw_pm[m * 32..m * 32 + 4]);
            pm_out.push(pm);
        }
        Ok((h_out, pm_out))
    }

    /// Fuses final 4-stream collapse + `final_norm` + batched `M`-token `lm_head` directly
    /// onto the last layer's open command buffer (ZERO extra GPU sync, reading `lm_head` ONCE!).
    pub fn finish_with_final_norm_and_lm_head(
        mut self,
        final_norm: &Ds41SharedBuffer,
        rms_eps: f64,
        lm_head: Ds41ResidentLinearRef<'_>,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let vocab = lm_head.rows();
        let m_tok = self.m_tokens;
        let dim = self.dim;
        let full_mask = if m_tok >= 8 {
            0xFF_u32
        } else {
            (1_u32 << m_tok) - 1
        };
        self.ensure_open_encoder()?;
        let rt = self.rt;
        let h4_cur = if self.h4_flip {
            &*self
                .sc
                .h4_b
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_b"))?
                .buf
        } else {
            &*self
                .sc
                .h4_a
                .as_ref()
                .ok_or(CoreError::InvalidLayout("h4_a"))?
                .buf
        };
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
            let pre_p = Ds41BatchHcPreNormParams {
                dim: dim as u32,
                eps: rms_eps as f32,
                pre_stride: 32,
                m_tokens: m_tok as u32,
            };
            let _: () = msg_send![enc, setComputePipelineState: pso_pre];
            let _: () = msg_send![enc, setBuffer: h4_obj, offset: 0usize, atIndex: 0usize];
            let _: () = msg_send![enc, setBuffer: pre_obj, offset: 0usize, atIndex: 1usize];
            let _: () = msg_send![enc, setBuffer: fn_obj, offset: 0usize, atIndex: 2usize];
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

            let active_x = if lm_head.needs_fp8_act_quant() {
                encode_batch_act_quant(enc, rt, x_buf, 0, x_q_buf, 0, dim, dim, m_tok);
                x_q_buf
            } else {
                x_buf
            };
            encode_batch_linear(
                enc, rt, lm_head, active_x, 0, dim, y_buf, 0, vocab, m_tok, full_mask, false,
            );
        }

        self.commit_and_wait()?;
        let y_buf = &*self.sc.y.as_ref().ok_or(CoreError::InvalidLayout("y"))?.buf;
        let raw = unsafe { read_f32(y_buf, m_tok * vocab) };
        let mut out = Vec::with_capacity(m_tok);
        for m in 0..m_tok {
            out.push(raw[m * vocab..(m + 1) * vocab].to_vec());
        }
        Ok(out)
    }
}
