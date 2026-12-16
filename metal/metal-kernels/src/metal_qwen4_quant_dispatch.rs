//! Quantized GEMV, Hyper-Connections, PLE, DeltaNet, Full-Attention, and MoE
//! single-token command-encoder dispatch methods for `MetalResidentQwen4Session`.

use core::ffi::c_void;

use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::MTLBuffer;

use crate::metal_gpu_exec::imp::MtlSize;
use crate::metal_qwen4_mtp::metal_imp::Q4mGqaMTokParams;
use crate::metal_qwen4_resident::imp::{
    GpuAttnLayer, GpuDeltaNetLayer, GpuFullAttnLayer, GpuHcWeights, GpuMoeLayer, GpuPleLayer,
    GpuQuantMatrix, MetalResidentQwen4Session, encode_dispatch, memory_barrier, mtl_sz,
};
use crate::metal_qwen4_resident_types::Qwen4QuantKind;
use crate::metal_qwen4_resident_types::gpu_params::{
    Q4aDeltaNetParams, Q4aGqaParams, Q4aHcParams, Q4aHcScaleParams, Q4aPleConvParams,
    Q4aRouterParams, Q4aVecParams, Q4rGemvHcParams, Q4rGemvParams, Q4rHcDownSiluParams,
    Q4rHcUpMixParams, Q4rMoeDownParams, Q4rMoeGateUpParams,
};

impl MetalResidentQwen4Session {
    pub(crate) fn encode_quant_gemv(
        &self,
        encoder: &AnyObject,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &GpuQuantMatrix,
        out: &ProtocolObject<dyn MTLBuffer>,
    ) {
        let blocks = w.cols / w.kind.block_elems();
        let params = Q4rGemvParams {
            in_dim: w.cols as u32,
            out_dim: w.rows as u32,
            blocks_per_row: blocks as u32,
            _pad: 0,
        };
        let tg_h = match w.kind {
            Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0 | Qwen4QuantKind::Q5K => 2,
            _ => 4,
        };
        let pso = if w.kind == Qwen4QuantKind::Q4_0 {
            &self.psos.gemv_q4_0
        } else {
            self.psos.gemv.get(w.kind)
        };
        encode_dispatch(
            encoder,
            pso,
            &[x, &w.buf, out],
            Some((
                core::ptr::from_ref(&params).cast::<c_void>(),
                core::mem::size_of::<Q4rGemvParams>(),
                3,
            )),
            mtl_sz(w.rows.div_ceil(4), 1),
            mtl_sz(32, tg_h),
        );
    }

    pub(crate) fn encode_quant_gemv_hc_combine(
        &self,
        encoder: &AnyObject,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &GpuQuantMatrix,
        res_hc: &ProtocolObject<dyn MTLBuffer>,
    ) {
        if matches!(w.kind, Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0) {
            let pso = if w.kind == Qwen4QuantKind::Q4_0 {
                &self.psos.gemv_q4_0_hc_combine
            } else {
                &self.psos.gemv_q8_0_hc_combine
            };
            let params = Q4rGemvHcParams {
                in_dim: w.cols as u32,
                out_dim: w.rows as u32,
                blocks_per_row: (w.cols / 32) as u32,
                hc_count: self.config.hc_count as u32,
            };
            encode_dispatch(
                encoder,
                pso,
                &[x, &w.buf, &self.scratch.hc_inject, res_hc],
                Some((
                    core::ptr::from_ref(&params).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvHcParams>(),
                    4,
                )),
                mtl_sz(w.rows.div_ceil(4), 1),
                mtl_sz(32, 2),
            );
        } else {
            self.encode_quant_gemv(encoder, x, w, &self.scratch.block_out);
            memory_barrier(encoder);
            self.encode_hc_combine(encoder, res_hc);
        }
    }

    pub(crate) fn encode_f32_gemv(
        &self,
        encoder: &AnyObject,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        out: &ProtocolObject<dyn MTLBuffer>,
        rows: usize,
        cols: usize,
    ) {
        let params = Q4rGemvParams {
            in_dim: cols as u32,
            out_dim: rows as u32,
            blocks_per_row: cols as u32,
            _pad: 0,
        };
        encode_dispatch(
            encoder,
            self.psos.gemv.get(Qwen4QuantKind::F32),
            &[x, w, out],
            Some((
                core::ptr::from_ref(&params).cast::<c_void>(),
                core::mem::size_of::<Q4rGemvParams>(),
                3,
            )),
            mtl_sz(rows.div_ceil(4), 1),
            mtl_sz(32, 4),
        );
    }

    pub(crate) fn encode_hc_mix(
        &self,
        encoder: &AnyObject,
        hc: &GpuHcWeights,
        inject_rows: usize,
        res_hc: &ProtocolObject<dyn MTLBuffer>,
    ) {
        let c = &self.config;
        let hc_params = Q4aHcParams {
            hidden_size: c.hidden_size as u32,
            hc_count: c.hc_count as u32,
            eps: c.rms_eps,
            inv_hc: 1.0_f32 / (c.hc_count as f32),
        };
        encode_dispatch(
            encoder,
            &self.psos.hc_grouped_rmsnorm,
            &[res_hc, &hc.norm, &self.scratch.hc_xn],
            Some((
                core::ptr::from_ref(&hc_params).cast::<c_void>(),
                core::mem::size_of::<Q4aHcParams>(),
                3,
            )),
            mtl_sz(c.hc_count, 1),
            mtl_sz(256, 1),
        );
        memory_barrier(encoder);

        let total_scale = c.hc_low_rank + inject_rows;
        if matches!(
            hc.down_inject.kind,
            Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0
        ) {
            let pso = if hc.down_inject.kind == Qwen4QuantKind::Q4_0 {
                &self.psos.hc_down_silu_q4_0
            } else {
                &self.psos.hc_down_silu_q8_0
            };
            let fused_p = Q4rHcDownSiluParams {
                in_dim: hc.down_inject.cols as u32,
                n_lo: c.hc_low_rank as u32,
                n_inj: inject_rows as u32,
                blocks_per_row: (hc.down_inject.cols / 32) as u32,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                pso,
                &[
                    &self.scratch.hc_xn,
                    &hc.down_inject.buf,
                    &self.scratch.hc_lo_silu,
                    &self.scratch.hc_inject,
                ],
                Some((
                    core::ptr::from_ref(&fused_p).cast::<c_void>(),
                    core::mem::size_of::<Q4rHcDownSiluParams>(),
                    4,
                )),
                mtl_sz(total_scale.div_ceil(4), 1),
                mtl_sz(32, 2),
            );
        } else {
            self.encode_quant_gemv(
                encoder,
                &self.scratch.hc_xn,
                &hc.down_inject,
                &self.scratch.hc_lo_inject,
            );
            memory_barrier(encoder);
            let scale_params = Q4aHcScaleParams {
                n_lo: c.hc_low_rank as u32,
                n_inj: inject_rows as u32,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
                _pad: 0,
            };
            encode_dispatch(
                encoder,
                &self.psos.hc_scale_silu,
                &[
                    &self.scratch.hc_lo_inject,
                    &self.scratch.hc_lo_silu,
                    &self.scratch.hc_inject,
                ],
                Some((
                    core::ptr::from_ref(&scale_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aHcScaleParams>(),
                    3,
                )),
                mtl_sz(total_scale.div_ceil(128), 1),
                mtl_sz(128, 1),
            );
        }
        memory_barrier(encoder);

        if matches!(hc.up.kind, Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0) {
            let pso = if hc.up.kind == Qwen4QuantKind::Q4_0 {
                &self.psos.hc_up_mix_q4_0
            } else {
                &self.psos.hc_up_mix_q8_0
            };
            let up_p = Q4rHcUpMixParams {
                in_dim: hc.up.cols as u32,
                hidden_size: c.hidden_size as u32,
                hc_count: c.hc_count as u32,
                blocks_per_row: (hc.up.cols / 32) as u32,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                pso,
                &[
                    &self.scratch.hc_lo_silu,
                    &hc.up.buf,
                    &self.scratch.hc_xn,
                    &self.scratch.cur,
                ],
                Some((
                    core::ptr::from_ref(&up_p).cast::<c_void>(),
                    core::mem::size_of::<Q4rHcUpMixParams>(),
                    4,
                )),
                mtl_sz(c.hidden_size.div_ceil(4), 1),
                mtl_sz(32, 2),
            );
        } else {
            self.encode_quant_gemv(
                encoder,
                &self.scratch.hc_lo_silu,
                &hc.up,
                &self.scratch.hc_gate,
            );
            memory_barrier(encoder);
            encode_dispatch(
                encoder,
                &self.psos.hc_mix_reduce,
                &[
                    &self.scratch.hc_xn,
                    &self.scratch.hc_gate,
                    &self.scratch.cur,
                ],
                Some((
                    core::ptr::from_ref(&hc_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aHcParams>(),
                    3,
                )),
                mtl_sz(c.hidden_size.div_ceil(128), 1),
                mtl_sz(128, 1),
            );
        }
        memory_barrier(encoder);
    }

    pub(crate) fn encode_hc_combine(
        &self,
        encoder: &AnyObject,
        res_hc: &ProtocolObject<dyn MTLBuffer>,
    ) {
        let c = &self.config;
        let hc_dim = c.hc_count * c.hidden_size;
        let hc_params = Q4aHcParams {
            hidden_size: c.hidden_size as u32,
            hc_count: c.hc_count as u32,
            eps: c.rms_eps,
            inv_hc: 1.0_f32 / (c.hc_count as f32),
        };
        encode_dispatch(
            encoder,
            &self.psos.hc_combine_add,
            &[res_hc, &self.scratch.block_out, &self.scratch.hc_inject],
            Some((
                core::ptr::from_ref(&hc_params).cast::<c_void>(),
                core::mem::size_of::<Q4aHcParams>(),
                3,
            )),
            mtl_sz(hc_dim.div_ceil(256), 1),
            mtl_sz(256, 1),
        );
    }

    pub(crate) fn encode_ple(&self, encoder: &AnyObject, ple: &GpuPleLayer, conv_step: usize) {
        let c = &self.config;
        let hc_dim = c.hc_count * c.hidden_size;
        self.encode_f32_gemv(
            encoder,
            &self.scratch.ple_emb,
            &ple.key,
            &self.scratch.ple_key_out,
            hc_dim,
            ple.in_dim,
        );
        self.encode_f32_gemv(
            encoder,
            &self.scratch.ple_emb,
            &ple.value,
            &self.scratch.ple_val_out,
            c.hidden_size,
            ple.in_dim,
        );
        memory_barrier(encoder);

        let hc_params = Q4aHcParams {
            hidden_size: c.hidden_size as u32,
            hc_count: c.hc_count as u32,
            eps: c.rms_eps,
            inv_hc: 1.0_f32 / (c.hc_count as f32),
        };
        encode_dispatch(
            encoder,
            &self.psos.ple_gate_and_norm,
            &[
                &self.scratch.res_hc,
                &self.scratch.ple_key_out,
                &self.scratch.ple_val_out,
                &ple.norm_key,
                &ple.norm_query,
                &ple.norm_conv,
                &self.scratch.ple_gated,
                &self.scratch.ple_normed,
            ],
            Some((
                core::ptr::from_ref(&hc_params).cast::<c_void>(),
                core::mem::size_of::<Q4aHcParams>(),
                8,
            )),
            mtl_sz(c.hc_count, 1),
            mtl_sz(256, 1),
        );
        memory_barrier(encoder);

        let hist_steps = c.ple_conv_kernel.saturating_sub(1) * c.ple_conv_dilation.max(1);
        let conv_params = Q4aPleConvParams {
            channels: hc_dim as u32,
            kernel_size: c.ple_conv_kernel as u32,
            dilation: c.ple_conv_dilation.max(1) as u32,
            hist_steps: hist_steps as u32,
            step_idx: conv_step as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        encode_dispatch(
            encoder,
            &self.psos.ple_dilated_conv_add,
            &[
                &self.scratch.res_hc,
                &self.scratch.ple_gated,
                &self.scratch.ple_normed,
                &ple.conv1d,
                &ple.conv_hist,
            ],
            Some((
                core::ptr::from_ref(&conv_params).cast::<c_void>(),
                core::mem::size_of::<Q4aPleConvParams>(),
                5,
            )),
            mtl_sz(hc_dim.div_ceil(256), 1),
            mtl_sz(256, 1),
        );
        memory_barrier(encoder);
    }

    pub(crate) fn encode_deltanet(
        &self,
        encoder: &AnyObject,
        dn: &GpuDeltaNetLayer,
        conv_step: usize,
    ) {
        let c = &self.config;
        let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
        let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;

        self.encode_quant_gemv(
            encoder,
            &self.scratch.cur,
            &dn.qkv_gate,
            &self.scratch.dn_qkv_z,
        );
        self.encode_quant_gemv(
            encoder,
            &self.scratch.cur,
            &dn.beta_alpha,
            &self.scratch.dn_ba,
        );
        memory_barrier(encoder);

        let hist_steps = c.deltanet_conv_kernel.saturating_sub(1);
        let conv_params = Q4aPleConvParams {
            channels: conv_ch as u32,
            kernel_size: c.deltanet_conv_kernel as u32,
            dilation: 1,
            hist_steps: hist_steps as u32,
            step_idx: conv_step as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        encode_dispatch(
            encoder,
            &self.psos.deltanet_conv1d_silu,
            &[
                &self.scratch.dn_qkv_z,
                &dn.conv1d,
                &dn.conv_hist,
                &self.scratch.dn_qkv_conv,
            ],
            Some((
                core::ptr::from_ref(&conv_params).cast::<c_void>(),
                core::mem::size_of::<Q4aPleConvParams>(),
                4,
            )),
            mtl_sz(conv_ch.div_ceil(256), 1),
            mtl_sz(256, 1),
        );
        memory_barrier(encoder);

        let dn_params = Q4aDeltaNetParams {
            num_k_heads: c.deltanet_num_k_heads as u32,
            num_v_heads: c.deltanet_num_v_heads as u32,
            k_dim: c.deltanet_k_dim as u32,
            v_dim: c.deltanet_v_dim as u32,
            conv_channels: conv_ch as u32,
            eps: c.rms_eps,
            _pad0: 0,
            _pad1: 0,
        };
        let tg_width = if (c.deltanet_k_dim == 128 && c.deltanet_v_dim == 128)
            || c.deltanet_v_dim > 128
            || c.deltanet_k_dim > 128
        {
            256
        } else {
            128
        };
        encode_dispatch(
            encoder,
            &self.psos.deltanet_fused_step,
            &[
                &self.scratch.dn_qkv_conv,
                &self.scratch.dn_qkv_z,
                &self.scratch.dn_ba,
                &dn.ssm_a,
                &dn.dt_bias,
                &dn.ssm_norm,
                &dn.state,
                &self.scratch.dn_out,
            ],
            Some((
                core::ptr::from_ref(&dn_params).cast::<c_void>(),
                core::mem::size_of::<Q4aDeltaNetParams>(),
                8,
            )),
            mtl_sz(c.deltanet_num_v_heads, 1),
            mtl_sz(tg_width, 1),
        );
        memory_barrier(encoder);

        self.encode_quant_gemv_hc_combine(
            encoder,
            &self.scratch.dn_out,
            &dn.ssm_out,
            &self.scratch.res_hc,
        );
        memory_barrier(encoder);
    }

    pub(crate) fn encode_full_attn(
        &self,
        encoder: &AnyObject,
        fa: &GpuFullAttnLayer,
        pos: usize,
        res_hc: &ProtocolObject<dyn MTLBuffer>,
    ) {
        let c = &self.config;
        self.encode_quant_gemv(encoder, &self.scratch.cur, &fa.wq, &self.scratch.gqa_q_full);
        self.encode_quant_gemv(encoder, &self.scratch.cur, &fa.wk, &self.scratch.gqa_k_cur);
        self.encode_quant_gemv(encoder, &self.scratch.cur, &fa.wv, &self.scratch.gqa_v_cur);
        memory_barrier(encoder);

        let gqa_params = Q4aGqaParams {
            num_q_heads: c.full_attn_heads as u32,
            num_kv_heads: c.full_attn_kv_heads as u32,
            head_dim: c.full_attn_head_dim as u32,
            rotary_dim: c.partial_rotary_dim as u32,
            pos: pos as u32,
            max_seq_len: c.max_seq_len as u32,
            fused_q_gate: u32::from(fa.fused_q_gate),
            eps: c.rms_eps,
            rope_theta: c.rope_theta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256);
        if let (Some(qkv), Some(k_scales), Some(v_scales)) = (
            self.quant_kv_psos.as_ref(),
            fa.k_scales.as_ref(),
            fa.v_scales.as_ref(),
        ) {
            encode_dispatch(
                encoder,
                &qkv.store_kv,
                &[
                    &self.scratch.gqa_q_full,
                    &self.scratch.gqa_k_cur,
                    &self.scratch.gqa_v_cur,
                    &fa.q_norm,
                    &fa.k_norm,
                    &self.scratch.gqa_q_rot,
                    &self.scratch.gqa_q_gate,
                    &fa.k_cache,
                    k_scales,
                    &fa.v_cache,
                    v_scales,
                ],
                Some((
                    core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aGqaParams>(),
                    11,
                )),
                mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, 1),
                mtl_sz(qk_tg, 1),
            );
            memory_barrier(encoder);
            encode_dispatch(
                encoder,
                &qkv.decode_attn,
                &[
                    &self.scratch.gqa_q_rot,
                    &self.scratch.gqa_q_gate,
                    &fa.k_cache,
                    k_scales,
                    &fa.v_cache,
                    v_scales,
                    &self.scratch.gqa_ctx,
                ],
                Some((
                    core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aGqaParams>(),
                    7,
                )),
                mtl_sz(c.full_attn_heads, 1),
                mtl_sz(128, 1),
            );
        } else {
            encode_dispatch(
                encoder,
                &self.psos.gqa_qknorm_rope_kv,
                &[
                    &self.scratch.gqa_q_full,
                    &self.scratch.gqa_k_cur,
                    &self.scratch.gqa_v_cur,
                    &fa.q_norm,
                    &fa.k_norm,
                    &self.scratch.gqa_q_rot,
                    &self.scratch.gqa_q_gate,
                    &fa.k_cache,
                    &fa.v_cache,
                ],
                Some((
                    core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aGqaParams>(),
                    9,
                )),
                mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, 1),
                mtl_sz(qk_tg, 1),
            );
            memory_barrier(encoder);

            if pos >= 256 {
                let q_total = c.full_attn_heads * c.full_attn_head_dim;
                let sp_p = Q4mGqaMTokParams {
                    num_q_heads: c.full_attn_heads as u32,
                    num_kv_heads: c.full_attn_kv_heads as u32,
                    head_dim: c.full_attn_head_dim as u32,
                    rotary_dim: c.partial_rotary_dim as u32,
                    pos0: pos as u32,
                    max_seq_len: c.max_seq_len as u32,
                    fused_q_gate: u32::from(fa.fused_q_gate),
                    eps: c.rms_eps,
                    rope_theta: c.rope_theta,
                    q_full_stride_elems: fa.wq.rows as u32,
                    kv_stride_elems: (c.full_attn_kv_heads * c.full_attn_head_dim) as u32,
                    q_stride_elems: q_total as u32,
                    m_tokens: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let sp_ptr = core::ptr::from_ref(&sp_p).cast::<c_void>();
                let sp_sz = core::mem::size_of::<Q4mGqaMTokParams>();
                let use_grouped = c.full_attn_kv_heads > 0
                    && c.full_attn_heads > c.full_attn_kv_heads
                    && c.full_attn_heads % c.full_attn_kv_heads == 0
                    && (c.full_attn_head_dim & 3) == 0
                    && c.full_attn_head_dim <= 256;
                let (s1_pso, s1_w, s1_tg) = if use_grouped {
                    let g = c.full_attn_heads / c.full_attn_kv_heads;
                    (
                        &self.psos.gqa_splitkv_grouped_stage1,
                        c.full_attn_kv_heads * g.div_ceil(8),
                        256,
                    )
                } else {
                    (&self.psos.gqa_splitkv_stage1, c.full_attn_heads, 128)
                };
                encode_dispatch(
                    encoder,
                    s1_pso,
                    &[
                        &self.scratch.gqa_q_rot,
                        &fa.k_cache,
                        &fa.v_cache,
                        &self.scratch.gqa_split_m,
                        &self.scratch.gqa_split_l,
                        &self.scratch.gqa_split_o,
                    ],
                    Some((sp_ptr, sp_sz, 6)),
                    MtlSize {
                        width: s1_w,
                        height: 16,
                        depth: 1,
                    },
                    mtl_sz(s1_tg, 1),
                );
                memory_barrier(encoder);
                encode_dispatch(
                    encoder,
                    &self.psos.gqa_splitkv_reduce,
                    &[
                        &self.scratch.gqa_split_m,
                        &self.scratch.gqa_split_l,
                        &self.scratch.gqa_split_o,
                        &self.scratch.gqa_q_gate,
                        &self.scratch.gqa_ctx,
                    ],
                    Some((sp_ptr, sp_sz, 5)),
                    mtl_sz(c.full_attn_heads, 1),
                    mtl_sz(128, 1),
                );
            } else {
                encode_dispatch(
                    encoder,
                    &self.psos.gqa_decode_attn,
                    &[
                        &self.scratch.gqa_q_rot,
                        &self.scratch.gqa_q_gate,
                        &fa.k_cache,
                        &fa.v_cache,
                        &self.scratch.gqa_ctx,
                    ],
                    Some((
                        core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                        core::mem::size_of::<Q4aGqaParams>(),
                        5,
                    )),
                    mtl_sz(c.full_attn_heads, 1),
                    mtl_sz(128, 1),
                );
            }
        }
        memory_barrier(encoder);

        self.encode_quant_gemv_hc_combine(encoder, &self.scratch.gqa_ctx, &fa.wo, res_hc);
        memory_barrier(encoder);
    }

    pub(crate) fn encode_moe(
        &self,
        encoder: &AnyObject,
        moe: &GpuMoeLayer,
        res_hc: &ProtocolObject<dyn MTLBuffer>,
    ) {
        let c = &self.config;
        let fused_shexp_gu = matches!(
            (moe.shexp_gate.kind, moe.shexp_up.kind),
            (Qwen4QuantKind::Q8_0, Qwen4QuantKind::Q8_0)
                | (Qwen4QuantKind::Q4_0, Qwen4QuantKind::Q4_0)
        );
        // Concurrent stage: router GEMV + shared-expert gate/up projections (all read `cur`).
        self.encode_f32_gemv(
            encoder,
            &self.scratch.cur,
            &moe.router_w,
            &self.scratch.moe_router_logits,
            c.num_experts,
            c.hidden_size,
        );
        if fused_shexp_gu {
            let pso = if moe.shexp_gate.kind == Qwen4QuantKind::Q4_0 {
                &self.psos.shexp_gate_up_q4_0
            } else {
                &self.psos.shexp_gate_up_q8_0
            };
            let shexp_p = Q4rGemvParams {
                in_dim: moe.shexp_gate.cols as u32,
                out_dim: moe.shexp_gate.rows as u32,
                blocks_per_row: (moe.shexp_gate.cols / 32) as u32,
                _pad: 0,
            };
            encode_dispatch(
                encoder,
                pso,
                &[
                    &self.scratch.cur,
                    &moe.shexp_gate.buf,
                    &moe.shexp_up.buf,
                    &self.scratch.shexp_hidden,
                ],
                Some((
                    core::ptr::from_ref(&shexp_p).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    4,
                )),
                mtl_sz(c.shared_ffn_dim.div_ceil(2), 1),
                mtl_sz(32, 2),
            );
        } else {
            self.encode_quant_gemv(
                encoder,
                &self.scratch.cur,
                &moe.shexp_gate,
                &self.scratch.shexp_gate_out,
            );
            self.encode_quant_gemv(
                encoder,
                &self.scratch.cur,
                &moe.shexp_up,
                &self.scratch.shexp_up_out,
            );
        }
        memory_barrier(encoder);

        let router_params = Q4aRouterParams {
            hidden_size: c.hidden_size as u32,
            num_experts: c.num_experts as u32,
            top_k: c.expert_top_k as u32,
            _pad: 0,
        };
        encode_dispatch(
            encoder,
            &self.psos.moe_router_topk,
            &[
                &self.scratch.moe_router_logits,
                &self.scratch.cur,
                &moe.shexp_gate_inp,
                &self.scratch.moe_top_ids,
                &self.scratch.moe_top_weights,
            ],
            Some((
                core::ptr::from_ref(&router_params).cast::<c_void>(),
                core::mem::size_of::<Q4aRouterParams>(),
                5,
            )),
            mtl_sz(1, 1),
            mtl_sz(256, 1),
        );
        if fused_shexp_gu {
            // Concurrent with `moe_router_topk` (1 TG): hides `shexp_down` on idle GPU cores!
            self.encode_quant_gemv(
                encoder,
                &self.scratch.shexp_hidden,
                &moe.shexp_down,
                &self.scratch.shexp_out,
            );
        } else {
            let shexp_vec = Q4aVecParams {
                count: c.shared_ffn_dim as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                &self.psos.swiglu_mul,
                &[
                    &self.scratch.shexp_gate_out,
                    &self.scratch.shexp_up_out,
                    &self.scratch.shexp_hidden,
                ],
                Some((
                    core::ptr::from_ref(&shexp_vec).cast::<c_void>(),
                    core::mem::size_of::<Q4aVecParams>(),
                    3,
                )),
                mtl_sz(c.shared_ffn_dim.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
        }
        memory_barrier(encoder);

        if !fused_shexp_gu {
            // Overlap `shexp_down` with Stage 3 (`moe_gate_up_swiglu`).
            self.encode_quant_gemv(
                encoder,
                &self.scratch.shexp_hidden,
                &moe.shexp_down,
                &self.scratch.shexp_out,
            );
        }
        if moe.gate_exps.kind == moe.up_exps.kind {
            let kind = moe.gate_exps.kind;
            let gu_params = Q4rMoeGateUpParams {
                in_dim: moe.gate_exps.cols as u32,
                ffn_dim: moe.gate_exps.rows as u32,
                blocks_per_row: (moe.gate_exps.cols / kind.block_elems()) as u32,
                top_k: c.expert_top_k as u32,
            };
            encode_dispatch(
                encoder,
                self.psos.moe_gate_up.get(kind),
                &[
                    &self.scratch.cur,
                    &moe.gate_exps.buf,
                    &moe.up_exps.buf,
                    &self.scratch.moe_top_ids,
                    &self.scratch.moe_hidden,
                ],
                Some((
                    core::ptr::from_ref(&gu_params).cast::<c_void>(),
                    core::mem::size_of::<Q4rMoeGateUpParams>(),
                    5,
                )),
                mtl_sz(c.expert_ffn_dim.div_ceil(2), c.expert_top_k),
                mtl_sz(32, 2),
            );
        } else {
            let g_kind = moe.gate_exps.kind;
            let g_params = Q4rMoeGateUpParams {
                in_dim: moe.gate_exps.cols as u32,
                ffn_dim: moe.gate_exps.rows as u32,
                blocks_per_row: (moe.gate_exps.cols / g_kind.block_elems()) as u32,
                top_k: c.expert_top_k as u32,
            };
            encode_dispatch(
                encoder,
                self.psos.moe_proj.get(g_kind),
                &[
                    &self.scratch.cur,
                    &moe.gate_exps.buf,
                    &self.scratch.moe_top_ids,
                    &self.scratch.moe_hidden,
                ],
                Some((
                    core::ptr::from_ref(&g_params).cast::<c_void>(),
                    core::mem::size_of::<Q4rMoeGateUpParams>(),
                    4,
                )),
                mtl_sz(c.expert_ffn_dim.div_ceil(4), c.expert_top_k),
                mtl_sz(32, 4),
            );
            let u_kind = moe.up_exps.kind;
            let u_params = Q4rMoeGateUpParams {
                in_dim: moe.up_exps.cols as u32,
                ffn_dim: moe.up_exps.rows as u32,
                blocks_per_row: (moe.up_exps.cols / u_kind.block_elems()) as u32,
                top_k: c.expert_top_k as u32,
            };
            encode_dispatch(
                encoder,
                self.psos.moe_proj.get(u_kind),
                &[
                    &self.scratch.cur,
                    &moe.up_exps.buf,
                    &self.scratch.moe_top_ids,
                    &self.scratch.moe_up_tmp,
                ],
                Some((
                    core::ptr::from_ref(&u_params).cast::<c_void>(),
                    core::mem::size_of::<Q4rMoeGateUpParams>(),
                    4,
                )),
                mtl_sz(c.expert_ffn_dim.div_ceil(4), c.expert_top_k),
                mtl_sz(32, 4),
            );
            memory_barrier(encoder);
            let total_act = c.expert_top_k * c.expert_ffn_dim;
            let vec_p = Q4aVecParams {
                count: total_act as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            encode_dispatch(
                encoder,
                &self.psos.swiglu_mul,
                &[
                    &self.scratch.moe_hidden,
                    &self.scratch.moe_up_tmp,
                    &self.scratch.moe_hidden,
                ],
                Some((
                    core::ptr::from_ref(&vec_p).cast::<c_void>(),
                    core::mem::size_of::<Q4aVecParams>(),
                    3,
                )),
                mtl_sz(total_act.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
        }
        memory_barrier(encoder);

        let d_kind = moe.down_exps.kind;
        let down_params = Q4rMoeDownParams {
            in_dim: moe.down_exps.cols as u32,
            out_dim: moe.down_exps.rows as u32,
            blocks_per_row: (moe.down_exps.cols / d_kind.block_elems()) as u32,
            top_k: (c.expert_top_k as u32) | ((c.hc_count as u32) << 16),
        };
        let down_tg_h = match d_kind {
            Qwen4QuantKind::Q4K
            | Qwen4QuantKind::Q5K
            | Qwen4QuantKind::Q6K
            | Qwen4QuantKind::Iq4Xs => 2,
            _ => 4,
        };
        encode_dispatch(
            encoder,
            self.psos.moe_down.get(d_kind),
            &[
                &self.scratch.moe_hidden,
                &moe.down_exps.buf,
                &self.scratch.moe_top_ids,
                &self.scratch.moe_top_weights,
                &self.scratch.block_out,
                &self.scratch.shexp_out,
                &self.scratch.hc_inject,
                res_hc,
            ],
            Some((
                core::ptr::from_ref(&down_params).cast::<c_void>(),
                core::mem::size_of::<Q4rMoeDownParams>(),
                8,
            )),
            mtl_sz(c.hidden_size.div_ceil(4), 1),
            mtl_sz(32, down_tg_h),
        );
        memory_barrier(encoder);
    }

    pub(crate) fn encode_decoder_layers(
        &self,
        encoder: &AnyObject,
        pos: usize,
        conv_step: usize,
        has_ple: bool,
    ) {
        let hc_count = self.config.hc_count;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                if has_ple {
                    self.encode_ple(encoder, ple, conv_step);
                }
            }
            self.encode_hc_mix(encoder, &layer.hc_attn, hc_count, &self.scratch.res_hc);
            match &layer.attn {
                GpuAttnLayer::DeltaNet(dn) => self.encode_deltanet(encoder, dn, conv_step),
                GpuAttnLayer::FullAttn(fa) => {
                    self.encode_full_attn(encoder, fa, pos, &self.scratch.res_hc);
                }
            }

            self.encode_hc_mix(encoder, &layer.hc_ffn, hc_count, &self.scratch.res_hc);
            self.encode_moe(encoder, &layer.moe, &self.scratch.res_hc);
        }
    }
}
