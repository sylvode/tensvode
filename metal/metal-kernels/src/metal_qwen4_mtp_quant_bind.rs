// Quantized GEMV/GEMM, Hyper-Connections, PLE, DeltaNet, Full-Attention, and MoE
// multi-token command-encoder binding helpers for `MetalResidentQwen4Session`.

impl MetalResidentQwen4Session {
        fn encode_quant_gemv_offset(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            x_off: usize,
            w: &GpuQuantMatrix,
            out: &ProtocolObject<dyn MTLBuffer>,
            out_off: usize,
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
            let pso = if w.kind == Qwen4QuantKind::Q4_0 { &self.psos.gemv_q4_0 } else { self.psos.gemv.get(w.kind) };
            encode_dispatch_offsets(
                encoder,
                pso,
                &[(x, x_off), (&w.buf, 0), (out, out_off)],
                Some((
                    core::ptr::from_ref(&params).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    3,
                )),
                mtl_sz(w.rows.div_ceil(4), 1),
                mtl_sz(32, tg_h),
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_f32_gemv_offset(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            x_off: usize,
            w: &ProtocolObject<dyn MTLBuffer>,
            out: &ProtocolObject<dyn MTLBuffer>,
            out_off: usize,
            rows: usize,
            cols: usize,
        ) {
            let params = Q4rGemvParams {
                in_dim: cols as u32,
                out_dim: rows as u32,
                blocks_per_row: cols as u32,
                _pad: 0,
            };
            encode_dispatch_offsets(
                encoder,
                self.psos.gemv.get(Qwen4QuantKind::F32),
                &[(x, x_off), (w, 0), (out, out_off)],
                Some((
                    core::ptr::from_ref(&params).cast::<c_void>(),
                    core::mem::size_of::<Q4rGemvParams>(),
                    3,
                )),
                mtl_sz(rows.div_ceil(4), 1),
                mtl_sz(32, 4),
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_quant_gemm_m(
            &self,
            encoder: &AnyObject,
            psos: &MtpPipelines,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &GpuQuantMatrix,
            out: &ProtocolObject<dyn MTLBuffer>,
            m: usize,
        ) {
            let f32_sz = core::mem::size_of::<f32>();
            if matches!(w.kind, Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0) {
                let pso = if w.kind == Qwen4QuantKind::Q4_0 { &psos.gemm_m_q4_0 } else { &psos.gemm_m_q8_0 };
                let mut start = 0usize;
                while start < m {
                    let chunk = (m - start).min(4);
                    let params = Q4mGemmMParams {
                        in_dim: w.cols as u32,
                        out_dim: w.rows as u32,
                        blocks_per_row: (w.cols / 32) as u32,
                        m_tokens: chunk as u32,
                    };
                    encode_dispatch_offsets(
                        encoder,
                        pso,
                        &[
                            (x, start * w.cols * f32_sz),
                            (&w.buf, 0),
                            (out, start * w.rows * f32_sz),
                        ],
                        Some((
                            core::ptr::from_ref(&params).cast::<c_void>(),
                            core::mem::size_of::<Q4mGemmMParams>(),
                            3,
                        )),
                        mtl_sz(w.rows.div_ceil(4), 1),
                        mtl_sz(32, 2),
                    );
                    start += chunk;
                }
            } else {
                for i in 0..m {
                    self.encode_quant_gemv_offset(
                        encoder,
                        x,
                        i * w.cols * f32_sz,
                        w,
                        out,
                        i * w.rows * f32_sz,
                    );
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_hc_combine_offset(
            &self,
            encoder: &AnyObject,
            res_hc: &ProtocolObject<dyn MTLBuffer>,
            res_off: usize,
            block_out: &ProtocolObject<dyn MTLBuffer>,
            blk_off: usize,
            inject: &ProtocolObject<dyn MTLBuffer>,
            inj_off: usize,
        ) {
            let c = &self.config;
            let hc_dim = c.hc_count * c.hidden_size;
            let hc_params = Q4aHcParams {
                hidden_size: c.hidden_size as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
            };
            encode_dispatch_offsets(
                encoder,
                &self.psos.hc_combine_add,
                &[(res_hc, res_off), (block_out, blk_off), (inject, inj_off)],
                Some((
                    core::ptr::from_ref(&hc_params).cast::<c_void>(),
                    core::mem::size_of::<Q4aHcParams>(),
                    3,
                )),
                mtl_sz(hc_dim.div_ceil(256), 1),
                mtl_sz(256, 1),
            );
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_quant_gemm_m_hc_combine(
            &self,
            encoder: &AnyObject,
            psos: &MtpPipelines,
            vm: &VerifyMScratch,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &GpuQuantMatrix,
            m: usize,
        ) {
            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let hc_dim = c.hc_count * c.hidden_size;
            if matches!(w.kind, Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0) {
                let pso = if w.kind == Qwen4QuantKind::Q4_0 { &psos.gemm_m_q4_0_hc_combine } else { &psos.gemm_m_q8_0_hc_combine };
                let mut start = 0usize;
                while start < m {
                    let chunk = (m - start).min(4);
                    let params = Q4mGemmMHcParams {
                        in_dim: w.cols as u32,
                        out_dim: w.rows as u32,
                        blocks_per_row: (w.cols / 32) as u32,
                        hc_count: c.hc_count as u32,
                        m_tokens: chunk as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    encode_dispatch_offsets(
                        encoder,
                        pso,
                        &[
                            (x, start * w.cols * f32_sz),
                            (&w.buf, 0),
                            (&vm.hc_inject, start * c.hc_count * f32_sz),
                            (&vm.res_hc, start * hc_dim * f32_sz),
                        ],
                        Some((
                            core::ptr::from_ref(&params).cast::<c_void>(),
                            core::mem::size_of::<Q4mGemmMHcParams>(),
                            4,
                        )),
                        mtl_sz(w.rows.div_ceil(4), 1),
                        mtl_sz(32, 2),
                    );
                    start += chunk;
                }
            } else {
                for i in 0..m {
                    self.encode_quant_gemv_offset(
                        encoder,
                        x,
                        i * w.cols * f32_sz,
                        w,
                        &vm.block_out,
                        i * w.rows * f32_sz,
                    );
                }
                memory_barrier(encoder);
                for i in 0..m {
                    self.encode_hc_combine_offset(
                        encoder,
                        &vm.res_hc,
                        i * hc_dim * f32_sz,
                        &vm.block_out,
                        i * c.hidden_size * f32_sz,
                        &vm.hc_inject,
                        i * c.hc_count * f32_sz,
                    );
                }
            }
        }

        fn encode_hc_mix_m(
            &self,
            encoder: &AnyObject,
            psos: &MtpPipelines,
            vm: &VerifyMScratch,
            hc: &GpuHcWeights,
            inject_rows: usize,
            m: usize,
        ) {
            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let hc_dim = c.hc_count * c.hidden_size;

            let norm_p = Q4mHcNormMParams {
                hidden_size: c.hidden_size as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                m_tokens: m as u32,
            };
            encode_dispatch(
                encoder,
                &psos.hc_grouped_rms_norm_m,
                &[&vm.res_hc, &hc.norm, &vm.hc_xn],
                Some((
                    core::ptr::from_ref(&norm_p).cast::<c_void>(),
                    core::mem::size_of::<Q4mHcNormMParams>(),
                    3,
                )),
                mtl_sz(c.hc_count, m),
                mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            let total_scale = c.hc_low_rank + inject_rows;
            if matches!(hc.down_inject.kind, Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0) {
                let pso = if hc.down_inject.kind == Qwen4QuantKind::Q4_0 { &psos.hc_down_silu_m_q4_0 } else { &psos.hc_down_silu_m_q8_0 };
                let mut start = 0usize;
                while start < m {
                    let chunk = (m - start).min(4);
                    let fused_p = Q4mHcDownSiluMParams {
                        in_dim: hc.down_inject.cols as u32,
                        n_lo: c.hc_low_rank as u32,
                        n_inj: inject_rows as u32,
                        blocks_per_row: (hc.down_inject.cols / 32) as u32,
                        inv_hc: 1.0_f32 / (c.hc_count as f32),
                        m_tokens: chunk as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    encode_dispatch_offsets(
                        encoder,
                        pso,
                        &[
                            (&vm.hc_xn, start * hc_dim * f32_sz),
                            (&hc.down_inject.buf, 0),
                            (&vm.hc_lo_silu, start * c.hc_low_rank * f32_sz),
                            (&vm.hc_inject, start * inject_rows * f32_sz),
                        ],
                        Some((
                            core::ptr::from_ref(&fused_p).cast::<c_void>(),
                            core::mem::size_of::<Q4mHcDownSiluMParams>(),
                            4,
                        )),
                        mtl_sz(total_scale.div_ceil(4), 1),
                        mtl_sz(32, 2),
                    );
                    start += chunk;
                }
            } else {
                for i in 0..m {
                    self.encode_quant_gemv_offset(
                        encoder,
                        &vm.hc_xn,
                        i * hc_dim * f32_sz,
                        &hc.down_inject,
                        &vm.hc_lo_inject,
                        i * total_scale * f32_sz,
                    );
                }
                memory_barrier(encoder);
                let scale_params = Q4aHcScaleParams {
                    n_lo: c.hc_low_rank as u32,
                    n_inj: inject_rows as u32,
                    inv_hc: 1.0_f32 / (c.hc_count as f32),
                    _pad: 0,
                };
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        &self.psos.hc_scale_silu,
                        &[
                            (&vm.hc_lo_inject, i * total_scale * f32_sz),
                            (&vm.hc_lo_silu, i * c.hc_low_rank * f32_sz),
                            (&vm.hc_inject, i * inject_rows * f32_sz),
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
            }
            memory_barrier(encoder);

            if matches!(hc.up.kind, Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0) {
                let pso = if hc.up.kind == Qwen4QuantKind::Q4_0 { &psos.hc_up_mix_m_q4_0 } else { &psos.hc_up_mix_m_q8_0 };
                let mut start = 0usize;
                while start < m {
                    let chunk = (m - start).min(4);
                    let up_p = Q4mHcUpMixMParams {
                        in_dim: hc.up.cols as u32,
                        hidden_size: c.hidden_size as u32,
                        hc_count: c.hc_count as u32,
                        blocks_per_row: (hc.up.cols / 32) as u32,
                        inv_hc: 1.0_f32 / (c.hc_count as f32),
                        m_tokens: chunk as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    encode_dispatch_offsets(
                        encoder,
                        pso,
                        &[
                            (&vm.hc_lo_silu, start * c.hc_low_rank * f32_sz),
                            (&hc.up.buf, 0),
                            (&vm.hc_xn, start * hc_dim * f32_sz),
                            (&vm.cur, start * c.hidden_size * f32_sz),
                        ],
                        Some((
                            core::ptr::from_ref(&up_p).cast::<c_void>(),
                            core::mem::size_of::<Q4mHcUpMixMParams>(),
                            4,
                        )),
                        mtl_sz(c.hidden_size.div_ceil(4), 1),
                        mtl_sz(32, 2),
                    );
                    start += chunk;
                }
            } else {
                for i in 0..m {
                    self.encode_quant_gemv_offset(
                        encoder,
                        &vm.hc_lo_silu,
                        i * c.hc_low_rank * f32_sz,
                        &hc.up,
                        &vm.hc_gate,
                        i * hc_dim * f32_sz,
                    );
                }
                memory_barrier(encoder);
                let hc_params = Q4aHcParams {
                    hidden_size: c.hidden_size as u32,
                    hc_count: c.hc_count as u32,
                    eps: c.rms_eps,
                    inv_hc: 1.0_f32 / (c.hc_count as f32),
                };
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        &self.psos.hc_mix_reduce,
                        &[
                            (&vm.hc_xn, i * hc_dim * f32_sz),
                            (&vm.hc_gate, i * hc_dim * f32_sz),
                            (&vm.cur, i * c.hidden_size * f32_sz),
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
            }
            memory_barrier(encoder);
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_ple_on_offset(
            &self,
            encoder: &AnyObject,
            ple: &GpuPleLayer,
            conv_step: usize,
            ple_emb: &ProtocolObject<dyn MTLBuffer>,
            ple_off: usize,
            res_hc: &ProtocolObject<dyn MTLBuffer>,
            res_off: usize,
        ) {
            let c = &self.config;
            let hc_dim = c.hc_count * c.hidden_size;
            self.encode_f32_gemv_offset(
                encoder,
                ple_emb,
                ple_off,
                &ple.key,
                &self.scratch.ple_key_out,
                0,
                hc_dim,
                ple.in_dim,
            );
            self.encode_f32_gemv_offset(
                encoder,
                ple_emb,
                ple_off,
                &ple.value,
                &self.scratch.ple_val_out,
                0,
                c.hidden_size,
                ple.in_dim,
            );
            memory_barrier(encoder);

            let hc_params = Q4aHcParams {
                hidden_size: c.hidden_size as u32, hc_count: c.hc_count as u32,
                eps: c.rms_eps, inv_hc: 1.0_f32 / (c.hc_count as f32),
            };
            encode_dispatch_offsets(
                encoder, &self.psos.ple_gate_and_norm,
                &[
                    (res_hc, res_off), (&self.scratch.ple_key_out, 0), (&self.scratch.ple_val_out, 0),
                    (&ple.norm_key, 0), (&ple.norm_query, 0), (&ple.norm_conv, 0),
                    (&self.scratch.ple_gated, 0), (&self.scratch.ple_normed, 0),
                ],
                Some((core::ptr::from_ref(&hc_params).cast::<c_void>(), core::mem::size_of::<Q4aHcParams>(), 8)),
                mtl_sz(c.hc_count, 1), mtl_sz(256, 1),
            );
            memory_barrier(encoder);

            let hist_steps = c.ple_conv_kernel.saturating_sub(1) * c.ple_conv_dilation.max(1);
            let conv_params = Q4aPleConvParams {
                channels: hc_dim as u32, kernel_size: c.ple_conv_kernel as u32,
                dilation: c.ple_conv_dilation.max(1) as u32, hist_steps: hist_steps as u32,
                step_idx: conv_step as u32, _pad0: 0, _pad1: 0, _pad2: 0,
            };
            encode_dispatch_offsets(
                encoder, &self.psos.ple_dilated_conv_add,
                &[
                    (res_hc, res_off), (&self.scratch.ple_gated, 0), (&self.scratch.ple_normed, 0),
                    (&ple.conv1d, 0), (&ple.conv_hist, 0),
                ],
                Some((core::ptr::from_ref(&conv_params).cast::<c_void>(), core::mem::size_of::<Q4aPleConvParams>(), 5)),
                mtl_sz(hc_dim.div_ceil(256), 1), mtl_sz(256, 1),
            );
            memory_barrier(encoder);
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_deltanet_m(
            &self,
            encoder: &AnyObject,
            psos: &MtpPipelines,
            vm: &VerifyMScratch,
            dn: &GpuDeltaNetLayer,
            snapshot_dn_idx: Option<usize>,
            conv_step0: usize,
            m: usize,
        ) {
            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
            let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
            let conv_ch = 2 * k_total + v_total;
            let qkv_z_stride = (conv_ch + v_total) * f32_sz;
            let ba_stride = (2 * c.deltanet_num_v_heads) * f32_sz;
            let out_stride = v_total * f32_sz;

            // M-batched input projections (read qkv_gate and beta_alpha ONCE).
            self.encode_quant_gemm_m(encoder, psos, &vm.cur, &dn.qkv_gate, &vm.dn_qkv_z, m);
            self.encode_quant_gemm_m(encoder, psos, &vm.cur, &dn.beta_alpha, &vm.dn_ba, m);
            memory_barrier(encoder);

            let hist_steps = c.deltanet_conv_kernel.saturating_sub(1);
            let tg_width = if (c.deltanet_k_dim == 128 && c.deltanet_v_dim == 128)
                || c.deltanet_v_dim > 128
                || c.deltanet_k_dim > 128
            {
                256
            } else {
                128
            };

            let mut start = 0usize;
            while start < m {
                let chunk = (m - start).min(4);
                if chunk >= 2 {
                    let (do_snap, snap_h0, snap_h1, snap_h2, snap_s0, snap_s1, snap_s2) =
                        match snapshot_dn_idx {
                            Some(dn_idx) => (
                                1u32,
                                &*vm.snap_dn_conv_hist[start][dn_idx],
                                if chunk > 2 { &*vm.snap_dn_conv_hist[start + 1][dn_idx] } else { &*dn.conv_hist },
                                if chunk > 3 { &*vm.snap_dn_conv_hist[start + 2][dn_idx] } else { &*dn.conv_hist },
                                &*vm.snap_dn_states[start][dn_idx],
                                if chunk > 2 { &*vm.snap_dn_states[start + 1][dn_idx] } else { &*dn.state },
                                if chunk > 3 { &*vm.snap_dn_states[start + 2][dn_idx] } else { &*dn.state },
                            ),
                            None => (
                                0u32,
                                &*dn.conv_hist, &*dn.conv_hist, &*dn.conv_hist,
                                &*dn.state, &*dn.state, &*dn.state,
                            ),
                        };
                    let conv_m_p = Q4mConvMTokParams {
                        channels: conv_ch as u32, kernel_size: c.deltanet_conv_kernel as u32,
                        hist_steps: hist_steps as u32, step_idx0: (conv_step0 + start) as u32,
                        do_snap, m_tokens: chunk as u32, qkv_z_stride_elems: (conv_ch + v_total) as u32,
                        _pad0: 0,
                    };
                    encode_dispatch_offsets(
                        encoder, &psos.conv1d_silu_mtok_snap,
                        &[
                            (&vm.dn_qkv_z, start * qkv_z_stride), (&dn.conv1d, 0), (&dn.conv_hist, 0),
                            (&vm.dn_qkv_conv, 0), (snap_h0, 0), (snap_h1, 0), (snap_h2, 0),
                        ],
                        Some((core::ptr::from_ref(&conv_m_p).cast::<c_void>(), core::mem::size_of::<Q4mConvMTokParams>(), 7)),
                        mtl_sz(conv_ch.div_ceil(256), 1), mtl_sz(256, 1),
                    );
                    memory_barrier(encoder);
                    let boundary_snap = snapshot_dn_idx.filter(|_| start + chunk < m);
                    if let Some(dn_idx) = boundary_snap {
                        encode_copy_f32(
                            encoder, &psos.copy_f32, &dn.conv_hist,
                            &vm.snap_dn_conv_hist[start + chunk - 1][dn_idx], dn.conv_hist_bytes,
                        );
                    }
                    let dn_m_p = Q4mDeltaNetMTokParams {
                        num_k_heads: c.deltanet_num_k_heads as u32, num_v_heads: c.deltanet_num_v_heads as u32,
                        k_dim: c.deltanet_k_dim as u32, v_dim: c.deltanet_v_dim as u32,
                        conv_channels: conv_ch as u32, eps: c.rms_eps, do_snap, m_tokens: chunk as u32,
                        qkv_z_stride_elems: (conv_ch + v_total) as u32,
                        ba_stride_elems: (2 * c.deltanet_num_v_heads) as u32,
                        out_stride_elems: v_total as u32, _pad0: 0,
                    };
                    encode_dispatch_offsets(
                        encoder, &psos.deltanet_fused_mtok_snap,
                        &[
                            (&vm.dn_qkv_conv, 0), (&vm.dn_qkv_z, start * qkv_z_stride), (&vm.dn_ba, start * ba_stride),
                            (&dn.ssm_a, 0), (&dn.dt_bias, 0), (&dn.ssm_norm, 0), (&dn.state, 0),
                            (&vm.dn_out, start * out_stride), (snap_s0, 0), (snap_s1, 0), (snap_s2, 0),
                        ],
                        Some((core::ptr::from_ref(&dn_m_p).cast::<c_void>(), core::mem::size_of::<Q4mDeltaNetMTokParams>(), 11)),
                        mtl_sz(c.deltanet_num_v_heads, 1), mtl_sz(tg_width, 1),
                    );
                    memory_barrier(encoder);
                    if let Some(dn_idx) = boundary_snap {
                        // Overlaps with the next chunk's `conv1d_silu` (barrier precedes next `deltanet`).
                        encode_copy_f32(
                            encoder, &psos.copy_f32, &dn.state,
                            &vm.snap_dn_states[start + chunk - 1][dn_idx], dn.state_bytes,
                        );
                    }
                } else {
                    let i = start;
                    let dn_params = Q4aDeltaNetParams {
                        num_k_heads: c.deltanet_num_k_heads as u32, num_v_heads: c.deltanet_num_v_heads as u32,
                        k_dim: c.deltanet_k_dim as u32, v_dim: c.deltanet_v_dim as u32,
                        conv_channels: conv_ch as u32, eps: c.rms_eps, _pad0: 0, _pad1: 0,
                    };
                    let conv_p = Q4aPleConvParams {
                        channels: conv_ch as u32, kernel_size: c.deltanet_conv_kernel as u32,
                        dilation: 1, hist_steps: hist_steps as u32,
                        step_idx: (conv_step0 + i) as u32, _pad0: 0, _pad1: 0, _pad2: 0,
                    };
                    encode_dispatch_offsets(
                        encoder, &self.psos.deltanet_conv1d_silu,
                        &[
                            (&vm.dn_qkv_z, i * qkv_z_stride), (&dn.conv1d, 0),
                            (&dn.conv_hist, 0), (&self.scratch.dn_qkv_conv, 0),
                        ],
                        Some((core::ptr::from_ref(&conv_p).cast::<c_void>(), core::mem::size_of::<Q4aPleConvParams>(), 4)),
                        mtl_sz(conv_ch.div_ceil(256), 1), mtl_sz(256, 1),
                    );
                    memory_barrier(encoder);
                    if let Some(dn_idx) = snapshot_dn_idx.filter(|_| i + 1 < m) {
                        encode_copy_f32(
                            encoder, &psos.copy_f32, &dn.conv_hist,
                            &vm.snap_dn_conv_hist[i][dn_idx], dn.conv_hist_bytes,
                        );
                        encode_dispatch_offsets(
                            encoder, &psos.deltanet_step_snap,
                            &[
                                (&self.scratch.dn_qkv_conv, 0), (&vm.dn_qkv_z, i * qkv_z_stride),
                                (&vm.dn_ba, i * ba_stride), (&dn.ssm_a, 0), (&dn.dt_bias, 0),
                                (&dn.ssm_norm, 0), (&dn.state, 0), (&vm.dn_out, i * out_stride),
                                (&vm.snap_dn_states[i][dn_idx], 0),
                            ],
                            Some((core::ptr::from_ref(&dn_params).cast::<c_void>(), core::mem::size_of::<Q4aDeltaNetParams>(), 9)),
                            mtl_sz(c.deltanet_num_v_heads, 1), mtl_sz(tg_width, 1),
                        );
                    } else {
                        encode_dispatch_offsets(
                            encoder, &self.psos.deltanet_fused_step,
                            &[
                                (&self.scratch.dn_qkv_conv, 0), (&vm.dn_qkv_z, i * qkv_z_stride),
                                (&vm.dn_ba, i * ba_stride), (&dn.ssm_a, 0), (&dn.dt_bias, 0),
                                (&dn.ssm_norm, 0), (&dn.state, 0), (&vm.dn_out, i * out_stride),
                            ],
                            Some((core::ptr::from_ref(&dn_params).cast::<c_void>(), core::mem::size_of::<Q4aDeltaNetParams>(), 8)),
                            mtl_sz(c.deltanet_num_v_heads, 1), mtl_sz(tg_width, 1),
                        );
                    }
                    memory_barrier(encoder);
                }
                start += chunk;
            }

            // M-batched ssm_out + HC combine (reads ssm_out ONCE).
            self.encode_quant_gemm_m_hc_combine(encoder, psos, vm, &vm.dn_out, &dn.ssm_out, m);
            memory_barrier(encoder);
        }

        fn encode_full_attn_m(
            &self,
            encoder: &AnyObject,
            psos: &MtpPipelines,
            vm: &VerifyMScratch,
            fa: &GpuFullAttnLayer,
            pos0: usize,
            m: usize,
        ) {
            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let q_total = c.full_attn_heads * c.full_attn_head_dim;
            let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
            let q_full_stride = fa.wq.rows * f32_sz;
            let kv_stride = kv_total * f32_sz;
            let ctx_stride = q_total * f32_sz;

            // M-batched Q/K/V projections (read wq, wk, wv ONCE).
            self.encode_quant_gemm_m(encoder, psos, &vm.cur, &fa.wq, &vm.gqa_q_full, m);
            self.encode_quant_gemm_m(encoder, psos, &vm.cur, &fa.wk, &vm.gqa_k_cur, m);
            self.encode_quant_gemm_m(encoder, psos, &vm.cur, &fa.wv, &vm.gqa_v_cur, m);
            memory_barrier(encoder);

            let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256);
            let mut start = 0usize;
            while start < m {
                let chunk = (m - start).min(4);
                let chunk_pos0 = pos0 + start;
                if chunk >= 2 {
                    let gqa_m_p = Q4mGqaMTokParams {
                        num_q_heads: c.full_attn_heads as u32, num_kv_heads: c.full_attn_kv_heads as u32,
                        head_dim: c.full_attn_head_dim as u32, rotary_dim: c.partial_rotary_dim as u32,
                        pos0: chunk_pos0 as u32, max_seq_len: c.max_seq_len as u32,
                        fused_q_gate: u32::from(fa.fused_q_gate), eps: c.rms_eps, rope_theta: c.rope_theta,
                        q_full_stride_elems: fa.wq.rows as u32, kv_stride_elems: kv_total as u32,
                        q_stride_elems: q_total as u32, m_tokens: chunk as u32, _pad0: 0, _pad1: 0, _pad2: 0,
                    };
                    encode_dispatch_offsets(
                        encoder, &psos.gqa_qknorm_rope_kv_mtok,
                        &[
                            (&vm.gqa_q_full, start * q_full_stride), (&vm.gqa_k_cur, start * kv_stride),
                            (&vm.gqa_v_cur, start * kv_stride), (&fa.q_norm, 0), (&fa.k_norm, 0),
                            (&vm.gqa_q_rot, 0), (&vm.gqa_q_gate, 0), (&fa.k_cache, 0), (&fa.v_cache, 0),
                        ],
                        Some((core::ptr::from_ref(&gqa_m_p).cast::<c_void>(), core::mem::size_of::<Q4mGqaMTokParams>(), 9)),
                        mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, chunk), mtl_sz(qk_tg, 1),
                    );
                    memory_barrier(encoder);
                    if chunk_pos0 >= 256 {
                        self.encode_gqa_splitkv_m(
                            encoder, psos, vm, fa, &vm.gqa_q_rot, &vm.gqa_q_gate,
                            &gqa_m_p, start * ctx_stride,
                        );
                    } else {
                        encode_dispatch_offsets(
                            encoder, &psos.gqa_decode_attn_mtok,
                            &[
                                (&vm.gqa_q_rot, 0), (&vm.gqa_q_gate, 0),
                                (&fa.k_cache, 0), (&fa.v_cache, 0), (&vm.gqa_ctx, start * ctx_stride),
                            ],
                            Some((core::ptr::from_ref(&gqa_m_p).cast::<c_void>(), core::mem::size_of::<Q4mGqaMTokParams>(), 5)),
                            mtl_sz(c.full_attn_heads, 1), mtl_sz(128, 1),
                        );
                    }
                    memory_barrier(encoder);
                } else {
                    let gqa_p = Q4aGqaParams {
                        num_q_heads: c.full_attn_heads as u32, num_kv_heads: c.full_attn_kv_heads as u32,
                        head_dim: c.full_attn_head_dim as u32, rotary_dim: c.partial_rotary_dim as u32,
                        pos: chunk_pos0 as u32, max_seq_len: c.max_seq_len as u32,
                        fused_q_gate: u32::from(fa.fused_q_gate), eps: c.rms_eps, rope_theta: c.rope_theta,
                        _pad0: 0, _pad1: 0, _pad2: 0,
                    };
                    encode_dispatch_offsets(
                        encoder, &self.psos.gqa_qknorm_rope_kv,
                        &[
                            (&vm.gqa_q_full, start * q_full_stride), (&vm.gqa_k_cur, start * kv_stride),
                            (&vm.gqa_v_cur, start * kv_stride), (&fa.q_norm, 0), (&fa.k_norm, 0),
                            (&self.scratch.gqa_q_rot, 0), (&self.scratch.gqa_q_gate, 0),
                            (&fa.k_cache, 0), (&fa.v_cache, 0),
                        ],
                        Some((core::ptr::from_ref(&gqa_p).cast::<c_void>(), core::mem::size_of::<Q4aGqaParams>(), 9)),
                        mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, 1), mtl_sz(qk_tg, 1),
                    );
                    memory_barrier(encoder);
                    if chunk_pos0 >= 256 {
                        let sp_p = Q4mGqaMTokParams {
                            num_q_heads: c.full_attn_heads as u32, num_kv_heads: c.full_attn_kv_heads as u32,
                            head_dim: c.full_attn_head_dim as u32, rotary_dim: c.partial_rotary_dim as u32,
                            pos0: chunk_pos0 as u32, max_seq_len: c.max_seq_len as u32,
                            fused_q_gate: u32::from(fa.fused_q_gate), eps: c.rms_eps, rope_theta: c.rope_theta,
                            q_full_stride_elems: fa.wq.rows as u32, kv_stride_elems: kv_total as u32,
                            q_stride_elems: q_total as u32, m_tokens: 1, _pad0: 0, _pad1: 0, _pad2: 0,
                        };
                        self.encode_gqa_splitkv_m(
                            encoder, psos, vm, fa, &self.scratch.gqa_q_rot,
                            &self.scratch.gqa_q_gate, &sp_p, start * ctx_stride,
                        );
                    } else {
                        encode_dispatch_offsets(
                            encoder, &self.psos.gqa_decode_attn,
                            &[
                                (&self.scratch.gqa_q_rot, 0), (&self.scratch.gqa_q_gate, 0),
                                (&fa.k_cache, 0), (&fa.v_cache, 0), (&vm.gqa_ctx, start * ctx_stride),
                            ],
                            Some((core::ptr::from_ref(&gqa_p).cast::<c_void>(), core::mem::size_of::<Q4aGqaParams>(), 5)),
                            mtl_sz(c.full_attn_heads, 1), mtl_sz(128, 1),
                        );
                    }
                    memory_barrier(encoder);
                }
                start += chunk;
            }

            // M-batched wo + HC combine (reads wo ONCE).
            self.encode_quant_gemm_m_hc_combine(encoder, psos, vm, &vm.gqa_ctx, &fa.wo, m);
            memory_barrier(encoder);
        }

        fn encode_sparse_moe_m(
            &self,
            encoder: &AnyObject,
            vm: &VerifyMScratch,
            moe: &GpuMoeLayer,
            m: usize,
        ) {
            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let cur_stride = c.hidden_size * f32_sz;
            let ids_stride = c.expert_top_k * u32_sz;
            let tw_stride = (c.expert_top_k + 1) * f32_sz;
            let hid_stride = c.expert_top_k * c.expert_ffn_dim * f32_sz;

            if moe.gate_exps.kind == moe.up_exps.kind {
                let kind = moe.gate_exps.kind;
                let gu_params = Q4rMoeGateUpParams {
                    in_dim: moe.gate_exps.cols as u32,
                    ffn_dim: moe.gate_exps.rows as u32,
                    blocks_per_row: (moe.gate_exps.cols / kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                // Launch all M tokens' gate_up_swiglu concurrently (disjoint outputs).
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        self.psos.moe_gate_up.get(kind),
                        &[
                            (&vm.cur, i * cur_stride),
                            (&moe.gate_exps.buf, 0),
                            (&moe.up_exps.buf, 0),
                            (&vm.moe_top_ids, i * ids_stride),
                            (&vm.moe_hidden, i * hid_stride),
                        ],
                        Some((
                            core::ptr::from_ref(&gu_params).cast::<c_void>(),
                            core::mem::size_of::<Q4rMoeGateUpParams>(),
                            5,
                        )),
                        mtl_sz(c.expert_ffn_dim.div_ceil(2), c.expert_top_k),
                        mtl_sz(32, 2),
                    );
                }
            } else {
                let g_kind = moe.gate_exps.kind;
                let g_params = Q4rMoeGateUpParams {
                    in_dim: moe.gate_exps.cols as u32,
                    ffn_dim: moe.gate_exps.rows as u32,
                    blocks_per_row: (moe.gate_exps.cols / g_kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                let u_kind = moe.up_exps.kind;
                let u_params = Q4rMoeGateUpParams {
                    in_dim: moe.up_exps.cols as u32,
                    ffn_dim: moe.up_exps.rows as u32,
                    blocks_per_row: (moe.up_exps.cols / u_kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32,
                };
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        self.psos.moe_proj.get(g_kind),
                        &[
                            (&vm.cur, i * cur_stride),
                            (&moe.gate_exps.buf, 0),
                            (&vm.moe_top_ids, i * ids_stride),
                            (&vm.moe_hidden, i * hid_stride),
                        ],
                        Some((
                            core::ptr::from_ref(&g_params).cast::<c_void>(),
                            core::mem::size_of::<Q4rMoeGateUpParams>(),
                            4,
                        )),
                        mtl_sz(c.expert_ffn_dim.div_ceil(4), c.expert_top_k),
                        mtl_sz(32, 4),
                    );
                    encode_dispatch_offsets(
                        encoder,
                        self.psos.moe_proj.get(u_kind),
                        &[
                            (&vm.cur, i * cur_stride),
                            (&moe.up_exps.buf, 0),
                            (&vm.moe_top_ids, i * ids_stride),
                            (&vm.moe_up_tmp, i * hid_stride),
                        ],
                        Some((
                            core::ptr::from_ref(&u_params).cast::<c_void>(),
                            core::mem::size_of::<Q4rMoeGateUpParams>(),
                            4,
                        )),
                        mtl_sz(c.expert_ffn_dim.div_ceil(4), c.expert_top_k),
                        mtl_sz(32, 4),
                    );
                }
                memory_barrier(encoder);
                let total_act = c.expert_top_k * c.expert_ffn_dim;
                let vec_p = Q4aVecParams {
                    count: total_act as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        &self.psos.swiglu_mul,
                        &[
                            (&vm.moe_hidden, i * hid_stride),
                            (&vm.moe_up_tmp, i * hid_stride),
                            (&vm.moe_hidden, i * hid_stride),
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
            let inj_stride = c.hc_count * f32_sz;
            let hc_dim_bytes = c.hc_count * c.hidden_size * f32_sz;
            // Launch all M tokens' fused moe_down_sum + shexp_add + hc_combine concurrently.
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    self.psos.moe_down.get(d_kind),
                    &[
                        (&vm.moe_hidden, i * hid_stride),
                        (&moe.down_exps.buf, 0),
                        (&vm.moe_top_ids, i * ids_stride),
                        (&vm.moe_top_weights, i * tw_stride),
                        (&vm.block_out, i * cur_stride),
                        (&vm.shexp_out, i * cur_stride),
                        (&vm.hc_inject, i * inj_stride),
                        (&vm.res_hc, i * hc_dim_bytes),
                    ],
                    Some((
                        core::ptr::from_ref(&down_params).cast::<c_void>(),
                        core::mem::size_of::<Q4rMoeDownParams>(),
                        8,
                    )),
                    mtl_sz(c.hidden_size.div_ceil(4), 1),
                    mtl_sz(32, down_tg_h),
                );
            }
            memory_barrier(encoder);
        }

        fn encode_moe_m(
            &self,
            encoder: &AnyObject,
            psos: &MtpPipelines,
            vm: &VerifyMScratch,
            moe: &GpuMoeLayer,
            m: usize,
        ) {
            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let cur_stride = c.hidden_size * f32_sz;
            let router_stride = c.num_experts * f32_sz;
            let ids_stride = c.expert_top_k * u32_sz;
            let tw_stride = (c.expert_top_k + 1) * f32_sz;
            let shexp_stride = c.shared_ffn_dim * f32_sz;
            let fused_shexp_gu = matches!(
                (moe.shexp_gate.kind, moe.shexp_up.kind),
                (Qwen4QuantKind::Q8_0, Qwen4QuantKind::Q8_0)
                    | (Qwen4QuantKind::Q4_0, Qwen4QuantKind::Q4_0)
            );

            // Concurrent stage: M router GEMVs + M-batched shared-expert gate/up.
            for i in 0..m {
                self.encode_f32_gemv_offset(
                    encoder,
                    &vm.cur,
                    i * cur_stride,
                    &moe.router_w,
                    &vm.moe_router_logits,
                    i * router_stride,
                    c.num_experts,
                    c.hidden_size,
                );
            }
            if fused_shexp_gu {
                let pso = if moe.shexp_gate.kind == Qwen4QuantKind::Q4_0 { &psos.shexp_gate_up_m_q4_0 } else { &psos.shexp_gate_up_m_q8_0 };
                let mut start = 0usize;
                while start < m {
                    let chunk = (m - start).min(4);
                    let shexp_p = Q4mGemmMParams {
                        in_dim: moe.shexp_gate.cols as u32,
                        out_dim: moe.shexp_gate.rows as u32,
                        blocks_per_row: (moe.shexp_gate.cols / 32) as u32,
                        m_tokens: chunk as u32,
                    };
                    encode_dispatch_offsets(
                        encoder,
                        pso,
                        &[
                            (&vm.cur, start * cur_stride),
                            (&moe.shexp_gate.buf, 0),
                            (&moe.shexp_up.buf, 0),
                            (&vm.shexp_hidden, start * shexp_stride),
                        ],
                        Some((
                            core::ptr::from_ref(&shexp_p).cast::<c_void>(),
                            core::mem::size_of::<Q4mGemmMParams>(),
                            4,
                        )),
                        mtl_sz(c.shared_ffn_dim.div_ceil(2), 1),
                        mtl_sz(32, 2),
                    );
                    start += chunk;
                }
            } else {
                self.encode_quant_gemm_m(
                    encoder,
                    psos,
                    &vm.cur,
                    &moe.shexp_gate,
                    &vm.shexp_gate_out,
                    m,
                );
                self.encode_quant_gemm_m(
                    encoder,
                    psos,
                    &vm.cur,
                    &moe.shexp_up,
                    &vm.shexp_up_out,
                    m,
                );
            }
            memory_barrier(encoder);

            let dedup_psos: Option<(&MtlPso, &MtlPso)> =
                if std::env::var("TV_QWEN4_DEDUP_MOE").as_deref() == Ok("1")
                    && (2..=8).contains(&m)
                    && m * c.expert_top_k <= 128
                    && moe.gate_exps.kind == moe.up_exps.kind
                {
                    psos.moe_gate_up_dedup(moe.gate_exps.kind)
                        .zip(psos.moe_down_dedup(moe.down_exps.kind))
                } else {
                    None
                };

            let router_params = Q4aRouterParams {
                hidden_size: c.hidden_size as u32,
                num_experts: c.num_experts as u32,
                top_k: c.expert_top_k as u32,
                _pad: 0,
            };
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.moe_router_topk,
                    &[
                        (&vm.moe_router_logits, i * router_stride),
                        (&vm.cur, i * cur_stride),
                        (&moe.shexp_gate_inp, 0),
                        (&vm.moe_top_ids, i * ids_stride),
                        (&vm.moe_top_weights, i * tw_stride),
                    ],
                    Some((
                        core::ptr::from_ref(&router_params).cast::<c_void>(),
                        core::mem::size_of::<Q4aRouterParams>(),
                        5,
                    )),
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
            }
            if fused_shexp_gu && dedup_psos.is_none() {
                // Concurrent with `moe_router_topk`: hides `shexp_down` on idle GPU cores!
                self.encode_quant_gemm_m(encoder, psos, &vm.shexp_hidden, &moe.shexp_down, &vm.shexp_out, m);
            } else if !fused_shexp_gu {
                let shexp_vec = Q4aVecParams {
                    count: c.shared_ffn_dim as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                for i in 0..m {
                    encode_dispatch_offsets(
                        encoder,
                        &self.psos.swiglu_mul,
                        &[
                            (&vm.shexp_gate_out, i * shexp_stride),
                            (&vm.shexp_up_out, i * shexp_stride),
                            (&vm.shexp_hidden, i * shexp_stride),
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
            }
            memory_barrier(encoder);

            // Use branchless concurrent per-token MoE with fused `shexp_add + hc_combine` epilogue
            // (zero local-array register spill; M5 Max L2 cache deduplicates shared experts).
            if let Some((gu_pso, dn_pso)) = dedup_psos {
                let max_u = m * c.expert_top_k;
                let dedup_p = Q4mDedupParams {
                    m_tokens: m as u32, top_k: c.expert_top_k as u32, max_unique: max_u as u32, _pad: 0,
                };
                encode_dispatch(
                    encoder,
                    &psos.dedup_experts,
                    &[
                        &vm.moe_top_ids, &vm.moe_top_weights, &vm.moe_uniq_eids,
                        &vm.moe_uniq_mask, &vm.moe_uniq_slot, &vm.moe_uniq_weight, &vm.moe_uniq_count,
                    ],
                    Some((core::ptr::from_ref(&dedup_p).cast::<c_void>(), core::mem::size_of::<Q4mDedupParams>(), 7)),
                    mtl_sz(1, 1),
                    mtl_sz(32, 1),
                );
                memory_barrier(encoder);
                let gu_p = Q4mMoeGateUpDedupParams {
                    in_dim: moe.gate_exps.cols as u32, ffn_dim: moe.gate_exps.rows as u32,
                    blocks_per_row: (moe.gate_exps.cols / moe.gate_exps.kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32, m_tokens: m as u32, max_unique: max_u as u32,
                    _pad0: 0, _pad1: 0,
                };
                encode_dispatch(
                    encoder,
                    gu_pso,
                    &[
                        &vm.cur, &moe.gate_exps.buf, &moe.up_exps.buf, &vm.moe_uniq_eids,
                        &vm.moe_uniq_mask, &vm.moe_uniq_slot, &vm.moe_uniq_count, &vm.moe_hidden,
                    ],
                    Some((core::ptr::from_ref(&gu_p).cast::<c_void>(), core::mem::size_of::<Q4mMoeGateUpDedupParams>(), 8)),
                    mtl_sz(c.expert_ffn_dim.div_ceil(2), max_u),
                    mtl_sz(32, 2),
                );
                memory_barrier(encoder);
                let dn_p = Q4mMoeDownDedupParams {
                    in_dim: moe.down_exps.cols as u32, out_dim: moe.down_exps.rows as u32,
                    blocks_per_row: (moe.down_exps.cols / moe.down_exps.kind.block_elems()) as u32,
                    top_k: c.expert_top_k as u32, m_tokens: m as u32, max_unique: max_u as u32,
                    _pad0: 0, _pad1: 0,
                };
                encode_dispatch(
                    encoder,
                    dn_pso,
                    &[
                        &vm.moe_hidden, &moe.down_exps.buf, &vm.moe_uniq_eids, &vm.moe_uniq_mask,
                        &vm.moe_uniq_slot, &vm.moe_uniq_weight, &vm.moe_uniq_count, &vm.block_out,
                    ],
                    Some((core::ptr::from_ref(&dn_p).cast::<c_void>(), core::mem::size_of::<Q4mMoeDownDedupParams>(), 8)),
                    mtl_sz(c.hidden_size.div_ceil(4), 1),
                    mtl_sz(32, 2),
                );
                memory_barrier(encoder);

                // M-batched shared-expert down + FFN combine + HC combine (dedup path).
                if matches!(moe.shexp_down.kind, Qwen4QuantKind::Q8_0 | Qwen4QuantKind::Q4_0) {
                    let pso = if moe.shexp_down.kind == Qwen4QuantKind::Q4_0 { &psos.shexp_down_ffn_combine_m_q4_0 } else { &psos.shexp_down_ffn_combine_m_q8_0 };
                    let hc_dim_bytes = c.hc_count * c.hidden_size * f32_sz;
                    let inj_stride = c.hc_count * f32_sz;
                    let mut start = 0usize;
                    while start < m {
                        let chunk = (m - start).min(4);
                        let sd_p = Q4mShexpDownMHcParams {
                            in_dim: moe.shexp_down.cols as u32,
                            out_dim: moe.shexp_down.rows as u32,
                            blocks_per_row: (moe.shexp_down.cols / 32) as u32,
                            hc_count: c.hc_count as u32,
                            top_k: c.expert_top_k as u32,
                            m_tokens: chunk as u32,
                            _pad0: 0,
                            _pad1: 0,
                        };
                        encode_dispatch_offsets(
                            encoder,
                            pso,
                            &[
                                (&vm.shexp_hidden, start * shexp_stride),
                                (&moe.shexp_down.buf, 0),
                                (&vm.block_out, start * cur_stride),
                                (&vm.moe_top_weights, start * tw_stride),
                                (&vm.hc_inject, start * inj_stride),
                                (&vm.res_hc, start * hc_dim_bytes),
                            ],
                            Some((
                                core::ptr::from_ref(&sd_p).cast::<c_void>(),
                                core::mem::size_of::<Q4mShexpDownMHcParams>(),
                                6,
                            )),
                            mtl_sz(moe.shexp_down.rows.div_ceil(4), 1),
                            mtl_sz(32, 2),
                        );
                        start += chunk;
                    }
                } else {
                    let hc_dim = c.hc_count * c.hidden_size;
                    self.encode_quant_gemm_m(encoder, psos, &vm.shexp_hidden, &moe.shexp_down, &vm.shexp_out, m);
                    memory_barrier(encoder);
                    let hidden_vec = Q4aVecParams {
                        count: c.hidden_size as u32, _pad0: 0, _pad1: 0, _pad2: 0,
                    };
                    for i in 0..m {
                        encode_dispatch_offsets(
                            encoder,
                            &self.psos.shexp_gated_add,
                            &[
                                (&vm.cur, i * cur_stride), (&moe.shexp_gate_inp, 0),
                                (&vm.shexp_out, i * cur_stride), (&vm.block_out, i * cur_stride),
                            ],
                            Some((core::ptr::from_ref(&hidden_vec).cast::<c_void>(), core::mem::size_of::<Q4aVecParams>(), 4)),
                            mtl_sz(1, 1), mtl_sz(256, 1),
                        );
                    }
                    memory_barrier(encoder);
                    for i in 0..m {
                        self.encode_hc_combine_offset(
                            encoder, &vm.res_hc, i * hc_dim * f32_sz,
                            &vm.block_out, i * cur_stride, &vm.hc_inject, i * c.hc_count * f32_sz,
                        );
                    }
                }
                memory_barrier(encoder);
            } else {
                if !fused_shexp_gu {
                    // Overlap `shexp_down` with Stage 3 (`moe_gate_up_swiglu`).
                    self.encode_quant_gemm_m(encoder, psos, &vm.shexp_hidden, &moe.shexp_down, &vm.shexp_out, m);
                }
                self.encode_sparse_moe_m(encoder, vm, moe, m);
            }
        }
}
