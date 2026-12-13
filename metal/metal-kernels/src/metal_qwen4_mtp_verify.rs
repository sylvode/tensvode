// Generalized M<=8 batched Q8_0 speculative verification with GPU expert-deduplicated MoE,
// GPU state snapshot/rollback, and batched prompt prefill for `MetalResidentQwen4Session`.

impl MetalResidentQwen4Session {
        fn ensure_verify_m_state(&mut self, needed_snap_slots: usize) -> Result<(), String> {
            if self.kv_mode != crate::metal_qwen4_kv_sparse_wire::KvStorageMode::Fp16 {
                return Err("multi-token verify/batch decode requires FP16 KV mode".to_string());
            }
            if self.mtp.is_none() {
                self.mtp = Some(MtpResidentGpuState::new_lazy(&self.device)?);
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.ensure_verify_m(
                    &self.device,
                    &self.config,
                    self.ple_in_dim,
                    &self.layers,
                    needed_snap_slots,
                )?;
            }
            Ok(())
        }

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

        fn restore_post_token_m_state(
            &self,
            mtp: &MtpResidentGpuState,
            vm: &VerifyMScratch,
            slot: usize,
        ) -> Result<(), String> {
            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;
            let hc_bytes =
                self.config.hc_count * self.config.hidden_size * core::mem::size_of::<f32>();
            encode_copy_f32_offsets(
                &encoder,
                &mtp.psos.copy_f32,
                &vm.res_hc,
                slot * hc_bytes,
                &self.scratch.res_hc,
                0,
                hc_bytes,
            );
            let mut dn_idx = 0usize;
            let mut ple_idx = 0usize;
            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    encode_copy_f32(
                        &encoder,
                        &mtp.psos.copy_f32,
                        &vm.snap_ple_hist[slot][ple_idx],
                        &ple.conv_hist,
                        ple.conv_hist_bytes,
                    );
                    ple_idx += 1;
                }
                if let GpuAttnLayer::DeltaNet(dn) = &layer.attn {
                    encode_copy_f32(
                        &encoder,
                        &mtp.psos.copy_f32,
                        &vm.snap_dn_states[slot][dn_idx],
                        &dn.state,
                        dn.state_bytes,
                    );
                    encode_copy_f32(
                        &encoder,
                        &mtp.psos.copy_f32,
                        &vm.snap_dn_conv_hist[slot][dn_idx],
                        &dn.conv_hist,
                        dn.conv_hist_bytes,
                    );
                    dn_idx += 1;
                }
            }
            finish_and_wait(&cmd_buf, &encoder, "M-token rollback")
        }

        fn encode_verify_m_forward(
            &self,
            encoder: &AnyObject,
            mtp: &MtpResidentGpuState,
            vm: &VerifyMScratch,
            ples: &[Option<&[f32]>],
            pos0: usize,
            m: usize,
        ) {
            let c = &self.config;
            let hidden = c.hidden_size;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let hc_dim = c.hc_count * hidden;
            let hc_bytes = hc_dim * f32_sz;

            // Broadcast all M token embeddings across Hyper-Connection streams concurrently.
            let hc_params = Q4aHcParams {
                hidden_size: hidden as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                inv_hc: 1.0_f32 / (c.hc_count as f32),
            };
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.broadcast_hc,
                    &[(&vm.token_embd, i * hidden * f32_sz), (&vm.res_hc, i * hc_bytes)],
                    Some((
                        core::ptr::from_ref(&hc_params).cast::<c_void>(),
                        core::mem::size_of::<Q4aHcParams>(),
                        2,
                    )),
                    mtl_sz(hc_dim.div_ceil(256), 1),
                    mtl_sz(256, 1),
                );
            }
            memory_barrier(encoder);

            let conv_step0 = self.conv_step;
            let mut dn_idx = 0usize;
            let mut ple_idx = 0usize;

            for layer in &self.layers {
                if let Some(ple) = &layer.ple {
                    for (i, ple_opt) in ples.iter().enumerate().take(m) {
                        if ple_opt.is_some() {
                            self.encode_ple_on_offset(
                                encoder,
                                ple,
                                conv_step0 + i,
                                &vm.ple_emb,
                                i * self.ple_in_dim * f32_sz,
                                &vm.res_hc,
                                i * hc_bytes,
                            );
                        }
                        if i + 1 < m {
                            encode_copy_f32(
                                encoder,
                                &mtp.psos.copy_f32,
                                &ple.conv_hist,
                                &vm.snap_ple_hist[i][ple_idx],
                                ple.conv_hist_bytes,
                            );
                            memory_barrier(encoder);
                        }
                    }
                    ple_idx += 1;
                }

                self.encode_hc_mix_m(encoder, &mtp.psos, vm, &layer.hc_attn, c.hc_count, m);
                match &layer.attn {
                    GpuAttnLayer::DeltaNet(dn) => {
                        self.encode_deltanet_m(
                            encoder,
                            &mtp.psos,
                            vm,
                            dn,
                            Some(dn_idx),
                            conv_step0,
                            m,
                        );
                        dn_idx += 1;
                    }
                    GpuAttnLayer::FullAttn(fa) => {
                        self.encode_full_attn_m(encoder, &mtp.psos, vm, fa, pos0, m);
                    }
                }

                self.encode_hc_mix_m(encoder, &mtp.psos, vm, &layer.hc_ffn, c.hc_count, m);
                self.encode_moe_m(encoder, &mtp.psos, vm, &layer.moe, m);
            }

            // Final head: output_hc (M-batched) + output.weight (M-batched) + M-way GPU Argmax.
            // Copy res_hc[m - 1] -> self.scratch.res_hc concurrently so full accept needs zero extra CB.
            self.encode_hc_mix_m(encoder, &mtp.psos, vm, &self.output_hc, 0, m);
            encode_copy_f32_offsets(
                encoder,
                &mtp.psos.copy_f32,
                &vm.res_hc,
                (m - 1) * hc_bytes,
                &self.scratch.res_hc,
                0,
                hc_bytes,
            );
            self.encode_quant_gemm_m(
                encoder,
                &mtp.psos,
                &vm.cur,
                &self.output_weight,
                &vm.logits,
                m,
            );
            memory_barrier(encoder);

            let vocab_p = Q4aVecParams {
                count: c.vocab_size as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let logits_stride = c.vocab_size * f32_sz;
            let s1_vals_stride = 256 * f32_sz;
            let s1_idxs_stride = 256 * u32_sz;
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.argmax_stage1,
                    &[
                        (&vm.logits, i * logits_stride),
                        (&vm.argmax_s1_vals, i * s1_vals_stride),
                        (&vm.argmax_s1_idxs, i * s1_idxs_stride),
                    ],
                    Some((
                        core::ptr::from_ref(&vocab_p).cast::<c_void>(),
                        core::mem::size_of::<Q4aVecParams>(),
                        3,
                    )),
                    mtl_sz(256, 1),
                    mtl_sz(256, 1),
                );
            }
            memory_barrier(encoder);
            for i in 0..m {
                encode_dispatch_offsets(
                    encoder,
                    &self.psos.argmax_stage2,
                    &[
                        (&vm.argmax_s1_vals, i * s1_vals_stride),
                        (&vm.argmax_s1_idxs, i * s1_idxs_stride),
                        (&vm.argmax_out, i * u32_sz),
                    ],
                    None,
                    mtl_sz(1, 1),
                    mtl_sz(256, 1),
                );
            }
        }

        /// Executes generalized M-token (`2 <= M <= 4`) batched speculative verification in
        /// a single `MTLCommandBuffer`, reading every Q8_0 weight matrix once across all M
        /// tokens with concurrent M-token sparse MoE and exact prefix rollback (`0..=M-1`).
        ///
        /// Returns `(verified_tokens, accepted_drafts)` where `accepted_drafts in 0..=M-1`
        /// and `verified_tokens.len() == accepted_drafts + 1`. Upon return, GPU recurrent/conv
        /// states and `self.scratch.res_hc` match the exact post-last-accepted-token state.
        pub fn step_verify_m_tokens_argmax(
            &mut self,
            embs: &[&[f32]],
            ples: &[Option<&[f32]>],
            pos0: usize,
            draft_tokens: &[u32],
        ) -> Result<(Vec<u32>, usize), String> {
            let m = embs.len();
            if !(2..=MAX_VERIFY_M).contains(&m) {
                return Err(format!(
                    "step_verify_m_tokens_argmax requires 2 <= M <= {MAX_VERIFY_M}, got {m}"
                ));
            }
            if ples.len() != m {
                return Err(format!(
                    "ples len ({}) must match embs len ({m})",
                    ples.len()
                ));
            }
            if draft_tokens.len() != m - 1 {
                return Err(format!(
                    "draft_tokens len ({}) must equal M - 1 ({})",
                    draft_tokens.len(),
                    m - 1
                ));
            }
            let hidden = self.config.hidden_size;
            if pos0.saturating_add(m) > self.config.max_seq_len {
                return Err(format!(
                    "pos0 ({pos0}) + M ({m}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            for i in 0..m {
                if embs[i].len() != hidden {
                    return Err(format!(
                        "embs[{i}] len ({}) must match hidden_size ({hidden})",
                        embs[i].len()
                    ));
                }
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        if p.len() != self.ple_in_dim {
                            return Err(format!(
                                "ples[{i}] len ({}) does not match PLE input dim ({})",
                                p.len(),
                                self.ple_in_dim
                            ));
                        }
                    }
                }
            }

            self.ensure_verify_m_state(m - 1)?;
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "missing MtpResidentGpuState".to_string())?;
            let vm = mtp
                .vm
                .as_ref()
                .ok_or_else(|| "missing VerifyMScratch".to_string())?;

            for i in 0..m {
                write_shared_f32_at(&vm.token_embd, i * hidden, embs[i]);
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        write_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, p);
                    } else {
                        zero_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, self.ple_in_dim);
                    }
                }
            }

            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;
            self.encode_verify_m_forward(&encoder, mtp, vm, ples, pos0, m);
            finish_and_wait(&cmd_buf, &encoder, "M-token verify")?;

            let y = read_shared_u32_slice(&vm.argmax_out, m)
                .map_err(|e| format!("read verify_m argmax outputs: {e}"))?;

            let mut accepted_drafts = 0usize;
            while accepted_drafts < m - 1 && y[accepted_drafts] == draft_tokens[accepted_drafts] {
                accepted_drafts += 1;
            }
            let verified_tokens = y[..=accepted_drafts].to_vec();

            if accepted_drafts == m - 1 {
                self.conv_step = self.conv_step.saturating_add(m);
            } else {
                self.restore_post_token_m_state(mtp, vm, accepted_drafts)?;
                self.conv_step = self.conv_step.saturating_add(accepted_drafts + 1);
            }

            Ok((verified_tokens, accepted_drafts))
        }

        /// Executes M=2 speculative verification + GPU conditional `token_embd` lookup +
        /// conditional `blk.40` MTP next-token drafting inside **ONE SINGLE `MTLCommandBuffer`**.
        ///
        /// Returns `(y0, Some(y1), true, next_draft)` when `y0 == draft_tok` (accepted; zero
        /// rollback and zero second command buffer), or `(y0, None, false, next_draft)` when
        /// `y0 != draft_tok` (rejected; restores post-token-0 recurrent/conv/residual state,
        /// with `next_draft` already computed on GPU from `res_hc0` and `token_embd[y0]`).
        #[allow(clippy::too_many_arguments)]
        pub fn step_verify_2_and_draft_next_argmax(
            &mut self,
            emb0: &[f32],
            ple0: Option<&[f32]>,
            emb1: &[f32],
            ple1: Option<&[f32]>,
            pos0: usize,
            draft_tok: u32,
            mtp_pos: usize,
        ) -> Result<(u32, Option<u32>, bool, u32), String> {
            let hidden = self.config.hidden_size;
            if emb0.len() != hidden || emb1.len() != hidden {
                return Err(format!(
                    "emb0/emb1 len ({}, {}) must match hidden_size ({hidden})",
                    emb0.len(),
                    emb1.len()
                ));
            }
            if pos0.saturating_add(2) > self.config.max_seq_len {
                return Err(format!(
                    "pos0 ({pos0}) + 2 exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            if mtp_pos >= self.config.max_seq_len {
                return Err(format!(
                    "mtp_pos ({mtp_pos}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            let ples = [ple0, ple1];
            if self.ple_in_dim > 0 {
                for (i, p_opt) in ples.iter().enumerate() {
                    if let Some(p) = p_opt {
                        if p.len() != self.ple_in_dim {
                            return Err(format!(
                                "ple{i} len ({}) does not match PLE input dim ({})",
                                p.len(),
                                self.ple_in_dim
                            ));
                        }
                    }
                }
            }

            self.ensure_verify_m_state(1)?;
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "missing MtpResidentGpuState".to_string())?;
            let head = mtp
                .head
                .as_ref()
                .ok_or_else(|| "MTP head not attached; call attach_mtp first".to_string())?;
            let tok_embd_mat = mtp.token_embd.as_ref().ok_or_else(|| {
                "GPU token_embd not attached; call attach_token_embd first".to_string()
            })?;
            let vm = mtp
                .vm
                .as_ref()
                .ok_or_else(|| "missing VerifyMScratch".to_string())?;

            let embs = [emb0, emb1];
            for i in 0..2 {
                write_shared_f32_at(&vm.token_embd, i * hidden, embs[i]);
                if self.ple_in_dim > 0 {
                    if let Some(p) = ples[i] {
                        write_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, p);
                    } else {
                        zero_shared_f32_at(&vm.ple_emb, i * self.ple_in_dim, self.ple_in_dim);
                    }
                }
            }

            let c = &self.config;
            let f32_sz = core::mem::size_of::<f32>();
            let u32_sz = core::mem::size_of::<u32>();
            let hc_bytes = c.hc_count * hidden * f32_sz;

            let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;

            // 1) All trunk layers M=2 verify + output_hc + output.weight + argmax0 & argmax1.
            self.encode_verify_m_forward(&encoder, mtp, vm, &ples, pos0, 2);
            memory_barrier(&encoder);

            // 2) GPU conditional token_embd lookup into head.mtp_tok_embd for (accepted ? y1 : y0).
            let blocks_per_row = tok_embd_mat.cols / tok_embd_mat.kind.block_elems();
            let lookup_p = Q4mCondLookupParams {
                hidden_size: hidden as u32,
                vocab_size: c.vocab_size as u32,
                draft_tok,
                blocks_per_row: blocks_per_row as u32,
            };
            let lookup_pso = match tok_embd_mat.kind {
                Qwen4QuantKind::Q5K => &mtp.psos.cond_lookup_embd_q5_k,
                Qwen4QuantKind::Q8_0 => &mtp.psos.cond_lookup_embd_q8_0,
                Qwen4QuantKind::F32 => &mtp.psos.cond_lookup_embd_f32,
                other => {
                    return Err(format!(
                        "unsupported token_embd quant kind {:?} for fused lookup",
                        other
                    ));
                }
            };
            encode_dispatch_offsets(
                &encoder,
                lookup_pso,
                &[
                    (&tok_embd_mat.buf, 0),
                    (&vm.argmax_out, 0),
                    (&vm.argmax_out, u32_sz),
                    (&head.mtp_tok_embd, 0),
                ],
                Some((
                    core::ptr::from_ref(&lookup_p).cast::<c_void>(),
                    core::mem::size_of::<Q4mCondLookupParams>(),
                    4,
                )),
                mtl_sz(1, 1),
                mtl_sz(256, 1),
            );
            memory_barrier(&encoder);

            // 3) GPU conditional enorm + global hnorm(accepted ? res_hc1 : res_hc0) + concat.
            let cond_norm_p = Q4mCondNextnNormParams {
                hidden_size: hidden as u32,
                hc_count: c.hc_count as u32,
                eps: c.rms_eps,
                draft_tok,
            };
            encode_dispatch_offsets(
                &encoder,
                &mtp.psos.cond_nextn_enorm_hnorm_concat,
                &[
                    (&head.mtp_tok_embd, 0),
                    (&vm.res_hc, 0),
                    (&vm.res_hc, hc_bytes),
                    (&vm.argmax_out, 0),
                    (&head.enorm, 0),
                    (&head.hnorm, 0),
                    (&head.eh_in, 0),
                ],
                Some((
                    core::ptr::from_ref(&cond_norm_p).cast::<c_void>(),
                    core::mem::size_of::<Q4mCondNextnNormParams>(),
                    7,
                )),
                mtl_sz(1, 1),
                mtl_sz(256, 1),
            );
            memory_barrier(&encoder);

            // 4) MTP blk.40 body + hc_head + output.weight + argmax -> self.scratch.argmax_out.
            self.encode_mtp_body_and_head(&encoder, mtp, head, mtp_pos, false);

            // 5) ONE SINGLE commit + wait for both M=2 verify and blk.40 MTP draft!
            finish_and_wait(&cmd_buf, &encoder, "fused verify2 + MTP draft")?;

            let y = read_shared_u32_slice(&vm.argmax_out, 2)
                .map_err(|e| format!("read fused verify2 argmax outputs: {e}"))?;
            let next_draft = read_shared_u32_scalar(&self.scratch.argmax_out)
                .map_err(|e| format!("read fused MTP argmax scalar: {e}"))?;

            if y[0] == draft_tok {
                self.conv_step = self.conv_step.saturating_add(2);
                Ok((y[0], Some(y[1]), true, next_draft))
            } else {
                self.restore_post_token_m_state(mtp, vm, 0)?;
                self.conv_step = self.conv_step.saturating_add(1);
                Ok((y[0], None, false, next_draft))
            }
        }

        /// Executes M=2 batched speculative verification for `(emb0, ple0)` at `pos0` and
        /// `(emb1, ple1)` at `pos0 + 1` inside a single `MTLCommandBuffer`, reading every
        /// Q8_0 weight matrix once for both tokens.
        ///
        /// Returns `(y0, Some(y1), true)` when `y0 == draft_tok` (accepted; `self.scratch.res_hc`
        /// holds token 1's final trunk residual), or `(y0, None, false)` when `y0 != draft_tok`
        /// (rejected; GPU recurrent/conv states and `self.scratch.res_hc` are restored to the
        /// exact post-token-0 state).
        pub fn step_verify_2_tokens_argmax(
            &mut self,
            emb0: &[f32],
            ple0: Option<&[f32]>,
            emb1: &[f32],
            ple1: Option<&[f32]>,
            pos0: usize,
            draft_tok: u32,
        ) -> Result<(u32, Option<u32>, bool), String> {
            let (verified, accepted) = self.step_verify_m_tokens_argmax(
                &[emb0, emb1],
                &[ple0, ple1],
                pos0,
                &[draft_tok],
            )?;
            if accepted == 1 {
                Ok((verified[0], Some(verified[1]), true))
            } else {
                Ok((verified[0], None, false))
            }
        }

        /// Executes all decoder layers for an even-length slice of prompt tokens using M=4
        /// quad-batched Q8_0 GEMMs + concurrent MoE (with M=2 for any trailing pair), skipping
        /// state snapshots and the LM head.
        pub(crate) fn prefill_tokens_quad_batch(
            &mut self,
            token_embds: &[&[f32]],
            ple_embs: &[Option<&[f32]>],
            start_pos: usize,
        ) -> Result<(), String> {
            const PREFILL_CHUNK_TOKENS: usize = 16;
            let n_tokens = token_embds.len();
            if n_tokens == 0 {
                return Ok(());
            }
            if n_tokens % 2 != 0 {
                return Err(format!(
                    "prefill_tokens_quad_batch requires an even token count, got {n_tokens}"
                ));
            }
            if ple_embs.len() != n_tokens {
                return Err(format!(
                    "ple_embs len ({}) does not match token_embds len ({n_tokens})",
                    ple_embs.len()
                ));
            }
            let hidden = self.config.hidden_size;
            if start_pos.saturating_add(n_tokens) > self.config.max_seq_len {
                return Err(format!(
                    "start_pos ({start_pos}) + n_tokens ({n_tokens}) exceeds max_seq_len ({})",
                    self.config.max_seq_len
                ));
            }
            for (i, tok) in token_embds.iter().enumerate() {
                if tok.len() != hidden {
                    return Err(format!(
                        "token_embds[{i}] len ({}) does not match hidden_size ({hidden})",
                        tok.len()
                    ));
                }
                if self.ple_in_dim > 0 {
                    if let Some(pe) = ple_embs[i] {
                        if pe.len() != self.ple_in_dim {
                            return Err(format!(
                                "ple_embs[{i}] len ({}) does not match PLE input dim ({})",
                                pe.len(),
                                self.ple_in_dim
                            ));
                        }
                    }
                }
            }

            self.ensure_verify_m_state(0)?;

            let req_cap = n_tokens.min(PREFILL_CHUNK_TOKENS);
            let f32_sz = core::mem::size_of::<f32>();
            if self
                .batch_token_staging
                .as_ref()
                .is_none_or(|(_, cap)| *cap < req_cap)
            {
                let buf = alloc_zeroed_buf(&self.device, req_cap * hidden * f32_sz)?;
                self.batch_token_staging = Some((buf, req_cap));
            }
            let ple_dim = self.ple_in_dim.max(1);
            if self
                .batch_ple_staging
                .as_ref()
                .is_none_or(|(_, cap)| *cap < req_cap)
            {
                let buf = alloc_zeroed_buf(&self.device, req_cap * ple_dim * f32_sz)?;
                self.batch_ple_staging = Some((buf, req_cap));
            }

            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| "missing MtpResidentGpuState".to_string())?;
            let vm = mtp
                .vm
                .as_ref()
                .ok_or_else(|| "missing VerifyMScratch".to_string())?;
            let hc_count = self.config.hc_count;
            let hc_dim = hc_count * hidden;
            let hc_bytes = hc_dim * f32_sz;
            let load_count = hc_dim.max(self.ple_in_dim);

            let mut offset = 0usize;
            while offset < n_tokens {
                let chunk_len = (n_tokens - offset).min(PREFILL_CHUNK_TOKENS);
                let tok_buf = self
                    .batch_token_staging
                    .as_ref()
                    .ok_or_else(|| "missing batch_token_staging".to_string())?
                    .0
                    .clone();
                let ple_buf = self
                    .batch_ple_staging
                    .as_ref()
                    .ok_or_else(|| "missing batch_ple_staging".to_string())?
                    .0
                    .clone();

                for t in 0..chunk_len {
                    write_shared_f32_at(&tok_buf, t * hidden, token_embds[offset + t]);
                    if self.ple_in_dim > 0 {
                        if let Some(pe) = ple_embs[offset + t] {
                            write_shared_f32_at(&ple_buf, t * self.ple_in_dim, pe);
                        } else {
                            zero_shared_f32_at(&ple_buf, t * self.ple_in_dim, self.ple_in_dim);
                        }
                    }
                }

                let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;

                let mut t = 0usize;
                let mut last_m = 2usize;
                while t < chunk_len {
                    let m = if t + MAX_VERIFY_M <= chunk_len {
                        MAX_VERIFY_M
                    } else if t + 4 <= chunk_len {
                        4
                    } else {
                        2
                    };
                    last_m = m;
                    for i in 0..m {
                        let has_ple = ple_embs[offset + t + i].is_some();
                        let load_p = Q4aBatchLoadParams {
                            hidden_size: hidden as u32,
                            hc_count: hc_count as u32,
                            ple_dim: self.ple_in_dim as u32,
                            token_idx: (t + i) as u32,
                            has_ple: u32::from(self.ple_in_dim > 0 && has_ple),
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        };
                        encode_dispatch_offsets(
                            &encoder,
                            &self.psos.load_batch_token,
                            &[
                                (&tok_buf, 0),
                                (&ple_buf, 0),
                                (&vm.res_hc, i * hc_bytes),
                                (&vm.ple_emb, i * self.ple_in_dim * f32_sz),
                            ],
                            Some((
                                core::ptr::from_ref(&load_p).cast::<c_void>(),
                                core::mem::size_of::<Q4aBatchLoadParams>(),
                                4,
                            )),
                            mtl_sz(load_count.div_ceil(256), 1),
                            mtl_sz(256, 1),
                        );
                    }
                    memory_barrier(&encoder);

                    let pos0 = start_pos + offset + t;
                    let conv_step0 = self.conv_step + t;
                    for layer in &self.layers {
                        if let Some(ple) = &layer.ple {
                            for i in 0..m {
                                if ple_embs[offset + t + i].is_some() {
                                    self.encode_ple_on_offset(
                                        &encoder,
                                        ple,
                                        conv_step0 + i,
                                        &vm.ple_emb,
                                        i * self.ple_in_dim * f32_sz,
                                        &vm.res_hc,
                                        i * hc_bytes,
                                    );
                                }
                            }
                        }

                        self.encode_hc_mix_m(&encoder, &mtp.psos, vm, &layer.hc_attn, hc_count, m);
                        match &layer.attn {
                            GpuAttnLayer::DeltaNet(dn) => {
                                self.encode_deltanet_m(&encoder, &mtp.psos, vm, dn, None, conv_step0, m);
                            }
                            GpuAttnLayer::FullAttn(fa) => {
                                self.encode_full_attn_m(&encoder, &mtp.psos, vm, fa, pos0, m);
                            }
                        }

                        self.encode_hc_mix_m(&encoder, &mtp.psos, vm, &layer.hc_ffn, hc_count, m);
                        self.encode_moe_m(&encoder, &mtp.psos, vm, &layer.moe, m);
                    }
                    t += m;
                }

                // Preserve last token's trunk residual in self.scratch.res_hc.
                encode_copy_f32_offsets(
                    &encoder,
                    &mtp.psos.copy_f32,
                    &vm.res_hc,
                    (last_m - 1) * hc_bytes,
                    &self.scratch.res_hc,
                    0,
                    hc_bytes,
                );

                finish_and_wait(&cmd_buf, &encoder, "M=4 batch prefill")?;
                self.conv_step = self.conv_step.saturating_add(chunk_len);
                offset += chunk_len;
            }
            Ok(())
        }

        /// Executes all decoder layers for an even-length slice of prompt tokens, using M=4
        /// quads whenever 4 or more tokens remain before finishing any trailing 2-token pair.
        pub(crate) fn prefill_tokens_pair_batch(
            &mut self,
            token_embds: &[&[f32]],
            ple_embs: &[Option<&[f32]>],
            start_pos: usize,
        ) -> Result<(), String> {
            self.prefill_tokens_quad_batch(token_embds, ple_embs, start_pos)
        }
}
