// True multi-request shared-weight batched decode (`2 <= M <= 4` independent concurrent slots)
// on `MetalResidentQwen4Session` (`Audit Work Package E` / `T09`).
//
// Reads all 40-layer Qwen4 weights (HC, QKV, O, 512-expert deduplicated MoE, shared expert, and
// 248K LM head) ONCE per GPU step across all active requests while keeping every request's KV
// cache, DeltaNet recurrent state, DeltaNet Conv1d history, and PLE Conv1d history strictly
// isolated per slot and zeroized on drop.

/// Isolated GPU state buffers owned exclusively by one active concurrent Qwen4 request slot.
pub struct Qwen4GpuSlotState {
    dn_conv_hist: Vec<MtlBuf>,
    dn_state: Vec<MtlBuf>,
    ple_conv_hist: Vec<MtlBuf>,
    k_cache: Vec<MtlBuf>,
    v_cache: Vec<MtlBuf>,
    k_scales: Vec<Option<MtlBuf>>,
    v_scales: Vec<Option<MtlBuf>>,
    pub pos: usize,
    pub conv_step: usize,
    pub slot_epoch: u64,
}

impl Qwen4GpuSlotState {
    /// Explicitly zeroizes every GPU state buffer owned by this slot before release.
    pub fn zeroize_all(&mut self) {
        let wipe = |bufs: &[MtlBuf]| {
            for b in bufs {
                let len = b.length();
                if len > 0 {
                    // SAFETY: `b` is a StorageModeShared MTLBuffer owned exclusively by this slot
                    // and no GPU command buffer is referencing it.
                    unsafe {
                        core::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, len);
                    }
                }
            }
        };
        wipe(&self.dn_conv_hist);
        wipe(&self.dn_state);
        wipe(&self.ple_conv_hist);
        wipe(&self.k_cache);
        wipe(&self.v_cache);
        for b in self.k_scales.iter().chain(self.v_scales.iter()).flatten() {
            let len = b.length();
            if len > 0 {
                // SAFETY: `b` is a StorageModeShared MTLBuffer owned exclusively by this slot.
                unsafe {
                    core::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, len);
                }
            }
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        self.pos = 0;
        self.conv_step = 0;
    }
}

impl Drop for Qwen4GpuSlotState {
    fn drop(&mut self) {
        self.zeroize_all();
    }
}

impl MetalResidentQwen4Session {
    /// Allocates a zero-initialized isolated GPU slot state matching this session's layers.
    pub fn alloc_gpu_slot(&self, slot_epoch: u64) -> Result<Qwen4GpuSlotState, String> {
        let mut dn_conv_hist = Vec::new();
        let mut dn_state = Vec::new();
        let mut ple_conv_hist = Vec::new();
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        let mut k_scales = Vec::new();
        let mut v_scales = Vec::new();

        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple_conv_hist.push(alloc_zeroed_buf(&self.device, ple.conv_hist_bytes.max(16))?);
            }
            match &layer.attn {
                GpuAttnLayer::DeltaNet(dn) => {
                    dn_conv_hist.push(alloc_zeroed_buf(&self.device, dn.conv_hist_bytes.max(16))?);
                    dn_state.push(alloc_zeroed_buf(&self.device, dn.state_bytes.max(16))?);
                }
                GpuAttnLayer::FullAttn(fa) => {
                    k_cache.push(alloc_zeroed_buf(&self.device, fa.kv_cache_bytes.max(16))?);
                    v_cache.push(alloc_zeroed_buf(&self.device, fa.kv_cache_bytes.max(16))?);
                    if fa.kv_scales_bytes > 0 {
                        k_scales.push(Some(alloc_zeroed_buf(
                            &self.device,
                            fa.kv_scales_bytes.max(16),
                        )?));
                        v_scales.push(Some(alloc_zeroed_buf(
                            &self.device,
                            fa.kv_scales_bytes.max(16),
                        )?));
                    } else {
                        k_scales.push(None);
                        v_scales.push(None);
                    }
                }
            }
        }
        Ok(Qwen4GpuSlotState {
            dn_conv_hist,
            dn_state,
            ple_conv_hist,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            pos: 0,
            conv_step: 0,
            slot_epoch,
        })
    }

    /// Blits the active session's KV, DeltaNet, and PLE conv state into an isolated `slot` in one
    /// GPU `MTLBlitCommandEncoder` command buffer.
    pub fn save_active_to_slot(
        &self,
        slot: &mut Qwen4GpuSlotState,
        pos: usize,
    ) -> Result<(), String> {
        self.blit_session_and_slot(slot, true)?;
        slot.pos = pos;
        slot.conv_step = self.conv_step;
        Ok(())
    }

    /// Blits an isolated `slot`'s KV, DeltaNet, and PLE conv state back into the active session.
    pub fn restore_slot_to_active(&mut self, slot: &Qwen4GpuSlotState) -> Result<(), String> {
        self.blit_session_and_slot(slot, false)?;
        self.conv_step = slot.conv_step;
        Ok(())
    }

    fn blit_session_and_slot(
        &self,
        slot: &Qwen4GpuSlotState,
        active_to_slot: bool,
    ) -> Result<(), String> {
        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "failed to allocate MTLCommandBuffer for slot blit".to_string())?;
        // SAFETY: `cmd_buf` is a live MTLCommandBuffer.
        let blit: Option<Retained<AnyObject>> = unsafe { msg_send![&*cmd_buf, blitCommandEncoder] };
        let blit = blit.ok_or_else(|| "failed to create MTLBlitCommandEncoder".to_string())?;

        let copy_pair = |src: &MtlBuf, dst: &MtlBuf, bytes: usize| {
            if bytes == 0 {
                return;
            }
            // SAFETY: both `src` and `dst` are valid MTLBuffers with at least `bytes` length.
            unsafe {
                let _: () = msg_send![
                    &*blit,
                    copyFromBuffer: &**src,
                    sourceOffset: 0_usize,
                    toBuffer: &**dst,
                    destinationOffset: 0_usize,
                    size: bytes
                ];
            }
        };

        let mut dn_i = 0_usize;
        let mut ple_i = 0_usize;
        let mut fa_i = 0_usize;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                if active_to_slot {
                    copy_pair(&ple.conv_hist, &slot.ple_conv_hist[ple_i], ple.conv_hist_bytes);
                } else {
                    copy_pair(&slot.ple_conv_hist[ple_i], &ple.conv_hist, ple.conv_hist_bytes);
                }
                ple_i += 1;
            }
            match &layer.attn {
                GpuAttnLayer::DeltaNet(dn) => {
                    if active_to_slot {
                        copy_pair(&dn.conv_hist, &slot.dn_conv_hist[dn_i], dn.conv_hist_bytes);
                        copy_pair(&dn.state, &slot.dn_state[dn_i], dn.state_bytes);
                    } else {
                        copy_pair(&slot.dn_conv_hist[dn_i], &dn.conv_hist, dn.conv_hist_bytes);
                        copy_pair(&slot.dn_state[dn_i], &dn.state, dn.state_bytes);
                    }
                    dn_i += 1;
                }
                GpuAttnLayer::FullAttn(fa) => {
                    if active_to_slot {
                        copy_pair(&fa.k_cache, &slot.k_cache[fa_i], fa.kv_cache_bytes);
                        copy_pair(&fa.v_cache, &slot.v_cache[fa_i], fa.kv_cache_bytes);
                        if let (Some(src), Some(dst)) = (&fa.k_scales, &slot.k_scales[fa_i]) {
                            copy_pair(src, dst, fa.kv_scales_bytes);
                        }
                        if let (Some(src), Some(dst)) = (&fa.v_scales, &slot.v_scales[fa_i]) {
                            copy_pair(src, dst, fa.kv_scales_bytes);
                        }
                    } else {
                        copy_pair(&slot.k_cache[fa_i], &fa.k_cache, fa.kv_cache_bytes);
                        copy_pair(&slot.v_cache[fa_i], &fa.v_cache, fa.kv_cache_bytes);
                        if let (Some(src), Some(dst)) = (&slot.k_scales[fa_i], &fa.k_scales) {
                            copy_pair(src, dst, fa.kv_scales_bytes);
                        }
                        if let (Some(src), Some(dst)) = (&slot.v_scales[fa_i], &fa.v_scales) {
                            copy_pair(src, dst, fa.kv_scales_bytes);
                        }
                    }
                    fa_i += 1;
                }
            }
        }
        // SAFETY: active blit encoder.
        unsafe {
            let _: () = msg_send![&*blit, endEncoding];
        }
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_command_buffer_status(&cmd_buf).map_err(|e| format!("slot blit failed: {e:?}"))
    }

    /// Executes one true cross-request shared-weight batched decode step across `1 <= M <= 4`
    /// independent `Qwen4GpuSlotState` slots in ONE single `MTLCommandBuffer` (`T09`).
    ///
    /// Every dense projection, 512-expert MoE slab, shared expert, and 248K LM head is read
    /// ONCE across all `M` requests while each slot reads/updates only its own isolated KV cache,
    /// DeltaNet recurrent state, and Conv1d history.
    pub fn step_multi_slot_decode_argmax(
        &mut self,
        slots: &mut [&mut Qwen4GpuSlotState],
        embs: &[&[f32]],
        ples: &[Option<&[f32]>],
    ) -> Result<Vec<u32>, String> {
        let m = slots.len();
        if m == 0 || m > MAX_VERIFY_M {
            return Err(format!(
                "step_multi_slot_decode_argmax requires 1 <= M <= {MAX_VERIFY_M}, got {m}"
            ));
        }
        if embs.len() != m || ples.len() != m {
            return Err("embs/ples length must match slots length".to_string());
        }
        let hidden = self.config.hidden_size;
        for (i, slot) in slots.iter().enumerate() {
            if slot.pos >= self.config.max_seq_len {
                return Err(format!(
                    "slot {i} pos {} reached max_seq_len {}",
                    slot.pos, self.config.max_seq_len
                ));
            }
            if embs[i].len() != hidden {
                return Err(format!("embs[{i}] len mismatch"));
            }
        }

        self.ensure_verify_m_state(0)?;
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

        let c = &self.config;
        let f32_sz = core::mem::size_of::<f32>();
        let u32_sz = core::mem::size_of::<u32>();
        let hc_dim = c.hc_count * hidden;
        let hc_bytes = hc_dim * f32_sz;

        let (cmd_buf, encoder) = begin_concurrent_encoder(&self.queue)?;

        let hc_params = Q4aHcParams {
            hidden_size: hidden as u32,
            hc_count: c.hc_count as u32,
            eps: c.rms_eps,
            inv_hc: 1.0_f32 / (c.hc_count as f32),
        };
        for i in 0..m {
            encode_dispatch_offsets(
                &encoder,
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
        memory_barrier(&encoder);

        let k_total = c.deltanet_num_k_heads * c.deltanet_k_dim;
        let v_total = c.deltanet_num_v_heads * c.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let qkv_z_stride = (conv_ch + v_total) * f32_sz;
        let conv_stride = conv_ch * f32_sz;
        let ba_stride = (2 * c.deltanet_num_v_heads) * f32_sz;
        let dn_out_stride = v_total * f32_sz;
        let dn_hist_steps = c.deltanet_conv_kernel.saturating_sub(1);
        let dn_tg = if (c.deltanet_k_dim == 128 && c.deltanet_v_dim == 128)
            || c.deltanet_v_dim > 128
            || c.deltanet_k_dim > 128
        {
            256
        } else {
            128
        };

        let q_total = c.full_attn_heads * c.full_attn_head_dim;
        let kv_total = c.full_attn_kv_heads * c.full_attn_head_dim;
        let kv_stride = kv_total * f32_sz;
        let q_rot_stride = q_total * f32_sz;
        let ctx_stride = q_total * f32_sz;
        let qk_tg = c.full_attn_head_dim.next_power_of_two().clamp(32, 256);

        let mut dn_idx = 0_usize;
        let mut ple_idx = 0_usize;
        let mut fa_idx = 0_usize;

        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                let ple_hist_steps = c.ple_conv_kernel.saturating_sub(1) * c.ple_conv_dilation.max(1);
                for (i, ple_opt) in ples.iter().enumerate().take(m) {
                    if ple_opt.is_some() {
                        self.encode_f32_gemv_offset(
                            &encoder, &vm.ple_emb, i * self.ple_in_dim * f32_sz,
                            &ple.key, &self.scratch.ple_key_out, 0, hc_dim, ple.in_dim,
                        );
                        self.encode_f32_gemv_offset(
                            &encoder, &vm.ple_emb, i * self.ple_in_dim * f32_sz,
                            &ple.value, &self.scratch.ple_val_out, 0, hidden, ple.in_dim,
                        );
                        memory_barrier(&encoder);
                        encode_dispatch_offsets(
                            &encoder, &self.psos.ple_gate_and_norm,
                            &[
                                (&vm.res_hc, i * hc_bytes), (&self.scratch.ple_key_out, 0),
                                (&self.scratch.ple_val_out, 0), (&ple.norm_key, 0),
                                (&ple.norm_query, 0), (&ple.norm_conv, 0),
                                (&self.scratch.ple_gated, 0), (&self.scratch.ple_normed, 0),
                            ],
                            Some((core::ptr::from_ref(&hc_params).cast::<c_void>(), core::mem::size_of::<Q4aHcParams>(), 8)),
                            mtl_sz(c.hc_count, 1), mtl_sz(256, 1),
                        );
                        memory_barrier(&encoder);
                        let conv_p = Q4aPleConvParams {
                            channels: hc_dim as u32, kernel_size: c.ple_conv_kernel as u32,
                            dilation: c.ple_conv_dilation.max(1) as u32,
                            hist_steps: ple_hist_steps as u32,
                            step_idx: slots[i].conv_step as u32,
                            _pad0: 0, _pad1: 0, _pad2: 0,
                        };
                        encode_dispatch_offsets(
                            &encoder, &self.psos.ple_dilated_conv_add,
                            &[
                                (&vm.res_hc, i * hc_bytes), (&self.scratch.ple_gated, 0),
                                (&self.scratch.ple_normed, 0), (&ple.conv1d, 0),
                                (&slots[i].ple_conv_hist[ple_idx], 0),
                            ],
                            Some((core::ptr::from_ref(&conv_p).cast::<c_void>(), core::mem::size_of::<Q4aPleConvParams>(), 5)),
                            mtl_sz(hc_dim.div_ceil(256), 1), mtl_sz(256, 1),
                        );
                        memory_barrier(&encoder);
                    }
                }
                ple_idx += 1;
            }

            // Shared-weight HC attention mix across all M requests.
            self.encode_hc_mix_m(&encoder, &mtp.psos, vm, &layer.hc_attn, c.hc_count, m);

            match &layer.attn {
                GpuAttnLayer::DeltaNet(dn) => {
                    // Shared-weight QKV/gate & beta/alpha projections read ONCE for all M slots.
                    self.encode_quant_gemm_m(&encoder, &mtp.psos, &vm.cur, &dn.qkv_gate, &vm.dn_qkv_z, m);
                    self.encode_quant_gemm_m(&encoder, &mtp.psos, &vm.cur, &dn.beta_alpha, &vm.dn_ba, m);
                    memory_barrier(&encoder);

                    // Per-slot concurrent Conv1d (disjoint slot buffers + disjoint vm.dn_qkv_conv slices).
                    for (i, slot) in slots.iter().enumerate() {
                        let conv_p = Q4aPleConvParams {
                            channels: conv_ch as u32,
                            kernel_size: c.deltanet_conv_kernel as u32,
                            dilation: 1,
                            hist_steps: dn_hist_steps as u32,
                            step_idx: slot.conv_step as u32,
                            _pad0: 0, _pad1: 0, _pad2: 0,
                        };
                        encode_dispatch_offsets(
                            &encoder,
                            &self.psos.deltanet_conv1d_silu,
                            &[
                                (&vm.dn_qkv_z, i * qkv_z_stride),
                                (&dn.conv1d, 0),
                                (&slot.dn_conv_hist[dn_idx], 0),
                                (&vm.dn_qkv_conv, i * conv_stride),
                            ],
                            Some((core::ptr::from_ref(&conv_p).cast::<c_void>(), core::mem::size_of::<Q4aPleConvParams>(), 4)),
                            mtl_sz(conv_ch.div_ceil(256), 1),
                            mtl_sz(256, 1),
                        );
                    }
                    memory_barrier(&encoder);

                    // Per-slot concurrent DeltaNet recurrence (each updates only its own slot state).
                    let dn_p = Q4aDeltaNetParams {
                        num_k_heads: c.deltanet_num_k_heads as u32,
                        num_v_heads: c.deltanet_num_v_heads as u32,
                        k_dim: c.deltanet_k_dim as u32,
                        v_dim: c.deltanet_v_dim as u32,
                        conv_channels: conv_ch as u32,
                        eps: c.rms_eps,
                        _pad0: 0, _pad1: 0,
                    };
                    for (i, slot) in slots.iter().enumerate() {
                        encode_dispatch_offsets(
                            &encoder,
                            &self.psos.deltanet_fused_step,
                            &[
                                (&vm.dn_qkv_conv, i * conv_stride),
                                (&vm.dn_qkv_z, i * qkv_z_stride),
                                (&vm.dn_ba, i * ba_stride),
                                (&dn.ssm_a, 0),
                                (&dn.dt_bias, 0),
                                (&dn.ssm_norm, 0),
                                (&slot.dn_state[dn_idx], 0),
                                (&vm.dn_out, i * dn_out_stride),
                            ],
                            Some((core::ptr::from_ref(&dn_p).cast::<c_void>(), core::mem::size_of::<Q4aDeltaNetParams>(), 8)),
                            mtl_sz(c.deltanet_num_v_heads, 1),
                            mtl_sz(dn_tg, 1),
                        );
                    }
                    memory_barrier(&encoder);

                    // Shared-weight ssm_out + HC combine read ONCE for all M slots.
                    self.encode_quant_gemm_m_hc_combine(&encoder, &mtp.psos, vm, &vm.dn_out, &dn.ssm_out, m);
                    memory_barrier(&encoder);
                    dn_idx += 1;
                }
                GpuAttnLayer::FullAttn(fa) => {
                    let q_full_stride = fa.wq.rows * f32_sz;
                    // Shared-weight Q/K/V projections read ONCE for all M slots.
                    self.encode_quant_gemm_m(&encoder, &mtp.psos, &vm.cur, &fa.wq, &vm.gqa_q_full, m);
                    self.encode_quant_gemm_m(&encoder, &mtp.psos, &vm.cur, &fa.wk, &vm.gqa_k_cur, m);
                    self.encode_quant_gemm_m(&encoder, &mtp.psos, &vm.cur, &fa.wv, &vm.gqa_v_cur, m);
                    memory_barrier(&encoder);

                    // Per-slot concurrent QK-norm + partial RoPE + isolated KV cache write.
                    for (i, slot) in slots.iter().enumerate() {
                        let gqa_p = Q4aGqaParams {
                            num_q_heads: c.full_attn_heads as u32,
                            num_kv_heads: c.full_attn_kv_heads as u32,
                            head_dim: c.full_attn_head_dim as u32,
                            rotary_dim: c.partial_rotary_dim as u32,
                            pos: slot.pos as u32,
                            max_seq_len: c.max_seq_len as u32,
                            fused_q_gate: u32::from(fa.fused_q_gate),
                            eps: c.rms_eps,
                            rope_theta: c.rope_theta,
                            _pad0: 0, _pad1: 0, _pad2: 0,
                        };
                        encode_dispatch_offsets(
                            &encoder,
                            &self.psos.gqa_qknorm_rope_kv,
                            &[
                                (&vm.gqa_q_full, i * q_full_stride),
                                (&vm.gqa_k_cur, i * kv_stride),
                                (&vm.gqa_v_cur, i * kv_stride),
                                (&fa.q_norm, 0),
                                (&fa.k_norm, 0),
                                (&vm.gqa_q_rot, i * q_rot_stride),
                                (&vm.gqa_q_gate, i * q_rot_stride),
                                (&slot.k_cache[fa_idx], 0),
                                (&slot.v_cache[fa_idx], 0),
                            ],
                            Some((core::ptr::from_ref(&gqa_p).cast::<c_void>(), core::mem::size_of::<Q4aGqaParams>(), 9)),
                            mtl_sz(c.full_attn_heads + c.full_attn_kv_heads, 1),
                            mtl_sz(qk_tg, 1),
                        );
                    }
                    memory_barrier(&encoder);

                    // Per-slot concurrent GQA decode attention over each slot's isolated KV cache.
                    for (i, slot) in slots.iter().enumerate() {
                        let gqa_p = Q4aGqaParams {
                            num_q_heads: c.full_attn_heads as u32,
                            num_kv_heads: c.full_attn_kv_heads as u32,
                            head_dim: c.full_attn_head_dim as u32,
                            rotary_dim: c.partial_rotary_dim as u32,
                            pos: slot.pos as u32,
                            max_seq_len: c.max_seq_len as u32,
                            fused_q_gate: u32::from(fa.fused_q_gate),
                            eps: c.rms_eps,
                            rope_theta: c.rope_theta,
                            _pad0: 0, _pad1: 0, _pad2: 0,
                        };
                        encode_dispatch_offsets(
                            &encoder,
                            &self.psos.gqa_decode_attn,
                            &[
                                (&vm.gqa_q_rot, i * q_rot_stride),
                                (&vm.gqa_q_gate, i * q_rot_stride),
                                (&slot.k_cache[fa_idx], 0),
                                (&slot.v_cache[fa_idx], 0),
                                (&vm.gqa_ctx, i * ctx_stride),
                            ],
                            Some((core::ptr::from_ref(&gqa_p).cast::<c_void>(), core::mem::size_of::<Q4aGqaParams>(), 5)),
                            mtl_sz(c.full_attn_heads, 1),
                            mtl_sz(128, 1),
                        );
                    }
                    memory_barrier(&encoder);

                    // Shared-weight wo + HC combine read ONCE for all M slots.
                    self.encode_quant_gemm_m_hc_combine(&encoder, &mtp.psos, vm, &vm.gqa_ctx, &fa.wo, m);
                    memory_barrier(&encoder);
                    fa_idx += 1;
                }
            }

            // Shared-weight HC FFN mix + expert-deduplicated 512-expert MoE + shared expert.
            self.encode_hc_mix_m(&encoder, &mtp.psos, vm, &layer.hc_ffn, c.hc_count, m);
            self.encode_moe_m(&encoder, &mtp.psos, vm, &layer.moe, m);
        }

        // Shared-weight output HC + 248K LM head read ONCE + M-way GPU argmax.
        self.encode_hc_mix_m(&encoder, &mtp.psos, vm, &self.output_hc, 0, m);
        self.encode_quant_gemm_m(&encoder, &mtp.psos, &vm.cur, &self.output_weight, &vm.logits, m);
        memory_barrier(&encoder);

        let vocab_p = Q4aVecParams {
            count: c.vocab_size as u32,
            _pad0: 0, _pad1: 0, _pad2: 0,
        };
        let logits_stride = c.vocab_size * f32_sz;
        let s1_vals_stride = 256 * f32_sz;
        let s1_idxs_stride = 256 * u32_sz;
        for i in 0..m {
            encode_dispatch_offsets(
                &encoder,
                &self.psos.argmax_stage1,
                &[
                    (&vm.logits, i * logits_stride),
                    (&vm.argmax_s1_vals, i * s1_vals_stride),
                    (&vm.argmax_s1_idxs, i * s1_idxs_stride),
                ],
                Some((core::ptr::from_ref(&vocab_p).cast::<c_void>(), core::mem::size_of::<Q4aVecParams>(), 3)),
                mtl_sz(256, 1),
                mtl_sz(256, 1),
            );
        }
        memory_barrier(&encoder);
        for i in 0..m {
            encode_dispatch_offsets(
                &encoder,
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

        finish_and_wait(&cmd_buf, &encoder, "multi-slot decode")?;
        let out = read_shared_u32_slice(&vm.argmax_out, m)
            .map_err(|e| format!("read multi-slot argmax outputs: {e}"))?;
        for slot in slots.iter_mut() {
            slot.pos = slot.pos.saturating_add(1);
            slot.conv_step = slot.conv_step.saturating_add(1);
        }
        Ok(out)
    }
}
