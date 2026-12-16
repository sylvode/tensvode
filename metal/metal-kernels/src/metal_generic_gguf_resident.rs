//! Generic architecture-driven resident Metal 2.4/3.0 engine for Qwen2, Qwen3, Qwen3-MoE,
//! Llama, Gemma-3, Mistral, SenseNova-Loop-9B, and Inkling 2 Mini / TML-d24-varloop-research.
#![allow(dead_code, unused_imports)]

use crate::metal_generic_quant_plan::validate_generic_inputs;
pub use crate::metal_generic_quant_plan::{
    GenericLayerWeightsRef, GenericResidentArchSpec, GenericResidentFamily,
    MSL_GENERIC_RESIDENT_KERNELS,
};
use crate::metal_resident_quant::ResidentWeightPrecision;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use super::{
        GenericLayerWeightsRef, GenericResidentArchSpec, MSL_GENERIC_RESIDENT_KERNELS,
        validate_generic_inputs,
    };
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, compile_library,
        create_shared_f32_buffer, create_shared_u8_buffer, create_shared_u16_buffer,
        pipeline_from_library, read_shared_output_buffer, read_shared_u32_scalar,
    };
    use crate::metal_gpu_exec::{convert_f32_to_f16, transpose_f32_kn_to_f16_nk};
    use crate::metal_resident_quant::{
        Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMS, ResidentWeightPrecision, pack_f32_to_q4_0_rowmajor,
    };

    use crate::metal_generic_quant_plan::gpu_plan::{
        EmbedParams, GemvParams, GqaSwaParams, HeadRmsParams, KvSlotBuffers, MtlBuf,
        PhysicalLayerBuffers, RmsParams, RopeKvParams, RouterParams, SoftcapParams, VecParams,
        expert_stride, upload_matrix,
    };

    type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

    /// Single-command-buffer generic multi-architecture GPU-resident Metal decode session.
    pub struct MetalGenericResidentSession {
        spec: GenericResidentArchSpec,
        precision: ResidentWeightPrecision,
        current_pos: usize,
        _device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        embed_pso: MtlPso,
        rmsnorm_pso: MtlPso,
        head_rmsnorm_pso: MtlPso,
        gemv_pso: MtlPso,
        rope_kv_pso: MtlPso,
        gqa_swa_pso: MtlPso,
        swiglu_pso: MtlPso,
        router_pso: MtlPso,
        softcap_pso: MtlPso,
        argmax_pso: MtlPso,
        embed_table: MtlBuf,
        layers: Vec<PhysicalLayerBuffers>,
        kv_slots: Vec<KvSlotBuffers>,
        final_norm: MtlBuf,
        lm_head_w: MtlBuf,
        inv_freqs: MtlBuf,
        dummy_f32: MtlBuf,
        dummy_u32: MtlBuf,
        hidden_buf: MtlBuf,
        normed_buf: MtlBuf,
        q_buf: MtlBuf,
        k_buf: MtlBuf,
        v_buf: MtlBuf,
        attn_out_buf: MtlBuf,
        gate_buf: MtlBuf,
        up_buf: MtlBuf,
        router_logits_buf: MtlBuf,
        expert_ids_buf: MtlBuf,
        expert_weights_buf: MtlBuf,
        logits_buf: MtlBuf,
        argmax_buf: MtlBuf,
    }

    // SAFETY: All Metal objects are thread-safe to transfer; mutable decode state requires `&mut self`.
    unsafe impl Send for MetalGenericResidentSession {}

    // SAFETY: Caller ensures `encoder`, `pso`, and all `bufs` outlive GPU command completion.
    unsafe fn dispatch<P>(
        enc: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        bufs: &[&ProtocolObject<dyn MTLBuffer>],
        params: &P,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        let _: () = msg_send![enc, setComputePipelineState: pso];
        for (i, b) in bufs.iter().enumerate() {
            let _: () = msg_send![enc, setBuffer: *b, offset: 0_usize, atIndex: i];
        }
        let _: () = msg_send![enc, setBytes: core::ptr::from_ref(params).cast::<c_void>(), length: core::mem::size_of::<P>(), atIndex: bufs.len()];
        let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
    }

    impl MetalGenericResidentSession {
        pub fn new(
            spec: GenericResidentArchSpec,
            embed_table: &[f32],
            layers: &[GenericLayerWeightsRef<'_>],
            final_norm: &[f32],
            lm_head_w: &[f32],
        ) -> CoreResult<Self> {
            Self::new_with_precision(
                spec,
                embed_table,
                layers,
                final_norm,
                lm_head_w,
                ResidentWeightPrecision::Fp16,
            )
        }

        pub fn new_with_precision(
            spec: GenericResidentArchSpec,
            embed_table: &[f32],
            layers: &[GenericLayerWeightsRef<'_>],
            final_norm: &[f32],
            lm_head_w: &[f32],
            precision: ResidentWeightPrecision,
        ) -> CoreResult<Self> {
            validate_generic_inputs(&spec, embed_table, layers, final_norm, lm_head_w)?;
            let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
                "MTLCreateSystemDefaultDevice returned nil",
            ))?;
            let queue = device.newCommandQueue().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "newCommandQueue returned nil",
            })?;
            let lib = compile_library(&device, MSL_GENERIC_RESIDENT_KERNELS)?;
            let gemv_ep = match precision {
                ResidentWeightPrecision::Fp16 => "tv_gen_gemv_f16",
                ResidentWeightPrecision::Q4_0 => "tv_gen_gemv_q4_0",
            };

            let (h, qd, kvd, inter, vocab) = (
                spec.hidden_size,
                spec.q_dim(),
                spec.kv_dim(),
                spec.intermediate_size,
                spec.vocab_size,
            );
            let rot = spec.rotary_dim();
            let inv_vals: Vec<f32> = if rot == 0 {
                vec![0.0]
            } else {
                (0..rot / 2)
                    .map(|i| 1.0_f32 / spec.rope_theta.powf((2 * i) as f32 / rot as f32))
                    .collect()
            };

            let mut gpu_layers = Vec::with_capacity(spec.num_layers);
            for l in layers {
                gpu_layers.push(PhysicalLayerBuffers {
                    attn_norm: create_shared_f32_buffer(&device, l.attn_norm)?,
                    q_w: upload_matrix(&device, l.q_w, h, qd, 1, precision)?,
                    k_w: upload_matrix(&device, l.k_w, h, kvd, 1, precision)?,
                    v_w: upload_matrix(&device, l.v_w, h, kvd, 1, precision)?,
                    o_w: upload_matrix(&device, l.o_w, qd, h, 1, precision)?,
                    q_bias: l
                        .q_bias
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    k_bias: l
                        .k_bias
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    v_bias: l
                        .v_bias
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    q_norm: l
                        .q_norm
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    k_norm: l
                        .k_norm
                        .map(|b| create_shared_f32_buffer(&device, b))
                        .transpose()?,
                    ffn_norm: create_shared_f32_buffer(&device, l.ffn_norm)?,
                    router_w: l
                        .router_w
                        .map(|rw| upload_matrix(&device, rw, h, spec.num_experts, 1, precision))
                        .transpose()?,
                    gate_w: upload_matrix(
                        &device,
                        l.gate_w,
                        h,
                        inter,
                        spec.num_experts,
                        precision,
                    )?,
                    up_w: upload_matrix(&device, l.up_w, h, inter, spec.num_experts, precision)?,
                    down_w: upload_matrix(
                        &device,
                        l.down_w,
                        inter,
                        h,
                        spec.num_experts,
                        precision,
                    )?,
                });
            }

            let kv_bytes = spec.kv_capacity() * kvd * core::mem::size_of::<u16>();
            let mut kv_slots = Vec::with_capacity(spec.total_kv_slots());
            for _ in 0..spec.total_kv_slots() {
                kv_slots.push(KvSlotBuffers {
                    k_cache: alloc_shared_buffer(&device, kv_bytes)?,
                    v_cache: alloc_shared_buffer(&device, kv_bytes)?,
                });
            }

            let (f32_b, ne, tk) = (
                core::mem::size_of::<f32>(),
                spec.num_experts.max(1),
                spec.top_k_experts.max(1),
            );
            Ok(Self {
                spec,
                precision,
                current_pos: 0,
                _device: device.clone(),
                queue,
                embed_pso: pipeline_from_library(&device, &lib, "tv_gen_embed_f16")?,
                rmsnorm_pso: pipeline_from_library(&device, &lib, "tv_gen_rmsnorm")?,
                head_rmsnorm_pso: pipeline_from_library(&device, &lib, "tv_gen_head_rmsnorm")?,
                gemv_pso: pipeline_from_library(&device, &lib, gemv_ep)?,
                rope_kv_pso: pipeline_from_library(&device, &lib, "tv_gen_rope_kv_write")?,
                gqa_swa_pso: pipeline_from_library(&device, &lib, "tv_gen_gqa_swa_attn")?,
                swiglu_pso: pipeline_from_library(&device, &lib, "tv_gen_swiglu")?,
                router_pso: pipeline_from_library(&device, &lib, "tv_gen_moe_router_topk")?,
                softcap_pso: pipeline_from_library(&device, &lib, "tv_gen_logit_softcap")?,
                argmax_pso: pipeline_from_library(&device, &lib, "tv_gen_argmax")?,
                embed_table: create_shared_u16_buffer(&device, &convert_f32_to_f16(embed_table))?,
                layers: gpu_layers,
                kv_slots,
                final_norm: create_shared_f32_buffer(&device, final_norm)?,
                lm_head_w: upload_matrix(&device, lm_head_w, h, vocab, 1, precision)?,
                inv_freqs: create_shared_f32_buffer(&device, &inv_vals)?,
                dummy_f32: create_shared_f32_buffer(&device, &[0.0_f32])?,
                dummy_u32: alloc_shared_buffer(&device, core::mem::size_of::<u32>())?,
                hidden_buf: alloc_shared_buffer(&device, h * f32_b)?,
                normed_buf: alloc_shared_buffer(&device, h * f32_b)?,
                q_buf: alloc_shared_buffer(&device, qd * f32_b)?,
                k_buf: alloc_shared_buffer(&device, kvd * f32_b)?,
                v_buf: alloc_shared_buffer(&device, kvd * f32_b)?,
                attn_out_buf: alloc_shared_buffer(&device, qd * f32_b)?,
                gate_buf: alloc_shared_buffer(&device, inter * f32_b)?,
                up_buf: alloc_shared_buffer(&device, inter * f32_b)?,
                router_logits_buf: alloc_shared_buffer(&device, ne * f32_b)?,
                expert_ids_buf: alloc_shared_buffer(&device, tk * core::mem::size_of::<u32>())?,
                expert_weights_buf: alloc_shared_buffer(&device, tk * f32_b)?,
                logits_buf: alloc_shared_buffer(&device, vocab * f32_b)?,
                argmax_buf: alloc_shared_buffer(&device, core::mem::size_of::<u32>())?,
            })
        }

        #[must_use]
        pub const fn spec(&self) -> &GenericResidentArchSpec {
            &self.spec
        }
        #[must_use]
        pub fn num_physical_layers(&self) -> usize {
            self.layers.len()
        }
        #[must_use]
        pub fn num_kv_slots(&self) -> usize {
            self.kv_slots.len()
        }
        pub fn reset_kv(&mut self) {
            self.current_pos = 0;
        }

        pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
            self.step_token_logits_with_passes(token_id, pos, self.spec.loop_passes)
        }
        pub fn step_token_logits_with_passes(
            &mut self,
            token_id: u32,
            pos: usize,
            active_passes: usize,
        ) -> CoreResult<Vec<f32>> {
            self.encode_and_wait(token_id, pos, active_passes, false)?;
            read_shared_output_buffer(&self.logits_buf, self.spec.vocab_size)
        }
        pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
            self.encode_and_wait(token_id, pos, self.spec.loop_passes, true)?;
            read_shared_u32_scalar(&self.argmax_buf)
        }

        fn encode_and_wait(
            &mut self,
            token_id: u32,
            pos: usize,
            active_passes: usize,
            run_argmax: bool,
        ) -> CoreResult<()> {
            if (token_id as usize) >= self.spec.vocab_size || pos >= self.spec.max_seq_len {
                return Err(CoreError::InvalidLayout("token_id or pos out of bounds"));
            }
            let schedule = self.spec.execution_schedule(active_passes)?;
            let cmd = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "commandBuffer nil",
            })?;
            // SAFETY: Objective-C message send to create a compute command encoder on `cmd`.
            let enc_opt: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd, computeCommandEncoder] };
            let enc = enc_opt.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "computeCommandEncoder nil",
            })?;

            let (h, qd, kvd, inter, kv_cap) = (
                self.spec.hidden_size,
                self.spec.q_dim(),
                self.spec.kv_dim(),
                self.spec.intermediate_size,
                self.spec.kv_capacity(),
            );
            let ws = self
                .spec
                .sliding_window_size
                .map_or(0, |w| (pos + 1).saturating_sub(w));
            let s1 = |w: usize| MtlSize {
                width: w,
                height: 1,
                depth: 1,
            };
            let gemv_tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            let norm_p = RmsParams {
                hidden: h as u32,
                eps: self.spec.rms_norm_eps,
                _p0: 0,
                _p1: 0,
            };
            let mk_gemv = |k: usize, n: usize, stride: u32, slot: u32, flags: u32| GemvParams {
                k: k as u32,
                n: n as u32,
                bpr: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                stride,
                slot,
                flags,
                _p0: 0,
                _p1: 0,
            };

            // SAFETY: All pipelines and buffers belong to `self` and outlive `waitUntilCompleted()`.
            unsafe {
                let emb_tx = h.clamp(1, 256);
                dispatch(
                    &enc,
                    &self.embed_pso,
                    &[&*self.embed_table, &*self.hidden_buf],
                    &EmbedParams {
                        token_id,
                        hidden: h as u32,
                        vocab: self.spec.vocab_size as u32,
                        _p: 0,
                    },
                    s1(h.div_ceil(emb_tx)),
                    s1(emb_tx),
                );

                let (rtx, rty) = (
                    self.spec.head_dim.clamp(1, 32),
                    self.spec.num_heads.clamp(1, 8),
                );
                let rope_grid = MtlSize {
                    width: self.spec.head_dim.div_ceil(rtx),
                    height: self.spec.num_heads.div_ceil(rty),
                    depth: 1,
                };
                let rope_tg = MtlSize {
                    width: rtx,
                    height: rty,
                    depth: 1,
                };
                let rope_p = RopeKvParams {
                    pos: pos as u32,
                    kv_cap: kv_cap as u32,
                    nq: self.spec.num_heads as u32,
                    nkv: self.spec.num_kv_heads as u32,
                    hd: self.spec.head_dim as u32,
                    rot: self.spec.rotary_dim() as u32,
                    kvd: kvd as u32,
                    _p: 0,
                };
                let gqa_p = GqaSwaParams {
                    pos: pos as u32,
                    ws: ws as u32,
                    kv_cap: kv_cap as u32,
                    nq: self.spec.num_heads as u32,
                    gqa: (self.spec.num_heads / self.spec.num_kv_heads) as u32,
                    hd: self.spec.head_dim as u32,
                    kvd: kvd as u32,
                    scale: 1.0_f32 / (self.spec.head_dim as f32).sqrt(),
                };
                let sw_tx = inter.clamp(1, 256);
                let sw_p = VecParams {
                    n: inter as u32,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                let (g_stride, d_stride) = (
                    expert_stride(h, inter, self.precision),
                    expert_stride(inter, h, self.precision),
                );
                let bias_flag = u32::from(self.spec.qkv_bias);
                let (df, du) = (&*self.dummy_f32, &*self.dummy_u32);

                for (phys_idx, kv_slot) in schedule {
                    let (layer, kv) = (&self.layers[phys_idx], &self.kv_slots[kv_slot]);
                    dispatch(
                        &enc,
                        &self.rmsnorm_pso,
                        &[&*self.hidden_buf, &*layer.attn_norm, &*self.normed_buf],
                        &norm_p,
                        s1(1),
                        s1(256),
                    );
                    let qb: &ProtocolObject<dyn MTLBuffer> = layer.q_bias.as_deref().unwrap_or(df);
                    let kb: &ProtocolObject<dyn MTLBuffer> = layer.k_bias.as_deref().unwrap_or(df);
                    let vb: &ProtocolObject<dyn MTLBuffer> = layer.v_bias.as_deref().unwrap_or(df);
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[&*self.normed_buf, &*layer.q_w, qb, du, df, &*self.q_buf],
                        &mk_gemv(h, qd, 0, u32::MAX, bias_flag),
                        s1(qd.div_ceil(4)),
                        gemv_tg,
                    );
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[&*self.normed_buf, &*layer.k_w, kb, du, df, &*self.k_buf],
                        &mk_gemv(h, kvd, 0, u32::MAX, bias_flag),
                        s1(kvd.div_ceil(4)),
                        gemv_tg,
                    );
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[&*self.normed_buf, &*layer.v_w, vb, du, df, &*self.v_buf],
                        &mk_gemv(h, kvd, 0, u32::MAX, bias_flag),
                        s1(kvd.div_ceil(4)),
                        gemv_tg,
                    );

                    if let (Some(qn), Some(kn)) = (layer.q_norm.as_deref(), layer.k_norm.as_deref())
                    {
                        dispatch(
                            &enc,
                            &self.head_rmsnorm_pso,
                            &[&*self.q_buf, qn],
                            &HeadRmsParams {
                                num_heads: self.spec.num_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                eps: self.spec.rms_norm_eps,
                                _p: 0,
                            },
                            s1(self.spec.num_heads),
                            s1(32),
                        );
                        dispatch(
                            &enc,
                            &self.head_rmsnorm_pso,
                            &[&*self.k_buf, kn],
                            &HeadRmsParams {
                                num_heads: self.spec.num_kv_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                eps: self.spec.rms_norm_eps,
                                _p: 0,
                            },
                            s1(self.spec.num_kv_heads),
                            s1(32),
                        );
                    }
                    dispatch(
                        &enc,
                        &self.rope_kv_pso,
                        &[
                            &*self.q_buf,
                            &*self.k_buf,
                            &*self.v_buf,
                            &*self.inv_freqs,
                            &*kv.k_cache,
                            &*kv.v_cache,
                        ],
                        &rope_p,
                        rope_grid,
                        rope_tg,
                    );
                    dispatch(
                        &enc,
                        &self.gqa_swa_pso,
                        &[
                            &*self.q_buf,
                            &*kv.k_cache,
                            &*kv.v_cache,
                            &*self.attn_out_buf,
                        ],
                        &gqa_p,
                        s1(self.spec.num_heads),
                        s1(32),
                    );
                    dispatch(
                        &enc,
                        &self.gemv_pso,
                        &[
                            &*self.attn_out_buf,
                            &*layer.o_w,
                            df,
                            du,
                            df,
                            &*self.hidden_buf,
                        ],
                        &mk_gemv(qd, h, 0, u32::MAX, 2),
                        s1(h.div_ceil(4)),
                        gemv_tg,
                    );
                    dispatch(
                        &enc,
                        &self.rmsnorm_pso,
                        &[&*self.hidden_buf, &*layer.ffn_norm, &*self.normed_buf],
                        &norm_p,
                        s1(1),
                        s1(256),
                    );

                    if let Some(rw) = layer.router_w.as_deref() {
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[&*self.normed_buf, rw, df, du, df, &*self.router_logits_buf],
                            &mk_gemv(h, self.spec.num_experts, 0, u32::MAX, 0),
                            s1(self.spec.num_experts.div_ceil(4)),
                            gemv_tg,
                        );
                        dispatch(
                            &enc,
                            &self.router_pso,
                            &[
                                &*self.router_logits_buf,
                                &*self.expert_ids_buf,
                                &*self.expert_weights_buf,
                            ],
                            &RouterParams {
                                ne: self.spec.num_experts as u32,
                                tk: self.spec.top_k_experts as u32,
                                _p0: 0,
                                _p1: 0,
                            },
                            s1(1),
                            s1(1),
                        );
                        for k_slot in 0..self.spec.top_k_experts {
                            let sl = k_slot as u32;
                            dispatch(
                                &enc,
                                &self.gemv_pso,
                                &[
                                    &*self.normed_buf,
                                    &*layer.gate_w,
                                    df,
                                    &*self.expert_ids_buf,
                                    &*self.expert_weights_buf,
                                    &*self.gate_buf,
                                ],
                                &mk_gemv(h, inter, g_stride, sl, 0),
                                s1(inter.div_ceil(4)),
                                gemv_tg,
                            );
                            dispatch(
                                &enc,
                                &self.gemv_pso,
                                &[
                                    &*self.normed_buf,
                                    &*layer.up_w,
                                    df,
                                    &*self.expert_ids_buf,
                                    &*self.expert_weights_buf,
                                    &*self.up_buf,
                                ],
                                &mk_gemv(h, inter, g_stride, sl, 0),
                                s1(inter.div_ceil(4)),
                                gemv_tg,
                            );
                            dispatch(
                                &enc,
                                &self.swiglu_pso,
                                &[&*self.gate_buf, &*self.up_buf],
                                &sw_p,
                                s1(inter.div_ceil(sw_tx)),
                                s1(sw_tx),
                            );
                            dispatch(
                                &enc,
                                &self.gemv_pso,
                                &[
                                    &*self.gate_buf,
                                    &*layer.down_w,
                                    df,
                                    &*self.expert_ids_buf,
                                    &*self.expert_weights_buf,
                                    &*self.hidden_buf,
                                ],
                                &mk_gemv(inter, h, d_stride, sl, 2 | 4),
                                s1(h.div_ceil(4)),
                                gemv_tg,
                            );
                        }
                    } else {
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[
                                &*self.normed_buf,
                                &*layer.gate_w,
                                df,
                                du,
                                df,
                                &*self.gate_buf,
                            ],
                            &mk_gemv(h, inter, 0, u32::MAX, 0),
                            s1(inter.div_ceil(4)),
                            gemv_tg,
                        );
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[&*self.normed_buf, &*layer.up_w, df, du, df, &*self.up_buf],
                            &mk_gemv(h, inter, 0, u32::MAX, 0),
                            s1(inter.div_ceil(4)),
                            gemv_tg,
                        );
                        dispatch(
                            &enc,
                            &self.swiglu_pso,
                            &[&*self.gate_buf, &*self.up_buf],
                            &sw_p,
                            s1(inter.div_ceil(sw_tx)),
                            s1(sw_tx),
                        );
                        dispatch(
                            &enc,
                            &self.gemv_pso,
                            &[
                                &*self.gate_buf,
                                &*layer.down_w,
                                df,
                                du,
                                df,
                                &*self.hidden_buf,
                            ],
                            &mk_gemv(inter, h, 0, u32::MAX, 2),
                            s1(h.div_ceil(4)),
                            gemv_tg,
                        );
                    }
                }

                dispatch(
                    &enc,
                    &self.rmsnorm_pso,
                    &[&*self.hidden_buf, &*self.final_norm, &*self.normed_buf],
                    &norm_p,
                    s1(1),
                    s1(256),
                );
                dispatch(
                    &enc,
                    &self.gemv_pso,
                    &[
                        &*self.normed_buf,
                        &*self.lm_head_w,
                        df,
                        du,
                        df,
                        &*self.logits_buf,
                    ],
                    &mk_gemv(h, self.spec.vocab_size, 0, u32::MAX, 0),
                    s1(self.spec.vocab_size.div_ceil(4)),
                    gemv_tg,
                );
                if let Some(cap) = self.spec.final_logit_softcap {
                    let tx = self.spec.vocab_size.clamp(1, 256);
                    dispatch(
                        &enc,
                        &self.softcap_pso,
                        &[&*self.logits_buf],
                        &SoftcapParams {
                            vocab: self.spec.vocab_size as u32,
                            cap,
                            _p0: 0,
                            _p1: 0,
                        },
                        s1(self.spec.vocab_size.div_ceil(tx)),
                        s1(tx),
                    );
                }
                if run_argmax {
                    dispatch(
                        &enc,
                        &self.argmax_pso,
                        &[&*self.logits_buf, &*self.argmax_buf],
                        &VecParams {
                            n: self.spec.vocab_size as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                        s1(1),
                        s1(256),
                    );
                }
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd.commit();
            cmd.waitUntilCompleted();
            check_command_buffer_status(&cmd)?;
            self.current_pos = pos + 1;
            Ok(())
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    use super::{GenericLayerWeightsRef, GenericResidentArchSpec};
    use crate::metal_resident_quant::ResidentWeightPrecision;

    /// Non-Metal stub for `MetalGenericResidentSession`.
    pub struct MetalGenericResidentSession {
        spec: GenericResidentArchSpec,
    }

    impl MetalGenericResidentSession {
        pub fn new(
            spec: GenericResidentArchSpec,
            _: &[f32],
            _: &[GenericLayerWeightsRef<'_>],
            _: &[f32],
            _: &[f32],
        ) -> CoreResult<Self> {
            let _ = spec;
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
        pub fn new_with_precision(
            spec: GenericResidentArchSpec,
            e: &[f32],
            l: &[GenericLayerWeightsRef<'_>],
            fnw: &[f32],
            lm: &[f32],
            _: ResidentWeightPrecision,
        ) -> CoreResult<Self> {
            Self::new(spec, e, l, fnw, lm)
        }
        #[must_use]
        pub const fn spec(&self) -> &GenericResidentArchSpec {
            &self.spec
        }
        #[must_use]
        pub fn num_physical_layers(&self) -> usize {
            self.spec.num_layers
        }
        #[must_use]
        pub fn num_kv_slots(&self) -> usize {
            self.spec.total_kv_slots()
        }
        pub fn reset_kv(&mut self) {}
        pub fn step_token_logits(&mut self, _: u32, _: usize) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
        pub fn step_token_logits_with_passes(
            &mut self,
            _: u32,
            _: usize,
            _: usize,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
        pub fn step_token_argmax(&mut self, _: u32, _: usize) -> CoreResult<u32> {
            Err(CoreError::Unsupported(
                "MetalGenericResidentSession requires Apple Metal (`--features metal`)",
            ))
        }
    }
}

pub use imp::MetalGenericResidentSession;

#[cfg(test)]
#[allow(clippy::unwrap_used, unused_variables)]
mod tests {
    use super::*;

    struct OwnedLayer {
        attn_norm: Vec<f32>,
        q_w: Vec<f32>,
        k_w: Vec<f32>,
        v_w: Vec<f32>,
        o_w: Vec<f32>,
        q_bias: Option<Vec<f32>>,
        k_bias: Option<Vec<f32>>,
        v_bias: Option<Vec<f32>>,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        ffn_norm: Vec<f32>,
        router_w: Option<Vec<f32>>,
        gate_w: Vec<f32>,
        up_w: Vec<f32>,
        down_w: Vec<f32>,
    }

    impl OwnedLayer {
        fn as_ref(&self) -> GenericLayerWeightsRef<'_> {
            GenericLayerWeightsRef {
                attn_norm: &self.attn_norm,
                q_w: &self.q_w,
                k_w: &self.k_w,
                v_w: &self.v_w,
                o_w: &self.o_w,
                q_bias: self.q_bias.as_deref(),
                k_bias: self.k_bias.as_deref(),
                v_bias: self.v_bias.as_deref(),
                q_norm: self.q_norm.as_deref(),
                k_norm: self.k_norm.as_deref(),
                ffn_norm: &self.ffn_norm,
                router_w: self.router_w.as_deref(),
                gate_w: &self.gate_w,
                up_w: &self.up_w,
                down_w: &self.down_w,
            }
        }
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn build_model(
        spec: &GenericResidentArchSpec,
        seed: u64,
    ) -> (Vec<f32>, Vec<OwnedLayer>, Vec<f32>, Vec<f32>) {
        let (h, qd, kvd, inter, ne) = (
            spec.hidden_size,
            spec.q_dim(),
            spec.kv_dim(),
            spec.intermediate_size,
            spec.num_experts.max(1),
        );
        let embed = det_vec(spec.vocab_size * h, seed + 1, 0.35);
        let final_norm = det_vec(h, seed + 2, 0.1)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let lm_head = det_vec(h * spec.vocab_size, seed + 3, 0.25);
        let layers = (0..spec.num_layers)
            .map(|l| {
                let s = seed + 100 * (l as u64 + 1);
                OwnedLayer {
                    attn_norm: det_vec(h, s + 1, 0.1)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    q_w: det_vec(h * qd, s + 2, 0.2),
                    k_w: det_vec(h * kvd, s + 3, 0.2),
                    v_w: det_vec(h * kvd, s + 4, 0.2),
                    o_w: det_vec(qd * h, s + 5, 0.2),
                    q_bias: spec.qkv_bias.then(|| det_vec(qd, s + 6, 0.05)),
                    k_bias: spec.qkv_bias.then(|| det_vec(kvd, s + 7, 0.05)),
                    v_bias: spec.qkv_bias.then(|| det_vec(kvd, s + 8, 0.05)),
                    q_norm: spec.qk_norm.then(|| {
                        det_vec(spec.head_dim, s + 9, 0.1)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect()
                    }),
                    k_norm: spec.qk_norm.then(|| {
                        det_vec(spec.head_dim, s + 10, 0.1)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect()
                    }),
                    ffn_norm: det_vec(h, s + 11, 0.1)
                        .into_iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    router_w: (spec.num_experts > 0)
                        .then(|| det_vec(h * spec.num_experts, s + 12, 0.3)),
                    gate_w: det_vec(ne * h * inter, s + 13, 0.2),
                    up_w: det_vec(ne * h * inter, s + 14, 0.2),
                    down_w: det_vec(ne * inter * h, s + 15, 0.2),
                }
            })
            .collect();
        (embed, layers, final_norm, lm_head)
    }

    fn rms_f64(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
        let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64) + eps).sqrt();
        x.iter()
            .zip(w)
            .map(|(&v, &wi)| v * inv * f64::from(wi))
            .collect()
    }

    fn mv_f64(x: &[f64], w: &[f32], in_f: usize, out_f: usize, bias: Option<&[f32]>) -> Vec<f64> {
        (0..out_f)
            .map(|o| {
                let mut acc = bias.map_or(0.0, |b| f64::from(b[o]));
                for i in 0..in_f {
                    acc += x[i] * f64::from(w[i * out_f + o]);
                }
                acc
            })
            .collect()
    }

    fn cpu_ref_forward(
        spec: &GenericResidentArchSpec,
        embed: &[f32],
        layers: &[OwnedLayer],
        final_norm: &[f32],
        lm_head: &[f32],
        tokens: &[u32],
        active_passes: usize,
    ) -> Vec<Vec<f64>> {
        let (h, qd, kvd, inter, kv_cap, rot) = (
            spec.hidden_size,
            spec.q_dim(),
            spec.kv_dim(),
            spec.intermediate_size,
            spec.kv_capacity(),
            spec.rotary_dim(),
        );
        let half_rot = rot / 2;
        let inv_f: Vec<f64> = (0..half_rot)
            .map(|i| 1.0 / f64::from(spec.rope_theta).powf((2 * i) as f64 / rot as f64))
            .collect();
        let sched = spec.execution_schedule(active_passes).unwrap();
        let mut kc = vec![vec![0.0_f64; kv_cap * kvd]; spec.total_kv_slots()];
        let mut vc = vec![vec![0.0_f64; kv_cap * kvd]; spec.total_kv_slots()];
        let mut out = Vec::with_capacity(tokens.len());

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut hidden: Vec<f64> = embed[(tok as usize) * h..(tok as usize + 1) * h]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let ws = spec
                .sliding_window_size
                .map_or(0, |w| (pos + 1).saturating_sub(w));
            let slot = pos % kv_cap;
            for &(phys, kv_slot) in &sched {
                let l = &layers[phys];
                let xn = rms_f64(&hidden, &l.attn_norm, f64::from(spec.rms_norm_eps));
                let mut q = mv_f64(&xn, &l.q_w, h, qd, l.q_bias.as_deref());
                let mut k = mv_f64(&xn, &l.k_w, h, kvd, l.k_bias.as_deref());
                let v = mv_f64(&xn, &l.v_w, h, kvd, l.v_bias.as_deref());
                if let (Some(qn), Some(kn)) = (l.q_norm.as_deref(), l.k_norm.as_deref()) {
                    for hd in 0..spec.num_heads {
                        let s = hd * spec.head_dim;
                        let n = rms_f64(&q[s..s + spec.head_dim], qn, f64::from(spec.rms_norm_eps));
                        q[s..s + spec.head_dim].copy_from_slice(&n);
                    }
                    for hd in 0..spec.num_kv_heads {
                        let s = hd * spec.head_dim;
                        let n = rms_f64(&k[s..s + spec.head_dim], kn, f64::from(spec.rms_norm_eps));
                        k[s..s + spec.head_dim].copy_from_slice(&n);
                    }
                }
                for (arr, nh) in [(&mut q, spec.num_heads), (&mut k, spec.num_kv_heads)] {
                    for hd in 0..nh {
                        for d in 0..half_rot {
                            let (s, c) = ((pos as f64) * inv_f[d]).sin_cos();
                            let off = hd * spec.head_dim;
                            let (a0, a1) = (arr[off + d], arr[off + d + half_rot]);
                            arr[off + d] = a0 * c - a1 * s;
                            arr[off + d + half_rot] = a0 * s + a1 * c;
                        }
                    }
                }
                kc[kv_slot][slot * kvd..(slot + 1) * kvd].copy_from_slice(&k);
                vc[kv_slot][slot * kvd..(slot + 1) * kvd].copy_from_slice(&v);
                let (gqa, scale) = (
                    spec.num_heads / spec.num_kv_heads,
                    1.0 / (spec.head_dim as f64).sqrt(),
                );
                let mut attn = vec![0.0_f64; qd];
                for qh in 0..spec.num_heads {
                    let kvh = qh / gqa;
                    let scores: Vec<f64> = (ws..=pos)
                        .map(|t| {
                            let sl = t % kv_cap;
                            (0..spec.head_dim)
                                .map(|d| {
                                    q[qh * spec.head_dim + d]
                                        * kc[kv_slot][sl * kvd + kvh * spec.head_dim + d]
                                })
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let ms = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - ms).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for (idx, t) in (ws..=pos).enumerate() {
                        let (wt, sl) = (exps[idx] / denom, t % kv_cap);
                        for d in 0..spec.head_dim {
                            attn[qh * spec.head_dim + d] +=
                                wt * vc[kv_slot][sl * kvd + kvh * spec.head_dim + d];
                        }
                    }
                }
                for (dst, o) in hidden.iter_mut().zip(mv_f64(&attn, &l.o_w, qd, h, None)) {
                    *dst += o;
                }

                let fn_in = rms_f64(&hidden, &l.ffn_norm, f64::from(spec.rms_norm_eps));
                if let Some(rw) = l.router_w.as_deref() {
                    let rl = mv_f64(&fn_in, rw, h, spec.num_experts, None);
                    let mr = rl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut pr: Vec<f64> = rl.iter().map(|&v| (v - mr).exp()).collect();
                    let sp: f64 = pr.iter().sum();
                    for p in &mut pr {
                        *p /= sp;
                    }
                    let mut ord: Vec<usize> = (0..spec.num_experts).collect();
                    ord.sort_by(|&a, &b| pr[b].total_cmp(&pr[a]).then_with(|| a.cmp(&b)));
                    ord.truncate(spec.top_k_experts);
                    let ts: f64 = ord.iter().map(|&e| pr[e]).sum();
                    for &e in &ord {
                        let ew = pr[e] / ts;
                        let g = mv_f64(
                            &fn_in,
                            &l.gate_w[e * h * inter..(e + 1) * h * inter],
                            h,
                            inter,
                            None,
                        );
                        let u = mv_f64(
                            &fn_in,
                            &l.up_w[e * h * inter..(e + 1) * h * inter],
                            h,
                            inter,
                            None,
                        );
                        let act: Vec<f64> = g
                            .iter()
                            .zip(&u)
                            .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                            .collect();
                        for (dst, d) in hidden.iter_mut().zip(mv_f64(
                            &act,
                            &l.down_w[e * inter * h..(e + 1) * inter * h],
                            inter,
                            h,
                            None,
                        )) {
                            *dst += ew * d;
                        }
                    }
                } else {
                    let g = mv_f64(&fn_in, &l.gate_w, h, inter, None);
                    let u = mv_f64(&fn_in, &l.up_w, h, inter, None);
                    let act: Vec<f64> = g
                        .iter()
                        .zip(&u)
                        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                        .collect();
                    for (dst, d) in hidden
                        .iter_mut()
                        .zip(mv_f64(&act, &l.down_w, inter, h, None))
                    {
                        *dst += d;
                    }
                }
            }
            let fn_out = rms_f64(&hidden, final_norm, f64::from(spec.rms_norm_eps));
            let mut logits = mv_f64(&fn_out, lm_head, h, spec.vocab_size, None);
            if let Some(cap) = spec.final_logit_softcap {
                let c = f64::from(cap);
                for v in &mut logits {
                    *v = c * (*v / c).tanh();
                }
            }
            out.push(logits);
        }
        out
    }

    #[test]
    fn test_generic_resident_qwen3_gpu_fp64_parity() {
        let spec = GenericResidentArchSpec {
            family: GenericResidentFamily::Qwen3,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            vocab_size: 48,
            max_seq_len: 16,
            qk_norm: true,
            qkv_bias: false,
            partial_rotary_factor: 1.0,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window_size: None,
            final_logit_softcap: None,
            loop_start: 0,
            loop_end: 0,
            loop_passes: 1,
            num_experts: 0,
            top_k_experts: 0,
        };
        let (embed, layers, final_norm, lm_head) = build_model(&spec, 42);
        let refs: Vec<_> = layers.iter().map(OwnedLayer::as_ref).collect();
        let tokens = [3u32, 11, 27, 5];
        let ref_logits = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 1);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let mut sess =
                MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head)
                    .unwrap();
            for (pos, &tok) in tokens.iter().enumerate() {
                let gpu = sess.step_token_logits(tok, pos).unwrap();
                let max_err = gpu
                    .iter()
                    .zip(&ref_logits[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err <= 5e-3, "Qwen3 pos={pos} max_err={max_err} > 5e-3");
            }
            sess.reset_kv();
            let argmax = sess.step_token_argmax(tokens[0], 0).unwrap();
            let ref_argmax = ref_logits[0]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert_eq!(argmax, ref_argmax);
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        assert!(
            MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head).is_err()
        );
    }

    #[test]
    fn test_generic_resident_varloop_swa_softcap_gpu_parity_and_depth_scaling() {
        let spec = GenericResidentArchSpec {
            family: GenericResidentFamily::Inkling2VarLoop,
            hidden_size: 32,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            vocab_size: 40,
            max_seq_len: 16,
            qk_norm: true,
            qkv_bias: false,
            partial_rotary_factor: 0.25,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window_size: Some(2),
            final_logit_softcap: Some(30.0),
            loop_start: 1,
            loop_end: 3,
            loop_passes: 3,
            num_experts: 0,
            top_k_experts: 0,
        };
        let (embed, layers, final_norm, lm_head) = build_model(&spec, 9001);
        let refs: Vec<_> = layers.iter().map(OwnedLayer::as_ref).collect();
        let tokens = [2u32, 9, 17, 25];
        let ref_3p = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 3);
        let ref_1p = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 1);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let mut sess =
                MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head)
                    .unwrap();
            assert_eq!(sess.num_physical_layers(), 4);
            assert_eq!(sess.num_kv_slots(), 8);

            let mut gpu_3p = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let logits = sess.step_token_logits_with_passes(tok, pos, 3).unwrap();
                let max_err = logits
                    .iter()
                    .zip(&ref_3p[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err <= 5e-3,
                    "VarLoop 3-pass pos={pos} max_err={max_err} > 5e-3"
                );
                gpu_3p.push(logits);
            }
            sess.reset_kv();
            let mut max_diff = 0.0_f64;
            for (pos, &tok) in tokens.iter().enumerate() {
                let logits = sess.step_token_logits_with_passes(tok, pos, 1).unwrap();
                let max_err = logits
                    .iter()
                    .zip(&ref_1p[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err <= 5e-3,
                    "VarLoop 1-pass pos={pos} max_err={max_err} > 5e-3"
                );
                for (&a, &b) in logits.iter().zip(&gpu_3p[pos]) {
                    max_diff = max_diff.max(f64::from((a - b).abs()));
                }
            }
            assert!(
                max_diff > 1e-2,
                "1-pass vs 3-pass must produce distinct outputs"
            );
        }
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        assert!(
            MetalGenericResidentSession::new(spec, &embed, &refs, &final_norm, &lm_head).is_err()
        );
    }

    #[test]
    fn test_generic_resident_qwen3_moe_and_q4_0_gpu() {
        let spec = GenericResidentArchSpec {
            family: GenericResidentFamily::Qwen3MoE,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            vocab_size: 32,
            max_seq_len: 8,
            qk_norm: true,
            qkv_bias: false,
            partial_rotary_factor: 1.0,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window_size: None,
            final_logit_softcap: None,
            loop_start: 0,
            loop_end: 0,
            loop_passes: 1,
            num_experts: 4,
            top_k_experts: 2,
        };
        let (embed, layers, final_norm, lm_head) = build_model(&spec, 777);
        let refs: Vec<_> = layers.iter().map(OwnedLayer::as_ref).collect();
        let tokens = [1u32, 6, 14];
        let ref_logits = cpu_ref_forward(&spec, &embed, &layers, &final_norm, &lm_head, &tokens, 1);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            let mut sess = MetalGenericResidentSession::new(
                spec.clone(),
                &embed,
                &refs,
                &final_norm,
                &lm_head,
            )
            .unwrap();
            for (pos, &tok) in tokens.iter().enumerate() {
                let gpu = sess.step_token_logits(tok, pos).unwrap();
                let max_err = gpu
                    .iter()
                    .zip(&ref_logits[pos])
                    .map(|(&g, &r)| (f64::from(g) - r).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err <= 5e-3,
                    "Qwen3MoE FP16 pos={pos} max_err={max_err} > 5e-3"
                );
            }
            let mut sess_q4 = MetalGenericResidentSession::new_with_precision(
                spec,
                &embed,
                &refs,
                &final_norm,
                &lm_head,
                ResidentWeightPrecision::Q4_0,
            )
            .unwrap();
            let q4_logits = sess_q4.step_token_logits(tokens[0], 0).unwrap();
            assert!(q4_logits.iter().all(|v| v.is_finite()));
        }
    }
}
