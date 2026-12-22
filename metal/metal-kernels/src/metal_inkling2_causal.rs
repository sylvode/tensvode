//! Batched Apple Silicon Metal GPU executor for fused `Inkling-2` causal decode and Loop-1
//! hidden extraction (`TVQPACK` v5).
//!
//! Collapses attention input projections (`wq`, `wk`, `wv`, `sink`, optional `rel`, optional
//! `gate`) into a single `MTLCommandBuffer`, collapses loop controller (`down -> gain & forget`)
//! into a single `MTLCommandBuffer` without bouncing intermediate rank vectors to CPU, and
//! executes fused per-group-32 (`Group32Q4` / `Group32Q2`) SITU MoE (`w13 -> w2_accum`) directly
//! on GPU over zero-copy UMA `Ds41SharedBuffer` slabs.

#![allow(unsafe_code)]

/// Embedded Metal Shading Language kernels for batched BF16 GEMV and Group32 SITU MoE.
pub const MSL_INKLING2_CAUSAL_SOURCE: &str = include_str!("metal_inkling2_causal.metal");

/// Named attention-input projection outputs preventing positional `(rel, gate)` tuple swaps.
#[derive(Clone, Debug)]
pub struct MetalInkling2AttnOut {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub sink: Vec<f32>,
    pub rel: Option<Vec<f32>>,
    pub gate: Option<Vec<f32>>,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
    };
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::{MSL_INKLING2_CAUSAL_SOURCE, MetalInkling2AttnOut};
    use crate::metal_ds41_gemv::Ds41SharedBuffer;
    use crate::metal_gpu_exec::imp::{
        MtlSize, check_command_buffer_status, compile_library, pipeline_from_library,
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2Bf16GemvParams {
        rows: u32,
        cols: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Ink2MoeW13Params {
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
    struct Ink2MoeW2Params {
        top_k: u32,
        h: u32,
        inter: u32,
        expert_bits: u32,
        exp_bytes_lo: u32,
        exp_bytes_hi: u32,
        exp_groups_lo: u32,
        exp_groups_hi: u32,
    }

    fn alloc_buf(
        device: &ProtocolObject<dyn MTLDevice>,
        bytes: usize,
        label: &str,
    ) -> CoreResult<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let len = bytes.max(16);
        device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInkling2CausalExec",
                    format!("failed allocating Metal scratch buffer {label} ({len} B)"),
                )
            })
    }

    fn ensure_buf(
        device: &ProtocolObject<dyn MTLDevice>,
        slot: &mut Retained<ProtocolObject<dyn MTLBuffer>>,
        bytes: usize,
        label: &str,
    ) -> CoreResult<()> {
        if slot.length() < bytes {
            *slot = alloc_buf(device, bytes, label)?;
        }
        Ok(())
    }

    #[inline]
    unsafe fn write_slice<T: Copy>(buf: &ProtocolObject<dyn MTLBuffer>, src: &[T]) {
        if !src.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    buf.contents().as_ptr().cast::<T>(),
                    src.len(),
                );
            }
        }
    }

    #[inline]
    unsafe fn read_f32(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; len];
        if len > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    buf.contents().as_ptr().cast::<f32>(),
                    out.as_mut_ptr(),
                    len,
                );
            }
        }
        out
    }

    /// Reusable Metal command queue, compiled PSOs, and UMA scratch buffers for batched
    /// `Inkling-2` causal inference.
    pub struct MetalInkling2CausalExec {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pso_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_moe_w13: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pso_moe_w2: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        x_a: Retained<ProtocolObject<dyn MTLBuffer>>,
        x_b: Retained<ProtocolObject<dyn MTLBuffer>>,
        x_c: Retained<ProtocolObject<dyn MTLBuffer>>,
        y_q: Retained<ProtocolObject<dyn MTLBuffer>>,
        y_k: Retained<ProtocolObject<dyn MTLBuffer>>,
        y_v: Retained<ProtocolObject<dyn MTLBuffer>>,
        y_sink: Retained<ProtocolObject<dyn MTLBuffer>>,
        y_rel: Retained<ProtocolObject<dyn MTLBuffer>>,
        y_gate: Retained<ProtocolObject<dyn MTLBuffer>>,
        y_out: Retained<ProtocolObject<dyn MTLBuffer>>,
        ctrl_mid: Retained<ProtocolObject<dyn MTLBuffer>>,
        exp_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
        exp_weights: Retained<ProtocolObject<dyn MTLBuffer>>,
        moe_mid: Retained<ProtocolObject<dyn MTLBuffer>>,
    }

    // SAFETY: Metal device, queue, pipelines, and buffers are owned exclusively by `&mut self`
    // during execution and safe to move across threads.
    unsafe impl Send for MetalInkling2CausalExec {}

    impl MetalInkling2CausalExec {
        /// Compiles the `Inkling-2` causal Metal library and pre-allocates reusable UMA scratch
        /// buffers sized for `(hidden_size, q_dim, kv_dim, n_head, d_rel, inter, max_top_k, vocab)`.
        #[allow(clippy::too_many_arguments)]
        pub fn try_new(
            hidden_size: usize,
            q_dim: usize,
            kv_dim: usize,
            n_head: usize,
            d_rel: usize,
            inter: usize,
            max_top_k: usize,
            vocab_size: usize,
        ) -> CoreResult<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInkling2CausalExec::try_new",
                    "no Apple Metal GPU device available",
                )
            })?;
            let queue = device.newCommandQueue().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "MetalInkling2CausalExec::try_new",
                    "failed creating MTLCommandQueue",
                )
            })?;
            let lib = compile_library(&device, MSL_INKLING2_CAUSAL_SOURCE)?;
            let pso_bf16 = pipeline_from_library(&device, &lib, "tv_ink2_metal_bf16_gemv")?;
            let pso_moe_w13 =
                pipeline_from_library(&device, &lib, "tv_ink2_metal_moe_g32_situ_w13")?;
            let pso_moe_w2 =
                pipeline_from_library(&device, &lib, "tv_ink2_metal_moe_g32_w2_accum")?;

            let max_in = (2 * hidden_size).max(q_dim).max(inter).max(16);
            let max_out = vocab_size.max(hidden_size).max(q_dim).max(16);
            let rel_dim = n_head.saturating_mul(d_rel).max(16);
            let top_k_cap = max_top_k.max(1);

            Ok(Self {
                x_a: alloc_buf(&device, max_in * 4, "x_a")?,
                x_b: alloc_buf(&device, hidden_size.max(16) * 4, "x_b")?,
                x_c: alloc_buf(&device, hidden_size.max(16) * 4, "x_c")?,
                y_q: alloc_buf(&device, q_dim.max(hidden_size).max(16) * 4, "y_q")?,
                y_k: alloc_buf(&device, kv_dim.max(16) * 4, "y_k")?,
                y_v: alloc_buf(&device, kv_dim.max(16) * 4, "y_v")?,
                y_sink: alloc_buf(&device, n_head.max(16) * 4, "y_sink")?,
                y_rel: alloc_buf(&device, rel_dim * 4, "y_rel")?,
                y_gate: alloc_buf(&device, q_dim.max(16) * 4, "y_gate")?,
                y_out: alloc_buf(&device, max_out * 4, "y_out")?,
                ctrl_mid: alloc_buf(&device, 256 * 4, "ctrl_mid")?,
                exp_ids: alloc_buf(&device, top_k_cap * 4, "exp_ids")?,
                exp_weights: alloc_buf(&device, top_k_cap * 4, "exp_weights")?,
                moe_mid: alloc_buf(&device, top_k_cap * inter.max(16) * 4, "moe_mid")?,
                device,
                queue,
                pso_bf16,
                pso_moe_w13,
                pso_moe_w2,
            })
        }

        #[inline]
        unsafe fn encode_bf16_gemv(
            enc: &AnyObject,
            pso: &ProtocolObject<dyn MTLComputePipelineState>,
            w_buf: &ProtocolObject<dyn MTLBuffer>,
            x_buf: &ProtocolObject<dyn MTLBuffer>,
            y_buf: &ProtocolObject<dyn MTLBuffer>,
            rows: usize,
            cols: usize,
        ) {
            let pso_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(pso).cast::<AnyObject>()) };
            let w_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(w_buf).cast::<AnyObject>()) };
            let x_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(x_buf).cast::<AnyObject>()) };
            let y_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(y_buf).cast::<AnyObject>()) };
            let params = Ink2Bf16GemvParams {
                rows: rows as u32,
                cols: cols as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let grid = MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2Bf16GemvParams>(),
                    atIndex: 3usize
                ];
                let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }

        /// Executes all attention-input BF16 projections (`wq`, `wk`, `wv`, `sink`, optional `rel`,
        /// optional `gate`) inside ONE single `MTLCommandBuffer`.
        #[allow(clippy::too_many_arguments)]
        pub fn batch_project_attn_inputs(
            &mut self,
            wq: (&Ds41SharedBuffer, usize, usize),
            wk: (&Ds41SharedBuffer, usize, usize),
            wv: (&Ds41SharedBuffer, usize, usize),
            sink: (&Ds41SharedBuffer, usize, usize),
            rel: Option<(&Ds41SharedBuffer, usize, usize)>,
            gate: Option<(&Ds41SharedBuffer, usize, usize)>,
            q_in: &[f32],
            k_in: &[f32],
            v_in: &[f32],
        ) -> CoreResult<MetalInkling2AttnOut> {
            if q_in.len() != wq.2
                || k_in.len() != wk.2
                || v_in.len() != wv.2
                || q_in.len() != sink.2
            {
                return Err(CoreError::InvalidLayout(
                    "Metal batch_project_attn_inputs input length mismatch",
                ));
            }
            if let Some(r) = rel
                && q_in.len() != r.2
            {
                return Err(CoreError::InvalidLayout(
                    "Metal batch_project_attn_inputs rel cols mismatch",
                ));
            }
            if let Some(g) = gate
                && q_in.len() != g.2
            {
                return Err(CoreError::InvalidLayout(
                    "Metal batch_project_attn_inputs gate cols mismatch",
                ));
            }
            ensure_buf(&self.device, &mut self.x_a, q_in.len() * 4, "x_a")?;
            ensure_buf(&self.device, &mut self.x_b, k_in.len() * 4, "x_b")?;
            ensure_buf(&self.device, &mut self.x_c, v_in.len() * 4, "x_c")?;
            ensure_buf(&self.device, &mut self.y_q, wq.1 * 4, "y_q")?;
            ensure_buf(&self.device, &mut self.y_k, wk.1 * 4, "y_k")?;
            ensure_buf(&self.device, &mut self.y_v, wv.1 * 4, "y_v")?;
            ensure_buf(&self.device, &mut self.y_sink, sink.1 * 4, "y_sink")?;
            if let Some(r) = rel {
                ensure_buf(&self.device, &mut self.y_rel, r.1 * 4, "y_rel")?;
            }
            if let Some(g) = gate {
                ensure_buf(&self.device, &mut self.y_gate, g.1 * 4, "y_gate")?;
            }

            unsafe {
                write_slice(&self.x_a, q_in);
                write_slice(&self.x_b, k_in);
                write_slice(&self.x_c, v_in);
            }

            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "batch_project_attn_inputs",
                    "failed allocating MTLCommandBuffer",
                )
            })?;
            unsafe {
                let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
                let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    wq.0.mtl_buf(),
                    &self.x_a,
                    &self.y_q,
                    wq.1,
                    wq.2,
                );
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    wk.0.mtl_buf(),
                    &self.x_b,
                    &self.y_k,
                    wk.1,
                    wk.2,
                );
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    wv.0.mtl_buf(),
                    &self.x_c,
                    &self.y_v,
                    wv.1,
                    wv.2,
                );
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    sink.0.mtl_buf(),
                    &self.x_a,
                    &self.y_sink,
                    sink.1,
                    sink.2,
                );
                if let Some(r) = rel {
                    Self::encode_bf16_gemv(
                        &enc,
                        &self.pso_bf16,
                        r.0.mtl_buf(),
                        &self.x_a,
                        &self.y_rel,
                        r.1,
                        r.2,
                    );
                }
                if let Some(g) = gate {
                    Self::encode_bf16_gemv(
                        &enc,
                        &self.pso_bf16,
                        g.0.mtl_buf(),
                        &self.x_a,
                        &self.y_gate,
                        g.1,
                        g.2,
                    );
                }
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;

            Ok(MetalInkling2AttnOut {
                q: unsafe { read_f32(&self.y_q, wq.1) },
                k: unsafe { read_f32(&self.y_k, wk.1) },
                v: unsafe { read_f32(&self.y_v, wv.1) },
                sink: unsafe { read_f32(&self.y_sink, sink.1) },
                rel: rel.map(|r| unsafe { read_f32(&self.y_rel, r.1) }),
                gate: gate.map(|g| unsafe { read_f32(&self.y_gate, g.1) }),
            })
        }

        /// Executes `mid = down(gate_in_2h); gain = W_gain(mid); forget = W_forget(mid)` inside
        /// ONE single `MTLCommandBuffer` without bouncing `mid` to host memory.
        pub fn batch_run_loop_controller(
            &mut self,
            down: (&Ds41SharedBuffer, usize, usize),
            gain: (&Ds41SharedBuffer, usize, usize),
            forget: (&Ds41SharedBuffer, usize, usize),
            gate_in_2h: &[f32],
        ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
            if gate_in_2h.len() != down.2 || gain.2 != down.1 || forget.2 != down.1 {
                return Err(CoreError::InvalidLayout(
                    "Metal batch_run_loop_controller shape mismatch",
                ));
            }
            ensure_buf(&self.device, &mut self.x_a, gate_in_2h.len() * 4, "x_a")?;
            ensure_buf(&self.device, &mut self.ctrl_mid, down.1 * 4, "ctrl_mid")?;
            ensure_buf(&self.device, &mut self.y_q, gain.1 * 4, "y_q")?;
            ensure_buf(&self.device, &mut self.y_out, forget.1 * 4, "y_out")?;
            unsafe { write_slice(&self.x_a, gate_in_2h) };

            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "batch_run_loop_controller",
                    "failed allocating MTLCommandBuffer",
                )
            })?;
            unsafe {
                let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
                let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    down.0.mtl_buf(),
                    &self.x_a,
                    &self.ctrl_mid,
                    down.1,
                    down.2,
                );
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    gain.0.mtl_buf(),
                    &self.ctrl_mid,
                    &self.y_q,
                    gain.1,
                    gain.2,
                );
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    forget.0.mtl_buf(),
                    &self.ctrl_mid,
                    &self.y_out,
                    forget.1,
                    forget.2,
                );
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;

            Ok((unsafe { read_f32(&self.y_q, gain.1) }, unsafe {
                read_f32(&self.y_out, forget.1)
            }))
        }

        /// Executes a single resident BF16 GEMV using pre-allocated UMA scratch buffers.
        pub fn gemv_bf16(
            &mut self,
            w: &Ds41SharedBuffer,
            rows: usize,
            cols: usize,
            x: &[f32],
        ) -> CoreResult<Vec<f32>> {
            if rows == 0 || cols == 0 || x.len() != cols {
                return Err(CoreError::InvalidLayout("Metal gemv_bf16 shape mismatch"));
            }
            ensure_buf(&self.device, &mut self.x_a, cols * 4, "x_a")?;
            ensure_buf(&self.device, &mut self.y_out, rows * 4, "y_out")?;
            unsafe { write_slice(&self.x_a, x) };

            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "gemv_bf16",
                    "failed allocating MTLCommandBuffer",
                )
            })?;
            unsafe {
                let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
                let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
                Self::encode_bf16_gemv(
                    &enc,
                    &self.pso_bf16,
                    w.mtl_buf(),
                    &self.x_a,
                    &self.y_out,
                    rows,
                    cols,
                );
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            Ok(unsafe { read_f32(&self.y_out, rows) })
        }

        /// Executes fused per-group-32 (`Group32Q4` / `Group32Q2`) MoE `w13 + SITU` followed by
        /// `w2 + routing-weight accumulate` inside ONE single `MTLCommandBuffer`.
        #[allow(clippy::too_many_arguments)]
        pub fn batch_run_moe_g32_situ(
            &mut self,
            w13_packed: &Ds41SharedBuffer,
            w13_scales: &Ds41SharedBuffer,
            w13_exp_bytes: u64,
            w13_exp_groups: u64,
            w2_packed: &Ds41SharedBuffer,
            w2_scales: &Ds41SharedBuffer,
            w2_exp_bytes: u64,
            w2_exp_groups: u64,
            expert_bits: u32,
            h: usize,
            inter: usize,
            x: &[f32],
            exp_ids: &[u32],
            exp_weights: &[f32],
            situ_beta: f32,
            situ_linear_beta: f32,
        ) -> CoreResult<Vec<f32>> {
            let top_k = exp_ids.len();
            if top_k == 0 || exp_weights.len() != top_k || x.len() != h || h == 0 || inter == 0 {
                return Err(CoreError::InvalidLayout(
                    "Metal batch_run_moe_g32_situ shape mismatch",
                ));
            }
            if expert_bits != 4 && expert_bits != 2 {
                return Err(CoreError::InvalidLayout(
                    "Metal batch_run_moe_g32_situ unsupported expert_bits",
                ));
            }
            ensure_buf(&self.device, &mut self.x_a, h * 4, "x_a")?;
            ensure_buf(&self.device, &mut self.exp_ids, top_k * 4, "exp_ids")?;
            ensure_buf(
                &self.device,
                &mut self.exp_weights,
                top_k * 4,
                "exp_weights",
            )?;
            ensure_buf(
                &self.device,
                &mut self.moe_mid,
                top_k * inter * 4,
                "moe_mid",
            )?;
            ensure_buf(&self.device, &mut self.y_out, h * 4, "y_out")?;

            unsafe {
                write_slice(&self.x_a, x);
                write_slice(&self.exp_ids, exp_ids);
                write_slice(&self.exp_weights, exp_weights);
            }

            let inv_beta = 1.0_f32 / situ_beta.max(1e-6);
            let inv_lb = if situ_linear_beta > 0.0 {
                1.0_f32 / situ_linear_beta
            } else {
                0.0
            };
            let w13_params = Ink2MoeW13Params {
                top_k: top_k as u32,
                inter: inter as u32,
                h: h as u32,
                expert_bits,
                exp_bytes_lo: w13_exp_bytes as u32,
                exp_bytes_hi: (w13_exp_bytes >> 32) as u32,
                exp_groups_lo: w13_exp_groups as u32,
                exp_groups_hi: (w13_exp_groups >> 32) as u32,
                beta: situ_beta,
                inv_beta,
                lb: situ_linear_beta,
                inv_lb,
            };
            let w2_params = Ink2MoeW2Params {
                top_k: top_k as u32,
                h: h as u32,
                inter: inter as u32,
                expert_bits,
                exp_bytes_lo: w2_exp_bytes as u32,
                exp_bytes_hi: (w2_exp_bytes >> 32) as u32,
                exp_groups_lo: w2_exp_groups as u32,
                exp_groups_hi: (w2_exp_groups >> 32) as u32,
            };

            let cmd_buf = self.queue.commandBuffer().ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "batch_run_moe_g32_situ",
                    "failed allocating MTLCommandBuffer",
                )
            })?;
            unsafe {
                let cmd_obj: &AnyObject = &*(core::ptr::from_ref(&*cmd_buf).cast::<AnyObject>());
                let enc: Retained<AnyObject> = msg_send![cmd_obj, computeCommandEncoder];
                let tg = MtlSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                };

                // Stage 1: w13 gate+up + SITU activation -> moe_mid[top_k, inter]
                let pso1_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*self.pso_moe_w13).cast::<AnyObject>());
                let w13_p_obj: &AnyObject =
                    &*(core::ptr::from_ref(w13_packed.mtl_buf()).cast::<AnyObject>());
                let w13_s_obj: &AnyObject =
                    &*(core::ptr::from_ref(w13_scales.mtl_buf()).cast::<AnyObject>());
                let eid_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*self.exp_ids).cast::<AnyObject>());
                let xa_obj: &AnyObject = &*(core::ptr::from_ref(&*self.x_a).cast::<AnyObject>());
                let mid_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*self.moe_mid).cast::<AnyObject>());
                let grid1 = MtlSize {
                    width: inter.div_ceil(4),
                    height: top_k,
                    depth: 1,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso1_obj];
                let _: () = msg_send![&*enc, setBuffer: w13_p_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![&*enc, setBuffer: w13_s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![&*enc, setBuffer: eid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![&*enc, setBuffer: xa_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 4usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&w13_params).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2MoeW13Params>(),
                    atIndex: 5usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid1, threadsPerThreadgroup: tg];

                // Stage 2: w2 down-projection + routing-weight accumulate -> y_out[h]
                let pso2_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*self.pso_moe_w2).cast::<AnyObject>());
                let w2_p_obj: &AnyObject =
                    &*(core::ptr::from_ref(w2_packed.mtl_buf()).cast::<AnyObject>());
                let w2_s_obj: &AnyObject =
                    &*(core::ptr::from_ref(w2_scales.mtl_buf()).cast::<AnyObject>());
                let ew_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*self.exp_weights).cast::<AnyObject>());
                let yout_obj: &AnyObject =
                    &*(core::ptr::from_ref(&*self.y_out).cast::<AnyObject>());
                let grid2 = MtlSize {
                    width: h.div_ceil(4),
                    height: 1,
                    depth: 1,
                };
                let _: () = msg_send![&*enc, setComputePipelineState: pso2_obj];
                let _: () = msg_send![&*enc, setBuffer: w2_p_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![&*enc, setBuffer: w2_s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![&*enc, setBuffer: eid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![&*enc, setBuffer: ew_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![&*enc, setBuffer: mid_obj, offset: 0usize, atIndex: 4usize];
                let _: () = msg_send![&*enc, setBuffer: yout_obj, offset: 0usize, atIndex: 5usize];
                let _: () = msg_send![
                    &*enc,
                    setBytes: core::ptr::from_ref(&w2_params).cast::<c_void>(),
                    length: core::mem::size_of::<Ink2MoeW2Params>(),
                    atIndex: 6usize
                ];
                let _: () =
                    msg_send![&*enc, dispatchThreadgroups: grid2, threadsPerThreadgroup: tg];

                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            Ok(unsafe { read_f32(&self.y_out, h) })
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

    use super::MetalInkling2AttnOut;
    use crate::metal_ds41_gemv::Ds41SharedBuffer;

    /// Non-Metal compile stub for [`MetalInkling2CausalExec`].
    pub struct MetalInkling2CausalExec;

    impl MetalInkling2CausalExec {
        #[allow(clippy::too_many_arguments)]
        pub fn try_new(
            _hidden_size: usize,
            _q_dim: usize,
            _kv_dim: usize,
            _n_head: usize,
            _d_rel: usize,
            _inter: usize,
            _max_top_k: usize,
            _vocab_size: usize,
        ) -> CoreResult<Self> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "MetalInkling2CausalExec::try_new",
                "MetalInkling2CausalExec requires macOS/iOS with feature `metal`",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn batch_project_attn_inputs(
            &mut self,
            _wq: (&Ds41SharedBuffer, usize, usize),
            _wk: (&Ds41SharedBuffer, usize, usize),
            _wv: (&Ds41SharedBuffer, usize, usize),
            _sink: (&Ds41SharedBuffer, usize, usize),
            _rel: Option<(&Ds41SharedBuffer, usize, usize)>,
            _gate: Option<(&Ds41SharedBuffer, usize, usize)>,
            _q_in: &[f32],
            _k_in: &[f32],
            _v_in: &[f32],
        ) -> CoreResult<MetalInkling2AttnOut> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "batch_project_attn_inputs",
                "MetalInkling2CausalExec requires macOS/iOS with feature `metal`",
            ))
        }

        pub fn batch_run_loop_controller(
            &mut self,
            _down: (&Ds41SharedBuffer, usize, usize),
            _gain: (&Ds41SharedBuffer, usize, usize),
            _forget: (&Ds41SharedBuffer, usize, usize),
            _gate_in_2h: &[f32],
        ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "batch_run_loop_controller",
                "MetalInkling2CausalExec requires macOS/iOS with feature `metal`",
            ))
        }

        pub fn gemv_bf16(
            &mut self,
            _w: &Ds41SharedBuffer,
            _rows: usize,
            _cols: usize,
            _x: &[f32],
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "gemv_bf16",
                "MetalInkling2CausalExec requires macOS/iOS with feature `metal`",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn batch_run_moe_g32_situ(
            &mut self,
            _w13_packed: &Ds41SharedBuffer,
            _w13_scales: &Ds41SharedBuffer,
            _w13_exp_bytes: u64,
            _w13_exp_groups: u64,
            _w2_packed: &Ds41SharedBuffer,
            _w2_scales: &Ds41SharedBuffer,
            _w2_exp_bytes: u64,
            _w2_exp_groups: u64,
            _expert_bits: u32,
            _h: usize,
            _inter: usize,
            _x: &[f32],
            _exp_ids: &[u32],
            _exp_weights: &[f32],
            _situ_beta: f32,
            _situ_linear_beta: f32,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "batch_run_moe_g32_situ",
                "MetalInkling2CausalExec requires macOS/iOS with feature `metal`",
            ))
        }
    }
}

pub use imp::MetalInkling2CausalExec;

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::metal_ds41_gemv::{Ds41SharedBuffer, gpu_ds41_recommended_working_set_bytes};

    fn f32_to_bf16_rne(v: f32) -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF_u32 + lsb) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits(u32::from(b) << 16)
    }

    fn f32_to_f16_simple(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;
        let half_exp = exp - 127 + 15;
        if half_exp <= 0 {
            return sign;
        }
        if half_exp >= 31 {
            return sign | 0x7bff;
        }
        sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1f);
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            return f32::from_bits(sign);
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn upload_bf16(w: &[f32]) -> (Ds41SharedBuffer, Vec<f32>) {
        let bf16: Vec<u16> = w.iter().copied().map(f32_to_bf16_rne).collect();
        let q_ref: Vec<f32> = bf16.iter().copied().map(bf16_to_f32).collect();
        let buf = Ds41SharedBuffer::from_u16_slice(&bf16).unwrap();
        (buf, q_ref)
    }

    fn cpu_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        (0..rows)
            .map(|r| {
                let row = &w[r * cols..(r + 1) * cols];
                row.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn metal_batched_bf16_attn_and_loop_ctrl_match_cpu_at_inkling2_large_dims() {
        if gpu_ds41_recommended_working_set_bytes().is_none() {
            return;
        }
        // Exact Inkling-2-Mini production dimensions: h=2304, q_dim=2048, kv_dim=1024,
        // n_head=16, d_rel=16 (rel_dim=256 != q_dim=2048), ctrl_rank=64.
        let h = 2304;
        let q_dim = 2048;
        let kv_dim = 1024;
        let n_head = 16;
        let d_rel = 16;
        let rel_dim = n_head * d_rel;
        let rank = 64;

        let mut exec =
            MetalInkling2CausalExec::try_new(h, q_dim, kv_dim, n_head, d_rel, 1152, 8, 4096)
                .unwrap();

        let q_in = det_vec(h, 1, 0.5);
        let k_in = det_vec(h, 2, 0.5);
        let v_in = det_vec(h, 3, 0.5);

        let (wq_buf, wq_ref) = upload_bf16(&det_vec(q_dim * h, 10, 0.04));
        let (wk_buf, wk_ref) = upload_bf16(&det_vec(kv_dim * h, 11, 0.04));
        let (wv_buf, wv_ref) = upload_bf16(&det_vec(kv_dim * h, 12, 0.04));
        let (sk_buf, sk_ref) = upload_bf16(&det_vec(n_head * h, 13, 0.04));
        let (rl_buf, rl_ref) = upload_bf16(&det_vec(rel_dim * h, 14, 0.04));
        let (gt_buf, gt_ref) = upload_bf16(&det_vec(q_dim * h, 15, 0.04));

        // 1. SWA layer: both `rel` (256) and `gate` (2048) present with distinct shapes & values.
        let out_swa = exec
            .batch_project_attn_inputs(
                (&wq_buf, q_dim, h),
                (&wk_buf, kv_dim, h),
                (&wv_buf, kv_dim, h),
                (&sk_buf, n_head, h),
                Some((&rl_buf, rel_dim, h)),
                Some((&gt_buf, q_dim, h)),
                &q_in,
                &k_in,
                &v_in,
            )
            .unwrap();
        assert!(max_abs_diff(&out_swa.q, &cpu_matvec(&wq_ref, &q_in, q_dim, h)) < 1e-4);
        assert!(max_abs_diff(&out_swa.k, &cpu_matvec(&wk_ref, &k_in, kv_dim, h)) < 1e-4);
        assert!(max_abs_diff(&out_swa.v, &cpu_matvec(&wv_ref, &v_in, kv_dim, h)) < 1e-4);
        assert!(max_abs_diff(&out_swa.sink, &cpu_matvec(&sk_ref, &q_in, n_head, h)) < 1e-4);
        let rel_out = out_swa.rel.as_ref().expect("SWA rel present");
        let gate_out = out_swa.gate.as_ref().expect("SWA gate present");
        assert_eq!(rel_out.len(), rel_dim);
        assert_eq!(gate_out.len(), q_dim);
        assert!(max_abs_diff(rel_out, &cpu_matvec(&rl_ref, &q_in, rel_dim, h)) < 1e-4);
        assert!(max_abs_diff(gate_out, &cpu_matvec(&gt_ref, &q_in, q_dim, h)) < 1e-4);

        // 2. Global layer: `rel` is None while `gate` (2048) is Some (regression for rel/gate swap).
        let out_global = exec
            .batch_project_attn_inputs(
                (&wq_buf, q_dim, h),
                (&wk_buf, kv_dim, h),
                (&wv_buf, kv_dim, h),
                (&sk_buf, n_head, h),
                None,
                Some((&gt_buf, q_dim, h)),
                &q_in,
                &k_in,
                &v_in,
            )
            .unwrap();
        assert!(out_global.rel.is_none());
        assert_eq!(out_global.gate.as_ref().unwrap().len(), q_dim);
        assert!(
            max_abs_diff(
                out_global.gate.as_ref().unwrap(),
                &cpu_matvec(&gt_ref, &q_in, q_dim, h)
            ) < 1e-4
        );

        // 3. Batched loop controller (`down 64x4608 -> gain/forget 2304x64` in one command buffer).
        let gate_in = det_vec(2 * h, 20, 0.4);
        let (dn_buf, dn_ref) = upload_bf16(&det_vec(rank * 2 * h, 21, 0.03));
        let (gn_buf, gn_ref) = upload_bf16(&det_vec(h * rank, 22, 0.05));
        let (fg_buf, fg_ref) = upload_bf16(&det_vec(h * rank, 23, 0.05));
        let (gain_gpu, forget_gpu) = exec
            .batch_run_loop_controller(
                (&dn_buf, rank, 2 * h),
                (&gn_buf, h, rank),
                (&fg_buf, h, rank),
                &gate_in,
            )
            .unwrap();
        let mid_ref = cpu_matvec(&dn_ref, &gate_in, rank, 2 * h);
        let gain_ref = cpu_matvec(&gn_ref, &mid_ref, h, rank);
        let forget_ref = cpu_matvec(&fg_ref, &mid_ref, h, rank);
        assert!(max_abs_diff(&gain_gpu, &gain_ref) < 2e-4);
        assert!(max_abs_diff(&forget_gpu, &forget_ref) < 2e-4);

        // 4. Non-multiple-of-4 scalar tail check (`rows=19, cols=37`).
        let x_odd = det_vec(37, 30, 0.5);
        let (w_odd_buf, w_odd_ref) = upload_bf16(&det_vec(19 * 37, 31, 0.1));
        let y_odd_gpu = exec.gemv_bf16(&w_odd_buf, 19, 37, &x_odd).unwrap();
        let y_odd_ref = cpu_matvec(&w_odd_ref, &x_odd, 19, 37);
        assert!(max_abs_diff(&y_odd_gpu, &y_odd_ref) < 1e-4);
    }

    #[test]
    fn metal_moe_g32_situ_matches_cpu_at_inkling2_large_dims_and_detects_1byte_mutation() {
        if gpu_ds41_recommended_working_set_bytes().is_none() {
            return;
        }
        // Test both real Inkling-2-Mini dims (`h=2304, inter=1152, top_k=8`, 4-bit aligned fast
        // path) and unaligned 2-bit / 4-bit general paths (`h=20, inter=10, top_k=2`).
        for &(h, inter, n_exp, top_k, expert_bits) in &[
            (2304_usize, 1152_usize, 10_usize, 8_usize, 4_u32),
            (256_usize, 128_usize, 6_usize, 4_usize, 2_u32),
            (20_usize, 10_usize, 4_usize, 2_usize, 4_u32),
            (20_usize, 10_usize, 4_usize, 2_usize, 2_u32),
        ] {
            let w13_elems = 2 * inter * h;
            let w2_elems = h * inter;
            let w13_exp_bytes = if expert_bits == 4 {
                w13_elems.div_ceil(2)
            } else {
                w13_elems.div_ceil(4)
            };
            let w2_exp_bytes = if expert_bits == 4 {
                w2_elems.div_ceil(2)
            } else {
                w2_elems.div_ceil(4)
            };
            let w13_exp_groups = w13_elems.div_ceil(32);
            let w2_exp_groups = w2_elems.div_ceil(32);

            let mut s = 0x1234_5678_9ABC_DEF0_u64 ^ (h as u64) ^ (u64::from(expert_bits) << 16);
            let mut next_u8 = || -> u8 {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (s >> 56) as u8
            };
            let w13_packed_vec: Vec<u8> = (0..n_exp * w13_exp_bytes).map(|_| next_u8()).collect();
            let w2_packed_vec: Vec<u8> = (0..n_exp * w2_exp_bytes).map(|_| next_u8()).collect();
            let w13_scales_vec: Vec<u16> = (0..n_exp * w13_exp_groups)
                .map(|_| f32_to_f16_simple(0.002 + f32::from(next_u8()) * 0.0001))
                .collect();
            let w2_scales_vec: Vec<u16> = (0..n_exp * w2_exp_groups)
                .map(|_| f32_to_f16_simple(0.002 + f32::from(next_u8()) * 0.0001))
                .collect();

            let x = det_vec(h, 99 + h as u64, 0.5);
            let exp_ids: Vec<u32> = (0..top_k as u32)
                .map(|i| (i * 3 + 1) % n_exp as u32)
                .collect();
            let exp_weights: Vec<f32> = (0..top_k).map(|i| 0.1 + 0.05 * (i as f32 + 1.0)).collect();
            let beta = 4.0_f32;
            let lb = 8.0_f32;

            // Exact CPU reference matching `Inkling2PackedExpertSlab::dot_row` + SITU.
            let mut cpu_out = vec![0.0_f32; h];
            for (&eid_u32, &rw) in exp_ids.iter().zip(exp_weights.iter()) {
                let eid = eid_u32 as usize;
                let p13 = &w13_packed_vec[eid * w13_exp_bytes..(eid + 1) * w13_exp_bytes];
                let s13 = &w13_scales_vec[eid * w13_exp_groups..(eid + 1) * w13_exp_groups];
                let mut mid = vec![0.0_f32; inter];
                for (j, mid_slot) in mid.iter_mut().enumerate().take(inter) {
                    let mut gv = 0.0_f32;
                    let mut uv = 0.0_f32;
                    for (c, &xv) in x.iter().enumerate().take(h) {
                        let gi = j * h + c;
                        let ui = (inter + j) * h + c;
                        let (gw, uw) = if expert_bits == 4 {
                            let gc = if (gi & 1) == 0 {
                                p13[gi >> 1] & 0x0f
                            } else {
                                (p13[gi >> 1] >> 4) & 0x0f
                            };
                            let uc = if (ui & 1) == 0 {
                                p13[ui >> 1] & 0x0f
                            } else {
                                (p13[ui >> 1] >> 4) & 0x0f
                            };
                            (
                                (f32::from(gc) - 7.5) * f16_to_f32(s13[gi >> 5]),
                                (f32::from(uc) - 7.5) * f16_to_f32(s13[ui >> 5]),
                            )
                        } else {
                            let gc = (p13[gi >> 2] >> ((gi & 3) * 2)) & 3;
                            let uc = (p13[ui >> 2] >> ((ui & 3) * 2)) & 3;
                            (
                                (f32::from(gc) - 1.5) * f16_to_f32(s13[gi >> 5]),
                                (f32::from(uc) - 1.5) * f16_to_f32(s13[ui >> 5]),
                            )
                        };
                        gv += gw * xv;
                        uv += uw * xv;
                    }
                    let sig = 1.0_f32 / (1.0_f32 + (-gv).exp());
                    *mid_slot = (beta * (gv / beta).tanh() * sig) * (lb * (uv / lb).tanh());
                }
                let p2 = &w2_packed_vec[eid * w2_exp_bytes..(eid + 1) * w2_exp_bytes];
                let s2 = &w2_scales_vec[eid * w2_exp_groups..(eid + 1) * w2_exp_groups];
                for (r, out_slot) in cpu_out.iter_mut().enumerate().take(h) {
                    let mut acc = 0.0_f32;
                    for (c, &mv) in mid.iter().enumerate().take(inter) {
                        let wi = r * inter + c;
                        let wv = if expert_bits == 4 {
                            let wc = if (wi & 1) == 0 {
                                p2[wi >> 1] & 0x0f
                            } else {
                                (p2[wi >> 1] >> 4) & 0x0f
                            };
                            (f32::from(wc) - 7.5) * f16_to_f32(s2[wi >> 5])
                        } else {
                            let wc = (p2[wi >> 2] >> ((wi & 3) * 2)) & 3;
                            (f32::from(wc) - 1.5) * f16_to_f32(s2[wi >> 5])
                        };
                        acc += wv * mv;
                    }
                    *out_slot += rw * acc;
                }
            }

            let w13_p_buf = Ds41SharedBuffer::from_bytes(&w13_packed_vec).unwrap();
            let w13_s_buf = Ds41SharedBuffer::from_u16_slice(&w13_scales_vec).unwrap();
            let mut w2_p_buf = Ds41SharedBuffer::from_bytes(&w2_packed_vec).unwrap();
            let w2_s_buf = Ds41SharedBuffer::from_u16_slice(&w2_scales_vec).unwrap();

            let mut exec =
                MetalInkling2CausalExec::try_new(h, h, h, 4, 4, inter, top_k, 128).unwrap();
            let gpu_out = exec
                .batch_run_moe_g32_situ(
                    &w13_p_buf,
                    &w13_s_buf,
                    w13_exp_bytes as u64,
                    w13_exp_groups as u64,
                    &w2_p_buf,
                    &w2_s_buf,
                    w2_exp_bytes as u64,
                    w2_exp_groups as u64,
                    expert_bits,
                    h,
                    inter,
                    &x,
                    &exp_ids,
                    &exp_weights,
                    beta,
                    lb,
                )
                .unwrap();
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            assert!(
                diff < 5e-4,
                "Metal MoE g32 parity failed (h={h}, inter={inter}, bits={expert_bits}): max_diff={diff:.6}"
            );

            // Negative control: flip 1 byte inside active expert 0's w2 -> GPU output MUST change
            // (and flipping the first 16-byte group must diverge materially).
            let active_eid = exp_ids[0] as usize;
            w2_p_buf.as_bytes_mut()[active_eid * w2_exp_bytes] ^= 0xFF;
            let gpu_mut_1b = exec
                .batch_run_moe_g32_situ(
                    &w13_p_buf,
                    &w13_s_buf,
                    w13_exp_bytes as u64,
                    w13_exp_groups as u64,
                    &w2_p_buf,
                    &w2_s_buf,
                    w2_exp_bytes as u64,
                    w2_exp_groups as u64,
                    expert_bits,
                    h,
                    inter,
                    &x,
                    &exp_ids,
                    &exp_weights,
                    beta,
                    lb,
                )
                .unwrap();
            assert_ne!(
                gpu_out, gpu_mut_1b,
                "1-byte active expert mutation must change Metal MoE output"
            );
            let mut_span = w2_exp_bytes.min(16);
            for b in &mut w2_p_buf.as_bytes_mut()
                [active_eid * w2_exp_bytes..active_eid * w2_exp_bytes + mut_span]
            {
                *b ^= 0xAA;
            }
            let gpu_mut = exec
                .batch_run_moe_g32_situ(
                    &w13_p_buf,
                    &w13_s_buf,
                    w13_exp_bytes as u64,
                    w13_exp_groups as u64,
                    &w2_p_buf,
                    &w2_s_buf,
                    w2_exp_bytes as u64,
                    w2_exp_groups as u64,
                    expert_bits,
                    h,
                    inter,
                    &x,
                    &exp_ids,
                    &exp_weights,
                    beta,
                    lb,
                )
                .unwrap();
            assert!(
                max_abs_diff(&gpu_out, &gpu_mut) > 1e-6,
                "active expert group mutation must materially change Metal MoE output"
            );
        }
    }
}
