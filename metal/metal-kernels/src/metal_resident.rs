//! Single-command-buffer GPU-resident Transformer decode session for Apple Silicon Metal.
//!
//! Uploads all Transformer weights once at session creation as transposed `[out, in]` FP16
//! `MTLBuffer`s (`StorageModeShared`), pre-allocates all intermediate activation buffers and the
//! full per-layer FP16 GPU KV cache, and encodes every layer plus final RMSNorm and LM head into
//! a single `MTLCommandBuffer` / `MTLComputeCommandEncoder` per decode token with zero CPU
//! round-trips between layers.

use tensvode_core_error::{CoreError, CoreResult};

/// Static architecture specification for a GPU-resident autoregressive Transformer decode session.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidentTransformerSpec {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl ResidentTransformerSpec {
    /// Validates all architectural invariants required by the GPU-resident decode session.
    pub fn validate(&self) -> CoreResult<()> {
        if self.vocab_size == 0
            || self.hidden_dim == 0
            || self.num_layers == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.ffn_dim == 0
            || self.max_seq_len == 0
        {
            return Err(CoreError::InvalidLayout(
                "ResidentTransformerSpec dimensions must all be non-zero",
            ));
        }
        if self.head_dim % 2 != 0 || self.head_dim > 256 {
            return Err(CoreError::InvalidLayout(
                "ResidentTransformerSpec requires even head_dim <= 256",
            ));
        }
        if self.num_q_heads % self.num_kv_heads != 0 {
            return Err(CoreError::InvalidLayout(
                "ResidentTransformerSpec requires num_q_heads divisible by num_kv_heads",
            ));
        }
        if self.rope_theta <= 0.0 || !self.rope_theta.is_finite() {
            return Err(CoreError::Config(
                "ResidentTransformerSpec requires finite positive rope_theta",
            ));
        }
        Ok(())
    }

    /// Returns `num_q_heads * head_dim`.
    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    /// Returns `num_kv_heads * head_dim`.
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

/// Borrowed host FP32 weight slices for a single Transformer decoder layer.
///
/// Linear projection weights use `[in_features, out_features]` row-major layout (matching
/// `LinearLayer` and `gpu_matmul_f32`) and are transposed to `[out_features, in_features]` FP16
/// once during `MetalResidentDecodeSession::new`.
#[derive(Clone, Copy, Debug)]
pub struct ResidentLayerWeightsRef<'a> {
    pub attn_norm: &'a [f32],
    pub q_w: &'a [f32],
    pub k_w: &'a [f32],
    pub v_w: &'a [f32],
    pub o_w: &'a [f32],
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub gate_w: &'a [f32],
    pub up_w: &'a [f32],
    pub down_w: &'a [f32],
}

pub(crate) fn validate_session_inputs(
    spec: &ResidentTransformerSpec,
    embed_table: &[f32],
    layers: &[ResidentLayerWeightsRef<'_>],
    final_norm: &[f32],
    lm_head_w: &[f32],
) -> CoreResult<()> {
    spec.validate()?;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    if embed_table.len() != spec.vocab_size.saturating_mul(spec.hidden_dim) {
        return Err(CoreError::InvalidLayout(
            "embed_table length does not match vocab_size * hidden_dim",
        ));
    }
    if layers.len() != spec.num_layers {
        return Err(CoreError::InvalidLayout(
            "layers slice length does not match spec.num_layers",
        ));
    }
    if final_norm.len() != spec.hidden_dim {
        return Err(CoreError::InvalidLayout(
            "final_norm length does not match hidden_dim",
        ));
    }
    if lm_head_w.len() != spec.hidden_dim.saturating_mul(spec.vocab_size) {
        return Err(CoreError::InvalidLayout(
            "lm_head_w length does not match hidden_dim * vocab_size",
        ));
    }
    for layer in layers {
        if layer.attn_norm.len() != spec.hidden_dim
            || layer.ffn_norm.len() != spec.hidden_dim
            || layer.q_w.len() != spec.hidden_dim.saturating_mul(q_dim)
            || layer.k_w.len() != spec.hidden_dim.saturating_mul(kv_dim)
            || layer.v_w.len() != spec.hidden_dim.saturating_mul(kv_dim)
            || layer.o_w.len() != q_dim.saturating_mul(spec.hidden_dim)
            || layer.gate_w.len() != spec.hidden_dim.saturating_mul(spec.ffn_dim)
            || layer.up_w.len() != spec.hidden_dim.saturating_mul(spec.ffn_dim)
            || layer.down_w.len() != spec.ffn_dim.saturating_mul(spec.hidden_dim)
        {
            return Err(CoreError::InvalidLayout(
                "layer weight slice length does not match ResidentTransformerSpec",
            ));
        }
        if let Some(qb) = layer.q_bias {
            if qb.len() != q_dim {
                return Err(CoreError::InvalidLayout("q_bias length mismatch"));
            }
        }
        if let Some(kb) = layer.k_bias {
            if kb.len() != kv_dim {
                return Err(CoreError::InvalidLayout("k_bias length mismatch"));
            }
        }
        if let Some(vb) = layer.v_bias {
            if vb.len() != kv_dim {
                return Err(CoreError::InvalidLayout("v_bias length mismatch"));
            }
        }
    }
    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::c_void;

    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState, MTLDevice,
    };
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::DeviceId;

    use super::ResidentTransformerSpec;
    use crate::metal_gpu_exec::imp::{
        MtlSize, alloc_shared_buffer, check_command_buffer_status, read_shared_output_buffer,
        read_shared_u32_scalar,
    };
    use crate::metal_resident_quant::{
        Q4_0_BLOCK_ELEMS, ResidentKvFormat, ResidentSessionOptions, ResidentWeightPrecision,
    };
    use crate::metal_resident_repack_cache::ResidentLayerBuffers;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams {
        token_id: u32,
        hidden_dim: u32,
        vocab_size: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNorm1RowParams {
        hidden: u32,
        eps: f32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvBiasParams {
        k: u32,
        n: u32,
        has_bias: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GemvQ4BiasParams {
        k: u32,
        n: u32,
        blocks_per_row: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeKvParams {
        pos: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        kv_dim: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaDecodeParams {
        pos: u32,
        num_q_heads: u32,
        gqa_ratio: u32,
        head_dim: u32,
        kv_dim: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GqaDecodeInt8Params {
        pos: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        gqa_ratio: u32,
        head_dim: u32,
        kv_dim: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SwiGluParams {
        n: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ArgmaxParams {
        vocab_size: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    /// GPU-resident single-command-buffer Transformer decode session for Apple Silicon.
    pub struct MetalResidentDecodeSession {
        pub(crate) spec: ResidentTransformerSpec,
        pub(crate) options: ResidentSessionOptions,
        pub(crate) current_pos: usize,
        pub(crate) kv_capacity: usize,
        pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
        pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        // Compiled compute pipelines
        pub(crate) embed_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub(crate) rmsnorm_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub(crate) gemv_bias_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub(crate) rope_kv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub(crate) gqa_decode_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub(crate) gemv_add_res_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub(crate) swiglu_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        pub(crate) argmax_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        // Resident model weights
        pub(crate) embed_table: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) layers: Vec<ResidentLayerBuffers>,
        pub(crate) final_norm: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) lm_head_w: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) inv_freqs: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) dummy_bias: Retained<ProtocolObject<dyn MTLBuffer>>,
        // Pre-allocated scratch activation buffers
        pub(crate) hidden_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) normed_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) q_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) k_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) v_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) attn_out_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) gate_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) up_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) logits_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        pub(crate) argmax_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    }

    // SAFETY: All held Metal objects are thread-safe per Apple Metal documentation; mutable
    // decode state (`current_pos`, scratch buffers, KV cache) requires `&mut self`.
    unsafe impl Send for MetalResidentDecodeSession {}

    impl core::fmt::Debug for MetalResidentDecodeSession {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("MetalResidentDecodeSession")
                .field("spec", &self.spec)
                .field("options", &self.options)
                .field("current_pos", &self.current_pos)
                .finish()
        }
    }

    impl MetalResidentDecodeSession {
        /// Returns the immutable architecture specification of this decode session.
        #[must_use]
        pub const fn spec(&self) -> &ResidentTransformerSpec {
            &self.spec
        }

        /// Returns the active quantization and KV cache format options for this session.
        #[must_use]
        pub const fn options(&self) -> ResidentSessionOptions {
            self.options
        }

        /// Returns the next KV position tracked by this session.
        #[must_use]
        pub const fn current_pos(&self) -> usize {
            self.current_pos
        }

        /// Resets the KV cache sequence position back to 0 for a new generation sequence.
        pub fn reset_kv(&mut self) {
            self.current_pos = 0;
        }

        /// Encodes all layers, final RMSNorm, and LM head for a single token at sequence position
        /// `pos` into ONE `MTLCommandBuffer` and returns the FP32 vocabulary logits.
        pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
            self.encode_and_wait(token_id, pos, false)?;
            read_shared_output_buffer(&self.logits_buf, self.spec.vocab_size)
        }

        /// Encodes all layers, final RMSNorm, LM head, and GPU greedy argmax into ONE
        /// `MTLCommandBuffer`, avoiding full-vocab host readback.
        pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
            self.encode_and_wait(token_id, pos, true)?;
            read_shared_u32_scalar(&self.argmax_buf)
        }

        /// Encodes all `token_ids.len()` sequential verification positions starting at `start_pos`
        /// into ONE SINGLE `MTLCommandBuffer` and returns concatenated FP32 logits of length
        /// `token_ids.len() * spec.vocab_size`.
        pub fn step_batch_logits(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
        ) -> CoreResult<Vec<f32>> {
            if token_ids.is_empty() {
                return Ok(Vec::new());
            }
            let end_pos = start_pos
                .checked_add(token_ids.len())
                .ok_or(CoreError::InvalidLayout("batch decode position overflow"))?;
            if end_pos > self.spec.max_seq_len {
                return Err(CoreError::ResourceExhausted(
                    "batch decode positions exceed ResidentTransformerSpec.max_seq_len",
                ));
            }
            self.ensure_kv_capacity(end_pos)?;
            for &tok in token_ids {
                if (tok as usize) >= self.spec.vocab_size {
                    return Err(CoreError::InvalidLayout(
                        "token_id out of bounds for ResidentTransformerSpec.vocab_size",
                    ));
                }
            }

            let total_elems = token_ids.len().checked_mul(self.spec.vocab_size).ok_or(
                CoreError::InvalidLayout("batch logits element count overflow"),
            )?;
            let total_bytes = total_elems
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CoreError::InvalidLayout("batch logits byte size overflow"))?;
            let batch_logits_buf = alloc_shared_buffer(&self.device, total_bytes)?;
            let step_stride_bytes = self.spec.vocab_size * core::mem::size_of::<f32>();

            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `computeCommandEncoder` returns
            // an autoreleased `id<MTLComputeCommandEncoder>` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            for (step_idx, &token_id) in token_ids.iter().enumerate() {
                let pos = start_pos + step_idx;
                let out_offset = step_idx * step_stride_bytes;
                self.encode_single_token_step(
                    &encoder,
                    token_id,
                    pos,
                    Some((&batch_logits_buf, out_offset)),
                    false,
                )?;
            }

            // SAFETY: Ends the single compute command encoder for this batched command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            self.current_pos = end_pos;
            read_shared_output_buffer(&batch_logits_buf, total_elems)
        }

        fn encode_and_wait(
            &mut self,
            token_id: u32,
            pos: usize,
            run_argmax: bool,
        ) -> CoreResult<()> {
            if (token_id as usize) >= self.spec.vocab_size {
                return Err(CoreError::InvalidLayout(
                    "token_id out of bounds for ResidentTransformerSpec.vocab_size",
                ));
            }
            if pos >= self.spec.max_seq_len {
                return Err(CoreError::ResourceExhausted(
                    "decode position exceeds ResidentTransformerSpec.max_seq_len",
                ));
            }
            self.ensure_kv_capacity(pos + 1)?;

            let cmd_buf = self.queue.commandBuffer().ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandQueue::commandBuffer returned nil",
            })?;
            // SAFETY: `cmd_buf` is a valid `MTLCommandBuffer`; `computeCommandEncoder` returns
            // an autoreleased `id<MTLComputeCommandEncoder>` or nil.
            let encoder: Option<Retained<AnyObject>> =
                unsafe { msg_send![&*cmd_buf, computeCommandEncoder] };
            let encoder = encoder.ok_or(CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "MTLCommandBuffer::computeCommandEncoder returned nil",
            })?;

            self.encode_single_token_step(
                &encoder,
                token_id,
                pos,
                Some((&self.logits_buf, 0)),
                run_argmax,
            )?;

            // SAFETY: Ends the single compute command encoder for this command buffer.
            unsafe {
                let _: () = msg_send![&*encoder, endEncoding];
            }

            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
            check_command_buffer_status(&cmd_buf)?;
            self.current_pos = pos + 1;
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_linear_bias(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &ProtocolObject<dyn MTLBuffer>,
            bias: &ProtocolObject<dyn MTLBuffer>,
            y: &ProtocolObject<dyn MTLBuffer>,
            y_offset: usize,
            k: usize,
            n: usize,
            has_bias: bool,
        ) {
            let grid = MtlSize {
                width: n.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            match self.options.weight_precision {
                ResidentWeightPrecision::Fp16 => {
                    let params = GemvBiasParams {
                        k: k as u32,
                        n: n as u32,
                        has_bias: u32::from(has_bias),
                        _pad: 0,
                    };
                    encode_gemv_bias_raw(
                        encoder,
                        &self.gemv_bias_pso,
                        x,
                        w,
                        bias,
                        y,
                        y_offset,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvBiasParams>(),
                        grid,
                        tg,
                    );
                }
                ResidentWeightPrecision::Q4_0 => {
                    let params = GemvQ4BiasParams {
                        k: k as u32,
                        n: n as u32,
                        blocks_per_row: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                        has_bias: u32::from(has_bias),
                    };
                    encode_gemv_bias_raw(
                        encoder,
                        &self.gemv_bias_pso,
                        x,
                        w,
                        bias,
                        y,
                        y_offset,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvQ4BiasParams>(),
                        grid,
                        tg,
                    );
                }
            }
        }

        fn encode_linear_add_res(
            &self,
            encoder: &AnyObject,
            x: &ProtocolObject<dyn MTLBuffer>,
            w: &ProtocolObject<dyn MTLBuffer>,
            hidden: &ProtocolObject<dyn MTLBuffer>,
            k: usize,
            n: usize,
        ) {
            let grid = MtlSize {
                width: n.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            match self.options.weight_precision {
                ResidentWeightPrecision::Fp16 => {
                    let params = GemvBiasParams {
                        k: k as u32,
                        n: n as u32,
                        has_bias: 0,
                        _pad: 0,
                    };
                    encode_gemv_add_res_raw(
                        encoder,
                        &self.gemv_add_res_pso,
                        x,
                        w,
                        hidden,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvBiasParams>(),
                        grid,
                        tg,
                    );
                }
                ResidentWeightPrecision::Q4_0 => {
                    let params = GemvQ4BiasParams {
                        k: k as u32,
                        n: n as u32,
                        blocks_per_row: k.div_ceil(Q4_0_BLOCK_ELEMS) as u32,
                        has_bias: 0,
                    };
                    encode_gemv_add_res_raw(
                        encoder,
                        &self.gemv_add_res_pso,
                        x,
                        w,
                        hidden,
                        core::ptr::from_ref(&params).cast::<c_void>(),
                        core::mem::size_of::<GemvQ4BiasParams>(),
                        grid,
                        tg,
                    );
                }
            }
        }

        pub(crate) fn encode_single_token_step(
            &self,
            encoder: &AnyObject,
            token_id: u32,
            pos: usize,
            logits_out: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
            run_argmax: bool,
        ) -> CoreResult<()> {
            let hidden_u32 = self.spec.hidden_dim as u32;
            let vocab_u32 = self.spec.vocab_size as u32;
            let q_dim = self.spec.q_dim();
            let kv_dim = self.spec.kv_dim();
            let kv_dim_u32 = kv_dim as u32;
            let ffn_dim_u32 = self.spec.ffn_dim as u32;
            let half_dim = self.spec.head_dim / 2;
            let gqa_ratio = (self.spec.num_q_heads / self.spec.num_kv_heads) as u32;

            // 1. Embedding lookup: embed_table[token_id] -> hidden_buf
            let embed_params = EmbedParams {
                token_id,
                hidden_dim: hidden_u32,
                vocab_size: vocab_u32,
                _pad: 0,
            };
            let embed_tg_x = self.spec.hidden_dim.clamp(1, 256);
            let embed_grid = MtlSize {
                width: self.spec.hidden_dim.div_ceil(embed_tg_x),
                height: 1,
                depth: 1,
            };
            let embed_tg = MtlSize {
                width: embed_tg_x,
                height: 1,
                depth: 1,
            };
            // SAFETY: All pipelines and buffers belong to `self` and stay alive past
            // `waitUntilCompleted()`. Struct parameter pointers are copied immediately by Metal.
            unsafe {
                let _: () = msg_send![encoder, setComputePipelineState: &*self.embed_pso];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.embed_table,
                    offset: 0_usize,
                    atIndex: 0_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBuffer: &*self.hidden_buf,
                    offset: 0_usize,
                    atIndex: 1_usize
                ];
                let _: () = msg_send![
                    encoder,
                    setBytes: core::ptr::from_ref(&embed_params).cast::<c_void>(),
                    length: core::mem::size_of::<EmbedParams>(),
                    atIndex: 2_usize
                ];
                let _: () = msg_send![
                    encoder,
                    dispatchThreadgroups: embed_grid,
                    threadsPerThreadgroup: embed_tg
                ];
            }

            let norm_params = RmsNorm1RowParams {
                hidden: hidden_u32,
                eps: self.spec.rms_eps,
                _pad0: 0,
                _pad1: 0,
            };
            let norm_grid = MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            };
            let norm_tg = MtlSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            let rope_params = RopeKvParams {
                pos: pos as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                num_kv_heads: self.spec.num_kv_heads as u32,
                head_dim: self.spec.head_dim as u32,
                kv_dim: kv_dim_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let rope_tg_x = half_dim.clamp(1, 32);
            let rope_tg_y = self.spec.num_q_heads.clamp(1, 8);
            let rope_f16_grid = MtlSize {
                width: half_dim.div_ceil(rope_tg_x),
                height: self.spec.num_q_heads.div_ceil(rope_tg_y),
                depth: 1,
            };
            let rope_f16_tg = MtlSize {
                width: rope_tg_x,
                height: rope_tg_y,
                depth: 1,
            };
            let rope_int8_grid = MtlSize {
                width: self.spec.num_q_heads,
                height: 1,
                depth: 1,
            };
            let rope_int8_tg = MtlSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            let gqa_params = GqaDecodeParams {
                pos: pos as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                gqa_ratio,
                head_dim: self.spec.head_dim as u32,
                kv_dim: kv_dim_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let gqa_int8_params = GqaDecodeInt8Params {
                pos: pos as u32,
                num_q_heads: self.spec.num_q_heads as u32,
                num_kv_heads: self.spec.num_kv_heads as u32,
                gqa_ratio,
                head_dim: self.spec.head_dim as u32,
                kv_dim: kv_dim_u32,
                _pad0: 0,
                _pad1: 0,
            };
            let gqa_grid = MtlSize {
                width: self.spec.num_q_heads,
                height: 1,
                depth: 1,
            };
            // Parallel Split-KV Flash-Decoding: 128 threads = 4 SIMD groups per query head.
            let gqa_tg = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let swiglu_params = SwiGluParams {
                n: ffn_dim_u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let swiglu_tg_x = self.spec.ffn_dim.clamp(1, 256);
            let swiglu_grid = MtlSize {
                width: self.spec.ffn_dim.div_ceil(swiglu_tg_x),
                height: 1,
                depth: 1,
            };
            let swiglu_tg = MtlSize {
                width: swiglu_tg_x,
                height: 1,
                depth: 1,
            };

            // 2. Encode all Transformer decoder layers into the SAME compute encoder.
            for layer in &self.layers {
                encode_rmsnorm(
                    encoder,
                    &self.rmsnorm_pso,
                    &self.hidden_buf,
                    &layer.attn_norm,
                    &self.normed_buf,
                    &norm_params,
                    norm_grid,
                    norm_tg,
                );

                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.q_w,
                    layer.q_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &self.q_buf,
                    0,
                    self.spec.hidden_dim,
                    q_dim,
                    layer.q_bias.is_some(),
                );
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.k_w,
                    layer.k_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &self.k_buf,
                    0,
                    self.spec.hidden_dim,
                    kv_dim,
                    layer.k_bias.is_some(),
                );
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.v_w,
                    layer.v_bias.as_deref().unwrap_or(&self.dummy_bias),
                    &self.v_buf,
                    0,
                    self.spec.hidden_dim,
                    kv_dim,
                    layer.v_bias.is_some(),
                );

                // 2c-2d. NeoX RoPE + KV cache write + parallel Split-KV Flash-Decoding
                match self.options.kv_format {
                    ResidentKvFormat::Fp16 => {
                        // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                        unsafe {
                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.rope_kv_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.k_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.v_buf, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.inv_freqs, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&rope_params).cast::<c_void>(),
                                length: core::mem::size_of::<RopeKvParams>(),
                                atIndex: 6_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: rope_f16_grid,
                                threadsPerThreadgroup: rope_f16_tg
                            ];

                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.gqa_decode_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.attn_out_buf, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&gqa_params).cast::<c_void>(),
                                length: core::mem::size_of::<GqaDecodeParams>(),
                                atIndex: 4_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: gqa_grid,
                                threadsPerThreadgroup: gqa_tg
                            ];
                        }
                    }
                    ResidentKvFormat::Int8 => {
                        let k_scales = layer.k_scales.as_deref().ok_or(CoreError::DeviceFault {
                            device: DeviceId(0),
                            reason: "INT8 KV scale buffer missing for K",
                        })?;
                        let v_scales = layer.v_scales.as_deref().ok_or(CoreError::DeviceFault {
                            device: DeviceId(0),
                            reason: "INT8 KV scale buffer missing for V",
                        })?;
                        // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                        unsafe {
                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.rope_kv_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.k_buf, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.v_buf, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.inv_freqs, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![encoder, setBuffer: k_scales, offset: 0_usize, atIndex: 6_usize];
                            let _: () = msg_send![encoder, setBuffer: v_scales, offset: 0_usize, atIndex: 7_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&rope_params).cast::<c_void>(),
                                length: core::mem::size_of::<RopeKvParams>(),
                                atIndex: 8_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: rope_int8_grid,
                                threadsPerThreadgroup: rope_int8_tg
                            ];

                            let _: () =
                                msg_send![encoder, setComputePipelineState: &*self.gqa_decode_pso];
                            let _: () = msg_send![encoder, setBuffer: &*self.q_buf, offset: 0_usize, atIndex: 0_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.k_cache, offset: 0_usize, atIndex: 1_usize];
                            let _: () = msg_send![encoder, setBuffer: &*layer.v_cache, offset: 0_usize, atIndex: 2_usize];
                            let _: () = msg_send![encoder, setBuffer: k_scales, offset: 0_usize, atIndex: 3_usize];
                            let _: () = msg_send![encoder, setBuffer: v_scales, offset: 0_usize, atIndex: 4_usize];
                            let _: () = msg_send![encoder, setBuffer: &*self.attn_out_buf, offset: 0_usize, atIndex: 5_usize];
                            let _: () = msg_send![
                                encoder,
                                setBytes: core::ptr::from_ref(&gqa_int8_params).cast::<c_void>(),
                                length: core::mem::size_of::<GqaDecodeInt8Params>(),
                                atIndex: 6_usize
                            ];
                            let _: () = msg_send![
                                encoder,
                                dispatchThreadgroups: gqa_grid,
                                threadsPerThreadgroup: gqa_tg
                            ];
                        }
                    }
                }

                // 2e. Fused O_proj + residual add: hidden += attn_out * o_w
                self.encode_linear_add_res(
                    encoder,
                    &self.attn_out_buf,
                    &layer.o_w,
                    &self.hidden_buf,
                    q_dim,
                    self.spec.hidden_dim,
                );

                // 2f. Pre-FFN RMSNorm: hidden -> normed
                encode_rmsnorm(
                    encoder,
                    &self.rmsnorm_pso,
                    &self.hidden_buf,
                    &layer.ffn_norm,
                    &self.normed_buf,
                    &norm_params,
                    norm_grid,
                    norm_tg,
                );

                // 2g. FFN gate & up projections
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.gate_w,
                    &self.dummy_bias,
                    &self.gate_buf,
                    0,
                    self.spec.hidden_dim,
                    self.spec.ffn_dim,
                    false,
                );
                self.encode_linear_bias(
                    encoder,
                    &self.normed_buf,
                    &layer.up_w,
                    &self.dummy_bias,
                    &self.up_buf,
                    0,
                    self.spec.hidden_dim,
                    self.spec.ffn_dim,
                    false,
                );

                // 2h. In-place SwiGLU: gate = silu(gate) * up
                // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () = msg_send![encoder, setComputePipelineState: &*self.swiglu_pso];
                    let _: () = msg_send![encoder, setBuffer: &*self.gate_buf, offset: 0_usize, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: &*self.up_buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&swiglu_params).cast::<c_void>(),
                        length: core::mem::size_of::<SwiGluParams>(),
                        atIndex: 2_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: swiglu_grid,
                        threadsPerThreadgroup: swiglu_tg
                    ];
                }

                // 2i. Fused down_proj + residual add: hidden += gate * down_w
                self.encode_linear_add_res(
                    encoder,
                    &self.gate_buf,
                    &layer.down_w,
                    &self.hidden_buf,
                    self.spec.ffn_dim,
                    self.spec.hidden_dim,
                );
            }

            let Some((logits_out, logits_byte_offset)) = logits_out else {
                return Ok(());
            };

            // 3. Final RMSNorm: hidden -> normed
            encode_rmsnorm(
                encoder,
                &self.rmsnorm_pso,
                &self.hidden_buf,
                &self.final_norm,
                &self.normed_buf,
                &norm_params,
                norm_grid,
                norm_tg,
            );

            // 4. LM Head projection: normed -> logits_out + logits_byte_offset
            self.encode_linear_bias(
                encoder,
                &self.normed_buf,
                &self.lm_head_w,
                &self.dummy_bias,
                logits_out,
                logits_byte_offset,
                self.spec.hidden_dim,
                self.spec.vocab_size,
                false,
            );

            // 5. Optional on-GPU greedy argmax
            if run_argmax {
                let argmax_params = ArgmaxParams {
                    vocab_size: vocab_u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                // SAFETY: Valid encoder, PSO, buffers, and parameter struct pointer.
                unsafe {
                    let _: () = msg_send![encoder, setComputePipelineState: &*self.argmax_pso];
                    let _: () = msg_send![encoder, setBuffer: logits_out, offset: logits_byte_offset, atIndex: 0_usize];
                    let _: () = msg_send![encoder, setBuffer: &*self.argmax_buf, offset: 0_usize, atIndex: 1_usize];
                    let _: () = msg_send![
                        encoder,
                        setBytes: core::ptr::from_ref(&argmax_params).cast::<c_void>(),
                        length: core::mem::size_of::<ArgmaxParams>(),
                        atIndex: 2_usize
                    ];
                    let _: () = msg_send![
                        encoder,
                        dispatchThreadgroups: norm_grid,
                        threadsPerThreadgroup: norm_tg
                    ];
                }
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        params: &RmsNorm1RowParams,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: Active `MTLComputeCommandEncoder`, valid PSO and resident buffers.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: y, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: core::ptr::from_ref(params).cast::<c_void>(),
                length: core::mem::size_of::<RmsNorm1RowParams>(),
                atIndex: 3_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: tg
            ];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_bias_raw(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        bias: &ProtocolObject<dyn MTLBuffer>,
        y: &ProtocolObject<dyn MTLBuffer>,
        y_offset: usize,
        params_ptr: *const c_void,
        params_len: usize,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: Active `MTLComputeCommandEncoder`, valid PSO, resident buffers, and param pointer.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: bias, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![encoder, setBuffer: y, offset: y_offset, atIndex: 3_usize];
            let _: () = msg_send![
                encoder,
                setBytes: params_ptr,
                length: params_len,
                atIndex: 4_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: tg
            ];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_add_res_raw(
        encoder: &AnyObject,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        x: &ProtocolObject<dyn MTLBuffer>,
        w: &ProtocolObject<dyn MTLBuffer>,
        hidden: &ProtocolObject<dyn MTLBuffer>,
        params_ptr: *const c_void,
        params_len: usize,
        grid: MtlSize,
        tg: MtlSize,
    ) {
        // SAFETY: Active `MTLComputeCommandEncoder`, valid PSO, resident buffers, and param pointer.
        unsafe {
            let _: () = msg_send![encoder, setComputePipelineState: pso];
            let _: () = msg_send![encoder, setBuffer: x, offset: 0_usize, atIndex: 0_usize];
            let _: () = msg_send![encoder, setBuffer: w, offset: 0_usize, atIndex: 1_usize];
            let _: () = msg_send![encoder, setBuffer: hidden, offset: 0_usize, atIndex: 2_usize];
            let _: () = msg_send![
                encoder,
                setBytes: params_ptr,
                length: params_len,
                atIndex: 3_usize
            ];
            let _: () = msg_send![
                encoder,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: tg
            ];
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};

    use super::{ResidentLayerWeightsRef, ResidentTransformerSpec, validate_session_inputs};
    use crate::metal_resident_quant::ResidentSessionOptions;

    /// Stub GPU-resident Transformer decode session compiled when Apple Metal support is disabled.
    #[derive(Debug)]
    pub struct MetalResidentDecodeSession {
        spec: ResidentTransformerSpec,
        options: ResidentSessionOptions,
        current_pos: usize,
    }

    impl MetalResidentDecodeSession {
        pub fn new(
            spec: ResidentTransformerSpec,
            embed_table: &[f32],
            layers: &[ResidentLayerWeightsRef<'_>],
            final_norm: &[f32],
            lm_head_w: &[f32],
        ) -> CoreResult<Self> {
            Self::new_with_options(
                spec,
                embed_table,
                layers,
                final_norm,
                lm_head_w,
                ResidentSessionOptions::default(),
            )
        }

        pub fn new_with_options(
            spec: ResidentTransformerSpec,
            embed_table: &[f32],
            layers: &[ResidentLayerWeightsRef<'_>],
            final_norm: &[f32],
            lm_head_w: &[f32],
            options: ResidentSessionOptions,
        ) -> CoreResult<Self> {
            let _ = options;
            validate_session_inputs(&spec, embed_table, layers, final_norm, lm_head_w)?;
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        #[must_use]
        pub const fn spec(&self) -> &ResidentTransformerSpec {
            &self.spec
        }

        #[must_use]
        pub const fn options(&self) -> ResidentSessionOptions {
            self.options
        }

        #[must_use]
        pub const fn current_pos(&self) -> usize {
            self.current_pos
        }

        pub fn reset_kv(&mut self) {
            self.current_pos = 0;
        }

        pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
            let _ = (token_id, pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
            let _ = (token_id, pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }

        pub fn step_batch_logits(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
        ) -> CoreResult<Vec<f32>> {
            let _ = (token_ids, start_pos);
            Err(CoreError::Unsupported(
                "MetalResidentDecodeSession requires macOS/iOS with feature = \"metal\"",
            ))
        }
    }
}

pub use imp::MetalResidentDecodeSession;
